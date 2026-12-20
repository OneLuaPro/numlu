/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlcreate.c - creating arrays: array, zeros, ones, full, eye, diag,
** seq, linspace (task api-create; design sections 5, 7 to 9, #23, #33,
** #64, #96, #99, #126, #164, #186, #191, #192, #194, #196, #200, #252,
** #253)
**
** Every function runs in an lnl_Call (lnlcall.h: the threshold GC first)
** and checks all its arguments before it creates the array, and every
** array is made by lnl_newArray (lnlarray.h). The values are
** written into the new array before Lua sees it: by the generated fill
** and copy kernels through the iterator (ones, full, eye, diag), or, for
** array, seq and linspace, which make their values one by one, straight
** into the new column-major buffer.
*/

/***
@module numlu
*/

#include "lnlmodule.h"

#include <float.h>
#include <math.h>
#include <string.h>

#include "lnlarray.h"
#include "lnlcall.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlkernel.h"

/* The options of every function here: only the dtype */
static const lnl_Option dtypeOpts[] = {
  {"dtype", LNL_OPT_DTYPE, NULL},
  {NULL, 0, NULL}
};

/* The dtype of the options table at argument arg, or dflt */
static int optDtype(lua_State *L, int arg, const char *fname, int dflt) {
  lnl_OptValue v;
  lnl_checkOptions(L, arg, fname, dtypeOpts, &v);
  return v.type != 0 ? (int)v.i : dflt;
}

/* The argument at arg must be a Lua number (not a string, which Lua's
   luaL_checknumber would convert) */
static double checkNumber(lua_State *L, int arg) {
  if (lua_type(L, arg) != LUA_TNUMBER)
    luaL_typeerror(L, arg, "number");
  return (double)lua_tonumber(L, arg);
}

/* Pushes a key of a table for a message: 'name', 3, 2.5, or "a key of
   type boolean" */
static const char *pushKey(lua_State *L, int idx) {
  size_t len;
  const char *s;
  switch (lua_type(L, idx)) {
  case LUA_TSTRING:
    s = lua_tolstring(L, idx, &len);
    lnl_pushShown(L, s, len);
    lua_pushfstring(L, "the key '%s'", lua_tostring(L, -1));
    lua_remove(L, -2);
    return lua_tostring(L, -1);
  case LUA_TNUMBER:
    if (lua_isinteger(L, idx))
      return lua_pushfstring(L, "the key %I",
                             (LUAI_UACINT)lua_tointeger(L, idx));
    lnl_pushNumber(L, (double)lua_tonumber(L, idx));
    lua_pushfstring(L, "the key %s", lua_tostring(L, -1));
    lua_remove(L, -2);
    return lua_tostring(L, -1);
  default:
    return lua_pushfstring(L, "a key of type %s", luaL_typename(L, idx));
  }
}

/* If the table at t has a key that is not one of 1 ... n, pushes it and
   returns 1 (the first one lua_next meets; for a message), else 0 */
static int strayKey(lua_State *L, int t, lua_Integer n) {
  lua_pushnil(L);
  while (lua_next(L, t) != 0) {
    lua_pop(L, 1);                              /* the value */
    if (lua_type(L, -1) == LUA_TNUMBER && lua_isinteger(L, -1)) {
      lua_Integer k = lua_tointeger(L, -1);
      if (k >= 1 && k <= n)
        continue;
    }
    return 1;                                   /* the key stays */
  }
  return 0;
}

/* ---- Shapes ------------------------------------------------------------- */

/* The length at idx for axis (from 1): a Lua number with an integer value,
   not negative */
static int64_t checkLength(lua_State *L, const char *fname, int idx,
                           int axis) {
  int isnum;
  lua_Integer n = lua_tointegerx(L, idx, &isnum);
  if (!isnum)
    lnl_error(L, fname, "length %s of axis %d has no integer "
              "representation", lnl_pushNumber(L, (double)lua_tonumber(L,
                                                                    idx)),
              axis);
  if (n < 0)
    lnl_error(L, fname, "length %I of axis %d is negative", (LUAI_UACINT)n,
              axis);
  return (int64_t)n;
}

/* Reads shape... from the arguments first ... last (last >= first): a
   shape table alone, or one or more lengths (API catalog, "how to
   read"); stores ndim and the lengths */
static void checkShape(lua_State *L, const char *fname, int first,
                       int last, int32_t *ndim, int64_t *shape) {
  int i;
  if (lua_type(L, first) == LUA_TTABLE) {
    lua_Integer n = (lua_Integer)lua_rawlen(L, first);
    if (last > first)
      lnl_error(L, fname, "a shape table and further lengths; give the "
                "shape either as a table or as lengths");
    if (strayKey(L, first, n)) {
      const char *key = pushKey(L, -1);
      if (lua_type(L, -2) == LUA_TSTRING)
        lnl_error(L, fname, "the shape table has %s; the options table "
                  "follows the shape (%s({3, 4}, {dtype = ...}))", key,
                  fname);
      lnl_error(L, fname, "the shape table has %s besides its lengths 1 "
                "to %I", key, (LUAI_UACINT)n);
    }
    if (n == 0)
      lnl_error(L, fname, "the shape table is empty; an array has at "
                "least one axis");
    if (n > NL_MAXDIM)
      lnl_error(L, fname, "the shape table has %I lengths; an array has at "
                "most %d axes", (LUAI_UACINT)n, NL_MAXDIM);
    for (i = 1; i <= (int)n; i++) {
      if (lua_rawgeti(L, first, i) != LUA_TNUMBER)
        lnl_error(L, fname, "length %d of the shape table is %s, not a "
                  "number", i, luaL_typename(L, -1));
      shape[i - 1] = checkLength(L, fname, -1, i);
      lua_pop(L, 1);
    }
    *ndim = (int32_t)n;
    return;
  }
  if (last - first + 1 > NL_MAXDIM)
    lnl_error(L, fname, "%d lengths; an array has at most %d axes",
              last - first + 1, NL_MAXDIM);
  for (i = first; i <= last; i++) {
    if (lua_type(L, i) != LUA_TNUMBER)
      luaL_typeerror(L, i, i == first ? "number or table" : "number");
    shape[i - first] = checkLength(L, fname, i, i - first + 1);
  }
  *ndim = (int32_t)(last - first + 1);
}

/* The arguments of zeros, ones, full and eye: shape... from argument 1 on,
   then nvalues more values (full: the value), then an optional options
   table. An options table is a table with string keys only (an empty
   one too) in the last place after at least one argument of the shape
   and the values. Returns the index of the options table, or top + 1;
   *last is the last argument of the shape. */
static int splitArgs(lua_State *L, const char *fname, int nvalues,
                     int *last) {
  int top = lua_gettop(L), opts = top + 1;
  if (top >= 2 && lua_type(L, top) == LUA_TTABLE && lnl_isOptions(L, top))
    opts = top;
  *last = opts - 1 - nvalues;
  if (*last < 1) {
    if (nvalues > 0 && opts > 1)
      lnl_error(L, fname, "no value given: %s(shape..., value)", fname);
    lnl_error(L, fname, "no shape given");
  }
  return opts;
}

/* ---- Writing values ----------------------------------------------------- */

/* Fills the view with the element e through the iterator; returns the
   status of nl_iterInit */
static int fillView(lnl_Call *call, const nl_Array *view,
                    const lnl_Element *e) {
  nl_Iter it;
  int rc = nl_iterInit(&it, view, 0, NULL, 0, &call->lowMemory);
  if (rc == NL_OK)
    nl_iterRuns(&it, nl_kernFill[view->dtype], (void *)e);
  nl_iterFree(&it);
  return rc;
}

/* The element 1 (true for bool) of dtype */
static void oneOf(lua_State *L, int dtype, lnl_Element *e) {
  if (nl_dtype(dtype)->kind == NL_KIND_BOOL)
    lua_pushboolean(L, 1);
  else
    lua_pushinteger(L, 1);
  lnl_toElement(L, -1, dtype, e->bytes);        /* never refused */
  lua_pop(L, 1);
}

/* A 1-D view of n elements with the byte stride from offset on the
   buffer of a (made by lnl_newArray, so it fits) */
static nl_Array *viewOf(nl_ArrayStore *store, const nl_Array *a,
                        int64_t offset, int64_t n, int64_t stride) {
  nl_arrayView(&store->a, a->buffer, a->offset + offset, a->dtype, 1, &n,
               &stride, 0);
  return &store->a;
}

/* ---- array -------------------------------------------------------------- */

/* The walk over the nested tables of array{...}: first to find the dtype
   (without the option) or to check every element against it (with the
   option), then to write the elements into the new array. The second
   walk checks everything again, because a finalizer that runs while the
   array is created may change the tables. */
typedef struct Walk {
  lua_State *L;
  int32_t ndim;
  int64_t shape[NL_MAXDIM];
  int64_t idx[NL_MAXDIM];         /* the indices on the way, from 1 */
  int dtype;                      /* NL_NOTYPE: to be found */
  char *data;                     /* NULL in the first walk */
  int64_t strides[NL_MAXDIM];
  /* the first Boolean and the first number or complex value met, for the
     message when the two mix */
  int seenBool, seenOther, otherKind, seenComplex;
  int64_t firstBool[NL_MAXDIM], firstOther[NL_MAXDIM];
} Walk;

#define FNAME "numlu.array"

/* Pushes "t[2][3]" for the indices idx[0 ... depth-1] */
static const char *pushPath(lua_State *L, const int64_t *idx, int depth) {
  luaL_Buffer b;
  int k;
  luaL_buffinit(L, &b);
  luaL_addchar(&b, 't');
  for (k = 0; k < depth; k++) {
    lua_pushfstring(L, "[%I]", (LUAI_UACINT)idx[k]);
    luaL_addvalue(&b);
  }
  luaL_pushresult(&b);
  return lua_tostring(L, -1);
}

/* Pushes "t[1][1]" with depth ones: the place a level was measured */
static const char *pushFirst(lua_State *L, int depth) {
  int64_t ones[NL_MAXDIM];
  int k;
  for (k = 0; k < depth; k++)
    ones[k] = 1;
  return pushPath(L, ones, depth);
}

/* Raises "<path> is <what>" plus text for the value at index v */
static int badValue(Walk *w, int v, int depth, const char *text) {
  lua_State *L = w->L;
  const char *path, *what;
  v = lua_absindex(L, v);
  path = pushPath(L, w->idx, depth);
  if (lnl_testArray(L, v) != NULL)
    return lnl_error(L, FNAME, "%s is a numlu array; join arrays with "
                     "numlu.stack or numlu.concat", path);
  switch (lua_type(L, v)) {
  case LUA_TNIL:
    what = "nil";
    break;
  case LUA_TTABLE:
    what = "a table";
    break;
  case LUA_TBOOLEAN:
    what = "a Boolean";
    break;
  case LUA_TNUMBER:
    what = "a number";
    break;
  default:
    what = lnl_valueKind(L, v) == NL_KIND_COMPLEX ? "a complex value"
      : luaL_typename(L, v);
    break;
  }
  return lnl_error(L, FNAME, "%s is %s%s", path, what, text);
}

/* The value at the top is an element at depth ndim: records its kind (the
   first walk without the option), checks it against the dtype (the first
   walk with it) or writes it (the second walk) */
static void walkValue(Walk *w, int64_t offset) {
  lua_State *L = w->L;
  int depth = w->ndim, value = lua_gettop(L), code;
  int kind = lnl_valueKind(L, value);
  lnl_Element scratch;
  if (kind < 0) {
    if (lua_type(L, -1) == LUA_TTABLE) {
      int v = lua_gettop(L);
      pushFirst(L, depth);
      badValue(w, v, depth, lua_pushfstring(L, " where %s is a value (all "
                                            "rows need the same depth)",
                                            lua_tostring(L, -1)));
    }
    if (lnl_testArray(L, -1) != NULL || lua_type(L, -1) == LUA_TNIL)
      badValue(w, -1, depth, "");
    lnl_elementError(L, FNAME, LNL_ELEM_TYPE, value, NL_FLOAT64,
                     pushPath(L, w->idx, depth));
  }
  if (w->dtype == NL_NOTYPE) {                  /* find the dtype */
    if (kind == NL_KIND_BOOL) {
      if (w->seenOther) {
        const char *first = pushPath(L, w->firstOther, depth);
        lnl_error(L, FNAME, "%s is a Boolean, %s %s; Booleans do not mix "
                  "with numbers or complex values",
                  pushPath(L, w->idx, depth), first,
                  w->otherKind == NL_KIND_COMPLEX ? "a complex value"
                  : "a number");
      }
      if (!w->seenBool) {
        w->seenBool = 1;
        memcpy(w->firstBool, w->idx, sizeof w->idx);
      }
    } else {
      if (w->seenBool)
        lnl_error(L, FNAME, "%s is %s, %s a Boolean; Booleans do not mix "
                  "with numbers or complex values",
                  pushPath(L, w->idx, depth),
                  kind == NL_KIND_COMPLEX ? "a complex value" : "a number",
                  pushPath(L, w->firstBool, depth));
      if (!w->seenOther) {
        w->seenOther = 1;
        w->otherKind = kind;
        memcpy(w->firstOther, w->idx, sizeof w->idx);
      }
      if (kind == NL_KIND_COMPLEX)
        w->seenComplex = 1;
    }
    return;
  }
  code = lnl_toElement(L, -1, w->dtype, w->data != NULL ? w->data + offset
                       : (char *)scratch.bytes);
  if (code != LNL_ELEM_OK)
    lnl_elementError(L, FNAME, code, value, w->dtype,
                     pushPath(L, w->idx, depth));
}

/* Walks the table at t, met where level indices lead (level 0: t
   itself); offset is the byte offset of its first element */
static void walkTable(Walk *w, int t, int level, int64_t offset) {
  lua_State *L = w->L;
  lua_Integer n = (lua_Integer)lua_rawlen(L, t), i;
  if (n != w->shape[level]) {
    const char *path = pushPath(L, w->idx, level);
    lnl_error(L, FNAME, "%s has %I element%s, %s has %I (all rows need the "
              "same length)", path, (LUAI_UACINT)n, n == 1 ? "" : "s",
              pushFirst(L, level), (LUAI_UACINT)w->shape[level]);
  }
  for (i = 1; i <= n; i++) {
    int type = lua_rawgeti(L, t, i);
    w->idx[level] = (int64_t)i;
    if (level + 1 < w->ndim) {
      if (type != LUA_TTABLE) {               /* badValue names an array
                                                   first */
        int v = lua_gettop(L);
        if (type == LUA_TNIL)
          badValue(w, v, level + 1, "");
        pushFirst(L, level + 1);
        badValue(w, v, level + 1,
                 lua_pushfstring(L, " where %s is a table (all rows need "
                                 "the same depth)", lua_tostring(L, -1)));
      }
      walkTable(w, lua_gettop(L), level + 1,
                offset + ((int64_t)i - 1) * w->strides[level]);
    } else {
      walkValue(w, offset + ((int64_t)i - 1) * w->strides[level]);
    }
    lua_pop(L, 1);
  }
  if (strayKey(L, t, n)) {
    const char *key = pushKey(L, -1);
    const char *path = pushPath(L, w->idx, level);
    if (lua_type(L, -3) == LUA_TNUMBER && lua_isinteger(L, -3)
        && lua_tointeger(L, -3) > n)                /* after a hole */
      lnl_error(L, FNAME, "%s[%I] is nil, but %s has %s (a table of the "
                "array has no holes)", path, (LUAI_UACINT)(n + 1), path,
                key);
    if (level == 0 && lua_type(L, -3) == LUA_TSTRING)
      lnl_error(L, FNAME, "%s has %s; the options go into the second "
                "argument: numlu.array(t, {dtype = ...})", path, key);
    lnl_error(L, FNAME, "%s has %s besides its %I element%s", path, key,
              (LUAI_UACINT)n, n == 1 ? "" : "s");
  }
}

/* The shape of array{...}: the lengths of t, t[1], t[1][1] ... as long
   as the first element is a table */
static void findShape(Walk *w) {
  lua_State *L = w->L;
  int depth = 0;
  lua_pushvalue(L, 1);
  for (;;) {
    lua_Integer n = (lua_Integer)lua_rawlen(L, -1);
    w->shape[depth++] = (int64_t)n;
    if (n == 0) {
      if (depth > 1)
        lnl_error(L, FNAME, "%s is an empty table; only t itself may be "
                  "empty (numlu.array{} is 1-D of length 0)",
                  pushFirst(L, depth - 1));
      break;
    }
    if (lua_rawgeti(L, -1, 1) != LUA_TTABLE) {
      lua_pop(L, 1);
      break;
    }
    if (depth == NL_MAXDIM)
      lnl_error(L, FNAME, "t is nested more than %d levels deep; an array "
                "has at most %d axes", NL_MAXDIM, NL_MAXDIM);
    lua_remove(L, -2);
  }
  lua_pop(L, 1);
  w->ndim = (int32_t)depth;
}

/***
Creating arrays.
From Lua tables, of one value, as identity or diagonal matrices and as
sequences (API catalog section 1).
@section create
*/

/***
Creates an array from nested Lua tables.
The inner tables are rows, as written mathematically: level k of the
nesting is axis k, so `numlu.array{{1, 2, 3}, {4, 5, 6}}` is 2 × 3 (the
memory order, column-major, does not depend on this). `numlu.array{}` is
1-D of length 0. Without `dtype` numbers give float64, Lua integers too
(not int64 as in NumPy), Booleans bool and lcomplex values complex128;
numbers and complex values together give complex128. With `dtype` every
element is converted by the writing rule: a Lua integer into every dtype
but bool, a float into an integer dtype only with an integer value in its
range, Booleans only into bool and bool only from Booleans, complex values
only into complex dtypes.
NumPy: `np.array(list)` (integers give int64 there) · Fortran: an array
constructor `[1, 2, 3]` with `reshape`
@function array
@tparam table t nested tables: numbers, Booleans or lcomplex values at the
innermost level
@tparam[opt] table opts `{dtype = "int16"}`, any dtype
@treturn array a new array
@raise an `error()` for rows of unequal length or depth
(`t[2] has 2 elements, t[1] has 3`), an empty inner table
(`array{{}}`), an array as an element (with a hint to `numlu.stack` or
`numlu.concat`), `array(A)` (with a hint to `A:copy()`), a key that is
not an index, more than 32 levels, Booleans mixed with numbers
(`array{1, true}`), an element the dtype cannot hold
@usage local A = numlu.array{{1, 2}, {3, 4}}          -- 2 x 2 float64
local M = numlu.array{true, false, true}       -- bool
local I = numlu.array({1, 2, 3}, {dtype = "int64"})
*/
static int l_array(lua_State *L) {
  lnl_Call call;
  Walk w;
  nl_Array *a;
  int dtype;
  lnl_callBegin(L, &call, FNAME);
  if (lnl_testArray(L, 1) != NULL)
    return lnl_error(L, FNAME, "argument 1 is a numlu array already; copy "
                     "it with A:copy()");
  luaL_checktype(L, 1, LUA_TTABLE);
  dtype = optDtype(L, 2, FNAME, NL_NOTYPE);
  lua_settop(L, 1);
  luaL_checkstack(L, 2 * NL_MAXDIM + 16, NULL);
  memset(&w, 0, sizeof w);
  w.L = L;
  w.dtype = dtype;
  findShape(&w);
  walkTable(&w, 1, 0, 0);                       /* the first walk */
  if (dtype == NL_NOTYPE)
    dtype = w.seenBool ? NL_BOOL : w.seenComplex ? NL_COMPLEX128
      : NL_FLOAT64;
  a = lnl_newArray(&call, dtype, w.ndim, w.shape, 0);
  w.dtype = dtype;
  w.data = nl_arrayData(a);
  memcpy(w.strides, nl_arrayStrides(a), (size_t)w.ndim * sizeof(int64_t));
  memset(w.idx, 0, sizeof w.idx);
  walkTable(&w, 1, 0, 0);                       /* the second walk: writes;
                                                   allocates nothing */
  return 1;
}

#undef FNAME

/* ---- zeros, ones, full -------------------------------------------------- */

/***
Creates an array of zeros.
The shape is given as lengths or as one table (`zeros(3, 4)` or
`zeros({3, 4})`, e.g. from `A.shape`); a length is a whole number ≥ 0
(0 gives an empty axis). An empty table in the last place after the shape
is the options table; alone it is an error.
NumPy: `np.zeros((3, 4))` · Fortran: `A = 0`
@function zeros
@param ... the shape: lengths, or one table of lengths
@tparam[opt] table opts `{dtype = "int16"}`, any dtype; float64 without it
@treturn array a new array, every element 0 (`false` for bool)
@raise an `error()` for a negative or fractional length, an overflowing
size, an empty shape table (`zeros({})`), more than 32 lengths
@usage local A = numlu.zeros(3, 4)
local I = numlu.zeros({2, 2}, {dtype = "int64"})
*/
static int l_zeros(lua_State *L) {
  lnl_Call call;
  int32_t ndim;
  int64_t shape[NL_MAXDIM];
  int last, opts, dtype;
  lnl_callBegin(L, &call, "numlu.zeros");
  opts = splitArgs(L, "numlu.zeros", 0, &last);
  checkShape(L, "numlu.zeros", 1, last, &ndim, shape);
  dtype = optDtype(L, opts, "numlu.zeros", NL_FLOAT64);
  lnl_newArray(&call, dtype, ndim, shape, 1);
  return 1;
}

/* Creates the array of zeros, ones and full and fills it with e */
static int filled(lnl_Call *call, int dtype, int32_t ndim,
                  const int64_t *shape, const lnl_Element *e) {
  nl_Array *a = lnl_newArray(call, dtype, ndim, shape, 0);
  if (fillView(call, a, e) != NL_OK)            /* never: one operand */
    return lnl_error(call->L, call->fname, "not enough memory");
  return 1;
}

/***
Creates an array of ones.
The shape as for `zeros`.
NumPy: `np.ones((3, 4))` · Fortran: `A = 1`
@function ones
@param ... the shape: lengths, or one table of lengths
@tparam[opt] table opts `{dtype = "int16"}`, any dtype; float64 without it
@treturn array a new array, every element 1 (`true` for bool)
@raise as `zeros`
@usage local A = numlu.ones(3)              -- 1-D: 1 1 1
local M = numlu.ones(2, 2, {dtype = "bool"})
*/
static int l_ones(lua_State *L) {
  lnl_Call call;
  int32_t ndim;
  int64_t shape[NL_MAXDIM];
  int last, opts, dtype;
  lnl_Element e;
  lnl_callBegin(L, &call, "numlu.ones");
  opts = splitArgs(L, "numlu.ones", 0, &last);
  checkShape(L, "numlu.ones", 1, last, &ndim, shape);
  dtype = optDtype(L, opts, "numlu.ones", NL_FLOAT64);
  oneOf(L, dtype, &e);
  return filled(&call, dtype, ndim, shape, &e);
}

/***
Creates an array with every element set to one value.
`full(3, 4, 7)` is 3 × 4 of sevens; the shape as for `zeros`, the value
after it. A forgotten value is not caught: **`full(3, 4)` is a 1-D array
of three fours**, not a 3 × 4 array. Without `dtype` the value decides:
a number gives float64 (a Lua integer too), a Boolean bool, an lcomplex
value complex128; with `dtype` the value is converted by the writing rule
of `array`.
NumPy: `np.full((3, 4), 7)` · Fortran: `A = 7`
@function full
@param ... the shape: lengths, or one table of lengths; then the value
(number, Boolean or lcomplex value)
@tparam[opt] table opts `{dtype = "int16"}`, any dtype
@treturn array a new array
@raise as `zeros`; an `error()` without a value (`full({3, 4})`) and for a
value the dtype cannot hold (`full(2, 300, {dtype = "uint8"})`)
@usage local A = numlu.full(3, 4, 7)            -- 3 x 4, float64
local B = numlu.full({2, 2}, true)          -- bool
local C = numlu.full(3, 0, {dtype = "int32"})
*/
static int l_full(lua_State *L) {
  lnl_Call call;
  int32_t ndim;
  int64_t shape[NL_MAXDIM];
  int last, opts, dtype, code, value;
  lnl_Element e;
  lnl_callBegin(L, &call, "numlu.full");
  opts = splitArgs(L, "numlu.full", 1, &last);
  value = last + 1;
  checkShape(L, "numlu.full", 1, last, &ndim, shape);
  switch (lnl_valueKind(L, value)) {
  case NL_KIND_BOOL:
    dtype = NL_BOOL;
    break;
  case NL_KIND_COMPLEX:
    dtype = NL_COMPLEX128;
    break;
  case NL_KIND_INT:
  case NL_KIND_FLOAT:
    dtype = NL_FLOAT64;
    break;
  default:
    return lnl_elementError(L, "numlu.full", LNL_ELEM_TYPE, value,
                            NL_FLOAT64, "the value");
  }
  dtype = optDtype(L, opts, "numlu.full", dtype);
  code = lnl_toElement(L, value, dtype, e.bytes);
  if (code != LNL_ELEM_OK)
    return lnl_elementError(L, "numlu.full", code, value, dtype,
                            "the value");
  return filled(&call, dtype, ndim, shape, &e);
}

/* ---- eye, diag ---------------------------------------------------------- */

/***
Creates an identity matrix.
`eye(m)` is m × m, `eye(m, n)` m × n with ones on the main diagonal
(rows first); the lengths may also be one table, `eye({m, n})`. There is
no diagonal offset; `numlu.diag(numlu.ones(n - 1), 1)` has ones on the
first diagonal above the main one.
NumPy: `np.eye(m, n)` (with an offset `k` there) · Fortran: –
(MATLAB `eye(m, n)`)
@function eye
@int m the number of rows
@int[opt] n the number of columns, `m` without it
@tparam[opt] table opts `{dtype = "int16"}`, any dtype; float64 without it
@treturn array a new m × n array
@raise as `zeros`; an `error()` for more than two lengths
@usage local I = numlu.eye(3)
local E = numlu.eye(2, 3, {dtype = "int64"})
*/
static int l_eye(lua_State *L) {
  lnl_Call call;
  int32_t ndim;
  int64_t shape[NL_MAXDIM], stride;
  int last, opts, dtype;
  nl_ArrayStore diag;
  nl_Array *a;
  lnl_Element e;
  lnl_callBegin(L, &call, "numlu.eye");
  opts = splitArgs(L, "numlu.eye", 0, &last);
  checkShape(L, "numlu.eye", 1, last, &ndim, shape);
  if (ndim > 2)
    return lnl_error(L, "numlu.eye", "%d lengths; eye takes m or m, n",
                     (int)ndim);
  if (ndim == 1)
    shape[1] = shape[0];
  dtype = optDtype(L, opts, "numlu.eye", NL_FLOAT64);
  oneOf(L, dtype, &e);
  a = lnl_newArray(&call, dtype, 2, shape, 1);
  stride = nl_arrayStrides(a)[1] + nl_arrayStrides(a)[0];
  viewOf(&diag, a, 0, shape[0] < shape[1] ? shape[0] : shape[1], stride);
  if (fillView(&call, &diag.a, &e) != NL_OK) {         /* never: one operand */
    nl_arrayRelease(&diag.a);
    return lnl_error(L, "numlu.eye", "not enough memory");
  }
  nl_arrayRelease(&diag.a);
  return 1;
}

/***
Creates a square matrix with a vector on a diagonal.
The 1-D array `v` goes onto the k-th diagonal of an (n + |k|) × (n + |k|)
matrix of zeros of the same dtype, n being `#v`: `k = 0` is the main
diagonal, `k > 0` one above it, `k < 0` one below it (a negative `k` does
not count from the end). Only 1-D → 2-D; the diagonal of a matrix is
`A:diagonal(k)`.
NumPy: `np.diag(v, k)` for a 1-D `v` (a 2-D argument returns the diagonal
there) · Fortran: –
@function diag
@tparam array v a 1-D array, any dtype
@int[opt=0] k the diagonal
@treturn array a new 2-D array
@raise an `error()` for a 2-D `v` (with a hint to `A:diagonal(k)`) and for
more axes
@usage local D = numlu.diag(numlu.array{1, 2, 3})       -- 3 x 3
local U = numlu.diag(numlu.ones(2), 1)                -- 3 x 3
*/
static int l_diag(lua_State *L) {
  static const int operand = 1;
  lnl_Call call;
  nl_Array *v, *a, *in;
  nl_ArrayStore held, diag;
  int64_t n, k = 0, absk, size, shape[2], offset, elsize;
  nl_Iter it;
  nl_ConvCtx ctx;
  int rc;
  lnl_callBegin(L, &call, "numlu.diag");
  v = lnl_checkArray(L, 1, "numlu.diag");
  if (v->ndim != 1) {
    const char *s = lnl_pushShape(L, v->ndim, nl_arrayShape(v));
    if (v->ndim == 2)
      return lnl_error(L, "numlu.diag", "v is 2-D (shape %s); the diagonal "
                       "of a matrix is A:diagonal(k)", s);
    return lnl_error(L, "numlu.diag", "v must be 1-D, got shape %s", s);
  }
  if (!lua_isnoneornil(L, 2)) {
    int isnum;
    if (lua_type(L, 2) != LUA_TNUMBER)
      return luaL_typeerror(L, 2, "number");
    k = (int64_t)lua_tointegerx(L, 2, &isnum);
    if (!isnum)
      return lnl_error(L, "numlu.diag", "k is %s, which has no integer "
                       "representation",
                       lnl_pushNumber(L, (double)lua_tonumber(L, 2)));
  }
  n = nl_arrayShape(v)[0];
  if (k == INT64_MIN || nl_addOverflow(n, k < 0 ? -k : k, &size))
    return lnl_error(L, "numlu.diag", "k = %I leaves the range of int64 "
                     "for a vector of length %I", (LUAI_UACINT)k,
                     (LUAI_UACINT)n);
  absk = k < 0 ? -k : k;
  shape[0] = shape[1] = size;
  a = lnl_newArray(&call, v->dtype, 2, shape, 1);
  elsize = (int64_t)nl_dtype(a->dtype)->size;
  /* element (1, k + 1) above the main diagonal, (|k| + 1, 1) below it */
  offset = (k >= 0 ? absk * size : absk) * elsize;
  /* the operand after the result exists (#205), and the view on the
     result, which holds a reference of its own, only after that: the
     hold raises for an operand that a finalizer released meanwhile, and
     nothing may raise while a C-stack header holds a reference (G31) */
  lnl_callHold(&call, 1, &operand, &held, &in);
  viewOf(&diag, a, offset, n, (size + 1) * elsize);
  rc = nl_iterInit(&it, &diag.a, 1, (const nl_Array *const *)&in, 0,
                   &call.lowMemory);
  if (rc == NL_OK) {
    ctx.bad = NULL;
    nl_iterRuns(&it, nl_kernConvert[in->dtype][in->dtype], &ctx);
  }
  nl_iterFree(&it);
  lnl_callDrop(&call);
  nl_arrayRelease(&diag.a);
  if (rc != NL_OK)                              /* never: a new buffer
                                                   shares nothing */
    return lnl_error(L, "numlu.diag", "not enough memory");
  return 1;
}

/* ---- seq, linspace ------------------------------------------------------ */

/* The most elements of seq and linspace before the size check of
   lnl_newArray: (n + 1) * 8 bytes must fit in int64_t; compared in
   floating point before any conversion (#200) */
#define COUNT_LIMIT 0x1p60

/* The error for a count of seq or linspace at or above COUNT_LIMIT */
static int tooMany(lua_State *L, const char *fname, double count) {
  return lnl_error(L, fname, "%s elements need more than 2^63 - 1 bytes",
                   lnl_pushNumber(L, count));
}

/* seq in float64 by the colon operator of MATLAB (design section 9,
   #186, #191): the count by the three branches of colonop.m, the end
   point snapped to stop within the tolerance, the elements filled from
   both ends */
static int seqFloat(lnl_Call *call, double a, double d, double b) {
  double tol = 2.0 * DBL_EPSILON * fmax(fabs(a), fabs(b));
  double sig = d > 0 ? 1.0 : -1.0, n, c;
  int64_t count, k, half, last;
  double *x;
  if ((a < b && d < 0) || (b < a && d > 0)) {
    n = -1;                                     /* against the direction */
  } else if (a == floor(a) && d == 1) {
    n = floor(b) - a;                           /* consecutive integers */
  } else if (a == floor(a) && d == floor(d)) {
    double q = floor(a / d), r = a - q * d;     /* integers, spacing > 1 */
    n = floor((b - r) / d) - q;
  } else {
    n = round((b - a) / d);                     /* the general case */
    if (sig * (a + n * d - b) > tol)
      n = n - 1;
  }
  if (n < 0)
    n = -1;
  if (!(n + 1 < COUNT_LIMIT))
    return tooMany(call->L, "numlu.seq", n + 1);
  count = (int64_t)n + 1;
  x = (double *)nl_arrayData(lnl_newArray(call, NL_FLOAT64, 1, &count, 0));
  if (count == 0)
    return 1;
  c = a + n * d;                                /* the end point */
  if (sig * (b - c) <= tol)
    c = b;
  last = count - 1;
  half = last / 2;
  for (k = 0; k <= half; k++) {
    x[k] = a + (double)k * d;
    x[last - k] = c - (double)k * d;
  }
  if (last % 2 == 0)
    x[half] = (a + c) / 2;
  return 1;
}

/* seq in int64 arithmetic (#192): the direction first, then the count as
   |stop - start| floor-divided by |step| in uint64_t, the elements start
   + k * step wrapped through uint64_t as Lua does (they stay in range) */
static int seqInt(lnl_Call *call, int64_t a, int64_t d, int64_t b) {
  uint64_t ua = (uint64_t)a, ud = (uint64_t)d, n, absd;
  int64_t count, k, *x;
  if ((a < b && d < 0) || (b < a && d > 0)) {
    count = 0;
  } else {
    absd = d > 0 ? ud : (uint64_t)0 - ud;
    n = (a <= b ? (uint64_t)b - ua : ua - (uint64_t)b) / absd;
    if (!((double)n + 1 < COUNT_LIMIT))
      return tooMany(call->L, "numlu.seq", (double)n + 1);
    count = (int64_t)n + 1;
  }
  x = (int64_t *)nl_arrayData(lnl_newArray(call, NL_INT64, 1, &count, 0));
  for (k = 0; k < count; k++)
    x[k] = (int64_t)(ua + (uint64_t)k * ud);
  return 1;
}

/* The value at arg as an int64 for seq with dtype int64 */
static int64_t seqInteger(lua_State *L, int arg, const char *what) {
  int isnum;
  lua_Integer v = lua_tointegerx(L, arg, &isnum);
  if (!isnum)
    lnl_error(L, "numlu.seq", "%s is %s; with dtype int64 start, stop and "
              "step are integers", what,
              lnl_pushNumber(L, (double)lua_tonumber(L, arg)));
  return (int64_t)v;
}

/***
Creates a 1-D array from start to stop with a step, both ends included.
`seq(1, 5)` is `1 2 3 4 5`, `seq(0, 1, 0.1)` has 11 elements and ends
exactly at 1, as MATLAB's colon `0:0.1:1` does: the number of elements
takes a tolerance of 2 · eps · max(|start|, |stop|) against rounding, the
last element is exactly `stop` when it is reached within it, and the
elements are filled from both ends, so the result is symmetric (design
section 9). A step against the direction (`seq(5, 1)`) gives an empty
array. With `{dtype = "int64"}` and integer arguments it counts in
integer arithmetic, without a tolerance (time stamps in nanoseconds stay
exact).
NumPy: `np.arange(start, stop + step, step)`, but `arange` leaves out the
stop · Fortran: `[(start + k*step, k = 0, n)]`, MATLAB `start:step:stop`
@function seq
@number start the first element
@number stop the last element, included when it is reached
@number[opt=1] step the step, not 0
@tparam[opt] table opts `{dtype = "int64"}`; float64 without it, no other
dtype
@treturn array a new 1-D array
@raise an `error()` for NaN or Inf as an argument, a step 0, a count
beyond what an array can hold (`seq(0, 1e300)`), another dtype, and with
int64 for an argument without an integer value
@usage local t = numlu.seq(0, 1, 0.1)      -- 11 elements, t[11] == 1
local i = numlu.seq(1, 10, 3, {dtype = "int64"})   -- 1 4 7 10
*/
static int l_seq(lua_State *L) {
  static const char *const what[] = {"start", "stop", "step"};
  lnl_Call call;
  int opts = 4, dtype, i;
  double v[3];
  lnl_callBegin(L, &call, "numlu.seq");
  v[0] = checkNumber(L, 1);
  v[1] = checkNumber(L, 2);
  if (lua_gettop(L) < 3)
    lua_settop(L, 3);
  if (lua_type(L, 3) == LUA_TTABLE) {           /* seq(a, b, opts) */
    lua_pushinteger(L, 1);
    lua_insert(L, 3);                           /* step 1 at 3, the
                                                   options at 4 */
  } else if (lua_isnil(L, 3)) {
    lua_pushinteger(L, 1);
    lua_replace(L, 3);
  }
  v[2] = checkNumber(L, 3);
  dtype = optDtype(L, opts, "numlu.seq", NL_FLOAT64);
  if (dtype != NL_FLOAT64 && dtype != NL_INT64)
    return lnl_error(L, "numlu.seq", "dtype must be float64 or int64, got "
                     "'%s' (convert the result with astype)",
                     nl_dtype(dtype)->name);
  for (i = 0; i < 3; i++)                       /* before any conversion */
    if (!isfinite(v[i]))
      return lnl_error(L, "numlu.seq", "%s is %s; start, stop and step "
                       "must be finite", what[i], lnl_pushNumber(L, v[i]));
  if (v[2] == 0)
    return lnl_error(L, "numlu.seq", "step is 0");
  if (dtype == NL_INT64) {
    int64_t a = seqInteger(L, 1, "start"), b = seqInteger(L, 2, "stop");
    int64_t d = seqInteger(L, 3, "step");
    return seqInt(&call, a, d, b);
  }
  return seqFloat(&call, v[0], v[2], v[1]);
}

/***
Creates a 1-D array of n evenly spaced values from a to b, both included.
Element k + 1 is `a + k · (b − a)/(n − 1)` and the last one exactly `b`,
computed as NumPy does (bit for bit). `n = 1` gives `a` (as NumPy; MATLAB
gives `b`), `n = 0` an empty array.
NumPy: `np.linspace(a, b, n)` · Fortran: – (MATLAB `linspace(a, b, n)`)
@function linspace
@number a the first value
@number b the last value
@int n the number of values, ≥ 0
@tparam[opt] table opts `{dtype = "float64"}`, no other dtype
@treturn array a new 1-D float64 array
@raise an `error()` for NaN or Inf as `a` or `b` or as `b − a`, a
negative or fractional `n`, another dtype
@usage local x = numlu.linspace(0, 1, 5)   -- 0 0.25 0.5 0.75 1
*/
static int l_linspace(lua_State *L) {
  lnl_Call call;
  double a, b, delta, step, *y;
  int64_t n, k, div;
  int dtype, isnum;
  lua_Integer nn;
  lnl_callBegin(L, &call, "numlu.linspace");
  a = checkNumber(L, 1);
  b = checkNumber(L, 2);
  checkNumber(L, 3);
  dtype = optDtype(L, 4, "numlu.linspace", NL_FLOAT64);
  if (dtype != NL_FLOAT64)
    return lnl_error(L, "numlu.linspace", "dtype must be float64, got '%s' "
                     "(convert the result with astype)",
                     nl_dtype(dtype)->name);
  if (!isfinite(a) || !isfinite(b))
    return lnl_error(L, "numlu.linspace", "%s is %s; a and b must be "
                     "finite", isfinite(a) ? "b" : "a",
                     lnl_pushNumber(L, isfinite(a) ? b : a));
  nn = lua_tointegerx(L, 3, &isnum);
  if (!isnum)
    return lnl_error(L, "numlu.linspace", "n is %s, which has no integer "
                     "representation",
                     lnl_pushNumber(L, (double)lua_tonumber(L, 3)));
  if (nn < 0)
    return lnl_error(L, "numlu.linspace", "n is %I; the number of values "
                     "cannot be negative", (LUAI_UACINT)nn);
  n = (int64_t)nn;
  if (!((double)n < COUNT_LIMIT))
    return tooMany(L, "numlu.linspace", (double)n);
  if (!isfinite(b - a))                 /* 0 * inf would give a NaN */
    return lnl_error(L, "numlu.linspace", "b - a is %s; the span from a "
                     "to b must be finite", lnl_pushNumber(L, b - a));
  y = (double *)nl_arrayData(lnl_newArray(&call, NL_FLOAT64, 1, &n, 0));
  /* numpy.linspace with endpoint=True: y = k * step + a, or (k / div) *
     delta + a where step is 0 (subnormal steps, numpy gh-5437), and with
     n = 1 y = 0 * delta + a; the last value is b */
  div = n - 1;
  delta = b - a;
  if (div > 0) {
    step = delta / (double)div;
    if (step == 0) {
      for (k = 0; k < n; k++)
        y[k] = (double)k / (double)div * delta + a;
    } else {
      for (k = 0; k < n; k++)
        y[k] = (double)k * step + a;
    }
    y[n - 1] = b;
  } else if (n == 1) {
    y[0] = 0.0 * delta + a;
  }
  return 1;
}

const luaL_Reg lnl_createFuncs[] = {
  {"array", l_array},
  {"diag", l_diag},
  {"eye", l_eye},
  {"full", l_full},
  {"linspace", l_linspace},
  {"ones", l_ones},
  {"seq", l_seq},
  {"zeros", l_zeros},
  {NULL, NULL}
};
