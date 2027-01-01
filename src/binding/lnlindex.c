/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlindex.c - A(...): elements by one index per axis, slices as views
** (task api-index; see lnlindex.h). The reference of A(...) is with the
** type array in lnlarray.c.
*/

#include "lnlindex.h"

#include "lnlarray.h"
#include "lnlcall.h"
#include "lnloptions.h"

/* The elements one argument of A(...) selects on its axis; counted from 0,
   except the length */
typedef struct Range {
  int64_t start;                  /* the first element; 0 if len is 0 */
  int64_t len;
  int64_t step;                   /* not 0 */
} Range;

/* Pushes the expression for the length of the axis (from 0) as a script
   writes it: "A:size(2)", "#x" for a 1-D array (#222) */
static const char *pushSize(lua_State *L, const nl_Array *a, int axis) {
  if (a->ndim == 1)
    return lua_pushliteral(L, "#x");
  return lua_pushfstring(L, "A:size(%d)", axis + 1);
}

/* ---- One index ---------------------------------------------------------- */

int64_t lnl_checkIndex(lua_State *L, const char *fname, const nl_Array *a,
                       int idx, int axis) {
  int64_t n = nl_arrayShape(a)[axis];
  int isnum;
  lua_Integer i = lua_tointegerx(L, idx, &isnum);
  if (!isnum)
    lnl_error(L, fname, "index %s on axis %d is not an integer",
              lnl_pushNumber(L, (double)lua_tonumber(L, idx)), axis + 1);
  if (i < 0)
    lnl_error(L, fname, "index %I on axis %d: nothing counts from the end; "
              "the last index is %s (here %I)", (LUAI_UACINT)i, axis + 1,
              pushSize(L, a, axis), (LUAI_UACINT)n);
  if (i == 0)
    lnl_error(L, fname, "index 0 on axis %d: indices count from 1",
              axis + 1);
  if (i > n)
    lnl_error(L, fname, "index %I on axis %d: the axis has length %I",
              (LUAI_UACINT)i, axis + 1, (LUAI_UACINT)n);
  return (int64_t)i - 1;
}

/* ---- One slice ---------------------------------------------------------- */

/* The slice {a, b} or {a, b, s} of one axis while it is checked */
typedef struct Slice {
  lua_State *L;
  const nl_Array *array;
  int axis;                       /* from 0 */
  int hasStep;
  lua_Integer a, b, s;
} Slice;

/* Field k of the slice table at t: an integer or a float with an integer
   value */
static lua_Integer sliceField(const Slice *sl, int t, int k) {
  lua_State *L = sl->L;
  lua_Integer v;
  int isnum = 0;
  if (lua_rawgeti(L, t, k) != LUA_TNUMBER)
    lnl_error(L, NULL, "field %d of the slice on axis %d is %s, not an "
              "integer", k, sl->axis + 1, lnl_pushWhatIs(L, -1));
  v = lua_tointegerx(L, -1, &isnum);
  if (!isnum)
    lnl_error(L, NULL, "field %d of the slice on axis %d is %s, not an "
              "integer", k, sl->axis + 1,
              lnl_pushNumber(L, (double)lua_tonumber(L, -1)));
  lua_pop(L, 1);
  return v;
}

/* Pushes "slice {1, 9, 2} on axis 1", the start of a message */
static const char *pushSlice(const Slice *sl) {
  lua_State *L = sl->L;
  if (sl->hasStep)
    return lua_pushfstring(L, "slice {%I, %I, %I} on axis %d",
                           (LUAI_UACINT)sl->a, (LUAI_UACINT)sl->b,
                           (LUAI_UACINT)sl->s, sl->axis + 1);
  return lua_pushfstring(L, "slice {%I, %I} on axis %d",
                         (LUAI_UACINT)sl->a, (LUAI_UACINT)sl->b,
                         sl->axis + 1);
}

/* {a} alone: what a nil in {a, b} leaves, so it does not mean "to the
   end" (#90, #222) */
static void noSecondBound(const Slice *sl, int t) {
  lua_State *L = sl->L;
  lua_Integer a = sliceField(sl, t, 1);
  const char *size = pushSize(L, sl->array, sl->axis);
  const char *first = a > 0 ? lua_pushfstring(L, "%I", (LUAI_UACINT)a) : "a";
  lnl_error(L, NULL, "slice {%I} on axis %d has no second bound (nil?); to "
            "the end use {%s, %s} (here %I)", (LUAI_UACINT)a, sl->axis + 1,
            first, size,
            (LUAI_UACINT)nl_arrayShape(sl->array)[sl->axis]);
}

/* A negative bound: nothing counts from the end (#217) */
static void negativeBound(const Slice *sl, lua_Integer bound) {
  lua_State *L = sl->L;
  int64_t n = nl_arrayShape(sl->array)[sl->axis];
  const char *what = pushSlice(sl), *size, *first, *step;
  if (sl->s < 0)                                /* "to the end" is no
                                                   help going down */
    lnl_error(L, NULL, "%s: bound %I: nothing counts from the end; indices "
              "are 1..%I", what, (LUAI_UACINT)bound, (LUAI_UACINT)n);
  size = pushSize(L, sl->array, sl->axis);
  first = sl->a > 0 ? lua_pushfstring(L, "%I", (LUAI_UACINT)sl->a) : "a";
  step = sl->hasStep ? lua_pushfstring(L, ", %I", (LUAI_UACINT)sl->s) : "";
  lnl_error(L, NULL, "%s: bound %I: nothing counts from the end; to the end "
            "use {%s, %s%s} (here %I)", what, (LUAI_UACINT)bound, first,
            size, step, (LUAI_UACINT)n);
}

/* Both bounds lie in 0 ... n + 1; n + 1 is never computed, because an
   array without elements can have an axis of length 2^63 - 1 */
static void checkBound(const Slice *sl, lua_Integer bound) {
  int64_t n = nl_arrayShape(sl->array)[sl->axis];
  if (bound < 0)
    negativeBound(sl, bound);
  if (bound - 1 > n)
    lnl_error(sl->L, NULL, "%s: bound %I is outside 0..%I (the axis has "
              "length %I)", pushSlice(sl), (LUAI_UACINT)bound,
              (LUAI_UACINT)(n + 1), (LUAI_UACINT)n);
}

/* An element a non-empty range hits lies in 1 ... n */
static void checkHit(const Slice *sl, int64_t i) {
  int64_t n = nl_arrayShape(sl->array)[sl->axis];
  if (i >= 1 && i <= n)
    return;
  if (n == 0)
    lnl_error(sl->L, NULL, "%s hits index %I; the axis has length 0",
              pushSlice(sl), (LUAI_UACINT)i);
  lnl_error(sl->L, NULL, "%s hits index %I; indices are 1..%I",
            pushSlice(sl), (LUAI_UACINT)i, (LUAI_UACINT)n);
}

/* The one rule for ranges of design section 8 (#89, #217): both bounds in
   0 ... n + 1, step not 0; length max(0, (b - a + s) // s) as in Fortran;
   every element hit in 1 ... n. The table at t is read raw. */
static void checkSlice(lua_State *L, const nl_Array *a, int t, int axis,
                       Range *r) {
  Slice sl;
  int64_t q, last;
  sl.L = L;
  sl.array = a;
  sl.axis = axis;
  if (lnl_strayKey(L, t, 3))
    lnl_error(L, NULL, "the slice on axis %d has %s; a slice is {a, b} or "
              "{a, b, s}", axis + 1, lnl_pushKey(L, -1));
  sl.hasStep = lua_rawgeti(L, t, 3) != LUA_TNIL;
  if (lua_rawgeti(L, t, 2) == LUA_TNIL && !sl.hasStep) {
    if (lua_rawgeti(L, t, 1) == LUA_TNIL)
      lnl_error(L, NULL, "the slice on axis %d is an empty table; the whole "
                "axis is \":\"", axis + 1);
    noSecondBound(&sl, t);
  }
  lua_pop(L, 2);
  sl.a = sliceField(&sl, t, 1);
  sl.b = sliceField(&sl, t, 2);
  sl.s = sl.hasStep ? sliceField(&sl, t, 3) : 1;
  if (sl.s == 0)
    lnl_error(L, NULL, "%s: the step is 0", pushSlice(&sl));
  checkBound(&sl, sl.a);
  checkBound(&sl, sl.b);
  r->start = 0;
  r->len = 0;
  r->step = 1;
  if (sl.s > 0 ? sl.a > sl.b : sl.a < sl.b)
    return;                                     /* empty */
  /* the number of steps after the first element: C's division truncates,
     and the quotient is >= 0 here. Nothing wraps: both bounds are >= 0,
     so |b - a| < 2^63, and |q s| <= |b - a|; (b - a + s) as in the
     formula could wrap (#196). */
  q = ((int64_t)sl.b - (int64_t)sl.a) / (int64_t)sl.s;
  last = (int64_t)sl.a + q * (int64_t)sl.s;
  checkHit(&sl, (int64_t)sl.a);
  checkHit(&sl, last);
  r->start = (int64_t)sl.a - 1;
  r->len = q + 1;                               /* <= n: every element
                                                   hit is another one */
  r->step = (int64_t)sl.s;
}

/* The string at idx: only ":" (#76); every other one is an error and so
   reserved */
static void checkWhole(lua_State *L, const nl_Array *a, int idx, int axis,
                       Range *r) {
  size_t len;
  const char *s = lua_tolstring(L, idx, &len);
  if (!(len == 1 && s[0] == ':'))
    lnl_error(L, NULL, "index on axis %d is the string '%s'; the only "
              "string is \":\", the whole axis (a slice is a table: {a, b} "
              "or {a, b, s})", axis + 1, lnl_pushShown(L, s, len));
  r->start = 0;
  r->len = nl_arrayShape(a)[axis];
  r->step = 1;
}

/* ---- A(...) ------------------------------------------------------------- */

/* Raises the error for an index array or a mask as the argument at idx,
   which A(...) keeps free for later (#73) */
static void notHere(lua_State *L, int idx) {
  const nl_Array *b = lnl_testArray(L, idx);
  if (b->dtype == NL_BOOL)
    lnl_error(L, NULL, "index on axis %d is a bool array; A:pack(M) gives the "
              "elements where M is true, A:take(m:nonzero(), %d) the places "
              "along the axis", idx - 1, idx - 1);
  lnl_error(L, NULL, "index on axis %d is a numlu array; A:take(idx, %d) "
            "gives the places idx along the axis", idx - 1, idx - 1);
}

/* The strict index rule (#17): one argument per axis */
static void checkCount(lua_State *L, const nl_Array *a) {
  int given = lua_gettop(L) - 1;
  if (given == a->ndim)
    return;
  if (given == 1 && lnl_testArray(L, 2) != NULL)
    lnl_error(L, NULL, "A(...) takes no array; A:pack(M) gives the elements "
              "where M is true, A:take(idx) those at the indices idx");
  lnl_error(L, NULL, "shape %s needs %d %s, one per axis, got %d%s",
            lnl_pushShape(L, a->ndim, nl_arrayShape(a)), (int)a->ndim,
            a->ndim == 1 ? "index or slice" : "indices or slices", given,
            given < a->ndim ? " (a whole axis is \":\")" : "");
}

/* The indices are all checked before the first is multiplied by a stride:
   on an array without elements one of them raises */
char *lnl_indexElement(lua_State *L, const char *fname, nl_Array *a) {
  const int64_t *strides = nl_arrayStrides(a);
  int64_t i[NL_MAXDIM], offset = 0;
  int k;
  for (k = 0; k < a->ndim; k++)
    i[k] = lnl_checkIndex(L, fname, a, k + 2, k);
  for (k = 0; k < a->ndim; k++)
    offset += i[k] * strides[k];                /* fits: inside the
                                                   checked view */
  return nl_arrayData(a) + offset;
}

/* A(i, j): the element, an exempt access (design section 6, #164): no
   reference, no frame; the element is read into a C variable before
   anything is pushed (lnl_pushElement) */
static int elementAt(lua_State *L, nl_Array *a) {
  checkCount(L, a);
  lnl_pushElement(L, a->dtype, lnl_indexElement(L, NULL, a));
  return 1;
}

/* A(...) with a slice: a view. Shape and strides come from the header,
   which stays readable whatever a finalizer does; the buffer is taken by
   lnl_newView after the userdata of the view exists. */
static int sliceOf(lua_State *L) {
  lnl_Call call;
  const nl_Array *a;
  const int64_t *old;
  int64_t start[NL_MAXDIM];                     /* per axis of a */
  int64_t shape[NL_MAXDIM], step[NL_MAXDIM], strides[NL_MAXDIM];
  int from[NL_MAXDIM];                          /* per axis of the view,
                                                   the axis of a */
  int64_t offset;
  int32_t ndim = 0;
  int k, empty = 0;
  lnl_callBegin(L, &call, NULL);
  a = lnl_selfArray(L);                         /* a finalizer may have
                                                   released it */
  checkCount(L, a);
  old = nl_arrayStrides(a);
  for (k = 0; k < a->ndim; k++) {
    Range r;
    int idx = k + 2;
    switch (lua_type(L, idx)) {
    case LUA_TNUMBER:                           /* the axis is dropped */
      start[k] = lnl_checkIndex(L, NULL, a, idx, k);
      continue;
    case LUA_TTABLE:
      checkSlice(L, a, idx, k, &r);
      break;
    case LUA_TSTRING:
      checkWhole(L, a, idx, k, &r);
      break;
    default:
      if (lnl_testArray(L, idx) != NULL)
        notHere(L, idx);
      lnl_error(L, NULL, "index on axis %d is %s; use an integer, a slice "
                "{a, b} or {a, b, s}, or \":\"", k + 1,
                lnl_pushWhatIs(L, idx));
      return 0;                                 /* not reached */
    }
    start[k] = r.start;
    shape[ndim] = r.len;
    /* the step of a range of one element may be anything up to 2^63 - 1,
       and its stride is never used */
    step[ndim] = r.len > 1 ? r.step : 1;
    from[ndim] = k;
    empty |= r.len == 0;
    ndim++;
  }
  offset = a->offset;
  if (!empty) {                                 /* so a has elements, and
                                                   nothing below leaves
                                                   them: no overflow */
    for (k = 0; k < a->ndim; k++)
      offset += start[k] * old[k];
    for (k = 0; k < ndim; k++)
      strides[k] = step[k] * old[from[k]];
  }
  lnl_newView(&call, 1, offset, a->dtype, ndim, shape,
              empty ? NULL : strides, 0);
  return 1;
}

void lnl_nextPlace(const nl_Array *a, int64_t *idx, int64_t *offset) {
  const int64_t *shape = nl_arrayShape(a), *strides = nl_arrayStrides(a);
  int32_t k;
  for (k = 0; k < a->ndim; k++) {
    if (idx[k] < shape[k]) {
      idx[k]++;
      *offset += strides[k];
      return;
    }
    *offset -= (shape[k] - 1) * strides[k];
    idx[k] = 1;
  }
}

const char *lnl_pushPlace(lua_State *L, const char *name, int32_t ndim,
                          const int64_t *idx) {
  luaL_Buffer b;
  int32_t k;
  luaL_buffinit(L, &b);
  luaL_addstring(&b, name);
  luaL_addchar(&b, '(');
  for (k = 0; k < ndim; k++) {
    if (k > 0)
      luaL_addstring(&b, ", ");
    lua_pushfstring(L, "%I", (LUAI_UACINT)idx[k]);
    luaL_addvalue(&b);
  }
  luaL_addchar(&b, ')');
  luaL_pushresult(&b);
  return lua_tostring(L, -1);
}

int lnl_arrayCall(lua_State *L) {
  nl_Array *a = lnl_selfArray(L);
  int k, top = lua_gettop(L);
  for (k = 2; k <= top; k++)
    if (lua_type(L, k) != LUA_TNUMBER)
      return sliceOf(L);
  return elementAt(L, lnl_exemptArray(L, a));
}
