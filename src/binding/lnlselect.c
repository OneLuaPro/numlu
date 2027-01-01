/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlselect.c - elements chosen by index arrays and by masks: take, put,
** pack and nonzero (task sel-index; design sections 5, 7 and 8, #73, #99,
** #138, #149, #151, #196, #217, #284; G114)
**
** The selection itself is in the core (nlselect.h). Indices that the script
** gives as a Lua table become an int64 array first, so that there is one
** way from there on. {mask = M} of assign and fill is in lnlwrite.c.
*/

/***
@module numlu
*/

#include "lnlmodule.h"

#include <string.h>

#include "lnlarray.h"
#include "lnlcall.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nlreduce.h"
#include "nlselect.h"

/***
Selecting elements.
`A(...)` selects by slices and gives a view. The functions of this section
select by lists of indices and by masks (API catalog section 8), methods as
well: `A:take(idx)` is `numlu.take(A, idx)`. What they return is always a
copy.

Indices are an int64 array (`numlu.array`) or a Lua table of integers. They
count from 1, and nothing counts from the end: 0, a negative index and one
beyond the end are errors that name the first wrong place of the list. An
index may come more than once. An array of numbers is float64 unless it is
told otherwise; `idx:astype("int64")` makes an index array of it.
`argsort`, `searchsorted` and `nonzero` return index arrays.

A mask is a bool array, as the comparisons give it, of exactly the shape of
the array: `x:pack(x:gt(0))` has the positive elements of `x`. To write only
where a mask is true, take `A:fill(x, {mask = M})` or
`A:assign(B, {mask = M})`.
@section selecting
*/

/* ---- Indices ------------------------------------------------------------ */

/* Raises the error for an argument after the last one of a function */
static void nothingAfter(lua_State *L, const char *fname, int last,
                         const char *text) {
  int i;
  for (i = last + 1; i <= lua_gettop(L); i++)
    if (!lua_isnil(L, i))
      lnl_error(L, fname, "takes only %s", text);
}

/* Makes an int64 array of the Lua table of indices at argument 2, read raw,
   and pushes it. Whether the indices exist is checked by the core. */
static void readIndices(lnl_Call *call) {
  lua_State *L = call->L;
  const int64_t n = (int64_t)lua_rawlen(L, 2);
  int64_t *to;
  int64_t k;
  nl_Array *r;
  if (lnl_strayKey(L, 2, (lua_Integer)n)) {
    if (!lua_isinteger(L, -1) || lua_tointeger(L, -1) <= n)
      lnl_error(L, call->fname, "idx has %s; a list of indices has the "
                "integers 1 ... n as keys", lnl_pushKey(L, -1));
    lnl_error(L, call->fname, "idx[%I] is nil; a list has no holes",
              (LUAI_UACINT)(n + 1));
  }
  r = lnl_newArray(call, NL_INT64, 1, &n, 0);
  to = (int64_t *)(void *)nl_arrayData(r);
  for (k = 0; k < n; k++) {
    int isnum = 0;
    const int type = lua_rawgeti(L, 2, (lua_Integer)k + 1);
    if (type == LUA_TNUMBER)                    /* never a string */
      to[k] = (int64_t)lua_tointegerx(L, -1, &isnum);
    if (!isnum) {
      if (type == LUA_TNIL)
        lnl_error(L, call->fname, "idx[%I] is nil; a list has no holes",
                  (LUAI_UACINT)(k + 1));
      lnl_error(L, call->fname, "idx[%I] is %s, not an integer",
                (LUAI_UACINT)(k + 1), type == LUA_TNUMBER
                ? lnl_pushNumber(L, (double)lua_tonumber(L, -1))
                : lnl_pushWhatIs(L, -1));
    }
    lua_pop(L, 1);
  }
}

/* Checks the indices at argument 2, an int64 array or a Lua table, and
   returns the place of the array on the stack. one and masked: what to
   write instead of a single number and of a bool array. */
static int indexArgument(lnl_Call *call, const char *one,
                         const char *masked) {
  lua_State *L = call->L;
  const nl_Array *idx;
  if (lua_type(L, 2) == LUA_TNUMBER)
    lnl_error(L, call->fname, "the indices are a single number; %s", one);
  if (lua_type(L, 2) == LUA_TTABLE) {
    readIndices(call);
    return lua_gettop(L);
  }
  if (lnl_testArray(L, 2) == NULL)
    luaL_typeerror(L, 2, "int64 array or table of indices");
  idx = lnl_checkArray(L, 2, call->fname);
  if (idx->dtype == NL_BOOL)
    lnl_error(L, call->fname, "the indices are a bool array; %s", masked);
  if (idx->dtype != NL_INT64)
    lnl_error(L, call->fname, "the index array has dtype %s, it must be "
              "int64; idx:astype(\"int64\") converts it",
              nl_dtype(idx->dtype)->name);
  return 2;
}

/* Raises the error for an index that the core refused: bad in an index
   array for the elements of a (axis < 0) or its places along axis */
static int badIndex(lua_State *L, const char *fname, const nl_Array *a,
                    int axis, const nl_BadIndex *bad) {
  const int64_t n = axis < 0 ? nl_arrayCount(a) : nl_arrayShape(a)[axis];
  const char *what = lua_pushfstring(L, "idx[%I] is %I",
                                     (LUAI_UACINT)bad->at,
                                     (LUAI_UACINT)bad->value);
  if (bad->value == 0)
    return lnl_error(L, fname, "%s: indices count from 1", what);
  if (bad->value < 0 && axis < 0)
    return lnl_error(L, fname, "%s: nothing counts from the end; the last "
                     "element is A[#A]", what);
  if (bad->value < 0)
    return lnl_error(L, fname, "%s: nothing counts from the end; the last "
                     "index is A:size(%d) (here %I)", what, axis + 1,
                     (LUAI_UACINT)n);
  if (axis >= 0)
    return lnl_error(L, fname, "%s: axis %d has length %I", what, axis + 1,
                     (LUAI_UACINT)n);
  if (n == 0)
    return lnl_error(L, fname, "%s: the array has no elements", what);
  return lnl_error(L, fname, "%s: the array has %I element%s", what,
                   (LUAI_UACINT)n, n == 1 ? "" : "s");
}

/* ---- take --------------------------------------------------------------- */

/***
The elements at the given indices.
Without an axis the indices count all elements in column order, as in
`A[k]`, and the result has the shape of `idx`; a Lua table gives a 1-D array.

With an axis the indices are places along it: `A:take({3, 1}, 1)` is a
matrix of row 3 and row 1 of `A`, `A:take({3, 1}, 2)` one of the columns 3
and 1. The result has the shape of `A` with the axis replaced by the shape of
`idx`. To sort the rows of a matrix by its first column, write
`A:take(A(":", 1):argsort(), 1)`; the rows for which a condition holds are
`A:take(A(":", 1):gt(0):nonzero(), 1)`.

For elements at regular distances a slice, `A({1, 9, 2}, ":")`, is better: it
copies nothing.
Also available as method `A:take(idx)`.
NumPy: `np.take(a, idx - 1, axis=0)` (without an axis in row order),
`a[idx - 1]` · Fortran: `A(idx, :)`
@function take
@tparam numlu.array A an array
@param idx the indices: an int64 array (`numlu.array`) or a Lua table of
integers
@int[opt] axis the axis the indices count along, `1 … A.ndim`; without it
all elements
@treturn numlu.array a new array of the dtype of `A`
@raise an `error()` for an index that does not exist, an index array of
another dtype and an axis that does not exist
@usage local x = numlu.array{10, 20, 30, 40}
local y = x:take({4, 1, 1})
print(y[1], y[2], y[3])               --> 40.0  10.0  10.0
local A = numlu.array{{3, 30}, {1, 10}, {2, 20}}
local S = A:take(A(":", 1):argsort(), 1)
print(S(1, 2), S(2, 2), S(3, 2))      --> 10.0  20.0  30.0
*/
static int l_take(lua_State *L) {
  static const char fname[] = "numlu.take";
  int args[2] = {1, 2};
  lnl_Call call;
  const nl_Array *a, *idx, *r;
  nl_ArrayStore held1, held2;
  nl_Array *const ops[2] = {&held1.a, &held2.a};
  int64_t shape[NL_MAXDIM];
  int32_t ndim = 0, k;
  nl_BadIndex bad;
  int axis = -1, rc;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  luaL_checkany(L, 2);
  nothingAfter(L, fname, 3, "the array, the indices and the axis; the result "
               "is always a new array");
  if (!lua_isnoneornil(L, 3))
    axis = lnl_checkAxis(L, fname, lnl_checkInteger(L, 3), a->ndim);
  args[1] = indexArgument(&call, "A[k] gives one element, a slice "
                          "A(k, \":\") one row", "A:pack(M) gives the "
                          "elements where M is true");
  idx = lnl_testArray(L, args[1]);
  if (axis >= 0 && a->ndim - 1 + idx->ndim > NL_MAXDIM)
    return lnl_error(L, fname, "the result would have %d axes; an array has "
                     "at most %d", (int)(a->ndim - 1 + idx->ndim),
                     NL_MAXDIM);
  for (k = 0; k < axis; k++)
    shape[ndim++] = nl_arrayShape(a)[k];
  memcpy(shape + ndim, nl_arrayShape(idx),
         (size_t)idx->ndim * sizeof shape[0]);
  ndim += idx->ndim;
  for (k = axis + 1; axis >= 0 && k < a->ndim; k++)
    shape[ndim++] = nl_arrayShape(a)[k];
  r = lnl_newArray(&call, a->dtype, ndim, shape, 0);
  lnl_callHold(&call, 2, args, ops);
  rc = nl_take(r, ops[0], ops[1], axis, &bad);
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* NL_EINDEX: everything
                                                   else is checked */
    return badIndex(L, fname, ops[0], axis, &bad);
  return 1;
}

/* ---- put ---------------------------------------------------------------- */

/***
Writes values to the elements at the given indices.
The indices count all elements of `A` in column order, as in `A[k] = v`.
`values` is one Lua value, which goes to every index, or an array with
exactly as many elements as there are indices, whatever its shape: element
`j` of `values` goes to index `j`, both counted in column order. Where an
index comes twice, the later value stays.

All indices and values are checked before the first element is written, so
an error leaves the array as it was. A Lua value is converted by the rule of
`A[k] = v`; an array must have the dtype of `A` or one of a lower kind, as
for `assign`. `idx` and `values` may share memory with `A`.

There is no axis: whole rows are written through their views,
`A(k, ":"):assign(B(j, ":"))`.
Also available as method `A:put(idx, values)`.
NumPy: `np.put(a, idx - 1, v)` (in row order; it repeats `v` if there are
too few values and ignores the rest if there are too many),
`a[idx - 1] = v` · Fortran: `a(idx) = v`
@function put
@tparam numlu.array A the array that is written
@param idx the indices: an int64 array (`numlu.array`) or a Lua table of
integers
@param values a number, a Boolean or an lcomplex value, or an array
(`numlu.array`)
@raise an `error()` for an index that does not exist, an index array of
another dtype, another number of values, a value or dtype that does not go
into `A` and a read-only array
@usage local x = numlu.zeros(5)
x:put({1, 5}, 7)
x:put({2, 3}, numlu.array{0.5, 1.5})
print(x[1], x[2], x[3], x[4], x[5])   --> 7.0  0.5  1.5  0.0  7.0
*/
static int l_put(lua_State *L) {
  static const char fname[] = "numlu.put";
  int args[3] = {1, 2, 3};
  lnl_Call call;
  const nl_Array *a, *idx, *v = NULL;
  nl_ArrayStore held1, held2, held3;
  nl_Array *const ops[3] = {&held1.a, &held2.a, &held3.a};
  lnl_Element x;
  nl_BadIndex bad;
  int rc;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  luaL_checkany(L, 2);
  luaL_checkany(L, 3);
  nothingAfter(L, fname, 3, "the array, the indices and the values");
  lnl_checkWritable(L, fname, a);
  if (lnl_testArray(L, 3) != NULL || lua_type(L, 3) == LUA_TTABLE) {
    v = lnl_checkArray(L, 3, fname);
    lnl_checkSameKind(L, fname, a, v, "values");
  } else {
    rc = lnl_toElement(L, 3, a->dtype, x.bytes);
    if (rc != LNL_ELEM_OK)
      return lnl_elementError(L, fname, rc, 3, a->dtype, "the value");
  }
  args[1] = indexArgument(&call, "A[k] = v writes one element",
                          "A:fill(x, {mask = M}) and A:assign(B, {mask = M}) "
                          "write where M is true");
  idx = lnl_testArray(L, args[1]);
  if (v != NULL && nl_arrayCount(v) != nl_arrayCount(idx))
    return lnl_error(L, fname, "there are %I indices, but values has %I "
                     "element%s%s", (LUAI_UACINT)nl_arrayCount(idx),
                     (LUAI_UACINT)nl_arrayCount(v),
                     nl_arrayCount(v) == 1 ? "" : "s",
                     nl_arrayCount(v) == 1
                     ? "; the Lua value values[1] goes to every index" : "");
  lnl_callHold(&call, v != NULL ? 3 : 2, args, ops);
  rc = nl_put(ops[0], ops[1], v != NULL ? ops[2] : NULL,
              v != NULL ? NULL : x.bytes, &bad, &call.lowMemory);
  lnl_callDrop(&call);
  if (rc == NL_EINDEX)
    return badIndex(L, fname, ops[0], -1, &bad);
  if (rc != NL_OK)                              /* NL_ENOMEM */
    return lnl_error(L, fname, "not enough memory for a copy of the indices "
                     "or the values, which share memory with the array");
  return 0;
}

/* ---- pack, nonzero ------------------------------------------------------ */

/* The number of elements of a that are not 0 */
static int64_t countOf(const nl_Array *a) {
  const nl_ReduceOpts how = {1, 0, NULL};
  int64_t n = 0;
  nl_reduceAll(a, NL_RED_COUNT, &how, &n);      /* every dtype, allocates
                                                   nothing */
  return n;
}

/***
The elements at which a mask is true.
They come in column order, as `A[k]` counts them, and the result is 1-D for
every shape of `A`. `M` is a bool array of exactly the shape of `A`; it is
not stretched. To leave out the outliers of a measurement, write
`x:pack(x:sub(x:mean()):abs():le(3 * x:std()))`.

For the rows or columns of a matrix for which a condition holds, take
`A:take(m:nonzero(), 1)` with a 1-D mask `m`. To compute a sum or a mean of
the selected elements no copy is needed: `A:mean({mask = M})`.
Also available as method `A:pack(M)`.
NumPy: `a[m]` (in row order) · Fortran: `pack(A, M)`
@function pack
@tparam numlu.array A an array
@tparam numlu.array M a bool array of the shape of `A`
@treturn numlu.array a new 1-D array of the dtype of `A`
@raise an `error()` for a mask of another dtype or shape
@usage local A = numlu.array{{1, -2}, {-3, 4}}
local p = A:pack(A:lt(0))
print(#p, p[1], p[2])                 --> 2  -3.0  -2.0
*/
static int l_pack(lua_State *L) {
  static const char fname[] = "numlu.pack";
  static const int args[2] = {1, 2};
  lnl_Call call;
  const nl_Array *a, *mask, *r;
  nl_ArrayStore held1, held2;
  nl_Array *const ops[2] = {&held1.a, &held2.a};
  int64_t n;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  mask = lnl_checkArray(L, 2, fname);
  nothingAfter(L, fname, 2, "the array and the mask; A:take(m:nonzero(), k) "
               "selects along axis k");
  lnl_checkMask(L, fname, "the mask", mask, a);
  n = countOf(mask);
  r = lnl_newArray(&call, a->dtype, 1, &n, 0);
  lnl_callHold(&call, 2, args, ops);
  /* a finalizer that ran meanwhile may have changed the mask, which the core
     allows for */
  nl_pack(r, ops[0], ops[1]);
  lnl_callDrop(&call);
  return 1;
}

/***
The places of the elements that are not 0.
For a bool array these are the true ones, so `x:gt(3):nonzero()` tells where
`x` is larger than 3. As for `count`, a NaN is not 0. The places come in
column order.

A 1-D array gives one index array. An array with more axes gives one for
each axis: after `local i, j = M:nonzero()` the element number `k` is
`M(i[k], j[k])`. Linear indices for `take` and `put` come from the 1-D copy:
`M:ravel():nonzero()`.
Also available as method `M:nonzero()`.
NumPy: `np.nonzero(m)` (a tuple, in row order, from 0) · Fortran: –
(`pack([(i, i = 1, n)], m)`)
@function nonzero
@tparam numlu.array M an array of any dtype
@treturn numlu.array a new 1-D int64 array of indices, one such array for
each axis of `M`
@raise an `error()` for a further argument
@usage local x = numlu.array{5, 1, 7}
local k = x:gt(3):nonzero()
print(#k, k[1], k[2])                 --> 2  1  3
local i, j = numlu.array{{0, 1}, {2, 0}}:nonzero()
print(i[1], j[1])                     --> 2  1
print(i[2], j[2])                     --> 1  2
*/
static int l_nonzero(lua_State *L) {
  static const char fname[] = "numlu.nonzero";
  static const int args[1] = {1};
  lnl_Call call;
  const nl_Array *a;
  const nl_Array *r[NL_MAXDIM];
  nl_ArrayStore held;
  nl_Array *const ops[1] = {&held.a};
  int64_t n;
  int32_t ndim, k;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  lnl_noArguments(L, fname, "M:ravel():nonzero() gives linear indices for "
                  "take and put");
  luaL_checkstack(L, NL_MAXDIM + LUA_MINSTACK, NULL);
  ndim = a->ndim;
  n = countOf(a);
  for (k = 0; k < ndim; k++)
    r[k] = lnl_newArray(&call, NL_INT64, 1, &n, 0);
  lnl_callHold(&call, 1, args, ops);
  nl_nonzero(r, ops[0]);                        /* as in pack */
  lnl_callDrop(&call);
  return (int)ndim;
}

const luaL_Reg lnl_indexFuncs[] = {
  {"nonzero", l_nonzero},
  {"pack", l_pack},
  {"put", l_put},
  {"take", l_take},
  {NULL, NULL}
};
