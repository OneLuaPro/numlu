/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlsort.c - sorting and searching: sort, argsort, unique, searchsorted,
** and the differences diff (task sel-sort; design sections 7, 8 and 11, #61,
** #70, #92, #95, #152, #179, #216, #222, #283; G113)
**
** The order and the walks are in the core (nlsort.h); diff is the
** elementwise subtraction of two views of the array.
*/

/***
@module numlu
*/

#include "lnlmodule.h"

#include <string.h>

#include "lnlarray.h"
#include "lnlcall.h"
#include "lnlelem.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlkernel.h"
#include "nlsort.h"

/***
Sorting and searching.
Functions that need the order of the elements, and the differences of
neighbours (API catalog section 8), methods as well: `A:sort(1)` is
`numlu.sort(A, 1)`. Each returns something new; the array stays as it is.

The order is that of the numbers, and false is smaller than true. NaN
comes behind all numbers, also behind infinity. `-0.0` and `0.0` are equal,
and so are two NaNs. Complex arrays have no order; sort by `A:abs()`. The
functions that only move or compare elements take the storage types (int8 to
uint32, float32) as they are.

`sort`, `argsort` and `diff` go along one axis. An array with two or more
axes needs it (from 1): for a matrix, `A:sort(1)` sorts each column and
`A:sort(2)` each row. For a 1-D array it can be left out.
@section sorting
*/

/* ---- Checks -------------------------------------------------------------- */

/* Raises the error for an array without an order */
static void checkOrder(lua_State *L, const char *fname, const nl_Array *a) {
  if (!nl_sortable(a->dtype))
    lnl_error(L, fname, "is not defined for complex values; A:real() and "
              "A:abs() give real ones");
}

/* The axis at argument 2 of a function along one axis, from 0. method: the
   call with "A:" before and "(" behind, for the error of a missing axis;
   hint: what to do instead of giving a further argument */
static int axisArgument(lua_State *L, const char *fname, const nl_Array *a,
                        const char *method, const char *hint) {
  const int given = !lua_isnoneornil(L, 2);
  const int axis = lnl_oneAxis(L, fname, given,
                               given ? lnl_checkInteger(L, 2) : 0, a->ndim,
                               nl_arrayShape(a), method, ")");
  int i;
  for (i = 3; i <= lua_gettop(L); i++) {
    if (!lua_isnil(L, i))
      lnl_error(L, fname, "takes only the array and the axis; %s", hint);
  }
  return axis;
}

/* ---- sort, argsort ------------------------------------------------------- */

/* sort and argsort (places != 0) of the array at argument 1 */
static int sortCall(lua_State *L, const char *fname, const char *method,
                    int places) {
  static const int args[1] = {1};
  lnl_Call call;
  const nl_Array *a;
  nl_Array *r;
  nl_ArrayStore held;
  nl_Array *const ops[1] = {&held.a};
  int64_t shape[NL_MAXDIM];
  int axis, rc;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  axis = axisArgument(L, fname, a, method, places
                      ? "A:neg():argsort(k) gives the places for the "
                        "descending order"
                      : "A:sort(k):flip(k) gives the descending order");
  checkOrder(L, fname, a);
  memcpy(shape, nl_arrayShape(a), (size_t)a->ndim * sizeof shape[0]);
  r = lnl_newArray(&call, places ? NL_INT64 : a->dtype, a->ndim, shape, 0);
  lnl_callHold(&call, 1, args, ops);
  rc = places ? nl_argsort(r, ops[0], axis, &call.lowMemory)
    : nl_sort(r, ops[0], axis, &call.lowMemory);
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* NL_ENOMEM: everything
                                                   else is checked */
    return lnl_error(L, fname, "not enough memory to sort an axis of length "
                     "%I", (LUAI_UACINT)shape[axis]);
  return 1;
}

/***
Sorts the elements along an axis, the smallest first.
The result is a new array; `A` stays as it is. NaN comes last. Equal
elements keep their order (the sort is stable), which can be seen only for
`-0.0` and `0.0`.

For the descending order turn the result round: `A:sort(1):flip(1)`, with
NaN first. To sort several arrays by one of them, or the rows of a matrix by
a column, take `argsort`.
Also available as method `A:sort(1)`.
NumPy: `np.sort(a, axis=0, kind="stable")` (without an axis the last one;
`a.sort()` sorts in place) · Fortran: –
@function sort
@tparam numlu.array A an array; not complex
@int[opt] axis the axis to go along, `1 … A.ndim`; may be left out only for
a 1-D array
@treturn numlu.array a new array of the shape and dtype of `A`
@raise an `error()` for a complex array, a missing axis of an array with two
or more axes, an axis that does not exist and a further argument
@usage local x = numlu.array{3, numlu.nan, 1, 2}
local s = x:sort()
print(s[1], s[2], s[3])               --> 1.0  2.0  3.0
local A = numlu.array{{9, 1}, {7, 4}, {8, 2}}
print(A:sort(1)(1, 1), A:sort(1)(1, 2)) --> 7.0  1.0
*/
static int l_sort(lua_State *L) {
  return sortCall(L, "numlu.sort", "A:sort(", 0);
}

/***
The places of the elements in sorted order.
Value `k` of the result is the index, from 1 on, of the element that
`A:sort(axis)` has at place `k`. So `x[p[1]]` is the smallest element of
`x`, and the second array of a measurement can be read in the order of the
first one.

NaN comes last. Equal elements keep their order (the sort is stable): the
one with the smaller index comes first.
Also available as method `A:argsort(1)`.
NumPy: `np.argsort(a, axis=0, kind="stable") + 1` (without an axis the last
one) · Fortran: –
@function argsort
@tparam numlu.array A an array; not complex
@int[opt] axis the axis to go along, `1 … A.ndim`; may be left out only for
a 1-D array
@treturn numlu.array a new int64 array of the shape of `A`
@raise an `error()` for a complex array, a missing axis of an array with two
or more axes, an axis that does not exist and a further argument
@usage local t = numlu.array{0.3, 0.1, 0.2}
local y = numlu.array{30, 10, 20}
local p = t:argsort()
print(p[1], p[2], p[3])               --> 2  3  1
print(t[p[1]], y[p[1]])               --> 0.1  10.0
*/
static int l_argsort(lua_State *L) {
  return sortCall(L, "numlu.argsort", "A:argsort(", 1);
}

/* ---- unique -------------------------------------------------------------- */

/***
The distinct elements, sorted.
The result is 1-D, whatever the shape of `A`, and has each value once. All
NaNs count as one value, which is the last element. Of `-0.0` and `0.0`,
which are equal, the first one in column order stays.

Values that come from a calculation are often not exactly equal; round them
first, for instance `A:mul(1000):round():unique()`.
Also available as method `A:unique()`.
NumPy: `np.unique(a)` · Fortran: –
@function unique
@tparam numlu.array A an array; not complex
@treturn numlu.array a new 1-D array of the dtype of `A`
@raise an `error()` for a complex array and a further argument
@usage local A = numlu.array({{3, 1}, {1, 3}}, {dtype = "int64"})
local u = A:unique()
print(#u, u[1], u[2])                 --> 2  1  3
*/
static int l_unique(lua_State *L) {
  static const char fname[] = "numlu.unique";
  static const int args[1] = {1};
  lnl_Call call;
  const nl_Array *a;
  nl_Array *all, *r;
  nl_ArrayStore held, shaped;
  nl_Array *const ops[1] = {&held.a};
  nl_ConvCtx ctx = {NULL};
  int64_t count;
  int rc;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  lnl_noArguments(L, fname, "the result is always 1-D; A(\":\", k):unique() "
                  "gives the values of column k");
  checkOrder(L, fname, a);
  count = nl_arrayCount(a);
  all = lnl_newArray(&call, a->dtype, 1, &count, 0);
  lnl_callHold(&call, 1, args, ops);
  /* the elements in column order, as in ravel */
  rc = nl_arrayView(&shaped.a, all->buffer, all->offset, all->dtype,
                    ops[0]->ndim, nl_arrayShape(ops[0]), NULL, 0);
  if (rc == NL_OK)
    rc = lnl_convertInto(&call, &shaped.a, ops[0], &ctx); /* refuses none */
  nl_arrayRelease(&shaped.a);
  lnl_callDrop(&call);
  if (rc == NL_OK)
    rc = nl_unique(all, &count, &call.lowMemory);
  if (rc != NL_OK)                              /* NL_ENOMEM */
    return lnl_error(L, fname, "not enough memory to sort %I elements",
                     (LUAI_UACINT)nl_arrayCount(all));
  if (count == nl_arrayCount(all))
    return 1;
  /* fewer: an array of that size, and the memory of all of them back */
  r = lnl_newArray(&call, all->dtype, 1, &count, 0);
  memcpy(nl_arrayData(r), nl_arrayData(all),
         (size_t)count * nl_dtype(all->dtype)->size);
  nl_arrayRelease(all);
  return 1;
}

/* ---- searchsorted -------------------------------------------------------- */

static const char *const sideValues[] = {"left", "right", NULL};

static const lnl_Option searchOpts[] = {
  {"side", LNL_OPT_STRING, sideValues},
  {NULL, 0, NULL}
};

/***
The places at which values go into a sorted array.
For a number `v` the result is the place `p`, from 1 to `#a + 1`, at which
`v` can be put in so that `a` stays sorted: all elements before `p` are
smaller than `v`, and element `p`, if there is one, is not. So `p - 1` is
the number of elements smaller than `v`. With `{side = "right"}` the place
is behind the elements equal to `v`, and `p - 1` is the number of elements up
to `v`. For an array `v` the result has the place of each of its elements.

`a` must be sorted, as `a:sort()` gives it: NaN last, and a NaN in `v` is
larger than every number. That is not checked; for another array the places
have no meaning. The search halves the array again and again, so it takes
about 20 steps for a million elements.

`a` and `v` are compared as by `lt`: int64 and float64 in float64; a storage
type only with its own dtype or with a Lua number.
Also available as method `a:searchsorted(v)`.
NumPy: `np.searchsorted(a, v, side="left") + 1` · Fortran: –
@function searchsorted
@tparam numlu.array a a sorted 1-D array; not complex
@param v a Lua number or an array (`numlu.array`) of any shape
@tparam[opt] table opts `side`: `"left"` (default) or `"right"`
@return a Lua integer for a number, otherwise a new int64 array
(`numlu.array`) of the shape of `v`
@raise an `error()` for an array `a` that is not 1-D, complex values and
dtypes that cannot be combined
@usage local a = numlu.array{10, 20, 20, 30}
print(a:searchsorted(20))             --> 2
print(a:searchsorted(20, {side = "right"})) --> 4
local edges = numlu.array{0, 1, 2}    -- in which interval is each value?
local x = numlu.array{0.5, 1.5, 1}
local k = edges:searchsorted(x, {side = "right"}):sub(1)
print(k[1], k[2], k[3])               --> 1  2  2
*/
static int l_searchsorted(lua_State *L) {
  static const char fname[] = "numlu.searchsorted";
  static const int args[2] = {1, 2};
  lnl_Call call;
  lnl_OptValue opt[1];
  lnl_Operand v;
  lnl_Element key;
  const nl_Array *a;
  nl_Array *r;
  nl_ArrayStore held1, held2;
  nl_Array *const ops[2] = {&held1.a, &held2.a};
  int64_t shape[NL_MAXDIM];
  int right, real, rc;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  lnl_checkOperand(L, 2, fname, &v);
  lnl_checkOptions(L, 3, fname, searchOpts, opt);
  right = opt[0].type != 0 && opt[0].i == 1;
  if (a->ndim != 1)
    return lnl_error(L, fname, "a sorted 1-D array is needed, got shape %s",
                     lnl_pushShape(L, a->ndim, nl_arrayShape(a)));
  checkOrder(L, fname, a);
  if (v.kind == NL_KIND_COMPLEX)
    return lnl_error(L, fname, "is not defined for complex values");
  real = nl_searchDtype(a->dtype, v.kind) == NL_FLOAT64;
  if (v.a == NULL) {                            /* fits always */
    lnl_toElement(L, 2, a->dtype == NL_FLOAT32 ? NL_FLOAT32
                  : real ? NL_FLOAT64 : NL_INT64, key.bytes);
    if (a->dtype == NL_FLOAT32) {               /* rounded, as by lt */
      float f;
      memcpy(&f, key.bytes, sizeof f);
      key.d = (double)f;
    }
    lua_pushinteger(L, (lua_Integer)nl_searchValue(a, real, key.bytes,
                                                   right));
    return 1;
  }
  lnl_checkPromote(L, fname, "", a, v.a);
  memcpy(shape, nl_arrayShape(v.a), (size_t)v.a->ndim * sizeof shape[0]);
  r = lnl_newArray(&call, NL_INT64, v.a->ndim, shape, 0);
  lnl_callHold(&call, 2, args, ops);
  rc = nl_search(r, ops[0], ops[1], right);
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* never */
    return lnl_error(L, fname, "not enough memory");
  return 1;
}

/* ---- diff ---------------------------------------------------------------- */

/***
Differences of neighbouring elements along an axis.
Value `k` is element `k + 1` minus element `k`, so the axis gets shorter by
1; an axis of length 0 or 1 gives one of length 0. The differences of bool
and int64 arrays are int64 and wrap around on overflow, as Lua's integers
do.

Storage types do not compute: an int16 array needs
`A:astype("float64"):diff(1)`.
Also available as method `A:diff(1)`.
NumPy: `np.diff(a, axis=0)` (without an axis the last one; the second
argument there is the number of repetitions; bool gives bool) · Fortran:
`A(2:) - A(:n-1)`
@function diff
@tparam numlu.array A an array; not of a storage type
@int[opt] axis the axis to go along, `1 … A.ndim`; may be left out only for
a 1-D array
@treturn numlu.array a new array: int64 for bool and int64, otherwise of the
dtype of `A`
@raise an `error()` for a storage type, a missing axis of an array with two
or more axes, an axis that does not exist and a further argument
@usage local x = numlu.array{1, 4, 9, 16}
local d = x:diff()
print(#d, d[1], d[2], d[3])           --> 3  3.0  5.0  7.0
local t = numlu.array{0, 0.5, 1, 1.5} -- the slope of x over t
print(x:diff():div(t:diff())[1])      --> 6.0
*/
static int l_diff(lua_State *L) {
  static const char fname[] = "numlu.diff";
  static const int args[1] = {1};
  lnl_Call call;
  const nl_Array *a;
  nl_Array *r;
  nl_ArrayStore held, upper, lower;
  nl_Array *const ops[1] = {&held.a};
  const nl_Array *const in[2] = {&upper.a, &lower.a};
  int64_t shape[NL_MAXDIM];
  nl_Iter it;
  int axis, dtype, result, rc;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  axis = axisArgument(L, fname, a, "A:diff(",
                      "A:diff(k):diff(k) gives the second differences");
  dtype = a->dtype;
  result = nl_kernBinaryResult[NL_BIN_SUB][dtype][dtype];
  if (result == NL_NOTYPE)
    return lnl_refuseStorage(L, fname, dtype);
  memcpy(shape, nl_arrayShape(a), (size_t)a->ndim * sizeof shape[0]);
  if (shape[axis] > 0)
    shape[axis]--;
  r = lnl_newArray(&call, result, a->ndim, shape, 0);
  if (nl_arrayCount(r) == 0)
    return 1;
  lnl_callHold(&call, 1, args, ops);
  a = ops[0];
  /* the array without its first and without its last place on the axis */
  rc = nl_arrayView(&lower.a, a->buffer, a->offset, dtype, a->ndim, shape,
                    nl_arrayStrides(a), NL_ARRAY_READONLY);
  if (rc == NL_OK) {
    rc = nl_arrayView(&upper.a, a->buffer,
                      a->offset + nl_arrayStrides(a)[axis], dtype, a->ndim,
                      shape, nl_arrayStrides(a), NL_ARRAY_READONLY);
    if (rc == NL_OK) {
      rc = nl_iterInit(&it, r, 2, in, 0, &call.lowMemory);
      if (rc == NL_OK) {
        nl_iterRuns(&it, nl_kernBinary[NL_BIN_SUB][dtype][dtype], NULL);
        nl_iterFree(&it);
      }
      nl_arrayRelease(&upper.a);
    }
    nl_arrayRelease(&lower.a);
  }
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* never: r is new, so no
                                                   copy is made */
    return lnl_error(L, fname, "not enough memory");
  return 1;
}

const luaL_Reg lnl_sortFuncs[] = {
  {"argsort", l_argsort},
  {"diff", l_diff},
  {"searchsorted", l_searchsorted},
  {"sort", l_sort},
  {"unique", l_unique},
  {NULL, NULL}
};
