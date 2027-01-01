/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlreduce.c - the reductions: sum, prod, mean (task red-sum), min, max,
** all, any, count (task red-minmax), var, std (task red-var), minloc,
** maxloc (task red-loc), and the cumulative functions cumsum and cumprod
** (task red-cum; design sections 8, 11 and 13, #24, #26, #35, #61, #72, #92,
** #94, #138, #140, #196, #216, #222, #277, #278, #279, #280, #281; G107,
** G111)
**
** reduce() is one call of a reduction: the axis, which is optional by
** position, the options, and the three forms of the result - a Lua value
** for the whole array or the only axis, an array with {keepdims = true} or
** along one of several axes, the array of {out = A}. minloc and maxloc
** return one value per axis for the whole array. cumulate() is one call of
** a cumulative function, whose result has the shape of the array. The walk
** and the kernels are in the core (nlreduce.h).
*/

/***
@module numlu
*/

#include "lnlmodule.h"

#include "lnlarray.h"
#include "lnlcall.h"
#include "lnlelem.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nlkernel.h"
#include "nlreduce.h"

/***
Reductions.
Functions that make one value of many elements (API catalog section 7),
methods as well: `A:sum(1)` is `numlu.sum(A, 1)`. These rules hold for all
of them.

Without an axis the function goes over all elements and returns a Lua
value: a number, or an lcomplex value for a complex array. With an axis
(from 1) it goes along this axis and returns an array without it, one
value for each place of the other axes: for a matrix, `A:sum(1)` gives the
sum of each column and `A:sum(2)` the sum of each row. A 1-D array has no
other axis, so `x:sum(1)` is a Lua value too.

With `{keepdims = true}` the axis stays with length 1, so that the result
fits the array it came from: `A:sub(A:mean(1, {keepdims = true}))`
subtracts from every column its mean. Without an axis, all axes of the
result have length 1.

With `{out = B}` the result goes into `B`, and the function returns `B`.
`B` has exactly the shape of the result, and its dtype takes the result
without loss of kind (int64 into float64 or complex128, float64 into
complex128; a storage type only into the same one). It may share memory with
the array. Where the result is a Lua value, `out` is an error.

The storage types (int8 to uint32, float32, complex64) do not compute;
convert with `A:astype("float64")`. `min`, `max`, `minloc`, `maxloc` and
`count` only look at the elements and take them as they are. A NaN among
the elements makes the result of `sum`, `prod`, `mean`, `var`, `std`, `min`
and `max` NaN, and `minloc` and `maxloc` give the place of the first one.
@section reductions
*/

/* ---- One call ------------------------------------------------------------ */

static const lnl_Option reduceOpts[] = {
  {"keepdims", LNL_OPT_BOOLEAN, NULL},
  {"out", LNL_OPT_ARRAY, NULL},
  {NULL, 0, NULL}
};

/* Those of var and std; the common ones keep their places */
static const lnl_Option spreadOpts[] = {
  {"keepdims", LNL_OPT_BOOLEAN, NULL},
  {"out", LNL_OPT_ARRAY, NULL},
  {"ddof", LNL_OPT_INTEGER, NULL},
  {NULL, 0, NULL}
};

/* The value of the function fn (NL_RED_*) over all elements: a Lua value,
   or an array with all axes of length 1 */
static int reduceAll(lnl_Call *call, const nl_Array *a, int fn,
                     const nl_ReduceOpts *opts, int result, int keep) {
  static const int args[1] = {1};
  lua_State *L = call->L;
  nl_ArrayStore held;
  nl_Array *const ops[1] = {&held.a};
  nl_Array *r = NULL;
  lnl_Element value;
  if (keep) {
    int64_t ones[NL_MAXDIM];
    int32_t k;
    for (k = 0; k < a->ndim; k++)
      ones[k] = 1;
    r = lnl_newArray(call, result, a->ndim, ones, 0);
  }
  lnl_callHold(call, 1, args, ops);
  nl_reduceAll(ops[0], fn, opts,
               r != NULL ? (void *)nl_arrayData(r) : &value);
  lnl_callDrop(call);
  if (r == NULL)
    lnl_pushElement(L, result, (const char *)&value);
  return 1;
}

/* The place of the element that minloc or maxloc selects among all: one
   Lua integer for each axis of a, or as many arrays with all axes of
   length 1. Returns their number. */
static int locateAll(lnl_Call *call, const nl_Array *a, int fn, int keep) {
  static const int args[1] = {1};
  lua_State *L = call->L;
  nl_ArrayStore held;
  nl_Array *const ops[1] = {&held.a};
  nl_Array *r[NL_MAXDIM];
  int64_t index[NL_MAXDIM];
  const int32_t ndim = a->ndim;
  int32_t k;
  luaL_checkstack(L, NL_MAXDIM + LUA_MINSTACK, NULL);
  if (keep) {
    int64_t ones[NL_MAXDIM];
    for (k = 0; k < ndim; k++)
      ones[k] = 1;
    for (k = 0; k < ndim; k++)
      r[k] = lnl_newArray(call, NL_INT64, ndim, ones, 0);
  }
  lnl_callHold(call, 1, args, ops);
  nl_reduceAll(ops[0], fn, NULL, index);
  lnl_callDrop(call);
  for (k = 0; k < ndim; k++)
    if (keep)
      *(int64_t *)(void *)nl_arrayData(r[k]) = index[k];
    else
      lua_pushinteger(L, (lua_Integer)index[k]);
  return (int)ndim;
}

/* Raises the error for an array a whose dtype the function fn does not
   take (API catalog section 21, read from the table of the kernels) */
static int refuse(lua_State *L, const char *fname, const nl_Array *a,
                  int fn) {
  const nl_ReduceKern *row = nl_kernReduce[fn];
  if (row[NL_FLOAT64].result == NL_NOTYPE)      /* only bool */
    return lnl_error(L, fname, "needs a bool array, got %s; A:ne(0) gives "
                     "one", nl_dtype(a->dtype)->name);
  if (row[NL_COMPLEX128].result == NL_NOTYPE
      && nl_dtype(a->dtype)->kind == NL_KIND_COMPLEX)
    return lnl_error(L, fname, "is not defined for complex values; "
                     "A:real() and A:abs() give real ones");
  return lnl_refuseStorage(L, fname, a->dtype);
}

/* Raises the error for min, max, minloc and maxloc of no elements: over the
   whole array (axis < 0) or along an axis of length 0. An array that is
   empty because of another axis gives an empty result (#196). */
static void checkElements(lua_State *L, const char *fname,
                          const nl_Array *a, int fn, int axis) {
  const int64_t n = axis < 0 ? nl_arrayCount(a) : nl_arrayShape(a)[axis];
  if (n > 0 || !nl_reduceNeedsElement(fn))
    return;
  lnl_pushShape(L, a->ndim, nl_arrayShape(a));
  if (axis < 0)
    lnl_error(L, fname, "an array of shape %s has no elements, so there is "
              "no value", lua_tostring(L, -1));
  else
    lnl_error(L, fname, "axis %d of an array of shape %s has length 0, so "
              "there is no value", axis + 1, lua_tostring(L, -1));
}

/* The function fname(A [, axis] [, {keepdims, out}]) with the code fn, for
   var and std also {ddof}: pushes the result. Returns the number of
   values, 1 but for the place among all elements. */
static int reduce(lua_State *L, const char *fname, int fn) {
  const int spread = fn == NL_RED_VAR || fn == NL_RED_STD;
  nl_ReduceOpts how = {1};                      /* ddof */
  lnl_Call call;
  lnl_OptValue v[3];
  const nl_Array *a;
  nl_ArrayStore held1, held2;
  nl_Array *const ops[2] = {&held1.a, &held2.a};
  int64_t shape[NL_MAXDIM];
  int32_t ndim = 0, k;
  int args[2] = {1, 0}, axis = -1, opts = 3, result, rc;
  const nl_Array *out;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  if (lua_type(L, 2) == LUA_TTABLE) {           /* the axis left out */
    opts = 2;
    luaL_argcheck(L, lua_isnoneornil(L, 3), 3,
                  "nothing follows the options table");
  } else if (lua_type(L, 2) == LUA_TNUMBER) {
    axis = lnl_checkAxis(L, fname, lnl_checkInteger(L, 2), a->ndim);
  } else if (!lua_isnoneornil(L, 2)) {
    return luaL_typeerror(L, 2, "axis or options table");
  }
  lnl_checkOptions(L, opts, fname, spread ? spreadOpts : reduceOpts, v);
  if (spread && v[2].type != 0) {
    how.ddof = (int64_t)v[2].i;
    if (how.ddof < 0)
      return lnl_error(L, fname, "option 'ddof' must be >= 0, got %I",
                       (LUAI_UACINT)v[2].i);
  }
  result = nl_kernReduce[fn][a->dtype].result;
  if (result == NL_NOTYPE)
    return refuse(L, fname, a, fn);
  if (v[1].type != 0 && axis < 0)
    return lnl_error(L, fname, "option 'out' needs an axis; the result over "
                     "all elements is a Lua value");
  if (v[1].type != 0 && a->ndim == 1 && !v[0].b)
    return lnl_error(L, fname, "option 'out': along the only axis the "
                     "result is a Lua value; {keepdims = true} makes it an "
                     "array of length 1");
  checkElements(L, fname, a, fn, axis);
  if (axis < 0 && nl_reduceLocates(fn))
    return locateAll(&call, a, fn, v[0].b);
  if (axis < 0 || (a->ndim == 1 && !v[0].b))
    return reduceAll(&call, a, fn, &how, result, v[0].b);
  for (k = 0; k < a->ndim; k++)
    if (k != axis)
      shape[ndim++] = nl_arrayShape(a)[k];
    else if (v[0].b)
      shape[ndim++] = 1;
  if (v[1].type != 0) {
    args[1] = lnl_checkOut(L, fname, opts, result, ndim, shape);
    lnl_callHold(&call, 2, args, ops);
    out = ops[1];
  } else {
    out = lnl_newArray(&call, result, ndim, shape, 0);
    lnl_callHold(&call, 1, args, ops);
  }
  rc = nl_reduceAxis(out, ops[0], axis, fn, &how, &call.lowMemory);
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* NL_ENOMEM: everything
                                                   else is checked */
    return lnl_error(L, fname, "not enough memory for a temporary array of "
                     "the size of option 'out', which shares memory with "
                     "the array");
  return 1;                                     /* the new array or the one
                                                   of out is on top */
}

/* ---- The functions ------------------------------------------------------- */

/***
Sum of the elements.
The sum of int64 and bool arrays is int64 (`true` counts as 1, so
`M:sum()` is the number of true elements) and wraps around on overflow, as
Lua's integers do. Floating-point sums are pairwise: the rounding error
grows with the logarithm of the number of elements, not with the number
itself, along every axis and for every layout of the array. The sum of no
elements is 0.
Also available as method `A:sum(1)`.
NumPy: `np.sum(a, axis=0)` (along an axis that is not contiguous it adds
one element after the other) · Fortran: `sum(A, dim=1)`
@function sum
@tparam numlu.array A an array; not of a storage type
@int[opt] axis the axis to go along, `1 … A.ndim`; without it all elements
@tparam[opt] table opts `keepdims` (default `false`), `out`
@return a Lua value, or an array (`numlu.array`): int64 for bool and int64,
otherwise of the dtype of `A`
@raise an `error()` for a storage type, an axis that does not exist and an
`out` that does not fit
@usage local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
print(A:sum())                        --> 21.0
local S = A:sum(1)
print(S[1], S[2], S[3])               --> 5.0  7.0  9.0
print(A:sum(2, {keepdims = true}).shape[1])  --> 2
*/
static int l_sum(lua_State *L) {
  return reduce(L, "numlu.sum", NL_RED_SUM);
}

/***
Product of the elements.
The product of int64 and bool arrays is int64 and wraps around on
overflow, as Lua's integers do. The elements are multiplied one after the
other. The product of no elements is 1.
Also available as method `A:prod(1)`.
NumPy: `np.prod(a, axis=0)` · Fortran: `product(A, dim=1)`
@function prod
@tparam numlu.array A an array; not of a storage type
@int[opt] axis the axis to go along, `1 … A.ndim`; without it all elements
@tparam[opt] table opts `keepdims` (default `false`), `out`
@return a Lua value, or an array (`numlu.array`): int64 for bool and int64,
otherwise of the dtype of `A`
@raise an `error()` for a storage type, an axis that does not exist and an
`out` that does not fit
@usage local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
print(A:prod())                       --> 720.0
print(A:prod(1)[3])                   --> 18.0
*/
static int l_prod(lua_State *L) {
  return reduce(L, "numlu.prod", NL_RED_PROD);
}

/***
Arithmetic mean of the elements.
The pairwise sum, as `sum` computes it, divided by the number of elements.
bool and int64 arrays are added in float64, not in int64, so the mean of
large integers does not wrap around; the mean of a bool array is the
share of true elements. The mean of no elements is NaN.
Also available as method `A:mean(1)`.
NumPy: `np.mean(a, axis=0)` (with a warning for no elements) · Fortran:
`sum(A, dim=1) / size(A, 1)`
@function mean
@tparam numlu.array A an array; not of a storage type
@int[opt] axis the axis to go along, `1 … A.ndim`; without it all elements
@tparam[opt] table opts `keepdims` (default `false`), `out`
@return a Lua value, or an array (`numlu.array`): complex128 for a complex
array, otherwise float64
@raise an `error()` for a storage type, an axis that does not exist and an
`out` that does not fit
@usage local A = numlu.array{{1, 2}, {3, 6}}
print(A:mean())                       --> 3.0
local C = A:sub(A:mean(1, {keepdims = true}))
print(C(1, 1), C(2, 1))               --> -1.0  1.0
*/
static int l_mean(lua_State *L) {
  return reduce(L, "numlu.mean", NL_RED_MEAN);
}

/***
Variance of the elements.
The sum of the squared distances from the mean, divided by N − 1, where N
is the number of elements: the estimate from a sample, as in MATLAB.
`{ddof = 0}` divides by N, as NumPy does without an option; `ddof` is the
number that is subtracted from N.

Both sums are pairwise, as for `sum`, and bool and int64 arrays are added
in float64. For a complex array the distance is the absolute value of the
difference, so the variance is real. An infinite element makes it NaN, and
so do too few elements: with N − `ddof` at 0 or below there is no value, so
the variance of a single element is NaN.

float64 holds about 16 digits. Integers beyond 2^53, such as time stamps in
nanoseconds, are rounded before they are added; subtract the first one in
int64 before: `t:sub(t[1]):var()`.
Also available as method `A:var(1)`.
NumPy: `np.var(a, axis=0, ddof=1)` (`ddof` is 0 by default) · Fortran:
`sum((A - sum(A) / size(A))**2) / (size(A) - 1)`
@function var
@tparam numlu.array A an array; not of a storage type
@int[opt] axis the axis to go along, `1 … A.ndim`; without it all elements
@tparam[opt] table opts `ddof`, an integer from 0 on (default 1),
`keepdims` (default `false`), `out`
@return a Lua number, or an array (`numlu.array`) of dtype float64, also
for a complex array
@raise an `error()` for a storage type, an axis that does not exist, a
negative `ddof` and an `out` that does not fit
@usage local A = numlu.array{{1, 2}, {3, 6}}
local S = A:var(1)                    -- of each column
print(S[1], S[2])                     --> 2.0  8.0
print(A:var(1, {ddof = 0})[1])        --> 1.0
*/
static int l_var(lua_State *L) {
  return reduce(L, "numlu.var", NL_RED_VAR);
}

/***
Standard deviation of the elements.
The square root of the variance, with the rules and options of `var`: by
default the sum of the squared distances is divided by N − 1.
Also available as method `A:std(1)`.
NumPy: `np.std(a, axis=0, ddof=1)` (`ddof` is 0 by default) · Fortran:
`sqrt(sum((A - sum(A) / size(A))**2) / (size(A) - 1))`
@function std
@tparam numlu.array A an array; not of a storage type
@int[opt] axis the axis to go along, `1 … A.ndim`; without it all elements
@tparam[opt] table opts `ddof`, an integer from 0 on (default 1),
`keepdims` (default `false`), `out`
@return a Lua number, or an array (`numlu.array`) of dtype float64, also
for a complex array
@raise an `error()` for a storage type, an axis that does not exist, a
negative `ddof` and an `out` that does not fit
@usage local A = numlu.array{{1, 2}, {5, 2}, {3, 8}}
print(A:std(1)[1])                    --> 2.0
local m = A:mean(1, {keepdims = true})
local Z = A:sub(m):div(A:std(1, {keepdims = true})) -- z-scores
print(Z(1, 1), Z(2, 1), Z(3, 1))      --> -1.0  1.0  0.0
*/
static int l_std(lua_State *L) {
  return reduce(L, "numlu.std", NL_RED_STD);
}

/***
The smallest element.
The result has the dtype of the array, also a storage type: without an axis
it is a Lua integer for an integer array and a Boolean for a bool array,
where false is smaller than true. If an element is NaN, the result is NaN.
`-0.0` and `0.0` are equal; of equal elements the first one is the result.

No elements have no smallest one: an empty array is an error, and with an
axis, this axis of length 0 is one. An array that is empty only along
another axis gives an empty array.

The place of the smallest element is `minloc`; the smaller element of each
pair of two arrays is `minimum`.
Also available as method `A:min(1)`.
NumPy: `np.min(a, axis=0)` · Fortran: `minval(A, dim=1)`
@function min
@tparam numlu.array A an array; not complex
@int[opt] axis the axis to go along, `1 … A.ndim`; without it all elements
@tparam[opt] table opts `keepdims` (default `false`), `out`
@return a Lua value, or an array (`numlu.array`) of the dtype of `A`
@raise an `error()` for a complex array, no elements, an axis that does not
exist and an `out` that does not fit
@usage local A = numlu.array{{4, 1, 3}, {2, 5, 6}}
print(A:min())                        --> 1.0
local S = A:min(1)                    -- of each column
print(S[1], S[2], S[3])               --> 2.0  1.0  3.0
*/
static int l_min(lua_State *L) {
  return reduce(L, "numlu.min", NL_RED_MIN);
}

/***
The largest element.
The rules are those of `min`: the dtype of the array, also a storage type,
NaN if an element is NaN, the first of equal elements, and an error where
there are no elements. So clipped raw data show without a conversion:
`raw:max() == 32767` for an int16 array.

The place of the largest element is `maxloc`; the larger element of each
pair of two arrays is `maximum`.
Also available as method `A:max(1)`.
NumPy: `np.max(a, axis=0)` · Fortran: `maxval(A, dim=1)`
@function max
@tparam numlu.array A an array; not complex
@int[opt] axis the axis to go along, `1 … A.ndim`; without it all elements
@tparam[opt] table opts `keepdims` (default `false`), `out`
@return a Lua value, or an array (`numlu.array`) of the dtype of `A`
@raise an `error()` for a complex array, no elements, an axis that does not
exist and an `out` that does not fit
@usage local A = numlu.array{{4, 1, 3}, {2, 5, 6}}
print(A:max())                        --> 6.0
print(A:max(2)[1])                    --> 4.0
local N = A:div(A:max(1, {keepdims = true})) -- the largest of a column is 1
print(N(1, 1), N(2, 1))               --> 1.0  0.5
*/
static int l_max(lua_State *L) {
  return reduce(L, "numlu.max", NL_RED_MAX);
}

/***
The place of the smallest element.
All indices count from 1. Without an axis the function returns one index
for each axis of the array: one for a 1-D array, `i, j` for a matrix, so
that `A(A:minloc())` is the smallest element. With an axis it returns an
int64 array with the index along this axis, for a matrix and axis 1 the row
of the smallest element of each column.

Of equal elements the first one counts, and `-0.0` and `0.0` are equal; if
an element is NaN, the place is that of the first NaN. First means: with
the smallest index along the axis, or, without an axis, the first one in
column order (the index of the first axis runs fastest), however the array
lies in memory.

Storage types are taken as they are. No elements are an error, as for
`min`. Without an axis, `{keepdims = true}` returns one array for each axis
of the array, each with all axes of length 1.
Also available as method `A:minloc(1)`.
NumPy: `np.argmin(a, axis=0) + 1`, without an axis
`np.unravel_index(np.argmin(a), a.shape)` (from 0, and the first one in row
order) · Fortran: `minloc(A)`, `minloc(A, dim=1)`
@function minloc
@tparam numlu.array A an array; not complex
@int[opt] axis the axis to go along, `1 … A.ndim`; without it all elements
@tparam[opt] table opts `keepdims` (default `false`), `out`
@return a Lua integer for each axis of `A`; with an axis an int64 array
(`numlu.array`), for a 1-D array a Lua integer
@raise an `error()` for a complex array, no elements, an axis that does not
exist and an `out` that does not fit
@usage local A = numlu.array{{4, 1, 3}, {2, 5, 6}}
print(A:minloc())                     --> 1  2
local R = A:minloc(1)                 -- the row in each column
print(R[1], R[2], R[3])               --> 2  1  1
*/
static int l_minloc(lua_State *L) {
  return reduce(L, "numlu.minloc", NL_RED_MINLOC);
}

/***
The place of the largest element.
The rules are those of `minloc`: indices from 1 on, one for each axis
without an axis, the first of equal elements in column order, and the first
NaN if there is one. `A:abs():maxloc()` is the place of the largest
deviation from 0.
Also available as method `A:maxloc(1)`.
NumPy: `np.argmax(a, axis=0) + 1`, without an axis
`np.unravel_index(np.argmax(a), a.shape)` (from 0, and the first one in row
order) · Fortran: `maxloc(A)`, `maxloc(A, dim=1)`
@function maxloc
@tparam numlu.array A an array; not complex
@int[opt] axis the axis to go along, `1 … A.ndim`; without it all elements
@tparam[opt] table opts `keepdims` (default `false`), `out`
@return a Lua integer for each axis of `A`; with an axis an int64 array
(`numlu.array`), for a 1-D array a Lua integer
@raise an `error()` for a complex array, no elements, an axis that does not
exist and an `out` that does not fit
@usage local A = numlu.array{{4, 1, 3}, {2, 5, 6}}
local i, j = A:maxloc()
print(i, j, A(i, j))                  --> 2  3  6.0
local t = numlu.linspace(0, 1, 5)     -- when is the signal largest?
local x = numlu.array{0, 2, 7, 3, 1}
print(t[x:maxloc()])                  --> 0.5
*/
static int l_maxloc(lua_State *L) {
  return reduce(L, "numlu.maxloc", NL_RED_MAXLOC);
}

/***
Whether all elements are true.
Only for bool arrays, as the comparisons give them; numbers are an error,
because `if A:all() then` on numbers is nearly always a forgotten
comparison: `A:ne(0):all()` tests for elements that are not 0. Without an
axis the result is a Boolean. For no elements it is true.
Also available as method `M:all(1)`.
NumPy: `np.all(m, axis=0)` (numbers too) · Fortran: `all(M, dim=1)`
@function all
@tparam numlu.array M an array; of dtype bool
@int[opt] axis the axis to go along, `1 … M.ndim`; without it all elements
@tparam[opt] table opts `keepdims` (default `false`), `out`
@return a Boolean, or a bool array (`numlu.array`)
@raise an `error()` for an array that is not bool, an axis that does not
exist and an `out` that does not fit
@usage local A = numlu.array{{1, 2}, {-3, 4}}
if A:gt(-5):all() then print("all above -5") end --> all above -5
local S = A:gt(0):all(1)              -- of each column
print(S[1], S[2])                     --> false  true
*/
static int l_all(lua_State *L) {
  return reduce(L, "numlu.all", NL_RED_ALL);
}

/***
Whether at least one element is true.
Only for bool arrays, as `all`. Without an axis the result is a Boolean.
For no elements it is false.
Also available as method `M:any(1)`.
NumPy: `np.any(m, axis=0)` (numbers too) · Fortran: `any(M, dim=1)`
@function any
@tparam numlu.array M an array; of dtype bool
@int[opt] axis the axis to go along, `1 … M.ndim`; without it all elements
@tparam[opt] table opts `keepdims` (default `false`), `out`
@return a Boolean, or a bool array (`numlu.array`)
@raise an `error()` for an array that is not bool, an axis that does not
exist and an `out` that does not fit
@usage local A = numlu.array{1, 0/0, 3}
print(A:isnan():any())                --> true
*/
static int l_any(lua_State *L) {
  return reduce(L, "numlu.any", NL_RED_ANY);
}

/***
Number of elements that are true or not 0.
For a bool array it counts the true elements, for numbers of every dtype,
storage types and complex ones too, those that are not 0. NaN is not 0 and
counts; `-0.0` is 0. The count of no elements is 0.
Also available as method `A:count(1)`.
NumPy: `np.count_nonzero(a, axis=0)` · Fortran: `count(M, dim=1)`
@function count
@tparam numlu.array A an array; of any dtype
@int[opt] axis the axis to go along, `1 … A.ndim`; without it all elements
@tparam[opt] table opts `keepdims` (default `false`), `out`
@return a Lua integer, or an int64 array (`numlu.array`)
@raise an `error()` for an axis that does not exist and an `out` that does
not fit
@usage local A = numlu.array{{1, 0, 3}, {0, 0, 6}}
print(A:count())                      --> 3
print(A:gt(2):count())                --> 2
print(A:count(1)[2])                  --> 0
*/
static int l_count(lua_State *L) {
  return reduce(L, "numlu.count", NL_RED_COUNT);
}

/***
Cumulative functions.
Functions that go along one axis and keep every value on the way, methods as
well: `A:cumsum(1)` is `numlu.cumsum(A, 1)`. The result has the shape of the
array.

An array with two or more axes needs the axis (from 1): for a matrix,
`A:cumsum(1)` runs down each column and `A:cumsum(2)` along each row. For a
1-D array it can be left out.

With `{out = B}` the result goes into `B`, and the function returns `B`.
`B` has exactly the shape of the array, and its dtype takes the result
without loss of kind (int64 into float64 or complex128, float64 into
complex128). It may share memory with the array or be the array itself:
`A:cumsum(1, {out = A})` needs no further memory.
@section cumulative
*/

static const lnl_Option cumOpts[] = {
  {"out", LNL_OPT_ARRAY, NULL},
  {NULL, 0, NULL}
};

/* The function fname(A [, axis] [, {out}]) with the code fn (NL_CUM_*);
   method: its name with "A:" before and "(" behind, for the error of a
   missing axis. Pushes the result and returns 1. */
static int cumulate(lua_State *L, const char *fname, const char *method,
                    int fn) {
  lnl_Call call;
  lnl_OptValue v[1];
  const nl_Array *a, *out;
  nl_ArrayStore held1, held2;
  nl_Array *const ops[2] = {&held1.a, &held2.a};
  int64_t shape[NL_MAXDIM];
  int args[2] = {1, 0}, opts = 3, given = 0, axis, result, rc;
  lua_Integer number = 0;
  int32_t ndim, k;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  if (lua_type(L, 2) == LUA_TTABLE) {           /* the axis left out */
    opts = 2;
    luaL_argcheck(L, lua_isnoneornil(L, 3), 3,
                  "nothing follows the options table");
  } else if (lua_type(L, 2) == LUA_TNUMBER) {
    given = 1;
    number = lnl_checkInteger(L, 2);
  } else if (!lua_isnoneornil(L, 2)) {
    return luaL_typeerror(L, 2, "axis or options table");
  }
  ndim = a->ndim;
  for (k = 0; k < ndim; k++)
    shape[k] = nl_arrayShape(a)[k];
  axis = lnl_oneAxis(L, fname, given, number, ndim, shape, method, ")");
  lnl_checkOptions(L, opts, fname, cumOpts, v);
  result = nl_kernCum[fn][a->dtype].result;
  if (result == NL_NOTYPE)
    return lnl_refuseStorage(L, fname, a->dtype);
  if (v[0].type != 0) {
    args[1] = lnl_checkOut(L, fname, opts, result, ndim, shape);
    lnl_callHold(&call, 2, args, ops);
    out = ops[1];
  } else {
    out = lnl_newArray(&call, result, ndim, shape, 0);
    lnl_callHold(&call, 1, args, ops);
  }
  rc = nl_cumulate(out, ops[0], axis, fn, &call.lowMemory);
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* NL_ENOMEM, as in
                                                   reduce() */
    return lnl_error(L, fname, "not enough memory for a temporary array of "
                     "the size of option 'out', which shares memory with "
                     "the array");
  return 1;
}

/***
Cumulative sum.
Value `k` along the axis is the sum of the elements 1 to `k`. The result of
int64 and bool arrays is int64 (`M:cumsum()` counts the true elements so far)
and wraps around on overflow, as Lua's integers do.

The elements are added one after the other, as NumPy does, because every
value on the way is part of the result. So the rounding error grows with the
number of elements, and the last value can differ from `sum`, which adds
pairwise, in the last digits. After a NaN all values are NaN.
Also available as method `A:cumsum(1)`.
NumPy: `np.cumsum(a, axis=0)` (without an axis it flattens the array) ·
Fortran: a loop, `S(k) = S(k-1) + A(k)`
@function cumsum
@tparam numlu.array A an array; not of a storage type
@int[opt] axis the axis to go along, `1 … A.ndim`; may be left out only for
a 1-D array
@tparam[opt] table opts `out`
@treturn numlu.array an array of the shape of `A`: int64 for bool and int64,
otherwise of the dtype of `A`
@raise an `error()` for a storage type, a missing axis of an array with two
or more axes, an axis that does not exist and an `out` that does not fit
@usage local x = numlu.array{1, 2, 3, 4}
print(x:cumsum()[4])                  --> 10.0
local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
local S = A:cumsum(1)                 -- down each column
print(S(2, 1), S(2, 2), S(2, 3))      --> 5.0  7.0  9.0
print(A:cumsum(2)(1, 3))              --> 6.0
*/
static int l_cumsum(lua_State *L) {
  return cumulate(L, "numlu.cumsum", "A:cumsum(", NL_CUM_SUM);
}

/***
Cumulative product.
Value `k` along the axis is the product of the elements 1 to `k`, multiplied
one after the other; the last value is that of `prod`. The result of int64
and bool arrays is int64 and wraps around on overflow, as Lua's integers do.
Also available as method `A:cumprod(1)`.
NumPy: `np.cumprod(a, axis=0)` (without an axis it flattens the array) ·
Fortran: a loop, `P(k) = P(k-1) * A(k)`
@function cumprod
@tparam numlu.array A an array; not of a storage type
@int[opt] axis the axis to go along, `1 … A.ndim`; may be left out only for
a 1-D array
@tparam[opt] table opts `out`
@treturn numlu.array an array of the shape of `A`: int64 for bool and int64,
otherwise of the dtype of `A`
@raise an `error()` for a storage type, a missing axis of an array with two
or more axes, an axis that does not exist and an `out` that does not fit
@usage local P = numlu.seq(1, 5):cumprod() -- the factorials
print(P[3], P[5])                     --> 6.0  120.0
*/
static int l_cumprod(lua_State *L) {
  return cumulate(L, "numlu.cumprod", "A:cumprod(", NL_CUM_PROD);
}

const luaL_Reg lnl_reduceFuncs[] = {
  {"all", l_all},
  {"any", l_any},
  {"count", l_count},
  {"cumprod", l_cumprod},
  {"cumsum", l_cumsum},
  {"max", l_max},
  {"maxloc", l_maxloc},
  {"mean", l_mean},
  {"min", l_min},
  {"minloc", l_minloc},
  {"prod", l_prod},
  {"std", l_std},
  {"sum", l_sum},
  {"var", l_var},
  {NULL, NULL}
};
