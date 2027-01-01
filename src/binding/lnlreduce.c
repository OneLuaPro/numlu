/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlreduce.c - the reductions: sum, prod, mean (task red-sum; design
** sections 8, 11 and 13, #24, #26, #35, #61, #72, #92, #94, #138, #196,
** #222, #277; G107)
**
** reduce() is one call of a reduction: the axis, which is optional by
** position, the options, and the three forms of the result - a Lua value
** for the whole array or the only axis, an array with {keepdims = true} or
** along one of several axes, the array of {out = A}. The walk and the
** kernels are in the core (nlreduce.h).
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
complex128). It may share memory with the array. Where the result is a Lua
value, `out` is an error.

The storage types (int8 to uint32, float32, complex64) do not compute;
convert with `A:astype("float64")`. A NaN among the elements makes the
result NaN.
@section reductions
*/

/* ---- One call ------------------------------------------------------------ */

static const lnl_Option reduceOpts[] = {
  {"keepdims", LNL_OPT_BOOLEAN, NULL},
  {"out", LNL_OPT_ARRAY, NULL},
  {NULL, 0, NULL}
};

/* The value of the function fn (NL_RED_*) over all elements: a Lua value,
   or an array with all axes of length 1 */
static int reduceAll(lnl_Call *call, const nl_Array *a, int fn, int result,
                     int keep) {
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
  nl_reduceAll(ops[0], fn, r != NULL ? (void *)nl_arrayData(r) : &value);
  lnl_callDrop(call);
  if (r == NULL)
    lnl_pushElement(L, result, (const char *)&value);
  return 1;
}

/* The function fname(A [, axis] [, {keepdims, out}]) with the code fn:
   pushes the result. Returns 1. */
static int reduce(lua_State *L, const char *fname, int fn) {
  lnl_Call call;
  lnl_OptValue v[2];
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
  lnl_checkOptions(L, opts, fname, reduceOpts, v);
  result = nl_kernReduce[fn][a->dtype].result;
  if (result == NL_NOTYPE)
    return lnl_refuseStorage(L, fname, a->dtype);
  if (v[1].type != 0 && axis < 0)
    return lnl_error(L, fname, "option 'out' needs an axis; the result over "
                     "all elements is a Lua value");
  if (v[1].type != 0 && a->ndim == 1 && !v[0].b)
    return lnl_error(L, fname, "option 'out': along the only axis the "
                     "result is a Lua value; {keepdims = true} makes it an "
                     "array of length 1");
  if (axis < 0 || (a->ndim == 1 && !v[0].b))
    return reduceAll(&call, a, fn, result, v[0].b);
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
  rc = nl_reduceAxis(out, ops[0], axis, fn, &call.lowMemory);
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

const luaL_Reg lnl_reduceFuncs[] = {
  {"mean", l_mean},
  {"prod", l_prod},
  {"sum", l_sum},
  {NULL, NULL}
};
