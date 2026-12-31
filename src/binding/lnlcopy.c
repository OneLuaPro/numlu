/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlcopy.c - copies of an array in another layout, dtype or shape and as
** Lua tables, and the questions about its layout: copy, astype, ravel,
** totable, isfortran, iscontiguous (task api-copy; design sections 5 to 8,
** #33, #34, #61, #78, #151, #164, #173, #179, #205, #240, #242, #263; G93)
**
** copy, astype and ravel make a new array and walk it with the kernels
** nl_kernConvert (nlkernel.h). astype is the only function whose kernels
** may refuse an element. totable allocates through Lua while it reads the
** elements, so it reads them through a view of its own that no script can
** release.
**
** The functions are fields of the module table and, as the same C
** functions, methods of the arrays (lnl_arrayMeta).
*/

/***
@module numlu
*/

#include "lnlmodule.h"

#include <limits.h>
#include <math.h>
#include <string.h>

#include "lnlarray.h"
#include "lnlcall.h"
#include "lnlindex.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlkernel.h"

/***
Copies and conversions.
Functions that return the elements of an array in memory of their own, in
another dtype or as Lua tables, and two questions about the memory layout
(API catalog section 3). `copy`, `astype` and `ravel` always copy, whatever
the layout and the dtype of their argument; the result can be written, also
if the argument is read-only.
@section copies
*/

/* Writes the elements of from into to, a new array or a view of one, of
   the same shape; the pair of dtypes has a kernel. Returns the status of
   nl_iterInit, which is NL_OK: memory of its own shares nothing, so no
   copy of the source is needed. */
static int convertAll(lnl_Call *call, const nl_Array *to,
                      const nl_Array *from, nl_ConvCtx *ctx) {
  nl_Iter it;
  int rc = nl_iterInit(&it, to, 1, &from, 0, &call->lowMemory);
  if (rc == NL_OK) {
    nl_iterRuns(&it, nl_kernConvert[from->dtype][to->dtype], ctx);
    nl_iterFree(&it);
  }
  return rc;
}

/* ---- copy --------------------------------------------------------------- */

/***
Copies an array into new memory.
Shape, dtype and elements are those of `A`. The copy lies in column order
without gaps, whatever the layout of `A` is, so `A:copy():isfortran()` is
always true: a transposed array or a row can be reshaped after `copy`, and
`numlu.lapack` takes it.

`{order = "C"}` lays the copy out in row order, for a C library that wants
its matrices so. It is the same array for every numlu function, `A[k]`
still counts down the columns; only the memory differs.
Also available as method `A:copy()`.
NumPy: `a.copy(order="F")` (without `order` row order) · Fortran: `B = A`
@function copy
@param A an array (`numlu.array`)
@tparam[opt] table opts `order`: `"F"` (default) for column order, `"C"`
for row order
@return a new array (`numlu.array`)
@raise an `error()` for another `order`
@usage local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
local B = A(1, ":"):copy()   -- row 1 in memory of its own
B[1] = 100
print(A(1, 1), B(1))         --> 1.0  100.0
print(A:transpose():copy():reshape(6)[2]) --> 2.0
*/
static int l_copy(lua_State *L) {
  static const char fname[] = "numlu.copy";
  static const char *const orders[] = {"F", "C", NULL};
  static const lnl_Option opts[] = {
    {"order", LNL_OPT_STRING, orders},
    {NULL, 0, NULL}
  };
  static const int args[1] = {1};
  lnl_Call call;
  lnl_OptValue order;
  const nl_Array *a;
  nl_Array *r;
  nl_ArrayStore held;
  nl_Array *const ops[1] = {&held.a};
  nl_ConvCtx ctx = {NULL};
  int rc;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  lnl_checkOptions(L, 2, fname, opts, &order);
  r = lnl_newArray(&call, a->dtype, a->ndim, nl_arrayShape(a), 0);
  if (order.type != 0 && order.i == 1)
    nl_arrayRowOrder(r);
  lnl_callHold(&call, 1, args, ops);
  rc = convertAll(&call, r, ops[0], &ctx);      /* refuses no element */
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* never */
    return lnl_error(L, fname, "not enough memory");
  return 1;
}

/* ---- astype ------------------------------------------------------------- */

/* Finds the first element of a in column order that the conversion to the
   dtype refuses; the walk of the iterator has another order. Stores its
   indices (from 1) and the element. Returns 0 if there is none any more,
   because another lane wrote into a meanwhile. */
static int findRefused(const nl_Array *a, int to, int64_t *idx,
                       lnl_Element *e) {
  static const int64_t still[2] = {0, 0};
  const nl_IterRunFn kern = nl_kernConvert[a->dtype][to];
  const int64_t *shape = nl_arrayShape(a), *strides = nl_arrayStrides(a);
  int64_t count = nl_arrayCount(a), offset = 0, i;
  size_t size = nl_dtype(a->dtype)->size;
  lnl_Element out;
  int32_t k;
  for (k = 0; k < a->ndim; k++)
    idx[k] = 1;
  for (i = 0; i < count; i++) {
    nl_ConvCtx ctx = {NULL};
    char *p[2];
    memcpy(e->bytes, nl_arrayData(a) + offset, size);
    p[0] = (char *)out.bytes;
    p[1] = (char *)e->bytes;
    kern(&ctx, 1, p, still);
    if (ctx.bad != NULL)
      return 1;
    for (k = 0; k < a->ndim; k++) {             /* the next element */
      if (idx[k] < shape[k]) {
        idx[k]++;
        offset += strides[k];
        break;
      }
      offset -= (shape[k] - 1) * strides[k];
      idx[k] = 1;
    }
  }
  return 0;
}

/* Raises the error for the element that findRefused found */
static int refused(lua_State *L, const char *fname, const nl_DType *from,
                   int to, int32_t ndim, const int64_t *idx,
                   const lnl_Element *e) {
  int value, code = LNL_ELEM_RANGE;
  luaL_checkstack(L, LUA_MINSTACK, NULL);
  lnl_pushElement(L, from->code, (const char *)e->bytes);
  value = lua_gettop(L);
  if (from->kind == NL_KIND_FLOAT
      && !isfinite((double)lua_tonumber(L, value)))
    code = LNL_ELEM_FRACTION;                   /* "nan, which has no
                                                   integer
                                                   representation" */
  return lnl_elementError(L, fname, code, value, to,
                          lnl_pushPlace(L, ndim, idx));
}

/***
Converts the elements into another dtype.
The result is a new array in column order, also if `A` has the dtype
already. This is the only function that brings a storage type (int8 to
uint32, float32, complex64) together with another dtype.

- Into an integer dtype a float is cut off towards zero (`2.9` and `-2.9`
  give 2 and -2). NaN, an infinity and a value outside the range of the
  dtype are an error that names the first such element.
- Into float32 and complex64 values are rounded; a finite value beyond the
  range of float32 becomes an infinity. Into float64 only int64 values
  above 2^53 are rounded.
- Into bool every value but 0 gives `true`, NaN too; a bool array gives 0
  and 1.
- A real value gets the imaginary part 0. A complex array becomes complex
  only: take `A:real()`, `A:imag()` or `A:abs()`, or `A:ne(0)` for bool.

Also available as method `A:astype(dtype)`.
NumPy: `a.astype(dtype)` (it wraps integers around, gives any value for NaN
and drops imaginary parts with a warning) · Fortran: `int(A, int16)`,
`real(A, real64)`
@function astype
@param A an array (`numlu.array`)
@tparam string dtype the name of a dtype, e.g. `"int16"`
@return a new array (`numlu.array`) of the shape of `A`
@raise an `error()` for an unknown dtype, a complex array and a dtype that
is not complex, an element that the integer dtype cannot hold, and further
arguments
@usage local A = numlu.array{1.7, -1.7, 300}
print(A:astype("int16")[2])            --> -1
print(pcall(A.astype, A, "uint8"))
--> false  numlu.astype: A(2) is -1.7, outside the range of uint8
*/
static int l_astype(lua_State *L) {
  static const char fname[] = "numlu.astype";
  static const int args[1] = {1};
  lnl_Call call;
  const nl_Array *a;
  nl_Array *r;
  const nl_DType *from;
  nl_ArrayStore held;
  nl_Array *const ops[1] = {&held.a};
  nl_ConvCtx ctx = {NULL};
  lnl_Element e;
  int64_t idx[NL_MAXDIM];
  const char *name;
  size_t len;
  int to, rc, found = 0;
  int32_t ndim;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  if (lua_type(L, 2) != LUA_TSTRING)
    return luaL_typeerror(L, 2, "dtype name");
  name = lua_tolstring(L, 2, &len);
  to = lnl_checkDtype(L, fname, name, len);
  if (lua_gettop(L) > 3 || !lua_isnoneornil(L, 3))
    return lnl_error(L, fname, "takes no argument besides the dtype; the "
                     "values are always checked and always copied");
  from = nl_dtype(a->dtype);
  if (nl_kernConvert[from->code][to] == NULL)   /* complex to real */
    return lnl_error(L, fname, "dtype %s does not go into %s; use %s",
                     from->name, nl_dtype(to)->name,
                     to == NL_BOOL ? "A:ne(0)" : "A:real() or A:abs()");
  ndim = a->ndim;
  r = lnl_newArray(&call, to, ndim, nl_arrayShape(a), 0);
  lnl_callHold(&call, 1, args, ops);
  rc = convertAll(&call, r, ops[0], &ctx);
  if (ctx.bad != NULL) {
    nl_arrayRelease(r);                         /* no script has seen it */
    found = findRefused(ops[0], to, idx, &e);
  }
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* never */
    return lnl_error(L, fname, "not enough memory");
  if (found)
    return refused(L, fname, from, to, ndim, idx, &e);
  if (ctx.bad != NULL)
    return lnl_error(L, fname, "an element had no value in %s and was "
                     "changed during the conversion, by another lane",
                     nl_dtype(to)->name);
  return 1;
}

/* ---- ravel -------------------------------------------------------------- */

/***
Copies the elements into a 1-D array.
They come in column order, the order of `A[k]`: `A:ravel()[k]` is `A[k]`.
The rows of a matrix one after the other are `A:transpose():ravel()`. Where
no copy is needed, `A:reshape(#A)` is a view of an array that is contiguous
in column order.
Also available as method `A:ravel()`.
NumPy: `a.flatten(order="F")` (`np.ravel` counts by rows and returns a view
where it can) · Fortran: `reshape(A, [size(A)])`, `pack(A, .true.)`
@function ravel
@param A an array (`numlu.array`)
@return a new 1-D array (`numlu.array`)
@raise an `error()` for further arguments
@usage local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
print(A:ravel()[2], A:transpose():ravel()[2]) --> 4.0  2.0
*/
static int l_ravel(lua_State *L) {
  static const char fname[] = "numlu.ravel";
  static const int args[1] = {1};
  lnl_Call call;
  const nl_Array *a;
  nl_Array *r;
  nl_ArrayStore held, shaped;
  nl_Array *const ops[1] = {&held.a};
  nl_ConvCtx ctx = {NULL};
  int64_t count;
  int rc;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  lnl_noArguments(L, fname, "the elements come in column order; "
                  "A:transpose():ravel() gives a matrix row by row");
  count = nl_arrayCount(a);
  r = lnl_newArray(&call, a->dtype, 1, &count, 0);
  lnl_callHold(&call, 1, args, ops);
  /* the result with the shape of the array, in column order */
  rc = nl_arrayView(&shaped.a, r->buffer, r->offset, r->dtype, ops[0]->ndim,
                    nl_arrayShape(ops[0]), NULL, 0);
  if (rc == NL_OK)
    rc = convertAll(&call, &shaped.a, ops[0], &ctx);  /* refuses none */
  nl_arrayRelease(&shaped.a);
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* never */
    return lnl_error(L, fname, "not enough memory");
  return 1;
}

/* ---- totable ------------------------------------------------------------ */

/* Pushes the table of the elements of v along axis and the axes behind it;
   offset is the byte offset of its first element from element 1. The
   offsets of an array without elements are used for nothing. */
static void pushLevel(lua_State *L, const nl_Array *v, int32_t axis,
                      int64_t offset) {
  int64_t n = nl_arrayShape(v)[axis], stride = nl_arrayStrides(v)[axis], i;
  lua_createtable(L, n < INT_MAX ? (int)n : INT_MAX, 0);
  for (i = 0; i < n; i++) {
    if (axis + 1 < v->ndim)
      pushLevel(L, v, axis + 1, offset);
    else
      lnl_pushElement(L, v->dtype, nl_arrayData(v) + offset);
    lua_rawseti(L, -2, (lua_Integer)i + 1);
    if (i + 1 < n)
      offset += stride;
  }
}

/***
Returns the elements as nested Lua tables.
The tables are nested as `numlu.array` reads them: level k is axis k, the
innermost tables of a matrix are its rows, `A:totable()[i][j]` is
`A(i, j)`. The elements are Lua values as `A[k]` gives them: Booleans,
integers, floats or lcomplex values. So
`numlu.array(A:totable(), {dtype = A.dtype})` is a copy of `A`, except that
`numlu.array` takes no empty inner table, which an axis of length 0 gives.
A table needs several times the memory of the array.
Also available as method `A:totable()`.
NumPy: `a.tolist()` · Fortran: –
@function totable
@param A an array (`numlu.array`)
@treturn table a new table of numbers, Booleans or lcomplex values, or of
tables
@usage local t = numlu.array{{1, 2, 3}, {4, 5, 6}}:totable()
print(#t, #t[1], t[2][3])       --> 2  3  6.0
print(table.concat(t[1], " "))  --> 1.0 2.0 3.0
*/
static int l_totable(lua_State *L) {
  static const char fname[] = "numlu.totable";
  lnl_Call call;
  const nl_Array *a;
  nl_Array *v;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  luaL_checkstack(L, NL_MAXDIM + LUA_MINSTACK, NULL);
  /* the new tables and lcomplex values run finalizers, which may release
     the array, and an error (no memory) leaves the function at any of
     them: so the memory is held by a view on the stack, not by a
     reference of the call (G93) */
  v = lnl_newView(&call, 1, a->offset, a->dtype, a->ndim, nl_arrayShape(a),
                  nl_arrayCount(a) > 0 ? nl_arrayStrides(a) : NULL,
                  NL_ARRAY_READONLY);
  pushLevel(L, v, 0, 0);
  nl_arrayRelease(v);
  return 1;
}

/* ---- isfortran, iscontiguous -------------------------------------------- */

/***
Tests whether the elements lie in column order without gaps.
Then `A:reshape(…)` works, and Fortran or LAPACK can take the memory as it
is. True for every new array but a copy with `{order = "C"}`. Axes of
length 1 do not count, and an array without elements is contiguous.
Also available as method `A:isfortran()`.
NumPy: `a.flags.f_contiguous` · Fortran: `is_contiguous(A)`
@function isfortran
@param A an array (`numlu.array`)
@treturn boolean `true` if `A` is contiguous in column order
@usage local A = numlu.zeros(3, 4)
print(A:isfortran(), A:transpose():isfortran())       --> true  false
print(A(":", {2, 3}):isfortran(), A(1, ":"):isfortran()) --> true  false
*/
static int l_isfortran(lua_State *L) {
  static const char fname[] = "numlu.isfortran";
  lnl_Call call;
  lnl_callBegin(L, &call, fname);
  lua_pushboolean(L, nl_arrayIsFortran(lnl_checkArray(L, 1, fname)));
  return 1;
}

/***
Tests whether the elements lie in column or row order without gaps.
True where `isfortran` is, and for the transposed view of such an array and
a copy with `{order = "C"}`.
Also available as method `A:iscontiguous()`.
NumPy: `a.flags.forc` · Fortran: `is_contiguous(A)`
@function iscontiguous
@param A an array (`numlu.array`)
@treturn boolean `true` if `A` is contiguous in column or in row order
@usage local A = numlu.zeros(3, 4)
print(A:transpose():iscontiguous(), A(1, ":"):iscontiguous()) --> true  false
*/
static int l_iscontiguous(lua_State *L) {
  static const char fname[] = "numlu.iscontiguous";
  lnl_Call call;
  lnl_callBegin(L, &call, fname);
  lua_pushboolean(L, nl_arrayIsContiguous(lnl_checkArray(L, 1, fname)));
  return 1;
}

const luaL_Reg lnl_copyFuncs[] = {
  {"astype", l_astype},
  {"copy", l_copy},
  {"iscontiguous", l_iscontiguous},
  {"isfortran", l_isfortran},
  {"ravel", l_ravel},
  {"totable", l_totable},
  {NULL, NULL}
};
