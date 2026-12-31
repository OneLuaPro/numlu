/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlviews.c - the functions that return views: transpose, permute,
** reshape, squeeze, expand, diagonal, flip, real, imag, readonly, split
** (task api-views; design sections 5, 8 and 11, #34, #78, #91, #100, #115,
** #124, #164, #195, #205, #216, #217, #222, #262; G88, G92)
**
** Every function runs in an lnl_Call, checks its arguments, computes a
** View from the header of its array (argument 1) and makes it with
** pushView, which calls lnl_newView (lnlarray.h). Nothing copies elements,
** and nothing depends on the memory layout except reshape, which is an
** error where a view is impossible. A view on a read-only array is
** read-only. A(...), the slices, is in lnlindex.c.
**
** The functions are fields of the module table and, as the same C
** functions, methods of the arrays (lnl_arrayMeta).
*/

/***
@module numlu
*/

#include "lnlmodule.h"

#include <limits.h>
#include <string.h>

#include "lnlarray.h"
#include "lnlcall.h"
#include "lnloptions.h"
#include "nldtype.h"

/***
Views.
Functions that return a new array object on the memory of their argument
(API catalog section 3). They copy no elements, whatever the size:
writing through the view changes the array and the other way round, and
the memory stays alive as long as one of them does. A view of a read-only
array is read-only. Slices are views too: `array:__call`.
@section views
*/

/* ---- The view of a call ------------------------------------------------- */

/* A view while its function computes it */
typedef struct View {
  int64_t offset;                 /* of element 1, from the start of the
                                     buffer */
  int dtype;
  int32_t ndim;
  uint32_t flags;                 /* NL_ARRAY_READONLY or 0 */
  int64_t shape[NL_MAXDIM], strides[NL_MAXDIM];
} View;

/* The view of the whole array a */
static void wholeOf(View *v, const nl_Array *a) {
  v->offset = a->offset;
  v->dtype = a->dtype;
  v->ndim = a->ndim;
  v->flags = 0;
  memcpy(v->shape, nl_arrayShape(a), (size_t)a->ndim * sizeof v->shape[0]);
  memcpy(v->strides, nl_arrayStrides(a),
         (size_t)a->ndim * sizeof v->strides[0]);
}

/* Pushes the view v of the array at argument 1. Without elements it gets
   column-major strides, as a slice does (#258), so no function has to
   care for strides that no element uses. */
static void pushView(lnl_Call *call, const View *v) {
  int32_t k;
  int empty = 0;
  for (k = 0; k < v->ndim; k++)
    empty |= v->shape[k] == 0;
  lnl_newView(call, 1, v->offset, v->dtype, v->ndim, v->shape,
              empty ? NULL : v->strides, v->flags);
}

/* ---- Arguments ---------------------------------------------------------- */

/* The integer at argument arg: a Lua number (no string) with an integer
   value, else Lua's own error */
static lua_Integer checkInteger(lua_State *L, int arg) {
  if (lua_type(L, arg) != LUA_TNUMBER)
    luaL_typeerror(L, arg, "number");
  return luaL_checkinteger(L, arg);
}

/* A matrix is needed: hint1 for a 1-D array, hintN for three or more
   axes */
static void checkMatrix(lua_State *L, const char *fname, const nl_Array *a,
                        const char *hint1, const char *hintN) {
  if (a->ndim != 2)
    lnl_error(L, fname, "a 2-D array is needed, got shape %s%s",
              lnl_pushShape(L, a->ndim, nl_arrayShape(a)),
              a->ndim == 1 ? hint1 : hintN);
}

/* The function takes nothing but the array: an argument that NumPy's
   function of the name takes must not be ignored */
static void noArguments(lua_State *L, const char *fname, const char *hint) {
  int top = lua_gettop(L);
  if (top > 1 && !(top == 2 && lua_isnil(L, 2)))
    lnl_error(L, fname, "takes no argument besides the array; %s", hint);
}

/* ---- transpose, permute ------------------------------------------------- */

/***
Swaps the axes of a matrix.
A view: element `(i, j)` of the result is element `(j, i)` of `A`. Only
for 2-D arrays; `permute` reorders the axes of any array. A 1-D array is
neither row nor column, so its transpose is an error: `v:expand(1)` is a
row, `v:expand(2)` a column. The elements stay where they are, so the
result is stored by rows and `reshape` refuses it.
Also available as method `A:transpose()`.
NumPy: `a.T`, `np.transpose(a)` (a 1-D array is returned unchanged, more
axes are reversed) · Fortran: `transpose(A)` (a copy)
@function transpose
@param A a 2-D array (`numlu.array`)
@return a view (`numlu.array`)
@raise an `error()` for another number of axes and for further arguments
@usage local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
local T = A:transpose()  -- 3 x 2
print(T(3, 1))           --> 3.0
T:set(3, 1, 30)          -- writes A(1, 3)
print(A(1, 3))           --> 30.0
*/
static int l_transpose(lua_State *L) {
  static const char fname[] = "numlu.transpose";
  lnl_Call call;
  const nl_Array *a;
  View v;
  int k;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  noArguments(L, fname, "A:permute(p...) takes an order of the axes");
  checkMatrix(L, fname, a, "; use v:expand(1) for a row or v:expand(2) for "
              "a column", "; A:permute(p...) reorders the axes of any "
              "array");
  wholeOf(&v, a);
  for (k = 0; k < 2; k++) {
    v.shape[k] = nl_arrayShape(a)[1 - k];
    v.strides[k] = nl_arrayStrides(a)[1 - k];
  }
  pushView(&call, &v);
  return 1;
}

/* The axis numbers of permute from argument 2 on, as numbers or as one
   table, which is read raw; stores the axis (from 0) of a for each axis of
   the result */
static void checkOrder(lua_State *L, const char *fname, const nl_Array *a,
                       int *from) {
  int seen[NL_MAXDIM] = {0};
  int k, table = lua_type(L, 2) == LUA_TTABLE, top = lua_gettop(L);
  lua_Integer given = table ? (lua_Integer)lua_rawlen(L, 2) : top - 1;
  if (table && top > 2)
    lnl_error(L, fname, "a table of axes and further arguments; give the "
              "axes either as a table or as numbers");
  if (table && lnl_strayKey(L, 2, given))
    lnl_error(L, fname, "the table of axes has %s besides its axes 1 to %I",
              lnl_pushKey(L, -1), (LUAI_UACINT)given);
  if (given != a->ndim)
    lnl_error(L, fname, "shape %s needs %d axis number%s, got %I",
              lnl_pushShape(L, a->ndim, nl_arrayShape(a)), (int)a->ndim,
              a->ndim == 1 ? "" : "s", (LUAI_UACINT)given);
  for (k = 0; k < a->ndim; k++) {
    lua_Integer p = 0;
    int isnum = 0;
    if (!table)
      p = checkInteger(L, k + 2);
    else {
      if (lua_rawgeti(L, 2, k + 1) == LUA_TNUMBER)
        p = lua_tointegerx(L, -1, &isnum);
      else
        lnl_error(L, fname, "element %d of the table of axes is %s, not an "
                  "integer", k + 1, lnl_pushWhatIs(L, -1));
      if (!isnum)
        lnl_error(L, fname, "element %d of the table of axes is %s, not an "
                  "integer", k + 1,
                  lnl_pushNumber(L, (double)lua_tonumber(L, -1)));
      lua_pop(L, 1);
    }
    from[k] = lnl_checkAxis(L, fname, p, a->ndim);
    if (seen[from[k]])
      lnl_error(L, fname, "axis %d is given twice; every axis 1..%d stands "
                "in the order once", from[k] + 1, (int)a->ndim);
    seen[from[k]] = 1;
  }
}

/***
Reorders the axes.
A view whose axis `k` is axis `p[k]` of `A`: `A:permute(3, 1, 2)` of a
2 × 3 × 4 array is 4 × 2 × 3, and its element `(k, i, j)` is `A(i, j, k)`.
`A:permute(2, 1)` of a matrix is `A:transpose()`.
Also available as method `A:permute(p...)`.
NumPy: `np.transpose(a, (2, 0, 1))` · Fortran:
`reshape(A, [4, 2, 3], order=[2, 3, 1])` (a copy; `order` is the inverse of
`p`; MATLAB's `permute(A, [3 1 2])` is the same as here)
@function permute
@param A an array (`numlu.array`)
@param ... the axes of `A` in their new order, each of `1 … A.ndim` once:
numbers, or one table of numbers
@return a view (`numlu.array`)
@raise an `error()` for another number of axes than `A.ndim`, a number
outside `1 … A.ndim` and an axis given twice
@usage local A = numlu.zeros(2, 3, 4)
local s = A:permute(3, 1, 2).shape
print(s[1], s[2], s[3]) --> 4  2  3
*/
static int l_permute(lua_State *L) {
  static const char fname[] = "numlu.permute";
  lnl_Call call;
  const nl_Array *a;
  View v;
  int from[NL_MAXDIM], k;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  checkOrder(L, fname, a, from);
  wholeOf(&v, a);
  for (k = 0; k < a->ndim; k++) {
    v.shape[k] = nl_arrayShape(a)[from[k]];
    v.strides[k] = nl_arrayStrides(a)[from[k]];
  }
  pushView(&call, &v);
  return 1;
}

/* ---- reshape, squeeze, expand ------------------------------------------- */

/* A negative length: NumPy's -1 for "the rest" does not exist (#78, #164).
   Tells the length that fits if this is the only negative one. */
static void openAxis(lua_State *L, const char *fname, const nl_Array *a,
                     int32_t ndim, const int64_t *shape) {
  int64_t rest = nl_arrayCount(a);
  const char *here = "";
  int32_t k, axis = -1;
  for (k = 0; k < ndim; k++) {
    if (shape[k] < 0) {
      if (axis < 0)
        axis = k;
      else
        rest = -1;                              /* a second one */
    } else if (rest >= 0 && shape[k] > 0 && rest % shape[k] == 0)
      rest /= shape[k];
    else
      rest = -1;
  }
  if (axis < 0)
    return;
  if (rest >= 0)
    here = lua_pushfstring(L, " (here %I)", (LUAI_UACINT)rest);
  lnl_error(L, fname, "length %I of axis %d is negative; there is no open "
            "axis, write the length out%s", (LUAI_UACINT)shape[axis],
            (int)axis + 1, here);
}

/***
Gives the elements another shape.
A view with the same elements in the same column order: `A[k]` is element
`k` before and after, so the first index runs fastest. The new shape has
as many elements as `A`.

`A` must be contiguous in column order (`A:isfortran()`), as every new
array is, a column range `A(":", {a, b})` and a range `v({a, b})`; a
transposed array, a row or a slice with a step is an error, and
`A:copy():reshape(…)` is the way there. numlu never copies silently, so
writing through the result always changes `A`. A row or column of a 1-D
array with a step is `v:expand(1)` or `v:expand(2)`, always a view. No
length is found by itself: a negative one is an error that names the
length that fits.
Also available as method `A:reshape(shape...)`.
NumPy: `a.reshape(shape, order="F")` (without `order` it counts by rows, it
copies where it must, and `-1` stands for the length that fits) · Fortran:
`reshape(A, [m, n])` (a copy)
@function reshape
@param A an array (`numlu.array`), contiguous in column order
@param ... the new shape: lengths, or one table of lengths
@return a view (`numlu.array`)
@raise an `error()` for another number of elements, a negative length or
one without an integer value, more than 32 lengths and an array that is not
contiguous in column order
@usage local A = numlu.seq(1, 6):reshape(2, 3) -- rows 1 3 5 and 2 4 6
print(A(1, 2), A(2, 1)) --> 3.0  2.0
*/
static int l_reshape(lua_State *L) {
  static const char fname[] = "numlu.reshape";
  lnl_Call call;
  const nl_Array *a;
  const nl_DType *dt;
  View v;
  int64_t count = 0;
  int top;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  top = lua_gettop(L);
  if (top < 2)
    return lnl_error(L, fname, "no shape given");
  wholeOf(&v, a);
  lnl_checkShape(L, fname, 2, top, 0, &v.ndim, v.shape);
  openAxis(L, fname, a, v.ndim, v.shape);
  dt = nl_dtype(a->dtype);
  if (nl_arrayCheckShape(v.ndim, v.shape, (int64_t)dt->size, &count, NULL)
      != NL_OK)
    return lnl_error(L, fname, "shape %s of %s needs more than 2^63 - 1 "
                     "bytes", lnl_pushShape(L, v.ndim, v.shape), dt->name);
  if (count != nl_arrayCount(a))
    return lnl_error(L, fname, "shape %s has %I element%s, the new shape %s "
                     "has %I", lnl_pushShape(L, a->ndim, nl_arrayShape(a)),
                     (LUAI_UACINT)nl_arrayCount(a),
                     nl_arrayCount(a) == 1 ? "" : "s",
                     lnl_pushShape(L, v.ndim, v.shape),
                     (LUAI_UACINT)count);
  if (!nl_arrayIsFortran(a))
    return lnl_error(L, fname, "the array is not contiguous in column order "
                     "(A:isfortran()), so no view has the new shape; use "
                     "A:copy():reshape(...)");
  nl_arrayFortranStrides(v.ndim, v.shape, (int64_t)dt->size, v.strides);
  pushView(&call, &v);
  return 1;
}

/***
Drops the axes of length 1.
A view. At least one axis remains: if every axis has length 1, the result
is 1-D with one element, because there are no 0-D arrays. One certain axis
is dropped by an index: `A(":", 1)`.
Also available as method `A:squeeze()`.
NumPy: `np.squeeze(a)` (0-D if every axis has length 1; its `axis` does not
exist here) · Fortran: – (`reshape`)
@function squeeze
@param A an array (`numlu.array`)
@return a view (`numlu.array`)
@raise an `error()` for further arguments
@usage local A = numlu.zeros(1, 5, 1)
print(A:squeeze().ndim, #A:squeeze())  --> 1  5
*/
static int l_squeeze(lua_State *L) {
  static const char fname[] = "numlu.squeeze";
  lnl_Call call;
  const nl_Array *a;
  View v;
  int32_t k, n = 0;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  noArguments(L, fname, "every axis of length 1 is dropped, a certain one "
              "by the index 1: A(\":\", 1)");
  wholeOf(&v, a);
  for (k = 0; k < a->ndim; k++)
    if (v.shape[k] != 1) {
      v.shape[n] = v.shape[k];
      v.strides[n] = v.strides[k];
      n++;
    }
  v.ndim = n > 0 ? n : 1;                       /* all of length 1: the
                                                   first axis stays */
  pushView(&call, &v);
  return 1;
}

/***
Adds an axis of length 1.
A view with the new axis at position `axis`; the axes from there on move
back by one. For a 1-D array `v` of length n, `v:expand(1)` is a row
(1 × n) and `v:expand(2)` a column (n × 1), as broadcasting needs them.
It works for every memory layout, unlike `reshape`.
Also available as method `A:expand(axis)`.
NumPy: `np.expand_dims(a, axis - 1)`, `a[None, :]`, `a[:, None]` · Fortran:
– (`reshape`)
@function expand
@param A an array (`numlu.array`) with at most 31 axes
@int axis the position of the new axis in the result, `1 … A.ndim + 1`
@return a view (`numlu.array`)
@raise an `error()` for a position outside `1 … A.ndim + 1`
@usage local v = numlu.array{1, 2, 3}
print(v:expand(1):size(2), v:expand(2):size(1)) --> 3  3
*/
static int l_expand(lua_State *L) {
  static const char fname[] = "numlu.expand";
  lnl_Call call;
  const nl_Array *a;
  View v;
  int32_t k;
  int at;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  at = lnl_checkPosition(L, fname, checkInteger(L, 2), a->ndim);
  if (a->ndim == NL_MAXDIM)
    return lnl_error(L, fname, "the array has %d axes already, the most an "
                     "array can have", NL_MAXDIM);
  wholeOf(&v, a);
  for (k = a->ndim; k > at; k--) {
    v.shape[k] = v.shape[k - 1];
    v.strides[k] = v.strides[k - 1];
  }
  v.shape[at] = 1;
  v.strides[at] = (int64_t)nl_dtype(a->dtype)->size;  /* never used, but
                                                         not 0 */
  v.ndim = a->ndim + 1;
  pushView(&call, &v);
  return 1;
}

/* ---- diagonal, flip ----------------------------------------------------- */

/***
A diagonal of a matrix as a 1-D view.
`k` counts the diagonals from the main one: `k > 0` lies above it,
`k < 0` below, as in `diag`. Writing through the view changes the matrix:
`A:diagonal():fill(1)`. For an m × n matrix `k` lies in `-m … n`; at both
ends the diagonal is empty.
Also available as method `A:diagonal(k)`.
NumPy: `np.diagonal(a, k)` (read-only; empty for every `k` beyond the
matrix) · Fortran: – (MATLAB: `diag(A, k)`, a copy)
@function diagonal
@param A a 2-D array (`numlu.array`)
@int[opt=0] k the number of the diagonal
@return a 1-D view (`numlu.array`)
@raise an `error()` for another number of axes and for `k` outside
`-m … n`
@usage local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
local d = A:diagonal()     -- 1 5
print(#d, d[2], A:diagonal(1)[2], A:diagonal(-1)[1]) --> 2  5.0  6.0  4.0
*/
static int l_diagonal(lua_State *L) {
  static const char fname[] = "numlu.diagonal";
  lnl_Call call;
  const nl_Array *a;
  const int64_t *strides;
  View v;
  lua_Integer k = 0;
  int64_t m, n, i, j;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  checkMatrix(L, fname, a, "; the matrix with v on its diagonal is "
              "numlu.diag(v)", "");
  if (!lua_isnoneornil(L, 2))
    k = checkInteger(L, 2);
  m = nl_arrayShape(a)[0];
  n = nl_arrayShape(a)[1];
  if (k < -m || k > n)
    return lnl_error(L, fname, "diagonal %I does not exist; shape %s has "
                     "the diagonals %I..%I", (LUAI_UACINT)k,
                     lnl_pushShape(L, 2, nl_arrayShape(a)),
                     (LUAI_UACINT)-m, (LUAI_UACINT)n);
  i = k < 0 ? -(int64_t)k : 0;                  /* its first element, from
                                                   0 */
  j = k > 0 ? (int64_t)k : 0;
  strides = nl_arrayStrides(a);
  wholeOf(&v, a);
  v.ndim = 1;
  v.shape[0] = m - i < n - j ? m - i : n - j;   /* >= 0 */
  /* products and sums only for elements that exist: they stay inside the
     buffer; the stride of an axis of length 1 may be anything */
  if (v.shape[0] > 0)
    v.offset += i * strides[0] + j * strides[1];
  v.strides[0] = v.shape[0] > 1 ? strides[0] + strides[1]
    : (int64_t)nl_dtype(a->dtype)->size;
  pushView(&call, &v);
  return 1;
}

/***
Reverses the elements along one axis.
A view: element `i` along the axis is element `n + 1 - i` of `A`. A 1-D
array needs no axis; for two or more axes it must be given, as for every
function that works along one axis: `A:flip(1)` turns the rows upside
down, `A:flip(2)` swaps left and right.
Also available as method `A:flip(axis)`.
NumPy: `np.flip(a, axis - 1)` (without `axis` it reverses every axis) ·
Fortran: `A(n:1:-1, :)`
@function flip
@param A an array (`numlu.array`)
@int[opt] axis the axis, `1 … A.ndim`; may be left out only for a 1-D array
@return a view (`numlu.array`)
@raise an `error()` for an axis outside `1 … A.ndim` and for two or more
axes without `axis`
@usage local v = numlu.array{1, 2, 3}
print(v:flip()[1])                                --> 3.0
print(numlu.array{{1, 2}, {3, 4}}:flip(1)(1, 1)) --> 3.0
*/
static int l_flip(lua_State *L) {
  static const char fname[] = "numlu.flip";
  lnl_Call call;
  const nl_Array *a;
  View v;
  int given, axis;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  given = !lua_isnoneornil(L, 2);
  axis = lnl_oneAxis(L, fname, given, given ? checkInteger(L, 2) : 0,
                     a->ndim, nl_arrayShape(a), "A:flip(", ")");
  wholeOf(&v, a);
  if (nl_arrayCount(a) > 0 && v.shape[axis] > 1) {
    v.offset += (v.shape[axis] - 1) * v.strides[axis];
    v.strides[axis] = -v.strides[axis];
  }
  pushView(&call, &v);
  return 1;
}

/* ---- real, imag, readonly ----------------------------------------------- */

/* The view of the real (part 0) or imaginary parts (part 1) of a complex
   array: float64 or float32 elements with the strides of the array */
static void partOf(View *v, const nl_Array *a, int part) {
  int dtype = a->dtype == NL_COMPLEX64 ? NL_FLOAT32 : NL_FLOAT64;
  wholeOf(v, a);
  v->dtype = dtype;
  if (part == 1 && nl_arrayCount(a) > 0)
    v->offset += (int64_t)nl_dtype(dtype)->size;
}

/***
The real parts of a complex array.
A view: float64 for complex128, float32 for complex64. Writing through it
changes the real parts only: `Z:real():fill(0)`. Of an array of any other
dtype it is a view of the whole array.
Also available as method `A:real()`.
NumPy: `a.real` · Fortran: `A%re`, `real(A)` (a copy)
@function real
@param A an array (`numlu.array`)
@return a view (`numlu.array`)
@usage local cmplx = numlu.complex.cmplx
local Z = numlu.array{cmplx(1, 2), cmplx(3, 4)}
print(Z:real()[2], Z:real().dtype) --> 3.0  float64
*/
static int l_real(lua_State *L) {
  static const char fname[] = "numlu.real";
  lnl_Call call;
  const nl_Array *a;
  View v;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  if (nl_dtype(a->dtype)->kind == NL_KIND_COMPLEX)
    partOf(&v, a, 0);
  else
    wholeOf(&v, a);
  pushView(&call, &v);
  return 1;
}

/***
The imaginary parts of a complex array.
A view as for `real`. An array of any other dtype has no imaginary parts,
which is an error: a view of zeros would share no memory with it.
Also available as method `A:imag()`.
NumPy: `a.imag` (read-only zeros for a real array) · Fortran: `A%im`,
`aimag(A)` (a copy)
@function imag
@param A a complex64 or complex128 array (`numlu.array`)
@return a view (`numlu.array`)
@raise an `error()` for an array that is not complex
@usage local Z = numlu.zeros(3, {dtype = "complex128"})
Z:imag():fill(2)
print(Z[1]:real(), Z[1]:imag()) --> 0.0  2.0
*/
static int l_imag(lua_State *L) {
  static const char fname[] = "numlu.imag";
  lnl_Call call;
  const nl_Array *a;
  View v;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  if (nl_dtype(a->dtype)->kind != NL_KIND_COMPLEX)
    return lnl_error(L, fname, "a %s array has no imaginary parts",
                     nl_dtype(a->dtype)->name);
  partOf(&v, a, 1);
  pushView(&call, &v);
  return 1;
}

/***
A view through which nothing can be written.
`A[k] = v`, `set`, `assign` and `fill` on it, and on every view of it, are
errors, also in another lane; `A` itself stays writable, and the view shows
what is written there. A copy of it can be written.
Also available as method `A:readonly()`.
NumPy: `v = a.view(); v.flags.writeable = False` · Fortran: `intent(in)`
@function readonly
@param A an array (`numlu.array`)
@return a read-only view (`numlu.array`)
@usage local A = numlu.zeros(3)
local R = A:readonly()
print(pcall(function() R[1] = 5 end)) --> false  … the array is read-only …
A[1] = 7
print(R[1])                           --> 7.0
*/
static int l_readonly(lua_State *L) {
  static const char fname[] = "numlu.readonly";
  lnl_Call call;
  const nl_Array *a;
  View v;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  wholeOf(&v, a);
  v.flags = NL_ARRAY_READONLY;
  pushView(&call, &v);
  return 1;
}

/* ---- split -------------------------------------------------------------- */

/***
Splits an array into parts of equal length.
Returns `n` views, one after the other along `axis`, as `n` results:
`local a, b = A:split(2)`; `{A:split(n)}` puts them into a table. `n` must
divide the length of the axis. Parts of different lengths are slices:
`A({1, 3}, ":")`, `A({4, A:size(1)}, ":")`.
Also available as method `A:split(n, axis)`.
NumPy: `np.split(a, n, axis - 1)` (a list; a list of indices in place of
`n` is an error here) · Fortran: `A(1:m, :)`, `A(m + 1:2 * m, :)` …
@function split
@param A an array (`numlu.array`)
@int n the number of parts, at least 1
@int[opt=1] axis the axis, `1 … A.ndim`
@return `n` views (`numlu.array`)
@raise an `error()` for `n < 1`, a length that `n` does not divide, an axis
outside `1 … A.ndim` and more parts than Lua can return (about a million)
@usage local A = numlu.array{{1, 2, 3, 4}, {5, 6, 7, 8}}
local left, right = A:split(2, 2)   -- two 2 x 2 blocks
print(left(2, 1), right(2, 1))      --> 5.0  7.0
*/
static int l_split(lua_State *L) {
  static const char fname[] = "numlu.split";
  lnl_Call call;
  const nl_Array *a;
  View v;
  lua_Integer n, i;
  int64_t len, step;
  int axis = 0;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  if (lua_type(L, 2) == LUA_TTABLE)
    return lnl_error(L, fname, "the number of parts is a table; parts of "
                     "different lengths are slices: A({a, b}, ...)");
  n = checkInteger(L, 2);
  if (n < 1)
    return lnl_error(L, fname, "%I parts; at least 1 is needed",
                     (LUAI_UACINT)n);
  if (!lua_isnoneornil(L, 3))
    axis = lnl_checkAxis(L, fname, checkInteger(L, 3), a->ndim);
  wholeOf(&v, a);
  len = v.shape[axis];
  if (len % n != 0)
    return lnl_error(L, fname, "%I parts of equal length do not fit: axis "
                     "%d has length %I; parts of different lengths are "
                     "slices: A({a, b}, ...)", (LUAI_UACINT)n, axis + 1,
                     (LUAI_UACINT)len);
  if (n > INT_MAX - LUA_MINSTACK
      || !lua_checkstack(L, (int)n + LUA_MINSTACK))
    return lnl_error(L, fname, "%I parts are more results than Lua can "
                     "return", (LUAI_UACINT)n);
  v.shape[axis] = len / n;
  step = nl_arrayCount(a) > 0 ? v.shape[axis] * v.strides[axis] : 0;
  for (i = 0; i < n; i++) {
    /* a part of the array, so nothing overflows; a is read no more, and
       lnl_newView checks each time that it still has its buffer */
    pushView(&call, &v);
    if (i + 1 < n)
      v.offset += step;
  }
  return (int)n;
}

const luaL_Reg lnl_viewFuncs[] = {
  {"diagonal", l_diagonal},
  {"expand", l_expand},
  {"flip", l_flip},
  {"imag", l_imag},
  {"permute", l_permute},
  {"readonly", l_readonly},
  {"real", l_real},
  {"reshape", l_reshape},
  {"split", l_split},
  {"squeeze", l_squeeze},
  {"transpose", l_transpose},
  {NULL, NULL}
};
