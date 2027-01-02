/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnllinalg.c - the submodule numlu.linalg: the products matmul, dot, vdot,
** outer, cross and trace (task linalg-products; design sections 4, 5 and
** 10, #28, #58, #93, #94, #115, #141, #149, #164, #223, #291, #296; G59,
** G121, G126). The other functions come with their tasks (PLAN.md, phase 3).
**
** Every function runs in this order: the checks, the new array, then run(),
** which holds the arguments, copies one that has another dtype than the
** computation or a layout that BLAS cannot take, computes and gives
** everything back. The copies are no Lua objects: run() frees them at once.
*/

/***
numlu.linalg: convenient linear algebra.

Loaded with `require "numlu"` (field `numlu.linalg`) or
`require "numlu.linalg"`; both give the same table. Working today are the
products below; `solve`, `eig`, `svd`, `lstsq`, `inv`, `det` and the others
are still to come.

The functions return new arrays and leave their arguments as they are. They
take arrays of every memory layout, views too. An array whose elements BLAS
cannot read where they lie, such as a transposed view or rows with a step,
is copied for the call; `numlu.blas` has the routines that never copy.

**dtypes:** bool and int64 arrays are computed in float64, so the result is
float64 and exact as long as the numbers stay below 2^53. If one array is
complex128, the result is complex128. The storage types (int8 to uint32,
float32, complex64) do not compute; convert with `A:astype("float64")`.

**Shapes:** a matrix has two axes, a vector one. Three and more axes are an
error: there are no stacked matrices. An empty array is no error in the
products: a sum over nothing is 0.

NaN and infinity go through the products as IEEE 754 says: a NaN in `A` is
in every element of the result that `A` contributes to, also where it meets
a 0.
@module numlu.linalg
*/

#include "lnlmodule.h"

#include <stdint.h>

#include "beblas.h"
#include "lnlarray.h"
#include "lnlcall.h"
#include "lnlcomplex.h"
#include "lnlelem.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlkernel.h"
#include "nlreduce.h"
#include "nlstatus.h"

/* ---- Operands ----------------------------------------------------------- */

/* The layout that a computation needs */
#define ANY    0                  /* every one */
#define VECTOR 1                  /* be_blasTwo takes it */
#define MATRIX 2                  /* be_matrix takes it */

/* A computation: reads a[0] (and a[1]) and writes into the new array r or
   into *value. Returns NL_OK or NL_ENOMEM. */
typedef int (*Compute)(lnl_Call *call, const nl_Array *const a[],
                       const nl_Array *r, lnl_Element *value);

static int fits(const nl_Array *a, int form) {
  be_Matrix m;
  be_Vector v;
  return form == ANY || (form == MATRIX ? be_matrix(a, &m, NULL)
                         : be_blasTwo(a, &v, NULL)) == NL_OK;
}

/* Makes *use the array a, or a column-major copy of it in *copy if it does
   not have the dtype to (float64 or complex128) or the layout form.
   Returns NL_OK or NL_ENOMEM. */
static int prepare(lnl_Call *call, const nl_Array *a, int to, int form,
                   nl_Array *copy, const nl_Array **use) {
  nl_ConvCtx none = {NULL};                     /* refuses no element */
  int rc;
  *use = a;
  if (a->dtype == to && fits(a, form))
    return NL_OK;
  rc = nl_arrayNew(copy, to, a->ndim, nl_arrayShape(a), 0, &call->lowMemory);
  *use = copy;
  return rc != NL_OK ? rc : lnl_convertInto(call, copy, a, &none);
}

/* Holds the arguments 1 to n (1 or 2), computes f in the dtype to, with the
   arguments in the layouts form1 and form2, and gives them back. Nothing in
   between raises an error or allocates through Lua (G31). */
static void run(lnl_Call *call, int n, int to, int form1, int form2,
                Compute f, const nl_Array *r, lnl_Element *value) {
  static const int args[2] = {1, 2};
  nl_ArrayStore held1, held2, copy1, copy2;
  nl_Array *const ops[2] = {&held1.a, &held2.a};
  const nl_Array *a[2] = {NULL, NULL};
  int rc;
  copy1.a.buffer = copy2.a.buffer = NULL;
  lnl_callHold(call, n, args, ops);
  rc = prepare(call, ops[0], to, form1, &copy1.a, &a[0]);
  if (rc == NL_OK && n == 2)
    rc = prepare(call, ops[1], to, form2, &copy2.a, &a[1]);
  if (rc == NL_OK)
    rc = f(call, a, r, value);
  if (copy1.a.buffer != NULL)
    nl_arrayRelease(&copy1.a);
  if (copy2.a.buffer != NULL)
    nl_arrayRelease(&copy2.a);
  lnl_callDrop(call);
  if (rc == NL_ENOMEM)
    lnl_error(call->L, call->fname, "not enough memory for a copy of an "
              "argument");
  if (rc != NL_OK)                              /* never: all is checked */
    lnl_error(call->L, call->fname, "the computation refused the arguments "
              "(status %d)", rc);
}

/* ---- Checks ------------------------------------------------------------- */

/* The dtype in which the array a is computed, together with one computed in
   dtype */
static int computing(lua_State *L, const char *fname, const nl_Array *a,
                     int dtype) {
  const nl_DType *d = nl_dtype(a->dtype);
  if (d->cls == NL_CLASS_STORAGE)
    lnl_refuseStorage(L, fname, a->dtype);
  return d->code == NL_COMPLEX128 ? NL_COMPLEX128 : dtype;
}

/* Reads the two vectors of a call and returns the dtype it computes in */
static int vectors(lua_State *L, lnl_Call *call, const char *fname,
                   const nl_Array *v[], const char *hint) {
  static const char *const names[2] = {"x", "y"};
  int k, dtype = NL_FLOAT64;
  lnl_callBegin(L, call, fname);
  for (k = 0; k < 2; k++)
    v[k] = lnl_checkArray(L, k + 1, fname);
  lnl_nothingAfter(L, fname, 2, "the two vectors");
  for (k = 0; k < 2; k++) {
    const char *n = names[k];
    const char *shape;
    if (v[k]->ndim == 1)
      continue;
    shape = lnl_pushShape(L, v[k]->ndim, nl_arrayShape(v[k]));
    if (v[k]->ndim == 2)
      lnl_error(L, fname, "argument %d (%s) must be 1-D, got shape %s; "
                "%s(\":\", k) is a column, %s(k, \":\") a row%s", k + 1, n,
                shape, n, n, hint);
    lnl_error(L, fname, "argument %d (%s) must be 1-D, got shape %s", k + 1,
              n, shape);
  }
  for (k = 0; k < 2; k++)
    dtype = computing(L, fname, v[k], dtype);
  return dtype;
}

/* ---- matmul ------------------------------------------------------------- */

static const nl_Complex one = {1.0, 0.0}, zero = {0.0, 0.0};

static int timesMatrix(lnl_Call *call, const nl_Array *const a[],
                       const nl_Array *r, lnl_Element *value) {
  (void)call;
  (void)value;
  return be_gemm(BE_NOTRANS, BE_NOTRANS, one, a[0], a[1], zero, r);
}

static int timesColumn(lnl_Call *call, const nl_Array *const a[],
                       const nl_Array *r, lnl_Element *value) {
  (void)call;
  (void)value;
  return be_gemv(BE_NOTRANS, one, a[0], a[1], zero, r);
}

/* A row times a matrix: the transposed matrix times the column */
static int rowTimes(lnl_Call *call, const nl_Array *const a[],
                    const nl_Array *r, lnl_Element *value) {
  (void)call;
  (void)value;
  return be_gemv(BE_TRANS, one, a[1], a[0], zero, r);
}

/* What an argument of matmul has n of: "3 columns", or "3 elements" for a
   vector */
static const char *pushLength(lua_State *L, const nl_Array *a, int64_t n,
                              const char *what) {
  return lua_pushfstring(L, "%I %s", (LUAI_UACINT)n,
                         a->ndim == 1 ? "elements" : what);
}

/***
Matrix product.
Element `(i, j)` of the result is the sum of `A(i, k) B(k, j)` over `k`, so
`A` has as many columns as `B` has rows. The elementwise product is `A * B`.

One of the two may be a vector: on the left it is a row, on the right a
column, and the result is a vector then. Two vectors are an error, because
both readings are common: `numlu.linalg.dot` is the sum of the products,
`numlu.linalg.outer` the matrix of all products.

With `A` of shape m × 0 and `B` of shape 0 × n the result is an m × n array
of zeros.
NumPy: `a @ b`, `np.matmul(a, b)` (two 1-D arrays give the dot product,
int64 stays int64, more axes are stacked matrices) · Fortran:
`matmul(A, B)`
@function matmul
@param A a matrix or a vector (`numlu.array`)
@param B a matrix or a vector
@return a new array, float64 or complex128 (`numlu.array`)
@raise an `error()` for lengths that do not fit, two vectors, an array with
three or more axes, a storage type and a further argument
@usage local linalg = numlu.linalg
local A = numlu.array{{1, 2}, {3, 4}, {5, 6}}
print(linalg.matmul(A, numlu.array{{1, 0}, {1, 1}}))
--> numlu.array<float64>(3, 2)
-->    3.0  2.0
-->    7.0  4.0
-->   11.0  6.0
print(linalg.matmul(A, numlu.array{1, 1}))       -- A times a column
--> numlu.array<float64>(3)
-->    3.0  7.0  11.0
print(linalg.matmul(numlu.array{1, 1, 1}, A))    -- a row times A
--> numlu.array<float64>(2)
-->    9.0  12.0
*/
static int l_matmul(lua_State *L) {
  static const char fname[] = "numlu.linalg.matmul";
  static const char *const names[2] = {"A", "B"};
  lnl_Call call;
  const nl_Array *a[2], *r;
  const int64_t *na, *nb;
  int64_t shape[2], inner[2];
  int32_t ndim = 0;
  int k, dtype = NL_FLOAT64, rowLeft, columnRight;
  lnl_callBegin(L, &call, fname);
  for (k = 0; k < 2; k++)
    a[k] = lnl_checkArray(L, k + 1, fname);
  lnl_nothingAfter(L, fname, 2, "the two arrays");
  for (k = 0; k < 2; k++)
    if (a[k]->ndim > 2)
      return lnl_error(L, fname, "argument %d (%s) has shape %s; the product "
                       "takes matrices and vectors, not stacks of matrices",
                       k + 1, names[k], lnl_pushShape(L, a[k]->ndim,
                                                      nl_arrayShape(a[k])));
  rowLeft = a[0]->ndim == 1;
  columnRight = a[1]->ndim == 1;
  if (rowLeft && columnRight)
    return lnl_error(L, fname, "both arguments are 1-D; "
                     "numlu.linalg.dot(x, y) is the sum of the products, "
                     "numlu.linalg.outer(x, y) the matrix x(i) y(j)");
  for (k = 0; k < 2; k++)
    dtype = computing(L, fname, a[k], dtype);
  na = nl_arrayShape(a[0]);
  nb = nl_arrayShape(a[1]);
  inner[0] = na[rowLeft ? 0 : 1];
  inner[1] = nb[0];
  if (inner[0] != inner[1])
    return lnl_error(L, fname, "A has %s, but B has %s (shapes %s and %s)",
                     pushLength(L, a[0], inner[0], "columns"),
                     pushLength(L, a[1], inner[1], "rows"),
                     lnl_pushShape(L, a[0]->ndim, na),
                     lnl_pushShape(L, a[1]->ndim, nb));
  if (!rowLeft)
    shape[ndim++] = na[0];
  if (!columnRight)
    shape[ndim++] = nb[1];
  r = lnl_newArray(&call, dtype, ndim, shape, 0);
  run(&call, 2, dtype, rowLeft ? VECTOR : MATRIX,
      columnRight ? VECTOR : MATRIX,
      rowLeft ? rowTimes : columnRight ? timesColumn : timesMatrix, r, NULL);
  return 1;
}

/* ---- dot, vdot ---------------------------------------------------------- */

static int dotOf(lnl_Call *call, const nl_Array *const a[],
                 const nl_Array *r, lnl_Element *value) {
  (void)call;
  (void)r;
  return be_dot(0, a[0], a[1], &value->z);
}

static int vdotOf(lnl_Call *call, const nl_Array *const a[],
                  const nl_Array *r, lnl_Element *value) {
  (void)call;
  (void)r;
  return be_dot(1, a[0], a[1], &value->z);
}

static int scalarProduct(lua_State *L, const char *fname, Compute f,
                         const char *hint) {
  lnl_Call call;
  const nl_Array *v[2];
  lnl_Element value;
  const int dtype = vectors(L, &call, fname, v, hint);
  const int64_t nx = nl_arrayShape(v[0])[0], ny = nl_arrayShape(v[1])[0];
  if (nx != ny)
    return lnl_error(L, fname, "x has %I elements, y has %I",
                     (LUAI_UACINT)nx, (LUAI_UACINT)ny);
  run(&call, 2, dtype, VECTOR, VECTOR, f, NULL, &value);
  if (dtype == NL_COMPLEX128)
    lnl_pushComplex(L, value.z);
  else
    lua_pushnumber(L, value.z.re);
  return 1;
}

/***
Dot product of two vectors: the sum of `x(i) y(i)`.
Complex elements are not conjugated; `vdot` does that. 0 for empty vectors.
NumPy: `np.dot(x, y)` for 1-D arrays (of matrices it is the matrix product;
int64 stays int64) · Fortran: `dot_product(x, y)` for real vectors
@function dot
@param x a vector (`numlu.array`)
@param y a vector of the same length
@return the dot product, a number, or an lcomplex value if one of the vectors
is complex128
@raise an `error()` for different lengths, an array that is not 1-D, a
storage type and a further argument
@usage local A = numlu.array{{1, 2}, {3, 4}}
print(numlu.linalg.dot(A(1, ":"), A(":", 2)))  --> 10.0
*/
static int l_dot(lua_State *L) {
  return scalarProduct(L, "numlu.linalg.dot", dotOf, "; "
                       "numlu.linalg.matmul(x, y) multiplies matrices");
}

/***
Dot product of two vectors with the conjugate of the first: the sum of
`conj(x(i)) y(i)`.
This is the scalar product of complex vectors: `vdot(x, x)` is the square of
the length of `x`. For real vectors it is the same as `dot`. 0 for empty
vectors.
NumPy: `np.vdot(x, y)` (makes matrices 1-D first) · Fortran:
`dot_product(x, y)`
@function vdot
@param x a vector (`numlu.array`), whose conjugate is taken
@param y a vector of the same length
@return the dot product, a number, or an lcomplex value if one of the vectors
is complex128
@raise an `error()` as for `dot`
@usage local x = numlu.array{numlu.complex.cmplx(3, 4)}
local z = numlu.linalg.vdot(x, x)
print(z:real(), z:imag())      --> 25.0  0.0
*/
static int l_vdot(lua_State *L) {
  return scalarProduct(L, "numlu.linalg.vdot", vdotOf, "");
}

/* ---- outer -------------------------------------------------------------- */

/* Writes x(i) y(j) into the matrix r: the elementwise product of x as a
   column and y as a row. BLAS has ger, but it adds to a matrix, which would
   have to be 0 before, and it skips every y(j) = 0, so that a NaN or an
   infinity in x would be lost there (measured with MKL 2026.1, #296). */
static int outerOf(lnl_Call *call, const nl_Array *const a[],
                   const nl_Array *r, lnl_Element *value) {
  const nl_Array *x = a[0], *y = a[1];
  const int64_t m = nl_arrayShape(x)[0], n = nl_arrayShape(y)[0];
  const int64_t es = (int64_t)nl_dtype(r->dtype)->size;
  const int64_t column[2] = {m, 1}, row[2] = {1, n};
  const int64_t down[2] = {nl_arrayStrides(x)[0], es};
  const int64_t across[2] = {es, nl_arrayStrides(y)[0]};
  nl_ArrayStore vx, vy;
  const nl_Array *const in[2] = {&vx.a, &vy.a};
  nl_Iter it;
  int rc;
  (void)call;
  (void)value;
  rc = nl_arrayView(&vx.a, x->buffer, x->offset, x->dtype, 2, column, down,
                    0);
  if (rc != NL_OK)
    return rc;
  rc = nl_arrayView(&vy.a, y->buffer, y->offset, y->dtype, 2, row, across, 0);
  if (rc == NL_OK)
    rc = nl_iterInit(&it, r, 2, in, 0, NULL);   /* r is new: no copies */
  if (rc == NL_OK) {
    nl_iterRuns(&it, nl_kernBinary[NL_BIN_MUL][r->dtype][r->dtype], NULL);
    nl_iterFree(&it);
  }
  nl_arrayRelease(&vx.a);
  nl_arrayRelease(&vy.a);
  return rc;
}

/***
Outer product of two vectors: the matrix of all products `x(i) y(j)`.
Complex elements are not conjugated; `outer(x, y:conj())` is x yᴴ.
NumPy: `np.outer(x, y)` (makes matrices 1-D first; int64 stays int64) ·
Fortran: `spread(x, 2, size(y)) * spread(y, 1, size(x))`
@function outer
@param x a vector (`numlu.array`) with m elements
@param y a vector with n elements
@return a new m × n array, float64 or complex128 (`numlu.array`)
@raise an `error()` for an array that is not 1-D, a storage type and a
further argument
@usage print(numlu.linalg.outer(numlu.array{1, 2}, numlu.array{1, 10, 100}))
--> numlu.array<float64>(2, 3)
-->   1.0  10.0  100.0
-->   2.0  20.0  200.0
*/
static int l_outer(lua_State *L) {
  lnl_Call call;
  const nl_Array *v[2], *r;
  int64_t shape[2];
  const int dtype = vectors(L, &call, "numlu.linalg.outer", v, "");
  shape[0] = nl_arrayShape(v[0])[0];
  shape[1] = nl_arrayShape(v[1])[0];
  r = lnl_newArray(&call, dtype, 2, shape, 0);
  run(&call, 2, dtype, ANY, ANY, outerOf, r, NULL);
  return 1;
}

/* ---- cross -------------------------------------------------------------- */

/* All arrays have 3 elements */
static int crossOf(lnl_Call *call, const nl_Array *const v[],
                   const nl_Array *r, lnl_Element *value) {
  nl_Complex a[3], b[3];
  int i;
  (void)call;
  (void)value;
  for (i = 0; i < 3; i++) {
    const char *p = nl_arrayData(v[0]) + i * nl_arrayStrides(v[0])[0];
    const char *q = nl_arrayData(v[1]) + i * nl_arrayStrides(v[1])[0];
    if (r->dtype == NL_COMPLEX128) {
      a[i] = *(const nl_Complex *)(const void *)p;
      b[i] = *(const nl_Complex *)(const void *)q;
    } else {
      a[i] = nl_complex(*(const double *)(const void *)p, 0.0);
      b[i] = nl_complex(*(const double *)(const void *)q, 0.0);
    }
  }
  for (i = 0; i < 3; i++) {
    const int j = (i + 1) % 3, k = (i + 2) % 3;
    void *to = nl_arrayData(r) + i * nl_arrayStrides(r)[0];
    if (r->dtype == NL_COMPLEX128)
      *(nl_Complex *)to = nl_csub(nl_cmul(a[j], b[k]), nl_cmul(a[k], b[j]));
    else
      *(double *)to = a[j].re * b[k].re - a[k].re * b[j].re;
  }
  return NL_OK;
}

/***
Cross product of two vectors with three elements.
The result is `{x2 y3 - x3 y2, x3 y1 - x1 y3, x1 y2 - x2 y1}`, a vector at
right angles to both. Complex elements are not conjugated.
NumPy: `np.cross(x, y)` (also for the rows of matrices; int64 stays int64) ·
Fortran: –
@function cross
@param x a vector with 3 elements (`numlu.array`)
@param y a vector with 3 elements
@return a new vector with 3 elements, float64 or complex128 (`numlu.array`)
@raise an `error()` for another length, an array that is not 1-D, a storage
type and a further argument
@usage local z = numlu.linalg.cross(numlu.array{1, 0, 0}, numlu.array{0, 1, 0})
print(z[1], z[2], z[3])        --> 0.0  0.0  1.0
*/
static int l_cross(lua_State *L) {
  static const char fname[] = "numlu.linalg.cross";
  static const int64_t three = 3;
  lnl_Call call;
  const nl_Array *v[2], *r;
  const int dtype = vectors(L, &call, fname, v, "");
  const int64_t nx = nl_arrayShape(v[0])[0], ny = nl_arrayShape(v[1])[0];
  if (nx != 3 || ny != 3)
    return lnl_error(L, fname, "x and y need 3 elements each, got %I and %I",
                     (LUAI_UACINT)nx, (LUAI_UACINT)ny);
  r = lnl_newArray(&call, dtype, 1, &three, 0);
  run(&call, 2, dtype, ANY, ANY, crossOf, r, NULL);
  return 1;
}

/* ---- trace -------------------------------------------------------------- */

/* The sum of the main diagonal in float64 or complex128. Only the diagonal
   is converted, not the matrix. */
static int traceOf(lnl_Call *call, const nl_Array *const v[],
                   const nl_Array *r, lnl_Element *value) {
  const nl_Array *a = v[0], *d;
  const int64_t *n = nl_arrayShape(a), *s = nl_arrayStrides(a);
  const int64_t len = n[0] < n[1] ? n[0] : n[1];
  /* the stride of an axis of length 1 may be anything, so no sum then */
  const int64_t step = len > 1 ? s[0] + s[1]
    : (int64_t)nl_dtype(a->dtype)->size;
  nl_ArrayStore diagonal, copy;
  int rc = nl_arrayView(&diagonal.a, a->buffer, a->offset, a->dtype, 1, &len,
                        &step, 0);
  (void)r;
  if (rc != NL_OK)
    return rc;
  copy.a.buffer = NULL;
  rc = prepare(call, &diagonal.a, a->dtype == NL_COMPLEX128 ? NL_COMPLEX128
               : NL_FLOAT64, ANY, &copy.a, &d);
  if (rc == NL_OK)
    rc = nl_reduceAll(d, NL_RED_SUM, NULL, value);
  if (copy.a.buffer != NULL)
    nl_arrayRelease(&copy.a);
  nl_arrayRelease(&diagonal.a);
  return rc;
}

/***
Trace of a matrix: the sum of the elements `A(i, i)` of its main diagonal.
The matrix need not be square; for m × n the diagonal has min(m, n)
elements. 0 for an empty matrix. The sum of another diagonal is
`A:diagonal(k):sum()`.
NumPy: `np.trace(a)` (int64 stays int64) · Fortran: – (MATLAB: `trace(A)`,
only for square matrices)
@function trace
@param A a matrix (`numlu.array`)
@return the sum, a number, or an lcomplex value for complex128
@raise an `error()` for an array that is not 2-D, a storage type and a
further argument
@usage print(numlu.linalg.trace(numlu.array{{1, 2}, {3, 4}})) --> 5.0
*/
static int l_trace(lua_State *L) {
  static const char fname[] = "numlu.linalg.trace";
  lnl_Call call;
  const nl_Array *a;
  lnl_Element sum;
  int dtype;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  lnl_noArguments(L, fname, "A:diagonal(k):sum() is the sum of another "
                  "diagonal");
  lnl_checkMatrix(L, fname, a, "; x:sum() is the sum of a vector", "");
  dtype = computing(L, fname, a, NL_FLOAT64);
  run(&call, 1, a->dtype, ANY, ANY, traceOf, NULL, &sum);
  lnl_pushElement(L, dtype, (const char *)&sum);
  return 1;
}

/* ---- The submodule ------------------------------------------------------ */

const luaL_Reg lnl_linalgFuncs[] = {
  {"cross", l_cross},
  {"dot", l_dot},
  {"matmul", l_matmul},
  {"outer", l_outer},
  {"trace", l_trace},
  {"vdot", l_vdot},
  {NULL, NULL}
};

static NL_NOINLINE int openLinalg(lua_State *L) {
  return lnl_openSub(L, "linalg");
}

NL_EXPORT int luaopen_numlu_linalg(lua_State *L) {
  return openLinalg(L);
}
