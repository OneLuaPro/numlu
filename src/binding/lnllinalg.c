/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnllinalg.c - the submodule numlu.linalg: the products matmul, dot, vdot,
** outer, cross and trace (task linalg-products), solve, lstsq, inv, pinv,
** det and matrix_power (task linalg-solve), lu, qr and cholesky (task
** linalg-factor), svd, eig and eigh (task linalg-eig-svd), norm, cond and rank
** (task linalg-norms; design sections 4, 5, 10 and 13, #22, #28, #29, #30,
** #58, #60, #68, #93, #94, #104, #110, #115, #116, #123, #141, #149, #157,
** #164, #223, #234, #291, #296, #297, #298, #299, #300, #301; G59, G121,
** G126, G127, G128, G129, G130, G131). Six of them are methods of the
** arrays too (lnl_linalgMethods).
**
** Every function runs in this order: the checks, the new arrays, then the
** computation on held arguments. For the products that is run(), which
** copies an argument that has another dtype than the computation or a
** layout that BLAS cannot take; the others copy what LAPACK overwrites and
** look for NaN on the way. The copies are no Lua objects: they are freed
** before the function returns.
*/

/***
numlu.linalg: convenient linear algebra.

Loaded with `require "numlu"` (field `numlu.linalg`) or
`require "numlu.linalg"`; both give the same table.

`matmul`, `solve`, `inv`, `det`, `norm` and `trace` are methods of the arrays
as well: `A:solve(b)` is `numlu.linalg.solve(A, b)`.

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
products and in `norm`, because a sum over nothing is 0, but it is one in the
other functions.

**Errors in the data** are returned, not raised: `solve` and the others
give `nil`, a message and LAPACK's `info`, for instance for a singular
matrix. Wrap the call in `assert` to stop there:
`local x = assert(linalg.solve(A, b))`.

**NaN and infinity** go through the products as IEEE 754 says: a NaN in `A`
is in every element of the result that `A` contributes to, also where it
meets a 0; `norm` gives NaN then, but for the 2-norm of a matrix. That one,
`cond`, `rank` and the functions that solve or decompose, from `solve` to
`eigh`, look for them before they compute and return `nil` and a message such as
`input contains NaN at (2, 3)`, the first place in column order;
`{check_finite = false}` leaves that out and gives what LAPACK makes of
them: NaN, an error or, for an infinity, even numbers that look right. Only
`eig` has no such option.
@module numlu.linalg
*/

#include "lnlmodule.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "bebase.h"
#include "beblas.h"
#include "belapack.h"
#include "lnlarray.h"
#include "lnlcall.h"
#include "lnlcomplex.h"
#include "lnlelem.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nlfinite.h"
#include "nliter.h"
#include "nlkernel.h"
#include "nlreduce.h"
#include "nlstatus.h"

/* ---- Operands ----------------------------------------------------------- */

/* The layout that a computation needs */
#define ANY    0                  /* every one */
#define VECTOR 1                  /* be_blasTwo takes it */
#define MATRIX 2                  /* be_matrix takes it */
#define COLUMN 3                  /* no gaps, in column order */

/* A computation: reads a[0] (and a[1]) and writes into the new array r or
   into *value. Returns NL_OK or NL_ENOMEM. */
typedef int (*Compute)(lnl_Call *call, const nl_Array *const a[],
                       const nl_Array *r, lnl_Element *value);

static int fits(const nl_Array *a, int form) {
  be_Matrix m;
  be_Vector v;
  if (form == COLUMN)
    return nl_arrayIsFortran(a);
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

/* Gives up an array that was made for the call, if it exists */
static void drop(nl_Array *a) {
  if (a->buffer != NULL)
    nl_arrayRelease(a);
}

/* A status that cannot come, because all arguments were checked */
static int refused(const lnl_Call *call, int rc) {
  return lnl_error(call->L, call->fname, "the computation refused the "
                   "arguments (status %d)", rc);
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
  drop(&copy1.a);
  drop(&copy2.a);
  lnl_callDrop(call);
  if (rc == NL_ENOMEM)
    lnl_error(call->L, call->fname, "not enough memory for a copy of an "
              "argument");
  if (rc != NL_OK)
    refused(call, rc);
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
  drop(&copy.a);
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

/* ---- Functions on LAPACK ------------------------------------------------
** solve, lstsq, inv, pinv, det, matrix_power, lu, qr, cholesky, svd, eig,
** eigh, norm, cond and rank: they have options, check their arguments for
** NaN and infinity (not matrix_power with n >= 0, and norm only if it needs
** the singular values) and return nil, a message and info where
** the data give no result. Each one creates its results, holds the
** arguments and then works on matrices of its own, which LAPACK may
** overwrite; nothing up to lnl_callDrop raises an error (G31). failed()
** says afterwards what went wrong. */

/* The options; a list is what a function allows */
typedef struct Options {
  int unchecked;                /* {check_finite = false} */
  int overwrite;                /* {overwrite = true}: A may be used as the
                                   matrix that LAPACK overwrites */
  int full;                     /* {full = true} of qr and svd */
  int upper;                    /* {upper = true} of cholesky and eigh */
  int vectors;                  /* not {vectors = false} */
  double rcond;                 /* -1 if it is not given */
  double tol;                   /* of rank, as rcond */
} Options;

static const lnl_Option rcondOptions[] = {
  {"check_finite", LNL_OPT_BOOLEAN, NULL},
  {"overwrite", LNL_OPT_BOOLEAN, NULL},
  {"rcond", LNL_OPT_NUMBER, NULL},
  {NULL, 0, NULL}
};
static const lnl_Option bothOptions[] = {
  {"check_finite", LNL_OPT_BOOLEAN, NULL},
  {"overwrite", LNL_OPT_BOOLEAN, NULL},
  {NULL, 0, NULL}
};
static const lnl_Option checkOption[] = {
  {"check_finite", LNL_OPT_BOOLEAN, NULL},
  {NULL, 0, NULL}
};
static const lnl_Option fullOptions[] = {
  {"check_finite", LNL_OPT_BOOLEAN, NULL},
  {"full", LNL_OPT_BOOLEAN, NULL},
  {"overwrite", LNL_OPT_BOOLEAN, NULL},
  {NULL, 0, NULL}
};
static const lnl_Option upperOptions[] = {
  {"check_finite", LNL_OPT_BOOLEAN, NULL},
  {"overwrite", LNL_OPT_BOOLEAN, NULL},
  {"upper", LNL_OPT_BOOLEAN, NULL},
  {NULL, 0, NULL}
};
static const lnl_Option svdOptions[] = {
  {"check_finite", LNL_OPT_BOOLEAN, NULL},
  {"full", LNL_OPT_BOOLEAN, NULL},
  {"overwrite", LNL_OPT_BOOLEAN, NULL},
  {"vectors", LNL_OPT_BOOLEAN, NULL},
  {NULL, 0, NULL}
};
static const lnl_Option eigOptions[] = {        /* check_finite: l_eig */
  {"overwrite", LNL_OPT_BOOLEAN, NULL},
  {"vectors", LNL_OPT_BOOLEAN, NULL},
  {NULL, 0, NULL}
};
static const lnl_Option eighOptions[] = {
  {"check_finite", LNL_OPT_BOOLEAN, NULL},
  {"overwrite", LNL_OPT_BOOLEAN, NULL},
  {"upper", LNL_OPT_BOOLEAN, NULL},
  {"vectors", LNL_OPT_BOOLEAN, NULL},
  {NULL, 0, NULL}
};
static const lnl_Option rankOptions[] = {
  {"check_finite", LNL_OPT_BOOLEAN, NULL},
  {"overwrite", LNL_OPT_BOOLEAN, NULL},
  {"tol", LNL_OPT_NUMBER, NULL},
  {NULL, 0, NULL}
};
#define MOST_OPTIONS 4          /* in one of the lists */

/* The value of the option name among those read with list, or NULL if it is
   not given or not in the list */
static const lnl_OptValue *given(const lnl_Option *list,
                                 const lnl_OptValue *v, const char *name) {
  for (; list->name != NULL; list++, v++)
    if (strcmp(list->name, name) == 0)
      return v->type != 0 ? v : NULL;
  return NULL;
}

/* The same for an option that is true or false, otherwise if not given */
static int flag(const lnl_Option *list, const lnl_OptValue *v,
                const char *name, int otherwise) {
  const lnl_OptValue *o = given(list, v, name);
  return o != NULL ? o->b : otherwise;
}

/* Reads the options table at argument arg. rcond is the part of the largest
   singular value up to which one counts as 0: LAPACK takes another number
   for 1, for more and for NaN without a word, and for 0 and less the
   machine precision (#295). */
static void readOptions(lua_State *L, int arg, const char *fname,
                        const lnl_Option *list, Options *o) {
  lnl_OptValue v[MOST_OPTIONS] = {{0}, {0}, {0}, {0}};
  const lnl_OptValue *rcond, *tol;
  lnl_checkOptions(L, arg, fname, list, v);
  o->unchecked = !flag(list, v, "check_finite", 1);
  o->overwrite = flag(list, v, "overwrite", 0);
  o->full = flag(list, v, "full", 0);
  o->upper = flag(list, v, "upper", 0);
  o->vectors = flag(list, v, "vectors", 1);
  rcond = given(list, v, "rcond");
  o->rcond = rcond != NULL ? rcond->n : -1.0;
  if (rcond != NULL && !(rcond->n >= 0.0 && rcond->n < 1.0))
    lnl_error(L, fname, "option 'rcond' must be at least 0 and less than 1, "
              "got %s", lnl_pushNumber(L, rcond->n));
  tol = given(list, v, "tol");
  o->tol = tol != NULL ? tol->n : -1.0;
  if (tol != NULL && !(tol->n >= 0.0))
    lnl_error(L, fname, "option 'tol' must be at least 0, got %s",
              lnl_pushNumber(L, tol->n));
}

/* The factor of the largest singular value for an m x n matrix: the
   option, or max(m, n) times the machine precision as in NumPy's lstsq */
static double cutoff(const Options *o, int64_t m, int64_t n) {
  return o->rcond >= 0.0 ? o->rcond
    : (double)(m > n ? m : n) * DBL_EPSILON;
}

/* Argument 1 (A) is a matrix with elements, and square if a hint for one
   that is not square is given, which may be empty */
static void checkMatrix(lua_State *L, const char *fname, const nl_Array *a,
                        const char *square) {
  const int64_t *n = nl_arrayShape(a);
  lnl_checkMatrix(L, fname, a, square != NULL ? "" : "; A:expand(2) is a "
                  "matrix with one column", "; there are no stacked "
                  "matrices");
  if (n[0] == 0 || n[1] == 0)
    lnl_error(L, fname, "A has no elements (shape %s)",
              lnl_pushShape(L, 2, n));
  if (square != NULL && n[0] != n[1])
    lnl_error(L, fname, "A must be square, got shape %s%s",
              lnl_pushShape(L, 2, n), square);
}

/* Argument 2 (b) holds right-hand sides for the matrix a: a vector or the
   columns of a matrix, as long as a has rows */
static void checkSides(lua_State *L, const char *fname, const nl_Array *a,
                       const nl_Array *b) {
  const int64_t *na = nl_arrayShape(a), *nb = nl_arrayShape(b);
  if (b->ndim > 2)
    lnl_error(L, fname, "b has shape %s; it is a vector or a matrix whose "
              "columns are right-hand sides",
              lnl_pushShape(L, b->ndim, nb));
  if (nl_arrayCount(b) == 0)
    lnl_error(L, fname, "b has no elements (shape %s)",
              lnl_pushShape(L, b->ndim, nb));
  if (na[0] != nb[0])
    lnl_error(L, fname, "A has %s, but b has %s (shapes %s and %s)",
              pushLength(L, a, na[0], "rows"),
              pushLength(L, b, nb[0], "rows"), lnl_pushShape(L, 2, na),
              lnl_pushShape(L, b->ndim, nb));
}

/* What the computation ended with */
typedef struct Outcome {
  int rc;                       /* a status; anything but NL_OK ends it */
  int64_t info;                 /* of the LAPACK routine */
  const char *which;            /* the argument that bad belongs to, if the
                                   function checks several */
  nl_NotFinite bad;
} Outcome;

/* After lnl_callDrop: 0 if there is a result. Otherwise it pushes nil, the
   message and, if LAPACK has run, info, and returns their number; the
   results that were made, all arrays above the stack index top, give up
   their memory at once. routine is the name without the letter of the
   dtype, what the message for info > 0, with up to two %I for info.
   Raises the error for a lack of memory. */
static int failed(lnl_Call *call, const Outcome *e, int top,
                  const Options *o, int dtype, const char *routine,
                  const char *what) {
  lua_State *L = call->L;
  const LUAI_UACINT info = (LUAI_UACINT)e->info;
  int k;
  if (e->rc == NL_OK && info == 0)
    return 0;
  for (k = lua_gettop(L); k > top; k--) {
    nl_Array *r = lnl_testArray(L, k);
    if (r != NULL)
      drop(r);
  }
  if (e->rc == NL_ENOTFINITE)
    return lnl_pushNotFinite(L, e->which, &e->bad);
  if (e->rc == NL_ENOMEM)
    return lnl_error(L, call->fname, "not enough memory for the workspace");
  if (e->rc != NL_OK)                           /* never: all is checked */
    return refused(call, e->rc);
  lua_pushnil(L);
  if (info > 0)
    lua_pushfstring(L, what, info, info);
  else {
    char name[16], text[BE_INFO_MESSAGE_SIZE];
    snprintf(name, sizeof name, "%c%s", dtype == NL_COMPLEX128 ? 'z' : 'd',
             routine);
    be_infoMessage(text, sizeof text, name, e->info, o->unchecked);
    lua_pushstring(L, text);
  }
  lua_pushinteger(L, (lua_Integer)info);
  return 3;
}

#define SINGULAR "singular matrix: U(%I,%I) = 0"
#define NOSVD "the singular values did not converge (info = %I)"
#define INDEFINITE "not positive definite: the leading minor of order %I " \
  "is not positive"
#define NOEIG "the eigenvalues did not converge (info = %I)"

/* to := from, with the check for NaN and infinity. Returns NL_OK or
   NL_ENOTFINITE. */
static int load(lnl_Call *call, const Options *o, const nl_Array *to,
                const nl_Array *from, nl_NotFinite *bad) {
  nl_ConvCtx none = {NULL};
  return o->unchecked ? lnl_convertInto(call, to, from, &none)
    : nl_finiteCopy(to, from, bad);
}

/* Makes *use a matrix of dtype with the elements of a that LAPACK may
   overwrite: a copy in *copy, or a itself if the option overwrite is set
   and LAPACK can work in it. As load, or NL_ENOMEM. */
static int loadMatrix(lnl_Call *call, const Options *o, const nl_Array *a,
                      int dtype, nl_Array *copy, const nl_Array **use,
                      nl_NotFinite *bad) {
  int rc;
  *use = a;
  if (o->overwrite && a->dtype == dtype && !nl_arrayReadOnly(a)
      && fits(a, MATRIX))
    return o->unchecked ? NL_OK : nl_finiteCheck(a, bad);
  *use = copy;
  rc = nl_arrayNew(copy, dtype, 2, nl_arrayShape(a), 0, &call->lowMemory);
  return rc != NL_OK ? rc : load(call, o, copy, a, bad);
}

/* *v := the rows i to i + m - 1 (from 0) of the n columns j to j + n - 1 of
   the matrix a, or of the vector a if ndim is 1, in column order */
static int part(nl_Array *v, const nl_Array *a, int32_t ndim, int64_t i,
                int64_t m, int64_t j, int64_t n) {
  const int64_t shape[2] = {m, n};
  const int64_t *s = nl_arrayStrides(a);
  return nl_arrayView(v, a->buffer, a->offset + i * s[0]
                      + (a->ndim > 1 ? j * s[1] : 0), a->dtype, ndim, shape,
                      s, 0);
}

/* ---- solve -------------------------------------------------------------- */

/***
Solves the linear system `A x = b` for a square matrix.
`b` is a vector, or a matrix whose columns are right-hand sides; the result
has its shape. One call with many columns costs far less than many calls.
Computed by the LU decomposition with row exchanges.

If the matrix is singular, so that there is no solution or no single one,
the function returns `nil`, a message and the place of the zero. It sees
that only if the elimination meets an exact 0. A matrix that is nearly
singular gives a solution without a warning, whose digits may all be wrong;
`cond(A)` tells how many digits are lost.

`assert(linalg.solve(A, b))` stops the script with the message. Without it,
`linalg.solve(A, b):sum()` on a singular matrix reports only "attempt to
index a nil value".

A script that solves with one matrix again and again, where the right-hand
sides are not known together, factors it once with `numlu.lapack.getrf` and
calls `getrs`.
LAPACK: `dgesv`, `zgesv` · NumPy: `np.linalg.solve(a, b)` (raises
`LinAlgError`) · MATLAB: `A \ b`
@function solve
@param A a square matrix (`numlu.array`)
@param b the right-hand sides, a vector or a matrix with as many elements or
rows as `A` has
@tparam[opt] table opts `check_finite = false` leaves out the search for NaN
and infinity in `A` and `b`; `overwrite = true` lets the function work in
the memory of `A`, whose elements are undefined afterwards, `b` stays as it
is
@return the solution, a new array, float64 or complex128; or `nil`
@treturn string with `nil`: what is wrong with the data
@treturn integer with `nil`: LAPACK's `info`; missing if there is a NaN or
an infinity
@raise an `error()` for shapes that do not fit, arrays without elements, a
storage type and wrong options
@usage local linalg = numlu.linalg
local A = numlu.array{{2, 1}, {4, 4}}
print(assert(linalg.solve(A, numlu.array{4, 12})))
--> numlu.array<float64>(2)
-->   1.0  2.0
print(linalg.solve(numlu.ones(2, 2), numlu.array{1, 2}))
--> nil  singular matrix: U(2,2) = 0  2
*/
static int l_solve(lua_State *L) {
  static const char fname[] = "numlu.linalg.solve";
  static const int args[2] = {1, 2};
  lnl_Call call;
  Options o;
  Outcome e = {NL_OK, 0, "A", {0, 0, 0.0}};
  const nl_Array *a[2], *lu, *x;
  nl_ArrayStore held1, held2, copy, ipiv;
  nl_Array *const ops[2] = {&held1.a, &held2.a};
  int top, k, dtype = NL_FLOAT64;
  lnl_callBegin(L, &call, fname);
  for (k = 0; k < 2; k++)
    a[k] = lnl_checkArray(L, k + 1, fname);
  readOptions(L, 3, fname, bothOptions, &o);
  checkMatrix(L, fname, a[0], "; numlu.linalg.lstsq takes any shape");
  checkSides(L, fname, a[0], a[1]);
  for (k = 0; k < 2; k++)
    dtype = computing(L, fname, a[k], dtype);
  top = lua_gettop(L);
  x = lnl_newArray(&call, dtype, a[1]->ndim, nl_arrayShape(a[1]), 0);
  copy.a.buffer = ipiv.a.buffer = NULL;
  lnl_callHold(&call, 2, args, ops);
  e.rc = nl_arrayNew(&ipiv.a, NL_INT64, 1, nl_arrayShape(ops[0]), 0,
                     &call.lowMemory);
  if (e.rc == NL_OK)
    e.rc = loadMatrix(&call, &o, ops[0], dtype, &copy.a, &lu, &e.bad);
  if (e.rc == NL_OK) {
    e.which = "b";
    e.rc = load(&call, &o, x, ops[1], &e.bad);
  }
  if (e.rc == NL_OK)
    e.rc = be_gesv(lu, &ipiv.a, x, &e.info);
  drop(&copy.a);
  drop(&ipiv.a);
  lnl_callDrop(&call);
  k = failed(&call, &e, top, &o, dtype, "gesv", SINGULAR);
  return k > 0 ? k : 1;
}

/* ---- lstsq -------------------------------------------------------------- */

/* The sum of |w(i, j)|^2 over the rows i from n + 1 on, for every column j
   of w (or the vector w), into the vector res, or into *one if res is
   NULL */
static int residuals(const nl_Array *w, int64_t n, const nl_Array *res,
                     double *one) {
  const int64_t rows = nl_arrayShape(w)[0] - n;
  const int64_t sides = w->ndim > 1 ? nl_arrayShape(w)[1] : 1;
  int64_t j;
  for (j = 0; j < sides; j++) {
    nl_ArrayStore tail;
    nl_Complex sum;
    int rc = part(&tail.a, w, 1, n, rows, j, 1);
    if (rc == NL_OK) {
      rc = be_dot(1, &tail.a, &tail.a, &sum);
      nl_arrayRelease(&tail.a);
    }
    if (rc != NL_OK)
      return rc;
    if (res != NULL)
      one = (double *)(void *)nl_arrayData(res) + j;
    *one = sum.re;
  }
  return NL_OK;
}

/***
Least-squares solution of `A x = b` for a matrix of any shape: the `x` with
the smallest `|A x - b|`.
Typical use is fitting a model with a few parameters to many measured
values: every row of `A` and `b` is a measurement, every column of `A` a term
of the model. If many `x` are equally good, because `A` has fewer rows than
columns or columns that depend on each other, the result is the one of the
smallest length. `b` may be a matrix; every column is then solved for
itself.

`A` is m × n. `rank` is the number of singular values greater than `rcond`
times the largest one; the others count as 0. A rank smaller than `n` means
that the data do not determine all parameters. `rcond` is max(m, n) times
the machine precision (2.2e-16) without the option; 0 leaves out only zeros.

`res` is `|A x - b|²`, the sum of the squared deviations, one number for
every right-hand side. It is `nil` if `rank < n` or `m <= n`.
LAPACK: `dgelsd`, `zgelsd` · NumPy: `np.linalg.lstsq(a, b)` (gives an empty
array in place of the `nil`) · MATLAB: `A \ b` for a matrix of full rank
@function lstsq
@param A a matrix (`numlu.array`)
@param b the right-hand sides, a vector or a matrix with as many elements or
rows as `A` has rows
@tparam[opt] table opts `rcond`: a number from 0 up to, but not including,
1; `check_finite` and `overwrite` as in `solve`
@return the solution `x`, a new array with n elements or n rows, float64 or
complex128; or `nil`
@return `res`: a number for a vector `b`, a float64 vector for a matrix, or
`nil`. If `x` is `nil`, a message
@return `rank`, an integer. If `x` is `nil`, LAPACK's `info`, or nothing if
there is a NaN or an infinity
@return the singular values of `A`, descending, a new float64 vector
@raise an `error()` for shapes that do not fit, arrays without elements, a
storage type and wrong options
@usage -- the line c1 + c2 t through four points
local t = numlu.array{0, 1, 2, 3}
local y = numlu.array{1, 3, 4, 4}
local A = numlu.stack({numlu.ones(4), t}, 2)
local c, res, rank = assert(numlu.linalg.lstsq(A, y))
print(c)
--> numlu.array<float64>(2)
-->   1.5  1.0
print(("%.3f"):format(res), rank)               --> 1.000  2
*/
static int l_lstsq(lua_State *L) {
  static const char fname[] = "numlu.linalg.lstsq";
  static const int args[2] = {1, 2};
  lnl_Call call;
  Options o;
  Outcome e = {NL_OK, 0, "A", {0, 0, 0.0}};
  const nl_Array *a[2], *work, *x, *s, *res = NULL;
  nl_ArrayStore held1, held2, copy, sides, rows;
  nl_Array *const ops[2] = {&held1.a, &held2.a};
  int64_t m, n, rank = 0, shape[2];
  int32_t ndim;
  double rcond, one = 0.0;
  int top, k, dtype = NL_FLOAT64;
  lnl_callBegin(L, &call, fname);
  for (k = 0; k < 2; k++)
    a[k] = lnl_checkArray(L, k + 1, fname);
  readOptions(L, 3, fname, rcondOptions, &o);
  checkMatrix(L, fname, a[0], NULL);
  checkSides(L, fname, a[0], a[1]);
  for (k = 0; k < 2; k++)
    dtype = computing(L, fname, a[k], dtype);
  m = nl_arrayShape(a[0])[0];
  n = nl_arrayShape(a[0])[1];
  ndim = a[1]->ndim;
  shape[0] = n;
  shape[1] = ndim > 1 ? nl_arrayShape(a[1])[1] : 1;
  rcond = cutoff(&o, m, n);
  if (rcond == 0.0)
    rcond = DBL_MIN;            /* LAPACK takes 0 for "not given" */
  top = lua_gettop(L);
  x = lnl_newArray(&call, dtype, ndim, shape, 0);               /* top + 1 */
  s = lnl_newArray(&call, NL_FLOAT64, 1, m < n ? &m : &n, 0);   /* top + 2 */
  if (m > n && ndim > 1)
    res = lnl_newArray(&call, NL_FLOAT64, 1, &shape[1], 0);     /* top + 3 */
  copy.a.buffer = sides.a.buffer = rows.a.buffer = NULL;
  lnl_callHold(&call, 2, args, ops);
  e.rc = loadMatrix(&call, &o, ops[0], dtype, &copy.a, &a[0], &e.bad);
  /* gelsd reads m rows of right-hand sides and writes n rows of the
     solution: in x if it is long enough, otherwise in sides */
  work = x;
  if (e.rc == NL_OK && m > n) {
    work = &sides.a;
    e.rc = nl_arrayNew(&sides.a, dtype, ndim, nl_arrayShape(ops[1]), 0,
                       &call.lowMemory);
  }
  if (e.rc == NL_OK)
    e.rc = part(&rows.a, work, ndim, 0, m, 0, shape[1]);
  if (e.rc == NL_OK) {
    e.which = "b";
    e.rc = load(&call, &o, &rows.a, ops[1], &e.bad);
  }
  if (e.rc == NL_OK)
    e.rc = be_gelsd(a[0], work, s, rcond, &call.lowMemory, &rank, &e.info);
  if (e.rc == NL_OK && e.info == 0 && m > n) {
    nl_ConvCtx none = {NULL};
    drop(&rows.a);
    e.rc = part(&rows.a, work, ndim, 0, n, 0, shape[1]);
    if (e.rc == NL_OK)
      e.rc = lnl_convertInto(&call, x, &rows.a, &none);
    if (e.rc == NL_OK)
      e.rc = residuals(work, n, res, &one);
  }
  drop(&copy.a);
  drop(&rows.a);
  drop(&sides.a);
  lnl_callDrop(&call);
  k = failed(&call, &e, top, &o, dtype, "gelsd", NOSVD);
  if (k > 0)
    return k;
  lua_pushvalue(L, top + 1);
  if (m <= n || rank < n)
    lua_pushnil(L);
  else if (ndim > 1)
    lua_pushvalue(L, top + 3);
  else
    lua_pushnumber(L, one);
  lua_pushinteger(L, (lua_Integer)rank);
  lua_pushvalue(L, top + 2);
  return 4;
}

/* ---- inv ---------------------------------------------------------------- */

/* r := the inverse of a, in the dtype of r. e->info > 0: a is singular. */
static void inverse(lnl_Call *call, const Options *o, const nl_Array *a,
                    const nl_Array *r, Outcome *e) {
  nl_ArrayStore ipiv;
  e->rc = nl_arrayNew(&ipiv.a, NL_INT64, 1, nl_arrayShape(a), 0,
                      &call->lowMemory);
  if (e->rc == NL_OK)
    e->rc = load(call, o, r, a, &e->bad);
  if (e->rc == NL_OK)
    e->rc = be_getrf(r, &ipiv.a, &e->info);
  if (e->rc == NL_OK && e->info == 0)
    e->rc = be_getri(r, &ipiv.a, &call->lowMemory, &e->info, NULL);
  drop(&ipiv.a);
}

/***
Inverse of a square matrix.
To solve `A x = b`, take `solve(A, b)`: it is faster and more accurate than
`inv(A)` times `b`. A nearly singular matrix gives an inverse without a
warning, as in `solve`.
LAPACK: `dgetrf` with `dgetri`, `zgetrf` with `zgetri` · NumPy:
`np.linalg.inv(a)` (raises `LinAlgError`) · MATLAB: `inv(A)`
@function inv
@param A a square matrix (`numlu.array`)
@tparam[opt] table opts `check_finite` and `overwrite` as in `solve`; the
inverse is computed in the new array, so `overwrite` saves nothing here
@return the inverse, a new array, float64 or complex128; or `nil`
@treturn string with `nil`: what is wrong with the data
@treturn integer with `nil`: LAPACK's `info`; missing if there is a NaN or
an infinity
@raise an `error()` for an array that is no square matrix, one without
elements, a storage type and wrong options
@usage print(assert(numlu.linalg.inv(numlu.array{{2, 1}, {4, 4}})))
--> numlu.array<float64>(2, 2)
-->    1.00  -0.25
-->   -1.00   0.50
*/
static int l_inv(lua_State *L) {
  static const char fname[] = "numlu.linalg.inv";
  static const int arg = 1;
  lnl_Call call;
  Options o;
  Outcome e = {NL_OK, 0, NULL, {0, 0, 0.0}};
  const nl_Array *a, *r;
  nl_ArrayStore held;
  nl_Array *const ops[1] = {&held.a};
  int top, k, dtype;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  readOptions(L, 2, fname, bothOptions, &o);
  checkMatrix(L, fname, a, "; numlu.linalg.pinv takes any shape");
  dtype = computing(L, fname, a, NL_FLOAT64);
  top = lua_gettop(L);
  r = lnl_newArray(&call, dtype, 2, nl_arrayShape(a), 0);
  lnl_callHold(&call, 1, &arg, ops);
  inverse(&call, &o, ops[0], r, &e);
  lnl_callDrop(&call);
  k = failed(&call, &e, top, &o, dtype, "getrf", SINGULAR);
  return k > 0 ? k : 1;
}

/* ---- pinv --------------------------------------------------------------- */

/* r := V(:, 1:k) diag(1 / s) U(:, 1:k)^H for the k singular values greater
   than rcond times the largest one; overwrites u */
static int fromFactors(const nl_Array *u, const nl_Array *s,
                       const nl_Array *vt, double rcond,
                       const nl_Array *r) {
  const double *sv = (const double *)(const void *)nl_arrayData(s);
  const int64_t m = nl_arrayShape(u)[0], n = nl_arrayShape(vt)[1];
  nl_ArrayStore left, right;
  int64_t k;
  int rc;
  /* NaN, which only an infinity that was not looked for gives, is not
     smaller, so that the result is NaN and not 0 */
  for (k = 0; k < nl_arrayShape(s)[0] && !(sv[k] <= rcond * sv[0]); k++) {
    nl_ArrayStore column;
    rc = part(&column.a, u, 1, 0, m, k, 1);
    if (rc == NL_OK) {
      rc = be_scal(nl_complex(1.0 / sv[k], 0.0), 1, &column.a);
      nl_arrayRelease(&column.a);
    }
    if (rc != NL_OK)
      return rc;
  }
  rc = part(&left.a, vt, 2, 0, k, 0, n);
  if (rc != NL_OK)
    return rc;
  rc = part(&right.a, u, 2, 0, m, 0, k);
  if (rc == NL_OK) {
    rc = be_gemm(BE_CONJTRANS, BE_CONJTRANS, one, &left.a, &right.a, zero,
                 r);
    nl_arrayRelease(&right.a);
  }
  nl_arrayRelease(&left.a);
  return rc;
}

/***
Pseudoinverse of a matrix of any shape and rank (Moore-Penrose).
For an m × n matrix it is n × m. `pinv(A)` times `b` is the least-squares
solution of `A x = b` with the smallest length, which `lstsq` computes
faster; for a square matrix that is not singular it is the inverse.

Singular values up to `rcond` times the largest one count as 0; without the
option `rcond` is max(m, n) times the machine precision (2.2e-16), as in
`lstsq`.
LAPACK: `dgesdd`, `zgesdd` · NumPy: `np.linalg.pinv(a)` (its `rcond` is 1e-15
unless given) · MATLAB: `pinv(A)`
@function pinv
@param A a matrix (`numlu.array`)
@tparam[opt] table opts `rcond`: a number from 0 up to, but not including,
1; `check_finite` and `overwrite` as in `solve`
@return the pseudoinverse, a new array, float64 or complex128; or `nil`
@treturn string with `nil`: what is wrong with the data
@treturn integer with `nil`: LAPACK's `info`; missing if there is a NaN or
an infinity
@raise an `error()` for an array that is no matrix, one without elements, a
storage type and wrong options
@usage print(assert(numlu.linalg.pinv(numlu.array{{2, 0}, {0, 0}, {0, 4}})))
--> numlu.array<float64>(2, 3)
-->   0.50  0.00  0.00
-->   0.00  0.00  0.25
*/
static int l_pinv(lua_State *L) {
  static const char fname[] = "numlu.linalg.pinv";
  static const int arg = 1;
  lnl_Call call;
  Options o;
  Outcome e = {NL_OK, 0, NULL, {0, 0, 0.0}};
  const nl_Array *a, *r;
  nl_ArrayStore held, copy, u, s, vt;
  nl_Array *const ops[1] = {&held.a};
  int64_t m, n, k, shape[2];
  int top, count, dtype;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  readOptions(L, 2, fname, rcondOptions, &o);
  checkMatrix(L, fname, a, NULL);
  dtype = computing(L, fname, a, NL_FLOAT64);
  m = nl_arrayShape(a)[0];
  n = nl_arrayShape(a)[1];
  k = m < n ? m : n;
  shape[0] = n;
  shape[1] = m;
  top = lua_gettop(L);
  r = lnl_newArray(&call, dtype, 2, shape, 0);
  copy.a.buffer = u.a.buffer = s.a.buffer = vt.a.buffer = NULL;
  lnl_callHold(&call, 1, &arg, ops);
  e.rc = nl_arrayNew(&s.a, NL_FLOAT64, 1, &k, 0, &call.lowMemory);
  if (e.rc == NL_OK) {
    shape[0] = m;
    shape[1] = k;
    e.rc = nl_arrayNew(&u.a, dtype, 2, shape, 0, &call.lowMemory);
  }
  if (e.rc == NL_OK) {
    shape[0] = k;
    shape[1] = n;
    e.rc = nl_arrayNew(&vt.a, dtype, 2, shape, 0, &call.lowMemory);
  }
  if (e.rc == NL_OK)
    e.rc = loadMatrix(&call, &o, ops[0], dtype, &copy.a, &a, &e.bad);
  if (e.rc == NL_OK)
    e.rc = be_gesdd(BE_ECONOMY, a, &s.a, &u.a, &vt.a, &call.lowMemory,
                    &e.info);
  if (e.rc == NL_OK && e.info == 0)
    e.rc = fromFactors(&u.a, &s.a, &vt.a, cutoff(&o, m, n), r);
  drop(&copy.a);
  drop(&u.a);
  drop(&s.a);
  drop(&vt.a);
  lnl_callDrop(&call);
  count = failed(&call, &e, top, &o, dtype, "gesdd", NOSVD);
  return count > 0 ? count : 1;
}

/* ---- det ---------------------------------------------------------------- */

/* z with its power of two taken out and added to *power: the larger part is
   in [0.5, 1) afterwards. 0, NaN and infinity stay as they are. */
static nl_Complex scaled(nl_Complex z, int64_t *power) {
  const double re = fabs(z.re), im = fabs(z.im), size = re > im ? re : im;
  int twos;
  if (!(size > 0.0) || !nl_isfinite(size))
    return z;
  (void)frexp(size, &twos);
  *power += twos;
  return nl_complex(ldexp(z.re, -twos), ldexp(z.im, -twos));
}

/* The product of the diagonal of lu, with a sign for every row exchange in
   ipiv. Its power of two is kept apart, so that very large and very small
   factors do not leave the range of double on the way to a determinant that
   is in it; the digits are those of the plain product. 0 is never -0. */
static nl_Complex diagonalProduct(const nl_Array *lu, const nl_Array *ipiv) {
  const int64_t n = nl_arrayShape(lu)[0];
  const int64_t *p = (const int64_t *)(const void *)nl_arrayData(ipiv);
  const int64_t *s = nl_arrayStrides(lu);
  nl_Complex d = {1.0, 0.0};
  int64_t power = 0, k;
  int twos;
  for (k = 0; k < n; k++) {
    /* the stride of an axis of length 1 may be anything, but k is 0 then */
    const void *at = nl_arrayData(lu) + k * (s[0] + s[1]);
    const nl_Complex u = lu->dtype == NL_COMPLEX128 ? *(const nl_Complex *)at
      : nl_complex(*(const double *)at, 0.0);
    d = nl_cmul(d, scaled(p[k] != k + 1 ? nl_cneg(u) : u, &power));
    d = scaled(d, &power);
  }
  twos = power > 3000 ? 3000 : power < -3000 ? -3000 : (int)power;
  return nl_complex(ldexp(d.re, twos) + 0.0, ldexp(d.im, twos) + 0.0);
}

/***
Determinant of a square matrix.
0 for a singular matrix, which is no error here. Because of rounding, the
determinant of a matrix that is singular on paper is often a small number
instead, and how small says little: `det(A * 0.1)` of a 100 × 100 matrix is
1e-100 times `det(A)`. Whether a matrix is close to singular, `cond` tells.

The determinant of a large matrix is easily beyond the range of float64;
the result is then infinite or 0.
LAPACK: `dgetrf`, `zgetrf` · NumPy: `np.linalg.det(a)` · MATLAB: `det(A)`
@function det
@param A a square matrix (`numlu.array`)
@tparam[opt] table opts `check_finite` and `overwrite` as in `solve`
@return the determinant, a number, or an lcomplex value for complex128; or
`nil`
@treturn string with `nil`: where `A` has a NaN or an infinity
@raise an `error()` for an array that is no square matrix, one without
elements, a storage type and wrong options
@usage print(numlu.linalg.det(numlu.array{{2, 1}, {4, 4}}))  --> 4.0
*/
static int l_det(lua_State *L) {
  static const char fname[] = "numlu.linalg.det";
  static const int arg = 1;
  lnl_Call call;
  Options o;
  Outcome e = {NL_OK, 0, NULL, {0, 0, 0.0}};
  const nl_Array *a;
  nl_ArrayStore held, copy, ipiv;
  nl_Array *const ops[1] = {&held.a};
  lnl_Element value = {{0}};
  int k, dtype;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  readOptions(L, 2, fname, bothOptions, &o);
  checkMatrix(L, fname, a, "");
  dtype = computing(L, fname, a, NL_FLOAT64);
  copy.a.buffer = ipiv.a.buffer = NULL;
  lnl_callHold(&call, 1, &arg, ops);
  e.rc = nl_arrayNew(&ipiv.a, NL_INT64, 1, nl_arrayShape(ops[0]), 0,
                     &call.lowMemory);
  if (e.rc == NL_OK)
    e.rc = loadMatrix(&call, &o, ops[0], dtype, &copy.a, &a, &e.bad);
  if (e.rc == NL_OK)
    e.rc = be_getrf(a, &ipiv.a, &e.info);
  if (e.rc == NL_OK) {
    value.z = diagonalProduct(a, &ipiv.a);
    if (e.info > 0)             /* singular: the product is 0 */
      e.info = 0;
  }
  drop(&copy.a);
  drop(&ipiv.a);
  lnl_callDrop(&call);
  k = failed(&call, &e, lua_gettop(L), &o, dtype, "getrf", SINGULAR);
  if (k > 0)
    return k;
  lnl_pushElement(L, dtype, (const char *)&value);
  return 1;
}

/* ---- matrix_power ------------------------------------------------------- */

/* Writes the identity into the square matrix r, which is 0 */
static int identity(const nl_Array *r) {
  const nl_Complex e = {1.0, 0.0};              /* or the double 1.0 */
  const int64_t *n = nl_arrayShape(r), *s = nl_arrayStrides(r);
  const int64_t step = s[0] + s[1];
  nl_ArrayStore diagonal;
  nl_Iter it;
  int rc = nl_arrayView(&diagonal.a, r->buffer, r->offset, r->dtype, 1, n,
                        &step, 0);
  if (rc != NL_OK)
    return rc;
  rc = nl_iterInit(&it, &diagonal.a, 0, NULL, 0, NULL);
  if (rc == NL_OK) {
    nl_iterRuns(&it, nl_kernFill[r->dtype], (void *)(uintptr_t)&e);
    nl_iterFree(&it);
  }
  nl_arrayRelease(&diagonal.a);
  return rc;
}

/* r := a^p for p >= 2 by squaring: the bits of p from the second highest
   one on, each a square, and a product with a for a bit that is 1. Two
   matrices take the products in turn, r and *second, so that the last one
   lands in r; *second is made only for more than one product and released
   by the caller. */
static int power(lnl_Call *call, const nl_Array *a, uint64_t p,
                 const nl_Array *r, nl_Array *second) {
  const nl_Array *now = a;
  uint64_t bit = 1, q;
  int left = 0, rc = NL_OK;     /* the products still to come */
  for (q = p; q > 1; q >>= 1) {
    bit <<= 1;
    left += 1 + (int)(q & 1);
  }
  if (left > 1)
    rc = nl_arrayNew(second, r->dtype, 2, nl_arrayShape(r), 0,
                     &call->lowMemory);
  for (bit >>= 1; rc == NL_OK && bit > 0; bit >>= 1) {
    const nl_Array *to = --left % 2 == 0 ? r : second;
    rc = be_gemm(BE_NOTRANS, BE_NOTRANS, one, now, now, zero, to);
    now = to;
    if (rc == NL_OK && (p & bit) != 0) {
      to = --left % 2 == 0 ? r : second;
      rc = be_gemm(BE_NOTRANS, BE_NOTRANS, one, now, a, zero, to);
      now = to;
    }
  }
  return rc;
}

/***
Integer power of a square matrix: the matrix product of `n` factors `A`.
Computed by repeated squaring, so `n = 1000` takes 14 products. `n = 0`
gives the identity matrix, a negative `n` the power of the inverse. The
elementwise power is `A ^ n`.

With `n >= 0` NaN and infinity go through the products as in `matmul`, and
there is no `nil`. With `n < 0` they are looked for, as in `inv`, and a
singular matrix gives `nil`, a message and `info`.
NumPy: `np.linalg.matrix_power(a, n)` (int64 stays int64) · MATLAB: `A^n`
@function matrix_power
@param A a square matrix (`numlu.array`)
@int n the exponent
@tparam[opt] table opts `check_finite` as in `solve`, has an effect only
with `n < 0`
@return the power, a new array, float64 or complex128; or `nil`
@treturn string with `nil`: what is wrong with the data
@treturn integer with `nil`: LAPACK's `info`; missing if there is a NaN or
an infinity
@raise an `error()` for an array that is no square matrix, one without
elements, an exponent that is no integer, a storage type and wrong options
@usage local A = numlu.array{{1, 1}, {1, 0}}
print(numlu.linalg.matrix_power(A, 10))         -- Fibonacci's numbers
--> numlu.array<float64>(2, 2)
-->   89.0  55.0
-->   55.0  34.0
*/
static int l_matrix_power(lua_State *L) {
  static const char fname[] = "numlu.linalg.matrix_power";
  static const int arg = 1;
  lnl_Call call;
  Options o;
  Outcome e = {NL_OK, 0, NULL, {0, 0, 0.0}};
  const nl_Array *a, *r;
  nl_ArrayStore held, base, second;
  nl_Array *const ops[1] = {&held.a};
  nl_ConvCtx none = {NULL};
  lua_Integer n;
  uint64_t p;
  int top, k, dtype;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  n = lnl_checkInteger(L, 2);
  readOptions(L, 3, fname, checkOption, &o);
  checkMatrix(L, fname, a, "");
  dtype = computing(L, fname, a, NL_FLOAT64);
  p = n < 0 ? 0 - (uint64_t)n : (uint64_t)n;
  top = lua_gettop(L);
  r = lnl_newArray(&call, dtype, 2, nl_arrayShape(a), n == 0);
  base.a.buffer = second.a.buffer = NULL;
  lnl_callHold(&call, 1, &arg, ops);
  a = ops[0];
  if (n == 0)
    e.rc = identity(r);
  else if (n == -1)
    inverse(&call, &o, a, r, &e);
  else if (n == 1)
    e.rc = lnl_convertInto(&call, r, a, &none);
  else {
    if (n > 0)
      e.rc = prepare(&call, ops[0], dtype, MATRIX, &base.a, &a);
    else {
      a = &base.a;
      e.rc = nl_arrayNew(&base.a, dtype, 2, nl_arrayShape(r), 0,
                         &call.lowMemory);
      if (e.rc == NL_OK)
        inverse(&call, &o, ops[0], a, &e);
    }
    if (e.rc == NL_OK && e.info == 0)
      e.rc = power(&call, a, p, r, &second.a);
  }
  drop(&base.a);
  drop(&second.a);
  lnl_callDrop(&call);
  k = failed(&call, &e, top, &o, dtype, "getrf", SINGULAR);
  return k > 0 ? k : 1;
}

/* ---- lu, qr, cholesky --------------------------------------------------- */

/* LAPACK leaves two factors in one matrix. That matrix is always one of the
   results, so that the only copy of the argument is the one that the
   function returns. The matrices here are new, in column order. */

/* The element (i, j), from 0 */
static char *element(const nl_Array *a, int64_t i, int64_t j) {
  const int64_t *s = nl_arrayStrides(a);
  return nl_arrayData(a) + i * s[0] + j * s[1];
}

/* The rows from ... to - 1 of column j of the matrix r become 0 */
static void clear(const nl_Array *r, int64_t from, int64_t to, int64_t j) {
  if (from < to)
    memset(element(r, from, j), 0,
           (size_t)(to - from) * nl_dtype(r->dtype)->size);
}

/* The same rows of a, copied to their place in r */
static void copyRows(const nl_Array *r, const nl_Array *a, int64_t from,
                     int64_t to, int64_t j) {
  if (from < to)
    memcpy(element(r, from, j), element(a, from, j),
           (size_t)(to - from) * nl_dtype(r->dtype)->size);
}

/* Takes the matrix a of getrf or geqrf apart, which is one of the two
   results: copies the elements on and above its diagonal to upper, or those
   below it to lower, which may have fewer columns than a. */
static void split(const nl_Array *a, const nl_Array *lower,
                  const nl_Array *upper) {
  const int64_t m = nl_arrayShape(a)[0], n = nl_arrayShape(a)[1];
  const int64_t rows = nl_arrayShape(upper)[0];
  const int64_t columns = nl_arrayShape(lower)[1];
  int64_t j;
  if (nl_arrayData(a) == nl_arrayData(upper))
    for (j = 0; j < columns; j++)
      copyRows(lower, a, j + 1, m, j);
  else
    for (j = 0; j < n; j++)
      copyRows(upper, a, 0, j < rows ? j + 1 : rows, j);
}

/* The elements of r below its diagonal become 0 */
static void clearBelow(const nl_Array *r) {
  const int64_t m = nl_arrayShape(r)[0], n = nl_arrayShape(r)[1];
  int64_t j;
  for (j = 0; j < n; j++)
    clear(r, j + 1, m, j);
}

/* Those above the diagonal of r, which has no more columns than rows */
static void clearAbove(const nl_Array *r) {
  const int64_t n = nl_arrayShape(r)[1];
  int64_t j;
  for (j = 1; j < n; j++)
    clear(r, 0, j, j);
}

/* The diagonal of r, as before, becomes 1 */
static void unitDiagonal(const nl_Array *r) {
  const nl_Complex e = {1.0, 0.0};              /* or the double 1.0 */
  const int64_t n = nl_arrayShape(r)[1];
  int64_t j;
  for (j = 0; j < n; j++)
    memcpy(element(r, j, j), &e, nl_dtype(r->dtype)->size);
}

/* p := the permutation matrix P of A = P L U; p is float64, m x m and 0.
   getrf exchanged the rows k and ipiv(k) for k = 1, 2, ... in this order;
   row is space for m numbers. */
static void permutation(const nl_Array *p, const nl_Array *ipiv,
                        const nl_Array *row) {
  const int64_t m = nl_arrayShape(p)[0], n = nl_arrayShape(ipiv)[0];
  const int64_t *with = (const int64_t *)(const void *)nl_arrayData(ipiv);
  int64_t *from = (int64_t *)(void *)nl_arrayData(row);
  int64_t k;
  for (k = 0; k < m; k++)
    from[k] = k;
  for (k = 0; k < n; k++) {
    const int64_t i = with[k] - 1, old = from[k];
    if (i > k && i < m) {       /* never beyond m, but it is an address */
      from[k] = from[i];
      from[i] = old;
    }
  }
  /* row k of L U is the row from[k] of A */
  for (k = 0; k < m; k++)
    *(double *)(void *)element(p, from[k], k) = 1.0;
}

/***
LU decomposition with row exchanges: `A = P L U`.
For an m × n matrix and k = min(m, n), `P` is an m × m permutation matrix,
`L` an m × k matrix with ones on the diagonal and zeros above it, and `U` a
k × n matrix with zeros below the diagonal. No element of `L` is larger than
1 in magnitude (for complex128: than √2).

A singular matrix has a decomposition too, so there is no error: an element
on the diagonal of `U` is 0 then or, because of rounding, a small number.

To solve systems with the factors, use `numlu.lapack.getrf` and `getrs`,
which keep both in one matrix and the row exchanges in a short array. That is
also the way for a matrix with very many rows, because `P` has m² elements.
LAPACK: `dgetrf`, `zgetrf` · NumPy: `scipy.linalg.lu(a)` · MATLAB:
`[L, U, P] = lu(A)`, whose `P` is the transposed one (`P*A = L*U`)
@function lu
@param A a matrix (`numlu.array`)
@tparam[opt] table opts `check_finite` and `overwrite` as in `solve`; the
factors are computed in the new arrays, so `overwrite` saves nothing here
@return `P`, a new float64 array; or `nil`
@return `L`, a new array, float64 or complex128. If `P` is `nil`, a message:
where `A` has a NaN or an infinity
@return `U`, a new array of the same dtype
@raise an `error()` for an array that is no matrix, one without elements, a
storage type and wrong options
@usage local linalg = numlu.linalg
local P, L, U = assert(linalg.lu(numlu.array{{1, 3}, {2, 4}}))
print(P)
--> numlu.array<float64>(2, 2)
-->   0.0  1.0
-->   1.0  0.0
print(L)
--> numlu.array<float64>(2, 2)
-->   1.0  0.0
-->   0.5  1.0
print(U)
--> numlu.array<float64>(2, 2)
-->   2.0  4.0
-->   0.0  1.0
*/
static int l_lu(lua_State *L) {
  static const char fname[] = "numlu.linalg.lu";
  static const int arg = 1;
  lnl_Call call;
  Options o;
  Outcome e = {NL_OK, 0, NULL, {0, 0, 0.0}};
  const nl_Array *a, *p, *lower, *upper;
  nl_ArrayStore held, ipiv, row;
  nl_Array *const ops[1] = {&held.a};
  int64_t m, n, k, shape[2];
  int top, count, dtype;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  readOptions(L, 2, fname, bothOptions, &o);
  checkMatrix(L, fname, a, NULL);
  dtype = computing(L, fname, a, NL_FLOAT64);
  m = nl_arrayShape(a)[0];
  n = nl_arrayShape(a)[1];
  k = m < n ? m : n;
  top = lua_gettop(L);
  shape[0] = shape[1] = m;
  p = lnl_newArray(&call, NL_FLOAT64, 2, shape, 1);
  shape[1] = k;
  lower = lnl_newArray(&call, dtype, 2, shape, 0);
  shape[0] = k;
  shape[1] = n;
  upper = lnl_newArray(&call, dtype, 2, shape, 0);
  ipiv.a.buffer = row.a.buffer = NULL;
  lnl_callHold(&call, 1, &arg, ops);
  e.rc = nl_arrayNew(&ipiv.a, NL_INT64, 1, &k, 0, &call.lowMemory);
  if (e.rc == NL_OK)
    e.rc = nl_arrayNew(&row.a, NL_INT64, 1, &m, 0, &call.lowMemory);
  a = m < n ? upper : lower;                    /* the one as large as A */
  if (e.rc == NL_OK)
    e.rc = load(&call, &o, a, ops[0], &e.bad);
  if (e.rc == NL_OK)
    e.rc = be_getrf(a, &ipiv.a, &e.info);
  if (e.rc == NL_OK && e.info >= 0) {
    e.info = 0;                 /* a 0 on the diagonal of U is no error */
    split(a, lower, upper);
    clearAbove(lower);
    unitDiagonal(lower);
    clearBelow(upper);
    permutation(p, &ipiv.a, &row.a);
  }
  drop(&ipiv.a);
  drop(&row.a);
  lnl_callDrop(&call);
  count = failed(&call, &e, top, &o, dtype, "getrf", SINGULAR);
  return count > 0 ? count : 3;
}

/***
QR decomposition: `A = Q R` with orthonormal columns in `Q` and zeros below
the diagonal of `R`.
For an m × n matrix and k = min(m, n), `Q` is m × k and `R` is k × n. With
`{full = true}` `Q` is m × m and `R` m × n; the further columns of `Q`
complete the basis and the further rows of `R` are 0. For m <= n both are the
same.

The columns of `Q` are an orthonormal basis of what the columns of `A` span,
if these are independent. The signs are those of LAPACK, as in NumPy: an
element on the diagonal of `R` can be negative.
LAPACK: `dgeqrf` with `dorgqr`, `zgeqrf` with `zungqr` · NumPy:
`np.linalg.qr(a)`, `np.linalg.qr(a, mode="complete")` for the full form ·
MATLAB: `[Q, R] = qr(A, "econ")`, without `"econ"` the full form
@function qr
@param A a matrix (`numlu.array`)
@tparam[opt] table opts `full = true` gives the square `Q`; `check_finite`
and `overwrite` as in `solve`; the factors are computed in the new arrays, so
`overwrite` saves nothing here
@return `Q`, a new array, float64 or complex128; or `nil`
@return `R`, a new array of the same dtype. If `Q` is `nil`, a message: where
`A` has a NaN or an infinity
@raise an `error()` for an array that is no matrix, one without elements, a
storage type and wrong options
@usage local linalg = numlu.linalg
local A = numlu.array{{3, 1}, {4, 2}, {0, 2}}
local Q, R = assert(linalg.qr(A))
print(Q.shape[1], Q.shape[2], R.shape[1], R.shape[2])    --> 3  2  2  2
print(numlu.allclose(linalg.matmul(Q, R), A))            --> true
print(linalg.qr(A, {full = true}).shape[2])              --> 3
*/
static int l_qr(lua_State *L) {
  static const char fname[] = "numlu.linalg.qr";
  static const int arg = 1;
  lnl_Call call;
  Options o;
  Outcome e = {NL_OK, 0, NULL, {0, 0, 0.0}};
  const nl_Array *a, *q, *r;
  nl_ArrayStore held, tau, columns;
  nl_Array *const ops[1] = {&held.a};
  int64_t m, n, k, shape[2];
  int top, count, dtype;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  readOptions(L, 2, fname, fullOptions, &o);
  checkMatrix(L, fname, a, NULL);
  dtype = computing(L, fname, a, NL_FLOAT64);
  m = nl_arrayShape(a)[0];
  n = nl_arrayShape(a)[1];
  k = m < n ? m : n;
  top = lua_gettop(L);
  shape[0] = m;
  shape[1] = o.full ? m : k;
  q = lnl_newArray(&call, dtype, 2, shape, 0);
  shape[0] = shape[1];
  shape[1] = n;
  r = lnl_newArray(&call, dtype, 2, shape, 0);
  tau.a.buffer = columns.a.buffer = NULL;
  lnl_callHold(&call, 1, &arg, ops);
  e.rc = nl_arrayNew(&tau.a, dtype, 1, &k, 0, &call.lowMemory);
  a = r;                                        /* as large as A */
  if (e.rc == NL_OK && m >= n) {
    e.rc = part(&columns.a, q, 2, 0, m, 0, n);  /* so are these of Q */
    a = &columns.a;
  }
  if (e.rc == NL_OK)
    e.rc = load(&call, &o, a, ops[0], &e.bad);
  if (e.rc == NL_OK)
    e.rc = be_geqrf(a, &tau.a, &call.lowMemory, &e.info);
  if (e.rc == NL_OK && e.info == 0) {
    split(a, q, r);
    clearBelow(r);
    e.rc = be_orgqr(q, &tau.a, &call.lowMemory, &e.info);
  }
  drop(&tau.a);
  drop(&columns.a);
  lnl_callDrop(&call);
  count = failed(&call, &e, top, &o, dtype, "geqrf", "");
  return count > 0 ? count : 2;
}

/***
Cholesky decomposition of a symmetric or Hermitian matrix that is positive
definite: `A = L Lᴴ` with a lower triangular matrix `L`, whose diagonal is
positive.
With `{upper = true}` the result is the upper triangular `U` of `A = Uᴴ U`.

Only one triangle of `A` is read, the lower one or, with `{upper = true}`,
the upper one; the other is taken as its mirror image, without a check. The
same holds for an imaginary part on the diagonal, which counts as 0. NaN and
infinity are looked for in the whole matrix.

If the matrix is not positive definite, the function returns `nil`, a message
and the order of the first leading block whose determinant is not positive.
This is also the usual test for "positive definite". A covariance matrix of
columns that depend on each other is on the border, and rounding decides.

To solve systems with the factor, use `numlu.lapack.potrf` and `potrs`; their
default is the upper triangle.
LAPACK: `dpotrf`, `zpotrf` · NumPy: `np.linalg.cholesky(a)` (raises
`LinAlgError`; the keyword `upper` exists too) · MATLAB: `chol(A)` gives the
upper factor, `chol(A, "lower")` the lower one
@function cholesky
@param A a square matrix (`numlu.array`)
@tparam[opt] table opts `upper = true` reads and returns the upper triangle;
`check_finite` and `overwrite` as in `solve`; the factor is computed in the
new array, so `overwrite` saves nothing here
@return the factor, a new array, float64 or complex128; or `nil`
@treturn string with `nil`: what is wrong with the data
@treturn integer with `nil`: LAPACK's `info`; missing if there is a NaN or
an infinity
@raise an `error()` for an array that is no square matrix, one without
elements, a storage type and wrong options
@usage local linalg = numlu.linalg
print(assert(linalg.cholesky(numlu.array{{4, 2}, {2, 10}})))
--> numlu.array<float64>(2, 2)
-->   2.0  0.0
-->   1.0  3.0
print(linalg.cholesky(numlu.array{{1, 2}, {2, 1}}))
--> nil  not positive definite: the leading minor of order 2 is not positive  2
*/
static int l_cholesky(lua_State *L) {
  static const char fname[] = "numlu.linalg.cholesky";
  static const int arg = 1;
  lnl_Call call;
  Options o;
  Outcome e = {NL_OK, 0, NULL, {0, 0, 0.0}};
  const nl_Array *a, *r;
  nl_ArrayStore held;
  nl_Array *const ops[1] = {&held.a};
  int top, count, dtype;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  readOptions(L, 2, fname, upperOptions, &o);
  checkMatrix(L, fname, a, "");
  dtype = computing(L, fname, a, NL_FLOAT64);
  top = lua_gettop(L);
  r = lnl_newArray(&call, dtype, 2, nl_arrayShape(a), 0);
  lnl_callHold(&call, 1, &arg, ops);
  e.rc = load(&call, &o, r, ops[0], &e.bad);
  if (e.rc == NL_OK)
    e.rc = be_potrf(o.upper ? BE_UPPER : BE_LOWER, r, &e.info);
  if (e.rc == NL_OK && e.info == 0) {
    if (o.upper)
      clearBelow(r);
    else
      clearAbove(r);
  }
  lnl_callDrop(&call);
  count = failed(&call, &e, top, &o, dtype, "potrf", INDEFINITE);
  return count > 0 ? count : 1;
}

/* ---- svd ---------------------------------------------------------------- */

/* r := a^H, both new matrices of the same dtype */
static int adjointInto(const nl_Array *r, const nl_Array *a) {
  const int64_t *s = nl_arrayStrides(a);
  const int64_t turned[2] = {s[1], s[0]};
  nl_ArrayStore t;
  const nl_Array *const in[1] = {&t.a};
  nl_ConvCtx none = {NULL};
  nl_Iter it;
  int rc = nl_arrayView(&t.a, a->buffer, a->offset, a->dtype, 2,
                        nl_arrayShape(r), turned, 0);
  if (rc != NL_OK)
    return rc;
  rc = nl_iterInit(&it, r, 1, in, 0, NULL);     /* r is new: no copies */
  if (rc == NL_OK) {
    nl_iterRuns(&it, nl_kernConj[r->dtype] != NULL ? nl_kernConj[r->dtype]
                : nl_kernConvert[r->dtype][r->dtype], &none);
    nl_iterFree(&it);
  }
  nl_arrayRelease(&t.a);
  return rc;
}

/***
Singular value decomposition: `A = U diag(s) Vᴴ` with orthonormal columns in
`U` and `V` and the singular values `s`, which are not negative and descend.
For an m × n matrix and k = min(m, n), `U` is m × k, `s` has k elements and
`V` is n × k. With `{full = true}` `U` is m × m and `V` n × n; the further
columns complete the bases. `U * s:expand(1)` multiplies the columns of `U`
by the singular values (not with `full` if m > n).

**The third result is `V`**, whose columns are the right singular vectors, as
in MATLAB. NumPy and LAPACK return `Vᴴ`; that is `V:adjoint()`.

The singular values tell how `A` acts: the largest is the most that `A`
stretches a vector (`norm(A, 2)`), the number of those that are not close to
0 is the rank (`rank`), and the largest divided by the smallest is the
condition number (`cond`). With `{vectors = false}` the function returns only
them, in about half the time.

Each pair of columns `U(":", j)` and `V(":", j)` is determined only up to a
common sign, or for complex128 a common factor of magnitude 1; the function
gives those of LAPACK.
LAPACK: `dgesdd`, `zgesdd` · NumPy: `np.linalg.svd(a, full_matrices=False)`
(the full form is its default), `np.linalg.svdvals(a)` · MATLAB:
`[U, S, V] = svd(A, "econ")`, without `"econ"` the full form
@function svd
@param A a matrix (`numlu.array`)
@tparam[opt] table opts `full = true` gives the square `U` and `V`;
`vectors = false` gives only `s`, also with `full`; `check_finite` and
`overwrite` as in `solve`
@return `U`, a new array, float64 or complex128; with `vectors = false`
`s`; or `nil`
@return `s`, a new float64 vector. If the first result is `nil`, a message
@return `V`, a new array of the dtype of `U`. If the first result is `nil`,
LAPACK's `info`, or nothing if there is a NaN or an infinity
@raise an `error()` for an array that is no matrix, one without elements, a
storage type and wrong options
@usage local linalg = numlu.linalg
local A = numlu.array{{2, 0}, {0, -3}, {0, 0}}
local U, s, V = assert(linalg.svd(A))
print(s)
--> numlu.array<float64>(2)
-->   3.0  2.0
print(numlu.allclose(linalg.matmul(U * s:expand(1), V:adjoint()), A))
--> true
print(linalg.svd(A, {vectors = false}))
--> numlu.array<float64>(2)
-->   3.0  2.0
*/
static int l_svd(lua_State *L) {
  static const char fname[] = "numlu.linalg.svd";
  static const int arg = 1;
  lnl_Call call;
  Options o;
  Outcome e = {NL_OK, 0, NULL, {0, 0, 0.0}};
  const nl_Array *a, *s, *u = NULL, *v = NULL;
  nl_ArrayStore held, copy, vt;
  nl_Array *const ops[1] = {&held.a};
  int64_t m, n, k, shape[2];
  int top, count, dtype;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  readOptions(L, 2, fname, svdOptions, &o);
  checkMatrix(L, fname, a, NULL);
  dtype = computing(L, fname, a, NL_FLOAT64);
  m = nl_arrayShape(a)[0];
  n = nl_arrayShape(a)[1];
  k = m < n ? m : n;
  top = lua_gettop(L);
  if (o.vectors) {
    shape[0] = m;
    shape[1] = o.full ? m : k;
    u = lnl_newArray(&call, dtype, 2, shape, 0);
  }
  s = lnl_newArray(&call, NL_FLOAT64, 1, &k, 0);
  if (o.vectors) {
    shape[0] = n;
    shape[1] = o.full ? n : k;
    v = lnl_newArray(&call, dtype, 2, shape, 0);
  }
  copy.a.buffer = vt.a.buffer = NULL;
  lnl_callHold(&call, 1, &arg, ops);
  e.rc = loadMatrix(&call, &o, ops[0], dtype, &copy.a, &a, &e.bad);
  if (e.rc == NL_OK && o.vectors) {
    shape[0] = shape[1];
    shape[1] = n;
    e.rc = nl_arrayNew(&vt.a, dtype, 2, shape, 0, &call.lowMemory);
  }
  if (e.rc == NL_OK)
    e.rc = be_gesdd(!o.vectors ? BE_NOVECTORS : o.full ? BE_ALLVECTORS
                    : BE_ECONOMY, a, s, u, o.vectors ? &vt.a : NULL,
                    &call.lowMemory, &e.info);
  if (e.rc == NL_OK && e.info == 0 && o.vectors)
    e.rc = adjointInto(v, &vt.a);
  drop(&copy.a);
  drop(&vt.a);
  lnl_callDrop(&call);
  count = failed(&call, &e, top, &o, dtype, "gesdd", NOSVD);
  return count > 0 ? count : o.vectors ? 3 : 1;
}

/* ---- eig, eigh ---------------------------------------------------------- */

/* Writes the eigenvalues of a float64 matrix into w and, if v is not NULL,
   its eigenvectors into v, both complex128 and new. real has n rows in
   column order: the real parts of the eigenvalues, the imaginary parts and
   then the columns of geev, where the two of a conjugate pair hold the real
   and the imaginary part of the first vector. */
static void fromReal(const nl_Array *real, const nl_Array *w,
                     const nl_Array *v) {
  const int64_t n = nl_arrayShape(w)[0];
  const double *re = (const double *)(const void *)nl_arrayData(real);
  const double *im = re + n, *from = im + n;
  nl_Complex *value = (nl_Complex *)(void *)nl_arrayData(w), *to;
  int64_t i, j;
  for (j = 0; j < n; j++)
    value[j] = nl_complex(re[j], im[j]);
  if (v == NULL)
    return;
  to = (nl_Complex *)(void *)nl_arrayData(v);
  for (j = 0; j < n; j++, from += n, to += n) {
    if (im[j] == 0.0 || j + 1 == n)
      for (i = 0; i < n; i++)
        to[i] = nl_complex(from[i], 0.0);
    else {
      for (i = 0; i < n; i++) {
        to[i] = nl_complex(from[i], from[n + i]);
        to[n + i] = nl_complex(from[i], -from[n + i]);
      }
      j++;                      /* both of the pair are done */
      from += n;
      to += n;
    }
  }
}

/* geev for the float64 matrix a, which it overwrites: w and v (may be NULL)
   as in fromReal */
static void eigReal(lnl_Call *call, const nl_Array *a, const nl_Array *w,
                    const nl_Array *v, Outcome *e) {
  const int64_t n = nl_arrayShape(a)[0];
  const int64_t shape[2] = {n, v != NULL ? n + 2 : 2};
  nl_ArrayStore real, wr, wi, vr;
  wr.a.buffer = wi.a.buffer = vr.a.buffer = NULL;
  e->rc = nl_arrayNew(&real.a, NL_FLOAT64, 2, shape, 0, &call->lowMemory);
  if (e->rc == NL_OK)
    e->rc = part(&wr.a, &real.a, 1, 0, n, 0, 1);
  if (e->rc == NL_OK)
    e->rc = part(&wi.a, &real.a, 1, 0, n, 1, 1);
  if (e->rc == NL_OK && v != NULL)
    e->rc = part(&vr.a, &real.a, 2, 0, n, 2, n);
  if (e->rc == NL_OK)
    e->rc = be_geev(a, &wr.a, &wi.a, NULL, v != NULL ? &vr.a : NULL,
                    &call->lowMemory, &e->info, &e->bad);
  if (e->rc == NL_OK && e->info == 0)
    fromReal(&real.a, w, v);
  drop(&wr.a);
  drop(&wi.a);
  drop(&vr.a);
  drop(&real.a);
}

/***
Eigenvalues and eigenvectors of a square matrix: `A V = V diag(w)`.
The column `V(":", j)` belongs to `w[j]`, `A v = w[j] v`, and has the length
1. Its largest element is real; for a float64 matrix the sign is open.

**Both results are complex128, always**, also for a float64 matrix whose
eigenvalues are all real: the dtype of a result never depends on the values.
`w:real()` is the real part, and `w:imag():ne(0):any()` tells whether there is
another one. The eigenvalues come in no particular order, but of a float64
matrix the two of a conjugate pair stand together, the one with the positive
imaginary part first. The eigenvectors can depend on each other, if an
eigenvalue occurs several times: `V` is then singular or nearly so.

For a symmetric or Hermitian matrix take `eigh`, which is several times
faster, returns real eigenvalues in ascending order and orthonormal
eigenvectors.

`A` is always checked for NaN and infinity, and there is no option
`check_finite`, because the `geev` of oneMKL crashes or destroys memory with
them.
LAPACK: `dgeev`, `zgeev` · NumPy: `np.linalg.eig(a)` (float64 results if all
eigenvalues are real), `np.linalg.eigvals(a)` · MATLAB: `[V, D] = eig(A)`
@function eig
@param A a square matrix (`numlu.array`)
@tparam[opt] table opts `vectors = false` gives only `w`, in less time;
`overwrite` as in `solve`
@return the eigenvalues `w`, a new complex128 vector; or `nil`
@return the eigenvectors `V`, a new complex128 matrix, nothing with
`vectors = false`. If `w` is `nil`, a message
@treturn integer with `nil`: LAPACK's `info`; missing if there is a NaN or
an infinity
@raise an `error()` for an array that is no square matrix, one without
elements, a storage type and wrong options
@usage local linalg = numlu.linalg
local A = numlu.array{{0, 1}, {-4, 0}}
local w, V = assert(linalg.eig(A))
print(w)
--> numlu.array<complex128>(2)
-->   0.0+2.0i  0.0-2.0i
print(numlu.allclose(linalg.matmul(A, V), V * w:expand(1)))    --> true
print(linalg.eig(numlu.array{{1, 2}, {numlu.nan, 3}}))
--> nil  input contains NaN at (2, 1)
*/
static int l_eig(lua_State *L) {
  static const char fname[] = "numlu.linalg.eig";
  static const int arg = 1;
  lnl_Call call;
  Options o;
  Outcome e = {NL_OK, 0, NULL, {0, 0, 0.0}};
  const nl_Array *a, *w, *v = NULL;
  nl_ArrayStore held, copy;
  nl_Array *const ops[1] = {&held.a};
  int top, count, dtype;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  readOptions(L, 2, fname, eigOptions, &o);
  checkMatrix(L, fname, a, "");
  dtype = computing(L, fname, a, NL_FLOAT64);
  o.unchecked = 1;              /* the copy: be_geev always checks (M5) */
  top = lua_gettop(L);
  w = lnl_newArray(&call, NL_COMPLEX128, 1, nl_arrayShape(a), 0);
  if (o.vectors)
    v = lnl_newArray(&call, NL_COMPLEX128, 2, nl_arrayShape(a), 0);
  copy.a.buffer = NULL;
  lnl_callHold(&call, 1, &arg, ops);
  e.rc = loadMatrix(&call, &o, ops[0], dtype, &copy.a, &a, &e.bad);
  if (e.rc == NL_OK && dtype == NL_FLOAT64)
    eigReal(&call, a, w, v, &e);
  else if (e.rc == NL_OK)
    e.rc = be_geev(a, w, NULL, NULL, v, &call.lowMemory, &e.info, &e.bad);
  drop(&copy.a);
  lnl_callDrop(&call);
  count = failed(&call, &e, top, &o, dtype, "geev", NOEIG);
  return count > 0 ? count : o.vectors ? 2 : 1;
}

/***
Eigenvalues and eigenvectors of a symmetric or Hermitian matrix:
`A = V diag(w) Vᴴ` with orthonormal columns in `V` and real eigenvalues `w`,
which ascend.
The column `V(":", j)` belongs to `w[j]`. The last one belongs to the largest
eigenvalue; `w:flip()` and `V:flip(2)` are views in descending order.

Only one triangle of `A` is read, the lower one or, with `{upper = true}`,
the upper one; the other is taken as its mirror image, without a check. The
same holds for an imaginary part on the diagonal, which counts as 0. NaN and
infinity are looked for in the whole matrix. For a matrix that is not
symmetric the function computes the eigenvalues of another matrix; that one
needs `eig`.

Each column of `V` is determined only up to its sign, or for complex128 a
factor of magnitude 1; the function gives those of LAPACK. `numlu.lapack` has
the same computation as `syevd` and `heevd`, whose default is the upper
triangle.
LAPACK: `dsyevd`, `zheevd` · NumPy: `np.linalg.eigh(a)`, with
`UPLO="U"` for the upper triangle, `np.linalg.eigvalsh(a)` · MATLAB:
`[V, D] = eig(A)`, which looks whether `A` is symmetric
@function eigh
@param A a square matrix (`numlu.array`)
@tparam[opt] table opts `upper = true` reads the upper triangle;
`vectors = false` gives only `w`, in less time; `check_finite` and
`overwrite` as in `solve`; the eigenvectors are computed in the new array, so
`overwrite` saves memory only with `vectors = false`
@return the eigenvalues `w`, a new float64 vector; or `nil`
@return the eigenvectors `V`, a new matrix, float64 or complex128, nothing
with `vectors = false`. If `w` is `nil`, a message
@treturn integer with `nil`: LAPACK's `info`; missing if there is a NaN or
an infinity
@raise an `error()` for an array that is no square matrix, one without
elements, a storage type and wrong options
@usage local linalg = numlu.linalg
local A = numlu.array{{2, 1}, {1, 2}}
local w, V = assert(linalg.eigh(A))
print(numlu.allclose(w, numlu.array{1, 3}))              --> true
print(numlu.allclose(linalg.matmul(V * w:expand(1), V:adjoint()), A))
--> true
*/
static int l_eigh(lua_State *L) {
  static const char fname[] = "numlu.linalg.eigh";
  static const int arg = 1;
  lnl_Call call;
  Options o;
  Outcome e = {NL_OK, 0, NULL, {0, 0, 0.0}};
  const nl_Array *a, *w, *v = NULL;
  nl_ArrayStore held, copy;
  nl_Array *const ops[1] = {&held.a};
  int top, count, dtype;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  readOptions(L, 2, fname, eighOptions, &o);
  checkMatrix(L, fname, a, "");
  dtype = computing(L, fname, a, NL_FLOAT64);
  top = lua_gettop(L);
  w = lnl_newArray(&call, NL_FLOAT64, 1, nl_arrayShape(a), 0);
  if (o.vectors)
    v = lnl_newArray(&call, dtype, 2, nl_arrayShape(a), 0);
  copy.a.buffer = NULL;
  lnl_callHold(&call, 1, &arg, ops);
  if (o.vectors) {              /* LAPACK puts them in the matrix */
    a = v;
    e.rc = load(&call, &o, v, ops[0], &e.bad);
  } else
    e.rc = loadMatrix(&call, &o, ops[0], dtype, &copy.a, &a, &e.bad);
  if (e.rc == NL_OK)
    e.rc = be_syevd(o.upper ? BE_UPPER : BE_LOWER, o.vectors, a, w,
                    &call.lowMemory, &e.info);
  drop(&copy.a);
  lnl_callDrop(&call);
  count = failed(&call, &e, top, &o, dtype,
                 dtype == NL_COMPLEX128 ? "heevd" : "syevd", NOEIG);
  return count > 0 ? count : o.vectors ? 2 : 1;
}

/* ---- norm, cond, rank --------------------------------------------------- */

/* A number that the singular values s of a matrix of the shape n give; they
   descend, and there is at least one */
typedef double (*Measure)(const double *s, const int64_t *n,
                          const Options *o);

static double largest(const double *s, const int64_t *n, const Options *o) {
  (void)n;
  (void)o;
  return s[0];
}

/* Infinite also for a matrix of zeros, not 0 / 0 */
static double condition(const double *s, const int64_t *n,
                        const Options *o) {
  const double least = s[(n[0] < n[1] ? n[0] : n[1]) - 1];
  (void)o;
  return s[0] == 0.0 ? HUGE_VAL : s[0] / least;
}

/* How many are greater than the limit. NaN, which only an infinity that was
   not looked for gives, is not. */
static double counted(const double *s, const int64_t *n, const Options *o) {
  const int64_t k = n[0] < n[1] ? n[0] : n[1];
  const double tol = o->tol >= 0.0 ? o->tol : cutoff(o, n[0], n[1]) * s[0];
  int64_t r = 0;
  while (r < k && s[r] > tol)
    r++;
  return (double)r;
}

/* *r := f of the singular values of the matrix at argument 1, which was
   checked. Returns 0, or what failed() returns if there are none. */
static int measure(lnl_Call *call, const Options *o, int dtype, Measure f,
                   double *r) {
  static const int arg = 1;
  Outcome e = {NL_OK, 0, NULL, {0, 0, 0.0}};
  nl_ArrayStore held, copy, s;
  nl_Array *const ops[1] = {&held.a};
  const nl_Array *a;
  const int64_t *n;
  copy.a.buffer = s.a.buffer = NULL;
  lnl_callHold(call, 1, &arg, ops);
  n = nl_arrayShape(ops[0]);
  e.rc = nl_arrayNew(&s.a, NL_FLOAT64, 1, n[0] < n[1] ? &n[0] : &n[1], 0,
                     &call->lowMemory);
  if (e.rc == NL_OK)
    e.rc = loadMatrix(call, o, ops[0], dtype, &copy.a, &a, &e.bad);
  if (e.rc == NL_OK)
    e.rc = be_gesdd(BE_NOVECTORS, a, &s.a, NULL, NULL, &call->lowMemory,
                    &e.info);
  if (e.rc == NL_OK && e.info == 0)
    *r = f((const double *)(const void *)nl_arrayData(&s.a), n, o);
  drop(&copy.a);
  drop(&s.a);
  lnl_callDrop(call);
  return failed(call, &e, lua_gettop(call->L), o, dtype, "gesdd", NOSVD);
}

/* The norms that lange computes, by its letter: the largest sum of a column
   ('1') and of a row ('I'), the root of the sum of squares ('F') and the
   largest element ('M'). For a vector, which goes to it as a column, they
   are the 1-norm, -, the 2-norm and the maximum norm. */
#define SPECTRAL 0              /* the 2-norm of a matrix: not by lange */

/* The norm that the argument ord asks for, the second one */
static int checkOrder(lua_State *L, const char *fname, int matrix) {
  const char *got;
  size_t len;
  switch (lua_type(L, 2)) {
  case LUA_TNUMBER: {
    const double v = lua_tonumber(L, 2);
    if (v == 1.0)
      return '1';
    if (v == 2.0)
      return matrix ? SPECTRAL : 'F';
    if (v == HUGE_VAL)
      return matrix ? 'I' : 'M';
    got = lnl_pushNumber(L, v);
    break;
  }
  case LUA_TSTRING: {
    const char *name = lua_tolstring(L, 2, &len);
    if (matrix && len == 3 && memcmp(name, "fro", 3) == 0)
      return 'F';
    got = lua_pushfstring(L, "\"%s\"", lnl_pushShown(L, name, len));
    break;
  }
  default:                      /* left out, or the options */
    return 'F';
  }
  return lnl_error(L, fname, "ord must be %s, got %s", matrix
                   ? "1, 2, math.huge or \"fro\" for a matrix"
                   : "1, 2 or math.huge for a vector", got);
}

/* *r := the norm which of a vector or matrix a of any layout, by lange in
   dtype. Returns NL_OK or NL_ENOMEM. The Frobenius norm is that of all
   elements as one column: for a matrix lange rounds after every column, so
   that the norm of 2 x 2 ones would not be 2 (measured with MKL 2026.1,
   #301). */
static int plainNorm(lnl_Call *call, const nl_Array *a, int dtype, int which,
                     double *r) {
  const int whole = a->ndim == 1 || which == 'F';
  nl_ArrayStore copy, column;
  int rc;
  copy.a.buffer = column.a.buffer = NULL;
  rc = prepare(call, a, dtype, whole ? COLUMN : MATRIX, &copy.a, &a);
  if (rc == NL_OK && whole) {
    const int64_t shape[2] = {nl_arrayCount(a), 1};
    rc = nl_arrayView(&column.a, a->buffer, a->offset, dtype, 2, shape, NULL,
                      0);
    a = &column.a;
  }
  if (rc == NL_OK)
    rc = be_lange(which, a, &call->lowMemory, r);
  drop(&column.a);
  drop(&copy.a);
  return rc;
}

/***
Norm of a vector or a matrix: one number for its size.

For a vector `x`, `ord` is

- `2`, the default: the length, √(sum of `abs(x(i))²`);
- `1`: the sum of the `abs(x(i))`;
- `math.huge`: the largest `abs(x(i))`.

For a matrix `A` it is

- `"fro"`, the default: the Frobenius norm, √(sum of `abs(A(i, j))²`);
- `1`: the largest column sum of the `abs(A(i, j))`;
- `math.huge`: the largest row sum of the `abs(A(i, j))`;
- `2`: the largest singular value, the most that `A` stretches a vector.

`norm(A - B)` tells how far two arrays are apart. The squares do not overflow:
the norm of `{3e200, 4e200}` is 5e200, up to rounding. Every norm of an array
without elements is 0. For a complex element `abs` is its magnitude, while
`numlu.blas.asum` adds the magnitudes of its two parts.

Only the 2-norm of a matrix needs the singular values. It takes much longer
than the others, and only it looks for NaN and infinity and can return `nil`.
The other norms of an array with a NaN are NaN.

The norms of all columns of a matrix are `(A:abs() ^ 2):sum(1):sqrt()`, and an
array with more axes has the 2-norm `A:ravel():norm()`.
LAPACK: `dlange`, `zlange`; `dgesdd`, `zgesdd` for the 2-norm of a matrix ·
NumPy: `np.linalg.norm(x, ord)` (`np.inf` in place of `math.huge`; it has
more kinds of `ord` and `axis`) · Fortran: `norm2(x)` · MATLAB: `norm(A)` is
the 2-norm, `norm(A, "fro")` the Frobenius norm
@function norm
@param A a vector or a matrix (`numlu.array`)
@param[opt] ord `1`, `2` or `math.huge`, for a matrix also `"fro"`
@tparam[opt] table opts `check_finite` and `overwrite` as in `solve`; both
have an effect only on the 2-norm of a matrix. Without `ord` the table is the
second argument
@return the norm, a float; or `nil`
@treturn string with `nil`: what is wrong with the data
@treturn integer with `nil`: LAPACK's `info`; missing if there is a NaN or
an infinity
@raise an `error()` for an array with three or more axes, another `ord`, a
storage type and wrong options
@usage local linalg = numlu.linalg
print(linalg.norm(numlu.array{3, 4}))                  --> 5.0
local A = numlu.array{{1, -2}, {3, 4}}
print(A:norm(1), A:norm(math.huge))                    --> 6.0  7.0
print(("%.4f  %.4f"):format(A:norm(), A:norm(2)))      --> 5.4772  5.1167
*/
static int l_norm(lua_State *L) {
  static const char fname[] = "numlu.linalg.norm";
  static const int arg = 1;
  lnl_Call call;
  Options o;
  const nl_Array *a;
  double r = 0.0;
  int opts = 3, count = 0, dtype, which;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  if (lua_type(L, 2) == LUA_TTABLE) {           /* ord left out */
    opts = 2;
    luaL_argcheck(L, lua_isnoneornil(L, 3), 3,
                  "nothing follows the options table");
  } else if (!lua_isnoneornil(L, 2) && lua_type(L, 2) != LUA_TNUMBER
             && lua_type(L, 2) != LUA_TSTRING)
    return luaL_typeerror(L, 2, "ord or options table");
  readOptions(L, opts, fname, bothOptions, &o);
  if (a->ndim > 2)
    return lnl_error(L, fname, "A has shape %s; a norm is that of a vector "
                     "or a matrix, and A:ravel():norm() that of all elements",
                     lnl_pushShape(L, a->ndim, nl_arrayShape(a)));
  which = checkOrder(L, fname, a->ndim == 2);
  dtype = computing(L, fname, a, NL_FLOAT64);
  if (which != SPECTRAL) {
    Outcome e = {NL_OK, 0, NULL, {0, 0, 0.0}};
    nl_ArrayStore held;
    nl_Array *const ops[1] = {&held.a};
    lnl_callHold(&call, 1, &arg, ops);
    e.rc = plainNorm(&call, ops[0], dtype, which, &r);
    lnl_callDrop(&call);
    count = failed(&call, &e, lua_gettop(L), &o, dtype, "lange", "");
  } else if (nl_arrayCount(a) > 0)
    count = measure(&call, &o, dtype, largest, &r);
  if (count > 0)
    return count;
  lua_pushnumber(L, r);
  return 1;
}

/***
Condition number of a matrix in the 2-norm: its largest singular value
divided by the smallest.
It tells how much `solve(A, b)` can magnify a relative error in `A` or `b`.
With a condition number of 10^k about k of the 16 digits of float64 are lost;
from 1e16 on none is right. 1 is the best, for instance for a matrix with
orthonormal columns; that of a singular matrix is infinite or, because of
rounding, a number around 1e16 or more.

The matrix need not be square: for m × n it has min(m, n) singular values, and
the condition number is that of a least-squares problem. It depends on the
units: if the columns of `A` are of very different sizes, dividing each by its
norm often makes it much smaller.
LAPACK: `dgesdd`, `zgesdd` · NumPy: `np.linalg.cond(a)` · MATLAB: `cond(A)`
@function cond
@param A a matrix (`numlu.array`)
@tparam[opt] table opts `check_finite` and `overwrite` as in `solve`
@return the condition number, a float of at least 1, also `math.huge`; or
`nil`
@treturn string with `nil`: what is wrong with the data
@treturn integer with `nil`: LAPACK's `info`; missing if there is a NaN or
an infinity
@raise an `error()` for an array that is no matrix, one without elements, a
storage type and wrong options
@usage local linalg = numlu.linalg
print(linalg.cond(numlu.array{{2, 0}, {0, -8}}))       --> 4.0
print(linalg.cond(numlu.zeros(2, 2)))                  --> inf
*/
static int l_cond(lua_State *L) {
  static const char fname[] = "numlu.linalg.cond";
  lnl_Call call;
  Options o;
  const nl_Array *a;
  double r = 0.0;
  int count;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  readOptions(L, 2, fname, bothOptions, &o);
  checkMatrix(L, fname, a, NULL);
  count = measure(&call, &o, computing(L, fname, a, NL_FLOAT64), condition,
                  &r);
  if (count > 0)
    return count;
  lua_pushnumber(L, r);
  return 1;
}

/***
Rank of a matrix: how many of its columns (or rows) do not depend on each
other.
It is the number of singular values greater than `tol`. In float64 a matrix
whose columns depend on each other has small singular values in place of
zeros, so a limit is needed. Without the option it is the largest singular
value times max(m, n) times the machine precision (2.2e-16), which is right
for rounding errors. For measured data it is too small: random errors with the
standard deviation σ give singular values up to about σ (√m + √n), and `tol`
should be larger than that.

`tol` is compared with the singular values as they are, as in NumPy and
MATLAB, while `rcond` of `lstsq` and `pinv` is a part of the largest one.
LAPACK: `dgesdd`, `zgesdd` · NumPy: `np.linalg.matrix_rank(a, tol)` ·
MATLAB: `rank(A, tol)` (Fortran's `rank(a)` is the number of axes, `A.ndim`)
@function rank
@param A a matrix (`numlu.array`)
@tparam[opt] table opts `tol`: a number of at least 0; `check_finite` and
`overwrite` as in `solve`
@return the rank, an integer from 0 to min(m, n); or `nil`
@treturn string with `nil`: what is wrong with the data
@treturn integer with `nil`: LAPACK's `info`; missing if there is a NaN or
an infinity
@raise an `error()` for an array that is no matrix, one without elements, a
storage type and wrong options
@usage local linalg = numlu.linalg
local A = numlu.array{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}
print(linalg.rank(A), linalg.rank(numlu.eye(3)))       --> 2  3
print(linalg.rank(A, {tol = 5}))                       --> 1
*/
static int l_rank(lua_State *L) {
  static const char fname[] = "numlu.linalg.rank";
  lnl_Call call;
  Options o;
  const nl_Array *a;
  double r = 0.0;
  int count;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  readOptions(L, 2, fname, rankOptions, &o);
  checkMatrix(L, fname, a, NULL);
  count = measure(&call, &o, computing(L, fname, a, NL_FLOAT64), counted,
                  &r);
  if (count > 0)
    return count;
  lua_pushinteger(L, (lua_Integer)r);
  return 1;
}

/* ---- The submodule ------------------------------------------------------ */

const luaL_Reg lnl_linalgMethods[] = {
  {"det", l_det},
  {"inv", l_inv},
  {"matmul", l_matmul},
  {"norm", l_norm},
  {"solve", l_solve},
  {"trace", l_trace},
  {NULL, NULL}
};

const luaL_Reg lnl_linalgFuncs[] = {
  {"cholesky", l_cholesky},
  {"cond", l_cond},
  {"cross", l_cross},
  {"det", l_det},
  {"dot", l_dot},
  {"eig", l_eig},
  {"eigh", l_eigh},
  {"inv", l_inv},
  {"lstsq", l_lstsq},
  {"lu", l_lu},
  {"matmul", l_matmul},
  {"matrix_power", l_matrix_power},
  {"norm", l_norm},
  {"outer", l_outer},
  {"pinv", l_pinv},
  {"qr", l_qr},
  {"rank", l_rank},
  {"solve", l_solve},
  {"svd", l_svd},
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
