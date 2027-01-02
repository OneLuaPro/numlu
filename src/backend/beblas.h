/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** beblas.h - arrays as vectors and matrices of BLAS and LAPACK, and the
** BLAS routines (task be-mkl; design section 10, #59, #68, #115, #225,
** #291; G121)
**
** This header knows no MKL type, so the binding includes it next to
** bebase.h. It has two halves:
**
** - Views to BLAS and LAPACK. be_blasOne, be_blasTwo, be_matrix and
**   be_columns turn an nl_Array into the address, the lengths and the
**   increment or leading dimension that a routine takes, or say why that
**   is not possible. Nothing else computes an increment or an LDA. The
**   binding calls them to check its arguments (the reason goes into the
**   error message), the backend calls them again to compute.
** - The BLAS routines behind numlu.blas and the products of numlu.linalg,
**   one function per generic name, which picks the routine by the dtype:
**   float64 or complex128, the same in every argument.
**
** The routines check dtypes and shapes and return NL_EINVAL or NL_ESHAPE
** without computing; the binding checks before, with messages. What they
** do not check is the binding's: that the written argument may be written
** and shares no memory with the others. They read and write NaN and
** infinity as BLAS does. Scalars are nl_Complex; for float64 only the real
** part is read.
*/

#ifndef BEBLAS_H
#define BEBLAS_H

#include "nlport.h"

#include <stdint.h>

#include "nlarray.h"
#include "nlcomplex.h"
#include "nlstatus.h"

/* ---- Views to BLAS and LAPACK (section 10) ------------------------------ */

/* A 1-D array as BLAS takes it: n elements, p the lowest address of them,
   inc the increment in elements, never 0. For n <= 1 no step is taken and
   inc is 1. */
typedef struct be_Vector {
  void *p;
  int64_t n;
  int64_t inc;
} be_Vector;

/* A matrix as LAPACK and BLAS take it, in column order: m rows, n columns,
   p the element (1, 1), ld the leading dimension in elements, at least
   max(1, m) */
typedef struct be_Matrix {
  void *p;
  int64_t m;
  int64_t n;
  int64_t ld;
} be_Matrix;

/* The array x for a routine with one vector (nrm2, asum, scal, iamax):
   the increment is positive, so a view with a negative stride is walked
   from its last element to its first. For a routine with two vectors or a
   matrix (dot, axpy, copy, gemv, ger): be_blasTwo, where the increment
   keeps the sign of the stride; BLAS then starts at the other end, so its
   element i is the view's element i. Every stride fits but 0 on an axis
   longer than 1: some routines refuse the increment 0 silently.
   Returns NL_OK; NL_ESHAPE if x has more than one axis; NL_EINVAL for the
   stride 0, where a copy of x would fit, and for an array without a
   buffer. *why (may be NULL) is then the reason, a constant that
   completes "argument 1 (x): ", and NULL on success (borrows x). */
int be_blasOne(const nl_Array *x, be_Vector *v, const char **why);
int be_blasTwo(const nl_Array *x, be_Vector *v, const char **why);

/* The 1-based index that iamax found on be_blasOne(x), back in the order
   of the view x; 0 (x is empty) stays 0. Of equal magnitudes the routine
   gives the first it meets, so with a negative stride the last one of the
   view. */
int64_t be_iamaxBack(int64_t k, const nl_Array *x);

/* The array a as a matrix, if it is LAPACK-ready: two axes, the elements
   of a column next to each other, the columns in ascending order without
   sharing memory. So a whole matrix, a range of columns and a submatrix
   with step 1 fit; a transposed view, rows with a step, negative strides,
   the real or imaginary part of complex columns and stride 0 do not.
   Strides along an axis that is not walked (length 1, or no elements at
   all) do not count. Returns NL_OK; NL_ESHAPE if a has not two axes;
   NL_EINVAL for the layout, where a copy of a would fit, and for an array
   without a buffer; *why as above (borrows a). */
int be_matrix(const nl_Array *a, be_Matrix *m, const char **why);

/* As be_matrix, but a 1-D array is taken as a matrix with one column, if
   its elements are next to each other: right-hand sides, and the vectors
   that LAPACK reads and writes (ipiv, tau, w) */
int be_columns(const nl_Array *a, be_Matrix *m, const char **why);

/* ---- The BLAS routines -------------------------------------------------- */

/* op(A) in gemm and gemv, the letters of BLAS */
#define BE_NOTRANS   'N'        /* A */
#define BE_TRANS     'T'        /* the transpose */
#define BE_CONJTRANS 'C'        /* the conjugate transpose; for float64 the
                                   transpose */

/* All of them: NL_OK; NL_EINVAL for a dtype that is not float64 or
   complex128 or not the same in all arrays, an unknown op, or an array
   that does not fit (the functions above); NL_ESHAPE for lengths that do
   not belong together. Then nothing is written. They borrow every
   argument. */

/* C := alpha op(A) op(B) + beta C. With beta 0 the old elements of C are
   not read. If A and B have no elements, C := beta C. */
int be_gemm(int opA, int opB, nl_Complex alpha, const nl_Array *a,
            const nl_Array *b, nl_Complex beta, const nl_Array *c);

/* y := alpha op(A) x + beta y. With beta 0 the old elements of y are not
   read. If A has no elements, y := beta y, as in be_gemm; BLAS itself
   leaves y as it was. */
int be_gemv(int op, nl_Complex alpha, const nl_Array *a, const nl_Array *x,
            nl_Complex beta, const nl_Array *y);

/* A := alpha x y^T + A (ger, geru), or with conj y^H (gerc); conj does
   nothing for float64 */
int be_ger(int conj, nl_Complex alpha, const nl_Array *x,
           const nl_Array *y, const nl_Array *a);

/* *r := the sum of x(i) y(i) (dot, dotu), or with conj of conj(x(i)) y(i)
   (dotc); conj does nothing for float64, whose imaginary part is 0. 0 for
   empty vectors. */
int be_dot(int conj, const nl_Array *x, const nl_Array *y, nl_Complex *r);

/* y := a x + y */
int be_axpy(nl_Complex a, const nl_Array *x, const nl_Array *y);

/* y := x */
int be_copy(const nl_Array *x, const nl_Array *y);

/* x := a x; with isReal a real a for complex128 too, which multiplies the
   two parts on their own (zdscal), so that an infinite part makes no NaN
   of the other */
int be_scal(nl_Complex a, int isReal, const nl_Array *x);

/* *r := the 2-norm of x; the sum of |x(i)|, for complex128 of |re| + |im|
   (as BLAS defines it) */
int be_nrm2(const nl_Array *x, double *r);
int be_asum(const nl_Array *x, double *r);

/* *k := the 1-based index of the element with the largest |x(i)|, for
   complex128 |re| + |im|; 0 for an empty vector; of equal ones see
   be_iamaxBack */
int be_iamax(const nl_Array *x, int64_t *k);

#endif /* BEBLAS_H */
