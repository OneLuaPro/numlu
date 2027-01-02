/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** belapack.h - the LAPACK routines of the backend and what each of them
** needs (tasks be-mkl and lapack-solve; design section 10, #59, #68, #115,
** #164, #291, #293; G121, G123)
**
** LAPACK is called through its Fortran interface (dgetri), never through
** LAPACKE, which allocates the workspace itself and has a switch for the
** whole process. A backend function around a routine goes this way:
**
** 1. its arguments through be_matrix or be_columns (beblas.h); a status
**    that is not NL_OK goes back to the caller;
** 2. be_threadArm();
** 3. if the routine has a workspace: the query, a call with lwork = -1
**    (and lrwork, liwork = -1 where they exist), which writes the best
**    length into the first element of each workspace; be_workQuery reads
**    it where it is a floating-point number. If info < 0 stop here;
** 4. be_workAlloc with the lengths, for rwork and iwork of a fixed length
**    with the formula of the LAPACK documentation; on NL_ENOMEM nothing
**    was computed and no array has changed;
** 5. the call itself, then be_workFree;
** 6. info goes back to the caller as LAPACK gave it; be_infoMessage
**    (bebase.h) makes the message for a negative one, with the name of
**    the routine.
**
** Integers of LAPACK are int64_t, as in ILP64: an int64 array is an
** integer array of LAPACK (ipiv), cast to MKL_INT * for the call. Numbers
** in an array that LAPACK takes as places in another one (the pivots of
** getrs and getri) are checked first, in a copy of the call's own: LAPACK
** checks none of them, and a wrong one is a wrong address.
*/

#ifndef BELAPACK_H
#define BELAPACK_H

#include "nlport.h"

#include <stddef.h>
#include <stdint.h>

#include "nlarray.h"
#include "nlselect.h"
#include "nlstatus.h"

/* ---- The workspace ------------------------------------------------------ */

/* The workspace of one call, in one block of nl_alloc, so that memstats and
   the leak tests see it. Every part is aligned to NL_ALIGN and has at least
   one element, so no pointer is NULL. The content is undefined. */
typedef struct be_Work {
  void *work;                   /* lwork elements of the dtype */
  double *rwork;                /* lrwork elements */
  int64_t *iwork;               /* liwork elements */
  int64_t lwork;
  int64_t lrwork;
  int64_t liwork;
  void *block;                  /* only for be_workFree */
  size_t size;
} be_Work;

/* The length that a workspace query wrote as a floating-point number: q
   rounded up, at least 1. INT64_MAX, which no block can have, for a number
   beyond int64_t and for NaN. Exact up to 2^53 elements (borrows
   nothing). */
int64_t be_workQuery(double q);

/* Allocates lwork elements of dtype, lrwork doubles and liwork integers of
   64 bits; a length below 1, also of a part the routine does not have,
   counts as 1. lowMemory is passed to nl_alloc (may be NULL). Returns
   NL_OK, NL_EINVAL if dtype is no dtype, or NL_ENOMEM, also for a size
   that no block can have; on failure w is empty. w is given up with
   be_workFree. */
int be_workAlloc(be_Work *w, int dtype, int64_t lwork, int64_t lrwork,
                 int64_t liwork, const nl_LowMemory *lowMemory);

/* Frees the workspace and leaves w empty. Safe after a failed be_workAlloc
   and twice. */
void be_workFree(be_Work *w);

/* ---- Linear systems (behind numlu.lapack and numlu.linalg) --------------
** One function per generic name, which picks the routine by the dtype of
** the matrix: float64 or complex128. Matrices are LAPACK-ready (be_matrix);
** b may be 1-D, one right-hand side (be_columns); ipiv is an int64 array
** with one axis and step 1. op is one of BE_NOTRANS, BE_TRANS and
** BE_CONJTRANS (beblas.h).
**
** They return NL_OK once LAPACK has run, and then *info is its info: 0, or
** i > 0 for what the routine says about the element i. Otherwise nothing
** was computed or written and *info is 0: NL_EINVAL for a dtype, a letter or
** a layout that does not fit, NL_ESHAPE for lengths that do not belong
** together, and where the function says so NL_ENOMEM and NL_EINDEX. They
** borrow every argument; that the written ones may be written and share no
** memory with the others is the caller's to check, as in beblas.h. */

#define BE_UPPER   'U'          /* uplo: the triangle that is read and */
#define BE_LOWER   'L'          /* written; the other one is not touched */
#define BE_NONUNIT 'N'          /* diag */
#define BE_UNIT    'U'          /* the diagonal is 1 and not read */

/* a = P L U, m x n, in place; ipiv takes min(m, n) pivots. info i: U(i, i)
   is 0; the factors are complete. */
int be_getrf(const nl_Array *a, const nl_Array *ipiv, int64_t *info);

/* Solves a x = b: a becomes its factors (be_getrf) and b the solution. info
   i: U(i, i) is 0, b is unchanged. */
int be_gesv(const nl_Array *a, const nl_Array *ipiv, const nl_Array *b,
            int64_t *info);

/* Solves op(a) x = b in place with the factors and pivots of be_getrf;
   info is always 0, a zero on the diagonal of U gives infinities and NaN.
   Copies the pivots: NL_ENOMEM if there is no room for them, NL_EINDEX if
   one of them is no row of a; *bad (may be NULL) is then the first such
   one and its place. */
int be_getrs(int op, const nl_Array *a, const nl_Array *ipiv,
             const nl_Array *b, const nl_LowMemory *lowMemory,
             int64_t *info, nl_BadIndex *bad);

/* a := the inverse, from the factors and pivots of be_getrf; the status as
   in be_getrs. info i: U(i, i) is 0, a still has the factors. */
int be_getri(const nl_Array *a, const nl_Array *ipiv,
             const nl_LowMemory *lowMemory, int64_t *info,
             nl_BadIndex *bad);

/* a = U^H U (BE_UPPER) or L L^H (BE_LOWER) in place for a Hermitian
   positive definite matrix. info i: the leading minor of order i is not
   positive, the factor is incomplete. */
int be_potrf(int uplo, const nl_Array *a, int64_t *info);

/* Solves a x = b in place with the factor of be_potrf; info is always 0 */
int be_potrs(int uplo, const nl_Array *a, const nl_Array *b, int64_t *info);

/* Solves op(a) x = b in place for a triangular matrix. info i: a(i, i) is
   0, b is unchanged. */
int be_trtrs(int uplo, int op, int diag, const nl_Array *a,
             const nl_Array *b, int64_t *info);

/* *r := a norm of the m x n matrix a: 'M' the largest |a(i, j)| (not a
   matrix norm in the strict sense), '1' the largest column sum, 'I' the
   largest row sum, 'F' the square root of the sum of squares; 0 if a has no
   elements. lange has no info. NL_ENOMEM only for 'I'. */
int be_lange(int norm, const nl_Array *a, const nl_LowMemory *lowMemory,
             double *r);

#endif /* BELAPACK_H */
