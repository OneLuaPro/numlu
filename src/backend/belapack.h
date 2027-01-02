/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** belapack.h - what every LAPACK routine of the backend needs (task
** be-mkl; design section 10, #59, #68, #115, #164, #291; G121)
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
** integer array of LAPACK (ipiv), cast to MKL_INT * for the call.
*/

#ifndef BELAPACK_H
#define BELAPACK_H

#include "nlport.h"

#include <stddef.h>
#include <stdint.h>

#include "nlstatus.h"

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

#endif /* BELAPACK_H */
