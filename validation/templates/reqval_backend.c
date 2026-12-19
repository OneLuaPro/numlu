/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** Backend half of the val-require prototype (PLAN.md val-require, design
** section 6): the one MKL call of numlu's load-time step (mkl_set_xerbla
** with an own xerbla that prints nothing), a LAPACK call that reaches
** xerbla, and mkl_cbwr_set to see that the load-time step leaves it
** free. MKL comes statically, ILP64 and sequential from MKL::MKL through
** numlu::layer_backend.
*/

#include <stdatomic.h>

#include "mkl.h"

#include "reqval_backend.h"

#if !defined(MKL_ILP64)
#error "reqval_backend.c needs MKL_ILP64 (from MKL::MKL)"
#endif
_Static_assert(sizeof(MKL_INT) == 8, "MKL_INT must have 64 bits (ILP64)");

/* Own xerbla (design section 10): prints nothing, returns; the count is
   atomic because lanes call it from many threads */
static atomic_llong xerblaCalls;

static void ownXerbla(const char *name, const int *num, const int len) {
  (void)name;
  (void)num;
  (void)len;
  atomic_fetch_add(&xerblaCalls, 1);
}

void rvbSetXerbla(void) {
  mkl_set_xerbla(ownXerbla);
}

long long rvbXerblaCalls(void) {
  return atomic_load(&xerblaCalls);
}

long long rvbBadCall(void) {
  double a[1] = {1}, b[1] = {1};
  MKL_INT ipiv[1];
  MKL_INT n = -1, nrhs = 1, lda = 1, ldb = 1, info = 0;
  dgesv(&n, &nrhs, a, &lda, ipiv, b, &ldb, &info);
  return (long long)info;
}

int rvbCbwrSet(void) {
  return mkl_cbwr_set(MKL_CBWR_COMPATIBLE) == MKL_CBWR_SUCCESS;
}

void rvbVersion(char *buf, int len) {
  mkl_get_version_string(buf, len);
}
