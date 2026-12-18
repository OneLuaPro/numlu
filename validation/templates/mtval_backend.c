/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** Backend half of the val-mkl-threads prototype (PLAN.md
** val-mkl-threads, design section 16): the MKL work of one lane and
** MKL's memory manager. Statically linked MKL has no DllMain on Windows,
** so the question is whether the buffers MKL keeps per thread are lost
** when a lane's thread ends. MKL comes statically, ILP64 and sequential
** from MKL::MKL through numlu::layer_backend. All functions may run in
** several threads at once; there is no state here except what MKL keeps.
*/

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "mkl.h"

#include "mtval_backend.h"

#if !defined(MKL_ILP64)
#error "mtval_backend.c needs MKL_ILP64 (from MKL::MKL)"
#endif
_Static_assert(sizeof(MKL_INT) == 8, "MKL_INT must have 64 bits (ILP64)");

/* Own xerbla (design section 10): prints nothing, returns, keeps nothing */
static void ownXerbla(const char *name, const int *num, const int len) {
  (void)name;
  (void)num;
  (void)len;
}

void mtbInit(void) {
  mkl_set_xerbla(ownXerbla);
}

/* ------------------------------------------------------------------------
** The work of one lane
*/

int mtbWork(int64_t n, double *resid) {
  MKL_INT N = (MKL_INT)n, nrhs = 1, info = -1;
  size_t nn = (size_t)n * (size_t)n;
  double *a, *b, *c, *x, *e;
  MKL_Complex16 *z;
  MKL_INT *ipiv;
  DFTI_DESCRIPTOR_HANDLE h = NULL;
  VSLStreamStatePtr s = NULL;
  double err = 0.0;
  int bad = 0;
  int64_t i, j;

  *resid = HUGE_VAL;
  if (n < 1 || n > 4096)
    return 1;
  a = malloc(nn * sizeof *a);
  b = malloc(nn * sizeof *b);
  c = malloc(nn * sizeof *c);
  x = malloc((size_t)n * sizeof *x);
  e = malloc(nn * sizeof *e);
  z = malloc(nn * sizeof *z);
  ipiv = malloc((size_t)n * sizeof *ipiv);
  if (!a || !b || !c || !x || !e || !z || !ipiv) {
    bad = 1;
    goto done;
  }

  /* A(i, j) = 1 / (i + j + 1) + n [i == j], column-major; B = A */
  for (j = 0; j < n; j++)
    for (i = 0; i < n; i++)
      a[i + j * n] = 1.0 / (double)(i + j + 1) + (i == j ? (double)n : 0.0);
  memcpy(b, a, nn * sizeof *a);

  /* C = A B */
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0, a,
              N, b, N, 0.0, c, N);

  /* x = row sums of A, so A \ x = (1, ..., 1); A is overwritten by its
     factors, so the copy in B is used */
  for (i = 0; i < n; i++) {
    double t = 0.0;
    for (j = 0; j < n; j++)
      t += b[i + j * n];
    x[i] = t;
  }
  memcpy(a, b, nn * sizeof *a);
  dgesv(&N, &nrhs, a, &N, ipiv, x, &N, &info);
  if (info != 0)
    bad = 1;
  for (i = 0; i < n; i++) {
    double d = fabs(x[i] - 1.0);
    if (!(d <= err))
      err = d;
  }

  /* exp of C / max(C), VML with the backend's mode */
  for (i = 0; i < (int64_t)nn; i++)
    c[i] = c[i] / (double)(n * n);
  vmdExp((MKL_INT)nn, c, e, VML_HA | VML_ERRMODE_IGNORE);

  /* complex FFT of length n * n, in place */
  for (i = 0; i < (int64_t)nn; i++) {
    z[i].real = e[i];
    z[i].imag = 0.0;
  }
  if (DftiCreateDescriptor(&h, DFTI_DOUBLE, DFTI_COMPLEX, 1, (MKL_LONG)nn)
          != DFTI_NO_ERROR
      || DftiCommitDescriptor(h) != DFTI_NO_ERROR
      || DftiComputeForward(h, z) != DFTI_NO_ERROR)
    bad = 1;
  if (h)
    DftiFreeDescriptor(&h);

  /* VSL: Philox stream, n * n Gaussian numbers */
  if (vslNewStream(&s, VSL_BRNG_PHILOX4X32X10, 42) != VSL_STATUS_OK
      || vdRngGaussian(VSL_RNG_METHOD_GAUSSIAN_ICDF, s, (MKL_INT)nn, e, 0.0,
                       1.0) != VSL_STATUS_OK)
    bad = 1;
  if (s)
    vslDeleteStream(&s);

done:
  free(a);
  free(b);
  free(c);
  free(x);
  free(e);
  free(z);
  free(ipiv);
  *resid = err;
  return bad || !(err <= 1e-10);
}

/* ------------------------------------------------------------------------
** MKL's memory manager
*/

int64_t mtbMemStat(int *buffers) {
  int nb = 0;
  MKL_INT64 bytes = mkl_mem_stat(&nb);
  if (buffers)
    *buffers = nb;
  return (int64_t)bytes;
}

int64_t mtbPeak(void) {
  return (int64_t)mkl_peak_mem_usage(MKL_PEAK_MEM);
}

int mtbPeakEnable(void) {
  return (int)mkl_peak_mem_usage(MKL_PEAK_MEM_ENABLE);
}

void mtbThreadFree(void) {
  mkl_thread_free_buffers();
}

void mtbFreeAll(void) {
  mkl_free_buffers();
}

int mtbDisableFastMM(void) {
  return mkl_disable_fast_mm();
}

int mtbCbwrAfter(const char *op) {
  double r;
  int nb;
  if (strcmp(op, "none") == 0)
    ;
  else if (strcmp(op, "disable_fast_mm") == 0)
    (void)mkl_disable_fast_mm();
  else if (strcmp(op, "thread_free_buffers") == 0)
    mkl_thread_free_buffers();
  else if (strcmp(op, "free_buffers") == 0)
    mkl_free_buffers();
  else if (strcmp(op, "mem_stat") == 0)
    (void)mkl_mem_stat(&nb);
  else if (strcmp(op, "peak_enable") == 0)
    (void)mkl_peak_mem_usage(MKL_PEAK_MEM_ENABLE);
  else if (strcmp(op, "work") == 0)
    (void)mtbWork(8, &r);
  else
    return -1000;
  return mkl_cbwr_set(MKL_CBWR_COMPATIBLE);
}
