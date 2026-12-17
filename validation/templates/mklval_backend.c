/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** Backend half of the val-mkl-link prototype (PLAN.md val-mkl-link,
** design sections 2, 6 and 14): one call each of dgemm, dgesv, vmdExp,
** a DFTI transform and a VSL Philox stream with a known result, the own
** xerbla, and the question which MKL calls block a later mkl_cbwr_set.
** MKL comes statically, ILP64 and sequential from MKL::MKL through
** numlu::layer_backend. The prototype is single-threaded: the xerbla
** record below is a plain static.
*/

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mkl.h"

#include "mklval_backend.h"

#if !defined(MKL_ILP64)
#error "mklval_backend.c needs MKL_ILP64 (from MKL::MKL)"
#endif
_Static_assert(sizeof(MKL_INT) == 8, "MKL_INT must have 64 bits (ILP64)");

/* ------------------------------------------------------------------------
** Own xerbla (design section 10): prints nothing, returns, remembers the
** last call for the check of mvbIlp64
*/

static int xerblaCalls = 0;
static int xerblaParam = 0;
static char xerblaName[16];

static void ownXerbla(const char *name, const int *num, const int len) {
  int n = len < (int)sizeof xerblaName - 1 ? len
                                           : (int)sizeof xerblaName - 1;
  if (n < 0)
    n = 0;
  memcpy(xerblaName, name, (size_t)n);
  while (n > 0 && xerblaName[n - 1] == ' ')
    n--;
  xerblaName[n] = '\0';
  xerblaParam = num ? *num : 0;
  xerblaCalls++;
}

void mvbInit(void) {
  mkl_set_xerbla(ownXerbla);
}

int mvbIntSize(void) {
  return (int)sizeof(MKL_INT);
}

void mvbHeaderVersion(char *buf, size_t len) {
  snprintf(buf, len, "%d.%d", __INTEL_MKL__, __INTEL_MKL_UPDATE__);
}

void mvbVersionString(char *buf, size_t len) {
  if (len > INT32_MAX)
    len = INT32_MAX;
  mkl_get_version_string(buf, (int)len);
}

/* ------------------------------------------------------------------------
** Checks
*/

int mvbGemm(char *msg, size_t len) {
  /* [1 2 3; 4 5 6] * [7 8; 9 10; 11 12] = [58 64; 139 154], column-major,
     exact in double */
  const double a[6] = {1, 4, 2, 5, 3, 6};
  const double b[6] = {7, 9, 11, 8, 10, 12};
  const double want[4] = {58, 139, 64, 154};
  double c[4] = {0, 0, 0, 0};
  int ok;
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 2, 2, 3, 1.0,
              a, 2, b, 3, 0.0, c, 2);
  ok = memcmp(c, want, sizeof c) == 0;
  snprintf(msg, len, "cblas_dgemm 2x3 * 3x2 = [%g %g; %g %g]%s", c[0],
           c[2], c[1], c[3], ok ? "" : " (want [58 64; 139 154])");
  return !ok;
}

int mvbGesv(char *msg, size_t len) {
  /* A x = b with A = [4 -2 1; -2 4 -2; 1 -2 4], x = (1, 2, 3) */
  double a[9] = {4, -2, 1, -2, 4, -2, 1, -2, 4};
  double b[3] = {3, 0, 9};
  MKL_INT ipiv[3] = {0, 0, 0};
  MKL_INT n = 3, nrhs = 1, lda = 3, ldb = 3, info = -99;
  double err = 0.0;
  int k, ok;
  dgesv(&n, &nrhs, a, &lda, ipiv, b, &ldb, &info);
  for (k = 0; k < 3; k++) {
    double e = fabs(b[k] - (double)(k + 1));
    if (e > err)
      err = e;
  }
  ok = info == 0 && err <= 1e-14 && ipiv[0] >= 1 && ipiv[0] <= 3;
  snprintf(msg, len, "dgesv 3x3: info %lld, x = (%.17g, %.17g, %.17g), "
           "max error %.3g, ipiv(1) = %lld", (long long)info, b[0], b[1],
           b[2], err, (long long)ipiv[0]);
  return !ok;
}

int mvbIlp64(char *msg, size_t len) {
  /* n = -(2^32) + 2: an ILP64 library sees a negative n and calls xerbla
     for parameter 1; an LP64 library would read the low word 2 and solve
     a 2x2 system */
  double a[4] = {1, 0, 0, 1};
  double b[2] = {1, 1};
  MKL_INT ipiv[2];
  MKL_INT n = (MKL_INT)(-(INT64_C(1) << 32) + 2);
  MKL_INT nrhs = 1, lda = 2, ldb = 2, info = 0;
  int before = xerblaCalls, ok;
  xerblaName[0] = '\0';
  dgesv(&n, &nrhs, a, &lda, ipiv, b, &ldb, &info);
  ok = info == -1 && xerblaCalls == before + 1 && xerblaParam == 1
    && strcmp(xerblaName, "DGESV") == 0;
  snprintf(msg, len, "dgesv with n = -2^32 + 2: info %lld, own xerbla "
           "called %d time(s) with \"%s\", parameter %d", (long long)info,
           xerblaCalls - before, xerblaName, xerblaParam);
  return !ok;
}

static uint64_t bitsOf(double x) {
  uint64_t u;
  memcpy(&u, &x, sizeof u);
  return u;
}

int mvbExp(char *msg, size_t len) {
  /* 1000 points in [-700, 700] against the C library's exp (both within
     1 ulp of the true value, so at most 2 apart), plus special values
     with the error mode "ignore": errno stays 0 */
  enum { N = 1000, S = 6 };
  double *x = malloc((N + S) * sizeof *x);
  double *y = malloc((N + S) * sizeof *y);
  const double spec[S] = {NAN, INFINITY, -INFINITY, 710.0, -746.0, 0.0};
  const double specWant[S] = {NAN, INFINITY, 0.0, INFINITY, 0.0, 1.0};
  uint64_t maxUlp = 0;
  int k, differ = 0, specOk = 1, errnoAfter, ok;
  if (x == NULL || y == NULL) {
    free(x);
    free(y);
    snprintf(msg, len, "vmdExp: out of memory");
    return 1;
  }
  for (k = 0; k < N; k++)
    x[k] = -700.0 + 1400.0 * (double)k / (double)(N - 1);
  for (k = 0; k < S; k++)
    x[N + k] = spec[k];
  errno = 0;
  vmdExp(N + S, x, y, VML_HA | VML_ERRMODE_IGNORE);
  errnoAfter = errno;
  for (k = 0; k < N; k++) {
    uint64_t u = bitsOf(y[k]), r = bitsOf(exp(x[k]));
    uint64_t d = u > r ? u - r : r - u;
    if (d != 0)
      differ++;
    if (d > maxUlp)
      maxUlp = d;
  }
  for (k = 0; k < S; k++) {
    double v = y[N + k], w = specWant[k];
    if (isnan(w) ? !isnan(v) : v != w)
      specOk = 0;
  }
  ok = maxUlp <= 2 && specOk && errnoAfter == 0;
  snprintf(msg, len, "vmdExp(VML_HA | VML_ERRMODE_IGNORE): %d of %d "
           "values differ from exp(), at most %llu ulp; NaN, Inf, -Inf, "
           "710, -746, 0 -> %g %g %g %g %g %g; errno %d", differ, N,
           (unsigned long long)maxUlp, y[N], y[N + 1], y[N + 2], y[N + 3],
           y[N + 4], y[N + 5], errnoAfter);
  free(x);
  free(y);
  return !ok;
}

int mvbFft(char *msg, size_t len) {
  /* complex forward transform of length 360 (2^3 3^2 5) against the
     plain DFT, twiddles reduced exactly modulo n */
  enum { N = 360 };
  const double twoPi = 6.283185307179586476925286766559;
  double *x = malloc(2 * N * sizeof *x);
  double *y = malloc(2 * N * sizeof *y);
  DFTI_DESCRIPTOR_HANDLE h = NULL;
  MKL_LONG st;
  double err = 0.0, scale = 0.0;
  int j, k, ok;
  if (x == NULL || y == NULL) {
    free(x);
    free(y);
    snprintf(msg, len, "DFTI: out of memory");
    return 1;
  }
  for (k = 0; k < N; k++) {
    x[2 * k] = cos(0.1 * k) + (double)k / N;
    x[2 * k + 1] = sin(0.37 * k);
  }
  st = DftiCreateDescriptor(&h, DFTI_DOUBLE, DFTI_COMPLEX, 1, (MKL_LONG)N);
  if (st == DFTI_NO_ERROR)
    st = DftiSetValue(h, DFTI_PLACEMENT, DFTI_NOT_INPLACE);
  if (st == DFTI_NO_ERROR)
    st = DftiCommitDescriptor(h);
  if (st == DFTI_NO_ERROR)
    st = DftiComputeForward(h, x, y);
  DftiFreeDescriptor(&h);
  if (st != DFTI_NO_ERROR) {
    snprintf(msg, len, "DFTI: status %ld: %s", (long)st,
             DftiErrorMessage(st));
    free(x);
    free(y);
    return 1;
  }
  for (j = 0; j < N; j++) {
    double re = 0.0, im = 0.0, e;
    for (k = 0; k < N; k++) {
      double t = -twoPi * (double)((j * k) % N) / N;
      double c = cos(t), s = sin(t);
      re += x[2 * k] * c - x[2 * k + 1] * s;
      im += x[2 * k] * s + x[2 * k + 1] * c;
    }
    e = hypot(y[2 * j] - re, y[2 * j + 1] - im);
    if (e > err)
      err = e;
    e = hypot(re, im);
    if (e > scale)
      scale = e;
  }
  ok = err <= 1e-12 * scale;
  snprintf(msg, len, "DFTI complex forward, n = %d: max error %.3g "
           "relative to max |X| %.3g", N, err / scale, scale);
  free(x);
  free(y);
  return !ok;
}

int mvbVsl(uint64_t words[4], char *msg, size_t len) {
  /* Philox as numlu seeds it (design section 11): key = seed, top counter
     word = stream; seed 20261217, stream 1 */
  const uint64_t seed = 20261217;
  const unsigned int p[6] = {(unsigned int)(seed & 0xffffffffu),
                             (unsigned int)(seed >> 32), 0, 0, 0, 1};
  unsigned MKL_INT64 r[4] = {0, 0, 0, 0};
  VSLStreamStatePtr s = NULL;
  int st, st2 = -1, k;
  st = vslNewStreamEx(&s, VSL_BRNG_PHILOX4X32X10, 6, p);
  if (st == VSL_STATUS_OK) {
    st2 = viRngUniformBits64(VSL_RNG_METHOD_UNIFORMBITS64_STD, s, 4, r);
    vslDeleteStream(&s);
  }
  for (k = 0; k < 4; k++)
    words[k] = (uint64_t)r[k];
  snprintf(msg, len, "vslNewStreamEx(Philox4x32-10) status %d, "
           "viRngUniformBits64 status %d", st, st2);
  return st != VSL_STATUS_OK || st2 != VSL_STATUS_OK;
}

void mvbGemmRun(int64_t n) {
  double *a = malloc((size_t)(n * n) * sizeof *a);
  double *b = malloc((size_t)(n * n) * sizeof *b);
  double *c = malloc((size_t)(n * n) * sizeof *c);
  int64_t k;
  if (a != NULL && b != NULL && c != NULL) {
    for (k = 0; k < n * n; k++) {
      a[k] = (double)(k % 7) - 3.0;
      b[k] = (double)(k % 5) - 2.0;
    }
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0,
                a, n, b, n, 0.0, c, n);
  }
  free(a);
  free(b);
  free(c);
}

/* ------------------------------------------------------------------------
** Single MKL calls without a check, for the load-time measurement and
** for mkl_cbwr_set after one call (design section 2: it works only
** before the first MKL call that sets up the dispatch)
*/

static void runOp(int op) {
  char buf[256];
  switch (op) {
  case 0:                       /* none: only what luaopen did */
    break;
  case 1:
    mkl_set_xerbla(ownXerbla);
    break;
  case 2:
    mkl_get_version_string(buf, (int)sizeof buf);
    break;
  case 3: {
    MKLVersion v;
    mkl_get_version(&v);
    break;
  }
  case 4:
    (void)mkl_cbwr_get(MKL_CBWR_ALL);
    break;
  case 5:
    mkl_free(mkl_malloc(64, 64));
    break;
  case 6:
    (void)mkl_get_max_threads();
    break;
  case 7: {
    int nbuf;
    (void)mkl_mem_stat(&nbuf);
    break;
  }
  case 8:
    mkl_free_buffers();
    break;
  case 9: {
    const double a[4] = {1, 2, 3, 4};
    double c[4];
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 2, 2, 2, 1.0,
                a, 2, a, 2, 0.0, c, 2);
    break;
  }
  case 10: {
    double a[4] = {2, 1, 1, 3}, b[2] = {1, 2};
    MKL_INT ipiv[2], n = 2, nrhs = 1, info;
    dgesv(&n, &nrhs, a, &n, ipiv, b, &n, &info);
    break;
  }
  case 11: {
    double x[64], y[64];
    int k;
    for (k = 0; k < 64; k++)
      x[k] = 0.25 * k;
    vmdExp(64, x, y, VML_HA | VML_ERRMODE_IGNORE);
    break;
  }
  case 12:
  case 13: {                    /* create only, or a whole transform */
    DFTI_DESCRIPTOR_HANDLE h = NULL;
    double x[2 * 360], y[2 * 360];
    MKL_LONG st;
    memset(x, 0, sizeof x);
    st = DftiCreateDescriptor(&h, DFTI_DOUBLE, DFTI_COMPLEX, 1,
                              (MKL_LONG)360);
    if (st == DFTI_NO_ERROR && op == 13) {
      st = DftiSetValue(h, DFTI_PLACEMENT, DFTI_NOT_INPLACE);
      if (st == DFTI_NO_ERROR)
        st = DftiCommitDescriptor(h);
      if (st == DFTI_NO_ERROR)
        DftiComputeForward(h, x, y);
    }
    DftiFreeDescriptor(&h);
    break;
  }
  case 14:
  case 15: {                    /* stream only, or stream and numbers */
    const unsigned int p[6] = {20261217, 0, 0, 0, 0, 1};
    unsigned MKL_INT64 r[4];
    VSLStreamStatePtr s = NULL;
    if (vslNewStreamEx(&s, VSL_BRNG_PHILOX4X32X10, 6, p)
        == VSL_STATUS_OK) {
      if (op == 15)
        viRngUniformBits64(VSL_RNG_METHOD_UNIFORMBITS64_STD, s, 4, r);
      vslDeleteStream(&s);
    }
    break;
  }
  default:
    break;
  }
}

/* The names the runner uses, in the order of the cases above */
static const char *const opNames[] = {
  "none", "set_xerbla", "get_version_string", "get_version", "cbwr_get",
  "malloc", "get_max_threads", "mem_stat", "free_buffers", "gemm",
  "gesv", "vmdExp", "dfti_create", "dfti", "vsl_newstream", "vsl", NULL
};

static int findOp(const char *op) {
  int k;
  for (k = 0; opNames[k] != NULL; k++)
    if (strcmp(op, opNames[k]) == 0)
      return k;
  return -1;
}

int mvbCall(const char *op) {
  int k = findOp(op);
  if (k < 0)
    return -1;
  runOp(k);
  return 0;
}

int mvbCbwrAfter(const char *op) {
  int k = findOp(op);
  if (k < 0)
    return -1000;
  runOp(k);
  return mkl_cbwr_set(MKL_CBWR_COMPATIBLE);
}

int mvbCbwrGet(void) {
  return mkl_cbwr_get(MKL_CBWR_ALL);
}

int mvbMaxThreads(void) {
  return mkl_get_max_threads();
}

int64_t mvbMemStat(int *buffers) {
  return (int64_t)mkl_mem_stat(buffers);
}
