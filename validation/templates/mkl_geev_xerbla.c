/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** val-lapack-nan, second part of the program lapacknan (main in
** mkl_nan.c): why geev crashes on NaN and how far the own xerbla
** reaches (design section 10, #104, #118).
**
**   gebal-B, -P, -S, -N   dgebal with each job alone; ilo and ihi start
**                         at -7, so the line shows whether gebal set them
**   zgebal-B              the same for complex128
**   geevx-N, -P, -S, -B   dgeevx with each kind of balancing (jobvr V):
**                         does geev run without the crash if it does not
**                         balance?
**   dgeev-VV, dgeev-VN, sgeev-NV, cgeev-NV, zgeev-VV
**                         the other job arguments and precisions
**   xerbla-lapack         dgesv with n = -1 (an argument error)
**   xerbla-cblas          cblas_dgemm with lda = 1 (an argument error)
**   xerbla-thread         both in a new native thread: the handler of
**                         mkl_set_xerbla is process-wide
**   xerbla-prev           what mkl_set_xerbla returns
**
** The matrix is the one of mkl_nan.c (Hermitian, n on the diagonal) with
** the value in (2, 3) and (3, 2). "own" sets the own xerbla first, "mkl"
** keeps MKL's handler, which prints its message.
*/

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mkl.h"
#include "mkl_nan.h"

typedef struct {
  MKL_INT n;
  MKL_INT info;
  MKL_INT ilo;
  MKL_INT ihi;
  int64_t nonFinite;
  int64_t outputs;
  double value;
  int spoil;
} geevCtx;

static const char *const cases[] = {
  "gebal-B",  "gebal-P",  "gebal-S",  "gebal-N",  "zgebal-B",
  "geevx-N",  "geevx-P",  "geevx-S",  "geevx-B",
  "dgeev-VV", "dgeev-VN", "sgeev-NV", "cgeev-NV", "zgeev-VV",
  "xerbla-lapack", "xerbla-cblas", "xerbla-thread", "xerbla-prev",
};

void lnGeevList(void) {
  printf("GEEV");
  for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++)
    printf(" %s", cases[i]);
  printf("\n");
}

/* The matrix of mkl_nan.c in double, float, complex128 or complex64 */
static void fill(geevCtx *g, double *re, double *im) {
  MKL_INT n = g->n;
  lnSeed(20261219u + (uint64_t)n);
  for (int64_t j = 0; j < n; j++) {
    for (int64_t i = 0; i < j; i++) {
      double r = lnUniform(), s = lnUniform();
      re[i + j * n] = re[j + i * n] = r;
      if (im) {
        im[i + j * n] = s;
        im[j + i * n] = -s;
      }
    }
    re[j + j * n] = (double)n;
    if (im)
      im[j + j * n] = 0.0;
  }
  if (g->spoil)
    re[1 + 2 * n] = re[2 + 1 * n] = g->value;
}

static void countD(geevCtx *g, const double *x, int64_t k) {
  for (int64_t i = 0; i < k; i++)
    if (!isfinite(x[i]))
      g->nonFinite++;
  g->outputs += k;
}

static void *need(int64_t count, size_t size) {
  void *p = calloc(count > 0 ? (size_t)count : 1, size);
  if (p == NULL) {
    lnOut("FAIL", "out of memory");
    exit(2);
  }
  return p;
}

static MKL_INT wsize(double w) {
  return (MKL_INT)ceil(w) + 1;
}

static void gebal(geevCtx *g, const char *job) {
  MKL_INT n = g->n;
  double *a = need(n * n, sizeof *a), *scale = need(n, sizeof *scale);
  fill(g, a, NULL);
  dgebal(job, &n, a, &n, &g->ilo, &g->ihi, scale, &g->info);
  countD(g, a, n * n);
  free(a);
  free(scale);
}

static void zgebalB(geevCtx *g) {
  MKL_INT n = g->n;
  double *re = need(n * n, sizeof *re), *im = need(n * n, sizeof *im);
  double *scale = need(n, sizeof *scale);
  MKL_Complex16 *a = need(n * n, sizeof *a);
  fill(g, re, im);
  for (int64_t i = 0; i < n * n; i++) {
    a[i].real = re[i];
    a[i].imag = im[i];
  }
  zgebal("B", &n, a, &n, &g->ilo, &g->ihi, scale, &g->info);
  free(re);
  free(im);
  free(scale);
  free(a);
}

static void geevx(geevCtx *g, const char *balanc) {
  MKL_INT n = g->n, one = 1, query = -1, lwork;
  double *a = need(n * n, sizeof *a), *wr = need(n, sizeof *wr);
  double *wi = need(n, sizeof *wi), *vl = need(1, sizeof *vl);
  double *vr = need(n * n, sizeof *vr), *scale = need(n, sizeof *scale);
  double *rconde = need(n, sizeof *rconde), *rcondv = need(n, sizeof *rcondv);
  double abnrm = 0.0, wq = 0.0, *work;
  MKL_INT *iwork = need(2 * n, sizeof *iwork);
  fill(g, a, NULL);
  dgeevx(balanc, "N", "V", "N", &n, a, &n, wr, wi, vl, &one, vr, &n, &g->ilo,
         &g->ihi, scale, &abnrm, rconde, rcondv, &wq, &query, iwork,
         &g->info);
  lwork = wsize(wq);
  work = need(lwork, sizeof *work);
  dgeevx(balanc, "N", "V", "N", &n, a, &n, wr, wi, vl, &one, vr, &n, &g->ilo,
         &g->ihi, scale, &abnrm, rconde, rcondv, work, &lwork, iwork,
         &g->info);
  countD(g, wr, n);
  countD(g, wi, n);
  countD(g, vr, n * n);
  free(a);
  free(wr);
  free(wi);
  free(vl);
  free(vr);
  free(scale);
  free(rconde);
  free(rcondv);
  free(work);
  free(iwork);
}

static void dgeevJobs(geevCtx *g, const char *jobvl, const char *jobvr) {
  MKL_INT n = g->n, query = -1, lwork;
  MKL_INT ldl = jobvl[0] == 'V' ? n : 1, ldr = jobvr[0] == 'V' ? n : 1;
  double *a = need(n * n, sizeof *a), *wr = need(n, sizeof *wr);
  double *wi = need(n, sizeof *wi), *vl = need(ldl * n, sizeof *vl);
  double *vr = need(ldr * n, sizeof *vr), wq = 0.0, *work;
  fill(g, a, NULL);
  dgeev(jobvl, jobvr, &n, a, &n, wr, wi, vl, &ldl, vr, &ldr, &wq, &query,
        &g->info);
  lwork = wsize(wq);
  work = need(lwork, sizeof *work);
  dgeev(jobvl, jobvr, &n, a, &n, wr, wi, vl, &ldl, vr, &ldr, work, &lwork,
        &g->info);
  countD(g, wr, n);
  countD(g, wi, n);
  free(a);
  free(wr);
  free(wi);
  free(vl);
  free(vr);
  free(work);
}

static void sgeevNV(geevCtx *g) {
  MKL_INT n = g->n, one = 1, query = -1, lwork;
  double *ad = need(n * n, sizeof *ad);
  float *a = need(n * n, sizeof *a), *wr = need(n, sizeof *wr);
  float *wi = need(n, sizeof *wi), *vl = need(1, sizeof *vl);
  float *vr = need(n * n, sizeof *vr), wq = 0.0f, *work;
  fill(g, ad, NULL);
  for (int64_t i = 0; i < n * n; i++)
    a[i] = (float)ad[i];
  sgeev("N", "V", &n, a, &n, wr, wi, vl, &one, vr, &n, &wq, &query,
        &g->info);
  lwork = wsize(wq);
  work = need(lwork, sizeof *work);
  sgeev("N", "V", &n, a, &n, wr, wi, vl, &one, vr, &n, work, &lwork,
        &g->info);
  for (int64_t i = 0; i < n; i++)
    if (!isfinite(wr[i]) || !isfinite(wi[i]))
      g->nonFinite++;
  g->outputs += n;
  free(ad);
  free(a);
  free(wr);
  free(wi);
  free(vl);
  free(vr);
  free(work);
}

static void cgeevNV(geevCtx *g) {
  MKL_INT n = g->n, one = 1, query = -1, lwork;
  double *re = need(n * n, sizeof *re), *im = need(n * n, sizeof *im);
  MKL_Complex8 *a = need(n * n, sizeof *a), *w = need(n, sizeof *w);
  MKL_Complex8 *vl = need(1, sizeof *vl), *vr = need(n * n, sizeof *vr);
  MKL_Complex8 wq = {0.0f, 0.0f}, *work;
  float *rwork = need(2 * n, sizeof *rwork);
  fill(g, re, im);
  for (int64_t i = 0; i < n * n; i++) {
    a[i].real = (float)re[i];
    a[i].imag = (float)im[i];
  }
  cgeev("N", "V", &n, a, &n, w, vl, &one, vr, &n, &wq, &query, rwork,
        &g->info);
  lwork = wsize(wq.real);
  work = need(lwork, sizeof *work);
  cgeev("N", "V", &n, a, &n, w, vl, &one, vr, &n, work, &lwork, rwork,
        &g->info);
  for (int64_t i = 0; i < n; i++)
    if (!isfinite(w[i].real) || !isfinite(w[i].imag))
      g->nonFinite++;
  g->outputs += n;
  free(re);
  free(im);
  free(a);
  free(w);
  free(vl);
  free(vr);
  free(work);
  free(rwork);
}

static void zgeevVV(geevCtx *g) {
  MKL_INT n = g->n, query = -1, lwork;
  double *re = need(n * n, sizeof *re), *im = need(n * n, sizeof *im);
  double *rwork = need(2 * n, sizeof *rwork);
  MKL_Complex16 *a = need(n * n, sizeof *a), *w = need(n, sizeof *w);
  MKL_Complex16 *vl = need(n * n, sizeof *vl), *vr = need(n * n, sizeof *vr);
  MKL_Complex16 wq = {0.0, 0.0}, *work;
  fill(g, re, im);
  for (int64_t i = 0; i < n * n; i++) {
    a[i].real = re[i];
    a[i].imag = im[i];
  }
  zgeev("V", "V", &n, a, &n, w, vl, &n, vr, &n, &wq, &query, rwork,
        &g->info);
  lwork = wsize(wq.real);
  work = need(lwork, sizeof *work);
  zgeev("V", "V", &n, a, &n, w, vl, &n, vr, &n, work, &lwork, rwork,
        &g->info);
  for (int64_t i = 0; i < n; i++)
    if (!isfinite(w[i].real) || !isfinite(w[i].imag))
      g->nonFinite++;
  g->outputs += n;
  free(re);
  free(im);
  free(rwork);
  free(a);
  free(w);
  free(vl);
  free(vr);
  free(work);
}

/* Argument errors: info of dgesv, the CBLAS error has no info */
static void argErrors(geevCtx *g) {
  MKL_INT n = -1, one = 1, ipiv[1];
  double a[4] = {1, 2, 3, 4}, b[2] = {1, 1}, c[4];
  dgesv(&n, &one, a, &one, ipiv, b, &one, &g->info);
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 2, 2, 2, 1.0, a, 1,
              a, 2, 0.0, c, 2);
}

#if defined(_WIN32)
static DWORD WINAPI threadBody(LPVOID arg) {
  argErrors(arg);
  return 0;
}

static int inThread(geevCtx *g) {
  HANDLE h = CreateThread(NULL, 0, threadBody, g, 0, NULL);
  if (h == NULL)
    return 0;
  WaitForSingleObject(h, INFINITE);
  CloseHandle(h);
  return 1;
}
#else
static void *threadBody(void *arg) {
  argErrors(arg);
  return NULL;
}

static int inThread(geevCtx *g) {
  pthread_t t;
  if (pthread_create(&t, NULL, threadBody, g) != 0)
    return 0;
  pthread_join(t, NULL);
  return 1;
}
#endif

int lnGeevRun(int argc, char **argv) {
  geevCtx g;
  const char *name;
  int known, imag, own;
  long long n;
  double t0, t1;
  if (argc < 4) {
    lnOut("FAIL", "usage: geev <case> <n> <value> own|mkl");
    return 2;
  }
  name = argv[0];
  memset(&g, 0, sizeof g);
  g.ilo = g.ihi = -7;
  n = strtoll(argv[1], NULL, 10);
  g.n = (MKL_INT)n;
  known = lnBadValue(argv[2], &g.value, &imag);
  own = strcmp(argv[3], "own") == 0;
  if (n < 3 || known < 0 || imag || (!own && strcmp(argv[3], "mkl"))) {
    lnOut("FAIL", "unknown case: %s %s %s %s", name, argv[1], argv[2],
          argv[3]);
    return 2;
  }
  g.spoil = known;
  if (strcmp(name, "xerbla-prev") == 0) {
    XerblaEntry first = mkl_set_xerbla(lnXerbla);
    XerblaEntry second = mkl_set_xerbla(lnXerbla);
    lnOut("RESULT", "%s first=%s second=%s", name,
          first == NULL ? "NULL" : (first == lnXerbla ? "own" : "other"),
          second == NULL ? "NULL" : (second == lnXerbla ? "own" : "other"));
    return 0;
  }
  lnXerblaUse(own);
  t0 = lnClockMs();
  if (strncmp(name, "gebal-", 6) == 0 && strlen(name) == 7
      && strchr("BPSN", name[6]))
    gebal(&g, name + 6);
  else if (strcmp(name, "zgebal-B") == 0)
    zgebalB(&g);
  else if (strncmp(name, "geevx-", 6) == 0 && strlen(name) == 7
           && strchr("NPSB", name[6]))
    geevx(&g, name + 6);
  else if (strcmp(name, "dgeev-VV") == 0)
    dgeevJobs(&g, "V", "V");
  else if (strcmp(name, "dgeev-VN") == 0)
    dgeevJobs(&g, "V", "N");
  else if (strcmp(name, "sgeev-NV") == 0)
    sgeevNV(&g);
  else if (strcmp(name, "cgeev-NV") == 0)
    cgeevNV(&g);
  else if (strcmp(name, "zgeev-VV") == 0)
    zgeevVV(&g);
  else if (strcmp(name, "xerbla-lapack") == 0) {
    MKL_INT one = 1, ipiv[1], m = -1;
    double a[1] = {1}, b[1] = {1};
    dgesv(&m, &one, a, &one, ipiv, b, &one, &g.info);
  } else if (strcmp(name, "xerbla-cblas") == 0) {
    double a[4] = {1, 2, 3, 4}, c[4];
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 2, 2, 2, 1.0, a,
                1, a, 2, 0.0, c, 2);
  } else if (strcmp(name, "xerbla-thread") == 0) {
    if (!inThread(&g)) {
      lnOut("FAIL", "no thread");
      return 2;
    }
  } else {
    lnOut("FAIL", "unknown case: %s", name);
    return 2;
  }
  t1 = lnClockMs();
  lnOut("RESULT", "%s n=%lld value=%s info=%lld xerbla=%d first=%s "
        "last=%s ilo=%lld ihi=%lld nonfinite=%lld/%lld ms=%.3f", name, n,
        argv[2], (long long)g.info, lnXerblaCount(), lnXerblaFirst(),
        lnXerblaLast(), (long long)g.ilo, (long long)g.ihi,
        (long long)g.nonFinite, (long long)g.outputs, t1 - t0);
  return 0;
}
