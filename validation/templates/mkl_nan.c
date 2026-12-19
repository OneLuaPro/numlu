/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** val-lapack-nan (PLAN.md, phase 0; design section 10, #104, #118): the
** LAPACK drivers behind numlu.linalg with NaN and Inf in the input. A
** plain program on the backend layer (MKL static, ILP64, sequential),
** no Lua: a tool test (design section 16). One case per process, so
** that a crash ends only its case; val_lapack_nan.lua starts them.
**
** Every case builds the same well-conditioned Hermitian matrix of its
** size (positive definite, so that every driver can run on it), puts
** the value into the elements (2, 3) and (3, 2) of A or into b(2), and
** calls the driver as numlu's backend will: Fortran interface, the
** workspace through a query (lwork = -1), the own xerbla that prints
** nothing and returns (lnXerbla). The result line names info, the calls
** of the own xerbla, how many outputs are not finite and, for the
** unchanged matrix ("ok"), the error of an invariant of the result.
**
** Usage: lapacknan [-t seconds] <command>
**   info                          MKL version and code path
**   list                          the drivers (and the geev cases)
**   run <driver> <n> A|b <value> [mkl]
**                                 one driver; value ok, nan, inf, -inf
**                                 (complex also nani, infi: imaginary
**                                 part); mkl keeps MKL's own xerbla
**   geev <case> <n> <value> own|mkl
**                                 one case of mkl_geev_xerbla.c
** -t: the watchdog ends a case after that many seconds with the line
** HANG and exit code 124 (default 60).
*/

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <signal.h>
#include <unistd.h>
#endif

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "mkl.h"
#include "mkl_nan.h"

#if !defined(MKL_ILP64)
#error "mkl_nan.c needs MKL_ILP64 (from MKL::MKL)"
#endif
_Static_assert(sizeof(MKL_INT) == 8, "MKL_INT must have 64 bits (ILP64)");
_Static_assert(sizeof(MKL_Complex16) == 16, "MKL_Complex16: 16 bytes");

/* ------------------------------------------------------------------------
** Output, own xerbla, clock, random numbers, values (mkl_nan.h)
*/

void lnOut(const char *tag, const char *fmt, ...) {
  va_list ap;
  printf("%s ", tag);
  va_start(ap, fmt);
  vprintf(fmt, ap);
  va_end(ap);
  printf("\n");
  fflush(stdout);
}

static int xerblaCalls;
static char xerblaFirst[48] = "-";
static char xerblaLast[48] = "-";

void lnXerbla(const char *name, const int *num, const int len) {
  char buf[48];
  int l = len < 0 ? 0 : (len > 32 ? 32 : len);
  /* the name may be padded with blanks and need not end with '\0' */
  while (l > 0 && (name[l - 1] == ' ' || name[l - 1] == '\0'))
    l--;
  snprintf(buf, sizeof buf, "%.*s#%d", l, name, num ? *num : 0);
  if (xerblaCalls++ == 0)
    memcpy(xerblaFirst, buf, sizeof buf);
  memcpy(xerblaLast, buf, sizeof buf);
}

void lnXerblaUse(int own) {
  if (own)
    mkl_set_xerbla(lnXerbla);
}

void lnXerblaReset(void) {
  xerblaCalls = 0;
  snprintf(xerblaFirst, sizeof xerblaFirst, "-");
  snprintf(xerblaLast, sizeof xerblaLast, "-");
}

int lnXerblaCount(void) {
  return xerblaCalls;
}

const char *lnXerblaFirst(void) {
  return xerblaFirst;
}

const char *lnXerblaLast(void) {
  return xerblaLast;
}

double lnClockMs(void) {
#if defined(_WIN32)
  LARGE_INTEGER count, freq;
  QueryPerformanceCounter(&count);
  QueryPerformanceFrequency(&freq);
  return (double)count.QuadPart * 1e3 / (double)freq.QuadPart;
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
#endif
}

static uint64_t rngState;

void lnSeed(uint64_t seed) {
  rngState = seed;
}

double lnUniform(void) {
  uint64_t z = (rngState += 0x9e3779b97f4a7c15u);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
  z ^= z >> 31;
  return (double)(z >> 11) * 0x1p-53 - 0.5;
}

int lnBadValue(const char *name, double *value, int *imag) {
  static const struct {
    const char *name;
    double value;
    int imag;
  } values[] = {
    {"nan", NAN, 0},  {"inf", INFINITY, 0},  {"-inf", -INFINITY, 0},
    {"nani", NAN, 1}, {"infi", INFINITY, 1},
  };
  *imag = 0;
  *value = 0.0;
  if (strcmp(name, "ok") == 0)
    return 0;
  for (size_t i = 0; i < sizeof values / sizeof values[0]; i++)
    if (strcmp(name, values[i].name) == 0) {
      *value = values[i].value;
      *imag = values[i].imag;
      return 1;
    }
  return -1;
}

/* ------------------------------------------------------------------------
** Watchdog: a hanging case ends with HANG and exit code 124. On Windows
** a crash must not open the error dialog, which would stop the runner.
*/

#if defined(_WIN32)
static DWORD WINAPI watchdogBody(LPVOID arg) {
  Sleep((DWORD)(uintptr_t)arg * 1000u);
  fputs("HANG\n", stdout);
  fflush(stdout);
  TerminateProcess(GetCurrentProcess(), 124);
  return 0;
}

static void watchdogStart(int seconds) {
  HANDLE h;
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
  h = CreateThread(NULL, 0, watchdogBody, (LPVOID)(uintptr_t)seconds, 0,
                   NULL);
  if (h)
    CloseHandle(h);
}
#else
static void onAlarm(int sig) {
  static const char msg[] = "HANG\n";
  (void)sig;
  if (write(1, msg, sizeof msg - 1) < 0)
    _exit(125);
  _exit(124);
}

static void watchdogStart(int seconds) {
  signal(SIGALRM, onAlarm);
  alarm((unsigned)seconds);
}
#endif

/* ------------------------------------------------------------------------
** Memory: every block is freed at the end of a case (leak checks)
*/

static void *blocks[48];
static int nBlocks;

static void *alloc(int64_t count, size_t size) {
  void *p;
  if (nBlocks == (int)(sizeof blocks / sizeof blocks[0])) {
    lnOut("FAIL", "too many blocks");
    exit(2);
  }
  p = calloc(count > 0 ? (size_t)count : 1, size);
  if (p == NULL) {
    lnOut("FAIL", "out of memory");
    exit(2);
  }
  blocks[nBlocks++] = p;
  return p;
}

static void freeAll(void) {
  while (nBlocks > 0)
    free(blocks[--nBlocks]);
}

static double *dAlloc(int64_t count) {
  return alloc(count, sizeof(double));
}

static MKL_Complex16 *zAlloc(int64_t count) {
  return alloc(count, sizeof(MKL_Complex16));
}

static MKL_INT *iAlloc(int64_t count) {
  return alloc(count, sizeof(MKL_INT));
}

/* Workspace size from a query result, rounded up */
static MKL_INT wsize(double w) {
  return (MKL_INT)ceil(w) + 1;
}

/* ------------------------------------------------------------------------
** A case
*/

typedef struct {
  MKL_INT n;
  int inA;           /* the value goes into A, else into b */
  int spoil;         /* 0 for "ok" */
  double value;
  int imag;          /* into the imaginary part */
  MKL_INT info;
  int64_t nonFinite; /* outputs that are NaN or Inf (complex: per element) */
  int64_t outputs;
  double err;        /* error of the invariant, NAN if none */
  char extra[64];
} caseCtx;

static void countD(caseCtx *c, const double *x, int64_t k) {
  for (int64_t i = 0; i < k; i++)
    if (!isfinite(x[i]))
      c->nonFinite++;
  c->outputs += k;
}

static void countZ(caseCtx *c, const MKL_Complex16 *x, int64_t k) {
  for (int64_t i = 0; i < k; i++)
    if (!isfinite(x[i].real) || !isfinite(x[i].imag))
      c->nonFinite++;
  c->outputs += k;
}

/* The matrices: off-diagonal elements uniform in [-0.5, 0.5), n on the
   diagonal, so strictly diagonally dominant and positive definite.
   Column-major, leading dimension n. */
static double *dMatrix(caseCtx *c) {
  MKL_INT n = c->n;
  double *a = dAlloc(n * n);
  lnSeed(20261219u + (uint64_t)n);
  for (int64_t j = 0; j < n; j++) {
    for (int64_t i = 0; i < j; i++)
      a[i + j * n] = a[j + i * n] = lnUniform();
    a[j + j * n] = (double)n;
  }
  if (c->spoil && c->inA)
    a[1 + 2 * n] = a[2 + 1 * n] = c->value;
  return a;
}

static MKL_Complex16 *zMatrix(caseCtx *c) {
  MKL_INT n = c->n;
  MKL_Complex16 *a = zAlloc(n * n);
  lnSeed(20261219u + (uint64_t)n);
  for (int64_t j = 0; j < n; j++) {
    for (int64_t i = 0; i < j; i++) {
      double re = lnUniform(), im = lnUniform();
      a[i + j * n].real = re;
      a[i + j * n].imag = im;
      a[j + i * n].real = re;
      a[j + i * n].imag = -im;
    }
    a[j + j * n].real = (double)n;
    a[j + j * n].imag = 0.0;
  }
  if (c->spoil && c->inA) {
    if (c->imag) {
      a[1 + 2 * n].imag = c->value;
      a[2 + 1 * n].imag = -c->value;
    } else {
      a[1 + 2 * n].real = a[2 + 1 * n].real = c->value;
    }
  }
  return a;
}

/* Right-hand side of ones */
static double *dRhs(caseCtx *c) {
  double *b = dAlloc(c->n);
  for (int64_t i = 0; i < c->n; i++)
    b[i] = 1.0;
  if (c->spoil && !c->inA)
    b[1] = c->value;
  return b;
}

static MKL_Complex16 *zRhs(caseCtx *c) {
  MKL_Complex16 *b = zAlloc(c->n);
  for (int64_t i = 0; i < c->n; i++)
    b[i].real = 1.0;
  if (c->spoil && !c->inA) {
    if (c->imag)
      b[1].imag = c->value;
    else
      b[1].real = c->value;
  }
  return b;
}

static double *dCopy(const double *x, int64_t k) {
  double *y = dAlloc(k);
  memcpy(y, x, (size_t)k * sizeof *x);
  return y;
}

static MKL_Complex16 *zCopy(const MKL_Complex16 *x, int64_t k) {
  MKL_Complex16 *y = zAlloc(k);
  memcpy(y, x, (size_t)k * sizeof *x);
  return y;
}

/* ------------------------------------------------------------------------
** Invariants (only for "ok"): relative errors
*/

static double dMaxAbs(const double *x, int64_t k) {
  double m = 0.0;
  for (int64_t i = 0; i < k; i++)
    if (fabs(x[i]) > m)
      m = fabs(x[i]);
  return m;
}

static double zMaxAbs(const MKL_Complex16 *x, int64_t k) {
  double m = 0.0;
  for (int64_t i = 0; i < k; i++) {
    double v = hypot(x[i].real, x[i].imag);
    if (v > m)
      m = v;
  }
  return m;
}

/* max |c - I| for an n x n matrix */
static double dOffIdentity(const double *c, MKL_INT n) {
  double m = 0.0;
  for (int64_t j = 0; j < n; j++)
    for (int64_t i = 0; i < n; i++) {
      double v = fabs(c[i + j * n] - (i == j ? 1.0 : 0.0));
      if (v > m)
        m = v;
    }
  return m;
}

static double zOffIdentity(const MKL_Complex16 *c, MKL_INT n) {
  double m = 0.0;
  for (int64_t j = 0; j < n; j++)
    for (int64_t i = 0; i < n; i++) {
      double v = hypot(c[i + j * n].real - (i == j ? 1.0 : 0.0),
                       c[i + j * n].imag);
      if (v > m)
        m = v;
    }
  return m;
}

/* max |A0 x - b0| / (max |A0| * n * max |x|) */
static double dResidual(MKL_INT n, const double *a0, const double *x,
                        const double *b0) {
  double *r = dCopy(b0, n);
  cblas_dgemv(CblasColMajor, CblasNoTrans, n, n, 1.0, a0, n, x, 1, -1.0, r,
              1);
  return dMaxAbs(r, n) / (dMaxAbs(a0, n * n) * (double)n * dMaxAbs(x, n));
}

static double zResidual(MKL_INT n, const MKL_Complex16 *a0,
                        const MKL_Complex16 *x, const MKL_Complex16 *b0) {
  const MKL_Complex16 one = {1.0, 0.0}, minusOne = {-1.0, 0.0};
  MKL_Complex16 *r = zCopy(b0, n);
  cblas_zgemv(CblasColMajor, CblasNoTrans, n, n, &one, a0, n, x, 1,
              &minusOne, r, 1);
  return zMaxAbs(r, n) / (zMaxAbs(a0, n * n) * (double)n * zMaxAbs(x, n));
}

static double dTrace(const double *a, MKL_INT n) {
  double t = 0.0;
  for (int64_t i = 0; i < n; i++)
    t += a[i + i * n];
  return t;
}

static double dFro2(const double *a, int64_t k) {
  double s = 0.0;
  for (int64_t i = 0; i < k; i++)
    s += a[i] * a[i];
  return s;
}

static double zFro2(const MKL_Complex16 *a, int64_t k) {
  double s = 0.0;
  for (int64_t i = 0; i < k; i++)
    s += a[i].real * a[i].real + a[i].imag * a[i].imag;
  return s;
}

/* ------------------------------------------------------------------------
** Real drivers
*/

static void rGesv(caseCtx *c) {
  MKL_INT n = c->n, one = 1;
  double *a = dMatrix(c), *b = dRhs(c);
  double *a0 = dCopy(a, n * n), *b0 = dCopy(b, n);
  MKL_INT *ipiv = iAlloc(n);
  dgesv(&n, &one, a, &n, ipiv, b, &n, &c->info);
  countD(c, b, n);
  if (!c->spoil && c->info == 0)
    c->err = dResidual(n, a0, b, b0);
}

static void rGetrf(caseCtx *c) {
  MKL_INT n = c->n;
  double *a = dMatrix(c);
  MKL_INT *ipiv = iAlloc(n);
  dgetrf(&n, &n, a, &n, ipiv, &c->info);
  countD(c, a, n * n);
}

/* inv: getrf, then getri only if getrf succeeded (as numlu will) */
static void rGetri(caseCtx *c) {
  MKL_INT n = c->n, query = -1, lwork;
  double *a = dMatrix(c), *a0 = dCopy(a, n * n), wq = 0.0, *work, *p;
  MKL_INT *ipiv = iAlloc(n);
  dgetrf(&n, &n, a, &n, ipiv, &c->info);
  if (c->info != 0) {
    snprintf(c->extra, sizeof c->extra, " step=getrf");
    countD(c, a, n * n);
    return;
  }
  dgetri(&n, a, &n, ipiv, &wq, &query, &c->info);
  lwork = wsize(wq);
  work = dAlloc(lwork);
  dgetri(&n, a, &n, ipiv, work, &lwork, &c->info);
  countD(c, a, n * n);
  if (!c->spoil && c->info == 0) {
    p = dAlloc(n * n);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, a0,
                n, a, n, 0.0, p, n);
    c->err = dOffIdentity(p, n);
  }
}

static void rPotrf(caseCtx *c) {
  MKL_INT n = c->n;
  double *a = dMatrix(c), *a0 = dCopy(a, n * n), *p;
  dpotrf("L", &n, a, &n, &c->info);
  for (int64_t j = 0; j < n; j++) {
    countD(c, a + j + j * n, n - j);
    for (int64_t i = 0; i < j; i++)
      a[i + j * n] = 0.0;
  }
  if (!c->spoil && c->info == 0) {
    p = dAlloc(n * n);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, n, n, n, 1.0, a, n,
                a, n, 0.0, p, n);
    for (int64_t i = 0; i < n * n; i++)
      p[i] -= a0[i];
    c->err = dMaxAbs(p, n * n) / dMaxAbs(a0, n * n);
  }
}

static void dQr(caseCtx *c, double *a, double *tau) {
  MKL_INT n = c->n, query = -1, lwork;
  double wq = 0.0, *work;
  dgeqrf(&n, &n, a, &n, tau, &wq, &query, &c->info);
  lwork = wsize(wq);
  work = dAlloc(lwork);
  dgeqrf(&n, &n, a, &n, tau, work, &lwork, &c->info);
}

/* ||R||_F = ||A||_F, because Q is orthogonal */
static void rGeqrf(caseCtx *c) {
  MKL_INT n = c->n;
  double *a = dMatrix(c), *tau = dAlloc(n);
  double fro0 = sqrt(dFro2(a, n * n)), fro = 0.0;
  dQr(c, a, tau);
  countD(c, a, n * n);
  countD(c, tau, n);
  if (!c->spoil && c->info == 0) {
    for (int64_t j = 0; j < n; j++)
      fro += dFro2(a + j * n, j + 1);
    c->err = fabs(sqrt(fro) - fro0) / fro0;
  }
}

/* qr: geqrf, then orgqr only if geqrf succeeded */
static void rOrgqr(caseCtx *c) {
  MKL_INT n = c->n, query = -1, lwork;
  double *a = dMatrix(c), *tau = dAlloc(n), wq = 0.0, *work, *p;
  dQr(c, a, tau);
  if (c->info != 0) {
    snprintf(c->extra, sizeof c->extra, " step=geqrf");
    countD(c, a, n * n);
    return;
  }
  dorgqr(&n, &n, &n, a, &n, tau, &wq, &query, &c->info);
  lwork = wsize(wq);
  work = dAlloc(lwork);
  dorgqr(&n, &n, &n, a, &n, tau, work, &lwork, &c->info);
  countD(c, a, n * n);
  if (!c->spoil && c->info == 0) {
    p = dAlloc(n * n);
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, n, n, n, 1.0, a, n,
                a, n, 0.0, p, n);
    c->err = dOffIdentity(p, n);
  }
}

/* The sum of the eigenvalues is the trace */
static void rSyevd(caseCtx *c, const char *jobz) {
  MKL_INT n = c->n, query = -1, lwork, liwork, iq = 0;
  double *a = dMatrix(c), *w = dAlloc(n), trace = dTrace(a, n), wq = 0.0;
  double *work, sum = 0.0;
  MKL_INT *iwork;
  dsyevd(jobz, "L", &n, a, &n, w, &wq, &query, &iq, &query, &c->info);
  lwork = wsize(wq);
  liwork = iq + 1;
  work = dAlloc(lwork);
  iwork = iAlloc(liwork);
  dsyevd(jobz, "L", &n, a, &n, w, work, &lwork, iwork, &liwork, &c->info);
  countD(c, w, n);
  if (jobz[0] == 'V')
    countD(c, a, n * n);
  if (!c->spoil && c->info == 0) {
    for (int64_t i = 0; i < n; i++)
      sum += w[i];
    c->err = fabs(sum - trace) / fabs(trace);
  }
}

static void rSyevdV(caseCtx *c) {
  rSyevd(c, "V");
}

static void rSyevdN(caseCtx *c) {
  rSyevd(c, "N");
}

/* The sum of the squared singular values is ||A||_F^2 */
static void rGesdd(caseCtx *c, const char *jobz) {
  MKL_INT n = c->n, query = -1, lwork, ld = jobz[0] == 'S' ? n : 1;
  double *a = dMatrix(c), *s = dAlloc(n), fro2 = dFro2(a, n * n);
  double *u = dAlloc(ld * n), *vt = dAlloc(ld * n), wq = 0.0, *work;
  MKL_INT *iwork = iAlloc(8 * n);
  dgesdd(jobz, &n, &n, a, &n, s, u, &ld, vt, &ld, &wq, &query, iwork,
         &c->info);
  lwork = wsize(wq);
  work = dAlloc(lwork);
  dgesdd(jobz, &n, &n, a, &n, s, u, &ld, vt, &ld, work, &lwork, iwork,
         &c->info);
  countD(c, s, n);
  if (jobz[0] == 'S') {
    countD(c, u, n * n);
    countD(c, vt, n * n);
  }
  if (!c->spoil && c->info == 0)
    c->err = fabs(dFro2(s, n) - fro2) / fro2;
}

static void rGesddS(caseCtx *c) {
  rGesdd(c, "S");
}

static void rGesddN(caseCtx *c) {
  rGesdd(c, "N");
}

static void rGelsd(caseCtx *c) {
  MKL_INT n = c->n, one = 1, query = -1, lwork, rank = -1, iq = 0;
  double *a = dMatrix(c), *b = dRhs(c), *s = dAlloc(n), rcond = -1.0;
  double *a0 = dCopy(a, n * n), *b0 = dCopy(b, n), wq = 0.0, *work;
  MKL_INT *iwork;
  dgelsd(&n, &n, &one, a, &n, b, &n, s, &rcond, &rank, &wq, &query, &iq,
         &c->info);
  lwork = wsize(wq);
  work = dAlloc(lwork);
  iwork = iAlloc(iq + 1);
  dgelsd(&n, &n, &one, a, &n, b, &n, s, &rcond, &rank, work, &lwork, iwork,
         &c->info);
  countD(c, b, n);
  countD(c, s, n);
  snprintf(c->extra, sizeof c->extra, " rank=%lld", (long long)rank);
  if (!c->spoil && c->info == 0)
    c->err = dResidual(n, a0, b, b0);
}

/* The sum of the eigenvalues is the trace */
static void rGeev(caseCtx *c, const char *jobvl, const char *jobvr) {
  MKL_INT n = c->n, query = -1, lwork;
  MKL_INT ldl = jobvl[0] == 'V' ? n : 1, ldr = jobvr[0] == 'V' ? n : 1;
  double *a = dMatrix(c), *wr = dAlloc(n), *wi = dAlloc(n);
  double *vl = dAlloc(ldl * n), *vr = dAlloc(ldr * n), wq = 0.0, *work;
  double trace = dTrace(a, n), sr = 0.0, si = 0.0;
  dgeev(jobvl, jobvr, &n, a, &n, wr, wi, vl, &ldl, vr, &ldr, &wq, &query,
        &c->info);
  lwork = wsize(wq);
  work = dAlloc(lwork);
  dgeev(jobvl, jobvr, &n, a, &n, wr, wi, vl, &ldl, vr, &ldr, work, &lwork,
        &c->info);
  countD(c, wr, n);
  countD(c, wi, n);
  if (jobvr[0] == 'V')
    countD(c, vr, n * n);
  if (!c->spoil && c->info == 0) {
    for (int64_t i = 0; i < n; i++) {
      sr += wr[i];
      si += wi[i];
    }
    c->err = (fabs(sr - trace) + fabs(si)) / fabs(trace);
  }
}

static void rGeevNV(caseCtx *c) {
  rGeev(c, "N", "V");
}

static void rGeevNN(caseCtx *c) {
  rGeev(c, "N", "N");
}

/* ------------------------------------------------------------------------
** Complex drivers
*/

static void zGesv(caseCtx *c) {
  MKL_INT n = c->n, one = 1;
  MKL_Complex16 *a = zMatrix(c), *b = zRhs(c);
  MKL_Complex16 *a0 = zCopy(a, n * n), *b0 = zCopy(b, n);
  MKL_INT *ipiv = iAlloc(n);
  zgesv(&n, &one, a, &n, ipiv, b, &n, &c->info);
  countZ(c, b, n);
  if (!c->spoil && c->info == 0)
    c->err = zResidual(n, a0, b, b0);
}

static void zGetrf(caseCtx *c) {
  MKL_INT n = c->n;
  MKL_Complex16 *a = zMatrix(c);
  MKL_INT *ipiv = iAlloc(n);
  zgetrf(&n, &n, a, &n, ipiv, &c->info);
  countZ(c, a, n * n);
}

static void zGetri(caseCtx *c) {
  const MKL_Complex16 one = {1.0, 0.0}, zero = {0.0, 0.0};
  MKL_INT n = c->n, query = -1, lwork;
  MKL_Complex16 *a = zMatrix(c), *a0 = zCopy(a, n * n), wq = {0.0, 0.0};
  MKL_Complex16 *work, *p;
  MKL_INT *ipiv = iAlloc(n);
  zgetrf(&n, &n, a, &n, ipiv, &c->info);
  if (c->info != 0) {
    snprintf(c->extra, sizeof c->extra, " step=getrf");
    countZ(c, a, n * n);
    return;
  }
  zgetri(&n, a, &n, ipiv, &wq, &query, &c->info);
  lwork = wsize(wq.real);
  work = zAlloc(lwork);
  zgetri(&n, a, &n, ipiv, work, &lwork, &c->info);
  countZ(c, a, n * n);
  if (!c->spoil && c->info == 0) {
    p = zAlloc(n * n);
    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, &one,
                a0, n, a, n, &zero, p, n);
    c->err = zOffIdentity(p, n);
  }
}

static void zPotrf(caseCtx *c) {
  const MKL_Complex16 one = {1.0, 0.0}, zero = {0.0, 0.0};
  MKL_INT n = c->n;
  MKL_Complex16 *a = zMatrix(c), *a0 = zCopy(a, n * n), *p;
  zpotrf("L", &n, a, &n, &c->info);
  for (int64_t j = 0; j < n; j++) {
    countZ(c, a + j + j * n, n - j);
    for (int64_t i = 0; i < j; i++)
      a[i + j * n].real = a[i + j * n].imag = 0.0;
  }
  if (!c->spoil && c->info == 0) {
    p = zAlloc(n * n);
    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasConjTrans, n, n, n, &one,
                a, n, a, n, &zero, p, n);
    for (int64_t i = 0; i < n * n; i++) {
      p[i].real -= a0[i].real;
      p[i].imag -= a0[i].imag;
    }
    c->err = zMaxAbs(p, n * n) / zMaxAbs(a0, n * n);
  }
}

static void zQr(caseCtx *c, MKL_Complex16 *a, MKL_Complex16 *tau) {
  MKL_INT n = c->n, query = -1, lwork;
  MKL_Complex16 wq = {0.0, 0.0}, *work;
  zgeqrf(&n, &n, a, &n, tau, &wq, &query, &c->info);
  lwork = wsize(wq.real);
  work = zAlloc(lwork);
  zgeqrf(&n, &n, a, &n, tau, work, &lwork, &c->info);
}

static void zGeqrf(caseCtx *c) {
  MKL_INT n = c->n;
  MKL_Complex16 *a = zMatrix(c), *tau = zAlloc(n);
  double fro0 = sqrt(zFro2(a, n * n)), fro = 0.0;
  zQr(c, a, tau);
  countZ(c, a, n * n);
  countZ(c, tau, n);
  if (!c->spoil && c->info == 0) {
    for (int64_t j = 0; j < n; j++)
      fro += zFro2(a + j * n, j + 1);
    c->err = fabs(sqrt(fro) - fro0) / fro0;
  }
}

static void zUngqr(caseCtx *c) {
  const MKL_Complex16 one = {1.0, 0.0}, zero = {0.0, 0.0};
  MKL_INT n = c->n, query = -1, lwork;
  MKL_Complex16 *a = zMatrix(c), *tau = zAlloc(n), wq = {0.0, 0.0};
  MKL_Complex16 *work, *p;
  zQr(c, a, tau);
  if (c->info != 0) {
    snprintf(c->extra, sizeof c->extra, " step=geqrf");
    countZ(c, a, n * n);
    return;
  }
  zungqr(&n, &n, &n, a, &n, tau, &wq, &query, &c->info);
  lwork = wsize(wq.real);
  work = zAlloc(lwork);
  zungqr(&n, &n, &n, a, &n, tau, work, &lwork, &c->info);
  countZ(c, a, n * n);
  if (!c->spoil && c->info == 0) {
    p = zAlloc(n * n);
    cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, n, n, n, &one,
                a, n, a, n, &zero, p, n);
    c->err = zOffIdentity(p, n);
  }
}

static void zHeevd(caseCtx *c, const char *jobz) {
  MKL_INT n = c->n, query = -1, lwork, lrwork, liwork, iq = 0;
  MKL_Complex16 *a = zMatrix(c), wq = {0.0, 0.0}, *work;
  double *w = dAlloc(n), rq = 0.0, *rwork, trace = 0.0, sum = 0.0;
  MKL_INT *iwork;
  for (int64_t i = 0; i < n; i++)
    trace += a[i + i * n].real;
  zheevd(jobz, "L", &n, a, &n, w, &wq, &query, &rq, &query, &iq, &query,
         &c->info);
  lwork = wsize(wq.real);
  lrwork = wsize(rq);
  liwork = iq + 1;
  work = zAlloc(lwork);
  rwork = dAlloc(lrwork);
  iwork = iAlloc(liwork);
  zheevd(jobz, "L", &n, a, &n, w, work, &lwork, rwork, &lrwork, iwork,
         &liwork, &c->info);
  countD(c, w, n);
  if (jobz[0] == 'V')
    countZ(c, a, n * n);
  if (!c->spoil && c->info == 0) {
    for (int64_t i = 0; i < n; i++)
      sum += w[i];
    c->err = fabs(sum - trace) / fabs(trace);
  }
}

static void zHeevdV(caseCtx *c) {
  zHeevd(c, "V");
}

static void zHeevdN(caseCtx *c) {
  zHeevd(c, "N");
}

static void zGesdd(caseCtx *c, const char *jobz) {
  MKL_INT n = c->n, query = -1, lwork, ld = jobz[0] == 'S' ? n : 1;
  MKL_Complex16 *a = zMatrix(c), *u = zAlloc(ld * n), *vt = zAlloc(ld * n);
  MKL_Complex16 wq = {0.0, 0.0}, *work;
  double *s = dAlloc(n), fro2 = zFro2(a, n * n);
  /* lrwork of LAPACK 3.7 and later, plus the older 7 min(m, n) */
  double *rwork = dAlloc(5 * n * n + 7 * n);
  MKL_INT *iwork = iAlloc(8 * n);
  zgesdd(jobz, &n, &n, a, &n, s, u, &ld, vt, &ld, &wq, &query, rwork, iwork,
         &c->info);
  lwork = wsize(wq.real);
  work = zAlloc(lwork);
  zgesdd(jobz, &n, &n, a, &n, s, u, &ld, vt, &ld, work, &lwork, rwork, iwork,
         &c->info);
  countD(c, s, n);
  if (jobz[0] == 'S') {
    countZ(c, u, n * n);
    countZ(c, vt, n * n);
  }
  if (!c->spoil && c->info == 0)
    c->err = fabs(dFro2(s, n) - fro2) / fro2;
}

static void zGesddS(caseCtx *c) {
  zGesdd(c, "S");
}

static void zGesddN(caseCtx *c) {
  zGesdd(c, "N");
}

static void zGelsd(caseCtx *c) {
  MKL_INT n = c->n, one = 1, query = -1, lwork, rank = -1, iq = 0;
  MKL_Complex16 *a = zMatrix(c), *b = zRhs(c), wq = {0.0, 0.0}, *work;
  MKL_Complex16 *a0 = zCopy(a, n * n), *b0 = zCopy(b, n);
  double *s = dAlloc(n), rcond = -1.0, rq = 0.0, *rwork;
  MKL_INT *iwork;
  zgelsd(&n, &n, &one, a, &n, b, &n, s, &rcond, &rank, &wq, &query, &rq,
         &iq, &c->info);
  lwork = wsize(wq.real);
  work = zAlloc(lwork);
  rwork = dAlloc(wsize(rq));
  iwork = iAlloc(iq + 1);
  zgelsd(&n, &n, &one, a, &n, b, &n, s, &rcond, &rank, work, &lwork, rwork,
         iwork, &c->info);
  countZ(c, b, n);
  countD(c, s, n);
  snprintf(c->extra, sizeof c->extra, " rank=%lld", (long long)rank);
  if (!c->spoil && c->info == 0)
    c->err = zResidual(n, a0, b, b0);
}

static void zGeev(caseCtx *c, const char *jobvl, const char *jobvr) {
  MKL_INT n = c->n, query = -1, lwork;
  MKL_INT ldl = jobvl[0] == 'V' ? n : 1, ldr = jobvr[0] == 'V' ? n : 1;
  MKL_Complex16 *a = zMatrix(c), *w = zAlloc(n), *vl = zAlloc(ldl * n);
  MKL_Complex16 *vr = zAlloc(ldr * n), wq = {0.0, 0.0}, *work;
  double *rwork = dAlloc(2 * n), trace = 0.0, sr = 0.0, si = 0.0;
  for (int64_t i = 0; i < n; i++)
    trace += a[i + i * n].real;
  zgeev(jobvl, jobvr, &n, a, &n, w, vl, &ldl, vr, &ldr, &wq, &query, rwork,
        &c->info);
  lwork = wsize(wq.real);
  work = zAlloc(lwork);
  zgeev(jobvl, jobvr, &n, a, &n, w, vl, &ldl, vr, &ldr, work, &lwork, rwork,
        &c->info);
  countZ(c, w, n);
  if (jobvr[0] == 'V')
    countZ(c, vr, n * n);
  if (!c->spoil && c->info == 0) {
    for (int64_t i = 0; i < n; i++) {
      sr += w[i].real;
      si += w[i].imag;
    }
    c->err = (fabs(sr - trace) + fabs(si)) / fabs(trace);
  }
}

static void zGeevNV(caseCtx *c) {
  zGeev(c, "N", "V");
}

static void zGeevNN(caseCtx *c) {
  zGeev(c, "N", "N");
}

/* ------------------------------------------------------------------------
** The drivers: name, complex, takes b, function. The suffix after '-'
** names the job arguments (jobz; jobvl and jobvr).
*/

typedef struct {
  const char *name;
  int cplx;
  int rhs;
  void (*run)(caseCtx *);
} driver;

static const driver drivers[] = {
  {"dgesv", 0, 1, rGesv},        {"dgetrf", 0, 0, rGetrf},
  {"dgetri", 0, 0, rGetri},      {"dpotrf", 0, 0, rPotrf},
  {"dgeqrf", 0, 0, rGeqrf},      {"dorgqr", 0, 0, rOrgqr},
  {"dsyevd-V", 0, 0, rSyevdV},   {"dsyevd-N", 0, 0, rSyevdN},
  {"dgesdd-S", 0, 0, rGesddS},   {"dgesdd-N", 0, 0, rGesddN},
  {"dgelsd", 0, 1, rGelsd},      {"dgeev-NV", 0, 0, rGeevNV},
  {"dgeev-NN", 0, 0, rGeevNN},
  {"zgesv", 1, 1, zGesv},        {"zgetrf", 1, 0, zGetrf},
  {"zgetri", 1, 0, zGetri},      {"zpotrf", 1, 0, zPotrf},
  {"zgeqrf", 1, 0, zGeqrf},      {"zungqr", 1, 0, zUngqr},
  {"zheevd-V", 1, 0, zHeevdV},   {"zheevd-N", 1, 0, zHeevdN},
  {"zgesdd-S", 1, 0, zGesddS},   {"zgesdd-N", 1, 0, zGesddN},
  {"zgelsd", 1, 1, zGelsd},      {"zgeev-NV", 1, 0, zGeevNV},
  {"zgeev-NN", 1, 0, zGeevNN},
};

static int runDriver(int argc, char **argv) {
  const driver *d = NULL;
  caseCtx c;
  long long n;
  int known;
  double t0, t1;
  if (argc < 4) {
    lnOut("FAIL", "usage: run <driver> <n> A|b <value> [mkl]");
    return 2;
  }
  for (size_t i = 0; i < sizeof drivers / sizeof drivers[0]; i++)
    if (strcmp(argv[0], drivers[i].name) == 0)
      d = &drivers[i];
  memset(&c, 0, sizeof c);
  n = strtoll(argv[1], NULL, 10);
  c.n = (MKL_INT)n;
  c.inA = strcmp(argv[2], "A") == 0;
  known = lnBadValue(argv[3], &c.value, &c.imag);
  if (d == NULL || n < 3 || known < 0 || (!c.inA && strcmp(argv[2], "b"))
      || (!c.inA && !d->rhs) || (c.imag && !d->cplx)) {
    lnOut("FAIL", "unknown case: %s %s %s %s", argv[0], argv[1], argv[2],
          argv[3]);
    return 2;
  }
  c.spoil = known;
  c.err = NAN;
  lnXerblaUse(!(argc > 4 && strcmp(argv[4], "mkl") == 0));
  t0 = lnClockMs();
  d->run(&c);
  t1 = lnClockMs();
  if (isnan(c.err))
    lnOut("RESULT", "%s n=%lld %s=%s info=%lld xerbla=%d first=%s last=%s "
          "nonfinite=%lld/%lld err=- ms=%.3f%s", d->name, n, argv[2],
          argv[3], (long long)c.info, lnXerblaCount(), lnXerblaFirst(),
          lnXerblaLast(), (long long)c.nonFinite, (long long)c.outputs,
          t1 - t0, c.extra);
  else
    lnOut("RESULT", "%s n=%lld %s=%s info=%lld xerbla=%d first=%s last=%s "
          "nonfinite=%lld/%lld err=%.3g ms=%.3f%s", d->name, n, argv[2],
          argv[3], (long long)c.info, lnXerblaCount(), lnXerblaFirst(),
          lnXerblaLast(), (long long)c.nonFinite, (long long)c.outputs,
          c.err, t1 - t0, c.extra);
  freeAll();
  return 0;
}

/* ------------------------------------------------------------------------
** info and list
*/

static void info(void) {
  static const struct {
    int code;
    const char *name;
  } branches[] = {
    {MKL_CBWR_COMPATIBLE, "COMPATIBLE"}, {MKL_CBWR_SSE2, "SSE2"},
    {MKL_CBWR_SSE4_2, "SSE4_2"},         {MKL_CBWR_AVX2, "AVX2"},
    {MKL_CBWR_AVX512, "AVX512"},         {MKL_CBWR_AVX512_E1, "AVX512_E1"},
    {MKL_CBWR_AVX10, "AVX10"},
  };
  char version[200];
  int branch = mkl_cbwr_get_auto_branch();
  const char *name = "?";
  mkl_get_version_string(version, (int)sizeof version);
  for (size_t i = 0; i < sizeof branches / sizeof branches[0]; i++)
    if (branches[i].code == branch)
      name = branches[i].name;
  lnOut("INFO", "%s", version);
  lnOut("INFO", "MKL code path (mkl_cbwr_get_auto_branch): %s (%d)", name,
        branch);
}

static void list(void) {
  printf("DRIVERS");
  for (size_t i = 0; i < sizeof drivers / sizeof drivers[0]; i++)
    printf(" %s:%s%s", drivers[i].name, drivers[i].cplx ? "z" : "d",
           drivers[i].rhs ? "b" : "");
  printf("\n");
  lnGeevList();
  fflush(stdout);
}

int main(int argc, char **argv) {
  int seconds = 60, rc = 0;
  setvbuf(stdout, NULL, _IONBF, 0);
  if (argc > 2 && strcmp(argv[1], "-t") == 0) {
    seconds = atoi(argv[2]);
    argc -= 2;
    argv += 2;
  }
  if (seconds < 1)
    seconds = 1;
  watchdogStart(seconds);
  if (argc >= 2 && strcmp(argv[1], "info") == 0)
    info();
  else if (argc >= 2 && strcmp(argv[1], "list") == 0)
    list();
  else if (argc >= 2 && strcmp(argv[1], "run") == 0)
    rc = runDriver(argc - 2, argv + 2);
  else if (argc >= 2 && strcmp(argv[1], "geev") == 0)
    rc = lnGeevRun(argc - 2, argv + 2);
  else {
    lnOut("FAIL", "usage: lapacknan [-t seconds] info|list|run|geev ...");
    rc = 2;
  }
  return rc;
}
