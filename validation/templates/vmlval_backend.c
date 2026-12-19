/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** Backend half of the val-vml-mode prototype (PLAN.md val-vml-mode,
** design sections 10 and 16): VML calls with a mode per call and without
** one, the mode, the error status and the error callback of the calling
** thread. The question is whether this state of VML belongs to each
** thread on Windows as on Linux, and which bits of a mode per call fall
** back to the mode of the thread. MKL comes statically, ILP64 and
** sequential from MKL::MKL through numlu::layer_backend. All functions
** may run in several threads at once; the only state here is the
** counter of the error callback.
*/

#include <errno.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "mkl.h"

#include "vmlval_backend.h"

#if !defined(MKL_ILP64)
#error "vmlval_backend.c needs MKL_ILP64 (from MKL::MKL)"
#endif
_Static_assert(sizeof(MKL_INT) == 8, "MKL_INT must have 64 bits (ILP64)");

#define NGRID 1024

static atomic_llong callbackCalls;

/* Own xerbla (design section 10): prints nothing, returns, keeps nothing */
static void ownXerbla(const char *name, const int *num, const int len) {
  (void)name;
  (void)num;
  (void)len;
}

void vvbInit(void) {
  mkl_set_xerbla(ownXerbla);
}

void vvbVersion(char *buf, int len) {
  mkl_get_version_string(buf, len);
}

/* ------------------------------------------------------------------------
** Mode, status and callback of the thread
*/

typedef struct {
  const char *name;
  int64_t value;
} NamedConst;

static const NamedConst constants[] = {
  {"HA", VML_HA},
  {"LA", VML_LA},
  {"EP", VML_EP},
  {"ERRMODE_IGNORE", VML_ERRMODE_IGNORE},
  {"ERRMODE_NOERR", VML_ERRMODE_NOERR},
  {"ERRMODE_ERRNO", VML_ERRMODE_ERRNO},
  {"ERRMODE_STDERR", VML_ERRMODE_STDERR},
  {"ERRMODE_EXCEPT", VML_ERRMODE_EXCEPT},
  {"ERRMODE_CALLBACK", VML_ERRMODE_CALLBACK},
  {"ERRMODE_DEFAULT", VML_ERRMODE_DEFAULT},
  {"FTZDAZ_ON", VML_FTZDAZ_ON},
  {"FTZDAZ_OFF", VML_FTZDAZ_OFF},
  {"FTZDAZ_CURRENT", VML_FTZDAZ_CURRENT},
  {"TRAP_INVALID", VML_TRAP_INVALID},
  {"TRAP_DIVBYZERO", VML_TRAP_DIVBYZERO},
  {"TRAP_OVERFLOW", VML_TRAP_OVERFLOW},
  {"TRAP_UNDERFLOW", VML_TRAP_UNDERFLOW},
  {"STATUS_ERRDOM", VML_STATUS_ERRDOM},
  {"STATUS_SING", VML_STATUS_SING},
  {"STATUS_OVERFLOW", VML_STATUS_OVERFLOW},
  {"STATUS_UNDERFLOW", VML_STATUS_UNDERFLOW},
  {NULL, 0}
};

int64_t vvbConst(const char *name) {
  const NamedConst *c;
  for (c = constants; c->name != NULL; c++)
    if (strcmp(c->name, name) == 0)
      return c->value;
  return -1;
}

int64_t vvbGetMode(void) {
  return (int64_t)vmlGetMode();
}

int64_t vvbSetMode(int64_t mode) {
  return (int64_t)vmlSetMode((MKL_UINT)mode);
}

int vvbGetStatus(void) {
  return (int)vmlGetErrStatus();
}

void vvbClearStatus(void) {
  vmlClearErrStatus();
}

static int countingCallback(DefVmlErrorContext *ctx) {
  (void)ctx;
  atomic_fetch_add(&callbackCalls, 1);
  return 0;
}

void vvbCallback(int on) {
  if (on)
    vmlSetErrorCallBack(countingCallback);
  else
    vmlClearErrorCallBack();
}

int vvbCallbackKind(void) {
  VMLErrorCallBack cb = vmlGetErrorCallBack();
  if (cb == NULL)
    return 0;
  return cb == countingCallback ? 1 : 2;
}

int64_t vvbCallbackCount(void) {
  return (int64_t)atomic_load(&callbackCalls);
}

/* ------------------------------------------------------------------------
** Input sets and VML calls
*/

enum { F_EXP, F_LN, F_SQRT, F_SIN, F_POW, F_POWX, F_ZEXP, F_ZLN, F_NONE };

static const char *const fnNames[] = {
  "exp", "ln", "sqrt", "sin", "pow", "powx", "zexp", "zln", NULL
};

static int fnIndex(const char *fn) {
  int i;
  for (i = 0; fnNames[i] != NULL; i++)
    if (strcmp(fnNames[i], fn) == 0)
      return i;
  return F_NONE;
}

/* Fills a (and b for pow) with n values of the set; *scalar is the
   exponent of powx; returns n (complex: number of complex values), or -1 */
static int64_t fillSet(int f, const char *set, double *a, double *b,
                       double *scalar) {
  int64_t i, n;
  *scalar = 1.37;
  if (strcmp(set, "grid") == 0) {
    for (i = 0; i < NGRID; i++) {
      /* exact in binary: (i + 0.5) / 1024 plus a few low bits */
      double u = ((double)i + 0.5) / NGRID + (double)i * 0x1p-30;
      double v = 1.0 - u;
      switch (f) {
      case F_EXP: a[i] = -700.0 + 1400.0 * u; break;
      case F_LN:
      case F_SQRT: a[i] = 1e-3 + 1e3 * u; break;
      case F_SIN: a[i] = -100.0 + 200.0 * u; break;
      case F_POW: a[i] = 0.1 + 10.0 * u; b[i] = -5.0 + 10.0 * v; break;
      case F_POWX: a[i] = 0.1 + 10.0 * u; break;
      case F_ZEXP:
        a[2 * i] = -50.0 + 100.0 * u;
        a[2 * i + 1] = -10.0 + 20.0 * v;
        break;
      case F_ZLN:
        a[2 * i] = -5.0 + 10.0 * u;
        a[2 * i + 1] = 0.5 + 3.0 * u;
        break;
      default: return -1;
      }
    }
    return NGRID;
  }
  if (strcmp(set, "err") == 0) {
    static const double expv[] = {1000.0, -1000.0, 1.0};
    static const double lnv[] = {-1.0, 0.0, 2.0};
    static const double sqrtv[] = {-1.0, 4.0};
    static const double powa[] = {0.0, -8.0, 2.0};
    static const double powb[] = {-1.0, 0.5, 3.0};
    static const double powxa[] = {0.0, -8.0, 4.0};
    static const double zexpv[] = {1000.0, 0.0, 1.0, 1.0};
    static const double zlnv[] = {0.0, 0.0, 1.0, 1.0};
    const double *src = NULL;
    switch (f) {
    case F_EXP: src = expv; n = 3; break;
    case F_LN: src = lnv; n = 3; break;
    case F_SQRT: src = sqrtv; n = 2; break;
    case F_SIN:
      a[0] = HUGE_VAL;
      a[1] = 1.0;
      return 2;
    case F_POW:
      memcpy(b, powb, sizeof powb);
      src = powa;
      n = 3;
      break;
    case F_POWX: src = powxa; n = 3; *scalar = -0.5; break;
    case F_ZEXP: memcpy(a, zexpv, sizeof zexpv); return 2;
    case F_ZLN: memcpy(a, zlnv, sizeof zlnv); return 2;
    default: return -1;
    }
    memcpy(a, src, (size_t)n * sizeof(double));
    return n;
  }
  if (strcmp(set, "tiny") == 0) {
    static const double expv[] = {-740.0, -745.0, -720.0, -708.5};
    static const double lnv[] = {1e-310, 5e-324, 2.2e-308};
    static const double sqrtv[] = {1e-310, 5e-324, 4e-320};
    switch (f) {
    case F_EXP: memcpy(a, expv, sizeof expv); return 4;
    case F_LN: memcpy(a, lnv, sizeof lnv); return 3;
    case F_SQRT: memcpy(a, sqrtv, sizeof sqrtv); return 3;
    default: return -1;
    }
  }
  return -1;
}

int vvbRun(const char *fn, const char *set, int64_t mode, double *y,
           int64_t cap, int64_t *count, int *err) {
  static const int64_t maxIn = 2 * NGRID;
  double a[2 * NGRID], b[2 * NGRID], scalar;
  int f = fnIndex(fn);
  int cplx = f == F_ZEXP || f == F_ZLN;
  int64_t n;
  MKL_INT N;
  MKL_INT64 m = (MKL_INT64)mode;
  MKL_Complex16 *za = (MKL_Complex16 *)(void *)a;
  MKL_Complex16 *zy = (MKL_Complex16 *)(void *)y;

  *count = 0;
  *err = 0;
  if (f == F_NONE)
    return -1;
  n = fillSet(f, set, a, b, &scalar);
  if (n < 0 || n > maxIn || (cplx ? 2 * n : n) > cap)
    return -1;
  N = (MKL_INT)n;
  errno = 0;
  if (mode >= 0) {
    switch (f) {
    case F_EXP: vmdExp(N, a, y, m); break;
    case F_LN: vmdLn(N, a, y, m); break;
    case F_SQRT: vmdSqrt(N, a, y, m); break;
    case F_SIN: vmdSin(N, a, y, m); break;
    case F_POW: vmdPow(N, a, b, y, m); break;
    case F_POWX: vmdPowx(N, a, scalar, y, m); break;
    case F_ZEXP: vmzExp(N, za, zy, m); break;
    case F_ZLN: vmzLn(N, za, zy, m); break;
    default: return -1;
    }
  } else {
    switch (f) {
    case F_EXP: vdExp(N, a, y); break;
    case F_LN: vdLn(N, a, y); break;
    case F_SQRT: vdSqrt(N, a, y); break;
    case F_SIN: vdSin(N, a, y); break;
    case F_POW: vdPow(N, a, b, y); break;
    case F_POWX: vdPowx(N, a, scalar, y); break;
    case F_ZEXP: vzExp(N, za, zy); break;
    case F_ZLN: vzLn(N, za, zy); break;
    default: return -1;
    }
  }
  *err = errno;
  *count = cplx ? 2 * n : n;
  return 0;
}

/* ------------------------------------------------------------------------
** Cost of the mode bits
*/

static double nowNs(void) {
#if defined(_WIN32)
  LARGE_INTEGER t, f;
  QueryPerformanceCounter(&t);
  QueryPerformanceFrequency(&f);
  return (double)t.QuadPart * 1e9 / (double)f.QuadPart;
#else
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
#endif
}

double vvbTime(int64_t mode, int64_t n, int64_t reps) {
  double a[NGRID], y[NGRID], best = -1.0;
  int64_t i, r;
  int round;
  if (n < 1 || n > NGRID || reps < 1)
    return -1.0;
  for (i = 0; i < n; i++)
    a[i] = -5.0 + 10.0 * (double)i / (double)n;
  for (round = 0; round < 5; round++) {
    double t0 = nowNs(), dt;
    for (r = 0; r < reps; r++)
      vmdExp((MKL_INT)n, a, y, (MKL_INT64)mode);
    dt = (nowNs() - t0) / (double)reps;
    if (best < 0.0 || dt < best)
      best = dt;
  }
  return best;
}
