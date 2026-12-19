/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nanval.c: NaN, signed zero and subnormal numbers under one set of
** floating-point switches (PLAN.md val-nan; design section 14, #88,
** #184). val_nan.lua compiles this program with each model under test
** (numlu's switches, precise, the default of the compiler, fast, ...) and
** runs it with the bit patterns of NaN, Inf, 1, -0 and 1e-310 in hex:
**   nanval 7ff8000000000000 7ff0000000000000 3ff0000000000000
**          8000000000000000 000012688b70e62b
** so that every special value is created at run time and the compiler
** cannot fold the checks. The values come from integers through memcpy,
** not from strtod: under finite-math-only the compiler may assume that a
** double returned by a call is no NaN. Prints one result per line,
** "name value":
**   macro.fastmath   1 if __FAST_MATH__ is defined, else 0
**   macro.finite     value of __FINITE_MATH_ONLY__, or "undef"
**   nan.<check>      1 if the check behaves as IEEE 754 and C11 require,
**                    0 if the compiler optimized it away or changed it;
**                    a NaN found by its bits is the ground truth
**   csr.main         MXCSR when main starts (x86; "-" elsewhere): bit 15
**                    is FTZ, bit 6 DAZ; a compiler may set them in the
**                    startup code of a program (icx outside precise)
**   sub.main         1e-310 * 0.5 in the main thread (0 under FTZ/DAZ)
**   csr.thread       MXCSR in a new native thread, sub.thread its product
**   sub.mainftz      the product in main after setting FTZ and DAZ there
**   csr.inherit      MXCSR in a thread started after that, sub.inherit its
**                    product: does a new thread inherit FTZ/DAZ?
*/

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#include <process.h>
#else
#include <pthread.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define NV_HAVE_CSR 1
#endif

#define NV_N 1000
#define NV_NANS 10
#define NV_FTZ 0x8000u
#define NV_DAZ 0x0040u

static double vNan, vInf, vOne, vNegZero, vSmall;

static double fromBits(const char *hex) {
  uint64_t u = (uint64_t)strtoull(hex, NULL, 16);
  double x;
  memcpy(&x, &u, sizeof x);
  return x;
}

/* NaN by its bits: exponent all ones, mantissa not zero. The bytes
** (little-endian, x86) are read through a volatile, so that the compiler
** cannot turn the test back into a floating-point class test, which
** finite-math-only folds. */
static int bitsNan(double x) {
  volatile double v = x;
  const volatile unsigned char *p = (const volatile unsigned char *)&v;
  uint64_t u = 0;
  for (size_t i = 0; i < sizeof v; i++)
    u |= (uint64_t)p[i] << (8 * i);
  return (u & 0x7FF0000000000000u) == 0x7FF0000000000000u
         && (u & 0x000FFFFFFFFFFFFFu) != 0;
}

static unsigned getCsr(void) {
#if defined(NV_HAVE_CSR)
  return _mm_getcsr();
#else
  return 0;
#endif
}

static void setCsr(unsigned v) {
#if defined(NV_HAVE_CSR)
  _mm_setcsr(v);
#else
  (void)v;
#endif
}

static void printCsr(const char *name, unsigned v) {
#if defined(NV_HAVE_CSR)
  printf("%s 0x%04x\n", name, v);
#else
  (void)v;
  printf("%s -\n", name);
#endif
}

static void result(const char *name, int ok) {
  printf("nan.%s %d\n", name, ok ? 1 : 0);
}

/* NaN last, as numlu's sort will order (design section 9) */
static int cmpNanLast(const void *pa, const void *pb) {
  double a = *(const double *)pa, b = *(const double *)pb;
  if (a < b)
    return -1;
  if (a > b)
    return 1;
  if (a == b)
    return 0;
  return (a != a) - (b != b);
}

/* ------------------------------------------------------------------------
** The product in a new native thread
*/

typedef struct {
  unsigned csr;
  double product;
} nvThreadResult;

static void threadWork(nvThreadResult *res) {
  volatile double half = 0.5;
  res->csr = getCsr();
  res->product = vSmall * half;
}

#if defined(_WIN32)
static unsigned __stdcall threadMain(void *arg) {
  threadWork(arg);
  return 0;
}

static int runThread(nvThreadResult *res) {
  uintptr_t h = _beginthreadex(NULL, 0, threadMain, res, 0, NULL);
  if (h == 0)
    return 0;
  WaitForSingleObject((HANDLE)h, INFINITE);
  CloseHandle((HANDLE)h);
  return 1;
}
#else
static void *threadMain(void *arg) {
  threadWork(arg);
  return NULL;
}

static int runThread(nvThreadResult *res) {
  pthread_t t;
  if (pthread_create(&t, NULL, threadMain, res) != 0)
    return 0;
  pthread_join(t, NULL);
  return 1;
}
#endif

int main(int argc, char **argv) {
  static double a[NV_N], sorted[NV_N];
  unsigned csrMain = getCsr();
  volatile double half = 0.5;
  double expected = 0.0, sum = 0.0, all = 0.0, mx;
  long count = 0, countIsnan = 0;
  nvThreadResult tr;

  if (argc != 6) {
    fprintf(stderr, "usage: nanval <bits of NaN, Inf, 1, -0, 1e-310>\n");
    return 2;
  }
  vNan = fromBits(argv[1]);
  vInf = fromBits(argv[2]);
  vOne = fromBits(argv[3]);
  vNegZero = fromBits(argv[4]);
  vSmall = fromBits(argv[5]);
  if (strtoull(argv[1], NULL, 16) != 0x7FF8000000000000u
      || strtoull(argv[5], NULL, 16) == 0) {
    fprintf(stderr, "nanval: the arguments are not the bits of NaN, Inf, "
            "1, -0 and 1e-310\n");
    return 2;
  }

#if defined(__FAST_MATH__)
  printf("macro.fastmath 1\n");
#else
  printf("macro.fastmath 0\n");
#endif
#if defined(__FINITE_MATH_ONLY__)
  printf("macro.finite %d\n", (int)__FINITE_MATH_ONLY__);
#else
  printf("macro.finite undef\n");
#endif

  /* single values */
  result("isnan", isnan(vNan) && !isnan(vOne));
  result("selfne", vNan != vNan && !(vOne != vOne));
  result("selfeq", !(vNan == vNan));
  result("order", !(vNan < vOne) && !(vNan > vOne) && !(vNan <= vOne)
                    && !(vNan >= vOne));
  result("isinf", isinf(vInf) && !isinf(vNan) && !isinf(vOne));
  result("isfinite", !isfinite(vNan) && !isfinite(vInf) && isfinite(vOne));
  result("fmax", fmax(vNan, vOne) == vOne && fmin(vOne, vNan) == vOne);
  result("infops", bitsNan(vInf - vInf) && bitsNan(vNegZero * vInf));
  result("xminusx", bitsNan(vNan - vNan));
  result("xtimes0", bitsNan(vNan * 0.0));
  result("signzero", signbit(vNegZero) && !signbit(vNegZero + 0.0));

  /* loops over an array with NV_NANS NaNs among the numbers 1 .. NV_N */
  for (long k = 0; k < NV_N; k++) {
    if (k % (NV_N / NV_NANS) == 7) {
      a[k] = vNan;
    } else {
      a[k] = (double)(k + 1) * vOne;
      expected += (double)(k + 1);
    }
  }
  for (long k = 0; k < NV_N; k++) {
    count += a[k] != a[k];
    countIsnan += isnan(a[k]) != 0;
    if (a[k] == a[k])
      sum += a[k];
    all += a[k];
  }
  mx = a[0];
  for (long k = 1; k < NV_N; k++) {
    if (a[k] > mx || a[k] != a[k])
      mx = (mx != mx) ? mx : a[k];
  }
  result("count", count == NV_NANS);
  result("countisnan", countIsnan == NV_NANS);
  result("skipsum", sum == expected);
  result("propagate", bitsNan(all));
  result("maxnan", bitsNan(mx));

  memcpy(sorted, a, sizeof a);
  qsort(sorted, NV_N, sizeof sorted[0], cmpNanLast);
  {
    int ok = 1;
    for (long k = 0; k < NV_N - NV_NANS; k++) {
      if (bitsNan(sorted[k]) || (k > 0 && !(sorted[k - 1] < sorted[k])))
        ok = 0;
    }
    for (long k = NV_N - NV_NANS; k < NV_N; k++) {
      if (!bitsNan(sorted[k]))
        ok = 0;
    }
    result("sort", ok);
  }

  /* subnormal numbers and the control register */
  printCsr("csr.main", csrMain);
  printf("sub.main %.17g\n", vSmall * half);
  if (!runThread(&tr)) {
    fprintf(stderr, "nanval: cannot start a thread\n");
    return 2;
  }
  printCsr("csr.thread", tr.csr);
  printf("sub.thread %.17g\n", tr.product);

  setCsr(csrMain | NV_FTZ | NV_DAZ);
  printf("sub.mainftz %.17g\n", vSmall * half);
  if (!runThread(&tr)) {
    fprintf(stderr, "nanval: cannot start a thread\n");
    return 2;
  }
  setCsr(csrMain);
  printCsr("csr.inherit", tr.csr);
  printf("sub.inherit %.17g\n", tr.product);
  return 0;
}
