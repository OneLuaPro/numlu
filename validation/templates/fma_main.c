/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** fma_main.c: the driver of the kernels in fma_contract.c (PLAN.md
** val-nan). val_nan.lua builds it with numlu's own floating-point
** switches and links it with fma_contract.c compiled with the switches
** under test. It fills arrays with pseudo-random numbers of a fixed seed,
** runs the kernels and compares every result with a reference in which
** each product is rounded on its own (stored through a volatile), so a
** contracted kernel shows up as a difference. Prints one result per line,
** "name value", for val_nan.lua:
**   cpufma     1 if the processor has FMA instructions (CPUID 1, ECX 12)
**   zconj      number of z * conj(z) with an imaginary part other than 0
**   zconjmax   largest such |imaginary part| relative to the real part
**   cmul       number of complex products that differ from the reference
**   madd       number of a * b + c that differ from the reference
*/

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

typedef struct {
  double re, im;
} fcCx;

void fcZConj(fcCx *restrict out, const fcCx *z, long n);
void fcCMul(fcCx *restrict out, const fcCx *a, const fcCx *b, long n);
void fcMadd(double *restrict out, const double *a, const double *b,
            const double *c, long n);

#define N 4096

static uint64_t state = 0x9E3779B97F4A7C15u;

/* splitmix64; a double in [-2, 2) with a full 53-bit mantissa */
static double nextDouble(void) {
  uint64_t z = (state += 0x9E3779B97F4A7C15u);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
  z ^= z >> 31;
  return ldexp((double)(z >> 11), -51) - 2.0;
}

/* a product rounded on its own */
static double mul1(double a, double b) {
  volatile double p = a * b;
  return p;
}

static int cpuHasFma(void) {
#if defined(_MSC_VER)
  int r[4];
  __cpuid(r, 1);
  return (r[2] >> 12) & 1;
#elif defined(__x86_64__) || defined(__i386__)
  unsigned a, b, c, d;
  if (!__get_cpuid(1, &a, &b, &c, &d))
    return 0;
  return (int)((c >> 12) & 1);
#else
  return 0;
#endif
}

int main(void) {
  static fcCx z[N], w[N], out[N];
  static double a[N], b[N], c[N], r[N];
  long zconj = 0, cmul = 0, madd = 0;
  double zconjMax = 0.0;

  for (long k = 0; k < N; k++) {
    z[k].re = nextDouble();
    z[k].im = nextDouble();
    w[k].re = nextDouble();
    w[k].im = nextDouble();
    a[k] = nextDouble();
    b[k] = nextDouble();
    c[k] = nextDouble();
  }

  fcZConj(out, z, N);
  for (long k = 0; k < N; k++) {
    if (out[k].im != 0.0) {
      double rel = fabs(out[k].im) / out[k].re;
      zconj++;
      if (rel > zconjMax)
        zconjMax = rel;
    }
  }

  fcCMul(out, z, w, N);
  for (long k = 0; k < N; k++) {
    double re = mul1(z[k].re, w[k].re) - mul1(z[k].im, w[k].im);
    double im = mul1(z[k].re, w[k].im) + mul1(z[k].im, w[k].re);
    if (out[k].re != re || out[k].im != im)
      cmul++;
  }

  fcMadd(r, a, b, c, N);
  for (long k = 0; k < N; k++) {
    if (r[k] != mul1(a[k], b[k]) + c[k])
      madd++;
  }

  printf("cpufma %d\n", cpuHasFma());
  printf("zconj %ld\n", zconj);
  printf("zconjmax %.3g\n", zconjMax);
  printf("cmul %ld\n", cmul);
  printf("madd %ld\n", madd);
  return 0;
}
