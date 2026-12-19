/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** fma_contract.c: the kernels of val-nan (PLAN.md val-nan; design section
** 14, #109, #184). val_nan.lua compiles this file with many sets of
** floating-point switches, counts the FMA instructions in its assembler
** output and links it with fma_main.c (always built with numlu's own
** switches), which compares the results against references with two
** roundings. The file includes no header, so that it also compiles for a
** foreign target.
**
** With USE_PRAGMA defined it starts with the pragma of the portability
** header (task port-header): clang and icx know only the STDC pragma,
** icx on Windows defines both __clang__ and _MSC_VER, so __clang__ comes
** first; the MSVC pragma is for cl.
*/

#if defined(USE_PRAGMA)
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif
#endif

typedef struct {
  double re, im;
} fcCx;

/* One complex product as numlu's struct writes it: (ac - bd) + (ad + bc)i
** (design section 9); every operation rounded on its own unless the
** compiler contracts. */
static fcCx fcMul(fcCx x, fcCx y) {
  fcCx r;
  r.re = x.re * y.re - x.im * y.im;
  r.im = x.re * y.im + x.im * y.re;
  return r;
}

/* out[k] = z[k] * conj(z[k]); exactly real without contraction, with FMA
** the imaginary part becomes the rounding error of re * im */
void fcZConj(fcCx *restrict out, const fcCx *z, long n) {
  for (long k = 0; k < n; k++) {
    fcCx c;
    c.re = z[k].re;
    c.im = -z[k].im;
    out[k] = fcMul(z[k], c);
  }
}

/* out[k] = a[k] * b[k], complex */
void fcCMul(fcCx *restrict out, const fcCx *a, const fcCx *b, long n) {
  for (long k = 0; k < n; k++)
    out[k] = fcMul(a[k], b[k]);
}

/* out[k] = a[k] * b[k] + c[k], real: the plain form of contraction */
void fcMadd(double *restrict out, const double *a, const double *b,
            const double *c, long n) {
  for (long k = 0; k < n; k++)
    out[k] = a[k] * b[k] + c[k];
}
