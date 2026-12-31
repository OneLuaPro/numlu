/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlcomplex.h - numlu's complex structs and the basic operations on
** complex128 (task core-dtype; design sections 2 and 9, #45, #177, #184,
** #224)
**
** No complex.h and no C99 complex type in numlu: the C99 operators call
** different routines depending on the compiler, so numlu writes the
** formulas out, the same ones lcomplex computes since v1.2.0. Every
** operation is rounded on its own, without reciprocal and without
** rearranging; contraction into FMA is off (the CMake switches and the
** pragma of nlport.h, which is included first). Inf and NaN are not
** post-processed after C99 annex G: (1 + 0i) / (0 + 0i) is nan + nan i
** (design section 9). Every kernel and every scalar operation on complex
** values goes through these functions (G69), so that (A / B)[k] equals
** A[k] / B[k] in Lua with lcomplex.
**
** nl_Complex64 holds the elements of complex64, a storage type until
** after 1.0 (#220); it has no arithmetic yet.
*/

#ifndef NLCOMPLEX_H
#define NLCOMPLEX_H

#include "nlport.h"

#include <math.h>                 /* fabs, hypot */

/* complex128: the layout of MKL_Complex16, _Dcomplex, C99 double complex
   and of an lcomplex value (two LUA_NUMBER, design #47) */
typedef struct nl_Complex {
  double re, im;
} nl_Complex;

/* complex64: the layout of MKL_Complex8 and C99 float complex */
typedef struct nl_Complex64 {
  float re, im;
} nl_Complex64;

static inline nl_Complex nl_complex(double re, double im) {
  nl_Complex z;
  z.re = re;
  z.im = im;
  return z;
}

static inline nl_Complex nl_cadd(nl_Complex z, nl_Complex w) {
  return nl_complex(z.re + w.re, z.im + w.im);
}

static inline nl_Complex nl_csub(nl_Complex z, nl_Complex w) {
  return nl_complex(z.re - w.re, z.im - w.im);
}

static inline nl_Complex nl_cneg(nl_Complex z) {
  return nl_complex(-z.re, -z.im);
}

static inline nl_Complex nl_cconj(nl_Complex z) {
  return nl_complex(z.re, -z.im);
}

/* (a + bi)(c + di) = (ac - bd) + (ad + bc)i. A real factor s is s + 0i
   in the same formula, not componentwise (design section 9): (1 + 0i)
   times inf + 0i is inf + nan i, because 0 * inf arises. */
static inline nl_Complex nl_cmul(nl_Complex z, nl_Complex w) {
  return nl_complex(z.re * w.re - z.im * w.im,
                    z.re * w.im + z.im * w.re);
}

/* (a + bi) / (c + di) by Smith's method, exactly as written out in design
   section 2: if |c| >= |d|, r = d / c, n = c + d r, result
   ((a + b r) / n) + ((b - a r) / n) i; otherwise r = c / d, n = c r + d,
   result ((a r + b) / n) + ((b r - a) / n) i. Smith can overflow or
   underflow within a factor of two of the largest double or near the
   subnormals: (1e308 + 1e308i) / (1e308 + 1e308i) is nan + 0i. */
static inline nl_Complex nl_cdiv(nl_Complex z, nl_Complex w) {
  double a = z.re, b = z.im, c = w.re, d = w.im, r, n;
  if (fabs(c) >= fabs(d)) {
    r = d / c;
    n = c + d * r;
    return nl_complex((a + b * r) / n, (b - a * r) / n);
  }
  r = c / d;
  n = c * r + d;
  return nl_complex((a * r + b) / n, (b * r - a) / n);
}

/* |z| through the C library's hypot, as lcomplex computes it; not
   correctly rounded, because IEEE does not specify hypot (design section
   9). icx vectorizes it into SVML's hypot only outside /fp:precise
   (val-lcomplex, #224), which the CMake switches rule out. */
static inline double nl_cabs(nl_Complex z) {
  return hypot(z.re, z.im);
}

/* isnan, isinf and isfinite of math.h for the kernels, 0 or 1. Written as
   comparisons, because icx vectorizes no loop with the macros isnan and
   isinf (measured: 4 to 10 times slower, #270) */
static inline int nl_isnan(double x) {
  return x != x;
}

static inline int nl_isinf(double x) {
  return fabs(x) == INFINITY;
}

static inline int nl_isfinite(double x) {
  return fabs(x) < INFINITY;
}

/* A complex value is NaN or infinite if one of its parts is, and finite
   if both are (as in NumPy); each returns 0 or 1 */
static inline int nl_cisnan(nl_Complex z) {
  return nl_isnan(z.re) | nl_isnan(z.im);
}

static inline int nl_cisinf(nl_Complex z) {
  return nl_isinf(z.re) | nl_isinf(z.im);
}

static inline int nl_cisfinite(nl_Complex z) {
  return nl_isfinite(z.re) & nl_isfinite(z.im);
}

#endif /* NLCOMPLEX_H */
