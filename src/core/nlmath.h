/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlmath.h - the exact elementwise operations on one int64 or float64
** value (task gen-math; design sections 7 and 9, #92, #165, #188, #270)
**
** The generated kernels compute through these functions wherever one C
** operator is not enough (tools/kernels.lua names them), as they compute
** complex values through nlcomplex.h. The results are exact: the same
** bits with every compiler and processor, and those of Lua's operators
** where Lua has one, so (A % B)[k] equals A[k] % B[k].
**
** int64 wraps around like Lua's integers: computed in uint64_t and
** converted back, because signed overflow is undefined in C (#92).
*/

#ifndef NLMATH_H
#define NLMATH_H

#include "nlport.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "nlcomplex.h"

/* ---- int64 --------------------------------------------------------------- */

static inline int64_t nl_iadd(int64_t x, int64_t y) {
  return (int64_t)((uint64_t)x + (uint64_t)y);
}

static inline int64_t nl_isub(int64_t x, int64_t y) {
  return (int64_t)((uint64_t)x - (uint64_t)y);
}

static inline int64_t nl_imul(int64_t x, int64_t y) {
  return (int64_t)((uint64_t)x * (uint64_t)y);
}

static inline int64_t nl_ineg(int64_t x) {
  return (int64_t)(0u - (uint64_t)x);
}

/* |x|; INT64_MIN stays INT64_MIN, as math.abs in Lua */
static inline int64_t nl_iabs(int64_t x) {
  return x < 0 ? nl_ineg(x) : x;
}

static inline int64_t nl_isign(int64_t x) {
  return (int64_t)(x > 0) - (int64_t)(x < 0);
}

/* x // y as Lua computes it: rounded towards minus infinity. y = -1 is a
   negation, because INT64_MIN / -1 traps on x86. The caller refuses y = 0
   before the walk (nl_kernZero); here it gives 0 instead of a trap that
   would end the process. */
static inline int64_t nl_ifloordiv(int64_t x, int64_t y) {
  int64_t q;
  if (y == 0)
    return 0;
  if (y == -1)
    return nl_ineg(x);
  q = x / y;
  if ((x ^ y) < 0 && q * y != x)
    q--;
  return q;
}

/* x % y as Lua computes it: the sign of the divisor; y = 0 as above */
static inline int64_t nl_imod(int64_t x, int64_t y) {
  int64_t m;
  if (y == 0 || y == -1)
    return 0;
  m = x % y;
  if (m != 0 && (m ^ y) < 0)
    m += y;
  return m;
}

static inline int64_t nl_imin(int64_t x, int64_t y) {
  return x < y ? x : y;
}

static inline int64_t nl_imax(int64_t x, int64_t y) {
  return x > y ? x : y;
}

/* ---- float64 ------------------------------------------------------------- */

/* The positive quiet NaN, as numlu.nan. The macro NAN has the sign bit set
   with icx on Windows, whose math.h computes it as -(INFINITY * 0), and C
   code that prints the value shows "-nan" then. */
static inline double nl_nan(void) {
  const uint64_t bits = UINT64_C(0x7FF8000000000000);
  double x;
  memcpy(&x, &bits, sizeof x);
  return x;
}

/* x // y on floats as Lua computes it (NumPy's floor_divide differs:
   1.0 // 0.1 is 10 here and 9 there, design section 9) */
static inline double nl_ffloordiv(double x, double y) {
  return floor(x / y);
}

/* x % y on floats, luai_nummod of Lua: fmod is exact; a result whose sign
   differs from the divisor's moves by one divisor. A zero keeps the sign
   fmod gave it: -2.0 % 1.0 is -0.0 (#188). */
static inline double nl_ffmod(double x, double y) {
  double m = fmod(x, y);
  if (m > 0 ? y < 0 : (m < 0 && y > 0))
    m += y;
  return m;
}

/* The smaller and the larger value; NaN if one of them is NaN, as NumPy's
   minimum and maximum. Of two equal values (0.0 and -0.0) the second. */
static inline double nl_ffmin(double x, double y) {
  return x < y || nl_isnan(x) ? x : y;
}

static inline double nl_ffmax(double x, double y) {
  return x > y || nl_isnan(x) ? x : y;
}

/* -1, 0 or 1; NaN stays NaN, -0.0 gives 0.0 (NumPy) */
static inline double nl_fsign(double x) {
  return x > 0 ? 1.0 : x < 0 ? -1.0 : nl_isnan(x) ? x : 0.0;
}

/* The angle of a real value: 0, or pi for negative values and -0.0; NaN
   stays NaN (NumPy's angle, which computes atan2(0, x)) */
static inline double nl_fangle(double x) {
  if (nl_isnan(x))
    return x;
  return signbit(x) ? NL_PI : 0.0;
}

/* ---- complex128 ---------------------------------------------------------- */

/* z / |z|, 0 for 0 (NumPy 2, MATLAB). With one infinite part it is the
   direction of that part, whatever the other one is; with two, or with a
   NaN beside a finite part, it is NaN + NaN i (NumPy). |z| beyond the
   largest double is computed from z / 4, where NumPy returns (0, +-1) for
   finite values. Not exact, as nl_cabs. */
static inline nl_Complex nl_csign(nl_Complex z) {
  double m;
  if (isinf(z.re) && !isinf(z.im))
    return nl_complex(z.re > 0 ? 1.0 : -1.0, 0.0);
  if (isinf(z.im) && !isinf(z.re))
    return nl_complex(0.0, z.im > 0 ? 1.0 : -1.0);
  if (z.re == 0 && z.im == 0)
    return nl_complex(0.0, 0.0);
  m = nl_cabs(z);
  if (isinf(m)) {
    z = nl_complex(z.re / 4.0, z.im / 4.0);
    m = nl_cabs(z);
  }
  return nl_complex(z.re / m, z.im / m);
}

#endif /* NLMATH_H */
