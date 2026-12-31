/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** kernvalues.h - what the tests of the generated kernels share
** (test_core_kernel.c, test_core_math.c, test_backend_vml.c): the edge
** values of every dtype, reading and writing an element of any dtype,
** comparing and hashing with every NaN as one value (design section 16,
** first tier), one call of a kernel, sentinel bytes. Include it in one .c
** file per test program, after nlport.h.
*/

#ifndef KERNVALUES_H
#define KERNVALUES_H

#include <float.h>
#include <math.h>
#include <string.h>

#include "nlcomplex.h"
#include "nldtype.h"
#include "nliter.h"

static inline int64_t esOf(int d) {
  return (int64_t)nl_dtype(d)->size;
}

static inline int kindOf(int d) {
  return nl_dtype(d)->kind;
}

/* FNV-1a over bytes */
static inline void hashBytes(uint64_t *h, const void *p, size_t n) {
  const unsigned char *b = (const unsigned char *)p;
  size_t i;
  for (i = 0; i < n; i++) {
    *h ^= b[i];
    *h *= UINT64_C(0x100000001b3);
  }
}

static inline double bitsDouble(uint64_t u) {
  double d;
  memcpy(&d, &u, sizeof d);
  return d;
}

/* ---- Values --------------------------------------------------------------
** A value of any dtype as the test sees it: integers (bool as 0 or 1) in
** iv, real values in re, complex values in re and im. */

typedef struct Value {
  int64_t iv;
  double re, im;
} Value;

/* Reads element p of dtype d (memcpy: any alignment) */
static inline Value readValue(int d, const char *p) {
  Value v = {0, 0.0, 0.0};
  switch (d) {
  case NL_BOOL: { uint8_t x; memcpy(&x, p, 1); v.iv = x != 0; break; }
  case NL_INT8: { int8_t x; memcpy(&x, p, 1); v.iv = x; break; }
  case NL_UINT8: { uint8_t x; memcpy(&x, p, 1); v.iv = x; break; }
  case NL_INT16: { int16_t x; memcpy(&x, p, 2); v.iv = x; break; }
  case NL_UINT16: { uint16_t x; memcpy(&x, p, 2); v.iv = x; break; }
  case NL_INT32: { int32_t x; memcpy(&x, p, 4); v.iv = x; break; }
  case NL_UINT32: { uint32_t x; memcpy(&x, p, 4); v.iv = x; break; }
  case NL_INT64: memcpy(&v.iv, p, 8); break;
  case NL_FLOAT32: { float x; memcpy(&x, p, 4); v.re = x; break; }
  case NL_FLOAT64: memcpy(&v.re, p, 8); break;
  case NL_COMPLEX64: {
    nl_Complex64 z;
    memcpy(&z, p, 8);
    v.re = z.re;
    v.im = z.im;
    break;
  }
  default: {
    nl_Complex z;
    memcpy(&z, p, 16);
    v.re = z.re;
    v.im = z.im;
    break;
  }
  }
  return v;
}

/* The value as a double: integers converted, reals as they are */
static inline double realOf(int d, Value v) {
  return kindOf(d) <= NL_KIND_INT ? (double)v.iv : v.re;
}

static const int64_t INTS[] = {
  INT64_MIN, INT64_MIN + 1, -4294967297, -4294967296, -2147483649,
  -2147483647 - 1, -2147483647, -65537, -65536, -32769, -32768, -32767,
  -257, -256, -129, -128, -127, -2, -1, 0, 1, 2, 126, 127, 128, 254, 255,
  256, 32766, 32767, 32768, 65535, 65536, 2147483646, 2147483647,
  2147483648, 4294967295, 4294967296, 9007199254740992,
  9007199254740993, INT64_MAX - 1, INT64_MAX
};
#define NINTS ((int)(sizeof INTS / sizeof INTS[0]))

/* finite doubles; NaN and the infinities are added */
static const double FLOATS[] = {
  0.0, -0.0, 0.5, -0.5, 0.9999, -0.9999, 1.0, -1.0, 1.5, -1.5,
  -1.0000001, 127.9, 128.0, -128.9, -129.0, 255.5, 256.0, 32767.5,
  32768.0, -32768.9, -32769.0, 65535.9, 65536.0, 2147483647.5,
  2147483648.0, -2147483648.9, -2147483649.0, 4294967295.5, 4294967296.0,
  9007199254740992.0, 9223372036854774784.0, 9223372036854775808.0,
  -9223372036854775808.0, -9223372036854777856.0, 3.4028234663852886e38,
  3.5e38, -3.5e38, 1e300, -1e300, 1e-310, 1.4e-45, 2.5, -2.5, 3.0, 0.1,
  1e-8, 1.00001e10, 1e10
};
#define NFLOATS ((int)(sizeof FLOATS / sizeof FLOATS[0]))

static const double PARTS_RE[] = {0.0, -0.0, 1.5, -2.5, 1e300, 3.5e38,
                                  0.1, 1.0};
static const double PARTS_IM[] = {0.0, -0.0, 1.0, -1e-310, 2.5};
#define NRE ((int)(sizeof PARTS_RE / sizeof PARTS_RE[0]))
#define NIM ((int)(sizeof PARTS_IM / sizeof PARTS_IM[0]))

#define MAXVAL 128

/* Range of an integer dtype */
static inline void intRange(int d, int64_t *lo, int64_t *hi) {
  switch (d) {
  case NL_INT8: *lo = INT8_MIN; *hi = INT8_MAX; break;
  case NL_UINT8: *lo = 0; *hi = UINT8_MAX; break;
  case NL_INT16: *lo = INT16_MIN; *hi = INT16_MAX; break;
  case NL_UINT16: *lo = 0; *hi = UINT16_MAX; break;
  case NL_INT32: *lo = INT32_MIN; *hi = INT32_MAX; break;
  case NL_UINT32: *lo = 0; *hi = UINT32_MAX; break;
  case NL_BOOL: *lo = 0; *hi = 1; break;
  default: *lo = INT64_MIN; *hi = INT64_MAX; break;
  }
}

/* Writes the integer v (in range) as an element of integer dtype d */
static inline void putInt(int d, char *p, int64_t v) {
  switch (d) {
  case NL_INT8: { int8_t x = (int8_t)v; memcpy(p, &x, 1); break; }
  case NL_UINT8:
  case NL_BOOL: { uint8_t x = (uint8_t)v; memcpy(p, &x, 1); break; }
  case NL_INT16: { int16_t x = (int16_t)v; memcpy(p, &x, 2); break; }
  case NL_UINT16: { uint16_t x = (uint16_t)v; memcpy(p, &x, 2); break; }
  case NL_INT32: { int32_t x = (int32_t)v; memcpy(p, &x, 4); break; }
  case NL_UINT32: { uint32_t x = (uint32_t)v; memcpy(p, &x, 4); break; }
  default: memcpy(p, &v, 8); break;
  }
}

/* A double fits float32 without overflow (NaN and Inf are fine) */
static inline int fitsFloat(double x) {
  return isnan(x) || isinf(x) || fabs(x) <= FLT_MAX;
}

static inline void putFloat(char *p, double x) {
  float f = (float)x;
  memcpy(p, &f, 4);
}

static inline void putComplex(int d, char *p, double re, double im) {
  if (d == NL_COMPLEX64) {
    nl_Complex64 z;
    z.re = (float)re;
    z.im = (float)im;
    memcpy(p, &z, 8);
  } else {
    nl_Complex z = nl_complex(re, im);
    memcpy(p, &z, 16);
  }
}

/* The edge values of dtype d as elements in buf (room for MAXVAL); returns
   their number */
static inline int values(int d, char *buf) {
  const double qnan = bitsDouble(UINT64_C(0x7ff8000000000000));
  const double nnan = bitsDouble(UINT64_C(0xfff8000000000000));
  const double special[4] = {qnan, nnan, INFINITY, -INFINITY};
  int64_t es = esOf(d), lo, hi;
  int m = 0, i, j;
  if (d == NL_BOOL) {
    static const unsigned char bytes[] = {0, 1, 2, 0x80, 0xff};
    for (i = 0; i < 5; i++)
      buf[m++] = (char)bytes[i];
    return m;
  }
  if (kindOf(d) == NL_KIND_INT) {
    intRange(d, &lo, &hi);
    for (i = 0; i < NINTS; i++)
      if (INTS[i] >= lo && INTS[i] <= hi)
        putInt(d, buf + es * m++, INTS[i]);
    return m;
  }
  if (kindOf(d) == NL_KIND_FLOAT) {
    for (i = 0; i < NFLOATS + 4; i++) {
      double x = i < NFLOATS ? FLOATS[i] : special[i - NFLOATS];
      if (d == NL_FLOAT64)
        memcpy(buf + es * m++, &x, 8);
      else if (fitsFloat(x))
        putFloat(buf + es * m++, x);
    }
    return m;
  }
  for (i = 0; i < NRE + 2; i++)
    for (j = 0; j < NIM + 2; j++) {
      double re = i < NRE ? PARTS_RE[i] : special[(i - NRE) * 2];
      double im = j < NIM ? PARTS_IM[j] : special[(j - NIM) * 2 + 1];
      if (d == NL_COMPLEX64 && !(fitsFloat(re) && fitsFloat(im)))
        continue;
      putComplex(d, buf + es * m++, re, im);
    }
  return m;
}

/* 1 if the elements x and y of dtype d are the same: the same bytes, or
   NaN where both are NaN (part by part) */
static inline int sameElement(int d, const char *x, const char *y) {
  Value a, b;
  if (kindOf(d) <= NL_KIND_INT)
    return memcmp(x, y, (size_t)esOf(d)) == 0;
  a = readValue(d, x);
  b = readValue(d, y);
  if (isnan(a.re) != isnan(b.re) || isnan(a.im) != isnan(b.im))
    return 0;
  if (!isnan(a.re) && memcmp(&a.re, &b.re, sizeof a.re) != 0)
    return 0;
  return isnan(a.im) || memcmp(&a.im, &b.im, sizeof a.im) == 0;
}

/* Hashes element p of dtype d with every NaN as one value */
static inline void hashElement(uint64_t *h, int d, const char *p) {
  if (kindOf(d) <= NL_KIND_INT)
    hashBytes(h, p, (size_t)esOf(d));
  else {
    Value v = readValue(d, p);
    unsigned char nanByte = 0x7f;
    if (isnan(v.re))
      hashBytes(h, &nanByte, 1);
    else
      hashBytes(h, &v.re, sizeof v.re);
    if (isnan(v.im))
      hashBytes(h, &nanByte, 1);
    else
      hashBytes(h, &v.im, sizeof v.im);
  }
}

/* One call of a kernel with up to three operands */
static inline void call(nl_IterRunFn f, void *ctx, int64_t n, char *p0,
                 int64_t s0, char *p1, int64_t s1, char *p2, int64_t s2) {
  char *p[3];
  int64_t s[3];
  p[0] = p0;
  p[1] = p1;
  p[2] = p2;
  s[0] = s0;
  s[1] = s1;
  s[2] = s2;
  f(ctx, n, p, s);
}

/* ---- Sentinel bytes ------------------------------------------------------ */

/* Fills n elements of es bytes at p with the sentinel byte 0xa5 */
static inline void sentinel(char *p, int64_t bytes) {
  memset(p, 0xa5, (size_t)bytes);
}

static inline int isSentinel(const char *p, int64_t bytes) {
  int64_t i;
  for (i = 0; i < bytes; i++)
    if ((unsigned char)p[i] != 0xa5)
      return 0;
  return 1;
}

/* The largest element is 16 bytes; strided layouts need three times the
   room */
#define ROOM (3 * 16 * MAXVAL)

#endif /* KERNVALUES_H */
