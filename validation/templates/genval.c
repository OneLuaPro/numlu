/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** val-gen (PLAN.md, phase 0; design section 14, #79, #88): checks the
** kernels that the prototype of the kernel generator (gen_kernels.lua)
** wrote from kernels.lua into the build directory. A plain program on the
** backend layer like strides and iter; the generated core files are a
** static library on the core layer (no MKL in sight), the generated VML
** file one on the backend layer. Each kernel is checked against a
** reference written here by hand in another form:
**
**   conv   astype between all dtypes: every value of a list of edge
**          cases one at a time (result bits, or the index of the first
**          element out of range: NaN, Inf, beyond the target's range),
**          then all valid values in one call, contiguous and with
**          strides (negative ones included), and one invalid value
**          among valid ones; complex to real has no kernel
**   cmp    eq and lt on all pairs of edge values, also bool memory with
**          bytes other than 0 and 1; results only 0 or 1
**   arith  int64 (wrapping like Lua), float64 and complex128 basic
**          operations on all pairs of edge values, contiguous, strided
**          and in place (output = first input)
**   vml    each VML kernel: contiguous against one direct MKL call, and
**          strided through the buffer (more than one block) against the
**          contiguous call, bit for bit
**   info   MKL version and the number of kernels
**
** conv and arith end with a hash of their exact results (INFO), which
** must be the same on every compiler, processor and system (design
** section 16, first tier); val_gen.lua checks them.
**
** One line per check (OK/FAIL) or measurement (INFO), read by
** val_gen.lua.
**
** Usage: genval conv|cmp|arith|vml|info
*/

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mkl.h"

#include "gen_kernels.h"
#include "gen_vml.h"

static int failures = 0;

static void result(int ok, const char *what) {
  printf("%s %s\n", ok ? "OK" : "FAIL", what);
  if (!ok)
    failures++;
}

/* At most this many detail lines per group, so a broken kernel does not
   flood the output */
static int details = 0;

static void detail(const char *fmt, const char *a, const char *b,
                   int64_t k) {
  if (details++ < 20) {
    printf("  ");
    printf(fmt, a, b, (long long)k);
    printf("\n");
  }
}

/* ------------------------------------------------------------------ */
/* Edge values                                                         */
/* ------------------------------------------------------------------ */

static const int64_t INTS[] = {
  INT64_MIN, INT64_MIN + 1, -4294967297, -4294967296, -2147483649,
  -2147483647 - 1, -2147483647, -65537, -65536, -32769, -32768, -32767,
  -257, -256, -129, -128, -127, -2, -1, 0, 1, 2, 126, 127, 128, 254, 255,
  256, 32766, 32767, 32768, 65535, 65536, 2147483646, 2147483647,
  2147483648, 4294967295, 4294967296, 9007199254740993, INT64_MAX - 1,
  INT64_MAX
};
#define NINTS ((int)(sizeof INTS / sizeof INTS[0]))

/* finite doubles; NaN and the infinities are added at run time */
static const double FLOATS[] = {
  0.0, -0.0, 0.5, -0.5, 0.9999, -0.9999, 1.0, -1.0, 1.5, -1.5,
  -1.0000001, 127.9, 128.0, -128.9, -129.0, 255.5, 256.0, 32767.5,
  32768.0, -32768.9, -32769.0, 65535.9, 65536.0, 2147483647.5,
  2147483648.0, -2147483648.9, -2147483649.0, 4294967295.5, 4294967296.0,
  9007199254740992.0, 9223372036854774784.0, 9223372036854775808.0,
  -9223372036854775808.0, -9223372036854777856.0, 3.4028234663852886e38,
  3.5e38, 1e300, -1e300, 1e-310, 1.4e-45, 2.5, -2.5, 3.0, 0.1
};
#define NFLOATS ((int)(sizeof FLOATS / sizeof FLOATS[0]))

static const double PARTS_RE[] = {0.0, -0.0, 1.5, -2.5, 1e300, 3.5e38,
                                  0.1};
static const double PARTS_IM[] = {0.0, -0.0, 1.0, -1e-310, 2.5};
#define NRE ((int)(sizeof PARTS_RE / sizeof PARTS_RE[0]))
#define NIM ((int)(sizeof PARTS_IM / sizeof PARTS_IM[0]))

#define MAXVAL 256

static int kindOf(int d) {
  if (d == NL_BOOL)
    return 0;
  if (d <= NL_INT64)
    return 1;
  if (d <= NL_FLOAT64)
    return 2;
  return 3;
}

/* Range of an integer dtype */
static void intRange(int d, int64_t *lo, int64_t *hi) {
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

static void putInt(int d, char *p, int64_t v) {
  switch (d) {
  case NL_INT8: *(int8_t *)p = (int8_t)v; break;
  case NL_UINT8: *(uint8_t *)p = (uint8_t)v; break;
  case NL_INT16: *(int16_t *)p = (int16_t)v; break;
  case NL_UINT16: *(uint16_t *)p = (uint16_t)v; break;
  case NL_INT32: *(int32_t *)p = (int32_t)v; break;
  case NL_UINT32: *(uint32_t *)p = (uint32_t)v; break;
  default: *(int64_t *)p = v; break;
  }
}

static void putFloat(int d, char *p, double re, double im) {
  switch (d) {
  case NL_FLOAT32: *(float *)p = (float)re; break;
  case NL_FLOAT64: *(double *)p = re; break;
  case NL_COMPLEX64:
    ((nl_Complex64 *)p)->re = (float)re;
    ((nl_Complex64 *)p)->im = (float)im;
    break;
  default:
    ((nl_Complex128 *)p)->re = re;
    ((nl_Complex128 *)p)->im = im;
    break;
  }
}

/* The edge values of dtype d into buf; returns their number */
static int makeValues(int d, char *buf) {
  const int es = nl_dtypeSizes[d];
  int n = 0, k, j;
  if (d == NL_BOOL) {
    static const uint8_t bytes[] = {0, 1, 2, 255, 1, 0};
    for (k = 0; k < 6; k++)
      buf[n++] = (char)bytes[k];
  } else if (kindOf(d) == 1) {
    int64_t lo, hi;
    intRange(d, &lo, &hi);
    for (k = 0; k < NINTS; k++)
      if (INTS[k] >= lo && INTS[k] <= hi)
        putInt(d, buf + es * n++, INTS[k]);
  } else if (kindOf(d) == 2) {
    for (k = 0; k < NFLOATS; k++) {
      putFloat(d, buf + es * n++, FLOATS[k], 0.0);
      putFloat(d, buf + es * n++, -FLOATS[k], 0.0);
    }
    putFloat(d, buf + es * n++, (double)NAN, 0.0);
    putFloat(d, buf + es * n++, (double)INFINITY, 0.0);
    putFloat(d, buf + es * n++, -(double)INFINITY, 0.0);
  } else {
    for (k = 0; k < NRE; k++)
      for (j = 0; j < NIM; j++) {
        putFloat(d, buf + es * n++, PARTS_RE[k], PARTS_IM[j]);
        putFloat(d, buf + es * n++, -PARTS_IM[j], -PARTS_RE[k]);
      }
    putFloat(d, buf + es * n++, (double)NAN, 0.0);
    putFloat(d, buf + es * n++, 0.0, (double)NAN);
    putFloat(d, buf + es * n++, (double)INFINITY, 1.0);
    putFloat(d, buf + es * n++, 1.0, -(double)INFINITY);
  }
  return n;
}

/* One element read into a common form: integers (bool as 0 or 1) as
   int64, floating point as double parts (float32 exactly) */
typedef struct {
  int isInt;
  int64_t i;
  double re, im;
} Val;

static Val readVal(int d, const char *p) {
  Val v = {0, 0, 0.0, 0.0};
  switch (d) {
  case NL_BOOL: v.isInt = 1; v.i = *(const uint8_t *)p != 0; break;
  case NL_INT8: v.isInt = 1; v.i = *(const int8_t *)p; break;
  case NL_UINT8: v.isInt = 1; v.i = *(const uint8_t *)p; break;
  case NL_INT16: v.isInt = 1; v.i = *(const int16_t *)p; break;
  case NL_UINT16: v.isInt = 1; v.i = *(const uint16_t *)p; break;
  case NL_INT32: v.isInt = 1; v.i = *(const int32_t *)p; break;
  case NL_UINT32: v.isInt = 1; v.i = *(const uint32_t *)p; break;
  case NL_INT64: v.isInt = 1; v.i = *(const int64_t *)p; break;
  case NL_FLOAT32: v.re = *(const float *)p; break;
  case NL_FLOAT64: v.re = *(const double *)p; break;
  case NL_COMPLEX64:
    v.re = ((const nl_Complex64 *)p)->re;
    v.im = ((const nl_Complex64 *)p)->im;
    break;
  default:
    v.re = ((const nl_Complex128 *)p)->re;
    v.im = ((const nl_Complex128 *)p)->im;
    break;
  }
  return v;
}

/* Every NaN in one element of dtype d replaced by one fixed NaN. Which
   NaN an operation returns (sign, payload) when an operand is a NaN or
   the operation is invalid depends on the operand order the compiler
   chose (x86 returns the first operand's NaN): a + b and b + a may
   differ there. Results are compared and hashed with NaNs made equal. */
static void canonical(int d, char *p) {
  static const uint64_t qnan = 0x7ff8000000000000u;
  static const uint32_t qnanf = 0x7fc00000u;
  const int k = kindOf(d);
  int j;
  if (k < 2)
    return;
  if (d == NL_FLOAT32 || d == NL_COMPLEX64) {
    for (j = 0; j < (d == NL_FLOAT32 ? 1 : 2); j++) {
      float f;
      memcpy(&f, p + 4 * j, 4);
      if (isnan(f))
        memcpy(p + 4 * j, &qnanf, 4);
    }
  } else {
    for (j = 0; j < (d == NL_FLOAT64 ? 1 : 2); j++) {
      double x;
      memcpy(&x, p + 8 * j, 8);
      if (isnan(x))
        memcpy(p + 8 * j, &qnan, 8);
    }
  }
}

/* Equal elements of dtype d, every NaN equal to every NaN */
static int same(int d, const char *a, const char *b) {
  char x[16], y[16];
  const int es = nl_dtypeSizes[d];
  memcpy(x, a, (size_t)es);
  memcpy(y, b, (size_t)es);
  canonical(d, x);
  canonical(d, y);
  return memcmp(x, y, (size_t)es) == 0;
}

/* ------------------------------------------------------------------ */
/* conv                                                                */
/* ------------------------------------------------------------------ */

/* The reference of astype (design section 7), written another way than
   the generator does: floating point to integer through trunc() and
   bounds from ldexp(). Writes the target element and returns 1, or
   returns 0 where astype raises an error. */
static int refConvert(int from, int to, const char *src, char *dst) {
  const Val v = readVal(from, src);
  const int k = kindOf(to);
  if (k == 0) {
    *(uint8_t *)dst = v.isInt ? v.i != 0 : (v.re != 0 || v.im != 0);
    return 1;
  }
  if (k == 1) {
    int64_t lo, hi;
    intRange(to, &lo, &hi);
    if (v.isInt) {
      if (v.i < lo || v.i > hi)
        return 0;
      putInt(to, dst, v.i);
    } else {
      const int bits = 8 * nl_dtypeSizes[to];
      const int sgn = to == NL_INT8 || to == NL_INT16 || to == NL_INT32
        || to == NL_INT64;
      const double t = trunc(v.re);
      const double low = sgn ? -ldexp(1.0, bits - 1) : 0.0;
      const double high = sgn ? ldexp(1.0, bits - 1) : ldexp(1.0, bits);
      if (isnan(t) || isinf(t) || t < low || t >= high)
        return 0;
      putInt(to, dst, (int64_t)t);
    }
    return 1;
  }
  switch (to) {
  case NL_FLOAT32:
    *(float *)dst = v.isInt ? (float)v.i : (float)v.re;
    break;
  case NL_FLOAT64:
    *(double *)dst = v.isInt ? (double)v.i : v.re;
    break;
  case NL_COMPLEX64:
    ((nl_Complex64 *)dst)->re = v.isInt ? (float)v.i : (float)v.re;
    ((nl_Complex64 *)dst)->im = (float)v.im;
    break;
  default:
    ((nl_Complex128 *)dst)->re = v.isInt ? (double)v.i : v.re;
    ((nl_Complex128 *)dst)->im = v.im;
    break;
  }
  return 1;
}

/* FNV-1a over bytes, for the hashes of the exact results */
static uint64_t hashBytes(uint64_t h, const void *p, size_t n) {
  const unsigned char *c = (const unsigned char *)p;
  size_t k;
  for (k = 0; k < n; k++) {
    h ^= c[k];
    h *= 1099511628211u;
  }
  return h;
}

#define FNV0 14695981039346656037u

static char srcBuf[MAXVAL * 16], dstBuf[MAXVAL * 16], refBuf[MAXVAL * 16];
static char bigSrc[MAXVAL * 16 * 3], bigDst[MAXVAL * 16 * 3];

static uint64_t convHash = FNV0;

/* All valid values of one pair in one call, contiguous or with strides
   (source step ss, target step sd, in elements; negative steps start at
   the last element); returns the number of mismatches */
static int convArray(nl_ConvKernel f, int from, int to, const char *vals,
                     const char *ref, int n, int ss, int sd, int bad) {
  const int es = nl_dtypeSizes[from], ed = nl_dtypeSizes[to];
  char *p[2];
  int64_t s[2], ret;
  int k, wrong = 0;
  memset(bigSrc, 0x5a, sizeof bigSrc);
  memset(bigDst, 0x5a, sizeof bigDst);
  p[1] = bigSrc + (ss < 0 ? (int64_t)(n - 1) * -ss * es : 0);
  p[0] = bigDst + (sd < 0 ? (int64_t)(n - 1) * -sd * ed : 0);
  s[1] = (int64_t)ss * es;
  s[0] = (int64_t)sd * ed;
  for (k = 0; k < n; k++)
    memcpy(p[1] + k * s[1], vals + k * es, (size_t)es);
  ret = f(n, p, s);
  if (bad >= 0) /* an invalid value at index bad: its index comes back */
    return ret != bad;
  if (ret != -1)
    return 1;
  for (k = 0; k < n; k++)
    if (!same(to, p[0] + k * s[0], ref + k * ed))
      wrong++;
  return wrong;
}

static void groupConv(void) {
  int from, to;
  char what[200];
  for (from = 0; from < NL_NDTYPES; from++) {
    int pairs = 0, values = 0, wrong = 0;
    const int n = makeValues(from, srcBuf);
    const int es = nl_dtypeSizes[from];
    for (to = 0; to < NL_NDTYPES; to++) {
      const nl_ConvKernel f = nl_convTable[from][to];
      const int ed = nl_dtypeSizes[to];
      const int none = kindOf(from) == 3 && kindOf(to) != 3;
      char valid[MAXVAL * 16], vref[MAXVAL * 16], invalid[16];
      int nv = 0, ni = 0, k;
      if (none || f == NULL) {
        if (none != (f == NULL)) {
          wrong++;
          detail("%s to %s: kernel%s", nl_dtypeNames[from],
                 none ? " present" : " missing", 0);
        }
        continue;
      }
      pairs++;
      /* one value at a time */
      for (k = 0; k < n; k++) {
        char *p[2];
        int64_t s[2], ret;
        const int ok = refConvert(from, to, srcBuf + k * es,
                                  refBuf + k * ed);
        memset(dstBuf, 0x5a, (size_t)ed);
        p[0] = dstBuf;
        p[1] = srcBuf + k * es;
        s[0] = ed;
        s[1] = es;
        ret = f(1, p, s);
        values++;
        if (ok) {
          if (ret != -1 || !same(to, dstBuf, refBuf + k * ed)) {
            wrong++;
            detail("%s to %s: value %lld differs", nl_dtypeNames[from],
                   nl_dtypeNames[to], k);
          }
          memcpy(valid + nv * es, srcBuf + k * es, (size_t)es);
          memcpy(vref + nv * ed, refBuf + k * ed, (size_t)ed);
          nv++;
          canonical(to, refBuf + k * ed);
          convHash = hashBytes(convHash, refBuf + k * ed, (size_t)ed);
        } else {
          if (ret != 0) {
            wrong++;
            detail("%s to %s: value %lld not refused", nl_dtypeNames[from],
                   nl_dtypeNames[to], k);
          }
          if (ni == 0)
            memcpy(invalid, srcBuf + k * es, (size_t)es);
          ni++;
          convHash = hashBytes(convHash, "E", 1);
        }
      }
      /* all valid values in one call: contiguous, strided, reversed */
      {
        static const int steps[][2] = {{1, 1}, {2, 3}, {-1, 1}, {3, -2}};
        int t;
        for (t = 0; t < 4; t++)
          if (convArray(f, from, to, valid, vref, nv, steps[t][0],
                        steps[t][1], -1)) {
            wrong++;
            detail("%s to %s: array with steps %lld differs",
                   nl_dtypeNames[from], nl_dtypeNames[to], t);
          }
      }
      /* one invalid value at index 5 among valid ones */
      if (ni > 0 && nv > 5) {
        int t;
        memcpy(valid + 5 * es, invalid, (size_t)es);
        for (t = 0; t < 2; t++)
          if (convArray(f, from, to, valid, vref, nv, t ? -2 : 1, 1, 5)) {
            wrong++;
            detail("%s to %s: index of the invalid value (%lld)",
                   nl_dtypeNames[from], nl_dtypeNames[to], t);
          }
      }
    }
    snprintf(what, sizeof what, "conv from %s to every dtype as the "
             "reference: %d kernels, %d values, contiguous and strided",
             nl_dtypeNames[from], pairs, values);
    result(wrong == 0, what);
  }
  printf("INFO hash conv %016llx (results and refusals of all edge "
         "values)\n", (unsigned long long)convHash);
}

/* ------------------------------------------------------------------ */
/* cmp                                                                 */
/* ------------------------------------------------------------------ */

static int refCompare(const char *name, int d, const char *a,
                      const char *b) {
  const Val x = readVal(d, a), y = readVal(d, b);
  if (strcmp(name, "eq") == 0)
    return x.isInt ? x.i == y.i : (x.re == y.re && x.im == y.im);
  if (strcmp(name, "lt") == 0)
    return x.isInt ? x.i < y.i : x.re < y.re;
  return -1;
}

/* All pairs of n values of dtype d into A (first) and B (second) */
static int makePairs(int d, char *A, char *B, const char *vals, int n) {
  const int es = nl_dtypeSizes[d];
  int i, j, m = 0;
  for (i = 0; i < n; i++)
    for (j = 0; j < n; j++, m++) {
      memcpy(A + (size_t)m * es, vals + i * es, (size_t)es);
      memcpy(B + (size_t)m * es, vals + j * es, (size_t)es);
    }
  return m;
}

static void groupCmp(void) {
  const nl_KernelEntry *e;
  char what[200];
  char *A = malloc((size_t)MAXVAL * MAXVAL * 16 * 2);
  char *B = malloc((size_t)MAXVAL * MAXVAL * 16 * 2);
  char *R = malloc((size_t)MAXVAL * MAXVAL * 2);
  if (!A || !B || !R) {
    result(0, "cmp: out of memory");
    return;
  }
  for (e = nl_compareKernels; e->name; e++) {
    const int d = e->dtype, es = nl_dtypeSizes[d];
    const int n = makeValues(d, srcBuf);
    const int m = makePairs(d, A, B, srcBuf, n);
    int wrong = 0, t, k;
    for (t = 0; t < 2; t++) {
      /* t = 1: every operand with a step of 2 elements, the result
         reversed */
      char *p[3];
      int64_t s[3];
      const int st = t ? 2 : 1;
      char *A2 = A + (size_t)m * es, *B2 = B + (size_t)m * es;
      if (t) {
        for (k = m - 1; k >= 0; k--) {
          memmove(A2 + (size_t)k * 2 * es, A + (size_t)k * es, (size_t)es);
          memmove(B2 + (size_t)k * 2 * es, B + (size_t)k * es, (size_t)es);
        }
      }
      memset(R, 0x5a, (size_t)m * 2);
      p[0] = t ? R + (m - 1) : R;
      p[1] = t ? A2 : A;
      p[2] = t ? B2 : B;
      s[0] = t ? -1 : 1;
      s[1] = s[2] = (int64_t)st * es;
      e->fn(m, p, s);
      for (k = 0; k < m; k++) {
        const uint8_t got = *(uint8_t *)(p[0] + k * s[0]);
        const int want = refCompare(e->name, d, A + (size_t)k * es,
                                    B + (size_t)k * es);
        if (got != want) {
          wrong++;
          detail("%s %s: pair %lld", e->name, nl_dtypeNames[d], k);
        }
      }
    }
    snprintf(what, sizeof what, "cmp %s %s as the reference on all %d "
             "pairs of edge values (results 0 or 1), contiguous and "
             "strided", e->name, nl_dtypeNames[d], m);
    result(wrong == 0, what);
  }
  free(A);
  free(B);
  free(R);
}

/* ------------------------------------------------------------------ */
/* arith                                                               */
/* ------------------------------------------------------------------ */

static int64_t fromBits(uint64_t u) {
  int64_t v;
  memcpy(&v, &u, sizeof v);
  return v;
}

static uint64_t toBits(int64_t v) {
  uint64_t u;
  memcpy(&u, &v, sizeof u);
  return u;
}

/* int64 modulo 2^64 with 32-bit pieces, another way than the generated
   uint64_t expressions */
static int64_t refInt(const char *name, int64_t a, int64_t b) {
  const uint64_t ua = toBits(a), ub = toBits(b);
  if (strcmp(name, "add") == 0) {
    const uint64_t lo = (ua & 0xffffffffu) + (ub & 0xffffffffu);
    const uint64_t hi = (ua >> 32) + (ub >> 32) + (lo >> 32);
    return fromBits((hi << 32) | (lo & 0xffffffffu));
  }
  if (strcmp(name, "sub") == 0)
    return refInt("add", a, fromBits(~ub + 1));
  {
    const uint64_t al = ua & 0xffffffffu, ah = ua >> 32;
    const uint64_t bl = ub & 0xffffffffu, bh = ub >> 32;
    return fromBits(al * bl + ((al * bh + ah * bl) << 32));
  }
}

static void refBinary(const char *name, int d, const char *a,
                      const char *b, char *r) {
  if (d == NL_INT64) {
    *(int64_t *)r = refInt(name, *(const int64_t *)a, *(const int64_t *)b);
  } else if (d == NL_FLOAT64) {
    const double x = *(const double *)a, y = *(const double *)b;
    *(double *)r = name[0] == 'a' ? x + y : name[0] == 's' ? x - y
      : name[0] == 'm' ? x * y : x / y;
  } else {
    const nl_Complex128 x = *(const nl_Complex128 *)a;
    const nl_Complex128 y = *(const nl_Complex128 *)b;
    nl_Complex128 z;
    if (name[0] == 'a') {
      z.re = x.re + y.re;
      z.im = x.im + y.im;
    } else if (name[0] == 's') {
      z.re = x.re - y.re;
      z.im = x.im - y.im;
    } else {
      const double p1 = x.re * y.re, p2 = x.im * y.im;
      const double p3 = x.re * y.im, p4 = x.im * y.re;
      z.re = p1 - p2;
      z.im = p3 + p4;
    }
    *(nl_Complex128 *)r = z;
  }
}

static uint64_t arithHash = FNV0;

static void groupArith(void) {
  const nl_KernelEntry *e;
  char what[200];
  char *A = malloc((size_t)MAXVAL * MAXVAL * 16 * 2);
  char *B = malloc((size_t)MAXVAL * MAXVAL * 16);
  char *R = malloc((size_t)MAXVAL * MAXVAL * 16 * 2);
  char *W = malloc((size_t)MAXVAL * MAXVAL * 16);
  if (!A || !B || !R || !W) {
    result(0, "arith: out of memory");
    return;
  }
  /* fixed results of int64 wrapping, as Lua computes them */
  {
    static const struct {
      const char *name;
      int64_t a, b, r;
    } fixed[] = {
      {"add", INT64_MAX, 1, INT64_MIN},
      {"sub", INT64_MIN, 1, INT64_MAX},
      {"mul", INT64_MIN, -1, INT64_MIN},
      {"mul", 4294967296, 4294967296, 0},
      {"mul", 3037000500, 3037000500, -9223372036709301616},
      {"add", -1, -1, -2},
    };
    int k, wrong = 0;
    for (k = 0; k < 6; k++) {
      for (e = nl_binaryKernels; e->name; e++)
        if (e->dtype == NL_INT64 && strcmp(e->name, fixed[k].name) == 0)
          break;
      if (e->name) {
        int64_t r;
        char *p[3];
        const int64_t s[3] = {8, 8, 8};
        p[0] = (char *)&r;
        p[1] = (char *)&fixed[k].a;
        p[2] = (char *)&fixed[k].b;
        e->fn(1, p, s);
        wrong += r != fixed[k].r;
      } else {
        wrong++;
      }
    }
    result(wrong == 0, "arith int64 wraps around like Lua's integers "
           "(6 fixed results)");
  }
  for (e = nl_binaryKernels; e->name; e++) {
    const int d = e->dtype, es = nl_dtypeSizes[d];
    const int n = makeValues(d, srcBuf);
    const int m = makePairs(d, A, B, srcBuf, n);
    int wrong = 0, t, k;
    char *p[3];
    int64_t s[3];
    for (k = 0; k < m; k++)
      refBinary(e->name, d, A + (size_t)k * es, B + (size_t)k * es,
                W + (size_t)k * es);
    /* t 0: contiguous, 1: result reversed with step -2, 2: in place */
    for (t = 0; t < 3; t++) {
      char *A2 = A + (size_t)m * es;
      memset(R, 0x5a, (size_t)m * es * 2);
      memcpy(A2, A, (size_t)m * es);
      p[1] = A2;
      p[2] = B;
      s[1] = s[2] = es;
      if (t == 1) {
        p[0] = R + (size_t)(m - 1) * 2 * es;
        s[0] = -2 * (int64_t)es;
      } else {
        p[0] = t == 2 ? A2 : R;
        s[0] = es;
      }
      e->fn(m, p, s);
      for (k = 0; k < m; k++)
        if (!same(d, p[0] + k * s[0], W + (size_t)k * es)) {
          wrong++;
          detail("%s %s: pair %lld", e->name, nl_dtypeNames[d], k);
        }
    }
    for (k = 0; k < m; k++)
      canonical(d, W + (size_t)k * es);
    arithHash = hashBytes(arithHash, W, (size_t)m * es);
    snprintf(what, sizeof what, "arith %s %s as the reference on all %d "
             "pairs of edge values, contiguous, strided and in place",
             e->name, nl_dtypeNames[d], m);
    result(wrong == 0, what);
  }
  printf("INFO hash arith %016llx (results of all pairs of edge "
         "values)\n", (unsigned long long)arithHash);
  free(A);
  free(B);
  free(R);
  free(W);
}

/* ------------------------------------------------------------------ */
/* vml                                                                 */
/* ------------------------------------------------------------------ */

static uint64_t rngState = 88172645463325252u;

static double uniform(double lo, double hi) {
  rngState ^= rngState << 13;
  rngState ^= rngState >> 7;
  rngState ^= rngState << 17;
  return lo + (hi - lo) * (double)(rngState >> 11) * 0x1p-53;
}

#define NVML 2500 /* more than two blocks of the buffer */

static void groupVml(void) {
  const nl_KernelEntry *e;
  char what[200];
  static double a[2 * NVML * 3], r1[2 * NVML], r2[2 * NVML],
    r3[2 * NVML * 2];
  for (e = be_vmlKernels; e->name; e++) {
    const int cplx = e->dtype == NL_COMPLEX128;
    const int w = cplx ? 2 : 1; /* doubles per element */
    const int64_t es = 8 * w;
    char *p[2];
    int64_t s[2];
    int k, ok;
    for (k = 0; k < 2 * NVML * 3; k++)
      a[k] = uniform(-3.0, 3.0);
    if (strcmp(e->name, "ln") == 0)
      for (k = 0; k < 2 * NVML * 3; k++)
        a[k] = fabs(a[k]) + 1e-3;
    /* the direct MKL call */
    if (cplx && strcmp(e->name, "exp") == 0)
      vmzExp(NVML, (const MKL_Complex16 *)a, (MKL_Complex16 *)r1,
             VML_HA | VML_ERRMODE_IGNORE);
    else if (strcmp(e->name, "exp") == 0)
      vmdExp(NVML, a, r1, VML_HA | VML_ERRMODE_IGNORE);
    else if (strcmp(e->name, "ln") == 0)
      vmdLn(NVML, a, r1, VML_HA | VML_ERRMODE_IGNORE);
    else if (strcmp(e->name, "sin") == 0)
      vmdSin(NVML, a, r1, VML_HA | VML_ERRMODE_IGNORE);
    else {
      snprintf(what, sizeof what, "vml %s %s: no reference in genval.c",
               e->name, nl_dtypeNames[e->dtype]);
      result(0, what);
      continue;
    }
    /* the kernel, contiguous */
    p[0] = (char *)r2;
    p[1] = (char *)a;
    s[0] = s[1] = es;
    e->fn(NVML, p, s);
    ok = memcmp(r1, r2, (size_t)(NVML * es)) == 0;
    /* strided: the same values with a step of 3 in, -2 out */
    for (k = NVML - 1; k >= 0; k--)
      memmove((char *)a + k * 3 * es, (char *)a + k * es, (size_t)es);
    memset(r3, 0, sizeof r3);
    p[0] = (char *)r3 + (NVML - 1) * 2 * es;
    p[1] = (char *)a;
    s[0] = -2 * es;
    s[1] = 3 * es;
    e->fn(NVML, p, s);
    for (k = 0; k < NVML; k++)
      if (memcmp(p[0] + k * s[0], (char *)r1 + k * es, (size_t)es))
        ok = 0;
    snprintf(what, sizeof what, "vml %s %s: contiguous bit-identical "
             "with one direct MKL call, strided (step 3 in, -2 out, "
             "%d elements) with the contiguous call", e->name,
             nl_dtypeNames[e->dtype], NVML);
    result(ok, what);
  }
}

/* ------------------------------------------------------------------ */
/* info                                                                */
/* ------------------------------------------------------------------ */

static void groupInfo(void) {
  char buf[256];
  int n = 0, k;
  const nl_KernelEntry *e;
  mkl_get_version_string(buf, (int)sizeof buf);
  printf("INFO MKL %s\n", buf);
  for (k = 0; k < NL_NDTYPES * NL_NDTYPES; k++)
    n += nl_convTable[k / NL_NDTYPES][k % NL_NDTYPES] != NULL;
  printf("INFO kernels: %d conversions", n);
  for (n = 0, e = nl_compareKernels; e->name; e++)
    n++;
  printf(", %d comparisons", n);
  for (n = 0, e = nl_binaryKernels; e->name; e++)
    n++;
  printf(", %d basic operations", n);
  for (n = 0, e = be_vmlKernels; e->name; e++)
    n++;
  printf(", %d VML\n", n);
}

int main(int argc, char **argv) {
  const char *g = argc > 1 ? argv[1] : "";
  if (strcmp(g, "conv") == 0)
    groupConv();
  else if (strcmp(g, "cmp") == 0)
    groupCmp();
  else if (strcmp(g, "arith") == 0)
    groupArith();
  else if (strcmp(g, "vml") == 0)
    groupVml();
  else if (strcmp(g, "info") == 0)
    groupInfo();
  else {
    fprintf(stderr, "usage: genval conv|cmp|arith|vml|info\n");
    return 2;
  }
  return failures ? 1 : 0;
}
