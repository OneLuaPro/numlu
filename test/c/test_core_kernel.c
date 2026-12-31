/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_core_kernel.c - the kernels of the generator and their tables
** (gen-base; design sections 7, 9, 14 and 16, #229, #241, #242)
**
** The tables are checked against nldtype.h: which pairs have a kernel
** (complex to real none, the masked conversions exactly same_kind, the
** comparisons exactly the pairs nl_dtypePromote takes). Every kernel is
** then checked against a reference written here another way (the
** conversions through trunc() and bounds from ldexp(), the comparisons
** in the promoted dtype as nl_dtypePromote names it), on edge values of
** every dtype (bool bytes other than 0 and 1, the integers next to every
** range, NaN of both signs, the infinities, -0, subnormal numbers,
** values beyond float32), one at a time and in one call, contiguous and
** with gaps and reversed strides; a refused conversion stops at the
** right element and writes nothing after it; masks write exactly the
** chosen elements; conj copies the real part and turns one sign bit; fill
** writes every element. isclose is also checked
** against fixed results from NumPy 2.5. A few walks through the iterator
** (transposed views, stretched inputs, NL_ITER_NOWRITE) show that the
** kernels fit nl_iterRuns.
**
** The results of the single-element calls go into one hash each for
** conversions and comparisons (NaN counted as one value, design section
** 16, first tier), which must be the same with every compiler, processor
** and system: the expected values below were measured on Linux with gcc
** and checked with clang and icx.
*/

#include "nlport.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "nlcomplex.h"
#include "nlkernel.h"
#include "nltest.h"

/* The hashes of the exact results (see above) */
#define HASH_CONVERT UINT64_C(0x25c85d107610a909)
#define HASH_COMPARE UINT64_C(0x42aedb88d978b77d)

/* ---- Helpers ------------------------------------------------------------ */

typedef struct Counts {
  int64_t bytes, blocks;
} Counts;

static Counts counts(void) {
  nl_MemStats m;
  Counts c;
  nl_memStats(&m);
  c.bytes = m.liveBytes;
  c.blocks = m.liveBuffers;
  return c;
}

static int64_t esOf(int d) {
  return (int64_t)nl_dtype(d)->size;
}

static int kindOf(int d) {
  return nl_dtype(d)->kind;
}

/* FNV-1a over bytes */
static void hashBytes(uint64_t *h, const void *p, size_t n) {
  const unsigned char *b = (const unsigned char *)p;
  size_t i;
  for (i = 0; i < n; i++) {
    *h ^= b[i];
    *h *= UINT64_C(0x100000001b3);
  }
}

static double bitsDouble(uint64_t u) {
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
static Value readValue(int d, const char *p) {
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
static double realOf(int d, Value v) {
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

/* Writes the integer v (in range) as an element of integer dtype d */
static void putInt(int d, char *p, int64_t v) {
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
static int fitsFloat(double x) {
  return isnan(x) || isinf(x) || fabs(x) <= FLT_MAX;
}

static void putFloat(char *p, double x) {
  float f = (float)x;
  memcpy(p, &f, 4);
}

static void putComplex(int d, char *p, double re, double im) {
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
static int values(int d, char *buf) {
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
static int sameElement(int d, const char *x, const char *y) {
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
static void hashElement(uint64_t *h, int d, const char *p) {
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
static void call(nl_IterRunFn f, void *ctx, int64_t n, char *p0,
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

/* ---- Tables ------------------------------------------------------------- */

static void testTables(void) {
  int a, b, n = 0, nm = 0, nj = 0, ne = 0, nc = 0;
  for (a = 0; a < NL_NDTYPES; a++) {
    NL_CHECK(nl_kernFill[a] != NULL);
    NL_CHECK(nl_kernFillMask[a] != NULL);
    NL_CHECK((nl_kernConj[a] != NULL) == (kindOf(a) == NL_KIND_COMPLEX));
    nj += nl_kernConj[a] != NULL;
    for (b = 0; b < NL_NDTYPES; b++) {
      int conv = !(kindOf(a) == NL_KIND_COMPLEX
                   && kindOf(b) != NL_KIND_COMPLEX);
      int cmp = a == b || nl_dtypePromote(a, b) != NL_NOTYPE;
      NL_CHECK_MSG((nl_kernConvert[a][b] != NULL) == conv, "convert %s %s",
                   nl_dtype(a)->name, nl_dtype(b)->name);
      NL_CHECK_MSG((nl_kernConvertMask[a][b] != NULL)
                   == nl_dtypeSameKind(a, b), "convert mask %s %s",
                   nl_dtype(a)->name, nl_dtype(b)->name);
      NL_CHECK_MSG((nl_kernEqual[a][b] != NULL) == cmp, "equal %s %s",
                   nl_dtype(a)->name, nl_dtype(b)->name);
      NL_CHECK_MSG((nl_kernIsclose[a][b] != NULL) == cmp, "isclose %s %s",
                   nl_dtype(a)->name, nl_dtype(b)->name);
      n += conv;
      nm += nl_dtypeSameKind(a, b);
      ne += cmp;
      nc += cmp;
    }
  }
  NL_CHECK_I64(n, ==, 124);
  NL_CHECK_I64(nm, ==, 18);
  NL_CHECK_I64(nj, ==, 2);
  NL_CHECK_I64(ne, ==, 24);
  NL_CHECK_I64(nl_kernCount, ==, n + nm + nj + 2 * NL_NDTYPES + ne
               + nc);
}

/* ---- Conversions -------------------------------------------------------- */

/* The reference: element x of from as to into out; 0 if refused */
static int refConvert(int from, const char *x, int to, char *out) {
  Value v = readValue(from, x);
  int kf = kindOf(from), kt = kindOf(to);
  if (kt == NL_KIND_BOOL) {
    uint8_t r;
    if (kf <= NL_KIND_INT)
      r = v.iv != 0;
    else
      r = v.re != 0 || v.im != 0 || isnan(v.re) || isnan(v.im);
    memcpy(out, &r, 1);
    return 1;
  }
  if (kt == NL_KIND_INT) {
    int64_t lo, hi, t;
    intRange(to, &lo, &hi);
    if (kf <= NL_KIND_INT) {
      if (v.iv < lo || v.iv > hi)
        return 0;
      t = v.iv;
    } else {
      double tr;
      if (isnan(v.re) || isinf(v.re))
        return 0;
      tr = trunc(v.re);
      if (to == NL_INT64) {
        if (tr < -ldexp(1.0, 63) || tr >= ldexp(1.0, 63))
          return 0;
      } else if (tr < (double)lo || tr > (double)hi)
        return 0;
      t = (int64_t)tr;
    }
    putInt(to, out, t);
    return 1;
  }
  if (kt == NL_KIND_FLOAT) {
    if (to == NL_FLOAT64) {
      double r = kf <= NL_KIND_INT ? (double)v.iv : v.re;
      memcpy(out, &r, 8);
    } else {
      /* one rounding from the integer itself, as the C conversion */
      float r = kf <= NL_KIND_INT ? (float)v.iv : (float)v.re;
      memcpy(out, &r, 4);
    }
    return 1;
  }
  if (kf <= NL_KIND_INT) {
    if (to == NL_COMPLEX64) {
      nl_Complex64 z;
      z.re = (float)v.iv;
      z.im = 0.0f;
      memcpy(out, &z, 8);
    } else
      putComplex(to, out, (double)v.iv, 0.0);
  } else
    putComplex(to, out, v.re, kf == NL_KIND_COMPLEX ? v.im : 0.0);
  return 1;
}

/* Fills n elements of es bytes at p with the sentinel byte 0xa5 */
static void sentinel(char *p, int64_t bytes) {
  memset(p, 0xa5, (size_t)bytes);
}

static int isSentinel(const char *p, int64_t bytes) {
  int64_t i;
  for (i = 0; i < bytes; i++)
    if ((unsigned char)p[i] != 0xa5)
      return 0;
  return 1;
}

/* The largest element is 16 bytes; strided layouts need three times the
   room */
#define ROOM (3 * 16 * MAXVAL)

static void testConvert(void) {
  static char src[ROOM], dst[ROOM], ref[ROOM], good[ROOM], gap[ROOM];
  uint64_t h = UINT64_C(0xcbf29ce484222325);
  int from, to, refused = 0, cases = 0;
  for (from = 0; from < NL_NDTYPES; from++)
    for (to = 0; to < NL_NDTYPES; to++) {
      nl_IterRunFn f = nl_kernConvert[from][to];
      int64_t ef = esOf(from), et = esOf(to), k, ngood = 0, bad = -1;
      int m, wrong = 0;
      if (f == NULL)
        continue;
      m = values(from, src);
      /* one at a time */
      for (k = 0; k < m; k++) {
        nl_ConvCtx c = {NULL};
        int ok = refConvert(from, src + k * ef, to, ref + k * et);
        unsigned char mark = 0xee;
        sentinel(dst, et);
        call(f, &c, 1, dst, et, src + k * ef, ef, NULL, 0);
        if (ok) {
          if (c.bad != NULL || !sameElement(to, dst, ref + k * et))
            wrong++;
          hashElement(&h, to, dst);
          memcpy(good + ngood * ef, src + k * ef, (size_t)ef);
          memmove(ref + ngood * et, ref + k * et, (size_t)et);
          ngood++;
        } else {
          if (c.bad != src + k * ef || !isSentinel(dst, et))
            wrong++;
          hashBytes(&h, &mark, 1);
          if (bad < 0)
            bad = k;
          refused++;
        }
        cases++;
      }
      NL_CHECK_MSG(wrong == 0, "%s to %s: %d of %d values wrong",
                   nl_dtype(from)->name, nl_dtype(to)->name, wrong, m);
      /* the accepted values in one call: contiguous, then the target
         with gaps of two elements and the source reversed */
      {
        nl_ConvCtx c = {NULL};
        call(f, &c, ngood, dst, et, good, ef, NULL, 0);
        for (k = 0; k < ngood; k++)
          if (!sameElement(to, dst + k * et, ref + k * et))
            wrong++;
        NL_CHECK(c.bad == NULL);
        memcpy(gap, good, (size_t)(ngood * ef));
        for (k = 0; k < ngood; k++)
          memcpy(src + (ngood - 1 - k) * ef, gap + k * ef, (size_t)ef);
        sentinel(dst, 3 * ngood * et);
        call(f, &c, ngood, dst, 3 * et, src + (ngood - 1) * ef, -ef, NULL,
             0);
        for (k = 0; k < ngood; k++)
          if (!sameElement(to, dst + 3 * k * et, ref + k * et)
              || !isSentinel(dst + 3 * k * et + et, 2 * et))
            wrong++;
        NL_CHECK(c.bad == NULL);
        NL_CHECK_MSG(wrong == 0, "%s to %s: one call wrong",
                     nl_dtype(from)->name, nl_dtype(to)->name);
      }
      /* a refused value in the middle: the elements before written,
         nothing after; later calls with the context write nothing */
      if (bad >= 0 && ngood >= 4) {
        nl_ConvCtx c = {NULL};
        int64_t j = ngood / 2, len = ngood + 1;
        m = values(from, src);
        memcpy(gap, good, (size_t)(j * ef));
        memcpy(gap + j * ef, src + bad * ef, (size_t)ef);
        memcpy(gap + (j + 1) * ef, good + j * ef, (size_t)((ngood - j) * ef));
        sentinel(dst, len * et);
        call(f, &c, len, dst, et, gap, ef, NULL, 0);
        NL_CHECK(c.bad == gap + j * ef);
        for (k = 0; k < j; k++)
          if (!sameElement(to, dst + k * et, ref + k * et))
            wrong++;
        NL_CHECK(isSentinel(dst + j * et, (len - j) * et));
        call(f, &c, len, NULL, et, NULL, ef, NULL, 0);
        NL_CHECK(c.bad == gap + j * ef);
        NL_CHECK_MSG(wrong == 0, "%s to %s: refusal in a run",
                     nl_dtype(from)->name, nl_dtype(to)->name);
      }
    }
  NL_CHECK(cases > 3000);
  NL_CHECK(refused > 500);
  printf("convert: %d single values, %d refused, hash %016llx\n", cases,
         refused, (unsigned long long)h);
  NL_CHECK_U64(h, ==, HASH_CONVERT);
}

/* The masks of the masked kernels: true where the byte is not 0 */
static const unsigned char MASKBYTES[] = {1, 0, 2, 0, 0, 0x80, 0xff, 0};
#define NMASK ((int64_t)sizeof MASKBYTES)

static void testConvertMask(void) {
  static char src[ROOM], dst[ROOM], ref[ROOM];
  char mask[3 * MAXVAL];
  int from, to, pairs = 0;
  for (from = 0; from < NL_NDTYPES; from++)
    for (to = 0; to < NL_NDTYPES; to++) {
      nl_IterRunFn f = nl_kernConvertMask[from][to];
      int64_t ef = esOf(from), et = esOf(to), k;
      int m, wrong = 0, layout;
      if (f == NULL)
        continue;
      pairs++;
      m = values(from, src);
      for (k = 0; k < m; k++)
        NL_CHECK(refConvert(from, src + k * ef, to, ref + k * et));
      /* contiguous; then target and mask with gaps */
      for (layout = 0; layout < 2; layout++) {
        nl_ConvCtx c = {NULL};
        int64_t st = layout ? 2 * et : et, sm = layout ? 3 : 1;
        sentinel(dst, 2 * m * et);
        memset(mask, 0, sizeof mask);
        for (k = 0; k < m; k++)
          mask[k * sm] = (char)MASKBYTES[k % NMASK];
        call(f, &c, m, dst, st, src, ef, mask, sm);
        for (k = 0; k < m; k++) {
          const char *e = dst + k * st;
          if (MASKBYTES[k % NMASK] != 0 ? !sameElement(to, e, ref + k * et)
                                        : !isSentinel(e, et))
            wrong++;
        }
        NL_CHECK(c.bad == NULL);
      }
      NL_CHECK_MSG(wrong == 0, "mask %s to %s: %d wrong",
                   nl_dtype(from)->name, nl_dtype(to)->name, wrong);
    }
  NL_CHECK_I64(pairs, ==, 18);
}

/* ---- Conjugate ---------------------------------------------------------- */

/* The reference is the source with the sign bit of the imaginary part
   turned (little endian, as every system of numlu), NaN included */
static void testConj(void) {
  static char src[ROOM], dst[ROOM], ref[ROOM];
  static const int types[2] = {NL_COMPLEX64, NL_COMPLEX128};
  int t;
  for (t = 0; t < 2; t++) {
    int d = types[t], m = values(d, src), wrong = 0;
    int64_t es = esOf(d), k;
    nl_IterRunFn f = nl_kernConj[d];
    memcpy(ref, src, (size_t)(m * es));
    for (k = 0; k < m; k++)
      ref[k * es + es - 1] = (char)((unsigned char)ref[k * es + es - 1]
                                    ^ 0x80u);
    call(f, NULL, m, dst, es, src, es, NULL, 0);
    for (k = 0; k < m; k++)
      wrong += !sameElement(d, dst + k * es, ref + k * es);
    /* with gaps and reversed */
    sentinel(dst, 2 * m * es);
    call(f, NULL, m, dst + 2 * (m - 1) * es, -2 * es, src, es, NULL, 0);
    for (k = 0; k < m; k++)
      wrong += !sameElement(d, dst + 2 * (m - 1 - k) * es, ref + k * es)
        || !isSentinel(dst + (2 * (m - 1 - k) + 1) * es, es);
    /* in place */
    call(f, NULL, m, src, es, src, es, NULL, 0);
    for (k = 0; k < m; k++)
      wrong += !sameElement(d, src + k * es, ref + k * es);
    NL_CHECK(m > 10);
    NL_CHECK_MSG(wrong == 0, "conj %s: %d wrong", nl_dtype(d)->name, wrong);
  }
}

/* ---- Fill --------------------------------------------------------------- */

static void testFill(void) {
  static char vals[ROOM], dst[ROOM];
  char mask[MAXVAL];
  int d;
  for (d = 0; d < NL_NDTYPES; d++) {
    int64_t es = esOf(d), k, n = 37;
    int m = values(d, vals), v, wrong = 0;
    for (v = 0; v < m; v += 3) {
      const char *x = vals + v * es;
      char want[16];
      if (d == NL_BOOL)
        want[0] = x[0] != 0;
      else
        memcpy(want, x, (size_t)es);
      /* with gaps; the value's address is the context */
      sentinel(dst, 2 * n * es);
      call(nl_kernFill[d], (void *)x, n, dst, 2 * es, NULL, 0, NULL, 0);
      for (k = 0; k < n; k++)
        if (memcmp(dst + 2 * k * es, want, (size_t)es) != 0
            || !isSentinel(dst + 2 * k * es + es, es))
          wrong++;
      sentinel(dst, n * es);
      call(nl_kernFill[d], (void *)x, n, dst, es, NULL, 0, NULL, 0);
      for (k = 0; k < n; k++)
        if (memcmp(dst + k * es, want, (size_t)es) != 0)
          wrong++;
      /* masked: contiguous, and reversed */
      for (k = 0; k < n; k++)
        mask[k] = (char)MASKBYTES[k % NMASK];
      sentinel(dst, n * es);
      call(nl_kernFillMask[d], (void *)x, n, dst, es, mask, 1, NULL, 0);
      for (k = 0; k < n; k++)
        if (MASKBYTES[k % NMASK] != 0
              ? memcmp(dst + k * es, want, (size_t)es) != 0
              : !isSentinel(dst + k * es, es))
          wrong++;
      sentinel(dst, n * es);
      call(nl_kernFillMask[d], (void *)x, n, dst + (n - 1) * es, -es,
           mask + n - 1, -1, NULL, 0);
      for (k = 0; k < n; k++)
        if (MASKBYTES[k % NMASK] != 0
              ? memcmp(dst + k * es, want, (size_t)es) != 0
              : !isSentinel(dst + k * es, es))
          wrong++;
    }
    NL_CHECK_MSG(wrong == 0, "fill %s: %d wrong", nl_dtype(d)->name, wrong);
  }
}

/* ---- Comparisons -------------------------------------------------------- */

/* The dtype two dtypes are compared in */
static int compareDtype(int a, int b) {
  return a == b ? a : nl_dtypePromote(a, b);
}

static int isnanValue(int d, Value v) {
  return kindOf(d) >= NL_KIND_FLOAT && (isnan(v.re) || isnan(v.im));
}

/* The reference of equal: the values in the promoted dtype */
static int refEqual(int a, Value x, int b, Value y, int equalNan) {
  int p = compareDtype(a, b), kp = kindOf(p);
  if (kp <= NL_KIND_INT)
    return x.iv == y.iv;
  if (isnanValue(a, x) || isnanValue(b, y))
    return equalNan && isnanValue(a, x) && isnanValue(b, y);
  return realOf(a, x) == realOf(b, y)
         && (kindOf(a) == NL_KIND_COMPLEX ? x.im : 0.0)
              == (kindOf(b) == NL_KIND_COMPLEX ? y.im : 0.0);
}

/* The reference of isclose, NumPy's definition */
static int refClose(int a, Value x, int b, Value y,
                    const nl_CloseCtx *c) {
  double xr = realOf(a, x), yr = realOf(b, y);
  double xi = kindOf(a) == NL_KIND_COMPLEX ? x.im : 0.0;
  double yi = kindOf(b) == NL_KIND_COMPLEX ? y.im : 0.0;
  int complexValues = kindOf(a) == NL_KIND_COMPLEX
                      || kindOf(b) == NL_KIND_COMPLEX;
  int xnan = isnan(xr) || isnan(xi), ynan = isnan(yr) || isnan(yi);
  if (isfinite(xr) && isfinite(xi) && isfinite(yr) && isfinite(yi)) {
    double d = complexValues ? hypot(xr - yr, xi - yi) : fabs(xr - yr);
    double m = complexValues ? hypot(yr, yi) : fabs(yr);
    return d <= c->atol + c->rtol * m;
  }
  if (xnan || ynan)
    return c->equalNan && xnan && ynan;
  return xr == yr && xi == yi;
}

static void testCompare(void) {
  static char va[ROOM], vb[ROOM];
  uint64_t h = UINT64_C(0xcbf29ce484222325);
  int a, b, cases = 0, trues = 0;
  for (a = 0; a < NL_NDTYPES; a++)
    for (b = 0; b < NL_NDTYPES; b++) {
      nl_IterRunFn fe = nl_kernEqual[a][b], fc = nl_kernIsclose[a][b];
      int64_t ea = esOf(a), eb = esOf(b), i, j;
      int ma, mb, wrong = 0, en;
      if (fe == NULL)
        continue;
      ma = values(a, va);
      mb = values(b, vb);
      for (i = 0; i < ma; i++)
        for (j = 0; j < mb; j++) {
          Value x = readValue(a, va + i * ea), y = readValue(b, vb + j * eb);
          for (en = 0; en < 2; en++) {
            nl_EqualCtx e;
            nl_CloseCtx c;
            uint8_t r = 0x55, want;
            e.equalNan = en;
            e.differ = 0;
            call(fe, &e, 1, va + i * ea, ea, vb + j * eb, eb, NULL, 0);
            want = (uint8_t)!refEqual(a, x, b, y, en);
            if (e.differ != want)
              wrong++;
            hashBytes(&h, &want, 1);
            c.rtol = 1e-5;
            c.atol = 1e-8;
            c.equalNan = en;
            call(fc, &c, 1, (char *)&r, 1, va + i * ea, ea, vb + j * eb, eb);
            want = (uint8_t)refClose(a, x, b, y, &c);
            if (r != want)
              wrong++;
            hashBytes(&h, &r, 1);
            trues += r;
            cases++;
          }
        }
      NL_CHECK_MSG(wrong == 0, "compare %s %s: %d wrong",
                   nl_dtype(a)->name, nl_dtype(b)->name, wrong);
    }
  NL_CHECK(cases > 50000);
  printf("compare: %d pairs, %d close, hash %016llx\n", cases, trues,
         (unsigned long long)h);
  NL_CHECK_U64(h, ==, HASH_COMPARE);
}

/* equal over runs: all equal, one difference at either end, and a
   context that has seen a difference stops at once */
static void testEqualRuns(void) {
  static char va[ROOM], vb[ROOM];
  int a, b;
  for (a = 0; a < NL_NDTYPES; a++)
    for (b = 0; b < NL_NDTYPES; b++) {
      nl_IterRunFn f = nl_kernEqual[a][b];
      int64_t ea = esOf(a), eb = esOf(b), k, n = 50;
      int at;
      if (f == NULL)
        continue;
      /* 0 and 1 alternating, which every dtype holds */
      for (k = 0; k < n; k++) {
        int64_t v = k % 3 == 0;
        if (kindOf(a) <= NL_KIND_INT)
          putInt(a, va + k * ea, v);
        else if (kindOf(a) == NL_KIND_FLOAT) {
          if (a == NL_FLOAT64) {
            double x = (double)v;
            memcpy(va + k * ea, &x, 8);
          } else
            putFloat(va + k * ea, (double)v);
        } else
          putComplex(a, va + k * ea, (double)v, 0.0);
        if (kindOf(b) <= NL_KIND_INT)
          putInt(b, vb + (n - 1 - k) * eb, v);
        else if (kindOf(b) == NL_KIND_FLOAT) {
          if (b == NL_FLOAT64) {
            double x = (double)v;
            memcpy(vb + (n - 1 - k) * eb, &x, 8);
          } else
            putFloat(vb + (n - 1 - k) * eb, (double)v);
        } else
          putComplex(b, vb + (n - 1 - k) * eb, (double)v, 0.0);
      }
      {
        nl_EqualCtx e = {0, 0};
        call(f, &e, n, va, ea, vb + (n - 1) * eb, -eb, NULL, 0);
        NL_CHECK_MSG(e.differ == 0, "equal run %s %s", nl_dtype(a)->name,
                     nl_dtype(b)->name);
      }
      for (at = 0; at < 2; at++) {
        nl_EqualCtx e = {1, 0};
        int64_t k1 = at ? n - 1 : 0;   /* reversed: b's element n - 1 - k1 */
        char keep[16];
        char *pb = vb + (n - 1 - k1) * eb;
        memcpy(keep, pb, (size_t)eb);
        if (kindOf(b) <= NL_KIND_INT)
          putInt(b, pb, (k1 % 3 == 0) ? 0 : 1);
        else if (b == NL_FLOAT64) {
          double x = 2.0;
          memcpy(pb, &x, 8);
        } else if (b == NL_FLOAT32)
          putFloat(pb, 2.0);
        else
          putComplex(b, pb, (double)(k1 % 3 == 0), 1.0);
        call(f, &e, n, va, ea, vb + (n - 1) * eb, -eb, NULL, 0);
        NL_CHECK_MSG(e.differ == 1, "equal run %s %s at %d",
                     nl_dtype(a)->name, nl_dtype(b)->name, at);
        call(f, &e, n, NULL, ea, NULL, eb, NULL, 0);
        NL_CHECK(e.differ == 1);
        memcpy(pb, keep, (size_t)eb);
      }
    }
}

/* isclose against fixed results of NumPy 2.5 (numpy.isclose with the
   default rtol 1e-5 and atol 1e-8, unless named) */
typedef struct CloseCase {
  double a, ai, b, bi, rtol, atol;
  int equalNan, want;
} CloseCase;

static void testCloseNumPy(void) {
  const double inf = INFINITY;
  const double qnan = bitsDouble(UINT64_C(0x7ff8000000000000));
  const CloseCase real[] = {
    {1e10, 0, 1.00001e10, 0, 1e-5, 1e-8, 0, 1},
    {1e-7, 0, 1e-8, 0, 1e-5, 1e-8, 0, 0},
    {1e-8, 0, 1e-9, 0, 1e-5, 1e-8, 0, 1},
    {1e10, 0, 1.0001e10, 0, 1e-5, 1e-8, 0, 0},
    {1.0, 0, 1.0, 0, 1e-5, 1e-8, 0, 1},
    {qnan, 0, qnan, 0, 1e-5, 1e-8, 0, 0},
    {qnan, 0, qnan, 0, 1e-5, 1e-8, 1, 1},
    {1e-8, 0, 0.0, 0, 1e-5, 1e-8, 0, 1},
    {1e-7, 0, 0.0, 0, 1e-5, 1e-8, 0, 0},
    {1e-100, 0, 0.0, 0, 1e-5, 0.0, 0, 0},
    {1e-10, 0, 1e-20, 0, 1e-5, 1e-8, 0, 1},
    {1e-10, 0, 1e-20, 0, 1e-5, 0.0, 0, 0},
    {1e-10, 0, 0.999999e-10, 0, 1e-5, 0.0, 0, 1},
    {inf, 0, inf, 0, 1e-5, 1e-8, 0, 1},
    {-inf, 0, inf, 0, 1e-5, 1e-8, 0, 0},
    {1e308, 0, inf, 0, 1e-5, 1e-8, 0, 0},
    {inf, 0, 1e308, 0, 1e-5, 1e-8, 0, 0},
    {1e308, 0, -1e308, 0, 1e-5, 1e-8, 0, 0},
    {1.0, 0, 1.0 + 1e-5, 0, 1e-5, 0.0, 0, 1},
    {1.0 + 1e-5, 0, 1.0, 0, 1e-5, 0.0, 0, 0},
    {inf, 0, qnan, 0, 1e-5, 1e-8, 1, 0},
  };
  const CloseCase cplx[] = {
    {1.0, 1.0, 1.0, 1.0 + 1e-6, 1e-5, 1e-8, 0, 1},
    {1.0, 1.0, 1.0, 1.0 + 1e-4, 1e-5, 1e-8, 0, 0},
    {inf, 0.0, inf, 0.0, 1e-5, 1e-8, 0, 1},
    {inf, 1.0, inf, 0.0, 1e-5, 1e-8, 0, 0},
    {1.0, qnan, 2.0, qnan, 1e-5, 1e-8, 1, 1},
    {1.0, qnan, 1.0, 0.0, 1e-5, 1e-8, 1, 0},
    {qnan, 1.0, 1.0, qnan, 1e-5, 1e-8, 1, 1},
    {3.0, 4.0, 3.0, 4.0 + 5e-5, 1e-5, 0.0, 0, 1},
    {3.0, 4.0, 3.0, 4.0 + 6e-5, 1e-5, 0.0, 0, 0},
  };
  size_t i;
  for (i = 0; i < sizeof real / sizeof real[0]; i++) {
    nl_CloseCtx c;
    double a = real[i].a, b = real[i].b;
    uint8_t r = 0x55;
    c.rtol = real[i].rtol;
    c.atol = real[i].atol;
    c.equalNan = real[i].equalNan;
    call(nl_kernIsclose[NL_FLOAT64][NL_FLOAT64], &c, 1, (char *)&r, 1,
         (char *)&a, 8, (char *)&b, 8);
    NL_CHECK_MSG(r == real[i].want, "isclose(%g, %g) case %d", real[i].a,
                 real[i].b, (int)i);
  }
  for (i = 0; i < sizeof cplx / sizeof cplx[0]; i++) {
    nl_CloseCtx c;
    nl_Complex a = nl_complex(cplx[i].a, cplx[i].ai);
    nl_Complex b = nl_complex(cplx[i].b, cplx[i].bi);
    uint8_t r = 0x55;
    c.rtol = cplx[i].rtol;
    c.atol = cplx[i].atol;
    c.equalNan = cplx[i].equalNan;
    call(nl_kernIsclose[NL_COMPLEX128][NL_COMPLEX128], &c, 1, (char *)&r, 1,
         (char *)&a, 16, (char *)&b, 16);
    NL_CHECK_MSG(r == cplx[i].want, "complex isclose case %d", (int)i);
  }
  /* int64 against float64 above 2^53 (design section 7): in float64 */
  {
    int64_t x = INT64_C(9007199254740993);
    double y = 9007199254740992.0;
    nl_EqualCtx e = {0, 0};
    call(nl_kernEqual[NL_INT64][NL_FLOAT64], &e, 1, (char *)&x, 8,
         (char *)&y, 8, NULL, 0);
    NL_CHECK_I64(e.differ, ==, 0);
    e.differ = 0;
    call(nl_kernEqual[NL_INT64][NL_INT64], &e, 1, (char *)&x, 8,
         (char *)&x, 8, NULL, 0);
    NL_CHECK_I64(e.differ, ==, 0);
  }
}

/* ---- Through the iterator ----------------------------------------------- */

static void testIterator(void) {
  nl_ArrayStore sa, st, so, sm, sb, sc;
  nl_Buffer *buf;
  const nl_Array *in[3];
  nl_Iter it;
  int64_t n34[2] = {3, 4}, n31[2] = {3, 1};
  int64_t tr[2] = {32, 8}, i, j, wrong = 0;
  double *d;
  Counts before = counts(), now;
  if (nl_bufferNew(96, 0, NULL, &buf) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  d = (double *)(void *)buf->data;
  /* a 4 x 3 float64 matrix, read as its 3 x 4 transpose T(i, j) =
     M(j, i) = 10 i + j + 0.5 */
  for (i = 0; i < 4; i++)
    for (j = 0; j < 3; j++)
      d[i + 4 * j] = 10.0 * (double)j + (double)i + 0.5;
  NL_CHECK(nl_arrayView(&st.a, buf, 0, NL_FLOAT64, 2, n34, tr, 0) == NL_OK);
  /* astype int32: truncated, column-major result */
  NL_CHECK(nl_arrayNew(&so.a, NL_INT32, 2, n34, 0, NULL) == NL_OK);
  in[0] = &st.a;
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
  {
    nl_ConvCtx c = {NULL};
    const int32_t *r = (const int32_t *)(void *)nl_arrayData(&so.a);
    nl_iterRuns(&it, nl_kernConvert[NL_FLOAT64][NL_INT32], &c);
    NL_CHECK(c.bad == NULL);
    for (i = 0; i < 3; i++)
      for (j = 0; j < 4; j++)
        if (r[i + 3 * j] != (int32_t)(10 * i + j))
          wrong++;
    NL_CHECK_I64(wrong, ==, 0);
    /* a NaN at T(2, 1) = M(1, 2): the refusal names its address */
    d[1 + 4 * 2] = bitsDouble(UINT64_C(0x7ff8000000000000));
    nl_iterRuns(&it, nl_kernConvert[NL_FLOAT64][NL_INT32], &c);
    NL_CHECK(c.bad == (const char *)&d[1 + 4 * 2]);
    d[1 + 4 * 2] = 21.5;
  }
  nl_iterFree(&it);
  /* equal with NL_ITER_NOWRITE: the int32 result against the truncated
     transpose as float64, then one element changed */
  NL_CHECK(nl_arrayNew(&sa.a, NL_FLOAT64, 2, n34, 0, NULL) == NL_OK);
  for (i = 0; i < 3; i++)
    for (j = 0; j < 4; j++)
      ((double *)(void *)nl_arrayData(&sa.a))[i + 3 * j] =
        (double)(10 * i + j);
  NL_CHECK(nl_kernEqual[NL_INT32][NL_FLOAT64] == NULL);
  NL_CHECK(nl_arrayNew(&sb.a, NL_INT64, 2, n34, 0, NULL) == NL_OK);
  in[0] = &so.a;
  NL_CHECK_I64(nl_iterInit(&it, &sb.a, 1, in, 0, NULL), ==, NL_OK);
  {
    nl_ConvCtx c = {NULL};
    nl_iterRuns(&it, nl_kernConvert[NL_INT32][NL_INT64], &c);
    NL_CHECK(c.bad == NULL);
  }
  nl_iterFree(&it);
  in[0] = &sa.a;
  NL_CHECK_I64(nl_iterInit(&it, &sb.a, 1, in, NL_ITER_NOWRITE, NULL), ==,
               NL_OK);
  {
    nl_EqualCtx e = {0, 0};
    nl_iterRuns(&it, nl_kernEqual[NL_INT64][NL_FLOAT64], &e);
    NL_CHECK_I64(e.differ, ==, 0);
    ((double *)(void *)nl_arrayData(&sa.a))[7] = 0.25;
    nl_iterRuns(&it, nl_kernEqual[NL_INT64][NL_FLOAT64], &e);
    NL_CHECK_I64(e.differ, ==, 1);
  }
  nl_iterFree(&it);
  /* isclose of the transpose against a stretched column 3 x 1: T(i, j)
     is close to 10 i + 0.5 only for j = 0 */
  NL_CHECK(nl_arrayNew(&sc.a, NL_FLOAT64, 2, n31, 0, NULL) == NL_OK);
  for (i = 0; i < 3; i++)
    ((double *)(void *)nl_arrayData(&sc.a))[i] = 10.0 * (double)i + 0.5;
  NL_CHECK(nl_arrayNew(&sm.a, NL_BOOL, 2, n34, 0, NULL) == NL_OK);
  in[0] = &st.a;
  in[1] = &sc.a;
  NL_CHECK_I64(nl_iterInit(&it, &sm.a, 2, in, 0, NULL), ==, NL_OK);
  {
    nl_CloseCtx c;
    const uint8_t *m = (const uint8_t *)nl_arrayData(&sm.a);
    c.rtol = 1e-5;
    c.atol = 1e-8;
    c.equalNan = 0;
    nl_iterRuns(&it, nl_kernIsclose[NL_FLOAT64][NL_FLOAT64], &c);
    wrong = 0;
    for (i = 0; i < 3; i++)
      for (j = 0; j < 4; j++)
        if (m[i + 3 * j] != (j == 0))
          wrong++;
    NL_CHECK_I64(wrong, ==, 0);
  }
  nl_iterFree(&it);
  /* fill with that mask into the transpose's matrix, then assign with a
     mask (the int64 result into the transpose, as float64) */
  in[0] = &sm.a;
  NL_CHECK_I64(nl_iterInit(&it, &st.a, 1, in, 0, NULL), ==, NL_OK);
  {
    double v = -1.0;
    nl_iterRuns(&it, nl_kernFillMask[NL_FLOAT64], &v);
    wrong = 0;
    for (i = 0; i < 4; i++)
      for (j = 0; j < 3; j++)
        if (d[i + 4 * j] != (i == 0 ? -1.0 : 10.0 * (double)j + (double)i
                                                 + 0.5))
          wrong++;
    NL_CHECK_I64(wrong, ==, 0);
  }
  nl_iterFree(&it);
  in[0] = &sb.a;
  in[1] = &sm.a;
  NL_CHECK_I64(nl_iterInit(&it, &st.a, 2, in, 0, NULL), ==, NL_OK);
  {
    nl_ConvCtx c = {NULL};
    nl_iterRuns(&it, nl_kernConvertMask[NL_INT64][NL_FLOAT64], &c);
    wrong = 0;
    for (i = 0; i < 4; i++)
      for (j = 0; j < 3; j++)
        if (d[i + 4 * j] != (i == 0 ? 10.0 * (double)j
                                    : 10.0 * (double)j + (double)i + 0.5))
          wrong++;
    NL_CHECK_I64(wrong, ==, 0);
  }
  nl_iterFree(&it);
  /* in place: the same view converted into itself (copy of float64) */
  in[0] = &st.a;
  NL_CHECK_I64(nl_iterInit(&it, &st.a, 1, in, 0, NULL), ==, NL_OK);
  NL_CHECK_I64(it.copied, ==, 0);
  {
    nl_ConvCtx c = {NULL};
    nl_iterRuns(&it, nl_kernConvert[NL_FLOAT64][NL_FLOAT64], &c);
    NL_CHECK(c.bad == NULL && d[5] == 11.5 && d[0] == 0.0);
  }
  nl_iterFree(&it);
  nl_arrayRelease(&sa.a);
  nl_arrayRelease(&st.a);
  nl_arrayRelease(&so.a);
  nl_arrayRelease(&sm.a);
  nl_arrayRelease(&sb.a);
  nl_arrayRelease(&sc.a);
  nl_bufferRelease(buf);
  now = counts();
  NL_CHECK_I64(now.bytes, ==, before.bytes);
  NL_CHECK_I64(now.blocks, ==, before.blocks);
}

int main(void) {
  NL_RUN(testTables);
  NL_RUN(testConvert);
  NL_RUN(testConvertMask);
  NL_RUN(testConj);
  NL_RUN(testFill);
  NL_RUN(testCompare);
  NL_RUN(testEqualRuns);
  NL_RUN(testCloseNumPy);
  NL_RUN(testIterator);
  return nlt_finish();
}
