/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_core_math.c - numlu's own kernels of the elementwise functions and
** their tables (gen-math; design sections 7, 9, 14 and 16, #92, #165,
** #170, #179, #188, #270)
**
** The tables of the result dtypes are checked against section 21 of the
** API catalog, copied here row by row, and the tables of the kernels
** against the rule which functions numlu computes itself. Every kernel is
** checked on all pairs of the edge values of its dtypes against
** references written another way: int64 from 32-bit halves and unsigned
** magnitudes, % and the rounding functions from magnitudes and trunc(),
** complex values part by part. That gives one result per call of one
** element; longer calls must then give the same: contiguous, with gaps,
** reversed, one input with stride 0 (a scalar or a stretched axis), and
** in place. Fixed values come from NumPy 2.5 and from Lua's operators.
** Walks through the iterator show scalars (nl_kernScalar), broadcasting
** and the search for a zero divisor.
**
** The results of the single calls go into one hash (NaN counted as one
** value, design section 16, first tier), without the complex abs and
** sign, which use hypot(): the same with every compiler, processor and
** system.
*/

#include "nlport.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "kernvalues.h"
#include "nlkernel.h"
#include "nlmath.h"
#include "nltest.h"

/* The hash of the exact results (see above), measured on Linux with gcc */
#define HASH_MATH UINT64_C(0x06156a98f69d97ab)

#define B NL_BOOL
#define I NL_INT64
#define F NL_FLOAT64
#define Z NL_COMPLEX128
#define NO NL_NOTYPE

/* ---- The catalog -------------------------------------------------------- */

/* One row of section 21: the result for bool, int64, float64, complex128
   and the storage types; own names the columns numlu computes itself
   ('b', 'i', 'f', 'z', 's'), the others go through VML */
typedef struct Row {
  int fn;
  const char *name;
  int res[5];
  const char *own;
} Row;

static const Row UNARY[NL_NUNARY] = {
  {NL_UN_NEG, "neg", {I, I, F, Z, NO}, "bifz"},
  {NL_UN_ABS, "abs", {I, I, F, F, NO}, "bifz"},
  {NL_UN_SQUARE, "square", {F, F, F, Z, NO}, "bifz"},
  {NL_UN_SQRT, "sqrt", {F, F, F, Z, NO}, "bif"},
  {NL_UN_EXP, "exp", {F, F, F, Z, NO}, ""},
  {NL_UN_LOG, "log", {F, F, F, Z, NO}, ""},
  {NL_UN_LOG10, "log10", {F, F, F, Z, NO}, ""},
  {NL_UN_LOG2, "log2", {F, F, F, Z, NO}, ""},
  {NL_UN_SIN, "sin", {F, F, F, Z, NO}, ""},
  {NL_UN_COS, "cos", {F, F, F, Z, NO}, ""},
  {NL_UN_TAN, "tan", {F, F, F, Z, NO}, ""},
  {NL_UN_ASIN, "asin", {F, F, F, Z, NO}, ""},
  {NL_UN_ACOS, "acos", {F, F, F, Z, NO}, ""},
  {NL_UN_ATAN, "atan", {F, F, F, Z, NO}, ""},
  {NL_UN_SINH, "sinh", {F, F, F, Z, NO}, ""},
  {NL_UN_COSH, "cosh", {F, F, F, Z, NO}, ""},
  {NL_UN_TANH, "tanh", {F, F, F, Z, NO}, ""},
  {NL_UN_ASINH, "asinh", {F, F, F, Z, NO}, ""},
  {NL_UN_ACOSH, "acosh", {F, F, F, Z, NO}, ""},
  {NL_UN_ATANH, "atanh", {F, F, F, Z, NO}, ""},
  {NL_UN_ERF, "erf", {F, F, F, NO, NO}, ""},
  {NL_UN_ERFC, "erfc", {F, F, F, NO, NO}, ""},
  {NL_UN_FLOOR, "floor", {I, I, F, NO, NO}, "bif"},
  {NL_UN_CEIL, "ceil", {I, I, F, NO, NO}, "bif"},
  {NL_UN_ROUND, "round", {I, I, F, NO, NO}, "bif"},
  {NL_UN_RINT, "rint", {I, I, F, NO, NO}, "bif"},
  {NL_UN_TRUNC, "trunc", {I, I, F, NO, NO}, "bif"},
  {NL_UN_SIGN, "sign", {I, I, F, Z, NO}, "bifz"},
  {NL_UN_ANGLE, "angle", {F, F, F, F, NO}, "bif"},
  {NL_UN_LOGICAL_NOT, "logical_not", {B, NO, NO, NO, NO}, "b"},
  {NL_UN_ISNAN, "isnan", {B, B, B, B, B}, "bifzs"},
  {NL_UN_ISINF, "isinf", {B, B, B, B, B}, "bifzs"},
  {NL_UN_ISFINITE, "isfinite", {B, B, B, B, B}, "bifzs"}
};

static const Row BINARY[NL_NBINARY] = {
  {NL_BIN_ADD, "add", {I, I, F, Z, NO}, "bifz"},
  {NL_BIN_SUB, "sub", {I, I, F, Z, NO}, "bifz"},
  {NL_BIN_MUL, "mul", {I, I, F, Z, NO}, "bifz"},
  {NL_BIN_DIV, "div", {F, F, F, Z, NO}, "bifz"},
  {NL_BIN_FLOORDIV, "floordiv", {I, I, F, NO, NO}, "bif"},
  {NL_BIN_MOD, "mod", {I, I, F, NO, NO}, "bif"},
  {NL_BIN_POW, "pow", {F, F, F, Z, NO}, ""},
  {NL_BIN_HYPOT, "hypot", {F, F, F, NO, NO}, ""},
  {NL_BIN_ATAN2, "atan2", {F, F, F, NO, NO}, ""},
  {NL_BIN_MINIMUM, "minimum", {I, I, F, NO, NO}, "bif"},
  {NL_BIN_MAXIMUM, "maximum", {I, I, F, NO, NO}, "bif"},
  {NL_BIN_LOGICAL_AND, "logical_and", {B, NO, NO, NO, NO}, "b"},
  {NL_BIN_LOGICAL_OR, "logical_or", {B, NO, NO, NO, NO}, "b"},
  {NL_BIN_LOGICAL_XOR, "logical_xor", {B, NO, NO, NO, NO}, "b"},
  {NL_BIN_EQ, "eq", {B, B, B, B, B}, "bifzs"},
  {NL_BIN_NE, "ne", {B, B, B, B, B}, "bifzs"},
  {NL_BIN_LT, "lt", {B, B, B, NO, NO}, "bif"},
  {NL_BIN_LE, "le", {B, B, B, NO, NO}, "bif"},
  {NL_BIN_GT, "gt", {B, B, B, NO, NO}, "bif"},
  {NL_BIN_GE, "ge", {B, B, B, NO, NO}, "bif"}
};

/* The column of a dtype in a Row */
static int columnOf(int d) {
  switch (d) {
  case B: return 0;
  case I: return 1;
  case F: return 2;
  case Z: return 3;
  default: return 4;
  }
}

static int isOwn(const Row *r, int col) {
  return strchr(r->own, "bifzs"[col]) != NULL;
}

static int isStorageInt(int d) {
  return kindOf(d) == NL_KIND_INT && d != I;
}

/* The pairs of a comparison that only a Lua scalar makes: a storage type
   against the scalar's dtype (exact), float32 against a rounded one */
static int isScalarPair(int fn, int a, int b) {
  if (fn < NL_BIN_EQ)
    return 0;
  if (isStorageInt(a) && (b == I || b == F))
    return 1;
  return fn >= NL_BIN_LT && a == NL_FLOAT32 && b == NL_FLOAT32;
}

static void testTables(void) {
  int f, a, b;
  for (f = 0; f < NL_NUNARY; f++) {
    const Row *r = &UNARY[f];
    NL_CHECK_MSG(r->fn == f, "row %d is %s", f, r->name);
    for (a = 0; a < NL_NDTYPES; a++) {
      int c = columnOf(a), res = r->res[c];
      NL_CHECK_MSG(nl_kernUnaryResult[f][a] == res, "%s(%s): result %d",
                   r->name, nl_dtype(a)->name, nl_kernUnaryResult[f][a]);
      NL_CHECK_MSG((nl_kernUnary[f][a] != NULL) == (res != NO && isOwn(r, c)),
                   "%s(%s): kernel", r->name, nl_dtype(a)->name);
    }
  }
  for (f = 0; f < NL_NBINARY; f++) {
    const Row *r = &BINARY[f];
    NL_CHECK_MSG(r->fn == f, "row %d is %s", f, r->name);
    for (a = 0; a < NL_NDTYPES; a++)
      for (b = 0; b < NL_NDTYPES; b++) {
        /* a storage type meets only itself (#179) */
        int p = a == b ? a : nl_dtypePromote(a, b);
        int c = p == NL_NOTYPE ? 0 : columnOf(p);
        int res = p == NL_NOTYPE ? NO : r->res[c];
        int own = (res != NO && isOwn(r, c)) || isScalarPair(f, a, b);
        NL_CHECK_MSG(nl_kernBinaryResult[f][a][b] == res,
                     "%s(%s, %s): result %d", r->name, nl_dtype(a)->name,
                     nl_dtype(b)->name, nl_kernBinaryResult[f][a][b]);
        NL_CHECK_MSG((nl_kernBinary[f][a][b] != NULL) == own,
                     "%s(%s, %s): kernel", r->name, nl_dtype(a)->name,
                     nl_dtype(b)->name);
      }
  }
  for (a = 0; a < NL_NDTYPES; a++) {
    NL_CHECK((nl_kernZero[a] != NULL) == (a == B || a == I));
    for (b = 0; b < NL_NDTYPES; b++) {
      int p = nl_dtypePromote(a, b);
      NL_CHECK_MSG((nl_kernClip[a][b] != NULL)
                   == (p == B || p == I || p == F), "clip %s %s",
                   nl_dtype(a)->name, nl_dtype(b)->name);
      NL_CHECK_MSG((nl_kernWhere[a][b] != NULL)
                   == (a == b || p != NL_NOTYPE), "where %s %s",
                   nl_dtype(a)->name, nl_dtype(b)->name);
    }
  }
}

/* ---- References --------------------------------------------------------- */

/* a + b + carry modulo 2^64 from halves of 32 bits */
static uint64_t halvesAdd(uint64_t a, uint64_t b, uint64_t carry) {
  uint64_t lo = (a & 0xffffffffu) + (b & 0xffffffffu) + carry;
  uint64_t hi = ((a >> 32) + (b >> 32) + (lo >> 32)) & 0xffffffffu;
  return hi << 32 | (lo & 0xffffffffu);
}

static uint64_t halvesMul(uint64_t a, uint64_t b) {
  uint64_t al = a & 0xffffffffu, bl = b & 0xffffffffu;
  uint64_t cross = (a >> 32) * bl + al * (b >> 32);
  return halvesAdd(al * bl, (cross & 0xffffffffu) << 32, 0);
}

static uint64_t magnitude(int64_t v) {
  return v < 0 ? halvesAdd(~(uint64_t)v, 0, 1) : (uint64_t)v;
}

/* The two's complement of m as int64 */
static int64_t signedOf(int negative, uint64_t m) {
  uint64_t u = negative ? halvesAdd(~m, 0, 1) : m;
  int64_t v;
  memcpy(&v, &u, sizeof v);
  return v;
}

static int64_t refInt(int fn, int64_t x, int64_t y) {
  uint64_t a = magnitude(x), b = magnitude(y), q, r;
  int differ = (x < 0) != (y < 0);
  switch (fn) {
  case NL_BIN_ADD: return signedOf(0, halvesAdd((uint64_t)x, (uint64_t)y, 0));
  case NL_BIN_SUB: return signedOf(0, halvesAdd((uint64_t)x, ~(uint64_t)y, 1));
  case NL_BIN_MUL: return signedOf(0, halvesMul((uint64_t)x, (uint64_t)y));
  case NL_BIN_MINIMUM: return y <= x ? y : x;
  case NL_BIN_MAXIMUM: return y >= x ? y : x;
  default: break;
  }
  if (b == 0)
    return 0;
  q = a / b;
  r = a % b;
  if (fn == NL_BIN_FLOORDIV)
    return signedOf(differ, differ && r != 0 ? q + 1 : q);
  if (differ && r != 0)
    r = b - r;
  return signedOf(y < 0, r);
}

/* floor and the others from trunc() and the sign */
static double refRound(int fn, double x) {
  double t = trunc(x), d = fabs(x - t);
  int away = 0;
  if (isnan(x) || isinf(x))
    return x;
  switch (fn) {
  case NL_UN_FLOOR: away = d > 0 && x < 0; break;
  case NL_UN_CEIL: away = d > 0 && x > 0; break;
  case NL_UN_ROUND: away = d >= 0.5; break;
  case NL_UN_RINT: away = d > 0.5 || (d == 0.5 && fmod(t, 2.0) != 0); break;
  default: break;
  }
  if (away)
    t += x < 0 ? -1.0 : 1.0;
  return copysign(t, x);
}

static double refFloat(int fn, double x, double y) {
  double m;
  switch (fn) {
  case NL_BIN_ADD: return x + y;
  case NL_BIN_SUB: return x + -y;
  case NL_BIN_MUL: return x * y;
  case NL_BIN_DIV: return x / y;
  case NL_BIN_FLOORDIV: return refRound(NL_UN_FLOOR, x / y);
  case NL_BIN_MOD:
    m = fmod(fabs(x), fabs(y));
    if (m > 0 && signbit(x) != signbit(y))
      return copysign(fabs(y) - m, y);
    return copysign(m, x);
  default:
    if (isnan(x) || isnan(y))
      return NAN;
    if (x == y)
      return y;
    return (fn == NL_BIN_MINIMUM) == (x < y) ? x : y;
  }
}

static nl_Complex complexOf(int d, Value v) {
  return nl_complex(realOf(d, v),
                    kindOf(d) == NL_KIND_COMPLEX ? v.im : 0.0);
}

/* The dtype a pair of inputs is computed in: the dtype of nl_dtypePromote
   of one bool or int64 pair is int64, float64 for div */
static int computeDtype(int p, int needsFloat) {
  if (kindOf(p) <= NL_KIND_INT)
    return needsFloat ? F : I;
  return kindOf(p) == NL_KIND_FLOAT ? F : Z;
}

static void putResult(int d, char *out, int64_t iv, double re, double im) {
  if (kindOf(d) <= NL_KIND_INT)
    putInt(d, out, iv);
  else if (d == F)
    memcpy(out, &re, 8);
  else
    putComplex(d, out, re, im);
}

static void refBinary(int fn, int a, const char *pa, int b, const char *pb,
                      int res, char *out) {
  Value x = readValue(a, pa), y = readValue(b, pb);
  int scalarPair = nl_dtypePromote(a, b) == NL_NOTYPE;
  int p = scalarPair ? b : nl_dtypePromote(a, b), c;
  double xr = realOf(a, x), yr = realOf(b, y);
  nl_Complex z = complexOf(a, x), w = complexOf(b, y), r = {0, 0};
  int64_t iv = 0;
  double re = 0;
  c = computeDtype(p, fn == NL_BIN_DIV);
  if (fn >= NL_BIN_EQ) {
    int lt = c == I ? x.iv < y.iv : xr < yr;
    int gt = c == I ? x.iv > y.iv : xr > yr;
    int eq = c == I ? x.iv == y.iv
                    : z.re == w.re && z.im == w.im;
    static const int parts[6][3] = {
      /* lt, eq, gt */
      {0, 1, 0}, {1, 0, 1}, {1, 0, 0}, {1, 1, 0}, {0, 0, 1}, {0, 1, 1}
    };
    const int *use = parts[fn - NL_BIN_EQ];
    iv = (use[0] && lt) || (use[1] && eq) || (use[2] && gt);
    if (fn == NL_BIN_NE)
      iv = !eq;
  } else if (fn >= NL_BIN_LOGICAL_AND) {
    iv = fn == NL_BIN_LOGICAL_AND ? x.iv + y.iv == 2
         : fn == NL_BIN_LOGICAL_OR ? x.iv + y.iv >= 1 : x.iv + y.iv == 1;
  } else if (c == I) {
    iv = refInt(fn, x.iv, y.iv);
  } else if (c == F) {
    re = refFloat(fn, xr, yr);
  } else {
    switch (fn) {
    case NL_BIN_ADD: r = nl_complex(z.re + w.re, z.im + w.im); break;
    case NL_BIN_SUB: r = nl_complex(z.re - w.re, z.im - w.im); break;
    case NL_BIN_MUL: {
      double p1 = z.re * w.re, p2 = z.im * w.im;
      double p3 = z.re * w.im, p4 = z.im * w.re;
      r = nl_complex(p1 - p2, p3 + p4);
      break;
    }
    default: r = nl_cdiv(z, w); break;  /* checked by test_core_dtype */
    }
  }
  putResult(res, out, iv, c == Z ? r.re : re, r.im);
}

static void refUnary(int fn, int a, const char *pa, int res, char *out) {
  Value x = readValue(a, pa);
  int c = computeDtype(a, fn == NL_UN_SQUARE || fn == NL_UN_SQRT
                          || fn == NL_UN_ANGLE);
  double xr = realOf(a, x), re = 0;
  nl_Complex z = complexOf(a, x), r = {0, 0};
  int64_t iv = 0;
  if (fn >= NL_UN_ISNAN) {
    int nan = kindOf(a) >= NL_KIND_FLOAT && (isnan(z.re) || isnan(z.im));
    int inf = kindOf(a) >= NL_KIND_FLOAT && (isinf(z.re) || isinf(z.im));
    iv = fn == NL_UN_ISNAN ? nan : fn == NL_UN_ISINF ? inf : !nan && !inf;
  } else if (fn == NL_UN_LOGICAL_NOT) {
    iv = x.iv == 0;
  } else if (c == I) {
    switch (fn) {
    case NL_UN_NEG: iv = refInt(NL_BIN_SUB, 0, x.iv); break;
    case NL_UN_ABS: iv = signedOf(0, magnitude(x.iv)); break;
    case NL_UN_SIGN: iv = x.iv > 0 ? 1 : x.iv < 0 ? -1 : 0; break;
    default: iv = x.iv; break;
    }
  } else if (c == F) {
    switch (fn) {
    case NL_UN_NEG: re = copysign(1.0, xr) * -1.0 * fabs(xr); break;
    case NL_UN_ABS: re = signbit(xr) ? -xr : xr; break;
    case NL_UN_SQUARE: re = xr * xr; break;
    case NL_UN_SQRT: re = sqrt(xr); break;
    case NL_UN_SIGN: re = isnan(xr) ? xr : xr == 0 ? 0.0
                                         : copysign(1.0, xr); break;
    case NL_UN_ANGLE: re = atan2(0.0, xr); break;
    default: re = refRound(fn, xr); break;
    }
  } else {
    switch (fn) {
    case NL_UN_NEG: r = nl_complex(-z.re, -z.im); break;
    case NL_UN_ABS: re = nl_cabs(z); break;     /* test_core_dtype */
    case NL_UN_SQUARE: {
      double p1 = z.re * z.re, p2 = z.im * z.im, p3 = z.re * z.im;
      r = nl_complex(p1 - p2, p3 + p3);
      break;
    }
    default: r = nl_csign(z); break;            /* testNumPy */
    }
    if (fn != NL_UN_ABS)
      re = r.re;
  }
  putResult(res, out, iv, re, r.im);
}

/* ---- Calls in every layout ---------------------------------------------- */

#define MAXPAIR (MAXVAL * MAXVAL)
#define PAIRROOM (3 * 16 * MAXPAIR)

/* One kernel and its inputs, n elements each, contiguous; want holds the
   results of the single calls */
typedef struct Case {
  const char *name;
  nl_IterRunFn run;
  void *ctx;
  int nin, res;
  int dtype[3];
  char *in[3];
  int64_t n;
} Case;

static char bigA[PAIRROOM], bigB[PAIRROOM], bigC[PAIRROOM];
static char want[PAIRROOM], gapA[PAIRROOM], gapB[PAIRROOM], gapC[PAIRROOM];
static char out[PAIRROOM];

/* Spreads the n elements at src over dst with stride s (in elements,
   signed); returns the address of the first */
static char *spread(char *dst, const char *src, int64_t es, int64_t n,
                    int64_t s) {
  char *first = s < 0 ? dst - (n - 1) * s * es : dst;
  int64_t k;
  for (k = 0; k < n; k++)
    memcpy(first + k * s * es, src + k * es, (size_t)es);
  return first;
}

/* The results of n elements at p with stride s (bytes) against want from
   element k0 on */
static int64_t differing(const Case *c, const char *p, int64_t s, int64_t n,
                         int64_t k0) {
  int64_t er = esOf(c->res), k, wrong = 0;
  for (k = 0; k < n; k++)
    wrong += !sameElement(c->res, p + k * s, want + (k0 + k) * er);
  return wrong;
}

/* The layouts of a run: strides in elements of the result and of the
   inputs. The kernels have loops of their own for the contiguous run. */
static const int LAYOUT[][4] = {
  {1, 1, 1, 1}, {2, 1, 1, 1}, {1, 3, 1, 2}, {1, 1, -1, 1}, {-1, 2, 2, -1},
  {-2, -1, 3, 2}
};
#define NLAYOUT ((int)(sizeof LAYOUT / sizeof LAYOUT[0]))

static void checkLayouts(const Case *c) {
  char *gap[3];
  int64_t er = esOf(c->res), wrong = 0, k;
  int l, i;
  gap[0] = gapA;
  gap[1] = gapB;
  gap[2] = gapC;
  for (l = 0; l < NLAYOUT; l++) {
    const int *st = LAYOUT[l];
    char *p[4] = {NULL, NULL, NULL, NULL};
    int64_t s[4] = {0, 0, 0, 0}, len;
    p[0] = st[0] < 0 ? out - (c->n - 1) * st[0] * er : out;
    s[0] = st[0] * er;
    for (i = 0; i < c->nin; i++) {
      int64_t es = esOf(c->dtype[i]);
      p[i + 1] = spread(gap[i], c->in[i], es, c->n, st[i + 1]);
      s[i + 1] = st[i + 1] * es;
    }
    sentinel(out, 3 * c->n * er);
    c->run(c->ctx, c->n, p, s);
    wrong += differing(c, p[0], s[0], c->n, 0);
    if (st[0] == 2 || st[0] == -2)      /* the gaps are untouched */
      for (k = 0; k < c->n; k++)
        wrong += !isSentinel(out + (2 * k + 1) * er, er);
    wrong += !isSentinel(out + (st[0] < 0 ? -st[0] : st[0]) * c->n * er, er);
    /* short runs, which vector loops leave to their remainder */
    for (len = 0; len < 20 && len <= c->n; len++) {
      sentinel(out, 3 * c->n * er);
      c->run(c->ctx, len, p, s);
      wrong += differing(c, p[0], s[0], len, 0);
      if (len < c->n)
        wrong += !isSentinel(p[0] + len * s[0], er);
    }
    NL_CHECK_MSG(wrong == 0, "%s: layout %d: %lld wrong", c->name, l,
                 (long long)wrong);
    if (wrong != 0)
      return;
  }
  /* in place of every input of the result's dtype, the others as they
     are */
  for (i = 0; i < c->nin; i++) {
    char *p[4] = {NULL, NULL, NULL, NULL};
    int64_t s[4] = {0, 0, 0, 0};
    int j;
    if (c->dtype[i] != c->res)
      continue;
    for (j = 0; j < c->nin; j++) {
      p[j + 1] = c->in[j];
      s[j + 1] = esOf(c->dtype[j]);
    }
    memcpy(out, c->in[i], (size_t)(c->n * er));
    p[0] = p[i + 1] = out;
    s[0] = er;
    c->run(c->ctx, c->n, p, s);
    wrong += differing(c, out, er, c->n, 0);
    NL_CHECK_MSG(wrong == 0, "%s: in place of input %d: %lld wrong", c->name,
                 i + 1, (long long)wrong);
  }
}

static uint64_t hashMath = UINT64_C(0xcbf29ce484222325);

static void testUnary(void) {
  static char src[ROOM];
  int f, a, kernels = 0;
  for (f = 0; f < NL_NUNARY; f++)
    for (a = 0; a < NL_NDTYPES; a++) {
      nl_IterRunFn run = nl_kernUnary[f][a];
      int res = nl_kernUnaryResult[f][a], m, wrong = 0;
      int64_t es = esOf(a), er, k;
      char name[64];
      Case c;
      if (run == NULL)
        continue;
      kernels++;
      er = esOf(res);
      m = values(a, src);
      for (k = 0; k < m; k++) {
        char ref[16];
        sentinel(out, 2 * er);
        call(run, NULL, 1, out, er, src + k * es, es, NULL, 0);
        refUnary(f, a, src + k * es, res, ref);
        wrong += !sameElement(res, out, ref) || !isSentinel(out + er, er);
        memcpy(want + k * er, ref, (size_t)er);
        if (!(a == Z && (f == NL_UN_ABS || f == NL_UN_SIGN)))
          hashElement(&hashMath, res, out);
      }
      snprintf(name, sizeof name, "%s(%s)", UNARY[f].name,
               nl_dtype(a)->name);
      NL_CHECK_MSG(wrong == 0, "%s: %d of %d values wrong", name, wrong, m);
      memset(&c, 0, sizeof c);
      c.name = name;
      c.run = run;
      c.nin = 1;
      c.res = res;
      c.dtype[0] = a;
      c.in[0] = src;
      c.n = m;
      checkLayouts(&c);
    }
  printf("unary: %d kernels\n", kernels);
}

/* All pairs of the edge values of a and b into bigA and bigB */
static int64_t pairValues(int a, int b, int *ma, int *mb) {
  static char va[ROOM], vb[ROOM];
  int64_t ea = esOf(a), eb = esOf(b), n = 0;
  int i, j;
  *ma = values(a, va);
  *mb = values(b, vb);
  for (j = 0; j < *mb; j++)
    for (i = 0; i < *ma; i++, n++) {
      memcpy(bigA + n * ea, va + i * ea, (size_t)ea);
      memcpy(bigB + n * eb, vb + j * eb, (size_t)eb);
    }
  return n;
}

static void testBinary(void) {
  int f, a, b, kernels = 0;
  int64_t cases = 0;
  for (f = 0; f < NL_NBINARY; f++)
    for (a = 0; a < NL_NDTYPES; a++)
      for (b = 0; b < NL_NDTYPES; b++) {
        nl_IterRunFn run = nl_kernBinary[f][a][b];
        int res = f >= NL_BIN_EQ ? B : nl_kernBinaryResult[f][a][b];
        int64_t ea = esOf(a), eb = esOf(b), er, n, k, j;
        int ma, mb, wrong = 0;
        char name[64];
        Case c;
        if (run == NULL)
          continue;
        kernels++;
        er = esOf(res);
        n = pairValues(a, b, &ma, &mb);
        cases += n;
        for (k = 0; k < n; k++) {
          sentinel(out, 2 * er);
          call(run, NULL, 1, out, er, bigA + k * ea, ea, bigB + k * eb, eb);
          refBinary(f, a, bigA + k * ea, b, bigB + k * eb, res,
                    want + k * er);
          wrong += !sameElement(res, out, want + k * er)
                   || !isSentinel(out + er, er);
          hashElement(&hashMath, res, out);
        }
        snprintf(name, sizeof name, "%s(%s, %s)", BINARY[f].name,
                 nl_dtype(a)->name, nl_dtype(b)->name);
        NL_CHECK_MSG(wrong == 0, "%s: %d of %lld pairs wrong", name, wrong,
                     (long long)n);
        memset(&c, 0, sizeof c);
        c.name = name;
        c.run = run;
        c.nin = 2;
        c.res = res;
        c.dtype[0] = a;
        c.dtype[1] = b;
        c.in[0] = bigA;
        c.in[1] = bigB;
        c.n = n;
        checkLayouts(&c);
        /* b with stride 0: the block of one b, also in place of a */
        for (j = 0; j < mb && wrong == 0; j++) {
          char *pa = bigA + j * ma * ea, *pb = bigB + j * ma * eb;
          call(run, NULL, ma, out, er, pa, ea, pb, 0);
          wrong += differing(&c, out, er, ma, j * ma) != 0;
          call(run, NULL, ma, out, 2 * er, pa, ea, pb, 0);
          wrong += differing(&c, out, 2 * er, ma, j * ma) != 0;
          if (a == res) {
            memcpy(out, pa, (size_t)(ma * ea));
            call(run, NULL, ma, out, er, out, er, pb, 0);
            wrong += differing(&c, out, er, ma, j * ma) != 0;
          }
        }
        NL_CHECK_MSG(wrong == 0, "%s: second input with stride 0", name);
        /* a with stride 0: every ma-th pair has the same a */
        for (j = 0; j < ma && wrong == 0; j++) {
          char *pa = bigA + j * ea, *pb = bigB + j * eb;
          call(run, NULL, mb, out, er, pa, 0, pb, ma * eb);
          for (k = 0; k < mb; k++)
            wrong += !sameElement(res, out + k * er,
                                  want + (j + k * ma) * er);
          spread(gapB, pb, eb, 1, 1);
          for (k = 0; k < mb; k++)
            memcpy(gapB + k * eb, pb + k * ma * eb, (size_t)eb);
          call(run, NULL, mb, out, er, pa, 0, gapB, eb);
          for (k = 0; k < mb; k++)
            wrong += !sameElement(res, out + k * er,
                                  want + (j + k * ma) * er);
          if (b == res) {
            call(run, NULL, mb, gapB, er, pa, 0, gapB, eb);
            for (k = 0; k < mb; k++)
              wrong += !sameElement(res, gapB + k * er,
                                    want + (j + k * ma) * er);
          }
        }
        NL_CHECK_MSG(wrong == 0, "%s: first input with stride 0", name);
      }
  printf("binary: %d kernels, %lld single values\n", kernels,
         (long long)cases);
}

/* ---- Three inputs ------------------------------------------------------- */

/* Element k of dtype d in the dtype of the result: what the kernels of
   conversion give, which test_core_kernel checks */
static void converted(int from, const char *src, int to, char *dst) {
  nl_ConvCtx c = {NULL};
  call(nl_kernConvert[from][to], &c, 1, dst, esOf(to), (char *)src,
       esOf(from), NULL, 0);
}

static void testClip(void) {
  int a, b, kernels = 0;
  for (a = 0; a < NL_NDTYPES; a++)
    for (b = 0; b < NL_NDTYPES; b++) {
      nl_IterRunFn run = nl_kernClip[a][b];
      static char va[ROOM], vb[ROOM];
      int64_t ea = esOf(a), eb = esOf(b), er, n = 0, k, j;
      int res, ma, mb, wrong = 0;
      char name[64];
      Case c;
      if (run == NULL)
        continue;
      kernels++;
      res = nl_dtypePromote(a, b);
      if (res == B)
        res = I;
      er = esOf(res);
      ma = values(a, va);
      mb = values(b, vb);
      /* every value with a changing pair of bounds */
      for (k = 0; k < ma; k++)
        for (j = 0; j < 2 * mb; j++, n++) {
          const char *pa = va + k * ea, *plo = vb + j % mb * eb;
          const char *phi = vb + (j * 7 + k) % mb * eb;
          char x[16], lo[16], hi[16];
          Value vx, vlo, vhi;
          memcpy(bigA + n * ea, pa, (size_t)ea);
          memcpy(bigB + n * eb, plo, (size_t)eb);
          memcpy(bigC + n * eb, phi, (size_t)eb);
          converted(a, pa, res, x);
          converted(b, plo, res, lo);
          converted(b, phi, res, hi);
          vx = readValue(res, x);
          vlo = readValue(res, lo);
          vhi = readValue(res, hi);
          if (res == I)
            putInt(I, want + n * er,
                   refInt(NL_BIN_MINIMUM,
                          refInt(NL_BIN_MAXIMUM, vx.iv, vlo.iv), vhi.iv));
          else {
            double r = refFloat(NL_BIN_MINIMUM,
                                refFloat(NL_BIN_MAXIMUM, vx.re, vlo.re),
                                vhi.re);
            memcpy(want + n * er, &r, 8);
          }
          {
            char *p[4];
            int64_t s[4] = {8, 0, 0, 0};
            p[0] = out;
            p[1] = bigA + n * ea;
            p[2] = bigB + n * eb;
            p[3] = bigC + n * eb;
            run(NULL, 1, p, s);
            wrong += !sameElement(res, out, want + n * er);
            hashElement(&hashMath, res, out);
          }
        }
      snprintf(name, sizeof name, "clip(%s, %s)", nl_dtype(a)->name,
               nl_dtype(b)->name);
      NL_CHECK_MSG(wrong == 0, "%s: %d of %lld wrong", name, wrong,
                   (long long)n);
      memset(&c, 0, sizeof c);
      c.name = name;
      c.run = run;
      c.nin = 3;
      c.res = res;
      c.dtype[0] = a;
      c.dtype[1] = c.dtype[2] = b;
      c.in[0] = bigA;
      c.in[1] = bigB;
      c.in[2] = bigC;
      c.n = n;
      checkLayouts(&c);
      /* both bounds as scalars, as A:clip(lo, hi) calls it */
      for (j = 0; j < mb; j++) {
        char *p[4];
        int64_t s[4];
        p[0] = out;
        p[1] = va;
        p[2] = vb + j * eb;
        p[3] = vb + (mb - 1 - j) * eb;
        s[0] = er;
        s[1] = ea;
        s[2] = s[3] = 0;
        run(NULL, ma, p, s);
        for (k = 0; k < ma; k++) {
          char one[16];
          char *q[4];
          q[0] = one;
          q[1] = va + k * ea;
          q[2] = p[2];
          q[3] = p[3];
          run(NULL, 1, q, s);
          wrong += !sameElement(res, out + k * er, one);
        }
      }
      NL_CHECK_MSG(wrong == 0, "%s: scalar bounds", name);
    }
  NL_CHECK_I64(kernels, ==, 9);
}

static void testWhere(void) {
  static const unsigned char mask[] = {1, 0, 2, 0, 0, 0x80, 0xff};
  int a, b, kernels = 0;
  for (a = 0; a < NL_NDTYPES; a++)
    for (b = 0; b < NL_NDTYPES; b++) {
      nl_IterRunFn run = nl_kernWhere[a][b];
      static char va[ROOM], vb[ROOM];
      int64_t ea = esOf(a), eb = esOf(b), er, n, k;
      int res, ma, mb, wrong = 0, sx, sy;
      char name[64];
      Case c;
      if (run == NULL)
        continue;
      kernels++;
      res = a == b ? a : nl_dtypePromote(a, b);
      er = esOf(res);
      ma = values(a, va);
      mb = values(b, vb);
      n = 3 * ma * (mb < 9 ? mb : 9);
      for (k = 0; k < n; k++) {
        const char *px = va + k % ma * ea, *py = vb + k * 5 % mb * eb;
        int take = mask[k % 7] != 0;
        bigA[k] = (char)mask[k % 7];
        memcpy(bigB + k * ea, px, (size_t)ea);
        memcpy(bigC + k * eb, py, (size_t)eb);
        /* conversion normalizes bool; the choice of X or Y does too */
        converted(take ? a : b, take ? px : py, res, want + k * er);
      }
      for (k = 0; k < n; k++) {
        char *p[4];
        int64_t s[4] = {0, 0, 0, 0};
        p[0] = out;
        p[1] = bigA + k;
        p[2] = bigB + k * ea;
        p[3] = bigC + k * eb;
        run(NULL, 1, p, s);
        wrong += !sameElement(res, out, want + k * er);
        hashElement(&hashMath, res, out);
      }
      snprintf(name, sizeof name, "where(%s, %s)", nl_dtype(a)->name,
               nl_dtype(b)->name);
      NL_CHECK_MSG(wrong == 0, "%s: %d of %lld wrong", name, wrong,
                   (long long)n);
      memset(&c, 0, sizeof c);
      c.name = name;
      c.run = run;
      c.nin = 3;
      c.res = res;
      c.dtype[0] = B;
      c.dtype[1] = a;
      c.dtype[2] = b;
      c.in[0] = bigA;
      c.in[1] = bigB;
      c.in[2] = bigC;
      c.n = n;
      checkLayouts(&c);
      /* X, Y or both as scalars: where(M, 1, 0) */
      for (sx = 0; sx < 2; sx++)
        for (sy = 0; sy < 2; sy++) {
          char *p[4];
          int64_t s[4];
          p[0] = out;
          p[1] = bigA;
          p[2] = bigB;
          p[3] = bigC;
          s[0] = er;
          s[1] = 1;
          s[2] = sx ? 0 : ea;
          s[3] = sy ? 0 : eb;
          run(NULL, n, p, s);
          for (k = 0; k < n; k++) {
            char one[16];
            int take = bigA[k] != 0;
            converted(take ? a : b, take ? bigB + k * s[2] : bigC + k * s[3],
                      res, one);
            wrong += !sameElement(res, out + k * er, one);
          }
        }
      NL_CHECK_MSG(wrong == 0, "%s: scalars", name);
    }
  NL_CHECK_I64(kernels, ==, 24);
}

static void testZero(void) {
  static const int types[2] = {B, I};
  char v[24 * 8];
  int t;
  for (t = 0; t < 2; t++) {
    int d = types[t];
    int64_t es = esOf(d), k, at;
    for (at = -1; at < 24; at++) {
      nl_ZeroCtx c = {NULL};
      for (k = 0; k < 24; k++)
        putInt(d, v + k * es, k == at || k == at + 3 ? 0
                              : d == B ? 1 : INT64_C(4294967296) * (k - 30));
      if (at < 0)
        putInt(d, v + 2 * es, 1);
      call(nl_kernZero[d], &c, 24, v, es, NULL, 0, NULL, 0);
      NL_CHECK_MSG(c.bad == (at < 0 ? NULL : v + at * es), "%s: %lld",
                   nl_dtype(d)->name, (long long)at);
      if (at < 0)
        continue;
      /* reversed, the last zero comes first; found once, the kernel reads
         nothing more */
      c.bad = NULL;
      call(nl_kernZero[d], &c, 24, v + 23 * es, -es, NULL, 0, NULL, 0);
      NL_CHECK(c.bad == v + (at + 3 < 24 ? at + 3 : at) * es);
      call(nl_kernZero[d], &c, 24, NULL, es, NULL, 0, NULL, 0);
      NL_CHECK(c.bad != NULL);
    }
  }
}

/* ---- Fixed values ------------------------------------------------------- */

static double un(int fn, double x) {
  double r = 99;
  call(nl_kernUnary[fn][F], NULL, 1, (char *)&r, 8, (char *)&x, 8, NULL, 0);
  return r;
}

static double bin(int fn, double x, double y) {
  double r = 99;
  call(nl_kernBinary[fn][F][F], NULL, 1, (char *)&r, 8, (char *)&x, 8,
       (char *)&y, 8);
  return r;
}

static int64_t ibin(int fn, int64_t x, int64_t y) {
  int64_t r = 99;
  call(nl_kernBinary[fn][I][I], NULL, 1, (char *)&r, 8, (char *)&x, 8,
       (char *)&y, 8);
  return r;
}

/* The same double, the sign of a zero included; NaN equals NaN */
static int same(double x, double y) {
  return sameElement(F, (const char *)&x, (const char *)&y);
}

/* What Lua 5.5 prints for the operators */
static void testLua(void) {
  NL_CHECK(same(bin(NL_BIN_MOD, -2.0, 1.0), -0.0));     /* #188 */
  NL_CHECK(same(bin(NL_BIN_MOD, 5.5, -2.0), -0.5));
  NL_CHECK(same(bin(NL_BIN_MOD, -5.5, 2.0), 0.5));
  NL_CHECK(same(bin(NL_BIN_MOD, -5.5, -2.0), -1.5));
  NL_CHECK(same(bin(NL_BIN_MOD, -0.5, -1.0), -0.5));
  NL_CHECK(same(bin(NL_BIN_MOD, -1.0, INFINITY), INFINITY));
  NL_CHECK(same(bin(NL_BIN_MOD, 1.0, INFINITY), 1.0));
  NL_CHECK(isnan(bin(NL_BIN_MOD, 1.0, 0.0)));
  NL_CHECK(same(bin(NL_BIN_MOD, 1.0, 0.1), 0.09999999999999995));
  NL_CHECK(same(bin(NL_BIN_FLOORDIV, 1.0, 0.1), 10.0));
  NL_CHECK(same(bin(NL_BIN_FLOORDIV, -7.0, 2.0), -4.0));
  NL_CHECK(same(bin(NL_BIN_FLOORDIV, 1.0, 0.0), INFINITY));
  NL_CHECK(same(bin(NL_BIN_FLOORDIV, -0.0, 5.0), -0.0));
  NL_CHECK_I64(ibin(NL_BIN_FLOORDIV, -7, 2), ==, -4);
  NL_CHECK_I64(ibin(NL_BIN_FLOORDIV, 7, -2), ==, -4);
  NL_CHECK_I64(ibin(NL_BIN_MOD, -7, 2), ==, 1);
  NL_CHECK_I64(ibin(NL_BIN_MOD, 7, -2), ==, -1);
  NL_CHECK_I64(ibin(NL_BIN_FLOORDIV, INT64_MIN, -1), ==, INT64_MIN);
  NL_CHECK_I64(ibin(NL_BIN_MOD, INT64_MIN, -1), ==, 0);
  NL_CHECK_I64(ibin(NL_BIN_MOD, INT64_MIN, INT64_MAX), ==, INT64_MAX - 1);
  NL_CHECK_I64(ibin(NL_BIN_ADD, INT64_MAX, 1), ==, INT64_MIN);
  NL_CHECK_I64(ibin(NL_BIN_MUL, INT64_MAX, INT64_MAX), ==, 1);
  NL_CHECK_I64(ibin(NL_BIN_MUL, INT64_C(4294967297), 4294967297), ==,
               INT64_C(8589934593));
}

static void testNumPy(void) {
  /* sign of complex values, numpy.sign of NumPy 2.5; finite values whose
     absolute value overflows give (0, +-1) there */
  static const double S[][4] = {
    {3, 4, 0.6, 0.8}, {-3, 4, -0.6, 0.8}, {0, 0, 0, 0}, {-0.0, 0, 0, 0},
    {0, -2, 0, -1}, {-5, 0, -1, 0}, {INFINITY, 1, 1, 0},
    {-INFINITY, -7, -1, 0}, {2, -INFINITY, 0, -1}, {1, INFINITY, 0, 1},
    {INFINITY, NAN, 1, 0}, {INFINITY, INFINITY, NAN, NAN},
    {NAN, 1, NAN, NAN}, {1, NAN, NAN, NAN}, {NAN, NAN, NAN, NAN},
    {1e-310, 0, 1, 0},
    {1.2e308, 1.6e308, 0.6, 0.8}        /* numlu's own */
  };
  int i;
  for (i = 0; i < (int)(sizeof S / sizeof S[0]); i++) {
    nl_Complex z = nl_complex(S[i][0], S[i][1]), r = {9, 9};
    call(nl_kernUnary[NL_UN_SIGN][Z], NULL, 1, (char *)&r, 16, (char *)&z, 16,
         NULL, 0);
    NL_CHECK_MSG((isnan(S[i][2]) ? isnan(r.re)
                                 : fabs(r.re - S[i][2]) < 1e-15)
                 && (isnan(S[i][3]) ? isnan(r.im)
                                    : fabs(r.im - S[i][3]) < 1e-15),
                 "sign(%g, %g) = (%g, %g)", z.re, z.im, r.re, r.im);
  }
  NL_CHECK(same(un(NL_UN_SIGN, -0.0), 0.0));
  NL_CHECK(isnan(un(NL_UN_SIGN, NAN)));
  NL_CHECK(same(un(NL_UN_ANGLE, -0.0), NL_PI));
  NL_CHECK(same(un(NL_UN_ANGLE, -INFINITY), NL_PI));
  NL_CHECK(same(un(NL_UN_RINT, 2.5), 2.0));
  NL_CHECK(same(un(NL_UN_RINT, -0.5), -0.0));
  NL_CHECK(same(un(NL_UN_ROUND, 2.5), 3.0));            /* MATLAB, C */
  NL_CHECK(same(un(NL_UN_ROUND, -0.5), -1.0));
  NL_CHECK(same(un(NL_UN_ROUND, 0.49999999999999994), 0.0));
  NL_CHECK(same(un(NL_UN_SQRT, 2.0), 1.4142135623730951));
  NL_CHECK(isnan(un(NL_UN_SQRT, -1.0)));
  NL_CHECK(same(un(NL_UN_SQRT, -0.0), -0.0));
  NL_CHECK(isnan(bin(NL_BIN_MINIMUM, NAN, 1.0)));
  NL_CHECK(isnan(bin(NL_BIN_MAXIMUM, 1.0, NAN)));
}

static void testHash(void) {
  printf("hash %016llx\n", (unsigned long long)hashMath);
  NL_CHECK_U64(hashMath, ==, HASH_MATH);
}

/* ---- Through the iterator ----------------------------------------------- */

static double *f64Of(nl_Array *a) {
  return (double *)(void *)nl_arrayData(a);
}

static void testWalk(void) {
  nl_ArrayStore sa, sc, so, sm, st;
  const nl_Array *in[3];
  nl_Iter it;
  int64_t shape[2] = {40, 50}, col[2] = {40, 1}, turned[2] = {50, 40};
  int64_t tr[2], i, j, wrong;
  nl_ScalarCtx sc1;
  double *a, *t, *o, two = 2.0, lo = 10.0, hi = 30.0;
  nl_MemStats before, after;
  nl_memStats(&before);
  NL_CHECK(nl_arrayNew(&sa.a, F, 2, turned, 0, NULL) == NL_OK);
  tr[0] = 50 * 8;
  tr[1] = 8;
  /* T(i, j) = i + 100 j, the transpose of a 50 x 40 array */
  NL_CHECK(nl_arrayView(&st.a, sa.a.buffer, 0, F, 2, shape, tr, 0) == NL_OK);
  NL_CHECK(nl_arrayNew(&sc.a, I, 2, col, 0, NULL) == NL_OK);
  NL_CHECK(nl_arrayNew(&so.a, F, 2, shape, 0, NULL) == NL_OK);
  NL_CHECK(nl_arrayNew(&sm.a, B, 2, shape, 0, NULL) == NL_OK);
  a = f64Of(&sa.a);
  t = a;
  o = f64Of(&so.a);
  for (i = 0; i < 40; i++) {
    ((int64_t *)(void *)nl_arrayData(&sc.a))[i] = i + 1;
    for (j = 0; j < 50; j++)
      t[j + 50 * i] = (double)(i + 100 * j);
  }
  /* T * column: float64 with a stretched int64 input */
  in[0] = &st.a;
  in[1] = &sc.a;
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 2, in, 0, NULL), ==, NL_OK);
  nl_iterRuns(&it, nl_kernBinary[NL_BIN_MUL][F][I], NULL);
  nl_iterFree(&it);
  for (wrong = 0, i = 0; i < 40; i++)
    for (j = 0; j < 50; j++)
      wrong += o[i + 40 * j] != (double)((i + 100 * j) * (i + 1));
  NL_CHECK_I64(wrong, ==, 0);
  /* 2 - T, T - 2 and T in place: the scalar on both sides */
  memset(&sc1, 0, sizeof sc1);
  sc1.run = nl_kernBinary[NL_BIN_SUB][F][F];
  sc1.nin = 2;
  sc1.value[0] = &two;
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
  nl_iterRuns(&it, nl_kernScalar, &sc1);
  for (wrong = 0, i = 0; i < 40; i++)
    for (j = 0; j < 50; j++)
      wrong += o[i + 40 * j] != 2.0 - (double)(i + 100 * j);
  NL_CHECK_I64(wrong, ==, 0);
  sc1.value[0] = NULL;
  sc1.value[1] = &two;
  nl_iterRuns(&it, nl_kernScalar, &sc1);
  nl_iterFree(&it);
  for (wrong = 0, i = 0; i < 40; i++)
    for (j = 0; j < 50; j++)
      wrong += o[i + 40 * j] != (double)(i + 100 * j) - 2.0;
  NL_CHECK_I64(wrong, ==, 0);
  NL_CHECK_I64(nl_iterInit(&it, &st.a, 1, in, 0, NULL), ==, NL_OK);
  NL_CHECK_I64(it.copied, ==, 0);
  nl_iterRuns(&it, nl_kernScalar, &sc1);
  nl_iterFree(&it);
  for (wrong = 0, i = 0; i < 2000; i++)
    wrong += a[i] != o[i / 50 + 40 * (i % 50)];
  NL_CHECK_I64(wrong, ==, 0);
  /* clip with two scalars; where(M, T, 2) with one between arrays */
  sc1.run = nl_kernClip[F][F];
  sc1.nin = 3;
  sc1.value[0] = NULL;
  sc1.value[1] = &lo;
  sc1.value[2] = &hi;
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
  nl_iterRuns(&it, nl_kernScalar, &sc1);
  nl_iterFree(&it);
  for (wrong = 0, i = 0; i < 40; i++)
    for (j = 0; j < 50; j++) {
      double x = (double)(i + 100 * j) - 2.0;
      wrong += o[i + 40 * j] != (x < 10 ? 10 : x > 30 ? 30 : x);
      ((uint8_t *)nl_arrayData(&sm.a))[i + 40 * j] = (i + j) % 3 == 0;
    }
  NL_CHECK_I64(wrong, ==, 0);
  sc1.run = nl_kernWhere[F][F];
  sc1.value[1] = &two;
  sc1.value[2] = NULL;
  in[0] = &sm.a;
  in[1] = &st.a;
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 2, in, 0, NULL), ==, NL_OK);
  nl_iterRuns(&it, nl_kernScalar, &sc1);
  nl_iterFree(&it);
  for (wrong = 0, i = 0; i < 40; i++)
    for (j = 0; j < 50; j++)
      wrong += o[i + 40 * j] != ((i + j) % 3 == 0 ? 2.0
                                 : (double)(i + 100 * j) - 2.0);
  NL_CHECK_I64(wrong, ==, 0);
  /* a zero divisor is found before anything is written */
  {
    nl_ZeroCtx z = {NULL};
    int64_t *c = (int64_t *)(void *)nl_arrayData(&sc.a);
    NL_CHECK_I64(nl_iterInit(&it, &sc.a, 0, in, NL_ITER_NOWRITE, NULL), ==,
                 NL_OK);
    nl_iterRuns(&it, nl_kernZero[I], &z);
    NL_CHECK(z.bad == NULL);
    c[17] = 0;
    nl_iterRuns(&it, nl_kernZero[I], &z);
    NL_CHECK(z.bad == (const char *)&c[17]);
    nl_iterFree(&it);
  }
  nl_arrayRelease(&sa.a);
  nl_arrayRelease(&st.a);
  nl_arrayRelease(&sc.a);
  nl_arrayRelease(&so.a);
  nl_arrayRelease(&sm.a);
  nl_memStats(&after);
  NL_CHECK_I64(after.liveBytes, ==, before.liveBytes);
}

int main(void) {
  NL_RUN(testTables);
  NL_RUN(testUnary);
  NL_RUN(testBinary);
  NL_RUN(testClip);
  NL_RUN(testWhere);
  NL_RUN(testHash);
  NL_RUN(testZero);
  NL_RUN(testLua);
  NL_RUN(testNumPy);
  NL_RUN(testWalk);
  return nlt_finish();
}
