/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_backend_vml.c - the generated VML block functions of the
** elementwise functions (gen-math; design sections 9, 10 and 14, #165,
** #200, #202, #228, #232, #270, #274)
**
** Together with nlkernel.h the tables answer every pair of dtypes that
** section 21 of the API catalog allows, each exactly once: an own kernel
** or a block function. Every block function gives bit for bit what one
** direct call of the VML function on the converted values gives, for the
** edge values and for more elements than a buffer holds, in place too
** (NaN counted as one value). That VML function is the right one: float64
** against the C library within a few units in the last place, complex128
** against values of NumPy 2.5. Through the iterator the results do not
** depend on the layout: transposed, reversed, stretched, one element per
** call. A Lua scalar as base or exponent gives what a full array gives
** (be_vmlScalar), a scalar exponent of pow what vmdPowx gives, whose
** special values are those of vmdPow but for two exponents.
*/

#include "nlport.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "bebase.h"
#include "bemkl.h"
#include "bevml.h"
#include "kernvalues.h"
#include "nlarray.h"
#include "nlkernel.h"
#include "nltest.h"

#define F8 NL_FLOAT64
#define C16 NL_COMPLEX128

/* ---- The functions ------------------------------------------------------- */

typedef void Vmd1(const MKL_INT, const double *, double *, MKL_INT64);
typedef void Vmz1(const MKL_INT, const MKL_Complex16 *, MKL_Complex16 *,
                  MKL_INT64);
typedef double Libm1(double);

/* One input: the direct calls, the C function, a range of its domain, and
   NumPy's results for 0.5 + 0.25 i and -1.5 + 2 i */
typedef struct Fun1 {
  int fn;
  const char *name;
  Vmd1 *vmd;
  Vmz1 *vmz;
  Libm1 *libm;
  double lo, hi;
  double np[4];
} Fun1;

static const Fun1 FUN1[] = {
  {NL_UN_SQRT, "sqrt", NULL, vmzSqrt, NULL, 0, 0,
   {0.7276733451126774, 0.17178037486125622, 0.7071067811865475,
    1.4142135623730951}},
  {NL_UN_EXP, "exp", vmdExp, vmzExp, exp, -700, 700,
   {1.5974665191199127, 0.4079001700783598, -0.09285491028402633,
    0.2028916804701695}},
  {NL_UN_LOG, "log", vmdLn, vmzLn, log, 1e-3, 1e6,
   {-0.5815754049028404, 0.4636476090008061, 0.9162907318741551,
    2.214297435588181}},
  {NL_UN_LOG10, "log10", vmdLog10, vmzLog10, log10, 1e-3, 1e6,
   {-0.25257498915995297, 0.20135959813668655, 0.3979400086720376,
    0.9616571575684681}},
  {NL_UN_LOG2, "log2", vmdLog2, vmzLn, log2, 1e-3, 1e6,
   {-0.8390359525563188, 0.6689021062254881, 1.3219280948873624,
    3.194555929376217}},
  {NL_UN_SIN, "sin", vmdSin, vmzSin, sin, -100, 100,
   {0.494485780933195, 0.22168816414957482, -3.752771340479298,
    0.2565539560904818}},
  {NL_UN_COS, "cos", vmdCos, vmzCos, cos, -100, 100,
   {0.9051501505596068, -0.12110879604381165, 0.26612719531354573,
    3.6177750739401375}},
  {NL_UN_TAN, "tan", vmdTan, vmzTan, tan, -100, 100,
   {0.504500702698564, 0.3124206925025888, -0.0053620609220030565,
    1.036920282100185}},
  {NL_UN_ASIN, "asin", vmdAsin, vmzAsin, asin, -1, 1,
   {0.5016088532755008, 0.28139605624529274, -0.6065115181997549,
    1.6224941488715938}},
  {NL_UN_ACOS, "acos", vmdAcos, vmzAcos, acos, -1, 1,
   {1.0691874735193958, -0.28139605624529274, 2.1773078449946515,
    -1.6224941488715938}},
  {NL_UN_ATAN, "atan", vmdAtan, vmzAtan, atan, -50, 50,
   {0.4842544903299662, 0.20058661813123432, -1.311223269671635,
    0.3104282830771958}},
  {NL_UN_SINH, "sinh", vmdSinh, vmzSinh, sinh, -50, 50,
   {0.504895714387995, 0.2789791283502615, 0.8860929093625314,
    2.139040009980677}},
  {NL_UN_COSH, "cosh", vmdCosh, vmzCosh, cosh, -50, 50,
   {1.0925708047319176, 0.12892104172809826, -0.9789478196465577,
    -1.936148329510507}},
  {NL_UN_TANH, "tanh", vmdTanh, vmzTanh, tanh, -10, 10,
   {0.4854872810241353, 0.19805544995134955, -1.0641443991765371,
    -0.08039101531016819}},
  {NL_UN_ASINH, "asinh", vmdAsinh, vmzAsinh, asinh, -50, 50,
   {0.4926756834207706, 0.2243284526346675, -1.6004100552346137,
    0.8877651461839051}},
  {NL_UN_ACOSH, "acosh", vmdAcosh, vmzAcosh, acosh, 1, 50,
   {0.28139605624529274, 1.0691874735193958, 1.6224941488715938,
    2.1773078449946515}},
  {NL_UN_ATANH, "atanh", vmdAtanh, vmzAtanh, atanh, -1, 1,
   {0.5003700000525311, 0.3143981432077165, -0.22008968066202295,
    1.2452579660726568}},
  {NL_UN_ERF, "erf", vmdErf, NULL, erf, -6, 6, {0}},
  {NL_UN_ERFC, "erfc", vmdErfc, NULL, erfc, -6, 6, {0}},
  {NL_UN_ANGLE, "angle", NULL, NULL, NULL, 0, 0,
   {0.4636476090008061, 0, 2.214297435588181, 0}}
};
#define NFUN1 ((int)(sizeof FUN1 / sizeof FUN1[0]))

/* Two inputs */
static const int FUN2[] = {NL_BIN_POW, NL_BIN_HYPOT, NL_BIN_ATAN2};

/* The direct call of a function of one input on n float64 or complex128
   values */
static void direct1(const Fun1 *f, int d, int64_t n, const char *x,
                    char *r) {
  const MKL_Complex16 *z = (const MKL_Complex16 *)(const void *)x;
  int64_t i;
  if (d == F8)
    f->vmd((MKL_INT)n, (const double *)(const void *)x, (double *)(void *)r,
           BE_VML_MODE);
  else if (f->fn == NL_UN_ANGLE)
    vmzArg((MKL_INT)n, z, (double *)(void *)r, BE_VML_MODE);
  else {
    f->vmz((MKL_INT)n, z, (MKL_Complex16 *)(void *)r, BE_VML_MODE);
    if (f->fn == NL_UN_LOG2)            /* NumPy: ln times log2(e) */
      for (i = 0; i < 2 * n; i++)
        ((double *)(void *)r)[i] *= 1.4426950408889634;
  }
}

static void direct2(int fn, int d, int64_t n, const char *x, const char *y,
                    char *r) {
  if (d == C16)
    vmzPow((MKL_INT)n, (const MKL_Complex16 *)(const void *)x,
           (const MKL_Complex16 *)(const void *)y,
           (MKL_Complex16 *)(void *)r, BE_VML_MODE);
  else
    (fn == NL_BIN_POW ? vmdPow : fn == NL_BIN_HYPOT ? vmdHypot : vmdAtan2)(
      (MKL_INT)n, (const double *)(const void *)x,
      (const double *)(const void *)y, (double *)(void *)r, BE_VML_MODE);
}

/* ---- Values -------------------------------------------------------------- */

static uint64_t rngState = 20261231;

static double rnd(double lo, double hi) {
  uint64_t z = (rngState += 0x9e3779b97f4a7c15u);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
  z ^= z >> 31;
  return lo + (hi - lo) * ((double)(z >> 11) * 0x1p-53);
}

/* More elements than two buffers, no multiple of a vector length */
#define N 2503

/* n elements of dtype d: the edge values, then random ones */
static void fillValues(int d, char *p, int64_t n) {
  char edge[ROOM];
  int64_t es = esOf(d), i, m = values(d, edge);
  for (i = 0; i < n; i++) {
    char *e = p + i * es;
    if (i < m)
      memcpy(e, edge + i * es, (size_t)es);
    else if (kindOf(d) <= NL_KIND_INT)
      putInt(d, e, (int64_t)rnd(d == NL_BOOL ? 0 : -9, d == NL_BOOL ? 2 : 10));
    else if (d == F8) {
      double x = rnd(-9, 9);
      memcpy(e, &x, 8);
    } else
      putComplex(d, e, rnd(-9, 9), rnd(-9, 9));
  }
}

/* n elements of dtype from, computed in rep: written here, not through
   the kernels */
static void widened(int from, const char *p, int rep, char *q, int64_t n) {
  int64_t i;
  for (i = 0; i < n; i++) {
    Value v = readValue(from, p + i * esOf(from));
    double re = realOf(from, v);
    if (rep == F8)
      memcpy(q + 8 * i, &re, 8);
    else
      putComplex(rep, q + 16 * i, re, from == C16 ? v.im : 0.0);
  }
}

static int64_t differing(int d, const char *x, const char *y, int64_t n) {
  int64_t i, wrong = 0;
  for (i = 0; i < n; i++)
    wrong += !sameElement(d, x + i * esOf(d), y + i * esOf(d));
  return wrong;
}

static nl_Complex bufX[N + 1], bufY[N + 1], wideX[N + 1], wideY[N + 1];
static nl_Complex want[N + 1], got[N + 1];

#define CP(a) ((char *)(void *)(a))

/* Calls a block function on x (and y, NULL for one input) */
static void block(nl_IterBlockFn f, void *ctx, int64_t n, void *r, void *x,
                  void *y) {
  char *p[3];
  p[0] = CP(r);
  p[1] = CP(x);
  p[2] = CP(y);
  f(ctx, n, p);
}

/* ---- Tables -------------------------------------------------------------- */

static void testTables(void) {
  int f, a, b, count = 0, i;
  int known[NL_NUNARY] = {0};
  for (i = 0; i < NFUN1; i++)
    known[FUN1[i].fn] = 1;
  for (f = 0; f < NL_NUNARY; f++)
    for (a = 0; a < NL_NDTYPES; a++) {
      int vml = be_vmlUnary[f][a] != NULL, own = nl_kernUnary[f][a] != NULL;
      count += vml;
      NL_CHECK_MSG(vml + own == (nl_kernUnaryResult[f][a] != NL_NOTYPE),
                   "unary %d, %s: own %d, VML %d", f, nl_dtype(a)->name, own,
                   vml);
      NL_CHECK(!vml || known[f]);
    }
  for (f = 0; f < NL_NBINARY; f++)
    for (a = 0; a < NL_NDTYPES; a++)
      for (b = 0; b < NL_NDTYPES; b++) {
        int vml = be_vmlBinary[f][a][b] != NULL;
        int own = nl_kernBinary[f][a][b] != NULL;
        count += vml;
        if (nl_kernBinaryResult[f][a][b] != NL_NOTYPE)
          NL_CHECK_MSG(vml + own == 1, "binary %d, %s, %s: own %d, VML %d",
                       f, nl_dtype(a)->name, nl_dtype(b)->name, own, vml);
        else
          NL_CHECK(!vml);
      }
  /* a scalar exponent: float64 for the real dtypes, complex128 for all
     (an integer exponent is converted by the caller) */
  for (a = 0; a < NL_NDTYPES; a++)
    for (b = 0; b < NL_NDTYPES; b++) {
      int has = be_vmlPowx[a][b] != NULL;
      int real = a == NL_BOOL || a == NL_INT64 || a == F8;
      count += has;
      NL_CHECK_MSG(has == ((b == F8 && real)
                           || (b == C16 && (real || a == C16))),
                   "powx %s, %s", nl_dtype(a)->name, nl_dtype(b)->name);
    }
  NL_CHECK_I64(be_vmlCount, ==, count);
  printf("%d block functions\n", count);
}

/* ---- One contiguous call ------------------------------------------------- */

static void testUnary(void) {
  int i, a;
  for (i = 0; i < NFUN1; i++)
    for (a = 0; a < NL_NDTYPES; a++) {
      const Fun1 *f = &FUN1[i];
      nl_IterBlockFn fn = be_vmlUnary[f->fn][a];
      int rep = a == C16 ? C16 : F8, res = nl_kernUnaryResult[f->fn][a];
      int64_t k, wrong;
      if (fn == NULL)
        continue;
      fillValues(a, CP(bufX), N);
      widened(a, CP(bufX), rep, CP(wideX), N);
      direct1(f, rep, N, CP(wideX), CP(want));
      sentinel(CP(got), sizeof got);
      block(fn, NULL, N, got, bufX, NULL);
      wrong = differing(res, CP(got), CP(want), N);
      NL_CHECK_MSG(wrong == 0, "%s(%s): %lld elements differ", f->name,
                   nl_dtype(a)->name, (long long)wrong);
      NL_CHECK(isSentinel(CP(got) + N * esOf(res), esOf(res)));
      /* one element per call */
      for (k = 0, wrong = 0; k < N; k += 7) {
        block(fn, NULL, 1, got, CP(bufX) + k * esOf(a), NULL);
        wrong += !sameElement(res, CP(got), CP(want) + k * esOf(res));
      }
      NL_CHECK_MSG(wrong == 0, "%s(%s): %lld single calls differ", f->name,
                   nl_dtype(a)->name, (long long)wrong);
      /* in place, also int64 values under a float64 result */
      if (esOf(a) == esOf(res)) {
        block(fn, NULL, N, bufX, bufX, NULL);
        NL_CHECK_MSG(differing(res, CP(bufX), CP(want), N) == 0,
                     "%s(%s): in place", f->name, nl_dtype(a)->name);
      }
    }
}

static void testBinary(void) {
  int i, a, b, pairs = 0;
  for (i = 0; i < 3; i++)
    for (a = 0; a < NL_NDTYPES; a++)
      for (b = 0; b < NL_NDTYPES; b++) {
        int f = FUN2[i], res = nl_kernBinaryResult[f][a][b];
        nl_IterBlockFn fn = be_vmlBinary[f][a][b];
        int64_t k, wrong;
        char name[64];
        if (fn == NULL)
          continue;
        pairs++;
        snprintf(name, sizeof name, "%s(%s, %s)",
                 i == 0 ? "pow" : i == 1 ? "hypot" : "atan2",
                 nl_dtype(a)->name, nl_dtype(b)->name);
        fillValues(a, CP(bufX), N);
        fillValues(b, CP(bufY), N);
        /* turn b by 17 elements, so that the edge values meet others */
        memcpy(got, bufY, (size_t)(17 * esOf(b)));
        memmove(bufY, CP(bufY) + 17 * esOf(b), (size_t)((N - 17) * esOf(b)));
        memcpy(CP(bufY) + (N - 17) * esOf(b), got, (size_t)(17 * esOf(b)));
        widened(a, CP(bufX), res, CP(wideX), N);
        widened(b, CP(bufY), res, CP(wideY), N);
        direct2(f, res, N, CP(wideX), CP(wideY), CP(want));
        sentinel(CP(got), sizeof got);
        block(fn, NULL, N, got, bufX, bufY);
        wrong = differing(res, CP(got), CP(want), N);
        NL_CHECK_MSG(wrong == 0, "%s: %lld elements differ", name,
                     (long long)wrong);
        NL_CHECK(isSentinel(CP(got) + N * esOf(res), esOf(res)));
        for (k = 0, wrong = 0; k < N; k += 11) {
          block(fn, NULL, 1, got, CP(bufX) + k * esOf(a),
                CP(bufY) + k * esOf(b));
          wrong += !sameElement(res, CP(got), CP(want) + k * esOf(res));
        }
        NL_CHECK_MSG(wrong == 0, "%s: %lld single calls differ", name,
                     (long long)wrong);
        /* in place of each input of the result's size */
        if (esOf(a) == esOf(res)) {
          memcpy(got, bufX, (size_t)(N * esOf(a)));
          block(fn, NULL, N, got, got, bufY);
          NL_CHECK_MSG(differing(res, CP(got), CP(want), N) == 0,
                       "%s: in place of the first", name);
        }
        if (esOf(b) == esOf(res)) {
          memcpy(got, bufY, (size_t)(N * esOf(b)));
          block(fn, NULL, N, got, bufX, got);
          NL_CHECK_MSG(differing(res, CP(got), CP(want), N) == 0,
                       "%s: in place of the second", name);
        }
      }
  NL_CHECK_I64(pairs, ==, 16 + 9 + 9);
}

/* ---- The right functions ------------------------------------------------- */

/* |x - y| in units of the last place of y */
static double ulps(double x, double y) {
  if (x == y)
    return 0;
  return fabs(x - y) / (nextafter(fabs(y), INFINITY) - fabs(y));
}

static void testReal(void) {
  double x[500], y[500], r[500], worst;
  int i, k;
  for (i = 0; i < NFUN1; i++) {
    const Fun1 *f = &FUN1[i];
    if (f->libm == NULL)
      continue;
    for (k = 0; k < 500; k++)
      x[k] = rnd(f->lo, f->hi);
    block(be_vmlUnary[f->fn][F8], NULL, 500, r, x, NULL);
    for (worst = 0, k = 0; k < 500; k++)
      worst = fmax(worst, ulps(r[k], f->libm(x[k])));
    /* VML is within 1 of the exact value, a C library may be farther
       away; another function would be off by far more */
    NL_CHECK_MSG(worst <= 16, "%s: %.2f ulp from the C library", f->name,
                 worst);
  }
  for (i = 0; i < 3; i++) {
    for (k = 0; k < 500; k++) {
      x[k] = rnd(i == 0 ? 0 : -20, 20);
      y[k] = rnd(-20, 20);
    }
    block(be_vmlBinary[FUN2[i]][F8][F8], NULL, 500, r, x, y);
    for (worst = 0, k = 0; k < 500; k++)
      worst = fmax(worst, ulps(r[k], i == 0 ? pow(x[k], y[k])
                                     : i == 1 ? hypot(x[k], y[k])
                                              : atan2(x[k], y[k])));
    NL_CHECK_MSG(worst <= 16, "function %d of two: %.2f ulp", i, worst);
  }
}

static int nearComplex(nl_Complex r, double re, double im) {
  double m = hypot(re, im);
  return hypot(r.re - re, r.im - im) <= 1e-15 * m;
}

static void testComplex(void) {
  nl_Complex z[2] = {{0.5, 0.25}, {-1.5, 2.0}}, r[2], w = {2.5, 0};
  double angle[2], two = 2.0;
  int i;
  for (i = 0; i < NFUN1; i++) {
    const Fun1 *f = &FUN1[i];
    if (be_vmlUnary[f->fn][C16] == NULL)
      continue;
    block(be_vmlUnary[f->fn][C16], NULL, 2, r, z, NULL);
    if (f->fn == NL_UN_ANGLE) {
      memcpy(angle, r, sizeof angle);
      r[0] = nl_complex(angle[0], 0);
      r[1] = nl_complex(angle[1], 0);
    }
    NL_CHECK_MSG(nearComplex(r[0], f->np[0], f->np[1])
                 && nearComplex(r[1], f->np[2], f->np[3]),
                 "%s: (%.17g, %.17g), (%.17g, %.17g)", f->name, r[0].re,
                 r[0].im, r[1].re, r[1].im);
  }
  block(be_vmlBinary[NL_BIN_POW][C16][C16], NULL, 1, r, &z[0], &z[1]);
  NL_CHECK(nearComplex(r[0], -0.268695304209407, -0.9076114875041537));
  block(be_vmlBinary[NL_BIN_POW][F8][C16], NULL, 1, r, &two, &z[0]);
  NL_CHECK(nearComplex(r[0], 1.3930334183655622, 0.24383989689293284));
  block(be_vmlPowx[C16][C16], &w, 1, r, &z[0], NULL);
  NL_CHECK(nearComplex(r[0], 0.09349365849331298, 0.21412715656465486));
}

/* ---- Lua scalars --------------------------------------------------------- */

static void testScalar(void) {
  static const double EXPS[] = {3.0, -1.0, 0.1, 2.5, 0.0, NAN};
  int a, b, i, at, e;
  /* the exponent through the context: vmdPowx and vmzPowx */
  for (a = 0; a < NL_NDTYPES; a++)
    for (b = 0; b < NL_NDTYPES; b++)
      for (e = 0; e < 6 && be_vmlPowx[a][b] != NULL; e++) {
        nl_Complex w = nl_complex(EXPS[e], b == C16 ? 0.5 * e : 0.0);
        MKL_Complex16 mw;
        fillValues(a, CP(bufX), N);
        widened(a, CP(bufX), b, CP(wideX), N);
        mw.real = w.re;
        mw.imag = w.im;
        if (b == F8)
          vmdPowx(N, (const double *)(void *)wideX, w.re,
                  (double *)(void *)want, BE_VML_MODE);
        else
          vmzPowx(N, (const MKL_Complex16 *)(void *)wideX, mw,
                  (MKL_Complex16 *)(void *)want, BE_VML_MODE);
        block(be_vmlPowx[a][b], &w, N, got, bufX, NULL);
        NL_CHECK_MSG(differing(b, CP(got), CP(want), N) == 0,
                     "powx(%s, %s %g)", nl_dtype(a)->name, nl_dtype(b)->name,
                     w.re);
      }
  /* a scalar on either side as a full array of it */
  for (i = 0; i < 3; i++)
    for (a = 0; a < NL_NDTYPES; a++)
      for (b = 0; b < NL_NDTYPES; b++)
        for (at = 1; at <= 2; at++) {
          be_ScalarCtx c;
          nl_IterBlockFn fn = be_vmlBinary[FUN2[i]][a][b];
          int res = nl_kernBinaryResult[FUN2[i]][a][b], v;
          if (fn == NULL)
            continue;
          c.fn = FUN2[i];
          c.at = at;
          c.dtype = at == 1 ? a : b;
          c.other = at == 1 ? b : a;
          fillValues(c.other, CP(bufX), N);
          fillValues(c.dtype, CP(wideX), N);
          for (v = 1; v < N; v += 499) {
            int64_t es = esOf(c.dtype), k;
            for (k = 0; k < N; k++)
              memcpy(CP(bufY) + k * es, CP(wideX) + v * es, (size_t)es);
            c.value = CP(wideX) + v * es;
            block(fn, NULL, N, want, at == 1 ? bufY : bufX,
                  at == 1 ? bufX : bufY);
            sentinel(CP(got), sizeof got);
            block(be_vmlScalar, &c, N, got, bufX, NULL);
            NL_CHECK_MSG(differing(res, CP(got), CP(want), N) == 0
                         && isSentinel(CP(got) + N * esOf(res), esOf(res)),
                         "function %d of two, %s %s, scalar %d", i,
                         nl_dtype(a)->name, nl_dtype(b)->name, at);
          }
        }
}

/* The special values of vmdPowx are those of vmdPow for every exponent but
   the ones that be_vmlPowxAvoid names, and 0.5, which the caller computes
   as sqrt (known defect M6); so a new oneMKL that takes a square root for
   further exponents is noticed */
static void testPowxSpecial(void) {
  static const double X[] = {0.0, -0.0, INFINITY, -INFINITY, NAN, 1.0, -1.0,
                             4.0, -4.0, 5e-324, 1e300, -1e300};
  enum { NX = sizeof X / sizeof X[0] };
  double e, r[NX], w[NX], y[NX];
  int k, d, i;
  NL_CHECK(be_vmlPowxAvoid(-0.5) && be_vmlPowxAvoid(1.5));
  NL_CHECK(!be_vmlPowxAvoid(-1.5) && !be_vmlPowxAvoid(3.0)
           && !be_vmlPowxAvoid(NAN));
  for (d = 12; d >= 10; d -= 2)
    for (k = -300; k <= 300; k++) {
      e = (double)k / d;
      if (e == 0.5 || be_vmlPowxAvoid(e))
        continue;
      for (i = 0; i < NX; i++)
        y[i] = e;
      vmdPowx(NX, X, e, r, BE_VML_MODE);
      vmdPow(NX, X, y, w, BE_VML_MODE);
      for (i = 0; i < NX; i++)
        NL_CHECK_MSG(sameElement(F8, CP(&r[i]), CP(&w[i]))
                     || (isfinite(w[i]) && w[i] != 0
                         && ulps(r[i], w[i]) <= 2),
                     "%g ^ %.17g: vmdPowx %g, vmdPow %g", X[i], e, r[i],
                     w[i]);
    }
}

/* ---- Through the iterator -------------------------------------------------
** 41 x 61 elements: the result column-major, transposed or reversed, the
** inputs as they are, transposed, with gaps, or stretched along an axis */

#define NR 41
#define NC 61

/* An operand of dtype d on buffer room elements; kind selects the layout.
   Returns 0 on failure. */
static int operand(nl_Array *v, int d, int kind) {
  nl_Buffer *buf;
  int64_t es = esOf(d), n[2] = {NR, NC}, s[2], off = 0;
  int ok;
  s[0] = es;
  s[1] = NR * es;
  switch (kind) {
  case 1: s[0] = NC * es; s[1] = es; break;               /* transposed */
  case 2: s[0] = 2 * es; s[1] = 2 * NR * es; break;       /* gaps */
  case 3: s[0] = -es; off = (NR - 1) * es; break;         /* reversed */
  case 4: n[0] = 1; s[1] = es; break;                     /* one row */
  case 5: n[1] = 1; break;                                /* one column */
  default: break;
  }
  if (nl_bufferNew((size_t)(2 * NR * NC * es), 0, NULL, &buf) != NL_OK)
    return 0;
  ok = nl_arrayView(v, buf, off, d, 2, n, s, 0) == NL_OK;
  nl_bufferRelease(buf);
  return ok;
}

static char *at(const nl_Array *a, int64_t i, int64_t j) {
  const int64_t *n = nl_arrayShape(a), *s = nl_arrayStrides(a);
  return nl_arrayData(a) + (n[0] > 1 ? i * s[0] : 0)
         + (n[1] > 1 ? j * s[1] : 0);
}

/* Runs fn on operands in the layouts ko (result), kx, ky (-1: no second
   input) against one contiguous call */
static void walk(const char *what, nl_IterBlockFn fn, int dx, int dy, int res,
                 int ko, int kx, int ky) {
  nl_ArrayStore so, sx, sy;
  const nl_Array *in[2];
  nl_Iter it;
  int64_t i, j, k, wrong = 0;
  int nin = ky < 0 ? 1 : 2;
  if (!operand(&so.a, res, ko) || !operand(&sx.a, dx, kx)
      || !operand(&sy.a, dy, ky < 0 ? 0 : ky)) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  fillValues(dx, sx.a.buffer->data, 2 * NR * NC);
  fillValues(dy, sy.a.buffer->data, 2 * NR * NC);
  for (k = 0, j = 0; j < NC; j++)
    for (i = 0; i < NR; i++, k++) {
      memcpy(CP(bufX) + k * esOf(dx), at(&sx.a, i, j), (size_t)esOf(dx));
      memcpy(CP(bufY) + k * esOf(dy), at(&sy.a, i, j), (size_t)esOf(dy));
    }
  block(fn, NULL, NR * NC, want, bufX, bufY);
  in[0] = &sx.a;
  in[1] = &sy.a;
  NL_CHECK_I64(nl_iterInit(&it, &so.a, nin, in, NL_ITER_BLOCKS, NULL), ==,
               NL_OK);
  NL_CHECK_I64(be_vmlRun(&it, fn, NULL), ==, NL_OK);
  nl_iterFree(&it);
  for (k = 0, j = 0; j < NC; j++)
    for (i = 0; i < NR; i++, k++)
      wrong += !sameElement(res, at(&so.a, i, j), CP(want) + k * esOf(res));
  NL_CHECK_MSG(wrong == 0, "%s(%s, %s), layouts %d %d %d: %lld differ", what,
               nl_dtype(dx)->name, nl_dtype(dy)->name, ko, kx, ky,
               (long long)wrong);
  nl_arrayRelease(&so.a);
  nl_arrayRelease(&sx.a);
  nl_arrayRelease(&sy.a);
}

static void testLayouts(void) {
  static const int L[][3] = {
    {0, 0, 0}, {0, 1, 0}, {1, 0, 2}, {3, 3, 1}, {2, 4, 5}, {0, 5, 1},
    {0, 3, 4}
  };
  int i, a, b, l;
  NL_CHECK(NR * NC <= N);
  for (l = 0; l < (int)(sizeof L / sizeof L[0]); l++) {
    for (i = 0; i < NFUN1; i++)
      for (a = 0; a < NL_NDTYPES; a++)
        if (be_vmlUnary[FUN1[i].fn][a] != NULL)
          walk(FUN1[i].name, be_vmlUnary[FUN1[i].fn][a], a, F8,
               nl_kernUnaryResult[FUN1[i].fn][a], L[l][0], L[l][1], -1);
    for (i = 0; i < 3; i++)
      for (a = 0; a < NL_NDTYPES; a++)
        for (b = 0; b < NL_NDTYPES; b++)
          if (be_vmlBinary[FUN2[i]][a][b] != NULL)
            walk("function of two", be_vmlBinary[FUN2[i]][a][b], a, b,
                 nl_kernBinaryResult[FUN2[i]][a][b], L[l][0], L[l][1],
                 L[l][2]);
  }
}

int main(void) {
  NL_CHECK_I64(be_init(NULL), ==, NL_OK);
  NL_RUN(testTables);
  NL_RUN(testUnary);
  NL_RUN(testBinary);
  NL_RUN(testReal);
  NL_RUN(testComplex);
  NL_RUN(testScalar);
  NL_RUN(testPowxSpecial);
  NL_RUN(testLayouts);
  return nlt_finish();
}
