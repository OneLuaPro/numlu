/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_backend_lapack.c - the workspace of LAPACK and the LAPACK routines of
** the backend (be-mkl, lapack-solve; design section 10, #59, #68, #113,
** #115, #291, #293; G121, G123)
**
** - Every routine on matrices made from factors with small entries and
**   powers of two on the diagonal, whose results are known, pivots and info
**   too, in random lengths (also 0), leading dimensions and numbers of
**   right-hand sides. Around and between the elements lies a filler, which
**   must stay, and a triangle that a routine must not read holds NaN.
** - Singular and not positive definite matrices, wrong pivots, failed
**   allocations and everything the routines refuse: what must not be
**   written then is unchanged.
** - The way of belapack.h for routines that come later, with two and three
**   workspaces.
*/

#include "nlport.h"

#include <float.h>
#include <math.h>

#include "bebase.h"
#include "beblas.h"
#include "belapack.h"
#include "bemkl.h"
#include "blasviews.h"
#include "nldtype.h"
#include "nltest.h"

/* ---- The workspace ------------------------------------------------------- */

static void countCall(void *ud) {
  (*(int *)ud)++;
}

#if defined(NL_TEST_HOOKS)
/* Lets the second attempt fail as well */
static void failAgain(void *ud) {
  countCall(ud);
  nl_testFailAlloc(1);
}
#endif

static void testWork(void) {
  be_Work w;
  int calls = 0, ok;
  nl_LowMemory low;
  nl_MemStats before, during, after;
  low.fn = countCall;
  low.ud = &calls;
  NL_CHECK_I64(be_workQuery(4160.0), ==, 4160);
  NL_CHECK_I64(be_workQuery(4160.25), ==, 4161);
  NL_CHECK_I64(be_workQuery(0x1p53), ==, (int64_t)1 << 53);
  NL_CHECK_I64(be_workQuery(0.0), ==, 1);
  NL_CHECK_I64(be_workQuery(-3.0), ==, 1);
  NL_CHECK_I64(be_workQuery(0x1p63), ==, INT64_MAX);
  NL_CHECK_I64(be_workQuery(INFINITY), ==, INT64_MAX);
  NL_CHECK_I64(be_workQuery(NAN), ==, INT64_MAX);

  nl_memStats(&before);
  NL_CHECK_I64(be_workAlloc(&w, NL_COMPLEX128, 100, 7, 3, &low), ==, NL_OK);
  nl_memStats(&during);
  /* 1600, 56 and 24 bytes, each rounded up to 64 */
  NL_CHECK_I64(during.liveBytes - before.liveBytes, ==, 1600 + 64 + 64);
  NL_CHECK(w.lwork == 100 && w.lrwork == 7 && w.liwork == 3);
  ok = (uintptr_t)w.work % NL_ALIGN == 0 && (uintptr_t)w.rwork % NL_ALIGN == 0
    && (uintptr_t)w.iwork % NL_ALIGN == 0;
  NL_CHECK(ok);
  /* the parts do not overlap (ASan sees the end of the block) */
  memset(w.work, 1, 1600);
  memset(w.rwork, 2, 56);
  memset(w.iwork, 3, 24);
  NL_CHECK(((char *)w.work)[1599] == 1 && ((char *)w.rwork)[0] == 2
           && ((char *)w.rwork)[55] == 2);
  be_workFree(&w);
  NL_CHECK(w.work == NULL && w.block == NULL && w.lwork == 0);
  be_workFree(&w);
  nl_memStats(&after);
  NL_CHECK_I64(after.liveBytes, ==, before.liveBytes);

  /* a part that the routine does not have */
  NL_CHECK_I64(be_workAlloc(&w, NL_FLOAT64, 0, -1, 0, NULL), ==, NL_OK);
  NL_CHECK(w.lwork == 1 && w.lrwork == 1 && w.liwork == 1);
  NL_CHECK(w.work != NULL && w.rwork != NULL && w.iwork != NULL);
  be_workFree(&w);

  /* sizes that no block can have, and no dtype */
  NL_CHECK_I64(be_workAlloc(&w, NL_FLOAT64, INT64_MAX, 1, 1, &low), ==,
               NL_ENOMEM);
  NL_CHECK_I64(be_workAlloc(&w, NL_FLOAT64, 1, INT64_MAX / 4, 1, &low), ==,
               NL_ENOMEM);
  NL_CHECK_I64(be_workAlloc(&w, NL_FLOAT64, (int64_t)1 << 60,
                            (int64_t)1 << 60, 1, &low), ==, NL_ENOMEM);
  NL_CHECK(w.block == NULL && w.work == NULL);
  be_workFree(&w);
  NL_CHECK_I64(be_workAlloc(&w, 99, 1, 1, 1, &low), ==, NL_EINVAL);
  be_workFree(&w);

  /* an allocation that fails calls lowMemory and tries again */
#if defined(NL_TEST_HOOKS)
  calls = 0;
  nl_testFailAlloc(1);
  NL_CHECK_I64(be_workAlloc(&w, NL_FLOAT64, 10, 1, 1, &low), ==, NL_OK);
  NL_CHECK_I64(calls, ==, 1);
  be_workFree(&w);
  low.fn = failAgain;
  nl_testFailAlloc(1);
  NL_CHECK_I64(be_workAlloc(&w, NL_FLOAT64, 10, 1, 1, &low), ==, NL_ENOMEM);
  nl_testFailAlloc(0);
  NL_CHECK_I64(calls, ==, 2);
  NL_CHECK(w.block == NULL && w.work == NULL);
  be_workFree(&w);
#endif
  nl_memStats(&after);
  NL_CHECK_I64(after.liveBytes, ==, before.liveBytes);
}

/* ---- Matrices with known factors ----------------------------------------- */

#define ROUNDS 400

/* A number with the magnitude 1, 2 or 4, for complex128 also on the
   imaginary axis, so that divisions by it are exact */
static nl_Complex power(int dtype) {
  const double v = (double)((int64_t)1 << rnd(0, 2)) * (rnd(0, 1) ? 1 : -1);
  return dtype == NL_COMPLEX128 && rnd(0, 1) ? cz(0.0, v) : cz(v, 0.0);
}

/* 0, 1/4 or -1/4 in each part: below every pivot, so that partial pivoting
   has no choice */
static nl_Complex quarter(int dtype) {
  const double re = (double)rnd(-1, 1) / 4, im = (double)rnd(-1, 1) / 4;
  return dtype == NL_COMPLEX128 ? cz(re, im) : cz(re, 0.0);
}

static int64_t rows(const nl_Array *a) {
  return nl_arrayShape(a)[0];
}

static nl_Array *vector1(int dtype, int64_t n) {
  return view(dtype, 1, n, 1, 1, 0);
}

static int64_t *pivot(const nl_Array *ipiv, int64_t k) {
  return (int64_t *)(void *)at(ipiv, k, 0);
}

/* The factors L and U in one matrix. zero >= 0: U(zero, zero) is 0; then no
   row below can be the pivot, and L has zeros in that column. */
static nl_Array *factors(int dtype, int64_t m, int64_t n, int64_t zero) {
  nl_Array *lu = matrix(dtype, m, n);
  int64_t i, j;
  for (j = 0; j < n; j++)
    for (i = j; i < m; i++)
      put(lu, i, j, j == zero ? cz(0.0, 0.0)
          : i == j ? power(dtype) : quarter(dtype));
  return lu;
}

/* a := P L U with the factors lu and the pivots ipiv, which are chosen here:
   row k is exchanged with one at or below it; row zero with itself */
static void multiply(const nl_Array *a, const nl_Array *lu,
                     const nl_Array *ipiv, int64_t zero) {
  const int64_t m = rows(lu), n = columns(lu), min = m < n ? m : n;
  int64_t i, j, k;
  for (j = 0; j < n; j++)
    for (i = 0; i < m; i++) {
      nl_Complex sum = cz(0.0, 0.0);
      for (k = 0; k <= j && k <= i; k++)
        sum = mulAdd(k == i ? cz(1.0, 0.0) : get(lu, i, k), get(lu, k, j),
                     sum);
      put(a, i, j, sum);
    }
  for (k = min - 1; k >= 0; k--) {
    const int64_t p = k == zero ? k : rnd(k, m - 1);
    *pivot(ipiv, k) = p + 1;
    for (j = 0; j < n; j++) {
      const nl_Complex z = get(a, k, j);
      put(a, k, j, get(a, p, j));
      put(a, p, j, z);
    }
  }
}

/* A right-hand side array of n rows: a matrix, or sometimes 1-D */
static nl_Array *sides(int dtype, int64_t n) {
  return filled(rnd(0, 3) == 0 ? vector1(dtype, n)
                : matrix(dtype, n, rnd(0, 3)));
}

/* b := op(a) x, where b has the solution x; the snapshot of b as it was is
   what a solver has to restore. element gives a(i, j). */
typedef nl_Complex (*Element)(const nl_Array *a, int64_t i, int64_t j);

static char *rightSide(const nl_Array *a, int op, Element element,
                       const nl_Array *b) {
  const int64_t n = rows(b);
  char *snap = snapshot(b);
  nl_Array *x = vector1(b->dtype, n);
  int64_t i, j, c;
  for (c = 0; c < columns(b); c++) {
    for (i = 0; i < n; i++)
      put(x, i, 0, get(b, i, c));
    for (i = 0; i < n; i++) {
      nl_Complex sum = cz(0.0, 0.0);
      for (j = 0; j < n; j++)
        sum = mulAdd(op == BE_NOTRANS ? element(a, i, j)
                     : conjIf(op == BE_CONJTRANS, element(a, j, i)),
                     get(x, j, 0), sum);
      put(b, i, c, sum);
    }
  }
  drop(x);
  return snap;
}

/* As same(), but numbers may differ by a rounding error: the results are
   exact in theory, but MKL may choose its way. Frees the snapshot. */
static int nearly(const nl_Array *a, char *snap) {
  size_t k;
  int ok = 1;
  for (k = 0; k < a->buffer->size; k += 8) {
    double x, y;
    memcpy(&x, a->buffer->data + k, 8);
    memcpy(&y, snap + k, 8);
    if (!(fabs(x - y) <= 1e-9 || (x != x && y != y)))
      ok = 0;
  }
  free(snap);
  return ok;
}

/* ---- getrf, gesv, getrs, getri ------------------------------------------- */

static void testGetrf(void) {
  int round;
  for (round = 0; round < ROUNDS; round++) {
    const int dtype = DTYPES[round % 2];
    const int64_t m = rnd(0, 7), n = rnd(0, 7), min = m < n ? m : n;
    const int64_t zero = round % 4 == 3 && min > 0 ? rnd(0, min - 1) : -1;
    nl_Array *lu = factors(dtype, m, n, zero), *a = matrix(dtype, m, n);
    nl_Array *want = vector1(NL_INT64, min), *ipiv = vector1(NL_INT64, min);
    int64_t i, j, info = -99;
    char *snap;
    multiply(a, lu, want, zero);
    snap = snapshot(a);
    for (j = 0; j < n; j++)
      for (i = 0; i < m; i++)
        expect(snap, a, i, j, get(lu, i, j));
    NL_CHECK_I64(be_getrf(a, ipiv, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, zero + 1);
    NL_CHECK_MSG(nearly(a, snap), "factors %d x %d", (int)m, (int)n);
    NL_CHECK_MSG(same(ipiv, snapshot(want)), "pivots %d x %d", (int)m,
                 (int)n);
    drop(lu);
    drop(a);
    drop(want);
    drop(ipiv);
  }
}

static void testGesv(void) {
  int round;
  for (round = 0; round < ROUNDS; round++) {
    const int dtype = DTYPES[round % 2];
    const int64_t n = rnd(0, 6);
    const int64_t zero = round % 4 == 3 && n > 0 ? rnd(0, n - 1) : -1;
    nl_Array *lu = factors(dtype, n, n, zero), *a = matrix(dtype, n, n);
    nl_Array *want = vector1(NL_INT64, n), *ipiv = vector1(NL_INT64, n);
    nl_Array *b = sides(dtype, n);
    int64_t i, j, info = -99;
    char *snap, *solution;
    multiply(a, lu, want, zero);
    solution = rightSide(a, BE_NOTRANS, get, b);
    if (zero >= 0) {                            /* b stays as it is */
      free(solution);
      solution = snapshot(b);
    }
    snap = snapshot(a);
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++)
        expect(snap, a, i, j, get(lu, i, j));
    NL_CHECK_I64(be_gesv(a, ipiv, b, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, zero + 1);
    NL_CHECK_MSG(nearly(a, snap), "factors n %d", (int)n);
    NL_CHECK_MSG(same(ipiv, snapshot(want)), "pivots n %d", (int)n);
    NL_CHECK_MSG(zero < 0 ? nearly(b, solution) : same(b, solution),
                 "solution n %d", (int)n);
    drop(lu);
    drop(a);
    drop(want);
    drop(ipiv);
    drop(b);
  }
}

static void testGetrs(void) {
  int round;
  for (round = 0; round < ROUNDS; round++) {
    const int dtype = DTYPES[round % 2], op = OPS[rnd(0, 2)];
    const int64_t n = rnd(0, 6);
    nl_Array *lu = factors(dtype, n, n, -1), *a = matrix(dtype, n, n);
    nl_Array *ipiv = vector1(NL_INT64, n), *b = sides(dtype, n);
    int64_t info = -99;
    nl_BadIndex bad = {-5, -5};
    char *solution, *keep = snapshot(lu), *pivots;
    multiply(a, lu, ipiv, -1);
    solution = rightSide(a, op, get, b);
    pivots = snapshot(ipiv);
    NL_CHECK_I64(be_getrs(op, lu, ipiv, b, NULL, &info, &bad), ==, NL_OK);
    NL_CHECK_I64(info, ==, 0);
    NL_CHECK_MSG(nearly(b, solution), "op %c n %d", op, (int)n);
    NL_CHECK(same(lu, keep) && same(ipiv, pivots) && bad.at == -5);
    drop(lu);
    drop(a);
    drop(ipiv);
    drop(b);
  }
}

static void testGetri(void) {
  int round;
  for (round = 0; round < ROUNDS; round++) {
    const int dtype = DTYPES[round % 2];
    const int64_t n = rnd(0, 6);
    const int64_t zero = round % 4 == 3 && n > 0 ? rnd(0, n - 1) : -1;
    nl_Array *lu = factors(dtype, n, n, zero), *a = matrix(dtype, n, n);
    nl_Array *ipiv = vector1(NL_INT64, n), *p = matrix(dtype, n, n);
    int64_t i, j, k, info = -99;
    double worst = 0.0;
    char *snap = snapshot(lu), *pivots;
    multiply(a, lu, ipiv, zero);
    pivots = snapshot(ipiv);
    NL_CHECK_I64(be_getri(lu, ipiv, NULL, &info, NULL), ==, NL_OK);
    NL_CHECK_I64(info, ==, zero + 1);
    if (zero < 0) {
      for (j = 0; j < n; j++)
        for (i = 0; i < n; i++) {
          nl_Complex sum = cz(i == j ? -1.0 : 0.0, 0.0);
          expect(snap, lu, i, j, get(lu, i, j));
          for (k = 0; k < n; k++)
            sum = mulAdd(get(a, i, k), get(lu, k, j), sum);
          worst = fmax(worst, absOne(sum));
        }
      NL_CHECK_F64(worst, <, 1e-9);
    }
    NL_CHECK_MSG(same(lu, snap), "n %d zero %d", (int)n, (int)zero);
    NL_CHECK(same(ipiv, pivots));
    drop(lu);
    drop(a);
    drop(ipiv);
    drop(p);
  }
}

/* Large enough for MKL's blocked ways and a workspace that depends on n:
   diagonally dominant, in a larger matrix */
static void testLarge(void) {
  int d;
  for (d = 0; d < 2; d++) {
    const int dtype = DTYPES[d];
    const int64_t n = 150;
    nl_Array *a = filled(view(dtype, 2, n, n, 1, n + 5));
    nl_Array *lu = view(dtype, 2, n, n, 1, n + 3);
    nl_Array *ipiv = vector1(NL_INT64, n);
    nl_Array *b = filled(view(dtype, 2, n, 40, 1, n + 1));
    nl_Array *p = view(dtype, 2, n, n, 1, n);
    char *snap, *solution;
    int64_t i, j, info = -99;
    double worst = 0.0;
    for (i = 0; i < n; i++)
      put(a, i, i, nl_cadd(get(a, i, i), cz(1000.0, 0.0)));
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++)
        put(lu, i, j, get(a, i, j));
    solution = rightSide(a, BE_TRANS, get, b);
    snap = snapshot(lu);
    NL_CHECK_I64(be_getrf(lu, ipiv, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, 0);
    NL_CHECK_I64(be_getrs(BE_TRANS, lu, ipiv, b, NULL, &info, NULL), ==,
                 NL_OK);
    NL_CHECK_I64(info, ==, 0);
    NL_CHECK(nearly(b, solution));
    NL_CHECK_I64(be_getri(lu, ipiv, NULL, &info, NULL), ==, NL_OK);
    NL_CHECK_I64(info, ==, 0);
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++)
        expect(snap, lu, i, j, get(lu, i, j));
    NL_CHECK(same(lu, snap));                   /* the filler */
    NL_CHECK_I64(be_gemm(BE_NOTRANS, BE_NOTRANS, cz(1.0, 0.0), a, lu,
                         cz(0.0, 0.0), p), ==, NL_OK);
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++)
        worst = fmax(worst, absOne(nl_csub(get(p, i, j),
                                           cz(i == j ? 1.0 : 0.0, 0.0))));
    NL_CHECK_F64(worst, <, 1e-12);
    drop(a);
    drop(lu);
    drop(ipiv);
    drop(b);
    drop(p);
  }
}

/* LAPACK takes the pivots as row numbers without looking at them */
static void testPivots(void) {
  const int64_t n = 4;
  int round;
  for (round = 0; round < 64; round++) {
    const int dtype = DTYPES[round % 2];
    const int64_t wrong[4] = {0, n + 1, INT64_MIN, INT64_MAX};
    const int64_t k = round / 8 % n, v = wrong[round / 2 % 4];
    nl_Array *lu = factors(dtype, n, n, -1), *a = matrix(dtype, n, n);
    nl_Array *ipiv = vector1(NL_INT64, n), *b = matrix(dtype, n, 2);
    char *s1, *s2;
    int64_t info = -99;
    nl_BadIndex bad = {0, 0};
    multiply(a, lu, ipiv, -1);
    *pivot(ipiv, k) = v;
    if (k + 1 < n)
      *pivot(ipiv, k + 1) = -7;                 /* the first one counts */
    s1 = snapshot(lu);
    s2 = snapshot(b);
    NL_CHECK_I64(be_getrs(BE_NOTRANS, lu, ipiv, b, NULL, &info, &bad), ==,
                 NL_EINDEX);
    NL_CHECK(info == 0 && bad.at == k + 1 && bad.value == v);
    bad.at = 0;
    NL_CHECK_I64(be_getri(lu, ipiv, NULL, &info, &bad), ==, NL_EINDEX);
    NL_CHECK(info == 0 && bad.at == k + 1 && bad.value == v);
    NL_CHECK_I64(be_getri(lu, ipiv, NULL, &info, NULL), ==, NL_EINDEX);
    NL_CHECK(same(lu, s1) && same(b, s2));
    drop(lu);
    drop(a);
    drop(ipiv);
    drop(b);
  }
}

/* ---- potrf, potrs, trtrs, lange ------------------------------------------ */

static const int UPLOS[2] = {BE_UPPER, BE_LOWER};

static int inTriangle(int uplo, int64_t i, int64_t j) {
  return uplo == BE_UPPER ? i <= j : i >= j;
}

/* A triangular matrix; NaN in the triangle that nothing may read, and on the
   diagonal too if it counts as 1 */
static nl_Array *triangle(int dtype, int64_t n, int uplo, int diag) {
  nl_Array *t = matrix(dtype, n, n);
  int64_t i, j;
  for (j = 0; j < n; j++)
    for (i = 0; i < n; i++)
      put(t, i, j, !inTriangle(uplo, i, j) || (i == j && diag == BE_UNIT)
          ? cz(NAN, NAN) : i == j ? power(dtype) : cz(small(), small()));
  return t;
}

static nl_Complex upper(const nl_Array *t, int64_t i, int64_t j) {
  return i <= j ? get(t, i, j) : cz(0.0, 0.0);
}

static nl_Complex lower(const nl_Array *t, int64_t i, int64_t j) {
  return i >= j ? get(t, i, j) : cz(0.0, 0.0);
}

static nl_Complex unitUpper(const nl_Array *t, int64_t i, int64_t j) {
  return i == j ? cz(1.0, 0.0) : upper(t, i, j);
}

static nl_Complex unitLower(const nl_Array *t, int64_t i, int64_t j) {
  return i == j ? cz(1.0, 0.0) : lower(t, i, j);
}

static void testPotrf(void) {
  int round;
  for (round = 0; round < ROUNDS; round++) {
    const int dtype = DTYPES[round % 2], uplo = UPLOS[rnd(0, 1)];
    const int64_t n = rnd(0, 6);
    const int64_t minor = round % 4 == 3 && n > 0 ? rnd(0, n - 1) : -1;
    nl_Array *t = triangle(dtype, n, uplo, BE_NONUNIT);
    nl_Array *a = matrix(dtype, n, n), *full = matrix(dtype, n, n);
    nl_Array *b = sides(dtype, n);
    int64_t i, j, k, info = -99;
    char *snap, *solution;
    for (i = 0; i < n; i++)
      put(t, i, i, cz(absOne(get(t, i, i)), 0.0));
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++) {
        nl_Complex sum = cz(0.0, 0.0);
        for (k = 0; k < n; k++)
          sum = uplo == BE_UPPER
            ? mulAdd(conjIf(1, upper(t, k, i)), upper(t, k, j), sum)
            : mulAdd(lower(t, i, k), conjIf(1, lower(t, j, k)), sum);
        put(full, i, j, sum);
        put(a, i, j, inTriangle(uplo, i, j) ? sum : cz(NAN, NAN));
      }
    solution = rightSide(full, BE_NOTRANS, get, b);
    if (minor >= 0) {
      /* the last element that the factor subtracts from becomes -1 */
      const double u = get(t, minor, minor).re;
      put(a, minor, minor, cz(get(a, minor, minor).re - u * u - 1.0, 0.0));
    }
    snap = snapshot(a);
    NL_CHECK_I64(be_potrf(uplo, a, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, minor + 1);
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++)
        if (inTriangle(uplo, i, j))
          expect(snap, a, i, j, minor < 0 ? get(t, i, j) : get(a, i, j));
    NL_CHECK_MSG(nearly(a, snap), "potrf %c n %d", uplo, (int)n);
    if (minor < 0) {
      snap = snapshot(a);
      info = -99;
      NL_CHECK_I64(be_potrs(uplo, a, b, &info), ==, NL_OK);
      NL_CHECK_I64(info, ==, 0);
      NL_CHECK_MSG(nearly(b, solution), "potrs %c n %d", uplo, (int)n);
      NL_CHECK(same(a, snap));
    } else
      free(solution);
    drop(t);
    drop(a);
    drop(full);
    drop(b);
  }
}

static void testTrtrs(void) {
  int round;
  for (round = 0; round < 2 * ROUNDS; round++) {
    const int dtype = DTYPES[round % 2], uplo = UPLOS[rnd(0, 1)];
    const int op = OPS[rnd(0, 2)], diag = rnd(0, 1) ? BE_UNIT : BE_NONUNIT;
    const int64_t n = rnd(0, 5);
    const int64_t zero = round % 4 == 3 && n > 0 && diag == BE_NONUNIT
      ? rnd(0, n - 1) : -1;
    nl_Array *t = triangle(dtype, n, uplo, diag), *b = sides(dtype, n);
    char *solution, *snap;
    int64_t info = -99;
    solution = rightSide(t, op, uplo == BE_UPPER
                         ? (diag == BE_UNIT ? unitUpper : upper)
                         : (diag == BE_UNIT ? unitLower : lower), b);
    if (zero >= 0) {
      put(t, zero, zero, cz(0.0, 0.0));
      free(solution);
      solution = snapshot(b);
    }
    snap = snapshot(t);
    NL_CHECK_I64(be_trtrs(uplo, op, diag, t, b, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, zero + 1);
    NL_CHECK_MSG(zero < 0 ? nearly(b, solution) : same(b, solution),
                 "trtrs %c %c %c n %d", uplo, op, diag, (int)n);
    NL_CHECK(same(t, snap));
    drop(t);
    drop(b);
  }
}

static void testLange(void) {
  int round;
  for (round = 0; round < ROUNDS; round++) {
    const int dtype = DTYPES[round % 2];
    const int64_t m = rnd(0, 7), n = rnd(0, 7);
    nl_Array *a = matrix(dtype, m, n);
    char *snap = snapshot(a);
    double max = 0.0, one = 0.0, inf = 0.0, squares = 0.0, sum, r = -1.0;
    int64_t i, j;
    for (j = 0; j < n; j++) {
      for (sum = 0.0, i = 0; i < m; i++) {
        const nl_Complex z = get(a, i, j);
        const double v = hypot(z.re, z.im);
        max = fmax(max, v);
        sum += v;
        squares += z.re * z.re + z.im * z.im;
      }
      one = fmax(one, sum);
    }
    for (i = 0; i < m; i++) {
      for (sum = 0.0, j = 0; j < n; j++) {
        const nl_Complex z = get(a, i, j);
        sum += hypot(z.re, z.im);
      }
      inf = fmax(inf, sum);
    }
    NL_CHECK_I64(be_lange('M', a, NULL, &r), ==, NL_OK);
    NL_CHECK_F64(fabs(r - max), <=, 1e-12 * max);
    NL_CHECK_I64(be_lange('1', a, NULL, &r), ==, NL_OK);
    NL_CHECK_F64(fabs(r - one), <=, 1e-12 * one);
    NL_CHECK_I64(be_lange('I', a, NULL, &r), ==, NL_OK);
    NL_CHECK_F64(fabs(r - inf), <=, 1e-12 * inf);
    NL_CHECK_I64(be_lange('F', a, NULL, &r), ==, NL_OK);
    NL_CHECK_F64(fabs(r - sqrt(squares)), <=, 1e-12 * sqrt(squares));
    NL_CHECK(same(a, snap));
    drop(a);
  }
}

/* ---- What the routines refuse -------------------------------------------- */

static void testRefused(void) {
  const int N = BE_NOTRANS, U = BE_UPPER, D = BE_NONUNIT;
  nl_Array *a = matrix(NL_FLOAT64, 3, 3), *wide = matrix(NL_FLOAT64, 3, 4);
  nl_Array *tall = matrix(NL_FLOAT64, 4, 3), *z = matrix(NL_COMPLEX128, 3, 3);
  nl_Array *i64 = matrix(NL_INT64, 3, 3), *f32 = matrix(NL_INT64, 3, 3);
  nl_Array *turned = filled(view(NL_FLOAT64, 2, 3, 3, 3, 1));
  nl_Array *x = filled(vector1(NL_FLOAT64, 3)), *x4 = vector1(NL_FLOAT64, 4);
  nl_Array *step = filled(view(NL_FLOAT64, 1, 3, 1, 2, 0));
  nl_Array *p = vector1(NL_INT64, 3), *p4 = vector1(NL_INT64, 4);
  nl_Array *pstep = view(NL_INT64, 1, 3, 1, 2, 0);
  nl_Array *all[6];
  char *snap[6];
  int64_t info = -99;
  double r = -1.0;
  int k;
  f32->dtype = NL_COMPLEX64;                    /* 8 bytes as well */
  for (k = 0; k < 3; k++)
    *pivot(p, k) = k + 1;
  all[0] = a;
  all[1] = x;
  all[2] = p;
  all[3] = turned;
  all[4] = step;
  all[5] = z;
  for (k = 0; k < 6; k++)
    snap[k] = snapshot(all[k]);

#define REFUSED(call, status) do { \
    info = -99; \
    NL_CHECK_I64(call, ==, status); \
    NL_CHECK_I64(info, ==, 0); \
  } while (0)

  /* dtypes */
  REFUSED(be_getrf(i64, p, &info), NL_EINVAL);
  REFUSED(be_getrf(f32, p, &info), NL_EINVAL);
  REFUSED(be_getrf(a, x, &info), NL_EINVAL);
  REFUSED(be_gesv(a, p, z, &info), NL_EINVAL);
  REFUSED(be_gesv(i64, p, i64, &info), NL_EINVAL);
  REFUSED(be_gesv(a, x, x, &info), NL_EINVAL);
  REFUSED(be_getrs(N, z, p, a, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_getrs(N, a, x, x, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_getri(i64, p, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_getri(a, x, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_potrf(U, i64, &info), NL_EINVAL);
  REFUSED(be_potrs(U, a, z, &info), NL_EINVAL);
  REFUSED(be_trtrs(U, N, D, a, z, &info), NL_EINVAL);
  NL_CHECK_I64(be_lange('1', i64, NULL, &r), ==, NL_EINVAL);
  /* letters */
  REFUSED(be_getrs('n', a, p, x, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_potrf('u', a, &info), NL_EINVAL);
  REFUSED(be_potrs('N', a, x, &info), NL_EINVAL);
  REFUSED(be_trtrs('N', N, D, a, x, &info), NL_EINVAL);
  REFUSED(be_trtrs(U, 'U', D, a, x, &info), NL_EINVAL);
  REFUSED(be_trtrs(U, N, 'L', a, x, &info), NL_EINVAL);
  NL_CHECK_I64(be_lange('2', a, NULL, &r), ==, NL_EINVAL);
  /* layouts */
  REFUSED(be_getrf(turned, p, &info), NL_EINVAL);
  REFUSED(be_getrf(a, pstep, &info), NL_EINVAL);
  REFUSED(be_gesv(turned, p, x, &info), NL_EINVAL);
  REFUSED(be_gesv(a, p, step, &info), NL_EINVAL);
  REFUSED(be_getrs(N, a, pstep, x, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_getrs(N, a, p, step, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_getri(turned, p, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_potrf(U, turned, &info), NL_EINVAL);
  REFUSED(be_potrs(U, turned, x, &info), NL_EINVAL);
  REFUSED(be_trtrs(U, N, D, a, step, &info), NL_EINVAL);
  NL_CHECK_I64(be_lange('1', turned, NULL, &r), ==, NL_EINVAL);
  /* shapes */
  REFUSED(be_getrf(x, p, &info), NL_ESHAPE);
  REFUSED(be_getrf(wide, p4, &info), NL_ESHAPE);
  REFUSED(be_getrf(tall, p4, &info), NL_ESHAPE);
  REFUSED(be_gesv(wide, p, x, &info), NL_ESHAPE);
  REFUSED(be_gesv(wide, p4, x4, &info), NL_ESHAPE);     /* only not square */
  REFUSED(be_gesv(a, p, x4, &info), NL_ESHAPE);
  REFUSED(be_gesv(a, p4, x, &info), NL_ESHAPE);
  REFUSED(be_gesv(a, i64, x, &info), NL_ESHAPE);
  REFUSED(be_getrs(N, a, p4, x, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_getrs(N, tall, p, x4, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_getrs(N, tall, p, x, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_getri(wide, p, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_getri(tall, p, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_getri(a, p4, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_potrf(U, wide, &info), NL_ESHAPE);
  REFUSED(be_potrs(U, a, x4, &info), NL_ESHAPE);
  REFUSED(be_trtrs(U, N, D, wide, x, &info), NL_ESHAPE);
  REFUSED(be_trtrs(U, N, D, wide, x4, &info), NL_ESHAPE);
  NL_CHECK_I64(be_lange('1', x, NULL, &r), ==, NL_ESHAPE);

  /* no memory for the workspace */
#if defined(NL_TEST_HOOKS)
  nl_testFailAlloc(1);
  REFUSED(be_getrs(N, a, p, x, NULL, &info, NULL), NL_ENOMEM);
  nl_testFailAlloc(1);
  REFUSED(be_getri(a, p, NULL, &info, NULL), NL_ENOMEM);
  nl_testFailAlloc(1);
  NL_CHECK_I64(be_lange('I', a, NULL, &r), ==, NL_ENOMEM);
  nl_testFailAlloc(0);
#endif
#undef REFUSED

  NL_CHECK_F64(r, ==, -1.0);
  for (k = 0; k < 6; k++)
    NL_CHECK_MSG(same(all[k], snap[k]), "array %d was written", k);
  f32->dtype = NL_INT64;
  drop(a);
  drop(wide);
  drop(tall);
  drop(z);
  drop(i64);
  drop(f32);
  drop(turned);
  drop(x);
  drop(x4);
  drop(step);
  drop(p);
  drop(p4);
  drop(pstep);
}

/* ---- Later routines, the way of belapack.h ------------------------------- */

/* zheevd asks for all three lengths and reads its matrix, w and work from
   be_matrix, be_columns and be_workAlloc; zgesdd has rwork and iwork of a
   fixed length */
static void testLapackWorkspaces(void) {
  const int64_t n = 40;
  nl_Array *a = view(NL_COMPLEX128, 2, n, n, 1, n + 2);
  nl_Array *s = view(NL_FLOAT64, 1, n, 1, 1, 0);
  nl_Array *e = view(NL_FLOAT64, 1, n, 1, 1, 0);
  nl_Array *sq = view(NL_COMPLEX128, 2, n, n, 1, n);
  be_Matrix m, v, ms, me;
  be_Work w;
  nl_Complex q = {0.0, 0.0};
  double rq = 0.0, sum = 0.0, squares = 0.0, trace = 0.0;
  MKL_INT nn, ld, lwork = -1, lrwork = -1, liwork = -1, iq = 0, info = -99;
  MKL_INT one = 1;
  int64_t i, j;
  for (j = 0; j < n; j++) {
    for (i = 0; i < j; i++) {
      const nl_Complex z = {small(), small()};
      put(a, i, j, z);
      put(a, j, i, conjIf(1, z));
    }
    put(a, j, j, cz(small(), 0.0));
    trace += get(a, j, j).re;
  }
  for (j = 0; j < n; j++)
    for (i = 0; i < n; i++) {
      const nl_Complex z = get(a, i, j);
      put(sq, i, j, z);
      squares += z.re * z.re + z.im * z.im;
    }
  NL_CHECK_I64(be_matrix(a, &m, NULL), ==, NL_OK);
  NL_CHECK_I64(be_matrix(sq, &v, NULL), ==, NL_OK);
  NL_CHECK_I64(be_columns(s, &ms, NULL), ==, NL_OK);
  NL_CHECK_I64(be_columns(e, &me, NULL), ==, NL_OK);
  be_threadArm();
  nn = m.n;
  ld = m.ld;
  zheevd("V", "L", &nn, (MKL_Complex16 *)m.p, &ld, (double *)me.p,
         (MKL_Complex16 *)&q, &lwork, &rq, &lrwork, &iq, &liwork, &info);
  NL_CHECK_I64(info, ==, 0);
  NL_CHECK_I64(iq, >=, 3 + 5 * n);      /* the minimum LAPACK documents */
  NL_CHECK_I64(be_workAlloc(&w, NL_COMPLEX128, be_workQuery(q.re),
                            be_workQuery(rq), iq, NULL), ==, NL_OK);
  lwork = w.lwork;
  lrwork = w.lrwork;
  liwork = w.liwork;
  zheevd("V", "L", &nn, (MKL_Complex16 *)m.p, &ld, (double *)me.p,
         (MKL_Complex16 *)w.work, &lwork, w.rwork, &lrwork,
         (MKL_INT *)w.iwork, &liwork, &info);
  be_workFree(&w);
  NL_CHECK_I64(info, ==, 0);
  for (i = 0; i < n; i++)
    sum += get(e, i, 0).re;
  NL_CHECK_F64(fabs(sum - trace), <, 1e-10);

  ld = v.ld;
  lwork = -1;
  zgesdd("N", &nn, &nn, (MKL_Complex16 *)v.p, &ld, (double *)ms.p,
         (MKL_Complex16 *)&q, &one, (MKL_Complex16 *)&q, &one,
         (MKL_Complex16 *)&q, &lwork, &rq, &iq, &info);
  NL_CHECK_I64(info, ==, 0);
  NL_CHECK_I64(be_workAlloc(&w, NL_COMPLEX128, be_workQuery(q.re), 7 * n,
                            8 * n, NULL), ==, NL_OK);
  lwork = w.lwork;
  zgesdd("N", &nn, &nn, (MKL_Complex16 *)v.p, &ld, (double *)ms.p,
         (MKL_Complex16 *)&q, &one, (MKL_Complex16 *)&q, &one,
         (MKL_Complex16 *)w.work, &lwork, w.rwork, (MKL_INT *)w.iwork,
         &info);
  be_workFree(&w);
  NL_CHECK_I64(info, ==, 0);
  /* both give the Frobenius norm of the matrix */
  {
    double a2 = 0.0, b2 = 0.0;
    for (i = 0; i < n; i++) {
      a2 += get(e, i, 0).re * get(e, i, 0).re;
      b2 += get(s, i, 0).re * get(s, i, 0).re;
    }
    NL_CHECK_F64(fabs(a2 - squares), <, 1e-12 * squares);
    NL_CHECK_F64(fabs(b2 - squares), <, 1e-12 * squares);
  }
  drop(a);
  drop(s);
  drop(e);
  drop(sq);
}

/* ---- The thread-exit hook (G62) ------------------------------------------ */

#define ROUTINES 8

/* One routine per thread: each must have armed the hook itself */
static void oneRoutine(void *arg) {
  nl_Array *a = matrix(NL_FLOAT64, 3, 3), *x = vector1(NL_FLOAT64, 3);
  nl_Array *p = vector1(NL_INT64, 3);
  int64_t info = 0, k;
  double r;
  int st = NL_EINVAL;
  filled(x);
  for (k = 0; k < 3; k++)
    *pivot(p, k) = k + 1;
  switch (*(const int *)arg) {
  case 0: st = be_getrf(a, p, &info); break;
  case 1: st = be_gesv(a, p, x, &info); break;
  case 2: st = be_getrs(BE_NOTRANS, a, p, x, NULL, &info, NULL); break;
  case 3: st = be_getri(a, p, NULL, &info, NULL); break;
  case 4: st = be_potrf(BE_UPPER, a, &info); break;
  case 5: st = be_potrs(BE_UPPER, a, x, &info); break;
  case 6: st = be_trtrs(BE_UPPER, BE_NOTRANS, BE_NONUNIT, a, x, &info); break;
  case 7: st = be_lange('1', a, NULL, &r); break;
  default: break;
  }
  NL_CHECK_I64(st, ==, NL_OK);
  drop(a);
  drop(x);
  drop(p);
}

static void testArmed(void) {
#if defined(NL_TEST_HOOKS)
  int i;
  for (i = 0; i < ROUTINES; i++) {
    const int64_t before = be_testThreadExits();
    nlt_Thread t;
    if (!nlt_threadStart(&t, oneRoutine, &i)) {
      NL_CHECK_MSG(0, "no thread");
      return;
    }
    nlt_threadJoin(t);
    NL_CHECK_MSG(be_testThreadExits() == before + 1, "routine %d does not "
                 "arm the thread-exit hook", i);
  }
#endif
}

int main(void) {
  const char *step = NULL;
  nl_MemStats before, after;
  NL_CHECK_I64(be_init(&step), ==, NL_OK);
  nl_memStats(&before);
  NL_RUN(testWork);
  NL_RUN(testGetrf);
  NL_RUN(testGesv);
  NL_RUN(testGetrs);
  NL_RUN(testGetri);
  NL_RUN(testLarge);
  NL_RUN(testPivots);
  NL_RUN(testPotrf);
  NL_RUN(testTrtrs);
  NL_RUN(testLange);
  NL_RUN(testRefused);
  NL_RUN(testLapackWorkspaces);
  NL_RUN(testArmed);
  nl_memStats(&after);
  NL_CHECK_I64(after.liveBytes, ==, before.liveBytes);
  return nlt_finish();
}
