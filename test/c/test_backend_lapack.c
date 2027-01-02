/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_backend_lapack.c - the workspace of LAPACK and the LAPACK routines of
** the backend (be-mkl, lapack-solve, lapack-eig, lapack-svd-qr; design
** section 10, #59, #68, #104, #113, #115, #234, #291, #293, #294, #295;
** G121, G123, G124, G125)
**
** - Every routine on matrices made from factors with small entries and
**   powers of two on the diagonal, whose results are known, pivots and info
**   too, in random lengths (also 0), leading dimensions and numbers of
**   right-hand sides. Around and between the elements lies a filler, which
**   must stay, and a triangle that a routine must not read holds NaN.
** - Eigenvalues and eigenvectors of random matrices against their
**   definition, the traces of a and a a, and the triangle that must not be
**   read; NaN and infinities at every place of a matrix for geev.
** - Singular values, least squares and QR of random matrices of any shape
**   and rank against what defines them: orthonormal vectors, the product
**   of the factors, the solution from the singular vectors.
** - Singular and not positive definite matrices, wrong pivots, failed
**   allocations and everything the routines refuse: what must not be
**   written then is unchanged.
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

/* ---- geev, syevd, heevd -------------------------------------------------- */

/* Small, and sometimes large enough for MKL's blocked ways */
static int64_t order(int round) {
  return round % 50 == 49 ? rnd(30, 130) : rnd(0, 7);
}

/* The values in the n x n matrix a are right as they are; everything around
   them must be as in the snapshot, which is freed */
static int around(const nl_Array *a, char *snap) {
  int64_t i, j;
  for (j = 0; j < columns(a); j++)
    for (i = 0; i < rows(a); i++)
      expect(snap, a, i, j, get(a, i, j));
  return same(a, snap);
}

/* The eigenvector k (from 0) of geev from v, whose eigenvalue has the
   imaginary part im: complex128 as it is, float64 from a pair of columns */
static nl_Complex component(const nl_Array *v, int64_t i, int64_t k,
                            double im) {
  if (v->dtype == NL_COMPLEX128 || im == 0.0)
    return get(v, i, k);
  return im > 0.0 ? cz(get(v, i, k).re, get(v, i, k + 1).re)
    : cz(get(v, i, k - 1).re, -get(v, i, k).re);
}

/* The largest |a v - w v| (left: |a^H v - conj(w) v|) of the column k, for a
   vector of length 1 whose largest component is real; infinity if it is not
   like that */
static double residual(const nl_Array *a, const nl_Array *v, int64_t k,
                       nl_Complex w, int left) {
  const int64_t n = rows(a);
  double worst = 0.0, squares = 0.0, most = 0.0, im = 0.0;
  int64_t i, j;
  for (i = 0; i < n; i++) {
    const nl_Complex z = component(v, i, k, w.im);
    const double s = z.re * z.re + z.im * z.im;
    nl_Complex sum = nl_cmul(conjIf(left, w), cz(-z.re, -z.im));
    for (j = 0; j < n; j++)
      sum = mulAdd(opGet(a, left ? BE_CONJTRANS : BE_NOTRANS, i, j),
                   component(v, j, k, w.im), sum);
    worst = fmax(worst, absOne(sum));
    squares += s;
    if (s > most * (1.0 + 1e-10)) {             /* the first of equals */
      most = s;
      im = z.im;
    } else if (s > most * (1.0 - 1e-10) && fabs(z.im) < fabs(im))
      im = z.im;
  }
  return fabs(squares - 1.0) < 1e-12 && fabs(im) < 1e-14 ? worst : INFINITY;
}

/* Sum of the eigenvalues and of their squares against the traces of a and
   a a, relative to the size of the matrix */
static double traces(const nl_Array *a, nl_Complex sum, nl_Complex squares) {
  const int64_t n = rows(a);
  int64_t i, j;
  for (i = 0; i < n; i++) {
    sum = nl_csub(sum, get(a, i, i));
    for (j = 0; j < n; j++)
      squares = nl_csub(squares, nl_cmul(get(a, i, j), get(a, j, i)));
  }
  return n == 0 ? 0.0 : (absOne(sum) + absOne(squares)) / (double)(n * n);
}

static void testGeev(void) {
  int round, pairs = 0;
  for (round = 0; round < ROUNDS; round++) {
    const int dtype = DTYPES[round % 2], real = dtype == NL_FLOAT64;
    const int64_t n = order(round);
    nl_Array *a = matrix(dtype, n, n), *full = matrix(dtype, n, n);
    nl_Array *w = vector1(dtype, n);
    nl_Array *wi = real ? vector1(NL_FLOAT64, n) : NULL;
    nl_Array *vl = round / 2 % 2 ? matrix(dtype, n, n) : NULL;
    nl_Array *vr = round / 4 % 2 ? matrix(dtype, n, n) : NULL;
    char *sa = snapshot(a), *sw = snapshot(w), *si = wi ? snapshot(wi) : NULL;
    char *sl = vl ? snapshot(vl) : NULL, *sr = vr ? snapshot(vr) : NULL;
    nl_Complex sum = cz(0.0, 0.0), squares = cz(0.0, 0.0);
    double worst = 0.0;
    int64_t i, j, k, info = -99;
    be_NotFinite bad = {-5, -5, 0.5};
    int inPairs = 1;
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++)
        put(full, i, j, get(a, i, j));
    NL_CHECK_I64(be_geev(a, w, wi, vl, vr, NULL, &info, &bad), ==, NL_OK);
    NL_CHECK(info == 0 && bad.row == -5);
    for (k = 0; k < n; k++) {
      const nl_Complex z = real ? cz(get(w, k, 0).re, get(wi, k, 0).re)
        : get(w, k, 0);
      if (real && z.im > 0.0) {
        inPairs &= k + 1 < n && get(w, k + 1, 0).re == z.re
          && get(wi, k + 1, 0).re == -z.im;
        pairs++;
      } else if (real && z.im < 0.0)
        inPairs &= k > 0 && get(wi, k - 1, 0).re == -z.im;
      sum = nl_cadd(sum, z);
      squares = mulAdd(z, z, squares);
      if (!inPairs)
        break;
      if (vl)
        worst = fmax(worst, residual(full, vl, k, z, 1));
      if (vr)
        worst = fmax(worst, residual(full, vr, k, z, 0));
    }
    NL_CHECK_MSG(inPairs, "pairs n %d", (int)n);
    NL_CHECK_F64(traces(full, sum, squares), <, 1e-11);
    NL_CHECK_F64(worst, <, 1e-10);
    NL_CHECK(around(a, sa) && around(w, sw) && (!wi || around(wi, si))
             && (!vl || around(vl, sl)) && (!vr || around(vr, sr)));
    drop(a);
    drop(full);
    drop(w);
    if (wi)
      drop(wi);
    if (vl)
      drop(vl);
    if (vr)
      drop(vr);
  }
  NL_CHECK_I64(pairs, >, 100);
}

/* info > 0. geev: one huge element, with which the QR algorithm of MKL
   2026.1 gives up; otherwise the largest eigenvalues are +-sqrt(huge
   a(j, i)). syevd: a NaN, which it does not look for */
static void testEigInfo(void) {
  const int64_t n = 50;
  nl_Array *a = view(NL_FLOAT64, 2, n, n, 1, n), *w = vector1(NL_FLOAT64, n);
  nl_Array *wi = vector1(NL_FLOAT64, n);
  int64_t k, info = -99;
  double most = 0.0;
  for (k = 0; k < n * n; k++)
    put(a, k % n, k / n, cz((double)((k * 7919 + 13) % 11 - 5) / 5.0, 0.0));
  put(a, 2, 1, cz(1e300, 0.0));
  NL_CHECK_F64(get(a, 1, 2).re, ==, -1.0);
  NL_CHECK_I64(be_geev(a, w, wi, NULL, NULL, NULL, &info, NULL), ==, NL_OK);
  for (k = 0; k < n; k++)
    most = fmax(most, hypot(get(w, k, 0).re, get(wi, k, 0).re));
  NL_CHECK(info >= 0 && info <= n);
  NL_CHECK_MSG(info > 0 || fabs(most - 1e150) < 1e140, "largest %g", most);
  filled(a);
  put(a, 1, 2, cz(NAN, 0.0));
  NL_CHECK_I64(be_syevd(BE_UPPER, 0, a, w, NULL, &info), ==, NL_OK);
  NL_CHECK(info > 0 && info <= n);
  drop(a);
  drop(w);
  drop(wi);
}

static void writeNan(void *ud) {
  put(ud, 2, 1, cz(NAN, NAN));
}

/* geev never gets NaN or an infinity (section 15, M5) */
static void testNotFinite(void) {
  const double values[3] = {NAN, INFINITY, -INFINITY};
  int round;
  for (round = 0; round < 96; round++) {
    const int dtype = DTYPES[round % 2], real = dtype == NL_FLOAT64;
    const int64_t n = 4, i = round / 2 % 4, j = round / 8 % 4;
    const double v = values[round % 3];
    const int inIm = !real && round / 4 % 2;
    nl_Array *a = filled(view(dtype, 2, n, n, 1, n + 1));
    nl_Array *w = vector1(dtype, n), *vr = matrix(dtype, n, n);
    nl_Array *wi = real ? vector1(NL_FLOAT64, n) : NULL;
    char *sa, *sw = snapshot(w), *sr = snapshot(vr);
    int64_t info = -99;
    be_NotFinite bad = {0, 0, 0.0};
    nl_Complex z = get(a, i, j);
    /* between two columns: no element */
    put(a, n, 0, cz(NAN, NAN));
    if (inIm)
      z.im = v;
    else
      z.re = v;
    put(a, i, j, z);
    /* a later one does not count: below, or in a later column and above */
    if (i < n - 1)
      put(a, n - 1, j, cz(-v, 0.0));
    if (j < n - 1)
      put(a, 0, j + 1, cz(-v, 0.0));
    sa = snapshot(a);
    NL_CHECK_I64(be_geev(a, w, wi, NULL, vr, NULL, &info, &bad), ==,
                 NL_ENOTFINITE);
    NL_CHECK(info == 0 && bad.row == i + 1 && bad.column == j + 1);
    NL_CHECK(bad.value == v || (v != v && bad.value != bad.value));
    NL_CHECK_I64(be_geev(a, w, wi, NULL, vr, NULL, &info, NULL), ==,
                 NL_ENOTFINITE);
    NL_CHECK(same(a, sa) && same(w, sw) && same(vr, sr));
    drop(a);
    drop(w);
    drop(vr);
    if (wi)
      drop(wi);
  }
#if defined(NL_TEST_HOOKS)
  {
    /* lowMemory runs the collector, and a finalizer may write into a */
    nl_Array *a = matrix(NL_FLOAT64, 3, 3), *w = vector1(NL_FLOAT64, 3);
    nl_LowMemory low;
    int64_t info = -99;
    be_NotFinite bad = {0, 0, 0.0};
    low.fn = writeNan;
    low.ud = a;
    nl_testFailAlloc(1);
    NL_CHECK_I64(be_geev(a, w, w, NULL, NULL, &low, &info, &bad), ==,
                 NL_ENOTFINITE);
    nl_testFailAlloc(0);
    NL_CHECK(bad.row == 3 && bad.column == 2);
    drop(a);
    drop(w);
  }
#endif
}

/* A Hermitian matrix of small integers */
static nl_Array *hermitian(int dtype, int64_t n) {
  nl_Array *a = matrix(dtype, n, n);
  int64_t i, j;
  for (j = 0; j < n; j++) {
    for (i = 0; i < j; i++)
      put(a, j, i, conjIf(1, get(a, i, j)));
    put(a, j, j, cz(get(a, j, j).re, 0.0));
  }
  return a;
}

static void testSyevd(void) {
  int round;
  for (round = 0; round < ROUNDS; round++) {
    const int dtype = DTYPES[round % 2], uplo = UPLOS[round / 2 % 2];
    const int withV = round / 4 % 2;
    const int64_t n = order(round);
    nl_Array *full = hermitian(dtype, n), *a = matrix(dtype, n, n);
    nl_Array *w = vector1(NL_FLOAT64, n);
    char *sa, *sw = snapshot(w);
    double sum = 0.0, squares = 0.0, worst = 0.0;
    int64_t i, j, k, info = -99;
    int ascending = 1;
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++)
        put(a, i, j, inTriangle(uplo, i, j) ? get(full, i, j)
            : cz(NAN, NAN));
    for (i = 0; i < n; i++)                     /* counts as real */
      put(a, i, i, cz(get(full, i, i).re, 5.0));
    sa = snapshot(a);
    NL_CHECK_I64(be_syevd(uplo, withV, a, w, NULL, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, 0);
    for (k = 0; k < n; k++) {
      const double e = get(w, k, 0).re;
      ascending &= k == 0 || get(w, k - 1, 0).re <= e;
      sum += e;
      squares += e * e;
      if (withV)
        for (i = 0; i < n; i++) {
          nl_Complex r = nl_cmul(cz(-e, 0.0), get(a, i, k));
          nl_Complex dot = cz(i == k ? -1.0 : 0.0, 0.0);
          for (j = 0; j < n; j++) {
            r = mulAdd(get(full, i, j), get(a, j, k), r);
            dot = mulAdd(conjIf(1, get(a, j, i)), get(a, j, k), dot);
          }
          worst = fmax(worst, absOne(r) + absOne(dot));
        }
    }
    NL_CHECK(ascending);
    NL_CHECK_F64(traces(full, cz(sum, 0.0), cz(squares, 0.0)), <, 1e-11);
    NL_CHECK_F64(worst, <, 1e-10);
    for (j = 0; j < n; j++)                     /* what may be written */
      for (i = 0; i < n; i++)
        if (withV || inTriangle(uplo, i, j))
          expect(sa, a, i, j, get(a, i, j));
    NL_CHECK_MSG(same(a, sa) && around(w, sw), "syevd %c n %d", uplo,
                 (int)n);
    drop(full);
    drop(a);
    drop(w);
  }
}

/* ---- gesdd, gelsd, geqrf, orgqr ------------------------------------------ */

/* An m x n matrix of small integers; one in three is a product with fewer
   columns in between, so that its rank is smaller than both lengths */
static nl_Array *anyRank(int dtype, int64_t m, int64_t n) {
  nl_Array *a = matrix(dtype, m, n);
  int64_t i, j, k;
  if (rnd(0, 2) == 0 && m > 1 && n > 1) {
    const int64_t r = rnd(1, (m < n ? m : n) - 1);
    nl_Array *b = matrix(dtype, m, r), *c = matrix(dtype, r, n);
    for (j = 0; j < n; j++)
      for (i = 0; i < m; i++) {
        nl_Complex z = cz(0.0, 0.0);
        for (k = 0; k < r; k++)
          z = mulAdd(get(b, i, k), get(c, k, j), z);
        put(a, i, j, z);
      }
    drop(b);
    drop(c);
  }
  return a;
}

/* The elements of a in a matrix m x n of its own, the further ones 77 */
static nl_Array *copied(const nl_Array *a, int64_t m, int64_t n) {
  nl_Array *c = matrix(a->dtype, m, n);
  int64_t i, j;
  for (j = 0; j < n; j++)
    for (i = 0; i < m; i++)
      put(c, i, j, i < rows(a) && j < columns(a) ? get(a, i, j)
          : cz(77.0, 77.0));
  return c;
}

/* The largest deviation of the columns (byRows: of the rows) of q from
   orthonormal vectors */
static double orthonormal(const nl_Array *q, int byRows) {
  const int64_t m = byRows ? columns(q) : rows(q);
  const int64_t n = byRows ? rows(q) : columns(q);
  double worst = 0.0;
  int64_t i, j, k;
  for (j = 0; j < n; j++)
    for (i = 0; i <= j; i++) {
      nl_Complex z = cz(i == j ? -1.0 : 0.0, 0.0);
      for (k = 0; k < m; k++)
        z = byRows ? mulAdd(get(q, i, k), conjIf(1, get(q, j, k)), z)
          : mulAdd(conjIf(1, get(q, k, i)), get(q, k, j), z);
      worst = fmax(worst, absOne(z));
    }
  return worst;
}

static void testGesdd(void) {
  static const int JOBS[3] = {BE_NOVECTORS, BE_ECONOMY, BE_ALLVECTORS};
  int round;
  for (round = 0; round < ROUNDS; round++) {
    const int dtype = DTYPES[round % 2], job = JOBS[round % 3];
    const int64_t m = order(round), n = order(round), k = m < n ? m : n;
    const int64_t nu = job == BE_ALLVECTORS ? m : k;
    const int64_t nv = job == BE_ALLVECTORS ? n : k;
    nl_Array *a = anyRank(dtype, m, n), *full = copied(a, m, n);
    nl_Array *s = vector1(NL_FLOAT64, k);
    nl_Array *u = job != BE_NOVECTORS ? matrix(dtype, m, nu) : NULL;
    nl_Array *vt = job != BE_NOVECTORS ? matrix(dtype, nv, n) : NULL;
    char *sa = snapshot(a), *ss = snapshot(s);
    char *su = u ? snapshot(u) : NULL, *sv = vt ? snapshot(vt) : NULL;
    double squares = 0.0, fourth = 0.0, worst = 0.0, size;
    int64_t i, j, l, info = -99;
    int descending = 1;
    NL_CHECK_I64(be_gesdd(job, a, s, u, vt, NULL, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, 0);
    for (l = 0; l < k; l++) {
      const double e = get(s, l, 0).re;
      descending &= e >= 0.0 && (l == 0 || get(s, l - 1, 0).re >= e);
      squares += e * e;
      fourth += e * e * e * e;
    }
    NL_CHECK(descending);
    size = fmax(squares, 1.0);
    /* the traces of a^H a and of its square */
    for (j = 0; j < n; j++)
      for (i = 0; i <= j; i++) {
        nl_Complex z = cz(0.0, 0.0);
        for (l = 0; l < m; l++)
          z = mulAdd(conjIf(1, get(full, l, i)), get(full, l, j), z);
        if (i == j)
          squares -= z.re;
        fourth -= (i == j ? 1.0 : 2.0) * (z.re * z.re + z.im * z.im);
      }
    NL_CHECK_F64(fabs(squares), <, 1e-12 * size);
    NL_CHECK_F64(fabs(fourth), <, 1e-12 * size * size);
    if (u != NULL) {
      NL_CHECK_F64(orthonormal(u, 0), <, 1e-12);
      NL_CHECK_F64(orthonormal(vt, 1), <, 1e-12);
      for (j = 0; j < n; j++)
        for (i = 0; i < m; i++) {
          nl_Complex z = get(full, i, j);
          for (l = 0; l < k; l++)
            z = mulAdd(nl_cmul(cz(-get(s, l, 0).re, 0.0), get(u, i, l)),
                       get(vt, l, j), z);
          worst = fmax(worst, absOne(z));
        }
      NL_CHECK_F64(worst, <, 1e-12 * size);
      NL_CHECK(around(u, su) && around(vt, sv));
      drop(u);
      drop(vt);
    }
    NL_CHECK_MSG(around(a, sa) && around(s, ss), "gesdd %c %d x %d", job,
                 (int)m, (int)n);
    drop(a);
    drop(full);
    drop(s);
  }
}

/* The solution from the singular vectors: the sum over the first rank ones
   of v (u^H b) / s */
/* Released blocks full of NaN, one of every size nl_alloc keeps up to
   128 KB, so that the next workspace starts with NaN */
static void leaveNan(void) {
  size_t unit, k, l;
  for (unit = 64; unit < 8192; unit *= 2)
    for (k = 16; k < 32; k++) {
      double *p = (double *)nl_alloc(k * unit, NULL);
      if (p == NULL) {
        NL_CHECK(p != NULL);
        return;
      }
      for (l = 0; l < k * unit / sizeof *p; l++)
        p[l] = NAN;
      nl_free(p, k * unit);
    }
}

static void testGelsd(void) {
  static const double RCONDS[3] = {1e-10, -1.0, 0.37};
  int round, deficient = 0, cut = 0;
  for (round = 0; round < ROUNDS; round++) {
    const int dtype = DTYPES[round % 2];
    const double rcond = RCONDS[round % 3];
    const int64_t m = order(round), n = order(round), k = m < n ? m : n;
    const int64_t nb = m > n ? m : n;
    nl_Array *a = anyRank(dtype, m, n), *full = copied(a, m, n);
    nl_Array *svd = copied(a, m, n), *b = sides(dtype, nb);
    nl_Array *b0 = copied(b, nb, columns(b)), *s = vector1(NL_FLOAT64, k);
    nl_Array *e = vector1(NL_FLOAT64, k), *u = matrix(dtype, m, k);
    nl_Array *vt = matrix(dtype, k, n);
    char *sa = snapshot(a), *sb = snapshot(b), *ss = snapshot(s);
    double worst = 0.0, most = 0.0, tol;
    int64_t i, j, l, want = 0, rank = -99, info = -99;
    NL_CHECK_I64(be_gesdd(BE_ECONOMY, svd, e, u, vt, NULL, &info), ==,
                 NL_OK);
    if (columns(b) == 0)
      leaveNan();
    NL_CHECK_I64(be_gelsd(a, b, s, rcond, NULL, &rank, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, 0);
    for (l = 0; l < k; l++) {
      worst = fmax(worst, fabs(get(e, l, 0).re - get(s, l, 0).re));
      want += get(s, l, 0).re > fmax(rcond, 0x1p-52) * get(s, 0, 0).re;
    }
    NL_CHECK_F64(worst, <=, k > 0 ? 1e-12 * get(s, 0, 0).re : 0.0);
    /* with the machine precision a singular value of 0 may count */
    NL_CHECK(rcond < 0.0 || rank == want);
    NL_CHECK(rank >= 0 && rank <= k);
    if (rcond > 0.0) {
      deficient += rcond < 0.1 && rank < k;
      cut += rcond > 0.1 && rank < k;
      for (worst = 0.0, j = 0; j < columns(b); j++) {
        for (i = 0; i < n; i++) {
          nl_Complex z = cz(0.0, 0.0);
          for (l = 0; l < rank; l++) {
            nl_Complex p = cz(0.0, 0.0);
            int64_t h;
            for (h = 0; h < m; h++)
              p = mulAdd(conjIf(1, get(u, h, l)), get(b0, h, j), p);
            p.re /= get(s, l, 0).re;
            p.im /= get(s, l, 0).re;
            z = mulAdd(conjIf(1, get(vt, l, i)), p, z);
          }
          most = fmax(most, absOne(z));
          worst = fmax(worst, absOne(nl_csub(z, get(b, i, j))));
        }
        if (m > n && rank == n) {               /* the residual */
          double left = 0.0, right = 0.0;
          for (i = 0; i < m; i++) {
            nl_Complex z = get(b0, i, j);
            z = cz(-z.re, -z.im);
            for (l = 0; l < n; l++)
              z = mulAdd(get(full, i, l), get(b, l, j), z);
            left += z.re * z.re + z.im * z.im;
            z = get(b, i, j);
            right += i >= n ? z.re * z.re + z.im * z.im : 0.0;
          }
          NL_CHECK_F64(fabs(left - right), <, 1e-9 * (1.0 + right));
        }
      }
      tol = 1e-8 * (1.0 + most);
      NL_CHECK_MSG(worst < tol, "gelsd %d x %d rank %d: %g", (int)m, (int)n,
                   (int)rank, worst);
    }
    NL_CHECK_MSG(around(a, sa) && around(b, sb) && around(s, ss),
                 "gelsd %d x %d", (int)m, (int)n);
    drop(a);
    drop(full);
    drop(svd);
    drop(b);
    drop(b0);
    drop(s);
    drop(e);
    drop(u);
    drop(vt);
  }
  NL_CHECK(deficient > 10 && cut > 10);
}

/* LAPACK refuses a NaN in the data: no result, and nothing left from the
   memory of the new arrays */
static void testNanInfo(void) {
  int round;
  for (round = 0; round < 8; round++) {
    const int dtype = DTYPES[round % 2], inB = round / 2 % 2;
    const int64_t m = round / 4 % 2 ? 3 : 5, n = 4, k = m < n ? m : n;
    nl_Array *a = matrix(dtype, m, n);
    nl_Array *s = vector1(NL_FLOAT64, k), *u = matrix(dtype, m, m);
    nl_Array *vt = matrix(dtype, n, n), *all[3];
    char *sa, *sb, *snap[3];
    int64_t i, j, info = -99, rank = -99;
    int l;
    nl_Array *rhs = filled(view(dtype, 2, m > n ? m : n, 2, 1, 7));
    put(inB ? rhs : a, 1, 1, cz(NAN, 1.0));
    sa = snapshot(a);
    sb = snapshot(rhs);
    all[0] = s;
    all[1] = u;
    all[2] = vt;
    for (l = 0; l < 3; l++) {
      snap[l] = snapshot(all[l]);
      for (j = 0; j < columns(all[l]); j++)
        for (i = 0; i < rows(all[l]); i++)
          expect(snap[l], all[l], i, j, cz(NAN, NAN));
    }
    if (!inB) {
      NL_CHECK_I64(be_gesdd(BE_ALLVECTORS, a, s, u, vt, NULL, &info), ==,
                   NL_OK);
      NL_CHECK_I64(info, ==, -4);
      NL_CHECK(same(u, snap[1]) && same(vt, snap[2]));
      filled(s);
    } else {
      free(snap[1]);
      free(snap[2]);
    }
    NL_CHECK_I64(be_gelsd(a, rhs, s, 0.0, NULL, &rank, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, inB ? -6 : -4);
    NL_CHECK_I64(rank, ==, 0);
    NL_CHECK(same(s, snap[0]) && same(a, sa) && same(rhs, sb));
    drop(a);
    drop(rhs);
    drop(s);
    drop(u);
    drop(vt);
  }
}

/* The largest difference between the first n columns of a and b */
static double apart(const nl_Array *a, const nl_Array *b, int64_t n) {
  double worst = 0.0;
  int64_t i, j;
  for (j = 0; j < n; j++)
    for (i = 0; i < rows(a); i++)
      worst = fmax(worst, absOne(nl_csub(get(a, i, j), get(b, i, j))));
  return worst;
}

static void testQr(void) {
  int round;
  for (round = 0; round < ROUNDS; round++) {
    const int dtype = DTYPES[round % 2];
    const int64_t m = order(round), n = order(round), k = m < n ? m : n;
    const int64_t few = rnd(0, k);
    nl_Array *a = anyRank(dtype, m, n), *full = copied(a, m, n);
    nl_Array *tau = vector1(dtype, k), *q, *part, *tau1;
    char *sa = snapshot(a), *st = snapshot(tau), *sq;
    double worst = 0.0;
    int64_t i, j, l, info = -99;
    NL_CHECK_I64(be_geqrf(a, tau, NULL, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, 0);
    NL_CHECK(around(a, sa) && around(tau, st));
    /* all columns of Q */
    q = copied(a, m, m);
    sq = snapshot(q);
    st = snapshot(tau);
    info = -99;
    NL_CHECK_I64(be_orgqr(q, tau, NULL, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, 0);
    NL_CHECK(around(q, sq) && same(tau, st));
    NL_CHECK_F64(orthonormal(q, 0), <, 1e-12);
    for (j = 0; j < n; j++)
      for (i = 0; i < m; i++) {
        nl_Complex z = get(full, i, j);
        for (l = 0; l <= j && l < k; l++)
          z = nl_csub(z, nl_cmul(get(q, i, l), get(a, l, j)));
        worst = fmax(worst, absOne(z));
      }
    NL_CHECK_MSG(worst < 1e-10 * (double)(m + n + 1), "qr %d x %d: %g",
                 (int)m, (int)n, worst);
    /* k columns in place of the reflectors, and with fewer of them */
    part = copied(a, m, k);
    NL_CHECK_I64(be_orgqr(part, tau, NULL, &info), ==, NL_OK);
    NL_CHECK_F64(apart(part, q, k), <, 1e-12);
    drop(part);
    part = copied(a, m, k);
    tau1 = vector1(dtype, few);
    for (l = 0; l < few; l++)
      put(tau1, l, 0, get(tau, l, 0));
    NL_CHECK_I64(be_orgqr(part, tau1, NULL, &info), ==, NL_OK);
    NL_CHECK_F64(apart(part, q, few), <, 1e-12);
    NL_CHECK_F64(orthonormal(part, 0), <, 1e-12);
    drop(a);
    drop(full);
    drop(tau);
    drop(tau1);
    drop(part);
    drop(q);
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
  nl_Array *w = vector1(NL_COMPLEX128, 3), *y = vector1(NL_FLOAT64, 3);
  nl_Array *a2 = matrix(NL_FLOAT64, 3, 3), *all[9];
  char *snap[9];
  const int ONE = BE_ECONOMY, NOV = BE_NOVECTORS;
  int64_t info = -99, rank = -99;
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
  all[6] = w;
  all[7] = y;
  all[8] = a2;
  for (k = 0; k < 9; k++)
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
  REFUSED(be_geev(i64, p, x, NULL, NULL, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_geev(a, x, NULL, NULL, NULL, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_geev(z, w, x, NULL, NULL, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_geev(a, w, x, NULL, NULL, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_geev(a, x, w, NULL, NULL, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_geev(z, x, NULL, NULL, NULL, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_geev(a, x, y, z, NULL, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_geev(z, w, NULL, NULL, a, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_syevd(U, 0, i64, x, NULL, &info), NL_EINVAL);
  REFUSED(be_syevd(U, 0, z, w, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd(NOV, i64, x, NULL, NULL, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd(NOV, z, w, NULL, NULL, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd(ONE, a, x, z, a2, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd(ONE, a, x, a2, z, NULL, &info), NL_EINVAL);
  REFUSED(be_gelsd(i64, x, y, 0.0, NULL, &rank, &info), NL_EINVAL);
  REFUSED(be_gelsd(i64, i64, y, 0.0, NULL, &rank, &info), NL_EINVAL);
  REFUSED(be_gelsd(a, w, y, 0.0, NULL, &rank, &info), NL_EINVAL);
  REFUSED(be_gelsd(z, w, w, 0.0, NULL, &rank, &info), NL_EINVAL);
  REFUSED(be_geqrf(i64, p, NULL, &info), NL_EINVAL);
  REFUSED(be_geqrf(a, w, NULL, &info), NL_EINVAL);
  REFUSED(be_geqrf(z, x, NULL, &info), NL_EINVAL);
  REFUSED(be_orgqr(i64, p, NULL, &info), NL_EINVAL);
  REFUSED(be_orgqr(a, w, NULL, &info), NL_EINVAL);
  REFUSED(be_orgqr(z, x, NULL, &info), NL_EINVAL);
  /* rcond */
  REFUSED(be_gelsd(a, x, y, 1.0, NULL, &rank, &info), NL_EINVAL);
  REFUSED(be_gelsd(a, x, y, NAN, NULL, &rank, &info), NL_EINVAL);
  /* letters, and U and VT that do not go with them */
  REFUSED(be_gesdd('O', a, x, a2, a2, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd('n', a, x, NULL, NULL, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd(NOV, a, x, a2, NULL, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd(NOV, a, x, NULL, a2, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd(ONE, a, x, a2, NULL, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd(ONE, a, x, NULL, a2, NULL, &info), NL_EINVAL);
  REFUSED(be_syevd('u', 0, a, x, NULL, &info), NL_EINVAL);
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
  REFUSED(be_geev(turned, x, y, NULL, NULL, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_geev(a, step, y, NULL, NULL, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_geev(a, x, step, NULL, NULL, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_geev(a, x, y, turned, NULL, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_geev(a, x, y, NULL, turned, NULL, &info, NULL), NL_EINVAL);
  REFUSED(be_syevd(U, 0, turned, x, NULL, &info), NL_EINVAL);
  REFUSED(be_syevd(U, 0, a, step, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd(NOV, turned, x, NULL, NULL, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd(NOV, a, step, NULL, NULL, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd(ONE, a, x, turned, a2, NULL, &info), NL_EINVAL);
  REFUSED(be_gesdd(ONE, a, x, a2, turned, NULL, &info), NL_EINVAL);
  REFUSED(be_gelsd(turned, x, y, 0.0, NULL, &rank, &info), NL_EINVAL);
  REFUSED(be_gelsd(a, step, y, 0.0, NULL, &rank, &info), NL_EINVAL);
  REFUSED(be_gelsd(a, x, step, 0.0, NULL, &rank, &info), NL_EINVAL);
  REFUSED(be_geqrf(turned, x, NULL, &info), NL_EINVAL);
  REFUSED(be_geqrf(a, step, NULL, &info), NL_EINVAL);
  REFUSED(be_orgqr(turned, x, NULL, &info), NL_EINVAL);
  REFUSED(be_orgqr(a, step, NULL, &info), NL_EINVAL);
  /* shapes */
  REFUSED(be_gesdd(NOV, x, x, NULL, NULL, NULL, &info), NL_ESHAPE);
  REFUSED(be_gesdd(NOV, wide, x4, NULL, NULL, NULL, &info), NL_ESHAPE);
  REFUSED(be_gesdd(NOV, tall, x4, NULL, NULL, NULL, &info), NL_ESHAPE);
  REFUSED(be_gesdd(NOV, a, a2, NULL, NULL, NULL, &info), NL_ESHAPE);
  REFUSED(be_gesdd(ONE, tall, x, a2, a2, NULL, &info), NL_ESHAPE);
  REFUSED(be_gesdd(ONE, wide, x, a2, a2, NULL, &info), NL_ESHAPE);
  REFUSED(be_gesdd(ONE, tall, x, tall, tall, NULL, &info), NL_ESHAPE);
  REFUSED(be_gesdd(BE_ALLVECTORS, tall, x, tall, a2, NULL, &info),
          NL_ESHAPE);
  REFUSED(be_gesdd(BE_ALLVECTORS, wide, x, a2, wide, NULL, &info),
          NL_ESHAPE);
  REFUSED(be_gelsd(x, x, y, 0.0, NULL, &rank, &info), NL_ESHAPE);
  REFUSED(be_gelsd(wide, x, y, 0.0, NULL, &rank, &info), NL_ESHAPE);
  REFUSED(be_gelsd(tall, x, y, 0.0, NULL, &rank, &info), NL_ESHAPE);
  REFUSED(be_gelsd(a, x4, y, 0.0, NULL, &rank, &info), NL_ESHAPE);
  REFUSED(be_gelsd(a, x, x4, 0.0, NULL, &rank, &info), NL_ESHAPE);
  REFUSED(be_geqrf(x, x, NULL, &info), NL_ESHAPE);
  REFUSED(be_geqrf(wide, x4, NULL, &info), NL_ESHAPE);
  REFUSED(be_geqrf(tall, x4, NULL, &info), NL_ESHAPE);
  REFUSED(be_orgqr(x, x, NULL, &info), NL_ESHAPE);
  REFUSED(be_orgqr(a, a2, NULL, &info), NL_ESHAPE);
  REFUSED(be_orgqr(wide, x, NULL, &info), NL_ESHAPE);
  REFUSED(be_orgqr(tall, x4, NULL, &info), NL_ESHAPE);
  REFUSED(be_geev(wide, x4, x4, NULL, NULL, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_geev(tall, x, y, NULL, NULL, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_geev(a, x4, y, NULL, NULL, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_geev(a, x, x4, NULL, NULL, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_geev(a, turned, y, NULL, NULL, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_geev(a, x, y, wide, NULL, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_geev(a, x, y, NULL, tall, NULL, &info, NULL), NL_ESHAPE);
  REFUSED(be_syevd(U, 0, wide, x4, NULL, &info), NL_ESHAPE);
  REFUSED(be_syevd(U, 0, tall, x, NULL, &info), NL_ESHAPE);
  REFUSED(be_syevd(U, 0, a, x4, NULL, &info), NL_ESHAPE);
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
  nl_testFailAlloc(1);
  REFUSED(be_geev(a, x, y, NULL, NULL, NULL, &info, NULL), NL_ENOMEM);
  nl_testFailAlloc(1);
  REFUSED(be_syevd(U, 1, a, x, NULL, &info), NL_ENOMEM);
  nl_testFailAlloc(1);
  REFUSED(be_gesdd(ONE, a, x, a2, a2, NULL, &info), NL_ENOMEM);
  nl_testFailAlloc(1);
  REFUSED(be_gelsd(a, x, y, 0.0, NULL, &rank, &info), NL_ENOMEM);
  nl_testFailAlloc(1);
  REFUSED(be_geqrf(a, x, NULL, &info), NL_ENOMEM);
  nl_testFailAlloc(1);
  REFUSED(be_orgqr(a, x, NULL, &info), NL_ENOMEM);
  nl_testFailAlloc(0);
#endif
#undef REFUSED

  NL_CHECK_F64(r, ==, -1.0);
  NL_CHECK_I64(rank, ==, 0);
  for (k = 0; k < 9; k++)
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
  drop(w);
  drop(y);
  drop(a2);
}

/* ---- The thread-exit hook (G62) ------------------------------------------ */

#define ROUTINES 14

/* One routine per thread: each must have armed the hook itself */
static void oneRoutine(void *arg) {
  nl_Array *a = matrix(NL_FLOAT64, 3, 3), *x = vector1(NL_FLOAT64, 3);
  nl_Array *y = vector1(NL_FLOAT64, 3), *p = vector1(NL_INT64, 3);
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
  case 8: st = be_geev(a, x, y, NULL, NULL, NULL, &info, NULL); break;
  case 9: st = be_syevd(BE_UPPER, 0, a, x, NULL, &info); break;
  case 10: st = be_gesdd(BE_NOVECTORS, a, x, NULL, NULL, NULL, &info); break;
  case 11: st = be_gelsd(a, x, y, 0.0, NULL, &k, &info); break;
  case 12: st = be_geqrf(a, x, NULL, &info); break;
  case 13: st = be_orgqr(a, x, NULL, &info); break;
  default: break;
  }
  NL_CHECK_I64(st, ==, NL_OK);
  drop(a);
  drop(x);
  drop(y);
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
  NL_RUN(testGeev);
  NL_RUN(testEigInfo);
  NL_RUN(testNotFinite);
  NL_RUN(testSyevd);
  NL_RUN(testGesdd);
  NL_RUN(testGelsd);
  NL_RUN(testNanInfo);
  NL_RUN(testQr);
  NL_RUN(testRefused);
  NL_RUN(testArmed);
  nl_memStats(&after);
  NL_CHECK_I64(after.liveBytes, ==, before.liveBytes);
  return nlt_finish();
}
