/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_backend_blas.c - arrays as vectors and matrices of BLAS and LAPACK,
** the BLAS routines and the workspace of LAPACK (be-mkl; design section
** 10, #59, #68, #115, #225, #291; G121)
**
** - The functions that turn a view into an address and an increment or a
**   leading dimension, against the definition: BLAS must find every
**   element where the view has it, and a view is refused only if no
**   leading dimension does that.
** - Every BLAS routine against its formula on small integers, which makes
**   the results exact, in random lengths (also 0) and strides of either
**   sign. Around and between the elements lies a filler: a call must
**   change the elements it writes and nothing else.
** - The way of belapack.h through the Fortran interface, with routines
**   that have one, two and three workspaces.
*/

#include "nlport.h"

#include <float.h>
#include <math.h>

#include "bebase.h"
#include "beblas.h"
#include "belapack.h"
#include "bemkl.h"
#include "nldtype.h"
#include "nltest.h"

/* ---- Random numbers ------------------------------------------------------ */

static uint64_t state = 20270102;

static uint64_t next64(void) {
  uint64_t z = (state += 0x9e3779b97f4a7c15u);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
  return z ^ (z >> 31);
}

static int64_t rnd(int64_t lo, int64_t hi) {
  return lo + (int64_t)(next64() % (uint64_t)(hi - lo + 1));
}

/* -8 ... 8 without 0, so that sums and products are exact */
static double small(void) {
  const int64_t v = rnd(-8, 7);
  return (double)(v >= 0 ? v + 1 : v);
}

/* ---- Views with a filler around them ------------------------------------- */

#define FILL 1000003.0

/* The shapes and strides (in elements) of this file have up to 2 axes */
static nl_Array *view(int dtype, int32_t ndim, int64_t n1, int64_t n2,
                      int64_t s1, int64_t s2) {
  const int64_t es = (int64_t)nl_dtype(dtype)->size;
  const int64_t shape[2] = {n1, n2}, strides[2] = {s1 * es, s2 * es};
  int64_t low = 0, span = 1, k;
  nl_Buffer *b;
  nl_Array *a = malloc(sizeof(nl_ArrayStore));
  int32_t i;
  for (i = 0; i < ndim; i++) {
    const int64_t ext = shape[i] > 0
      ? (shape[i] - 1) * strides[i] / es : 0;
    low += ext < 0 ? -ext : 0;
    span += ext < 0 ? -ext : ext;
  }
  if (a == NULL
      || nl_bufferNew((size_t)((span + 8) * es), 0, NULL, &b) != NL_OK
      || nl_arrayView(a, b, (low + 4) * es, dtype, ndim, shape, strides, 0)
         != NL_OK)
    abort();
  nl_bufferRelease(b);
  for (k = 0; k < (span + 8) * es / 8; k++)
    ((double *)(void *)a->buffer->data)[k] = FILL;
  return a;
}

static void drop(nl_Array *a) {
  nl_arrayRelease(a);
  free(a);
}

/* The address of the element (i, j), counted from 0 */
static char *at(const nl_Array *a, int64_t i, int64_t j) {
  const int64_t *s = nl_arrayStrides(a);
  return nl_arrayData(a) + i * s[0] + (a->ndim > 1 ? j * s[1] : 0);
}

static nl_Complex readAt(int dtype, const char *p) {
  nl_Complex z = {0.0, 0.0};
  memcpy(&z, p, dtype == NL_FLOAT64 ? 8 : 16);
  return z;
}

static nl_Complex get(const nl_Array *a, int64_t i, int64_t j) {
  return readAt(a->dtype, at(a, i, j));
}

static void put(const nl_Array *a, int64_t i, int64_t j, nl_Complex z) {
  memcpy(at(a, i, j), &z, a->dtype == NL_FLOAT64 ? 8 : 16);
}

static int64_t columns(const nl_Array *a) {
  return a->ndim > 1 ? nl_arrayShape(a)[1] : 1;
}

/* Every element a small integer; returns a */
static nl_Array *filled(nl_Array *a) {
  int64_t i, j;
  for (j = 0; j < columns(a); j++)
    for (i = 0; i < nl_arrayShape(a)[0]; i++)
      put(a, i, j, nl_complex(small(), small()));
  return a;
}

/* A copy of the whole memory of a, into which the expected elements are
   written before the call */
static char *snapshot(const nl_Array *a) {
  char *s = malloc(a->buffer->size);
  if (s == NULL)
    abort();
  memcpy(s, a->buffer->data, a->buffer->size);
  return s;
}

static void expect(char *snap, const nl_Array *a, int64_t i, int64_t j,
                   nl_Complex z) {
  memcpy(snap + (at(a, i, j) - a->buffer->data), &z,
         a->dtype == NL_FLOAT64 ? 8 : 16);
}

/* 1 if the whole memory of a has the numbers of the snapshot, which is
   freed */
static int same(const nl_Array *a, char *snap) {
  size_t k;
  int ok = 1;
  for (k = 0; k < a->buffer->size; k += 8) {
    double x, y;
    memcpy(&x, a->buffer->data + k, 8);
    memcpy(&y, snap + k, 8);
    if (!(x == y || (x != x && y != y)))
      ok = 0;
  }
  free(snap);
  return ok;
}

/* The complex operations of the formulas; a float64 array has the
   imaginary part 0 throughout */
static nl_Complex cz(double re, double im) {
  return nl_complex(re, im);
}

static nl_Complex conjIf(int conj, nl_Complex z) {
  return conj ? cz(z.re, -z.im) : z;
}

static nl_Complex mulAdd(nl_Complex a, nl_Complex b, nl_Complex c) {
  return nl_cadd(nl_cmul(a, b), c);
}

static const int DTYPES[2] = {NL_FLOAT64, NL_COMPLEX128};

/* A scalar for dtype: its imaginary part counts only for complex128, and
   for float64 a call gets one that it must not read */
static nl_Complex scalar(int dtype, double re, double im) {
  return dtype == NL_FLOAT64 ? cz(re, 0.0) : cz(re, im);
}

static nl_Complex passed(int dtype, nl_Complex z) {
  return dtype == NL_FLOAT64 ? cz(z.re, 77.0) : z;
}

/* A stride of either sign, not 0 */
static int64_t anyStride(void) {
  const int64_t s = rnd(1, 3);
  return rnd(0, 1) ? s : -s;
}

static nl_Array *vector(int dtype, int64_t n) {
  return filled(view(dtype, 1, n, 1, anyStride(), 0));
}

static nl_Array *matrix(int dtype, int64_t m, int64_t n) {
  return filled(view(dtype, 2, m, n, 1, (m > 0 ? m : 1) + rnd(0, 2)));
}

/* ---- Vectors ------------------------------------------------------------- */

static void testVector(void) {
  int64_t n, s;
  int d;
  for (d = 0; d < 2; d++)
    for (n = 0; n <= 4; n++)
      for (s = -3; s <= 3; s++) {
        nl_Array *x = view(DTYPES[d], 1, n, 1, s, 0);
        const int64_t es = (int64_t)nl_dtype(DTYPES[d])->size;
        const char *why = "unset";
        be_Vector v;
        int64_t i;
        int st = be_blasTwo(x, &v, &why), ok = 1;
        if (n > 1 && s == 0) {
          NL_CHECK_I64(st, ==, NL_EINVAL);
          NL_CHECK_STR(why, "its elements share memory (stride 0)");
          NL_CHECK_I64(be_blasOne(x, &v, NULL), ==, NL_EINVAL);
          drop(x);
          continue;
        }
        NL_CHECK_I64(st, ==, NL_OK);
        NL_CHECK_STR(why, NULL);
        NL_CHECK_I64(v.n, ==, n);
        NL_CHECK_I64(v.inc, ==, n > 1 ? s : 1);
        /* BLAS: element i at i * inc, for a negative inc at
           (i - (n - 1)) * inc */
        for (i = 0; i < n; i++)
          if ((char *)v.p + (v.inc < 0 ? i - (n - 1) : i) * v.inc * es
              != at(x, i, 0))
            ok = 0;
        NL_CHECK_MSG(ok, "be_blasTwo n %d stride %d", (int)n, (int)s);
        NL_CHECK_I64(be_blasOne(x, &v, NULL), ==, NL_OK);
        NL_CHECK_I64(v.inc, >, 0);
        for (i = 0; i < n; i++)
          if ((char *)v.p + i * v.inc * es
              != at(x, be_iamaxBack(i + 1, x) - 1, 0))
            ok = 0;
        NL_CHECK_MSG(ok, "be_blasOne n %d stride %d", (int)n, (int)s);
        NL_CHECK_I64(be_iamaxBack(0, x), ==, 0);
        drop(x);
      }
}

/* ---- Matrices ------------------------------------------------------------ */

/* 1 if LAPACK finds every element of a with the leading dimension ld */
static int fits(const nl_Array *a, const char *p, int64_t ld) {
  const int64_t es = (int64_t)nl_dtype(a->dtype)->size;
  int64_t i, j;
  for (j = 0; j < columns(a); j++)
    for (i = 0; i < nl_arrayShape(a)[0]; i++)
      if (p + (i + j * ld) * es != at(a, i, j))
        return 0;
  return 1;
}

static void testMatrix(void) {
  int64_t m, n, s1, s2, accepted = 0, refused = 0;
  for (m = 0; m <= 3; m++)
    for (n = 0; n <= 3; n++)
      for (s1 = -4; s1 <= 4; s1++)
        for (s2 = -4; s2 <= 4; s2++) {
          nl_Array *a = view(NL_COMPLEX128, 2, m, n, s1, s2);
          const char *why = "unset";
          be_Matrix x;
          const int64_t lowest = m > 1 ? m : 1;
          if (be_matrix(a, &x, &why) == NL_OK) {
            accepted++;
            NL_CHECK_MSG(why == NULL && x.m == m && x.n == n
                         && x.ld >= lowest
                         && fits(a, (const char *)x.p, x.ld),
                         "%dx%d, strides %d, %d: ld %d", (int)m, (int)n,
                         (int)s1, (int)s2, (int)x.ld);
          } else {
            /* no leading dimension at all would do */
            int64_t ld;
            int some = 0;
            refused++;
            for (ld = lowest; ld <= 8; ld++)
              some |= fits(a, nl_arrayData(a), ld);
            NL_CHECK_MSG(!some && why != NULL, "%dx%d, strides %d, %d: "
                         "refused", (int)m, (int)n, (int)s1, (int)s2);
          }
          drop(a);
        }
  NL_CHECK_I64(accepted, >, 0);
  NL_CHECK_I64(refused, >, 0);
}

/* The views of the table in design section 10, with the reasons */
static void testReasons(void) {
  static const struct {
    int32_t ndim;
    int64_t m, n, s1, s2;
    int status, columnsStatus;
    const char *why;
  } c[] = {
    {2, 4, 3, 1, 4, NL_OK, NL_OK, NULL},
    {2, 2, 3, 1, 4, NL_OK, NL_OK, NULL},
    {2, 3, 4, 4, 1, NL_EINVAL, NL_EINVAL,
     "the elements of a column are not next to each other in memory"},
    {2, 2, 3, 2, 4, NL_EINVAL, NL_EINVAL,
     "the elements of a column are not next to each other in memory"},
    {2, 4, 3, 1, -4, NL_EINVAL, NL_EINVAL,
     "its columns are in reverse order in memory"},
    {2, 4, 3, 1, 0, NL_EINVAL, NL_EINVAL, "its columns share memory"},
    {2, 4, 3, 1, 3, NL_EINVAL, NL_EINVAL, "its columns share memory"},
    {1, 4, 1, 1, 0, NL_ESHAPE, NL_OK, "it must have 2 axes"},
    {1, 4, 1, 2, 0, NL_ESHAPE, NL_EINVAL, "it must have 2 axes"},
    {1, 4, 1, -1, 0, NL_ESHAPE, NL_EINVAL, "it must have 2 axes"},
    {1, 1, 1, 3, 0, NL_ESHAPE, NL_OK, "it must have 2 axes"},
    {1, 0, 1, 3, 0, NL_ESHAPE, NL_OK, "it must have 2 axes"},
  };
  size_t k;
  for (k = 0; k < sizeof c / sizeof c[0]; k++) {
    nl_Array *a = view(NL_FLOAT64, c[k].ndim, c[k].m, c[k].n, c[k].s1,
                       c[k].s2);
    const char *why = "unset";
    be_Matrix x;
    be_Vector v;
    NL_CHECK_I64(be_matrix(a, &x, &why), ==, c[k].status);
    NL_CHECK_STR(why, c[k].why);
    NL_CHECK_I64(be_columns(a, &x, &why), ==, c[k].columnsStatus);
    if (c[k].columnsStatus == NL_OK)
      NL_CHECK_MSG(why == NULL && x.m == c[k].m && x.n == c[k].n
                   && x.p == nl_arrayData(a) && x.ld >= (x.m > 1 ? x.m : 1),
                   "case %d", (int)k);
    if (c[k].ndim == 2) {
      NL_CHECK_I64(be_blasOne(a, &v, &why), ==, NL_ESHAPE);
      NL_CHECK_STR(why, "it must have 1 axis");
    }
    /* released: no function touches the memory */
    nl_arrayRelease(a);
    NL_CHECK_I64(be_matrix(a, &x, &why), ==, NL_EINVAL);
    NL_CHECK_STR(why, "the array was released");
    NL_CHECK_I64(be_columns(a, &x, &why), ==, NL_EINVAL);
    NL_CHECK_I64(be_blasOne(a, &v, &why), ==, NL_EINVAL);
    NL_CHECK_STR(why, "the array was released");
    drop(a);
  }
  {
    const int64_t shape[3] = {2, 2, 2};
    nl_ArrayStore t;
    const char *why = NULL;
    be_Matrix x;
    NL_CHECK_I64(nl_arrayNew(&t.a, NL_FLOAT64, 3, shape, 0, NULL), ==,
                 NL_OK);
    NL_CHECK_I64(be_matrix(&t.a, &x, &why), ==, NL_ESHAPE);
    NL_CHECK_I64(be_columns(&t.a, &x, &why), ==, NL_ESHAPE);
    NL_CHECK_STR(why, "it must have 1 or 2 axes");
    nl_arrayRelease(&t.a);
  }
}

/* Increments and leading dimensions beyond 2^32 come out in full. The
   address is made up, nothing is read there. */
static void testLarge(void) {
  const int64_t inc = ((int64_t)1 << 33) + 1;
  const int64_t n1 = 3, s1 = -8 * inc, n2[2] = {5, 3}, s2[2] = {8, 8 * inc};
  nl_Foreign f = {NULL, NL_FLOAT64, 1, &n1, &s1, 0, NULL, NULL};
  nl_ArrayStore a;
  const char *why;
  be_Vector v;
  be_Matrix m;
  f.data = (void *)(uintptr_t)((uint64_t)1 << 45);
  NL_CHECK_I64(nl_arrayFromForeign(&a.a, &f, NULL, &why), ==, NL_OK);
  NL_CHECK_I64(be_blasTwo(&a.a, &v, NULL), ==, NL_OK);
  NL_CHECK_I64(v.inc, ==, -inc);
  NL_CHECK_I64((char *)f.data - (char *)v.p, ==, 2 * 8 * inc);
  NL_CHECK_I64(be_blasOne(&a.a, &v, NULL), ==, NL_OK);
  NL_CHECK_I64(v.inc, ==, inc);
  nl_arrayRelease(&a.a);
  f.ndim = 2;
  f.shape = n2;
  f.strides = s2;
  NL_CHECK_I64(nl_arrayFromForeign(&a.a, &f, NULL, &why), ==, NL_OK);
  NL_CHECK_I64(be_matrix(&a.a, &m, NULL), ==, NL_OK);
  NL_CHECK_I64(m.ld, ==, inc);
  nl_arrayRelease(&a.a);
}

/* ---- BLAS level 1 -------------------------------------------------------- */

static double absOne(nl_Complex z) {
  return fabs(z.re) + fabs(z.im);
}

static void testOneVector(void) {
  int round;
  for (round = 0; round < 400; round++) {
    const int dtype = DTYPES[round % 2];
    const int64_t n = rnd(0, 4) ? rnd(0, 40) : rnd(0, 2);
    nl_Array *x = vector(dtype, n);
    const int turned = n > 1 && nl_arrayStrides(x)[0] < 0;
    const nl_Complex a = scalar(dtype, 3.0, -2.0);
    double sum = 0.0, sq = 0.0, r = -1.0, best = -1.0;
    int64_t i, k = -1, want = 0;
    char *snap = snapshot(x);
    for (i = 0; i < n; i++) {
      const nl_Complex z = get(x, i, 0);
      sum += absOne(z);
      sq += z.re * z.re + z.im * z.im;
      if (absOne(z) > best || (turned && absOne(z) == best)) {
        best = absOne(z);
        want = i + 1;
      }
    }
    NL_CHECK_I64(be_asum(x, &r), ==, NL_OK);
    NL_CHECK_F64(r, ==, sum);
    NL_CHECK_I64(be_nrm2(x, &r), ==, NL_OK);
    NL_CHECK_F64(fabs(r - sqrt(sq)), <=, 4 * DBL_EPSILON * sqrt(sq));
    NL_CHECK_I64(be_iamax(x, &k), ==, NL_OK);
    NL_CHECK_I64(k, ==, want);
    NL_CHECK(same(x, snap));
    snap = snapshot(x);
    for (i = 0; i < n; i++)
      expect(snap, x, i, 0, nl_cmul(a, get(x, i, 0)));
    NL_CHECK_I64(be_scal(passed(dtype, a), 0, x), ==, NL_OK);
    NL_CHECK(same(x, snap));
    snap = snapshot(x);
    for (i = 0; i < n; i++)
      expect(snap, x, i, 0, cz(-2.0 * get(x, i, 0).re,
                               -2.0 * get(x, i, 0).im));
    NL_CHECK_I64(be_scal(cz(-2.0, 77.0), 1, x), ==, NL_OK);
    NL_CHECK(same(x, snap));
    drop(x);
  }
}

/* A real factor leaves the other part alone, a complex one does not */
static void testScalInf(void) {
  nl_Array *x = view(NL_COMPLEX128, 1, 1, 1, 1, 0);
  put(x, 0, 0, cz(INFINITY, 1.0));
  NL_CHECK_I64(be_scal(cz(2.0, 0.0), 1, x), ==, NL_OK);
  NL_CHECK_F64(get(x, 0, 0).re, ==, INFINITY);
  NL_CHECK_F64(get(x, 0, 0).im, ==, 2.0);
  drop(x);
}

static void testTwoVectors(void) {
  int round;
  for (round = 0; round < 400; round++) {
    const int dtype = DTYPES[round % 2];
    const int64_t n = rnd(0, 4) ? rnd(0, 40) : rnd(0, 2);
    nl_Array *x = vector(dtype, n), *y = vector(dtype, n);
    const nl_Complex a = scalar(dtype, 2.0, -3.0);
    nl_Complex r = {-1.0, -1.0};
    char *snapX = snapshot(x), *snapY = snapshot(y);
    int64_t i;
    int conj;
    for (conj = 0; conj < 2; conj++) {
      nl_Complex sum = {0.0, 0.0};
      for (i = 0; i < n; i++)
        sum = mulAdd(conjIf(conj, get(x, i, 0)), get(y, i, 0), sum);
      NL_CHECK_I64(be_dot(conj, x, y, &r), ==, NL_OK);
      NL_CHECK_F64(r.re, ==, sum.re);
      NL_CHECK_F64(r.im, ==, sum.im);
    }
    for (i = 0; i < n; i++)
      expect(snapY, y, i, 0, mulAdd(a, get(x, i, 0), get(y, i, 0)));
    NL_CHECK_I64(be_axpy(passed(dtype, a), x, y), ==, NL_OK);
    NL_CHECK(same(y, snapY));
    snapY = snapshot(y);
    for (i = 0; i < n; i++)
      expect(snapY, y, i, 0, get(x, i, 0));
    NL_CHECK_I64(be_copy(x, y), ==, NL_OK);
    NL_CHECK(same(y, snapY));
    NL_CHECK(same(x, snapX));
    drop(x);
    drop(y);
  }
}

/* ---- BLAS levels 2 and 3 ------------------------------------------------- */

static const int OPS[3] = {BE_NOTRANS, BE_TRANS, BE_CONJTRANS};

/* The element (i, j) of op(a) */
static nl_Complex opGet(const nl_Array *a, int op, int64_t i, int64_t j) {
  return op == BE_NOTRANS ? get(a, i, j)
    : conjIf(op == BE_CONJTRANS, get(a, j, i));
}

/* beta, in every fourth round 0: the old elements are then NaN and must
   not be read; in another fourth only its real part is 0 */
static nl_Complex someBeta(int round, const nl_Array *y) {
  int64_t i, j;
  if (round / 2 % 4 != 0)
    return scalar(y->dtype, round / 2 % 4 == 1 ? 0.0 : -2.0, 1.0);
  for (j = 0; j < columns(y); j++)
    for (i = 0; i < nl_arrayShape(y)[0]; i++)
      put(y, i, j, cz(NAN, NAN));
  return cz(0.0, 0.0);
}

/* alpha sum + beta old, without old for beta 0 */
static nl_Complex result(nl_Complex alpha, nl_Complex sum, nl_Complex beta,
                         nl_Complex old) {
  nl_Complex z = nl_cmul(alpha, sum);
  return beta.re == 0.0 && beta.im == 0.0 ? z : mulAdd(beta, old, z);
}

static void testGemv(void) {
  int round;
  for (round = 0; round < 600; round++) {
    const int dtype = DTYPES[round % 2], op = OPS[rnd(0, 2)];
    const int64_t m = rnd(0, 9), n = rnd(0, 9);
    const int64_t rows = op == BE_NOTRANS ? m : n;
    const int64_t cols = op == BE_NOTRANS ? n : m;
    nl_Array *a = matrix(dtype, m, n), *x = vector(dtype, cols);
    nl_Array *y = vector(dtype, rows);
    const nl_Complex alpha = scalar(dtype, 2.0, 1.0);
    const nl_Complex beta = someBeta(round, y);
    char *snapA = snapshot(a), *snapX = snapshot(x), *snapY = snapshot(y);
    int64_t i, j;
    for (i = 0; i < rows; i++) {
      nl_Complex sum = {0.0, 0.0};
      for (j = 0; j < cols; j++)
        sum = mulAdd(opGet(a, op, i, j), get(x, j, 0), sum);
      expect(snapY, y, i, 0, result(alpha, sum, beta, get(y, i, 0)));
    }
    NL_CHECK_I64(be_gemv(op, passed(dtype, alpha), a, x,
                         passed(dtype, beta), y), ==, NL_OK);
    NL_CHECK_MSG(same(y, snapY), "gemv %c %dx%d, round %d", op, (int)m,
                 (int)n, round);
    NL_CHECK(same(a, snapA));
    NL_CHECK(same(x, snapX));
    drop(a);
    drop(x);
    drop(y);
  }
}

static void testGer(void) {
  int round;
  for (round = 0; round < 400; round++) {
    const int dtype = DTYPES[round % 2], conj = (int)rnd(0, 1);
    const int64_t m = rnd(0, 9), n = rnd(0, 9);
    nl_Array *a = matrix(dtype, m, n), *x = vector(dtype, m);
    nl_Array *y = vector(dtype, n);
    const nl_Complex alpha = scalar(dtype, -1.0, 2.0);
    char *snapA = snapshot(a), *snapX = snapshot(x), *snapY = snapshot(y);
    int64_t i, j;
    for (j = 0; j < n; j++)
      for (i = 0; i < m; i++)
        expect(snapA, a, i, j,
               mulAdd(alpha, nl_cmul(get(x, i, 0),
                                     conjIf(conj, get(y, j, 0))),
                      get(a, i, j)));
    NL_CHECK_I64(be_ger(conj, passed(dtype, alpha), x, y, a), ==, NL_OK);
    NL_CHECK_MSG(same(a, snapA), "ger %dx%d, round %d", (int)m, (int)n,
                 round);
    NL_CHECK(same(x, snapX));
    NL_CHECK(same(y, snapY));
    drop(a);
    drop(x);
    drop(y);
  }
}

static void testGemm(void) {
  int round;
  for (round = 0; round < 600; round++) {
    const int dtype = DTYPES[round % 2];
    const int opA = OPS[rnd(0, 2)], opB = OPS[rnd(0, 2)];
    const int64_t m = rnd(0, 7), n = rnd(0, 7), q = rnd(0, 7);
    nl_Array *a = opA == BE_NOTRANS ? matrix(dtype, m, q)
      : matrix(dtype, q, m);
    nl_Array *b = opB == BE_NOTRANS ? matrix(dtype, q, n)
      : matrix(dtype, n, q);
    nl_Array *c = matrix(dtype, m, n);
    const nl_Complex alpha = scalar(dtype, 2.0, -1.0);
    const nl_Complex beta = someBeta(round, c);
    char *snapA = snapshot(a), *snapB = snapshot(b), *snapC = snapshot(c);
    int64_t i, j, k;
    for (j = 0; j < n; j++)
      for (i = 0; i < m; i++) {
        nl_Complex sum = {0.0, 0.0};
        for (k = 0; k < q; k++)
          sum = mulAdd(opGet(a, opA, i, k), opGet(b, opB, k, j), sum);
        expect(snapC, c, i, j, result(alpha, sum, beta, get(c, i, j)));
      }
    NL_CHECK_I64(be_gemm(opA, opB, passed(dtype, alpha), a, b,
                         passed(dtype, beta), c), ==, NL_OK);
    NL_CHECK_MSG(same(c, snapC), "gemm %c%c %dx%dx%d, round %d", opA, opB,
                 (int)m, (int)q, (int)n, round);
    NL_CHECK(same(a, snapA));
    NL_CHECK(same(b, snapB));
    drop(a);
    drop(b);
    drop(c);
  }
}

/* ---- What the routines refuse -------------------------------------------- */

static void testRefused(void) {
  const nl_Complex one = {1.0, 0.0};
  nl_Array *x = vector(NL_FLOAT64, 3), *x4 = vector(NL_FLOAT64, 4);
  nl_Array *z = vector(NL_COMPLEX128, 3);
  nl_Array *a = matrix(NL_FLOAT64, 3, 4), *za = matrix(NL_COMPLEX128, 3, 4);
  nl_Array *t = filled(view(NL_FLOAT64, 2, 3, 4, 5, 1));
  nl_Array *sq = matrix(NL_FLOAT64, 3, 3), *w = matrix(NL_FLOAT64, 4, 4);
  nl_Array *f = view(NL_COMPLEX64, 1, 4, 1, 1, 0);
  nl_Array *zero = view(NL_FLOAT64, 1, 3, 1, 0, 0);
  nl_Array *in[7];
  char *snap[7];
  nl_Complex r = {5.0, 5.0};
  double d = 5.0;
  int64_t k = 5;
  int i;
  in[0] = x; in[1] = x4; in[2] = z; in[3] = a; in[4] = za; in[5] = sq;
  in[6] = w;
  for (i = 0; i < 7; i++)
    snap[i] = snapshot(in[i]);
  /* dtypes */
  NL_CHECK_I64(be_dot(0, x, z, &r), ==, NL_EINVAL);
  NL_CHECK_I64(be_dot(0, f, f, &r), ==, NL_EINVAL);
  NL_CHECK_I64(be_axpy(one, z, x), ==, NL_EINVAL);
  NL_CHECK_I64(be_copy(x, z), ==, NL_EINVAL);
  NL_CHECK_I64(be_scal(one, 0, f), ==, NL_EINVAL);
  NL_CHECK_I64(be_nrm2(f, &d), ==, NL_EINVAL);
  NL_CHECK_I64(be_asum(f, &d), ==, NL_EINVAL);
  NL_CHECK_I64(be_iamax(f, &k), ==, NL_EINVAL);
  NL_CHECK_I64(be_gemv(BE_TRANS, one, a, z, one, x4), ==, NL_EINVAL);
  NL_CHECK_I64(be_gemv(BE_NOTRANS, one, a, x4, one, z), ==, NL_EINVAL);
  NL_CHECK_I64(be_ger(0, one, z, x4, a), ==, NL_EINVAL);
  NL_CHECK_I64(be_ger(0, one, x, z, a), ==, NL_EINVAL);
  NL_CHECK_I64(be_gemm(BE_TRANS, BE_NOTRANS, one, a, za, one, w), ==,
               NL_EINVAL);
  NL_CHECK_I64(be_gemm(BE_TRANS, BE_NOTRANS, one, a, a, one, za), ==,
               NL_EINVAL);
  /* an unknown op, a lower-case letter too */
  NL_CHECK_I64(be_gemv('t', one, a, x, one, x4), ==, NL_EINVAL);
  NL_CHECK_I64(be_gemm('X', BE_NOTRANS, one, a, a, one, w), ==, NL_EINVAL);
  NL_CHECK_I64(be_gemm(BE_TRANS, 0, one, a, a, one, w), ==, NL_EINVAL);
  /* lengths */
  NL_CHECK_I64(be_dot(0, x, x4, &r), ==, NL_ESHAPE);
  NL_CHECK_I64(be_axpy(one, x4, x), ==, NL_ESHAPE);
  NL_CHECK_I64(be_copy(x, x4), ==, NL_ESHAPE);
  NL_CHECK_I64(be_gemv(BE_NOTRANS, one, a, x, one, x), ==, NL_ESHAPE);
  NL_CHECK_I64(be_gemv(BE_NOTRANS, one, a, x4, one, x4), ==, NL_ESHAPE);
  NL_CHECK_I64(be_gemv(BE_TRANS, one, a, x4, one, x4), ==, NL_ESHAPE);
  NL_CHECK_I64(be_ger(0, one, x4, x4, a), ==, NL_ESHAPE);
  NL_CHECK_I64(be_ger(0, one, x, x, a), ==, NL_ESHAPE);
  NL_CHECK_I64(be_gemm(BE_NOTRANS, BE_NOTRANS, one, a, a, one, w), ==,
               NL_ESHAPE);
  NL_CHECK_I64(be_gemm(BE_NOTRANS, BE_TRANS, one, a, a, one, w), ==,
               NL_ESHAPE);
  NL_CHECK_I64(be_gemm(BE_NOTRANS, BE_TRANS, one, a, a, one, a), ==,
               NL_ESHAPE);
  NL_CHECK_I64(be_gemm(BE_TRANS, BE_NOTRANS, one, a, a, one, a), ==,
               NL_ESHAPE);
  NL_CHECK_I64(be_gemm(BE_NOTRANS, BE_NOTRANS, one, a, a, one, a), ==,
               NL_ESHAPE);
  /* layouts and axes */
  NL_CHECK_I64(be_gemv(BE_NOTRANS, one, t, x4, one, x), ==, NL_EINVAL);
  NL_CHECK_I64(be_gemv(BE_TRANS, one, a, zero, one, x4), ==, NL_EINVAL);
  NL_CHECK_I64(be_gemv(BE_NOTRANS, one, x, x4, one, x), ==, NL_ESHAPE);
  NL_CHECK_I64(be_ger(0, one, zero, x4, a), ==, NL_EINVAL);
  NL_CHECK_I64(be_ger(0, one, x, x4, t), ==, NL_EINVAL);
  NL_CHECK_I64(be_dot(0, x, zero, &r), ==, NL_EINVAL);
  NL_CHECK_I64(be_dot(0, zero, x, &r), ==, NL_EINVAL);
  NL_CHECK_I64(be_nrm2(zero, &d), ==, NL_EINVAL);
  NL_CHECK_I64(be_asum(a, &d), ==, NL_ESHAPE);
  NL_CHECK_I64(be_iamax(zero, &k), ==, NL_EINVAL);
  NL_CHECK_I64(be_gemm(BE_TRANS, BE_NOTRANS, one, t, a, one, w), ==,
               NL_EINVAL);
  NL_CHECK_I64(be_gemm(BE_TRANS, BE_NOTRANS, one, a, t, one, w), ==,
               NL_EINVAL);
  /* nothing was written */
  NL_CHECK(r.re == 5.0 && r.im == 5.0 && d == 5.0 && k == 5);
  for (i = 0; i < 7; i++) {
    NL_CHECK(same(in[i], snap[i]));
    drop(in[i]);
  }
  drop(t);
  drop(f);
  drop(zero);
}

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

/* ---- LAPACK, the way of belapack.h --------------------------------------- */

/* A := inv(A) with getrf and getri: one workspace */
static int invert(const nl_Array *a, int64_t *info) {
  be_Matrix m;
  be_Work w;
  nl_Array *piv;
  MKL_INT n, ld, lwork = -1, inf = 0, *ipiv;
  nl_Complex q = {0.0, 0.0};
  int st = be_matrix(a, &m, NULL);
  if (st != NL_OK)
    return st;
  be_threadArm();
  n = m.n;
  ld = m.ld;
  piv = view(NL_INT64, 1, m.n, 1, 1, 0);
  ipiv = (MKL_INT *)(void *)nl_arrayData(piv);
  if (a->dtype == NL_FLOAT64) {
    dgetrf(&n, &n, (double *)m.p, &ld, ipiv, &inf);
    if (inf == 0)
      dgetri(&n, (double *)m.p, &ld, ipiv, &q.re, &lwork, &inf);
  } else {
    zgetrf(&n, &n, (MKL_Complex16 *)m.p, &ld, ipiv, &inf);
    if (inf == 0)
      zgetri(&n, (MKL_Complex16 *)m.p, &ld, ipiv, (MKL_Complex16 *)&q,
             &lwork, &inf);
  }
  if (inf == 0) {
    st = be_workAlloc(&w, a->dtype, be_workQuery(q.re), 0, 0, NULL);
    lwork = w.lwork;
    if (st == NL_OK && a->dtype == NL_FLOAT64)
      dgetri(&n, (double *)m.p, &ld, ipiv, (double *)w.work, &lwork, &inf);
    else if (st == NL_OK)
      zgetri(&n, (MKL_Complex16 *)m.p, &ld, ipiv, (MKL_Complex16 *)w.work,
             &lwork, &inf);
    be_workFree(&w);
  }
  drop(piv);
  *info = inf;
  return st;
}

static void testLapackInverse(void) {
  int d;
  for (d = 0; d < 2; d++) {
    const int dtype = DTYPES[d];
    const int64_t n = 70;
    /* submatrices, so that the leading dimension is larger than n */
    nl_Array *a = filled(view(dtype, 2, n, n, 1, n + 5));
    nl_Array *inv = view(dtype, 2, n, n, 1, n + 3);
    nl_Array *p = view(dtype, 2, n, n, 1, n);
    char *snap;
    int64_t i, j, info = -99;
    double worst = 0.0;
    for (i = 0; i < n; i++)
      put(a, i, i, nl_cadd(get(a, i, i), cz(500.0, 0.0)));
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++)
        put(inv, i, j, get(a, i, j));
    /* the filler between the columns stays */
    snap = snapshot(inv);
    NL_CHECK_I64(invert(inv, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, 0);
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++)
        expect(snap, inv, i, j, get(inv, i, j));
    NL_CHECK(same(inv, snap));
    NL_CHECK_I64(be_gemm(BE_NOTRANS, BE_NOTRANS, cz(1.0, 0.0), a, inv,
                         cz(0.0, 0.0), p), ==, NL_OK);
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++)
        worst = fmax(worst, absOne(nl_csub(get(p, i, j),
                                           cz(i == j ? 1.0 : 0.0, 0.0))));
    NL_CHECK_F64(worst, <, 1e-13);
    /* a singular matrix: info counts from 1 */
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++)
        put(inv, i, j, cz(i == j && i != 4 ? 1.0 : 0.0, 0.0));
    NL_CHECK_I64(invert(inv, &info), ==, NL_OK);
    NL_CHECK_I64(info, ==, 5);
    drop(a);
    drop(inv);
    drop(p);
  }
}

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

/* One routine per thread: each must have armed the hook itself */
static void oneRoutine(void *arg) {
  const nl_Complex one = {1.0, 0.0};
  nl_Array *x = vector(NL_FLOAT64, 3), *y = vector(NL_FLOAT64, 3);
  nl_Array *a = matrix(NL_FLOAT64, 3, 3), *b = matrix(NL_FLOAT64, 3, 3);
  nl_Array *c = matrix(NL_FLOAT64, 3, 3);
  nl_Complex r;
  double d;
  int64_t k;
  int st = NL_EINVAL;
  switch (*(const int *)arg) {
  case 0: st = be_gemm(BE_NOTRANS, BE_NOTRANS, one, a, b, one, c); break;
  case 1: st = be_gemv(BE_NOTRANS, one, a, x, one, y); break;
  case 2: st = be_ger(0, one, x, y, a); break;
  case 3: st = be_dot(0, x, y, &r); break;
  case 4: st = be_axpy(one, x, y); break;
  case 5: st = be_copy(x, y); break;
  case 6: st = be_scal(one, 0, x); break;
  case 7: st = be_nrm2(x, &d); break;
  case 8: st = be_asum(x, &d); break;
  case 9: st = be_iamax(x, &k); break;
  default: break;
  }
  NL_CHECK_I64(st, ==, NL_OK);
  drop(x);
  drop(y);
  drop(a);
  drop(b);
  drop(c);
}

static void testArmed(void) {
#if defined(NL_TEST_HOOKS)
  int i;
  for (i = 0; i < 10; i++) {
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
  NL_RUN(testVector);
  NL_RUN(testMatrix);
  NL_RUN(testReasons);
  NL_RUN(testLarge);
  NL_RUN(testOneVector);
  NL_RUN(testScalInf);
  NL_RUN(testTwoVectors);
  NL_RUN(testGemv);
  NL_RUN(testGer);
  NL_RUN(testGemm);
  NL_RUN(testRefused);
  NL_RUN(testWork);
  NL_RUN(testLapackInverse);
  NL_RUN(testLapackWorkspaces);
  NL_RUN(testArmed);
  nl_memStats(&after);
  NL_CHECK_I64(after.liveBytes, ==, before.liveBytes);
  return nlt_finish();
}
