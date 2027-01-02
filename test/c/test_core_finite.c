/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_core_finite.c - the search for NaN and infinity, alone and together
** with a copy (task linalg-finite; design section 10, #104, #118, #297)
**
** Arrays in random layouts with up to three elements that are not finite
** are compared with the definition: the first one in column order, by the
** indices of the axes. The bytes between the elements are NaN, which nobody
** may read, and the memory around the elements of a target must stay.
** Lengths go beyond the pieces of the search (512) and the tiles of the
** iterator (32).
*/

#include "nlport.h"

#include "nlfinite.h"

#include <float.h>
#include <math.h>
#include <stdio.h>

#include "kernvalues.h"
#include "layouts.h"
#include "nlcomplex.h"
#include "nldtype.h"
#include "nltest.h"

static long long places, clean, tiles;

/* ---- Helpers ------------------------------------------------------------ */

static int partsOf(int dtype) {
  return dtype == NL_COMPLEX128 ? 2 : 1;
}

static uint64_t bitsOf(double x) {
  uint64_t b;
  memcpy(&b, &x, 8);
  return b;
}

/* A finite number with random bits, often one at the edge: the largest, the
   smallest, a zero with a sign */
static double finiteValue(void) {
  static const double edge[6] = {DBL_MAX, -DBL_MAX, 0x1p-1074, -0x1p-1074,
                                 0.0, -0.0};
  uint64_t b = next64();
  double x;
  if (rnd(0, 7) == 0)
    return edge[rnd(0, 5)];
  if ((b >> 52 & 0x7ff) == 0x7ff)
    b ^= UINT64_C(1) << 52;
  memcpy(&x, &b, 8);
  return x;
}

/* An infinity, or a NaN of any sign and content */
static double badValue(void) {
  uint64_t b = UINT64_C(0x7ff) << 52 | (next64() & UINT64_C(1) << 63);
  double x;
  if (rnd(0, 2) == 0)
    b |= UINT64_C(1) << rnd(0, 51);
  memcpy(&x, &b, 8);
  return x;
}

static char *elementAt(const nl_Array *a, int64_t i, int64_t j) {
  return nl_arrayData(a) + i * nl_arrayStrides(a)[0]
    + (a->ndim > 1 ? j * nl_arrayStrides(a)[1] : 0);
}

static int64_t rowsOf(const nl_Array *a) {
  return nl_arrayShape(a)[0];
}

static int64_t columnsOf(const nl_Array *a) {
  return a->ndim > 1 ? nl_arrayShape(a)[1] : 1;
}

/* An array of dtype in a random layout with finite elements and NaN between
   them */
static nl_Array *finiteArray(int dtype, int32_t ndim, const int64_t *shape,
                             int plain) {
  nl_Array *a = make(dtype, ndim, shape, plain);
  int64_t i, j;
  memset(a->buffer->data, 0xff, (size_t)a->buffer->size);
  for (j = 0; j < columnsOf(a); j++)
    for (i = 0; i < rowsOf(a); i++) {
      const double z[2] = {finiteValue(), finiteValue()};
      const int64_t k = (int64_t)next64();
      const char b = (char)rnd(0, 2);
      if (dtype == NL_BOOL)
        *elementAt(a, i, j) = b;
      else if (dtype == NL_INT64)
        memcpy(elementAt(a, i, j), &k, 8);
      else
        memcpy(elementAt(a, i, j), z, (size_t)esOf(dtype));
    }
  return a;
}

/* Puts up to most bad values into a, float64 or complex128; the first in
   column order goes to *want, whose row is 0 if there is none */
static void spoil(const nl_Array *a, int most, nl_NotFinite *want) {
  const int parts = partsOf(a->dtype);
  int64_t i, j;
  int k, c;
  want->row = want->column = 0;
  want->value = 0.0;
  if (nl_arrayCount(a) == 0)
    return;
  for (k = (int)rnd(0, most); k > 0; k--) {
    const double x = badValue();
    memcpy(elementAt(a, rnd(0, rowsOf(a) - 1), rnd(0, columnsOf(a) - 1))
           + 8 * rnd(0, parts - 1), &x, 8);
  }
  for (j = 0; j < columnsOf(a); j++)
    for (i = 0; i < rowsOf(a); i++)
      for (c = 0; c < parts; c++) {
        double x;
        memcpy(&x, elementAt(a, i, j) + 8 * c, 8);
        if (isfinite(x))
          continue;
        want->row = i + 1;
        want->column = a->ndim > 1 ? j + 1 : 0;
        want->value = x;
        return;
      }
}

static int sameValue(double x, double y) {
  return x == y || (x != x && y != y);
}

static void checkPlace(const nl_NotFinite *got, const nl_NotFinite *want) {
  NL_CHECK_I64(got->row, ==, want->row);
  NL_CHECK_I64(got->column, ==, want->column);
  NL_CHECK(sameValue(got->value, want->value));
}

/* One or two axes: short ones, also of length 0 and 1, lengths of several
   tiles, and a long one */
static int32_t rndShape(int64_t *shape) {
  const int32_t ndim = rnd(0, 3) == 0 ? 1 : 2;
  const int kind = (int)rnd(0, 3);
  shape[0] = kind == 0 ? rnd(30, 70) : rnd(0, 6);
  shape[1] = kind == 0 ? rnd(30, 70) : rnd(0, 6);
  if (kind == 1)
    shape[rnd(0, ndim - 1)] = rnd(500, 1700);
  return ndim;
}

static char *photo(const nl_Array *a) {
  char *m = (char *)malloc((size_t)a->buffer->size);
  if (m == NULL)
    abort();
  memcpy(m, a->buffer->data, (size_t)a->buffer->size);
  return m;
}

/* 1 if the memory of a is as it was; frees the photo */
static int unchanged(const nl_Array *a, char *m) {
  const int same = memcmp(m, a->buffer->data, (size_t)a->buffer->size) == 0;
  free(m);
  return same;
}

/* ---- The search --------------------------------------------------------- */

static void testCheck(void) {
  static const int dtypes[2] = {NL_FLOAT64, NL_COMPLEX128};
  int round;
  for (round = 0; round < 3000; round++) {
    int64_t shape[2];
    const int32_t ndim = rndShape(shape);
    nl_Array *a = finiteArray(dtypes[round % 2], ndim, shape,
                              rnd(0, 2) == 0);
    nl_NotFinite want, got = {0, 0, 0.0};
    char *m;
    int rc;
    spoil(a, 3, &want);
    m = photo(a);
    rc = want.row > 0 ? NL_ENOTFINITE : NL_OK;
    NL_CHECK_I64(nl_finiteCheck(a, &got), ==, rc);
    checkPlace(&got, &want);
    NL_CHECK_I64(nl_finiteCheck(a, NULL), ==, rc);
    NL_CHECK(unchanged(a, m));
    drop(a);
  }
}

/* Every place of a long array, so also the last one of each piece */
static void testPlaces(void) {
  const int64_t n = 1100;
  nl_Array *a = finiteArray(NL_FLOAT64, 1, &n, 1);
  nl_Array *t = make(NL_FLOAT64, 1, &n, 1);
  const double nan = NAN;
  int64_t k;
  for (k = 0; k < n; k++) {
    nl_NotFinite one = {0, 0, 0.0}, two = {0, 0, 0.0};
    double was;
    memcpy(&was, elementAt(a, k, 0), 8);
    memcpy(elementAt(a, k, 0), &nan, 8);
    NL_CHECK_I64(nl_finiteCheck(a, &one), ==, NL_ENOTFINITE);
    NL_CHECK_I64(nl_finiteCopy(t, a, &two), ==, NL_ENOTFINITE);
    NL_CHECK(one.row == k + 1 && one.column == 0);
    NL_CHECK(two.row == k + 1 && two.column == 0);
    memcpy(elementAt(a, k, 0), &was, 8);
  }
  NL_CHECK_I64(nl_finiteCopy(t, a, NULL), ==, NL_OK);
  drop(a);
  drop(t);
}

/* ---- The copy ----------------------------------------------------------- */

/* A target in column order, with gaps in and between the columns; the stride
   of an axis with one element, or of an array without any, need not ascend */
static nl_Array *target(int dtype, int32_t ndim, const int64_t *shape) {
  const int64_t es = esOf(dtype);
  const int64_t m = shape[0], n = ndim > 1 ? shape[1] : 1;
  const int empty = m == 0 || n == 0;
  const int64_t gap = rnd(0, 2) == 0 ? rnd(2, 3) : 1;
  const int64_t column = m > 1 ? (m - 1) * gap + 1 : 1;
  int64_t strides[2], size;
  nl_ArrayStore whole;
  nl_Array *a = (nl_Array *)malloc(sizeof(nl_ArrayStore));
  strides[0] = (m == 1 ? rnd(-2, 2) : empty ? -2 : gap) * es;
  strides[1] = (n == 1 ? rnd(-2, 2) : empty ? -1 : column + rnd(0, 2)) * es;
  size = (n > 1 && !empty ? n * strides[1] : column * es) + 4 * es;
  if (a == NULL || nl_arrayNew(&whole.a, NL_UINT8, 1, &size, 0, NULL)
      || nl_arrayView(a, whole.a.buffer, 2 * es, dtype, ndim, shape,
                      strides, 0))
    abort();
  nl_arrayRelease(&whole.a);
  memset(a->buffer->data, 0xA5, (size_t)a->buffer->size);
  return a;
}

/* 1 if the element at q, of dtype to, is the one at p, of dtype from */
static int converted(int from, const char *p, int to, const char *q) {
  double want[2] = {0.0, 0.0}, got[2] = {0.0, 0.0};
  int64_t k;
  if (from == NL_BOOL)
    want[0] = *p != 0;
  else if (from == NL_INT64) {
    memcpy(&k, p, 8);
    want[0] = (double)k;
  } else
    memcpy(want, p, (size_t)esOf(from));
  memcpy(got, q, (size_t)esOf(to));
  return bitsOf(want[0]) == bitsOf(got[0]) && bitsOf(want[1]) == bitsOf(got[1]);
}

static void testCopy(void) {
  static const int froms[7] = {NL_BOOL, NL_INT64, NL_FLOAT64, NL_FLOAT64,
                               NL_COMPLEX128, NL_BOOL, NL_INT64};
  static const int tos[7] = {NL_FLOAT64, NL_FLOAT64, NL_FLOAT64,
                             NL_COMPLEX128, NL_COMPLEX128, NL_COMPLEX128,
                             NL_COMPLEX128};
  int round;
  for (round = 0; round < 6000; round++) {
    const int from = froms[round % 7], to = tos[round % 7];
    int64_t shape[2], i, j;
    const int32_t ndim = rndShape(shape);
    nl_Array *a = finiteArray(from, ndim, shape, rnd(0, 2) == 0);
    nl_Array *t = target(to, ndim, shape);
    nl_NotFinite want = {0, 0, 0.0}, got = {0, 0, 0.0};
    char *m;
    int rc, right = 1;
    if (from == NL_FLOAT64 || from == NL_COMPLEX128)
      spoil(a, 3, &want);
    m = photo(a);
    rc = want.row > 0 ? NL_ENOTFINITE : NL_OK;
    NL_CHECK_I64(nl_finiteCopy(t, a, &got), ==, rc);
    checkPlace(&got, &want);
    NL_CHECK(unchanged(a, m));
    NL_CHECK(restUntouched(t));
    if (rc == NL_OK) {
      for (j = 0; j < columnsOf(a); j++)
        for (i = 0; i < rowsOf(a); i++)
          right &= converted(from, elementAt(a, i, j), to,
                             elementAt(t, i, j));
      NL_CHECK(right);
      clean++;
    } else {
      NL_CHECK_I64(nl_finiteCopy(t, a, NULL), ==, rc);
      NL_CHECK(restUntouched(t));
      places++;
      if (shape[0] >= 30 && ndim > 1 && shape[1] >= 30)
        tiles++;
    }
    drop(a);
    drop(t);
  }
}

/* A transposed view is copied in tiles of 32 x 32: an element of the first
   tile is met before one in an earlier column and a later row */
static void testOrder(void) {
  const int64_t shape[2] = {70, 70}, strides[2] = {70 * 8, 8};
  const double nan = NAN, inf = INFINITY;
  nl_ArrayStore a, v, t;
  nl_NotFinite bad;
  if (nl_arrayNew(&a.a, NL_FLOAT64, 2, shape, 1, NULL)
      || nl_arrayNew(&t.a, NL_FLOAT64, 2, shape, 1, NULL)
      || nl_arrayView(&v.a, a.a.buffer, 0, NL_FLOAT64, 2, shape, strides, 0))
    abort();
  memcpy(elementAt(&v.a, 4, 20), &nan, 8);
  memcpy(elementAt(&v.a, 60, 2), &inf, 8);
  NL_CHECK_I64(nl_finiteCopy(&t.a, &v.a, &bad), ==, NL_ENOTFINITE);
  NL_CHECK(bad.row == 61 && bad.column == 3 && bad.value == INFINITY);
  nl_arrayRelease(&a.a);
  nl_arrayRelease(&v.a);
  nl_arrayRelease(&t.a);
}

/* Neither the copy nor the search goes on behind the first one: the copy
   writes at most the 512 elements of its piece */
static void testStops(void) {
  const int64_t shape[2] = {700, 700};
  const double nan = NAN;
  int plain;
  for (plain = 0; plain < 2; plain++) {
    nl_Array *a = finiteArray(NL_FLOAT64, 2, shape, 1);
    nl_Array *t = plain ? make(NL_FLOAT64, 2, shape, 1)
      : target(NL_FLOAT64, 2, shape);
    nl_NotFinite bad;
    int64_t i, j, written = 0;
    memset(t->buffer->data, 0xA5, (size_t)t->buffer->size);
    memcpy(elementAt(a, 3, 1), &nan, 8);
    NL_CHECK_I64(nl_finiteCopy(t, a, &bad), ==, NL_ENOTFINITE);
    NL_CHECK(bad.row == 4 && bad.column == 2);
    for (j = 0; j < 700; j++)
      for (i = 0; i < 700; i++) {
        uint64_t b;
        memcpy(&b, elementAt(t, i, j), 8);
        written += b != UINT64_C(0xA5A5A5A5A5A5A5A5);
      }
    NL_CHECK(written >= 704 && written <= 704 + 512);
    drop(a);
    drop(t);
  }
}

/* New arrays without elements, whose strides are 0 where a length is */
static void testEmpty(void) {
  static const int64_t shapes[3][2] = {{0, 3}, {3, 0}, {0, 0}};
  int k, ndim;
  for (k = 0; k < 3; k++)
    for (ndim = 1; ndim < 3; ndim++) {
      nl_ArrayStore a, t;
      if (nl_arrayNew(&a.a, NL_FLOAT64, ndim, shapes[k], 1, NULL)
          || nl_arrayNew(&t.a, NL_COMPLEX128, ndim, shapes[k], 1, NULL))
        abort();
      NL_CHECK_I64(nl_finiteCheck(&a.a, NULL), ==, NL_OK);
      NL_CHECK_I64(nl_finiteCopy(&t.a, &a.a, NULL), ==, NL_OK);
      nl_arrayRelease(&a.a);
      nl_arrayRelease(&t.a);
    }
}

/* ---- Arguments that do not fit ------------------------------------------ */

static void refuses(int rc, const nl_Array *to, const nl_Array *from) {
  nl_NotFinite bad = {-7, -7, 0.5};
  char *m = photo(to);
  NL_CHECK_I64(nl_finiteCopy(to, from, &bad), ==, rc);
  NL_CHECK(unchanged(to, m));
  NL_CHECK(bad.row == -7 && bad.column == -7 && bad.value == 0.5);
}

static nl_Array *viewOf(const nl_Array *a, int64_t offset, int dtype,
                        int32_t ndim, int64_t n0, int64_t n1, int64_t s0,
                        int64_t s1, uint32_t flags) {
  const int64_t shape[3] = {n0, n1, 1}, strides[3] = {s0 * 8, s1 * 8, 8};
  nl_Array *v = (nl_Array *)malloc(sizeof(nl_ArrayStore));
  if (v == NULL || nl_arrayView(v, a->buffer, offset * 8, dtype, ndim,
                                shape, strides, flags))
    abort();
  return v;
}

static void testRefused(void) {
  const int64_t size[2] = {20, 20}, wide[3] = {3, 2, 1}, flat[2] = {3, 2};
  nl_Array *room = make(NL_FLOAT64, 2, size, 1);
  nl_Array *good = viewOf(room, 0, NL_FLOAT64, 2, 3, 2, 1, 3, 0);
  nl_Array *a = finiteArray(NL_FLOAT64, 2, flat, 1);
  nl_Array *z = finiteArray(NL_COMPLEX128, 2, flat, 1);
  nl_Array *cube = finiteArray(NL_FLOAT64, 3, wide, 1);
  nl_Array *v;
  nl_ArrayStore gone;
  int d;
  memset(room->buffer->data, 0xA5, (size_t)room->buffer->size);
  /* dtypes */
  for (d = 0; d < NL_NDTYPES; d++) {
    const int computes = d == NL_FLOAT64 || d == NL_COMPLEX128;
    const int storage = nl_dtype(d)->cls == NL_CLASS_STORAGE;
    nl_Array *x = make(d, 2, flat, 1);
    NL_CHECK_I64(nl_finiteCheck(x, NULL), ==, computes ? NL_OK : NL_EINVAL);
    if (!computes)
      refuses(NL_EINVAL, x, a);
    if (storage)
      refuses(NL_EINVAL, good, x);
    drop(x);
  }
  refuses(NL_EINVAL, good, z);
  /* the number of axes, and lengths that broadcasting would take */
  NL_CHECK_I64(nl_finiteCheck(cube, NULL), ==, NL_ESHAPE);
  v = viewOf(room, 0, NL_FLOAT64, 3, 3, 2, 1, 3, 0);
  refuses(NL_ESHAPE, v, cube);
  refuses(NL_ESHAPE, good, cube);
  refuses(NL_ESHAPE, v, a);
  drop(v);
  v = viewOf(room, 0, NL_FLOAT64, 2, 4, 2, 1, 4, 0);
  refuses(NL_ESHAPE, v, a);
  drop(v);
  v = viewOf(a, 0, NL_FLOAT64, 2, 3, 1, 1, 3, 0);
  refuses(NL_ESHAPE, good, v);
  drop(v);
  /* the order of the target: rows first, backwards, columns that overlap or
     lie in the gaps of others, the same element twice */
  v = viewOf(room, 0, NL_FLOAT64, 2, 3, 2, 2, 1, 0);
  refuses(NL_EINVAL, v, a);
  drop(v);
  v = viewOf(room, 9, NL_FLOAT64, 2, 3, 2, -1, 4, 0);
  refuses(NL_EINVAL, v, a);
  drop(v);
  v = viewOf(room, 9, NL_FLOAT64, 2, 3, 2, 1, -3, 0);
  refuses(NL_EINVAL, v, a);
  drop(v);
  v = viewOf(room, 0, NL_FLOAT64, 2, 3, 2, 1, 2, NL_ARRAY_READONLY);
  refuses(NL_EINVAL, v, a);
  drop(v);
  v = viewOf(room, 0, NL_FLOAT64, 2, 3, 2, 2, 3, 0);
  refuses(NL_EINVAL, v, a);
  drop(v);
  v = viewOf(room, 0, NL_FLOAT64, 2, 3, 2, 0, 3, NL_ARRAY_READONLY);
  refuses(NL_EINVAL, v, a);
  drop(v);
  /* read-only, in the right order */
  v = viewOf(room, 0, NL_FLOAT64, 2, 3, 2, 1, 3, NL_ARRAY_READONLY);
  refuses(NL_EINVAL, v, a);
  drop(v);
  /* without a buffer, as after A:free() */
  nl_arrayClone(&gone.a, a);
  nl_arrayRelease(&gone.a);
  NL_CHECK_I64(nl_finiteCheck(&gone.a, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_finiteCopy(&gone.a, a, NULL), ==, NL_EINVAL);
  refuses(NL_EINVAL, good, &gone.a);
  NL_CHECK_I64(nl_finiteCheck(NULL, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_finiteCopy(NULL, a, NULL), ==, NL_EINVAL);
  refuses(NL_EINVAL, good, NULL);
  /* and what fits */
  NL_CHECK_I64(nl_finiteCopy(good, a, NULL), ==, NL_OK);
  drop(good);
  drop(a);
  drop(z);
  drop(cube);
  drop(room);
}

/* ---- The message -------------------------------------------------------- */

static void testMessage(void) {
  const nl_NotFinite nan = {2, 3, NAN}, plus = {1, 12, INFINITY};
  const nl_NotFinite minus = {7, 0, -INFINITY};
  const nl_NotFinite large = {INT64_MAX, INT64_MAX, -INFINITY};
  char buf[NL_FINITE_MESSAGE_SIZE];
  nl_finiteMessage(buf, sizeof buf, NULL, &nan);
  NL_CHECK_STR(buf, "input contains NaN at (2, 3)");
  nl_finiteMessage(buf, sizeof buf, NULL, &plus);
  NL_CHECK_STR(buf, "input contains Inf at (1, 12)");
  nl_finiteMessage(buf, sizeof buf, NULL, &minus);
  NL_CHECK_STR(buf, "input contains -Inf at (7)");
  nl_finiteMessage(buf, sizeof buf, "A", &nan);
  NL_CHECK_STR(buf, "input A contains NaN at (2, 3)");
  nl_finiteMessage(buf, sizeof buf, "b", &minus);
  NL_CHECK_STR(buf, "input b contains -Inf at (7)");
  /* the longest one fits */
  nl_finiteMessage(buf, sizeof buf, "abcdefghijklmnopqrstuvwxyzabcdef", &large);
  NL_CHECK_STR(buf, "input abcdefghijklmnopqrstuvwxyzabcdef contains -Inf "
               "at (9223372036854775807, 9223372036854775807)");
  /* cut, and no room at all */
  nl_finiteMessage(buf, 6, NULL, &nan);
  NL_CHECK_STR(buf, "input");
  nl_finiteMessage(buf, 0, NULL, &plus);
  NL_CHECK_STR(buf, "input");
}

int main(void) {
  NL_RUN(testCheck);
  NL_RUN(testPlaces);
  NL_RUN(testCopy);
  NL_RUN(testOrder);
  NL_RUN(testStops);
  NL_RUN(testEmpty);
  NL_RUN(testRefused);
  NL_RUN(testMessage);
  printf("test_core_finite: %lld copies without and %lld with an element "
         "that is not finite, %lld of them of several tiles\n", clean, places,
         tiles);
  NL_CHECK(clean > 1000 && places > 1000 && tiles > 100);
  return nlt_finish();
}
