/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_core_sort.c - sorting along an axis, the places, the distinct
** elements and the search in a sorted array (task sel-sort; design section
** 11, #70, #92, #216, #283)
**
** The places of nl_argsort are checked by what defines them: each place of
** the sequence once, no element behind a larger one, and of equal ones the
** smaller place first. Only one result has these properties. nl_sort must
** then give the elements at these places, bit by bit. The distinct elements
** are the first ones of the groups, and a search is compared with counting
** all elements. The layouts are random, as in test_core_reduce.c, and after
** every call the memory around the elements of the result is compared.
*/

#include "nlport.h"

#include "nlsort.h"

#include "kernvalues.h"
#include "nlkernel.h"
#include "nltest.h"

static long long sequences, searches;

/* ---- Helpers ------------------------------------------------------------ */

/* A random generator (splitmix64) */
static uint64_t state = 283;

static uint64_t next64(void) {
  uint64_t z = (state += 0x9e3779b97f4a7c15u);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
  return z ^ (z >> 31);
}

static int64_t rnd(int64_t lo, int64_t hi) {
  return lo + (int64_t)(next64() % (uint64_t)(hi - lo + 1));
}

/* What the elements of an array are like */
#define MIXED   0                 /* few values, many equal; for floats zeros
                                     of both signs, infinities and NaNs that
                                     differ in their bits */
#define WIDE    1                 /* any value of the dtype */
#define RISING  2                 /* sorted already */
#define FALLING 3
#define NANS    4                 /* mostly or only NaN, otherwise MIXED */
#define NKINDS  5

/* Writes element i of n into p, an element of dtype d */
static void putElement(int d, char *p, int what, int64_t i, int64_t n) {
  static const double some[8] = {0.0, -0.0, 1.0, -1.0, 2.5, -2.5,
                                 (double)INFINITY, -(double)INFINITY};
  const int64_t line = what == FALLING ? n - i : i;
  if (d == NL_BOOL) {
    static const unsigned char bytes[4] = {0, 0, 1, 0x80}; /* every byte but
                                                              0 is true */
    *p = what == RISING || what == FALLING ? (char)(line > n / 2)
      : (char)bytes[rnd(0, 3)];
  } else if (kindOf(d) == NL_KIND_INT) {
    int64_t lo, hi;
    intRange(d, &lo, &hi);
    if (what == RISING || what == FALLING)
      putInt(d, p, line / (1 + n / 100));
    else if (what != WIDE)
      putInt(d, p, rnd(lo < 0 ? -4 : 0, 4));
    else if (d == NL_INT64)
      putInt(d, p, (int64_t)next64());
    else
      putInt(d, p, rnd(lo, hi));
  } else {
    double x = what == RISING || what == FALLING ? (double)(line / 2)
      : what == WIDE ? ldexp((double)(int64_t)next64(), (int)rnd(-90, 30))
      : some[rnd(0, 7)];
    if ((what == NANS && rnd(0, 9) > 0) || (what == MIXED && rnd(0, 9) == 0))
      x = bitsDouble((next64() & 1 ? UINT64_C(0x7ff8000000000000)
                      : UINT64_C(0xfff8000000000000))
                     | (uint64_t)rnd(0, 3) << 40);  /* fits float32 */
    if (d == NL_FLOAT32)
      putFloat(p, x);
    else
      memcpy(p, &x, 8);
  }
}

/* 1 if x is before y in the order of the dtype */
static int before(int d, const char *x, const char *y) {
  const Value a = readValue(d, x), b = readValue(d, y);
  if (kindOf(d) <= NL_KIND_INT)
    return a.iv < b.iv;
  if (isnan(a.re) || isnan(b.re))
    return !isnan(a.re);
  return a.re < b.re;
}

/* 1 if x and y are the same element: every true is, other dtypes bitwise */
static int equalBits(int d, const char *x, const char *y) {
  return d == NL_BOOL ? (*x != 0) == (*y != 0)
    : memcmp(x, y, (size_t)esOf(d)) == 0;
}

/* Makes a (a header of its own, from malloc) with the given shape in a
   random layout; plain: column order without gaps */
static nl_Array *make(int dtype, int32_t ndim, const int64_t *shape,
                      int plain) {
  int64_t strides[NL_MAXDIM], offset = 0, step = esOf(dtype);
  int32_t order[NL_MAXDIM], k;
  nl_ArrayStore whole;
  nl_Array *a = (nl_Array *)malloc(sizeof(nl_ArrayStore));
  if (a == NULL)
    abort();
  for (k = 0; k < ndim; k++)
    order[k] = k;
  for (k = ndim - 1; k > 0 && !plain; k--) {
    const int32_t j = (int32_t)rnd(0, k), t = order[k];
    order[k] = order[j];
    order[j] = t;
  }
  if (!plain)
    offset = step * rnd(0, 3);
  for (k = 0; k < ndim; k++) {
    const int32_t axis = order[k];
    const int64_t n = shape[axis] > 0 ? shape[axis] : 1;
    if (!plain && rnd(0, 2) == 0)
      step *= rnd(2, 3);                        /* a gap */
    strides[axis] = step;
    if (!plain && rnd(0, 2) == 0) {
      strides[axis] = -step;
      offset += (n - 1) * step;
    }
    step *= n;
  }
  step += 8 * esOf(dtype);
  if (nl_arrayNew(&whole.a, NL_UINT8, 1, &step, 1, NULL) != NL_OK
      || nl_arrayView(a, whole.a.buffer, offset, dtype, ndim, shape, strides,
                      0) != NL_OK)
    abort();
  nl_arrayRelease(&whole.a);
  return a;
}

static void drop(nl_Array *a) {
  nl_arrayRelease(a);
  free(a);
}

static char *at(const nl_Array *a, const int64_t *idx) {
  char *p = nl_arrayData(a);
  int32_t k;
  for (k = 0; k < a->ndim; k++)
    p += idx[k] * nl_arrayStrides(a)[k];
  return p;
}

/* Goes to the next place on all axes but skip; 0 at the end */
static int next(const nl_Array *a, int64_t *idx, int32_t skip) {
  int32_t k;
  for (k = 0; k < a->ndim; k++) {
    if (k == skip)
      continue;
    if (++idx[k] < nl_arrayShape(a)[k])
      return 1;
    idx[k] = 0;
  }
  return 0;
}

static void fillAlong(const nl_Array *a, int32_t axis, int what) {
  int64_t idx[NL_MAXDIM] = {0};
  const int64_t n = nl_arrayShape(a)[axis];
  if (nl_arrayCount(a) == 0)
    return;
  do {
    for (idx[axis] = 0; idx[axis] < n; idx[axis]++)
      putElement(a->dtype, at(a, idx), what, idx[axis], n);
    idx[axis] = 0;
  } while (next(a, idx, axis));
}

/* The bytes of the memory of a that belong to no element are still 0xA5 */
static int restUntouched(const nl_Array *a) {
  const int64_t size = a->buffer->size, es = esOf(a->dtype);
  int64_t idx[NL_MAXDIM] = {0}, i;
  char *mine = (char *)calloc((size_t)size, 1);
  int good = 1;
  if (mine == NULL)
    abort();
  if (nl_arrayCount(a) > 0)
    do {
      memset(mine + (at(a, idx) - a->buffer->data), 1, (size_t)es);
    } while (next(a, idx, -1));
  for (i = 0; i < size; i++)
    good &= mine[i] || (unsigned char)a->buffer->data[i] == 0xA5;
  free(mine);
  return good;
}

/* ---- Sorting ------------------------------------------------------------- */

/* Sorts a along axis into results of random layout (plain: column order)
   and checks both */
static void checkSort(const nl_Array *a, int32_t axis, int plain) {
  const int d = a->dtype;
  const int64_t n = nl_arrayShape(a)[axis];
  nl_Array *s = make(d, a->ndim, nl_arrayShape(a), plain);
  nl_Array *p = make(NL_INT64, a->ndim, nl_arrayShape(a), plain);
  int64_t idx[NL_MAXDIM] = {0}, bad = 0;
  char *seen = (char *)malloc((size_t)n + 1);
  char *was = (char *)malloc((size_t)a->buffer->size);
  nl_MemStats m0, m1;
  if (seen == NULL || was == NULL)
    abort();
  memcpy(was, a->buffer->data, (size_t)a->buffer->size);
  memset(s->buffer->data, 0xA5, (size_t)s->buffer->size);
  memset(p->buffer->data, 0xA5, (size_t)p->buffer->size);
  nl_memStats(&m0);
  NL_CHECK_I64(nl_sort(s, a, axis, NULL), ==, NL_OK);
  NL_CHECK_I64(nl_argsort(p, a, axis, NULL), ==, NL_OK);
  nl_memStats(&m1);
  NL_CHECK_I64(m1.liveBytes, ==, m0.liveBytes);
  NL_CHECK_I64(m1.liveBuffers, ==, m0.liveBuffers);
  if (nl_arrayCount(a) > 0)
    do {
      const char *last = NULL;
      int64_t k, place, before1 = 0;
      memset(seen, 0, (size_t)n + 1);
      for (k = 0; k < n; k++) {
        const char *x, *y;
        idx[axis] = k;
        memcpy(&place, at(p, idx), 8);
        y = at(s, idx);
        if (place < 1 || place > n || seen[place]) {
          bad++;
          break;
        }
        seen[place] = 1;
        idx[axis] = place - 1;
        x = at(a, idx);
        bad += !equalBits(d, x, y);
        if (last != NULL)
          bad += before(d, x, last) || (!before(d, last, x)
                                        && before1 > place);
        last = x;
        before1 = place;
      }
      idx[axis] = 0;
      sequences++;
    } while (next(a, idx, axis));
  NL_CHECK_MSG(bad == 0, "%s, axis %d of %d, length %lld: %lld faults",
               nl_dtype(d)->name, (int)axis, (int)a->ndim, (long long)n,
               (long long)bad);
  NL_CHECK(restUntouched(s));
  NL_CHECK(restUntouched(p));
  NL_CHECK(memcmp(was, a->buffer->data, (size_t)a->buffer->size) == 0);
  free(was);
  free(seen);
  drop(s);
  drop(p);
}

static void testTable(void) {
  int d, v;
  for (d = 0; d < NL_NDTYPES; d++) {
    const int order = kindOf(d) != NL_KIND_COMPLEX;
    NL_CHECK_I64(nl_sortable(d), ==, order);
    NL_CHECK((nl_kernSort[d].sort != NULL) == order);
    NL_CHECK((nl_kernSort[d].argsort != NULL) == order);
    NL_CHECK((nl_kernSort[d].distinct != NULL) == order);
    NL_CHECK((nl_kernSearch[d].i != NULL) == (kindOf(d) <= NL_KIND_INT));
    NL_CHECK((nl_kernSearch[d].r != NULL) == order);
    for (v = NL_KIND_BOOL - 1; v <= NL_NKINDS; v++)
      NL_CHECK_I64(nl_searchDtype(d, v), ==,
                   !order || v < NL_KIND_BOOL || v >= NL_KIND_COMPLEX
                   ? NL_NOTYPE
                   : v == NL_KIND_FLOAT || kindOf(d) == NL_KIND_FLOAT
                   ? NL_FLOAT64 : NL_INT64);
  }
  NL_CHECK_I64(nl_sortable(-1), ==, 0);
  NL_CHECK_I64(nl_sortable(NL_NDTYPES), ==, 0);
  NL_CHECK_I64(nl_searchDtype(NL_NDTYPES, NL_KIND_INT), ==, NL_NOTYPE);
}

/* Random shapes and layouts, every dtype and axis */
static void testRandom(void) {
  int round, d;
  for (round = 0; round < 120; round++)
    for (d = 0; d < NL_COMPLEX64; d++) {
      const int32_t ndim = (int32_t)rnd(1, 4);
      const int32_t axis = (int32_t)rnd(0, ndim - 1);
      int64_t shape[4];
      nl_Array *a;
      int32_t k;
      for (k = 0; k < ndim; k++)
        shape[k] = rnd(0, 20) == 0 ? 0 : rnd(1, k == axis ? 60 : 7);
      if (rnd(0, 3) == 0)
        shape[rnd(0, ndim - 1)] = 40;           /* more than a strip */
      a = make(d, ndim, shape, rnd(0, 3) == 0);
      fillAlong(a, axis, (int)rnd(0, NKINDS - 1));
      checkSort(a, axis, (int)rnd(0, 1));
      drop(a);
    }
}

/* The lengths around the insertion and the halves, and long sequences */
static void testLengths(void) {
  static const int64_t longer[6] = {100, 127, 128, 1000, 4097, 20011};
  int d, what, i;
  for (d = 0; d < NL_COMPLEX64; d++)
    for (what = 0; what < NKINDS; what++)
      for (i = 1; i <= 76; i++) {
        const int64_t shape = i <= 70 ? i : longer[i - 71];
        nl_Array *a = make(d, 1, &shape, i % 2);
        fillAlong(a, 0, what);
        checkSort(a, 0, i % 3 != 0);
        drop(a);
      }
}

/* Rows so long that fewer of them than a strip are taken at once */
static void testLongRows(void) {
  static const int64_t rows[3] = {1, 3, 20}, n[3] = {40000, 9000, 2500};
  int i;
  for (i = 0; i < 3; i++) {
    int64_t shape[2];
    nl_Array *a;
    shape[0] = rows[i];
    shape[1] = n[i];
    a = make(NL_FLOAT64, 2, shape, 1);
    fillAlong(a, 1, MIXED);
    checkSort(a, 1, 1);
    drop(a);
  }
}

static void testErrors(void) {
  static const int64_t shape[2] = {3, 4}, other[2] = {4, 3};
  nl_Array *a = make(NL_FLOAT64, 2, shape, 1);
  nl_Array *s = make(NL_FLOAT64, 2, shape, 1);
  nl_Array *p = make(NL_INT64, 2, shape, 1);
  nl_Array *t = make(NL_FLOAT64, 2, other, 1);
  nl_Array *z = make(NL_COMPLEX128, 2, shape, 1);
  nl_ArrayStore fixed;
  int64_t count;
  int i;
  fillAlong(a, 0, WIDE);
  memset(s->buffer->data, 0xA5, (size_t)s->buffer->size);
  memset(p->buffer->data, 0xA5, (size_t)p->buffer->size);
  NL_CHECK_I64(nl_sort(s, a, -1, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_sort(s, a, 2, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_sort(p, a, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_argsort(s, a, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_sort(z, z, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_argsort(p, z, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_sort(a, a, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_sort(t, a, 0, NULL), ==, NL_ESHAPE);
  NL_CHECK_I64(nl_sort(NULL, a, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_sort(s, NULL, 0, NULL), ==, NL_EINVAL);
  if (nl_arrayView(&fixed.a, s->buffer, s->offset, NL_FLOAT64, 2, shape, NULL,
                   NL_ARRAY_READONLY) != NL_OK)
    abort();
  NL_CHECK_I64(nl_sort(&fixed.a, a, 0, NULL), ==, NL_EINVAL);
  nl_arrayRelease(&fixed.a);
  NL_CHECK_I64(nl_sort(&fixed.a, a, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_sort(s, &fixed.a, 0, NULL), ==, NL_EINVAL);
  for (i = 0; i < 2; i++) {                     /* missing memory */
    nl_testFailAlloc(1);
    NL_CHECK_I64(nl_sort(s, a, i, NULL), ==, NL_ENOMEM);
    nl_testFailAlloc(1);
    NL_CHECK_I64(nl_argsort(p, a, i, NULL), ==, NL_ENOMEM);
  }
  nl_testFailAlloc(0);
  for (i = 0; i < 12 * 8; i++)                  /* nothing was written */
    NL_CHECK((unsigned char)s->buffer->data[i] == 0xA5
             && (unsigned char)p->buffer->data[i] == 0xA5);
  /* nl_unique takes contiguous 1-D arrays only */
  NL_CHECK_I64(nl_unique(a, &count, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_unique(NULL, &count, NULL), ==, NL_EINVAL);
  {
    static const int64_t n = 6, step = 16;
    nl_ArrayStore gaps;
    int k;
    if (nl_arrayView(&gaps.a, a->buffer, 0, NL_FLOAT64, 1, &n, &step, 0)
        != NL_OK)
      abort();
    NL_CHECK_I64(nl_unique(&gaps.a, &count, NULL), ==, NL_EINVAL);
    nl_arrayRelease(&gaps.a);
    for (k = 0; k < 2; k++) {                   /* read-only, complex */
      nl_Array *of = k == 0 ? a : z;
      if (nl_arrayView(&gaps.a, of->buffer, 0, of->dtype, 1, &n, NULL,
                       k == 0 ? NL_ARRAY_READONLY : 0) != NL_OK)
        abort();
      NL_CHECK_I64(nl_unique(&gaps.a, &count, NULL), ==, NL_EINVAL);
      nl_arrayRelease(&gaps.a);
    }
  }
  drop(a);
  drop(s);
  drop(p);
  drop(t);
  drop(z);
}

/* ---- Distinct elements --------------------------------------------------- */

static void testUnique(void) {
  static const int64_t lengths[8] = {0, 1, 2, 3, 17, 40, 300, 2000};
  int d, i, what;
  for (d = 0; d < NL_COMPLEX64; d++)
    for (what = 0; what < NKINDS; what++)
      for (i = 0; i < 8; i++) {
        const int64_t n = lengths[i], es = esOf(d);
        nl_Array *a = make(d, 1, &n, 1), *x = make(d, 1, &n, 1);
        int64_t count = -1, k, j, found = 0, bad = 0;
        fillAlong(a, 0, what);
        for (k = 0; k < n; k++)                 /* bool as 0 and 1 */
          if (d == NL_BOOL)
            nl_arrayData(a)[k] = nl_arrayData(a)[k] != 0;
        memcpy(nl_arrayData(x), nl_arrayData(a), (size_t)(n * es));
        NL_CHECK_I64(nl_unique(x, &count, NULL), ==, NL_OK);
        /* an element that no earlier one equals is in the result, at the
           place after all that are before it */
        for (k = 0; k < n; k++) {
          const char *e = nl_arrayData(a) + k * es;
          int64_t place = 0;
          for (j = 0; j < k; j++)
            if (!before(d, nl_arrayData(a) + j * es, e)
                && !before(d, e, nl_arrayData(a) + j * es))
              break;
          if (j < k)
            continue;
          found++;
          while (place < count && before(d, nl_arrayData(x) + place * es, e))
            place++;
          bad += place >= count
            || memcmp(nl_arrayData(x) + place * es, e, (size_t)es) != 0;
        }
        for (k = 1; k < count; k++)
          bad += !before(d, nl_arrayData(x) + (k - 1) * es,
                         nl_arrayData(x) + k * es);
        NL_CHECK_I64(count, ==, found);
        NL_CHECK_MSG(bad == 0, "distinct %s, %lld elements: %lld faults",
                     nl_dtype(d)->name, (long long)n, (long long)bad);
        drop(a);
        drop(x);
      }
  {                                             /* missing memory */
    static const int64_t n = 2;
    nl_Array *x = make(NL_INT8, 1, &n, 1);
    int64_t count;
    nl_arrayData(x)[0] = 5;
    nl_testFailAlloc(1);
    NL_CHECK_I64(nl_unique(x, &count, NULL), ==, NL_ENOMEM);
    nl_testFailAlloc(0);
    NL_CHECK(nl_arrayData(x)[0] == 5 && nl_arrayData(x)[1] == 0);
    drop(x);
  }
}

/* ---- The search ---------------------------------------------------------- */

/* Counts the elements of a before the value v of the kind kind (with right:
   those that are not behind it), plus 1 */
static int64_t refSearch(const nl_Array *a, int kind, Value v, int right) {
  int64_t i, n = 1;
  for (i = 0; i < nl_arrayShape(a)[0]; i++) {
    const Value x = readValue(a->dtype, at(a, &i));
    if (kindOf(a->dtype) <= NL_KIND_INT && kind <= NL_KIND_INT) {
      n += right ? x.iv <= v.iv : x.iv < v.iv;
    } else {
      const double y = realOf(a->dtype, x);
      const double w = kind <= NL_KIND_INT ? (double)v.iv : v.re;
      if (isnan(w))
        n += right || !isnan(y);
      else
        n += right ? y <= w : y < w;
    }
  }
  return n;
}

/* One round for the dtypes d and e: a sorted array of each character and
   values that are often elements of it */
static void checkSearch(int d, int e, int64_t n, int what) {
  const int32_t ndim = (int32_t)rnd(1, 3);
  int64_t shape[3], idx[3] = {0}, bad = 0;
  nl_Array *raw = make(d, 1, &n, 0), *a = make(d, 1, &n, (int)rnd(0, 1));
  nl_Array *v, *out;
  int32_t k;
  int right;
  for (k = 0; k < ndim; k++)
    shape[k] = rnd(0, 12) == 0 ? 300 : rnd(1, 6);
  v = make(e, ndim, shape, (int)rnd(0, 1));
  out = make(NL_INT64, ndim, shape, (int)rnd(0, 1));
  fillAlong(raw, 0, what);
  NL_CHECK_I64(nl_sort(a, raw, 0, NULL), ==, NL_OK);
  fillAlong(v, 0, what);
  for (right = 0; right < 2; right++) {
    memset(out->buffer->data, 0xA5, (size_t)out->buffer->size);
    NL_CHECK_I64(nl_search(out, a, v, 2 * right), ==, NL_OK); /* any but 0 */
    do {
      const Value key = readValue(e, at(v, idx));
      const int real = kindOf(d) == NL_KIND_FLOAT
        || kindOf(e) == NL_KIND_FLOAT;
      const double r = realOf(e, key);
      int64_t got;
      memcpy(&got, at(out, idx), 8);
      bad += got != refSearch(a, kindOf(e), key, right);
      bad += got != nl_searchValue(a, real, real ? (const void *)&r
                                   : (const void *)&key.iv, right);
      searches++;
    } while (next(v, idx, -1));
    NL_CHECK(restUntouched(out));
  }
  NL_CHECK_MSG(bad == 0, "search %s in %lld %s: %lld faults",
               nl_dtype(e)->name, (long long)n, nl_dtype(d)->name,
               (long long)bad);
  drop(raw);
  drop(a);
  drop(v);
  drop(out);
}

static void testSearch(void) {
  static const int64_t lengths[9] = {0, 1, 2, 3, 4, 7, 8, 33, 200};
  int d, e, i, what;
  for (d = 0; d < NL_COMPLEX64; d++)
    for (e = 0; e < NL_COMPLEX64; e++)
      if (nl_dtypePromote(d, e) != NL_NOTYPE)
        for (what = 0; what < NKINDS; what++)
          for (i = 0; i < 9; i++)
            checkSearch(d, e, lengths[i], what);
}

/* An array that is not sorted gives places in the range; the errors */
static void testSearchErrors(void) {
  static const int64_t n = 50, two[2] = {5, 10};
  nl_Array *a = make(NL_FLOAT64, 1, &n, 0), *v = make(NL_FLOAT64, 1, &n, 0);
  nl_Array *out = make(NL_INT64, 1, &n, 1), *m = make(NL_INT64, 2, two, 1);
  nl_Array *f = make(NL_FLOAT64, 2, two, 1), *i64 = make(NL_INT64, 1, &n, 1);
  nl_Array *z = make(NL_COMPLEX128, 1, &n, 1);
  nl_ArrayStore fixed;
  int round;
  int64_t i;
  for (round = 0; round < 40; round++) {
    fillAlong(a, 0, round % 2 ? NANS : MIXED);
    fillAlong(v, 0, MIXED);
    NL_CHECK_I64(nl_search(out, a, v, round / 2 % 2), ==, NL_OK);
    for (i = 0; i < n; i++) {
      int64_t got;
      memcpy(&got, at(out, &i), 8);
      NL_CHECK(got >= 1 && got <= n + 1);
    }
  }
  NL_CHECK_I64(nl_search(m, a, v, 0), ==, NL_ESHAPE);
  NL_CHECK_I64(nl_search(m, f, f, 0), ==, NL_EINVAL);
  NL_CHECK_I64(nl_search(m, a, f, 0), ==, NL_OK);
  NL_CHECK_I64(nl_search(v, a, a, 0), ==, NL_EINVAL);
  NL_CHECK_I64(nl_search(out, z, v, 0), ==, NL_EINVAL);
  NL_CHECK_I64(nl_search(out, a, z, 0), ==, NL_EINVAL);
  NL_CHECK_I64(nl_search(i64, i64, v, 0), ==, NL_EINVAL);
  NL_CHECK_I64(nl_search(i64, a, i64, 0), ==, NL_EINVAL);
  NL_CHECK_I64(nl_search(NULL, a, v, 0), ==, NL_EINVAL);
  if (nl_arrayView(&fixed.a, out->buffer, 0, NL_INT64, 1, &n, NULL,
                   NL_ARRAY_READONLY) != NL_OK)
    abort();
  NL_CHECK_I64(nl_search(&fixed.a, a, v, 0), ==, NL_EINVAL);
  nl_arrayRelease(&fixed.a);
  nl_testFailAlloc(1);                          /* needs no memory */
  NL_CHECK_I64(nl_search(out, a, v, 0), ==, NL_OK);
  nl_testFailAlloc(0);
  drop(a);
  drop(v);
  drop(out);
  drop(m);
  drop(f);
  drop(i64);
  drop(z);
}

int main(void) {
  NL_RUN(testTable);
  NL_RUN(testRandom);
  NL_RUN(testLengths);
  NL_RUN(testLongRows);
  NL_RUN(testErrors);
  NL_RUN(testUnique);
  NL_RUN(testSearch);
  NL_RUN(testSearchErrors);
  printf("test_core_sort: %lld sequences, %lld searches\n", sequences,
         searches);
  return nlt_finish();
}
