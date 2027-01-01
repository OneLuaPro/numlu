/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_core_select.c - take, put, pack and nonzero (task sel-index; design
** sections 5 and 8, #73, #149, #196, #217, #284)
**
** Every function is compared with its definition, element by element through
** the indices of all axes, for random layouts of every array and elements
** with random bits. Lengths go beyond the pieces of the walks (512). After
** every call the memory around the elements of the result is compared, and
** that of the target after every error.
*/

#include "nlport.h"

#include "nlselect.h"

#include "kernvalues.h"
#include "layouts.h"
#include "nlkernel.h"
#include "nlreduce.h"
#include "nltest.h"

static long long taken, written, packed, found;

/* ---- Helpers ------------------------------------------------------------ */

/* Random bits in every element; the bytes of a bool are 0, 1 and another one,
   which is true as well */
static void fillBits(const nl_Array *a) {
  static const char bytes[4] = {0, 0, 1, (char)0x80};
  int64_t idx[NL_MAXDIM] = {0};
  if (nl_arrayCount(a) == 0)
    return;
  do {
    const uint64_t bits[2] = {next64(), next64()};
    memcpy(at(a, idx), bits, (size_t)esOf(a->dtype));
    if (a->dtype == NL_BOOL)
      *at(a, idx) = bytes[bits[0] & 3];
  } while (next(a, idx, -1));
}

/* Random indices in 1 ... n (n > 0) */
static void fillIndices(const nl_Array *a, int64_t n) {
  int64_t idx[NL_MAXDIM] = {0};
  if (nl_arrayCount(a) == 0)
    return;
  do {
    const int64_t k = rnd(1, n);
    memcpy(at(a, idx), &k, 8);
  } while (next(a, idx, -1));
}

/* Element k, from 0, in column order */
static char *linear(const nl_Array *a, int64_t k) {
  int64_t idx[NL_MAXDIM];
  int32_t j;
  for (j = 0; j < a->ndim; j++) {
    idx[j] = k % nl_arrayShape(a)[j];
    k /= nl_arrayShape(a)[j];
  }
  return at(a, idx);
}

static int64_t indexOf(const nl_Array *idx, int64_t k) {
  int64_t v;
  memcpy(&v, linear(idx, k), 8);
  return v;
}

/* 1 if the element at q is a copy of the one at p: the same bits, a bool as
   0 or 1 */
static int copied(int d, const char *p, const char *q) {
  return d == NL_BOOL ? *q == (*p != 0)
    : memcmp(p, q, (size_t)esOf(d)) == 0;
}

static void paint(const nl_Array *a) {
  memset(a->buffer->data, 0xA5, (size_t)a->buffer->size);
}

/* A copy of the memory of a, to compare it later */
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

/* A shape of 1 to most axes, lengths from least up; now and then one is
   long */
static int32_t rndShape(int64_t *shape, int32_t most, int64_t least) {
  const int32_t ndim = (int32_t)rnd(1, most);
  int32_t k;
  for (k = 0; k < ndim; k++)
    shape[k] = rnd(least, 5);
  if (rnd(0, 5) == 0)
    shape[rnd(0, ndim - 1)] = rnd(17, 40);
  else if (ndim < 3 && rnd(0, 5) == 0)
    shape[rnd(0, ndim - 1)] = rnd(500, 1100);
  return ndim;
}

/* ---- take --------------------------------------------------------------- */

/* The shape of the result of take */
static int32_t takeShape(const nl_Array *a, const nl_Array *idx, int32_t axis,
                         int64_t *shape) {
  int32_t ndim = 0, k;
  for (k = 0; k < axis; k++)
    shape[ndim++] = nl_arrayShape(a)[k];
  for (k = 0; k < idx->ndim; k++)
    shape[ndim++] = nl_arrayShape(idx)[k];
  for (k = axis + 1; axis >= 0 && k < a->ndim; k++)
    shape[ndim++] = nl_arrayShape(a)[k];
  return ndim;
}

static void checkTake(const nl_Array *a, const nl_Array *idx, int32_t axis) {
  int64_t shape[NL_MAXDIM], at1[NL_MAXDIM] = {0}, from[NL_MAXDIM], bad = 0;
  const int32_t ndim = takeShape(a, idx, axis, shape);
  nl_Array *out = make(a->dtype, ndim, shape, 1);
  nl_BadIndex none = {-7, -7};
  char *wasA = photo(a), *wasIdx = photo(idx);
  paint(out);
  nl_testFailAlloc(1);                          /* needs no memory */
  NL_CHECK_I64(nl_take(out, a, idx, axis, &none), ==, NL_OK);
  nl_testFailAlloc(0);
  NL_CHECK(none.at == -7 && none.value == -7);
  if (nl_arrayCount(out) > 0)
    do {
      const char *p;
      if (axis < 0) {
        int64_t k;
        memcpy(&k, at(idx, at1), 8);
        p = linear(a, k - 1);
      } else {
        int64_t k;
        memcpy(from, at1, (size_t)axis * sizeof from[0]);
        memcpy(&k, at(idx, at1 + axis), 8);
        from[axis] = k - 1;
        memcpy(from + axis + 1, at1 + axis + idx->ndim,
               (size_t)(a->ndim - axis - 1) * sizeof from[0]);
        p = at(a, from);
      }
      bad += !copied(a->dtype, p, at(out, at1));
      taken++;
    } while (next(out, at1, -1));
  NL_CHECK_MSG(bad == 0, "take, %s, %d axes, axis %d, %lld indices: %lld "
               "faults", nl_dtype(a->dtype)->name, (int)a->ndim, (int)axis,
               (long long)nl_arrayCount(idx), (long long)bad);
  NL_CHECK(restUntouched(out));
  NL_CHECK(unchanged(a, wasA));
  NL_CHECK(unchanged(idx, wasIdx));
  drop(out);
}

static void testTake(void) {
  int d, round;
  for (d = 0; d < NL_NDTYPES; d++)
    for (round = 0; round < 250; round++) {
      int64_t shape[NL_MAXDIM], ishape[NL_MAXDIM];
      const int32_t ndim = rndShape(shape, 4, round % 10 == 0 ? 0 : 1);
      const int32_t ind = rndShape(ishape, round % 2 ? 1 : 3, round % 9 > 0);
      nl_Array *a = make(d, ndim, shape, (int)rnd(0, 1));
      nl_Array *idx = make(NL_INT64, ind, ishape, (int)rnd(0, 1));
      int32_t axis;
      fillBits(a);
      for (axis = -1; axis < ndim; axis++) {
        const int64_t n = axis < 0 ? nl_arrayCount(a) : shape[axis];
        if (n == 0 && nl_arrayCount(idx) > 0)
          continue;                             /* testBad */
        if (n > 0)
          fillIndices(idx, n);
        checkTake(a, idx, axis);
      }
      drop(a);
      drop(idx);
    }
}

/* Every wrong index is found, the first one is named, at the ends of the
   pieces too, and put writes nothing */
static void testBad(void) {
  static const int64_t shape[3] = {5, 4, 3}, none[3] = {5, 0, 3};
  static const int64_t places[7] = {0, 1, 511, 512, 513, 1023, 1299};
  static const int64_t two[2] = {100, 13};
  nl_Array *a[2], *empty = make(NL_INT16, 3, none, 1);
  const double one = 1.0;
  int i, j, v, layout;
  int32_t axis;
  a[0] = make(NL_FLOAT64, 3, shape, 1);
  a[1] = make(NL_FLOAT64, 3, shape, 0);
  for (layout = 0; layout < 2; layout++) {
    nl_Array *idx = make(NL_INT64, 2, two, layout);
    fillBits(a[layout]);
    for (axis = -1; axis < 3; axis++) {
      const int64_t n = axis < 0 ? 60 : shape[axis];
      const int64_t wrong[6] = {0, -1, n + 1, INT64_MIN, INT64_MAX, -n};
      int64_t rs[NL_MAXDIM];
      const int32_t nd = takeShape(a[0], idx, axis, rs);
      nl_Array *out = make(NL_FLOAT64, nd, rs, 1);
      for (i = 0; i < 7; i++)
        for (v = 0; v < 6; v++) {
          nl_BadIndex bad = {0, 0};
          paint(out);
          fillIndices(idx, n);
          memcpy(linear(idx, places[i]), &wrong[v], 8);
          if (places[i] < 1299)                 /* a later one */
            memcpy(linear(idx, 1299), &wrong[(v + 1) % 6], 8);
          NL_CHECK_I64(nl_take(out, a[layout], idx, axis, &bad), ==,
                       NL_EINDEX);
          NL_CHECK_I64(bad.at, ==, places[i] + 1);
          NL_CHECK_I64(bad.value, ==, wrong[v]);
          NL_CHECK(restUntouched(out));
          if (axis < 0)
            for (j = 0; j < 2; j++) {
              char *was = photo(a[j]);
              bad.at = bad.value = 0;
              NL_CHECK_I64(nl_put(a[j], idx, NULL, &one, &bad, NULL), ==,
                           NL_EINDEX);
              NL_CHECK_I64(bad.at, ==, places[i] + 1);
              NL_CHECK_I64(bad.value, ==, wrong[v]);
              NL_CHECK(unchanged(a[j], was));
            }
        }
      drop(out);
    }
    drop(idx);
  }
  /* an array without elements has no index, an axis beside the empty one
     has */
  for (axis = -1; axis < 3; axis++) {
    static const int64_t single = 1;
    nl_Array *idx = make(NL_INT64, 1, &single, 1), *out;
    int64_t rs[NL_MAXDIM], k;
    nl_BadIndex bad = {0, 0};
    out = make(NL_INT16, takeShape(empty, idx, axis, rs), rs, 1);
    k = 1;
    memcpy(nl_arrayData(idx), &k, 8);
    NL_CHECK_I64(nl_take(out, empty, idx, axis, &bad), ==,
                 axis == 0 || axis == 2 ? NL_OK : NL_EINDEX);
    k = 6;
    memcpy(nl_arrayData(idx), &k, 8);
    NL_CHECK_I64(nl_take(out, empty, idx, axis, &bad), ==, NL_EINDEX);
    NL_CHECK(bad.at == 1 && bad.value == 6);
    drop(idx);
    drop(out);
  }
  drop(a[0]);
  drop(a[1]);
  drop(empty);
}

/* ---- put ---------------------------------------------------------------- */

/* Puts the elements of values (or the one at value) at idx and compares with
   the last value for every element, taken before the call */
static void checkPut(const nl_Array *a, const nl_Array *idx,
                     const nl_Array *values, const void *value) {
  const int64_t n = nl_arrayCount(a), m = nl_arrayCount(idx);
  const int64_t es = esOf(a->dtype);
  char *want = (char *)malloc((size_t)(n * es) + 1), *was = photo(a);
  nl_BadIndex bad;
  nl_MemStats m0, m1;
  int64_t k, faults = 0, wrong = 0, i;
  char *mine = (char *)calloc((size_t)a->buffer->size, 1);
  if (want == NULL || mine == NULL)
    abort();
  for (k = 0; k < n; k++) {
    memcpy(want + k * es, linear(a, k), (size_t)es);
    memset(mine + (linear(a, k) - a->buffer->data), 1, (size_t)es);
  }
  for (k = 0; k < m; k++) {
    nl_ConvCtx none = {NULL};
    char *ops[2];
    static const int64_t steps[2] = {0, 0};
    ops[0] = want + (indexOf(idx, k) - 1) * es;
    if (values == NULL) {
      memcpy(ops[0], value, (size_t)es);
    } else {
      ops[1] = linear(values, k);
      nl_kernConvert[values->dtype][a->dtype](&none, 1, ops, steps);
    }
    written++;
  }
  nl_memStats(&m0);
  NL_CHECK_I64(nl_put(a, idx, values, value, &bad, NULL), ==, NL_OK);
  nl_memStats(&m1);
  NL_CHECK_I64(m1.liveBytes, ==, m0.liveBytes);
  for (k = 0; k < n; k++)
    faults += memcmp(want + k * es, linear(a, k), (size_t)es) != 0;
  NL_CHECK_MSG(faults == 0, "put, %s into %s, %d axes, %lld indices: %lld "
               "faults", values != NULL ? nl_dtype(values->dtype)->name
               : "a value", nl_dtype(a->dtype)->name, (int)a->ndim,
               (long long)m, (long long)faults);
  for (i = 0; i < (int64_t)a->buffer->size; i++)
    wrong += !mine[i] && was[i] != a->buffer->data[i];
  NL_CHECK_I64(wrong, ==, 0);
  free(want);
  free(was);
  free(mine);
}

static void testPut(void) {
  int d, e, round;
  for (d = 0; d < NL_NDTYPES; d++)
    for (e = -1; e < NL_NDTYPES; e++) {
      if (e >= 0 && !nl_dtypeSameKind(e, d))
        continue;
      for (round = 0; round < 60; round++) {
        int64_t shape[NL_MAXDIM], ishape[NL_MAXDIM], total;
        const int32_t ndim = rndShape(shape, 3, 1);
        const int32_t ind = rndShape(ishape, 3, round % 9 > 0);
        nl_Array *a = make(d, ndim, shape, (int)rnd(0, 1));
        nl_Array *idx = make(NL_INT64, ind, ishape, (int)rnd(0, 1));
        nl_Array *v = NULL;
        uint64_t some[2] = {next64(), next64()};
        if (d == NL_BOOL)
          some[0] = round % 2 ? UINT64_C(0x0101010101010101) : 0;
        fillBits(a);
        fillIndices(idx, nl_arrayCount(a));
        total = nl_arrayCount(idx);
        if (e >= 0) {                           /* as many, in the same shape
                                                   or another one */
          v = round % 2 ? make(e, 1, &total, (int)rnd(0, 1))
            : make(e, ind, ishape, (int)rnd(0, 1));
          fillBits(v);
        }
        checkPut(a, idx, v, v != NULL ? NULL : some);
        drop(a);
        drop(idx);
        if (v != NULL)
          drop(v);
      }
    }
}

/* A view on the buffer of a 1-D array of n elements: m elements from first
   (from 0) with a step */
static void part(nl_Array *to, const nl_Array *a, int64_t first, int64_t m,
                 int64_t step, int dtype) {
  const int64_t s = step * esOf(a->dtype);
  if (nl_arrayView(to, a->buffer, a->offset + first * esOf(a->dtype), dtype,
                   1, &m, &s, 0) != NL_OK)
    abort();
}

/* Changes an index, as a finalizer can while the script's collector makes
   room */
static void spoil(void *ud) {
  const int64_t zero = 0;
  memcpy(ud, &zero, 8);
}

/* idx and values in the memory of the target: as if both were read first */
static void testPutOverlap(void) {
  enum { N = 1400 };
  static const int64_t n = N;
  int64_t before[N], want[N], k;
  nl_Array *a = make(NL_INT64, 1, &n, 1);
  int64_t *x = (int64_t *)(void *)nl_arrayData(a);
  nl_ArrayStore idx, values;
  int which, left;
  for (which = 1; which < 4; which++) {         /* 1: values, 2: idx shared,
                                                   3: both */
    nl_Array *other = make(NL_INT64, 1, &n, 1);
    nl_BadIndex bad;
    for (k = 0; k < N; k++)
      before[k] = x[k] = rnd(1, N);
    fillIndices(other, N);
    part(&idx.a, which & 2 ? a : other, 200, 700, 1, NL_INT64);
    part(&values.a, which & 1 ? a : other, 1399, 700, -2, NL_INT64);
    memcpy(want, before, sizeof want);
    for (k = 0; k < 700; k++)
      want[indexOf(&idx.a, k) - 1] = indexOf(&values.a, k);
    NL_CHECK_I64(nl_put(a, &idx.a, &values.a, NULL, &bad, NULL), ==, NL_OK);
    NL_CHECK(memcmp(want, x, sizeof want) == 0);
    /* without the memory for the first or the second copy */
    for (left = 1; left <= (which == 3 ? 2 : 1); left++) {
      for (k = 0; k < N; k++)
        before[k] = x[k] = rnd(1, N);
      nl_testFailAlloc(left);
      NL_CHECK_I64(nl_put(a, &idx.a, &values.a, NULL, &bad, NULL), ==,
                   NL_ENOMEM);
      nl_testFailAlloc(0);
      NL_CHECK(memcmp(before, x, sizeof before) == 0);
    }
    if (which == 1) {                           /* an index that the callback
                                                   for more memory spoils */
      nl_LowMemory low;
      low.fn = spoil;
      low.ud = linear(&idx.a, 650);
      nl_testFailAlloc(1);
      NL_CHECK_I64(nl_put(a, &idx.a, &values.a, NULL, &bad, &low), ==,
                   NL_EINDEX);
      nl_testFailAlloc(0);
      NL_CHECK(bad.at == 651 && bad.value == 0);
      NL_CHECK(memcmp(before, x, sizeof before) == 0);
    }
    nl_arrayRelease(&idx.a);
    nl_arrayRelease(&values.a);
    drop(other);
  }
  NL_CHECK_I64(a->buffer->refs, ==, 1);
  drop(a);
}

/* ---- pack, nonzero ------------------------------------------------------ */

static void putReal(int d, char *p, double x) {
  if (d == NL_FLOAT32)
    putFloat(p, x);
  else
    memcpy(p, &x, 8);
}

/* Random elements of which about the share of 1 / most is 0, zeros of both
   signs and NaN among them */
static void fillSome(const nl_Array *a, int64_t most) {
  const int d = a->dtype;
  int64_t idx[NL_MAXDIM] = {0};
  if (nl_arrayCount(a) == 0)
    return;
  fillBits(a);
  do {
    char *p = at(a, idx);
    if (most == 0 || rnd(1, most) == 1) {
      memset(p, 0, (size_t)esOf(d));
      if (kindOf(d) == NL_KIND_FLOAT && rnd(0, 1))
        putReal(d, p, -0.0);
      if (kindOf(d) == NL_KIND_COMPLEX)
        putComplex(d, p, rnd(0, 1) ? -0.0 : 0.0, rnd(0, 1) ? -0.0 : 0.0);
    } else if (d == NL_BOOL) {
      *p = rnd(0, 1) ? 1 : 2;
    } else if (kindOf(d) == NL_KIND_FLOAT && rnd(0, 3) == 0) {
      putReal(d, p, (double)NAN);
    } else if (kindOf(d) == NL_KIND_COMPLEX && rnd(0, 1)) {
      putComplex(d, p, rnd(0, 1) ? 0.0 : 1.0, 1.5); /* only one part */
    }
  } while (next(a, idx, -1));
}

static int isZero(const nl_Array *a, const int64_t *idx) {
  const Value v = readValue(a->dtype, at(a, idx));
  return v.iv == 0 && v.re == 0.0 && v.im == 0.0;
}

static int64_t countOf(const nl_Array *a) {
  const nl_ReduceOpts how = {1, 0, NULL};
  int64_t n = -1;
  NL_CHECK_I64(nl_reduceAll(a, NL_RED_COUNT, &how, &n), ==, NL_OK);
  return n;
}

/* more: so many elements too few (< 0) or too many are in the result */
static void checkPack(const nl_Array *a, const nl_Array *mask, int64_t more) {
  const int64_t es = esOf(a->dtype), all = countOf(mask);
  const int64_t n = all + more < 0 ? 0 : all + more;
  int64_t idx[NL_MAXDIM] = {0}, k = 0, bad = 0;
  nl_Array *out = make(a->dtype, 1, &n, 1);
  static const char zeros[16];
  paint(out);
  nl_testFailAlloc(1);
  NL_CHECK_I64(nl_pack(out, a, mask), ==, NL_OK);
  nl_testFailAlloc(0);
  if (nl_arrayCount(a) > 0)
    do {
      if (!isZero(mask, idx)) {
        if (k < n)
          bad += !copied(a->dtype, at(a, idx), nl_arrayData(out) + k * es);
        k++;
      }
    } while (next(a, idx, -1));
  NL_CHECK_I64(k, ==, all);
  for (; k < n; k++)
    bad += memcmp(nl_arrayData(out) + k * es, zeros, (size_t)es) != 0;
  NL_CHECK_MSG(bad == 0, "pack, %s, %d axes, %lld of %lld: %lld faults",
               nl_dtype(a->dtype)->name, (int)a->ndim, (long long)all,
               (long long)nl_arrayCount(a), (long long)bad);
  NL_CHECK(restUntouched(out));
  packed += n;
  drop(out);
}

static void checkNonzero(const nl_Array *a, int64_t more) {
  const int64_t all = countOf(a), n = all + more < 0 ? 0 : all + more;
  const nl_Array *out[NL_MAXDIM];
  nl_Array *mine[NL_MAXDIM];
  int64_t idx[NL_MAXDIM] = {0}, k = 0, bad = 0;
  int32_t j;
  for (j = 0; j < a->ndim; j++) {
    out[j] = mine[j] = make(NL_INT64, 1, &n, 1);
    paint(mine[j]);
  }
  nl_testFailAlloc(1);
  NL_CHECK_I64(nl_nonzero(out, a), ==, NL_OK);
  nl_testFailAlloc(0);
  if (nl_arrayCount(a) > 0)
    do {
      if (!isZero(a, idx)) {
        for (j = 0; j < a->ndim && k < n; j++)
          bad += indexOf(out[j], k) != idx[j] + 1;
        k++;
      }
    } while (next(a, idx, -1));
  NL_CHECK_I64(k, ==, all);
  for (; k < n; k++)
    for (j = 0; j < a->ndim; j++)
      bad += indexOf(out[j], k) != 0;
  NL_CHECK_MSG(bad == 0, "nonzero, %s, %d axes, %lld of %lld: %lld faults",
               nl_dtype(a->dtype)->name, (int)a->ndim, (long long)all,
               (long long)nl_arrayCount(a), (long long)bad);
  for (j = 0; j < a->ndim; j++) {
    NL_CHECK(restUntouched(mine[j]));
    drop(mine[j]);
  }
  found += n;
}

static void testMasks(void) {
  static const int64_t shares[6] = {0, 1, 2, 5, 50, 1000000};
  int d, round;
  for (d = 0; d < NL_NDTYPES; d++)
    for (round = 0; round < 240; round++) {
      int64_t shape[NL_MAXDIM];
      const int32_t ndim = rndShape(shape, 4, round % 10 == 0 ? 0 : 1);
      const int64_t more = round % 4 ? 0 : rnd(-3, 3);
      nl_Array *a = make(d, ndim, shape, (int)rnd(0, 1));
      nl_Array *mask = make(NL_BOOL, ndim, shape, (int)rnd(0, 1));
      fillBits(a);
      fillSome(mask, shares[round % 6]);
      checkPack(a, mask, more);
      fillSome(a, shares[round % 6]);
      checkNonzero(a, more);
      drop(a);
      drop(mask);
    }
}

/* ---- Errors ------------------------------------------------------------- */

static void testErrors(void) {
  static const int64_t n = 6, two[2] = {2, 3}, other[2] = {3, 2}, five = 5;
  nl_Array *a = make(NL_FLOAT64, 2, two, 1), *x = make(NL_FLOAT64, 1, &n, 1);
  nl_Array *y = make(NL_FLOAT64, 1, &five, 1), *f = make(NL_FLOAT32, 1, &n, 1);
  nl_Array *idx = make(NL_INT64, 1, &n, 1), *i2 = make(NL_INT64, 1, &n, 1);
  nl_Array *m = make(NL_BOOL, 2, two, 1), *w = make(NL_BOOL, 2, other, 1);
  nl_Array *m1 = make(NL_BOOL, 1, &n, 1);
  const nl_Array *pair[2];
  nl_ArrayStore fixed, gap, gone;
  nl_BadIndex bad;
  const double one = 1.0;
  fillIndices(idx, 6);
  memset(nl_arrayData(m), 1, 6);
  memset(nl_arrayData(m1), 1, 6);
  if (nl_arrayView(&fixed.a, x->buffer, 0, NL_FLOAT64, 1, &n, NULL,
                   NL_ARRAY_READONLY) != NL_OK)
    abort();
  {                                             /* not contiguous */
    static const int64_t three = 3;
    part(&gap.a, x, 0, three, 2, NL_FLOAT64);
  }
  memcpy(&gone, &fixed, sizeof gone);
  gone.a.buffer = NULL;
  /* take */
  NL_CHECK_I64(nl_take(x, a, idx, -1, &bad), ==, NL_OK);
  NL_CHECK_I64(nl_take(NULL, a, idx, -1, &bad), ==, NL_EINVAL);
  NL_CHECK_I64(nl_take(x, NULL, idx, -1, &bad), ==, NL_EINVAL);
  NL_CHECK_I64(nl_take(x, a, NULL, -1, &bad), ==, NL_EINVAL);
  NL_CHECK_I64(nl_take(x, &gone.a, idx, -1, &bad), ==, NL_EINVAL);
  NL_CHECK_I64(nl_take(x, a, idx, 2, &bad), ==, NL_EINVAL);
  NL_CHECK_I64(nl_take(x, a, x, -1, &bad), ==, NL_EINVAL);
  NL_CHECK_I64(nl_take(f, a, idx, -1, &bad), ==, NL_EINVAL);
  NL_CHECK_I64(nl_take(&fixed.a, a, idx, -1, &bad), ==, NL_EINVAL);
  NL_CHECK_I64(nl_take(x, x, idx, -1, &bad), ==, NL_EINVAL);
  NL_CHECK_I64(nl_take(idx, i2, idx, -1, &bad), ==, NL_EINVAL);
  NL_CHECK_I64(nl_take(y, a, idx, -1, &bad), ==, NL_ESHAPE);
  NL_CHECK_I64(nl_take(x, a, idx, 0, &bad), ==, NL_ESHAPE);
  NL_CHECK_I64(nl_take(a, a, idx, -1, &bad), ==, NL_EINVAL);
  {
    static const int64_t three = 3;
    nl_ArrayStore i3;
    part(&i3.a, idx, 0, three, 1, NL_INT64);
    NL_CHECK_I64(nl_take(&gap.a, a, &i3.a, -1, &bad), ==, NL_EINVAL);
    nl_arrayRelease(&i3.a);
  }
  /* put */
  NL_CHECK_I64(nl_put(a, idx, x, NULL, &bad, NULL), ==, NL_OK);
  NL_CHECK_I64(nl_put(a, idx, x, &one, &bad, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_put(a, idx, NULL, NULL, &bad, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_put(NULL, idx, x, NULL, &bad, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_put(a, NULL, x, NULL, &bad, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_put(&gone.a, idx, x, NULL, &bad, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_put(a, idx, &gone.a, NULL, &bad, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_put(a, x, x, NULL, &bad, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_put(a, idx, f, NULL, &bad, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_put(i2, idx, x, NULL, &bad, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_put(&fixed.a, idx, a, NULL, &bad, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_put(a, idx, y, NULL, &bad, NULL), ==, NL_ESHAPE);
  /* pack */
  NL_CHECK_I64(nl_pack(x, a, m), ==, NL_OK);
  NL_CHECK_I64(nl_pack(NULL, a, m), ==, NL_EINVAL);
  NL_CHECK_I64(nl_pack(x, NULL, m), ==, NL_EINVAL);
  NL_CHECK_I64(nl_pack(x, a, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_pack(x, a, a), ==, NL_EINVAL);
  NL_CHECK_I64(nl_pack(f, a, m), ==, NL_EINVAL);
  NL_CHECK_I64(nl_pack(a, a, m), ==, NL_EINVAL);
  NL_CHECK_I64(nl_pack(x, x, m1), ==, NL_EINVAL);
  NL_CHECK_I64(nl_pack(&fixed.a, a, m), ==, NL_EINVAL);
  NL_CHECK_I64(nl_pack(&gap.a, a, m), ==, NL_EINVAL);
  NL_CHECK_I64(nl_pack(x, a, w), ==, NL_ESHAPE);
  NL_CHECK_I64(nl_pack(x, a, m1), ==, NL_ESHAPE);
  {                                             /* out has two axes; the mask
                                                   has one more */
    static const int64_t more[2] = {6, 1};
    nl_Array *o = make(NL_FLOAT64, 2, more, 1);
    nl_Array *v = make(NL_FLOAT64, 1, &n, 1);
    nl_Array *m2 = make(NL_BOOL, 2, more, 1);
    memset(nl_arrayData(m2), 1, 6);
    NL_CHECK_I64(nl_pack(o, a, m), ==, NL_EINVAL);
    NL_CHECK_I64(nl_pack(x, v, m2), ==, NL_ESHAPE);
    drop(o);
    drop(v);
    drop(m2);
  }
  {                                             /* out is the mask */
    nl_Array *b = make(NL_BOOL, 1, &n, 1);
    NL_CHECK_I64(nl_pack(m1, b, m1), ==, NL_EINVAL);
    drop(b);
  }
  /* nonzero */
  pair[0] = idx;
  pair[1] = i2;
  NL_CHECK_I64(nl_nonzero(pair, a), ==, NL_OK);
  NL_CHECK_I64(nl_nonzero(pair, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_nonzero(pair, &gone.a), ==, NL_EINVAL);
  NL_CHECK_I64(nl_nonzero(pair, idx), ==, NL_EINVAL);
  pair[1] = x;
  NL_CHECK_I64(nl_nonzero(pair, a), ==, NL_EINVAL);
  pair[1] = NULL;
  NL_CHECK_I64(nl_nonzero(pair, a), ==, NL_EINVAL);
  {
    nl_Array *shorter = make(NL_INT64, 1, &five, 1);
    pair[1] = shorter;
    NL_CHECK_I64(nl_nonzero(pair, a), ==, NL_EINVAL);
    drop(shorter);
  }
  nl_arrayRelease(&fixed.a);
  nl_arrayRelease(&gap.a);
  drop(a);
  drop(x);
  drop(y);
  drop(f);
  drop(idx);
  drop(i2);
  drop(m);
  drop(w);
  drop(m1);
}

int main(void) {
  NL_RUN(testTake);
  NL_RUN(testBad);
  NL_RUN(testPut);
  NL_RUN(testPutOverlap);
  NL_RUN(testMasks);
  NL_RUN(testErrors);
  printf("test_core_select: %lld elements taken, %lld written, %lld packed, "
         "%lld found\n", taken, written, packed, found);
  return nlt_finish();
}
