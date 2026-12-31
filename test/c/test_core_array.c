/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_core_array.c - the array header: new arrays, views with offset
** and signed byte strides, the checks of a view, clones and release
** (core-array; design sections 5 and 6, #50, #51, #58, #240; the flag
** of bind-lanes, #254)
**
** The bounds check of nl_arrayCheck is compared with an enumeration of
** the bytes of every element: all 1-D and 2-D views with short axes and
** small strides at every byte offset around a buffer, and random 3-D
** views.
*/

#include "nlport.h"

#include "nlarray.h"
#include "nlcomplex.h"
#include "nltest.h"

/* ---- Helpers ------------------------------------------------------------ */

/* The live blocks of nl_alloc, to compare before and after a test */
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

#define CHECK_SAME_COUNTS(now, then)                                    \
  do {                                                                  \
    NL_CHECK_I64((now).bytes, ==, (then).bytes);                        \
    NL_CHECK_I64((now).blocks, ==, (then).blocks);                      \
  } while (0)

/* A header without a buffer, as a failed nl_arrayNew/nl_arrayView
   leaves it */
static int noBuffer(const nl_Array *a) {
  return a->buffer == NULL && a->offset == 0 && a->dtype == NL_NOTYPE
         && a->ndim == 0 && a->flags == 0 && nl_arrayData(a) == NULL;
}

/* The float64 element of a at the 0-based index idx */
static double at(const nl_Array *a, const int64_t *idx) {
  const int64_t *s = nl_arrayStrides(a);
  char *p = nl_arrayData(a);
  double v;
  int32_t k;
  for (k = 0; k < a->ndim; k++)
    p += idx[k] * s[k];
  memcpy(&v, p, sizeof v);
  return v;
}

static double at2(const nl_Array *a, int64_t i, int64_t j) {
  int64_t idx[2];
  idx[0] = i;
  idx[1] = j;
  return at(a, idx);
}

static double at1(const nl_Array *a, int64_t i) {
  return at(a, &i);
}

/* A deterministic generator for the random views (64-bit LCG, the
   upper bits) */
static uint64_t rngState = 0x853c49e6748fea9bu;

static int64_t rnd(int64_t lo, int64_t hi) {
  rngState = rngState * 6364136223846793005u + 1442695040888963407u;
  return lo + (int64_t)((rngState >> 33) % (uint64_t)(hi - lo + 1));
}

/* ---- Sizes and constants ------------------------------------------------- */

static void testSizes(void) {
  NL_CHECK_I64(NL_MAXDIM, ==, 32);
  NL_CHECK_I64(NL_ESHAPE, ==, 3);
  NL_CHECK_I64(NL_ARRAY_SIZE(0), ==, 32);
  NL_CHECK_I64(NL_ARRAY_SIZE(1), ==, 48);
  NL_CHECK_I64(NL_ARRAY_SIZE(2), ==, 64);
  NL_CHECK_I64(NL_ARRAY_SIZE(NL_MAXDIM), ==, 544);
  NL_CHECK_I64(sizeof(nl_ArrayStore), >=, NL_ARRAY_SIZE(NL_MAXDIM));
  NL_CHECK_I64(offsetof(nl_Array, dims) % 8, ==, 0);
}

/* ---- New arrays ---------------------------------------------------------- */

static void testNew(void) {
  static const int64_t shapes[][3] = {
    {5, 0, 0}, {3, 4, 0}, {2, 3, 4}, {0, 0, 0}, {3, 0, 2}, {1, 0, 0},
    {1, 1, 7}, {4, 1, 3}
  };
  static const int32_t ndims[] = {1, 2, 3, 1, 3, 1, 3, 3};
  Counts before = counts();
  int dtype;
  size_t c;
  for (dtype = 0; dtype < NL_NDTYPES; dtype++) {
    const nl_DType *t = nl_dtype(dtype);
    for (c = 0; c < sizeof ndims / sizeof ndims[0]; c++) {
      nl_ArrayStore st;
      nl_Array *a = &st.a;
      int32_t nd = ndims[c], k;
      int64_t count = 1, expect = (int64_t)t->size, i, bytes;
      int zero = (int)(c % 2 == 0);
      const int64_t *sh, *s;
      for (k = 0; k < nd; k++)
        count *= shapes[c][k];
      NL_CHECK_I64(nl_arrayNew(a, dtype, nd, shapes[c], 1, NULL), ==,
                   NL_OK);
      if (a->buffer == NULL)
        continue;
      sh = nl_arrayShape(a);
      s = nl_arrayStrides(a);
      NL_CHECK_I64(nl_bufferRefs(a->buffer), ==, 1);
      NL_CHECK_I64(a->offset, ==, 0);
      NL_CHECK_I64(a->dtype, ==, dtype);
      NL_CHECK_I64(a->ndim, ==, nd);
      NL_CHECK_U64(a->flags, ==, 0);
      NL_CHECK(!nl_arrayReadOnly(a));
      NL_CHECK(nl_arrayData(a) == a->buffer->data);
      NL_CHECK_U64((uintptr_t)nl_arrayData(a) % NL_ALIGN, ==, 0);
      NL_CHECK_I64(nl_arrayCount(a), ==, count);
      NL_CHECK_U64(a->buffer->size, ==, (uint64_t)count * t->size);
      /* column-major strides, a length 0 or 1 counted as 1 */
      for (k = 0; k < nd; k++) {
        NL_CHECK_I64(sh[k], ==, shapes[c][k]);
        NL_CHECK_I64(s[k], ==, expect);
        expect *= shapes[c][k] > 1 ? shapes[c][k] : 1;
      }
      NL_CHECK(nl_arrayIsFortran(a));
      NL_CHECK(nl_arrayIsContiguous(a));
      NL_CHECK_I64(nl_arrayCheck(a->buffer, a->offset, a->dtype, a->ndim,
                                 sh, s, a->flags, NULL), ==, NL_OK);
      /* zeroed with zero = 1 */
      bytes = count * (int64_t)t->size;
      for (i = 0; i < bytes; i++)
        if (nl_arrayData(a)[i] != 0)
          break;
      NL_CHECK_I64(i, ==, bytes);
      NL_CHECK_I64(nl_arrayRelease(a), ==, 1);
      NL_CHECK(a->buffer == NULL && nl_arrayData(a) == NULL);
      /* the rest of the header stays after release */
      NL_CHECK_I64(a->ndim, ==, nd);
      NL_CHECK_I64(nl_arrayRelease(a), ==, 0);
      /* without zeroing */
      NL_CHECK_I64(nl_arrayNew(a, dtype, nd, shapes[c], zero, NULL), ==,
                   NL_OK);
      NL_CHECK_I64(nl_arrayRelease(a), ==, 1);
    }
  }
  {
    Counts now = counts();
    CHECK_SAME_COUNTS(now, before);
  }
}

/* nl_arrayRowOrder: the strides of row order for every shape and dtype */
static void testRowOrder(void) {
  static const struct {
    int32_t ndim;
    int64_t shape[4];
    int64_t strides[4];           /* in elements */
    int fortran;
  } cases[] = {
    {1, {5}, {1}, 1},
    {1, {0}, {1}, 1},
    {2, {3, 4}, {4, 1}, 0},
    {2, {1, 4}, {4, 1}, 1},
    {2, {4, 1}, {1, 1}, 1},
    {3, {2, 3, 4}, {12, 4, 1}, 0},
    {3, {2, 0, 4}, {4, 4, 1}, 1},
    {4, {2, 1, 3, 1}, {3, 3, 1, 1}, 0},
  };
  Counts before = counts(), now;
  int dtype;
  size_t c;
  for (dtype = 0; dtype < NL_NDTYPES; dtype++) {
    int64_t size = (int64_t)nl_dtype(dtype)->size;
    for (c = 0; c < sizeof cases / sizeof cases[0]; c++) {
      nl_ArrayStore st;
      nl_Array *a = &st.a;
      int32_t nd = cases[c].ndim, k;
      if (nl_arrayNew(a, dtype, nd, cases[c].shape, 1, NULL) != NL_OK) {
        NL_CHECK_MSG(0, "no memory");
        continue;
      }
      nl_arrayRowOrder(a);
      for (k = 0; k < nd; k++) {
        NL_CHECK_I64(nl_arrayShape(a)[k], ==, cases[c].shape[k]);
        NL_CHECK_I64(nl_arrayStrides(a)[k], ==, cases[c].strides[k] * size);
      }
      NL_CHECK_I64(a->offset, ==, 0);
      NL_CHECK_U64(a->flags, ==, 0);
      NL_CHECK(nl_arrayIsContiguous(a));
      NL_CHECK_I64(nl_arrayIsFortran(a), ==, cases[c].fortran);
      NL_CHECK_I64(nl_arrayCheck(a->buffer, a->offset, a->dtype, nd,
                                 nl_arrayShape(a), nl_arrayStrides(a),
                                 a->flags, NULL), ==, NL_OK);
      NL_CHECK_I64(nl_arrayRelease(a), ==, 1);
    }
  }
  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

/* The low-memory callback: counts its calls */
static void onLowMemory(void *ud) {
  ++*(int *)ud;
}

static void testNewErrors(void) {
  static const int64_t ones[NL_MAXDIM + 1] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
  };
  nl_ArrayStore st;
  nl_Array *a = &st.a;
  Counts before = counts(), now;
  int64_t shape[3], count, bytes;
  int calls = 0;
  nl_LowMemory low;
  low.fn = onLowMemory;
  low.ud = &calls;

  /* dtype codes */
  NL_CHECK_I64(nl_arrayNew(a, NL_NOTYPE, 1, ones, 0, NULL), ==, NL_EINVAL);
  NL_CHECK(noBuffer(a));
  NL_CHECK_I64(nl_arrayNew(a, NL_NDTYPES, 1, ones, 0, NULL), ==,
               NL_EINVAL);
  NL_CHECK(noBuffer(a));

  /* ndim 1 ... NL_MAXDIM */
  NL_CHECK_I64(nl_arrayNew(a, NL_FLOAT64, 0, ones, 0, NULL), ==,
               NL_ESHAPE);
  NL_CHECK(noBuffer(a));
  NL_CHECK_I64(nl_arrayNew(a, NL_FLOAT64, -1, ones, 0, NULL), ==,
               NL_ESHAPE);
  NL_CHECK_I64(nl_arrayNew(a, NL_FLOAT64, NL_MAXDIM + 1, ones, 0, NULL),
               ==, NL_ESHAPE);
  NL_CHECK(noBuffer(a));
  NL_CHECK_I64(nl_arrayNew(a, NL_FLOAT64, NL_MAXDIM, ones, 0, NULL), ==,
               NL_OK);
  NL_CHECK_I64(nl_arrayCount(a), ==, 1);
  NL_CHECK_I64(nl_arrayStrides(a)[NL_MAXDIM - 1], ==, 8);
  NL_CHECK_I64(nl_arrayRelease(a), ==, 1);

  /* negative lengths */
  shape[0] = 3;
  shape[1] = -1;
  NL_CHECK_I64(nl_arrayNew(a, NL_FLOAT64, 2, shape, 0, NULL), ==,
               NL_ESHAPE);
  NL_CHECK(noBuffer(a));
  shape[1] = INT64_MIN;
  NL_CHECK_I64(nl_arrayCheckShape(2, shape, 8, NULL, NULL), ==, NL_ESHAPE);

  /* the bytes must fit in int64_t: the edge, exactly */
  shape[0] = INT64_MAX;
  NL_CHECK_I64(nl_arrayCheckShape(1, shape, 1, &count, &bytes), ==, NL_OK);
  NL_CHECK_I64(count, ==, INT64_MAX);
  NL_CHECK_I64(bytes, ==, INT64_MAX);
  NL_CHECK_I64(nl_arrayCheckShape(1, shape, 2, NULL, NULL), ==, NL_ESHAPE);
  shape[0] = INT64_MAX / 8;
  NL_CHECK_I64(nl_arrayCheckShape(1, shape, 8, &count, &bytes), ==, NL_OK);
  NL_CHECK_I64(bytes, ==, INT64_MAX / 8 * 8);
  /* a valid shape no block can have: no memory, without the callback */
  NL_CHECK_I64(nl_arrayNew(a, NL_FLOAT64, 1, shape, 0, &low), ==,
               NL_ENOMEM);
  NL_CHECK(noBuffer(a));
  NL_CHECK_I64(calls, ==, 0);
  shape[0] = INT64_MAX / 8 + 1;
  NL_CHECK_I64(nl_arrayNew(a, NL_FLOAT64, 1, shape, 0, NULL), ==,
               NL_ESHAPE);
  NL_CHECK(noBuffer(a));
  /* a product that overflows on the way */
  shape[0] = (int64_t)1 << 32;
  shape[1] = ((int64_t)1 << 31) - 1;
  NL_CHECK_I64(nl_arrayCheckShape(2, shape, 1, &count, NULL), ==, NL_OK);
  NL_CHECK_I64(count, ==, INT64_MAX - (((int64_t)1 << 32) - 1));
  shape[1] = (int64_t)1 << 31;
  NL_CHECK_I64(nl_arrayCheckShape(2, shape, 1, NULL, NULL), ==, NL_ESHAPE);
  shape[0] = (int64_t)1 << 31;
  NL_CHECK_I64(nl_arrayCheckShape(2, shape, 1, NULL, NULL), ==, NL_OK);
  NL_CHECK_I64(nl_arrayCheckShape(2, shape, 2, NULL, NULL), ==, NL_ESHAPE);

  /* an axis of length 0 does not hide the overflow of the others (the
     strides after it would not fit), as in NumPy */
  shape[0] = 0;
  shape[1] = INT64_MAX / 8 + 1;
  NL_CHECK_I64(nl_arrayNew(a, NL_FLOAT64, 2, shape, 0, NULL), ==,
               NL_ESHAPE);
  shape[0] = INT64_MAX / 8 + 1;
  shape[1] = 0;
  NL_CHECK_I64(nl_arrayNew(a, NL_FLOAT64, 2, shape, 0, NULL), ==,
               NL_ESHAPE);
  /* but 0 elements with strides up to 2^62 are an array of 0 bytes */
  shape[0] = (int64_t)1 << 31;
  shape[1] = (int64_t)1 << 31;
  shape[2] = 0;
  NL_CHECK_I64(nl_arrayNew(a, NL_INT8, 3, shape, 1, NULL), ==, NL_OK);
  NL_CHECK_I64(nl_arrayCount(a), ==, 0);
  NL_CHECK_U64(a->buffer->size, ==, 0);
  NL_CHECK_I64(nl_arrayStrides(a)[2], ==, (int64_t)1 << 62);
  NL_CHECK(nl_arrayIsFortran(a));
  NL_CHECK_I64(nl_arrayRelease(a), ==, 1);

  /* a failed allocation, with and without the low-memory callback */
  shape[0] = 3;
  shape[1] = 4;
  nl_testFailAlloc(1);
  NL_CHECK_I64(nl_arrayNew(a, NL_FLOAT64, 2, shape, 1, NULL), ==,
               NL_ENOMEM);
  NL_CHECK(noBuffer(a));
  nl_testFailAlloc(1);
  NL_CHECK_I64(nl_arrayNew(a, NL_FLOAT64, 2, shape, 1, &low), ==, NL_OK);
  NL_CHECK_I64(calls, ==, 1);
  NL_CHECK_I64(nl_arrayCount(a), ==, 12);
  NL_CHECK_I64(nl_arrayRelease(a), ==, 1);
  nl_testFailAlloc(0);

  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

/* ---- Views --------------------------------------------------------------- */

/* A 3 x 4 float64 matrix with the values 1 ... 12 in column order */
static int matrix(nl_Array *a) {
  int64_t shape[2], k;
  shape[0] = 3;
  shape[1] = 4;
  if (nl_arrayNew(a, NL_FLOAT64, 2, shape, 0, NULL) != NL_OK)
    return 0;
  for (k = 0; k < 12; k++) {
    double v = (double)(k + 1);
    memcpy(nl_arrayData(a) + 8 * k, &v, sizeof v);
  }
  return 1;
}

static void testViews(void) {
  nl_ArrayStore sa, sv;
  nl_Array *A = &sa.a, *v = &sv.a;
  Counts before = counts(), now;
  int64_t shape[3], strides[3], i, j;
  const char *why = "unchanged";
  if (!matrix(A)) {
    NL_CHECK_MSG(0, "no memory for the matrix");
    return;
  }
  NL_CHECK_F64(at2(A, 1, 2), ==, 8.0);

  /* the transpose: strides swapped, row order */
  shape[0] = 4;
  shape[1] = 3;
  strides[0] = 24;
  strides[1] = 8;
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                            0), ==, NL_OK);
  NL_CHECK_I64(nl_bufferRefs(A->buffer), ==, 2);
  NL_CHECK(v->buffer == A->buffer);
  for (i = 0; i < 4; i++)
    for (j = 0; j < 3; j++)
      NL_CHECK_F64(at2(v, i, j), ==, at2(A, j, i));
  NL_CHECK(!nl_arrayIsFortran(v));
  NL_CHECK(nl_arrayIsContiguous(v));
  NL_CHECK(!nl_arrayReadOnly(v));
  NL_CHECK_I64(nl_arrayRelease(v), ==, 0);
  NL_CHECK_I64(nl_bufferRefs(A->buffer), ==, 1);

  /* row 2: offset 8, stride 24 */
  shape[0] = 4;
  strides[0] = 24;
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 8, NL_FLOAT64, 1, shape, strides,
                            0), ==, NL_OK);
  NL_CHECK_F64(at1(v, 0), ==, 2.0);
  NL_CHECK_F64(at1(v, 3), ==, 11.0);
  NL_CHECK(!nl_arrayIsFortran(v));
  NL_CHECK(!nl_arrayIsContiguous(v));
  nl_arrayRelease(v);

  /* column 3 without strides: column-major, contiguous */
  shape[0] = 3;
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 48, NL_FLOAT64, 1, shape, NULL,
                            0), ==, NL_OK);
  NL_CHECK_I64(nl_arrayStrides(v)[0], ==, 8);
  NL_CHECK_F64(at1(v, 0), ==, 7.0);
  NL_CHECK(nl_arrayIsFortran(v));
  nl_arrayRelease(v);

  /* the same column turned round: offset at its end, stride -8 */
  strides[0] = -8;
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 64, NL_FLOAT64, 1, shape,
                            strides, 0), ==, NL_OK);
  NL_CHECK_F64(at1(v, 0), ==, 9.0);
  NL_CHECK_F64(at1(v, 2), ==, 7.0);
  NL_CHECK(!nl_arrayIsFortran(v));
  NL_CHECK(!nl_arrayIsContiguous(v));
  nl_arrayRelease(v);

  /* the whole matrix turned round in both axes: starts at the last
     element, the first one is the last element of the view */
  shape[0] = 3;
  shape[1] = 4;
  strides[0] = -8;
  strides[1] = -24;
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 88, NL_FLOAT64, 2, shape,
                            strides, 0), ==, NL_OK);
  NL_CHECK_F64(at2(v, 0, 0), ==, 12.0);
  NL_CHECK_F64(at2(v, 2, 3), ==, 1.0);
  nl_arrayRelease(v);
  /* one byte further is outside */
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 96, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);
  NL_CHECK_STR(why, "an element lies outside the buffer");
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 80, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);

  /* a 2 x 2 block at (2, 2): not contiguous */
  shape[0] = 2;
  shape[1] = 2;
  strides[0] = 8;
  strides[1] = 24;
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 32, NL_FLOAT64, 2, shape,
                            strides, 0), ==, NL_OK);
  NL_CHECK_F64(at2(v, 0, 0), ==, 5.0);
  NL_CHECK_F64(at2(v, 1, 1), ==, 9.0);
  NL_CHECK(!nl_arrayIsFortran(v));
  NL_CHECK(!nl_arrayIsContiguous(v));
  nl_arrayRelease(v);

  /* broadcasting: stride 0 on an axis longer than 1 is read-only, on an
     axis of length 1 not (expand stays writable) */
  shape[0] = 3;
  shape[1] = 5;
  strides[0] = 8;
  strides[1] = 0;
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                            0), ==, NL_OK);
  NL_CHECK(nl_arrayReadOnly(v));
  NL_CHECK_F64(at2(v, 2, 4), ==, 3.0);
  nl_arrayRelease(v);
  shape[1] = 1;
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                            0), ==, NL_OK);
  NL_CHECK(!nl_arrayReadOnly(v));
  NL_CHECK(nl_arrayIsFortran(v));
  nl_arrayRelease(v);
  /* expand: a new axis of length 1 with any stride */
  shape[0] = 1;
  shape[1] = 3;
  strides[0] = 800;
  strides[1] = 8;
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                            0), ==, NL_OK);
  NL_CHECK(nl_arrayIsFortran(v));
  NL_CHECK(!nl_arrayReadOnly(v));
  nl_arrayRelease(v);

  /* readonly asked for */
  shape[0] = 12;
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 0, NL_FLOAT64, 1, shape, NULL,
                            NL_ARRAY_READONLY), ==, NL_OK);
  NL_CHECK(nl_arrayReadOnly(v));
  NL_CHECK_U64(v->flags, ==, NL_ARRAY_READONLY);
  nl_arrayRelease(v);

  /* another dtype on the same bytes: the core allows it (real/imag) */
  shape[0] = 96;
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 0, NL_INT8, 1, shape, NULL, 0),
               ==, NL_OK);
  NL_CHECK(nl_arrayIsFortran(v));
  nl_arrayRelease(v);

  /* the checks, each with its reason */
  shape[0] = 3;
  shape[1] = 4;
  strides[0] = 8;
  strides[1] = 24;
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_OK);
  NL_CHECK(why == NULL);
  NL_CHECK_I64(nl_arrayCheck(NULL, 0, NL_FLOAT64, 2, shape, strides, 0,
                             &why), ==, NL_EINVAL);
  NL_CHECK_STR(why, "no buffer");
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 0, 12, 2, shape, strides, 0, &why),
               ==, NL_EINVAL);
  NL_CHECK_STR(why, "not a dtype code");
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 0, NL_FLOAT64, 0, shape, strides,
                             0, &why), ==, NL_ESHAPE);
  NL_CHECK_STR(why, "ndim must be 1 to 32");
  shape[1] = -4;
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_ESHAPE);
  NL_CHECK_STR(why, "a negative length, or more bytes than int64 counts");
  shape[1] = 4;
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                             2, &why), ==, NL_EINVAL);
  NL_CHECK_STR(why, "an unknown flag");
  strides[1] = 20;
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);
  NL_CHECK_STR(why, "a stride is not a multiple of the element size");
  strides[1] = 24;
  shape[1] = 3;
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 4, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);
  NL_CHECK_STR(why, "the first element is not aligned for its dtype");
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 24, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_OK);
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 32, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);
  NL_CHECK_STR(why, "an element lies outside the buffer");
  NL_CHECK_I64(nl_arrayCheck(A->buffer, -8, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);
  NL_CHECK_STR(why, "an element lies outside the buffer");
  /* a failed view retains nothing and leaves no buffer */
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 32, NL_FLOAT64, 2, shape,
                            strides, 0), ==, NL_EINVAL);
  NL_CHECK(noBuffer(v));
  NL_CHECK_I64(nl_bufferRefs(A->buffer), ==, 1);
  NL_CHECK_I64(nl_arrayRelease(v), ==, 0);

  /* strides whose extents overflow int64_t */
  shape[0] = 2;
  shape[1] = 2;
  strides[0] = INT64_MAX - 7;
  strides[1] = 8;
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);
  NL_CHECK_STR(why, "an element lies outside the buffer");
  strides[0] = INT64_MIN;
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);
  shape[0] = 3;
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);
  strides[0] = -((int64_t)1 << 62);
  strides[1] = -((int64_t)1 << 62);
  shape[1] = 3;
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 88, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);
  strides[0] = (int64_t)1 << 62;
  strides[1] = (int64_t)1 << 62;
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);
  NL_CHECK_I64(nl_arrayCheck(A->buffer, INT64_MAX - 7, NL_FLOAT64, 1,
                             shape, strides, 0, &why), ==, NL_EINVAL);
  NL_CHECK_I64(nl_arrayCheck(A->buffer, INT64_MIN, NL_FLOAT64, 1, shape,
                             strides, 0, &why), ==, NL_EINVAL);

  /* views without elements: the offset inside 0 ... size, any strides
     that are multiples of the element size */
  shape[0] = 0;
  shape[1] = 3;
  strides[0] = INT64_MIN;
  strides[1] = INT64_MAX - 7;
  NL_CHECK_I64(nl_arrayView(v, A->buffer, 96, NL_FLOAT64, 2, shape,
                            strides, 0), ==, NL_OK);
  NL_CHECK_I64(nl_arrayCount(v), ==, 0);
  NL_CHECK(nl_arrayIsFortran(v));
  NL_CHECK(nl_arrayIsContiguous(v));
  nl_arrayRelease(v);
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 104, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);
  NL_CHECK_STR(why, "the offset lies outside the buffer");
  NL_CHECK_I64(nl_arrayCheck(A->buffer, -8, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_EINVAL);
  NL_CHECK_I64(nl_arrayCheck(A->buffer, 0, NL_FLOAT64, 2, shape, strides,
                             0, &why), ==, NL_OK);

  NL_CHECK_I64(nl_arrayRelease(A), ==, 1);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

/* real and imaginary parts of complex arrays */
static void testComplexParts(void) {
  nl_ArrayStore sz, sr, si;
  nl_Array *Z = &sz.a, *re = &sr.a, *im = &si.a;
  int64_t shape[2], strides[2], k;
  Counts before = counts(), now;
  shape[0] = 2;
  shape[1] = 3;
  if (nl_arrayNew(Z, NL_COMPLEX128, 2, shape, 0, NULL) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  NL_CHECK_I64(nl_arrayStrides(Z)[0], ==, 16);
  NL_CHECK_I64(nl_arrayStrides(Z)[1], ==, 32);
  for (k = 0; k < 6; k++) {
    nl_Complex z = nl_complex((double)k, -(double)k - 0.5);
    memcpy(nl_arrayData(Z) + 16 * k, &z, sizeof z);
  }
  NL_CHECK_I64(nl_arrayView(re, Z->buffer, Z->offset, NL_FLOAT64, 2,
                            nl_arrayShape(Z), nl_arrayStrides(Z), 0), ==,
               NL_OK);
  NL_CHECK_I64(nl_arrayView(im, Z->buffer, Z->offset + 8, NL_FLOAT64, 2,
                            nl_arrayShape(Z), nl_arrayStrides(Z), 0), ==,
               NL_OK);
  NL_CHECK_F64(at2(re, 1, 2), ==, 5.0);
  NL_CHECK_F64(at2(im, 1, 2), ==, -5.5);
  NL_CHECK(!nl_arrayIsContiguous(re));
  NL_CHECK_I64(nl_bufferRefs(Z->buffer), ==, 3);
  nl_arrayRelease(re);
  nl_arrayRelease(im);
  nl_arrayRelease(Z);

  /* complex64: the parts are float32 at offsets 0 and 4 */
  shape[0] = 5;
  if (nl_arrayNew(Z, NL_COMPLEX64, 1, shape, 1, NULL) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  strides[0] = 8;
  NL_CHECK_I64(nl_arrayView(im, Z->buffer, 4, NL_FLOAT32, 1, shape, strides,
                            0), ==, NL_OK);
  NL_CHECK_I64(nl_arrayCheck(Z->buffer, 2, NL_FLOAT32, 1, shape, strides,
                             0, NULL), ==, NL_EINVAL);
  /* a complex64 view must be aligned to 4 only, a complex128 one to 8 */
  shape[0] = 4;
  NL_CHECK_I64(nl_arrayCheck(Z->buffer, 4, NL_COMPLEX64, 1, shape, strides,
                             0, NULL), ==, NL_OK);
  strides[0] = 16;
  shape[0] = 2;
  NL_CHECK_I64(nl_arrayCheck(Z->buffer, 8, NL_COMPLEX128, 1, shape,
                             strides, 0, NULL), ==, NL_OK);
  NL_CHECK_I64(nl_arrayCheck(Z->buffer, 4, NL_COMPLEX128, 1, shape,
                             strides, 0, NULL), ==, NL_EINVAL);
  strides[0] = 8;
  NL_CHECK_I64(nl_arrayCheck(Z->buffer, 8, NL_COMPLEX128, 1, shape,
                             strides, 0, NULL), ==, NL_EINVAL);
  nl_arrayRelease(im);
  nl_arrayRelease(Z);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

/* Views on foreign memory: read-only buffers and unaligned data */
static void testForeign(void) {
  static double block[16];
  static unsigned char bytes[40];
  nl_ArrayStore sv;
  nl_Array *v = &sv.a;
  nl_Buffer *b;
  int64_t shape[1], strides[1];
  int dtype;
  shape[0] = 16;
  if (nl_bufferFromForeign(block, 0, sizeof block, NL_BUFFER_READONLY, NULL,
                           NULL, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no foreign buffer");
    return;
  }
  NL_CHECK_I64(nl_arrayView(v, b, 0, NL_FLOAT64, 1, shape, NULL, 0), ==,
               NL_OK);
  NL_CHECK(nl_arrayReadOnly(v));
  NL_CHECK(nl_arrayData(v) == (char *)block);
  nl_arrayRelease(v);
  nl_bufferRelease(b);

  /* data at an odd address: each dtype by the alignment of its base
     type, also at every offset */
  if (nl_bufferFromForeign(bytes + 1, 0, 32, 0, NULL, NULL, NULL, &b)
      != NL_OK) {
    NL_CHECK_MSG(0, "no foreign buffer");
    return;
  }
  for (dtype = 0; dtype < NL_NDTYPES; dtype++) {
    const nl_DType *t = nl_dtype(dtype);
    int64_t off;
    shape[0] = 1;
    strides[0] = (int64_t)t->size;
    for (off = 0; off + (int64_t)t->size <= 32; off++) {
      int ok = ((uintptr_t)(bytes + 1) + (uintptr_t)off) % t->align == 0;
      int status = nl_arrayView(v, b, off, dtype, 1, shape, strides, 0);
      NL_CHECK_MSG(status == (ok ? NL_OK : NL_EINVAL),
                   "%s at offset %d: status %d", t->name, (int)off, status);
      NL_CHECK(!nl_arrayReadOnly(v));
      nl_arrayRelease(v);
    }
  }
  NL_CHECK_I64(nl_bufferRefs(b), ==, 1);
  nl_bufferRelease(b);
}

/* nl_arrayFromForeign: arrays on foreign memory (capi-foreign, #267). The
   callback lies in the test program itself, which on Linux cannot be
   pinned and is never unloaded (#195): that is no error. */
typedef struct Released {
  int calls;
  void *data;
  int64_t *dims;                  /* spoiled by the callback, as if it
                                     freed them */
} Released;

static void onRelease(void *data, void *ctx) {
  Released *r = (Released *)ctx;
  int k;
  r->calls++;
  r->data = data;
  for (k = 0; k < 6; k++)
    r->dims[k] = -99;
}

static int64_t foreignBytes(void) {
  nl_ForeignStats f;
  nl_bufferForeignStats(&f);
  return f.liveBytes;
}

static void testFromForeign(void) {
  static const struct {
    int32_t ndim;
    int64_t shape[3], strides[3];
    int first;                    /* index of element 1 in block */
    uint32_t flags;
    int64_t before, span;         /* bytes, found by hand */
    const char *why;              /* NULL: accepted */
  } cases[] = {
    {2, {3, 4, 0}, {8, 24, 0}, 0, 0, 0, 96, NULL},
    {1, {12, 0, 0}, {-8, 0, 0}, 11, 0, 88, 96, NULL},
    {2, {3, 4, 0}, {8, -24, 0}, 9, 0, 72, 96, NULL},
    {2, {3, 4, 0}, {-32, 8, 0}, 8, 0, 64, 96, NULL},
    {3, {2, 3, 2}, {-16, 32, -8}, 5, 0, 24, 96, NULL},
    {1, {4, 0, 0}, {16, 0, 0}, 1, NL_ARRAY_READONLY, 0, 56, NULL},
    {1, {5, 0, 0}, {0, 0, 0}, 3, NL_ARRAY_READONLY, 0, 8, NULL},
    {2, {1, 3, 0}, {0, 8, 0}, 3, 0, 0, 24, NULL},
    {2, {0, 3, 0}, {8, 0, 0}, 3, 0, 0, 0, NULL},
    {1, {0, 0, 0}, {INT64_MIN, 0, 0}, 3, 0, 0, 0, NULL},
    {1, {5, 0, 0}, {0, 0, 0}, 3, 0, 0, 0,
     "stride 0 on an axis longer than 1 is allowed only for a read-only "
     "array"},
    {1, {5, 0, 0}, {12, 0, 0}, 3, 0, 0, 0,
     "a stride is not a multiple of the element size"},
    {1, {5, 0, 0}, {8, 0, 0}, 3, 2, 0, 0, "an unknown flag"},
    {0, {5, 0, 0}, {8, 0, 0}, 3, 0, 0, 0, "ndim must be 1 to 32"},
    {1, {-1, 0, 0}, {8, 0, 0}, 3, 0, 0, 0,
     "a negative length, or more bytes than int64 counts"},
    {1, {3, 0, 0}, {(int64_t)1 << 62, 0, 0}, 3, 0, 0, 0,
     "an element lies outside the address space"},
    {1, {2, 0, 0}, {INT64_MIN, 0, 0}, 3, 0, 0, 0,
     "an element lies outside the address space"},
    {2, {2, 2, 0}, {-((int64_t)1 << 62), (int64_t)1 << 62, 0}, 3, 0, 0, 0,
     "an element lies outside the address space"},
    /* fits in int64, not in the addresses */
    {1, {2, 0, 0}, {-((int64_t)1 << 62), 0, 0}, 3, 0, 0, 0,
     "an element lies outside the address space"}
  };
  static double block[12];
  nl_ArrayStore sa, sv;
  nl_Array *a = &sa.a, *v = &sv.a;
  nl_Foreign f;
  Released r;
  int64_t dims[6], bytes0 = foreignBytes();
  const char *why;
  Counts before = counts(), now;
  size_t c;
  int k;
  for (k = 0; k < 12; k++)
    block[k] = k + 1;
  f.dtype = NL_FLOAT64;
  f.release = onRelease;
  f.ctx = &r;
  r.dims = dims;
  for (c = 0; c < sizeof cases / sizeof cases[0]; c++) {
    int status;
    memcpy(dims, cases[c].shape, sizeof cases[c].shape);
    memcpy(dims + 3, cases[c].strides, sizeof cases[c].strides);
    f.data = block + cases[c].first;
    f.ndim = cases[c].ndim;
    f.shape = dims;
    f.strides = dims + 3;
    f.flags = cases[c].flags;
    r.calls = 0;
    why = "unset";
    status = nl_arrayFromForeign(a, &f, NULL, &why);
    if (cases[c].why != NULL) {
      NL_CHECK_MSG(status != NL_OK, "case %d", (int)c);
      NL_CHECK_STR(why, cases[c].why);
      NL_CHECK(noBuffer(a));
    }
    else {
      NL_CHECK_MSG(status == NL_OK, "case %d: %s", (int)c,
                   why != NULL ? why : "?");
      NL_CHECK(why == NULL);
      if (status != NL_OK)
        continue;
      NL_CHECK_I64(r.calls, ==, 0);
      NL_CHECK(nl_arrayData(a) == (char *)f.data);
      NL_CHECK_I64(a->offset, ==, cases[c].before);
      NL_CHECK_U64(a->buffer->size, ==, cases[c].span);
      NL_CHECK_I64(nl_bufferRefs(a->buffer), ==, 1);
      NL_CHECK_I64(foreignBytes() - bytes0, ==, cases[c].span);
      NL_CHECK(!nl_bufferReadOnly(a->buffer) == !f.flags);
      NL_CHECK(!f.flags || nl_arrayReadOnly(a));
      /* a view passes nl_arrayCheck, and it keeps the memory */
      NL_CHECK_I64(nl_arrayView(v, a->buffer, a->offset, a->dtype, a->ndim,
                                nl_arrayShape(a), nl_arrayStrides(a), 0),
                   ==, NL_OK);
      NL_CHECK_I64(nl_arrayRelease(a), ==, 0);
      NL_CHECK_I64(r.calls, ==, 0);
      if (nl_arrayCount(v) > 0) {
        NL_CHECK(*(double *)(void *)nl_arrayData(v)
                 == cases[c].first + 1);
      }
      NL_CHECK_I64(nl_arrayRelease(v), ==, 1);
    }
    NL_CHECK_MSG(r.calls == 1, "case %d: %d calls", (int)c, r.calls);
    NL_CHECK(r.data == f.data);
  }

  /* no strides, no callback, static data */
  dims[0] = 3;
  dims[1] = 4;
  f.data = block;
  f.ndim = 2;
  f.shape = dims;
  f.strides = NULL;
  f.flags = 0;
  f.release = NULL;
  f.ctx = NULL;
  NL_CHECK_I64(nl_arrayFromForeign(a, &f, NULL, NULL), ==, NL_OK);
  NL_CHECK(nl_arrayIsFortran(a));
  NL_CHECK(at2(a, 2, 3) == 12.0);
  NL_CHECK_I64(nl_arrayRelease(a), ==, 1);
  /* refused without a callback and without a place for the reason */
  f.dtype = NL_NDTYPES;
  NL_CHECK_I64(nl_arrayFromForeign(a, &f, NULL, NULL), ==, NL_EINVAL);
  f.dtype = NL_INT32;
  f.data = (char *)block + 2;
  NL_CHECK_I64(nl_arrayFromForeign(a, &f, NULL, &why), ==, NL_EINVAL);
  NL_CHECK_STR(why, "the first element is not aligned for its dtype");

  /* data NULL and no memory for the record: release once */
  f.release = onRelease;
  f.ctx = &r;
  f.data = NULL;
  r.calls = 0;
  NL_CHECK_I64(nl_arrayFromForeign(a, &f, NULL, &why), ==, NL_EINVAL);
  NL_CHECK_STR(why, "data is NULL");
  NL_CHECK_I64(r.calls, ==, 1);
  dims[0] = 3;
  dims[1] = 4;
  f.data = block;
  r.calls = 0;
  nl_testFailAlloc(1);
  NL_CHECK_I64(nl_arrayFromForeign(a, &f, NULL, &why), ==, NL_ENOMEM);
  nl_testFailAlloc(0);
  NL_CHECK_STR(why, "not enough memory");
  NL_CHECK_I64(r.calls, ==, 1);
  NL_CHECK(noBuffer(a));
  NL_CHECK_I64(foreignBytes(), ==, bytes0);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

/* ---- The bounds check against an enumeration ---------------------------- */

/* What nl_arrayCheck must answer, found by enumerating the bytes of
   every element (shape and strides of ndim <= 3 axes) */
static int expected(const nl_Buffer *b, int64_t offset, const nl_DType *t,
                    int32_t ndim, const int64_t *shape,
                    const int64_t *strides) {
  int64_t e = (int64_t)t->size, size = (int64_t)b->size, count = 1;
  int64_t i0, i1, i2, n[3] = {1, 1, 1}, s[3] = {0, 0, 0};
  int32_t k;
  for (k = 0; k < ndim; k++) {
    n[k] = shape[k];
    s[k] = strides[k];
    count *= shape[k];
    if (strides[k] % e != 0)
      return NL_EINVAL;
  }
  if (((uintptr_t)b->data + (uintptr_t)offset) % t->align != 0)
    return NL_EINVAL;
  if (count == 0)
    return offset >= 0 && offset <= size ? NL_OK : NL_EINVAL;
  for (i0 = 0; i0 < n[0]; i0++)
    for (i1 = 0; i1 < n[1]; i1++)
      for (i2 = 0; i2 < n[2]; i2++) {
        int64_t first = offset + i0 * s[0] + i1 * s[1] + i2 * s[2];
        if (first < 0 || first + e > size)
          return NL_EINVAL;
      }
  return NL_OK;
}

/* The read-only rule: an axis longer than 1 with stride 0 */
static int expectReadOnly(int32_t ndim, const int64_t *shape,
                          const int64_t *strides) {
  int32_t k;
  for (k = 0; k < ndim; k++)
    if (shape[k] > 1 && strides[k] == 0)
      return 1;
  return 0;
}

typedef struct Tally {
  int64_t cases, accepted, wrong, wrongFlags;
} Tally;

static void compare(Tally *y, nl_Buffer *b, int64_t offset, int dtype,
                    int32_t ndim, const int64_t *shape,
                    const int64_t *strides) {
  nl_ArrayStore sv;
  const nl_DType *t = nl_dtype(dtype);
  int want = expected(b, offset, t, ndim, shape, strides);
  int got = nl_arrayView(&sv.a, b, offset, dtype, ndim, shape, strides, 0);
  y->cases++;
  if (got != want) {
    if (y->wrong < 5)
      fprintf(stderr, "  %s ndim %d offset %d: got %d, want %d\n", t->name,
              (int)ndim, (int)offset, got, want);
    y->wrong++;
  }
  if (got == NL_OK) {
    y->accepted++;
    if (nl_arrayReadOnly(&sv.a) != expectReadOnly(ndim, shape, strides))
      y->wrongFlags++;
    nl_arrayRelease(&sv.a);
  }
}

static void testBounds(void) {
  static const int dtypes[] = {NL_INT8, NL_INT16, NL_FLOAT32, NL_FLOAT64,
                               NL_COMPLEX64, NL_COMPLEX128};
  Counts before = counts(), now;
  nl_Buffer *b;
  size_t d;
  /* 48 bytes, so views run over both ends of the buffer */
  if (nl_bufferNew(48, 0, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  for (d = 0; d < sizeof dtypes / sizeof dtypes[0]; d++) {
    const nl_DType *t = nl_dtype(dtypes[d]);
    int64_t e = (int64_t)t->size, a = (int64_t)t->align;
    int64_t shape[3], strides[3], off;
    Tally y = {0, 0, 0, 0};
    int r;
    /* 1-D and 2-D: lengths 0 to 3, strides -3e ... 3e in steps of the
       alignment (so some are no multiple of the size), every byte offset
       from -2e to size + e */
    for (shape[0] = 0; shape[0] <= 3; shape[0]++)
      for (strides[0] = -3 * e; strides[0] <= 3 * e; strides[0] += a)
        for (off = -2 * e; off <= 48 + e; off++) {
          compare(&y, b, off, dtypes[d], 1, shape, strides);
          for (shape[1] = 0; shape[1] <= 3; shape[1]++)
            for (strides[1] = -3 * e; strides[1] <= 3 * e;
                 strides[1] += a)
              compare(&y, b, off, dtypes[d], 2, shape, strides);
        }
    /* 3-D at random */
    for (r = 0; r < 20000; r++) {
      int32_t k;
      for (k = 0; k < 3; k++) {
        shape[k] = rnd(0, 3);
        strides[k] = rnd(-4, 4) * (rnd(0, 7) == 0 ? a : e);
      }
      off = rnd(-2 * e, 48 + e);
      compare(&y, b, off, dtypes[d], 3, shape, strides);
    }
    NL_CHECK_MSG(y.wrong == 0, "%s: %d of %d views judged wrongly", t->name,
                 (int)y.wrong, (int)y.cases);
    NL_CHECK_MSG(y.wrongFlags == 0, "%s: %d views with a wrong read-only "
                 "flag", t->name, (int)y.wrongFlags);
    /* both answers occur, each in at least 1 % of the cases */
    NL_CHECK_MSG(y.accepted >= y.cases / 100
                 && y.cases - y.accepted >= y.cases / 100,
                 "%s: %d of %d accepted", t->name, (int)y.accepted,
                 (int)y.cases);
  }
  NL_CHECK_I64(nl_bufferRefs(b), ==, 1);
  nl_bufferRelease(b);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

/* ---- Contiguity ---------------------------------------------------------- */

static void testContiguity(void) {
  static const struct {
    int32_t ndim;
    int64_t shape[3], strides[3];
    int fortran, contiguous;
  } cases[] = {
    {1, {5, 0, 0}, {8, 0, 0}, 1, 1},
    {1, {5, 0, 0}, {16, 0, 0}, 0, 0},
    {1, {5, 0, 0}, {-8, 0, 0}, 0, 0},
    {1, {1, 0, 0}, {-8, 0, 0}, 1, 1},          /* length 1: any stride */
    {2, {3, 4, 0}, {8, 24, 0}, 1, 1},
    {2, {3, 4, 0}, {32, 8, 0}, 0, 1},          /* row order */
    {2, {3, 4, 0}, {8, 32, 0}, 0, 0},          /* a block */
    {2, {1, 5, 0}, {800, 8, 0}, 1, 1},
    {2, {5, 1, 0}, {8, -16, 0}, 1, 1},
    {3, {2, 1, 3}, {8, 0, 16}, 1, 1},
    {3, {2, 1, 3}, {24, 0, 8}, 0, 1},
    {3, {2, 3, 4}, {8, 16, 48}, 1, 1},
    {3, {2, 3, 4}, {96, 32, 8}, 0, 1},
    {3, {2, 3, 4}, {8, 48, 16}, 0, 0},         /* permuted */
    {2, {0, 3, 0}, {8, 8, 0}, 1, 1},           /* no elements */
    {2, {3, 0, 0}, {16, -8, 0}, 1, 1},
    {2, {3, 3, 0}, {8, 0, 0}, 0, 0}            /* broadcast */
  };
  nl_Buffer *b;
  size_t c;
  if (nl_bufferNew(512, 0, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  for (c = 0; c < sizeof cases / sizeof cases[0]; c++) {
    nl_ArrayStore sv;
    /* the offset of the first element: past every negative extent */
    int status = nl_arrayView(&sv.a, b, 64, NL_FLOAT64, cases[c].ndim,
                              cases[c].shape, cases[c].strides, 0);
    NL_CHECK_MSG(status == NL_OK, "case %d: status %d", (int)c, status);
    if (status != NL_OK)
      continue;
    NL_CHECK_MSG(nl_arrayIsFortran(&sv.a) == cases[c].fortran,
                 "case %d: isfortran", (int)c);
    NL_CHECK_MSG(nl_arrayIsContiguous(&sv.a) == cases[c].contiguous,
                 "case %d: iscontiguous", (int)c);
    nl_arrayRelease(&sv.a);
  }
  nl_bufferRelease(b);
}

/* ---- Clones and release -------------------------------------------------- */

static void testClone(void) {
  int64_t shape[NL_MAXDIM];
  nl_ArrayStore sa, sc, sd;
  nl_Array *A = &sa.a, *C = &sc.a, *D = &sd.a;
  Counts before = counts(), now;
  int32_t k;
  /* at the limit: 32 axes of lengths 1 and 2 */
  for (k = 0; k < NL_MAXDIM; k++)
    shape[k] = k % 4 == 0 ? 2 : 1;
  if (nl_arrayNew(A, NL_INT16, NL_MAXDIM, shape, 1, NULL) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  NL_CHECK_I64(nl_arrayCount(A), ==, 256);
  NL_CHECK_I64(nl_arrayStrides(A)[NL_MAXDIM - 1], ==, 2 * 256);
  nl_arrayClone(C, A);
  NL_CHECK(C->buffer == A->buffer);
  NL_CHECK_I64(nl_bufferRefs(A->buffer), ==, 2);
  NL_CHECK_I64(C->offset, ==, A->offset);
  NL_CHECK_I64(C->dtype, ==, A->dtype);
  NL_CHECK_I64(C->ndim, ==, A->ndim);
  NL_CHECK_U64(C->flags, ==, A->flags);
  NL_CHECK(memcmp(C->dims, A->dims, 2 * NL_MAXDIM * sizeof(int64_t)) == 0);
  /* the clone outlives the original */
  NL_CHECK_I64(nl_arrayRelease(A), ==, 0);
  nl_arrayData(C)[511] = 7;
  NL_CHECK_I64(nl_arrayRelease(C), ==, 1);

  /* a header without a buffer clones to one without a buffer */
  nl_arrayClone(D, A);
  NL_CHECK(D->buffer == NULL);
  NL_CHECK_I64(D->ndim, ==, NL_MAXDIM);
  NL_CHECK_I64(nl_arrayRelease(D), ==, 0);
  /* also after a failed nl_arrayNew */
  NL_CHECK_I64(nl_arrayNew(A, NL_FLOAT64, 0, shape, 0, NULL), ==,
               NL_ESHAPE);
  nl_arrayClone(D, A);
  NL_CHECK(noBuffer(D));
  NL_CHECK_I64(nl_arrayRelease(D), ==, 0);

  /* a read-only view keeps its flag in the clone */
  shape[0] = 4;
  if (nl_arrayNew(A, NL_FLOAT64, 1, shape, 1, NULL) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  NL_CHECK_I64(nl_arrayView(D, A->buffer, 8, NL_FLOAT64, 1, shape + 1, NULL,
                            NL_ARRAY_READONLY), ==, NL_OK);
  nl_arrayClone(C, D);
  NL_CHECK(nl_arrayReadOnly(C));
  NL_CHECK_I64(C->offset, ==, 8);
  NL_CHECK_I64(nl_bufferRefs(A->buffer), ==, 3);
  NL_CHECK_I64(nl_arrayRelease(D), ==, 0);
  NL_CHECK_I64(nl_arrayRelease(A), ==, 0);
  NL_CHECK_I64(nl_arrayRelease(C), ==, 1);

  /* the flag "received" of the binding (#254): the clone keeps it,
     nl_arrayRelease clears it, nl_arrayCheck refuses it */
  if (nl_arrayNew(A, NL_FLOAT64, 1, shape, 1, NULL) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  A->flags |= NL_ARRAY_RECEIVED;
  nl_arrayClone(C, A);
  NL_CHECK_U64(C->flags, ==, NL_ARRAY_RECEIVED);
  NL_CHECK_I64(nl_arrayRelease(A), ==, 0);
  NL_CHECK_U64(A->flags, ==, 0);
  NL_CHECK_I64(nl_arrayCheck(C->buffer, 0, NL_FLOAT64, 1, shape, NULL,
                             NL_ARRAY_RECEIVED, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_arrayView(D, C->buffer, 0, NL_FLOAT64, 1, shape, NULL,
                            NL_ARRAY_RECEIVED | NL_ARRAY_READONLY), ==,
               NL_EINVAL);
  NL_CHECK(noBuffer(D));
  C->flags |= NL_ARRAY_READONLY;
  NL_CHECK_I64(nl_arrayRelease(C), ==, 1);
  NL_CHECK_U64(C->flags, ==, NL_ARRAY_READONLY);  /* only that flag */
  NL_CHECK_I64(nl_arrayRelease(C), ==, 0);
  NL_CHECK_U64(C->flags, ==, NL_ARRAY_READONLY);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

/* ---- Threads: clones and views of one array at the same time ------------ */

#define NTHREADS 8
#define NROUNDS 2000

typedef struct Shared {
  const nl_Array *a;
  nl_AtomicI64 go, wrong;
} Shared;

static void worker(void *arg) {
  Shared *sh = (Shared *)arg;
  int i;
  while (nl_atomicLoad(&sh->go) == 0)
    nlt_sleepMs(0);
  for (i = 0; i < NROUNDS; i++) {
    nl_ArrayStore sc, sv;
    int64_t n = 2;
    nl_arrayClone(&sc.a, sh->a);
    if (nl_arrayView(&sv.a, sc.a.buffer, 8, NL_FLOAT64, 1, &n, NULL, 0)
        != NL_OK || at1(&sv.a, 1) != 3.0)
      nl_atomicFetchAdd(&sh->wrong, 1);
    nl_arrayRelease(&sv.a);
    if (nl_arrayRelease(&sc.a))
      nl_atomicFetchAdd(&sh->wrong, 1000);
  }
}

static void testThreads(void) {
  nl_ArrayStore sa;
  nlt_Thread threads[NTHREADS];
  Shared sh;
  Counts before = counts(), now;
  int t, started = 0;
  if (!matrix(&sa.a)) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  sh.a = &sa.a;
  nl_atomicInit(&sh.go, 0);
  nl_atomicInit(&sh.wrong, 0);
  for (t = 0; t < NTHREADS; t++)
    if (nlt_threadStart(&threads[t], worker, &sh))
      started++;
    else
      break;
  NL_CHECK_I64(started, ==, NTHREADS);
  nl_atomicStore(&sh.go, 1);
  for (t = 0; t < started; t++)
    nlt_threadJoin(threads[t]);
  NL_CHECK_I64(nl_atomicLoad(&sh.wrong), ==, 0);
  NL_CHECK_I64(nl_bufferRefs(sa.a.buffer), ==, 1);
  NL_CHECK_I64(nl_arrayRelease(&sa.a), ==, 1);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

int main(void) {
  Counts start = counts(), end;
  NL_RUN(testSizes);
  NL_RUN(testNew);
  NL_RUN(testRowOrder);
  NL_RUN(testNewErrors);
  NL_RUN(testViews);
  NL_RUN(testComplexParts);
  NL_RUN(testForeign);
  NL_RUN(testFromForeign);
  NL_RUN(testBounds);
  NL_RUN(testContiguity);
  NL_RUN(testClone);
  NL_RUN(testThreads);
  end = counts();
  CHECK_SAME_COUNTS(end, start);
  return nlt_finish();
}
