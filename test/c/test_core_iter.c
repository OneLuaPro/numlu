/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_core_iter.c - the strided iterator: broadcasting, the overlap test
** of two views, temporary copies, the plan and both walks (core-iter;
** design sections 5 and 9, #57, #72, #167, #172, #197, #228, #241)
**
** The overlap test is compared with an enumeration of the bytes of both
** views: all blocks, rows and columns of a 5 x 6 matrix in every pair,
** blocks of a complex 4 x 5 matrix and their real and imaginary parts,
** and random views of every element size with any strides. The walks
** are compared with an enumeration of every element: random views with
** gaps, negative and permuted strides, stretched inputs, in place and
** overlapping inputs, every element size, in both walks; a call must
** write exactly the elements of its output (every byte of the region is
** compared). The kernel mixes the bytes of its inputs as integers, so
** any byte pattern is a valid element.
*/

#include "nlport.h"

#include "nliter.h"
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

/* A random generator per caller (splitmix64), so threads have their own */
typedef struct Rng {
  uint64_t s;
} Rng;

static uint64_t rngNext(Rng *r) {
  uint64_t z = (r->s += 0x9e3779b97f4a7c15u);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
  return z ^ (z >> 31);
}

/* An integer in lo ... hi */
static int64_t rnd(Rng *r, int64_t lo, int64_t hi) {
  return lo + (int64_t)(rngNext(r) % (uint64_t)(hi - lo + 1));
}

static int64_t esOf(int dtype) {
  return (int64_t)nl_dtype(dtype)->size;
}

/* A view on b, which must be valid */
static int view(nl_Array *a, nl_Buffer *b, int64_t offset, int dtype,
                int32_t ndim, const int64_t *shape, const int64_t *strides) {
  return nl_arrayView(a, b, offset, dtype, ndim, shape, strides, 0)
         == NL_OK;
}

/* The bytes of view a, as a mask over [base, base + size): 1 where an
   element of a lies */
static void mark(const nl_Array *a, const char *base, unsigned char *mask,
                 int64_t size) {
  const int64_t *n = nl_arrayShape(a), *s = nl_arrayStrides(a);
  int64_t idx[NL_MAXDIM] = {0}, es = esOf(a->dtype), j;
  int32_t k;
  memset(mask, 0, (size_t)size);
  if (nl_arrayCount(a) == 0)
    return;
  for (;;) {
    const char *p = nl_arrayData(a);
    for (k = 0; k < a->ndim; k++)
      p += idx[k] * s[k];
    for (j = 0; j < es; j++)
      mask[(p - base) + j] = 1;
    for (k = 0; k < a->ndim; k++) {
      if (++idx[k] < n[k])
        break;
      idx[k] = 0;
    }
    if (k == a->ndim)
      return;
  }
}

/* 1 if the views a and b share a byte, by enumeration */
static int enumOverlap(const nl_Array *a, const nl_Array *b,
                       const char *base, int64_t size, unsigned char *ma,
                       unsigned char *mb) {
  int64_t j;
  mark(a, base, ma, size);
  mark(b, base, mb, size);
  for (j = 0; j < size; j++)
    if (ma[j] && mb[j])
      return 1;
  return 0;
}

/* 1 if two axes longer than 1 of a have strides of the same size (not
   0), which only foreign strides can give */
static int twoEqualStrides(const nl_Array *a) {
  const int64_t *n = nl_arrayShape(a), *s = nl_arrayStrides(a);
  int32_t i, j;
  for (i = 0; i < a->ndim; i++)
    for (j = i + 1; j < a->ndim; j++)
      if (n[i] > 1 && n[j] > 1 && s[i] != 0
          && (s[i] == s[j] || s[i] == -s[j]))
        return 1;
  return 0;
}

/* 1 if the address ranges of a and b intersect */
static int rangesMeet(const nl_Array *a, const nl_Array *b) {
  const nl_Array *v[2];
  uintptr_t lo[2], hi[2];
  int t;
  v[0] = a;
  v[1] = b;
  for (t = 0; t < 2; t++) {
    const int64_t *n = nl_arrayShape(v[t]), *s = nl_arrayStrides(v[t]);
    int32_t k;
    lo[t] = hi[t] = (uintptr_t)nl_arrayData(v[t]);
    for (k = 0; k < v[t]->ndim; k++) {
      int64_t e = (n[k] - 1) * s[k];
      if (e < 0)
        lo[t] -= (uintptr_t)-e;
      else
        hi[t] += (uintptr_t)e;
    }
    hi[t] += (uintptr_t)esOf(v[t]->dtype);
  }
  return lo[0] < hi[1] && lo[1] < hi[0];
}

/* ---- Constants ---------------------------------------------------------- */

static void testConstants(void) {
  NL_CHECK_I64(NL_EBROADCAST, ==, 4);
  NL_CHECK_I64(NL_ITER_MAXIN, ==, 3);
  NL_CHECK_I64(NL_ITER_MAXOP, ==, 4);
  NL_CHECK_I64(NL_ITER_MAXAX, ==, NL_MAXDIM + 2);
  NL_CHECK_I64(NL_ITER_RUN, ==, 64);
  NL_CHECK_I64(NL_ITER_BUFFER, ==, 1024);
  NL_CHECK_I64(NL_ITER_TILE, ==, 32);
}

/* ---- Broadcasting ------------------------------------------------------- */

static void testBroadcastShape(void) {
  static const struct {
    int32_t nd;
    int64_t a[3], b[3], c[3];
    int nin, status;
    int64_t r[3];
  } cases[] = {
    {2, {3, 4}, {3, 4}, {0}, 2, NL_OK, {3, 4}},
    {2, {3, 1}, {1, 4}, {0}, 2, NL_OK, {3, 4}},
    {2, {1, 1}, {1, 1}, {0}, 2, NL_OK, {1, 1}},
    {2, {3, 4}, {1, 4}, {3, 1}, 3, NL_OK, {3, 4}},
    {2, {0, 4}, {1, 4}, {0}, 2, NL_OK, {0, 4}},
    {2, {0, 4}, {0, 1}, {0}, 2, NL_OK, {0, 4}},
    {1, {5}, {0}, {0}, 1, NL_OK, {5}},
    {3, {2, 1, 3}, {1, 4, 3}, {2, 4, 1}, 3, NL_OK, {2, 4, 3}},
    {2, {3, 4}, {5, 4}, {0}, 2, NL_EBROADCAST, {0}},
    {2, {0, 4}, {2, 4}, {0}, 2, NL_EBROADCAST, {0}},
    {2, {3, 4}, {3, 1}, {2, 4}, 3, NL_EBROADCAST, {0}},
  };
  nl_Buffer *b;
  int c;
  if (nl_bufferNew(4096, 1, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  for (c = 0; c < (int)(sizeof cases / sizeof cases[0]); c++) {
    nl_ArrayStore sa, sb, sc;
    const nl_Array *in[3];
    int64_t shape[NL_MAXDIM] = {0};
    int32_t nd = -1, k;
    int status;
    NL_CHECK(view(&sa.a, b, 0, NL_FLOAT64, cases[c].nd, cases[c].a, NULL));
    NL_CHECK(view(&sb.a, b, 0, NL_INT8, cases[c].nd, cases[c].b, NULL));
    NL_CHECK(view(&sc.a, b, 0, NL_COMPLEX128, cases[c].nd, cases[c].c,
                  NULL));
    in[0] = &sa.a;
    in[1] = &sb.a;
    in[2] = &sc.a;
    status = nl_iterBroadcastShape(cases[c].nin, in, &nd, shape);
    NL_CHECK_MSG(status == cases[c].status, "case %d: status %d", c,
                 status);
    if (status == NL_OK) {
      NL_CHECK_I64(nd, ==, cases[c].nd);
      for (k = 0; k < nd; k++)
        NL_CHECK_MSG(shape[k] == cases[c].r[k], "case %d axis %d", c,
                     (int)k);
    }
    nl_arrayRelease(&sa.a);
    nl_arrayRelease(&sb.a);
    nl_arrayRelease(&sc.a);
  }
  /* ndim differ; nin outside 1 ... 3; an input without a buffer */
  {
    nl_ArrayStore s1, s2;
    const nl_Array *in[4];
    int64_t n2[2] = {3, 4}, n1 = 4, shape[NL_MAXDIM];
    int32_t nd;
    NL_CHECK(view(&s1.a, b, 0, NL_FLOAT64, 2, n2, NULL));
    NL_CHECK(view(&s2.a, b, 0, NL_FLOAT64, 1, &n1, NULL));
    in[0] = &s1.a;
    in[1] = &s2.a;
    in[2] = &s1.a;
    in[3] = &s1.a;
    NL_CHECK_I64(nl_iterBroadcastShape(2, in, &nd, shape), ==,
                 NL_EBROADCAST);
    NL_CHECK_I64(nl_iterBroadcastShape(0, in, &nd, shape), ==, NL_EINVAL);
    in[1] = &s1.a;
    NL_CHECK_I64(nl_iterBroadcastShape(4, in, &nd, shape), ==, NL_EINVAL);
    nl_arrayRelease(&s2.a);
    in[1] = &s2.a;
    NL_CHECK_I64(nl_iterBroadcastShape(2, in, &nd, shape), ==, NL_EINVAL);
    nl_arrayRelease(&s1.a);
  }
  nl_bufferRelease(b);
}

/* ---- The test kernel ----------------------------------------------------
** Reads every input element as an unsigned integer of its size (up to two
** 64-bit halves), mixes them and writes the low bytes of the result into
** the output element. Exact for any bytes, on every compiler.
*/

typedef struct Kern {
  int nop;
  int64_t es[NL_ITER_MAXOP];
  /* the block walk: the iterator, the calls and their kinds */
  const nl_Iter *it;
  int64_t calls, elements, direct, buffered, wrong;
} Kern;

static void loadEl(const char *p, int64_t es, uint64_t *lo, uint64_t *hi) {
  unsigned char b[16] = {0};
  memcpy(b, p, (size_t)es);
  memcpy(lo, b, 8);
  memcpy(hi, b + 8, 8);
}

static void storeEl(char *p, int64_t es, uint64_t lo, uint64_t hi) {
  unsigned char b[16];
  memcpy(b, &lo, 8);
  memcpy(b + 8, &hi, 8);
  memcpy(p, b, (size_t)es);
}

/* r := f(inputs); every input is read before r is written */
static void compute(const Kern *k, const char *const q[], char *r) {
  uint64_t lo = 1, hi = 2, a, b;
  int op;
  for (op = 1; op < k->nop; op++) {
    loadEl(q[op], k->es[op], &a, &b);
    lo += (uint64_t)(2 * op + 1) * a + 7u * b + (lo << 3);
    hi += (uint64_t)(3 * op + 5) * b + a + (hi >> 5);
  }
  storeEl(r, k->es[0], lo, hi);
}

static void runKernel(void *ctx, int64_t n, char *const p[],
                      const int64_t s[]) {
  const Kern *k = (const Kern *)ctx;
  int64_t i;
  int op;
  for (i = 0; i < n; i++) {
    const char *q[NL_ITER_MAXOP];
    for (op = 0; op < k->nop; op++)
      q[op] = p[op] + i * s[op];
    compute(k, q, p[0] + i * s[0]);
  }
}

static void blockKernel(void *ctx, int64_t n, char *const p[]) {
  Kern *k = (Kern *)ctx;
  int64_t i;
  int op, inBuffer = 0;
  k->calls++;
  k->elements += n;
  for (op = 0; op < k->nop; op++)
    if (k->it->buf[op] != NULL && p[op] == k->it->buf[op])
      inBuffer++;
  if (inBuffer == k->nop) {
    k->buffered++;
    if (n < 1 || n > k->it->bufferLen)
      k->wrong++;
  } else if (inBuffer == 0) {
    k->direct++;
    if (n < NL_ITER_RUN)
      k->wrong++;
  } else
    k->wrong++;
  for (i = 0; i < n; i++) {
    const char *q[NL_ITER_MAXOP];
    for (op = 0; op < k->nop; op++)
      q[op] = p[op] + i * k->es[op];
    compute(k, q, p[0] + i * k->es[0]);
  }
}

/* The expected region: pre (the bytes before the call) with every output
   element computed from the inputs' elements in pre */
static void reference(const Kern *k, const nl_Array *out, int nin,
                      const nl_Array *const in[], const char *base,
                      const unsigned char *pre, unsigned char *exp,
                      int64_t size) {
  const int64_t *n = nl_arrayShape(out);
  int64_t idx[NL_MAXDIM] = {0};
  int32_t d;
  int i;
  memcpy(exp, pre, (size_t)size);
  if (nl_arrayCount(out) == 0)
    return;
  for (;;) {
    const char *q[NL_ITER_MAXOP];
    const char *po = nl_arrayData(out);
    for (d = 0; d < out->ndim; d++)
      po += idx[d] * nl_arrayStrides(out)[d];
    for (i = 0; i < nin; i++) {
      const char *pi = nl_arrayData(in[i]);
      for (d = 0; d < out->ndim; d++)
        if (nl_arrayShape(in[i])[d] != 1)
          pi += idx[d] * nl_arrayStrides(in[i])[d];
      q[i + 1] = (const char *)pre + (pi - base);
    }
    q[0] = NULL;
    compute(k, q, (char *)exp + (po - base));
    for (d = 0; d < out->ndim; d++) {
      if (++idx[d] < n[d])
        break;
      idx[d] = 0;
    }
    if (d == out->ndim)
      return;
  }
}

/* Runs one call: init, a walk, free; compares every byte of the region
   [base, base + size) with the reference. mode 0: runs, 1: blocks.
   Returns 1 if right; *k keeps the counters of the block walk, *it the
   plan (freed). */
static int walk(Kern *k, nl_Iter *it, const nl_Array *out, int nin,
                const nl_Array *const in[], char *base, int64_t size,
                unsigned char *pre, unsigned char *exp, int mode) {
  int i, status;
  memcpy(pre, base, (size_t)size);
  k->nop = nin + 1;
  k->es[0] = esOf(out->dtype);
  for (i = 0; i < nin; i++)
    k->es[i + 1] = esOf(in[i]->dtype);
  k->it = it;
  k->calls = k->elements = k->direct = k->buffered = k->wrong = 0;
  reference(k, out, nin, in, base, pre, exp, size);
  status = nl_iterInit(it, out, nin, in, mode ? NL_ITER_BLOCKS : 0, NULL);
  if (status != NL_OK)
    return 0;
  if (mode)
    status = nl_iterBlocks(it, blockKernel, k);
  else
    nl_iterRuns(it, runKernel, k);
  nl_iterFree(it);
  if (status != NL_OK || it->nparts != 0 || it->buffer != NULL)
    return 0;
  return memcmp(base, exp, (size_t)size) == 0;
}

/* ---- Errors of nl_iterInit ---------------------------------------------- */

static void testInitErrors(void) {
  nl_Buffer *b, *rb;
  nl_ArrayStore so, si, s1, sz, sr;
  const nl_Array *in[4];
  nl_Iter it;
  int64_t n34[2] = {3, 4}, n31[2] = {3, 1}, n54[2] = {5, 4}, n3 = 3;
  int64_t z[2] = {0, 8}, n14[2] = {1, 4}, n4 = 4;
  Counts before = counts(), now;
  if (nl_bufferNew(1024, 1, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  NL_CHECK(view(&so.a, b, 0, NL_FLOAT64, 2, n34, NULL));
  NL_CHECK(view(&si.a, b, 512, NL_FLOAT64, 2, n31, NULL));
  NL_CHECK(view(&s1.a, b, 512, NL_FLOAT64, 1, &n3, NULL));
  in[0] = &si.a;
  in[1] = &si.a;
  in[2] = &si.a;
  in[3] = &si.a;
  /* the good case, then each fault */
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 3, in, 0, NULL), ==, NL_OK);
  NL_CHECK_I64(it.copied, ==, 0);
  nl_iterFree(&it);
  nl_iterFree(&it);
  NL_CHECK_I64(nl_iterInit(&it, NULL, 1, in, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_iterInit(&it, &so.a, -1, in, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 4, in, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 4, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in,
                           NL_ITER_BLOCKS | NL_ITER_NOWRITE, NULL), ==,
               NL_EINVAL);
  in[1] = NULL;
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 2, in, 0, NULL), ==, NL_EINVAL);
  in[1] = &s1.a;                          /* ndim 1 against 2 */
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 2, in, 0, NULL), ==, NL_EBROADCAST);
  NL_CHECK(view(&sz.a, b, 0, NL_FLOAT64, 2, n54, NULL));
  in[1] = &sz.a;                          /* 5 x 4 into 3 x 4 */
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 2, in, 0, NULL), ==, NL_EBROADCAST);
  /* the output is never stretched: 3 x 4 into 3 x 1 */
  in[0] = &so.a;
  NL_CHECK_I64(nl_iterInit(&it, &si.a, 1, in, 0, NULL), ==, NL_EBROADCAST);
  /* lengths 0 and 1 into 0; a length 0 never into 1 */
  nl_arrayRelease(&sz.a);
  NL_CHECK(view(&sz.a, b, 0, NL_FLOAT64, 2, z, NULL));
  NL_CHECK(view(&sr.a, b, 0, NL_FLOAT64, 2, n14, NULL));
  in[0] = &sr.a;                          /* 1 x 4 into 0 x 8 */
  NL_CHECK_I64(nl_iterInit(&it, &sz.a, 1, in, 0, NULL), ==, NL_EBROADCAST);
  nl_arrayRelease(&sr.a);
  {
    int64_t n18[2] = {1, 8}, n08[2] = {0, 1};
    in[0] = &sz.a;                        /* 0 x 8 into 1 x 8 */
    NL_CHECK(view(&sr.a, b, 0, NL_FLOAT64, 2, n18, NULL));
    NL_CHECK_I64(nl_iterInit(&it, &sr.a, 1, in, 0, NULL), ==,
                 NL_EBROADCAST);
    nl_arrayRelease(&sr.a);
    NL_CHECK(view(&sr.a, b, 0, NL_FLOAT64, 2, n18, NULL));
    in[0] = &sr.a;
    NL_CHECK_I64(nl_iterInit(&it, &sz.a, 1, in, NL_ITER_BLOCKS, NULL), ==,
                 NL_OK);
    NL_CHECK_I64(it.nparts, ==, 0);
    NL_CHECK(it.buffer == NULL);
    NL_CHECK_I64(nl_iterBlocks(&it, blockKernel, NULL), ==, NL_OK);
    nl_iterFree(&it);
    nl_arrayRelease(&sr.a);
    NL_CHECK(view(&sr.a, b, 0, NL_FLOAT64, 2, n08, NULL));
    in[0] = &sr.a;
    NL_CHECK_I64(nl_iterInit(&it, &sz.a, 1, in, 0, NULL), ==, NL_OK);
    nl_iterFree(&it);
    nl_arrayRelease(&sr.a);
  }
  /* a read-only output: stride 0, asked for, a read-only buffer */
  {
    int64_t s0[2] = {8, 0};
    NL_CHECK(nl_arrayView(&sr.a, b, 0, NL_FLOAT64, 2, n34, s0, 0) == NL_OK);
    NL_CHECK(nl_arrayReadOnly(&sr.a));
    in[0] = &s1.a;
    NL_CHECK_I64(nl_iterInit(&it, &sr.a, 0, in, 0, NULL), ==, NL_EINVAL);
    nl_arrayRelease(&sr.a);
    NL_CHECK(nl_arrayView(&sr.a, b, 0, NL_FLOAT64, 2, n34, NULL,
                          NL_ARRAY_READONLY) == NL_OK);
    NL_CHECK_I64(nl_iterInit(&it, &sr.a, 0, in, 0, NULL), ==, NL_EINVAL);
    nl_arrayRelease(&sr.a);
  }
  {
    static double ro[16];
    if (nl_bufferFromForeign(ro, 0, sizeof ro, NL_BUFFER_READONLY, NULL, NULL,
                             NULL, &rb) == NL_OK) {
      NL_CHECK(view(&sr.a, rb, 0, NL_FLOAT64, 1, &n4, NULL));
      NL_CHECK_I64(nl_iterInit(&it, &sr.a, 0, in, 0, NULL), ==, NL_EINVAL);
      /* a read-only view is a fine input */
      in[0] = &sr.a;
      nl_arrayRelease(&s1.a);
      NL_CHECK(view(&s1.a, b, 0, NL_FLOAT64, 1, &n4, NULL));
      NL_CHECK_I64(nl_iterInit(&it, &s1.a, 1, in, 0, NULL), ==, NL_OK);
      nl_iterFree(&it);
      nl_arrayRelease(&sr.a);
      nl_bufferRelease(rb);
    } else
      NL_CHECK_MSG(0, "no memory");
  }
  /* an output or input without a buffer */
  nl_arrayRelease(&sz.a);
  NL_CHECK_I64(nl_iterInit(&it, &sz.a, 0, in, 0, NULL), ==, NL_EINVAL);
  in[0] = &sz.a;
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(it.nop, ==, 0);
  NL_CHECK_I64(it.nparts, ==, 0);
  /* nl_iterBlocks without NL_ITER_BLOCKS where buffers are needed */
  {
    int64_t s2 = 16;
    nl_arrayRelease(&s1.a);
    NL_CHECK(view(&s1.a, b, 0, NL_FLOAT64, 1, &n4, &s2));
    in[0] = &s1.a;
    nl_arrayRelease(&sz.a);
    NL_CHECK(view(&sz.a, b, 512, NL_FLOAT64, 1, &n4, NULL));
    NL_CHECK_I64(nl_iterInit(&it, &sz.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(nl_iterBlocks(&it, blockKernel, NULL), ==, NL_EINVAL);
    nl_iterFree(&it);
  }
  nl_arrayRelease(&so.a);
  nl_arrayRelease(&si.a);
  nl_arrayRelease(&s1.a);
  nl_arrayRelease(&sz.a);
  NL_CHECK_I64(nl_bufferRelease(b), ==, 1);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

/* ---- The plan ----------------------------------------------------------- */

static void testPlan(void) {
  nl_Buffer *b;
  nl_ArrayStore so, si;
  const nl_Array *in[1];
  nl_Iter it;
  char *data;
  if (nl_bufferNew(1 << 20, 1, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  data = b->data;
  in[0] = &si.a;
  /* contiguous 3 x 4 x 5: one run of 60 */
  {
    int64_t n[3] = {3, 4, 5};
    NL_CHECK(view(&so.a, b, 0, NL_FLOAT64, 3, n, NULL));
    NL_CHECK(view(&si.a, b, 4096, NL_INT64, 3, n, NULL));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.nparts, ==, 1);
    NL_CHECK_I64(it.part[0].ndim, ==, 1);
    NL_CHECK_I64(it.part[0].n[0], ==, 60);
    NL_CHECK_I64(it.part[0].s[1][0], ==, 8);
    NL_CHECK(it.part[0].p[0] == data);
    nl_iterFree(&it);
    nl_arrayRelease(&so.a);
    nl_arrayRelease(&si.a);
  }
  /* axes of length 1 dropped, a stretched input has stride 0 */
  {
    int64_t n[4] = {1, 5, 1, 3}, m[4] = {1, 5, 1, 1};
    NL_CHECK(view(&so.a, b, 0, NL_FLOAT64, 4, n, NULL));
    NL_CHECK(view(&si.a, b, 4096, NL_FLOAT64, 4, m, NULL));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.part[0].ndim, ==, 2);
    NL_CHECK_I64(it.part[0].n[0], ==, 5);
    NL_CHECK_I64(it.part[0].n[1], ==, 3);
    NL_CHECK_I64(it.part[0].s[1][0], ==, 8);
    NL_CHECK_I64(it.part[0].s[1][1], ==, 0);
    nl_iterFree(&it);
    nl_arrayRelease(&so.a);
    nl_arrayRelease(&si.a);
  }
  /* turned: output and input flipped; not turned: only the output */
  {
    int64_t n = 10, s = -8;
    NL_CHECK(view(&so.a, b, 72, NL_FLOAT64, 1, &n, &s));
    NL_CHECK(view(&si.a, b, 4096 + 72, NL_FLOAT64, 1, &n, &s));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.part[0].s[0][0], ==, 8);
    NL_CHECK_I64(it.part[0].s[1][0], ==, 8);
    NL_CHECK(it.part[0].p[0] == data);
    NL_CHECK(it.part[0].p[1] == data + 4096);
    nl_iterFree(&it);
    nl_arrayRelease(&si.a);
    NL_CHECK(view(&si.a, b, 4096, NL_FLOAT64, 1, &n, NULL));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.part[0].s[0][0], ==, -8);
    NL_CHECK(it.part[0].p[0] == data + 72);
    nl_iterFree(&it);
    nl_arrayRelease(&so.a);
    nl_arrayRelease(&si.a);
  }
  /* permuted output (axes 2, 3, 1 of a column-major 5 x 6 x 7): sorted by
     the output's strides and merged back to one run */
  {
    int64_t n[3] = {6, 7, 5}, s[3] = {40, 240, 8};
    NL_CHECK(view(&so.a, b, 0, NL_FLOAT64, 3, n, s));
    NL_CHECK(view(&si.a, b, 4096, NL_FLOAT64, 3, n, s));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.part[0].ndim, ==, 1);
    NL_CHECK_I64(it.part[0].n[0], ==, 210);
    nl_iterFree(&it);
    /* a column-major input: sorted by the output; the input's axes 1
       and 2 step on evenly, so they merge, its axis 3 stays inner */
    nl_arrayRelease(&si.a);
    NL_CHECK(view(&si.a, b, 4096, NL_FLOAT64, 3, n, NULL));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.part[0].ndim, ==, 2);
    NL_CHECK_I64(it.part[0].n[0], ==, 5);
    NL_CHECK_I64(it.part[0].n[1], ==, 42);
    NL_CHECK_I64(it.part[0].s[0][0], ==, 8);
    NL_CHECK_I64(it.part[0].s[1][0], ==, 6 * 7 * 8);
    NL_CHECK_I64(it.part[0].s[1][1], ==, 8);
    NL_CHECK_I64(it.nparts, ==, 1);
    NL_CHECK_I64(it.tiled, ==, 0);         /* no tile fits in 5 x 6 */
    nl_iterFree(&it);
    nl_arrayRelease(&so.a);
    nl_arrayRelease(&si.a);
  }
  /* a transposed input with a column-major result: tiles of 32 x 32 and
     two strips (67 x 61 = 2 x 1 tiles, rows 65 to 67, columns 33 to 61) */
  {
    int64_t n[2] = {67, 61}, t[2] = {61, 67}, s[2] = {61 * 8, 8};
    int64_t sum;
    int32_t i;
    NL_CHECK(view(&so.a, b, 0, NL_FLOAT64, 2, n, NULL));
    NL_CHECK(view(&si.a, b, 65536, NL_FLOAT64, 2, n, s));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.tiled, ==, 1);
    NL_CHECK_I64(it.nparts, ==, 3);
    NL_CHECK_I64(it.part[0].ndim, ==, 4);
    NL_CHECK_I64(it.part[0].n[0], ==, 32);
    NL_CHECK_I64(it.part[0].n[1], ==, 32);
    NL_CHECK_I64(it.part[0].n[2], ==, 2);
    NL_CHECK_I64(it.part[0].n[3], ==, 1);
    NL_CHECK_I64(it.part[1].size, ==, 3 * 61);
    NL_CHECK_I64(it.part[2].size, ==, 64 * 29);
    for (i = 0, sum = 0; i < it.nparts; i++)
      sum += it.part[i].size;
    NL_CHECK_I64(sum, ==, 67 * 61);
    nl_iterFree(&it);
    /* the same with a column-major input: no tiles */
    nl_arrayRelease(&si.a);
    NL_CHECK(view(&si.a, b, 65536, NL_FLOAT64, 2, n, NULL));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.tiled, ==, 0);
    NL_CHECK_I64(it.part[0].ndim, ==, 1);
    nl_iterFree(&it);
    /* tiles that fit exactly: one part of four axes */
    nl_arrayRelease(&so.a);
    nl_arrayRelease(&si.a);
    t[0] = 64;
    t[1] = 32;
    s[0] = 32 * 8;
    s[1] = 8;
    NL_CHECK(view(&so.a, b, 0, NL_FLOAT64, 2, t, NULL));
    NL_CHECK(view(&si.a, b, 65536, NL_FLOAT64, 2, t, s));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.tiled, ==, 1);
    NL_CHECK_I64(it.nparts, ==, 1);
    NL_CHECK_I64(it.part[0].ndim, ==, 4);
    nl_iterFree(&it);
    nl_arrayRelease(&so.a);
    nl_arrayRelease(&si.a);
  }
  nl_bufferRelease(b);
}

/* ---- The block walk: direct runs and buffers ---------------------------- */

typedef struct BlockCase {
  const char *name;
  int32_t ndim;
  int64_t n[2];
  int64_t so[2];       /* the output's strides in elements; {0, 0}: a
                          contiguous vector */
  int64_t si[2];       /* the input's; 0 on an axis of a matrix: that
                          axis stretched */
  int64_t direct, buffered;
} BlockCase;

static void testBlocks(void) {
  static const BlockCase cases[] = {
    {"contiguous", 1, {4099, 1}, {0, 0}, {0, 0}, 1, 0},
    {"stride 2", 1, {4099, 1}, {0, 0}, {2, 0}, 0, 5},
    {"flipped", 1, {4099, 1}, {-1, 0}, {-1, 0}, 1, 0},
    {"flipped input", 1, {4099, 1}, {0, 0}, {-1, 0}, 0, 5},
    {"columns of 100", 2, {100, 50}, {1, 200}, {1, 300}, 50, 0},
    {"columns of 64", 2, {64, 10}, {1, 70}, {1, 80}, 10, 0},
    {"columns of 63", 2, {63, 10}, {1, 70}, {1, 80}, 0, 1},
    {"short runs", 2, {4, 1000}, {1, 4}, {1, 8}, 0, 4},
    {"transposed", 2, {67, 61}, {1, 67}, {61, 1}, 0, 2 + 1 + 2},
    {"stretched rows", 2, {100, 7}, {1, 100}, {0, 1}, 0, 1},
  };
  nl_Buffer *b;
  static unsigned char pre[1 << 20], exp[1 << 20];
  int c;
  if (nl_bufferNew(sizeof pre, 0, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  for (c = 0; c < (int)(sizeof cases / sizeof cases[0]); c++) {
    const BlockCase *bc = &cases[c];
    nl_ArrayStore so, si;
    const nl_Array *in[1];
    int64_t so_[2], si_[2], ni[2], es = 8, lo, k;
    int32_t d;
    Kern kern;
    nl_Iter it;
    int t;
    memcpy(ni, bc->n, sizeof ni);
    for (d = 0; d < bc->ndim; d++) {
      so_[d] = bc->so[d] * es;
      si_[d] = bc->si[d] * es;
      if (bc->si[d] == 0 && bc->so[d] != 0)
        ni[d] = 1;                        /* stretched */
    }
    if (bc->so[0] == 0)                   /* contiguous 1-D */
      so_[0] = es;
    if (bc->si[0] == 0 && bc->ndim == 1)
      si_[0] = es;
    /* element 1 placed so that a negative stride stays inside */
    for (t = 0; t < 2; t++) {
      int64_t *s = t == 0 ? so_ : si_;
      lo = t == 0 ? 0 : 1 << 19;
      for (d = 0; d < bc->ndim; d++)
        if (s[d] < 0)
          lo += (bc->n[d] - 1) * -s[d];
      if (t == 0)
        NL_CHECK(view(&so.a, b, lo, NL_FLOAT64, bc->ndim, bc->n, so_));
      else
        NL_CHECK(view(&si.a, b, lo, NL_FLOAT64, bc->ndim, ni, si_));
    }
    for (k = 0; k < (int64_t)sizeof pre; k++)
      b->data[k] = (char)(k * 7 + c);
    in[0] = &si.a;
    NL_CHECK_MSG(walk(&kern, &it, &so.a, 1, in, b->data, (int64_t)sizeof pre,
                      pre, exp, 1), "%s: wrong values", bc->name);
    NL_CHECK_MSG(kern.direct == bc->direct && kern.buffered == bc->buffered
                 && kern.wrong == 0,
                 "%s: %lld direct, %lld buffered, %lld wrong", bc->name,
                 (long long)kern.direct, (long long)kern.buffered,
                 (long long)kern.wrong);
    NL_CHECK_I64(kern.elements, ==, nl_arrayCount(&so.a));
    nl_arrayRelease(&so.a);
    nl_arrayRelease(&si.a);
  }
  nl_bufferRelease(b);
}

/* ---- Overlap against enumeration ---------------------------------------- */

/* Every pair of views: NL_OVERLAP_NO exactly when the enumeration finds no
   shared byte; *assumed counts NL_OVERLAP_ASSUMED (which must mean
   shared or undecided), *hidden the disjoint pairs whose ranges meet */
static void comparePairs(nl_Array *const v[], int nv, const char *base,
                         int64_t size, int exact, int64_t *assumed,
                         int64_t *hidden, const char *what) {
  static unsigned char ma[4096], mb[4096];
  int64_t wrong = 0, pairs = 0;
  int i, j;
  for (i = 0; i < nv; i++)
    for (j = 0; j < nv; j++) {
      int r = nl_iterOverlap(v[i], v[j]);
      int e = enumOverlap(v[i], v[j], base, size, ma, mb);
      pairs++;
      if (r == NL_OVERLAP_ASSUMED)
        ++*assumed;
      if ((r == NL_OVERLAP_NO && e) || (r == NL_OVERLAP_YES && !e)
          || (exact && r == NL_OVERLAP_ASSUMED)) {
        if (wrong++ == 0)
          NL_CHECK_MSG(0, "%s: views %d and %d: %d, enumeration %d", what,
                       i, j, r, e);
      }
      if (!e && rangesMeet(v[i], v[j]))
        ++*hidden;
      if (r != nl_iterOverlap(v[j], v[i]) && r != NL_OVERLAP_ASSUMED)
        wrong++;
    }
  NL_CHECK_MSG(wrong == 0, "%s: %lld of %lld pairs wrong", what,
               (long long)wrong, (long long)pairs);
}

/* Room for many 2-D headers: memory from nl_alloc (an array of
   nl_ArrayStore is not valid C, its element has a flexible array
   member) */
#define NVIEWS 1200
static char *viewMem;
static nl_Array *viewp[NVIEWS];

static int viewsInit(void) {
  int i;
  viewMem = nl_alloc(NVIEWS * NL_ARRAY_SIZE(2), NULL);
  for (i = 0; i < NVIEWS && viewMem != NULL; i++)
    viewp[i] = (nl_Array *)(viewMem + (size_t)i * NL_ARRAY_SIZE(2));
  return viewMem != NULL;
}

static void viewsFree(int nv) {
  int i;
  for (i = 0; i < nv; i++)
    nl_arrayRelease(viewp[i]);
  nl_free(viewMem, NVIEWS * NL_ARRAY_SIZE(2));
  viewMem = NULL;
}

/* All blocks A(i1:i2, j1:j2) of an m x n matrix of dtype at offset off
   into v[at ...]; returns their number */
static int blocks(nl_Buffer *b, int64_t off, int dtype, int64_t m,
                  int64_t n, const int64_t *strides, nl_Array **v, int at) {
  int64_t i1, i2, j1, j2;
  int cnt = 0;
  for (i1 = 0; i1 < m; i1++)
    for (i2 = i1; i2 < m; i2++)
      for (j1 = 0; j1 < n; j1++)
        for (j2 = j1; j2 < n; j2++) {
          int64_t shape[2];
          shape[0] = i2 - i1 + 1;
          shape[1] = j2 - j1 + 1;
          NL_CHECK(view(v[at + cnt], b, off + i1 * strides[0]
                        + j1 * strides[1], dtype, 2, shape, strides));
          cnt++;
        }
  return cnt;
}

static void testOverlapMatrix(void) {
  nl_Buffer *b;
  int64_t s[2] = {8, 40}, t[2] = {40, 8}, assumed = 0, hidden = 0;
  int nv;
  if (nl_bufferNew(240, 0, NULL, &b) != NL_OK || !viewsInit()) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  /* 315 blocks (rows, columns, single elements included) of a 5 x 6
     column-major matrix: 99 225 pairs */
  nv = blocks(b, 0, NL_FLOAT64, 5, 6, s, viewp, 0);
  NL_CHECK_I64(nv, ==, 315);
  comparePairs(viewp, nv, b->data, 240, 1, &assumed, &hidden, "5x6");
  NL_CHECK_I64(assumed, ==, 0);
  /* pairs whose address ranges meet although they share nothing: the
     second stage is needed (rows 1 and 2 of the matrix) */
  NL_CHECK_MSG(hidden > 10000, "%lld hidden pairs", (long long)hidden);
  /* the blocks of its transpose (a 6 x 5 view with strides 40, 8) against
     the blocks of the matrix itself */
  nv += blocks(b, 0, NL_FLOAT64, 6, 5, t, viewp, nv);
  NL_CHECK_I64(nv, ==, 630);
  comparePairs(viewp, nv, b->data, 240, 1, &assumed, &hidden, "5x6, t");
  NL_CHECK_I64(assumed, ==, 0);
  viewsFree(nv);
  nl_bufferRelease(b);
}

/* Blocks of a complex 4 x 5 matrix, and the real and imaginary parts of
   each (float64 views with the complex strides): element sizes 16 and 8 */
static void testOverlapComplex(void) {
  nl_Buffer *b;
  int64_t s[2] = {16, 64}, assumed = 0, hidden = 0;
  int nv, i, m;
  if (nl_bufferNew(320, 0, NULL, &b) != NL_OK || !viewsInit()) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  m = blocks(b, 0, NL_COMPLEX128, 4, 5, s, viewp, 0);
  NL_CHECK_I64(m, ==, 150);
  nv = m;
  for (i = 0; i < 2 * m; i++) {
    const nl_Array *c = viewp[i % m];
    NL_CHECK(view(viewp[nv], b, c->offset + (i < m ? 0 : 8), NL_FLOAT64, 2,
                  nl_arrayShape(c), nl_arrayStrides(c)));
    nv++;
  }
  comparePairs(viewp, nv, b->data, 320, 1, &assumed, &hidden, "complex");
  NL_CHECK_I64(assumed, ==, 0);
  NL_CHECK(hidden > 0);
  viewsFree(nv);
  nl_bufferRelease(b);
}

/* A random view on b of size bytes: dtype, ndim, lengths and strides
   (multiples of the element size, either sign, any order, also 0 and
   self-overlapping) at random */
static int randomView(Rng *r, nl_Buffer *b, int64_t size, nl_Array *a,
                      int maxdim) {
  static const int dtypes[] = {NL_UINT8, NL_INT16, NL_INT32, NL_FLOAT64,
                               NL_COMPLEX64, NL_COMPLEX128};
  int64_t shape[NL_MAXDIM], strides[NL_MAXDIM], lo = 0, hi, es, al, off;
  int32_t ndim = (int32_t)rnd(r, 1, maxdim), k;
  int dtype = dtypes[rnd(r, 0, 5)];
  es = esOf(dtype);
  al = (int64_t)nl_dtype(dtype)->align;
  hi = es;
  for (k = 0; k < ndim; k++) {
    shape[k] = rnd(r, 1, 5);
    strides[k] = rnd(r, -8, 8) * es;
    if (strides[k] < 0)
      lo += (shape[k] - 1) * strides[k];
    else
      hi += (shape[k] - 1) * strides[k];
  }
  if (hi - lo > size)
    return 0;
  off = rnd(r, -lo, size - hi) / al * al;
  if (off < -lo)
    off += al;
  return off + hi <= size
         && view(a, b, off, dtype, ndim, shape, strides);
}

static void testOverlapRandom(void) {
  nl_Buffer *b;
  Rng r = {20261219};
  int64_t assumed = 0, hidden = 0, cases = 0, wrong = 0, twice = 0;
  static unsigned char ma[512], mb[512];
  int i;
  if (nl_bufferNew(512, 0, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  for (i = 0; i < 200000; i++) {
    nl_ArrayStore sa, sb;
    int ra, e;
    if (!randomView(&r, b, 512, &sa.a, 4))
      continue;
    if (!randomView(&r, b, 512, &sb.a, 4)) {
      nl_arrayRelease(&sa.a);
      continue;
    }
    cases++;
    ra = nl_iterOverlap(&sa.a, &sb.a);
    e = enumOverlap(&sa.a, &sb.a, b->data, 512, ma, mb);
    if (ra == NL_OVERLAP_ASSUMED)
      assumed++;
    if (twoEqualStrides(&sa.a) || twoEqualStrides(&sb.a))
      twice++;
    if ((ra == NL_OVERLAP_NO && e) || (ra == NL_OVERLAP_YES && !e))
      if (wrong++ == 0)
        NL_CHECK_MSG(0, "random pair %d: %d, enumeration %d", i, ra, e);
    if (!e && rangesMeet(&sa.a, &sb.a))
      hidden++;
    nl_arrayRelease(&sa.a);
    nl_arrayRelease(&sb.a);
  }
  NL_CHECK_MSG(wrong == 0, "%lld of %lld random pairs wrong",
               (long long)wrong, (long long)cases);
  NL_CHECK(cases > 100000);
  NL_CHECK(hidden > 1000);
  /* exact for every pair, also with a stride twice in a view (random
     strides often repeat one); the effort bound is never reached */
  NL_CHECK_I64(assumed, ==, 0);
  NL_CHECK(twice > 10000);
  printf("test_core_iter: %lld random pairs (%lld with a stride twice), "
         "%lld disjoint with meeting ranges\n",
         (long long)cases, (long long)twice, (long long)hidden);
  nl_bufferRelease(b);
}

/* Views with a stride twice are decided exactly; the effort bound */
static void testOverlapUndecided(void) {
  nl_Buffer *b;
  nl_ArrayStore sa, sb;
  static unsigned char ma[1 << 16], mb[1 << 16];
  int64_t n2[2] = {3, 3}, d2[2] = {8, 8}, d3[2] = {8, -8};
  int64_t n4[4] = {40, 40, 40, 40}, s4[4] = {16, 32, 48, 64};
  if (nl_bufferNew(sizeof ma, 0, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  /* elements at 0, 8, ..., 32 (strides 8 and 8) against 3 elements from
     40 on: disjoint; from 32 on: shared */
  NL_CHECK(view(&sa.a, b, 0, NL_FLOAT64, 2, n2, d2));
  NL_CHECK(view(&sb.a, b, 40, NL_FLOAT64, 1, n2, NULL));
  NL_CHECK(rangesMeet(&sa.a, &sb.a) == 0);
  nl_arrayRelease(&sb.a);
  NL_CHECK(view(&sb.a, b, 32, NL_FLOAT64, 1, n2, NULL));
  NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_YES);
  NL_CHECK_I64(nl_iterOverlap(&sb.a, &sa.a), ==, NL_OVERLAP_YES);
  nl_arrayRelease(&sb.a);
  /* strides 16 and 16 against strides 16 and -16, element size 8, 8
     bytes apart: ranges meet, nothing shared */
  nl_arrayRelease(&sa.a);
  d2[0] = 16;
  d2[1] = 16;
  d3[0] = 16;
  d3[1] = -16;
  NL_CHECK(view(&sa.a, b, 0, NL_FLOAT64, 2, n2, d2));
  NL_CHECK(view(&sb.a, b, 40, NL_FLOAT64, 2, n2, d3));
  NL_CHECK(rangesMeet(&sa.a, &sb.a));
  NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_NO);
  NL_CHECK_I64(nl_iterOverlap(&sb.a, &sa.a), ==, NL_OVERLAP_NO);
  nl_arrayRelease(&sb.a);
  NL_CHECK(view(&sb.a, b, 48, NL_FLOAT64, 2, n2, d3));
  NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_YES);
  nl_arrayRelease(&sa.a);
  nl_arrayRelease(&sb.a);
  /* all addresses of the first view are 0 modulo 16, all of the second 8:
     disjoint, but the search space exceeds the bound */
  NL_CHECK(view(&sa.a, b, 0, NL_FLOAT64, 4, n4, s4));
  NL_CHECK(view(&sb.a, b, 8, NL_FLOAT64, 4, n4, s4));
  NL_CHECK(rangesMeet(&sa.a, &sb.a));
  NL_CHECK_I64(enumOverlap(&sa.a, &sb.a, b->data, sizeof ma, ma, mb), ==,
               0);
  NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_ASSUMED);
  nl_arrayRelease(&sb.a);
  /* shifted by 16 bytes: found within the bound */
  NL_CHECK(view(&sb.a, b, 16, NL_FLOAT64, 4, n4, s4));
  NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_YES);
  nl_arrayRelease(&sa.a);
  nl_arrayRelease(&sb.a);
  nl_bufferRelease(b);
}

/* The cases the design names, and two foreign buffers on one memory */
static void testOverlapNamed(void) {
  nl_Buffer *b, *f1, *f2;
  nl_ArrayStore sa, sb;
  int64_t row[2] = {1, 4}, s34[2] = {8, 24}, col[2] = {3, 1};
  int64_t n = 10, nm = 9, c16 = 16, two[2] = {2, 4};
  static double mem[32];
  if (nl_bufferNew(4096, 0, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  /* rows 1 and 2 of a 3 x 4 matrix: ranges meet, no shared element */
  NL_CHECK(view(&sa.a, b, 0, NL_FLOAT64, 2, row, s34));
  NL_CHECK(view(&sb.a, b, 8, NL_FLOAT64, 2, row, s34));
  NL_CHECK(rangesMeet(&sa.a, &sb.a));
  NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_NO);
  nl_arrayRelease(&sb.a);
  /* row 1 and column 1 share element (1, 1); column 2 does not */
  NL_CHECK(view(&sb.a, b, 0, NL_FLOAT64, 2, col, s34));
  NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_YES);
  nl_arrayRelease(&sa.a);
  NL_CHECK(view(&sa.a, b, 24, NL_FLOAT64, 2, col, s34));
  NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_NO);
  nl_arrayRelease(&sa.a);
  nl_arrayRelease(&sb.a);
  /* rows 1 to 2 as a block and row 3: disjoint */
  NL_CHECK(view(&sa.a, b, 0, NL_FLOAT64, 2, two, s34));
  NL_CHECK(view(&sb.a, b, 16, NL_FLOAT64, 2, row, s34));
  NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_NO);
  nl_arrayRelease(&sa.a);
  nl_arrayRelease(&sb.a);
  /* A({2, n}) and A({1, n - 1}):imag() of a complex vector of 10 */
  NL_CHECK(view(&sa.a, b, 16, NL_COMPLEX128, 1, &nm, NULL));
  NL_CHECK(view(&sb.a, b, 8, NL_FLOAT64, 1, &nm, &c16));
  NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_YES);
  NL_CHECK_I64(nl_iterOverlap(&sb.a, &sa.a), ==, NL_OVERLAP_YES);
  nl_arrayRelease(&sb.a);
  /* its real part: the same strides and element size 8 too */
  NL_CHECK(view(&sb.a, b, 0, NL_FLOAT64, 1, &nm, &c16));
  NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_YES);
  nl_arrayRelease(&sa.a);
  nl_arrayRelease(&sb.a);
  /* A({1, n}):real() and A({1, n}):imag(): disjoint */
  NL_CHECK(view(&sa.a, b, 0, NL_FLOAT64, 1, &n, &c16));
  NL_CHECK(view(&sb.a, b, 8, NL_FLOAT64, 1, &n, &c16));
  NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_NO);
  nl_arrayRelease(&sa.a);
  nl_arrayRelease(&sb.a);
  /* an empty view shares nothing */
  {
    int64_t z = 0;
    NL_CHECK(view(&sa.a, b, 0, NL_FLOAT64, 1, &z, NULL));
    NL_CHECK(view(&sb.a, b, 0, NL_FLOAT64, 1, &n, NULL));
    NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_NO);
    nl_arrayRelease(&sa.a);
    nl_arrayRelease(&sb.a);
  }
  /* two foreign buffers on the same memory: decided by the addresses */
  if (nl_bufferFromForeign(mem, 0, sizeof mem, 0, NULL, NULL, NULL, &f1)
      == NL_OK
      && nl_bufferFromForeign(mem, 0, sizeof mem, 0, NULL, NULL, NULL, &f2)
             == NL_OK) {
    nl_Iter it;
    const nl_Array *in[1];
    int64_t m = 16;
    NL_CHECK(view(&sa.a, f1, 0, NL_FLOAT64, 1, &m, NULL));
    NL_CHECK(view(&sb.a, f2, 8, NL_FLOAT64, 1, &m, NULL));
    NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_YES);
    in[0] = &sb.a;
    NL_CHECK_I64(nl_iterInit(&it, &sa.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.copied, ==, 1);
    nl_iterFree(&it);
    nl_arrayRelease(&sb.a);
    NL_CHECK(view(&sb.a, f2, 128, NL_FLOAT64, 1, &m, NULL));
    NL_CHECK_I64(nl_iterOverlap(&sa.a, &sb.a), ==, NL_OVERLAP_NO);
    nl_arrayRelease(&sb.a);
    /* the same view through the other buffer is in place */
    NL_CHECK(view(&sb.a, f2, 0, NL_FLOAT64, 1, &m, NULL));
    NL_CHECK_I64(nl_iterInit(&it, &sa.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.copied, ==, 0);
    nl_iterFree(&it);
    nl_arrayRelease(&sa.a);
    nl_arrayRelease(&sb.a);
    nl_bufferRelease(f1);
    nl_bufferRelease(f2);
  } else
    NL_CHECK_MSG(0, "no memory");
  nl_bufferRelease(b);
}

/* ---- Assignments that need a copy, and those that do not ---------------- */

static void testAssign(void) {
  nl_Buffer *b;
  nl_ArrayStore so, si, s2;
  const nl_Array *in[2];
  static unsigned char pre[4096], exp[4096];
  int64_t nm = 9, c16 = 16, k;
  int64_t n34[2] = {3, 4}, row[2] = {1, 4}, s34[2] = {8, 24};
  Kern kern;
  nl_Iter it;
  int mode;
  Counts before = counts(), now;
  if (nl_bufferNew(sizeof pre, 0, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  for (mode = 0; mode < 2; mode++) {
    for (k = 0; k < (int64_t)sizeof pre; k++)
      b->data[k] = (char)(k * 13 + mode);
    /* A({2, n}):assign(A({1, n - 1}):imag()), A complex of 10 */
    NL_CHECK(view(&so.a, b, 16, NL_COMPLEX128, 1, &nm, NULL));
    NL_CHECK(view(&si.a, b, 8, NL_FLOAT64, 1, &nm, &c16));
    in[0] = &si.a;
    NL_CHECK(walk(&kern, &it, &so.a, 1, in, b->data, 4096, pre, exp, mode));
    NL_CHECK_I64(it.copied, ==, 0);       /* reset by nl_iterFree */
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.copied, ==, 1);
    nl_iterFree(&it);
    nl_arrayRelease(&so.a);
    nl_arrayRelease(&si.a);
    /* A({2, n}):assign(A({1, n - 1})) and the other way round */
    NL_CHECK(view(&so.a, b, 8, NL_FLOAT64, 1, &nm, NULL));
    NL_CHECK(view(&si.a, b, 0, NL_FLOAT64, 1, &nm, NULL));
    NL_CHECK(walk(&kern, &it, &so.a, 1, in, b->data, 4096, pre, exp, mode));
    NL_CHECK(walk(&kern, &it, &si.a, 1, (const nl_Array *const[]){&so.a},
                  b->data, 4096, pre, exp, mode));
    nl_arrayRelease(&so.a);
    nl_arrayRelease(&si.a);
    /* row 2 := row 1 of a 3 x 4 matrix: no copy */
    NL_CHECK(view(&so.a, b, 8, NL_FLOAT64, 2, row, s34));
    NL_CHECK(view(&si.a, b, 0, NL_FLOAT64, 2, row, s34));
    NL_CHECK(walk(&kern, &it, &so.a, 1, in, b->data, 4096, pre, exp, mode));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.copied, ==, 0);
    nl_iterFree(&it);
    nl_arrayRelease(&so.a);
    /* A:assign(A(1, :)): row 1 stretched over all rows, a copy */
    NL_CHECK(view(&so.a, b, 0, NL_FLOAT64, 2, n34, s34));
    NL_CHECK(walk(&kern, &it, &so.a, 1, in, b->data, 4096, pre, exp, mode));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.copied, ==, 1);
    nl_iterFree(&it);
    /* A := f(A, A): in place, the same view twice */
    in[0] = &so.a;
    in[1] = &so.a;
    NL_CHECK(walk(&kern, &it, &so.a, 2, in, b->data, 4096, pre, exp, mode));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 2, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.copied, ==, 0);
    nl_iterFree(&it);
    /* the same address and strides with another dtype of the same size
       is in place too; with another element size it is copied */
    NL_CHECK(view(&s2.a, b, 0, NL_INT64, 2, n34, s34));
    in[1] = &s2.a;
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 2, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.copied, ==, 0);
    nl_iterFree(&it);
    nl_arrayRelease(&s2.a);
    NL_CHECK(view(&s2.a, b, 0, NL_INT32, 2, n34, s34));
    in[1] = &s2.a;
    NL_CHECK(walk(&kern, &it, &so.a, 2, in, b->data, 4096, pre, exp, mode));
    NL_CHECK_I64(nl_iterInit(&it, &so.a, 2, in, 0, NULL), ==, NL_OK);
    NL_CHECK_I64(it.copied, ==, 2);
    nl_iterFree(&it);
    nl_arrayRelease(&s2.a);
    nl_arrayRelease(&so.a);
    /* A:assign(A:transpose()) on a 4 x 4 matrix: the same element 1, the
       same shape, other strides: a copy */
    {
      int64_t n44[2] = {4, 4}, t44[2] = {32, 8};
      NL_CHECK(view(&so.a, b, 0, NL_FLOAT64, 2, n44, NULL));
      NL_CHECK(view(&s2.a, b, 0, NL_FLOAT64, 2, n44, t44));
      in[0] = &s2.a;
      NL_CHECK(walk(&kern, &it, &so.a, 1, in, b->data, 4096, pre, exp,
                    mode));
      NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, 0, NULL), ==, NL_OK);
      NL_CHECK_I64(it.copied, ==, 1);
      nl_iterFree(&it);
      nl_arrayRelease(&s2.a);
      nl_arrayRelease(&so.a);
    }
    nl_arrayRelease(&si.a);
    in[0] = &si.a;
  }
  nl_bufferRelease(b);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

/* ---- Random walks ------------------------------------------------------- */

/* A writable random view of the given shape: the axes in a random order,
   each stride the span of the axes before it times a gap of 1 to maxGap,
   some turned round, so no two elements share a byte; element 1 at a
   random place in [lo, hi) of b. Returns 0 if it does not fit. */
static int placedView(Rng *r, nl_Buffer *b, int64_t lo, int64_t hi,
                      nl_Array *a, int dtype, int32_t ndim,
                      const int64_t *shape, int maxGap) {
  int64_t strides[NL_MAXDIM], es = esOf(dtype), step = es, neg = 0, pos;
  int64_t al = (int64_t)nl_dtype(dtype)->align, off;
  int32_t perm[NL_MAXDIM], k, j;
  for (k = 0; k < ndim; k++)
    perm[k] = k;
  for (k = ndim - 1; k > 0; k--) {
    int32_t t = (int32_t)rnd(r, 0, k), u = perm[k];
    perm[k] = perm[t];
    perm[t] = u;
  }
  for (j = 0; j < ndim; j++) {
    k = perm[j];
    strides[k] = step * rnd(r, 1, maxGap);
    step = strides[k] * (shape[k] > 1 ? shape[k] : 1);
    if (rnd(r, 0, 2) == 0)
      strides[k] = -strides[k];
  }
  pos = es;
  for (k = 0; k < ndim; k++) {
    int64_t e = (shape[k] > 0 ? shape[k] - 1 : 0) * strides[k];
    if (e < 0)
      neg -= e;
    else
      pos += e;
  }
  if (lo + neg + pos > hi)
    return 0;
  off = rnd(r, lo + neg, hi - pos) / al * al;
  if (off < lo + neg)
    off += al;
  return off + pos <= hi
         && view(a, b, off, dtype, ndim, shape, strides);
}

typedef struct Coverage {
  int64_t cases, copies, inPlace, stretched, tiled, direct, buffered;
  int64_t empty, wrong;
} Coverage;

/* One random call on b (size bytes, the first half for the output and
   the inputs that overlap it, the second for the others) */
static void randomWalk(Rng *r, nl_Buffer *b, int64_t size,
                       unsigned char *pre, unsigned char *exp, int big,
                       Coverage *cov) {
  static const int dtypes[] = {NL_UINT8, NL_INT16, NL_INT32, NL_FLOAT64,
                               NL_COMPLEX64, NL_COMPLEX128};
  nl_ArrayStore so, s0, s1, s2;
  nl_Array *iv[3];
  const nl_Array *in[3];
  int64_t shape[NL_MAXDIM], ishape[NL_MAXDIM], k;
  int32_t ndim = (int32_t)(big ? rnd(r, 2, 3) : rnd(r, 1, 5)), d;
  int nin = (int)rnd(r, 0, 3), i, mode = (int)rnd(r, 0, 1), made = 0;
  int dtype = dtypes[rnd(r, 0, 5)];
  Kern kern;
  nl_Iter it;
  iv[0] = &s0.a;
  iv[1] = &s1.a;
  iv[2] = &s2.a;
  for (d = 0; d < ndim; d++)
    shape[d] = big ? (d < 2 ? rnd(r, 20, 80) : rnd(r, 1, 2))
                   : (rnd(r, 0, 30) == 0 ? 0 : rnd(r, 1, 4));
  if (!placedView(r, b, 0, size / 2, &so.a, dtype, ndim, shape, 3)
      && !placedView(r, b, 0, size / 2, &so.a, dtype, ndim, shape, 1))
    return;
  for (i = 0; i < nin; i++) {
    int kind = (int)rnd(r, 0, 9), idt = dtypes[rnd(r, 0, 5)];
    for (d = 0; d < ndim; d++)
      ishape[d] = rnd(r, 0, 3) == 0 ? 1 : shape[d];
    if (kind < 2) {                       /* in place */
      nl_arrayClone(iv[i], &so.a);
      cov->inPlace++;
    } else if (kind < 5) {                /* near or on the output */
      if (!placedView(r, b, 0, size / 2, iv[i], idt, ndim, ishape, 3))
        break;
    } else if (!placedView(r, b, size / 2, size, iv[i], idt, ndim, ishape,
                           3)
               && !placedView(r, b, size / 2, size, iv[i], idt, ndim,
                              ishape, 1))
      break;
    for (d = 0; d < ndim; d++)
      if (nl_arrayShape(iv[i])[d] == 1 && shape[d] > 1)
        cov->stretched++;
    in[i] = iv[i];
    made++;
  }
  if (made == nin) {
    for (k = 0; k < size; k++)
      b->data[k] = (char)rngNext(r);
    cov->cases++;
    if (nl_arrayCount(&so.a) == 0)
      cov->empty++;
    if (!walk(&kern, &it, &so.a, nin, in, b->data, size, pre, exp, mode)
        || kern.wrong != 0) {
      if (cov->wrong++ == 0)
        NL_CHECK_MSG(0, "random walk %lld (mode %d, ndim %d, nin %d) wrong",
                     (long long)cov->cases, mode, (int)ndim, nin);
    }
    if (mode == 1 && kern.elements != nl_arrayCount(&so.a))
      if (cov->wrong++ == 0)
        NL_CHECK_MSG(0, "random walk %lld: %lld of %lld elements",
                     (long long)cov->cases, (long long)kern.elements,
                     (long long)nl_arrayCount(&so.a));
    cov->direct += kern.direct;
    cov->buffered += kern.buffered;
    if (nl_iterInit(&it, &so.a, nin, in, 0, NULL) == NL_OK) {
      for (i = 0; i < nin; i++)
        if ((it.copied & (1u << i)) != 0)
          cov->copies++;
      cov->tiled += it.tiled;
      nl_iterFree(&it);
    }
  }
  for (i = 0; i < made; i++)
    nl_arrayRelease(iv[i]);
  nl_arrayRelease(&so.a);
}

static void testWalkRandom(void) {
  static unsigned char pre[1 << 20], exp[1 << 20];
  nl_Buffer *b;
  Rng r = {77};
  Coverage small = {0}, big = {0};
  int i;
  Counts before = counts(), now;
  if (nl_bufferNew(sizeof pre, 0, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  for (i = 0; i < 20000; i++)
    randomWalk(&r, b, 4096, pre, exp, 0, &small);
  for (i = 0; i < 400; i++)
    randomWalk(&r, b, (int64_t)sizeof pre, pre, exp, 1, &big);
  NL_CHECK_I64(small.wrong, ==, 0);
  NL_CHECK_I64(big.wrong, ==, 0);
  NL_CHECK(small.cases > 15000);
  NL_CHECK(big.cases > 300);
  NL_CHECK(small.copies > 1000 && small.inPlace > 1000);
  NL_CHECK(small.stretched > 1000 && small.empty > 10);
  NL_CHECK(big.tiled > 30 && big.direct > 100 && big.buffered > 100);
  printf("test_core_iter: random walks: %lld small (%lld copies, %lld in "
         "place, %lld empty), %lld large (%lld tiled, %lld direct and "
         "%lld buffered blocks)\n",
         (long long)small.cases, (long long)small.copies,
         (long long)small.inPlace, (long long)small.empty,
         (long long)big.cases, (long long)big.tiled, (long long)big.direct,
         (long long)big.buffered);
  nl_bufferRelease(b);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

/* ---- Low memory --------------------------------------------------------- */

static int lowCalls;

static void onLowMemory(void *ud) {
  (void)ud;
  lowCalls++;
}

static void onLowMemoryFail(void *ud) {
  (void)ud;
  lowCalls++;
  nl_testFailAlloc(1);
}

static void testLowMemory(void) {
  nl_Buffer *b;
  nl_ArrayStore so, si;
  const nl_Array *in[1];
  static unsigned char pre[4096];
  nl_LowMemory lm = {onLowMemory, NULL}, lf = {onLowMemoryFail, NULL};
  int64_t n = 100, s2 = 16, k;
  nl_Iter it;
  Counts before, now;
  if (nl_bufferNew(sizeof pre, 0, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  for (k = 0; k < (int64_t)sizeof pre; k++)
    b->data[k] = (char)k;
  memcpy(pre, b->data, sizeof pre);
  /* an output on every second element, an input shifted by one: a copy
     and, for the blocks, the buffers */
  NL_CHECK(view(&so.a, b, 0, NL_FLOAT64, 1, &n, &s2));
  NL_CHECK(view(&si.a, b, 16, NL_FLOAT64, 1, &n, &s2));
  in[0] = &si.a;
  before = counts();
  nl_testFailAlloc(1);                    /* the copy */
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, NL_ITER_BLOCKS, NULL), ==,
               NL_ENOMEM);
  nl_iterFree(&it);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
  nl_testFailAlloc(2);                    /* the buffers */
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, NL_ITER_BLOCKS, NULL), ==,
               NL_ENOMEM);
  NL_CHECK(it.buffer == NULL);
  NL_CHECK_I64(it.copied, ==, 0);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
  /* the callback runs once, then the retry succeeds */
  lowCalls = 0;
  nl_testFailAlloc(2);
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, NL_ITER_BLOCKS, &lm), ==,
               NL_OK);
  NL_CHECK_I64(lowCalls, ==, 1);
  NL_CHECK(it.buffer != NULL);
  NL_CHECK_I64(it.bufferLen, ==, 100);
  nl_iterFree(&it);
  /* a callback that frees nothing */
  lowCalls = 0;
  nl_testFailAlloc(1);
  NL_CHECK_I64(nl_iterInit(&it, &so.a, 1, in, NL_ITER_BLOCKS, &lf), ==,
               NL_ENOMEM);
  NL_CHECK_I64(lowCalls, ==, 1);
  nl_testFailAlloc(0);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
  /* nothing was written */
  NL_CHECK(memcmp(pre, b->data, sizeof pre) == 0);
  nl_arrayRelease(&so.a);
  nl_arrayRelease(&si.a);
  nl_bufferRelease(b);
}

/* ---- Threads ------------------------------------------------------------ */

#define NTHREADS 8
#define NROUNDS 300

/* Each thread walks random calls on its own region; all read one shared
   read-only input as well (no state in the iterator) */
typedef struct Worker {
  const nl_Array *shared[2];
  nl_AtomicI64 *go;
  int64_t wrong, cases;
  uint64_t seed;
} Worker;

static void worker(void *arg) {
  Worker *w = (Worker *)arg;
  Rng r;
  nl_Buffer *b;
  int i;
  r.s = w->seed;
  while (nl_atomicLoad(w->go) == 0)
    nlt_sleepMs(0);
  if (nl_bufferNew(1024, 0, NULL, &b) != NL_OK) {
    w->wrong++;
    return;
  }
  for (i = 0; i < NROUNDS; i++) {
    nl_ArrayStore so;
    const nl_Array *in[1];
    int64_t shape[2], k;
    Kern kern;
    nl_Iter it;
    const nl_Array *sh = w->shared[rnd(&r, 0, 1)];
    shape[0] = nl_arrayShape(w->shared[0])[0];
    shape[1] = nl_arrayShape(w->shared[0])[1];
    if (!placedView(&r, b, 0, 1024, &so.a, NL_FLOAT64, 2, shape, 2))
      continue;
    for (k = 0; k < 1024; k++)
      b->data[k] = (char)rngNext(&r);
    /* the shared input is outside b: compare b, and the input's values
       come from the shared memory itself */
    in[0] = sh;
    w->cases++;
    {
      nl_Iter *pit = &it;
      int status = nl_iterInit(pit, &so.a, 1, in, NL_ITER_BLOCKS, NULL);
      if (status != NL_OK || pit->copied != 0)
        w->wrong++;
      else {
        /* the reference reads the shared input in place: map it into
           the region copy by computing element by element */
        unsigned char before[1024];
        memcpy(before, b->data, 1024);
        kern.nop = 2;
        kern.es[0] = 8;
        kern.es[1] = 8;
        kern.it = pit;
        kern.calls = kern.elements = kern.direct = kern.buffered = 0;
        kern.wrong = 0;
        if (rnd(&r, 0, 1))
          nl_iterRuns(pit, runKernel, &kern);
        else if (nl_iterBlocks(pit, blockKernel, &kern) != NL_OK)
          w->wrong++;
        nl_iterFree(pit);
        {
          int64_t ii, jj;
          const int64_t *n = nl_arrayShape(&so.a);
          for (jj = 0; jj < n[1]; jj++)
            for (ii = 0; ii < n[0]; ii++) {
              const char *q[2];
              char got[8], *po = nl_arrayData(&so.a)
                + ii * nl_arrayStrides(&so.a)[0]
                + jj * nl_arrayStrides(&so.a)[1];
              q[1] = nl_arrayData(sh) + ii * nl_arrayStrides(sh)[0]
                     + (nl_arrayShape(sh)[1] == 1 ? 0 : jj)
                         * nl_arrayStrides(sh)[1];
              compute(&kern, q, got);
              if (memcmp(got, po, 8) != 0)
                w->wrong++;
              memcpy(before + (po - b->data), got, 8);
            }
          if (memcmp(before, b->data, 1024) != 0)
            w->wrong++;
        }
      }
    }
    nl_arrayRelease(&so.a);
  }
  nl_bufferRelease(b);
}

static Worker workers[NTHREADS];

/* ---- Operand 0 only read (NL_ITER_NOWRITE) ------------------------------ */

/* Compares the elements of operands 0 and 1 (float64) and counts them */
typedef struct Pairs {
  int64_t count, differ;
} Pairs;

static void pairRun(void *ctx, int64_t n, char *const p[],
                    const int64_t s[]) {
  Pairs *c = (Pairs *)ctx;
  int64_t i;
  for (i = 0; i < n; i++) {
    double a, b;
    memcpy(&a, p[0] + i * s[0], sizeof a);
    memcpy(&b, p[1] + i * s[1], sizeof b);
    c->count++;
    if (a != b)
      c->differ++;
  }
}

/* One walk of a against b with NL_ITER_NOWRITE: status, copies, pairs */
static void walkPairs(const nl_Array *a, const nl_Array *b, int64_t count,
                      int64_t differ) {
  nl_Iter it;
  Pairs c = {0, 0};
  const nl_Array *in[1];
  in[0] = b;
  NL_CHECK_I64(nl_iterInit(&it, a, 1, in, NL_ITER_NOWRITE, NULL), ==, NL_OK);
  NL_CHECK_I64(it.copied, ==, 0);
  nl_iterRuns(&it, pairRun, &c);
  nl_iterFree(&it);
  NL_CHECK_I64(c.count, ==, count);
  NL_CHECK_I64(c.differ, ==, differ);
}

static void testNoWrite(void) {
  nl_Buffer *b;
  nl_ArrayStore sa, st, se, sc, sr, sv;
  int64_t n34[2] = {3, 4}, n43[2] = {4, 3}, n31[2] = {3, 1};
  int64_t tr[2] = {32, 8}, ex[2] = {8, 0}, rv[2] = {-8, -24}, i, j;
  double *d;
  Counts before = counts(), now;
  if (nl_bufferNew(1024, 0, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  d = (double *)(void *)b->data;
  /* A: 3 x 4 at 0 with A(i, j) = i + 10 j; at 256 its transpose as 4 x 3
     column-major, read as a 3 x 4 view with strides (32, 8); at 512 the
     column 0 1 2, stretched to 3 x 4 by stride 0 */
  for (i = 0; i < 3; i++)
    for (j = 0; j < 4; j++) {
      d[i + 3 * j] = (double)(i + 10 * j);
      d[32 + j + 4 * i] = (double)(i + 10 * j);
    }
  for (i = 0; i < 3; i++)
    d[64 + i] = (double)i;
  NL_CHECK(view(&sa.a, b, 0, NL_FLOAT64, 2, n34, NULL));
  NL_CHECK(view(&st.a, b, 256, NL_FLOAT64, 2, n34, tr));
  NL_CHECK(nl_arrayView(&se.a, b, 512, NL_FLOAT64, 2, n34, ex, 0) == NL_OK);
  NL_CHECK(nl_arrayReadOnly(&se.a));
  NL_CHECK(view(&sc.a, b, 512, NL_FLOAT64, 2, n31, NULL));
  /* A read across, either way round */
  walkPairs(&sa.a, &st.a, 12, 0);
  walkPairs(&st.a, &sa.a, 12, 0);
  /* the same view, and a view sharing bytes: no copy, both read */
  walkPairs(&sa.a, &sa.a, 12, 0);
  /* A turned round on both axes: A(3 - i, 4 - j) never equals A(i, j) */
  NL_CHECK(nl_arrayView(&sr.a, b, 88, NL_FLOAT64, 2, n34, rv, 0) == NL_OK);
  walkPairs(&sa.a, &sr.a, 12, 12);
  /* a read-only operand 0 with stride 0, against a stretched input; the
     same pair without the flag is refused */
  walkPairs(&se.a, &sc.a, 12, 0);
  walkPairs(&se.a, &sa.a, 12, 9);
  {
    nl_Iter it;
    const nl_Array *in[1];
    in[0] = &sc.a;
    NL_CHECK_I64(nl_iterInit(&it, &se.a, 1, in, 0, NULL), ==, NL_EINVAL);
    NL_CHECK(view(&sv.a, b, 0, NL_FLOAT64, 2, n43, NULL));
    in[0] = &sv.a;                      /* 4 x 3 against 3 x 4 */
    NL_CHECK_I64(nl_iterInit(&it, &sa.a, 1, in, NL_ITER_NOWRITE, NULL), ==,
                 NL_EBROADCAST);
    nl_arrayRelease(&sv.a);
  }
  nl_arrayRelease(&sa.a);
  nl_arrayRelease(&st.a);
  nl_arrayRelease(&se.a);
  nl_arrayRelease(&sc.a);
  nl_arrayRelease(&sr.a);
  nl_bufferRelease(b);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

static void testThreads(void) {
  nl_Buffer *b;
  nl_ArrayStore ss, sr, sc;
  nlt_Thread threads[NTHREADS];
  nl_AtomicI64 go;
  int64_t n[2] = {7, 9}, c[2] = {7, 1}, k, wrong = 0, cases = 0;
  int t, started = 0;
  Counts before = counts(), now;
  if (nl_bufferNew(1024, 0, NULL, &b) != NL_OK) {
    NL_CHECK_MSG(0, "no memory");
    return;
  }
  for (k = 0; k < 1024; k++)
    b->data[k] = (char)(k * 31);
  NL_CHECK(view(&ss.a, b, 0, NL_FLOAT64, 2, n, NULL));
  NL_CHECK(nl_arrayView(&sr.a, b, 0, NL_FLOAT64, 2, n, NULL,
                        NL_ARRAY_READONLY) == NL_OK);
  NL_CHECK(nl_arrayView(&sc.a, b, 8, NL_FLOAT64, 2, c, NULL,
                        NL_ARRAY_READONLY) == NL_OK);
  nl_atomicInit(&go, 0);
  for (t = 0; t < NTHREADS; t++) {
    workers[t].shared[0] = &sr.a;
    workers[t].shared[1] = &sc.a;
    workers[t].go = &go;
    workers[t].wrong = workers[t].cases = 0;
    workers[t].seed = 1000u + (uint64_t)t;
    if (nlt_threadStart(&threads[t], worker, &workers[t]))
      started++;
    else
      break;
  }
  NL_CHECK_I64(started, ==, NTHREADS);
  nl_atomicStore(&go, 1);
  for (t = 0; t < started; t++) {
    nlt_threadJoin(threads[t]);
    wrong += workers[t].wrong;
    cases += workers[t].cases;
  }
  NL_CHECK_I64(wrong, ==, 0);
  NL_CHECK(cases > NTHREADS * NROUNDS / 2);
  nl_arrayRelease(&ss.a);
  nl_arrayRelease(&sr.a);
  nl_arrayRelease(&sc.a);
  nl_bufferRelease(b);
  now = counts();
  CHECK_SAME_COUNTS(now, before);
}

int main(void) {
  Counts start = counts(), end;
  NL_RUN(testConstants);
  NL_RUN(testBroadcastShape);
  NL_RUN(testInitErrors);
  NL_RUN(testPlan);
  NL_RUN(testBlocks);
  NL_RUN(testOverlapMatrix);
  NL_RUN(testOverlapComplex);
  NL_RUN(testOverlapRandom);
  NL_RUN(testOverlapUndecided);
  NL_RUN(testOverlapNamed);
  NL_RUN(testAssign);
  NL_RUN(testWalkRandom);
  NL_RUN(testLowMemory);
  NL_RUN(testNoWrite);
  NL_RUN(testThreads);
  end = counts();
  CHECK_SAME_COUNTS(end, start);
  return nlt_finish();
}
