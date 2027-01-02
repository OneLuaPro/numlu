/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** blasviews.h - vectors and matrices for the C tests of BLAS and LAPACK:
** views of float64 and complex128 in random strides and leading dimensions,
** with a filler around and between the elements, and a comparison of the
** whole memory, which shows that a call wrote its elements and nothing else
** (from test_backend_blas.c, tasks be-mkl and lapack-solve)
*/

#ifndef BLASVIEWS_H
#define BLASVIEWS_H

#include "nlport.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "beblas.h"
#include "nldtype.h"

/* ---- Random numbers ----------------------------------------------------- */

static uint64_t state = 20270102;

static inline uint64_t next64(void) {
  uint64_t z = (state += 0x9e3779b97f4a7c15u);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
  return z ^ (z >> 31);
}

static inline int64_t rnd(int64_t lo, int64_t hi) {
  return lo + (int64_t)(next64() % (uint64_t)(hi - lo + 1));
}

/* -8 ... 8 without 0, so that sums and products are exact */
static inline double small(void) {
  const int64_t v = rnd(-8, 7);
  return (double)(v >= 0 ? v + 1 : v);
}

/* ---- Views with a filler around them ------------------------------------ */

#define FILL 1000003.0

/* The shapes and strides (in elements) here have up to 2 axes */
static inline nl_Array *view(int dtype, int32_t ndim, int64_t n1,
                             int64_t n2, int64_t s1, int64_t s2) {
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

static inline void drop(nl_Array *a) {
  nl_arrayRelease(a);
  free(a);
}

/* The address of the element (i, j), counted from 0 */
static inline char *at(const nl_Array *a, int64_t i, int64_t j) {
  const int64_t *s = nl_arrayStrides(a);
  return nl_arrayData(a) + i * s[0] + (a->ndim > 1 ? j * s[1] : 0);
}

static inline nl_Complex readAt(int dtype, const char *p) {
  nl_Complex z = {0.0, 0.0};
  memcpy(&z, p, dtype == NL_FLOAT64 ? 8 : 16);
  return z;
}

static inline nl_Complex get(const nl_Array *a, int64_t i, int64_t j) {
  return readAt(a->dtype, at(a, i, j));
}

static inline void put(const nl_Array *a, int64_t i, int64_t j, nl_Complex z) {
  memcpy(at(a, i, j), &z, a->dtype == NL_FLOAT64 ? 8 : 16);
}

static inline int64_t columns(const nl_Array *a) {
  return a->ndim > 1 ? nl_arrayShape(a)[1] : 1;
}

/* Every element a small integer; returns a */
static inline nl_Array *filled(nl_Array *a) {
  int64_t i, j;
  for (j = 0; j < columns(a); j++)
    for (i = 0; i < nl_arrayShape(a)[0]; i++)
      put(a, i, j, nl_complex(small(), small()));
  return a;
}

/* A copy of the whole memory of a, into which the expected elements are
   written before the call */
static inline char *snapshot(const nl_Array *a) {
  char *s = malloc(a->buffer->size);
  if (s == NULL)
    abort();
  memcpy(s, a->buffer->data, a->buffer->size);
  return s;
}

static inline void expect(char *snap, const nl_Array *a, int64_t i,
                          int64_t j, nl_Complex z) {
  memcpy(snap + (at(a, i, j) - a->buffer->data), &z,
         a->dtype == NL_FLOAT64 ? 8 : 16);
}

/* 1 if the whole memory of a has the numbers of the snapshot, which is
   freed */
static inline int same(const nl_Array *a, char *snap) {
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
static inline nl_Complex cz(double re, double im) {
  return nl_complex(re, im);
}

static inline nl_Complex conjIf(int conj, nl_Complex z) {
  return conj ? cz(z.re, -z.im) : z;
}

static inline nl_Complex mulAdd(nl_Complex a, nl_Complex b, nl_Complex c) {
  return nl_cadd(nl_cmul(a, b), c);
}

static const int DTYPES[2] = {NL_FLOAT64, NL_COMPLEX128};

/* A scalar for dtype: its imaginary part counts only for complex128, and
   for float64 a call gets one that it must not read */
static inline nl_Complex scalar(int dtype, double re, double im) {
  return dtype == NL_FLOAT64 ? cz(re, 0.0) : cz(re, im);
}

static inline nl_Complex passed(int dtype, nl_Complex z) {
  return dtype == NL_FLOAT64 ? cz(z.re, 77.0) : z;
}

/* A stride of either sign, not 0 */
static inline int64_t anyStride(void) {
  const int64_t s = rnd(1, 3);
  return rnd(0, 1) ? s : -s;
}

static inline nl_Array *vector(int dtype, int64_t n) {
  return filled(view(dtype, 1, n, 1, anyStride(), 0));
}

static inline nl_Array *matrix(int dtype, int64_t m, int64_t n) {
  return filled(view(dtype, 2, m, n, 1, (m > 0 ? m : 1) + rnd(0, 2)));
}

/* |re| + |im| */
static inline double absOne(nl_Complex z) {
  return fabs(z.re) + fabs(z.im);
}

static const int OPS[3] = {BE_NOTRANS, BE_TRANS, BE_CONJTRANS};

/* The element (i, j) of op(a) */
static inline nl_Complex opGet(const nl_Array *a, int op, int64_t i,
                               int64_t j) {
  return op == BE_NOTRANS ? get(a, i, j)
    : conjIf(op == BE_CONJTRANS, get(a, j, i));
}

#endif /* BLASVIEWS_H */
