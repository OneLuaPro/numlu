/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** layouts.h - arrays in random layouts for the C tests: axes in any order
** in memory, gaps, negative strides, an offset (from test_core_sort.c, tasks
** sel-sort and sel-index)
*/

#ifndef LAYOUTS_H
#define LAYOUTS_H

#include <stdlib.h>
#include <string.h>

#include "nlarray.h"

#include "kernvalues.h"

/* A random generator (splitmix64) */
static uint64_t state = 283;

static inline uint64_t next64(void) {
  uint64_t z = (state += 0x9e3779b97f4a7c15u);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
  return z ^ (z >> 31);
}

static inline int64_t rnd(int64_t lo, int64_t hi) {
  return lo + (int64_t)(next64() % (uint64_t)(hi - lo + 1));
}

/* Makes a (a header of its own, from malloc) with the given shape in a
   random layout; plain: column order without gaps */
static inline nl_Array *make(int dtype, int32_t ndim,
                             const int64_t *shape, int plain) {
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

static inline void drop(nl_Array *a) {
  nl_arrayRelease(a);
  free(a);
}

static inline char *at(const nl_Array *a, const int64_t *idx) {
  char *p = nl_arrayData(a);
  int32_t k;
  for (k = 0; k < a->ndim; k++)
    p += idx[k] * nl_arrayStrides(a)[k];
  return p;
}

/* Goes to the next place on all axes but skip; 0 at the end */
static inline int next(const nl_Array *a, int64_t *idx, int32_t skip) {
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

/* The bytes of the memory of a that belong to no element are still 0xA5 */
static inline int restUntouched(const nl_Array *a) {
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

#endif /* LAYOUTS_H */
