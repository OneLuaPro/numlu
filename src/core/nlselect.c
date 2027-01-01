/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlselect.c - take, put, pack and nonzero (nlselect.h)
**
** They work in pieces: the indices of up to PIECE elements are read and
** checked, or found from a mask, and turned into byte offsets; then the
** elements at these offsets are moved. Only for linear indices into evenly
** spaced elements, the usual case, take and put go from the index to the
** element directly.
*/

#include "nlselect.h"

#include <string.h>

#include "nlcomplex.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlkernel.h"

/* So many elements at once; the offsets of a piece and its elements stay in
   the first level of the cache */
#define PIECE 512

/* A run of this length or longer that lies next to each other in the array
   and in the result is copied as it is, once for each index, instead of
   gathering the indices for each of its elements */
#define COPY_RUN 16

static int64_t sizeOf(int dtype) {
  return (int64_t)nl_dtype(dtype)->size;
}

/* Copies n elements of dtype from p to q, a stride of s and t bytes */
static void move(int dtype, int64_t n, char *q, int64_t t, const char *p,
                 int64_t s) {
  nl_ConvCtx none = {NULL};
  char *ops[2];
  int64_t steps[2];
  ops[0] = q;
  ops[1] = (char *)(uintptr_t)p;                /* only read */
  steps[0] = t;
  steps[1] = s;
  nl_kernConvert[dtype][dtype](&none, n, ops, steps);
}

/* ---- Elements at offsets ------------------------------------------------ */

/* Inlined with a constant size, so each element is one load and one store */
static inline void gatherOf(size_t size, int64_t n, char *q, int64_t t,
                            const char *p, const int64_t *off) {
  int64_t i;
  for (i = 0; i < n; i++)
    memcpy(q + i * t, p + off[i], size);
}

/* Element i of the n at q, a stride of t bytes, gets the element at p +
   off[i] */
static void gather(int dtype, int64_t n, char *q, int64_t t, const char *p,
                   const int64_t *off) {
  int64_t i;
  if (dtype == NL_BOOL) {
    for (i = 0; i < n; i++)
      q[i * t] = p[off[i]] != 0;
    return;
  }
  switch (sizeOf(dtype)) {
  case 1: gatherOf(1, n, q, t, p, off); break;
  case 2: gatherOf(2, n, q, t, p, off); break;
  case 4: gatherOf(4, n, q, t, p, off); break;
  case 8: gatherOf(8, n, q, t, p, off); break;
  default: gatherOf(16, n, q, t, p, off); break;
  }
}

static inline void scatterOf(size_t size, int64_t n, char *p,
                             const int64_t *off, const char *q, int64_t t) {
  int64_t i;
  for (i = 0; i < n; i++)
    memcpy(p + off[i], q + i * t, size);
}

/* The element at p + off[i] gets element i of the n at q, a stride of t
   bytes, one after the other */
static void scatter(int dtype, int64_t n, char *p, const int64_t *off,
                    const char *q, int64_t t) {
  switch (sizeOf(dtype)) {
  case 1: scatterOf(1, n, p, off, q, t); break;
  case 2: scatterOf(2, n, p, off, q, t); break;
  case 4: scatterOf(4, n, p, off, q, t); break;
  case 8: scatterOf(8, n, p, off, q, t); break;
  default: scatterOf(16, n, p, off, q, t); break;
  }
}

/* ---- Elements at indices ------------------------------------------------ */

/* Index i, read once: what was checked is what is used */
static inline uint64_t indexAt(const char *k, int64_t i, int64_t s) {
  int64_t v;
  memcpy(&v, k + i * s, sizeof v);
  return (uint64_t)v - 1;                       /* 0 wraps around */
}

static inline int64_t pickOf(size_t size, int64_t n, char *q, const char *p,
                             int64_t step, uint64_t limit, const char *k,
                             int64_t s) {
  int64_t i;
  for (i = 0; i < n; i++) {
    const uint64_t j = indexAt(k, i, s);
    if (j >= limit)
      break;
    memcpy(q + i * (int64_t)size, p + (int64_t)j * step, size);
  }
  return i;
}

/* gather for n indices at k, a stride of s bytes, into the limit elements at
   p, a stride of step bytes, without a copy of the offsets, which takes half
   of the time for a large array; q is contiguous. Returns the number of
   elements before the first index outside of 1 ... limit, or n. */
static int64_t pick(int dtype, int64_t n, char *q, const char *p,
                    int64_t step, int64_t limit, const char *k, int64_t s) {
  const uint64_t m = (uint64_t)limit;
  switch (sizeOf(dtype)) {
  case 1: n = pickOf(1, n, q, p, step, m, k, s); break;
  case 2: n = pickOf(2, n, q, p, step, m, k, s); break;
  case 4: n = pickOf(4, n, q, p, step, m, k, s); break;
  case 8: n = pickOf(8, n, q, p, step, m, k, s); break;
  default: n = pickOf(16, n, q, p, step, m, k, s); break;
  }
  if (dtype == NL_BOOL)
    move(dtype, n, q, 1, q, 1);
  return n;
}

static inline int64_t placeOf(size_t size, int64_t n, char *p, int64_t step,
                              uint64_t limit, const char *k, int64_t s,
                              const char *q, int64_t t) {
  int64_t i;
  for (i = 0; i < n; i++) {
    const uint64_t j = indexAt(k, i, s);
    if (j >= limit)
      break;
    memcpy(p + (int64_t)j * step, q + i * t, size);
  }
  return i;
}

/* scatter in the same way */
static int64_t place(int dtype, int64_t n, char *p, int64_t step,
                     int64_t limit, const char *k, int64_t s, const char *q,
                     int64_t t) {
  const uint64_t m = (uint64_t)limit;
  switch (sizeOf(dtype)) {
  case 1: return placeOf(1, n, p, step, m, k, s, q, t);
  case 2: return placeOf(2, n, p, step, m, k, s, q, t);
  case 4: return placeOf(4, n, p, step, m, k, s, q, t);
  case 8: return placeOf(8, n, p, step, m, k, s, q, t);
  default: return placeOf(16, n, p, step, m, k, s, q, t);
  }
}

/* ---- The walk in column order ------------------------------------------- */

/* One or two arrays of the same shape, run by run along the first axis. n
   and s are the axes, without those of length 1 and with neighbours merged
   where both arrays step on evenly; at is the place of the next run and o
   its byte offsets from the first elements. */
typedef struct Walk {
  int32_t ndim;
  int done;
  int64_t n[NL_MAXDIM], s[2][NL_MAXDIM], at[NL_MAXDIM];
  int64_t o[2];
} Walk;

static void walkBegin(Walk *w) {
  w->ndim = 1;
  w->done = 0;
  w->n[0] = 1;
  w->s[0][0] = w->s[1][0] = 0;
  w->at[0] = 0;
  w->o[0] = w->o[1] = 0;
}

/* Adds the next axis, n places with the strides s and t */
static void walkAxis(Walk *w, int64_t n, int64_t s, int64_t t) {
  int32_t k = w->ndim - 1;
  if (n == 0)
    w->done = 1;
  if (n == 1)
    return;
  if (w->n[k] != 1) {
    if (s == w->n[k] * w->s[0][k] && t == w->n[k] * w->s[1][k]) {
      w->n[k] *= n;
      return;
    }
    k = w->ndim++;
  }
  w->n[k] = n;
  w->s[0][k] = s;
  w->s[1][k] = t;
  w->at[k] = 0;
}

/* The walk over a and, if it is not NULL, b */
static void walkArrays(Walk *w, const nl_Array *a, const nl_Array *b) {
  int32_t k;
  walkBegin(w);
  for (k = 0; k < a->ndim; k++)
    walkAxis(w, nl_arrayShape(a)[k], nl_arrayStrides(a)[k],
             b != NULL ? nl_arrayStrides(b)[k] : 0);
}

/* Goes on by up to most elements of one run and gives their number, 0 at
   the end; o gets the offsets of the first one */
static int64_t walkRun(Walk *w, int64_t most, int64_t o[2]) {
  int64_t n = w->n[0] - w->at[0];
  int32_t k = 0;
  if (w->done)
    return 0;
  if (n > most)
    n = most;
  o[0] = w->o[0];
  o[1] = w->o[1];
  w->at[0] += n;
  w->o[0] += n * w->s[0][0];
  w->o[1] += n * w->s[1][0];
  while (w->at[k] == w->n[k]) {
    w->o[0] -= w->n[k] * w->s[0][k];
    w->o[1] -= w->n[k] * w->s[1][k];
    w->at[k] = 0;
    if (++k == w->ndim) {
      w->done = 1;
      break;
    }
    w->at[k]++;
    w->o[0] += w->s[0][k];
    w->o[1] += w->s[1][k];
  }
  return n;
}

/* ---- Indices ------------------------------------------------------------ */

/* Reads up to PIECE indices of the walk w over idx into k and checks them
   against n; before: the number of those read earlier. Returns their number,
   0 at the end, -1 for an index outside of 1 ... n, which *bad gets. */
static int64_t nextIndices(Walk *w, const nl_Array *idx, int64_t before,
                           int64_t n, int64_t *k, nl_BadIndex *bad) {
  const uint64_t limit = (uint64_t)n;
  int64_t m = 0, i, r, o[2];
  uint64_t wrong = 0;
  while (m < PIECE && (r = walkRun(w, PIECE - m, o)) > 0) {
    move(NL_INT64, r, (char *)(k + m), 8, nl_arrayData(idx) + o[0],
         w->s[0][0]);
    m += r;
  }
  for (i = 0; i < m; i++)                       /* 0 wraps around */
    wrong |= (uint64_t)((uint64_t)k[i] - 1 >= limit);
  if (!wrong)
    return m;
  for (i = 0; (uint64_t)k[i] - 1 < limit; i++)
    ;
  bad->at = before + i + 1;
  bad->value = k[i];
  return -1;
}

/* Names index i of those at k, a stride of s bytes, as the one that does
   not exist; before: as for nextIndices */
static int refuse(nl_BadIndex *bad, int64_t before, int64_t i,
                  const char *k, int64_t s) {
  bad->at = before + i + 1;
  memcpy(&bad->value, k + i * s, sizeof bad->value);
  return NL_EINDEX;
}

/* Turns the m linear indices k, from 1, into byte offsets in the array whose
   walk is form */
static void toOffsets(const Walk *form, int64_t m, int64_t *k) {
  const int32_t last = form->ndim - 1;
  int64_t i;
  int32_t j;
  if (last == 0) {
    const int64_t s = form->s[0][0];
    for (i = 0; i < m; i++)
      k[i] = (k[i] - 1) * s;
    return;
  }
  for (i = 0; i < m; i++) {
    int64_t rest = k[i] - 1, offset = 0;
    for (j = 0; j < last; j++) {
      const int64_t up = rest / form->n[j];
      offset += (rest - up * form->n[j]) * form->s[0][j];
      rest = up;
    }
    k[i] = offset + rest * form->s[0][last];
  }
}

/* ---- take --------------------------------------------------------------- */

/* 1 if out has the shape of a with axis replaced by the shape of idx, or,
   with axis < 0, that of idx */
static int takeFits(const nl_Array *out, const nl_Array *a,
                    const nl_Array *idx, int32_t axis) {
  const int64_t *shape = nl_arrayShape(out);
  const int32_t behind = axis < 0 ? 0 : a->ndim - axis - 1;
  const int32_t front = axis < 0 ? 0 : axis;
  return out->ndim == front + idx->ndim + behind
    && memcmp(shape, nl_arrayShape(a),
              (size_t)front * sizeof shape[0]) == 0
    && memcmp(shape + front, nl_arrayShape(idx),
              (size_t)idx->ndim * sizeof shape[0]) == 0
    && memcmp(shape + front + idx->ndim, nl_arrayShape(a) + a->ndim - behind,
              (size_t)behind * sizeof shape[0]) == 0;
}

/* Writes the m elements at the offsets off along one axis, for all places of
   the other ones, whose walk over the array and out is w (a copy). q: the
   place of the first of them in out, t their stride. */
static void takeAlong(Walk w, int dtype, int64_t m, char *q, int64_t t,
                      const char *p, const int64_t *off) {
  const int64_t size = sizeOf(dtype), s0 = w.s[0][0], s1 = w.s[1][0];
  const int runs = w.n[0] >= COPY_RUN && s0 == size && s1 == size;
  int64_t n, i, o[2];
  while ((n = walkRun(&w, INT64_MAX, o)) > 0) {
    if (runs)
      for (i = 0; i < m; i++)
        move(dtype, n, q + o[1] + i * t, size, p + o[0] + off[i], size);
    else
      for (i = 0; i < n; i++)
        gather(dtype, m, q + o[1] + i * s1, t, p + o[0] + i * s0, off);
  }
}

int nl_take(const nl_Array *out, const nl_Array *a, const nl_Array *idx,
            int32_t axis, nl_BadIndex *bad) {
  Walk w, form;
  int64_t k[PIECE], n, m, done, t, s = 0;
  const char *p;
  char *q;
  int32_t j;
  if (out == NULL || a == NULL || idx == NULL || out->buffer == NULL
      || a->buffer == NULL || idx->buffer == NULL || axis >= a->ndim
      || idx->dtype != NL_INT64 || out->dtype != a->dtype
      || nl_arrayReadOnly(out) || !nl_arrayIsFortran(out)
      || nl_iterOverlap(out, a) != NL_OVERLAP_NO
      || nl_iterOverlap(out, idx) != NL_OVERLAP_NO)
    return NL_EINVAL;
  if (!takeFits(out, a, idx, axis))
    return NL_ESHAPE;
  t = sizeOf(a->dtype);
  if (axis < 0) {
    n = nl_arrayCount(a);
    walkArrays(&form, a, NULL);
  } else {
    n = nl_arrayShape(a)[axis];
    s = nl_arrayStrides(a)[axis];
    walkBegin(&form);                           /* the other axes, of a and
                                                   of out */
    for (j = 0; j < a->ndim; j++) {
      if (j != axis) {
        walkAxis(&form, nl_arrayShape(a)[j], nl_arrayStrides(a)[j],
                 nl_arrayStrides(out)[j < axis ? j : j + idx->ndim - 1]);
        if (j < axis)
          t *= nl_arrayShape(a)[j];
      }
    }
  }
  p = nl_arrayData(a);
  q = nl_arrayData(out);
  walkArrays(&w, idx, NULL);
  if (axis < 0 && form.ndim == 1) {             /* evenly spaced elements */
    int64_t o[2];
    for (done = 0; (m = walkRun(&w, INT64_MAX, o)) > 0; done += m) {
      const char *from = nl_arrayData(idx) + o[0];
      const int64_t good = pick(a->dtype, m, q + done * t, p, form.s[0][0],
                                n, from, w.s[0][0]);
      if (good < m)
        return refuse(bad, done, good, from, w.s[0][0]);
    }
    return NL_OK;
  }
  for (done = 0; (m = nextIndices(&w, idx, done, n, k, bad)) > 0; done += m) {
    int64_t i;
    if (axis < 0) {
      toOffsets(&form, m, k);
      gather(a->dtype, m, q + done * t, t, p, k);
      continue;
    }
    if (form.done)                              /* nothing to write */
      continue;
    for (i = 0; i < m; i++)
      k[i] = (k[i] - 1) * s;
    takeAlong(form, a->dtype, m, q + done * t, t, p, k);
  }
  return m < 0 ? NL_EINDEX : NL_OK;
}

/* ---- put ---------------------------------------------------------------- */

/* Replaces *a by a copy of it in to if it shares memory with the target */
static int copyShared(const nl_Array *target, const nl_Array **a,
                      nl_Array *to, const nl_LowMemory *lowMemory) {
  nl_ConvCtx none = {NULL};
  nl_Iter it;
  int rc;
  to->buffer = NULL;
  if (*a == NULL || nl_iterOverlap(target, *a) == NL_OVERLAP_NO)
    return NL_OK;
  rc = nl_arrayNew(to, (*a)->dtype, (*a)->ndim, nl_arrayShape(*a), 0,
                   lowMemory);
  if (rc != NL_OK)
    return rc;
  rc = nl_iterInit(&it, to, 1, a, 0, lowMemory);
  if (rc != NL_OK) {                            /* never: to is new */
    nl_arrayRelease(to);
    return rc;
  }
  nl_iterRuns(&it, nl_kernConvert[to->dtype][to->dtype], &none);
  nl_iterFree(&it);
  *a = to;
  return NL_OK;
}

/* A piece of values in the dtype of the target */
typedef union Values {
  nl_Complex align;
  char bytes[PIECE * 16];
} Values;

/* Reads the next m elements of values, whose walk is v, into x as elements of
   dtype; there are so many */
static void nextValues(Walk *v, const nl_Array *values, int dtype, int64_t m,
                       char *x) {
  const int64_t size = sizeOf(dtype);
  nl_ConvCtx none = {NULL};
  int64_t have, r, o[2], steps[2];
  for (have = 0; have < m && (r = walkRun(v, m - have, o)) > 0; have += r) {
    char *ops[2];
    ops[0] = x + have * size;
    ops[1] = nl_arrayData(values) + o[0];
    steps[0] = size;
    steps[1] = v->s[0][0];
    nl_kernConvert[values->dtype][dtype](&none, r, ops, steps);
  }
}

/* Writes the elements of values, or the one at value, at the indices, which
   were checked and are checked again as they are read */
static int putAll(const nl_Array *a, const nl_Array *idx,
                  const nl_Array *values, const void *value,
                  nl_BadIndex *bad) {
  const int64_t n = nl_arrayCount(a), size = sizeOf(a->dtype);
  Walk form, w, v;
  Values x;
  int64_t k[PIECE], m, done, o[2];
  walkArrays(&form, a, NULL);
  walkArrays(&w, idx, NULL);
  walkArrays(&v, values != NULL ? values : idx, NULL);
  if (form.ndim == 1) {                         /* evenly spaced elements */
    for (done = 0; (m = walkRun(&w, PIECE, o)) > 0; done += m) {
      const char *from = nl_arrayData(idx) + o[0];
      int64_t good;
      if (values != NULL)
        nextValues(&v, values, a->dtype, m, x.bytes);
      good = place(a->dtype, m, nl_arrayData(a), form.s[0][0], n, from,
                   w.s[0][0], values != NULL ? x.bytes : (const char *)value,
                   values != NULL ? size : 0);
      if (good < m)
        return refuse(bad, done, good, from, w.s[0][0]);
    }
    return NL_OK;
  }
  for (done = 0; (m = nextIndices(&w, idx, done, n, k, bad)) > 0; done += m) {
    toOffsets(&form, m, k);
    if (values == NULL) {
      scatter(a->dtype, m, nl_arrayData(a), k, (const char *)value, 0);
    } else {
      nextValues(&v, values, a->dtype, m, x.bytes);
      scatter(a->dtype, m, nl_arrayData(a), k, x.bytes, size);
    }
  }
  return m < 0 ? NL_EINDEX : NL_OK;
}

int nl_put(const nl_Array *a, const nl_Array *idx, const nl_Array *values,
           const void *value, nl_BadIndex *bad,
           const nl_LowMemory *lowMemory) {
  nl_ArrayStore own1, own2;
  Walk w;
  int64_t k[PIECE], n, m, done;
  int rc;
  if (a == NULL || idx == NULL || a->buffer == NULL || idx->buffer == NULL
      || (values == NULL) == (value == NULL) || nl_arrayReadOnly(a)
      || idx->dtype != NL_INT64
      || (values != NULL && (values->buffer == NULL
                             || !nl_dtypeSameKind(values->dtype, a->dtype))))
    return NL_EINVAL;
  if (values != NULL && nl_arrayCount(values) != nl_arrayCount(idx))
    return NL_ESHAPE;
  /* the copies first: a callback for more memory may change the indices */
  rc = copyShared(a, &idx, &own1.a, lowMemory);
  if (rc != NL_OK)
    return rc;
  rc = copyShared(a, &values, &own2.a, lowMemory);
  if (rc == NL_OK) {
    n = nl_arrayCount(a);
    walkArrays(&w, idx, NULL);
    for (done = 0; (m = nextIndices(&w, idx, done, n, k, bad)) > 0;
         done += m)
      ;
    rc = m < 0 ? NL_EINDEX : putAll(a, idx, values, value, bad);
  }
  nl_arrayRelease(&own1.a);
  nl_arrayRelease(&own2.a);
  return rc;
}

/* ---- pack, nonzero ------------------------------------------------------ */

/* 1 if out can take a selection from a: a contiguous 1-D array of dtype that
   may be written and shares nothing with a */
static int packsInto(const nl_Array *out, int dtype, const nl_Array *a) {
  return out != NULL && out->buffer != NULL && out->dtype == dtype
    && out->ndim == 1 && !nl_arrayReadOnly(out) && nl_arrayIsFortran(out)
    && nl_iterOverlap(out, a) == NL_OVERLAP_NO;
}

int nl_pack(const nl_Array *out, const nl_Array *a, const nl_Array *mask) {
  Walk w;
  int64_t off[PIECE], o[2], room, done = 0, n, size;
  if (a == NULL || mask == NULL || a->buffer == NULL || mask->buffer == NULL
      || mask->dtype != NL_BOOL || !packsInto(out, a->dtype, a)
      || nl_iterOverlap(out, mask) != NL_OVERLAP_NO)
    return NL_EINVAL;
  if (mask->ndim != a->ndim
      || memcmp(nl_arrayShape(mask), nl_arrayShape(a),
                (size_t)a->ndim * sizeof(int64_t)) != 0)
    return NL_ESHAPE;
  room = nl_arrayShape(out)[0];
  size = sizeOf(a->dtype);
  walkArrays(&w, a, mask);
  while (done < room && (n = walkRun(&w, PIECE, o)) > 0) {
    const char *p = nl_arrayData(a) + o[0], *b = nl_arrayData(mask) + o[1];
    const int64_t s = w.s[0][0], t = w.s[1][0];
    int64_t h = 0, i;
    for (i = 0; i < n; i++) {                   /* no branch on the mask */
      off[h] = i * s;
      h += b[i * t] != 0;
    }
    if (h > room - done)
      h = room - done;
    if (h == n)
      move(a->dtype, n, nl_arrayData(out) + done * size, size, p, s);
    else
      gather(a->dtype, h, nl_arrayData(out) + done * size, size, p, off);
    done += h;
  }
  if (done < room)
    memset(nl_arrayData(out) + done * size, 0,
           (size_t)((room - done) * size));
  return NL_OK;
}

int nl_nonzero(const nl_Array *const out[], const nl_Array *a) {
  static const nl_Complex zero = {0.0, 0.0};    /* 0 of every dtype */
  Walk w;
  int64_t *r[NL_MAXDIM];
  int64_t room, done = 0, n, at, o[2];
  int32_t k;
  if (a == NULL || a->buffer == NULL)
    return NL_EINVAL;
  for (k = 0; k < a->ndim; k++) {
    if (!packsInto(out[k], NL_INT64, a)
        || nl_arrayShape(out[k])[0] != nl_arrayShape(out[0])[0])
      return NL_EINVAL;
    r[k] = (int64_t *)(void *)nl_arrayData(out[k]);
  }
  room = nl_arrayShape(out[0])[0];
  walkBegin(&w);                                /* every axis stays, because
                                                   its place is wanted */
  w.ndim = a->ndim;
  w.done = nl_arrayCount(a) == 0;
  for (k = 0; k < a->ndim; k++) {
    w.n[k] = nl_arrayShape(a)[k];
    w.s[0][k] = nl_arrayStrides(a)[k];
    w.s[1][k] = w.at[k] = 0;
  }
  for (;;) {
    int64_t place[NL_MAXDIM], steps[3], h = 0, i;
    unsigned char is[PIECE];
    int64_t found[PIECE];
    char *ops[3];
    for (k = 0; k < a->ndim; k++)
      place[k] = w.at[k] + 1;
    if (done == room || (n = walkRun(&w, PIECE, o)) == 0)
      break;
    ops[0] = (char *)is;
    ops[1] = nl_arrayData(a) + o[0];
    ops[2] = (char *)(uintptr_t)&zero;          /* only read */
    steps[0] = 1;
    steps[1] = w.s[0][0];
    steps[2] = 0;
    nl_kernBinary[NL_BIN_NE][a->dtype][a->dtype](NULL, n, ops, steps);
    for (i = 0, at = place[0]; i < n; i++) {    /* no branch on the values */
      found[h] = at + i;
      h += is[i];
    }
    if (h > room - done)
      h = room - done;
    memcpy(r[0] + done, found, (size_t)h * sizeof found[0]);
    for (k = 1; k < a->ndim; k++)
      for (i = 0; i < h; i++)
        r[k][done + i] = place[k];
    done += h;
  }
  for (k = 0; k < a->ndim; k++)
    memset(r[k] + done, 0, (size_t)(room - done) * sizeof(int64_t));
  return NL_OK;
}
