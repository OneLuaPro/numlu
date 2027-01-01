/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlreduce.c - the walk of the reductions over a whole array and along one
** axis (tasks red-sum, red-minmax, red-var and red-loc), and that of the
** cumulative functions (task red-cum; design section 11, #26, #61, #94, #196,
** #277, #278, #279, #280, #281). Tested by test_core_reduce.c against
** references written another way.
**
** As in nliter.c a pointer is formed only for an element that exists.
*/

#include "nlport.h"

#include <math.h>
#include <string.h>

#include "nlreduce.h"

#include "nlcomplex.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlkernel.h"
#include "nlmath.h"

/* The elements of one call of a kernel that are brought together where
   they do not lie in one run: the longest leaf of a pairwise sum */
#define GATHER 128

/* Along an axis shorter than this the kernels take many sequences in one
   call, also where the axis has the smallest stride: a call per sequence
   would cost more than its few elements */
#define SHORT_AXIS 16

/* After so many elements all and any look whether the value is decided */
#define DECIDE 4096

/* After so many elements of one sequence, or rows of several, minloc and
   maxloc look whether another element was selected; it is then searched
   among these */
#define LOCATE 1024
#define LOCATE_ROWS 32

/* So many sequences, or elements of one, a cumulative function takes at
   once: a row and the one before it stay in the cache, and the buffer for
   them on the stack is small */
#define CUM_PIECE 512

/* With fewer sequences than this it takes them one after the other: a call
   per row would cost more than its elements */
#define CUM_ROWS 4

/* An accumulator of any result dtype; min and max (minloc, maxloc) also
   have those of the storage types, which only the kernels, the copy of the
   value and findValue touch */
typedef union Acc {
  uint8_t b;
  int64_t i;
  double d;
  nl_Complex z;
} Acc;

/* An element of any dtype, aligned for every one of them */
typedef union Elem {
  unsigned char bytes[16];
  Acc acc;
} Elem;

static int64_t absI64(int64_t v) {
  return v < 0 ? -v : v;          /* strides are never INT64_MIN */
}

static int64_t sizeOf(int dtype) {
  return (int64_t)nl_dtype(dtype)->size;
}

/* ---- Accumulators ------------------------------------------------------- */

/* How many float64 numbers an accumulator of a pairwise sum holds */
static int partsOf(const nl_ReduceKern *k) {
  return k->result == NL_COMPLEX128 ? 2 : 1;
}

/* left[j] += right[j] for the m accumulators of two halves */
static void addHalves(const nl_ReduceKern *k, int64_t m, void *left,
                      const void *right) {
  double *x = (double *)left;
  const double *y = (const double *)right;
  const int64_t count = m * partsOf(k);
  int64_t j;
  for (j = 0; j < count; j++)
    x[j] += y[j];
}

/* The number of elements in the left half of a sequence of n that is
   longer than a leaf, NumPy's split */
static int64_t leftHalf(const nl_ReduceKern *k, int64_t n) {
  const int64_t half = n / 2;
  return half - half % (k->leaf / 16);
}

/* The kernel of the mean that the function fn needs before its own one,
   NULL if it needs none */
static const nl_ReduceKern *meanOf(int fn, int dtype) {
  return fn == NL_RED_VAR || fn == NL_RED_STD
    ? &nl_kernReduce[NL_RED_MEAN][dtype] : NULL;
}

static int64_t ddofOf(const nl_ReduceOpts *opts) {
  return opts != NULL ? opts->ddof : 1;
}

/* Whether the value of n elements is that of setEmpty, without a look at
   them */
static int isEmpty(int fn, int64_t n, int64_t ddof) {
  return n == 0 || ((fn == NL_RED_VAR || fn == NL_RED_STD) && n <= ddof);
}

/* What is left to do on m accumulators of n >= 1 elements each: + 0.0
   turns a sum -0.0 into 0.0, where NumPy begins with 0; the mean divides,
   both parts of a complex value alone, and so do var and std (n > ddof) */
static void finish(const nl_ReduceKern *k, int fn, int64_t n, int64_t m,
                   int64_t ddof, void *acc) {
  double *x = (double *)acc;
  const int64_t count = m * partsOf(k);
  int64_t j;
  if (k->leaf == 0)
    return;
  for (j = 0; j < count; j++)
    x[j] += 0.0;
  if (fn == NL_RED_MEAN)
    for (j = 0; j < count; j++)
      x[j] /= (double)n;
  else if (fn == NL_RED_VAR || fn == NL_RED_STD)
    for (j = 0; j < count; j++)
      x[j] /= (double)(n - ddof);
  if (fn == NL_RED_STD)
    for (j = 0; j < count; j++)
      x[j] = sqrt(x[j]);                        /* exactly rounded */
}

/* The value of no elements in m accumulators (design section 11), for var
   and std also that of too few */
static void setEmpty(const nl_ReduceKern *k, int fn, int64_t m, void *acc) {
  const double d = fn == NL_RED_MEAN || fn == NL_RED_VAR || fn == NL_RED_STD
    ? nl_nan() : fn == NL_RED_PROD ? 1.0 : 0.0;
  int64_t j;
  if (k->result == NL_BOOL)
    for (j = 0; j < m; j++)
      ((uint8_t *)acc)[j] = fn == NL_RED_ALL;
  else if (k->result == NL_INT64)
    for (j = 0; j < m; j++)
      ((int64_t *)acc)[j] = (int64_t)d;         /* never NaN */
  else if (k->result == NL_FLOAT64)
    for (j = 0; j < m; j++)
      ((double *)acc)[j] = d;
  else
    for (j = 0; j < m; j++)
      ((nl_Complex *)acc)[j] = nl_complex(d, fn == NL_RED_MEAN ? d : 0.0);
}

/* ---- The whole array ----------------------------------------------------- */

/* The elements of an array as one sequence: its axes longer than 1, the
   smallest stride first and merged where one goes on evenly into the next,
   and the position in them */
typedef struct Stream {
  const char *first;              /* the element with the index 0, ..., 0 */
  int64_t size;                   /* bytes per element */
  nl_IterRunFn copy;              /* the copy kernel of the dtype */
  int32_t ndim;
  int64_t n[NL_MAXDIM], s[NL_MAXDIM], idx[NL_MAXDIM];
  int64_t base;                   /* offset of the run: idx[1 ...] */
  int32_t nlong;                  /* the axes longer than 1 in this order, */
  int32_t order[NL_MAXDIM];       /* before they are merged */
  Elem gathered[GATHER];
} Stream;

static void streamInit(Stream *st, const nl_Array *a) {
  const int64_t *shape = nl_arrayShape(a), *strides = nl_arrayStrides(a);
  int32_t k, j, m;
  st->first = nl_arrayData(a);
  st->size = sizeOf(a->dtype);
  st->copy = nl_kernConvert[a->dtype][a->dtype];
  st->ndim = 0;
  st->base = 0;
  for (k = 0; k < a->ndim; k++) {
    if (shape[k] == 1)
      continue;
    for (j = st->ndim; j > 0 && absI64(st->s[j - 1]) > absI64(strides[k]);
         j--) {
      st->n[j] = st->n[j - 1];
      st->s[j] = st->s[j - 1];
      st->order[j] = st->order[j - 1];
    }
    st->n[j] = shape[k];
    st->s[j] = strides[k];
    st->order[j] = k;
    st->ndim++;
  }
  st->nlong = st->ndim;
  if (st->ndim == 0) {                          /* one element */
    st->n[0] = 1;
    st->s[0] = st->size;
    st->ndim = 1;
  }
  for (m = 0, k = 1; k < st->ndim; k++) {
    if (st->s[k] == st->s[m] * st->n[m]) {
      st->n[m] *= st->n[k];
    } else {
      m++;
      st->n[m] = st->n[k];
      st->s[m] = st->s[k];
    }
  }
  st->ndim = m + 1;
  for (k = 0; k < st->ndim; k++)
    st->idx[k] = 0;
}

/* The elements left in the current run */
static int64_t streamRun(const Stream *st) {
  return st->n[0] - st->idx[0];
}

/* Moves n elements on, at most to the end of the run */
static void streamSkip(Stream *st, int64_t n) {
  int32_t k;
  if ((st->idx[0] += n) < st->n[0])
    return;
  st->idx[0] = 0;
  for (k = 1; k < st->ndim; k++) {
    if (++st->idx[k] < st->n[k]) {
      st->base += st->s[k];
      return;
    }
    st->base -= (st->n[k] - 1) * st->s[k];
    st->idx[k] = 0;
  }
}

/* The next n elements: their address, and their stride in *s. They come
   from the array itself if one run holds them, otherwise (n <= GATHER)
   together from st->gathered. */
static const char *streamTake(Stream *st, int64_t n, int64_t *s) {
  const char *at = st->first + st->base + st->idx[0] * st->s[0];
  int64_t done, len;
  if (n <= streamRun(st)) {
    streamSkip(st, n);
    *s = st->s[0];
    return at;
  }
  for (done = 0; done < n; done += len) {
    nl_ConvCtx none = {NULL};
    char *p[2];
    int64_t t[2];
    len = streamRun(st) < n - done ? streamRun(st) : n - done;
    p[0] = (char *)st->gathered + done * st->size;
    /* only read: the source of the copy */
    p[1] = (char *)(uintptr_t)(st->first + st->base
                               + st->idx[0] * st->s[0]);
    t[0] = st->size;
    t[1] = st->s[0];
    st->copy(&none, len, p, t);
    streamSkip(st, len);
  }
  *s = st->size;
  return (const char *)st->gathered;
}

/* The pairwise sum of the next n elements; mean: for the kernel */
static void sumStream(const nl_ReduceKern *k, Stream *st, int64_t n,
                      Acc *acc, const Acc *mean) {
  if (n <= k->leaf) {
    int64_t s;
    const char *p = streamTake(st, n, &s);
    k->run(1, n, 1, acc, p, s, 0, mean);
  } else {
    const int64_t left = leftHalf(k, n);
    Acc right;
    sumStream(k, st, left, acc, mean);
    sumStream(k, st, n - left, &right, mean);
    addHalves(k, 1, acc, &right);
  }
}

/* The kernel for the function and the dtype, NULL if there is none */
static const nl_ReduceKern *kernelOf(int fn, const nl_Array *a) {
  const nl_ReduceKern *k;
  if (fn < 0 || fn >= NL_NREDUCE || a == NULL || a->buffer == NULL)
    return NULL;
  k = &nl_kernReduce[fn][a->dtype];
  return k->run != NULL ? k : NULL;
}

int nl_reduceLocates(int fn) {
  return fn == NL_RED_MINLOC || fn == NL_RED_MAXLOC;
}

int nl_reduceNeedsElement(int fn) {
  return fn == NL_RED_MIN || fn == NL_RED_MAX || nl_reduceLocates(fn);
}

/* Whether no further element changes the value acc of all or any */
static int decided(int fn, const Acc *acc) {
  return (fn == NL_RED_ALL && acc->b == 0)
         || (fn == NL_RED_ANY && acc->b != 0);
}

/* The body of findValue for elements of the C type T: test compares the
   element x with the value v */
#define FIND(T, test) \
  { \
    T v; \
    memcpy(&v, value, sizeof v); \
    for (i = 0; i < n; i++) { \
      const T x = *(const T *)(const void *)(p + i * s); \
      if (test) \
        break; \
    } \
    return i; \
  }

/* The index from 0 of the first of n elements at p that has the value of
   the accumulator of min and max (-0.0 equals 0.0, NaN every NaN), n if
   there is none */
static int64_t findValue(int dtype, const void *value, const char *p,
                         int64_t n, int64_t s) {
  int64_t i;
  switch (dtype) {
    case NL_BOOL: FIND(uint8_t, (x != 0) == v)  /* every byte but 0 is
                                                   true */
    case NL_INT8:
    case NL_UINT8: FIND(uint8_t, x == v)
    case NL_INT16:
    case NL_UINT16: FIND(uint16_t, x == v)
    case NL_INT32:
    case NL_UINT32: FIND(uint32_t, x == v)
    case NL_INT64: FIND(int64_t, x == v)
    case NL_FLOAT32: FIND(float, x == v || (x != x && v != v))
    default: FIND(double, x == v || (x != x && v != v))
  }
}

#undef FIND

/* The place in column order, from 0 on, of the first element in this order
   that has the value acc, if that is not the one at place best. The axes
   are walked in the order of the memory (st->order), each run only as far
   as its places come before the best one so far. */
static int64_t findEarlier(const Stream *st, const nl_Array *a,
                           const Acc *acc, int64_t best) {
  const int64_t *shape = nl_arrayShape(a), *strides = nl_arrayStrides(a);
  int64_t n[NL_MAXDIM], s[NL_MAXDIM], step[NL_MAXDIM], idx[NL_MAXDIM] = {0};
  int64_t from = 0, place = 0;
  int32_t q, k;
  for (q = 0; q < st->nlong; q++) {
    n[q] = shape[st->order[q]];
    s[q] = strides[st->order[q]];
    step[q] = 1;                                /* between two places */
    for (k = 0; k < st->order[q]; k++)
      step[q] *= shape[k];
  }
  for (;;) {
    if (place < best) {
      const int64_t before = (best - place - 1) / step[0] + 1;
      const int64_t m = before < n[0] ? before : n[0];
      const int64_t i = findValue(a->dtype, acc, st->first + from, m, s[0]);
      if (i < m)
        best = place + i * step[0];
    }
    for (q = 1; q < st->nlong; q++) {
      if (++idx[q] < n[q]) {
        from += s[q];
        place += step[q];
        break;
      }
      from -= (n[q] - 1) * s[q];
      place -= (n[q] - 1) * step[q];
      idx[q] = 0;
    }
    if (q >= st->nlong)
      return best;
  }
}

/* The index from 1 on, in every axis, of the element that minloc or maxloc
   selects with the kernel k among the n >= 1 elements of a. One pass
   remembers the elements after which the value changed last; they hold the
   first element with this value in the order of the memory. If that is not
   column order, a second pass looks for an earlier one. */
static void locateAll(const nl_ReduceKern *k, const nl_Array *a, int64_t n,
                      int64_t *index) {
  const int64_t *shape = nl_arrayShape(a);
  const size_t size = (size_t)sizeOf(a->dtype);
  const char *hit = NULL;         /* where to search, NULL: found */
  int64_t hitLen = 0, hitStride = 0, at = 0, place = 0, step, done, len;
  Stream st;
  Acc acc, before;
  int32_t q, d;
  int ordered = 1;
  streamInit(&st, a);
  for (done = 0; done < n; done += len) {
    int64_t s;
    const char *p;
    len = streamRun(&st);
    if (len < GATHER)
      len = n - done < GATHER ? n - done : GATHER;
    else if (len > LOCATE)
      len = LOCATE;
    p = streamTake(&st, len, &s);
    k->run(done == 0, len, 1, &acc, p, s, 0, NULL);
    if (done > 0 && memcmp(&acc, &before, size) == 0)
      continue;
    memcpy(&before, &acc, size);
    at = done;
    hit = p;
    hitLen = len;
    hitStride = s;
    if (p == (const char *)st.gathered) {       /* overwritten by the next
                                                   ones */
      at += findValue(a->dtype, &acc, p, len, s);
      hit = NULL;
    }
  }
  if (hit != NULL)
    at += findValue(a->dtype, &acc, hit, hitLen, hitStride);
  for (q = 0; q < st.nlong; q++) {              /* from the order of the
                                                   memory to column order */
    for (step = 1, d = 0; d < st.order[q]; d++)
      step *= shape[d];
    place += at % shape[st.order[q]] * step;
    at /= shape[st.order[q]];
    if (q > 0 && st.order[q] < st.order[q - 1])
      ordered = 0;
  }
  if (!ordered)
    place = findEarlier(&st, a, &acc, place);
  for (q = 0; q < a->ndim; q++) {
    index[q] = place % shape[q] + 1;
    place /= shape[q];
  }
}

int nl_reduceAll(const nl_Array *a, int fn, const nl_ReduceOpts *opts,
                 void *value) {
  const int stops = fn == NL_RED_ALL || fn == NL_RED_ANY;
  const nl_ReduceKern *k = kernelOf(fn, a), *first;
  const int64_t ddof = ddofOf(opts);
  Stream st;
  Acc acc, mean;
  int64_t n;
  if (k == NULL || value == NULL || ddof < 0)
    return NL_EINVAL;
  n = nl_arrayCount(a);
  if (n == 0 && nl_reduceNeedsElement(fn))
    return NL_EINVAL;
  if (nl_reduceLocates(fn)) {
    locateAll(k, a, n, (int64_t *)value);
    return NL_OK;
  }
  if (isEmpty(fn, n, ddof)) {
    setEmpty(k, fn, 1, &acc);
  } else {
    first = meanOf(fn, a->dtype);
    if (first != NULL) {
      streamInit(&st, a);
      sumStream(first, &st, n, &mean, NULL);
      finish(first, NL_RED_MEAN, n, 1, 0, &mean);
    }
    streamInit(&st, a);
    if (k->leaf != 0) {
      sumStream(k, &st, n, &acc, first != NULL ? &mean : NULL);
    } else {
      int64_t left = n, len;
      for (; left > 0; left -= len) {
        int64_t s;
        const char *p;
        len = streamRun(&st);
        if (len < GATHER)
          len = left < GATHER ? left : GATHER;
        else if (stops && len > DECIDE)
          len = DECIDE;
        p = streamTake(&st, len, &s);
        k->run(left == n, len, 1, &acc, p, s, 0, NULL);
        if (stops && decided(fn, &acc))
          break;
      }
    }
    finish(k, fn, n, 1, ddof, &acc);
  }
  memcpy(value, &acc, (size_t)sizeOf(k->result));
  return NL_OK;
}

/* ---- Along one axis ------------------------------------------------------ */

/* The pairwise sums of m sequences of n elements: element i of sequence j
   is at p + i * sn + j * sm */
static void sumStrip(const nl_ReduceKern *k, int64_t n, int64_t m,
                     void *acc, const char *p, int64_t sn, int64_t sm,
                     const void *mean) {
  if (n <= k->leaf) {
    k->run(1, n, m, acc, p, sn, sm, mean);
  } else {
    const int64_t left = leftHalf(k, n);
    Acc right[NL_RED_STRIP];
    sumStrip(k, left, m, acc, p, sn, sm, mean);
    sumStrip(k, n - left, m, right, p + left * sn, sn, sm, mean);
    addHalves(k, m, acc, right);
  }
}

/* The values of m sequences */
static void reduceStrip(const nl_ReduceKern *k, int64_t n, int64_t m,
                        void *acc, const char *p, int64_t sn, int64_t sm,
                        const void *mean) {
  if (k->leaf != 0)
    sumStrip(k, n, m, acc, p, sn, sm, mean);
  else
    k->run(1, n, m, acc, p, sn, sm, NULL);
}

/* The same, with rows == 0 one sequence after the other. mean: NULL, or m
   accumulators of the kernel first. */
static void reduceStrips(const nl_ReduceKern *k, int rows, int64_t n,
                         int64_t m, void *acc, const char *p, int64_t sn,
                         int64_t sm, const nl_ReduceKern *first,
                         const void *mean) {
  const int64_t size = sizeOf(k->result);
  const int64_t step = mean != NULL ? sizeOf(first->result) : 0;
  int64_t j;
  if (rows) {
    reduceStrip(k, n, m, acc, p, sn, sm, mean);
    return;
  }
  for (j = 0; j < m; j++)
    reduceStrip(k, n, 1, (char *)acc + j * size, p + j * sm, sn, 0,
                mean != NULL ? (const char *)mean + j * step : NULL);
}

/* The places at[j] from 1 on of the elements that the kernel k of minloc or
   maxloc selects in m sequences of elements of the dtype */
static void locateStrip(const nl_ReduceKern *k, int dtype, int64_t n,
                        int64_t m, int64_t *at, const char *p, int64_t sn,
                        int64_t sm) {
  const int64_t size = sizeOf(dtype);
  const int64_t most = m == 1 ? LOCATE : LOCATE_ROWS;
  Acc acc[NL_RED_STRIP], before[NL_RED_STRIP];
  int64_t i, j, len;
  for (i = 0; i < n; i += len) {
    len = n - i < most ? n - i : most;
    k->run(i == 0, len, m, acc, p + i * sn, sn, sm, NULL);
    for (j = 0; j < m; j++)
      if (i == 0 || memcmp((const char *)acc + j * size,
                           (const char *)before + j * size,
                           (size_t)size) != 0)
        at[j] = i;
    memcpy(before, acc, (size_t)(m * size));
  }
  for (j = 0; j < m; j++) {
    len = n - at[j] < most ? n - at[j] : most;
    at[j] += findValue(dtype, (const char *)acc + j * size,
                       p + at[j] * sn + j * sm, len, sn) + 1;
  }
}

/* The axes that stay, those longer than 1: the smallest stride of a
   first, merged where both arrays go on evenly */
typedef struct Kept {
  int32_t ndim;
  int64_t n[NL_MAXDIM], sa[NL_MAXDIM], so[NL_MAXDIM];
} Kept;

static void keptAxes(Kept *g, const nl_Array *out, const nl_Array *a,
                     int32_t axis) {
  const int64_t *shape = nl_arrayShape(a), *sa = nl_arrayStrides(a);
  const int64_t *so = nl_arrayStrides(out);
  int32_t k, j, m;
  g->ndim = 0;
  for (k = 0; k < a->ndim; k++) {
    if (k == axis || shape[k] == 1)
      continue;
    for (j = g->ndim; j > 0 && absI64(g->sa[j - 1]) > absI64(sa[k]); j--) {
      g->n[j] = g->n[j - 1];
      g->sa[j] = g->sa[j - 1];
      g->so[j] = g->so[j - 1];
    }
    g->n[j] = shape[k];
    g->sa[j] = sa[k];
    g->so[j] = so[out->ndim == a->ndim || k < axis ? k : k - 1];
    g->ndim++;
  }
  if (g->ndim == 0) {                           /* one value */
    g->n[0] = 1;
    g->sa[0] = g->so[0] = 0;
    g->ndim = 1;
  }
  for (m = 0, k = 1; k < g->ndim; k++) {
    if (g->sa[k] == g->sa[m] * g->n[m] && g->so[k] == g->so[m] * g->n[m]) {
      g->n[m] *= g->n[k];
    } else {
      m++;
      g->n[m] = g->n[k];
      g->sa[m] = g->sa[k];
      g->so[m] = g->so[k];
    }
  }
  g->ndim = m + 1;
}

/* The next index of all axes of g but the first one; from and to are the
   offsets in a and out. Returns 0 after the last one. */
static int nextPlace(const Kept *g, int64_t *idx, int64_t *from,
                     int64_t *to) {
  int32_t d;
  for (d = 1; d < g->ndim; d++) {
    if (++idx[d] < g->n[d]) {
      *from += g->sa[d];
      *to += g->so[d];
      return 1;
    }
    *from -= (g->n[d] - 1) * g->sa[d];
    *to -= (g->n[d] - 1) * g->so[d];
    idx[d] = 0;
  }
  return 0;
}

/* Reduces a into out, which share no memory: the first axis that stays in
   strips of NL_RED_STRIP sequences, the others one index after the other.
   Where the reduced axis is not the one with the smallest stride, a strip
   goes to the kernel as a whole, which reads it row by row in the order of
   the memory. */
static void walkAxis(const nl_Array *out, const nl_Array *a, int32_t axis,
                     const nl_ReduceKern *k, int fn, int64_t ddof) {
  const nl_ReduceKern *first = meanOf(fn, a->dtype);
  const nl_IterRunFn store = nl_kernConvert[k->result][out->dtype];
  const int64_t n = nl_arrayShape(a)[axis], sn = nl_arrayStrides(a)[axis];
  const int64_t size = sizeOf(k->result);
  int64_t idx[NL_MAXDIM] = {0}, from = 0, to = 0, j, m;
  Kept g;
  int rows;
  keptAxes(&g, out, a, axis);
  rows = absI64(g.sa[0]) < absI64(sn) || n < SHORT_AXIS;
  do {
    for (j = 0; j < g.n[0]; j += m) {
      nl_ConvCtx none = {NULL};
      Acc acc[NL_RED_STRIP], mean[NL_RED_STRIP];
      char *p[2];
      int64_t s[2];
      m = g.n[0] - j < NL_RED_STRIP ? g.n[0] - j : NL_RED_STRIP;
      if (nl_reduceLocates(fn)) {
        const char *q = nl_arrayData(a) + from + j * g.sa[0];
        const int64_t each = rows ? m : 1;
        int64_t i;
        for (i = 0; i < m; i += each)
          locateStrip(k, a->dtype, n, each, (int64_t *)acc + i,
                      q + i * g.sa[0], sn, g.sa[0]);
      } else if (isEmpty(fn, n, ddof)) {
        setEmpty(k, fn, m, acc);
      } else {
        const char *q = nl_arrayData(a) + from + j * g.sa[0];
        if (first != NULL) {
          reduceStrips(first, rows, n, m, mean, q, sn, g.sa[0], NULL, NULL);
          finish(first, NL_RED_MEAN, n, m, 0, mean);
        }
        reduceStrips(k, rows, n, m, acc, q, sn, g.sa[0], first,
                     first != NULL ? mean : NULL);
        finish(k, fn, n, m, ddof, acc);
      }
      p[0] = nl_arrayData(out) + to + j * g.so[0];
      p[1] = (char *)acc;
      s[0] = g.so[0];
      s[1] = size;
      store(&none, m, p, s);                    /* same_kind refuses no
                                                   value */
    }
  } while (nextPlace(&g, idx, &from, &to));
}

/* Whether out has the shape of a without axis, or with length 1 there */
static int fits(const nl_Array *out, const nl_Array *a, int32_t axis) {
  const int64_t *so = nl_arrayShape(out), *sa = nl_arrayShape(a);
  int32_t k;
  if (out->ndim == a->ndim) {
    for (k = 0; k < a->ndim; k++)
      if (so[k] != (k == axis ? 1 : sa[k]))
        return 0;
    return 1;
  }
  if (out->ndim != a->ndim - 1)
    return 0;
  for (k = 0; k < out->ndim; k++)
    if (so[k] != sa[k < axis ? k : k + 1])
      return 0;
  return 1;
}

/* Copies the temporary array temp into out, which has its shape and dtype,
   and releases temp. Returns NL_OK: temp shares nothing, so no memory is
   needed. */
static int copyBack(const nl_Array *out, nl_Array *temp) {
  nl_ConvCtx none = {NULL};
  const nl_Array *from = temp;
  nl_Iter it;
  const int rc = nl_iterInit(&it, out, 1, &from, 0, NULL);
  if (rc == NL_OK) {
    nl_iterRuns(&it, nl_kernConvert[out->dtype][out->dtype], &none);
    nl_iterFree(&it);
  }
  nl_arrayRelease(temp);
  return rc;
}

int nl_reduceAxis(const nl_Array *out, const nl_Array *a, int32_t axis,
                  int fn, const nl_ReduceOpts *opts,
                  const nl_LowMemory *lowMemory) {
  const nl_ReduceKern *k = kernelOf(fn, a);
  const int64_t ddof = ddofOf(opts);
  nl_ArrayStore store;
  int rc;
  if (k == NULL || axis < 0 || axis >= a->ndim || out == NULL
      || out->buffer == NULL || nl_arrayReadOnly(out)
      || !nl_dtypeSameKind(k->result, out->dtype) || ddof < 0)
    return NL_EINVAL;
  if (!fits(out, a, axis))
    return NL_ESHAPE;
  if (nl_arrayShape(a)[axis] == 0 && nl_reduceNeedsElement(fn))
    return NL_EINVAL;
  if (nl_arrayCount(out) == 0)
    return NL_OK;
  if (nl_iterOverlap(out, a) == NL_OVERLAP_NO) {
    walkAxis(out, a, axis, k, fn, ddof);
    return NL_OK;
  }
  rc = nl_arrayNew(&store.a, out->dtype, out->ndim, nl_arrayShape(out), 0,
                   lowMemory);
  if (rc != NL_OK)
    return rc;
  walkAxis(&store.a, a, axis, k, fn, ddof);
  return copyBack(out, &store.a);
}

/* ---- Cumulative functions ------------------------------------------------ */

/* The rows or elements of one call, in any result dtype */
typedef union CumPiece {
  unsigned char bytes[CUM_PIECE * sizeof(nl_Complex)];
  Acc acc;
} CumPiece;

/* m <= CUM_PIECE sequences of n elements at once, row by row: element i of
   sequence j is at p + i * sn + j * sm, its value goes to q + i * tn + j *
   tm in the dtype to. A row is the one before and the elements of this row;
   if to is another dtype than that of the values, they stay in a buffer. */
static void cumRows(const nl_CumKern *k, int dtype, int to, int64_t n,
                    int64_t m, char *q, int64_t tn, int64_t tm,
                    const char *p, int64_t sn, int64_t sm) {
  const nl_IterRunFn step = nl_kernBinary[k->row][k->result][dtype];
  const nl_IterRunFn store = nl_kernConvert[k->result][to];
  const int direct = to == k->result;
  nl_ConvCtx none = {NULL};
  CumPiece held;
  int64_t i;
  for (i = 0; i < n; i++) {
    char *ops[3];
    int64_t s[3];
    ops[0] = direct ? q + i * tn : (char *)held.bytes;
    ops[1] = direct && i > 0 ? ops[0] - tn : ops[0];
    ops[2] = (char *)(uintptr_t)(p + i * sn);   /* only read */
    s[0] = s[1] = direct ? tm : sizeOf(k->result);
    s[2] = sm;
    if (i == 0) {
      ops[1] = ops[2];
      s[1] = s[2];
      nl_kernConvert[dtype][k->result](&none, m, ops, s);
    } else {
      step(NULL, m, ops, s);
    }
    if (!direct) {
      ops[1] = ops[0];
      s[1] = s[0];
      ops[0] = q + i * tn;
      s[0] = tm;
      store(&none, m, ops, s);
    }
  }
}

/* One sequence of n elements in pieces */
static void cumOne(const nl_CumKern *k, int to, int64_t n, char *q,
                   int64_t tn, const char *p, int64_t sn) {
  const nl_IterRunFn store = nl_kernConvert[k->result][to];
  nl_ConvCtx none = {NULL};
  CumPiece held;
  Acc acc;
  int64_t i, len;
  for (i = 0; i < n; i += len) {
    char *ops[2];
    int64_t s[2];
    len = n - i < CUM_PIECE ? n - i : CUM_PIECE;
    k->run(i == 0, len, &acc, held.bytes, p + i * sn, sn);
    ops[0] = q + i * tn;
    ops[1] = (char *)held.bytes;
    s[0] = tn;
    s[1] = sizeOf(k->result);
    store(&none, len, ops, s);
  }
}

/* The values of a into out, which shares no memory with a or is the same
   view: then every element is read before its place is written. As in
   walkAxis the rows are taken whole where the axis is not the one with the
   smallest stride. */
static void walkCum(const nl_Array *out, const nl_Array *a, int32_t axis,
                    const nl_CumKern *k) {
  const int64_t n = nl_arrayShape(a)[axis];
  const int64_t sn = nl_arrayStrides(a)[axis];
  const int64_t tn = nl_arrayStrides(out)[axis];
  int64_t idx[NL_MAXDIM] = {0}, from = 0, to = 0, j, m;
  Kept g;
  int rows;
  keptAxes(&g, out, a, axis);
  rows = g.n[0] >= CUM_ROWS
    && (absI64(g.sa[0]) < absI64(sn) || n < SHORT_AXIS);
  do {
    for (j = 0; j < g.n[0]; j += m) {
      const char *p = nl_arrayData(a) + from + j * g.sa[0];
      char *q = nl_arrayData(out) + to + j * g.so[0];
      m = !rows ? 1 : g.n[0] - j < CUM_PIECE ? g.n[0] - j : CUM_PIECE;
      if (rows)
        cumRows(k, a->dtype, out->dtype, n, m, q, tn, g.so[0], p, sn,
                g.sa[0]);
      else
        cumOne(k, out->dtype, n, q, tn, p, sn);
    }
  } while (nextPlace(&g, idx, &from, &to));
}

/* Whether the places of a and out, which have the same shape, are the same
   element by element */
static int sameView(const nl_Array *out, const nl_Array *a) {
  int32_t k;
  if (nl_arrayData(out) != nl_arrayData(a)
      || sizeOf(out->dtype) != sizeOf(a->dtype))
    return 0;
  for (k = 0; k < a->ndim; k++)
    if (nl_arrayShape(a)[k] > 1
        && nl_arrayStrides(out)[k] != nl_arrayStrides(a)[k])
      return 0;
  return 1;
}

int nl_cumulate(const nl_Array *out, const nl_Array *a, int32_t axis, int fn,
                const nl_LowMemory *lowMemory) {
  const nl_CumKern *k;
  nl_ArrayStore store;
  int32_t d;
  int rc;
  if (fn < 0 || fn >= NL_NCUM || a == NULL || a->buffer == NULL || axis < 0
      || axis >= a->ndim || out == NULL || out->buffer == NULL
      || nl_arrayReadOnly(out))
    return NL_EINVAL;
  k = &nl_kernCum[fn][a->dtype];
  if (k->run == NULL || !nl_dtypeSameKind(k->result, out->dtype))
    return NL_EINVAL;
  if (out->ndim != a->ndim)
    return NL_ESHAPE;
  for (d = 0; d < a->ndim; d++)
    if (nl_arrayShape(out)[d] != nl_arrayShape(a)[d])
      return NL_ESHAPE;
  if (nl_arrayCount(a) == 0)
    return NL_OK;
  if (sameView(out, a) || nl_iterOverlap(out, a) == NL_OVERLAP_NO) {
    walkCum(out, a, axis, k);
    return NL_OK;
  }
  rc = nl_arrayNew(&store.a, out->dtype, out->ndim, nl_arrayShape(out), 0,
                   lowMemory);
  if (rc != NL_OK)
    return rc;
  walkCum(&store.a, a, axis, k);
  return copyBack(out, &store.a);
}
