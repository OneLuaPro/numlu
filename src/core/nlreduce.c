/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlreduce.c - the walk of the reductions over a whole array and along one
** axis (tasks red-sum, red-minmax, red-var and red-loc), and that of the
** cumulative functions (task red-cum; design section 11, #26, #61, #94, #139,
** #149, #196, #277, #278, #279, #280, #281, #282). Tested by
** test_core_reduce.c against references written another way.
**
** With {nan} or {mask} (task red-options) the walk is another one, which
** takes pieces of at most GATHER elements of a sequence and looks at each
** element first; without them nothing is looked at.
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

/* An array of up to so many bytes stays in the cache: along an axis it is
   reduced in strips of NL_RED_NEAR sequences, whose accumulators are in the
   first cache. Every strip of a larger array reads from the memory again,
   with a jump from row to row, so there the strips are as wide as the
   kernels take them. */
#define NEAR_BYTES (1024 * 1024)

/* The bytes on the stack for the accumulators of a strip. WORK_FAR is enough
   for NL_RED_STRIP sequences of a million float64 elements; the strips of
   longer ones, and of many complex arrays, are narrower. */
#define WORK_NEAR (16 * 1024)
#define WORK_FAR (128 * 1024)

/* So many sequences at once the walk that leaves elements out brings
   together from rows, each in a piece of GATHER elements: the pieces stay
   in the first cache */
#define PICK_STRIP 16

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
   and std also that of too few, for min and max of float64 that of none
   left */
static void setEmpty(const nl_ReduceKern *k, int fn, int64_t m, void *acc) {
  const double d = fn == NL_RED_MEAN || fn == NL_RED_VAR || fn == NL_RED_STD
    || fn == NL_RED_MIN || fn == NL_RED_MAX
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
   and the position in them. With a mask its elements go along. */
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
  const char *mask;               /* its first element, or NULL */
  int64_t sq[NL_MAXDIM];          /* its strides, 0 without one */
  int64_t maskBase;
  const char *q;                  /* the mask of the elements taken last, */
  int64_t t;                      /* and its stride */
  uint8_t maskGathered[GATHER];
} Stream;

/* mask: of the shape of a, or NULL */
static void streamInit(Stream *st, const nl_Array *a, const nl_Array *mask) {
  const int64_t *shape = nl_arrayShape(a), *strides = nl_arrayStrides(a);
  const int64_t *sq = mask != NULL ? nl_arrayStrides(mask) : NULL;
  int32_t k, j, m;
  st->mask = mask != NULL ? nl_arrayData(mask) : NULL;
  st->maskBase = 0;
  st->q = NULL;
  st->t = 0;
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
      st->sq[j] = st->sq[j - 1];
      st->order[j] = st->order[j - 1];
    }
    st->n[j] = shape[k];
    st->s[j] = strides[k];
    st->sq[j] = sq != NULL ? sq[k] : 0;
    st->order[j] = k;
    st->ndim++;
  }
  st->nlong = st->ndim;
  if (st->ndim == 0) {                          /* one element */
    st->n[0] = 1;
    st->s[0] = st->size;
    st->sq[0] = 0;
    st->ndim = 1;
  }
  for (m = 0, k = 1; k < st->ndim; k++) {
    if (st->s[k] == st->s[m] * st->n[m]
        && st->sq[k] == st->sq[m] * st->n[m]) {
      st->n[m] *= st->n[k];
    } else {
      m++;
      st->n[m] = st->n[k];
      st->s[m] = st->s[k];
      st->sq[m] = st->sq[k];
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
      st->maskBase += st->sq[k];
      return;
    }
    st->base -= (st->n[k] - 1) * st->s[k];
    st->maskBase -= (st->n[k] - 1) * st->sq[k];
    st->idx[k] = 0;
  }
}

/* The next n elements: their address, and their stride in *s. They come
   from the array itself if one run holds them, otherwise (n <= GATHER)
   together from st->gathered. Their mask is at st->q with the stride
   st->t. */
static const char *streamTake(Stream *st, int64_t n, int64_t *s) {
  const char *at = st->first + st->base + st->idx[0] * st->s[0];
  int64_t done, len;
  if (n <= streamRun(st)) {
    if (st->mask != NULL) {
      st->q = st->mask + st->maskBase + st->idx[0] * st->sq[0];
      st->t = st->sq[0];
    }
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
    if (st->mask != NULL) {
      p[0] = (char *)st->maskGathered + done;
      p[1] = (char *)(uintptr_t)(st->mask + st->maskBase
                                 + st->idx[0] * st->sq[0]);
      t[0] = 1;
      t[1] = st->sq[0];
      nl_kernConvert[NL_BOOL][NL_BOOL](&none, len, p, t);
      st->q = (const char *)st->maskGathered;
      st->t = 1;
    }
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

/* The same among the elements that the mask at q (stride t) selects; q is
   NULL if all are */
static int64_t findSelected(int dtype, const void *value, const char *p,
                            int64_t n, int64_t s, const char *q, int64_t t) {
  int64_t i = 0;
  for (;;) {
    i += findValue(dtype, value, p + i * s, n - i, s);
    if (i >= n || q == NULL || q[i * t] != 0)
      return i;
    if (++i == n)
      return n;
  }
}

/* The place in column order, from 0 on, of the first element in this order
   that has the value acc and is selected by the mask (or NULL), if that is
   not the one at place best. The axes are walked in the order of the memory
   (st->order), each run only as far as its places come before the best one
   so far. */
static int64_t findEarlier(const Stream *st, const nl_Array *a,
                           const nl_Array *mask, const Acc *acc,
                           int64_t best) {
  const int64_t *shape = nl_arrayShape(a), *strides = nl_arrayStrides(a);
  int64_t n[NL_MAXDIM], s[NL_MAXDIM], step[NL_MAXDIM], idx[NL_MAXDIM] = {0};
  int64_t t[NL_MAXDIM], from = 0, maskFrom = 0, place = 0;
  int32_t q, k;
  for (q = 0; q < st->nlong; q++) {
    n[q] = shape[st->order[q]];
    s[q] = strides[st->order[q]];
    t[q] = mask != NULL ? nl_arrayStrides(mask)[st->order[q]] : 0;
    step[q] = 1;                                /* between two places */
    for (k = 0; k < st->order[q]; k++)
      step[q] *= shape[k];
  }
  for (;;) {
    if (place < best) {
      const int64_t before = (best - place - 1) / step[0] + 1;
      const int64_t m = before < n[0] ? before : n[0];
      const int64_t i = findSelected(a->dtype, acc, st->first + from, m,
                                     s[0], mask != NULL
                                     ? st->mask + maskFrom : NULL, t[0]);
      if (i < m)
        best = place + i * step[0];
    }
    for (q = 1; q < st->nlong; q++) {
      if (++idx[q] < n[q]) {
        from += s[q];
        maskFrom += t[q];
        place += step[q];
        break;
      }
      from -= (n[q] - 1) * s[q];
      maskFrom -= (n[q] - 1) * t[q];
      place -= (n[q] - 1) * step[q];
      idx[q] = 0;
    }
    if (q >= st->nlong)
      return best;
  }
}

/* The index from 1 on, in every axis, of the first element in column order
   that has the value acc and is selected by the mask (or NULL); at is the
   place of the first one in the order of the stream st. If that is not
   column order, a second pass looks for an earlier one. */
static void indexOf(const Stream *st, const nl_Array *a,
                    const nl_Array *mask, const Acc *acc, int64_t at,
                    int64_t *index) {
  const int64_t *shape = nl_arrayShape(a);
  int64_t place = 0, step;
  int32_t q, d;
  int ordered = 1;
  for (q = 0; q < st->nlong; q++) {             /* from the order of the
                                                   memory to column order */
    for (step = 1, d = 0; d < st->order[q]; d++)
      step *= shape[d];
    place += at % shape[st->order[q]] * step;
    at /= shape[st->order[q]];
    if (q > 0 && st->order[q] < st->order[q - 1])
      ordered = 0;
  }
  if (!ordered)
    place = findEarlier(st, a, mask, acc, place);
  for (q = 0; q < a->ndim; q++) {
    index[q] = place % shape[q] + 1;
    place /= shape[q];
  }
}

/* The index from 1 on, in every axis, of the element that minloc or maxloc
   selects with the kernel k among the n >= 1 elements of a. One pass
   remembers the elements after which the value changed last; they hold the
   first element with this value in the order of the memory. */
static void locateAll(const nl_ReduceKern *k, const nl_Array *a, int64_t n,
                      int64_t *index) {
  const size_t size = (size_t)sizeOf(a->dtype);
  const char *hit = NULL;         /* where to search, NULL: found */
  int64_t hitLen = 0, hitStride = 0, at = 0, done, len;
  Stream st;
  Acc acc, before;
  streamInit(&st, a, NULL);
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
  indexOf(&st, a, NULL, &acc, at, index);
}

/* ---- Some of the elements ------------------------------------------------ */

/* A reduction that leaves elements out. The elements come in pieces of at
   most GATHER from a feed; for each piece chosen() says which ones take
   part. A sum puts 0 in the place of the others, so its blocks and splits
   are those of all elements (the bits of np.nansum); every other function
   gets the chosen ones moved together, as if the others were not there. */
typedef struct Pick {
  const nl_ReduceKern *k;
  const nl_ReduceKern *first;     /* meanOf */
  int fn;
  int dtype;                      /* of the elements */
  int64_t ddof;
  const nl_Array *mask;           /* of the shape of the array, or NULL */
  nl_IterRunFn isNan;             /* NULL: NaN takes part */
  int looks;                      /* 0: every element takes part */
  int noValue;                    /* 1: no value if none is left, and no
                                     NaN either (min and max but for
                                     float64) */
} Pick;

/* Reads opts for the array a, which has the kernel k: NL_OK, or NL_EINVAL
   and NL_ESHAPE for a mask that is not one of a */
static int pickInit(Pick *c, const nl_ReduceKern *k, const nl_Array *a,
                    int fn, const nl_ReduceOpts *opts) {
  const nl_Array *mask = opts != NULL ? opts->mask : NULL;
  const int kind = nl_dtype(a->dtype)->kind;
  if (mask != NULL) {
    if (mask->buffer == NULL || mask->dtype != NL_BOOL)
      return NL_EINVAL;
    if (mask->ndim != a->ndim
        || memcmp(nl_arrayShape(mask), nl_arrayShape(a),
                  (size_t)a->ndim * sizeof(int64_t)) != 0)
      return NL_ESHAPE;
  }
  c->k = k;
  c->first = meanOf(fn, a->dtype);
  c->fn = fn;
  c->dtype = a->dtype;
  c->ddof = ddofOf(opts);
  c->mask = mask;
  c->isNan = opts != NULL && opts->omitNan
    && (kind == NL_KIND_FLOAT || kind == NL_KIND_COMPLEX)
    ? nl_kernUnary[NL_UN_ISNAN][a->dtype] : NULL;
  c->looks = mask != NULL || c->isNan != NULL;
  c->noValue = (fn == NL_RED_MIN || fn == NL_RED_MAX)
    && a->dtype != NL_FLOAT64;
  return NL_OK;
}

/* Where the elements come from: all of an array as one sequence (st), or m
   <= PICK_STRIP sequences along an axis, element i of sequence j at p + i *
   sn + j * sm and its mask at q + i * tn + j * tm. After feedTake the piece
   taken last is at x + i * s + j * step, its mask at y + i * t + j * turn
   (y NULL without one). */
typedef struct Feed {
  Stream *st;                     /* NULL: along an axis */
  const char *p, *q;
  int64_t sn, sm, tn, tm;
  int64_t done;                   /* elements taken of each sequence */
  const char *x, *y;
  int64_t s, step, t, turn;
  Elem held[PICK_STRIP * GATHER]; /* rows turned into sequences */
  uint8_t heldMask[PICK_STRIP * GATHER];
} Feed;

/* Copies m sequences of n <= GATHER elements, which lie in rows, so that
   each one is contiguous and the next one begins GATHER elements on */
static void turnRows(int dtype, int64_t n, int64_t m, void *to,
                     const char *from, int64_t sn, int64_t sm) {
  const int64_t size = sizeOf(dtype);
  nl_ConvCtx none = {NULL};
  int64_t i;
  for (i = 0; i < n; i++) {
    char *p[2];
    int64_t s[2];
    p[0] = (char *)to + i * size;
    p[1] = (char *)(uintptr_t)(from + i * sn);  /* only read */
    s[0] = GATHER * size;
    s[1] = sm;
    nl_kernConvert[dtype][dtype](&none, m, p, s);
  }
}

/* The next n <= GATHER elements of each of the m sequences */
static void feedTake(Feed *f, int dtype, int64_t n, int64_t m) {
  const char *p, *q;
  f->step = f->turn = 0;
  if (f->st != NULL) {
    f->x = streamTake(f->st, n, &f->s);
    f->y = f->st->q;
    f->t = f->st->t;
    return;
  }
  p = f->p + f->done * f->sn;
  q = f->q != NULL ? f->q + f->done * f->tn : NULL;
  f->done += n;
  f->x = p;
  f->y = q;
  f->s = f->sn;
  f->t = f->tn;
  if (m == 1)
    return;
  turnRows(dtype, n, m, f->held, p, f->sn, f->sm);
  f->x = (const char *)f->held;
  f->s = sizeOf(dtype);
  f->step = GATHER * f->s;
  if (q != NULL) {
    turnRows(NL_BOOL, n, m, f->heldMask, q, f->tn, f->tm);
    f->y = (const char *)f->heldMask;
    f->t = 1;
    f->turn = GATHER;
  }
}

/* Sets sel[i] to 1 for each of the n elements of sequence j of the piece
   that takes part, to 0 for the others, and returns the number of ones */
static int64_t chosen(const Pick *c, const Feed *f, int64_t j, int64_t n,
                      uint8_t *sel) {
  const uint8_t *y = f->y != NULL
    ? (const uint8_t *)f->y + j * f->turn : NULL;
  const int64_t t = f->t;
  int64_t i, count = 0;
  if (c->isNan != NULL) {
    char *p[2];
    int64_t s[2];
    p[0] = (char *)sel;
    p[1] = (char *)(uintptr_t)(f->x + j * f->step);     /* only read */
    s[0] = 1;
    s[1] = f->s;
    c->isNan(NULL, n, p, s);
    if (y != NULL)
      for (i = 0; i < n; i++)
        sel[i] = (uint8_t)((sel[i] == 0) & (y[i * t] != 0));
    else
      for (i = 0; i < n; i++)
        sel[i] = sel[i] == 0;
  } else {
    for (i = 0; i < n; i++)
      sel[i] = y[i * t] != 0;
  }
  for (i = 0; i < n; i++)
    count += sel[i];
  return count;
}

/* The loop of packed for elements of size bytes: every element is written,
   and the next one over it if it does not take part */
#define PACK(size) \
  for (i = 0; i < n; i++) { \
    memcpy(to + k * (size), p + i * s, (size)); \
    k += sel[i]; \
  } \
  break

/* Moves the elements with sel[i] == 1 of the n at p together to to */
static void packed(int64_t size, char *to, const char *p, int64_t n,
                   int64_t s, const uint8_t *sel) {
  int64_t i, k = 0;
  switch (size) {
    case 1: PACK(1);
    case 2: PACK(2);
    case 4: PACK(4);
    case 8: PACK(8);
    default: PACK(16);
  }
}

#undef PACK

/* One leaf of a pairwise sum: the n elements at p, of which count with
   sel[i] == 1 take part, into acc, with the kernel k (c->k or c->first) */
static void sumChosen(const Pick *c, const nl_ReduceKern *k, int64_t n,
                      const char *p, int64_t s, const uint8_t *sel,
                      int64_t count, void *acc, const void *mean) {
  Elem held[GATHER];
  char *ops[4];
  int64_t t[4], i;
  if (count == n) {
    k->run(1, n, 1, acc, p, s, 0, mean);
  } else if (mean == NULL) {
    const Elem zero = {{0}};
    ops[0] = (char *)held;
    ops[1] = (char *)(uintptr_t)sel;            /* only read, as the next
                                                   two */
    ops[2] = (char *)(uintptr_t)p;
    ops[3] = (char *)(uintptr_t)&zero;
    t[0] = sizeOf(c->dtype);
    t[1] = 1;
    t[2] = s;
    t[3] = 0;
    nl_kernWhere[c->dtype][c->dtype](NULL, n, ops, t);
    k->run(1, n, 1, acc, (const char *)held, t[0], 0, NULL);
  } else {                                      /* var and std: the squared
                                                   distances, 0 for the
                                                   others */
    const int to = c->first->result;
    double square[GATHER];
    nl_ConvCtx none = {NULL};
    ops[0] = (char *)held;
    ops[1] = (char *)(uintptr_t)p;
    t[0] = sizeOf(to);
    t[1] = s;
    nl_kernConvert[c->dtype][to](&none, n, ops, t);
    if (to == NL_FLOAT64) {
      const double *x = (const double *)(const void *)held;
      const double m = *(const double *)mean;
      for (i = 0; i < n; i++) {
        const double d = x[i] - m;
        square[i] = sel[i] ? d * d : 0.0;
      }
    } else {
      const nl_Complex *x = (const nl_Complex *)(const void *)held;
      const nl_Complex m = *(const nl_Complex *)mean;
      for (i = 0; i < n; i++) {
        const double re = x[i].re - m.re, im = x[i].im - m.im;
        square[i] = sel[i] ? re * re + im * im : 0.0;
      }
    }
    nl_kernReduce[NL_RED_SUM][NL_FLOAT64].run(1, n, 1, acc,
                                              (const char *)square,
                                              (int64_t)sizeof square[0], 0,
                                              NULL);
  }
}

/* The pairwise sums of the next n elements of m sequences; count[j] goes
   up by the number that take part (NULL: not counted). mean: NULL, or m
   accumulators of c->first. */
static void sumFeed(const Pick *c, const nl_ReduceKern *k, Feed *f,
                    int64_t n, int64_t m, void *acc, const void *mean,
                    int64_t *count) {
  if (n <= k->leaf) {
    const int64_t size = sizeOf(k->result);
    const int64_t step = mean != NULL ? sizeOf(c->first->result) : 0;
    int64_t j;
    feedTake(f, c->dtype, n, m);
    for (j = 0; j < m; j++) {
      uint8_t sel[GATHER];
      const int64_t some = chosen(c, f, j, n, sel);
      if (count != NULL)
        count[j] += some;
      sumChosen(c, k, n, f->x + j * f->step, f->s, sel, some,
                (char *)acc + j * size,
                mean != NULL ? (const char *)mean + j * step : NULL);
    }
  } else {
    const int64_t left = leftHalf(k, n);
    Acc right[PICK_STRIP];
    sumFeed(c, k, f, left, m, acc, mean, count);
    sumFeed(c, k, f, n - left, m, right, mean, count);
    addHalves(k, m, acc, right);
  }
}

/* The other functions: folds the n elements of m sequences. at: NULL, or for
   minloc and maxloc the places from 0 on of the first elements with the
   value, -1 where none takes part. */
static void foldFeed(const Pick *c, Feed *f, int64_t n, int64_t m, Acc *acc,
                     int64_t *count, int64_t *at) {
  const int64_t size = sizeOf(c->dtype);
  const int64_t each = at != NULL ? size : sizeOf(c->k->result);
  int64_t done, len, j;
  for (j = 0; at != NULL && j < m; j++)
    at[j] = -1;
  for (done = 0; done < n; done += len) {
    len = n - done < GATHER ? n - done : GATHER;
    feedTake(f, c->dtype, len, m);
    for (j = 0; j < m; j++) {
      const char *p = f->x + j * f->step;
      char *value = (char *)acc + j * each;
      const int first = count[j] == 0;
      uint8_t sel[GATHER];
      Acc before;
      const int64_t some = chosen(c, f, j, len, sel);
      if (some == 0)
        continue;
      if (!first)
        memcpy(&before, value, (size_t)each);
      if (some == len) {
        c->k->run(first, len, 1, value, p, f->s, 0, NULL);
      } else {
        Elem held[GATHER];
        packed(size, (char *)held, p, len, f->s, sel);
        c->k->run(first, some, 1, value, (const char *)held, size, 0, NULL);
      }
      count[j] += some;
      if (at != NULL && (first || memcmp(&before, value, (size_t)each) != 0))
        at[j] = done + findSelected(c->dtype, value, p, len, f->s,
                                    (const char *)sel, 1);
    }
    if (m == 1 && count[0] > 0 && decided(c->fn, acc))
      return;
  }
}

/* The values of m sequences of n elements in acc, which has the alignment of
   an Acc; for minloc and maxloc their places in at. a is the array that the
   stream of the feed goes over. Returns 1, or 0 if there is a sequence of
   which no element takes part. */
static int reduceFeed(const Pick *c, Feed *f, const nl_Array *a, int64_t n,
                      int64_t m, Acc *acc, int64_t *at) {
  const nl_ReduceKern *k = c->k;
  const int64_t size = sizeOf(k->result);
  int64_t count[PICK_STRIP] = {0}, j;
  int all = 1;
  if (k->leaf == 0) {
    foldFeed(c, f, n, m, acc, count, at);
  } else if (c->first == NULL) {
    sumFeed(c, k, f, n, m, acc, NULL, count);
  } else {
    const int64_t step = sizeOf(c->first->result);
    Acc mean[PICK_STRIP];
    sumFeed(c, c->first, f, n, m, mean, NULL, count);
    for (j = 0; j < m; j++)
      if (count[j] > 0)
        finish(c->first, NL_RED_MEAN, count[j], 1, 0,
               (char *)mean + j * step);
    if (f->st != NULL)
      streamInit(f->st, a, c->mask);
    f->done = 0;
    sumFeed(c, k, f, n, m, acc, mean, NULL);
  }
  for (j = 0; j < m; j++) {
    char *value = (char *)acc + j * size;
    if (count[j] == 0)
      all = 0;
    if (at != NULL)
      continue;
    if (!isEmpty(c->fn, count[j], c->ddof))
      finish(k, c->fn, count[j], 1, c->ddof, value);
    else if (!c->noValue)
      setEmpty(k, c->fn, 1, value);
  }
  return all;
}

/* nl_reduceAll for the n >= 1 elements of a of which some may be left
   out */
static int pickAll(const Pick *c, const nl_Array *a, int64_t n,
                   void *value) {
  const int locates = nl_reduceLocates(c->fn);
  Stream st;
  Feed f;
  Acc acc;
  int64_t at;
  int32_t k;
  int some;
  streamInit(&st, a, c->mask);
  f.st = &st;
  some = reduceFeed(c, &f, a, n, 1, &acc, locates ? &at : NULL);
  if (locates && some) {
    indexOf(&st, a, c->mask, &acc, at, (int64_t *)value);
  } else if (locates) {
    for (k = 0; k < a->ndim; k++)
      ((int64_t *)value)[k] = 0;
  } else if (!some && c->noValue) {
    return NL_ENOVALUE;
  } else {
    memcpy(value, &acc, (size_t)sizeOf(c->k->result));
  }
  return NL_OK;
}

int nl_reduceAll(const nl_Array *a, int fn, const nl_ReduceOpts *opts,
                 void *value) {
  const int stops = fn == NL_RED_ALL || fn == NL_RED_ANY;
  const nl_ReduceKern *k = kernelOf(fn, a), *first;
  const int64_t ddof = ddofOf(opts);
  Stream st;
  Pick pick;
  Acc acc, mean;
  int64_t n;
  int rc;
  if (k == NULL || value == NULL || ddof < 0)
    return NL_EINVAL;
  rc = pickInit(&pick, k, a, fn, opts);
  if (rc != NL_OK)
    return rc;
  n = nl_arrayCount(a);
  if (n == 0 && nl_reduceNeedsElement(fn))
    return NL_EINVAL;
  if (n > 0 && pick.looks)
    return pickAll(&pick, a, n, value);
  if (nl_reduceLocates(fn)) {
    locateAll(k, a, n, (int64_t *)value);
    return NL_OK;
  }
  if (isEmpty(fn, n, ddof)) {
    setEmpty(k, fn, 1, &acc);
  } else {
    first = meanOf(fn, a->dtype);
    if (first != NULL) {
      streamInit(&st, a, NULL);
      sumStream(first, &st, n, &mean, NULL);
      finish(first, NL_RED_MEAN, n, 1, 0, &mean);
    }
    streamInit(&st, a, NULL);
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

/* How often a pairwise sum of n elements is halved, at most */
static int64_t levelsOf(const nl_ReduceKern *k, int64_t n) {
  int64_t levels = 0;
  for (; k->leaf != 0 && n > k->leaf; n -= leftHalf(k, n))
    levels++;
  return levels;
}

/* The pairwise sums of m sequences of n elements: element i of sequence j
   is at p + i * sn + j * sm. work has room for m accumulators on each of
   levelsOf(k, n) levels: those of the right halves. */
static void sumStrip(const nl_ReduceKern *k, int64_t n, int64_t m,
                     void *acc, const char *p, int64_t sn, int64_t sm,
                     const void *mean, char *work) {
  if (n <= k->leaf) {
    k->run(1, n, m, acc, p, sn, sm, mean);
  } else {
    const int64_t left = leftHalf(k, n);
    char *rest = work + m * sizeOf(k->result);
    sumStrip(k, left, m, acc, p, sn, sm, mean, rest);
    sumStrip(k, n - left, m, work, p + left * sn, sn, sm, mean, rest);
    addHalves(k, m, acc, work);
  }
}

/* The values of m sequences */
static void reduceStrip(const nl_ReduceKern *k, int64_t n, int64_t m,
                        void *acc, const char *p, int64_t sn, int64_t sm,
                        const void *mean, char *work) {
  if (k->leaf != 0)
    sumStrip(k, n, m, acc, p, sn, sm, mean, work);
  else
    k->run(1, n, m, acc, p, sn, sm, NULL);
}

/* The same, with rows == 0 one sequence after the other. mean: NULL, or m
   accumulators of the kernel first. */
static void reduceStrips(const nl_ReduceKern *k, int rows, int64_t n,
                         int64_t m, void *acc, const char *p, int64_t sn,
                         int64_t sm, const nl_ReduceKern *first,
                         const void *mean, char *work) {
  const int64_t size = sizeOf(k->result);
  const int64_t step = mean != NULL ? sizeOf(first->result) : 0;
  int64_t j;
  if (rows) {
    reduceStrip(k, n, m, acc, p, sn, sm, mean, work);
    return;
  }
  for (j = 0; j < m; j++)
    reduceStrip(k, n, 1, (char *)acc + j * size, p + j * sm, sn, 0,
                mean != NULL ? (const char *)mean + j * step : NULL, work);
}

/* The places at[j] from 1 on of the elements that the kernel k of minloc or
   maxloc selects in m sequences of elements of the dtype; acc and before
   have room for m elements each */
static void locateStrip(const nl_ReduceKern *k, int dtype, int64_t n,
                        int64_t m, int64_t *at, const char *p, int64_t sn,
                        int64_t sm, char *acc, char *before) {
  const int64_t size = sizeOf(dtype);
  const int64_t most = m == 1 ? LOCATE : LOCATE_ROWS;
  int64_t i, j, len;
  for (i = 0; i < n; i += len) {
    len = n - i < most ? n - i : most;
    k->run(i == 0, len, m, acc, p + i * sn, sn, sm, NULL);
    for (j = 0; j < m; j++)
      if (i == 0 || memcmp(acc + j * size, before + j * size,
                           (size_t)size) != 0)
        at[j] = i;
    memcpy(before, acc, (size_t)(m * size));
  }
  for (j = 0; j < m; j++) {
    len = n - at[j] < most ? n - at[j] : most;
    at[j] += findValue(dtype, acc + j * size,
                       p + at[j] * sn + j * sm, len, sn) + 1;
  }
}

/* The axes that stay, those longer than 1: the smallest stride of a
   first, merged where all arrays go on evenly; and the place in them */
typedef struct Kept {
  int32_t ndim;
  int64_t n[NL_MAXDIM], sa[NL_MAXDIM], so[NL_MAXDIM];
  int64_t sq[NL_MAXDIM];          /* of the mask, 0 without one */
  int64_t idx[NL_MAXDIM];         /* of all axes but the first one, */
  int64_t from, to, at;           /* its offset in a, out and the mask */
} Kept;

/* mask: of the shape of a, or NULL */
static void keptAxes(Kept *g, const nl_Array *out, const nl_Array *a,
                     const nl_Array *mask, int32_t axis) {
  const int64_t *shape = nl_arrayShape(a), *sa = nl_arrayStrides(a);
  const int64_t *so = nl_arrayStrides(out);
  const int64_t *sq = mask != NULL ? nl_arrayStrides(mask) : NULL;
  int32_t k, j, m;
  for (k = 0; k < NL_MAXDIM; k++)
    g->idx[k] = 0;
  g->from = g->to = g->at = 0;
  g->ndim = 0;
  for (k = 0; k < a->ndim; k++) {
    if (k == axis || shape[k] == 1)
      continue;
    for (j = g->ndim; j > 0 && absI64(g->sa[j - 1]) > absI64(sa[k]); j--) {
      g->n[j] = g->n[j - 1];
      g->sa[j] = g->sa[j - 1];
      g->so[j] = g->so[j - 1];
      g->sq[j] = g->sq[j - 1];
    }
    g->n[j] = shape[k];
    g->sa[j] = sa[k];
    g->sq[j] = sq != NULL ? sq[k] : 0;
    g->so[j] = so[out->ndim == a->ndim || k < axis ? k : k - 1];
    g->ndim++;
  }
  if (g->ndim == 0) {                           /* one value */
    g->n[0] = 1;
    g->sa[0] = g->so[0] = g->sq[0] = 0;
    g->ndim = 1;
  }
  for (m = 0, k = 1; k < g->ndim; k++) {
    if (g->sa[k] == g->sa[m] * g->n[m] && g->so[k] == g->so[m] * g->n[m]
        && g->sq[k] == g->sq[m] * g->n[m]) {
      g->n[m] *= g->n[k];
    } else {
      m++;
      g->n[m] = g->n[k];
      g->sa[m] = g->sa[k];
      g->so[m] = g->so[k];
      g->sq[m] = g->sq[k];
    }
  }
  g->ndim = m + 1;
}

/* The next place; returns 0 after the last one */
static int nextPlace(Kept *g) {
  int32_t d;
  for (d = 1; d < g->ndim; d++) {
    if (++g->idx[d] < g->n[d]) {
      g->from += g->sa[d];
      g->to += g->so[d];
      g->at += g->sq[d];
      return 1;
    }
    g->from -= (g->n[d] - 1) * g->sa[d];
    g->to -= (g->n[d] - 1) * g->so[d];
    g->at -= (g->n[d] - 1) * g->sq[d];
    g->idx[d] = 0;
  }
  return 0;
}

/* The width of the strips for count sequences of n elements: at most most,
   and so that the room in bytes is enough for what each sequence needs; all
   strips but the last one are equally wide, so that no strip goes over the
   whole array for only a few sequences. first: the kernel of the mean or
   NULL; *each gets the bytes of one accumulator. */
static int64_t stripOf(const nl_ReduceKern *k, const nl_ReduceKern *first,
                       int64_t n, int64_t count, int64_t most, int64_t room,
                       int64_t *each) {
  int64_t size = sizeOf(k->result), levels = levelsOf(k, n), strips;
  if (first != NULL) {
    if (size < sizeOf(first->result))
      size = sizeOf(first->result);
    if (levels < levelsOf(first, n))
      levels = levelsOf(first, n);
  }
  *each = size;
  room /= (3 + levels) * size;
  if (most > room)
    most = room - room % 8;
  strips = (count + most - 1) / most;
  count = (count + strips - 1) / strips;
  return count + (8 - count % 8) % 8;           /* not above most, which 8
                                                   divides too */
}

/* Reduces a into out, which share no memory: the first axis that stays in
   strips of at most most sequences, the others one index after the other.
   Where the reduced axis is not the one with the smallest stride, a strip
   goes to the kernel as a whole, which reads it row by row in the order of
   the memory. work has room bytes, and for each sequence of a strip three
   accumulators (the value; the mean, or for minloc and maxloc the element
   and the one before) and those of sumStrip. */
static void walkAxis(const nl_Array *out, const nl_Array *a, int32_t axis,
                     const nl_ReduceKern *k, int fn, int64_t ddof,
                     int64_t most, char *work, int64_t room) {
  const nl_ReduceKern *first = meanOf(fn, a->dtype);
  const nl_IterRunFn store = nl_kernConvert[k->result][out->dtype];
  const int64_t n = nl_arrayShape(a)[axis], sn = nl_arrayStrides(a)[axis];
  const int64_t size = sizeOf(k->result);
  int64_t j, m, strip, each;
  Kept g;
  int rows;
  keptAxes(&g, out, a, NULL, axis);
  rows = absI64(g.sa[0]) < absI64(sn) || n < SHORT_AXIS;
  strip = stripOf(k, first, n, g.n[0], most, room, &each);
  do {
    for (j = 0; j < g.n[0]; j += m) {
      const char *q = nl_arrayData(a) + g.from + j * g.sa[0];
      nl_ConvCtx none = {NULL};
      char *mean, *rest, *p[2];
      int64_t s[2];
      m = g.n[0] - j < strip ? g.n[0] - j : strip;
      mean = work + m * each;
      rest = mean + m * each;
      if (nl_reduceLocates(fn)) {
        const int64_t some = rows ? m : 1;
        int64_t i;
        for (i = 0; i < m; i += some)
          locateStrip(k, a->dtype, n, some, (int64_t *)(void *)work + i,
                      q + i * g.sa[0], sn, g.sa[0], mean, rest);
      } else if (isEmpty(fn, n, ddof)) {
        setEmpty(k, fn, m, work);
      } else {
        if (first != NULL) {
          reduceStrips(first, rows, n, m, mean, q, sn, g.sa[0], NULL, NULL,
                       rest);
          finish(first, NL_RED_MEAN, n, m, 0, mean);
        }
        reduceStrips(k, rows, n, m, work, q, sn, g.sa[0], first,
                     first != NULL ? mean : NULL, rest);
        finish(k, fn, n, m, ddof, work);
      }
      p[0] = nl_arrayData(out) + g.to + j * g.so[0];
      p[1] = work;
      s[0] = g.so[0];
      s[1] = size;
      store(&none, m, p, s);                    /* same_kind refuses no
                                                   value */
    }
  } while (nextPlace(&g));
}

/* walkAxis for an array in the cache and for a larger one. Never inlined,
   so that only the larger one takes the larger part of the stack: a
   compiler that guards the stack touches every page of it in each call. */
static NL_NOINLINE void walkNear(const nl_Array *out, const nl_Array *a,
                                 int32_t axis, const nl_ReduceKern *k,
                                 int fn, int64_t ddof) {
  Acc work[WORK_NEAR / sizeof(Acc)];
  walkAxis(out, a, axis, k, fn, ddof, NL_RED_NEAR, (char *)work,
           WORK_NEAR);
}

static NL_NOINLINE void walkFar(const nl_Array *out, const nl_Array *a,
                                int32_t axis, const nl_ReduceKern *k,
                                int fn, int64_t ddof) {
  Acc work[WORK_FAR / sizeof(Acc)];
  walkAxis(out, a, axis, k, fn, ddof, NL_RED_STRIP, (char *)work, WORK_FAR);
}

/* Whether an element of each of the m sequences of n takes part */
static int eachLeft(const Pick *c, Feed *f, int64_t n, int64_t m) {
  int64_t count[PICK_STRIP] = {0}, done, len, j, missing = m;
  for (done = 0; done < n && missing > 0; done += len) {
    uint8_t sel[GATHER];
    len = n - done < GATHER ? n - done : GATHER;
    feedTake(f, c->dtype, len, m);
    for (missing = 0, j = 0; j < m; j++) {
      count[j] += chosen(c, f, j, len, sel);
      missing += count[j] == 0;
    }
  }
  return missing == 0;
}

/* As walkAxis, for a reduction that leaves elements out. test: 1, it writes
   nothing and returns whether an element is left for every value. */
static int walkPicked(const Pick *c, const nl_Array *out, const nl_Array *a,
                      int32_t axis, int test) {
  const nl_ReduceKern *k = c->k;
  const nl_IterRunFn store = nl_kernConvert[k->result][out->dtype];
  const int locates = nl_reduceLocates(c->fn);
  const int64_t n = nl_arrayShape(a)[axis], sn = nl_arrayStrides(a)[axis];
  int64_t j, m, i;
  Kept g;
  Feed f;
  int rows;
  keptAxes(&g, out, a, c->mask, axis);
  rows = absI64(g.sa[0]) < absI64(sn) || n < SHORT_AXIS;
  f.st = NULL;
  f.sn = sn;
  f.sm = g.sa[0];
  f.tn = c->mask != NULL ? nl_arrayStrides(c->mask)[axis] : 0;
  f.tm = g.sq[0];
  do {
    for (j = 0; j < g.n[0]; j += m) {
      nl_ConvCtx none = {NULL};
      Acc acc[PICK_STRIP];
      int64_t at[PICK_STRIP], s[2];
      char *p[2];
      m = !rows ? 1 : g.n[0] - j < PICK_STRIP ? g.n[0] - j : PICK_STRIP;
      f.p = nl_arrayData(a) + g.from + j * g.sa[0];
      f.q = c->mask != NULL
        ? nl_arrayData(c->mask) + g.at + j * g.sq[0] : NULL;
      f.done = 0;
      if (test) {
        if (!eachLeft(c, &f, n, m))
          return 0;
        continue;
      }
      reduceFeed(c, &f, a, n, m, acc, locates ? at : NULL);
      if (locates)
        for (i = 0; i < m; i++)
          at[i]++;                              /* from 1 on, 0 for none */
      p[0] = nl_arrayData(out) + g.to + j * g.so[0];
      p[1] = locates ? (char *)at : (char *)acc;
      s[0] = g.so[0];
      s[1] = sizeOf(k->result);
      store(&none, m, p, s);
    }
  } while (nextPlace(&g));
  return 1;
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
  const nl_Array *target = out;
  nl_ArrayStore store;
  Pick pick;
  int rc;
  if (k == NULL || axis < 0 || axis >= a->ndim || out == NULL
      || out->buffer == NULL || nl_arrayReadOnly(out)
      || !nl_dtypeSameKind(k->result, out->dtype) || ddof < 0)
    return NL_EINVAL;
  if (!fits(out, a, axis))
    return NL_ESHAPE;
  rc = pickInit(&pick, k, a, fn, opts);
  if (rc != NL_OK)
    return rc;
  if (nl_arrayShape(a)[axis] == 0 && nl_reduceNeedsElement(fn))
    return NL_EINVAL;
  if (nl_arrayCount(out) == 0)
    return NL_OK;
  if (nl_arrayShape(a)[axis] == 0)
    pick.looks = 0;                             /* at nothing */
  if (pick.looks && pick.noValue && !walkPicked(&pick, out, a, axis, 1))
    return NL_ENOVALUE;
  if (nl_iterOverlap(out, a) != NL_OVERLAP_NO
      || (pick.looks && pick.mask != NULL
          && nl_iterOverlap(out, pick.mask) != NL_OVERLAP_NO)) {
    rc = nl_arrayNew(&store.a, out->dtype, out->ndim, nl_arrayShape(out), 0,
                     lowMemory);
    if (rc != NL_OK)
      return rc;
    target = &store.a;
  }
  if (pick.looks)
    walkPicked(&pick, target, a, axis, 0);
  else if (nl_arrayCount(a) <= NEAR_BYTES / sizeOf(a->dtype))
    walkNear(target, a, axis, k, fn, ddof);
  else
    walkFar(target, a, axis, k, fn, ddof);
  return target == out ? NL_OK : copyBack(out, &store.a);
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
  int64_t j, m;
  Kept g;
  int rows;
  keptAxes(&g, out, a, NULL, axis);
  rows = g.n[0] >= CUM_ROWS
    && (absI64(g.sa[0]) < absI64(sn) || n < SHORT_AXIS);
  do {
    for (j = 0; j < g.n[0]; j += m) {
      const char *p = nl_arrayData(a) + g.from + j * g.sa[0];
      char *q = nl_arrayData(out) + g.to + j * g.so[0];
      m = !rows ? 1 : g.n[0] - j < CUM_PIECE ? g.n[0] - j : CUM_PIECE;
      if (rows)
        cumRows(k, a->dtype, out->dtype, n, m, q, tn, g.so[0], p, sn,
                g.sa[0]);
      else
        cumOne(k, out->dtype, n, q, tn, p, sn);
    }
  } while (nextPlace(&g));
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
