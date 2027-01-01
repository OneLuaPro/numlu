/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_core_reduce.c - the reductions: their table, the walk over a whole
** array and the walk along one axis (tasks red-sum, red-minmax, red-var
** and red-loc), and the cumulative functions (task red-cum; design section
** 11, #26, #61, #92, #94, #140, #196, #277, #278, #279, #280, #281)
**
** The result dtypes are checked against a table written out here after
** section 21 of the API catalog. Every value is compared bit by bit with a
** reference that first copies the elements, in the order nlreduce.h
** promises, into a plain C array and then computes with one loop per
** partial sum instead of a loop over blocks. The layouts are random: 1 to
** 4 axes in any order in memory, with gaps and with negative strides, for
** the array and for the result; after every call the whole memory of the
** result is compared, so a write beside an element is seen too.
*/

#include "nlport.h"

#include "nlreduce.h"

#include "kernvalues.h"
#include "nlkernel.h"
#include "nltest.h"

/* ---- Helpers ------------------------------------------------------------ */

/* A random generator (splitmix64) */
static uint64_t state = 1;

static uint64_t next64(void) {
  uint64_t z = (state += 0x9e3779b97f4a7c15u);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
  return z ^ (z >> 31);
}

static int64_t rnd(int64_t lo, int64_t hi) {
  return lo + (int64_t)(next64() % (uint64_t)(hi - lo + 1));
}

/* The value of no elements, without the macro NAN, whose sign differs */
static double positiveNan(void) {
  return bitsDouble(UINT64_C(0x7ff8000000000000));
}

/* A number whose sums depend on the order: 53 random bits, magnitudes
   2^-10 ... 2^10 (tame: 0.5 ... 1.5, whose products stay finite) */
static double rndReal(int tame) {
  double u = (double)(next64() >> 11) * 0x1p-53;
  if (tame)
    return 0.5 + u;
  return ldexp(u - 0.5, (int)rnd(-10, 10));
}

/* What the elements are for: ORDER, sums that depend on the order; TAME,
   products that stay finite; PICK, min, max and count: many zeros of both
   signs and equal values, infinities, in some arrays NaNs that differ in
   their bits */
#define ORDER 0
#define TAME  1
#define PICK  2

/* The character of one array, drawn by fillRandom */
static int truth;                 /* of 64 bools so many are true */
static int signs;                 /* PICK: 0 both signs, 1 none below 0, -1
                                     none above 0 */
static int nans;                  /* PICK: whether there are NaNs */

/* What var and std are told; a negative ddof stands for no options */
static nl_ReduceOpts told = {-1};

static const nl_ReduceOpts *optsOf(void) {
  return told.ddof < 0 ? NULL : &told;
}

static double rndPick(void) {
  static const double some[6] = {0.0, -0.0, 0.0, -0.0, 1.0,
                                 (double)INFINITY};
  double x;
  if (nans && rnd(0, 40) == 0)
    return bitsDouble((next64() & 1 ? UINT64_C(0x7ff8000000000000)
                       : UINT64_C(0xfff8000000000000))
                      | (uint64_t)rnd(0, 3) << 40);   /* fits float32 */
  if (rnd(0, 1))
    x = some[rnd(0, 5)];
  else
    x = (double)(float)rndReal(0);
  if (x == 0 || (signs == 0 && rnd(0, 1)))
    return x;
  return signs < 0 ? -fabs(x) : fabs(x);
}

/* Writes a random element of dtype d */
static void putRandom(int d, char *p, int what) {
  if (d == NL_BOOL) {
    static const unsigned char bytes[3] = {1, 1, 0x80};
    *p = rnd(0, 63) < truth ? (char)bytes[rnd(0, 2)] : 0; /* every byte but
                                                             0 is true */
  } else if (kindOf(d) == NL_KIND_INT) {
    int64_t lo, hi, v;
    intRange(d, &lo, &hi);
    if (what != ORDER && rnd(0, 1)) {
      v = rnd(lo < 0 ? -9 : 0, 9);
      putInt(d, p, what == TAME ? v | 1 : v);
    } else if (d == NL_INT64) {
      putInt(d, p, (int64_t)next64());
    } else {
      putInt(d, p, rnd(lo, hi));
    }
  } else {
    const double re = what == PICK ? rndPick() : rndReal(what);
    const double im = what == PICK ? rndPick() : rndReal(what);
    if (d == NL_FLOAT64)
      memcpy(p, &re, 8);
    else if (d == NL_FLOAT32)
      putFloat(p, re);
    else
      putComplex(d, p, re, im);
  }
}

/* The elements that test the function fn */
static int whatFor(int fn) {
  return fn == NL_RED_PROD ? TAME
    : fn <= NL_RED_MEAN || fn == NL_RED_VAR || fn == NL_RED_STD ? ORDER
    : PICK;
}

/* An array of random layout: order[0] is the axis with the smallest
   stride */
typedef struct Made {
  nl_Array *a;                    /* its header, from malloc */
  int64_t bytes;                  /* the size of its buffer */
  int32_t order[NL_MAXDIM];
} Made;

/* Makes v with the given shape on a buffer of its own; plain: column
   order without gaps. Returns 0 if memory is missing. */
static int make(Made *v, int dtype, int32_t ndim, const int64_t *shape,
                int plain) {
  int64_t strides[NL_MAXDIM], offset = 0, step = esOf(dtype);
  nl_ArrayStore whole;
  int32_t k;
  int rc;
  for (k = 0; k < ndim; k++)
    v->order[k] = k;
  if (!plain)
    for (k = ndim - 1; k > 0; k--) {
      int32_t j = (int32_t)rnd(0, k), t = v->order[k];
      v->order[k] = v->order[j];
      v->order[j] = t;
    }
  if (!plain)
    offset = step * rnd(0, 3);
  for (k = 0; k < ndim; k++) {
    int32_t axis = v->order[k];
    int64_t n = shape[axis] > 0 ? shape[axis] : 1;
    if (!plain && rnd(0, 2) == 0)
      step *= rnd(2, 3);                        /* a gap */
    strides[axis] = step;
    if (!plain && rnd(0, 2) == 0) {
      strides[axis] = -step;
      offset += (n - 1) * step;
    }
    step *= n;
    if (!plain && rnd(0, 3) == 0)
      step += esOf(dtype);                      /* an odd pitch */
  }
  step += 8 * esOf(dtype);
  v->bytes = step;
  v->a = (nl_Array *)malloc(sizeof(nl_ArrayStore));
  if (v->a == NULL)
    return 0;
  rc = nl_arrayNew(&whole.a, NL_UINT8, 1, &step, 1, NULL);
  if (rc != NL_OK)
    return 0;
  rc = nl_arrayView(v->a, whole.a.buffer, offset, dtype, ndim, shape,
                    strides, 0);
  nl_arrayRelease(&whole.a);
  NL_CHECK_I64(rc, ==, NL_OK);
  return rc == NL_OK;
}

static void drop(Made *v) {
  nl_arrayRelease(v->a);
  free(v->a);
}

static char *at(const nl_Array *a, const int64_t *idx) {
  char *p = nl_arrayData(a);
  int32_t k;
  for (k = 0; k < a->ndim; k++)
    p += idx[k] * nl_arrayStrides(a)[k];
  return p;
}

static void fillRandom(const nl_Array *a, int what) {
  static const int odds[5] = {0, 1, 32, 63, 64};
  int64_t idx[NL_MAXDIM] = {0};
  int32_t k;
  truth = odds[rnd(0, 4)];
  signs = (int)rnd(-1, 1);
  nans = rnd(0, 3) == 0;
  if (nl_arrayCount(a) == 0)
    return;
  do {
    putRandom(a->dtype, at(a, idx), what);
    for (k = 0; k < a->ndim; k++) {
      if (++idx[k] < nl_arrayShape(a)[k])
        break;
      idx[k] = 0;
    }
  } while (k < a->ndim);
}

/* ---- The reference ------------------------------------------------------- */

/* The pairwise sum of x[0], x[2], ... (n numbers) in blocks of leaf with
   lanes partial sums: one loop per partial sum */
static double refSum(const double *x, int64_t n, int lanes, int64_t leaf) {
  double part[8], sum;
  int64_t whole = n - n % lanes, i;
  int l;
  if (n > leaf) {
    int64_t half = n / 2;
    while (half % lanes != 0)
      half--;
    return refSum(x, half, lanes, leaf)
      + refSum(x + 2 * half, n - half, lanes, leaf);
  }
  if (whole == 0) {
    sum = x[0];
    i = 1;
  } else {
    for (l = 0; l < lanes; l++) {
      part[l] = x[2 * l];
      for (i = l + lanes; i < whole; i += lanes)
        part[l] += x[2 * i];
    }
    for (; lanes > 1; lanes /= 2)
      for (l = 0; l < lanes / 2; l++)
        part[l] = part[2 * l] + part[2 * l + 1];
    sum = part[0];
    i = whole;
  }
  for (; i < n; i++)
    sum += x[2 * i];
  return sum;
}

/* var of the n numbers x[0], x[2], ... with the imaginary parts x[1], x[3],
   ... (0 unless complex): x becomes the squared distances from the mean */
static double refVar(double *x, int64_t n, int complexOne) {
  const int64_t ddof = told.ddof < 0 ? 1 : told.ddof;
  const int lanes = complexOne ? 4 : 8;
  const double re = refSum(x, n, lanes, 16 * lanes) / (double)n;
  const double im = refSum(x + 1, n, lanes, 16 * lanes) / (double)n;
  int64_t i;
  if (n <= ddof)
    return positiveNan();
  for (i = 0; i < n; i++) {
    const double u = x[2 * i] - re, v = x[2 * i + 1] - im;
    x[2 * i] = complexOne ? u * u + v * v : u * u;
  }
  return refSum(x, n, 8, 128) / (double)(n - ddof);
}

/* The index of min (sign 1) and max (sign -1) of the n >= 1 elements in v:
   the first NaN, otherwise the first element that no other one is beyond */
static int64_t refPick(int d, const Value *v, int64_t n, int sign) {
  const int real = kindOf(d) == NL_KIND_FLOAT;
  int64_t i, best = 0;
  for (i = 0; i < n && real; i++)
    if (isnan(v[i].re))
      return i;
  for (i = 1; i < n; i++)
    if (real ? sign * v[i].re < sign * v[best].re
        : sign > 0 ? v[i].iv < v[best].iv : v[i].iv > v[best].iv)
      best = i;
  return best;
}

/* The value of fn over the n elements of dtype d in v (n >= 1 where the
   function needs an element) */
static Value refValue(int fn, int d, const Value *v, int64_t n) {
  const int result = nl_kernReduce[fn][d].result;
  Value r = {0, 0.0, 0.0};
  int64_t i;
  if (fn == NL_RED_MIN || fn == NL_RED_MAX) {
    r = v[refPick(d, v, n, fn == NL_RED_MIN ? 1 : -1)];
  } else if (nl_reduceLocates(fn)) {
    r.iv = refPick(d, v, n, fn == NL_RED_MINLOC ? 1 : -1) + 1;
  } else if (fn == NL_RED_ALL || fn == NL_RED_ANY || fn == NL_RED_COUNT) {
    for (i = 0; i < n; i++)
      r.iv += kindOf(d) <= NL_KIND_INT ? v[i].iv != 0
        : !(v[i].re == 0 && v[i].im == 0);
    if (fn != NL_RED_COUNT)
      r.iv = fn == NL_RED_ALL ? r.iv == n : r.iv > 0;
  } else if (n == 0) {
    r.iv = fn == NL_RED_PROD;
    r.re = fn == NL_RED_PROD ? 1.0 : fn == NL_RED_SUM ? 0.0
      : positiveNan();                          /* mean, var, std */
    r.im = fn == NL_RED_MEAN ? positiveNan() : 0.0;
  } else if (result == NL_INT64) {
    uint64_t u = fn == NL_RED_PROD;
    for (i = 0; i < n; i++)
      u = fn == NL_RED_PROD ? u * (uint64_t)v[i].iv : u + (uint64_t)v[i].iv;
    memcpy(&r.iv, &u, 8);
  } else if (fn == NL_RED_PROD) {
    r = v[0];
    for (i = 1; i < n; i++) {
      double re = r.re * v[i].re - r.im * v[i].im;
      r.im = r.re * v[i].im + r.im * v[i].re;
      r.re = result == NL_FLOAT64 ? r.re * v[i].re : re;
    }
  } else {
    double *x = (double *)malloc((size_t)n * 2 * sizeof *x);
    if (x == NULL)
      abort();
    for (i = 0; i < n; i++) {
      x[2 * i] = kindOf(d) <= NL_KIND_INT ? (double)v[i].iv : v[i].re;
      x[2 * i + 1] = v[i].im;
    }
    if (fn == NL_RED_VAR || fn == NL_RED_STD) {
      r.re = refVar(x, n, kindOf(d) == NL_KIND_COMPLEX);
      if (fn == NL_RED_STD && !isnan(r.re))
        r.re = sqrt(r.re);
    } else if (result == NL_FLOAT64) {
      r.re = refSum(x, n, 8, 128);
    } else {
      r.re = refSum(x, n, 4, 64);
      r.im = refSum(x + 1, n, 4, 64);
    }
    free(x);
    /* NumPy begins with 0 */
    r.re = r.re == 0 ? 0.0 : r.re;
    r.im = r.im == 0 ? 0.0 : r.im;
    if (fn == NL_RED_MEAN) {
      r.re /= (double)n;
      r.im /= (double)n;
    }
  }
  return r;
}

/* Writes the value r, which has the dtype from, as an element of dtype to */
static void putValue(int from, Value r, int to, char *p) {
  double re = realOf(from, r);
  if (kindOf(to) <= NL_KIND_INT)
    putInt(to, p, r.iv);
  else if (to == NL_FLOAT64)
    memcpy(p, &re, 8);
  else if (to == NL_FLOAT32)
    putFloat(p, re);
  else
    putComplex(to, p, re, from == NL_COMPLEX128 ? r.im : 0.0);
}

/* The elements of a along axis at the place idx (idx[axis] is changed) */
static void lineOf(const nl_Array *a, int32_t axis, int64_t *idx, Value *v) {
  int64_t i;
  for (i = 0; i < nl_arrayShape(a)[axis]; i++) {
    idx[axis] = i;
    v[i] = readValue(a->dtype, at(a, idx));
  }
  idx[axis] = 0;
}

/* ---- One comparison ------------------------------------------------------ */

static long long allCalls, axisCalls;

/* nl_reduceAll with minloc and maxloc: the index in every axis of the first
   element in column order, whatever the layout */
static void checkPlace(const nl_Array *a, int fn) {
  const int64_t n = nl_arrayCount(a);
  Value *list = (Value *)malloc((size_t)(n + 1) * sizeof *list);
  int64_t idx[NL_MAXDIM] = {0}, got[NL_MAXDIM], i, place;
  int32_t k;
  int wrong = 0;
  if (list == NULL)
    abort();
  for (k = 0; k < NL_MAXDIM; k++)
    got[k] = -7;
  for (i = 0; i < n; i++) {
    list[i] = readValue(a->dtype, at(a, idx));
    for (k = 0; k < a->ndim; k++) {
      if (++idx[k] < nl_arrayShape(a)[k])
        break;
      idx[k] = 0;
    }
  }
  NL_CHECK_I64(nl_reduceAll(a, fn, optsOf(), got), ==,
               n == 0 ? NL_EINVAL : NL_OK);
  place = n == 0 ? 0 : refValue(fn, a->dtype, list, n).iv - 1;
  for (k = 0; k < NL_MAXDIM; k++) {
    const int64_t m = k < a->ndim ? nl_arrayShape(a)[k] : 0;
    wrong += got[k] != (n == 0 || k >= a->ndim ? -7 : place % m + 1);
    place = m > 0 ? place / m : place;
  }
  NL_CHECK_MSG(wrong == 0, "place: fn %d, %s, %d axes, %" PRId64
               " elements", fn, nl_dtype(a->dtype)->name, (int)a->ndim, n);
  free(list);
  allCalls++;
}

/* nl_reduceAll against the reference */
static void checkAll(const Made *v, int fn) {
  const nl_Array *a = v->a;
  const int result = nl_kernReduce[fn][a->dtype].result;
  const int64_t n = nl_arrayCount(a);
  Value *list = (Value *)malloc((size_t)(n + 1) * sizeof *list);
  int64_t idx[NL_MAXDIM] = {0}, i;
  nl_Complex got[2], want[2];
  int32_t k;
  if (nl_reduceLocates(fn)) {
    free(list);
    checkPlace(a, fn);
    return;
  }
  if (list == NULL)
    abort();
  for (i = 0; i < n; i++) {
    list[i] = readValue(a->dtype, at(a, idx));
    for (k = 0; k < a->ndim; k++) {             /* the smallest stride
                                                   first */
      if (++idx[v->order[k]] < nl_arrayShape(a)[v->order[k]])
        break;
      idx[v->order[k]] = 0;
    }
  }
  memset(got, 0x5a, sizeof got);
  memset(want, 0x5a, sizeof want);
  if (n == 0 && nl_reduceNeedsElement(fn)) {    /* no value: nothing is
                                                   written */
    NL_CHECK_I64(nl_reduceAll(a, fn, optsOf(), got), ==, NL_EINVAL);
    NL_CHECK(memcmp(got, want, sizeof got) == 0);
    free(list);
    return;
  }
  putValue(result, refValue(fn, a->dtype, list, n), result, (char *)want);
  NL_CHECK_I64(nl_reduceAll(a, fn, optsOf(), got), ==, NL_OK);
  NL_CHECK_MSG(memcmp(got, want, sizeof got) == 0,
               "all: fn %d, %s, %d axes, %" PRId64 " elements: %a instead "
               "of %a", fn, nl_dtype(a->dtype)->name, (int)a->ndim, n,
               got[0].re, want[0].re);
  free(list);
  allCalls++;
}

/* nl_reduceAxis against the reference, into the array of dtype to with a
   layout of its own; keep: the axis stays with length 1 */
static void checkAxis(const Made *v, int fn, int32_t axis, int to, int keep,
                      int plain) {
  const nl_Array *a = v->a;
  const int64_t *shape = nl_arrayShape(a);
  const int result = nl_kernReduce[fn][a->dtype].result;
  const int none = shape[axis] == 0 && nl_reduceNeedsElement(fn);
  Value *list = (Value *)malloc((size_t)(shape[axis] + 1) * sizeof *list);
  int64_t small[NL_MAXDIM], idx[NL_MAXDIM] = {0}, bytes;
  char *before, *memory;
  Made out;
  int32_t k, m = 0;
  if (a->ndim == 1)
    keep = 1;                                   /* no arrays without axes */
  for (k = 0; k < a->ndim; k++)
    if (k != axis)
      small[m++] = shape[k];
    else if (keep)
      small[m++] = 1;
  if (list == NULL || !make(&out, to, m, small, plain))
    abort();
  bytes = out.bytes;
  memory = out.a->buffer->data;
  before = (char *)malloc((size_t)bytes);
  if (before == NULL)
    abort();
  memset(memory, 0x5a, (size_t)bytes);
  memset(before, 0x5a, (size_t)bytes);
  if (nl_arrayCount(out.a) > 0 && !none)
    for (;;) {
      int64_t place[NL_MAXDIM];
      for (k = m = 0; k < a->ndim; k++)
        if (k != axis || keep)
          place[m++] = idx[k];
      lineOf(a, axis, idx, list);
      putValue(result, refValue(fn, a->dtype, list, shape[axis]), to,
               before + (at(out.a, place) - memory));
      for (k = 0; k < a->ndim; k++) {
        if (k == axis)
          continue;
        if (++idx[k] < shape[k])
          break;
        idx[k] = 0;
      }
      if (k == a->ndim)
        break;
    }
  NL_CHECK_I64(nl_reduceAxis(out.a, a, axis, fn, optsOf(), NULL), ==,
               none ? NL_EINVAL : NL_OK);
  NL_CHECK_MSG(memcmp(before, memory, (size_t)bytes) == 0,
               "axis %d of %d (length %" PRId64 "): fn %d, %s into %s",
               (int)axis, (int)a->ndim, shape[axis], fn,
               nl_dtype(a->dtype)->name, nl_dtype(to)->name);
  drop(&out);
  free(before);
  free(list);
  axisCalls++;
}

/* ---- Tests --------------------------------------------------------------- */

#define B NL_BOOL
#define I NL_INT64
#define F NL_FLOAT64
#define Z NL_COMPLEX128
#define _ NL_NOTYPE
#define S (-2)                    /* the dtype of the elements */

/* API catalog, section 21; the columns are bool, int64, float64,
   complex128, the real and the complex storage types */
static const int RESULTS[NL_NREDUCE][6] = {
  [NL_RED_SUM]   = {I, I, F, Z, _, _},
  [NL_RED_PROD]  = {I, I, F, Z, _, _},
  [NL_RED_MEAN]  = {F, F, F, Z, _, _},
  [NL_RED_MIN]   = {S, S, S, _, S, _},
  [NL_RED_MAX]   = {S, S, S, _, S, _},
  [NL_RED_ALL]   = {B, _, _, _, _, _},
  [NL_RED_ANY]   = {B, _, _, _, _, _},
  [NL_RED_COUNT] = {I, I, I, I, I, I},
  [NL_RED_VAR]   = {F, F, F, F, _, _},
  [NL_RED_STD]   = {F, F, F, F, _, _},
  [NL_RED_MINLOC] = {I, I, I, _, I, _},
  [NL_RED_MAXLOC] = {I, I, I, _, I, _}
};

static void testTable(void) {
  int fn, d;
  for (fn = 0; fn < NL_NREDUCE; fn++)
    for (d = 0; d < NL_NDTYPES; d++) {
      const nl_ReduceKern *kern = &nl_kernReduce[fn][d];
      const int column = d == B ? 0 : d == I ? 1 : d == F ? 2 : d == Z ? 3
        : kindOf(d) == NL_KIND_COMPLEX ? 5 : 4;
      int want = RESULTS[fn][column], pairwise;
      if (want == S)
        want = d;
      NL_CHECK_I64(kern->result, ==, want);
      NL_CHECK((kern->run != NULL) == (want != _));
      pairwise = (fn == NL_RED_SUM || fn == NL_RED_MEAN || fn == NL_RED_VAR
                  || fn == NL_RED_STD) && (want == F || want == Z);
      NL_CHECK_I64(kern->leaf, ==, !pairwise ? 0 : want == F ? 128 : 64);
    }
}

#undef B
#undef I
#undef F
#undef Z
#undef _
#undef S

/* Random shapes and layouts of small arrays, empty ones too */
static void testRandom(void) {
  int round;
  for (round = 0; round < 20000; round++) {
    const int d = round % NL_NDTYPES, fn = (int)rnd(0, NL_NREDUCE - 1);
    const int result = nl_kernReduce[fn][d].result;
    const int32_t ndim = (int32_t)rnd(1, 4);
    static const int64_t most[5] = {0, 300, 30, 9, 6};
    int64_t shape[NL_MAXDIM];
    Made a;
    int32_t k;
    int to = result;
    if (result == NL_NOTYPE)
      continue;
    for (k = 0; k < ndim; k++)
      shape[k] = rnd(0, 9) == 0 ? rnd(0, 1) : rnd(1, most[ndim]);
    if (!make(&a, d, ndim, shape, rnd(0, 3) == 0))
      abort();
    fillRandom(a.a, whatFor(fn));
    told.ddof = rnd(-1, 3);                     /* also more than there are
                                                   elements */
    checkAll(&a, fn);
    if (nl_dtype(result)->cls != NL_CLASS_STORAGE && rnd(0, 3) == 0)
      do {                                      /* not complex128 itself:
                                                   it is the last one */
        to = (int)rnd(result, NL_NDTYPES - 1);
      } while (!nl_dtypeSameKind(result, to));
    checkAxis(&a, fn, (int32_t)rnd(0, ndim - 1), to, (int)rnd(0, 1), 0);
    drop(&a);
  }
  told.ddof = -1;
}

/* The lengths around the blocks of the kernels and the splits of the
   walk, as one sequence, in columns and in rows, with more sequences than
   one strip holds */
static void testLengths(void) {
  static const int64_t lengths[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31,
                                    33, 63, 64, 65, 72, 127, 128, 129, 136,
                                    137, 191, 255, 256, 257, 300, 1000,
                                    1031};
  size_t i;
  int t, fn, plain;
  for (i = 0; i < sizeof lengths / sizeof lengths[0]; i++)
    for (t = 0; t < NL_NDTYPES; t++)
      for (fn = 0; fn < NL_NREDUCE; fn++)
        for (plain = 0; plain < 2; plain++) {
          const int what = whatFor(fn);
          const int result = nl_kernReduce[fn][t].result;
          int64_t shape[2];
          Made a;
          if (result == NL_NOTYPE)
            continue;
          shape[0] = lengths[i];
          shape[1] = lengths[i] < 40 ? 259 : 3;
          if (!make(&a, t, 1, shape, plain))
            abort();
          fillRandom(a.a, what);
          checkAll(&a, fn);
          checkAxis(&a, fn, 0, result, 1, 1);
          drop(&a);
          if (!make(&a, t, 2, shape, plain))
            abort();
          fillRandom(a.a, what);
          checkAll(&a, fn);
          checkAxis(&a, fn, 0, result, 0, plain);
          checkAxis(&a, fn, 1, result, 0, plain);
          drop(&a);
        }
}

static void testLong(void) {
  static const int64_t shapes[2][2] = {{100003, 1}, {20011, 2}};
  int t, k, fn;
  for (k = 0; k < 2; k++)
    for (t = 0; t < NL_NDTYPES; t++) {
      Made a;
      if (!make(&a, t, 2, shapes[k], k == 0))
        abort();
      for (fn = 0; fn < NL_NREDUCE; fn++)
        if (nl_kernReduce[fn][t].run != NULL
            && (fn != NL_RED_PROD || t <= NL_INT64)) {
          fillRandom(a.a, whatFor(fn));
          checkAll(&a, fn);
          checkAxis(&a, fn, 0, nl_kernReduce[fn][t].result, 0, 1);
        }
      drop(&a);
    }
}

/* One element decides all and any, wherever it stands: the walk looks at
   the value after every 4096 elements and may stop there */
static void testDecided(void) {
  static const int64_t places[] = {0, 1, 4094, 4095, 4096, 4097, 8191, 8192,
                                   12344, -1};
  const int64_t n = 12345;
  nl_ArrayStore s;
  size_t i;
  int fn;
  if (nl_arrayNew(&s.a, NL_BOOL, 1, &n, 0, NULL) != NL_OK)
    abort();
  for (fn = NL_RED_ALL; fn <= NL_RED_ANY; fn++)
    for (i = 0; i < sizeof places / sizeof places[0]; i++) {
      const int usual = fn == NL_RED_ALL;
      uint8_t value = 7;
      memset(nl_arrayData(&s.a), usual, (size_t)n);
      if (places[i] >= 0)
        nl_arrayData(&s.a)[places[i]] = (char)!usual;
      NL_CHECK_I64(nl_reduceAll(&s.a, fn, NULL, &value), ==, NL_OK);
      NL_CHECK_I64(value, ==, places[i] >= 0 ? !usual : usual);
    }
  nl_arrayRelease(&s.a);
}

/* The place of one element that is beyond all others, wherever it stands,
   alone, with a second one behind it, and with one before it that is no
   longer the extreme: the walk looks at the value after every 1024
   elements or 32 rows and searches only there */
static void testPlaces(void) {
  static const int64_t places[] = {0, 1, 31, 32, 33, 63, 64, 1023, 1024,
                                   1025, 2047, 2048, 3071, 3072, 4998, 4999};
  static const int64_t shape[2] = {5000, 3};
  const double nan = positiveNan();
  nl_ArrayStore s, t, r;
  double *x;
  size_t i;
  int fn, kind;
  if (nl_arrayNew(&s.a, NL_FLOAT64, 2, shape, 0, NULL) != NL_OK)
    abort();
  x = (double *)(void *)nl_arrayData(&s.a);
  {                                             /* the transposed array */
    const int64_t back[2] = {3, 5000}, strides[2] = {5000 * 8, 8};
    if (nl_arrayView(&t.a, s.a.buffer, 0, NL_FLOAT64, 2, back, strides, 0)
        != NL_OK || nl_arrayNew(&r.a, NL_INT64, 1, &shape[1], 0, NULL)
        != NL_OK)
      abort();
  }
  for (fn = NL_RED_MINLOC; fn <= NL_RED_MAXLOC; fn++)
    for (kind = 0; kind < 2; kind++)            /* a number, NaN */
      for (i = 0; i < sizeof places / sizeof places[0]; i++) {
        const double sign = fn == NL_RED_MINLOC ? -1.0 : 1.0;
        const double most = kind == 1 ? nan : 3.0 * sign;
        const int64_t p = places[i], *at = NULL;
        int64_t got[2] = {0, 0}, j;
        for (j = 0; j < 15000; j++)
          x[j] = 0.0;
        for (j = 0; j < p; j++)                 /* many changes before */
          x[5000 + j] = sign * (double)j / 5000.0;
        x[5000 + p] = most;
        if (p < 4998)
          x[5000 + p + 1] = x[9999] = most;
        NL_CHECK_I64(nl_reduceAll(&s.a, fn, NULL, got), ==, NL_OK);
        NL_CHECK(got[0] == p + 1 && got[1] == 2);
        NL_CHECK_I64(nl_reduceAll(&t.a, fn, NULL, got), ==, NL_OK);
        NL_CHECK(got[0] == 2 && got[1] == p + 1);
        NL_CHECK_I64(nl_reduceAxis(&r.a, &s.a, 0, fn, NULL, NULL), ==,
                     NL_OK);
        at = (const int64_t *)(const void *)nl_arrayData(&r.a);
        NL_CHECK(at[0] == 1 && at[1] == p + 1 && at[2] == 1);
        NL_CHECK_I64(nl_reduceAxis(&r.a, &t.a, 1, fn, NULL, NULL), ==,
                     NL_OK);
        NL_CHECK(at[0] == 1 && at[1] == p + 1 && at[2] == 1);
      }
  nl_arrayRelease(&r.a);
  nl_arrayRelease(&t.a);
  nl_arrayRelease(&s.a);
}

/* One value of fn over n numbers of dtype float64 or complex128 */
static Value valueOf(int fn, int dtype, int64_t n, const double *x) {
  nl_ArrayStore s;
  nl_Complex z = {0.0, 0.0};
  if (nl_arrayNew(&s.a, dtype, 1, &n, 0, NULL) != NL_OK)
    abort();
  memcpy(nl_arrayData(&s.a), x, (size_t)(n * esOf(dtype)));
  NL_CHECK_I64(nl_reduceAll(&s.a, fn, NULL, &z), ==, NL_OK);
  nl_arrayRelease(&s.a);
  return readValue(NL_COMPLEX128, (const char *)&z);
}

/* Signed zeros, infinities, NaN */
static void testSpecial(void) {
  const double inf = (double)INFINITY, nan = (double)NAN;
  const double zeros[4] = {-0.0, -0.0, -0.0, -0.0};
  const double mixed[4] = {1.0, inf, 2.0, -inf};
  const double one[2] = {inf, 0.0};
  const double bad[4] = {1.0, nan, 2.0, 3.0};
  const double big[4] = {1e308, 1e308, 1.0, 1.0};
  const double equal[4] = {-3.0, 4.0, -3.0, 4.0};
  const double huge[2] = {1e200, -1e200};
  const double plane[6] = {1.0, 2.0, 1.0, -2.0, 4.0, 0.0};
  Value v;
  int fn;
  v = valueOf(NL_RED_SUM, NL_FLOAT64, 1, zeros);
  NL_CHECK(v.re == 0 && !signbit(v.re));
  v = valueOf(NL_RED_SUM, NL_COMPLEX128, 2, zeros);
  NL_CHECK(v.re == 0 && !signbit(v.re) && v.im == 0 && !signbit(v.im));
  v = valueOf(NL_RED_MEAN, NL_FLOAT64, 4, zeros);
  NL_CHECK(v.re == 0 && !signbit(v.re));
  v = valueOf(NL_RED_PROD, NL_FLOAT64, 1, zeros);
  NL_CHECK(v.re == 0 && signbit(v.re));         /* the element itself */
  v = valueOf(NL_RED_SUM, NL_FLOAT64, 3, mixed);
  NL_CHECK_F64(v.re, ==, inf);
  v = valueOf(NL_RED_SUM, NL_FLOAT64, 4, mixed);
  NL_CHECK(isnan(v.re));
  v = valueOf(NL_RED_MIN, NL_FLOAT64, 4, mixed);
  NL_CHECK_F64(v.re, ==, -inf);
  v = valueOf(NL_RED_MAX, NL_FLOAT64, 4, mixed);
  NL_CHECK_F64(v.re, ==, inf);
  v = valueOf(NL_RED_MIN, NL_FLOAT64, 4, bad);
  NL_CHECK(isnan(v.re));
  v = valueOf(NL_RED_MAX, NL_FLOAT64, 4, bad);
  NL_CHECK(isnan(v.re));
  for (fn = 0; fn <= NL_RED_MEAN; fn++) {
    v = valueOf(fn, NL_FLOAT64, 4, bad);
    NL_CHECK(isnan(v.re));
    v = valueOf(fn, NL_COMPLEX128, 1, one);     /* each part alone */
    NL_CHECK(v.re == inf && v.im == 0);
  }
  for (fn = NL_RED_VAR; fn <= NL_RED_STD; fn++) {
    v = valueOf(fn, NL_FLOAT64, 4, bad);
    NL_CHECK(isnan(v.re));
    v = valueOf(fn, NL_FLOAT64, 3, mixed);      /* inf - inf */
    NL_CHECK(isnan(v.re));
    v = valueOf(fn, NL_COMPLEX128, 1, one);
    NL_CHECK(isnan(v.re) && v.im == 0);
    v = valueOf(fn, NL_FLOAT64, 1, big);        /* n - 1 is 0: NaN without a
                                                   sign */
    NL_CHECK(isnan(v.re) && !signbit(v.re));
    v = valueOf(fn, NL_FLOAT64, 4, zeros);
    NL_CHECK(v.re == 0 && !signbit(v.re));
    v = valueOf(fn, NL_COMPLEX128, 2, equal);
    NL_CHECK(v.re == 0 && v.im == 0);
    v = valueOf(fn, NL_FLOAT64, 2, huge);       /* the squares overflow */
    NL_CHECK_F64(v.re, ==, inf);
  }
  v = valueOf(NL_RED_VAR, NL_COMPLEX128, 3, plane);
  NL_CHECK_F64(v.re, ==, 7.0);                  /* (5 + 5 + 4) / 2 */
  v = valueOf(NL_RED_MEAN, NL_FLOAT64, 4, big); /* the sum overflows, as
                                                   in NumPy */
  NL_CHECK_F64(v.re, ==, inf);
}

/* A received layout: an axis with stride 0 (foreign memory) counts its
   element as often as the axis is long */
static void testStrideZero(void) {
  int64_t n = 3, shape[2] = {3, 200}, strides[2] = {8, 0};
  nl_ArrayStore s, v, out;
  double sum;
  int i;
  if (nl_arrayNew(&s.a, NL_FLOAT64, 1, &n, 0, NULL) != NL_OK)
    abort();
  for (i = 0; i < 3; i++)
    ((double *)nl_arrayData(&s.a))[i] = i + 1;
  if (nl_arrayView(&v.a, s.a.buffer, 0, NL_FLOAT64, 2, shape, strides,
                   NL_ARRAY_READONLY) != NL_OK
      || nl_arrayNew(&out.a, NL_FLOAT64, 1, &n, 0, NULL) != NL_OK)
    abort();
  NL_CHECK_I64(nl_reduceAll(&v.a, NL_RED_SUM, NULL, &sum), ==, NL_OK);
  NL_CHECK_F64(sum, ==, 1200);
  NL_CHECK_I64(nl_reduceAxis(&out.a, &v.a, 1, NL_RED_SUM, NULL, NULL), ==,
               NL_OK);
  for (i = 0; i < 3; i++)
    NL_CHECK_F64(((double *)nl_arrayData(&out.a))[i], ==, 200.0 * (i + 1));
  {                               /* the last of 3 rows, its first column */
    int64_t place[2] = {0, 0};
    NL_CHECK_I64(nl_reduceAll(&v.a, NL_RED_MAXLOC, NULL, place), ==, NL_OK);
    NL_CHECK(place[0] == 3 && place[1] == 1);
  }
  nl_arrayRelease(&out.a);
  nl_arrayRelease(&v.a);
  nl_arrayRelease(&s.a);
}

/* out shares memory with the array: a column, a row and the corner of the
   array itself, and out of memory before anything is written */
static void testOverlap(void) {
  static const int64_t shape[2] = {5, 7};
  int axis, where, fail;
  for (axis = 0; axis < 2; axis++)
    for (where = 0; where < 2; where++)
      for (fail = 0; fail < 2; fail++) {
        const int64_t n = shape[1 - axis], step = axis == 0 ? 40 : 8;
        const int64_t offset = where == 0 ? 0 : axis == 0 ? 4 * 8 : 6 * 40;
        double want[35], sum;
        nl_ArrayStore out;
        nl_MemStats m0, m1;
        Made a;
        int64_t i, j;
        int rc;
        if (!make(&a, NL_FLOAT64, 2, shape, 1))
          abort();
        fillRandom(a.a, 0);
        memcpy(want, nl_arrayData(a.a), sizeof want);
        for (j = 0; j < n && !fail; j++) {
          const double *x = (const double *)nl_arrayData(a.a)
            + (axis == 0 ? 5 * j : j);
          sum = x[0];
          for (i = 1; i < shape[axis]; i++)
            sum += x[axis == 0 ? i : 5 * i];    /* fewer than 8 */
          want[offset / 8 + j * (step / 8)] = sum;
        }
        NL_CHECK_I64(nl_arrayView(&out.a, a.a->buffer, offset, NL_FLOAT64,
                                  1, &n, &step, 0), ==, NL_OK);
        nl_memStats(&m0);
        if (fail)
          nl_testFailAlloc(1);
        rc = nl_reduceAxis(&out.a, a.a, axis, NL_RED_SUM, NULL, NULL);
        nl_testFailAlloc(0);
        nl_memStats(&m1);
        NL_CHECK_I64(rc, ==, fail ? NL_ENOMEM : NL_OK);
        NL_CHECK(memcmp(want, nl_arrayData(a.a), sizeof want) == 0);
        NL_CHECK_I64(m1.liveBytes, ==, m0.liveBytes);
        NL_CHECK_I64(m1.liveBuffers, ==, m0.liveBuffers);
        nl_arrayRelease(&out.a);
        drop(&a);
      }
}

/* Without shared memory nothing is allocated */
static void testNoAllocation(void) {
  static const int64_t shape[2] = {300, 200};
  nl_ArrayStore out;
  int64_t place[2];
  double sum;
  Made a;
  if (!make(&a, NL_FLOAT64, 2, shape, 0)
      || nl_arrayNew(&out.a, NL_COMPLEX128, 1, &shape[1], 0, NULL) != NL_OK)
    abort();
  fillRandom(a.a, 0);
  nl_testFailAlloc(1);
  NL_CHECK_I64(nl_reduceAxis(&out.a, a.a, 0, NL_RED_MEAN, NULL, NULL), ==,
               NL_OK);
  NL_CHECK_I64(nl_reduceAll(a.a, NL_RED_MEAN, NULL, &sum), ==, NL_OK);
  NL_CHECK_I64(nl_reduceAxis(&out.a, a.a, 0, NL_RED_STD, NULL, NULL), ==,
               NL_OK);
  NL_CHECK_I64(nl_reduceAll(a.a, NL_RED_STD, NULL, &sum), ==, NL_OK);
  NL_CHECK_I64(nl_reduceAxis(&out.a, a.a, 0, NL_RED_MINLOC, NULL, NULL), ==,
               NL_OK);
  NL_CHECK_I64(nl_reduceAll(a.a, NL_RED_MINLOC, NULL, place), ==, NL_OK);
  nl_testFailAlloc(0);
  nl_arrayRelease(&out.a);
  drop(&a);
}

/* A negative ddof is refused before anything is written, one beyond the
   number of elements gives NaN, and only var and std look at it */
static void testDdof(void) {
  static const int64_t shape[2] = {3, 1}, one = 1;
  const double x[3] = {1.0, 2.0, 6.0};          /* 4 + 1 + 9 = 14 */
  nl_ReduceOpts opts = {-1};
  nl_ArrayStore a, out;
  double value = 7.0;
  if (nl_arrayNew(&a.a, NL_FLOAT64, 2, shape, 0, NULL) != NL_OK
      || nl_arrayNew(&out.a, NL_FLOAT64, 1, &one, 0, NULL) != NL_OK)
    abort();
  memcpy(nl_arrayData(&a.a), x, sizeof x);
  NL_CHECK_I64(nl_reduceAll(&a.a, NL_RED_VAR, &opts, &value), ==,
               NL_EINVAL);
  NL_CHECK_I64(nl_reduceAxis(&out.a, &a.a, 0, NL_RED_STD, &opts, NULL), ==,
               NL_EINVAL);
  NL_CHECK_F64(value, ==, 7.0);
  for (opts.ddof = 0; opts.ddof < 5; opts.ddof++) {
    double mean;
    NL_CHECK_I64(nl_reduceAll(&a.a, NL_RED_VAR, &opts, &value), ==, NL_OK);
    if (opts.ddof < 3)
      NL_CHECK_F64(value, ==, 14.0 / (double)(3 - opts.ddof));
    else
      NL_CHECK(isnan(value));
    NL_CHECK_I64(nl_reduceAll(&a.a, NL_RED_MEAN, &opts, &mean), ==, NL_OK);
    NL_CHECK_F64(mean, ==, 3.0);
  }
  opts.ddof = INT64_MAX;
  NL_CHECK_I64(nl_reduceAxis(&out.a, &a.a, 0, NL_RED_STD, &opts, NULL), ==,
               NL_OK);
  NL_CHECK(isnan(*(const double *)nl_arrayData(&out.a)));
  nl_arrayRelease(&a.a);
  nl_arrayRelease(&out.a);
}

/* ---- Cumulative functions ------------------------------------------------ */

static long long cumCalls;

/* v[i] becomes the value of fn (NL_CUM_*) up to element i: one operation
   after the other, beginning with the first element */
static void refCum(int fn, int d, Value *v, int64_t n) {
  const int whole = kindOf(d) <= NL_KIND_INT;
  int64_t i;
  for (i = 1; i < n; i++) {
    const Value a = v[i - 1], x = v[i];
    if (whole) {
      const uint64_t p = (uint64_t)a.iv, q = (uint64_t)x.iv;
      const uint64_t u = fn == NL_CUM_SUM ? p + q : p * q;
      memcpy(&v[i].iv, &u, 8);
    } else if (fn == NL_CUM_SUM) {
      v[i].re = a.re + x.re;
      v[i].im = a.im + x.im;
    } else if (kindOf(d) == NL_KIND_FLOAT) {
      v[i].re = a.re * x.re;
    } else {
      v[i].re = a.re * x.re - a.im * x.im;
      v[i].im = a.re * x.im + a.im * x.re;
    }
  }
}

/* Writes the reference of every element of a into memory at the places that
   the elements of out have */
static void expectCum(const nl_Array *a, const nl_Array *out, int32_t axis,
                      int fn, char *memory) {
  const int64_t *shape = nl_arrayShape(a);
  const int result = nl_kernCum[fn][a->dtype].result;
  Value *list = (Value *)malloc((size_t)(shape[axis] + 1) * sizeof *list);
  int64_t idx[NL_MAXDIM] = {0}, i;
  int32_t k;
  if (list == NULL)
    abort();
  do {
    lineOf(a, axis, idx, list);
    refCum(fn, a->dtype, list, shape[axis]);
    for (i = 0; i < shape[axis]; i++) {
      idx[axis] = i;
      putValue(result, list[i], out->dtype,
               memory + (at(out, idx) - out->buffer->data));
    }
    idx[axis] = 0;
    for (k = 0; k < a->ndim; k++) {
      if (k == axis)
        continue;
      if (++idx[k] < shape[k])
        break;
      idx[k] = 0;
    }
  } while (k < a->ndim);
  free(list);
}

/* nl_cumulate against the reference, into an array of dtype to with a
   layout of its own, or into a itself (own, if the dtype allows it); the
   whole memory of the result is compared */
static void checkCum(const Made *v, int fn, int32_t axis, int to, int plain,
                     int own) {
  const nl_Array *a = v->a;
  Made out = *v;
  char *before, *memory;
  if (!own && !make(&out, to, a->ndim, nl_arrayShape(a), plain))
    abort();
  memory = out.a->buffer->data;
  before = (char *)malloc((size_t)out.bytes);
  if (before == NULL)
    abort();
  if (!own)
    memset(memory, 0x5a, (size_t)out.bytes);
  memcpy(before, memory, (size_t)out.bytes);
  if (nl_arrayCount(a) > 0)
    expectCum(a, out.a, axis, fn, before);
  nl_testFailAlloc(1);                          /* needs no memory */
  NL_CHECK_I64(nl_cumulate(out.a, a, axis, fn, NULL), ==, NL_OK);
  nl_testFailAlloc(0);
  NL_CHECK_MSG(memcmp(before, memory, (size_t)out.bytes) == 0,
               "axis %d of %d (length %" PRId64 "): cumulative %d, %s into "
               "%s%s", (int)axis, (int)a->ndim, nl_arrayShape(a)[axis], fn,
               nl_dtype(a->dtype)->name, nl_dtype(out.a->dtype)->name,
               own ? ", in place" : "");
  free(before);
  if (!own)
    drop(&out);
  cumCalls++;
}

static void testCumTable(void) {
  int fn, d;
  for (fn = 0; fn < NL_NCUM; fn++)
    for (d = 0; d < NL_NDTYPES; d++) {
      const nl_CumKern *k = &nl_kernCum[fn][d];
      const int want = d == NL_BOOL ? NL_INT64
        : nl_dtype(d)->cls == NL_CLASS_STORAGE ? NL_NOTYPE : d;
      NL_CHECK_I64(k->result, ==, want);
      NL_CHECK((k->run != NULL) == (want != NL_NOTYPE));
      if (k->run == NULL)
        continue;
      NL_CHECK_I64(k->row, ==, fn == NL_CUM_SUM ? NL_BIN_ADD : NL_BIN_MUL);
      NL_CHECK_I64(nl_kernBinaryResult[k->row][want][d], ==, want);
      NL_CHECK(nl_kernBinary[k->row][want][d] != NULL);
    }
}

/* Random shapes and layouts of small arrays, empty ones too, into every
   dtype that takes the result and in place */
static void testCumRandom(void) {
  static const int dtypes[4] = {NL_BOOL, NL_INT64, NL_FLOAT64,
                                NL_COMPLEX128};
  static const int64_t most[5] = {0, 1200, 40, 9, 6};
  int round;
  for (round = 0; round < 12000; round++) {
    const int d = dtypes[round % 4], fn = (int)rnd(0, NL_NCUM - 1);
    const int result = nl_kernCum[fn][d].result;
    const int32_t ndim = (int32_t)rnd(1, 4);
    int64_t shape[NL_MAXDIM];
    Made a;
    int32_t k, axis;
    int to = result;
    for (k = 0; k < ndim; k++)
      shape[k] = rnd(0, 9) == 0 ? rnd(0, 1) : rnd(1, most[ndim]);
    if (!make(&a, d, ndim, shape, rnd(0, 3) == 0))
      abort();
    fillRandom(a.a, fn == NL_CUM_PROD ? TAME : ORDER);
    axis = (int32_t)rnd(0, ndim - 1);
    if (rnd(0, 2) == 0)
      do {
        to = (int)rnd(result, NL_NDTYPES - 1);
      } while (!nl_dtypeSameKind(result, to));
    checkCum(&a, fn, axis, to, 0, 0);
    if (d == result)
      checkCum(&a, fn, axis, d, 0, 1);
    drop(&a);
  }
}

/* The lengths around a piece of 512 elements or sequences and around the
   limits for rows, along both axes of a matrix, of which one is short */
static void testCumLengths(void) {
  static const int64_t lengths[] = {1, 2, 3, 4, 5, 15, 16, 17, 511, 512, 513,
                                    1023, 1024, 1025, 1537};
  static const int64_t others[] = {1, 3, 4, 17, 513};
  static const int dtypes[4] = {NL_BOOL, NL_INT64, NL_FLOAT64,
                                NL_COMPLEX128};
  size_t i, j;
  int t, fn, plain;
  for (i = 0; i < sizeof lengths / sizeof lengths[0]; i++)
    for (j = 0; j < sizeof others / sizeof others[0]; j++)
      for (t = 0; t < 4 && (lengths[i] < 20 || others[j] < 20); t++)
        for (fn = 0; fn < NL_NCUM; fn++)
          for (plain = 0; plain < 2; plain++) {
            const int result = nl_kernCum[fn][dtypes[t]].result;
            int64_t shape[2];
            int32_t axis;
            shape[0] = lengths[i];
            shape[1] = others[j];
            for (axis = 0; axis < 2; axis++) {
              Made a;
              if (!make(&a, dtypes[t], 2, shape, plain))
                abort();
              fillRandom(a.a, fn == NL_CUM_PROD ? TAME : ORDER);
              checkCum(&a, fn, axis, result, plain, 0);
              checkCum(&a, fn, axis, NL_COMPLEX128, plain, 0);
              drop(&a);
            }
          }
}

/* out shares memory with the array but is another view: shifted by one,
   the other way round and transposed. The values are those of an array of
   its own; without memory for the temporary array nothing is written. */
static void testCumOverlap(void) {
  enum { N = 40 };
  static const int64_t shape[2] = {N, N};
  static const int64_t offsets[3] = {8, 8 * (N * N - 1), 0};
  static const int64_t strides[3][2] = {{8, 8 * (N + 1)}, {-8, -8 * N},
                                        {8 * N, 8}};
  static const int64_t normal[2] = {8, 8 * (N + 1)}, tight[2] = {8, 8 * N};
  const int64_t room = (N + 1) * (N + 1);
  int kind, fail, back;
  int32_t axis;
  for (kind = 0; kind < 3; kind++)
    for (axis = 0; axis < 2; axis++)
      for (back = 0; back < 2; back++)          /* a and out exchanged */
        for (fail = 0; fail < 2; fail++) {
          nl_ArrayStore whole, x, y;
          const nl_Array *a = back ? &y.a : &x.a, *out = back ? &x.a : &y.a;
          char *want = (char *)malloc((size_t)room * 8);
          nl_MemStats m0, m1;
          int rc;
          if (want == NULL
              || nl_arrayNew(&whole.a, NL_FLOAT64, 1, &room, 0, NULL)
              != NL_OK)
            abort();
          fillRandom(&whole.a, ORDER);
          if (nl_arrayView(&x.a, whole.a.buffer, 0, NL_FLOAT64, 2, shape,
                           kind == 0 ? normal : tight, 0) != NL_OK
              || nl_arrayView(&y.a, whole.a.buffer, offsets[kind],
                              NL_FLOAT64, 2, shape, strides[kind], 0)
              != NL_OK)
            abort();
          memcpy(want, nl_arrayData(&whole.a), (size_t)room * 8);
          if (!fail)
            expectCum(a, out, axis, NL_CUM_SUM, want);
          nl_memStats(&m0);
          if (fail)
            nl_testFailAlloc(1);
          rc = nl_cumulate(out, a, axis, NL_CUM_SUM, NULL);
          nl_testFailAlloc(0);
          nl_memStats(&m1);
          NL_CHECK_I64(rc, ==, fail ? NL_ENOMEM : NL_OK);
          NL_CHECK_MSG(memcmp(want, nl_arrayData(&whole.a),
                              (size_t)room * 8) == 0,
                       "overlap %d, axis %d, back %d", kind, (int)axis, back);
          NL_CHECK_I64(m1.liveBytes, ==, m0.liveBytes);
          NL_CHECK_I64(m1.liveBuffers, ==, m0.liveBuffers);
          nl_arrayRelease(&y.a);
          nl_arrayRelease(&x.a);
          nl_arrayRelease(&whole.a);
          free(want);
        }
}

/* The same view although the strides of an axis of length 1 differ: in
   place, without memory */
static void testCumInPlace(void) {
  static const int64_t shape[2] = {3, 1}, strides[2] = {8, 800};
  nl_ArrayStore a, v;
  double *x;
  if (nl_arrayNew(&a.a, NL_FLOAT64, 2, shape, 1, NULL) != NL_OK
      || nl_arrayView(&v.a, a.a.buffer, 0, NL_FLOAT64, 2, shape, strides, 0)
      != NL_OK)
    abort();
  x = (double *)(void *)nl_arrayData(&a.a);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 4.0;
  nl_testFailAlloc(1);
  NL_CHECK_I64(nl_cumulate(&v.a, &a.a, 0, NL_CUM_SUM, NULL), ==, NL_OK);
  nl_testFailAlloc(0);
  NL_CHECK(x[0] == 1.0 && x[1] == 3.0 && x[2] == 7.0);
  nl_arrayRelease(&v.a);
  nl_arrayRelease(&a.a);
}

static void testCumErrors(void) {
  static const int64_t shape[2] = {3, 4}, turned[2] = {4, 3};
  static const int64_t more[3] = {3, 4, 1};
  nl_ArrayStore a, out, other, none;
  int d;
  if (nl_arrayNew(&a.a, NL_FLOAT64, 2, shape, 1, NULL) != NL_OK
      || nl_arrayNew(&out.a, NL_FLOAT64, 2, shape, 1, NULL) != NL_OK)
    abort();
  NL_CHECK_I64(nl_cumulate(&out.a, &a.a, 0, 0, NULL), ==, NL_OK);
  NL_CHECK_I64(nl_cumulate(&out.a, &a.a, -1, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_cumulate(&out.a, &a.a, 2, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_cumulate(&out.a, &a.a, 0, -1, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_cumulate(&out.a, &a.a, 0, NL_NCUM, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_cumulate(NULL, &a.a, 0, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_cumulate(&out.a, NULL, 0, 0, NULL), ==, NL_EINVAL);
  if (nl_arrayNew(&other.a, NL_FLOAT64, 2, turned, 1, NULL) != NL_OK)
    abort();
  NL_CHECK_I64(nl_cumulate(&other.a, &a.a, 0, 0, NULL), ==, NL_ESHAPE);
  nl_arrayRelease(&other.a);
  if (nl_arrayNew(&other.a, NL_FLOAT64, 1, shape, 1, NULL) != NL_OK)
    abort();
  NL_CHECK_I64(nl_cumulate(&other.a, &a.a, 0, 0, NULL), ==, NL_ESHAPE);
  nl_arrayRelease(&other.a);
  if (nl_arrayNew(&other.a, NL_FLOAT64, 3, more, 1, NULL) != NL_OK)
    abort();
  NL_CHECK_I64(nl_cumulate(&other.a, &a.a, 0, 0, NULL), ==, NL_ESHAPE);
  nl_arrayRelease(&other.a);
  out.a.flags |= NL_ARRAY_READONLY;
  NL_CHECK_I64(nl_cumulate(&out.a, &a.a, 0, 0, NULL), ==, NL_EINVAL);
  out.a.flags &= ~(uint32_t)NL_ARRAY_READONLY;
  nl_arrayClone(&none.a, &a.a);
  nl_arrayRelease(&none.a);
  NL_CHECK_I64(nl_cumulate(&out.a, &none.a, 0, 0, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_cumulate(&none.a, &a.a, 0, 0, NULL), ==, NL_EINVAL);
  nl_arrayRelease(&out.a);
  for (d = 0; d < NL_NDTYPES; d++) {
    if (nl_arrayNew(&out.a, d, 2, shape, 1, NULL) != NL_OK)
      abort();
    NL_CHECK_I64(nl_cumulate(&out.a, &a.a, 0, 0, NULL), ==,
                 nl_dtypeSameKind(NL_FLOAT64, d) ? NL_OK : NL_EINVAL);
    if (nl_dtype(d)->cls == NL_CLASS_STORAGE)
      NL_CHECK_I64(nl_cumulate(&out.a, &out.a, 0, 0, NULL), ==, NL_EINVAL);
    nl_arrayRelease(&out.a);
  }
  nl_arrayRelease(&a.a);
}

/* ---- Errors -------------------------------------------------------------- */

static void testErrors(void) {
  static const int64_t shape[2] = {3, 4}, other[3] = {4, 1, 1};
  nl_ArrayStore out, a, small, none;
  double value = 7.0;
  int d;
  if (nl_arrayNew(&a.a, NL_FLOAT64, 2, shape, 1, NULL) != NL_OK
      || nl_arrayNew(&out.a, NL_FLOAT64, 1, &shape[1], 1, NULL) != NL_OK)
    abort();
  NL_CHECK_I64(nl_reduceAxis(&out.a, &a.a, 0, 0, NULL, NULL), ==, NL_OK);
  NL_CHECK_I64(nl_reduceAxis(&out.a, &a.a, 1, 0, NULL, NULL), ==, NL_ESHAPE);
  NL_CHECK_I64(nl_reduceAxis(&out.a, &a.a, -1, 0, NULL, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_reduceAxis(&out.a, &a.a, 2, 0, NULL, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_reduceAxis(&out.a, &a.a, 0, -1, NULL, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_reduceAxis(&out.a, &a.a, 0, NL_NREDUCE, NULL, NULL), ==,
               NL_EINVAL);
  NL_CHECK_I64(nl_reduceAxis(NULL, &a.a, 0, 0, NULL, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_reduceAxis(&out.a, NULL, 0, 0, NULL, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_reduceAll(&a.a, NL_NREDUCE, NULL, &value), ==, NL_EINVAL);
  NL_CHECK_I64(nl_reduceAll(&a.a, -1, NULL, &value), ==, NL_EINVAL);
  NL_CHECK_I64(nl_reduceAll(NULL, 0, NULL, &value), ==, NL_EINVAL);
  NL_CHECK_I64(nl_reduceAll(&a.a, 0, NULL, NULL), ==, NL_EINVAL);
  NL_CHECK_I64(nl_reduceAll(&a.a, NL_RED_ALL, NULL, &value), ==, NL_EINVAL);
  for (d = -1; d <= NL_NREDUCE; d++) {
    const int locates = d == NL_RED_MINLOC || d == NL_RED_MAXLOC;
    NL_CHECK_I64(nl_reduceLocates(d), ==, locates);
    NL_CHECK_I64(nl_reduceNeedsElement(d), ==,
                 d == NL_RED_MIN || d == NL_RED_MAX || locates);
  }
  /* three axes, and two of another length */
  if (nl_arrayNew(&small.a, NL_FLOAT64, 3, other, 1, NULL) != NL_OK)
    abort();
  NL_CHECK_I64(nl_reduceAxis(&small.a, &a.a, 0, 0, NULL, NULL), ==, NL_ESHAPE);
  nl_arrayRelease(&small.a);
  if (nl_arrayNew(&small.a, NL_FLOAT64, 2, other, 1, NULL) != NL_OK)
    abort();
  NL_CHECK_I64(nl_reduceAxis(&small.a, &a.a, 0, 0, NULL, NULL), ==, NL_ESHAPE);
  NL_CHECK_I64(nl_reduceAxis(&small.a, &a.a, 1, 0, NULL, NULL), ==, NL_ESHAPE);
  nl_arrayRelease(&small.a);
  /* the axis with its whole length instead of 1 */
  if (nl_arrayNew(&small.a, NL_FLOAT64, 2, shape, 1, NULL) != NL_OK)
    abort();
  NL_CHECK_I64(nl_reduceAxis(&small.a, &a.a, 0, 0, NULL, NULL), ==, NL_ESHAPE);
  NL_CHECK_I64(nl_reduceAxis(&small.a, &a.a, 1, 0, NULL, NULL), ==, NL_ESHAPE);
  nl_arrayRelease(&small.a);
  /* read-only, released, a dtype that does not take the result */
  out.a.flags |= NL_ARRAY_READONLY;
  NL_CHECK_I64(nl_reduceAxis(&out.a, &a.a, 0, 0, NULL, NULL), ==, NL_EINVAL);
  out.a.flags &= ~(uint32_t)NL_ARRAY_READONLY;
  nl_arrayClone(&none.a, &a.a);
  nl_arrayRelease(&none.a);
  NL_CHECK_I64(nl_reduceAll(&none.a, 0, NULL, &value), ==, NL_EINVAL);
  NL_CHECK_I64(nl_reduceAxis(&out.a, &none.a, 0, 0, NULL, NULL), ==,
               NL_EINVAL);
  nl_arrayRelease(&out.a);
  NL_CHECK_I64(nl_reduceAxis(&out.a, &a.a, 0, 0, NULL, NULL), ==, NL_EINVAL);
  for (d = 0; d < NL_NDTYPES; d++) {
    nl_ArrayStore src;
    if (nl_arrayNew(&out.a, d, 1, &shape[1], 1, NULL) != NL_OK
        || nl_arrayNew(&src.a, d, 2, shape, 1, NULL) != NL_OK)
      abort();
    NL_CHECK_I64(nl_reduceAxis(&out.a, &a.a, 0, 0, NULL, NULL), ==,
                 nl_dtypeSameKind(NL_FLOAT64, d) ? NL_OK : NL_EINVAL);
    if (nl_kernReduce[0][d].run == NULL) {      /* a storage type */
      NL_CHECK_I64(nl_reduceAll(&src.a, 0, NULL, &value), ==, NL_EINVAL);
      NL_CHECK_I64(nl_reduceAxis(&out.a, &src.a, 0, 0, NULL, NULL), ==,
                   NL_EINVAL);
    }
    nl_arrayRelease(&src.a);
    nl_arrayRelease(&out.a);
  }
  NL_CHECK_F64(value, ==, 7.0);
  nl_arrayRelease(&a.a);
}

int main(void) {
  NL_RUN(testTable);
  NL_RUN(testRandom);
  NL_RUN(testLengths);
  NL_RUN(testLong);
  NL_RUN(testDecided);
  NL_RUN(testPlaces);
  NL_RUN(testSpecial);
  NL_RUN(testStrideZero);
  NL_RUN(testOverlap);
  NL_RUN(testNoAllocation);
  NL_RUN(testDdof);
  NL_RUN(testErrors);
  NL_RUN(testCumTable);
  NL_RUN(testCumRandom);
  NL_RUN(testCumLengths);
  NL_RUN(testCumOverlap);
  NL_RUN(testCumInPlace);
  NL_RUN(testCumErrors);
  printf("test_core_reduce: %lld whole arrays, %lld along an axis, %lld "
         "cumulative\n", allCalls, axisCalls, cumCalls);
  return nlt_finish();
}
