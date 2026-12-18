/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** val-iter (PLAN.md, phase 0; design sections 9 and 10, #80, #165,
** #225, #228): elementwise functions on strided N-D views. A plain
** program on the backend layer (MKL static, ILP64, sequential), no Lua: the
** iterator belongs to the C core, which is tested without Lua (design
** section 15, item 3). It carries the prototype of the iterator's loop
** structure (planMake, planEach, the cursor of the buffered walk) and of
** the three ways a VML function can run on a view that is not one
** contiguous block:
**
**   direct  the iterator hands each inner run to VML by the rule of
**           #225: increments 1 through the plain variant, float64 with
**           positive increments through the I variant, everything else
**           through a buffer for this run
**   buffer  the iterator gathers the operands across runs into buffers
**           of B elements, calls the plain variant on each block and
**           scatters the result back
**   copy    "copy first": the buffer as large as the whole view
**
** plus auto, the rule chosen for the core (#228, see WAY_AUTO below),
** and of the own kernels (add, div, sqrt, complex mul, div and abs),
** which run on each inner run with byte strides, with a loop of their
** own for contiguous runs. Groups:
**
**   iter   the iterator against the plain mathematics of random N-D
**          views (1 to 4 axes, gaps, negative strides, permuted axes,
**          stride 0 inputs, in place), every way, every element bit for
**          bit, nothing else written; the plans of the timed layouts
**   bits   15 VML functions and 6 own kernels on the layouts below,
**          every way and buffer size, buffers also misaligned: bit for
**          bit against one contiguous call on the same values
**   time   run time per element of each way on the layouts, large
**          arrays (INFO lines)
**   sweep  run time over the buffer size and over the length of the
**          inner runs (INFO lines)
**   info   MKL version
**
** Every view lies in a region filled with a filler value; a call must
** change exactly the elements it writes (checked byte for byte against a
** snapshot). One line per check (OK/FAIL) or measurement (INFO), read by
** val_iter.lua. The program is single-threaded; the random state is a
** plain static.
**
** Usage: iter iter|bits|time|sweep|info
*/

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mkl.h"

#if !defined(MKL_ILP64)
#error "iter.c needs MKL_ILP64 (from MKL::MKL)"
#endif
_Static_assert(sizeof(MKL_INT) == 8, "MKL_INT must have 64 bits (ILP64)");
_Static_assert(sizeof(MKL_Complex16) == 16, "MKL_Complex16: 16 bytes");

#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))

/* The VML mode of numlu's backend (design section 10) */
#define VML_MODE (VML_HA | VML_ERRMODE_IGNORE)

/* Largest increment and length of one I variant call (#225) */
#define VML_I_MAX ((int64_t)0x7fffffff)

/* Axes of a view in this prototype, and of a plan (tiling adds two) */
#define MAXDIM 4
#define MAXAX (MAXDIM + 2)

/* Operands of one call: 0 the output, 1 and 2 the inputs */
#define MAXOP 3

/* Filler between and around the elements of a view */
static const double FILL = 1000003.0;

/* ------------------------------------------------------------------------
** Output
*/

static void out(const char *tag, const char *fmt, ...) {
  va_list ap;
  printf("%s ", tag);
  va_start(ap, fmt);
  vprintf(fmt, ap);
  va_end(ap);
  printf("\n");
  fflush(stdout);
}

/* Cases of one check, reported in one line; the first failure in full */
typedef struct {
  long cases;
  long fails;
  char first[400];
} tally;

static void tallyCase(tally *t, int ok, const char *fmt, ...) {
  t->cases++;
  if (!ok && t->fails++ == 0) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(t->first, sizeof t->first, fmt, ap);
    va_end(ap);
  }
}

static void tallyReport(const tally *t, const char *what) {
  if (t->fails == 0)
    out("OK", "%s: %ld cases", what, t->cases);
  else
    out("FAIL", "%s: %ld of %ld cases wrong, first: %s", what, t->fails,
        t->cases, t->first);
}

static void fatal(const char *what) {
  out("FAIL", "%s", what);
  exit(1);
}

/* ------------------------------------------------------------------------
** Random numbers (splitmix64), clock, aligned memory
*/

static uint64_t rngState = 20261218;

static uint64_t rngNext(void) {
  uint64_t z = (rngState += 0x9e3779b97f4a7c15u);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
  return z ^ (z >> 31);
}

/* Integer in [0, k) */
static int64_t rngInt(int64_t k) {
  return (int64_t)(rngNext() % (uint64_t)k);
}

/* Uniform in [lo, hi) */
static double rngUniform(double lo, double hi) {
  return lo + (hi - lo) * (double)(rngNext() >> 11) * 0x1p-53;
}

/* Seconds of a monotonic clock */
static double now(void) {
#if defined(_WIN32)
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
#else
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
#endif
}

/* 64-byte aligned memory, as nl_alloc will give it */
static void *alignedAlloc(size_t bytes) {
  size_t size = (bytes + 63) / 64 * 64;
  if (size == 0)
    size = 64;
#if defined(_WIN32)
  return _aligned_malloc(size, 64);
#else
  return aligned_alloc(64, size);
#endif
}

static void alignedFree(void *p) {
#if defined(_WIN32)
  _aligned_free(p);
#else
  free(p);
#endif
}

/* ------------------------------------------------------------------------
** Regions and views. A region is one block of doubles filled with FILL;
** a snapshot copies it, the test writes the expected values into the
** snapshot and compares byte for byte after the call. A view is an N-D
** numlu view: the address of its element 1, the shape and the strides in
** bytes, either sign or 0 (inputs only); w is the number of doubles per
** element (1 float64, 2 complex128). The logical order is column order.
*/

typedef struct {
  double *mem;
  int64_t count;
  double *snap;
} region;

typedef struct {
  char *p;
  int ndim;
  int w;
  int64_t n[MAXDIM];
  int64_t s[MAXDIM];
} view;

static void regionInit(region *r, int64_t count) {
  int64_t i;
  r->count = count;
  r->snap = NULL;
  r->mem = alignedAlloc((size_t)count * sizeof(double));
  if (r->mem == NULL)
    fatal("no memory for a region");
  for (i = 0; i < count; i++)
    r->mem[i] = FILL;
}

static void regionFree(region *r) {
  alignedFree(r->mem);
  free(r->snap);
  r->mem = r->snap = NULL;
}

static void regionSnap(region *r) {
  free(r->snap);
  r->snap = malloc((size_t)r->count * sizeof(double));
  if (r->snap == NULL)
    fatal("no memory for a snapshot");
  memcpy(r->snap, r->mem, (size_t)r->count * sizeof(double));
}

/* Index of the first double that differs from the snapshot, or -1 */
static int64_t regionDiff(const region *r) {
  int64_t i;
  if (memcmp(r->mem, r->snap, (size_t)r->count * sizeof(double)) == 0)
    return -1;
  for (i = 0; i < r->count; i++)
    if (memcmp(r->mem + i, r->snap + i, sizeof(double)) != 0)
      return i;
  return -1;
}

static int64_t viewSize(const view *v) {
  int64_t k, n = 1;
  for (k = 0; k < v->ndim; k++)
    n *= v->n[k];
  return n;
}

static size_t elemSize(int w) {
  return (size_t)w * sizeof(double);
}

/* Moves idx to the next logical index (column order); 0 at the end */
static int nextIndex(const view *v, int64_t idx[]) {
  int k;
  for (k = 0; k < v->ndim; k++) {
    if (++idx[k] < v->n[k])
      return 1;
    idx[k] = 0;
  }
  return 0;
}

static char *elemAt(const view *v, const int64_t idx[]) {
  char *p = v->p;
  int k;
  for (k = 0; k < v->ndim; k++)
    p += idx[k] * v->s[k];
  return p;
}

/* Copies the elements of v in logical order to dst (contiguous) or from
   src into v */
static void viewGather(const view *v, double *dst) {
  int64_t idx[MAXDIM] = {0}, i = 0;
  size_t es = elemSize(v->w);
  if (viewSize(v) == 0)
    return;
  do
    memcpy((char *)dst + (size_t)i++ * es, elemAt(v, idx), es);
  while (nextIndex(v, idx));
}

/* Writes the values (logical order) into the snapshot of region r at the
   addresses of the elements of v */
static void snapPut(region *r, const view *v, const double *src) {
  int64_t idx[MAXDIM] = {0}, i = 0;
  size_t es = elemSize(v->w);
  if (viewSize(v) == 0)
    return;
  do {
    char *a = elemAt(v, idx);
    memcpy((char *)r->snap + (a - (char *)r->mem),
           (const char *)src + (size_t)i++ * es, es);
  } while (nextIndex(v, idx));
}

/* Fills the elements of v with uniform values in [lo, hi) */
static void viewRandom(const view *v, double lo, double hi) {
  int64_t idx[MAXDIM] = {0};
  if (viewSize(v) == 0)
    return;
  do {
    double *a = (double *)elemAt(v, idx);
    int j;
    for (j = 0; j < v->w; j++)
      a[j] = rngUniform(lo, hi);
  } while (nextIndex(v, idx));
}

/* A view on region r: element 1 at double offset off, the strides in
   elements of the view's type */
static view viewOn(const region *r, int64_t off, int w, int ndim,
                   const int64_t n[], const int64_t s[]) {
  view v;
  int k;
  memset(&v, 0, sizeof v);
  v.p = (char *)(r->mem + off);
  v.ndim = ndim;
  v.w = w;
  for (k = 0; k < ndim; k++) {
    v.n[k] = n[k];
    v.s[k] = s[k] * (int64_t)elemSize(w);
  }
  return v;
}

/* A new column-major array of the shape of v, alone in region r (two
   fillers before and after) */
static view viewFresh(region *r, const view *v, int w) {
  int64_t s[MAXDIM], c = 1;
  int k;
  for (k = 0; k < v->ndim; k++) {
    s[k] = c;
    c *= v->n[k];
  }
  regionInit(r, c * w + 4 * w);
  return viewOn(r, 2 * w, w, v->ndim, v->n, s);
}

/* ------------------------------------------------------------------------
** The iterator. planMake turns the views of one elementwise call (same
** shape; inputs may have stride 0) into a plan: axes of length 1
** dropped; an axis turned round where the output's stride is negative
** and no input's stride is positive (an elementwise function does not
** care about the order); axes sorted by the absolute stride of the
** output (or of the first input); neighbouring axes merged where every
** operand steps on evenly. Axis 0 of the plan is the inner run. A
** view with no element gives size 0.
*/

typedef struct {
  int nop;
  int ndim;
  int64_t size;
  int64_t n[MAXAX];
  int64_t s[MAXOP][MAXAX];
  char *p[MAXOP];
} plan;

enum { ORDER_OUTPUT, ORDER_INPUT };

static void planMake(plan *it, int nop, const view *const v[], int order) {
  int k, j, op, key = order == ORDER_INPUT ? 1 : 0;
  it->nop = nop;
  it->ndim = 0;
  it->size = viewSize(v[0]);
  for (op = 0; op < nop; op++)
    it->p[op] = v[op]->p;
  for (k = 0; k < v[0]->ndim; k++) {
    if (v[0]->n[k] == 1)
      continue;
    it->n[it->ndim] = v[0]->n[k];
    for (op = 0; op < nop; op++)
      it->s[op][it->ndim] = v[op]->s[k];
    it->ndim++;
  }
  /* turn round */
  for (k = 0; k < it->ndim; k++) {
    int turn = it->s[0][k] < 0;
    for (op = 1; op < nop; op++)
      if (it->s[op][k] > 0)
        turn = 0;
    if (!turn)
      continue;
    for (op = 0; op < nop; op++) {
      it->p[op] += (it->n[k] - 1) * it->s[op][k];
      it->s[op][k] = -it->s[op][k];
    }
  }
  /* sort (insertion sort, stable) */
  for (k = 1; k < it->ndim; k++)
    for (j = k; j > 0; j--) {
      int64_t a = llabs(it->s[key][j - 1]), b = llabs(it->s[key][j]), t;
      if (a <= b)
        break;
      t = it->n[j];
      it->n[j] = it->n[j - 1];
      it->n[j - 1] = t;
      for (op = 0; op < nop; op++) {
        t = it->s[op][j];
        it->s[op][j] = it->s[op][j - 1];
        it->s[op][j - 1] = t;
      }
    }
  /* merge */
  if (it->ndim > 1) {
    int m = 0;
    for (k = 1; k < it->ndim; k++) {
      int even = 1;
      for (op = 0; op < nop; op++)
        if (it->s[op][k] != it->s[op][m] * it->n[m])
          even = 0;
      if (even)
        it->n[m] *= it->n[k];
      else {
        m++;
        it->n[m] = it->n[k];
        for (op = 0; op < nop; op++)
          it->s[op][m] = it->s[op][k];
      }
    }
    it->ndim = m + 1;
  }
  /* no axis left: one element */
  if (it->ndim == 0) {
    it->ndim = 1;
    it->n[0] = 1;
    for (op = 0; op < nop; op++)
      it->s[op][0] = (int64_t)elemSize(v[op]->w);
  }
}

static int64_t planRuns(const plan *it) {
  return it->size == 0 ? 0 : it->size / it->n[0];
}

/* 1 if an input steps more slowly along the inner axis than along axis
   1, so that the inner runs read it across (a transposed view with a
   column-major result) */
static int planAcross(const plan *it) {
  int op;
  if (it->ndim < 2)
    return 0;
  for (op = 1; op < it->nop; op++)
    if (it->s[op][1] != 0 && llabs(it->s[op][1]) < llabs(it->s[op][0]))
      return 1;
  return 0;
}

/* Tiles of T x T elements over axes 0 and 1: up to three plans, the
   tiles (axes: T, T, tiles along 0, tiles along 1, the rest) and the two
   strips that are left over. Returns the number of plans. */
static int planTile(const plan *it, int64_t T, plan out[3]) {
  int64_t n0 = it->n[0], n1 = it->n[1], q0 = n0 / T * T, q1 = n1 / T * T;
  int cnt = 0, op, k;
  if (it->ndim < 2 || it->ndim + 2 > MAXAX || q0 == 0 || q1 == 0) {
    out[0] = *it;
    return 1;
  }
  /* the tiles */
  out[cnt] = *it;
  out[cnt].ndim = it->ndim + 2;
  out[cnt].size = it->size / (n0 * n1) * q0 * q1;
  out[cnt].n[0] = T;
  out[cnt].n[1] = T;
  out[cnt].n[2] = q0 / T;
  out[cnt].n[3] = q1 / T;
  for (op = 0; op < it->nop; op++) {
    out[cnt].s[op][0] = it->s[op][0];
    out[cnt].s[op][1] = it->s[op][1];
    out[cnt].s[op][2] = T * it->s[op][0];
    out[cnt].s[op][3] = T * it->s[op][1];
  }
  for (k = 2; k < it->ndim; k++) {
    out[cnt].n[k + 2] = it->n[k];
    for (op = 0; op < it->nop; op++)
      out[cnt].s[op][k + 2] = it->s[op][k];
  }
  cnt++;
  /* rows q0 + 1 ... n0 of every column */
  if (n0 > q0) {
    out[cnt] = *it;
    out[cnt].n[0] = n0 - q0;
    out[cnt].size = it->size / n0 * (n0 - q0);
    for (op = 0; op < it->nop; op++)
      out[cnt].p[op] += q0 * it->s[op][0];
    cnt++;
  }
  /* rows 1 ... q0 of columns q1 + 1 ... n1 */
  if (n1 > q1) {
    out[cnt] = *it;
    out[cnt].n[0] = q0;
    out[cnt].n[1] = n1 - q1;
    out[cnt].size = it->size / (n0 * n1) * q0 * (n1 - q1);
    for (op = 0; op < it->nop; op++)
      out[cnt].p[op] += q1 * it->s[op][1];
    cnt++;
  }
  return cnt;
}

/* The function of one inner run: n elements, addresses and strides in
   bytes of every operand */
typedef void (*runFn)(void *ctx, int64_t n, char *const p[],
                      const int64_t s[]);

/* Calls f for every inner run of the plan */
static void planEach(const plan *it, runFn f, void *ctx) {
  int64_t idx[MAXAX] = {0}, s0[MAXOP];
  char *p[MAXOP];
  int k, op;
  if (it->size == 0)
    return;
  for (op = 0; op < it->nop; op++) {
    p[op] = it->p[op];
    s0[op] = it->s[op][0];
  }
  for (;;) {
    f(ctx, it->n[0], p, s0);
    for (k = 1; k < it->ndim; k++) {
      idx[k]++;
      for (op = 0; op < it->nop; op++)
        p[op] += it->s[op][k];
      if (idx[k] < it->n[k])
        break;
      for (op = 0; op < it->nop; op++)
        p[op] -= it->n[k] * it->s[op][k];
      idx[k] = 0;
    }
    if (k >= it->ndim)
      return;
  }
}

/* The cursor of the buffered walk: the position in the inner run and the
   indices of the outer axes, with the address of the run's start */
typedef struct {
  int64_t idx[MAXAX];
  char *base[MAXOP];
} cursor;

static void cursorStart(const plan *it, cursor *c) {
  int op;
  memset(c->idx, 0, sizeof c->idx);
  for (op = 0; op < it->nop; op++)
    c->base[op] = it->p[op];
}

/* Moves the cursor m elements on; whole runs along axis 1 in one step */
static void cursorAdvance(const plan *it, cursor *c, int64_t m) {
  while (m > 0) {
    int64_t left = it->n[0] - c->idx[0], q = 1;
    int k, op;
    if (m < left) {
      c->idx[0] += m;
      return;
    }
    m -= left;
    c->idx[0] = 0;
    if (it->ndim > 1) {
      int64_t whole = m / it->n[0], more = it->n[1] - c->idx[1] - 1;
      if (whole > more)
        whole = more;
      q += whole;
      m -= whole * it->n[0];
    }
    for (k = 1; k < it->ndim; k++) {
      int64_t step = k == 1 ? q : 1;
      c->idx[k] += step;
      for (op = 0; op < it->nop; op++)
        c->base[op] += step * it->s[op][k];
      if (c->idx[k] < it->n[k])
        break;
      for (op = 0; op < it->nop; op++)
        c->base[op] -= it->n[k] * it->s[op][k];
      c->idx[k] = 0;
    }
  }
}

/* Copies runs x len elements of size es between a buffer and strided
   runs (element stride s, run stride s1) */
static void copyRuns(char *buf, char *q, int64_t len, int64_t s,
                     int64_t runs, int64_t s1, size_t es, int toBuf) {
  int64_t i, j;
  double *b = (double *)buf;
  if (es == sizeof(double)) {
    for (j = 0; j < runs; j++) {
      char *e = q + j * s1;
      if (toBuf)
        for (i = 0; i < len; i++, e += s)
          *b++ = *(const double *)e;
      else
        for (i = 0; i < len; i++, e += s)
          *(double *)e = *b++;
    }
  } else {
    for (j = 0; j < runs; j++) {
      char *e = q + j * s1;
      if (toBuf)
        for (i = 0; i < len; i++, e += s, b += 2) {
          b[0] = ((const double *)e)[0];
          b[1] = ((const double *)e)[1];
        }
      else
        for (i = 0; i < len; i++, e += s, b += 2) {
          ((double *)e)[0] = b[0];
          ((double *)e)[1] = b[1];
        }
    }
  }
}

/* Copies m elements of operand op from the cursor's position on between
   the buffer and the views (the cursor itself does not move): the rest
   of a run, then whole runs along axis 1 in one loop */
static void cursorCopy(const plan *it, const cursor *c0, int64_t m, int op,
                       char *buf, size_t es, int toBuf) {
  cursor c = *c0;
  while (m > 0) {
    int64_t len = it->n[0] - c.idx[0], runs = 1;
    if (len > m)
      len = m;
    else if (c.idx[0] == 0 && it->ndim > 1) {
      runs = m / len;
      if (runs > it->n[1] - c.idx[1])
        runs = it->n[1] - c.idx[1];
    }
    if (runs == 1 && it->s[op][0] == (int64_t)es) {
      char *q = c.base[op] + c.idx[0] * it->s[op][0];
      if (toBuf)
        memcpy(buf, q, (size_t)len * es);
      else
        memcpy(q, buf, (size_t)len * es);
    } else
      copyRuns(buf, c.base[op] + c.idx[0] * it->s[op][0], len,
               it->s[op][0], runs, runs > 1 ? it->s[op][1] : 0, es, toBuf);
    buf += (size_t)(len * runs) * es;
    m -= len * runs;
    cursorAdvance(it, &c, len * runs);
  }
}

/* ------------------------------------------------------------------------
** Own kernels: one function per inner run, byte strides, a loop of its
** own where every operand is contiguous (the generator will write both
** forms). No restrict (G34): the output may be an input.
*/

typedef struct {
  double re;
  double im;
} cplx;

#define D(p) (*(double *)(p))
#define CD(p) (*(const double *)(p))
#define Z(p) (*(cplx *)(p))
#define CZ(p) (*(const cplx *)(p))

static int contig(int nop, const int64_t s[], const size_t es[]) {
  int op;
  for (op = 0; op < nop; op++)
    if (s[op] != (int64_t)es[op])
      return 0;
  return 1;
}

static const size_t ES_D3[] = {8, 8, 8}, ES_Z3[] = {16, 16, 16},
  ES_DZ[] = {8, 16};

static void kAdd(void *ctx, int64_t n, char *const p[], const int64_t s[]) {
  int64_t i;
  (void)ctx;
  if (contig(3, s, ES_D3)) {
    double *r = (double *)p[0];
    const double *a = (const double *)p[1], *b = (const double *)p[2];
    for (i = 0; i < n; i++)
      r[i] = a[i] + b[i];
  } else {
    char *r = p[0], *a = p[1], *b = p[2];
    for (i = 0; i < n; i++, r += s[0], a += s[1], b += s[2])
      D(r) = CD(a) + CD(b);
  }
}

static void kDiv(void *ctx, int64_t n, char *const p[], const int64_t s[]) {
  int64_t i;
  (void)ctx;
  if (contig(3, s, ES_D3)) {
    double *r = (double *)p[0];
    const double *a = (const double *)p[1], *b = (const double *)p[2];
    for (i = 0; i < n; i++)
      r[i] = a[i] / b[i];
  } else {
    char *r = p[0], *a = p[1], *b = p[2];
    for (i = 0; i < n; i++, r += s[0], a += s[1], b += s[2])
      D(r) = CD(a) / CD(b);
  }
}

static void kSqrt(void *ctx, int64_t n, char *const p[],
                  const int64_t s[]) {
  int64_t i;
  (void)ctx;
  if (contig(2, s, ES_D3)) {
    double *r = (double *)p[0];
    const double *a = (const double *)p[1];
    for (i = 0; i < n; i++)
      r[i] = sqrt(a[i]);
  } else {
    char *r = p[0], *a = p[1];
    for (i = 0; i < n; i++, r += s[0], a += s[1])
      D(r) = sqrt(CD(a));
  }
}

/* Complex product (ac - bd) + (ad + bc)i (design section 2) */
static cplx zmul(cplx x, cplx y) {
  cplx r;
  r.re = x.re * y.re - x.im * y.im;
  r.im = x.re * y.im + x.im * y.re;
  return r;
}

/* Complex quotient by Smith's method (design section 2) */
static cplx zdiv(cplx x, cplx y) {
  cplx q;
  if (fabs(y.re) >= fabs(y.im)) {
    double r = y.im / y.re, d = y.re + y.im * r;
    q.re = (x.re + x.im * r) / d;
    q.im = (x.im - x.re * r) / d;
  } else {
    double r = y.re / y.im, d = y.re * r + y.im;
    q.re = (x.re * r + x.im) / d;
    q.im = (x.im * r - x.re) / d;
  }
  return q;
}

static void kZmul(void *ctx, int64_t n, char *const p[],
                  const int64_t s[]) {
  int64_t i;
  (void)ctx;
  if (contig(3, s, ES_Z3)) {
    cplx *r = (cplx *)p[0];
    const cplx *a = (const cplx *)p[1], *b = (const cplx *)p[2];
    for (i = 0; i < n; i++)
      r[i] = zmul(a[i], b[i]);
  } else {
    char *r = p[0], *a = p[1], *b = p[2];
    for (i = 0; i < n; i++, r += s[0], a += s[1], b += s[2])
      Z(r) = zmul(CZ(a), CZ(b));
  }
}

static void kZdiv(void *ctx, int64_t n, char *const p[],
                  const int64_t s[]) {
  int64_t i;
  (void)ctx;
  if (contig(3, s, ES_Z3)) {
    cplx *r = (cplx *)p[0];
    const cplx *a = (const cplx *)p[1], *b = (const cplx *)p[2];
    for (i = 0; i < n; i++)
      r[i] = zdiv(a[i], b[i]);
  } else {
    char *r = p[0], *a = p[1], *b = p[2];
    for (i = 0; i < n; i++, r += s[0], a += s[1], b += s[2])
      Z(r) = zdiv(CZ(a), CZ(b));
  }
}

/* Complex abs through hypot (design section 9): float64 output */
static void kZabs(void *ctx, int64_t n, char *const p[],
                  const int64_t s[]) {
  int64_t i;
  (void)ctx;
  if (contig(2, s, ES_DZ)) {
    double *r = (double *)p[0];
    const cplx *a = (const cplx *)p[1];
    for (i = 0; i < n; i++)
      r[i] = hypot(a[i].re, a[i].im);
  } else {
    char *r = p[0], *a = p[1];
    for (i = 0; i < n; i++, r += s[0], a += s[1])
      D(r) = hypot(CZ(a).re, CZ(a).im);
  }
}

typedef struct {
  const char *name;
  runFn f;
  int nin;
  int wout;
  int win;
  double lo;
  double hi;
} kernFun;

static const kernFun KERNS[] = {
  {"add", kAdd, 2, 1, 1, -100.0, 100.0},
  {"div", kDiv, 2, 1, 1, 0.5, 100.0},
  {"sqrt", kSqrt, 1, 1, 1, 0.0, 1000.0},
  {"zmul", kZmul, 2, 2, 2, -100.0, 100.0},
  {"zdiv", kZdiv, 2, 2, 2, -100.0, 100.0},
  {"zabs", kZabs, 1, 1, 2, -100.0, 100.0},
};

/* ------------------------------------------------------------------------
** VML: the plain variant on contiguous blocks, the I variant on one run
** (float64 only), and the three ways of section 10 on a plan
*/

typedef void (*vmlDI)(const MKL_INT n, const double a[], const MKL_INT inca,
                      double r[], const MKL_INT incr, MKL_INT64 mode);
typedef void (*vmlD)(const MKL_INT n, const double a[], double r[],
                     MKL_INT64 mode);
typedef void (*vmlZ)(const MKL_INT n, const MKL_Complex16 a[],
                     MKL_Complex16 r[], MKL_INT64 mode);
typedef void (*vmlDDI)(const MKL_INT n, const double a[], const MKL_INT inca,
                       const double b[], const MKL_INT incb, double r[],
                       const MKL_INT incr, MKL_INT64 mode);
typedef void (*vmlDD)(const MKL_INT n, const double a[], const double b[],
                      double r[], MKL_INT64 mode);

/* One VML function: float64 with one input (di, d), with two inputs
   (ddi, dd) or complex128 with one input (z) */
typedef struct {
  const char *name;
  vmlDI di;
  vmlD d;
  vmlDDI ddi;
  vmlDD dd;
  vmlZ z;
  double lo;
  double hi;
} vmlFun;

static const vmlFun VML_FUNS[] = {
  {"vmdExp", vmdExpI, vmdExp, NULL, NULL, NULL, -20.0, 20.0},
  {"vmdLn", vmdLnI, vmdLn, NULL, NULL, NULL, 0.001, 1000.0},
  {"vmdLog10", vmdLog10I, vmdLog10, NULL, NULL, NULL, 0.001, 1000.0},
  {"vmdSin", vmdSinI, vmdSin, NULL, NULL, NULL, -100.0, 100.0},
  {"vmdCos", vmdCosI, vmdCos, NULL, NULL, NULL, -100.0, 100.0},
  {"vmdTanh", vmdTanhI, vmdTanh, NULL, NULL, NULL, -10.0, 10.0},
  {"vmdAtan", vmdAtanI, vmdAtan, NULL, NULL, NULL, -100.0, 100.0},
  {"vmdErf", vmdErfI, vmdErf, NULL, NULL, NULL, -5.0, 5.0},
  {"vmdCbrt", vmdCbrtI, vmdCbrt, NULL, NULL, NULL, -1000.0, 1000.0},
  {"vmdPow", NULL, NULL, vmdPowI, vmdPow, NULL, 0.1, 10.0},
  {"vmdAtan2", NULL, NULL, vmdAtan2I, vmdAtan2, NULL, -10.0, 10.0},
  {"vmzExp", NULL, NULL, NULL, NULL, vmzExp, -20.0, 20.0},
  {"vmzLn", NULL, NULL, NULL, NULL, vmzLn, -100.0, 100.0},
  {"vmzSqrt", NULL, NULL, NULL, NULL, vmzSqrt, -100.0, 100.0},
  {"vmzSin", NULL, NULL, NULL, NULL, vmzSin, -10.0, 10.0},
};

static const vmlFun *findVml(const char *name) {
  int k;
  for (k = 0; k < COUNT(VML_FUNS); k++)
    if (strcmp(VML_FUNS[k].name, name) == 0)
      return &VML_FUNS[k];
  return NULL;
}

static int vmlInputs(const vmlFun *fn) {
  return fn->dd ? 2 : 1;
}

static int vmlW(const vmlFun *fn) {
  return fn->z ? 2 : 1;
}

/* Range of the second input: exponents of Pow in [-5, 5) */
static double vmlBLo(const vmlFun *fn) {
  return fn->dd == vmdPow ? -5.0 : fn->lo;
}

static double vmlBHi(const vmlFun *fn) {
  return fn->dd == vmdPow ? 5.0 : fn->hi;
}

/* r := f(a, b) on n contiguous elements */
static void vmlPlain(const vmlFun *fn, int64_t n, char *r, const char *a,
                     const char *b) {
  if (fn->d)
    fn->d((MKL_INT)n, (const double *)a, (double *)r, VML_MODE);
  else if (fn->dd)
    fn->dd((MKL_INT)n, (const double *)a, (const double *)b, (double *)r,
           VML_MODE);
  else
    fn->z((MKL_INT)n, (const MKL_Complex16 *)a, (MKL_Complex16 *)r,
          VML_MODE);
}

/* The I variant on one run with positive increments (elements) up to
   VML_I_MAX, in pieces of at most VML_I_MAX elements */
static void vmlStrided(const vmlFun *fn, int64_t n, char *r, int64_t ir,
                       const char *a, int64_t ia, const char *b,
                       int64_t ib) {
  int64_t k;
  for (k = 0; k < n; k += VML_I_MAX) {
    int64_t nb = n - k < VML_I_MAX ? n - k : VML_I_MAX;
    double *qr = (double *)r + k * ir;
    const double *qa = (const double *)a + k * ia;
    if (fn->di)
      fn->di((MKL_INT)nb, qa, (MKL_INT)ia, qr, (MKL_INT)ir, VML_MODE);
    else
      fn->ddi((MKL_INT)nb, qa, (MKL_INT)ia, (const double *)b + k * ib,
              (MKL_INT)ib, qr, (MKL_INT)ir, VML_MODE);
  }
}

/* Buffers of one call: B elements per operand, each at an offset of off
   bytes from a 64-byte boundary (a test of alignment) */
typedef struct {
  int64_t B;
  char *mem[MAXOP];
  char *buf[MAXOP];
} buffers;

static void buffersInit(buffers *bf, int64_t B, size_t es, size_t off) {
  int op;
  bf->B = B;
  for (op = 0; op < MAXOP; op++) {
    bf->mem[op] = alignedAlloc((size_t)B * es + off);
    if (bf->mem[op] == NULL)
      fatal("no memory for a buffer");
    bf->buf[op] = bf->mem[op] + off;
  }
}

static void buffersFree(buffers *bf) {
  int op;
  for (op = 0; op < MAXOP; op++)
    alignedFree(bf->mem[op]);
}

/* The way "direct": the rule of #225 on each run; a run that fits
   neither variant goes through the buffer */
typedef struct {
  const vmlFun *fn;
  buffers *bf;
  long plainRuns;
  long iRuns;
  long bufferRuns;
} directCtx;

static void directRun(void *ctx, int64_t n, char *const p[],
                      const int64_t s[]) {
  directCtx *d = ctx;
  const vmlFun *fn = d->fn;
  int two = vmlInputs(fn) == 2, op, nop = two ? 3 : 2;
  int64_t es = (int64_t)elemSize(vmlW(fn)), k;
  int pos = 1, unit = 1;
  for (op = 0; op < nop; op++) {
    if (s[op] != es)
      unit = 0;
    if (s[op] <= 0 || s[op] / es > VML_I_MAX)
      pos = 0;
  }
  if (unit) {
    vmlPlain(fn, n, p[0], p[1], two ? p[2] : NULL);
    d->plainRuns++;
    return;
  }
  if (fn->z == NULL && pos) {
    vmlStrided(fn, n, p[0], s[0] / es, p[1], s[1] / es, two ? p[2] : NULL,
               two ? s[2] / es : 0);
    d->iRuns++;
    return;
  }
  d->bufferRuns++;
  for (k = 0; k < n; k += d->bf->B) {
    int64_t m = n - k < d->bf->B ? n - k : d->bf->B;
    for (op = 1; op < nop; op++)
      copyRuns(d->bf->buf[op], p[op] + k * s[op], m, s[op], 1, 0,
               (size_t)es, 1);
    vmlPlain(fn, m, d->bf->buf[0], d->bf->buf[1],
             two ? d->bf->buf[2] : NULL);
    copyRuns(d->bf->buf[0], p[0] + k * s[0], m, s[0], 1, 0, (size_t)es, 0);
  }
}

/* The way "buffer": gathered across runs, B elements per block */
static void vmlBuffered(const vmlFun *fn, const plan *it, buffers *bf) {
  size_t es = elemSize(vmlW(fn));
  int two = vmlInputs(fn) == 2, op;
  int64_t done = 0;
  cursor c;
  cursorStart(it, &c);
  while (done < it->size) {
    int64_t m = it->size - done < bf->B ? it->size - done : bf->B;
    for (op = 1; op < it->nop; op++)
      cursorCopy(it, &c, m, op, bf->buf[op], es, 1);
    vmlPlain(fn, m, bf->buf[0], bf->buf[1], two ? bf->buf[2] : NULL);
    cursorCopy(it, &c, m, 0, bf->buf[0], es, 0);
    cursorAdvance(it, &c, m);
    done += m;
  }
}

/* The plan as it is, or in tiles of T x T if an input is read across
   (T > 0) or always (T < 0, a test of planTile) */
static int planSplit(const plan *it, int64_t T, plan out[3]) {
  if (T < 0 || (T > 0 && planAcross(it)))
    return planTile(it, T < 0 ? -T : T, out);
  out[0] = *it;
  return 1;
}

/* The ways by number: direct, buffer, copy (a buffer of the whole size,
   allocated per call) and auto, the rule for the core (#228): inner runs
   of at least AUTO_RUN elements with every operand contiguous -> the
   plain variant per run; everything else -> the buffer across runs, in
   tiles of AUTO_TILE x AUTO_TILE where an input is read across. Auto
   never calls an I variant: on the maintainer's Windows machine (AVX2)
   the buffer was faster than the I variant in every measured case with
   step 2, and so the defects M1 and M2 of design section 15 do not
   matter. */
enum { WAY_DIRECT, WAY_BUFFER, WAY_COPY, WAY_AUTO };
static const char *const WAY_NAMES[] = {"direct", "buffer", "copy", "auto"};

#define AUTO_TILE 32
#define AUTO_RUN 64
#define AUTO_BUFFER 1024

/* r := f(a, b) on the plan by a way: buffers of B elements at an offset
   of off bytes from a 64-byte boundary, tiles of T x T (planSplit); d,
   if not NULL, counts the runs of the way direct */
static void vmlWay(const vmlFun *fn, const plan *it, int way, int64_t B,
                   size_t off, int64_t T, directCtx *d) {
  plan parts[3];
  int cnt, k, auto_ = way == WAY_AUTO;
  size_t es = elemSize(vmlW(fn));
  directCtx own;
  if (auto_) {
    T = planAcross(it) ? AUTO_TILE : 0;
    B = AUTO_BUFFER;
  }
  cnt = planSplit(it, T, parts);
  if (d == NULL)
    d = &own;
  memset(d, 0, sizeof *d);
  d->fn = fn;
  for (k = 0; k < cnt; k++) {
    buffers bf;
    if (parts[k].size == 0)
      continue;
    if (auto_) {
      int op, unit = T == 0 && parts[k].n[0] >= AUTO_RUN;
      for (op = 0; op < parts[k].nop; op++)
        if (parts[k].s[op][0] != (int64_t)es)
          unit = 0;
      way = unit ? WAY_DIRECT : WAY_BUFFER;
    }
    buffersInit(&bf, way == WAY_COPY ? parts[k].size : B, es, off);
    if (way == WAY_DIRECT) {
      d->bf = &bf;
      planEach(&parts[k], directRun, d);
    } else
      vmlBuffered(fn, &parts[k], &bf);
    buffersFree(&bf);
  }
}

/* An own kernel on the plan, in tiles as in vmlWay (T_AUTO: tiles of
   AUTO_TILE x AUTO_TILE where an input is read across) */
#define T_AUTO INT64_MAX

static void kernWay(const kernFun *kf, const plan *it, int64_t T) {
  plan parts[3];
  int cnt, k;
  if (T == T_AUTO)
    T = AUTO_TILE;
  cnt = planSplit(it, T, parts);
  for (k = 0; k < cnt; k++)
    planEach(&parts[k], kf->f, NULL);
}

/* ------------------------------------------------------------------------
** Layouts: the views of the timed and checked cases. Each makes the
** input views a and b (b only for two inputs) with their own regions
** and the output r, a new column-major array unless the layout says
** otherwise. big: about 2^20 elements; otherwise a few thousand.
*/

typedef struct {
  region ra;
  region rb;
  region rr;
  view a;
  view b;
  view r;
  int inplace;
} cas;

typedef struct {
  const char *name;
  int binaryOnly;
} layoutInfo;

enum {
  L_CONTIG, L_STRIDE2, L_FLIP, L_STRIDE16, L_BLOCK, L_SHORT, L_TRANS,
  L_TRANSK, L_PERM, L_BCOL, L_BROW, L_INPLACE2
};

static const layoutInfo LAYOUTS[] = {
  {"contiguous", 0},
  {"stride 2", 0},
  {"flipped", 0},
  {"stride 16", 0},
  {"block A(1:m-24, 1:n-24)", 0},
  {"short runs A(1:4, :) of 8 rows", 0},
  {"transposed, result column-major", 0},
  {"transposed, result transposed", 0},
  {"permuted (2, 3, 1), result column-major", 0},
  {"broadcast column v(:, 1:n) + A", 1},
  {"broadcast row v(1:m, :) + A", 1},
  {"stride 2 in place", 0},
};

/* A view of the layout on a new region; w doubles per element */
static view layoutView(int id, int big, int w, region *rg) {
  int64_t N = big ? (int64_t)1 << 20 : 4099;
  int64_t M = big ? 1024 : 67, Nc = big ? 1024 : 61;
  int64_t n[MAXDIM], s[MAXDIM];
  switch (id) {
  case L_CONTIG:
    n[0] = N;
    s[0] = 1;
    regionInit(rg, (N + 4) * w);
    return viewOn(rg, 2 * w, w, 1, n, s);
  case L_STRIDE2:
  case L_INPLACE2:
    n[0] = N;
    s[0] = 2;
    regionInit(rg, (2 * N + 4) * w);
    return viewOn(rg, 2 * w, w, 1, n, s);
  case L_FLIP:
    n[0] = N;
    s[0] = -1;
    regionInit(rg, (N + 4) * w);
    return viewOn(rg, (N + 1) * w, w, 1, n, s);
  case L_STRIDE16:
    n[0] = big ? (int64_t)1 << 18 : 1001;
    s[0] = 16;
    regionInit(rg, (16 * n[0] + 4) * w);
    return viewOn(rg, 2 * w, w, 1, n, s);
  case L_BLOCK:
    n[0] = M - 24;
    n[1] = Nc - 24;
    s[0] = 1;
    s[1] = M;
    regionInit(rg, (M * Nc + 4) * w);
    return viewOn(rg, (2 + 3 + 5 * M) * w, w, 2, n, s);
  case L_SHORT:
    n[0] = 4;
    n[1] = big ? (int64_t)1 << 18 : 1000;
    s[0] = 1;
    s[1] = 8;
    regionInit(rg, (8 * n[1] + 4) * w);
    return viewOn(rg, 2 * w, w, 2, n, s);
  case L_TRANS:
  case L_TRANSK:
  case L_BCOL:
  case L_BROW:
    /* the transpose of an Nc x M column-major matrix */
    n[0] = M;
    n[1] = Nc;
    s[0] = id == L_TRANS || id == L_TRANSK ? Nc : 1;
    s[1] = id == L_TRANS || id == L_TRANSK ? 1 : M;
    regionInit(rg, (M * Nc + 4) * w);
    return viewOn(rg, 2 * w, w, 2, n, s);
  case L_PERM:
    /* permute(2, 3, 1) of a column-major P x Q x R array: axes Q, R, P */
    {
      int64_t P = big ? 64 : 5, Q = big ? 128 : 6, R = big ? 128 : 7;
      n[0] = Q;
      n[1] = R;
      n[2] = P;
      s[0] = P;
      s[1] = P * Q;
      s[2] = 1;
      regionInit(rg, (P * Q * R + 4) * w);
      return viewOn(rg, 2 * w, w, 3, n, s);
    }
  default:
    fatal("unknown layout");
  }
  return viewOn(rg, 0, w, 0, n, s); /* not reached */
}

/* Makes the case of a layout: inputs with values in [lo, hi) and
   [blo, bhi), output */
static void casMake(cas *c, int id, int big, int win, int wout, int nin,
                    double lo, double hi, double blo, double bhi) {
  memset(c, 0, sizeof *c);
  c->a = layoutView(id, big, win, &c->ra);
  viewRandom(&c->a, lo, hi);
  if (nin == 2) {
    if (id == L_BCOL || id == L_BROW) {
      /* a vector, stretched over the other axis through stride 0 */
      int64_t len = c->a.n[id == L_BCOL ? 0 : 1];
      regionInit(&c->rb, (len + 4) * win);
      c->b = c->a;
      c->b.p = (char *)(c->rb.mem + 2 * win);
      c->b.s[0] = id == L_BCOL ? (int64_t)elemSize(win) : 0;
      c->b.s[1] = id == L_BCOL ? 0 : (int64_t)elemSize(win);
    } else
      c->b = layoutView(id, big, win, &c->rb);
    viewRandom(&c->b, blo, bhi);
  }
  if (id == L_INPLACE2 && win == wout) {
    c->r = c->a;
    c->inplace = 1;
  } else if (id == L_TRANSK) {
    /* the result in the layout of the input: a transposed new array */
    c->r = layoutView(id, big, wout, &c->rr);
  } else
    c->r = viewFresh(&c->rr, &c->a, wout);
}

static void casFree(cas *c) {
  if (!c->inplace)
    regionFree(&c->rr);
  regionFree(&c->ra);
  if (c->rb.mem)
    regionFree(&c->rb);
}

static void casPlan(const cas *c, plan *it, int nin, int order) {
  const view *v[MAXOP];
  v[0] = &c->r;
  v[1] = &c->a;
  v[2] = &c->b;
  planMake(it, nin + 1, v, order);
}

static region *casOutRegion(cas *c) {
  return c->inplace ? &c->ra : &c->rr;
}

/* ------------------------------------------------------------------------
** Expected values: the same function in one contiguous call on the
** values gathered in logical order. The case's output region gets the
** values in its snapshot.
*/

typedef struct {
  double *a;
  double *b;
  double *r;
} refData;

static void refGather(const cas *c, int nin, refData *rd, int wout) {
  int64_t n = viewSize(&c->a);
  rd->a = malloc((size_t)(n > 0 ? n : 1) * elemSize(c->a.w));
  rd->b = malloc((size_t)(n > 0 ? n : 1) * elemSize(c->a.w));
  rd->r = malloc((size_t)(n > 0 ? n : 1) * elemSize(wout));
  if (rd->a == NULL || rd->b == NULL || rd->r == NULL)
    fatal("no memory for expected values");
  viewGather(&c->a, rd->a);
  if (nin == 2)
    viewGather(&c->b, rd->b);
}

static void refFree(refData *rd) {
  free(rd->a);
  free(rd->b);
  free(rd->r);
}

static void refVml(const vmlFun *fn, const cas *c, refData *rd) {
  int64_t n = viewSize(&c->a);
  refGather(c, vmlInputs(fn), rd, vmlW(fn));
  if (n > 0)
    vmlPlain(fn, n, (char *)rd->r, (const char *)rd->a,
             (const char *)rd->b);
}

static void refKern(const kernFun *kf, const cas *c, refData *rd) {
  int64_t n = viewSize(&c->a);
  char *p[MAXOP];
  int64_t s[MAXOP];
  refGather(c, kf->nin, rd, kf->wout);
  p[0] = (char *)rd->r;
  p[1] = (char *)rd->a;
  p[2] = (char *)rd->b;
  s[0] = (int64_t)elemSize(kf->wout);
  s[1] = s[2] = (int64_t)elemSize(kf->win);
  if (n > 0)
    kf->f(NULL, n, p, s);
}

/* Snapshots of all regions, expected output put in; after the call every
   region must equal its snapshot */
static void casExpect(cas *c, const refData *rd) {
  regionSnap(&c->ra);
  if (c->rb.mem)
    regionSnap(&c->rb);
  if (!c->inplace)
    regionSnap(&c->rr);
  snapPut(casOutRegion(c), &c->r, rd->r);
}

static int casSame(cas *c) {
  return regionDiff(&c->ra) < 0 && (c->rb.mem == NULL
                                    || regionDiff(&c->rb) < 0)
    && (c->inplace || regionDiff(&c->rr) < 0);
}

/* ------------------------------------------------------------------------
** iter: the iterator against the plain mathematics of random views
*/

/* A random view of shape n on a new region: per axis a step of 1 to 3
   in a parent of its own axis order, random sign, gaps around */
static view randomView(region *rg, int w, int ndim, const int64_t n[]) {
  int64_t P[MAXDIM], ps[MAXDIM], step[MAXDIM], c = 1, off = 0;
  int perm[MAXDIM], k;
  view v;
  memset(&v, 0, sizeof v);
  for (k = 0; k < ndim; k++)
    perm[k] = k;
  for (k = ndim - 1; k > 0; k--) {
    int j = (int)rngInt(k + 1), t = perm[k];
    perm[k] = perm[j];
    perm[j] = t;
  }
  /* parent axis perm[k] carries view axis k */
  for (k = 0; k < ndim; k++) {
    step[k] = 1 + rngInt(3);
    P[perm[k]] = (n[k] > 0 ? n[k] : 1) * step[k] + rngInt(3);
  }
  for (k = 0; k < ndim; k++) {
    ps[k] = c;
    c *= P[k];
  }
  regionInit(rg, (c + 4) * w);
  v.ndim = ndim;
  v.w = w;
  for (k = 0; k < ndim; k++) {
    int64_t st = step[k] * ps[perm[k]];
    v.n[k] = n[k];
    if (rngInt(3) == 0 && n[k] > 0) {
      off += (n[k] - 1) * st;
      st = -st;
    }
    v.s[k] = st * (int64_t)elemSize(w);
  }
  v.p = (char *)(rg->mem + (2 + off) * w);
  return v;
}

/* The ways checked on random views: own kernel through planEach, or a
   VML function through one of the three ways */
static void iterRandom(void) {
  static const char *const vmls[] = {"vmdExp", "vmdPow", "vmzExp"};
  static const int64_t Bs[] = {1, 2, 3, 5, 8, 64};
  static const int64_t Ts[] = {0, 0, -1, -2, -3, T_AUTO};
  int f, way, k;
  for (f = 0; f < COUNT(KERNS) + COUNT(vmls); f++) {
    const kernFun *kf = f < COUNT(KERNS) ? &KERNS[f] : NULL;
    const vmlFun *fn = kf ? NULL : findVml(vmls[f - COUNT(KERNS)]);
    int nin = kf ? kf->nin : vmlInputs(fn);
    int win = kf ? kf->win : vmlW(fn), wout = kf ? kf->wout : win;
    double lo = kf ? kf->lo : fn->lo, hi = kf ? kf->hi : fn->hi;
    for (way = 0; way < (kf ? 1 : 4); way++) {
      tally t = {0};
      char what[200];
      for (k = 0; k < 400; k++) {
        cas c;
        refData rd;
        plan it;
        int ndim = 1 + (int)rngInt(MAXDIM), j, mode = (int)rngInt(3);
        int64_t n[MAXDIM], B = Bs[rngInt(COUNT(Bs))];
        int64_t T = Ts[rngInt(COUNT(Ts))];
        for (j = 0; j < ndim; j++)
          n[j] = rngInt(12) == 0 ? (rngInt(4) == 0 ? 0 : 1) : 1 + rngInt(6);
        memset(&c, 0, sizeof c);
        c.a = randomView(&c.ra, win, ndim, n);
        viewRandom(&c.a, lo, hi);
        if (nin == 2) {
          c.b = randomView(&c.rb, win, ndim, n);
          for (j = 0; j < ndim; j++)
            if (rngInt(4) == 0)
              c.b.s[j] = 0;
          viewRandom(&c.b, -5.0, 5.0);
        }
        if (mode == 2 && win == wout) {
          c.r = c.a;
          c.inplace = 1;
        } else if (mode == 1)
          c.r = randomView(&c.rr, wout, ndim, n);
        else
          c.r = viewFresh(&c.rr, &c.a, wout);
        if (kf)
          refKern(kf, &c, &rd);
        else
          refVml(fn, &c, &rd);
        casExpect(&c, &rd);
        casPlan(&c, &it, nin, ORDER_OUTPUT);
        if (kf)
          kernWay(kf, &it, T);
        else
          vmlWay(fn, &it, way, B, 0, T == T_AUTO ? 0 : T, NULL);
        tallyCase(&t, casSame(&c), "ndim %d, shape %lld %lld %lld %lld, "
                  "output %s, B %lld, T %lld", ndim, (long long)n[0],
                  (long long)(ndim > 1 ? n[1] : 1),
                  (long long)(ndim > 2 ? n[2] : 1),
                  (long long)(ndim > 3 ? n[3] : 1),
                  mode == 2 && c.inplace ? "in place"
                  : mode == 1 ? "strided" : "new", (long long)B,
                  T == T_AUTO ? -99LL : (long long)T);
        refFree(&rd);
        casFree(&c);
      }
      if (kf)
        snprintf(what, sizeof what, "iter %s through the iterator on "
                 "random views", kf->name);
      else
        snprintf(what, sizeof what, "iter %s, way %s, on random views",
                 fn->name, WAY_NAMES[way]);
      tallyReport(&t, what);
    }
  }
}

/* The plans of the big layouts: number and length of the inner runs */
static void iterPlans(void) {
  static const struct {
    int id;
    int nin;
    int64_t runs;
    int64_t len;
  } want[] = {
    {L_CONTIG, 1, 1, 1 << 20},
    {L_STRIDE2, 1, 1, 1 << 20},
    {L_FLIP, 1, 1, 1 << 20},
    {L_BLOCK, 1, 1000, 1000},
    {L_SHORT, 1, 1 << 18, 4},
    {L_TRANS, 1, 1024, 1024},
    {L_TRANSK, 1, 1, 1 << 20},
    {L_PERM, 1, 64, 128 * 128},
    {L_BCOL, 2, 1024, 1024},
    {L_BROW, 2, 1024, 1024},
    {L_INPLACE2, 1, 1, 1 << 20},
  };
  int k;
  for (k = 0; k < COUNT(want); k++) {
    cas c;
    plan it;
    int64_t es = 8;
    char b[40] = "";
    casMake(&c, want[k].id, 1, 1, 1, want[k].nin, 0.0, 1.0, 0.0, 1.0);
    casPlan(&c, &it, want[k].nin, ORDER_OUTPUT);
    if (want[k].nin == 2)
      snprintf(b, sizeof b, ", input 2: %lld", (long long)(it.s[2][0] / es));
    if (planRuns(&it) == want[k].runs && it.n[0] == want[k].len)
      out("OK", "iter plan of \"%s\": %lld runs of %lld elements, inner "
          "strides output %lld, input 1: %lld%s", LAYOUTS[want[k].id].name,
          (long long)planRuns(&it), (long long)it.n[0],
          (long long)(it.s[0][0] / es), (long long)(it.s[1][0] / es), b);
    else
      out("FAIL", "iter plan of \"%s\": %lld runs of %lld elements, "
          "expected %lld of %lld", LAYOUTS[want[k].id].name,
          (long long)planRuns(&it), (long long)it.n[0],
          (long long)want[k].runs, (long long)want[k].len);
    casFree(&c);
  }
}

static void groupIter(void) {
  iterRandom();
  iterPlans();
}

/* ------------------------------------------------------------------------
** bits: every layout, way and buffer size against the contiguous call
*/

static const int64_t BITS_B[] = {1, 3, 7, 64, 1000, 1024, 4096};

static void bitsVml(const vmlFun *fn) {
  int id, nin = vmlInputs(fn), w = vmlW(fn), bi, off;
  tally t = {0};
  long direct[3] = {0, 0, 0};
  char what[240];
  for (id = 0; id < COUNT(LAYOUTS); id++) {
    if (LAYOUTS[id].binaryOnly && nin == 1)
      continue;
    /* direct, then buffer and copy with every size, aligned and not,
       without and with tiles of 16 x 16 */
    for (bi = -2; bi <= COUNT(BITS_B); bi++)
      for (off = 0; off <= 8 * 3; off += 8) {
        cas c;
        refData rd;
        plan it;
        int way = bi == -2 ? WAY_AUTO : bi < 0 ? WAY_DIRECT
          : bi == COUNT(BITS_B) ? WAY_COPY : WAY_BUFFER;
        int64_t B = bi >= 0 && bi < COUNT(BITS_B) ? BITS_B[bi] : 1024;
        int64_t T = off >= 16 ? 16 : 0;
        if ((way == WAY_DIRECT && off % 16) || (way == WAY_AUTO && off))
          continue;
        casMake(&c, id, 0, w, w, nin, fn->lo, fn->hi, vmlBLo(fn),
                vmlBHi(fn));
        refVml(fn, &c, &rd);
        casExpect(&c, &rd);
        casPlan(&c, &it, nin, ORDER_OUTPUT);
        {
          directCtx d;
          vmlWay(fn, &it, way, B, (size_t)(off % 16), T, &d);
          if (way == WAY_DIRECT) {
            direct[0] += d.plainRuns;
            direct[1] += d.iRuns;
            direct[2] += d.bufferRuns;
          }
          /* auto never calls an I variant */
          tallyCase(&t, casSame(&c) && (way != WAY_AUTO || d.iRuns == 0),
                    "layout \"%s\", way %s, B %lld, offset %d, T %lld%s",
                    LAYOUTS[id].name, WAY_NAMES[way], (long long)B,
                    off % 16, (long long)T, d.iRuns && way == WAY_AUTO
                    ? " (auto called an I variant)" : "");
        }
        refFree(&rd);
        casFree(&c);
      }
  }
  snprintf(what, sizeof what, "bits %s bit-identical with the contiguous "
           "call in every layout and way (direct: %ld plain, %ld I, %ld "
           "buffered runs)", fn->name, direct[0], direct[1], direct[2]);
  tallyReport(&t, what);
}

static void bitsKern(const kernFun *kf) {
  int id, T;
  tally t = {0};
  char what[200];
  for (id = 0; id < COUNT(LAYOUTS); id++)
    for (T = 0; T <= 32; T += 16) {
      cas c;
      refData rd;
      plan it;
      if (LAYOUTS[id].binaryOnly && kf->nin == 1)
        continue;
      casMake(&c, id, 0, kf->win, kf->wout, kf->nin, kf->lo, kf->hi, kf->lo,
              kf->hi);
      refKern(kf, &c, &rd);
      casExpect(&c, &rd);
      casPlan(&c, &it, kf->nin, ORDER_OUTPUT);
      kernWay(kf, &it, T == 32 ? T_AUTO : T);
      tallyCase(&t, casSame(&c), "layout \"%s\", T %d", LAYOUTS[id].name,
                T);
      refFree(&rd);
      casFree(&c);
    }
  snprintf(what, sizeof what, "bits own kernel %s bit-identical with the "
           "contiguous loop in every layout", kf->name);
  tallyReport(&t, what);
}

/* FNV-1a over the bytes of the results of one contiguous call on fixed
   data (the same seed for every function): the runner and the checks
   compare these between compilers, instruction sets and systems */
static void bitsHash(const vmlFun *fn, const kernFun *kf) {
  static const int64_t n = 4099;
  cas c;
  refData rd;
  uint64_t h = 0xcbf29ce484222325u;
  size_t k, bytes;
  int w = fn ? vmlW(fn) : kf->win;
  rngState = 4242;
  casMake(&c, L_CONTIG, 0, w, fn ? w : kf->wout, fn ? vmlInputs(fn)
          : kf->nin, fn ? fn->lo : kf->lo, fn ? fn->hi : kf->hi,
          fn ? vmlBLo(fn) : kf->lo, fn ? vmlBHi(fn) : kf->hi);
  if (fn)
    refVml(fn, &c, &rd);
  else
    refKern(kf, &c, &rd);
  bytes = (size_t)n * elemSize(fn ? w : kf->wout);
  for (k = 0; k < bytes; k++) {
    h ^= ((const unsigned char *)rd.r)[k];
    h *= 0x100000001b3u;
  }
  out("INFO", "hash %s%s %016llx (results of %lld random values)",
      fn ? "" : "own ", fn ? fn->name : kf->name, (unsigned long long)h,
      (long long)n);
  refFree(&rd);
  casFree(&c);
}

static void groupBits(void) {
  int k;
  for (k = 0; k < COUNT(VML_FUNS); k++)
    bitsVml(&VML_FUNS[k]);
  for (k = 0; k < COUNT(KERNS); k++)
    bitsKern(&KERNS[k]);
  for (k = 0; k < COUNT(VML_FUNS); k++)
    bitsHash(&VML_FUNS[k], NULL);
  for (k = 0; k < COUNT(KERNS); k++)
    bitsHash(NULL, &KERNS[k]);
}

/* ------------------------------------------------------------------------
** time: run time per element, the best of several repetitions
*/

typedef void (*timedFn)(void *ctx);

/* Nanoseconds per element: at least 3 runs and 0.1 s, the fastest */
static double timeIt(timedFn f, void *ctx, int64_t n) {
  double best = 1e30, total = 0.0;
  int reps = 0;
  f(ctx); /* warm up: page faults, caches */
  while (reps < 3 || (total < 0.1 && reps < 1000)) {
    double t0 = now(), dt;
    f(ctx);
    dt = now() - t0;
    total += dt;
    if (dt < best)
      best = dt;
    reps++;
  }
  return best * 1e9 / (double)(n > 0 ? n : 1);
}

typedef struct {
  const vmlFun *fn;
  const kernFun *kf;
  plan it;
  int way;
  int64_t B;
  int64_t T;
} timedCall;

static void timedRun(void *ctx) {
  timedCall *tc = ctx;
  if (tc->fn)
    vmlWay(tc->fn, &tc->it, tc->way, tc->B, 0, tc->T, NULL);
  else
    kernWay(tc->kf, &tc->it, tc->T);
}

/* ns per element of one way on a case */
static double timeWay(const cas *c, const vmlFun *fn, const kernFun *kf,
                      int order, int way, int64_t B, int64_t T) {
  timedCall tc;
  memset(&tc, 0, sizeof tc);
  tc.fn = fn;
  tc.kf = kf;
  tc.way = way;
  tc.B = B;
  tc.T = T;
  casPlan(c, &tc.it, fn ? vmlInputs(fn) : kf->nin, order);
  return timeIt(timedRun, &tc, tc.it.size);
}

/* ns per element of the contiguous call on n elements of the function */
static double timeContig(const vmlFun *fn, const kernFun *kf, int64_t n) {
  cas c;
  int nin = fn ? vmlInputs(fn) : kf->nin;
  int win = fn ? vmlW(fn) : kf->win, wout = fn ? win : kf->wout;
  double ns;
  memset(&c, 0, sizeof c);
  c.a.ndim = 1;
  c.a.n[0] = n;
  c.r = viewFresh(&c.rr, &c.a, wout);
  c.a = viewFresh(&c.ra, &c.a, win);
  viewRandom(&c.a, fn ? fn->lo : kf->lo, fn ? fn->hi : kf->hi);
  if (nin == 2) {
    c.b = viewFresh(&c.rb, &c.a, win);
    viewRandom(&c.b, fn ? vmlBLo(fn) : kf->lo, fn ? vmlBHi(fn) : kf->hi);
  }
  ns = timeWay(&c, fn, kf, ORDER_OUTPUT, WAY_DIRECT, 1024, 0);
  casFree(&c);
  return ns;
}

/* The tile size of the time group */
#define TILE 32

static void timeVml(const vmlFun *fn, int id) {
  cas c;
  plan it;
  int nin = vmlInputs(fn), w = vmlW(fn), way;
  double ns[4], ref;
  directCtx d;
  char tiles[160] = "";
  casMake(&c, id, 1, w, w, nin, fn->lo, fn->hi, vmlBLo(fn), vmlBHi(fn));
  for (way = 0; way < 4; way++)
    ns[way] = timeWay(&c, fn, NULL, ORDER_OUTPUT, way, 1024, 0);
  casPlan(&c, &it, nin, ORDER_OUTPUT);
  vmlWay(fn, &it, WAY_DIRECT, 1024, 0, 0, &d);
  ref = timeContig(fn, NULL, it.size);
  if (planAcross(&it))
    snprintf(tiles, sizeof tiles, "; in tiles of %d x %d: direct %.2f, "
             "buffer 1024 %.2f; axes by the input: direct %.2f, buffer "
             "1024 %.2f", TILE, TILE,
             timeWay(&c, fn, NULL, ORDER_OUTPUT, WAY_DIRECT, 1024, TILE),
             timeWay(&c, fn, NULL, ORDER_OUTPUT, WAY_BUFFER, 1024, TILE),
             timeWay(&c, fn, NULL, ORDER_INPUT, WAY_DIRECT, 1024, 0),
             timeWay(&c, fn, NULL, ORDER_INPUT, WAY_BUFFER, 1024, 0));
  out("INFO", "time %s \"%s\" (%lld runs of %lld; direct: %s): "
      "contiguous %.2f, auto %.2f, direct %.2f, buffer 1024 %.2f, copy "
      "%.2f%s (ns per element)", fn->name, LAYOUTS[id].name,
      (long long)planRuns(&it), (long long)it.n[0], d.plainRuns ? "plain"
      : d.iRuns ? "I variant" : "buffer", ref, ns[WAY_AUTO], ns[WAY_DIRECT],
      ns[WAY_BUFFER], ns[WAY_COPY], tiles);
  casFree(&c);
}

static void timeKern(const kernFun *kf, int id) {
  cas c;
  plan it;
  double ns, ref;
  char tiles[80] = "";
  casMake(&c, id, 1, kf->win, kf->wout, kf->nin, kf->lo, kf->hi, kf->lo,
          kf->hi);
  casPlan(&c, &it, kf->nin, ORDER_OUTPUT);
  ns = timeWay(&c, NULL, kf, ORDER_OUTPUT, WAY_DIRECT, 0, 0);
  ref = timeContig(NULL, kf, it.size);
  if (planAcross(&it))
    snprintf(tiles, sizeof tiles, ", in tiles of %d x %d %.2f", TILE, TILE,
             timeWay(&c, NULL, kf, ORDER_OUTPUT, WAY_DIRECT, 0, TILE));
  out("INFO", "time own %s \"%s\" (%lld runs of %lld): contiguous %.2f, "
      "iterator %.2f%s (ns per element)", kf->name, LAYOUTS[id].name,
      (long long)planRuns(&it), (long long)it.n[0], ref, ns, tiles);
  casFree(&c);
}

static void groupTime(void) {
  static const char *const vmls[] = {"vmdExp", "vmdSin", "vmdPow",
                                     "vmzExp"};
  static const char *const kerns[] = {"add", "div", "zmul", "zdiv"};
  int f, id, k;
  for (f = 0; f < COUNT(vmls); f++)
    for (id = 0; id < COUNT(LAYOUTS); id++)
      if (id != L_INPLACE2
          && !(LAYOUTS[id].binaryOnly && vmlInputs(findVml(vmls[f])) == 1))
        timeVml(findVml(vmls[f]), id);
  for (f = 0; f < COUNT(kerns); f++)
    for (k = 0; k < COUNT(KERNS); k++)
      if (strcmp(KERNS[k].name, kerns[f]) == 0)
        for (id = 0; id < COUNT(LAYOUTS); id++)
          if (id != L_INPLACE2
              && !(LAYOUTS[id].binaryOnly && KERNS[k].nin == 1))
            timeKern(&KERNS[k], id);
}

/* ------------------------------------------------------------------------
** sweep: buffer size, length of the inner runs
*/

static const int64_t SWEEP_B[] = {16, 64, 256, 512, 1024, 2048, 4096, 8192,
                                  16384, 65536};

static void sweepBuffer(const vmlFun *fn, int id, int64_t T) {
  cas c;
  int nin = vmlInputs(fn), w = vmlW(fn), k;
  char line[400];
  size_t used;
  casMake(&c, id, 1, w, w, nin, fn->lo, fn->hi, vmlBLo(fn), vmlBHi(fn));
  used = (size_t)snprintf(line, sizeof line, "sweep %s \"%s\"%s, ns per "
                          "element by buffer size:", fn->name,
                          LAYOUTS[id].name, T ? " in tiles" : "");
  for (k = 0; k < COUNT(SWEEP_B); k++)
    used += (size_t)snprintf(line + used, sizeof line - used, " %lld %.2f",
                             (long long)SWEEP_B[k],
                             timeWay(&c, fn, NULL, ORDER_OUTPUT, WAY_BUFFER,
                                     SWEEP_B[k], T ? SWEEP_B[k] > 64 ? 32
                                     : 8 : 0));
  out("INFO", "%s", line);
  casFree(&c);
}

/* Tile sizes on the layouts that are read across */
static void sweepTiles(const vmlFun *fn, const kernFun *kf, int id) {
  static const int64_t Ts[] = {0, 4, 8, 16, 32, 64, 128};
  cas c;
  int k;
  char line[400];
  size_t used;
  if (fn)
    casMake(&c, id, 1, vmlW(fn), vmlW(fn), vmlInputs(fn), fn->lo, fn->hi,
            vmlBLo(fn), vmlBHi(fn));
  else
    casMake(&c, id, 1, kf->win, kf->wout, kf->nin, kf->lo, kf->hi, kf->lo,
            kf->hi);
  used = (size_t)snprintf(line, sizeof line, "sweep %s%s \"%s\", ns per "
                          "element by tile size (0: none):",
                          fn ? fn->name : "own ", fn ? "" : kf->name,
                          LAYOUTS[id].name);
  for (k = 0; k < COUNT(Ts); k++)
    used += (size_t)snprintf(line + used, sizeof line - used, " %lld %.2f",
                             (long long)Ts[k],
                             timeWay(&c, fn, kf, ORDER_OUTPUT,
                                     fn ? WAY_BUFFER : WAY_DIRECT, 1024,
                                     Ts[k]));
  out("INFO", "%s", line);
  casFree(&c);
}

/* Runs of length L, every run a column of an (L * step + 3) x (2^20 / L)
   matrix with element step 1 or 2 */
static void sweepRuns(const vmlFun *fn, int step) {
  static const int64_t Ls[] = {2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096};
  int nin = vmlInputs(fn), w = vmlW(fn), k;
  char line[600];
  size_t used = (size_t)snprintf(line, sizeof line, "sweep %s, runs with "
                                 "step %d, ns per element direct/buffer "
                                 "1024 by run length:", fn->name, step);
  for (k = 0; k < COUNT(Ls); k++) {
    cas c;
    int64_t L = Ls[k], cols = ((int64_t)1 << 20) / L, n[2], s[2];
    double ns[2];
    memset(&c, 0, sizeof c);
    n[0] = L;
    n[1] = cols;
    s[0] = step;
    s[1] = step * L + 3; /* a gap between the columns */
    regionInit(&c.ra, (s[1] * cols + 4) * w);
    c.a = viewOn(&c.ra, 2 * w, w, 2, n, s);
    viewRandom(&c.a, fn->lo, fn->hi);
    if (nin == 2) {
      regionInit(&c.rb, (s[1] * cols + 4) * w);
      c.b = viewOn(&c.rb, 2 * w, w, 2, n, s);
      viewRandom(&c.b, vmlBLo(fn), vmlBHi(fn));
    }
    c.r = viewFresh(&c.rr, &c.a, w);
    ns[0] = timeWay(&c, fn, NULL, ORDER_OUTPUT, WAY_DIRECT, 1024, 0);
    ns[1] = timeWay(&c, fn, NULL, ORDER_OUTPUT, WAY_BUFFER, 1024, 0);
    used += (size_t)snprintf(line + used, sizeof line - used,
                             " %lld %.2f/%.2f", (long long)L, ns[0], ns[1]);
    casFree(&c);
  }
  out("INFO", "%s", line);
}

static void groupSweep(void) {
  static const char *const vmls[] = {"vmdExp", "vmdPow", "vmzExp"};
  static const int ids[] = {L_STRIDE2, L_SHORT, L_TRANS};
  int f, k;
  for (f = 0; f < COUNT(vmls); f++) {
    for (k = 0; k < COUNT(ids); k++)
      sweepBuffer(findVml(vmls[f]), ids[k], 0);
    sweepBuffer(findVml(vmls[f]), L_TRANS, 1);
  }
  for (f = 0; f < COUNT(vmls); f++) {
    sweepTiles(findVml(vmls[f]), NULL, L_TRANS);
    sweepTiles(findVml(vmls[f]), NULL, L_PERM);
  }
  for (k = 0; k < COUNT(KERNS); k++)
    if (KERNS[k].nin == 2) {
      sweepTiles(NULL, &KERNS[k], L_TRANS);
      sweepTiles(NULL, &KERNS[k], L_PERM);
    }
  for (f = 0; f < COUNT(vmls); f++) {
    sweepRuns(findVml(vmls[f]), 1);
    sweepRuns(findVml(vmls[f]), 2);
  }
}

static void groupInfo(void) {
  char v[256];
  mkl_get_version_string(v, (int)sizeof v);
  out("INFO", "MKL %s", v);
}

int main(int argc, char **argv) {
  const char *g = argc > 1 ? argv[1] : "";
  if (strcmp(g, "iter") == 0)
    groupIter();
  else if (strcmp(g, "bits") == 0)
    groupBits();
  else if (strcmp(g, "time") == 0)
    groupTime();
  else if (strcmp(g, "sweep") == 0)
    groupSweep();
  else if (strcmp(g, "info") == 0)
    groupInfo();
  else {
    fprintf(stderr, "usage: iter iter|bits|time|sweep|info\n");
    return 2;
  }
  mkl_free_buffers();
  return 0;
}
