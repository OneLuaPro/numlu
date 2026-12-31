/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** val_iter.c - elementwise functions on strided views through numlu's
** iterator (tasks val-iter and val-port; design sections 9, 10 and 16,
** #80, #165, #225, #228, #241, #269): whether VML through be_vmlRun (the
** blocks and buffers of nl_iterBlocks) and own kernels through nl_iterRuns
** give, bit for bit, what one call on contiguous copies of the same
** values gives. A C program like those of test/c, because the iterator
** belongs to the core, which is tested without Lua. test_core_iter tests
** the walk itself with integers; here the results depend on how MKL and
** the compiler's vector code treat length, alignment and remainder of a
** block.
**
** The own kernels are those of this file (with the complex formulas of
** nlcomplex.h) until the generator writes numlu's; each has a loop of its
** own for contiguous runs, as the generated ones do.
**
** Every operand is a view into a region filled with a filler value; a
** call must change exactly the elements it writes (the whole region is
** compared byte for byte).
**
** Usage: val_iter          the checks; CTest runs them with MKL's default
**                          code path, with MKL_CBWR=COMPATIBLE and with
**                          MKL_ENABLE_INSTRUCTIONS=AVX2
**        val_iter time     run times per element on the layouts, about
**                          2^20 elements each
*/

#include "nlport.h"

#include <math.h>
#if !defined(_WIN32)
#include <time.h>
#endif

#include "bebase.h"
#include "bemkl.h"
#include "nliter.h"
#include "nltest.h"

#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))
#define MAXDIM 4                /* axes of a view in this program */

/* ---- Random numbers (splitmix64), clock --------------------------------- */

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

/* ---- Own kernels -------------------------------------------------------- */

#define D(p) (*(double *)(p))
#define Z(p) (*(nl_Complex *)(p))

/* A kernel of nl_iterRuns with two inputs or one; TR and T are the C types
   of the output and the inputs, EXPR uses a and b */
#define KERNEL2(name, TR, T, EXPR)                                      \
  static void name(void *ctx, int64_t n, char *const p[],               \
                   const int64_t s[]) {                                 \
    int64_t i;                                                          \
    (void)ctx;                                                          \
    if (s[0] == (int64_t)sizeof(TR) && s[1] == (int64_t)sizeof(T)       \
        && s[2] == (int64_t)sizeof(T)) {                                \
      for (i = 0; i < n; i++) {                                         \
        T a = ((const T *)p[1])[i], b = ((const T *)p[2])[i];           \
        ((TR *)p[0])[i] = EXPR;                                         \
      }                                                                 \
    } else {                                                            \
      for (i = 0; i < n; i++) {                                         \
        T a = *(const T *)(p[1] + i * s[1]);                            \
        T b = *(const T *)(p[2] + i * s[2]);                            \
        *(TR *)(p[0] + i * s[0]) = EXPR;                                \
      }                                                                 \
    }                                                                   \
  }

#define KERNEL1(name, TR, T, EXPR)                                      \
  static void name(void *ctx, int64_t n, char *const p[],               \
                   const int64_t s[]) {                                 \
    int64_t i;                                                          \
    (void)ctx;                                                          \
    if (s[0] == (int64_t)sizeof(TR) && s[1] == (int64_t)sizeof(T)) {    \
      for (i = 0; i < n; i++) {                                         \
        T a = ((const T *)p[1])[i];                                     \
        ((TR *)p[0])[i] = EXPR;                                         \
      }                                                                 \
    } else {                                                            \
      for (i = 0; i < n; i++) {                                         \
        T a = *(const T *)(p[1] + i * s[1]);                            \
        *(TR *)(p[0] + i * s[0]) = EXPR;                                \
      }                                                                 \
    }                                                                   \
  }

KERNEL2(kAdd, double, double, a + b)
KERNEL2(kDiv, double, double, a / b)
KERNEL1(kSqrt, double, double, sqrt(a))
KERNEL2(kZmul, nl_Complex, nl_Complex, nl_cmul(a, b))
KERNEL2(kZdiv, nl_Complex, nl_Complex, nl_cdiv(a, b))
KERNEL1(kZabs, double, nl_Complex, nl_cabs(a))

/* ---- VML ---------------------------------------------------------------- */

/* Block functions as bemkl.h describes them */
#define VML_D1(f)                                                       \
  static void b_##f(void *ctx, int64_t n, char *const p[]) {            \
    (void)ctx;                                                          \
    f((MKL_INT)n, (const double *)p[1], (double *)p[0], BE_VML_MODE);   \
  }
#define VML_D2(f)                                                       \
  static void b_##f(void *ctx, int64_t n, char *const p[]) {            \
    (void)ctx;                                                          \
    f((MKL_INT)n, (const double *)p[1], (const double *)p[2],           \
      (double *)p[0], BE_VML_MODE);                                     \
  }
#define VML_Z1(f)                                                       \
  static void b_##f(void *ctx, int64_t n, char *const p[]) {            \
    (void)ctx;                                                          \
    f((MKL_INT)n, (const MKL_Complex16 *)p[1], (MKL_Complex16 *)p[0],   \
      BE_VML_MODE);                                                     \
  }

VML_D1(vmdExp)
VML_D1(vmdLn)
VML_D1(vmdLog10)
VML_D1(vmdSin)
VML_D1(vmdCos)
VML_D1(vmdTanh)
VML_D1(vmdAtan)
VML_D1(vmdErf)
VML_D1(vmdCbrt)
VML_D2(vmdPow)
VML_D2(vmdAtan2)
VML_Z1(vmzExp)
VML_Z1(vmzLn)
VML_Z1(vmzSqrt)
VML_Z1(vmzSin)

/* A function: a kernel (run) or a VML block function (block), its inputs,
   its dtypes and the range of its random arguments (blo, bhi: of the
   second input) */
typedef struct Fun {
  const char *name;
  nl_IterRunFn run;
  nl_IterBlockFn block;
  int nin, tout, tin;
  double lo, hi, blo, bhi;
  uint64_t hash;                /* of the results in testHash; 0: any */
} Fun;

#define F8 NL_FLOAT64
#define C16 NL_COMPLEX128

static const Fun FUNS[] = {
  {"add", kAdd, NULL, 2, F8, F8, -100, 100, -100, 100,
   0x54fdb6673a512041u},
  {"div", kDiv, NULL, 2, F8, F8, 0.5, 100, 0.5, 100, 0x8d17b596628ff83du},
  {"sqrt", kSqrt, NULL, 1, F8, F8, 0, 1000, 0, 0, 0x7c0278f5f8c46dc2u},
  {"zmul", kZmul, NULL, 2, C16, C16, -100, 100, -100, 100,
   0xac581c3682fc88b2u},
  {"zdiv", kZdiv, NULL, 2, C16, C16, -100, 100, -100, 100,
   0xccefb1dd63d052bfu},
  {"zabs", kZabs, NULL, 1, F8, C16, -100, 100, 0, 0, 0},
  {"vmdExp", NULL, b_vmdExp, 1, F8, F8, -20, 20, 0, 0, 0},
  {"vmdLn", NULL, b_vmdLn, 1, F8, F8, 0.001, 1000, 0, 0, 0},
  {"vmdLog10", NULL, b_vmdLog10, 1, F8, F8, 0.001, 1000, 0, 0, 0},
  {"vmdSin", NULL, b_vmdSin, 1, F8, F8, -100, 100, 0, 0, 0},
  {"vmdCos", NULL, b_vmdCos, 1, F8, F8, -100, 100, 0, 0, 0},
  {"vmdTanh", NULL, b_vmdTanh, 1, F8, F8, -10, 10, 0, 0, 0},
  {"vmdAtan", NULL, b_vmdAtan, 1, F8, F8, -100, 100, 0, 0, 0},
  {"vmdErf", NULL, b_vmdErf, 1, F8, F8, -5, 5, 0, 0, 0},
  {"vmdCbrt", NULL, b_vmdCbrt, 1, F8, F8, -1000, 1000, 0, 0, 0},
  {"vmdPow", NULL, b_vmdPow, 2, F8, F8, 0.1, 10, -5, 5, 0},
  {"vmdAtan2", NULL, b_vmdAtan2, 2, F8, F8, -10, 10, -10, 10, 0},
  {"vmzExp", NULL, b_vmzExp, 1, C16, C16, -20, 20, 0, 0, 0},
  {"vmzLn", NULL, b_vmzLn, 1, C16, C16, -100, 100, 0, 0, 0},
  {"vmzSqrt", NULL, b_vmzSqrt, 1, C16, C16, -100, 100, 0, 0, 0},
  {"vmzSin", NULL, b_vmzSin, 1, C16, C16, -10, 10, 0, 0, 0},
};

/* Runs f through the iterator; returns the status */
static int runFun(const Fun *f, const nl_Array *out,
                  const nl_Array *const in[]) {
  nl_Iter it;
  int status = nl_iterInit(&it, out, f->nin, in,
                           f->block != NULL ? NL_ITER_BLOCKS : 0u, NULL);
  if (status == NL_OK) {
    if (f->block != NULL)
      status = be_vmlRun(&it, f->block, NULL);
    else
      nl_iterRuns(&it, f->run, NULL);
  }
  nl_iterFree(&it);
  return status;
}

/* ---- Views in regions --------------------------------------------------- */

static int64_t sizeOf(int dtype) {
  return dtype == C16 ? 16 : 8;
}

static void *need(size_t bytes) {
  void *p = malloc(bytes + 1);
  if (p == NULL) {
    fprintf(stderr, "val_iter: no memory\n");
    exit(EXIT_FAILURE);
  }
  return p;
}

/* A view of element size es on a new region of count elements, filled
   with the filler, its first element at element off + 2 of the region; s
   in elements. The view holds the only reference to the region. */
static nl_Array *newView(int dtype, int64_t count, int64_t off, int ndim,
                         const int64_t *n, const int64_t *s) {
  nl_Array *v = (nl_Array *)need(NL_ARRAY_SIZE(MAXDIM));
  nl_ArrayStore region;
  int64_t es = sizeOf(dtype), total = (count + 4) * es / 8, k;
  int64_t strides[MAXDIM];
  int status = nl_arrayNew(&region.a, F8, 1, &total, 0, NULL);
  if (status == NL_OK) {
    double *d = (double *)nl_arrayData(&region.a);
    for (k = 0; k < total; k++)
      d[k] = 1000003.0;
    for (k = 0; k < ndim; k++)
      strides[k] = s[k] * es;
    status = nl_arrayView(v, region.a.buffer, (off + 2) * es, dtype, ndim,
                          n, strides, 0);
    nl_arrayRelease(&region.a);
  }
  if (status != NL_OK) {
    fprintf(stderr, "val_iter: status %d of a new view\n", status);
    exit(EXIT_FAILURE);
  }
  return v;
}

static nl_Array *sameView(const nl_Array *a) {
  nl_Array *v = (nl_Array *)need(NL_ARRAY_SIZE(MAXDIM));
  nl_arrayClone(v, a);
  return v;
}

static void freeView(nl_Array *v) {
  nl_arrayRelease(v);
  free(v);
}

/* The next index in column order; 0 after the last */
static int nextIndex(const nl_Array *v, int64_t *idx) {
  int32_t k;
  for (k = 0; k < v->ndim; k++) {
    if (++idx[k] < nl_arrayShape(v)[k])
      return 1;
    idx[k] = 0;
  }
  return 0;
}

static char *elemAt(const nl_Array *v, const int64_t *idx) {
  char *p = nl_arrayData(v);
  int32_t k;
  for (k = 0; k < v->ndim; k++)
    p += idx[k] * nl_arrayStrides(v)[k];
  return p;
}

static void fillRandom(const nl_Array *v, double lo, double hi) {
  int64_t idx[MAXDIM] = {0};
  int w = v->dtype == C16 ? 2 : 1, j;
  if (nl_arrayCount(v) == 0)
    return;
  do {
    double *d = (double *)elemAt(v, idx);
    for (j = 0; j < w; j++)
      d[j] = rngUniform(lo, hi);
  } while (nextIndex(v, idx));
}

/* Gathers the elements of v in column order into dst; an axis of size 1
   is repeated to the size it has in the output out */
static void gather(const nl_Array *v, const nl_Array *out, char *dst) {
  int64_t idx[MAXDIM] = {0}, at[MAXDIM], es = sizeOf(v->dtype);
  int32_t k;
  if (nl_arrayCount(out) == 0)
    return;
  do {
    for (k = 0; k < out->ndim; k++)
      at[k] = nl_arrayShape(v)[k] == 1 ? 0 : idx[k];
    memcpy(dst, elemAt(v, at), (size_t)es);
    dst += es;
  } while (nextIndex(out, idx));
}

/* Writes the elements src of v into base, a copy of v's region */
static void scatterInto(char *base, const nl_Array *v, const char *src) {
  int64_t idx[MAXDIM] = {0}, es = sizeOf(v->dtype);
  if (nl_arrayCount(v) == 0)
    return;
  do {
    memcpy(base + (elemAt(v, idx) - v->buffer->data), src, (size_t)es);
    src += es;
  } while (nextIndex(v, idx));
}

/* The inputs and the output of one call; out shares the elements of in[0]
   when in place */
typedef struct Call {
  nl_Array *in[2], *out;
} Call;

static void callFree(const Call *c, int nin) {
  int k;
  for (k = 0; k < nin; k++)
    freeView(c->in[k]);
  freeView(c->out);
}

/* One contiguous call of f on copies of the inputs in column order; the
   results in r */
static void reference(const Fun *f, const Call *c, char *r) {
  int64_t n = nl_arrayCount(c->out), es = sizeOf(f->tin);
  int64_t strides[3];
  char *p[3];
  int k;
  p[0] = r;
  strides[0] = sizeOf(f->tout);
  for (k = 0; k < f->nin; k++) {
    p[k + 1] = (char *)need((size_t)(n * es));
    strides[k + 1] = es;
    gather(c->in[k], c->out, p[k + 1]);
  }
  if (n > 0 && f->block != NULL)
    f->block(NULL, n, p);
  else if (n > 0)
    f->run(NULL, n, p, strides);
  for (k = 0; k < f->nin; k++)
    free(p[k + 1]);
}

/* Runs f on the call; 1 if the region of the output holds exactly the
   bits of the contiguous call and nothing else has changed. */
static int sameAsReference(const Fun *f, const Call *c) {
  const nl_Array *in[2];
  const nl_Buffer *b = c->out->buffer;
  size_t size = (size_t)b->size;
  char *r = (char *)need((size_t)(nl_arrayCount(c->out) * 16));
  char *want = (char *)need(size);
  int ok;
  in[0] = c->in[0];
  in[1] = c->in[1];
  reference(f, c, r);
  memcpy(want, b->data, size);
  scatterInto(want, c->out, r);
  ok = runFun(f, c->out, in) == NL_OK
    && memcmp(want, b->data, size) == 0;
  free(want);
  free(r);
  return ok;
}

/* ---- Layouts ------------------------------------------------------------ */

enum {
  L_CONTIG, L_STRIDE2, L_FLIP, L_STRIDE16, L_BLOCK, L_SHORT, L_TRANS,
  L_TRANSK, L_PERM, L_BCOL, L_BROW, L_INPLACE2, NLAYOUTS
};

/* The plan nl_iterInit makes for add on the big layout (or for sqrt,
   where the layout has one input): runs of len elements, and whether an
   input is read across, so that the plan is cut into tiles */
static const struct {
  const char *name;
  int nin, tiled;
  int64_t runs, len;
} LAYOUTS[NLAYOUTS] = {
  {"contiguous", 1, 0, 1, 1 << 20},
  {"stride 2", 1, 0, 1, 1 << 20},
  {"flipped", 1, 0, 1, 1 << 20},
  {"stride 16", 1, 0, 1, 1 << 18},
  {"block A({1, m - 24}, {1, n - 24})", 1, 0, 1000, 1000},
  {"short runs A({1, 4}, \":\") of 8 rows", 1, 0, 1 << 18, 4},
  {"transposed, result column-major", 1, 1, 0, 0},
  {"transposed, result transposed", 1, 0, 1, 1 << 20},
  {"permuted (2, 3, 1), result column-major", 1, 1, 0, 0},
  {"broadcast column v + A", 2, 0, 1024, 1024},
  {"broadcast row v + A", 2, 0, 1024, 1024},
  {"stride 2 in place", 1, 0, 1, 1 << 20},
};

/* A view of the layout on a new region: about 2^20 elements if big,
   otherwise a few thousand */
static nl_Array *layoutView(int id, int big, int dtype) {
  int64_t N = big ? (int64_t)1 << 20 : 4099;
  int64_t M = big ? 1024 : 67, K = big ? 1024 : 61;
  int64_t n[3] = {0, 0, 0}, s[3] = {0, 0, 0}, count = 0, off = 0;
  int ndim = 2;
  switch (id) {
  case L_CONTIG:
  case L_FLIP:
    ndim = 1;
    n[0] = count = N;
    s[0] = id == L_FLIP ? -1 : 1;
    off = id == L_FLIP ? N - 1 : 0;
    break;
  case L_STRIDE2:
  case L_INPLACE2:
  case L_STRIDE16:
    ndim = 1;
    n[0] = id != L_STRIDE16 ? N : big ? (int64_t)1 << 18 : 1001;
    s[0] = id == L_STRIDE16 ? 16 : 2;
    count = n[0] * s[0];
    break;
  case L_BLOCK:
    n[0] = M - 24;
    n[1] = K - 24;
    s[0] = 1;
    s[1] = M;
    count = M * K;
    off = 3 + 5 * M;
    break;
  case L_SHORT:
    n[0] = 4;
    n[1] = big ? (int64_t)1 << 18 : 1000;
    s[0] = 1;
    s[1] = 8;
    count = 8 * n[1];
    break;
  case L_TRANS:
  case L_TRANSK:
    n[0] = M;
    n[1] = K;
    s[0] = K;
    s[1] = 1;
    count = M * K;
    break;
  case L_PERM: {                /* permute(2, 3, 1) of a P x Q x R array */
    int64_t P = big ? 64 : 5, Q = big ? 128 : 6, R = big ? 128 : 7;
    ndim = 3;
    n[0] = Q;
    n[1] = R;
    n[2] = P;
    s[0] = P;
    s[1] = P * Q;
    s[2] = 1;
    count = P * Q * R;
    break;
  }
  default:                      /* L_BCOL, L_BROW: A itself */
    n[0] = M;
    n[1] = K;
    s[0] = 1;
    s[1] = M;
    count = M * K;
  }
  return newView(dtype, count, off, ndim, n, s);
}

/* A new column-major array of the shape of like, in a region too */
static nl_Array *freshView(const nl_Array *like, int dtype) {
  int64_t s[MAXDIM], c = 1;
  int32_t k;
  for (k = 0; k < like->ndim; k++) {
    s[k] = c;
    c *= nl_arrayShape(like)[k] > 0 ? nl_arrayShape(like)[k] : 1;
  }
  return newView(dtype, c, 0, like->ndim, nl_arrayShape(like), s);
}

static void layoutCall(Call *c, const Fun *f, int id, int big) {
  c->in[0] = layoutView(id, big, f->tin);
  fillRandom(c->in[0], f->lo, f->hi);
  if (f->nin == 2) {
    if (id == L_BCOL || id == L_BROW) {
      int64_t n[2], s[2] = {1, 1};
      n[0] = id == L_BCOL ? nl_arrayShape(c->in[0])[0] : 1;
      n[1] = id == L_BCOL ? 1 : nl_arrayShape(c->in[0])[1];
      c->in[1] = newView(f->tin, n[0] * n[1], 0, 2, n, s);
    } else {
      c->in[1] = layoutView(id, big, f->tin);
    }
    fillRandom(c->in[1], f->blo, f->bhi);
  }
  if (id == L_INPLACE2 && f->tin == f->tout)
    c->out = sameView(c->in[0]);
  else if (id == L_TRANSK)      /* the result in the layout of the input */
    c->out = layoutView(id, big, f->tout);
  else
    c->out = freshView(c->in[0], f->tout);
}

/* ---- The checks --------------------------------------------------------- */

/* Every function on every layout: the bits of the contiguous call */
static void testLayouts(void) {
  int f, id;
  for (f = 0; f < COUNT(FUNS); f++)
    for (id = 0; id < NLAYOUTS; id++) {
      Call c;
      if (LAYOUTS[id].nin > FUNS[f].nin)
        continue;
      layoutCall(&c, &FUNS[f], id, 0);
      NL_CHECK_MSG(sameAsReference(&FUNS[f], &c), "%s, layout \"%s\"",
                   FUNS[f].name, LAYOUTS[id].name);
      callFree(&c, FUNS[f].nin);
    }
}

/* A view of shape n with permuted axes, gaps and negative strides */
static nl_Array *randomView(int dtype, int ndim, const int64_t *n) {
  int64_t P[MAXDIM], ps[MAXDIM], step[MAXDIM], s[MAXDIM], c = 1, off = 0;
  int perm[MAXDIM], k;
  for (k = 0; k < ndim; k++)
    perm[k] = k;
  for (k = ndim - 1; k > 0; k--) {
    int j = (int)rngInt(k + 1), t = perm[k];
    perm[k] = perm[j];
    perm[j] = t;
  }
  /* axis perm[k] of a column-major array carries axis k of the view */
  for (k = 0; k < ndim; k++) {
    step[k] = 1 + rngInt(3);
    P[perm[k]] = (n[k] > 0 ? n[k] : 1) * step[k] + rngInt(3);
  }
  for (k = 0; k < ndim; k++) {
    ps[k] = c;
    c *= P[k];
  }
  for (k = 0; k < ndim; k++) {
    s[k] = step[k] * ps[perm[k]];
    if (n[k] > 0 && rngInt(3) == 0) {
      off += (n[k] - 1) * s[k];
      s[k] = -s[k];
    }
  }
  return newView(dtype, c, off, ndim, n, s);
}

/* Random views of 1 to 4 axes, inputs stretched on some axes, into a new
   array, a strided view or in place */
static void testRandomViews(void) {
  static const int64_t most[MAXDIM] = {1500, 60, 14, 8};
  int f, round;
  int32_t k;
  for (f = 0; f < COUNT(FUNS); f++)
    for (round = 0; round < 80; round++) {
      const Fun *fn = &FUNS[f];
      int32_t ndim = 1 + round % MAXDIM;
      int mode = (int)rngInt(3);
      int64_t n[MAXDIM], m[MAXDIM];
      Call c;
      for (k = 0; k < ndim; k++)
        n[k] = rngInt(most[ndim - 1]) + (rngInt(20) != 0);
      c.in[0] = randomView(fn->tin, ndim, n);
      fillRandom(c.in[0], fn->lo, fn->hi);
      if (fn->nin == 2) {
        for (k = 0; k < ndim; k++)
          m[k] = rngInt(4) == 0 ? 1 : n[k];
        c.in[1] = randomView(fn->tin, ndim, m);
        fillRandom(c.in[1], fn->blo, fn->bhi);
      }
      if (mode == 2 && fn->tin == fn->tout)
        c.out = sameView(c.in[0]);
      else if (mode == 1)
        c.out = randomView(fn->tout, ndim, n);
      else
        c.out = freshView(c.in[0], fn->tout);
      NL_CHECK_MSG(sameAsReference(fn, &c), "%s, round %d, %d axes, output "
                   "%s", fn->name, round, (int)ndim, mode == 2 ? "in place"
                   : mode == 1 ? "strided" : "new");
      callFree(&c, fn->nin);
    }
}

/* The plans of the big layouts */
static void testPlans(void) {
  int id;
  for (id = 0; id < NLAYOUTS; id++) {
    const Fun *f = &FUNS[LAYOUTS[id].nin == 2 ? 0 : 2];
    const nl_Array *in[2];
    nl_Iter it;
    Call c;
    layoutCall(&c, f, id, 1);
    in[0] = c.in[0];
    in[1] = c.in[1];
    NL_CHECK_I64(nl_iterInit(&it, c.out, f->nin, in, 0, NULL), ==,
                 NL_OK);
    NL_CHECK_MSG(it.tiled == LAYOUTS[id].tiled, "tiled is %d for \"%s\"",
                 (int)it.tiled, LAYOUTS[id].name);
    if (!it.tiled)
      NL_CHECK_MSG(it.nparts == 1 && it.part[0].n[0] == LAYOUTS[id].len
                   && it.size == LAYOUTS[id].runs * LAYOUTS[id].len,
                   "\"%s\": %lld elements in runs of %lld",
                   LAYOUTS[id].name, (long long)it.size,
                   (long long)it.part[0].n[0]);
    nl_iterFree(&it);
    callFree(&c, f->nin);
  }
}

/* FNV-1a over the results on fixed data: the same with every compiler,
   instruction set and system for what IEEE 754 rounds exactly */
static void testHashes(void) {
  int f;
  for (f = 0; f < COUNT(FUNS); f++) {
    const Fun *fn = &FUNS[f];
    uint64_t h = 0xcbf29ce484222325u;
    size_t bytes, k;
    char *r;
    Call c;
    rngState = 4242;
    layoutCall(&c, fn, L_CONTIG, 0);
    bytes = (size_t)(nl_arrayCount(c.out) * sizeOf(fn->tout));
    r = (char *)need(bytes);
    reference(fn, &c, r);
    for (k = 0; k < bytes; k++) {
      h ^= ((const unsigned char *)r)[k];
      h *= 0x100000001b3u;
    }
    printf("  hash %-8s %016llx\n", fn->name, (unsigned long long)h);
    if (fn->hash != 0)
      NL_CHECK_U64(h, ==, fn->hash);
    free(r);
    callFree(&c, fn->nin);
  }
}

/* ---- Run times ---------------------------------------------------------- */

/* Nanoseconds per element, the best of several calls */
static double timeCall(const Fun *f, const Call *c) {
  const nl_Array *in[2];
  double best = 1e30, total = 0.0;
  int reps;
  in[0] = c->in[0];
  in[1] = c->in[1];
  for (reps = 0; reps < 4 || (total < 0.1 && reps < 1000); reps++) {
    double t = now();
    NL_CHECK_I64(runFun(f, c->out, in), ==, NL_OK);
    t = now() - t;
    total += t;
    if (reps > 0 && t < best)
      best = t;
  }
  return best * 1e9 / (double)nl_arrayCount(c->out);
}

static void timeLayouts(void) {
  static const char *const names[] = {"add", "div", "zmul", "zdiv",
                                      "vmdExp", "vmdSin", "vmdPow",
                                      "vmzExp"};
  int k, f, id;
  for (k = 0; k < COUNT(names); k++)
    for (f = 0; f < COUNT(FUNS); f++) {
      if (strcmp(FUNS[f].name, names[k]) != 0)
        continue;
      for (id = 0; id < NLAYOUTS; id++) {
        Call c;
        if (LAYOUTS[id].nin > FUNS[f].nin || id == L_INPLACE2)
          continue;
        layoutCall(&c, &FUNS[f], id, 1);
        printf("  %-7s %6.2f ns per element, \"%s\"\n", FUNS[f].name,
               timeCall(&FUNS[f], &c), LAYOUTS[id].name);
        fflush(stdout);
        callFree(&c, FUNS[f].nin);
      }
    }
}

int main(int argc, char **argv) {
  if (argc > 1 && strcmp(argv[1], "time") == 0) {
    NL_RUN(timeLayouts);
  } else if (argc > 1) {
    fprintf(stderr, "usage: val_iter [time]\n");
    return EXIT_FAILURE;
  } else {
    NL_RUN(testHashes);
    NL_RUN(testLayouts);
    NL_RUN(testRandomViews);
    NL_RUN(testPlans);
  }
  return nlt_finish();
}
