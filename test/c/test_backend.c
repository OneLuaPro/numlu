/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_backend.c - the base of the backend (be-base; design sections 6,
** 10 and 14, #186, #191, #213, #219, #228, #230, #232, #245; G56, G62,
** G64)
**
**   test_backend [base | threads | cbwr | cbwr-blocked | version |
**                 xerbla-default]
**
** The program links the backend statically, as numlu.dll does, and calls
** MKL itself where a check needs it (it links numlu::layer_backend). Each
** part runs in a process of its own, because some MKL calls cannot be
** undone (mkl_cbwr_set, mkl_get_version, the first compute call):
**   base            numlu._BACKEND, be_init, the own xerbla (prints
**                   nothing; CTest fails the test on MKL's message), the
**                   messages of a negative info, VML through the iterator
**                   in many layouts bit for bit against one contiguous
**                   call, the VML mode against the thread's VML settings
**   threads         threads one after another arm the hook and compute;
**                   mkl_mem_stat is back at 0 after each (G62, #230)
**   cbwr            the load-time initialization of luaopen_numlu through
**                   nl_once, then mkl_cbwr_set(MKL_CBWR_COMPATIBLE)
**                   succeeds (#186, #191)
**   cbwr-blocked    counter-check: after one VML walk mkl_cbwr_set fails
**   version         be_name() against mkl_get_version and against the
**                   version CMake found (NLT_MKL_VERSION)
**   xerbla-default  counter-check without be_init: MKL's own xerbla
**                   prints its message (CTest expects it)
*/

#include "nlport.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "bebase.h"
#include "bemkl.h"
#include "nlarray.h"
#include "nlbuffer.h"
#include "nldtype.h"
#include "nliter.h"
#include "nltest.h"

#if !defined(NLT_MKL_VERSION)
#error "NLT_MKL_VERSION (the version CMake found) is missing"
#endif

/* ---- Random numbers ------------------------------------------------------ */

typedef struct Rng {
  uint64_t s;
} Rng;

static uint64_t rngNext(Rng *r) {
  uint64_t z = (r->s += 0x9e3779b97f4a7c15u);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
  return z ^ (z >> 31);
}

/* A double in [lo, hi) */
static double rndRange(Rng *r, double lo, double hi) {
  return lo + (hi - lo) * ((double)(rngNext(r) >> 11) * 0x1p-53);
}

/* ---- VML block functions -------------------------------------------------
** In the form that gen-math generates (bemkl.h): the plain variant, the
** backend's mode, p[0] the result. */

static void expFloat64(void *ctx, int64_t n, char *const p[]) {
  (void)ctx;
  vmdExp((MKL_INT)n, (const double *)p[1], (double *)p[0], BE_VML_MODE);
}

static void expFloat32(void *ctx, int64_t n, char *const p[]) {
  (void)ctx;
  vmsExp((MKL_INT)n, (const float *)p[1], (float *)p[0], BE_VML_MODE);
}

static void expComplex128(void *ctx, int64_t n, char *const p[]) {
  (void)ctx;
  vmzExp((MKL_INT)n, (const MKL_Complex16 *)p[1], (MKL_Complex16 *)p[0],
         BE_VML_MODE);
}

static void powFloat64(void *ctx, int64_t n, char *const p[]) {
  (void)ctx;
  vmdPow((MKL_INT)n, (const double *)p[1], (const double *)p[2],
         (double *)p[0], BE_VML_MODE);
}

/* The scalar exponent comes through the context */
static void powxFloat64(void *ctx, int64_t n, char *const p[]) {
  vmdPowx((MKL_INT)n, (const double *)p[1], *(const double *)ctx,
          (double *)p[0], BE_VML_MODE);
}

/* A function under test: its block function, the dtype of every operand
   and the range of the random inputs */
typedef struct Fn {
  const char *name;
  nl_IterBlockFn block;
  void *ctx;
  int nin;
  int dtype;
  double lo, hi;      /* real inputs, and the real parts */
  double imLo, imHi;  /* imaginary parts */
  double lo2, hi2;    /* the second input (pow) */
} Fn;

static double powxExponent = 2.5;

static const Fn fnExp = {"exp float64", expFloat64, NULL, 1, NL_FLOAT64,
                         -745.0, 710.0, 0, 0, 0, 0};
static const Fn fnExp32 = {"exp float32", expFloat32, NULL, 1, NL_FLOAT32,
                           -104.0, 89.0, 0, 0, 0, 0};
static const Fn fnExpZ = {"exp complex128", expComplex128, NULL, 1,
                          NL_COMPLEX128, -50.0, 50.0, -10.0, 10.0, 0, 0};
static const Fn fnPow = {"pow float64", powFloat64, NULL, 2, NL_FLOAT64,
                         0.0, 10.0, 0, 0, -40.0, 40.0};
static const Fn fnPowx = {"powx float64", powxFloat64, &powxExponent, 1,
                          NL_FLOAT64, -10.0, 10.0, 0, 0, 0, 0};

/* ---- Operands in many layouts ------------------------------------------- */

#define MAXD 3
#define FILL 0xA5   /* the byte around and between the elements */

/* One operand: its shape (length 1 on a broadcast axis) and strides in
   elements, signed */
typedef struct Spec {
  int32_t ndim;
  int64_t n[MAXD];
  int64_t s[MAXD];
} Spec;

/* An operand made from a Spec: a buffer with FILL around and between the
   elements, and the view on it */
typedef struct Operand {
  nl_Buffer *b;
  nl_Array *v;        /* NL_ARRAY_SIZE(MAXD) bytes of malloc (an
                         nl_ArrayStore cannot be a member, -Wpedantic) */
  int64_t es;
  int64_t first;      /* byte offset of the element with index 1 */
} Operand;

static int operandMake(Operand *o, const Spec *sp, int dtype) {
  int64_t span = 1, low = 0, strides[MAXD];
  int32_t k;
  size_t bytes;
  o->b = NULL;
  o->es = (int64_t)nl_dtype(dtype)->size;
  for (k = 0; k < sp->ndim; k++) {
    int64_t ext = sp->n[k] > 0 ? (sp->n[k] - 1) * sp->s[k] : 0;
    if (ext < 0)
      low -= ext;
    span += ext < 0 ? -ext : ext;
    strides[k] = sp->s[k] * o->es;
  }
  /* three elements of FILL on each side */
  o->first = (low + 3) * o->es;
  bytes = (size_t)((span + 6) * o->es);
  if (nl_bufferNew(bytes, 0, NULL, &o->b) != NL_OK)
    return 0;
  memset(o->b->data, FILL, bytes);
  o->v = malloc(NL_ARRAY_SIZE(MAXD));
  if (o->v == NULL
      || nl_arrayView(o->v, o->b, o->first, dtype, sp->ndim, sp->n,
                      strides, 0) != NL_OK) {
    free(o->v);
    nl_bufferRelease(o->b);
    o->b = NULL;
    return 0;
  }
  return 1;
}

static void operandFree(Operand *o) {
  if (o->b != NULL) {
    nl_arrayRelease(o->v);
    free(o->v);
    nl_bufferRelease(o->b);
    o->b = NULL;
  }
}

/* The address of the element at the 0-based index idx of the output's
   shape; axes of length 1 of the operand are stretched */
static char *operandAt(const Operand *o, const int64_t *idx) {
  const nl_Array *a = o->v;
  const int64_t *n = nl_arrayShape(a), *s = nl_arrayStrides(a);
  char *p = nl_arrayData(a);
  int32_t k;
  for (k = 0; k < a->ndim; k++)
    if (n[k] > 1)
      p += idx[k] * s[k];
  return p;
}

/* Random values of the function's domain in every element slot of the
   buffer (FILL stays only in the padding of the output), with some
   special values among the first */
static void operandFill(Operand *o, const Fn *fn, int second, Rng *r) {
  size_t i, n = o->b->size / (size_t)o->es;
  static const double special[] = {0.0, -0.0, NAN, INFINITY, -INFINITY,
                                   -740.0, 1000.0, 1.0};
  double lo = second ? fn->lo2 : fn->lo, hi = second ? fn->hi2 : fn->hi;
  for (i = 0; i < n; i++) {
    double v = rndRange(r, lo, hi);
    if (rngNext(r) % 16 == 0)
      v = special[rngNext(r) % (sizeof special / sizeof special[0])];
    if (fn->dtype == NL_FLOAT32) {
      float f = (float)v;
      memcpy(o->b->data + i * 4, &f, 4);
    } else if (fn->dtype == NL_COMPLEX128) {
      nl_Complex z;
      z.re = v;
      z.im = rndRange(r, fn->imLo, fn->imHi);
      memcpy(o->b->data + i * 16, &z, 16);
    } else {
      memcpy(o->b->data + i * 8, &v, 8);
    }
  }
}

/* The next 0-based index in column order; 0 after the last */
static int nextIndex(int32_t ndim, const int64_t *n, int64_t *idx) {
  int32_t k;
  for (k = 0; k < ndim; k++) {
    if (++idx[k] < n[k])
      return 1;
    idx[k] = 0;
  }
  return 0;
}

/* ---- One case: a function on one layout --------------------------------- */

/* Runs fn with the output out and the inputs in[] (in[i] NULL: the input
   is the output's view, in place) through nl_iterInit and be_vmlRun, and
   compares every element with one contiguous call of the block function
   on the same values, bit for bit; the bytes of the output's buffer
   outside its elements stay FILL */
static void runCase(const char *what, const Fn *fn, const Spec *out,
                    const Spec *const in[], uint64_t seed) {
  Operand o, ops[NL_ITER_MAXIN];
  const nl_Array *inv[NL_ITER_MAXIN];
  char *gathered[NL_ITER_MAXOP] = {NULL, NULL, NULL, NULL};
  char *ref = NULL, *mask = NULL;
  nl_Iter it;
  Rng r;
  int64_t count = 1, idx[MAXD] = {0, 0, 0}, k, bad = -1, outside = 0;
  int i, ok = 1, st;
  size_t j;

  r.s = seed;
  for (i = 0; i < fn->nin; i++)
    ops[i].b = NULL;
  if (!operandMake(&o, out, fn->dtype)) {
    NL_CHECK_MSG(0, "%s, %s: output", fn->name, what);
    return;
  }
  for (i = 0; i < fn->nin; i++) {
    if (in[i] == NULL) {
      inv[i] = o.v;
      continue;
    }
    if (!operandMake(&ops[i], in[i], fn->dtype)) {
      NL_CHECK_MSG(0, "%s, %s: input %d", fn->name, what, i + 1);
      goto cleanup;
    }
    operandFill(&ops[i], fn, i == 1, &r);
    inv[i] = ops[i].v;
  }
  for (k = 0; k < out->ndim; k++)
    count *= out->n[k];

  /* in place: the output holds the input values, FILL outside */
  if (in[0] == NULL) {
    Operand t = o;
    char *keep = malloc(o.b->size);
    if (keep == NULL)
      goto cleanup;
    memcpy(keep, o.b->data, o.b->size);
    operandFill(&t, fn, 0, &r);
    if (count > 0)
      do {
        char *p = operandAt(&o, idx);
        size_t off = (size_t)(p - o.b->data);
        memcpy(keep + off, p, (size_t)o.es);
      } while (nextIndex(out->ndim, out->n, idx));
    memcpy(o.b->data, keep, o.b->size);
    free(keep);
  }

  /* gather every input in the output's column order, then the
     reference: one contiguous call */
  for (i = 0; i <= fn->nin; i++) {
    gathered[i] = malloc((size_t)(count > 0 ? count : 1) * (size_t)o.es);
    if (gathered[i] == NULL)
      goto cleanup;
  }
  ref = gathered[0];
  for (i = 0; i < fn->nin; i++) {
    const Operand *src = in[i] == NULL ? &o : &ops[i];
    memset(idx, 0, sizeof idx);
    if (count > 0)
      for (k = 0; k < count; k++) {
        memcpy(gathered[i + 1] + k * o.es, operandAt(src, idx),
               (size_t)o.es);
        nextIndex(out->ndim, out->n, idx);
      }
  }
  if (count > 0)
    fn->block(fn->ctx, count, gathered);

  /* the walk */
  st = nl_iterInit(&it, o.v, fn->nin, inv, NL_ITER_BLOCKS, NULL);
  NL_CHECK_MSG(st == NL_OK, "%s, %s: nl_iterInit %d", fn->name, what, st);
  if (st != NL_OK)
    goto cleanup;
  st = be_vmlRun(&it, fn->block, fn->ctx);
  nl_iterFree(&it);
  NL_CHECK_MSG(st == NL_OK, "%s, %s: be_vmlRun %d", fn->name, what, st);

  /* every element against the reference, and nothing else written */
  mask = calloc(o.b->size, 1);
  if (mask == NULL)
    goto cleanup;
  memset(idx, 0, sizeof idx);
  if (count > 0)
    for (k = 0; k < count; k++) {
      char *p = operandAt(&o, idx);
      memset(mask + (p - o.b->data), 1, (size_t)o.es);
      if (ok && memcmp(p, ref + k * o.es, (size_t)o.es) != 0) {
        ok = 0;
        bad = k;
      }
      nextIndex(out->ndim, out->n, idx);
    }
  for (j = 0; j < o.b->size; j++)
    if (!mask[j] && (unsigned char)o.b->data[j] != FILL)
      outside++;
  NL_CHECK_MSG(ok, "%s, %s: element %lld of %lld differs from the "
               "contiguous call", fn->name, what, (long long)bad,
               (long long)count);
  NL_CHECK_MSG(outside == 0, "%s, %s: %lld bytes written outside the "
               "elements", fn->name, what, (long long)outside);

cleanup:
  free(mask);
  for (i = 0; i <= fn->nin; i++)
    free(gathered[i]);
  for (i = 0; i < fn->nin; i++)
    operandFree(&ops[i]);
  operandFree(&o);
}

/* ---- base ---------------------------------------------------------------- */

static void testName(void) {
  /* "MKL " plus the first two parts of the version CMake found (major,
     update: MKLConfigVersion.cmake writes 2026.1.0 for oneMKL 2026.1) */
  char want[64];
  const char *v = NLT_MKL_VERSION, *dot = strchr(v, '.');
  size_t len = strlen(v);
  if (dot != NULL && strchr(dot + 1, '.') != NULL)
    len = (size_t)(strchr(dot + 1, '.') - v);
  snprintf(want, sizeof want, "MKL %.*s", (int)len, v);
  NL_CHECK_STR(be_name(), want);
  NL_CHECK(be_name() == be_name());
  printf("numlu._BACKEND = \"%s\" (CMake found oneMKL %s)\n", be_name(),
         NLT_MKL_VERSION);
}

static void testInit(void) {
  const char *step = NULL;
  NL_CHECK_I64(be_init(&step), ==, NL_OK);
  NL_CHECK(step == NULL);
  /* a second call changes nothing */
  NL_CHECK_I64(be_init(NULL), ==, NL_OK);
}

/* dgesv with n = -1: info -1 through the own xerbla, which prints nothing
   (CTest fails the test on MKL's message) */
static MKL_INT gesvMinusOne(void) {
  double a[1] = {1.0}, b[1] = {1.0};
  MKL_INT ipiv[1] = {0};
  MKL_INT n = -1, nrhs = 1, lda = 1, ldb = 1, info = 0;
  be_threadArm();
  dgesv(&n, &nrhs, a, &lda, ipiv, b, &ldb, &info);
  return info;
}

static void xerblaThread(void *arg) {
  *(MKL_INT *)arg = gesvMinusOne();
}

static void testXerbla(void) {
  MKL_INT info = 0;
  nlt_Thread t;
  NL_CHECK_I64(gesvMinusOne(), ==, -1);
  /* the handler is process-wide: also in a thread started later */
  NL_CHECK(nlt_threadStart(&t, xerblaThread, &info));
  nlt_threadJoin(t);
  NL_CHECK_I64(info, ==, -1);
  fflush(stdout);
}

static void testInfoMessage(void) {
  char buf[BE_INFO_MESSAGE_SIZE];
  NL_CHECK_I64(be_infoMessage(buf, sizeof buf, "dgesdd", -4, 1), ==,
               NL_EINFO);
  NL_CHECK_STR(buf, "dgesdd: illegal value in argument 4 (input may "
               "contain NaN or Inf)");
  NL_CHECK_I64(be_infoMessage(buf, sizeof buf, "zgesv", -1, 0), ==,
               NL_EINFO);
  NL_CHECK_STR(buf, "zgesv: illegal value in argument 1");
  NL_CHECK_I64(be_infoMessage(buf, sizeof buf, "dgelsd", -6, 1), ==,
               NL_EINFO);
  NL_CHECK_STR(buf, "dgelsd: illegal value in argument 6 (input may "
               "contain NaN or Inf)");
  NL_CHECK_I64(be_infoMessage(buf, sizeof buf, "dgesv", INT64_MIN, 0), ==,
               NL_EINFO);
  NL_CHECK_STR(buf, "dgesv: illegal value in argument "
               "9223372036854775808");
  /* the longest routine name the size promises */
  NL_CHECK_I64(be_infoMessage(buf, sizeof buf,
                              "abcdefghijklmnopqrstuvwxyz012345",
                              INT64_MIN, 1), ==, NL_EINFO);
  NL_CHECK_I64((int64_t)strlen(buf), ==, 32 + 78);
  NL_CHECK_I64((int64_t)strlen(buf), <, BE_INFO_MESSAGE_SIZE);
  /* cut to size - 1 characters; size 0 writes nothing */
  NL_CHECK_I64(be_infoMessage(buf, 10, "dgesv", -2, 0), ==, NL_EINFO);
  NL_CHECK_STR(buf, "dgesv: il");
  buf[0] = 'x';
  NL_CHECK_I64(be_infoMessage(buf, 0, "dgesv", -2, 0), ==, NL_EINFO);
  NL_CHECK(buf[0] == 'x');
  /* info >= 0 is no error */
  NL_CHECK_I64(be_infoMessage(buf, sizeof buf, "dgesv", 0, 1), ==, NL_OK);
  NL_CHECK_STR(buf, "");
  buf[0] = 'x';
  NL_CHECK_I64(be_infoMessage(buf, sizeof buf, "dgetrf", 3, 0), ==,
               NL_OK);
  NL_CHECK_STR(buf, "");
}

/* The layouts of #228: direct runs, buffered short runs and strides,
   turned round, tiles, a block of a matrix, stretched inputs, in place,
   a strided output, empty */
static void testVmlLayouts(void) {
  static const Spec c1000 = {1, {1000}, {1}};
  static const Spec c63 = {1, {63}, {1}};
  static const Spec c64 = {1, {64}, {1}};
  static const Spec c2500 = {1, {2500}, {1}};
  static const Spec s3 = {1, {2500}, {3}};
  static const Spec c700 = {1, {700}, {1}};
  static const Spec rev = {1, {700}, {-1}};
  static const Spec rev2500 = {1, {2500}, {-1}};
  static const Spec m6761 = {2, {67, 61}, {1, 67}};
  static const Spec t6761 = {2, {67, 61}, {61, 1}};
  static const Spec row61 = {2, {1, 61}, {1, 1}};
  static const Spec col67 = {2, {67, 1}, {1, 1}};
  static const Spec m10030 = {2, {100, 30}, {1, 100}};
  static const Spec blk10030 = {2, {100, 30}, {1, 150}};
  static const Spec m579 = {3, {5, 7, 9}, {1, 5, 35}};
  static const Spec p579 = {3, {5, 7, 9}, {63, 9, 1}};
  static const Spec out2 = {1, {2500}, {2}};
  static const Spec outRev = {2, {67, 61}, {-1, -67}};
  static const Spec e05 = {2, {0, 5}, {1, 1}};
  static const Fn *const unary[] = {&fnExp, &fnExp32, &fnExpZ, &fnPowx};
  size_t f;
  uint64_t seed = 1;

  for (f = 0; f < sizeof unary / sizeof unary[0]; f++) {
    const Fn *fn = unary[f];
    const Spec *in[1];
    in[0] = &c1000;
    runCase("contiguous, 1000", fn, &c1000, in, seed++);
    in[0] = &c63;
    runCase("contiguous, 63 (buffer)", fn, &c63, in, seed++);
    in[0] = &c64;
    runCase("contiguous, 64 (direct)", fn, &c64, in, seed++);
    in[0] = &s3;
    runCase("stride 3", fn, &c2500, in, seed++);
    in[0] = &rev;
    runCase("turned round", fn, &c700, in, seed++);
    in[0] = &t6761;
    runCase("transposed (tiles)", fn, &m6761, in, seed++);
    in[0] = &blk10030;
    runCase("block of a matrix", fn, &m10030, in, seed++);
    in[0] = &p579;
    runCase("3-D, axes reversed", fn, &m579, in, seed++);
    in[0] = &c2500;
    runCase("strided output", fn, &out2, in, seed++);
    in[0] = &m6761;
    runCase("output turned round", fn, &outRev, in, seed++);
    in[0] = &col67;
    runCase("stretched column", fn, &m6761, in, seed++);
    in[0] = NULL;
    runCase("in place, 1000", fn, &c1000, in, seed++);
    runCase("in place, strided", fn, &s3, in, seed++);
    in[0] = &e05;
    runCase("empty", fn, &e05, in, seed++);
  }

  /* two inputs, each in its own layout */
  {
    const Spec *in[2];
    in[0] = &c1000;
    in[1] = &c1000;
    runCase("contiguous, 1000", &fnPow, &c1000, in, seed++);
    in[0] = &t6761;
    in[1] = &row61;
    runCase("transposed base, stretched row", &fnPow, &m6761, in, seed++);
    in[0] = &col67;
    in[1] = &m6761;
    runCase("stretched base", &fnPow, &m6761, in, seed++);
    in[0] = &blk10030;
    in[1] = &m10030;
    runCase("block of a matrix", &fnPow, &m10030, in, seed++);
    in[0] = &s3;
    in[1] = &rev2500;
    runCase("stride 3 and turned round", &fnPow, &c2500, in, seed++);
    in[0] = NULL;
    in[1] = &c1000;
    runCase("in place", &fnPow, &c1000, in, seed++);
  }
}

/* The VML mode does not depend on what the thread set (#232, G64): the
   same bits after vmlSetMode(VML_LA | VML_FTZDAZ_ON | IGNORE), subnormal
   results kept, no error status, no errno. Runs in a thread of its own:
   vmlSetMode applies to the calling thread only. */
typedef struct ModeResult {
  int sameBits, subnormal, statusAfter, errnoAfter, ignoreStatus;
} ModeResult;

static void runExp(const nl_Array *x, const nl_Array *y) {
  nl_Iter it;
  const nl_Array *in[1];
  in[0] = x;
  if (nl_iterInit(&it, y, 1, in, NL_ITER_BLOCKS, NULL) == NL_OK) {
    (void)be_vmlRun(&it, expFloat64, NULL);
    nl_iterFree(&it);
  }
}

static void modeThread(void *arg) {
  ModeResult *res = arg;
  enum { N = 4096 };
  nl_ArrayStore x, y1, y2;
  int64_t n = N, k;
  double *xd, *y1d, *y2d, scratch[4];
  const double over[4] = {1000.0, 1000.0, 1000.0, 1000.0};
  Rng r = {77};
  memset(res, 0, sizeof *res);
  if (nl_arrayNew(&x.a, NL_FLOAT64, 1, &n, 0, NULL) != NL_OK)
    return;
  if (nl_arrayNew(&y1.a, NL_FLOAT64, 1, &n, 0, NULL) != NL_OK) {
    nl_arrayRelease(&x.a);
    return;
  }
  if (nl_arrayNew(&y2.a, NL_FLOAT64, 1, &n, 0, NULL) != NL_OK) {
    nl_arrayRelease(&x.a);
    nl_arrayRelease(&y1.a);
    return;
  }
  xd = (double *)nl_arrayData(&x.a);
  y1d = (double *)nl_arrayData(&y1.a);
  y2d = (double *)nl_arrayData(&y2.a);
  for (k = 0; k < N; k++)
    xd[k] = rndRange(&r, -745.0, 710.0);
  xd[0] = -740.0;  /* exp(-740) is subnormal, 4.2e-322 */
  xd[1] = 1000.0;  /* overflow */
  xd[2] = NAN;

  runExp(&x.a, &y1.a);
  (void)vmlClearErrStatus();
  (void)vmlSetMode(VML_LA | VML_FTZDAZ_ON | VML_ERRMODE_IGNORE);
  errno = 0;
  runExp(&x.a, &y2.a);
  res->errnoAfter = errno;
  res->statusAfter = vmlGetErrStatus();
  res->sameBits = memcmp(y1d, y2d, N * sizeof(double)) == 0;
  res->subnormal = y2d[0] > 0.0 && y2d[0] < 2.2250738585072014e-308;
  /* counter-check: a mode without its own error bits takes the
     thread's IGNORE and sets the status */
  vmdExp(4, over, scratch, VML_HA | VML_FTZDAZ_OFF);
  res->ignoreStatus = vmlGetErrStatus();
  (void)vmlClearErrStatus();
  nl_arrayRelease(&x.a);
  nl_arrayRelease(&y1.a);
  nl_arrayRelease(&y2.a);
}

static void testVmlMode(void) {
  ModeResult res;
  nlt_Thread t;
  NL_CHECK(nlt_threadStart(&t, modeThread, &res));
  nlt_threadJoin(t);
  NL_CHECK(res.sameBits);
  NL_CHECK(res.subnormal);
  NL_CHECK_I64(res.statusAfter, ==, VML_STATUS_OK);
  NL_CHECK_I64(res.errnoAfter, ==, 0);
  NL_CHECK_I64(res.ignoreStatus, !=, VML_STATUS_OK);
}

/* ---- threads -------------------------------------------------------------
** Threads one after another arm the hook (as every backend function
** does: half of them only through be_vmlRun) and compute with BLAS,
** LAPACK and VML; MKL's buffers of each are freed when it ends, so
** mkl_mem_stat is back at 0 (G62, #230), and the hook ran once per
** thread. On Linux MKL frees them itself; on Windows only the hook does
** (section 15, M4).
*/

typedef struct Work {
  int arm;            /* 0 no hook, 1 be_threadArm first, 2 only through
                         be_vmlRun after BLAS and LAPACK */
  int ok;
  int64_t memInThread;
} Work;

static void work(void *arg) {
  Work *w = arg;
  enum { N = 128 };
  double *a = malloc(N * N * sizeof *a), *b = malloc(N * N * sizeof *b);
  double *c = malloc(N * N * sizeof *c), *x = malloc(N * sizeof *x);
  MKL_INT *ipiv = malloc(N * sizeof *ipiv);
  MKL_INT n = N, nrhs = 1, info = -1;
  nl_ArrayStore y;
  int64_t len = N * N, i, j;
  int nb = 0;
  w->ok = 0;
  if (a == NULL || b == NULL || c == NULL || x == NULL || ipiv == NULL)
    goto done;
  if (w->arm == 1)
    be_threadArm();
  for (j = 0; j < N; j++)
    for (i = 0; i < N; i++)
      a[i + j * N] = 1.0 / (double)(i + j + 1) + (i == j ? (double)N : 0.0);
  memcpy(b, a, N * N * sizeof *a);
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, a,
              n, b, n, 0.0, c, n);
  for (i = 0; i < N; i++)
    x[i] = 1.0;
  dgesv(&n, &nrhs, a, &n, ipiv, x, &n, &info);
  /* VML through the iterator on c / N^2 */
  if (w->arm && nl_arrayNew(&y.a, NL_FLOAT64, 1, &len, 0, NULL) == NL_OK) {
    nl_ArrayStore cv;
    nl_Iter it;
    const nl_Array *in[1];
    nl_Buffer *cb = NULL;
    for (i = 0; i < N * N; i++)
      c[i] /= (double)(N * N);
    if (nl_bufferNew(N * N * sizeof *c, 0, NULL, &cb) == NL_OK) {
      memcpy(cb->data, c, N * N * sizeof *c);
      if (nl_arrayView(&cv.a, cb, 0, NL_FLOAT64, 1, &len, NULL, 0)
          == NL_OK) {
        in[0] = &cv.a;
        if (nl_iterInit(&it, &y.a, 1, in, NL_ITER_BLOCKS, NULL) == NL_OK) {
          (void)be_vmlRun(&it, expFloat64, NULL);
          nl_iterFree(&it);
        }
        nl_arrayRelease(&cv.a);
      }
      nl_bufferRelease(cb);
    }
    nl_arrayRelease(&y.a);
  }
  w->memInThread = (int64_t)mkl_mem_stat(&nb);
  w->ok = info == 0;
done:
  free(a);
  free(b);
  free(c);
  free(x);
  free(ipiv);
}

static void testThreads(void) {
  enum { THREADS = 16 };
  int nb = -1, k, sawBuffers = 0;
  int64_t start, after, exits;
  Work w;
  nlt_Thread t;
  NL_CHECK_I64(be_init(NULL), ==, NL_OK);
  start = (int64_t)mkl_mem_stat(&nb);
  NL_CHECK_I64(start, ==, 0);
  NL_CHECK_I64(nb, ==, 0);
  exits = be_testThreadExits();
  for (k = 0; k < THREADS; k++) {
    w.arm = 1 + k % 2;
    NL_CHECK(nlt_threadStart(&t, work, &w));
    nlt_threadJoin(t);
    NL_CHECK_MSG(w.ok, "thread %d computed", k + 1);
    if (w.memInThread > 0)
      sawBuffers++;
    after = (int64_t)mkl_mem_stat(&nb);
    NL_CHECK_MSG(after == 0 && nb == 0, "after thread %d: mkl_mem_stat "
                 "%lld bytes in %d buffers", k + 1, (long long)after, nb);
    /* the hook ran in the thread before it ended */
    NL_CHECK_I64(be_testThreadExits() - exits, ==, k + 1);
  }
  /* the threads did hold buffers of MKL, so the check above means
     something */
  NL_CHECK_I64(sawBuffers, ==, THREADS);
  printf("info: a thread holds %lld bytes of MKL after its work\n",
         (long long)w.memInThread);

  /* a thread that does not arm the hook, last: on Windows MKL keeps its
     buffers (M4), on Linux it frees them itself; only reported */
  w.arm = 0;
  if (nlt_threadStart(&t, work, &w)) {
    nlt_threadJoin(t);
    NL_CHECK_I64(be_testThreadExits() - exits, ==, THREADS);
    after = (int64_t)mkl_mem_stat(&nb);
    printf("info: a thread without the hook left %lld bytes in %d "
           "buffers (section 15, M4)\n", (long long)after, nb);
  }
}

/* ---- cbwr ----------------------------------------------------------------
** The load-time initialization of luaopen_numlu (section 6, #233):
** through the once function the backend's step, the pin and the "C"
** locale; then reproducible results can still be switched on (#186,
** #191). bind-module repeats this with the real module.
*/

static nl_OnceFlag stepFlag = NL_ONCE_INIT;
static int stepBackend = -1, stepText = -1, stepPin = -1;
static const char *stepFailed = NULL;

static void loadStep(void) {
  stepBackend = be_init(&stepFailed);
  stepPin = nl_pinSelf();
  stepText = nl_textInit();
}

static void testCbwr(void) {
  double x[4] = {0.0, 1.0, -1.0, 2.0}, y[4];
  int i, ok = 1;
  nl_once(&stepFlag, loadStep);
  NL_CHECK_I64(stepBackend, ==, NL_OK);
  NL_CHECK(stepFailed == NULL);
  NL_CHECK_I64(stepPin, ==, 1);
  NL_CHECK_I64(stepText, ==, 1);
  /* numlu._BACKEND is no MKL call */
  NL_CHECK(strncmp(be_name(), "MKL ", 4) == 0);
  NL_CHECK_I64(mkl_cbwr_set(MKL_CBWR_COMPATIBLE), ==, MKL_CBWR_SUCCESS);
  NL_CHECK_I64(mkl_cbwr_get(MKL_CBWR_BRANCH), ==, MKL_CBWR_COMPATIBLE);
  /* MKL computes afterwards */
  vmdExp(4, x, y, BE_VML_MODE);
  for (i = 0; i < 4; i++)
    if (!(fabs(y[i] - exp(x[i])) <= 1e-15 * exp(x[i])))
      ok = 0;
  NL_CHECK(ok);
}

static void testCbwrBlocked(void) {
  nl_ArrayStore x, y;
  int64_t n = 100;
  NL_CHECK_I64(be_init(NULL), ==, NL_OK);
  NL_CHECK(nl_arrayNew(&x.a, NL_FLOAT64, 1, &n, 1, NULL) == NL_OK);
  NL_CHECK(nl_arrayNew(&y.a, NL_FLOAT64, 1, &n, 0, NULL) == NL_OK);
  runExp(&x.a, &y.a);
  NL_CHECK_F64(((double *)nl_arrayData(&y.a))[99], ==, 1.0);
  /* one VML call: from now on mkl_cbwr_set fails (measured, #213), so
     the check of testCbwr can fail */
  NL_CHECK_I64(mkl_cbwr_set(MKL_CBWR_COMPATIBLE), !=, MKL_CBWR_SUCCESS);
  nl_arrayRelease(&x.a);
  nl_arrayRelease(&y.a);
}

/* ---- version -------------------------------------------------------------
** In a process of its own: mkl_get_version blocks mkl_cbwr_set */

static void testVersion(void) {
  MKLVersion v;
  char got[64];
  mkl_get_version(&v);
  snprintf(got, sizeof got, "MKL %d.%d", (int)v.MajorVersion,
           (int)v.UpdateVersion);
  NL_CHECK_STR(be_name(), got);
  printf("mkl_get_version: %d.%d.%d, build %s; numlu._BACKEND \"%s\"\n",
         (int)v.MajorVersion, (int)v.MinorVersion, (int)v.UpdateVersion,
         v.Build, be_name());
  testName();
}

/* ---- xerbla-default ------------------------------------------------------
** Without be_init MKL's own xerbla prints its message (CTest expects it),
** so the quiet base part shows that be_init set numlu's handler */

static void testXerblaDefault(void) {
  NL_CHECK_I64(gesvMinusOne(), ==, -1);
  fflush(stdout);
}

int main(int argc, char **argv) {
  const char *part = argc > 1 ? argv[1] : "base";
  if (argc > 2)
    part = "";
  if (strcmp(part, "base") == 0) {
    NL_RUN(testName);
    NL_RUN(testInit);
    NL_RUN(testXerbla);
    NL_RUN(testInfoMessage);
    NL_RUN(testVmlLayouts);
    NL_RUN(testVmlMode);
  } else if (strcmp(part, "threads") == 0) {
    NL_RUN(testThreads);
  } else if (strcmp(part, "cbwr") == 0) {
    NL_RUN(testCbwr);
  } else if (strcmp(part, "cbwr-blocked") == 0) {
    NL_RUN(testCbwrBlocked);
  } else if (strcmp(part, "version") == 0) {
    NL_RUN(testVersion);
  } else if (strcmp(part, "xerbla-default") == 0) {
    NL_RUN(testXerblaDefault);
  } else {
    fprintf(stderr, "usage: test_backend [base | threads | cbwr | "
            "cbwr-blocked | version | xerbla-default]\n");
    return 2;
  }
  return nlt_finish();
}
