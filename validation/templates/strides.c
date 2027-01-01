/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** val-strides (PLAN.md, phase 0; design section 10, #59): BLAS and VML
** with negative and large increments. A plain program on the backend
** layer (MKL static, ILP64, sequential), no Lua: a tool test (design
** section 16). It carries the prototype of the backend helper that hands
** a 1-D view to MKL (blasOne, blasTwo, iamaxBack, vmlCall) and checks it
** against the plain mathematics of the view:
**
**   raw    MKL without the helper: iamax with incx <= 0, BLAS from the
**          lowest address, strided VML from the pointer passed, and
**          increment 0 (INFO lines)
**   blas1  level 1 in float64 and complex128, strides +-1, +-2, +-3
**   blas2  gemv, ger, geru, gerc with vector strides of either sign and
**          submatrices (lda > m)
**   vml    eleven float64 and four complex128 functions through vmlCall,
**          bit for bit against the contiguous call
**   large  <case>: increments and leading dimensions 2^28 + 1,
**          2^31 + 1, 2^32 + 1 (negative too) on reserved address space,
**          where only the pages of the elements are usable: a read or
**          write elsewhere ends the process
**   probe  <name>: one call of a VML I variant at the limits of its
**          32-bit arithmetic (may end the process)
**   info   MKL version, names of the large cases and probes
**
** Every view keeps a filler value between and around its elements; a
** call must change exactly the elements it writes (checked byte for byte
** on a snapshot) and nothing it only reads. Integer data make the
** expected results exact. One line per check (OK/FAIL) or measurement
** (INFO), read by val_strides.lua. The program is single-threaded; the
** random state and the last difference below are plain statics.
**
** Usage: strides raw|blas1|blas2|vml|info
**        strides large <case>
**        strides probe <name>
*/

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mkl.h"

#if !defined(MKL_ILP64)
#error "strides.c needs MKL_ILP64 (from MKL::MKL)"
#endif
_Static_assert(sizeof(MKL_INT) == 8, "MKL_INT must have 64 bits (ILP64)");
_Static_assert(sizeof(MKL_Complex16) == 16, "MKL_Complex16: 16 bytes");

/* The VML mode of numlu's backend (design section 10) */
#define VML_MODE (VML_HA | VML_ERRMODE_IGNORE)

/* Filler between and around the elements of a view */
static const double FILL = 1000003.0;

/* The first difference regionSame found, for the failure message */
static char lastDiff[200];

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
  char first[480];
} tally;

static void tallyCase(tally *t, int ok, const char *fmt, ...) {
  t->cases++;
  if (!ok && t->fails++ == 0) {
    va_list ap;
    size_t used;
    va_start(ap, fmt);
    vsnprintf(t->first, sizeof t->first, fmt, ap);
    va_end(ap);
    used = strlen(t->first);
    if (lastDiff[0] && used + 4 < sizeof t->first)
      snprintf(t->first + used, sizeof t->first - used, " (%s)", lastDiff);
  }
  lastDiff[0] = '\0';
}

static void tallyReport(const tally *t, const char *what) {
  if (t->fails == 0)
    out("OK", "%s: %ld cases", what, t->cases);
  else
    out("FAIL", "%s: %ld of %ld cases wrong, first: %s", what, t->fails,
        t->cases, t->first);
}

/* ------------------------------------------------------------------------
** Random numbers (splitmix64), integer data and floats
*/

static uint64_t rngState = 20261218;

static uint64_t rngNext(void) {
  uint64_t z = (rngState += 0x9e3779b97f4a7c15u);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
  return z ^ (z >> 31);
}

/* Uniform in [lo, hi) */
static double rngUniform(double lo, double hi) {
  return lo + (hi - lo) * (double)(rngNext() >> 11) * 0x1p-53;
}

/* Integer in [-8, 8] without 0: exact sums and products, many ties for
   iamax, and no signed zeros, whose sign would depend on the order of
   the operations */
static double rngSmall(void) {
  int v = (int)(rngNext() % 16) - 8;
  return (double)(v >= 0 ? v + 1 : v);
}

/* ------------------------------------------------------------------------
** Regions: memory of one view or matrix. A dense region is one malloc
** block filled with FILL. A sparse region reserves address space and
** makes only the pages of the elements usable (filled with FILL); any
** other access ends the process (SIGSEGV, access violation). A snapshot
** copies every usable part; the test writes the expected values into it
** and compares byte for byte after the call.
*/

#define MAXCHUNK 32

typedef struct {
  char *base;
  size_t size;
  char *snap;
} chunk;

typedef struct {
  char *mem;
  size_t size;
  int sparse;
  int nch;
  chunk ch[MAXCHUNK];
} region;

static size_t pageSize(void) {
#if defined(_WIN32)
  SYSTEM_INFO si;
  GetSystemInfo(&si);
  return (size_t)si.dwPageSize;
#else
  return (size_t)sysconf(_SC_PAGESIZE);
#endif
}

static void fillDoubles(char *p, size_t bytes) {
  size_t i;
  for (i = 0; i + sizeof(double) <= bytes; i += sizeof(double))
    memcpy(p + i, &FILL, sizeof(double));
}

static int regionInit(region *r, size_t bytes, int sparse) {
  memset(r, 0, sizeof *r);
  r->size = bytes;
  r->sparse = sparse;
  if (!sparse) {
    r->mem = malloc(bytes);
    if (r->mem == NULL)
      return 0;
    fillDoubles(r->mem, bytes);
    r->ch[0].base = r->mem;
    r->ch[0].size = bytes;
    r->nch = 1;
    return 1;
  }
#if defined(_WIN32)
  r->mem = VirtualAlloc(NULL, bytes, MEM_RESERVE, PAGE_NOACCESS);
  return r->mem != NULL;
#else
  {
    void *p = mmap(NULL, bytes, PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    r->mem = p == MAP_FAILED ? NULL : p;
    return r->mem != NULL;
  }
#endif
}

/* Sparse regions: makes the pages of [p, p + len) usable */
static int regionTouch(region *r, char *p, size_t len) {
  size_t ps = pageSize();
  char *pg = r->mem + ((size_t)(p - r->mem) / ps) * ps;
  for (; pg < p + len; pg += ps) {
    int i, seen = 0;
    for (i = 0; i < r->nch; i++)
      if (r->ch[i].base == pg)
        seen = 1;
    if (seen)
      continue;
    if (r->nch == MAXCHUNK)
      return 0;
#if defined(_WIN32)
    if (VirtualAlloc(pg, ps, MEM_COMMIT, PAGE_READWRITE) == NULL)
      return 0;
#else
    if (mprotect(pg, ps, PROT_READ | PROT_WRITE) != 0)
      return 0;
#endif
    fillDoubles(pg, ps);
    r->ch[r->nch].base = pg;
    r->ch[r->nch].size = ps;
    r->nch++;
  }
  return 1;
}

static void regionFree(region *r) {
  int i;
  for (i = 0; i < r->nch; i++) {
    free(r->ch[i].snap);
    r->ch[i].snap = NULL;
  }
  if (r->mem == NULL)
    return;
  if (!r->sparse)
    free(r->mem);
  else {
#if defined(_WIN32)
    VirtualFree(r->mem, 0, MEM_RELEASE);
#else
    munmap(r->mem, r->size);
#endif
  }
  r->mem = NULL;
}

static int regionSnap(region *r) {
  int i;
  for (i = 0; i < r->nch; i++) {
    free(r->ch[i].snap);
    r->ch[i].snap = malloc(r->ch[i].size);
    if (r->ch[i].snap == NULL)
      return 0;
    memcpy(r->ch[i].snap, r->ch[i].base, r->ch[i].size);
  }
  return 1;
}

/* Writes an expected value into the snapshot */
static void snapPut(region *r, const char *addr, const void *v,
                    size_t len) {
  int i;
  for (i = 0; i < r->nch; i++) {
    chunk *c = &r->ch[i];
    if (addr >= c->base && addr + len <= c->base + c->size) {
      memcpy(c->snap + (addr - c->base), v, len);
      return;
    }
  }
}

/* 1 if the region equals its snapshot byte for byte */
static int regionSame(const region *r) {
  int i;
  for (i = 0; i < r->nch; i++)
    if (memcmp(r->ch[i].base, r->ch[i].snap, r->ch[i].size) != 0) {
      size_t k;
      for (k = 0; k + sizeof(double) <= r->ch[i].size;
           k += sizeof(double)) {
        double got, want;
        memcpy(&got, r->ch[i].base + k, sizeof got);
        memcpy(&want, r->ch[i].snap + k, sizeof want);
        if (!(memcmp(&got, &want, sizeof got) == 0)) {
          snprintf(lastDiff, sizeof lastDiff, "byte %lld of the region: "
                   "%.17g, expected %.17g",
                   (long long)(r->ch[i].base + k - r->mem), got, want);
          break;
        }
      }
      return 0;
    }
  return 1;
}

/* ------------------------------------------------------------------------
** Views and matrices. A view is a 1-D numlu view: the address of its
** logical element 1 (first), the length n and the stride s in elements,
** either sign; element i (from 0) lies at first + i * s elements. w is
** the number of doubles per element (1 float64, 2 complex128).
*/

typedef struct {
  region r;
  char *first;
  MKL_INT n;
  MKL_INT s;
  int w;
} view;

typedef struct {
  region r;
  char *a;
  MKL_INT m;
  MKL_INT n;
  MKL_INT lda;
  int w;
} matrix;

static MKL_INT absInc(MKL_INT s) {
  return s < 0 ? -s : s;
}

static size_t elemSize(int w) {
  return (size_t)w * sizeof(double);
}

static char *elemAddr(const view *v, MKL_INT i) {
  return v->first + (ptrdiff_t)(i * v->s) * (ptrdiff_t)elemSize(v->w);
}

static int viewNew(view *v, MKL_INT n, MKL_INT s, int w, int sparse) {
  size_t es = elemSize(w);
  size_t span = ((size_t)(n - 1) * (size_t)absInc(s) + 1) * es;
  size_t pad = sparse ? pageSize() : 4 * es;
  MKL_INT i;
  v->n = n;
  v->s = s;
  v->w = w;
  if (!regionInit(&v->r, span + 2 * pad, sparse))
    return 0;
  v->first = v->r.mem + pad
    + (s < 0 ? (size_t)(n - 1) * (size_t)(-s) * es : 0);
  if (sparse)
    for (i = 0; i < n; i++)
      if (!regionTouch(&v->r, elemAddr(v, i), es))
        return 0;
  return 1;
}

static void setD(view *v, MKL_INT i, double x) {
  memcpy(elemAddr(v, i), &x, sizeof x);
}

static double getD(const view *v, MKL_INT i) {
  double x;
  memcpy(&x, elemAddr(v, i), sizeof x);
  return x;
}

static void setZ(view *v, MKL_INT i, MKL_Complex16 z) {
  memcpy(elemAddr(v, i), &z, sizeof z);
}

static MKL_Complex16 getZ(const view *v, MKL_INT i) {
  MKL_Complex16 z;
  memcpy(&z, elemAddr(v, i), sizeof z);
  return z;
}

static void expectD(view *v, MKL_INT i, double x) {
  snapPut(&v->r, elemAddr(v, i), &x, sizeof x);
}

static void expectZ(view *v, MKL_INT i, MKL_Complex16 z) {
  snapPut(&v->r, elemAddr(v, i), &z, sizeof z);
}

static char *matAddr(const matrix *A, MKL_INT i, MKL_INT j) {
  return A->a + (size_t)(i + j * A->lda) * elemSize(A->w);
}

static int matNew(matrix *A, MKL_INT m, MKL_INT n, MKL_INT lda, int w,
                  int sparse) {
  size_t es = elemSize(w);
  size_t span = ((size_t)(n - 1) * (size_t)lda + (size_t)m) * es;
  size_t pad = sparse ? pageSize() : 4 * es;
  MKL_INT i, j;
  A->m = m;
  A->n = n;
  A->lda = lda;
  A->w = w;
  if (!regionInit(&A->r, span + 2 * pad, sparse))
    return 0;
  A->a = A->r.mem + pad;
  if (sparse)
    for (j = 0; j < n; j++)
      for (i = 0; i < m; i++)
        if (!regionTouch(&A->r, matAddr(A, i, j), es))
          return 0;
  return 1;
}

/* ------------------------------------------------------------------------
** The prototype of the backend helper (design section 10, "Negative
** strides to MKL"). numlu's view points to its logical element 1, which
** for a negative stride is the highest address; BLAS wants the lowest
** address for every increment and walks a negative increment backwards
** from the end, so that BLAS element i is the view's element i.
*/

static char *lowestAddr(const view *v) {
  return v->s < 0 ? elemAddr(v, v->n - 1) : v->first;
}

/* Routines with one vector (nrm2, asum, scal, iamax): lowest address,
   positive increment; the elements are visited in reverse order */
typedef struct {
  void *p;
  MKL_INT inc;
} blasVec;

static blasVec blasOne(const view *v) {
  blasVec b;
  b.p = lowestAddr(v);
  b.inc = absInc(v->s);
  return b;
}

/* Routines with two vectors (dot, axpy, copy, swap, gemv, ger): lowest
   address, increment with its sign */
static blasVec blasTwo(const view *v) {
  blasVec b;
  b.p = lowestAddr(v);
  b.inc = v->s;
  return b;
}

/* The 0-based index of iamax on blasOne back to the view's order: with
   equal magnitudes the last element of the view wins */
static MKL_INT iamaxBack(size_t k, const view *v) {
  return v->s < 0 ? v->n - 1 - (MKL_INT)k : (MKL_INT)k;
}

/* VML (design section 10, #165, #225). Measured here: the I variants
   (vmdExpI) take an increment of 2^31 or more wrongly (float64: the
   increment itself, complex128: already when 2 (n - 1) |increment| reaches
   2^31 with an increment other than 1) and then read and write wrong
   addresses; with an increment 0 (on an input or the output) they fail from
   n = 2^31 (float64) or 2^30 (complex128) on, the bug Intel confirmed in
   June 2026; the complex I variants with an increment other than 1 give
   other bits than the contiguous call in a few elements (vmzExpI), the
   float64 ones the same bits. Hence the rule: all strides negative are
   turned round (an elementwise function does not care about the order); then
   all increments 1 -> the contiguous variant; float64 with positive
   increments up to VML_I_MAX -> the I variant, in pieces of at most
   VML_I_MAX elements (a precaution: n beyond 2^31 with increments other than
   0 and 1 is not measured); everything else (stride 0, mixed signs, complex
   with an increment other than 1, larger increments) block by block through
   a buffer. */
#define VML_BLOCK 1024
#define VML_I_MAX ((MKL_INT)0x7fffffff)

typedef void (*vmlDI)(const MKL_INT n, const double a[], const MKL_INT inca,
                      double r[], const MKL_INT incr, MKL_INT64 mode);
typedef void (*vmlD)(const MKL_INT n, const double a[], double r[],
                     MKL_INT64 mode);
typedef void (*vmlZI)(const MKL_INT n, const MKL_Complex16 a[],
                      const MKL_INT inca, MKL_Complex16 r[],
                      const MKL_INT incr, MKL_INT64 mode);
typedef void (*vmlZ)(const MKL_INT n, const MKL_Complex16 a[],
                     MKL_Complex16 r[], MKL_INT64 mode);
typedef void (*vmlDDI)(const MKL_INT n, const double a[], const MKL_INT inca,
                       const double b[], const MKL_INT incb, double r[],
                       const MKL_INT incr, MKL_INT64 mode);
typedef void (*vmlDD)(const MKL_INT n, const double a[], const double b[],
                      double r[], MKL_INT64 mode);

/* One VML function: float64 with one input (di, d), with two inputs
   (ddi, dd) or complex128 with one input (zi, z) */
typedef struct {
  const char *name;
  vmlDI di;
  vmlD d;
  vmlDDI ddi;
  vmlDD dd;
  vmlZI zi;
  vmlZ z;
  double lo;
  double hi;
} vmlFun;

enum { PATH_CONTIG, PATH_I, PATH_BUFFER };

/* r := f(a, b) for views of one length; b is NULL for one input. Returns
   the path; *turned says whether the strides were turned round. */
static int vmlCall(const vmlFun *fn, const view *a, const view *b,
                   view *r, int *turned) {
  MKL_INT n = a->n, k, i;
  MKL_INT sa = a->s, sb = b ? b->s : 1, sr = r->s;
  char *pa = a->first, *pb = b ? b->first : NULL, *pr = r->first;
  size_t es = elemSize(a->w);
  *turned = 0;
  if (sa < 0 && (b == NULL || sb < 0) && sr < 0) {
    pa = lowestAddr(a);
    pb = b ? lowestAddr(b) : NULL;
    pr = lowestAddr(r);
    sa = -sa;
    sb = -sb;
    sr = -sr;
    *turned = 1;
  }
  if (sa == 1 && sb == 1 && sr == 1) {
    if (fn->d)
      fn->d(n, (const double *)pa, (double *)pr, VML_MODE);
    else if (fn->dd)
      fn->dd(n, (const double *)pa, (const double *)pb, (double *)pr,
             VML_MODE);
    else
      fn->z(n, (const MKL_Complex16 *)pa, (MKL_Complex16 *)pr, VML_MODE);
    return PATH_CONTIG;
  }
  if (fn->z == NULL && sa > 0 && sb > 0 && sr > 0 && sa <= VML_I_MAX
      && sb <= VML_I_MAX && sr <= VML_I_MAX) {
    for (k = 0; k < n; k += VML_I_MAX) {
      MKL_INT nb = n - k < VML_I_MAX ? n - k : VML_I_MAX;
      const double *qa = (const double *)(pa + (size_t)(k * sa) * es);
      double *qr = (double *)(pr + (size_t)(k * sr) * es);
      if (fn->di)
        fn->di(nb, qa, sa, qr, sr, VML_MODE);
      else
        fn->ddi(nb, qa, sa, (const double *)(pb + (size_t)(k * sb) * es),
                sb, qr, sr, VML_MODE);
    }
    return PATH_I;
  }
  {
    double ba[VML_BLOCK * 2], bb[VML_BLOCK], br[VML_BLOCK * 2];
    for (k = 0; k < n; k += VML_BLOCK) {
      MKL_INT nb = n - k < VML_BLOCK ? n - k : VML_BLOCK;
      for (i = 0; i < nb; i++) {
        memcpy((char *)ba + (size_t)i * es, elemAddr(a, k + i), es);
        if (b)
          bb[i] = getD(b, k + i);
      }
      if (fn->d)
        fn->d(nb, ba, br, VML_MODE);
      else if (fn->dd)
        fn->dd(nb, ba, bb, br, VML_MODE);
      else
        fn->z(nb, (const MKL_Complex16 *)ba, (MKL_Complex16 *)br,
              VML_MODE);
      for (i = 0; i < nb; i++)
        memcpy(elemAddr(r, k + i), (char *)br + (size_t)i * es, es);
    }
    return PATH_BUFFER;
  }
}

/* ------------------------------------------------------------------------
** Helpers for expected values
*/

static MKL_Complex16 cz(double re, double im) {
  MKL_Complex16 z;
  z.real = re;
  z.imag = im;
  return z;
}

static MKL_Complex16 zmul(MKL_Complex16 a, MKL_Complex16 b) {
  return cz(a.real * b.real - a.imag * b.imag,
            a.real * b.imag + a.imag * b.real);
}

static MKL_Complex16 zadd(MKL_Complex16 a, MKL_Complex16 b) {
  return cz(a.real + b.real, a.imag + b.imag);
}

static MKL_Complex16 zconj(MKL_Complex16 a) {
  return cz(a.real, -a.imag);
}

static int zeq(MKL_Complex16 a, MKL_Complex16 b) {
  return a.real == b.real && a.imag == b.imag;
}

static int sameBits(double a, double b) {
  return memcmp(&a, &b, sizeof a) == 0;
}

/* |got - want| <= 4 ulp of want (nrm2 is not exactly rounded) */
static int near4(double got, double want) {
  return fabs(got - want) <= 4.0 * 0x1p-52 * fabs(want);
}

static void fillSmallD(view *v) {
  MKL_INT i;
  for (i = 0; i < v->n; i++)
    setD(v, i, rngSmall());
}

static void fillSmallZ(view *v) {
  MKL_INT i;
  for (i = 0; i < v->n; i++)
    setZ(v, i, cz(rngSmall(), rngSmall()));
}

/* Logical index of the largest |x| (float64) or |re| + |im| (complex,
   the BLAS measure); first or last of equal ones */
static MKL_INT argmaxView(const view *v, int last) {
  MKL_INT i, best = 0;
  double bm = -1.0;
  for (i = 0; i < v->n; i++) {
    double m;
    if (v->w == 1)
      m = fabs(getD(v, i));
    else {
      MKL_Complex16 z = getZ(v, i);
      m = fabs(z.real) + fabs(z.imag);
    }
    if (m > bm || (last && m == bm)) {
      bm = m;
      best = i;
    }
  }
  return best;
}

static const MKL_INT NS[] = {1, 2, 7, 64, 1001};
static const MKL_INT STRIDES[] = {1, 2, 3, -1, -2, -3};
#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))

/* ------------------------------------------------------------------------
** blas1: level 1 through the helper, integer data, exact results
*/

/* Routines with one vector, float64 and complex128 */
static void blas1One(int sparse, const MKL_INT *ns, int nns,
                     const MKL_INT *ss, int nss, const char *label) {
  tally tn = {0}, ta = {0}, tsc = {0}, ti = {0};
  tally zn = {0}, za = {0}, zsc = {0}, zds = {0}, zi = {0};
  long lastWins = 0;
  blasVec bv;
  int a, b;
  char what[160];
  for (a = 0; a < nns; a++)
    for (b = 0; b < nss; b++) {
      MKL_INT n = ns[a], s = ss[b], i;
      view x, z;
      double sum, sq, got;
      if (!viewNew(&x, n, s, 1, sparse) || !viewNew(&z, n, s, 2, sparse)) {
        out("FAIL", "%s: no memory for n=%lld s=%lld", label, (long long)n,
            (long long)s);
        return;
      }
      fillSmallD(&x);
      fillSmallZ(&z);
      /* float64 */
      sum = 0.0;
      sq = 0.0;
      for (i = 0; i < n; i++) {
        sum += fabs(getD(&x, i));
        sq += getD(&x, i) * getD(&x, i);
      }
      regionSnap(&x.r);
      bv = blasOne(&x);
      got = cblas_dnrm2(n, bv.p, bv.inc);
      tallyCase(&tn, near4(got, sqrt(sq)) && regionSame(&x.r),
                "n=%lld s=%lld: %.17g, expected %.17g", (long long)n,
                (long long)s, got, sqrt(sq));
      bv = blasOne(&x);
      got = cblas_dasum(n, bv.p, bv.inc);
      tallyCase(&ta, got == sum && regionSame(&x.r),
                "n=%lld s=%lld: %.17g, expected %.17g", (long long)n,
                (long long)s, got, sum);
      {
        bv = blasOne(&x);
        MKL_INT k = iamaxBack(cblas_idamax(n, bv.p, bv.inc), &x);
        MKL_INT want = argmaxView(&x, s < 0);
        tallyCase(&ti, k == want && regionSame(&x.r),
                  "n=%lld s=%lld: %lld, expected %lld", (long long)n,
                  (long long)s, (long long)k, (long long)want);
        if (k != argmaxView(&x, 0))
          lastWins++;
      }
      for (i = 0; i < n; i++)
        expectD(&x, i, -3.0 * getD(&x, i));
      bv = blasOne(&x);
      cblas_dscal(n, -3.0, bv.p, bv.inc);
      tallyCase(&tsc, regionSame(&x.r), "n=%lld s=%lld", (long long)n,
                (long long)s);
      /* complex128 */
      sum = 0.0;
      sq = 0.0;
      for (i = 0; i < n; i++) {
        MKL_Complex16 v = getZ(&z, i);
        sum += fabs(v.real) + fabs(v.imag);
        sq += v.real * v.real + v.imag * v.imag;
      }
      regionSnap(&z.r);
      bv = blasOne(&z);
      got = cblas_dznrm2(n, bv.p, bv.inc);
      tallyCase(&zn, near4(got, sqrt(sq)) && regionSame(&z.r),
                "n=%lld s=%lld: %.17g, expected %.17g", (long long)n,
                (long long)s, got, sqrt(sq));
      bv = blasOne(&z);
      got = cblas_dzasum(n, bv.p, bv.inc);
      tallyCase(&za, got == sum && regionSame(&z.r),
                "n=%lld s=%lld: %.17g, expected %.17g", (long long)n,
                (long long)s, got, sum);
      {
        bv = blasOne(&z);
        MKL_INT k = iamaxBack(cblas_izamax(n, bv.p, bv.inc), &z);
        MKL_INT want = argmaxView(&z, s < 0);
        tallyCase(&zi, k == want && regionSame(&z.r),
                  "n=%lld s=%lld: %lld, expected %lld", (long long)n,
                  (long long)s, (long long)k, (long long)want);
      }
      {
        MKL_Complex16 alpha = cz(2.0, -1.0);
        for (i = 0; i < n; i++)
          expectZ(&z, i, zmul(alpha, getZ(&z, i)));
        bv = blasOne(&z);
        cblas_zscal(n, &alpha, bv.p, bv.inc);
        tallyCase(&zsc, regionSame(&z.r), "n=%lld s=%lld", (long long)n,
                  (long long)s);
        regionSnap(&z.r);
        for (i = 0; i < n; i++) {
          MKL_Complex16 v = getZ(&z, i);
          expectZ(&z, i, cz(-2.0 * v.real, -2.0 * v.imag));
        }
        bv = blasOne(&z);
        cblas_zdscal(n, -2.0, bv.p, bv.inc);
        tallyCase(&zds, regionSame(&z.r), "n=%lld s=%lld", (long long)n,
                  (long long)s);
      }
      regionFree(&x.r);
      regionFree(&z.r);
    }
  snprintf(what, sizeof what, "%s dnrm2", label);
  tallyReport(&tn, what);
  snprintf(what, sizeof what, "%s dasum", label);
  tallyReport(&ta, what);
  snprintf(what, sizeof what, "%s dscal", label);
  tallyReport(&tsc, what);
  snprintf(what, sizeof what, "%s idamax (mirrored back)", label);
  tallyReport(&ti, what);
  snprintf(what, sizeof what, "%s dznrm2", label);
  tallyReport(&zn, what);
  snprintf(what, sizeof what, "%s dzasum", label);
  tallyReport(&za, what);
  snprintf(what, sizeof what, "%s zscal", label);
  tallyReport(&zsc, what);
  snprintf(what, sizeof what, "%s zdscal", label);
  tallyReport(&zds, what);
  snprintf(what, sizeof what, "%s izamax (mirrored back)", label);
  tallyReport(&zi, what);
  if (!sparse)
    out("INFO", "%s idamax: with a negative stride the last of equal "
        "magnitudes wins (NumPy's argmax: the first); %ld of %ld cases "
        "returned another element than first-wins", label, lastWins,
        ti.cases);
}

/* Routines with two vectors, float64 and complex128 */
static void blas1Two(int sparse, const MKL_INT *ns, int nns,
                     const MKL_INT *ss, int nss, const char *label) {
  tally td = {0}, tax = {0}, tc = {0}, tsw = {0};
  tally zu = {0}, zc = {0}, zax = {0}, zcp = {0}, zsw = {0};
  int a, b, c;
  char what[160];
  for (a = 0; a < nns; a++)
    for (b = 0; b < nss; b++)
      for (c = 0; c < nss; c++) {
        MKL_INT n = ns[a], sx = ss[b], sy = ss[c], i;
        view x, y, u, v;
        double dot = 0.0, got;
        MKL_Complex16 du = cz(0, 0), dc = cz(0, 0), zr;
        if (!viewNew(&x, n, sx, 1, sparse) || !viewNew(&y, n, sy, 1, sparse)
            || !viewNew(&u, n, sx, 2, sparse)
            || !viewNew(&v, n, sy, 2, sparse)) {
          out("FAIL", "%s: no memory for n=%lld", label, (long long)n);
          return;
        }
        fillSmallD(&x);
        fillSmallD(&y);
        fillSmallZ(&u);
        fillSmallZ(&v);
#define CASE "n=%lld sx=%lld sy=%lld", (long long)n, (long long)sx, \
          (long long)sy
        /* float64 */
        for (i = 0; i < n; i++)
          dot += getD(&x, i) * getD(&y, i);
        regionSnap(&x.r);
        regionSnap(&y.r);
        {
          blasVec bx = blasTwo(&x), by = blasTwo(&y);
          got = cblas_ddot(n, bx.p, bx.inc, by.p, by.inc);
        }
        tallyCase(&td, got == dot && regionSame(&x.r) && regionSame(&y.r),
                  CASE);
        for (i = 0; i < n; i++)
          expectD(&y, i, getD(&y, i) + 2.0 * getD(&x, i));
        {
          blasVec bx = blasTwo(&x), by = blasTwo(&y);
          cblas_daxpy(n, 2.0, bx.p, bx.inc, by.p, by.inc);
        }
        tallyCase(&tax, regionSame(&x.r) && regionSame(&y.r), CASE);
        regionSnap(&y.r);
        for (i = 0; i < n; i++)
          expectD(&y, i, getD(&x, i));
        {
          blasVec bx = blasTwo(&x), by = blasTwo(&y);
          cblas_dcopy(n, bx.p, bx.inc, by.p, by.inc);
        }
        tallyCase(&tc, regionSame(&x.r) && regionSame(&y.r), CASE);
        fillSmallD(&y);
        regionSnap(&x.r);
        regionSnap(&y.r);
        for (i = 0; i < n; i++) {
          expectD(&x, i, getD(&y, i));
          expectD(&y, i, getD(&x, i));
        }
        {
          blasVec bx = blasTwo(&x), by = blasTwo(&y);
          cblas_dswap(n, bx.p, bx.inc, by.p, by.inc);
        }
        tallyCase(&tsw, regionSame(&x.r) && regionSame(&y.r), CASE);
        /* complex128 */
        for (i = 0; i < n; i++) {
          du = zadd(du, zmul(getZ(&u, i), getZ(&v, i)));
          dc = zadd(dc, zmul(zconj(getZ(&u, i)), getZ(&v, i)));
        }
        regionSnap(&u.r);
        regionSnap(&v.r);
        {
          blasVec bu = blasTwo(&u), bv = blasTwo(&v);
          cblas_zdotu_sub(n, bu.p, bu.inc, bv.p, bv.inc, &zr);
          tallyCase(&zu, zeq(zr, du) && regionSame(&u.r)
                    && regionSame(&v.r), CASE);
          cblas_zdotc_sub(n, bu.p, bu.inc, bv.p, bv.inc, &zr);
          tallyCase(&zc, zeq(zr, dc) && regionSame(&u.r)
                    && regionSame(&v.r), CASE);
        }
        {
          MKL_Complex16 alpha = cz(1.0, -2.0);
          for (i = 0; i < n; i++)
            expectZ(&v, i, zadd(getZ(&v, i), zmul(alpha, getZ(&u, i))));
          {
            blasVec bu = blasTwo(&u), bv = blasTwo(&v);
            cblas_zaxpy(n, &alpha, bu.p, bu.inc, bv.p, bv.inc);
          }
          tallyCase(&zax, regionSame(&u.r) && regionSame(&v.r), CASE);
        }
        regionSnap(&v.r);
        for (i = 0; i < n; i++)
          expectZ(&v, i, getZ(&u, i));
        {
          blasVec bu = blasTwo(&u), bv = blasTwo(&v);
          cblas_zcopy(n, bu.p, bu.inc, bv.p, bv.inc);
        }
        tallyCase(&zcp, regionSame(&u.r) && regionSame(&v.r), CASE);
        fillSmallZ(&v);
        regionSnap(&u.r);
        regionSnap(&v.r);
        for (i = 0; i < n; i++) {
          expectZ(&u, i, getZ(&v, i));
          expectZ(&v, i, getZ(&u, i));
        }
        {
          blasVec bu = blasTwo(&u), bv = blasTwo(&v);
          cblas_zswap(n, bu.p, bu.inc, bv.p, bv.inc);
        }
        tallyCase(&zsw, regionSame(&u.r) && regionSame(&v.r), CASE);
#undef CASE
        regionFree(&x.r);
        regionFree(&y.r);
        regionFree(&u.r);
        regionFree(&v.r);
      }
  snprintf(what, sizeof what, "%s ddot", label);
  tallyReport(&td, what);
  snprintf(what, sizeof what, "%s daxpy", label);
  tallyReport(&tax, what);
  snprintf(what, sizeof what, "%s dcopy", label);
  tallyReport(&tc, what);
  snprintf(what, sizeof what, "%s dswap", label);
  tallyReport(&tsw, what);
  snprintf(what, sizeof what, "%s zdotu", label);
  tallyReport(&zu, what);
  snprintf(what, sizeof what, "%s zdotc", label);
  tallyReport(&zc, what);
  snprintf(what, sizeof what, "%s zaxpy", label);
  tallyReport(&zax, what);
  snprintf(what, sizeof what, "%s zcopy", label);
  tallyReport(&zcp, what);
  snprintf(what, sizeof what, "%s zswap", label);
  tallyReport(&zsw, what);
}

/* Random data: the strided call against the same routine on a
   contiguous copy in the view's order (measurement, design section 16
   tier 2: reductions may differ in the last bits) */
static void blas1Random(void) {
  long cases = 0, dDot = 0, dNrm = 0, dAsum = 0, dAxpy = 0, rNrm = 0;
  double worst = 0.0;
  blasVec bv, bx, by;
  int a, b;
  for (a = 0; a < COUNT(NS); a++)
    for (b = 0; b < COUNT(STRIDES); b++) {
      MKL_INT n = NS[a], s = STRIDES[b], i;
      view x, y;
      double *cx = malloc((size_t)n * sizeof(double));
      double *cy = malloc((size_t)n * sizeof(double));
      double *rx = malloc((size_t)n * sizeof(double));
      double g, w;
      if (cx == NULL || cy == NULL || rx == NULL || !viewNew(&x, n, s, 1, 0)
          || !viewNew(&y, n, -s, 1, 0)) {
        out("FAIL", "blas1 random: no memory");
        return;
      }
      for (i = 0; i < n; i++) {
        setD(&x, i, rngUniform(-1.0, 1.0));
        setD(&y, i, rngUniform(-1.0, 1.0));
        cx[i] = getD(&x, i);
        cy[i] = getD(&y, i);
        rx[n - 1 - i] = cx[i];
      }
      cases++;
      bx = blasTwo(&x);
      by = blasTwo(&y);
      g = cblas_ddot(n, bx.p, bx.inc, by.p, by.inc);
      w = cblas_ddot(n, cx, 1, cy, 1);
      if (!sameBits(g, w)) {
        dDot++;
        if (w != 0.0 && fabs(g - w) / fabs(w) > worst)
          worst = fabs(g - w) / fabs(w);
      }
      bv = blasOne(&x);
      g = cblas_dnrm2(n, bv.p, bv.inc);
      if (!sameBits(g, cblas_dnrm2(n, cx, 1)))
        dNrm++;
      if (s < 0 && !sameBits(g, cblas_dnrm2(n, rx, 1)))
        rNrm++;
      bv = blasOne(&x);
      g = cblas_dasum(n, bv.p, bv.inc);
      if (!sameBits(g, cblas_dasum(n, cx, 1)))
        dAsum++;
      bx = blasTwo(&x);
      by = blasTwo(&y);
      cblas_daxpy(n, 0.7, bx.p, bx.inc, by.p, by.inc);
      cblas_daxpy(n, 0.7, cx, 1, cy, 1);
      for (i = 0; i < n; i++)
        if (!sameBits(getD(&y, i), cy[i])) {
          dAxpy++;
          break;
        }
      free(cx);
      free(cy);
      free(rx);
      regionFree(&x.r);
      regionFree(&y.r);
    }
  out("INFO", "blas1 random data, strided call against the contiguous "
      "call in the view's order, cases with other bits of %ld: ddot %ld "
      "(largest relative difference %.2g), dnrm2 %ld (negative stride "
      "against the reversed copy: %ld), dasum %ld, daxpy %ld", cases, dDot,
      worst, dNrm, rNrm, dAsum, dAxpy);
}

static void groupBlas1(void) {
  blas1One(0, NS, COUNT(NS), STRIDES, COUNT(STRIDES), "blas1");
  blas1Two(0, NS, COUNT(NS), STRIDES, COUNT(STRIDES), "blas1");
  blas1Random();
}

/* ------------------------------------------------------------------------
** blas2: gemv, ger, geru, gerc with vector strides of either sign
*/

static void fillMatD(matrix *A) {
  MKL_INT i, j;
  for (j = 0; j < A->n; j++)
    for (i = 0; i < A->m; i++) {
      double v = rngSmall();
      memcpy(matAddr(A, i, j), &v, sizeof v);
    }
}

static void fillMatZ(matrix *A) {
  MKL_INT i, j;
  for (j = 0; j < A->n; j++)
    for (i = 0; i < A->m; i++) {
      MKL_Complex16 v = cz(rngSmall(), rngSmall());
      memcpy(matAddr(A, i, j), &v, sizeof v);
    }
}

static double matD(const matrix *A, MKL_INT i, MKL_INT j) {
  double v;
  memcpy(&v, matAddr(A, i, j), sizeof v);
  return v;
}

static MKL_Complex16 matZ(const matrix *A, MKL_INT i, MKL_INT j) {
  MKL_Complex16 v;
  memcpy(&v, matAddr(A, i, j), sizeof v);
  return v;
}

/* y := alpha op(A) x + beta y with op N, T or C; float64 (w 1) or
   complex128 (w 2); returns 1 if the call is right */
static int gemvCase(int w, char op, matrix *A, view *x, view *y) {
  MKL_INT i, j;
  MKL_INT rows = op == 'N' ? A->m : A->n, cols = op == 'N' ? A->n : A->m;
  CBLAS_TRANSPOSE t = op == 'N' ? CblasNoTrans
    : op == 'T' ? CblasTrans : CblasConjTrans;
  blasVec bx, by;
  regionSnap(&A->r);
  regionSnap(&x->r);
  regionSnap(&y->r);
  for (i = 0; i < rows; i++) {
    if (w == 1) {
      double sum = 0.0;
      for (j = 0; j < cols; j++)
        sum += (op == 'N' ? matD(A, i, j) : matD(A, j, i)) * getD(x, j);
      expectD(y, i, 2.0 * sum - getD(y, i));
    } else {
      MKL_Complex16 sum = cz(0, 0);
      for (j = 0; j < cols; j++) {
        MKL_Complex16 aij = op == 'N' ? matZ(A, i, j) : matZ(A, j, i);
        if (op == 'C')
          aij = zconj(aij);
        sum = zadd(sum, zmul(aij, getZ(x, j)));
      }
      expectZ(y, i, zadd(zmul(cz(1.0, 2.0), sum),
                         zmul(cz(-1.0, 1.0), getZ(y, i))));
    }
  }
  bx = blasTwo(x);
  by = blasTwo(y);
  if (w == 1)
    cblas_dgemv(CblasColMajor, t, A->m, A->n, 2.0, (double *)A->a, A->lda,
                bx.p, bx.inc, -1.0, by.p, by.inc);
  else {
    MKL_Complex16 alpha = cz(1.0, 2.0), beta = cz(-1.0, 1.0);
    cblas_zgemv(CblasColMajor, t, A->m, A->n, &alpha, A->a, A->lda, bx.p,
                bx.inc, &beta, by.p, by.inc);
  }
  return regionSame(&A->r) && regionSame(&x->r) && regionSame(&y->r);
}

/* A := alpha x y^T + A (ger, geru) or alpha x y^H + A (gerc) */
static int gerCase(int w, char kind, matrix *A, view *x, view *y) {
  MKL_INT i, j;
  blasVec bx, by;
  regionSnap(&A->r);
  regionSnap(&x->r);
  regionSnap(&y->r);
  for (j = 0; j < A->n; j++)
    for (i = 0; i < A->m; i++)
      if (w == 1) {
        double v = matD(A, i, j) + 2.0 * getD(x, i) * getD(y, j);
        snapPut(&A->r, matAddr(A, i, j), &v, sizeof v);
      } else {
        MKL_Complex16 yj = kind == 'c' ? zconj(getZ(y, j)) : getZ(y, j);
        MKL_Complex16 v = zadd(matZ(A, i, j),
                               zmul(zmul(cz(1.0, -1.0), getZ(x, i)), yj));
        snapPut(&A->r, matAddr(A, i, j), &v, sizeof v);
      }
  bx = blasTwo(x);
  by = blasTwo(y);
  if (w == 1)
    cblas_dger(CblasColMajor, A->m, A->n, 2.0, bx.p, bx.inc, by.p, by.inc,
               (double *)A->a, A->lda);
  else {
    MKL_Complex16 alpha = cz(1.0, -1.0);
    if (kind == 'c')
      cblas_zgerc(CblasColMajor, A->m, A->n, &alpha, bx.p, bx.inc, by.p,
                  by.inc, A->a, A->lda);
    else
      cblas_zgeru(CblasColMajor, A->m, A->n, &alpha, bx.p, bx.inc, by.p,
                  by.inc, A->a, A->lda);
  }
  return regionSame(&A->r) && regionSame(&x->r) && regionSame(&y->r);
}

static void groupBlas2(void) {
  static const MKL_INT dims[] = {1, 4, 33};
  static const MKL_INT vs[] = {1, -1, 2, -3};
  static const char *names[] = {"dgemv N", "dgemv T", "zgemv N", "zgemv T",
                                "zgemv C", "dger", "zgeru", "zgerc"};
  tally t[8];
  int a, b, c, d, e, k;
  memset(t, 0, sizeof t);
  for (a = 0; a < COUNT(dims); a++)
    for (b = 0; b < COUNT(dims); b++)
      for (c = 0; c < 2; c++)
        for (d = 0; d < COUNT(vs); d++)
          for (e = 0; e < COUNT(vs); e++) {
            MKL_INT m = dims[a], n = dims[b], lda = m + 3 * c;
            MKL_INT sx = vs[d], sy = vs[e];
            for (k = 0; k < 8; k++) {
              int w = (k >= 2 && k <= 4) || k >= 6 ? 2 : 1;
              char op = "NTNTC"[k < 5 ? k : 0];
              int ger = k >= 5;
              MKL_INT nx = ger || op == 'N' ? (ger ? m : n) : m;
              MKL_INT ny = ger ? n : op == 'N' ? m : n;
              matrix A;
              view x, y;
              int ok;
              if (!matNew(&A, m, n, lda, w, 0) || !viewNew(&x, nx, sx, w, 0)
                  || !viewNew(&y, ny, sy, w, 0)) {
                out("FAIL", "blas2: no memory");
                return;
              }
              if (w == 1) {
                fillMatD(&A);
                fillSmallD(&x);
                fillSmallD(&y);
              } else {
                fillMatZ(&A);
                fillSmallZ(&x);
                fillSmallZ(&y);
              }
              if (ger)
                ok = gerCase(w, k == 7 ? 'c' : 'u', &A, &x, &y);
              else
                ok = gemvCase(w, op, &A, &x, &y);
              tallyCase(&t[k], ok, "m=%lld n=%lld lda=%lld sx=%lld "
                        "sy=%lld", (long long)m, (long long)n,
                        (long long)lda, (long long)sx, (long long)sy);
              regionFree(&A.r);
              regionFree(&x.r);
              regionFree(&y.r);
            }
          }
  for (k = 0; k < 8; k++) {
    char what[64];
    snprintf(what, sizeof what, "blas2 %s", names[k]);
    tallyReport(&t[k], what);
  }
  /* Random data: dgemv strided against contiguous vectors (measurement) */
  {
    long cases = 0, diff = 0;
    for (a = 0; a < COUNT(vs); a++)
      for (b = 0; b < COUNT(vs); b++) {
        MKL_INT m = 257, n = 129, i, j;
        matrix A;
        view x, y;
        double *cx = malloc((size_t)n * sizeof(double));
        double *cy = malloc((size_t)m * sizeof(double));
        if (cx == NULL || cy == NULL || !matNew(&A, m, n, m, 1, 0)
            || !viewNew(&x, n, vs[a], 1, 0) || !viewNew(&y, m, vs[b], 1, 0)) {
          out("FAIL", "blas2 random: no memory");
          return;
        }
        for (j = 0; j < n; j++) {
          for (i = 0; i < m; i++) {
            double v = rngUniform(-1.0, 1.0);
            memcpy(matAddr(&A, i, j), &v, sizeof v);
          }
          setD(&x, j, rngUniform(-1.0, 1.0));
          cx[j] = getD(&x, j);
        }
        for (i = 0; i < m; i++) {
          setD(&y, i, rngUniform(-1.0, 1.0));
          cy[i] = getD(&y, i);
        }
        {
          blasVec bx = blasTwo(&x), by = blasTwo(&y);
          cblas_dgemv(CblasColMajor, CblasNoTrans, m, n, 0.5,
                      (double *)A.a, m, bx.p, bx.inc, 0.25, by.p, by.inc);
        }
        cblas_dgemv(CblasColMajor, CblasNoTrans, m, n, 0.5, (double *)A.a,
                    m, cx, 1, 0.25, cy, 1);
        cases++;
        for (i = 0; i < m; i++)
          if (!sameBits(getD(&y, i), cy[i])) {
            diff++;
            break;
          }
        free(cx);
        free(cy);
        regionFree(&A.r);
        regionFree(&x.r);
        regionFree(&y.r);
      }
    out("INFO", "blas2 random data: dgemv 257 x 129 with strided x and y "
        "gives other bits than with contiguous vectors in %ld of %ld "
        "cases", diff, cases);
  }
}

/* ------------------------------------------------------------------------
** vml: vmlCall against the contiguous call on a copy, bit for bit; the
** complex I variants with increments other than 1 measured beside it
*/

static const vmlFun VML_FUNS[] = {
  {"vmdExp", vmdExpI, vmdExp, NULL, NULL, NULL, NULL, -20.0, 20.0},
  {"vmdLn", vmdLnI, vmdLn, NULL, NULL, NULL, NULL, 0.001, 1000.0},
  {"vmdLog10", vmdLog10I, vmdLog10, NULL, NULL, NULL, NULL, 0.001, 1000.0},
  {"vmdSin", vmdSinI, vmdSin, NULL, NULL, NULL, NULL, -100.0, 100.0},
  {"vmdCos", vmdCosI, vmdCos, NULL, NULL, NULL, NULL, -100.0, 100.0},
  {"vmdTanh", vmdTanhI, vmdTanh, NULL, NULL, NULL, NULL, -10.0, 10.0},
  {"vmdAtan", vmdAtanI, vmdAtan, NULL, NULL, NULL, NULL, -100.0, 100.0},
  {"vmdErf", vmdErfI, vmdErf, NULL, NULL, NULL, NULL, -5.0, 5.0},
  {"vmdCbrt", vmdCbrtI, vmdCbrt, NULL, NULL, NULL, NULL, -1000.0, 1000.0},
  {"vmdPow", NULL, NULL, vmdPowI, vmdPow, NULL, NULL, 0.1, 10.0},
  {"vmdAtan2", NULL, NULL, vmdAtan2I, vmdAtan2, NULL, NULL, -10.0, 10.0},
  {"vmzExp", NULL, NULL, NULL, NULL, vmzExpI, vmzExp, -20.0, 20.0},
  {"vmzLn", NULL, NULL, NULL, NULL, vmzLnI, vmzLn, -100.0, 100.0},
  {"vmzSqrt", NULL, NULL, NULL, NULL, vmzSqrtI, vmzSqrt, -100.0, 100.0},
  {"vmzSin", NULL, NULL, NULL, NULL, vmzSinI, vmzSin, -10.0, 10.0},
};

/* One function over lengths and strides (b's stride follows a's for two
   inputs, the other sign too); in place where r is a */
static void vmlCheck(const vmlFun *fn) {
  static const MKL_INT ns[] = {1, 7, 100, 1001, 4099};
  int w = fn->z ? 2 : 1, two = fn->dd != NULL;
  int a, b, c, inplace;
  tally t = {0};
  long paths[3] = {0, 0, 0}, turned = 0, iCases = 0, iDiff = 0, iElems = 0;
  char what[240];
  for (a = 0; a < COUNT(ns); a++)
    for (b = 0; b < COUNT(STRIDES); b++)
      for (c = 0; c <= COUNT(STRIDES); c++) {
        MKL_INT n = ns[a], sa = STRIDES[b], i;
        MKL_INT sr = c == COUNT(STRIDES) ? sa : STRIDES[c];
        MKL_INT sb = c % 2 ? -sa : sa;
        size_t bytes = (size_t)n * elemSize(w);
        view va, vb, vr;
        double *ca = malloc(bytes), *cb = malloc(bytes), *cr = malloc(bytes);
        int path, tr;
        inplace = c == COUNT(STRIDES);
        if (ca == NULL || cb == NULL || cr == NULL
            || !viewNew(&va, n, sa, w, 0) || !viewNew(&vb, n, sb, w, 0)
            || (!inplace && !viewNew(&vr, n, sr, w, 0))) {
          out("FAIL", "vml: no memory");
          exit(1);
        }
        for (i = 0; i < n * w; i++) {
          ca[i] = rngUniform(fn->lo, fn->hi);
          cb[i] = two && fn->dd == vmdPow ? rngUniform(-5.0, 5.0)
            : rngUniform(fn->lo, fn->hi);
        }
        for (i = 0; i < n; i++) {
          memcpy(elemAddr(&va, i), ca + i * w, elemSize(w));
          memcpy(elemAddr(&vb, i), cb + i * w, elemSize(w));
        }
        if (fn->d)
          fn->d(n, ca, cr, VML_MODE);
        else if (fn->dd)
          fn->dd(n, ca, cb, cr, VML_MODE);
        else
          fn->z(n, (const MKL_Complex16 *)ca, (MKL_Complex16 *)cr,
                VML_MODE);
        if (inplace)
          vr = va;
        regionSnap(&vr.r);
        regionSnap(&vb.r);
        if (!inplace)
          regionSnap(&va.r);
        for (i = 0; i < n; i++)
          snapPut(&vr.r, elemAddr(&vr, i), cr + i * w, elemSize(w));
        path = vmlCall(fn, &va, two ? &vb : NULL, &vr, &tr);
        paths[path]++;
        turned += tr;
        tallyCase(&t, regionSame(&vr.r) && regionSame(&vb.r)
                  && (inplace || regionSame(&va.r)),
                  "n=%lld sa=%lld%s sr=%lld%s (path %d)", (long long)n,
                  (long long)sa, two ? (sb > 0 ? " sb>0" : " sb<0") : "",
                  (long long)sr, inplace ? " in place" : "", path);
        /* The complex I variant with these strides, where vmlCall took
           the buffer (measurement) */
        if (fn->zi && !inplace && path == PATH_BUFFER
            && (sa > 0) == (sr > 0)) {
          const view *pa = &va;
          MKL_INT k, d = 0;
          MKL_INT ia = sa > 0 ? sa : -sa, ir = sr > 0 ? sr : -sr;
          fn->zi(n, (const MKL_Complex16 *)lowestAddr(pa), ia,
                 (MKL_Complex16 *)lowestAddr(&vr), ir, VML_MODE);
          for (k = 0; k < n; k++)
            if (memcmp(elemAddr(&vr, k), cr + k * w, elemSize(w)) != 0)
              d++;
          iCases++;
          iElems += (long)n;
          iDiff += (long)d;
        }
        if (inplace)
          va.r = vr.r;
        else
          regionFree(&vr.r);
        regionFree(&va.r);
        regionFree(&vb.r);
        free(ca);
        free(cb);
        free(cr);
      }
  snprintf(what, sizeof what, "vml %s bit-identical with the contiguous "
           "call (contiguous %ld, I variant %ld, buffer %ld; turned round "
           "%ld)", fn->name, paths[PATH_CONTIG], paths[PATH_I],
           paths[PATH_BUFFER], turned);
  tallyReport(&t, what);
  if (fn->zi)
    out("INFO", "vml %sI itself with increments other than 1 (%ld "
        "cases): %ld of %ld elements have other bits than the contiguous "
        "call", fn->name, iCases, iDiff, iElems);
}

static const vmlFun *findVml(const char *name) {
  int k;
  for (k = 0; k < COUNT(VML_FUNS); k++)
    if (strcmp(VML_FUNS[k].name, name) == 0)
      return &VML_FUNS[k];
  return NULL;
}

static void groupVml(void) {
  int k;
  for (k = 0; k < COUNT(VML_FUNS); k++)
    vmlCheck(&VML_FUNS[k]);
}

/* ------------------------------------------------------------------------
** raw: MKL without the helper (the background of design section 10)
*/

/* Appends to a line (no strncat: deprecated in the UCRT) */
static void appendf(char *line, size_t len, const char *fmt, ...) {
  size_t used = strlen(line);
  va_list ap;
  if (used + 1 >= len)
    return;
  va_start(ap, fmt);
  vsnprintf(line + used, len - used, fmt, ap);
  va_end(ap);
}

/* The index i of src[i] = i / 4 from exp(src[i]), or -1 */
static int expIndex(double r) {
  return r > 0.0 ? (int)lround(log(r) * 4.0) : -1;
}

static void groupRaw(void) {
  double src[20], r[20];
  char line[400];
  int i;
  {
    double x[4] = {1.0, -7.0, 3.0, 2.0};
    out("INFO", "raw idamax of (1, -7, 3, 2): incx 1 -> %lld, incx -1 -> "
        "%lld, incx 0 -> %lld (0-based; with incx <= 0 no answer, so "
        "numlu mirrors the index instead)",
        (long long)cblas_idamax(4, x, 1), (long long)cblas_idamax(4, x, -1),
        (long long)cblas_idamax(4, x, 0));
  }
  {
    double x[4] = {3.0, -4.0, 1.0, 2.0};
    double y[4] = {3.0, -4.0, 1.0, 2.0};
    double n1 = cblas_dnrm2(4, x, -1), a1 = cblas_dasum(4, x, -1);
    cblas_dscal(4, 2.0, y, -1);
    out("INFO", "raw incx -1 from the lowest address on (3, -4, 1, 2): "
        "dnrm2 %.17g, dasum %.17g, dscal by 2 -> (%g, %g, %g, %g) (over "
        "all elements: 5.477..., 10, (6, -8, 2, 4))", n1, a1, y[0], y[1],
        y[2], y[3]);
  }
  {
    double a[4] = {1.0, 2.0, 3.0, 4.0}, b[4] = {10.0, 20.0, 30.0, 40.0};
    double d = cblas_ddot(4, a, 1, b, -1);
    out(d == 200.0 ? "OK" : "FAIL",
        "raw ddot((1, 2, 3, 4), 1; (10, 20, 30, 40), -1 from the lowest "
        "address) = %g: a negative increment walks back from the end (BLAS "
        "convention, the rule for two vectors; expected 200)", d);
  }
  /* Strided VML with increment -1: which elements does it read and
     write? src[i] = i / 4, so exp(src[i]) names i */
  for (i = 0; i < 20; i++) {
    src[i] = (double)i * 0.25;
    r[i] = -1.0;
  }
  vmdExpI(4, src + 8, -1, r + 8, 1, VML_MODE);
  snprintf(line, sizeof line, "raw vmdExpI inca -1, pointer at the lowest "
           "address src[8] of the elements src[8..11], reads src[");
  for (i = 0; i < 4; i++)
    appendf(line, sizeof line, "%s%d", i ? ", " : "", expIndex(r[8 + i]));
  appendf(line, sizeof line, "]");
  out("INFO", "%s", line);
  for (i = 0; i < 20; i++)
    r[i] = -1.0;
  vmdExpI(4, src + 11, -1, r + 8, 1, VML_MODE);
  snprintf(line, sizeof line, "raw vmdExpI inca -1, pointer at the highest "
           "address src[11], reads src[");
  for (i = 0; i < 4; i++)
    appendf(line, sizeof line, "%s%d", i ? ", " : "", expIndex(r[8 + i]));
  appendf(line, sizeof line, "] (not documented; numlu does not use it)");
  out("INFO", "%s", line);
  for (i = 0; i < 20; i++)
    r[i] = -1.0;
  vmdExpI(4, src + 8, 1, r + 8, -1, VML_MODE);
  snprintf(line, sizeof line, "raw vmdExpI incr -1, pointer at r[8], "
           "writes");
  for (i = 0; i < 20; i++)
    if (r[i] != -1.0)
      appendf(line, sizeof line, " r[%d] = exp(src[%d])", i,
              expIndex(r[i]));
  out("INFO", "%s", line);
  /* Increment 0, as a broadcast view (stride 0, read-only) would give */
  {
    double x[4] = {3.0, 5.0, 7.0, 9.0}, y[4] = {1.0, 2.0, 3.0, 4.0};
    double c[4] = {0.0, 0.0, 0.0, 0.0}, e[4] = {0.0, 0.0, 0.0, 0.0};
    double d = cblas_ddot(4, x, 0, y, 1);
    double nrm = cblas_dnrm2(4, x, 0), as = cblas_dasum(4, x, 0);
    double y2[4];
    memcpy(y2, y, sizeof y);
    cblas_daxpy(4, 1.0, x, 0, y2, 1);
    cblas_dcopy(4, x, 0, c, 1);
    vmdExpI(4, x, 0, e, 1, VML_MODE);
    out("INFO", "raw increment 0 on x = (3, 5, 7, 9), as for a broadcast "
        "of 3: ddot with (1, 2, 3, 4) %g (broadcast 30), dnrm2 %g "
        "(broadcast 6), dasum %g (broadcast 12), daxpy onto (1, 2, 3, 4) "
        "-> (%g, %g, %g, %g) (broadcast 4 5 6 7), dcopy -> (%g, %g, %g, "
        "%g), vmdExpI -> (%.6g, %.6g, %.6g, %.6g) (broadcast exp(3) = "
        "20.0855)", d, nrm, as, y2[0], y2[1], y2[2], y2[3], c[0], c[1],
        c[2], c[3], e[0], e[1], e[2], e[3]);
  }
}

/* ------------------------------------------------------------------------
** large: increments beyond 2^31 elements on sparse memory
*/

static const MKL_INT LARGE[] = {
  ((MKL_INT)1 << 28) + 1, ((MKL_INT)1 << 31) + 1, ((MKL_INT)1 << 32) + 1
};

static const char *LARGE_CASES[] = {
  "one", "two", "gemv", "gemv-lda", "ger-lda", "vml", NULL
};

static void fillAll(int w, matrix *A, view *x, view *y) {
  if (w == 1) {
    fillMatD(A);
    fillSmallD(x);
    fillSmallD(y);
  } else {
    fillMatZ(A);
    fillSmallZ(x);
    fillSmallZ(y);
  }
}

/* One matrix-vector case: A m x m with lda (sparse if lda is large),
   x and y with strides sx, sy (sparse if not +-1); kind N, T, C for
   gemv, u or c for ger */
static void largeMatVec(tally *t, int w, char kind, MKL_INT lda, MKL_INT sx,
                        MKL_INT sy) {
  MKL_INT n = 3;
  matrix A;
  view x, y;
  int ok;
  if (!matNew(&A, n, n, lda, w, lda > n)
      || !viewNew(&x, n, sx, w, absInc(sx) > 1)
      || !viewNew(&y, n, sy, w, absInc(sy) > 1)) {
    out("FAIL", "large: no memory");
    exit(1);
  }
  fillAll(w, &A, &x, &y);
  if (kind == 'u' || kind == 'c')
    ok = gerCase(w, kind, &A, &x, &y);
  else
    ok = gemvCase(w, kind, &A, &x, &y);
  tallyCase(t, ok, "%s %c lda=%lld sx=%lld sy=%lld",
            w == 1 ? "float64" : "complex128", kind, (long long)lda,
            (long long)sx, (long long)sy);
  regionFree(&A.r);
  regionFree(&x.r);
  regionFree(&y.r);
}

/* exp through vmlCall with strides sa and sr (fn: VML_FUNS entry) */
static void largeVml(tally *t, const vmlFun *fn, MKL_INT sa, MKL_INT sr) {
  MKL_INT n = 3, i;
  int w = fn->z ? 2 : 1, path, tr;
  view va, vr;
  double ca[6], cr[6];
  if (!viewNew(&va, n, sa, w, absInc(sa) > 1)
      || !viewNew(&vr, n, sr, w, absInc(sr) > 1)) {
    out("FAIL", "large: no memory");
    exit(1);
  }
  for (i = 0; i < n * w; i++)
    ca[i] = rngUniform(-5.0, 5.0);
  for (i = 0; i < n; i++)
    memcpy(elemAddr(&va, i), ca + i * w, elemSize(w));
  if (w == 1)
    fn->d(n, ca, cr, VML_MODE);
  else
    fn->z(n, (const MKL_Complex16 *)ca, (MKL_Complex16 *)cr, VML_MODE);
  regionSnap(&va.r);
  regionSnap(&vr.r);
  for (i = 0; i < n; i++)
    snapPut(&vr.r, elemAddr(&vr, i), cr + i * w, elemSize(w));
  path = vmlCall(fn, &va, NULL, &vr, &tr);
  tallyCase(t, regionSame(&va.r) && regionSame(&vr.r),
            "%s sa=%lld sr=%lld (path %d)", fn->name, (long long)sa,
            (long long)sr, path);
  regionFree(&va.r);
  regionFree(&vr.r);
}

static void groupLarge(const char *c) {
  static const MKL_INT n3[] = {3};
  MKL_INT strides[8];
  int k, w;
  tally t = {0};
  char what[160];
  for (k = 0; k < 3; k++) {
    strides[2 * k] = LARGE[k];
    strides[2 * k + 1] = -LARGE[k];
  }
  strides[6] = 1;
  strides[7] = -1;
  if (strcmp(c, "one") == 0) {
    /* nrm2, asum, scal, iamax of float64 and complex128 */
    blas1One(1, n3, 1, strides, 6, "large (2^28+1, 2^31+1, 2^32+1)");
    return;
  }
  if (strcmp(c, "two") == 0) {
    /* dot, axpy, copy, swap: every pair of large and +-1 */
    blas1Two(1, n3, 1, strides, 8, "large (2^28+1, 2^31+1, 2^32+1, 1)");
    return;
  }
  for (k = 0; k < 6; k++) {
    MKL_INT s = strides[k], u = s < 0 ? -1 : 1;
    for (w = 1; w <= 2; w++) {
      if (strcmp(c, "gemv") == 0) {
        largeMatVec(&t, w, 'N', 3, s, -s);
        largeMatVec(&t, w, 'T', 3, s, u);
        if (w == 2)
          largeMatVec(&t, w, 'C', 3, u, s);
      } else if (strcmp(c, "gemv-lda") == 0) {
        if (s > 0) {
          largeMatVec(&t, w, 'N', s, 1, -1);
          largeMatVec(&t, w, 'T', s, -1, 1);
          largeMatVec(&t, w, w == 1 ? 'T' : 'C', s, s, -s);
        }
      } else if (strcmp(c, "ger-lda") == 0) {
        if (s > 0) {
          largeMatVec(&t, w, 'u', s, 1, -1);
          largeMatVec(&t, w, 'u', s, -s, s);
          if (w == 2)
            largeMatVec(&t, w, 'c', s, -1, -s);
        }
      } else if (strcmp(c, "vml") == 0) {
        const vmlFun *fn = findVml(w == 1 ? "vmdExp" : "vmzExp");
        largeVml(&t, fn, s, u);
        largeVml(&t, fn, u, s);
        largeVml(&t, fn, s, s);
      } else {
        out("FAIL", "large: unknown case %s", c);
        return;
      }
    }
  }
  snprintf(what, sizeof what, "large %s (float64 and complex128), "
           "|increment| or lda 2^28+1, 2^31+1, 2^32+1", c);
  tallyReport(&t, what);
}

/* ------------------------------------------------------------------------
** probe: the VML I variants alone at the limits of their 32-bit
** arithmetic, one call per process (a wrong address may end it). Prints
** "PROBE <name> right" or "PROBE <name> wrong"; val_strides.lua compares
** with the expectation measured on Linux.
*/

typedef struct {
  const char *name;
  int complex;
  MKL_INT n;
  MKL_INT inca;
  MKL_INT incr;
  int right; /* expectation: 1 right, 0 wrong or ended */
} vmlProbe;

#define P2(k) ((MKL_INT)1 << (k))

static const vmlProbe PROBES[] = {
  {"vmdExpI-inca-2^31-1", 0, 3, P2(31) - 1, 1, 1},
  {"vmdExpI-inca-2^31+1", 0, 3, P2(31) + 1, 1, 0},
  {"vmdExpI-inca-2^32+1", 0, 3, P2(32) + 1, 1, 0},
  {"vmdExpI-incr-2^31-1", 0, 3, 1, P2(31) - 1, 1},
  {"vmdExpI-incr-2^32+1", 0, 3, 1, P2(32) + 1, 0},
  {"vmdExpI-n3-inca-2^28+1", 0, 3, P2(28) + 1, 1, 1},
  {"vmdExpI-n17-inca-2^28+1", 0, 17, P2(28) + 1, 1, 1},
  {"vmzExpI-n3-inca-2^29-1", 1, 3, P2(29) - 1, 1, 1},
  {"vmzExpI-n3-inca-2^29+1", 1, 3, P2(29) + 1, 1, 0},
  {"vmzExpI-n2-inca-2^30-1", 1, 2, P2(30) - 1, 1, 1},
  {"vmzExpI-n2-inca-2^30", 1, 2, P2(30), 1, 0},
  {"vmzExpI-n3-incr-2^29+1", 1, 3, 1, P2(29) + 1, 0},
  /* n large with increment 0 on the output (Intel's confirmed bug):
     input with increment 1 on read-only zero pages, 16 GB of address
     space; Linux only. With output increment 1 the same lengths are
     right (measured by hand on a file-backed mapping, design #225). */
  {"vmdExpI-incr0-n-2^31-1", 0, P2(31) - 1, 1, 0, 1},
  {"vmdExpI-incr0-n-2^31+1", 0, P2(31) + 1, 1, 0, 0},
  {"vmzExpI-incr0-n-2^30", 1, P2(30), 1, 0, 1},
  {"vmzExpI-incr0-n-2^30+1", 1, P2(30) + 1, 1, 0, 0},
  {NULL, 0, 0, 0, 0, 0}
};

/* vmdPowx with an exponent for which it takes a square root: (-Inf) ^ e is
   NaN, vmdPow and the C library give 0 and Inf (design section 15, M6;
   numlu calls vmdPow for them, #274). Expected to be wrong. */
typedef struct {
  const char *name;
  double e;
} powxProbe;

static const powxProbe POWX_PROBES[] = {
  {"vmdPowx-minus-0.5", -0.5},
  {"vmdPowx-1.5", 1.5},
  {NULL, 0}
};

static void groupProbe(const char *name) {
  const vmlProbe *p;
  const powxProbe *q;
  int w, right = 1;
  MKL_INT i;
  for (q = POWX_PROBES; q->name; q++)
    if (strcmp(q->name, name) == 0) {
      double x = -INFINITY, r, want;
      vmdPowx(1, &x, q->e, &r, VML_MODE);
      vmdPow(1, &x, &q->e, &want, VML_MODE);
      printf("PROBE %s %s\n", name,
             r == want && want == pow(x, q->e) ? "right" : "wrong");
      return;
    }
  for (p = PROBES; p->name && strcmp(p->name, name) != 0; p++)
    ;
  if (p->name == NULL) {
    out("FAIL", "probe: unknown name %s", name);
    return;
  }
  w = p->complex ? 2 : 1;
  if (p->incr == 0) {
#if defined(_WIN32)
    /* Reading 16 GB of committed pages would take 16 GB of memory on
       Windows (no shared zero page) */
    printf("PROBE %s skipped\n", name);
    return;
#else
    size_t bytes = (size_t)p->n * elemSize(w);
    double r[2] = {-1.0, -1.0};
    region in;
    if (!regionInit(&in, bytes + 2 * pageSize(), 1)
        || mprotect(in.mem + pageSize(), bytes, PROT_READ) != 0) {
      printf("PROBE %s skipped\n", name);
      return;
    }
    if (w == 1)
      vmdExpI(p->n, (const double *)(in.mem + pageSize()), 1, r, 0,
              VML_MODE);
    else
      vmzExpI(p->n, (const MKL_Complex16 *)(in.mem + pageSize()), 1,
              (MKL_Complex16 *)r, 0, VML_MODE);
    right = r[0] == 1.0 && (w == 1 || r[1] == 0.0);
    regionFree(&in);
#endif
  } else {
    view va, vr;
    double ca[34], cr[34];
    if (!viewNew(&va, p->n, p->inca, w, p->inca > 1)
        || !viewNew(&vr, p->n, p->incr, w, p->incr > 1)) {
      printf("PROBE %s skipped\n", name);
      return;
    }
    for (i = 0; i < p->n * w; i++)
      ca[i] = rngUniform(-5.0, 5.0);
    for (i = 0; i < p->n; i++)
      memcpy(elemAddr(&va, i), ca + i * w, elemSize(w));
    regionSnap(&va.r);
    regionSnap(&vr.r);
    if (w == 1) {
      vmdExp(p->n, ca, cr, VML_MODE);
      vmdExpI(p->n, (const double *)va.first, p->inca, (double *)vr.first,
              p->incr, VML_MODE);
    } else {
      vmzExp(p->n, (const MKL_Complex16 *)ca, (MKL_Complex16 *)cr,
             VML_MODE);
      vmzExpI(p->n, (const MKL_Complex16 *)va.first, p->inca,
              (MKL_Complex16 *)vr.first, p->incr, VML_MODE);
    }
    for (i = 0; i < p->n; i++)
      snapPut(&vr.r, elemAddr(&vr, i), cr + i * w, elemSize(w));
    right = regionSame(&va.r) && regionSame(&vr.r);
    regionFree(&va.r);
    regionFree(&vr.r);
  }
  printf("PROBE %s %s\n", name, right ? "right" : "wrong");
}

/* ------------------------------------------------------------------------
** info and main
*/

static void groupInfo(void) {
  char v[256];
  int k;
  mkl_get_version_string(v, (int)sizeof v);
  out("INFO", "MKL %s", v);
  out("INFO", "mkl_get_max_threads() = %d", (int)mkl_get_max_threads());
  printf("CASES");
  for (k = 0; LARGE_CASES[k]; k++)
    printf(" %s", LARGE_CASES[k]);
  printf("\nPROBES");
  for (k = 0; PROBES[k].name; k++)
    printf(" %s=%s", PROBES[k].name, PROBES[k].right ? "right" : "wrong");
  for (k = 0; POWX_PROBES[k].name; k++)
    printf(" %s=wrong", POWX_PROBES[k].name);
  printf("\n");
}

int main(int argc, char **argv) {
  const char *g = argc > 1 ? argv[1] : "";
#if defined(_WIN32)
  /* A probe may end the process with an access violation: no error
     dialog that would wait for a click */
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif
  if (strcmp(g, "raw") == 0)
    groupRaw();
  else if (strcmp(g, "blas1") == 0)
    groupBlas1();
  else if (strcmp(g, "blas2") == 0)
    groupBlas2();
  else if (strcmp(g, "vml") == 0)
    groupVml();
  else if (strcmp(g, "large") == 0 && argc > 2)
    groupLarge(argv[2]);
  else if (strcmp(g, "probe") == 0 && argc > 2)
    groupProbe(argv[2]);
  else if (strcmp(g, "info") == 0)
    groupInfo();
  else {
    fprintf(stderr, "usage: strides raw|blas1|blas2|vml|info\n"
            "       strides large <case>\n"
            "       strides probe <name>\n");
    return 2;
  }
  mkl_free_buffers();
  return 0;
}
