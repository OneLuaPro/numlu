/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** belapack.c - LAPACK routines through the Fortran interface and their
** workspace (tasks be-mkl, lapack-solve, lapack-eig and lapack-svd-qr; see
** belapack.h)
*/

#include "belapack.h"

#include <math.h>
#include <string.h>

#include "bebase.h"
#include "beblas.h"
#include "bemkl.h"
#include "nlcomplex.h"
#include "nldtype.h"

/* ---- The workspace ------------------------------------------------------ */

int64_t be_workQuery(double q) {
  if (!(q < 0x1p63))            /* NaN too */
    return INT64_MAX;
  return q > 1.0 ? (int64_t)ceil(q) : 1;
}

/* Adds room for n elements of es bytes to *size, rounded up to NL_ALIGN, and
   stores where it begins; returns 1 if the sum does not fit */
static int addPart(size_t *size, int64_t n, size_t es, size_t *at) {
  size_t count, bytes;
  *at = *size;
  if (nl_toSize(n, &count) || nl_sizeMulOverflow(count, es, &bytes)
      || nl_sizeAddOverflow(bytes, NL_ALIGN - 1, &bytes))
    return 1;
  bytes -= bytes % NL_ALIGN;
  return nl_sizeAddOverflow(*size, bytes, size);
}

int be_workAlloc(be_Work *w, int dtype, int64_t lwork, int64_t lrwork,
                 int64_t liwork, const nl_LowMemory *lowMemory) {
  const nl_DType *d = nl_dtype(dtype);
  size_t size = 0, atWork, atR, atI;
  memset(w, 0, sizeof *w);
  if (d == NULL)
    return NL_EINVAL;
  lwork = lwork > 1 ? lwork : 1;
  lrwork = lrwork > 1 ? lrwork : 1;
  liwork = liwork > 1 ? liwork : 1;
  if (addPart(&size, lwork, d->size, &atWork)
      || addPart(&size, lrwork, sizeof(double), &atR)
      || addPart(&size, liwork, sizeof(int64_t), &atI))
    return NL_ENOMEM;
  w->block = nl_alloc(size, lowMemory);
  if (w->block == NULL)
    return NL_ENOMEM;
  w->size = size;
  w->work = (char *)w->block + atWork;
  w->rwork = (double *)(void *)((char *)w->block + atR);
  w->iwork = (int64_t *)(void *)((char *)w->block + atI);
  w->lwork = lwork;
  w->lrwork = lrwork;
  w->liwork = liwork;
  return NL_OK;
}

void be_workFree(be_Work *w) {
  nl_free(w->block, w->size);
  memset(w, 0, sizeof *w);
}

/* ---- Arguments ---------------------------------------------------------- */

/* As in beblas.c: float32 and complex64 are storage types (#220) */
static int computes(const nl_Array *a) {
  return a->dtype == NL_FLOAT64 || a->dtype == NL_COMPLEX128;
}

static int isOp(int op) {
  return op == BE_NOTRANS || op == BE_TRANS || op == BE_CONJTRANS;
}

static int isUplo(int uplo) {
  return uplo == BE_UPPER || uplo == BE_LOWER;
}

/* The square matrix a and the right-hand sides b */
static int linearSystem(const nl_Array *a, const nl_Array *b,
                        be_Matrix *ma, be_Matrix *mb) {
  int st;
  if (!computes(a) || b->dtype != a->dtype)
    return NL_EINVAL;
  if ((st = be_matrix(a, ma, NULL)) != NL_OK
      || (st = be_columns(b, mb, NULL)) != NL_OK)
    return st;
  return ma->m == ma->n && mb->m == ma->n ? NL_OK : NL_ESHAPE;
}

/* The n pivots of ipiv */
static int pivots(const nl_Array *ipiv, int64_t n, MKL_INT **p) {
  be_Matrix m;
  int st;
  if (ipiv->dtype != NL_INT64)
    return NL_EINVAL;
  if (ipiv->ndim != 1)
    return NL_ESHAPE;
  if ((st = be_columns(ipiv, &m, NULL)) != NL_OK)
    return st;
  *p = (MKL_INT *)m.p;
  return m.m == n ? NL_OK : NL_ESHAPE;
}

/* Copies the n pivots at p, which other lanes may be writing, to w->iwork
   and checks the copy, the one that LAPACK gets */
static int checkedPivots(const MKL_INT *p, int64_t n, const be_Work *w,
                         nl_BadIndex *bad) {
  int64_t k;
  for (k = 0; k < n; k++) {
    const int64_t v = ((const volatile MKL_INT *)p)[k];
    if (v < 1 || v > n) {
      if (bad != NULL) {
        bad->at = k + 1;
        bad->value = v;
      }
      return NL_EINDEX;
    }
    w->iwork[k] = v;
  }
  return NL_OK;
}

/* The n elements of a vector of LAPACK (w, s, tau), an array with one axis
   and step 1 */
static int vectorArg(const nl_Array *w, int dtype, int64_t n, void **p) {
  be_Matrix m;
  int st;
  if (w->dtype != dtype)
    return NL_EINVAL;
  if (w->ndim != 1)
    return NL_ESHAPE;
  if ((st = be_columns(w, &m, NULL)) != NL_OK)
    return st;
  *p = m.p;
  return m.m == n ? NL_OK : NL_ESHAPE;
}

/* The m x n matrix v that takes a result; without one (v is NULL) LAPACK
   still wants a leading dimension */
static int resultArg(const nl_Array *v, int dtype, int64_t m, int64_t n,
                     be_Matrix *mv) {
  int st;
  memset(mv, 0, sizeof *mv);
  mv->ld = 1;
  if (v == NULL)
    return NL_OK;
  if (v->dtype != dtype)
    return NL_EINVAL;
  if ((st = be_matrix(v, mv, NULL)) != NL_OK)
    return st;
  return mv->m == m && mv->n == n ? NL_OK : NL_ESHAPE;
}

/* ---- Linear systems ----------------------------------------------------- */

int be_getrf(const nl_Array *a, const nl_Array *ipiv, int64_t *info) {
  be_Matrix ma;
  MKL_INT m, n, lda, inf = 0, *p;
  int st;
  *info = 0;
  if (!computes(a))
    return NL_EINVAL;
  if ((st = be_matrix(a, &ma, NULL)) != NL_OK
      || (st = pivots(ipiv, ma.m < ma.n ? ma.m : ma.n, &p)) != NL_OK)
    return st;
  be_threadArm();
  m = ma.m;
  n = ma.n;
  lda = ma.ld;
  if (a->dtype == NL_FLOAT64)
    dgetrf(&m, &n, (double *)ma.p, &lda, p, &inf);
  else
    zgetrf(&m, &n, (MKL_Complex16 *)ma.p, &lda, p, &inf);
  *info = inf;
  return NL_OK;
}

int be_gesv(const nl_Array *a, const nl_Array *ipiv, const nl_Array *b,
            int64_t *info) {
  be_Matrix ma, mb;
  MKL_INT n, nrhs, lda, ldb, inf = 0, *p;
  int st;
  *info = 0;
  if ((st = linearSystem(a, b, &ma, &mb)) != NL_OK
      || (st = pivots(ipiv, ma.n, &p)) != NL_OK)
    return st;
  be_threadArm();
  n = ma.n;
  nrhs = mb.n;
  lda = ma.ld;
  ldb = mb.ld;
  if (a->dtype == NL_FLOAT64)
    dgesv(&n, &nrhs, (double *)ma.p, &lda, p, (double *)mb.p, &ldb, &inf);
  else
    zgesv(&n, &nrhs, (MKL_Complex16 *)ma.p, &lda, p, (MKL_Complex16 *)mb.p,
          &ldb, &inf);
  *info = inf;
  return NL_OK;
}

int be_getrs(int op, const nl_Array *a, const nl_Array *ipiv,
             const nl_Array *b, const nl_LowMemory *lowMemory,
             int64_t *info, nl_BadIndex *bad) {
  const char trans = (char)op;
  be_Matrix ma, mb;
  be_Work w;
  MKL_INT n, nrhs, lda, ldb, inf = 0, *p;
  int st;
  *info = 0;
  if (!isOp(op))
    return NL_EINVAL;
  if ((st = linearSystem(a, b, &ma, &mb)) != NL_OK
      || (st = pivots(ipiv, ma.n, &p)) != NL_OK
      || (st = be_workAlloc(&w, a->dtype, 0, 0, ma.n, lowMemory)) != NL_OK)
    return st;
  if ((st = checkedPivots(p, ma.n, &w, bad)) == NL_OK) {
    be_threadArm();
    n = ma.n;
    nrhs = mb.n;
    lda = ma.ld;
    ldb = mb.ld;
    if (a->dtype == NL_FLOAT64)
      dgetrs(&trans, &n, &nrhs, (const double *)ma.p, &lda,
             (const MKL_INT *)w.iwork, (double *)mb.p, &ldb, &inf);
    else
      zgetrs(&trans, &n, &nrhs, (const MKL_Complex16 *)ma.p, &lda,
             (const MKL_INT *)w.iwork, (MKL_Complex16 *)mb.p, &ldb, &inf);
    *info = inf;
  }
  be_workFree(&w);
  return st;
}

/* ?getri with the workspace work of lwork elements, or the query */
static MKL_INT callGetri(const nl_Array *a, const be_Matrix *ma,
                         const MKL_INT *p, void *work, MKL_INT lwork) {
  const MKL_INT n = ma->n, lda = ma->ld;
  MKL_INT inf = 0;
  if (a->dtype == NL_FLOAT64)
    dgetri(&n, (double *)ma->p, &lda, p, (double *)work, &lwork, &inf);
  else
    zgetri(&n, (MKL_Complex16 *)ma->p, &lda, p, (MKL_Complex16 *)work,
           &lwork, &inf);
  return inf;
}

int be_getri(const nl_Array *a, const nl_Array *ipiv,
             const nl_LowMemory *lowMemory, int64_t *info,
             nl_BadIndex *bad) {
  be_Matrix ma;
  be_Work w;
  nl_Complex q = {0.0, 0.0};
  MKL_INT *p;
  int st;
  *info = 0;
  if (!computes(a))
    return NL_EINVAL;
  if ((st = be_matrix(a, &ma, NULL)) != NL_OK)
    return st;
  if (ma.m != ma.n)
    return NL_ESHAPE;
  if ((st = pivots(ipiv, ma.n, &p)) != NL_OK)
    return st;
  be_threadArm();
  *info = callGetri(a, &ma, p, &q, -1);
  if (*info != 0)
    return NL_OK;
  st = be_workAlloc(&w, a->dtype, be_workQuery(q.re), 0, ma.n, lowMemory);
  if (st != NL_OK)
    return st;
  if ((st = checkedPivots(p, ma.n, &w, bad)) == NL_OK)
    *info = callGetri(a, &ma, (const MKL_INT *)w.iwork, w.work, w.lwork);
  be_workFree(&w);
  return st;
}

int be_potrf(int uplo, const nl_Array *a, int64_t *info) {
  const char ul = (char)uplo;
  be_Matrix ma;
  MKL_INT n, lda, inf = 0;
  int st;
  *info = 0;
  if (!computes(a) || !isUplo(uplo))
    return NL_EINVAL;
  if ((st = be_matrix(a, &ma, NULL)) != NL_OK)
    return st;
  if (ma.m != ma.n)
    return NL_ESHAPE;
  be_threadArm();
  n = ma.n;
  lda = ma.ld;
  if (a->dtype == NL_FLOAT64)
    dpotrf(&ul, &n, (double *)ma.p, &lda, &inf);
  else
    zpotrf(&ul, &n, (MKL_Complex16 *)ma.p, &lda, &inf);
  *info = inf;
  return NL_OK;
}

int be_potrs(int uplo, const nl_Array *a, const nl_Array *b,
             int64_t *info) {
  const char ul = (char)uplo;
  be_Matrix ma, mb;
  MKL_INT n, nrhs, lda, ldb, inf = 0;
  int st;
  *info = 0;
  if (!isUplo(uplo))
    return NL_EINVAL;
  if ((st = linearSystem(a, b, &ma, &mb)) != NL_OK)
    return st;
  be_threadArm();
  n = ma.n;
  nrhs = mb.n;
  lda = ma.ld;
  ldb = mb.ld;
  if (a->dtype == NL_FLOAT64)
    dpotrs(&ul, &n, &nrhs, (const double *)ma.p, &lda, (double *)mb.p, &ldb,
           &inf);
  else
    zpotrs(&ul, &n, &nrhs, (const MKL_Complex16 *)ma.p, &lda,
           (MKL_Complex16 *)mb.p, &ldb, &inf);
  *info = inf;
  return NL_OK;
}

int be_trtrs(int uplo, int op, int diag, const nl_Array *a,
             const nl_Array *b, int64_t *info) {
  const char ul = (char)uplo, trans = (char)op, unit = (char)diag;
  be_Matrix ma, mb;
  MKL_INT n, nrhs, lda, ldb, inf = 0;
  int st;
  *info = 0;
  if (!isUplo(uplo) || !isOp(op) || (diag != BE_UNIT && diag != BE_NONUNIT))
    return NL_EINVAL;
  if ((st = linearSystem(a, b, &ma, &mb)) != NL_OK)
    return st;
  be_threadArm();
  n = ma.n;
  nrhs = mb.n;
  lda = ma.ld;
  ldb = mb.ld;
  if (a->dtype == NL_FLOAT64)
    dtrtrs(&ul, &trans, &unit, &n, &nrhs, (const double *)ma.p, &lda,
           (double *)mb.p, &ldb, &inf);
  else
    ztrtrs(&ul, &trans, &unit, &n, &nrhs, (const MKL_Complex16 *)ma.p, &lda,
           (MKL_Complex16 *)mb.p, &ldb, &inf);
  *info = inf;
  return NL_OK;
}

int be_lange(int norm, const nl_Array *a, const nl_LowMemory *lowMemory,
             double *r) {
  const char which = (char)norm;
  be_Matrix ma;
  be_Work w;
  MKL_INT m, n, lda;
  double none = 0.0, *rwork = &none;
  int st;
  if (!computes(a)
      || (norm != 'M' && norm != '1' && norm != 'I' && norm != 'F'))
    return NL_EINVAL;
  if ((st = be_matrix(a, &ma, NULL)) != NL_OK)
    return st;
  memset(&w, 0, sizeof w);
  if (norm == 'I') {                            /* only it has a workspace */
    if ((st = be_workAlloc(&w, NL_FLOAT64, 0, ma.m, 0, lowMemory)) != NL_OK)
      return st;
    rwork = w.rwork;
  }
  be_threadArm();
  m = ma.m;
  n = ma.n;
  lda = ma.ld;
  *r = a->dtype == NL_FLOAT64
    ? dlange(&which, &m, &n, (const double *)ma.p, &lda, rwork)
    : zlange(&which, &m, &n, (const MKL_Complex16 *)ma.p, &lda, rwork);
  be_workFree(&w);
  return NL_OK;
}

/* ---- Eigenvalues -------------------------------------------------------- */

/* NL_ENOTFINITE, and where, if the matrix has NaN or an infinity */
static int checkFinite(const be_Matrix *m, int dtype, be_NotFinite *bad) {
  const int64_t parts = dtype == NL_COMPLEX128 ? 2 : 1;
  int64_t j, k;
  for (j = 0; j < m->n; j++) {
    const double *p = (const double *)m->p + j * m->ld * parts;
    for (k = 0; k < m->m * parts; k++)
      if (!nl_isfinite(p[k])) {
        if (bad != NULL) {
          bad->row = k / parts + 1;
          bad->column = j + 1;
          bad->value = p[k];
        }
        return NL_ENOTFINITE;
      }
  }
  return NL_OK;
}

/* What ?geev takes, checked */
typedef struct Geev {
  int dtype;
  be_Matrix a, vl, vr;
  void *w, *wi;
} Geev;

/* ?geev with the workspace work of lwork elements, or the query */
static MKL_INT callGeev(const Geev *g, void *work, MKL_INT lwork,
                        double *rwork) {
  const char jobvl = g->vl.p != NULL ? 'V' : 'N';
  const char jobvr = g->vr.p != NULL ? 'V' : 'N';
  const MKL_INT n = g->a.n, lda = g->a.ld, ldvl = g->vl.ld, ldvr = g->vr.ld;
  MKL_INT inf = 0;
  if (g->dtype == NL_FLOAT64)
    dgeev(&jobvl, &jobvr, &n, (double *)g->a.p, &lda, (double *)g->w,
          (double *)g->wi, (double *)g->vl.p, &ldvl, (double *)g->vr.p,
          &ldvr, (double *)work, &lwork, &inf);
  else
    zgeev(&jobvl, &jobvr, &n, (MKL_Complex16 *)g->a.p, &lda,
          (MKL_Complex16 *)g->w, (MKL_Complex16 *)g->vl.p, &ldvl,
          (MKL_Complex16 *)g->vr.p, &ldvr, (MKL_Complex16 *)work, &lwork,
          rwork, &inf);
  return inf;
}

int be_geev(const nl_Array *a, const nl_Array *w, const nl_Array *wi,
            const nl_Array *vl, const nl_Array *vr,
            const nl_LowMemory *lowMemory, int64_t *info,
            be_NotFinite *bad) {
  Geev g;
  be_Work wk;
  nl_Complex q = {0.0, 0.0};
  double rq = 0.0;
  int st;
  *info = 0;
  if (!computes(a) || (wi != NULL) != (a->dtype == NL_FLOAT64))
    return NL_EINVAL;
  g.dtype = a->dtype;
  g.wi = NULL;
  if ((st = be_matrix(a, &g.a, NULL)) != NL_OK)
    return st;
  if (g.a.m != g.a.n)
    return NL_ESHAPE;
  if ((st = vectorArg(w, a->dtype, g.a.n, &g.w)) != NL_OK
      || (wi != NULL
          && (st = vectorArg(wi, NL_FLOAT64, g.a.n, &g.wi)) != NL_OK)
      || (st = resultArg(vl, a->dtype, g.a.n, g.a.n, &g.vl)) != NL_OK
      || (st = resultArg(vr, a->dtype, g.a.n, g.a.n, &g.vr)) != NL_OK)
    return st;
  be_threadArm();
  *info = callGeev(&g, &q, -1, &rq);
  if (*info != 0)
    return NL_OK;
  st = be_workAlloc(&wk, a->dtype, be_workQuery(q.re),
                    a->dtype == NL_COMPLEX128 ? 2 * g.a.n : 0, 0, lowMemory);
  if (st != NL_OK)
    return st;
  /* only now: lowMemory can run finalizers, which may write into a */
  if ((st = checkFinite(&g.a, a->dtype, bad)) == NL_OK)
    *info = callGeev(&g, wk.work, wk.lwork, wk.rwork);
  be_workFree(&wk);
  return st;
}

/* ?syevd or ?heevd with the workspace wk, whose lengths are -1 for the
   query */
static MKL_INT callSyevd(char jobz, char uplo, int dtype,
                         const be_Matrix *ma, double *w, const be_Work *wk) {
  const MKL_INT n = ma->n, lda = ma->ld, lwork = wk->lwork;
  const MKL_INT lrwork = wk->lrwork, liwork = wk->liwork;
  MKL_INT inf = 0;
  if (dtype == NL_FLOAT64)
    dsyevd(&jobz, &uplo, &n, (double *)ma->p, &lda, w, (double *)wk->work,
           &lwork, (MKL_INT *)wk->iwork, &liwork, &inf);
  else
    zheevd(&jobz, &uplo, &n, (MKL_Complex16 *)ma->p, &lda, w,
           (MKL_Complex16 *)wk->work, &lwork, wk->rwork, &lrwork,
           (MKL_INT *)wk->iwork, &liwork, &inf);
  return inf;
}

int be_syevd(int uplo, int vectors, const nl_Array *a, const nl_Array *w,
             const nl_LowMemory *lowMemory, int64_t *info) {
  const char jobz = vectors ? 'V' : 'N', ul = (char)uplo;
  be_Matrix ma;
  be_Work wk;
  nl_Complex q = {0.0, 0.0};
  double rq = 0.0;
  int64_t iq = 0;
  void *pw;
  int st;
  *info = 0;
  if (!computes(a) || !isUplo(uplo))
    return NL_EINVAL;
  if ((st = be_matrix(a, &ma, NULL)) != NL_OK)
    return st;
  if (ma.m != ma.n)
    return NL_ESHAPE;
  if ((st = vectorArg(w, NL_FLOAT64, ma.n, &pw)) != NL_OK)
    return st;
  be_threadArm();
  memset(&wk, 0, sizeof wk);
  wk.work = &q;
  wk.rwork = &rq;
  wk.iwork = &iq;
  wk.lwork = wk.lrwork = wk.liwork = -1;
  *info = callSyevd(jobz, ul, a->dtype, &ma, (double *)pw, &wk);
  if (*info != 0)
    return NL_OK;
  st = be_workAlloc(&wk, a->dtype, be_workQuery(q.re), be_workQuery(rq), iq,
                    lowMemory);
  if (st != NL_OK)
    return st;
  *info = callSyevd(jobz, ul, a->dtype, &ma, (double *)pw, &wk);
  be_workFree(&wk);
  return NL_OK;
}

/* ---- Singular values ---------------------------------------------------- */

static int64_t smaller(int64_t m, int64_t n) {
  return m < n ? m : n;
}

static int64_t larger(int64_t m, int64_t n) {
  return m > n ? m : n;
}

/* Every element of a result is NaN: LAPACK has refused the data and left
   the new array with whatever was in its memory */
static void noResult(double *p, int64_t m, int64_t n, int64_t ld, int dtype) {
  const int64_t parts = dtype == NL_COMPLEX128 ? 2 : 1;
  int64_t j, k;
  for (j = 0; j < n; j++)
    for (k = 0; k < m * parts; k++)
      p[j * ld * parts + k] = NAN;
}

/* The identity, for the factors of a matrix without elements */
static void identity(const be_Matrix *v, int dtype) {
  const int64_t parts = dtype == NL_COMPLEX128 ? 2 : 1;
  int64_t j;
  for (j = 0; j < v->n; j++) {
    double *p = (double *)v->p + j * v->ld * parts;
    memset(p, 0, (size_t)(v->m * parts) * sizeof(double));
    p[j * parts] = 1.0;
  }
}

/* What ?gesdd takes, checked */
typedef struct Gesdd {
  int dtype;
  char jobz;
  be_Matrix a, u, vt;
  void *s;
} Gesdd;

/* ?gesdd with the workspace wk, whose lwork is -1 for the query */
static MKL_INT callGesdd(const Gesdd *g, const be_Work *wk) {
  const MKL_INT m = g->a.m, n = g->a.n, lda = g->a.ld, lwork = wk->lwork;
  const MKL_INT ldu = g->u.ld, ldvt = g->vt.ld;
  MKL_INT inf = 0;
  if (g->dtype == NL_FLOAT64)
    dgesdd(&g->jobz, &m, &n, (double *)g->a.p, &lda, (double *)g->s,
           (double *)g->u.p, &ldu, (double *)g->vt.p, &ldvt,
           (double *)wk->work, &lwork, (MKL_INT *)wk->iwork, &inf);
  else
    zgesdd(&g->jobz, &m, &n, (MKL_Complex16 *)g->a.p, &lda, (double *)g->s,
           (MKL_Complex16 *)g->u.p, &ldu, (MKL_Complex16 *)g->vt.p, &ldvt,
           (MKL_Complex16 *)wk->work, &lwork, wk->rwork,
           (MKL_INT *)wk->iwork, &inf);
  return inf;
}

/* The length of rwork for zgesdd, which its query does not give */
static int64_t gesddRwork(char jobz, int64_t lo, int64_t hi) {
  return lo * (jobz == BE_NOVECTORS ? 7
               : larger(5 * lo + 7, 2 * hi + 2 * lo + 1));
}

int be_gesdd(int jobz, const nl_Array *a, const nl_Array *s,
             const nl_Array *u, const nl_Array *vt,
             const nl_LowMemory *lowMemory, int64_t *info) {
  const int vectors = jobz != BE_NOVECTORS, full = jobz == BE_ALLVECTORS;
  Gesdd g;
  be_Work wk;
  nl_Complex q = {0.0, 0.0};
  double rq = 0.0;
  int64_t iq = 0, k;
  int st;
  *info = 0;
  if (!computes(a) || (vectors && !full && jobz != BE_ECONOMY)
      || (u != NULL) != vectors || (vt != NULL) != vectors)
    return NL_EINVAL;
  g.dtype = a->dtype;
  g.jobz = (char)jobz;
  if ((st = be_matrix(a, &g.a, NULL)) != NL_OK)
    return st;
  k = smaller(g.a.m, g.a.n);
  if ((st = vectorArg(s, NL_FLOAT64, k, &g.s)) != NL_OK
      || (st = resultArg(u, a->dtype, g.a.m, full ? g.a.m : k, &g.u))
         != NL_OK
      || (st = resultArg(vt, a->dtype, full ? g.a.n : k, g.a.n, &g.vt))
         != NL_OK)
    return st;
  if (k == 0) {                 /* LAPACK returns at once: no U and no VT */
    if (full) {
      identity(&g.u, a->dtype);
      identity(&g.vt, a->dtype);
    }
    return NL_OK;
  }
  be_threadArm();
  memset(&wk, 0, sizeof wk);
  wk.work = &q;
  wk.rwork = &rq;
  wk.iwork = &iq;
  wk.lwork = -1;
  *info = callGesdd(&g, &wk);
  if (*info == 0) {
    st = be_workAlloc(&wk, a->dtype, be_workQuery(q.re),
                      a->dtype == NL_COMPLEX128
                      ? gesddRwork(g.jobz, k, larger(g.a.m, g.a.n)) : 0,
                      8 * k, lowMemory);
    if (st != NL_OK)
      return st;
    *info = callGesdd(&g, &wk);
    be_workFree(&wk);
  }
  if (*info < 0) {
    noResult((double *)g.s, k, 1, k, NL_FLOAT64);
    noResult((double *)g.u.p, g.u.m, g.u.n, g.u.ld, a->dtype);
    noResult((double *)g.vt.p, g.vt.m, g.vt.n, g.vt.ld, a->dtype);
  }
  return NL_OK;
}

/* ---- Least squares ------------------------------------------------------ */

/* What ?gelsd takes, checked */
typedef struct Gelsd {
  int dtype;
  be_Matrix a, b;
  void *s;
  double rcond;
  MKL_INT rank;
} Gelsd;

/* ?gelsd with the workspace wk, whose lwork is -1 for the query */
static MKL_INT callGelsd(Gelsd *g, const be_Work *wk) {
  const MKL_INT m = g->a.m, n = g->a.n, nrhs = g->b.n, lda = g->a.ld;
  const MKL_INT ldb = g->b.ld, lwork = wk->lwork;
  MKL_INT inf = 0;
  if (g->dtype == NL_FLOAT64)
    dgelsd(&m, &n, &nrhs, (double *)g->a.p, &lda, (double *)g->b.p, &ldb,
           (double *)g->s, &g->rcond, &g->rank, (double *)wk->work, &lwork,
           (MKL_INT *)wk->iwork, &inf);
  else
    zgelsd(&m, &n, &nrhs, (MKL_Complex16 *)g->a.p, &lda,
           (MKL_Complex16 *)g->b.p, &ldb, (double *)g->s, &g->rcond,
           &g->rank, (MKL_Complex16 *)wk->work, &lwork, wk->rwork,
           (MKL_INT *)wk->iwork, &inf);
  return inf;
}

int be_gelsd(const nl_Array *a, const nl_Array *b, const nl_Array *s,
             double rcond, const nl_LowMemory *lowMemory, int64_t *rank,
             int64_t *info) {
  Gelsd g;
  be_Work wk;
  nl_Complex q = {0.0, 0.0};
  double rq = 0.0;
  int64_t iq = 0, k, rows, extra = 0;
  int st;
  *info = 0;
  *rank = 0;
  if (!computes(a) || b->dtype != a->dtype || !(rcond < 1.0))  /* NaN too */
    return NL_EINVAL;
  g.dtype = a->dtype;
  g.rcond = rcond;
  g.rank = 0;
  if ((st = be_matrix(a, &g.a, NULL)) != NL_OK
      || (st = be_columns(b, &g.b, NULL)) != NL_OK)
    return st;
  k = smaller(g.a.m, g.a.n);
  rows = larger(g.a.m, g.a.n);
  if (g.b.m != rows)
    return NL_ESHAPE;
  if ((st = vectorArg(s, NL_FLOAT64, k, &g.s)) != NL_OK)
    return st;
  if (k == 0) {                 /* LAPACK returns at once, also without X */
    if (g.a.m == 0) {
      const size_t es = nl_dtype(a->dtype)->size;
      int64_t j;
      for (j = 0; j < g.b.n; j++)
        memset((char *)g.b.p + (size_t)(j * g.b.ld) * es, 0,
               (size_t)rows * es);
    }
    return NL_OK;
  }
  if (g.b.n == 0) {             /* LAPACK refuses it after half the work */
    extra = rows;
    g.b.n = 1;
    g.b.ld = rows;
  }
  be_threadArm();
  memset(&wk, 0, sizeof wk);
  wk.work = &q;
  wk.rwork = &rq;
  wk.iwork = &iq;
  wk.lwork = -1;
  *info = callGelsd(&g, &wk);
  if (*info == 0) {
    const int64_t lwork = be_workQuery(q.re);
    st = be_workAlloc(&wk, a->dtype, lwork < INT64_MAX - extra
                      ? lwork + extra : INT64_MAX, be_workQuery(rq), iq,
                      lowMemory);
    if (st != NL_OK)
      return st;
    if (extra > 0) {                            /* a right-hand side of 0 */
      const size_t es = nl_dtype(a->dtype)->size;
      wk.lwork = lwork;
      g.b.p = (char *)wk.work + (size_t)lwork * es;
      memset(g.b.p, 0, (size_t)extra * es);
    }
    *info = callGelsd(&g, &wk);
    be_workFree(&wk);
  }
  if (*info < 0)
    noResult((double *)g.s, k, 1, k, NL_FLOAT64);
  else
    *rank = g.rank;
  return NL_OK;
}

/* ---- QR decomposition --------------------------------------------------- */

/* ?geqrf with the workspace work of lwork elements, or the query */
static MKL_INT callGeqrf(int dtype, const be_Matrix *ma, void *tau,
                         void *work, MKL_INT lwork) {
  const MKL_INT m = ma->m, n = ma->n, lda = ma->ld;
  MKL_INT inf = 0;
  if (dtype == NL_FLOAT64)
    dgeqrf(&m, &n, (double *)ma->p, &lda, (double *)tau, (double *)work,
           &lwork, &inf);
  else
    zgeqrf(&m, &n, (MKL_Complex16 *)ma->p, &lda, (MKL_Complex16 *)tau,
           (MKL_Complex16 *)work, &lwork, &inf);
  return inf;
}

int be_geqrf(const nl_Array *a, const nl_Array *tau,
             const nl_LowMemory *lowMemory, int64_t *info) {
  be_Matrix ma;
  be_Work wk;
  nl_Complex q = {0.0, 0.0};
  void *pt;
  int st;
  *info = 0;
  if (!computes(a))
    return NL_EINVAL;
  if ((st = be_matrix(a, &ma, NULL)) != NL_OK
      || (st = vectorArg(tau, a->dtype, smaller(ma.m, ma.n), &pt)) != NL_OK)
    return st;
  be_threadArm();
  *info = callGeqrf(a->dtype, &ma, pt, &q, -1);
  if (*info != 0)
    return NL_OK;
  st = be_workAlloc(&wk, a->dtype, be_workQuery(q.re), 0, 0, lowMemory);
  if (st != NL_OK)
    return st;
  *info = callGeqrf(a->dtype, &ma, pt, wk.work, wk.lwork);
  be_workFree(&wk);
  return NL_OK;
}

/* dorgqr or zungqr for k reflectors, as callGeqrf */
static MKL_INT callOrgqr(int dtype, const be_Matrix *ma, MKL_INT k,
                         const void *tau, void *work, MKL_INT lwork) {
  const MKL_INT m = ma->m, n = ma->n, lda = ma->ld;
  MKL_INT inf = 0;
  if (dtype == NL_FLOAT64)
    dorgqr(&m, &n, &k, (double *)ma->p, &lda, (const double *)tau,
           (double *)work, &lwork, &inf);
  else
    zungqr(&m, &n, &k, (MKL_Complex16 *)ma->p, &lda,
           (const MKL_Complex16 *)tau, (MKL_Complex16 *)work, &lwork, &inf);
  return inf;
}

int be_orgqr(const nl_Array *a, const nl_Array *tau,
             const nl_LowMemory *lowMemory, int64_t *info) {
  const int64_t k = nl_arrayShape(tau)[0];
  be_Matrix ma;
  be_Work wk;
  nl_Complex q = {0.0, 0.0};
  void *pt;
  int st;
  *info = 0;
  if (!computes(a))
    return NL_EINVAL;
  if ((st = be_matrix(a, &ma, NULL)) != NL_OK
      || (st = vectorArg(tau, a->dtype, k, &pt)) != NL_OK)
    return st;
  if (ma.m < ma.n || k > ma.n)
    return NL_ESHAPE;
  be_threadArm();
  *info = callOrgqr(a->dtype, &ma, k, pt, &q, -1);
  if (*info != 0)
    return NL_OK;
  st = be_workAlloc(&wk, a->dtype, be_workQuery(q.re), 0, 0, lowMemory);
  if (st != NL_OK)
    return st;
  *info = callOrgqr(a->dtype, &ma, k, pt, wk.work, wk.lwork);
  be_workFree(&wk);
  return NL_OK;
}
