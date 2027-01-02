/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** beblas.c - vectors and matrices for BLAS and LAPACK, and the BLAS
** routines through CBLAS (task be-mkl; see beblas.h)
*/

#include "beblas.h"

#include <string.h>

#include "bebase.h"
#include "bemkl.h"
#include "nldtype.h"

/* ---- Views to BLAS and LAPACK ------------------------------------------- */

static int refuse(int status, const char *reason, const char **why) {
  if (why != NULL)
    *why = reason;
  return status;
}

static int64_t elementSize(const nl_Array *a) {
  return (int64_t)nl_dtype(a->dtype)->size;
}

int be_blasTwo(const nl_Array *x, be_Vector *v, const char **why) {
  int64_t n, s;
  if (x->buffer == NULL)
    return refuse(NL_EINVAL, "the array was released", why);
  if (x->ndim != 1)
    return refuse(NL_ESHAPE, "it must have 1 axis", why);
  n = nl_arrayShape(x)[0];
  s = nl_arrayStrides(x)[0];
  if (n > 1 && s == 0)
    return refuse(NL_EINVAL, "its elements share memory (stride 0)", why);
  v->n = n;
  v->inc = n > 1 ? s / elementSize(x) : 1;
  v->p = nl_arrayData(x) + (n > 1 && s < 0 ? (n - 1) * s : 0);
  return refuse(NL_OK, NULL, why);
}

int be_blasOne(const nl_Array *x, be_Vector *v, const char **why) {
  int st = be_blasTwo(x, v, why);
  if (st == NL_OK && v->inc < 0)
    v->inc = -v->inc;
  return st;
}

int64_t be_iamaxBack(int64_t k, const nl_Array *x) {
  const int64_t n = nl_arrayShape(x)[0];
  return k > 0 && n > 1 && nl_arrayStrides(x)[0] < 0 ? n + 1 - k : k;
}

/* m x n elements of a with the byte strides rs along a column and cs from
   column to column */
static int layout(const nl_Array *a, int64_t m, int64_t n, int64_t rs,
                  int64_t cs, be_Matrix *out, const char **why) {
  const int64_t es = elementSize(a), ld = m > 1 ? m : 1;
  const int walked = m > 0 && n > 0;
  if (walked && m > 1 && rs != es)
    return refuse(NL_EINVAL, "the elements of a column are not next to "
                  "each other in memory", why);
  if (walked && n > 1 && cs < 0)
    return refuse(NL_EINVAL, "its columns are in reverse order in memory",
                  why);
  if (walked && n > 1 && cs / es < ld)
    return refuse(NL_EINVAL, "its columns share memory", why);
  out->p = nl_arrayData(a);
  out->m = m;
  out->n = n;
  out->ld = walked && n > 1 ? cs / es : ld;
  return refuse(NL_OK, NULL, why);
}

int be_matrix(const nl_Array *a, be_Matrix *m, const char **why) {
  const int64_t *n = nl_arrayShape(a), *s = nl_arrayStrides(a);
  if (a->buffer == NULL)
    return refuse(NL_EINVAL, "the array was released", why);
  if (a->ndim != 2)
    return refuse(NL_ESHAPE, "it must have 2 axes", why);
  return layout(a, n[0], n[1], s[0], s[1], m, why);
}

int be_columns(const nl_Array *a, be_Matrix *m, const char **why) {
  if (a->buffer != NULL && a->ndim == 1)
    return layout(a, nl_arrayShape(a)[0], 1, nl_arrayStrides(a)[0], 0, m,
                  why);
  if (a->buffer != NULL && a->ndim != 2)
    return refuse(NL_ESHAPE, "it must have 1 or 2 axes", why);
  return be_matrix(a, m, why);
}

/* ---- The BLAS routines -------------------------------------------------- */

/* 1 if BLAS computes in this dtype (float32 and complex64 are storage types
   until after 1.0, #220) */
static int computes(const nl_Array *a) {
  return a->dtype == NL_FLOAT64 || a->dtype == NL_COMPLEX128;
}

static int isOp(int op) {
  return op == BE_NOTRANS || op == BE_TRANS || op == BE_CONJTRANS;
}

static CBLAS_TRANSPOSE cblasOp(int op) {
  return op == BE_NOTRANS ? CblasNoTrans
    : op == BE_TRANS ? CblasTrans : CblasConjTrans;
}

int be_gemm(int opA, int opB, nl_Complex alpha, const nl_Array *a,
            const nl_Array *b, nl_Complex beta, const nl_Array *c) {
  be_Matrix ma, mb, mc;
  int64_t k;
  int st;
  if (!computes(a) || b->dtype != a->dtype || c->dtype != a->dtype
      || !isOp(opA) || !isOp(opB))
    return NL_EINVAL;
  if ((st = be_matrix(a, &ma, NULL)) != NL_OK
      || (st = be_matrix(b, &mb, NULL)) != NL_OK
      || (st = be_matrix(c, &mc, NULL)) != NL_OK)
    return st;
  k = opA == BE_NOTRANS ? ma.n : ma.m;
  if ((opA == BE_NOTRANS ? ma.m : ma.n) != mc.m
      || (opB == BE_NOTRANS ? mb.m : mb.n) != k
      || (opB == BE_NOTRANS ? mb.n : mb.m) != mc.n)
    return NL_ESHAPE;
  be_threadArm();
  if (a->dtype == NL_FLOAT64)
    cblas_dgemm(CblasColMajor, cblasOp(opA), cblasOp(opB), mc.m, mc.n, k,
                alpha.re, (const double *)ma.p, ma.ld,
                (const double *)mb.p, mb.ld, beta.re, (double *)mc.p,
                mc.ld);
  else
    cblas_zgemm(CblasColMajor, cblasOp(opA), cblasOp(opB), mc.m, mc.n, k,
                &alpha, ma.p, ma.ld, mb.p, mb.ld, &beta, mc.p, mc.ld);
  return NL_OK;
}

/* y := beta y, without reading y for beta 0 */
static void scaleBy(nl_Complex beta, int dtype, const be_Vector *y) {
  const int64_t es = (int64_t)nl_dtype(dtype)->size;
  const int64_t step = (y->inc < 0 ? -y->inc : y->inc) * es;
  int64_t i;
  if (beta.re == 0.0 && (dtype == NL_FLOAT64 || beta.im == 0.0))
    for (i = 0; i < y->n; i++)
      memset((char *)y->p + i * step, 0, (size_t)es);
  else if (dtype == NL_FLOAT64)
    cblas_dscal(y->n, beta.re, (double *)y->p, step / es);
  else
    cblas_zscal(y->n, &beta, y->p, step / es);
}

int be_gemv(int op, nl_Complex alpha, const nl_Array *a, const nl_Array *x,
            nl_Complex beta, const nl_Array *y) {
  be_Matrix m;
  be_Vector vx, vy;
  int st;
  if (!computes(a) || x->dtype != a->dtype || y->dtype != a->dtype
      || !isOp(op))
    return NL_EINVAL;
  if ((st = be_matrix(a, &m, NULL)) != NL_OK
      || (st = be_blasTwo(x, &vx, NULL)) != NL_OK
      || (st = be_blasTwo(y, &vy, NULL)) != NL_OK)
    return st;
  if (vx.n != (op == BE_NOTRANS ? m.n : m.m)
      || vy.n != (op == BE_NOTRANS ? m.m : m.n))
    return NL_ESHAPE;
  be_threadArm();
  if (vx.n == 0)
    scaleBy(beta, a->dtype, &vy);
  else if (a->dtype == NL_FLOAT64)
    cblas_dgemv(CblasColMajor, cblasOp(op), m.m, m.n, alpha.re,
                (const double *)m.p, m.ld, (const double *)vx.p, vx.inc,
                beta.re, (double *)vy.p, vy.inc);
  else
    cblas_zgemv(CblasColMajor, cblasOp(op), m.m, m.n, &alpha, m.p, m.ld,
                vx.p, vx.inc, &beta, vy.p, vy.inc);
  return NL_OK;
}

int be_ger(int conj, nl_Complex alpha, const nl_Array *x,
           const nl_Array *y, const nl_Array *a) {
  be_Matrix m;
  be_Vector vx, vy;
  int st;
  if (!computes(a) || x->dtype != a->dtype || y->dtype != a->dtype)
    return NL_EINVAL;
  if ((st = be_matrix(a, &m, NULL)) != NL_OK
      || (st = be_blasTwo(x, &vx, NULL)) != NL_OK
      || (st = be_blasTwo(y, &vy, NULL)) != NL_OK)
    return st;
  if (vx.n != m.m || vy.n != m.n)
    return NL_ESHAPE;
  be_threadArm();
  if (a->dtype == NL_FLOAT64)
    cblas_dger(CblasColMajor, m.m, m.n, alpha.re, (const double *)vx.p,
               vx.inc, (const double *)vy.p, vy.inc, (double *)m.p, m.ld);
  else if (conj)
    cblas_zgerc(CblasColMajor, m.m, m.n, &alpha, vx.p, vx.inc, vy.p,
                vy.inc, m.p, m.ld);
  else
    cblas_zgeru(CblasColMajor, m.m, m.n, &alpha, vx.p, vx.inc, vy.p,
                vy.inc, m.p, m.ld);
  return NL_OK;
}

/* The checks of the routines with two vectors */
static int twoVectors(const nl_Array *x, const nl_Array *y, be_Vector *vx,
                      be_Vector *vy) {
  int st;
  if (!computes(x) || y->dtype != x->dtype)
    return NL_EINVAL;
  if ((st = be_blasTwo(x, vx, NULL)) != NL_OK
      || (st = be_blasTwo(y, vy, NULL)) != NL_OK)
    return st;
  return vx->n == vy->n ? NL_OK : NL_ESHAPE;
}

int be_dot(int conj, const nl_Array *x, const nl_Array *y, nl_Complex *r) {
  be_Vector vx, vy;
  int st = twoVectors(x, y, &vx, &vy);
  if (st != NL_OK)
    return st;
  be_threadArm();
  *r = nl_complex(0.0, 0.0);
  /* complex results through the _sub variants: how a C compiler returns a
     complex struct is not the same everywhere (#68) */
  if (x->dtype == NL_FLOAT64)
    r->re = cblas_ddot(vx.n, (const double *)vx.p, vx.inc,
                       (const double *)vy.p, vy.inc);
  else if (conj)
    cblas_zdotc_sub(vx.n, vx.p, vx.inc, vy.p, vy.inc, r);
  else
    cblas_zdotu_sub(vx.n, vx.p, vx.inc, vy.p, vy.inc, r);
  return NL_OK;
}

int be_axpy(nl_Complex a, const nl_Array *x, const nl_Array *y) {
  be_Vector vx, vy;
  int st = twoVectors(x, y, &vx, &vy);
  if (st != NL_OK)
    return st;
  be_threadArm();
  if (x->dtype == NL_FLOAT64)
    cblas_daxpy(vx.n, a.re, (const double *)vx.p, vx.inc, (double *)vy.p,
                vy.inc);
  else
    cblas_zaxpy(vx.n, &a, vx.p, vx.inc, vy.p, vy.inc);
  return NL_OK;
}

int be_copy(const nl_Array *x, const nl_Array *y) {
  be_Vector vx, vy;
  int st = twoVectors(x, y, &vx, &vy);
  if (st != NL_OK)
    return st;
  be_threadArm();
  if (x->dtype == NL_FLOAT64)
    cblas_dcopy(vx.n, (const double *)vx.p, vx.inc, (double *)vy.p,
                vy.inc);
  else
    cblas_zcopy(vx.n, vx.p, vx.inc, vy.p, vy.inc);
  return NL_OK;
}

/* The checks of the routines with one vector */
static int oneVector(const nl_Array *x, be_Vector *v) {
  return computes(x) ? be_blasOne(x, v, NULL) : NL_EINVAL;
}

int be_scal(nl_Complex a, int isReal, const nl_Array *x) {
  be_Vector v;
  int st = oneVector(x, &v);
  if (st != NL_OK)
    return st;
  be_threadArm();
  if (x->dtype == NL_FLOAT64)
    cblas_dscal(v.n, a.re, (double *)v.p, v.inc);
  else if (isReal)
    cblas_zdscal(v.n, a.re, v.p, v.inc);
  else
    cblas_zscal(v.n, &a, v.p, v.inc);
  return NL_OK;
}

int be_nrm2(const nl_Array *x, double *r) {
  be_Vector v;
  int st = oneVector(x, &v);
  if (st != NL_OK)
    return st;
  be_threadArm();
  *r = x->dtype == NL_FLOAT64
    ? cblas_dnrm2(v.n, (const double *)v.p, v.inc)
    : cblas_dznrm2(v.n, v.p, v.inc);
  return NL_OK;
}

int be_asum(const nl_Array *x, double *r) {
  be_Vector v;
  int st = oneVector(x, &v);
  if (st != NL_OK)
    return st;
  be_threadArm();
  *r = x->dtype == NL_FLOAT64
    ? cblas_dasum(v.n, (const double *)v.p, v.inc)
    : cblas_dzasum(v.n, v.p, v.inc);
  return NL_OK;
}

int be_iamax(const nl_Array *x, int64_t *k) {
  be_Vector v;
  int st = oneVector(x, &v);
  if (st != NL_OK)
    return st;
  be_threadArm();
  *k = 0;
  if (v.n > 0)                  /* CBLAS counts from 0 */
    *k = be_iamaxBack(1 + (int64_t)(x->dtype == NL_FLOAT64
                        ? cblas_idamax(v.n, (const double *)v.p, v.inc)
                        : cblas_izamax(v.n, v.p, v.inc)), x);
  return NL_OK;
}
