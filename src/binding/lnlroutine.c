/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlroutine.c - the checks of the arrays of numlu.blas and numlu.lapack
** and the call of the backend (tasks blas-routines, lapack-solve and
** lapack-svd-qr; see lnlroutine.h)
*/

#include "lnlroutine.h"

#include "beblas.h"
#include "lnlarray.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlstatus.h"

/* ---- Checks of the arrays ----------------------------------------------- */

static void checkPivots(lua_State *L, const lnl_Routine *r, int k,
                        const nl_Array *a) {
  if (a->dtype != NL_INT64)
    lnl_error(L, r->fname, "argument %d (%s) has dtype %s; pivots are an "
              "int64 array, as numlu.lapack.getrf returns it", k + 1,
              r->args[k].name, nl_dtype(a->dtype)->name);
}

static void checkDtype(lua_State *L, const lnl_Routine *r, int k,
                       const nl_Array *const a[]) {
  const nl_DType *d = nl_dtype(a[k]->dtype), *first = nl_dtype(a[0]->dtype);
  const lnl_Arg *arg = &r->args[k];
  if (d->code != NL_FLOAT64 && d->code != NL_COMPLEX128) {
    const char *to = d->kind == NL_KIND_COMPLEX ? "complex128" : "float64";
    const char *what = lua_pushfstring(L, "argument %d (%s) has dtype %s; "
                                       "the routine computes in float64 and "
                                       "complex128, and nothing is "
                                       "converted", k + 1, arg->name,
                                       d->name);
    if (arg->written)
      lnl_error(L, r->fname, "%s: pass T = %s:astype(\"%s\"), which then "
                "takes the result", what, arg->name, to);
    lnl_error(L, r->fname, "%s: use %s:astype(\"%s\")", what, arg->name, to);
  }
  if (r->dtypes != LNL_BOTH
      && (d->code == NL_COMPLEX128) != (r->dtypes == LNL_CPLX) && k == 0)
    lnl_error(L, r->fname, "argument 1 (%s) is %s; this routine is for %s, "
              "use %s", arg->name, d->name,
              r->dtypes == LNL_CPLX ? "complex128" : "float64", r->other);
  if (d != first) {
    /* a converted copy of a written array would take the result */
    if (!arg->written && d->code == NL_FLOAT64)
      lnl_error(L, r->fname, "argument %d (%s) must be %s like argument 1 "
                "(%s), got %s; use %s:astype(\"%s\")", k + 1, arg->name,
                first->name, r->args[0].name, d->name, arg->name,
                first->name);
    lnl_error(L, r->fname, "argument %d (%s) must be %s like argument 1 "
              "(%s), got %s", k + 1, arg->name, first->name,
              r->args[0].name, d->name);
  }
}

/* Whether the matrix a would fit if its axes were exchanged: the transposed
   view of a matrix that fits */
static int isTransposed(const nl_Array *a) {
  const int64_t *n = nl_arrayShape(a), *s = nl_arrayStrides(a);
  const int64_t es = (int64_t)nl_dtype(a->dtype)->size;
  return a->ndim == 2 && s[1] == es && (n[0] == 1 || s[0] / es >= n[1]);
}

/* Whether the backend can take a as the argument arg: the status and the
   reason of the helpers of beblas.h */
static int fits(const lnl_Routine *r, const lnl_Arg *arg, const nl_Array *a,
                const char **why) {
  be_Matrix m;
  be_Vector v;
  switch (arg->form) {
  case LNL_MATRIX:
    return be_matrix(a, &m, why);
  case LNL_COLUMNS:
    return be_columns(a, &m, why);
  case LNL_PIVOTS:
  case LNL_TAU:
    if (a->ndim == 1)
      return be_columns(a, &m, why);
    *why = "it must have 1 axis";
    return NL_ESHAPE;
  default:
    return r->n == 1 ? be_blasOne(a, &v, why) : be_blasTwo(a, &v, why);
  }
}

static void checkLayout(lua_State *L, const lnl_Routine *r, int k,
                        const nl_Array *a) {
  const lnl_Arg *arg = &r->args[k];
  const char *why;
  const int st = fits(r, arg, a, &why);
  if (st == NL_OK)
    return;
  if (st == NL_ESHAPE) {
    const char *shape = lnl_pushShape(L, a->ndim, nl_arrayShape(a));
    if (arg->form == LNL_VECTOR && a->ndim == 2)
      lnl_error(L, r->fname, "argument %d (%s): %s, got shape %s; %s(\":\", "
                "k) is a column, %s(k, \":\") a row", k + 1, arg->name, why,
                shape, arg->name, arg->name);
    if (arg->form == LNL_MATRIX && a->ndim == 1)
      lnl_error(L, r->fname, "argument %d (%s): %s, got shape %s; "
                "%s:expand(2) is a matrix with one column, %s:expand(1) one "
                "with one row", k + 1, arg->name, why, shape, arg->name,
                arg->name);
    lnl_error(L, r->fname, "argument %d (%s): %s, got shape %s", k + 1,
              arg->name, why, shape);
  }
  if (arg->written)
    lnl_error(L, r->fname, "argument %d (%s): %s; compute into a copy, T = "
              "%s:copy(), and write it back with %s:assign(T)", k + 1,
              arg->name, why, arg->name, arg->name);
  if (arg->trans != NULL && isTransposed(a))
    lnl_error(L, r->fname, "argument %d (%s): %s; for a transposed view "
              "pass the matrix itself with %s, or use %s:copy()",
              k + 1, arg->name, why, arg->trans, arg->name);
  lnl_error(L, r->fname, "argument %d (%s): %s; use %s:copy()", k + 1,
            arg->name, why, arg->name);
}

/* The written arrays share no memory with any other */
static void checkOverlap(lua_State *L, const lnl_Routine *r,
                         const nl_Array *const a[]) {
  int k, w;
  for (w = 0; w < r->n; w++)
    for (k = 0; k < r->n; k++) {
      const char *name = r->args[w].name, *other = r->args[k].name;
      if (!r->args[w].written || k == w
          || nl_iterOverlap(a[w], a[k]) == NL_OVERLAP_NO)
        continue;
      if (r->args[k].written)                   /* w < k: seen once */
        lnl_error(L, r->fname, "arguments %d (%s) and %d (%s) are both "
                  "written and share memory; pass T = %s:copy(), which then "
                  "takes the result", w + 1, name, k + 1, other, other);
      lnl_error(L, r->fname, "argument %d (%s) is written and shares memory "
                "with argument %d (%s); use %s:copy()", w + 1, name, k + 1,
                other, other);
    }
}

void lnl_routineArrays(lua_State *L, lnl_Call *call, const lnl_Routine *r,
                       const nl_Array *a[]) {
  int k;
  lnl_callBegin(L, call, r->fname);
  for (k = 0; k < r->n; k++)
    a[k] = lnl_checkArray(L, k + 1, r->fname);
  for (k = 0; k < r->n; k++)
    if (r->args[k].form == LNL_PIVOTS)
      checkPivots(L, r, k, a[k]);
    else
      checkDtype(L, r, k, a);
  for (k = 0; k < r->n; k++) {
    const char *name = r->args[k].name;
    if (r->args[k].written && nl_arrayReadOnly(a[k]))
      lnl_error(L, r->fname, "argument %d (%s) is read-only; %s:copy() gives "
                "an array that can be written", k + 1, name, name);
    checkLayout(L, r, k, a[k]);
  }
  checkOverlap(L, r, a);
}

/* ---- The call of the backend -------------------------------------------- */

void lnl_routineRun(lnl_Call *call, const lnl_Routine *r, lnl_Scalars *s) {
  static const int args[LNL_MAXARRAYS] = {1, 2, 3};
  nl_ArrayStore held1, held2, held3;
  nl_Array *const ops[LNL_MAXARRAYS] = {&held1.a, &held2.a, &held3.a};
  int st;
  s->lowMemory = &call->lowMemory;
  lnl_callHold(call, r->n, args, ops);
  st = r->compute(ops, s);
  lnl_callDrop(call);
  if (st == NL_ENOMEM)
    lnl_error(call->L, r->fname, "not enough memory for the workspace of the "
              "routine");
  if (st != NL_OK)                              /* never: all is checked */
    lnl_error(call->L, r->fname, "the backend refused the arguments (status "
              "%d)", st);
}

/* ---- The option trans --------------------------------------------------- */

const char *const lnl_transNames[] = {"N", "T", "C", NULL};

int lnl_transOption(const lnl_OptValue *v) {
  static const int ops[] = {BE_NOTRANS, BE_TRANS, BE_CONJTRANS};
  return v->type == 0 ? BE_NOTRANS : ops[v->i];
}
