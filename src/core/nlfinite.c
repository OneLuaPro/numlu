/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlfinite.c - the search for NaN and infinity, alone and together with a
** copy (nlfinite.h; task linalg-finite, design #297)
*/

#include "nlfinite.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "nlcomplex.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlkernel.h"

/* So many elements are copied before they are checked, so that they are
   still in the first level of the cache, and so many are checked before the
   search may stop */
#define PIECE 512

/* The numbers in an element: 1, or 2 for complex128; 0 for a dtype that
   this file does not check */
static int partsOf(int dtype) {
  return dtype == NL_FLOAT64 ? 1 : dtype == NL_COMPLEX128 ? 2 : 0;
}

/* ---- The search --------------------------------------------------------- */

/* 1 if the n numbers at p are finite. Without an exit in the loop, so that
   the compiler vectorizes it. */
static int allFinite(const char *p, int64_t n) {
  int finite = 1;
  int64_t i;
  for (i = 0; i < n; i++) {
    double x;
    memcpy(&x, p + i * 8, 8);
    finite &= nl_isfinite(x);
  }
  return finite;
}

/* The place, from 0, of the first of n elements at p, step bytes apart, that
   is not finite, and the value of the part in *value; -1 if there is none */
static int64_t search(const char *p, int64_t n, int64_t step, int parts,
                      double *value) {
  int64_t i, k;
  int c;
  for (i = 0; i < n; i += PIECE) {
    const int64_t end = n - i < PIECE ? n : i + PIECE;
    if (step == 8 * parts && allFinite(p + i * step, (end - i) * parts))
      continue;
    for (k = i; k < end; k++)
      for (c = 0; c < parts; c++) {
        double x;
        memcpy(&x, p + k * step + c * 8, 8);
        if (!nl_isfinite(x)) {
          *value = x;
          return k;
        }
      }
  }
  return -1;
}

static void found(const nl_Array *a, int64_t row, int64_t column,
                  double value, nl_NotFinite *bad) {
  bad->row = row + 1;
  bad->column = a->ndim > 1 ? column + 1 : 0;
  bad->value = value;
}

/* The search in the first n elements of a in column order: NL_OK or
   NL_ENOTFINITE */
static int first(const nl_Array *a, int64_t n, nl_NotFinite *bad) {
  const int64_t m = nl_arrayShape(a)[0], down = nl_arrayStrides(a)[0];
  const int64_t across = a->ndim > 1 ? nl_arrayStrides(a)[1] : 0;
  const int parts = partsOf(a->dtype);
  int64_t j;
  for (j = 0; n > 0; j++, n -= m) {
    double value;
    const int64_t i = search(nl_arrayData(a) + j * across, n < m ? n : m,
                             down, parts, &value);
    if (i >= 0) {
      found(a, i, j, value, bad);
      return NL_ENOTFINITE;
    }
  }
  return NL_OK;
}

int nl_finiteCheck(const nl_Array *a, nl_NotFinite *bad) {
  nl_NotFinite mine;
  if (a == NULL || a->buffer == NULL || partsOf(a->dtype) == 0)
    return NL_EINVAL;
  if (a->ndim > 2)
    return NL_ESHAPE;
  return first(a, nl_arrayCount(a), bad != NULL ? bad : &mine);
}

/* ---- The copy ----------------------------------------------------------- */

typedef struct Copy {
  nl_IterRunFn convert;
  int parts;                    /* of the target */
  const char *hit;              /* the first element written that is not */
  double value;                 /* finite; nothing is written after it */
} Copy;

static void copyRun(void *ctx, int64_t n, char *const p[],
                    const int64_t s[]) {
  Copy *c = (Copy *)ctx;
  nl_ConvCtx none = {NULL};                     /* refuses no element */
  int64_t i, k;
  for (i = 0; i < n && c->hit == NULL; i += PIECE) {
    const int64_t len = n - i < PIECE ? n - i : PIECE;
    char *q[2];
    q[0] = p[0] + i * s[0];
    q[1] = p[1] + i * s[1];
    c->convert(&none, len, q, s);
    k = search(q[0], len, s[0], c->parts, &c->value);
    if (k >= 0)
      c->hit = q[0] + k * s[0];
  }
}

/* 1 if the addresses of the elements of a ascend in column order. The stride
   of an axis that is not walked does not count. */
static int ascending(const nl_Array *a) {
  const int64_t *n = nl_arrayShape(a), *s = nl_arrayStrides(a);
  const int64_t es = (int64_t)nl_dtype(a->dtype)->size;
  const int64_t column = n[0] > 1 ? (n[0] - 1) * s[0] + es : es;
  if (nl_arrayCount(a) == 0)
    return 1;
  return (n[0] == 1 || s[0] >= es)
    && (a->ndim == 1 || n[1] == 1 || s[1] >= column);
}

int nl_finiteCopy(const nl_Array *to, const nl_Array *from,
                  nl_NotFinite *bad) {
  const int64_t *n, *s;
  int64_t at, i, j;
  nl_NotFinite mine;
  nl_Iter it;
  Copy c;
  int rc;
  if (to == NULL || from == NULL || partsOf(to->dtype) == 0
      || nl_dtype(from->dtype)->cls == NL_CLASS_STORAGE
      || nl_kernConvert[from->dtype][to->dtype] == NULL)
    return NL_EINVAL;
  n = nl_arrayShape(to);
  s = nl_arrayStrides(to);
  if (to->ndim > 2 || from->ndim != to->ndim
      || memcmp(n, nl_arrayShape(from), (size_t)to->ndim * sizeof *n) != 0)
    return NL_ESHAPE;
  if (!ascending(to))
    return NL_EINVAL;
  /* refuses arrays without a buffer and a target that is read-only */
  if ((rc = nl_iterInit(&it, to, 1, &from, 0, NULL)) != NL_OK)
    return rc;
  c.convert = nl_kernConvert[from->dtype][to->dtype];
  c.parts = partsOf(to->dtype);
  c.hit = NULL;
  c.value = 0.0;
  nl_iterRuns(&it, copyRun, &c);
  nl_iterFree(&it);
  if (c.hit == NULL)
    return NL_OK;
  /* The walk meets the elements in column order, but not where it goes
     through tiles (a transposed view): an earlier one may not have been
     copied yet. bool and int64 are finite and never come here. */
  at = c.hit - nl_arrayData(to);
  j = to->ndim > 1 && n[1] > 1 ? at / s[1] : 0;
  i = n[0] > 1 ? (at - (j > 0 ? j * s[1] : 0)) / s[0] : 0;
  assert(i < n[0] && at == (n[0] > 1 ? i * s[0] : 0) + (j > 0 ? j * s[1] : 0));
  if (bad == NULL)
    bad = &mine;
  if (first(from, j * n[0] + i, bad) == NL_OK)
    found(to, i, j, c.value, bad);
  return NL_ENOTFINITE;
}

/* ---- The message -------------------------------------------------------- */

void nl_finiteMessage(char *buf, size_t size, const char *name,
                      const nl_NotFinite *bad) {
  const char *value = nl_isnan(bad->value) ? "NaN"
    : bad->value > 0.0 ? "Inf" : "-Inf";
  const char *space = name != NULL ? " " : "";
  if (name == NULL)
    name = "";
  if (size == 0)
    return;
  if (bad->column > 0)
    snprintf(buf, size, "input%s%s contains %s at (%lld, %lld)", space, name,
             value, (long long)bad->row, (long long)bad->column);
  else
    snprintf(buf, size, "input%s%s contains %s at (%lld)", space, name,
             value, (long long)bad->row);
}
