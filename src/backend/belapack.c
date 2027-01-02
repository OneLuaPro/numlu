/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** belapack.c - the workspace of LAPACK routines (task be-mkl; see
** belapack.h)
*/

#include "belapack.h"

#include <math.h>
#include <string.h>

#include "nldtype.h"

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
