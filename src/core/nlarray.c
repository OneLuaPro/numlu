/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlarray.c - the array header: a view on one buffer with offset, dtype,
** shape and signed byte strides (task core-array; design sections 5 and
** 6, #50, #51, #58, #240). Tested by test_core_array.c, the bounds check
** against an enumeration of every element.
*/

#include "nlport.h"

#include <string.h>

#include "nlarray.h"

_Static_assert(offsetof(nl_Array, dims) % sizeof(int64_t) == 0,
               "shape and strides must be aligned like int64_t");
_Static_assert(sizeof(nl_ArrayStore) >= NL_ARRAY_SIZE(NL_MAXDIM),
               "nl_ArrayStore must hold a header at the limit");

/* No buffer: what a failed nl_arrayNew or nl_arrayView leaves; only the
   fixed part is written, which every header has */
static void setNoBuffer(nl_Array *a) {
  a->buffer = NULL;
  a->offset = 0;
  a->dtype = NL_NOTYPE;
  a->ndim = 0;
  a->flags = 0;
}

static int fail(const char **why, const char *reason, int status) {
  if (why != NULL)
    *why = reason;
  return status;
}

int nl_arrayCheckShape(int32_t ndim, const int64_t *shape, int64_t elsize,
                       int64_t *count, int64_t *bytes) {
  int64_t n = 1, span = elsize;
  int32_t k;
  if (ndim < 1 || ndim > NL_MAXDIM || elsize < 1)
    return NL_ESHAPE;
  for (k = 0; k < ndim; k++) {
    if (shape[k] < 0)
      return NL_ESHAPE;
    /* a length 0 counts as 1, so that the strides of the axes after it
       fit too; the count itself is then 0 */
    if (shape[k] > 0 && nl_mulOverflow(span, shape[k], &span))
      return NL_ESHAPE;
    n = shape[k] == 0 ? 0 : n * shape[k];  /* n <= span / elsize */
  }
  if (count != NULL)
    *count = n;
  if (bytes != NULL)
    *bytes = n * elsize;
  return NL_OK;
}

void nl_arrayFortranStrides(int32_t ndim, const int64_t *shape,
                            int64_t elsize, int64_t *strides) {
  int64_t s = elsize;
  int32_t k;
  for (k = 0; k < ndim; k++) {
    strides[k] = s;
    if (shape[k] > 1)
      s *= shape[k];             /* fits: nl_arrayCheckShape checked it */
  }
}

int nl_arrayCheck(const nl_Buffer *buffer, int64_t offset, int dtype,
                  int32_t ndim, const int64_t *shape,
                  const int64_t *strides, uint32_t flags,
                  const char **why) {
  const nl_DType *t = nl_dtype(dtype);
  int64_t elsize, count, size, lo, hi;
  int64_t own[NL_MAXDIM];
  int32_t k;
  if (buffer == NULL)
    return fail(why, "no buffer", NL_EINVAL);
  if (t == NULL)
    return fail(why, "not a dtype code", NL_EINVAL);
  elsize = (int64_t)t->size;
  if (ndim < 1 || ndim > NL_MAXDIM)
    return fail(why, "ndim must be 1 to 32", NL_ESHAPE);
  if (nl_arrayCheckShape(ndim, shape, elsize, &count, NULL) != NL_OK)
    return fail(why, "a negative length, or more bytes than int64 counts",
                NL_ESHAPE);
  if ((flags & ~NL_ARRAY_READONLY) != 0)
    return fail(why, "an unknown flag", NL_EINVAL);
  if (strides == NULL) {
    nl_arrayFortranStrides(ndim, shape, elsize, own);
    strides = own;
  }
  for (k = 0; k < ndim; k++)
    if (strides[k] % elsize != 0)
      return fail(why, "a stride is not a multiple of the element size",
                  NL_EINVAL);
  /* the address modulo the alignment, without forming a pointer outside
     the buffer: unsigned arithmetic wraps, and t->align is a power of 2 */
  if (((uintptr_t)buffer->data + (uintptr_t)offset) % t->align != 0)
    return fail(why, "the first element is not aligned for its dtype",
                NL_EINVAL);
  if (nl_toI64(buffer->size, &size))
    size = INT64_MAX;
  if (count == 0) {
    if (offset < 0 || offset > size)
      return fail(why, "the offset lies outside the buffer", NL_EINVAL);
    return fail(why, NULL, NL_OK);
  }
  /* the lowest and the highest byte of any element, relative to
     buffer->data: offset plus the negative, resp. positive, extents */
  lo = offset;
  hi = offset;
  for (k = 0; k < ndim; k++) {
    int64_t extent;
    if (nl_mulOverflow(shape[k] - 1, strides[k], &extent)
        || nl_addOverflow(extent < 0 ? lo : hi, extent,
                          extent < 0 ? &lo : &hi))
      return fail(why, "an element lies outside the buffer", NL_EINVAL);
  }
  if (lo < 0 || nl_addOverflow(hi, elsize, &hi) || hi > size)
    return fail(why, "an element lies outside the buffer", NL_EINVAL);
  return fail(why, NULL, NL_OK);
}

/* Fills a checked view; the strides are given or computed */
static void fill(nl_Array *a, nl_Buffer *buffer, int64_t offset, int dtype,
                 int32_t ndim, const int64_t *shape, const int64_t *strides,
                 uint32_t flags) {
  int64_t *s = a->dims + ndim;
  int32_t k;
  a->buffer = buffer;
  a->offset = offset;
  a->dtype = (int32_t)dtype;
  a->ndim = ndim;
  memcpy(a->dims, shape, (size_t)ndim * sizeof(int64_t));
  if (strides != NULL)
    memcpy(s, strides, (size_t)ndim * sizeof(int64_t));
  else
    nl_arrayFortranStrides(ndim, shape, (int64_t)nl_dtype(dtype)->size, s);
  if (nl_bufferReadOnly(buffer))
    flags |= NL_ARRAY_READONLY;
  /* one element visible at several places: never written (section 5) */
  for (k = 0; k < ndim; k++)
    if (shape[k] > 1 && s[k] == 0)
      flags |= NL_ARRAY_READONLY;
  a->flags = flags;
}

int nl_arrayView(nl_Array *a, nl_Buffer *buffer, int64_t offset, int dtype,
                 int32_t ndim, const int64_t *shape,
                 const int64_t *strides, uint32_t flags) {
  int status = nl_arrayCheck(buffer, offset, dtype, ndim, shape, strides,
                             flags, NULL);
  if (status != NL_OK) {
    setNoBuffer(a);
    return status;
  }
  nl_bufferRetain(buffer);
  fill(a, buffer, offset, dtype, ndim, shape, strides, flags);
  return NL_OK;
}

int nl_arrayNew(nl_Array *a, int dtype, int32_t ndim, const int64_t *shape,
                int zero, const nl_LowMemory *lowMemory) {
  const nl_DType *t = nl_dtype(dtype);
  int64_t bytes;
  nl_Buffer *b;
  int status;
  setNoBuffer(a);
  if (t == NULL)
    return NL_EINVAL;
  status = nl_arrayCheckShape(ndim, shape, (int64_t)t->size, NULL, &bytes);
  if (status != NL_OK)
    return status;
  status = nl_bufferNew((size_t)bytes, zero, lowMemory, &b);
  if (status != NL_OK)
    return status;
  /* the header takes over the only reference */
  fill(a, b, 0, dtype, ndim, shape, NULL, 0);
  return NL_OK;
}

void nl_arrayRowOrder(nl_Array *a) {
  int64_t s = (int64_t)nl_dtype(a->dtype)->size;
  int32_t k;
  for (k = a->ndim - 1; k >= 0; k--) {
    a->dims[a->ndim + k] = s;
    if (a->dims[k] > 1)
      s *= a->dims[k];           /* fits, as the column-major strides do */
  }
}

void nl_arrayClone(nl_Array *dst, const nl_Array *src) {
  memcpy(dst, src, NL_ARRAY_SIZE(src->ndim));
  if (dst->buffer != NULL)
    nl_bufferRetain(dst->buffer);
}

int nl_arrayRelease(nl_Array *a) {
  nl_Buffer *b = a->buffer;
  a->buffer = NULL;
  a->flags &= ~NL_ARRAY_RECEIVED;
  return nl_bufferRelease(b);
}

int64_t nl_arrayCount(const nl_Array *a) {
  int64_t n = 1;
  int32_t k;
  for (k = 0; k < a->ndim; k++)
    n *= a->dims[k];              /* fits: checked when the view was made */
  return n;
}

/* 1 if the axes, taken in the order first, first + step, ..., are
   contiguous: each stride the element size times the lengths before it,
   axes of length 1 skipped */
static int contiguous(const nl_Array *a, int32_t first, int32_t step) {
  const int64_t *shape = a->dims, *strides = a->dims + a->ndim;
  int64_t expect = (int64_t)nl_dtype(a->dtype)->size;
  int32_t i, k;
  if (nl_arrayCount(a) == 0)
    return 1;
  for (i = 0, k = first; i < a->ndim; i++, k += step) {
    if (shape[k] == 1)
      continue;
    if (strides[k] != expect)
      return 0;
    expect *= shape[k];
  }
  return 1;
}

int nl_arrayIsFortran(const nl_Array *a) {
  return contiguous(a, 0, 1);
}

int nl_arrayIsContiguous(const nl_Array *a) {
  return contiguous(a, 0, 1) || contiguous(a, a->ndim - 1, -1);
}
