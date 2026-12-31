/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlarray.c - the array header: a view on one buffer with offset, dtype,
** shape and signed byte strides (task core-array; design sections 5 and
** 6, #50, #51, #58, #240), also on foreign memory (capi-foreign, #267).
** Tested by test_core_array.c, the bounds check against an enumeration of
** every element.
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

/* Everything about a view that does not depend on the extent of its
   memory: the dtype, the shape, the flags, the strides (NULL:
   column-major) and the alignment of the first element at address */
static int checkForm(uintptr_t address, int dtype, int32_t ndim,
                     const int64_t *shape, const int64_t *strides,
                     uint32_t flags, const char **why) {
  const nl_DType *t = nl_dtype(dtype);
  int32_t k;
  if (t == NULL)
    return fail(why, "not a dtype code", NL_EINVAL);
  if (ndim < 1 || ndim > NL_MAXDIM)
    return fail(why, "ndim must be 1 to 32", NL_ESHAPE);
  if (nl_arrayCheckShape(ndim, shape, (int64_t)t->size, NULL, NULL)
      != NL_OK)
    return fail(why, "a negative length, or more bytes than int64 counts",
                NL_ESHAPE);
  if ((flags & ~NL_ARRAY_READONLY) != 0)
    return fail(why, "an unknown flag", NL_EINVAL);
  for (k = 0; k < ndim && strides != NULL; k++)
    if (strides[k] % (int64_t)t->size != 0)
      return fail(why, "a stride is not a multiple of the element size",
                  NL_EINVAL);
  if (address % t->align != 0)              /* a power of 2 */
    return fail(why, "the first element is not aligned for its dtype",
                NL_EINVAL);
  return NL_OK;
}

/* The bytes that the elements of a view of checked form cover: *span from
   the lowest to the highest byte, *before of them below the first
   element (negative strides); both 0 without elements. Returns 1 if they
   do not fit in int64_t, otherwise 0. */
static int spanOf(int dtype, int32_t ndim, const int64_t *shape,
                  const int64_t *strides, int64_t *before, int64_t *span) {
  int64_t elsize = (int64_t)nl_dtype(dtype)->size;
  int64_t count, bytes, lo = 0, hi = elsize;
  int32_t k;
  *before = 0;
  *span = 0;
  (void)nl_arrayCheckShape(ndim, shape, elsize, &count, &bytes);
  if (count == 0 || strides == NULL) {
    *span = bytes;
    return 0;
  }
  for (k = 0; k < ndim; k++) {
    int64_t extent;
    if (nl_mulOverflow(shape[k] - 1, strides[k], &extent)
        || nl_addOverflow(extent < 0 ? lo : hi, extent,
                          extent < 0 ? &lo : &hi))
      return 1;
  }
  if (lo < -INT64_MAX || nl_addOverflow(hi, -lo, span))
    return 1;
  *before = -lo;
  return 0;
}

int nl_arrayCheck(const nl_Buffer *buffer, int64_t offset, int dtype,
                  int32_t ndim, const int64_t *shape,
                  const int64_t *strides, uint32_t flags,
                  const char **why) {
  int64_t size, before, span, end;
  int status, overflow;
  if (buffer == NULL)
    return fail(why, "no buffer", NL_EINVAL);
  /* the address of the first element without forming a pointer outside the
     buffer: unsigned arithmetic wraps */
  status = checkForm((uintptr_t)buffer->data + (uintptr_t)offset, dtype,
                     ndim, shape, strides, flags, why);
  if (status != NL_OK)
    return status;
  if (nl_toI64(buffer->size, &size))
    size = INT64_MAX;
  overflow = spanOf(dtype, ndim, shape, strides, &before, &span);
  if (!overflow && span == 0) {                 /* no elements */
    if (offset < 0 || offset > size)
      return fail(why, "the offset lies outside the buffer", NL_EINVAL);
    return fail(why, NULL, NL_OK);
  }
  if (overflow || offset < before
      || nl_addOverflow(offset - before, span, &end) || end > size)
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

/* What nl_arrayFromForeign refuses before it makes the buffer; gives the
   memory the elements cover */
static int checkForeign(const nl_Foreign *f, int64_t *before,
                        int64_t *span, const char **why) {
  int status;
  int32_t k;
  if (f->data == NULL)
    return fail(why, "data is NULL", NL_EINVAL);
  status = checkForm((uintptr_t)f->data, f->dtype, f->ndim, f->shape,
                     f->strides, f->flags, why);
  if (status != NL_OK)
    return status;
  if (spanOf(f->dtype, f->ndim, f->shape, f->strides, before, span))
    return fail(why, "an element lies outside the address space",
                NL_EINVAL);
  if (f->strides != NULL && *span > 0 && !(f->flags & NL_ARRAY_READONLY))
    for (k = 0; k < f->ndim; k++)
      if (f->shape[k] > 1 && f->strides[k] == 0)
        return fail(why, "stride 0 on an axis longer than 1 is allowed "
                    "only for a read-only array", NL_EINVAL);
  return NL_OK;
}

int nl_arrayFromForeign(nl_Array *a, const nl_Foreign *f,
                        const nl_LowMemory *lowMemory, const char **why) {
  int64_t before, span;
  nl_Buffer *b;
  int status = checkForeign(f, &before, &span, why);
  setNoBuffer(a);
  if (status != NL_OK) {
    if (f->release != NULL)
      f->release(f->data, f->ctx);
    return status;
  }
  /* from here on the buffer owns the memory, also if it fails */
  status = nl_bufferFromForeign(f->data, (size_t)before, (size_t)span,
                                (f->flags & NL_ARRAY_READONLY) != 0
                                  ? NL_BUFFER_READONLY : 0u,
                                f->release, f->ctx, lowMemory, &b);
  if (status != NL_OK)
    return fail(why, status == NL_ENOMEM ? "not enough memory"
                : "an element lies outside the address space", status);
  /* the header takes over the only reference */
  fill(a, b, before, f->dtype, f->ndim, f->shape, f->strides, 0);
  return fail(why, NULL, NL_OK);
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
