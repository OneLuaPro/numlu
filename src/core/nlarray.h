/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlarray.h - the array header (task core-array; design sections 5 and
** 6, #50, #51, #58, #240, #254)
**
** Every array is a view on one buffer (nlbuffer.h): the header holds one
** reference to the buffer, the byte offset of the element with index 1
** in all axes, the dtype, ndim (1 to NL_MAXDIM), the shape and the
** strides in bytes (signed, multiples of the element size) and flags.
** There is no owner and no special case "owner or view".
**
** The header has no fixed size: shape and strides follow the fixed part,
** so a header takes NL_ARRAY_SIZE(ndim) bytes (64 for a matrix, 544 at
** the limit). The binding puts it into a Lua userdata of exactly that
** size (lanes clones by lua_rawlen); a header on the C stack, as the
** operand copies of a core call (design section 6, rule (1)), lives in an
** nl_ArrayStore, which has room for every ndim.
**
** The functions here know neither Lua nor MKL. They do not allocate the
** header itself, only the buffer of a new array; the caller provides
** memory for NL_ARRAY_SIZE(ndim) bytes. Every header that holds a
** reference is made by nl_arrayNew, nl_arrayView, nl_arrayFromForeign or
** nl_arrayClone, which check what they are given; nothing fills an
** nl_Array by hand (G71). A new array can be turned into row order with
** nl_arrayRowOrder (#263).
**
** The state "no buffer" (buffer NULL) is the state after nl_arrayRelease
** (A:free(), __close, __gc) and after a failed nl_arrayNew or
** nl_arrayView: every later use gets a clear error from the binding, and
** nl_arrayRelease and nl_arrayClone do nothing harmful with it.
*/

#ifndef NLARRAY_H
#define NLARRAY_H

#include "nlport.h"

#include <stddef.h>

#include "nlbuffer.h"
#include "nldtype.h"
#include "nlstatus.h"

/* The upper limit of ndim (design section 6, #51; NumPy allows 64). Only
   internal: numlu.h has no limit, shape and strides go through pointers
   (design section 4, #91). */
#define NL_MAXDIM 32

/* ---- Flags of an array -------------------------------------------------- */
#define NL_ARRAY_READONLY 0x1u    /* the view must not be written: asked
                                     for (A:readonly()), set on a buffer
                                     with NL_BUFFER_READONLY, or an axis
                                     longer than 1 has stride 0 (design
                                     section 5) */
#define NL_ARRAY_RECEIVED 0x2u    /* only for the binding: the header was
                                     cloned for another Lua state
                                     (__lanesclone), whose counter has
                                     not been charged with the buffer yet
                                     (design section 6, #201, #254); set
                                     only with a buffer, cleared by
                                     nl_arrayRelease; never in the flags
                                     of the C API, and nl_arrayCheck
                                     refuses it */

/* An array header. shape is dims[0 ... ndim-1], strides dims[ndim ...
   2 ndim - 1]; read them through nl_arrayShape and nl_arrayStrides. */
typedef struct nl_Array {
  nl_Buffer *buffer;              /* one reference; NULL: no buffer */
  int64_t offset;                 /* bytes from buffer->data to the
                                     element with index 1 in all axes */
  int32_t dtype;                  /* NL_BOOL ... NL_COMPLEX128 */
  int32_t ndim;                   /* 1 ... NL_MAXDIM; no 0-D arrays */
  uint32_t flags;                 /* NL_ARRAY_* */
  int64_t dims[];                 /* shape, then strides */
} nl_Array;

/* The bytes of a header with ndim axes */
#define NL_ARRAY_SIZE(ndim) \
  (offsetof(nl_Array, dims) + 2 * (size_t)(ndim) * sizeof(int64_t))

/* Room for a header with any ndim, e.g. on the C stack: use .a */
typedef union nl_ArrayStore {
  nl_Array a;
  unsigned char bytes[NL_ARRAY_SIZE(NL_MAXDIM)];
} nl_ArrayStore;

static inline const int64_t *nl_arrayShape(const nl_Array *a) {
  return a->dims;
}

static inline const int64_t *nl_arrayStrides(const nl_Array *a) {
  return a->dims + a->ndim;
}

/* The address of the element with index 1 in all axes, or NULL without a
   buffer */
static inline char *nl_arrayData(const nl_Array *a) {
  return a->buffer != NULL ? a->buffer->data + a->offset : NULL;
}

/* 1 if the view must not be written */
static inline int nl_arrayReadOnly(const nl_Array *a) {
  return (a->flags & NL_ARRAY_READONLY) != 0;
}

/* Checks a shape for an array of elements of elsize bytes (elsize >= 1):
   ndim 1 ... NL_MAXDIM, no negative length, and elsize times the product
   of the lengths, each counted as at least 1, fits in int64_t (so the
   column-major strides fit, also with an axis of length 0, as in NumPy).
   Stores the number of elements in *count and their bytes in *bytes
   (either may be NULL). Returns NL_OK or NL_ESHAPE (borrows shape). */
int nl_arrayCheckShape(int32_t ndim, const int64_t *shape, int64_t elsize,
                       int64_t *count, int64_t *bytes);

/* The column-major contiguous strides of a checked shape: elsize, then
   each times the length before it, a length 0 counted as 1 (borrows
   shape, writes ndim values to strides) */
void nl_arrayFortranStrides(int32_t ndim, const int64_t *shape,
                            int64_t elsize, int64_t *strides);

/* Checks a view on buffer without making it: buffer not NULL; dtype a
   dtype code (NL_EINVAL); the shape by nl_arrayCheckShape (NL_ESHAPE);
   flags only NL_ARRAY_READONLY; every stride a multiple of the element
   size; the element with index 1 aligned for the dtype (alignment of the
   base type, design section 4); every byte of every element inside
   [buffer->data, buffer->data + buffer->size), and for an array without
   elements 0 <= offset <= size (NL_EINVAL). strides NULL means
   column-major contiguous. Stores a short English reason for a failure
   in *why, NULL on success (a constant string; why may be NULL). Returns
   NL_OK, NL_EINVAL or NL_ESHAPE (borrows everything). */
int nl_arrayCheck(const nl_Buffer *buffer, int64_t offset, int dtype,
                  int32_t ndim, const int64_t *shape,
                  const int64_t *strides, uint32_t flags, const char **why);

/* Makes *a a view on buffer after nl_arrayCheck and takes a reference to
   buffer (borrows buffer: the caller keeps its own reference). The view
   is read-only if flags asks for it, if the buffer is read-only, or if an
   axis longer than 1 has stride 0. a must hold no reference and have
   room for NL_ARRAY_SIZE(ndim) bytes; shape and strides must not point
   into *a. On failure *a has no buffer (and ndim 0) and nothing is
   retained. Returns the code of nl_arrayCheck. */
int nl_arrayView(nl_Array *a, nl_Buffer *buffer, int64_t offset, int dtype,
                 int32_t ndim, const int64_t *shape,
                 const int64_t *strides, uint32_t flags);

/* Makes *a a new column-major contiguous array of dtype and shape on a
   new buffer of own memory, which only *a references; with zero != 0 the
   elements are 0 bytes, otherwise undefined. a must hold no reference
   and have room for NL_ARRAY_SIZE(ndim) bytes. lowMemory is passed to
   nl_alloc (may be NULL). Returns NL_OK; NL_EINVAL for a code that is no
   dtype, NL_ESHAPE by nl_arrayCheckShape, NL_ENOMEM if the buffer cannot
   be allocated; on failure *a has no buffer (and ndim 0). */
int nl_arrayNew(nl_Array *a, int dtype, int32_t ndim, const int64_t *shape,
                int zero, const nl_LowMemory *lowMemory);

/* Foreign memory and the array on it, as the C API entry fromForeign gets
   them (design section 4, #56, #267) */
typedef struct nl_Foreign {
  void *data;                     /* the element with index 1 in all
                                     axes */
  int32_t dtype;
  int32_t ndim;
  const int64_t *shape;
  const int64_t *strides;         /* bytes; NULL: column-major */
  uint32_t flags;                 /* NL_ARRAY_READONLY or 0 */
  nl_Release release;             /* release(data, ctx); may be NULL */
  void *ctx;
} nl_Foreign;

/* Makes *a an array on the foreign memory f, on a new buffer that only *a
   references. Takes over f->data on entry (owns): f->release is called
   exactly once, by the last reference on success, before returning on
   failure; nothing of f is read after that call. The buffer spans the
   bytes from the lowest to the highest element (none for an array without
   elements). Checks f as nl_arrayCheck does (nothing is allocated for a
   refused one); besides, data must not be NULL, also without elements,
   and stride 0 on an axis longer than 1 needs NL_ARRAY_READONLY if there
   are elements: one of them would be visible several times. The flag
   goes to the buffer, so every view of it is read-only. a must hold no
   reference and have room for NL_ARRAY_SIZE(f->ndim) bytes. lowMemory is
   passed to nl_alloc for the record of the buffer (may be NULL). Returns
   NL_OK, NL_EINVAL, NL_ESHAPE or NL_ENOMEM; on failure *a has no buffer
   (and ndim 0) and *why holds the reason, as in nl_arrayCheck (borrows
   f, shape and strides). */
int nl_arrayFromForeign(nl_Array *a, const nl_Foreign *f,
                        const nl_LowMemory *lowMemory, const char **why);

/* Gives the array a, just made by nl_arrayNew, the strides of row order
   (A:copy{order = "C"}): the last axis runs fastest, its stride is the
   element size, every other stride that of the axis behind it times its
   length, a length 0 counted as 1. Shape, buffer and flags stay. Only
   before the first element is written and before anybody else reads the
   header; elements set to zero stay zero. */
void nl_arrayRowOrder(nl_Array *a);

/* Copies the header src into dst and takes a reference to its buffer, if
   it has one (__lanesclone; the operand copies of a core call; the
   handle of retain, lnlcapi.c). dst must hold no reference and have room for
   NL_ARRAY_SIZE(src->ndim) bytes; borrows src. */
void nl_arrayClone(nl_Array *dst, const nl_Array *src);

/* Gives up the reference of a, if it has one, and leaves it without a
   buffer; the rest of the header stays, except NL_ARRAY_RECEIVED, which
   is cleared (nothing is left to charge). Returns 1 if this call freed the
   buffer (A:free() reports it), otherwise 0. */
int nl_arrayRelease(nl_Array *a);

/* The number of elements (0 if an axis has length 0) */
int64_t nl_arrayCount(const nl_Array *a);

/* 1 if the elements lie contiguous in column order (A:isfortran()), or
   (nl_arrayIsContiguous) in column or row order (A:iscontiguous()).
   Axes of length 1 do not count, an array without elements is
   contiguous, as in NumPy. */
int nl_arrayIsFortran(const nl_Array *a);
int nl_arrayIsContiguous(const nl_Array *a);

#endif /* NLARRAY_H */
