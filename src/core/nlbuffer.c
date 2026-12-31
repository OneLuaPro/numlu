/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlbuffer.c - buffers with an atomic reference count, own and foreign
** memory (task core-buffer; design sections 4 to 6, #50, #51, #56, #239).
** Tested by test_core_buffer.c, also with threads that drop references
** at the same time.
*/

#include "nlport.h"

#include <assert.h>
#include <string.h>

#include "nlbuffer.h"

/* The record sits in the first NL_ALIGN bytes of an own block, so that
   the data after it keep the alignment of nl_alloc */
_Static_assert(sizeof(nl_Buffer) <= NL_ALIGN,
               "the record of a buffer must fit in NL_ALIGN bytes");

/* The foreign memory of the process; own blocks are counted by nl_alloc */
static nl_AtomicI64 foreignBytes, foreignBuffers;

int nl_bufferNew(size_t size, int zero, const nl_LowMemory *lowMemory,
                 nl_Buffer **out) {
  size_t total;
  nl_Buffer *b;
  *out = NULL;
  if (nl_sizeAddOverflow(size, NL_ALIGN, &total))
    return NL_ENOMEM;
  b = (nl_Buffer *)nl_alloc(total, lowMemory);
  if (b == NULL)
    return NL_ENOMEM;
  nl_atomicInit(&b->refs, 1);
  b->data = (char *)b + NL_ALIGN;
  b->size = size;
  b->flags = 0;
  b->release = NULL;
  b->handed = NULL;
  b->ctx = NULL;
  if (zero && size > 0)
    memset(b->data, 0, size);
  *out = b;
  return NL_OK;
}

int nl_bufferFromForeign(void *data, size_t before, size_t size,
                         uint32_t flags, nl_Release release, void *ctx,
                         const nl_LowMemory *lowMemory, nl_Buffer **out) {
  int64_t bytes;
  nl_Buffer *b;
  int status;
  *out = NULL;
  /* the sums as unsigned numbers, before a pointer outside the memory is
     formed */
  if (data == NULL || nl_toI64(size, &bytes) || before > size
      || before > (uintptr_t)data
      || size - before > UINTPTR_MAX - (uintptr_t)data
      || (flags & ~NL_BUFFER_READONLY) != 0) {
    status = NL_EINVAL;
    goto fail;
  }
  b = (nl_Buffer *)nl_alloc(sizeof *b, lowMemory);
  if (b == NULL) {
    status = NL_ENOMEM;
    goto fail;
  }
  /* nothing below fails: the buffer owns the memory from here on */
  nl_atomicInit(&b->refs, 1);
  b->data = (char *)data - before;
  b->size = size;
  b->flags = flags | NL_BUFFER_FOREIGN;
  b->release = release;
  b->handed = data;
  b->ctx = ctx;
  /* the callback, or the static data of a module loaded only in a lane
     that ends, must stay mapped until the last reference (#227) */
  if (release != NULL ? nl_pinModuleOfFunction((void (*)(void))release)
                      : nl_pinModuleOf(data))
    b->flags |= NL_BUFFER_PINNED;
  nl_atomicFetchAdd(&foreignBytes, bytes);
  nl_atomicFetchAdd(&foreignBuffers, 1);
  *out = b;
  return NL_OK;
fail:
  /* ownership on entry: the caller cannot clean up after a failure */
  if (release != NULL)
    release(data, ctx);
  return status;
}

void nl_bufferRetain(nl_Buffer *b) {
  int64_t before = nl_atomicFetchAdd(&b->refs, 1);
  assert(before > 0);           /* a freed buffer is never retained */
  (void)before;
}

int nl_bufferRelease(nl_Buffer *b) {
  int64_t before;
  if (b == NULL)
    return 0;
  before = nl_atomicFetchAdd(&b->refs, -1);
  assert(before > 0);           /* no reference is dropped twice */
  if (before != 1)
    return 0;
  if (b->flags & NL_BUFFER_FOREIGN) {
    /* size <= INT64_MAX was checked at creation */
    nl_atomicFetchAdd(&foreignBytes, -(int64_t)b->size);
    nl_atomicFetchAdd(&foreignBuffers, -1);
    if (b->release != NULL)
      b->release(b->handed, b->ctx);
    nl_free(b, sizeof *b);
  }
  else
    nl_free(b, b->size + NL_ALIGN);
  return 1;
}

int64_t nl_bufferRefs(nl_Buffer *b) {
  return nl_atomicLoad(&b->refs);
}

void nl_bufferForeignStats(nl_ForeignStats *stats) {
  stats->liveBytes = nl_atomicLoad(&foreignBytes);
  stats->liveBuffers = nl_atomicLoad(&foreignBuffers);
}
