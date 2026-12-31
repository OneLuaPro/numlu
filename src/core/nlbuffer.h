/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlbuffer.h - the buffers of numlu (task core-buffer; design sections 4
** to 6, #50, #51, #56, #239, #267)
**
** A buffer owns a block of memory and counts its references atomically.
** Every array is a view on one buffer (core-array): views, clones in
** other lanes (__lanesclone), the operand references of a running core
** call and the handles of the C API (retain) each hold one reference, and
** the last nl_bufferRelease frees the memory, in whatever thread it runs.
** Nothing here knows Lua, so it also runs in the keeper states of lanes
** and in threads of a host program without a Lua state.
**
** Two kinds of memory:
** - own memory: one block from nl_alloc, the record of the buffer in its
**   first NL_ALIGN bytes and the data after it, so the data are aligned
**   to NL_ALIGN like every block of nl_alloc;
** - foreign memory of another module (C API, capi-foreign): numlu takes
**   it over with a release callback, which the last reference calls with
**   the data pointer and a context pointer; it may run in any thread and
**   must not touch Lua. The module of the callback, or without a callback
**   the module that contains the data, is pinned (#227).
**
** Accounting: the blocks of own buffers and the records of foreign
** buffers are counted by nl_alloc (nl_memStats, the "live" values of
** numlu.memstats); the foreign memory itself is counted separately
** (nl_bufferForeignStats), never as numlu's own (design section 6).
*/

#ifndef NLBUFFER_H
#define NLBUFFER_H

#include "nlport.h"
#include "nlstatus.h"

/* ---- Flags of a buffer -------------------------------------------------- */
#define NL_BUFFER_READONLY 0x1u   /* the data must not be written: memory
                                     another module marked read-only; every
                                     view on it is read-only (#56) */
#define NL_BUFFER_FOREIGN  0x2u   /* foreign memory, set by
                                     nl_bufferFromForeign */
#define NL_BUFFER_PINNED   0x4u   /* the module of the callback, or of the
                                     data, was pinned (foreign only) */

/* The release callback of foreign memory: gets the data pointer and the
   context pointer given to nl_bufferFromForeign; runs once, in the thread
   that drops the last reference; must not touch Lua */
typedef void (*nl_Release)(void *data, void *ctx);

/* A buffer. The fields other than refs do not change after creation and
   may be read directly; refs changes only through nl_bufferRetain and
   nl_bufferRelease. */
typedef struct nl_Buffer {
  nl_AtomicI64 refs;            /* references; the buffer lives while > 0 */
  char *data;                   /* first byte of the memory */
  size_t size;                  /* bytes: own the size asked for, foreign
                                   the span the caller gave */
  uint32_t flags;               /* NL_BUFFER_* */
  nl_Release release;           /* foreign only, may be NULL */
  void *handed;                 /* foreign only, passed to release: the
                                   pointer the owner gave, which lies
                                   behind data for a view with negative
                                   strides (#240, #267) */
  void *ctx;                    /* foreign only, passed to release */
} nl_Buffer;

/* A new buffer with size bytes of own memory and one reference, which the
   caller owns. With zero != 0 the data are set to 0 bytes, otherwise
   they are undefined. size 0 is allowed (data is then valid, but has no
   bytes to read). lowMemory is passed to nl_alloc (may be NULL).
   Returns NL_OK and stores the buffer in *out, or NL_ENOMEM (also for a
   size that no block can have) and stores NULL. */
int nl_bufferNew(size_t size, int zero, const nl_LowMemory *lowMemory,
                 nl_Buffer **out);

/* A buffer on foreign memory, with one reference, which the caller owns.
   Takes over data on entry (owns): whatever the result, release(data,
   ctx) is called exactly once, at the last reference on success, before
   returning on failure (the caller can no longer clean up after a
   failure, design section 4). The memory of the buffer is the size bytes
   from data - before on; before is 0 unless elements lie below data (a
   view with negative strides, whose element 1 data is). size is counted
   in nl_bufferForeignStats and, by the binding, for the GC trigger.
   flags may contain NL_BUFFER_READONLY only. release may be NULL (static
   memory). Pins the module of release, or without release the module
   that contains data; a module that cannot be pinned (none, or on Linux
   the main program) is no error (#195). lowMemory is passed to nl_alloc
   for the record (may be NULL).
   Returns NL_OK and stores the buffer in *out; NL_EINVAL if data is
   NULL, before is larger than size, size larger than INT64_MAX, the
   bytes reach beyond the address space or flags has another bit;
   NL_ENOMEM if the record cannot be allocated; on failure *out is NULL. */
int nl_bufferFromForeign(void *data, size_t before, size_t size,
                         uint32_t flags, nl_Release release, void *ctx,
                         const nl_LowMemory *lowMemory, nl_Buffer **out);

/* Adds a reference to b (borrows b; the caller owns the new reference).
   b must be alive, i.e. the caller holds a reference already. */
void nl_bufferRetain(nl_Buffer *b);

/* Drops one reference (takes it over). The last one frees the buffer:
   own memory goes back to nl_free, foreign memory to its release
   callback, then its record to nl_free. Returns 1 if this call freed the
   buffer (A:free() reports it, design section 6), otherwise 0; b NULL
   does nothing and returns 0. */
int nl_bufferRelease(nl_Buffer *b);

/* The number of references now; another thread may change it at once,
   so only for tests and assertions */
int64_t nl_bufferRefs(nl_Buffer *b);

/* 1 if the data must not be written */
static inline int nl_bufferReadOnly(const nl_Buffer *b) {
  return (b->flags & NL_BUFFER_READONLY) != 0;
}

/* Counters of the foreign memory in the whole process (all lanes and
   states): the live foreign buffers and the sum of their sizes */
typedef struct nl_ForeignStats {
  int64_t liveBytes;
  int64_t liveBuffers;
} nl_ForeignStats;

void nl_bufferForeignStats(nl_ForeignStats *stats);

#endif /* NLBUFFER_H */
