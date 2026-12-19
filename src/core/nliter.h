/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nliter.h - the strided iterator of the elementwise functions (task
** core-iter; design sections 5 and 9, #57, #72, #167, #172, #173, #197,
** #228, #241)
**
** One call writes one output array and reads up to NL_ITER_MAXIN input
** arrays of the same ndim. Broadcasting is strict (section 9): an input
** axis has the output's length or length 1, and an axis of length 1 is
** stretched through stride 0; Lua scalars do not reach the iterator (the
** caller passes them to the kernel through its context). The output is
** never stretched and must be writable (with NL_ITER_NOWRITE it is only
** read, gen-base).
**
** nl_iterInit makes the plan of the walk, as prototyped in val-iter
** (validation/templates/iter.c): axes of length 1 dropped, an axis turned
** round where the output's stride is negative and no input's stride is
** positive, the axes sorted by the output's strides (so a new
** column-major result is written in column order) and neighbouring axes
** merged where every operand steps on evenly; the first axis of the plan
** is the inner run. If an input is read across (its stride along the
** inner axis is larger than along the next one: a transposed view with a
** column-major result), the plan is cut into tiles of NL_ITER_TILE x
** NL_ITER_TILE elements over the first two axes plus the two strips left
** over.
**
** Before that it checks every input against the output for shared bytes
** (nl_iterOverlap, two stages, section 5): an input that shares bytes with
** the output, and is not exactly the same view (in place), is first
** copied into a temporary column-major array, and the walk reads the
** copy. So the result is always the one of reading all inputs before
** writing.
**
** Two walks, both without allocation and without failure:
**   nl_iterRuns    one call of an own kernel per inner run, with the
**                  addresses and the byte strides of every operand
**   nl_iterBlocks  one call per block of contiguous elements, for VML
**                  (section 10): inner runs of at least NL_ITER_RUN
**                  elements in which every operand is contiguous are
**                  passed as they are, everything else is gathered across
**                  runs into buffers of NL_ITER_BUFFER elements per
**                  operand, one tile per buffer; never an I variant (#225)
**
** The iterator knows neither Lua nor MKL nor the dtypes of the kernels:
** it moves elements of the operands' element sizes. Kernels have no
** restrict (G34): in place the output is an input.
**
** An nl_Iter lives on the caller's C stack (about 4 KB). It holds the
** references of its temporary copies and the block buffers until
** nl_iterFree; the operands themselves are borrowed and must stay valid
** until then.
*/

#ifndef NLITER_H
#define NLITER_H

#include "nlport.h"

#include <stddef.h>

#include "nlarray.h"
#include "nlstatus.h"

/* The most inputs of one call (where(M, X, Y) has three) */
#define NL_ITER_MAXIN 3

/* Operands of one call: 0 the output, 1 ... nin the inputs */
#define NL_ITER_MAXOP (NL_ITER_MAXIN + 1)

/* Axes of a plan: tiling adds two to the axes of an array */
#define NL_ITER_MAXAX (NL_MAXDIM + 2)

/* The rule of #228, measured in val-iter: contiguous runs of at least
   NL_ITER_RUN elements go to a block function directly, everything else
   through buffers of NL_ITER_BUFFER elements; tiles of NL_ITER_TILE x
   NL_ITER_TILE where an input is read across (one tile fills a buffer) */
#define NL_ITER_RUN    64
#define NL_ITER_BUFFER 1024
#define NL_ITER_TILE   32

/* The effort bound of the lattice test of nl_iterOverlap: after this
   many steps it stops and reports NL_OVERLAP_ASSUMED */
#define NL_ITER_OVERLAP_STEPS 65536

/* Results of nl_iterOverlap */
#define NL_OVERLAP_NO      0    /* no byte shared */
#define NL_OVERLAP_YES     1    /* at least one byte shared */
#define NL_OVERLAP_ASSUMED 2    /* undecided (the effort bound): counts
                                   as shared */

/* Flags of nl_iterInit */
#define NL_ITER_BLOCKS  0x1u    /* prepare nl_iterBlocks (its buffers) */
#define NL_ITER_NOWRITE 0x2u    /* operand 0 is only read, not written
                                   (equal compares two arrays, gen-base):
                                   it may be read-only, and no input is
                                   copied for sharing bytes with it; not
                                   with NL_ITER_BLOCKS, which writes it */

/* One inner run of an own kernel: n elements; p[op] the address of the
   run's first element of operand op (0 the output), s[op] its stride in
   bytes (0 for a stretched input) */
typedef void (*nl_IterRunFn)(void *ctx, int64_t n, char *const p[],
                             const int64_t s[]);

/* One block of a block function (VML): n contiguous elements per
   operand, 1 <= n; p[op] as above. In a buffer the output must be
   written in full: the iterator scatters all n elements afterwards. */
typedef void (*nl_IterBlockFn)(void *ctx, int64_t n, char *const p[]);

/* A plan: ndim axes, axis 0 the inner run; size elements in all */
typedef struct nl_IterPlan {
  int32_t ndim;
  int64_t size;
  int64_t n[NL_ITER_MAXAX];
  int64_t s[NL_ITER_MAXOP][NL_ITER_MAXAX];
  char *p[NL_ITER_MAXOP];
} nl_IterPlan;

/* The iterator of one call. The fields are read by the tests; callers
   use only the functions below. */
typedef struct nl_Iter {
  int32_t nop;                    /* 1 + the number of inputs */
  int32_t nparts;                 /* 0 (no element), 1, or 2 to 3 with
                                     tiles: the tiles and the strips */
  int32_t tiled;                  /* 1 if cut into tiles */
  uint32_t copied;                /* bit i - 1: input i is read from a
                                     temporary copy */
  int64_t size;                   /* elements of the output */
  int64_t elsize[NL_ITER_MAXOP];  /* bytes per element of each operand */
  nl_IterPlan part[3];
  nl_Buffer *copy[NL_ITER_MAXIN]; /* the buffers of the temporary copies,
                                     one reference each */
  char *buffer;                   /* the block buffers, one block of
                                     nl_alloc; NULL if not needed */
  size_t bufferSize;
  int64_t bufferLen;              /* elements per operand buffer */
  char *buf[NL_ITER_MAXOP];       /* each operand's buffer in it */
} nl_Iter;

/* The shape of the result of an elementwise call on the nin inputs (nin
   >= 1): all of the same ndim, and on every axis the lengths that are
   not 1 equal; the result takes that length, or 1 (an axis of length 0
   meets length 0 or 1, as in NumPy). Writes *ndim and ndim lengths to
   shape (room for NL_MAXDIM). Returns NL_OK; NL_EBROADCAST if the ndims
   or two lengths differ; NL_EINVAL for nin outside 1 ... NL_ITER_MAXIN
   or an input without a buffer (borrows everything). */
int nl_iterBroadcastShape(int nin, const nl_Array *const in[],
                          int32_t *ndim, int64_t *shape);

/* Whether the views a and b share a byte, in two stages (design section
   5, #167, #172, #197): address ranges that do not intersect mean no
   (decided by the addresses alone, so also two foreign buffers on the
   same memory); otherwise, after dropping the axes of length 1 or stride
   0 and turning the axes with negative strides round, each view is padded
   with axes of length 1 for the strides only the other has, and an exact
   lattice test on bytes with the element sizes of both decides (index
   differences first view minus second, on axis k from -(n2_k - 1) to
   n1_k - 1), also for a view with two axes of the same stride; only
   after NL_ITER_OVERLAP_STEPS steps, or for views of more than
   INT64_MAX / 8 bytes, it gives up. A view without elements or without a
   buffer shares nothing.
   Returns NL_OVERLAP_NO, NL_OVERLAP_YES or NL_OVERLAP_ASSUMED (borrows a
   and b). */
int nl_iterOverlap(const nl_Array *a, const nl_Array *b);

/* Makes it the iterator of a call that writes out and reads in[0 ...
   nin-1] (0 <= nin <= NL_ITER_MAXIN). Checks: out and the inputs have a
   buffer, out is writable (unless NL_ITER_NOWRITE), flags only
   NL_ITER_BLOCKS or NL_ITER_NOWRITE, not both (NL_EINVAL); every
   input has out's ndim and on every axis out's length or 1
   (NL_EBROADCAST). Then each input that shares bytes with out
   (nl_iterOverlap) and is not exactly the same view (same address of
   element 1, same element size, out's stride on every axis where out is
   longer than 1) is copied into a new column-major array, and with
   NL_ITER_BLOCKS the block buffers are allocated if the plan needs
   them. With NL_ITER_NOWRITE out is a second operand that is only read:
   it may be read-only (stride 0 included), and no input is copied (both
   are read, so shared bytes do no harm); the walk is nl_iterRuns.
   Every allocation goes through nl_alloc with lowMemory
   (may be NULL) and happens before anything is written; out is not
   touched by this function. Returns NL_OK, NL_EINVAL, NL_EBROADCAST or
   NL_ENOMEM. On failure nothing is held, and nl_iterFree may still be
   called. Borrows out and in: they must stay valid until nl_iterFree. */
int nl_iterInit(nl_Iter *it, const nl_Array *out, int nin,
                const nl_Array *const in[], uint32_t flags,
                const nl_LowMemory *lowMemory);

/* Calls f(ctx, n, p, s) for every inner run of the plan, tile by tile
   where the plan has tiles (borrows it) */
void nl_iterRuns(const nl_Iter *it, nl_IterRunFn f, void *ctx);

/* Calls f(ctx, n, p) on contiguous blocks: directly on inner runs of at
   least NL_ITER_RUN elements where every operand is contiguous and the
   plan has no tiles, otherwise through the buffers (gathered inputs, the
   output scattered after each call). Needs NL_ITER_BLOCKS at
   nl_iterInit: returns NL_EINVAL without calling f if the buffers are
   missing, otherwise NL_OK (borrows it). */
int nl_iterBlocks(const nl_Iter *it, nl_IterBlockFn f, void *ctx);

/* Releases the temporary copies and frees the buffers; it is left empty
   (nparts 0). Safe after a failed nl_iterInit and twice. */
void nl_iterFree(nl_Iter *it);

#endif /* NLITER_H */
