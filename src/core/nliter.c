/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nliter.c - the strided iterator: strict broadcasting, the overlap test
** of two views, temporary copies, the plan of the walk with tiles, and
** the walks per inner run and per contiguous block (task core-iter;
** design sections 5 and 9, #167, #197, #228, #241). The loop structure is
** the one measured in val-iter (#228). Tested by test_core_iter.c against
** an enumeration of every element and byte and by validation/val_iter.c
** with VML and floating-point kernels.
**
** Addresses inside a walk are kept as byte offsets (int64_t) from the
** first element of each operand; a pointer is formed only for an element
** that exists, never one step beyond the last.
*/

#include "nlport.h"

#include <string.h>

#include "nliter.h"

_Static_assert(NL_ITER_BUFFER == NL_ITER_TILE * NL_ITER_TILE,
               "one tile fills one buffer");
_Static_assert(NL_ITER_MAXIN == 3,
               "nl_iterInit has one nl_ArrayStore per input");

static int64_t absI64(int64_t v) {
  return v < 0 ? -v : v;          /* strides are never INT64_MIN */
}

static int64_t elsizeOf(const nl_Array *a) {
  return (int64_t)nl_dtype(a->dtype)->size;
}

/* ---- Broadcasting ------------------------------------------------------- */

int nl_iterBroadcastShape(int nin, const nl_Array *const in[],
                          int32_t *ndim, int64_t *shape) {
  int64_t result[NL_MAXDIM];
  int32_t k, nd;
  int i;
  if (nin < 1 || nin > NL_ITER_MAXIN)
    return NL_EINVAL;
  for (i = 0; i < nin; i++)
    if (in[i] == NULL || in[i]->buffer == NULL)
      return NL_EINVAL;
  nd = in[0]->ndim;
  for (i = 1; i < nin; i++)
    if (in[i]->ndim != nd)
      return NL_EBROADCAST;
  for (k = 0; k < nd; k++) {
    int64_t len = 1;
    for (i = 0; i < nin; i++) {
      int64_t n = nl_arrayShape(in[i])[k];
      if (n == 1)
        continue;
      if (len == 1)
        len = n;
      else if (len != n)
        return NL_EBROADCAST;
    }
    result[k] = len;
  }
  *ndim = nd;
  memcpy(shape, result, (size_t)nd * sizeof(int64_t));
  return NL_OK;
}

/* ---- Overlap ------------------------------------------------------------
** A view as a lattice: the lowest address, the axes longer than 1 with a
** stride other than 0, turned to positive strides and sorted by them
** (the set of addresses stays the same), and the bytes from the lowest
** address to the end of the highest element.
*/

typedef struct Lattice {
  uintptr_t lo;
  int64_t span;
  int64_t elsize;
  int32_t nax;
  int64_t s[NL_MAXDIM];
  int64_t n[NL_MAXDIM];
} Lattice;

/* Fills v from a; returns 0 if a has no element or no buffer */
static int lattice(const nl_Array *a, Lattice *v) {
  const int64_t *shape = nl_arrayShape(a), *strides = nl_arrayStrides(a);
  int32_t k, j;
  if (a->buffer == NULL || nl_arrayCount(a) == 0)
    return 0;
  v->lo = (uintptr_t)nl_arrayData(a);
  v->elsize = elsizeOf(a);
  v->span = v->elsize;
  v->nax = 0;
  for (k = 0; k < a->ndim; k++) {
    int64_t n = shape[k], s = strides[k];
    if (n == 1 || s == 0)
      continue;
    if (s < 0) {
      /* the address of the last element of the axis is the new start;
         the extents fit, the view lies inside its buffer */
      v->lo -= (uintptr_t)((n - 1) * -s);
      s = -s;
    }
    v->span += (n - 1) * s;
    /* insertion by stride, ascending */
    for (j = v->nax; j > 0 && v->s[j - 1] > s; j--) {
      v->s[j] = v->s[j - 1];
      v->n[j] = v->n[j - 1];
    }
    v->s[j] = s;
    v->n[j] = n;
    v->nax++;
  }
  return 1;
}

/* The padded pair: the strides of both views merged, each with its
   length in both views (1 where a view lacks it; a stride that a view has
   twice, which only foreign strides can do, pairs with the other view's
   axes of that stride one by one, and the sums stay the same), and the
   bounds of the sums over the axes below each axis */
typedef struct Pair {
  int32_t m;
  int64_t S[2 * NL_MAXDIM];
  int64_t n1[2 * NL_MAXDIM];
  int64_t n2[2 * NL_MAXDIM];
  int64_t minLow[2 * NL_MAXDIM];
  int64_t maxLow[2 * NL_MAXDIM];
} Pair;

/* floor(a / b) and ceil(a / b) for b > 0 */
static int64_t floorDiv(int64_t a, int64_t b) {
  int64_t q = a / b;
  return (a % b != 0 && a < 0) ? q - 1 : q;
}

static int64_t ceilDiv(int64_t a, int64_t b) {
  int64_t q = a / b;
  return (a % b != 0 && a > 0) ? q + 1 : q;
}

/* Is there an index difference u_k in -(n2_k - 1) ... n1_k - 1 for the
   axes 0 ... j with A <= sum u_k S_k <= B? Exhaustive from the largest
   stride down, each axis limited to the values that the axes below can
   still reach; *steps counts the values tried above axis 0. */
static int search(const Pair *c, int32_t j, int64_t A, int64_t B,
                  int64_t *steps) {
  int64_t lo = ceilDiv(A - c->maxLow[j], c->S[j]);
  int64_t hi = floorDiv(B - c->minLow[j], c->S[j]);
  int64_t u;
  if (lo < -(c->n2[j] - 1))
    lo = -(c->n2[j] - 1);
  if (hi > c->n1[j] - 1)
    hi = c->n1[j] - 1;
  if (lo > hi)
    return NL_OVERLAP_NO;
  if (j == 0)
    return NL_OVERLAP_YES;
  for (u = lo; u <= hi; u++) {
    int r;
    if (++*steps > NL_ITER_OVERLAP_STEPS)
      return NL_OVERLAP_ASSUMED;
    r = search(c, j - 1, A - u * c->S[j], B - u * c->S[j], steps);
    if (r != NL_OVERLAP_NO)
      return r;
  }
  return NL_OVERLAP_NO;
}

int nl_iterOverlap(const nl_Array *a, const nl_Array *b) {
  Lattice v1, v2;
  Pair c;
  int64_t d, steps = 0;
  int32_t i = 0, j = 0, k;
  if (!lattice(a, &v1) || !lattice(b, &v2))
    return NL_OVERLAP_NO;
  /* stage 1: the address ranges, also of different buffers */
  if (v1.lo >= v2.lo + (uintptr_t)v2.span
      || v2.lo >= v1.lo + (uintptr_t)v1.span)
    return NL_OVERLAP_NO;
  /* stage 2: the lattice test. Sizes near the limit of int64_t are not
     decided; below INT64_MAX / 8 no sum of the search can overflow. */
  if (v1.span > INT64_MAX / 8 || v2.span > INT64_MAX / 8)
    return NL_OVERLAP_ASSUMED;
  d = v2.lo >= v1.lo ? (int64_t)(v2.lo - v1.lo) : -(int64_t)(v1.lo - v2.lo);
  /* pad: merge the two sorted stride lists */
  c.m = 0;
  while (i < v1.nax || j < v2.nax) {
    int32_t m = c.m++;
    if (j >= v2.nax || (i < v1.nax && v1.s[i] < v2.s[j])) {
      c.S[m] = v1.s[i];
      c.n1[m] = v1.n[i++];
      c.n2[m] = 1;
    } else if (i >= v1.nax || v2.s[j] < v1.s[i]) {
      c.S[m] = v2.s[j];
      c.n1[m] = 1;
      c.n2[m] = v2.n[j++];
    } else {
      c.S[m] = v1.s[i];
      c.n1[m] = v1.n[i++];
      c.n2[m] = v2.n[j++];
    }
  }
  /* a byte of element i of the first view lies in element j of the
     second exactly when -e1 < x_i - y_j < e2, where x_i - y_j =
     sum u_k S_k - d */
  if (c.m == 0)
    return (d - v1.elsize < 0 && 0 < d + v2.elsize) ? NL_OVERLAP_YES
                                                    : NL_OVERLAP_NO;
  c.minLow[0] = 0;
  c.maxLow[0] = 0;
  for (k = 1; k < c.m; k++) {
    c.minLow[k] = c.minLow[k - 1] - (c.n2[k - 1] - 1) * c.S[k - 1];
    c.maxLow[k] = c.maxLow[k - 1] + (c.n1[k - 1] - 1) * c.S[k - 1];
  }
  return search(&c, c.m - 1, d - v1.elsize + 1, d + v2.elsize - 1, &steps);
}

/* ---- The plan ----------------------------------------------------------- */

/* Exactly the same view as out (in place): the same element 1, the same
   element size, out's stride wherever out is longer than 1 */
static int sameView(const nl_Array *out, const nl_Array *in) {
  const int64_t *no = nl_arrayShape(out), *so = nl_arrayStrides(out);
  const int64_t *ni = nl_arrayShape(in), *si = nl_arrayStrides(in);
  int32_t k;
  if (nl_arrayData(out) != nl_arrayData(in)
      || elsizeOf(out) != elsizeOf(in))
    return 0;
  for (k = 0; k < out->ndim; k++)
    if (no[k] > 1 && (ni[k] != no[k] || si[k] != so[k]))
      return 0;
  return 1;
}

/* The plan of v[0] (written) and v[1 ... nop-1] (read, stretched where
   their length is 1 and v[0]'s is not) */
static void planMake(nl_IterPlan *pl, int nop, const nl_Array *const v[],
                     const int64_t *elsize) {
  const int64_t *shape = nl_arrayShape(v[0]);
  int32_t k, j;
  int op;
  pl->ndim = 0;
  pl->size = nl_arrayCount(v[0]);
  for (op = 0; op < nop; op++)
    pl->p[op] = nl_arrayData(v[op]);
  for (k = 0; k < v[0]->ndim; k++) {
    if (shape[k] == 1)
      continue;
    pl->n[pl->ndim] = shape[k];
    for (op = 0; op < nop; op++)
      pl->s[op][pl->ndim] = nl_arrayShape(v[op])[k] == 1
                              ? 0 : nl_arrayStrides(v[op])[k];
    pl->ndim++;
  }
  /* turn round: an elementwise call does not care about the order */
  for (k = 0; k < pl->ndim; k++) {
    int turn = pl->s[0][k] < 0;
    for (op = 1; op < nop; op++)
      if (pl->s[op][k] > 0)
        turn = 0;
    if (!turn)
      continue;
    for (op = 0; op < nop; op++) {
      pl->p[op] += (pl->n[k] - 1) * pl->s[op][k];
      pl->s[op][k] = -pl->s[op][k];
    }
  }
  /* sort by the output's strides (insertion sort, stable) */
  for (k = 1; k < pl->ndim; k++)
    for (j = k; j > 0; j--) {
      int64_t t;
      if (absI64(pl->s[0][j - 1]) <= absI64(pl->s[0][j]))
        break;
      t = pl->n[j];
      pl->n[j] = pl->n[j - 1];
      pl->n[j - 1] = t;
      for (op = 0; op < nop; op++) {
        t = pl->s[op][j];
        pl->s[op][j] = pl->s[op][j - 1];
        pl->s[op][j - 1] = t;
      }
    }
  /* merge where every operand steps on evenly */
  if (pl->ndim > 1) {
    int32_t m = 0;
    for (k = 1; k < pl->ndim; k++) {
      int even = 1;
      for (op = 0; op < nop; op++)
        if (pl->s[op][k] != pl->s[op][m] * pl->n[m])
          even = 0;
      if (even)
        pl->n[m] *= pl->n[k];
      else {
        m++;
        pl->n[m] = pl->n[k];
        for (op = 0; op < nop; op++)
          pl->s[op][m] = pl->s[op][k];
      }
    }
    pl->ndim = m + 1;
  }
  /* no axis left: one element */
  if (pl->ndim == 0) {
    pl->ndim = 1;
    pl->n[0] = 1;
    for (op = 0; op < nop; op++)
      pl->s[op][0] = elsize[op];
  }
}

/* 1 if an input steps more slowly along the inner axis than along axis 1,
   so that the inner runs read it across */
static int planAcross(const nl_IterPlan *pl, int nop) {
  int op;
  if (pl->ndim < 2)
    return 0;
  for (op = 1; op < nop; op++)
    if (pl->s[op][1] != 0 && absI64(pl->s[op][1]) < absI64(pl->s[op][0]))
      return 1;
  return 0;
}

/* Tiles of T x T elements over axes 0 and 1: the tiles (axes T, T, tiles
   along 0, tiles along 1, the rest) and the strips left over. Returns the
   number of plans, 1 (the plan itself) if no whole tile fits. */
static int32_t planTile(const nl_IterPlan *pl, int nop, int64_t T,
                        nl_IterPlan out[3]) {
  int64_t n0 = pl->n[0], n1 = pl->n[1], q0 = n0 / T * T, q1 = n1 / T * T;
  int32_t cnt = 0, k;
  int op;
  if (pl->ndim < 2 || pl->ndim + 2 > NL_ITER_MAXAX || q0 == 0 || q1 == 0) {
    out[0] = *pl;
    return 1;
  }
  out[cnt] = *pl;
  out[cnt].ndim = pl->ndim + 2;
  out[cnt].size = pl->size / (n0 * n1) * q0 * q1;
  out[cnt].n[0] = T;
  out[cnt].n[1] = T;
  out[cnt].n[2] = q0 / T;
  out[cnt].n[3] = q1 / T;
  for (op = 0; op < nop; op++) {
    out[cnt].s[op][0] = pl->s[op][0];
    out[cnt].s[op][1] = pl->s[op][1];
    out[cnt].s[op][2] = T * pl->s[op][0];
    out[cnt].s[op][3] = T * pl->s[op][1];
  }
  for (k = 2; k < pl->ndim; k++) {
    out[cnt].n[k + 2] = pl->n[k];
    for (op = 0; op < nop; op++)
      out[cnt].s[op][k + 2] = pl->s[op][k];
  }
  cnt++;
  /* rows q0 + 1 ... n0 of every column */
  if (n0 > q0) {
    out[cnt] = *pl;
    out[cnt].n[0] = n0 - q0;
    out[cnt].size = pl->size / n0 * (n0 - q0);
    for (op = 0; op < nop; op++)
      out[cnt].p[op] += q0 * pl->s[op][0];
    cnt++;
  }
  /* rows 1 ... q0 of the columns q1 + 1 ... n1 */
  if (n1 > q1) {
    out[cnt] = *pl;
    out[cnt].n[0] = q0;
    out[cnt].n[1] = n1 - q1;
    out[cnt].size = pl->size / (n0 * n1) * q0 * (n1 - q1);
    for (op = 0; op < nop; op++)
      out[cnt].p[op] += q1 * pl->s[op][1];
    cnt++;
  }
  return cnt;
}

/* The plan of the operands, cut into tiles where an input is read
   across */
static void planParts(nl_Iter *it, const nl_Array *const v[]) {
  nl_IterPlan pl;
  planMake(&pl, it->nop, v, it->elsize);
  it->size = pl.size;
  if (pl.size == 0) {
    it->nparts = 0;
    it->tiled = 0;
    return;
  }
  if (planAcross(&pl, it->nop)) {
    it->nparts = planTile(&pl, it->nop, NL_ITER_TILE, it->part);
    it->tiled = it->nparts > 1 || it->part[0].ndim != pl.ndim;
  } else {
    it->part[0] = pl;
    it->nparts = 1;
    it->tiled = 0;
  }
}

/* ---- Walks -------------------------------------------------------------- */

/* Calls rf(ctx, n, p, s) or, if rf is NULL, bf(ctx, n, p) for every inner
   run of the plan */
static void eachRun(const nl_IterPlan *pl, int nop, nl_IterRunFn rf,
                    nl_IterBlockFn bf, void *ctx) {
  int64_t idx[NL_ITER_MAXAX] = {0}, off[NL_ITER_MAXOP] = {0};
  int64_t s0[NL_ITER_MAXOP];
  char *p[NL_ITER_MAXOP];
  int32_t k;
  int op;
  if (pl->size == 0)
    return;
  for (op = 0; op < nop; op++)
    s0[op] = pl->s[op][0];
  for (;;) {
    for (op = 0; op < nop; op++)
      p[op] = pl->p[op] + off[op];
    if (rf != NULL)
      rf(ctx, pl->n[0], p, s0);
    else
      bf(ctx, pl->n[0], p);
    for (k = 1; k < pl->ndim; k++) {
      if (++idx[k] < pl->n[k]) {
        for (op = 0; op < nop; op++)
          off[op] += pl->s[op][k];
        break;
      }
      for (op = 0; op < nop; op++)
        off[op] -= (pl->n[k] - 1) * pl->s[op][k];
      idx[k] = 0;
    }
    if (k >= pl->ndim)
      return;
  }
}

void nl_iterRuns(const nl_Iter *it, nl_IterRunFn f, void *ctx) {
  int32_t i;
  for (i = 0; i < it->nparts; i++)
    eachRun(&it->part[i], it->nop, f, NULL, ctx);
}

/* The position of the buffered walk: the index in the inner run, the
   indices of the outer axes, and each operand's offset of the run's
   first element */
typedef struct Cursor {
  int64_t idx[NL_ITER_MAXAX];
  int64_t base[NL_ITER_MAXOP];
} Cursor;

/* Moves the cursor m elements on; whole runs along axis 1 in one step */
static void cursorAdvance(const nl_IterPlan *pl, int nop, Cursor *c,
                          int64_t m) {
  while (m > 0) {
    int64_t left = pl->n[0] - c->idx[0], q = 1;
    int32_t k;
    int op;
    if (m < left) {
      c->idx[0] += m;
      return;
    }
    m -= left;
    c->idx[0] = 0;
    if (pl->ndim > 1) {
      int64_t whole = m / pl->n[0], more = pl->n[1] - c->idx[1] - 1;
      if (whole > more)
        whole = more;
      q += whole;
      m -= whole * pl->n[0];
    }
    for (k = 1; k < pl->ndim; k++) {
      int64_t step = k == 1 ? q : 1;
      if ((c->idx[k] += step) < pl->n[k]) {
        for (op = 0; op < nop; op++)
          c->base[op] += step * pl->s[op][k];
        break;
      }
      /* back to index 0 of this axis, on to the next one */
      for (op = 0; op < nop; op++)
        c->base[op] -= (c->idx[k] - step) * pl->s[op][k];
      c->idx[k] = 0;
    }
  }
}

/* Copies runs x len elements of es bytes between the buffer b and the
   elements q + j * s1 + i * s (toBuf: into the buffer) */
#define NL_COPY_RUNS(ES)                                                  \
  for (j = 0; j < runs; j++)                                              \
    for (i = 0; i < len; i++, b += (ES)) {                                \
      char *e = q + j * s1 + i * s;                                       \
      if (toBuf)                                                          \
        memcpy(b, e, (ES));                                               \
      else                                                                \
        memcpy(e, b, (ES));                                               \
    }

static void copyRuns(char *b, char *q, int64_t len, int64_t s,
                     int64_t runs, int64_t s1, int64_t es, int toBuf) {
  int64_t i, j;
  switch (es) {
  case 1:
    NL_COPY_RUNS(1)
    break;
  case 2:
    NL_COPY_RUNS(2)
    break;
  case 4:
    NL_COPY_RUNS(4)
    break;
  case 8:
    NL_COPY_RUNS(8)
    break;
  case 16:
    NL_COPY_RUNS(16)
    break;
  default:
    NL_COPY_RUNS((size_t)es)
    break;
  }
}

/* Copies m elements of operand op from the cursor's position on between
   its buffer and its view (the cursor does not move): the rest of a run,
   then whole runs along axis 1 in one loop */
static void cursorCopy(const nl_IterPlan *pl, int nop, const Cursor *c0,
                       int64_t m, int op, char *buf, int64_t es,
                       int toBuf) {
  Cursor c = *c0;
  while (m > 0) {
    int64_t len = pl->n[0] - c.idx[0], runs = 1;
    char *q;
    if (len > m)
      len = m;
    else if (c.idx[0] == 0 && pl->ndim > 1) {
      runs = m / len;
      if (runs > pl->n[1] - c.idx[1])
        runs = pl->n[1] - c.idx[1];
    }
    q = pl->p[op] + c.base[op] + c.idx[0] * pl->s[op][0];
    if (runs == 1 && pl->s[op][0] == es) {
      if (toBuf)
        memcpy(buf, q, (size_t)(len * es));
      else
        memcpy(q, buf, (size_t)(len * es));
    } else
      copyRuns(buf, q, len, pl->s[op][0], runs,
               runs > 1 ? pl->s[op][1] : 0, es, toBuf);
    buf += len * runs * es;
    m -= len * runs;
    cursorAdvance(pl, nop, &c, len * runs);
  }
}

/* One part through the buffers, NL_ITER_BUFFER elements per call */
static void buffered(const nl_Iter *it, const nl_IterPlan *pl,
                     nl_IterBlockFn f, void *ctx) {
  int64_t done = 0;
  Cursor c;
  int op;
  memset(&c, 0, sizeof c);
  while (done < pl->size) {
    int64_t m = pl->size - done;
    if (m > it->bufferLen)
      m = it->bufferLen;
    for (op = 1; op < it->nop; op++)
      cursorCopy(pl, it->nop, &c, m, op, it->buf[op], it->elsize[op], 1);
    f(ctx, m, it->buf);
    cursorCopy(pl, it->nop, &c, m, 0, it->buf[0], it->elsize[0], 0);
    cursorAdvance(pl, it->nop, &c, m);
    done += m;
  }
}

/* 1 if nl_iterBlocks passes the inner runs as they are */
static int blocksDirect(const nl_Iter *it) {
  int op;
  if (it->nparts != 1 || it->tiled || it->part[0].n[0] < NL_ITER_RUN)
    return 0;
  for (op = 0; op < it->nop; op++)
    if (it->part[0].s[op][0] != it->elsize[op])
      return 0;
  return 1;
}

int nl_iterBlocks(const nl_Iter *it, nl_IterBlockFn f, void *ctx) {
  int32_t i;
  if (it->nparts == 0)
    return NL_OK;
  if (blocksDirect(it)) {
    eachRun(&it->part[0], it->nop, NULL, f, ctx);
    return NL_OK;
  }
  if (it->buffer == NULL)
    return NL_EINVAL;
  for (i = 0; i < it->nparts; i++)
    buffered(it, &it->part[i], f, ctx);
  return NL_OK;
}

/* ---- Init and free ------------------------------------------------------ */

/* A run of the copy into a temporary array: ctx points at the element
   size */
static void copyRun(void *ctx, int64_t n, char *const p[],
                    const int64_t s[]) {
  int64_t es = *(const int64_t *)ctx, i;
  if (s[0] == es && s[1] == es)
    memcpy(p[0], p[1], (size_t)(n * es));
  else if (s[0] == es)
    copyRuns(p[0], p[1], n, s[1], 1, 0, es, 1);
  else
    for (i = 0; i < n; i++)
      memcpy(p[0] + i * s[0], p[1] + i * s[1], (size_t)es);
}

/* Copies src into the new column-major array dst of its shape */
static void copyInto(const nl_Array *dst, const nl_Array *src) {
  nl_Iter c;
  const nl_Array *v[2];
  int64_t es = elsizeOf(src);
  int32_t i;
  v[0] = dst;
  v[1] = src;
  c.nop = 2;
  c.elsize[0] = es;
  c.elsize[1] = es;
  planParts(&c, v);
  for (i = 0; i < c.nparts; i++)
    eachRun(&c.part[i], 2, copyRun, NULL, &es);
}

static void setEmpty(nl_Iter *it) {
  int op;
  it->nop = 0;
  it->nparts = 0;
  it->tiled = 0;
  it->copied = 0;
  it->size = 0;
  it->buffer = NULL;
  it->bufferSize = 0;
  it->bufferLen = 0;
  for (op = 0; op < NL_ITER_MAXOP; op++)
    it->buf[op] = NULL;
  for (op = 0; op < NL_ITER_MAXIN; op++)
    it->copy[op] = NULL;
}

int nl_iterInit(nl_Iter *it, const nl_Array *out, int nin,
                const nl_Array *const in[], uint32_t flags,
                const nl_LowMemory *lowMemory) {
  const nl_Array *v[NL_ITER_MAXOP];
  /* the headers of the copies (an array of nl_ArrayStore is not valid
     C: a structure with a flexible array member cannot be an element) */
  nl_ArrayStore tmp0, tmp1, tmp2;
  nl_Array *tmp[NL_ITER_MAXIN];
  int status = NL_OK;
  int32_t k;
  int i;
  tmp[0] = &tmp0.a;
  tmp[1] = &tmp1.a;
  tmp[2] = &tmp2.a;
  setEmpty(it);
  if (out == NULL || out->buffer == NULL
      || (nl_arrayReadOnly(out) && (flags & NL_ITER_NOWRITE) == 0)
      || nin < 0 || nin > NL_ITER_MAXIN
      || (flags & ~(NL_ITER_BLOCKS | NL_ITER_NOWRITE)) != 0
      || flags == (NL_ITER_BLOCKS | NL_ITER_NOWRITE))
    return NL_EINVAL;
  for (i = 0; i < nin; i++)
    if (in[i] == NULL || in[i]->buffer == NULL)
      return NL_EINVAL;
  for (i = 0; i < nin; i++) {
    if (in[i]->ndim != out->ndim)
      return NL_EBROADCAST;
    for (k = 0; k < out->ndim; k++) {
      int64_t n = nl_arrayShape(in[i])[k];
      if (n != 1 && n != nl_arrayShape(out)[k])
        return NL_EBROADCAST;
    }
  }
  it->nop = nin + 1;
  v[0] = out;
  it->elsize[0] = elsizeOf(out);
  /* temporary copies of the inputs that share bytes with out */
  for (i = 0; i < nin; i++) {
    nl_Array *t = tmp[i];
    v[i + 1] = in[i];
    it->elsize[i + 1] = elsizeOf(in[i]);
    if ((flags & NL_ITER_NOWRITE) != 0 || sameView(out, in[i])
        || nl_iterOverlap(out, in[i]) == NL_OVERLAP_NO)
      continue;
    status = nl_arrayNew(t, in[i]->dtype, in[i]->ndim, nl_arrayShape(in[i]),
                         0, lowMemory);
    if (status != NL_OK)
      goto cleanup;
    it->copied |= 1u << i;
    v[i + 1] = t;
  }
  planParts(it, v);
  /* the block buffers, if the walk needs them */
  if ((flags & NL_ITER_BLOCKS) != 0 && it->nparts > 0 && !blocksDirect(it)) {
    size_t bytes = 0, at[NL_ITER_MAXOP];
    int op;
    it->bufferLen = it->size < NL_ITER_BUFFER ? it->size : NL_ITER_BUFFER;
    for (op = 0; op < it->nop; op++) {
      at[op] = bytes;
      bytes += ((size_t)(it->bufferLen * it->elsize[op]) + NL_ALIGN - 1)
               / NL_ALIGN * NL_ALIGN;
    }
    it->buffer = nl_alloc(bytes, lowMemory);
    if (it->buffer == NULL) {
      status = NL_ENOMEM;
      goto cleanup;
    }
    it->bufferSize = bytes;
    for (op = 0; op < it->nop; op++)
      it->buf[op] = it->buffer + at[op];
  }
  /* everything is allocated: fill the copies; the iterator keeps a
     reference to each buffer, the plans point into it */
  for (i = 0; i < nin; i++)
    if ((it->copied & (1u << i)) != 0) {
      copyInto(tmp[i], in[i]);
      it->copy[i] = tmp[i]->buffer;
      nl_bufferRetain(it->copy[i]);
      nl_arrayRelease(tmp[i]);
    }
  return NL_OK;
cleanup:
  for (i = 0; i < nin; i++)
    if ((it->copied & (1u << i)) != 0)
      nl_arrayRelease(tmp[i]);
  it->copied = 0;
  nl_iterFree(it);
  return status;
}

void nl_iterFree(nl_Iter *it) {
  int i;
  for (i = 0; i < NL_ITER_MAXIN; i++)
    if ((it->copied & (1u << i)) != 0)
      nl_bufferRelease(it->copy[i]);
  if (it->buffer != NULL)
    nl_free(it->buffer, it->bufferSize);
  setEmpty(it);
}
