/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlsort.c - sorting along one axis, the distinct elements and the search
** in a sorted array (task sel-sort; design section 11, #70, #92, #216,
** #283). Tested by test_core_sort.c against references written another way.
**
** As in nliter.c a pointer is formed only for an element that exists.
*/

#include "nlport.h"

#include <string.h>

#include "nlsort.h"

#include "nldtype.h"
#include "nliter.h"
#include "nlkernel.h"

/* So many sequences at once the walk brings together where they lie across
   the memory, as long as their elements take at most SORT_BYTES: the memory
   is then read in its order */
#define SORT_STRIP 16
#define SORT_BYTES (256 * 1024)

/* So many values of an array the search takes at once */
#define SEARCH_PIECE 256

static int64_t absI64(int64_t v) {
  return v < 0 ? -v : v;          /* strides are never INT64_MIN */
}

static int64_t sizeOf(int dtype) {
  return (int64_t)nl_dtype(dtype)->size;
}

int nl_sortable(int dtype) {
  return nl_dtype(dtype) != NULL && nl_kernSort[dtype].sort != NULL;
}

/* Copies n elements of dtype from p to q, a stride of s and t bytes */
static void move(int dtype, int64_t n, char *q, int64_t t, const char *p,
                 int64_t s) {
  nl_ConvCtx none = {NULL};
  char *ops[2];
  int64_t steps[2];
  ops[0] = q;
  ops[1] = (char *)(uintptr_t)p;                /* only read */
  steps[0] = t;
  steps[1] = s;
  nl_kernConvert[dtype][dtype](&none, n, ops, steps);
}

/* ---- Along an axis ------------------------------------------------------- */

/* The axes of a without the one along which is sorted, the one with the
   smallest stride first; ndim >= 1, with one place of length 1 if there is
   no other axis. idx, from and to are the place of the walk, as byte offsets
   from the first element of a and of out. */
typedef struct Others {
  int32_t ndim;
  int64_t n[NL_MAXDIM], sa[NL_MAXDIM], so[NL_MAXDIM], idx[NL_MAXDIM];
  int64_t from, to;
} Others;

static void othersInit(Others *g, const nl_Array *out, const nl_Array *a,
                       int32_t axis) {
  int32_t k, j;
  memset(g, 0, sizeof *g);
  g->n[0] = 1;
  for (k = 0; k < a->ndim; k++) {
    const int64_t s = nl_arrayStrides(a)[k];
    if (k == axis || nl_arrayShape(a)[k] == 1)
      continue;
    for (j = g->ndim++; j > 0 && absI64(g->sa[j - 1]) > absI64(s); j--) {
      g->n[j] = g->n[j - 1];
      g->sa[j] = g->sa[j - 1];
      g->so[j] = g->so[j - 1];
    }
    g->n[j] = nl_arrayShape(a)[k];
    g->sa[j] = s;
    g->so[j] = nl_arrayStrides(out)[k];
  }
  if (g->ndim == 0)
    g->ndim = 1;
}

/* Goes on by one place on the axes behind the first one; 0 at the end */
static int othersNext(Others *g) {
  int32_t k;
  for (k = 1; k < g->ndim; k++) {
    g->from += g->sa[k];
    g->to += g->so[k];
    if (++g->idx[k] < g->n[k])
      return 1;
    g->from -= g->n[k] * g->sa[k];
    g->to -= g->n[k] * g->so[k];
    g->idx[k] = 0;
  }
  return 0;
}

static int sortInto(const nl_Array *out, const nl_Array *a, int32_t axis,
                    int places, const nl_LowMemory *lowMemory) {
  const nl_SortKern *kern;
  Others g;
  int64_t n, sn, tn, es, ts, strip, held, bytes, i, j, k, m;
  char *block, *x, *work, *at, *atWork;
  int direct;
  if (a == NULL || out == NULL || a->buffer == NULL || out->buffer == NULL
      || axis < 0 || axis >= a->ndim || !nl_sortable(a->dtype)
      || out->dtype != (places ? NL_INT64 : a->dtype)
      || nl_arrayReadOnly(out))
    return NL_EINVAL;
  if (out->ndim != a->ndim
      || memcmp(nl_arrayShape(out), nl_arrayShape(a),
                (size_t)a->ndim * sizeof(int64_t)) != 0)
    return NL_ESHAPE;
  if (nl_arrayCount(a) == 0)
    return NL_OK;
  if (nl_iterOverlap(out, a) != NL_OVERLAP_NO)
    return NL_EINVAL;
  kern = &nl_kernSort[a->dtype];
  othersInit(&g, out, a, axis);
  n = nl_arrayShape(a)[axis];
  sn = nl_arrayStrides(a)[axis];
  tn = nl_arrayStrides(out)[axis];
  es = sizeOf(a->dtype);
  ts = sizeOf(out->dtype);
  strip = 1;
  if (absI64(g.sa[0]) < absI64(sn)) {
    strip = SORT_BYTES / es / n;
    strip = strip > SORT_STRIP ? SORT_STRIP : strip < 1 ? 1 : strip;
    strip = strip > g.n[0] ? g.n[0] : strip;
  }
  /* a contiguous sequence of out is the place to sort in */
  direct = strip == 1 && tn == ts;
  /* the values and their work, then the places and theirs; out has as many
     elements, so the sum cannot overflow */
  held = direct && !places ? 0 : (int64_t)nl_allocSize((size_t)(strip * n
                                                                * es));
  bytes = held + (int64_t)nl_allocSize((size_t)(n * es));
  if (places)
    bytes += (direct ? 0 : strip * n * 8) + n * 8;
  block = (char *)nl_alloc((size_t)bytes, lowMemory);
  if (block == NULL)
    return NL_ENOMEM;
  work = block + held;
  atWork = work + nl_allocSize((size_t)(n * es));
  do {
    for (j = 0; j < g.n[0]; j += m) {
      const char *p = nl_arrayData(a) + g.from + j * g.sa[0];
      char *q = nl_arrayData(out) + g.to + j * g.so[0];
      m = g.n[0] - j < strip ? g.n[0] - j : strip;
      x = direct && !places ? q : block;
      at = direct ? q : atWork + n * 8;
      if (m == 1)
        move(a->dtype, n, x, es, p, sn);
      else
        for (i = 0; i < n; i++)
          move(a->dtype, m, x + i * es, n * es, p + i * sn, g.sa[0]);
      for (k = 0; k < m; k++)
        if (places)
          kern->argsort(n, x + k * n * es, (int64_t *)(void *)(at + k * n * 8),
                        work, (int64_t *)(void *)atWork);
        else
          kern->sort(n, x + k * n * es, work);
      if (places)
        x = at;
      if (direct)
        continue;
      if (m == 1)
        move(out->dtype, n, q, tn, x, ts);
      else
        for (i = 0; i < n; i++)
          move(out->dtype, m, q + i * tn, g.so[0], x + i * ts, n * ts);
    }
  } while (othersNext(&g));
  nl_free(block, (size_t)bytes);
  return NL_OK;
}

int nl_sort(const nl_Array *out, const nl_Array *a, int32_t axis,
            const nl_LowMemory *lowMemory) {
  return sortInto(out, a, axis, 0, lowMemory);
}

int nl_argsort(const nl_Array *out, const nl_Array *a, int32_t axis,
               const nl_LowMemory *lowMemory) {
  return sortInto(out, a, axis, 1, lowMemory);
}

int nl_unique(const nl_Array *x, int64_t *count,
              const nl_LowMemory *lowMemory) {
  size_t bytes;
  void *work;
  int64_t n;
  if (x == NULL || x->buffer == NULL || x->ndim != 1
      || !nl_sortable(x->dtype) || nl_arrayReadOnly(x)
      || !nl_arrayIsFortran(x))
    return NL_EINVAL;
  n = nl_arrayShape(x)[0];
  *count = n;
  if (n < 2)
    return NL_OK;
  bytes = (size_t)(n * sizeOf(x->dtype));
  work = nl_alloc(bytes, lowMemory);
  if (work == NULL)
    return NL_ENOMEM;
  nl_kernSort[x->dtype].sort(n, nl_arrayData(x), work);
  nl_free(work, bytes);
  *count = nl_kernSort[x->dtype].distinct(n, nl_arrayData(x));
  return NL_OK;
}

/* ---- The search ---------------------------------------------------------- */

int nl_searchDtype(int a, int v) {
  const nl_DType *d = nl_dtype(a);
  if (d == NULL || d->kind == NL_KIND_COMPLEX || v < NL_KIND_BOOL
      || v >= NL_KIND_COMPLEX)
    return NL_NOTYPE;
  return d->kind == NL_KIND_FLOAT || v == NL_KIND_FLOAT ? NL_FLOAT64
    : NL_INT64;
}

static nl_SearchFn searchOf(const nl_Array *a, int real) {
  const nl_SearchKern *k = &nl_kernSearch[a->dtype];
  return real ? k->r : k->i;
}

int64_t nl_searchValue(const nl_Array *a, int real, const void *value,
                       int right) {
  int64_t at;
  searchOf(a, real)(nl_arrayShape(a)[0], nl_arrayData(a),
                    nl_arrayStrides(a)[0], right, 1, value, &at);
  return at;
}

/* So many values in the dtype in which they are compared */
typedef union Keys {
  int64_t i[SEARCH_PIECE];
  double r[SEARCH_PIECE];
} Keys;

typedef struct SearchCtx {
  const nl_Array *a;
  nl_SearchFn search;
  nl_IterRunFn load;              /* the values to int64 or float64 */
  int right;
} SearchCtx;

static void searchRun(void *ctx, int64_t n, char *const p[],
                      const int64_t s[]) {
  const SearchCtx *c = (const SearchCtx *)ctx;
  int64_t i, m;
  for (i = 0; i < n; i += m) {
    int64_t at[SEARCH_PIECE], t[2];
    Keys keys;
    nl_ConvCtx none = {NULL};
    char *q[2];
    m = n - i < SEARCH_PIECE ? n - i : SEARCH_PIECE;
    q[0] = (char *)&keys;
    q[1] = p[1] + i * s[1];
    t[0] = 8;
    t[1] = s[1];
    c->load(&none, m, q, t);
    c->search(nl_arrayShape(c->a)[0], nl_arrayData(c->a),
              nl_arrayStrides(c->a)[0], c->right, m, &keys, at);
    move(NL_INT64, m, p[0] + i * s[0], s[0], (const char *)at, 8);
  }
}

int nl_search(const nl_Array *out, const nl_Array *a, const nl_Array *v,
              int right) {
  SearchCtx c;
  nl_Iter it;
  int dtype, rc;
  if (out == NULL || a == NULL || v == NULL || out->buffer == NULL
      || a->buffer == NULL || v->buffer == NULL || a->ndim != 1
      || out->dtype != NL_INT64)
    return NL_EINVAL;
  dtype = nl_searchDtype(a->dtype, nl_dtype(v->dtype)->kind);
  if (dtype == NL_NOTYPE || nl_iterOverlap(out, a) != NL_OVERLAP_NO
      || nl_iterOverlap(out, v) != NL_OVERLAP_NO)
    return NL_EINVAL;
  if (out->ndim != v->ndim
      || memcmp(nl_arrayShape(out), nl_arrayShape(v),
                (size_t)v->ndim * sizeof(int64_t)) != 0)
    return NL_ESHAPE;
  rc = nl_iterInit(&it, out, 1, &v, 0, NULL);
  if (rc != NL_OK)                              /* out is read-only */
    return rc;
  c.a = a;
  c.search = searchOf(a, dtype == NL_FLOAT64);
  c.load = nl_kernConvert[v->dtype][dtype];
  c.right = right;
  nl_iterRuns(&it, searchRun, &c);
  nl_iterFree(&it);
  return NL_OK;
}
