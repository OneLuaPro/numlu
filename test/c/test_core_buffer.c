/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_core_buffer.c - buffers with an atomic reference count, own and
** foreign memory (core-buffer; design sections 4 to 6, #50, #51, #56,
** #227, #239, #267)
**
**   test_core_buffer <callback module> <data module> <control module>
**
** The three modules are copies of bufmod.c. A foreign buffer takes the
** callback of the first and the static data of the second; both modules
** are unloaded while the buffers live, and the last reference must still
** reach the callback and the data (the pin). The control is unloaded
** without a buffer and must be gone, which shows that the check of
** "loaded" works.
*/

#include "nlport.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "nlbuffer.h"
#include "nltest.h"

static const char *callbackPath, *dataPath, *controlPath;

/* ---- Helpers ------------------------------------------------------------ */

/* The live values of nl_alloc and of the foreign memory, to compare
   before and after a test */
typedef struct Counts {
  int64_t ownBytes, ownBlocks, foreignBytes, foreignBuffers;
} Counts;

static Counts counts(void) {
  nl_MemStats m;
  nl_ForeignStats f;
  Counts c;
  nl_memStats(&m);
  nl_bufferForeignStats(&f);
  c.ownBytes = m.liveBytes;
  c.ownBlocks = m.liveBuffers;
  c.foreignBytes = f.liveBytes;
  c.foreignBuffers = f.liveBuffers;
  return c;
}

/* now - then must be the four differences: own bytes and blocks of
   nl_alloc, foreign bytes and buffers */
#define CHECK_COUNTS(now, then, ownBytes_, ownBlocks_, fBytes_, fBufs_)  \
  do {                                                                  \
    NL_CHECK_I64((now).ownBytes - (then).ownBytes, ==, (ownBytes_));    \
    NL_CHECK_I64((now).ownBlocks - (then).ownBlocks, ==, (ownBlocks_)); \
    NL_CHECK_I64((now).foreignBytes - (then).foreignBytes, ==,          \
                 (fBytes_));                                            \
    NL_CHECK_I64((now).foreignBuffers - (then).foreignBuffers, ==,      \
                 (fBufs_));                                             \
  } while (0)

/* The record of a foreign buffer as nl_alloc counts it */
static int64_t recordBytes(void) {
  return (int64_t)nl_allocSize(sizeof(nl_Buffer));
}

/* A release callback inside the test program: counts its calls and
   remembers what it got. Calls is its context. */
typedef struct Calls {
  nl_AtomicI64 n;
  void *data;
  void *ctx;
  int freeData;                 /* the callback frees data with free() */
} Calls;

static void countRelease(void *data, void *ctx) {
  Calls *c = (Calls *)ctx;
  c->data = data;
  c->ctx = ctx;
  if (c->freeData)
    free(data);
  nl_atomicFetchAdd(&c->n, 1);
}

static void initCalls(Calls *c, int freeData) {
  nl_atomicInit(&c->n, 0);
  c->data = NULL;
  c->ctx = NULL;
  c->freeData = freeData;
}

/* The low-memory callback: counts its calls; ud is an int; with *ud > 0
   it makes the retry fail too (as a GC that frees nothing) */
typedef struct LowMem {
  int calls;
  int failRetry;
} LowMem;

static void onLowMemory(void *ud) {
  LowMem *l = (LowMem *)ud;
  l->calls++;
  if (l->failRetry)
    nl_testFailAlloc(1);
}

/* ---- Own memory ---------------------------------------------------------- */

static void testOwn(void) {
  static const size_t sizes[] = {0, 1, 8, 63, 64, 65, 1000, 4099, 1 << 20};
  size_t k, i;
  Counts before = counts();
  for (k = 0; k < sizeof sizes / sizeof sizes[0]; k++) {
    size_t n = sizes[k];
    nl_Buffer *b = (nl_Buffer *)&k;         /* must become NULL or a buffer */
    Counts c;
    NL_CHECK_I64(nl_bufferNew(n, 0, NULL, &b), ==, NL_OK);
    if (b == NULL)
      continue;
    NL_CHECK_I64(nl_bufferRefs(b), ==, 1);
    NL_CHECK_U64(b->size, ==, n);
    NL_CHECK_U64(b->flags, ==, 0);
    NL_CHECK(!nl_bufferReadOnly(b));
    NL_CHECK(b->release == NULL && b->ctx == NULL);
    /* one block: the record in front, the data after it, aligned */
    NL_CHECK(b->data == (char *)b + NL_ALIGN);
    NL_CHECK_U64((uintptr_t)b->data % NL_ALIGN, ==, 0);
    c = counts();
    CHECK_COUNTS(c, before, (int64_t)nl_allocSize(n + NL_ALIGN), 1, 0, 0);
    /* every byte is writable (ASan reports a write past the block) */
    for (i = 0; i < n; i++)
      b->data[i] = (char)(i * 7 + 1);
    for (i = 0; i < n; i++)
      if (b->data[i] != (char)(i * 7 + 1))
        break;
    NL_CHECK_U64(i, ==, n);
    NL_CHECK_I64(nl_bufferRelease(b), ==, 1);
    c = counts();
    CHECK_COUNTS(c, before, 0, 0, 0, 0);
  }
}

static void testOwnZero(void) {
  static const size_t sizes[] = {1, 100, 4096, 100000};
  size_t k, i;
  for (k = 0; k < sizeof sizes / sizeof sizes[0]; k++) {
    size_t n = sizes[k];
    nl_Buffer *b;
    int round;
    /* dirty a block of the same size first, so that a reused block would
       show its old bytes */
    for (round = 0; round < 3; round++) {
      NL_CHECK_I64(nl_bufferNew(n, 0, NULL, &b), ==, NL_OK);
      if (b == NULL)
        return;
      memset(b->data, 0xAB, n);
      nl_bufferRelease(b);
      NL_CHECK_I64(nl_bufferNew(n, 1, NULL, &b), ==, NL_OK);
      if (b == NULL)
        return;
      for (i = 0; i < n; i++)
        if (b->data[i] != 0)
          break;
      NL_CHECK_MSG(i == n, "size %" PRIu64 ": byte %" PRIu64 " is not 0",
                   (uint64_t)n, (uint64_t)i);
      nl_bufferRelease(b);
    }
  }
}

static void testRefs(void) {
  nl_Buffer *b;
  int64_t k;
  Counts before = counts(), c;
  NL_CHECK_I64(nl_bufferNew(256, 1, NULL, &b), ==, NL_OK);
  if (b == NULL)
    return;
  for (k = 0; k < 5; k++)
    nl_bufferRetain(b);
  NL_CHECK_I64(nl_bufferRefs(b), ==, 6);
  /* every reference but the last one returns 0, the data stay */
  for (k = 5; k > 0; k--) {
    NL_CHECK_I64(nl_bufferRelease(b), ==, 0);
    NL_CHECK_I64(nl_bufferRefs(b), ==, k);
    NL_CHECK(b->data[255] == 0);
  }
  c = counts();
  CHECK_COUNTS(c, before, (int64_t)nl_allocSize(256 + NL_ALIGN), 1, 0, 0);
  NL_CHECK_I64(nl_bufferRelease(b), ==, 1);
  c = counts();
  CHECK_COUNTS(c, before, 0, 0, 0, 0);
  /* NULL does nothing */
  NL_CHECK_I64(nl_bufferRelease(NULL), ==, 0);
}

static void testOwnNoMemory(void) {
  static const size_t sizes[] = {
    SIZE_MAX, SIZE_MAX - NL_ALIGN + 1, SIZE_MAX - NL_ALIGN,
    (size_t)PTRDIFF_MAX, (size_t)PTRDIFF_MAX - NL_ALIGN - 62
  };
  size_t k;
  nl_Buffer *b;
  LowMem lm = {0, 0};
  nl_LowMemory low;
  Counts before = counts(), c;
  low.fn = onLowMemory;
  low.ud = &lm;
  /* sizes no block can have fail at once, without the callback */
  for (k = 0; k < sizeof sizes / sizeof sizes[0]; k++) {
    b = (nl_Buffer *)&k;
    NL_CHECK_MSG(nl_bufferNew(sizes[k], 1, &low, &b) == NL_ENOMEM,
                 "size %" PRIu64, (uint64_t)sizes[k]);
    NL_CHECK(b == NULL);
  }
  NL_CHECK_I64(lm.calls, ==, 0);
  /* a failed allocation without a callback */
  nl_testFailAlloc(1);
  b = (nl_Buffer *)&k;
  NL_CHECK_I64(nl_bufferNew(100, 0, NULL, &b), ==, NL_ENOMEM);
  NL_CHECK(b == NULL);
  /* with the callback: called once, the retry succeeds */
  nl_testFailAlloc(1);
  NL_CHECK_I64(nl_bufferNew(100, 0, &low, &b), ==, NL_OK);
  NL_CHECK_I64(lm.calls, ==, 1);
  nl_bufferRelease(b);
  /* a callback that frees nothing: the retry fails too */
  lm.failRetry = 1;
  nl_testFailAlloc(1);
  b = (nl_Buffer *)&k;
  NL_CHECK_I64(nl_bufferNew(100, 0, &low, &b), ==, NL_ENOMEM);
  NL_CHECK(b == NULL);
  NL_CHECK_I64(lm.calls, ==, 2);
  nl_testFailAlloc(0);
  c = counts();
  CHECK_COUNTS(c, before, 0, 0, 0, 0);
}

/* ---- Foreign memory ------------------------------------------------------ */

static void testForeign(void) {
  Calls calls;
  nl_Buffer *b;
  double *data = (double *)malloc(10 * sizeof(double));
  Counts before = counts(), c;
  int k;
  NL_CHECK(data != NULL);
  if (data == NULL)
    return;
  for (k = 0; k < 10; k++)
    data[k] = k + 0.5;
  initCalls(&calls, 1);
  NL_CHECK_I64(nl_bufferFromForeign(data, 0, 80, NL_BUFFER_READONLY,
                                    countRelease, &calls, NULL, &b),
               ==, NL_OK);
  if (b == NULL)
    return;
  NL_CHECK(b->data == (char *)data);
  NL_CHECK_U64(b->size, ==, 80);
  NL_CHECK(nl_bufferReadOnly(b));
  NL_CHECK(b->flags & NL_BUFFER_FOREIGN);
  NL_CHECK(b->release == countRelease && b->ctx == &calls);
  NL_CHECK_I64(nl_bufferRefs(b), ==, 1);
  /* the record is numlu's block, the data are foreign */
  c = counts();
  CHECK_COUNTS(c, before, recordBytes(), 1, 80, 1);
  /* the callback runs only at the last reference, exactly once */
  nl_bufferRetain(b);
  nl_bufferRetain(b);
  NL_CHECK_I64(nl_bufferRelease(b), ==, 0);
  NL_CHECK_I64(nl_bufferRelease(b), ==, 0);
  NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 0);
  NL_CHECK(((double *)b->data)[9] == 9.5);
  NL_CHECK_I64(nl_bufferRelease(b), ==, 1);
  NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 1);
  NL_CHECK(calls.data == data && calls.ctx == &calls);
  c = counts();
  CHECK_COUNTS(c, before, 0, 0, 0, 0);
}

/* Memory that begins before the pointer the owner gives (a view with
   negative strides, #267): the buffer starts at the lowest byte, release
   gets the pointer of the owner */
static void testForeignBefore(void) {
  static const struct {
    size_t before, size;
    int status;
  } cases[] = {
    {0, 0, NL_OK}, {0, 80, NL_OK}, {8, 80, NL_OK}, {72, 80, NL_OK},
    {80, 80, NL_OK}, {81, 80, NL_EINVAL}, {1, 0, NL_EINVAL},
    /* below address 0, and beyond the last address */
    {(size_t)INT64_MAX, (size_t)INT64_MAX, NL_EINVAL}
  };
  static double block[21];
  double *data = block + 10;
  size_t k;
  Counts before = counts(), c;
  for (k = 0; k < sizeof cases / sizeof cases[0]; k++) {
    Calls calls;
    nl_Buffer *b;
    int status;
    initCalls(&calls, 0);
    status = nl_bufferFromForeign(data, cases[k].before, cases[k].size, 0,
                                  countRelease, &calls, NULL, &b);
    NL_CHECK_MSG(status == cases[k].status, "case %d: status %d", (int)k,
                 status);
    if (b != NULL) {
      NL_CHECK(b->data == (char *)data - cases[k].before);
      NL_CHECK_U64(b->size, ==, cases[k].size);
      NL_CHECK(b->handed == data);
      c = counts();
      CHECK_COUNTS(c, before, recordBytes(), 1, (int64_t)cases[k].size, 1);
      NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 0);
      NL_CHECK_I64(nl_bufferRelease(b), ==, 1);
    }
    NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 1);
    NL_CHECK(calls.data == data && calls.ctx == &calls);
  }
  /* the end of the address space: the pointer is never used */
  {
    Calls calls;
    nl_Buffer *b;
    void *high = (void *)(UINTPTR_MAX - 100);
    initCalls(&calls, 0);
    NL_CHECK_I64(nl_bufferFromForeign(high, 0, 200, 0, countRelease, &calls,
                                      NULL, &b), ==, NL_EINVAL);
    NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 1);
    initCalls(&calls, 0);
    NL_CHECK_I64(nl_bufferFromForeign(high, 100, 200, 0, countRelease,
                                      &calls, NULL, &b), ==, NL_OK);
    NL_CHECK_I64(nl_bufferRelease(b), ==, 1);
    NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 1);
  }
  c = counts();
  CHECK_COUNTS(c, before, 0, 0, 0, 0);
}

static double staticValues[3] = {1.0, 2.0, 3.0};

static void testForeignStatic(void) {
  nl_Buffer *b;
  Calls calls;
  Counts before = counts(), c;
  /* no callback (static memory): nothing to call at the end */
  NL_CHECK_I64(nl_bufferFromForeign(staticValues, 0, sizeof staticValues, 0,
                                    NULL, NULL, NULL, &b),
               ==, NL_OK);
  if (b == NULL)
    return;
  NL_CHECK(!nl_bufferReadOnly(b));
  NL_CHECK_U64(b->flags & ~(uint32_t)NL_BUFFER_PINNED, ==,
               NL_BUFFER_FOREIGN);
  /* the test program itself: pinned on Windows, on Linux the main
     program cannot be pinned and is never unloaded (#195) */
#if defined(_WIN32)
  NL_CHECK(b->flags & NL_BUFFER_PINNED);
#else
  printf("info: static data of the program pinned: %d\n",
         (b->flags & NL_BUFFER_PINNED) != 0);
#endif
  ((double *)b->data)[1] = 20.0;            /* writable without the flag */
  NL_CHECK(staticValues[1] == 20.0);
  c = counts();
  CHECK_COUNTS(c, before, recordBytes(), 1, (int64_t)sizeof staticValues, 1);
  NL_CHECK_I64(nl_bufferRelease(b), ==, 1);
  c = counts();
  CHECK_COUNTS(c, before, 0, 0, 0, 0);
  /* a callback in the program, data on the stack (no module) */
  initCalls(&calls, 0);
  NL_CHECK_I64(nl_bufferFromForeign(&calls, 0, 0, 0, countRelease, &calls,
                                    NULL, &b),
               ==, NL_OK);
  if (b == NULL)
    return;
  NL_CHECK_U64(b->size, ==, 0);
  NL_CHECK_I64(nl_bufferRelease(b), ==, 1);
  NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 1);
}

static void testForeignErrors(void) {
  static const uint32_t badFlags[] = {
    NL_BUFFER_FOREIGN, NL_BUFFER_PINNED, 0x8u, 0x80000000u,
    NL_BUFFER_READONLY | NL_BUFFER_FOREIGN
  };
  Calls calls;
  nl_Buffer *b;
  double value = 1.0;
  LowMem lm = {0, 0};
  nl_LowMemory low;
  size_t k;
  Counts before = counts(), c;
  low.fn = onLowMemory;
  low.ud = &lm;
  /* every failure calls release exactly once, with data and ctx */
  initCalls(&calls, 0);
  b = (nl_Buffer *)&k;
  NL_CHECK_I64(nl_bufferFromForeign(NULL, 0, 8, 0, countRelease, &calls,
                                    NULL, &b),
               ==, NL_EINVAL);
  NL_CHECK(b == NULL);
  NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 1);
  NL_CHECK(calls.data == NULL && calls.ctx == &calls);

  initCalls(&calls, 0);
  b = (nl_Buffer *)&k;
  NL_CHECK_I64(nl_bufferFromForeign(&value, 0, (size_t)INT64_MAX + 1, 0,
                                    countRelease, &calls, NULL, &b),
               ==, NL_EINVAL);
  NL_CHECK(b == NULL);
  NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 1);
  NL_CHECK(calls.data == &value);

  for (k = 0; k < sizeof badFlags / sizeof badFlags[0]; k++) {
    initCalls(&calls, 0);
    b = (nl_Buffer *)&k;
    NL_CHECK_MSG(nl_bufferFromForeign(&value, 0, 8, badFlags[k], countRelease,
                                      &calls, NULL, &b) == NL_EINVAL,
                 "flags 0x%x", (unsigned)badFlags[k]);
    NL_CHECK(b == NULL);
    NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 1);
  }

  /* no memory for the record: release once, then NL_ENOMEM */
  initCalls(&calls, 0);
  nl_testFailAlloc(1);
  b = (nl_Buffer *)&k;
  NL_CHECK_I64(nl_bufferFromForeign(&value, 0, 8, 0, countRelease, &calls,
                                    NULL, &b),
               ==, NL_ENOMEM);
  NL_CHECK(b == NULL);
  NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 1);
  NL_CHECK(calls.data == &value);
  /* the same without a callback: nothing to call, no crash */
  nl_testFailAlloc(1);
  NL_CHECK_I64(nl_bufferFromForeign(&value, 0, 8, 0, NULL, NULL, NULL, &b),
               ==, NL_ENOMEM);
  NL_CHECK(b == NULL);
  /* with the low-memory callback the retry succeeds */
  initCalls(&calls, 0);
  nl_testFailAlloc(1);
  NL_CHECK_I64(nl_bufferFromForeign(&value, 0, 8, 0, countRelease, &calls,
                                    &low, &b),
               ==, NL_OK);
  NL_CHECK_I64(lm.calls, ==, 1);
  NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 0);
  NL_CHECK_I64(nl_bufferRelease(b), ==, 1);
  NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 1);
  /* and fails, with release once, if the retry fails too */
  initCalls(&calls, 0);
  lm.failRetry = 1;
  nl_testFailAlloc(1);
  NL_CHECK_I64(nl_bufferFromForeign(&value, 0, 8, 0, countRelease, &calls,
                                    &low, &b),
               ==, NL_ENOMEM);
  NL_CHECK_I64(lm.calls, ==, 2);
  NL_CHECK_I64(nl_atomicLoad(&calls.n), ==, 1);
  nl_testFailAlloc(0);
  c = counts();
  CHECK_COUNTS(c, before, 0, 0, 0, 0);
}

/* ---- Threads ------------------------------------------------------------- */

#define NTHREADS 8
#define NROUNDS 200
#define NPAIRS 500

/* One round: a buffer of each kind, NTHREADS threads, each owning one
   reference of each; they retain and release in a loop and then drop
   their own references. The last drop frees, in whatever thread. */
typedef struct Round {
  nl_Buffer *own, *foreign;
  Calls calls;
  nl_AtomicI64 go;
  nl_AtomicI64 freedOwn, freedForeign;
  nl_AtomicI64 wrongCallback;   /* a drop returned 1 but the callback did
                                   not run in that call */
} Round;

static void worker(void *arg) {
  Round *r = (Round *)arg;
  int k;
  int64_t callsBefore;
  while (nl_atomicLoad(&r->go) == 0)
    nlt_sleepMs(0);               /* a yield: under valgrind one thread
                                     runs at a time */
  for (k = 0; k < NPAIRS; k++) {
    nl_bufferRetain(r->own);
    nl_bufferRetain(r->foreign);
    if (r->own->data[0] != 42 || r->foreign->data[0] != 17)
      nl_atomicFetchAdd(&r->wrongCallback, 1000);
    nl_bufferRelease(r->foreign);
    nl_bufferRelease(r->own);
  }
  if (nl_bufferRelease(r->own))
    nl_atomicFetchAdd(&r->freedOwn, 1);
  callsBefore = nl_atomicLoad(&r->calls.n);
  if (nl_bufferRelease(r->foreign)) {
    nl_atomicFetchAdd(&r->freedForeign, 1);
    /* the callback ran inside this call, in this thread */
    if (callsBefore != 0 || nl_atomicLoad(&r->calls.n) != 1)
      nl_atomicFetchAdd(&r->wrongCallback, 1);
  }
}

static void testThreads(void) {
  int round, t, started;
  int64_t freedOwn = 0, freedForeign = 0, calls = 0, wrong = 0;
  Counts before = counts(), c;
  for (round = 0; round < NROUNDS; round++) {
    Round r;
    nlt_Thread threads[NTHREADS];
    char *data = (char *)malloc(64);
    if (data == NULL || nl_bufferNew(64, 0, NULL, &r.own) != NL_OK) {
      NL_CHECK_MSG(0, "round %d: no memory", round);
      free(data);
      return;
    }
    data[0] = 17;
    r.own->data[0] = 42;
    initCalls(&r.calls, 1);
    if (nl_bufferFromForeign(data, 0, 64, 0, countRelease, &r.calls, NULL,
                             &r.foreign) != NL_OK) {
      NL_CHECK_MSG(0, "round %d: no foreign buffer", round);
      nl_bufferRelease(r.own);
      return;
    }
    nl_atomicInit(&r.go, 0);
    nl_atomicInit(&r.freedOwn, 0);
    nl_atomicInit(&r.freedForeign, 0);
    nl_atomicInit(&r.wrongCallback, 0);
    /* one reference per thread, the creator's reference is the first */
    for (t = 1; t < NTHREADS; t++) {
      nl_bufferRetain(r.own);
      nl_bufferRetain(r.foreign);
    }
    started = 0;
    for (t = 0; t < NTHREADS; t++)
      if (nlt_threadStart(&threads[t], worker, &r))
        started++;
      else
        break;
    NL_CHECK_I64(started, ==, NTHREADS);
    /* a thread that did not start drops its references here */
    for (t = started; t < NTHREADS; t++) {
      if (nl_bufferRelease(r.own))
        nl_atomicFetchAdd(&r.freedOwn, 1);
      if (nl_bufferRelease(r.foreign))
        nl_atomicFetchAdd(&r.freedForeign, 1);
    }
    nl_atomicStore(&r.go, 1);
    for (t = 0; t < started; t++)
      nlt_threadJoin(threads[t]);
    freedOwn += nl_atomicLoad(&r.freedOwn);
    freedForeign += nl_atomicLoad(&r.freedForeign);
    calls += nl_atomicLoad(&r.calls.n);
    wrong += nl_atomicLoad(&r.wrongCallback);
  }
  /* exactly one drop per buffer freed it, the callback ran once, in the
     call that freed */
  NL_CHECK_I64(freedOwn, ==, NROUNDS);
  NL_CHECK_I64(freedForeign, ==, NROUNDS);
  NL_CHECK_I64(calls, ==, NROUNDS);
  NL_CHECK_I64(wrong, ==, 0);
  c = counts();
  CHECK_COUNTS(c, before, 0, 0, 0, 0);
}

/* ---- Modules: the pin of the callback and of static data ---------------- */

typedef double *(*DataFn)(void);

#if defined(_WIN32)
typedef HMODULE Module;

/* LoadLibraryA wants backslashes in a full path */
static void nativePath(char *dst, const char *src, size_t n) {
  size_t i;
  for (i = 0; i + 1 < n && src[i] != '\0'; i++)
    dst[i] = src[i] == '/' ? '\\' : src[i];
  dst[i] = '\0';
}

static Module load(const char *path) {
  char p[4096];
  nativePath(p, path, sizeof p);
  return LoadLibraryA(p);
}

static void unload(Module m) {
  FreeLibrary(m);
}

static void *symbol(Module m, const char *name) {
  FARPROC f = GetProcAddress(m, name);
  void *p;
  memcpy(&p, &f, sizeof p);
  return p;
}

static int isLoaded(const char *path) {
  char p[4096];
  nativePath(p, path, sizeof p);
  return GetModuleHandleA(p) != NULL;
}
#else
typedef void *Module;

static Module load(const char *path) {
  return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}

static void unload(Module m) {
  dlclose(m);
}

static void *symbol(Module m, const char *name) {
  return dlsym(m, name);
}

static int isLoaded(const char *path) {
  void *h = dlopen(path, RTLD_LAZY | RTLD_NOLOAD);
  if (h == NULL)
    return 0;
  dlclose(h);
  return 1;
}
#endif

static void testPinModules(void) {
  Module withCallback = load(callbackPath), withData = load(dataPath);
  Module control = load(controlPath);
  nl_Release release = NULL;
  DataFn dataFn = NULL;
  nl_Buffer *heap = NULL, *fixed = NULL;
  nl_AtomicI64 released;
  double *heapData, *fixedData;
  void *p;
  Counts before = counts(), c;
  NL_CHECK_MSG(withCallback != NULL, "load %s", callbackPath);
  NL_CHECK_MSG(withData != NULL, "load %s", dataPath);
  NL_CHECK_MSG(control != NULL, "load %s", controlPath);
  if (withCallback == NULL || withData == NULL || control == NULL)
    return;
  p = symbol(withCallback, "bufmodRelease");
  memcpy(&release, &p, sizeof p);
  p = symbol(withData, "bufmodData");
  memcpy(&dataFn, &p, sizeof p);
  NL_CHECK(release != NULL && dataFn != NULL);
  if (release == NULL || dataFn == NULL)
    return;
  nl_atomicInit(&released, 0);

  /* heap data with the callback of the first module; static data of the
     second without a callback */
  heapData = (double *)malloc(4 * sizeof(double));
  NL_CHECK(heapData != NULL);
  if (heapData == NULL)
    return;
  heapData[0] = 5.0;
  NL_CHECK_I64(nl_bufferFromForeign(heapData, 0, 4 * sizeof(double), 0,
                                    release, &released, NULL, &heap),
               ==, NL_OK);
  fixedData = dataFn();
  NL_CHECK_I64(nl_bufferFromForeign(fixedData, 0, 4 * sizeof(double),
                                    NL_BUFFER_READONLY, NULL, NULL, NULL,
                                    &fixed),
               ==, NL_OK);
  if (heap == NULL || fixed == NULL)
    return;
  NL_CHECK(heap->flags & NL_BUFFER_PINNED);
  NL_CHECK(fixed->flags & NL_BUFFER_PINNED);
  c = counts();
  CHECK_COUNTS(c, before, 2 * recordBytes(), 2, 8 * (int64_t)sizeof(double),
               2);

  /* unload all three: the two owners stay, the control goes */
  unload(withCallback);
  unload(withData);
  unload(control);
  NL_CHECK_MSG(isLoaded(callbackPath), "the module of the callback stays");
  NL_CHECK_MSG(isLoaded(dataPath), "the module of the data stays");
  NL_CHECK_MSG(!isLoaded(controlPath), "the control module is unloaded");

  /* the static data are still mapped; the callback still runs */
  NL_CHECK(((double *)fixed->data)[3] == 4.0);
  NL_CHECK_I64(nl_bufferRelease(fixed), ==, 1);
  NL_CHECK_I64(nl_bufferRelease(heap), ==, 1);
  NL_CHECK_I64(nl_atomicLoad(&released), ==, 1);
  NL_CHECK(heapData[0] == -1.0);
  free(heapData);
  c = counts();
  CHECK_COUNTS(c, before, 0, 0, 0, 0);
}

int main(int argc, char **argv) {
  Counts start, end;
  if (argc != 4) {
    fprintf(stderr, "usage: test_core_buffer <callback module> "
            "<data module> <control module>\n");
    return EXIT_FAILURE;
  }
  callbackPath = argv[1];
  dataPath = argv[2];
  controlPath = argv[3];
  start = counts();
  NL_RUN(testOwn);
  NL_RUN(testOwnZero);
  NL_RUN(testRefs);
  NL_RUN(testOwnNoMemory);
  NL_RUN(testForeign);
  NL_RUN(testForeignBefore);
  NL_RUN(testForeignStatic);
  NL_RUN(testForeignErrors);
  NL_RUN(testThreads);
  NL_RUN(testPinModules);
  /* nothing is left over in the whole program */
  end = counts();
  CHECK_COUNTS(end, start, 0, 0, 0, 0);
  NL_CHECK_I64(end.foreignBuffers, ==, 0);
  return nlt_finish();
}
