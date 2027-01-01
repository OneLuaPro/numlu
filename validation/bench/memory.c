/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** memory.c - what fresh memory costs (task mem-reuse; design section 6,
** #212, #286, #287). No test: it measures how long blocks from nl_alloc take
** to get, to write for the first time and to release, counts the page
** faults of the process, and compares them with blocks that are kept for the
** next array. memory.md holds the results. numlu itself keeps no blocks;
** the store of kept blocks below is a prototype of this program.
**
** Usage: bench_memory        (run target bench-memory)
** Takes about half a minute and 300 MB of memory. Prints four Markdown
** tables. A time is that of one call, the best of ROUNDS rounds; a round
** repeats the call until ROUND seconds have passed. Page faults are the mean
** per call over all rounds.
*/

#include "nlport.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define PSAPI_VERSION 2           /* K32GetProcessMemoryInfo: kernel32 */
#include <psapi.h>
#else
#include <pthread.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#endif

#include "nltest.h"

#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))
#define ROUNDS 5
#define ROUND 0.05
#define KB ((size_t)1024)
#define MB ((size_t)1024 * 1024)

/* ---- Clock, page faults ------------------------------------------------- */

/* Seconds of a monotonic clock */
static double now(void) {
#if defined(_WIN32)
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
#else
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
#endif
}

/* The page faults of the process since its start. The counter of Windows
   has 32 bits, differences of it are right across one overflow. */
static uint32_t pageFaults(void) {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc;
  memset(&pmc, 0, sizeof pmc);
  pmc.cb = sizeof pmc;
  if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc))
    return 0;
  return (uint32_t)pmc.PageFaultCount;
#else
  struct rusage u;
  getrusage(RUSAGE_SELF, &u);
  return (uint32_t)(u.ru_minflt + u.ru_majflt);
#endif
}

static size_t pageSize(void) {
#if defined(_WIN32)
  SYSTEM_INFO si;
  GetSystemInfo(&si);
  return si.dwPageSize;
#else
  return (size_t)sysconf(_SC_PAGESIZE);
#endif
}

/* ---- Three sources of blocks -------------------------------------------- */

typedef struct Source {
  void *(*get)(size_t size);
  void (*put)(void *p, size_t size);
} Source;

static void *failIfNull(void *p) {
  if (p == NULL) {
    fprintf(stderr, "bench_memory: not enough memory\n");
    exit(2);
  }
  return p;
}

/* fresh: nl_alloc and nl_free, what numlu does today */
static void *freshGet(size_t size) {
  return failIfNull(nl_alloc(size, NULL));
}

static const Source FRESH = {freshGet, nl_free};

/* kept: released blocks wait in lists for the next request of their size
   class, up to keepLimit bytes in all; what does not fit goes back through
   nl_free. Eight classes per power of two, so a block is at most an eighth
   larger than asked for. One lock for all threads. The prototype never
   gives back a block that nobody asks for again; numlu would have to. */
typedef struct Kept {
  struct Kept *next;
} Kept;

static Kept *keepList[64 * 8];
static size_t keepBytes, keepLimit;
#if defined(_WIN32)
static SRWLOCK keepMutex = SRWLOCK_INIT;
#define keepLock() AcquireSRWLockExclusive(&keepMutex)
#define keepUnlock() ReleaseSRWLockExclusive(&keepMutex)
#else
static pthread_mutex_t keepMutex = PTHREAD_MUTEX_INITIALIZER;
#define keepLock() pthread_mutex_lock(&keepMutex)
#define keepUnlock() pthread_mutex_unlock(&keepMutex)
#endif

/* The class of a size; *bytes is the size of all its blocks */
static int sizeClass(size_t size, size_t *bytes) {
  size_t b = nl_allocSize(size), unit;
  int e = 6;                    /* 2^e <= b < 2^(e + 1); b >= 64 */
  while (b >> (e + 1) != 0)
    e++;
  unit = (size_t)1 << (e - 3);
  b = (b + unit - 1) / unit * unit;
  *bytes = b;
  if (b >> (e + 1) != 0) {      /* rounded up to the next power of two */
    e++;
    unit *= 2;
  }
  return e * 8 + (int)(b / unit - 8);
}

static void *keptGet(size_t size) {
  size_t bytes;
  int c = sizeClass(size, &bytes);
  Kept *k;
  keepLock();
  k = keepList[c];
  if (k != NULL) {
    keepList[c] = k->next;
    keepBytes -= bytes;
  }
  keepUnlock();
  return k != NULL ? (void *)k : freshGet(bytes);
}

static void keptPut(void *p, size_t size) {
  size_t bytes;
  int c = sizeClass(size, &bytes), keep;
  keepLock();
  keep = keepBytes + bytes <= keepLimit;
  if (keep) {
    Kept *k = (Kept *)p;
    k->next = keepList[c];
    keepList[c] = k;
    keepBytes += bytes;
  }
  keepUnlock();
  if (!keep)
    nl_free(p, bytes);
}

static const Source KEPT = {keptGet, keptPut};

/* Empties the store and sets its limit */
static void keepReset(size_t limit) {
  int c;
  for (c = 0; c < COUNT(keepList); c++)
    while (keepList[c] != NULL) {
      Kept *k = keepList[c];
      size_t unit = (size_t)1 << (c / 8 - 3);
      keepList[c] = k->next;
      nl_free(k, (size_t)(c % 8 + 8) * unit);
    }
  keepBytes = 0;
  keepLimit = limit;
}

/* patient heap (Windows only): a heap of its own whose two thresholds for
   giving free memory back to the system are 256 MB in the place of one page
   and 64 KB. It shows whether these thresholds are the cause. HeapCreate has
   no parameter for them, RtlCreateHeap of ntdll has (documented in the
   Windows Driver Kit). */
#if defined(_WIN32)
typedef struct HeapParameters { /* RTL_HEAP_PARAMETERS */
  ULONG length;
  SIZE_T segmentReserve;
  SIZE_T segmentCommit;
  SIZE_T deCommitFreeBlockThreshold;
  SIZE_T deCommitTotalFreeThreshold;
  SIZE_T maximumAllocationSize;
  SIZE_T virtualMemoryThreshold;
  SIZE_T initialCommit;
  SIZE_T initialReserve;
  void *commitRoutine;
  SIZE_T reserved[2];
} HeapParameters;

typedef PVOID(NTAPI *CreateHeapFn)(ULONG flags, PVOID base, SIZE_T reserve,
                                   SIZE_T commit, PVOID lock,
                                   HeapParameters *parameters);

static HANDLE patientHeap;

static int patientInit(void) {
  HMODULE ntdll = GetModuleHandleA("ntdll.dll");
  CreateHeapFn create;
  HeapParameters hp;
  if (ntdll == NULL)
    return 0;
  create = (CreateHeapFn)(void (*)(void))GetProcAddress(ntdll,
                                                        "RtlCreateHeap");
  if (create == NULL)
    return 0;
  memset(&hp, 0, sizeof hp);
  hp.length = sizeof hp;
  hp.deCommitFreeBlockThreshold = 256 * MB;
  hp.deCommitTotalFreeThreshold = 256 * MB;
  patientHeap = create(2 /* HEAP_GROWABLE */, NULL, 0, 0, NULL, &hp);
  return patientHeap != NULL;
}

/* Aligned like nl_alloc; the block of the heap stands before the data */
static void *patientGet(size_t size) {
  char *raw = (char *)failIfNull(HeapAlloc(patientHeap, 0,
                                           size + NL_ALIGN + sizeof raw));
  uintptr_t p = ((uintptr_t)raw + sizeof raw + NL_ALIGN - 1)
                & ~(uintptr_t)(NL_ALIGN - 1);
  ((char **)p)[-1] = raw;
  return (void *)p;
}

static void patientPut(void *p, size_t size) {
  (void)size;
  HeapFree(patientHeap, 0, ((char **)p)[-1]);
}

static const Source PATIENT = {patientGet, patientPut};
#endif

/* ---- Measuring ---------------------------------------------------------- */

typedef struct Cost {
  double time;                  /* seconds per call */
  double faults;                /* page faults per call */
} Cost;

/* Runs fn(arg, count), which makes count calls, in rounds of ROUND seconds;
   the search for count warms up. count is a multiple of step, so that every
   round has whole cycles of calls. */
static Cost measure(void (*fn)(void *arg, int64_t count), void *arg,
                    int64_t step) {
  int64_t count = step;
  Cost c = {HUGE_VAL, 0};
  uint32_t before;
  int k;
  for (;;) {
    double t = now();
    fn(arg, count);
    t = now() - t;
    if (t >= ROUND / 2) {
      count = ((int64_t)((double)(count / step) * ROUND / t) + 1) * step;
      break;
    }
    count *= t < ROUND / 20 ? 10 : 2;
  }
  before = pageFaults();
  for (k = 0; k < ROUNDS; k++) {
    double t = now();
    fn(arg, count);
    t = (now() - t) / (double)count;
    if (t < c.time)
      c.time = t;
  }
  c.faults = (double)(uint32_t)(pageFaults() - before)
             / ((double)count * ROUNDS);
  return c;
}

/* ---- Operations, like numlu's kernels ----------------------------------- */

static double *a, *b, *c;       /* the operands, the largest size */

static void add(size_t n, const double *x, const double *y, double *out) {
  size_t i;
  for (i = 0; i < n; i++)
    out[i] = x[i] + y[i];
}

static void sub(size_t n, const double *x, const double *y, double *out) {
  size_t i;
  for (i = 0; i < n; i++)
    out[i] = x[i] - y[i];
}

static void mul(size_t n, const double *x, const double *y, double *out) {
  size_t i;
  for (i = 0; i < n; i++)
    out[i] = x[i] * y[i];
}

static void divide(size_t n, const double *x, double y, double *out) {
  size_t i;
  for (i = 0; i < n; i++)
    out[i] = x[i] / y;
}

static void fill(size_t n, double v, double *out) {
  size_t i;
  for (i = 0; i < n; i++)
    out[i] = v;
}

/* ---- Table 1: where the time of a fresh block goes ---------------------- */

static void printSize(size_t size) {
  if (size < MB)
    printf("| %zu KB ", size / KB);
  else
    printf("| %zu MB ", size / MB);
}

static void tableSteps(const size_t *sizes, int nsizes) {
  int s;
  printf("\n**1. One block from nl_alloc, step by step** "
         "(us; the block before it was released)\n\n"
         "| block | allocate | write | write again | release | page faults "
         "| us per page |\n|---|---|---|---|---|---|---|\n");
  for (s = 0; s < nsizes; s++) {
    size_t size = sizes[s], n = size / sizeof(double);
    double best[4] = {HUGE_VAL, HUGE_VAL, HUGE_VAL, HUGE_VAL};
    double faults = 0, pages = (double)((size - 1) / pageSize() + 1);
    int64_t count = (int64_t)(64 * MB / size), k;
    int round, i;
    if (count < 3)
      count = 3;
    if (count > 2000)
      count = 2000;
    for (round = -1; round < ROUNDS; round++) { /* -1: warm up */
      double t[5], sum[4] = {0, 0, 0, 0};
      uint32_t before = pageFaults();
      for (k = 0; k < count; k++) {
        double *p;
        t[0] = now();
        p = (double *)freshGet(size);
        t[1] = now();
        fill(n, 1.5, p);
        t[2] = now();
        fill(n, 2.5, p);
        t[3] = now();
        nl_free(p, size);
        t[4] = now();
        for (i = 0; i < 4; i++)
          sum[i] += t[i + 1] - t[i];
      }
      if (round < 0)
        continue;
      faults += (double)(uint32_t)(pageFaults() - before)
                / ((double)count * ROUNDS);
      for (i = 0; i < 4; i++)
        if (sum[i] / (double)count < best[i])
          best[i] = sum[i] / (double)count;
    }
    printSize(size);
    for (i = 0; i < 4; i++)
      printf("| %.2f ", best[i] * 1e6);
    printf("| %.1f | %.2f |\n", faults,
           (best[0] + best[1] - best[2] + best[3]) / pages * 1e6);
    fflush(stdout);
  }
}

/* ---- Table 2: A + B, the result released at once ------------------------ */

typedef struct Sum {
  const Source *source;         /* NULL: into out */
  size_t n;
  double *out;
} Sum;

static void runSum(void *arg, int64_t count) {
  const Sum *s = (const Sum *)arg;
  size_t size = s->n * sizeof(double);
  while (count-- > 0) {
    if (s->source == NULL)
      add(s->n, a, b, s->out);
    else {
      double *r = (double *)s->source->get(size);
      add(s->n, a, b, r);
      s->source->put(r, size);
    }
  }
}

static void tableSum(const Source *const *sources, const char *const *names,
                     int nsources, const size_t *sizes, int nsizes) {
  int s, k;
  printf("\n**2. A + B, the result released at once** "
         "(us, in brackets the page faults)\n\n| block ");
  for (k = 0; k < nsources; k++)
    printf("| %s ", names[k]);
  printf("| {out} |\n|---|---|");
  for (k = 0; k < nsources; k++)
    printf("---|");
  printf("\n");
  for (s = 0; s < nsizes; s++) {
    Sum sum;
    sum.n = sizes[s] / sizeof(double);
    printSize(sizes[s]);
    for (k = 0; k < nsources; k++) {
      Cost cost;
      sum.source = sources[k];
      sum.out = NULL;
      keepReset(64 * MB);
      cost = measure(runSum, &sum, 1);
      printf("| %.2f (%.1f) ", cost.time * 1e6, cost.faults);
    }
    sum.source = NULL;
    sum.out = (double *)freshGet(sizes[s]);
    printf("| %.2f |\n", measure(runSum, &sum, 1).time * 1e6);
    nl_free(sum.out, sizes[s]);
    fflush(stdout);
  }
  keepReset(0);
}

/* ---- Table 3: (a + b) * c - a / 2, released later ----------------------- */

/* The results of numlu wait for the garbage collector, which comes after
   64 MB of them (design #212); here a list takes its place */
typedef struct Expr {
  const Source *source;         /* NULL: into out[0] and out[1] */
  size_t n;
  size_t wait;                  /* bytes of garbage that are collected */
  double *out[2];
  void **garbage;
  size_t ngarbage;
  double check;                 /* sum of some elements of the result */
} Expr;

static void collect(Expr *e) {
  size_t size = e->n * sizeof(double);
  while (e->ngarbage > 0)
    e->source->put(e->garbage[--e->ngarbage], size);
}

static void runExpr(void *arg, int64_t count) {
  Expr *e = (Expr *)arg;
  size_t n = e->n, size = n * sizeof(double);
  int k;
  while (count-- > 0) {
    double *t[4];
    if (e->source == NULL) {
      t[0] = t[1] = t[3] = e->out[0];
      t[2] = e->out[1];
      add(n, a, b, t[0]);
      mul(n, t[0], c, t[1]);
      divide(n, a, 2.0, t[2]);
      sub(n, t[1], t[2], t[3]);
    }
    else {
      t[0] = (double *)e->source->get(size);
      add(n, a, b, t[0]);
      t[1] = (double *)e->source->get(size);
      mul(n, t[0], c, t[1]);
      t[2] = (double *)e->source->get(size);
      divide(n, a, 2.0, t[2]);
      t[3] = (double *)e->source->get(size);
      sub(n, t[1], t[2], t[3]);
      for (k = 0; k < 4; k++)
        e->garbage[e->ngarbage++] = t[k];
    }
    e->check = t[3][0] + t[3][n / 2] + t[3][n - 1];
    if (e->source != NULL && e->ngarbage * (size + 128) > e->wait)
      collect(e);
  }
}

static void tableExpr(const size_t *elements, int ncols) {
  static const struct {
    const char *name;
    const Source *source;
    size_t wait, limit;
  } ROWS[] = {
    {"fresh, garbage of 64 MB (numlu today)", &FRESH, 64 * MB, 0},
    {"fresh, garbage of 4 MB", &FRESH, 4 * MB, 0},
    {"fresh, released at once", &FRESH, 0, 0},
    {"all kept, garbage of 64 MB", &KEPT, 64 * MB, 256 * MB},
    {"kept up to 16 MB, garbage of 64 MB", &KEPT, 64 * MB, 16 * MB},
    {"all kept, garbage of 4 MB", &KEPT, 4 * MB, 256 * MB},
    {"all kept, released at once", &KEPT, 0, 256 * MB},
    {"{out}", NULL, 0, 0},
  };
  int r, k;
  printf("\n**3. (a + b) * c - a / 2** (us, in brackets the page faults)"
         "\n\n| memory ");
  for (k = 0; k < ncols; k++)
    printf("| %zu elements ", elements[k]);
  printf("|\n|---|");
  for (k = 0; k < ncols; k++)
    printf("---|");
  printf("\n");
  for (r = 0; r < COUNT(ROWS); r++) {
    printf("| %s ", ROWS[r].name);
    for (k = 0; k < ncols; k++) {
      size_t n = elements[k], size = n * sizeof(double);
      double want = 0;
      size_t at[3], cycle;
      Expr e;
      Cost cost;
      int i;
      memset(&e, 0, sizeof e);
      e.source = ROWS[r].source;
      e.n = n;
      e.wait = ROWS[r].wait;
      if (e.source == NULL) {
        e.out[0] = (double *)freshGet(size);
        e.out[1] = (double *)freshGet(size);
      }
      cycle = e.wait / (4 * (size + 128)) + 1; /* calls until collect */
      e.garbage = (void **)failIfNull(malloc(4 * cycle * sizeof(void *)));
      keepReset(ROWS[r].limit);
      cost = measure(runExpr, &e, (int64_t)cycle);
      if (e.source == NULL) {
        nl_free(e.out[0], size);
        nl_free(e.out[1], size);
      }
      else
        collect(&e);
      free(e.garbage);
      at[0] = 0;
      at[1] = n / 2;
      at[2] = n - 1;
      for (i = 0; i < 3; i++)
        want += (a[at[i]] + b[at[i]]) * c[at[i]] - a[at[i]] / 2;
      NL_CHECK_MSG(fabs(e.check - want) < 1e-12, "%s, %zu elements: %.17g, "
                   "expected %.17g", ROWS[r].name, n, e.check, want);
      printf("| %.2f (%.1f) ", cost.time * 1e6, cost.faults);
      fflush(stdout);
    }
    printf("|\n");
  }
  keepReset(0);
}

/* ---- Table 4: several threads at once ----------------------------------- */

#define MAXTHREADS 4

typedef struct Team {
  Sum sum;
  int nthreads;
  int64_t count;
  nl_AtomicI64 ready, go;
} Team;

static void teamMember(void *arg) {
  Team *t = (Team *)arg;
  nl_atomicFetchAdd(&t->ready, 1);
  while (nl_atomicLoad(&t->go) == 0)
    nlt_sleepMs(0);
  runSum(&t->sum, t->count);
}

/* Every thread makes count calls */
static void runTeam(void *arg, int64_t count) {
  Team *t = (Team *)arg;
  nlt_Thread th[MAXTHREADS];
  int k;
  t->count = count;
  nl_atomicStore(&t->ready, 0);
  nl_atomicStore(&t->go, 0);
  for (k = 0; k < t->nthreads; k++)
    if (!nlt_threadStart(&th[k], teamMember, t)) {
      fprintf(stderr, "bench_memory: no thread\n");
      exit(2);
    }
  while (nl_atomicLoad(&t->ready) < t->nthreads)
    nlt_sleepMs(0);
  nl_atomicStore(&t->go, 1);
  for (k = 0; k < t->nthreads; k++)
    nlt_threadJoin(th[k]);
}

static void tableThreads(const size_t *elements, int nsizes) {
  static const int THREADS[] = {1, 2, 4};
  static const Source *const SOURCES[] = {&FRESH, &KEPT};
  static const char *const NAMES[] = {"fresh", "kept"};
  int s, k, i;
  printf("\n**4. A + B in several threads at once, the results released at "
         "once** (us per call of a thread)\n\n| elements | memory ");
  for (i = 0; i < COUNT(THREADS); i++)
    printf("| %d thread%s ", THREADS[i], THREADS[i] > 1 ? "s" : "");
  printf("|\n|---|---|---|---|---|\n");
  for (s = 0; s < nsizes; s++)
    for (k = 0; k < COUNT(SOURCES); k++) {
      printf("| %zu | %s ", elements[s], NAMES[k]);
      for (i = 0; i < COUNT(THREADS); i++) {
        Team t;
        memset(&t, 0, sizeof t);
        t.sum.source = SOURCES[k];
        t.sum.n = elements[s];
        t.nthreads = THREADS[i];
        keepReset(64 * MB);
        printf("| %.2f ", measure(runTeam, &t, 1).time * 1e6);
        fflush(stdout);
      }
      printf("|\n");
    }
  keepReset(0);
}

/* ---- Main program ------------------------------------------------------- */

int main(void) {
  static const size_t SIZES[] = {
    1 * KB, 4 * KB, 16 * KB, 32 * KB, 80 * KB, 256 * KB, 512 * KB, 1 * MB,
    8 * MB, 64 * MB
  };
  static const size_t ELEMENTS[] = {1000, 10000, 100000, 1000000};
  static const size_t THREAD_ELEMENTS[] = {10000, 1000000};
  const Source *sources[3] = {&FRESH, &KEPT, NULL};
  const char *names[3] = {"fresh", "kept", "patient heap"};
  int nsources = 2;
  size_t n = 64 * MB / sizeof(double), i;
  double start = now();
#if defined(_WIN32)
  char cpu[256];
  DWORD len = GetEnvironmentVariableA("PROCESSOR_IDENTIFIER", cpu,
                                      (DWORD)sizeof cpu);
  printf("CPU: %s\n", len > 0 && len < sizeof cpu ? cpu : "unknown");
  if (patientInit())
    sources[nsources++] = &PATIENT;
  else
    printf("RtlCreateHeap failed: no column \"patient heap\"\n");
#endif
  printf("Page size: %zu bytes\n", pageSize());
  a = (double *)freshGet(n * sizeof(double));
  b = (double *)freshGet(n * sizeof(double));
  c = (double *)freshGet(n * sizeof(double));
  for (i = 0; i < n; i++) {
    a[i] = (double)(i % 1000) * 0.001;
    b[i] = (double)(i % 777) * 0.002;
    c[i] = (double)(i % 501) * 0.003;
  }
  tableSteps(SIZES, COUNT(SIZES));
  tableSum(sources, names, nsources, SIZES, COUNT(SIZES));
  tableExpr(ELEMENTS, COUNT(ELEMENTS));
  tableThreads(THREAD_ELEMENTS, COUNT(THREAD_ELEMENTS));
  nl_free(a, n * sizeof(double));
  nl_free(b, n * sizeof(double));
  nl_free(c, n * sizeof(double));
  printf("\n%.0f s\n", now() - start);
  return nlt_finish();
}
