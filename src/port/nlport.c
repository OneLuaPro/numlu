/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlport.c - the portability layer: allocation with the store of
** released blocks, once function,
** thread-exit hook, entropy and, in a build with tests, the memory of
** the process (see nlport.h). Pinning is in nlpin.c, the one file that
** needs _GNU_SOURCE on Linux.
*/

#include "nlport.h"

#include <stdlib.h>
#if defined(NL_TEST_HOOKS)
#include <stdio.h>                /* /proc/self/status */
#include <string.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>               /* BCryptGenRandom: bcrypt.lib */
#include <malloc.h>               /* _aligned_malloc */
#if defined(NL_TEST_HOOKS)
#define PSAPI_VERSION 2           /* K32GetProcessMemoryInfo: kernel32 */
#include <psapi.h>
#endif
#else
#include <errno.h>
#include <sys/random.h>           /* getrandom: glibc 2.25 */
#include <sys/types.h>
#endif

/* ---- Allocation -------------------------------------------------------- */

/* Larger requests fail at once: offsets in bytes must fit ptrdiff_t */
#define NL_ALLOC_MAX ((size_t)PTRDIFF_MAX - (NL_ALIGN - 1))

static nl_AtomicI64 liveBytes, liveBuffers, peakBytes, peakBuffers;

#if defined(NL_TEST_HOOKS)
static nl_AtomicI64 failCountdown;

void nl_testFailAlloc(int64_t n) {
  nl_atomicStore(&failCountdown, n > 0 ? n : 0);
}

/* 1 if this attempt is the one the test switch makes fail */
static int failThisAttempt(void) {
  int64_t c = nl_atomicLoad(&failCountdown);
  while (c > 0) {
    if (nl_atomicCompareExchange(&failCountdown, &c, c - 1))
      return c == 1;
  }
  return 0;
}
#endif

static void *rawAlloc(size_t bytes) {
#if defined(_WIN32)
  return _aligned_malloc(bytes, NL_ALIGN);
#else
  return aligned_alloc(NL_ALIGN, bytes);
#endif
}

static void rawFree(void *p) {
#if defined(_WIN32)
  _aligned_free(p);
#else
  free(p);
#endif
}

/* Raises *peak to v if v is larger */
static void raisePeak(nl_AtomicI64 *peak, int64_t v) {
  int64_t old = nl_atomicLoad(peak);
  while (old < v && !nl_atomicCompareExchange(peak, &old, v))
    ;
}

size_t nl_allocSize(size_t size) {
  if (size == 0)
    return NL_ALIGN;
  if (size > NL_ALLOC_MAX)
    return 0;
  return (size + (NL_ALIGN - 1)) & ~(size_t)(NL_ALIGN - 1);
}

/* ---- The store of released blocks (design section 6, #288) -------------- */

/* A released block that waits for the next nl_alloc; this record lies in
   the block itself */
typedef struct Kept {
  struct Kept *next, *prev;       /* the blocks of its class, the last
                                     released one first */
  struct Kept *newer, *older;     /* all blocks by their time of release */
  size_t bytes;                   /* its size, keepSize of every size it
                                     serves */
  int64_t since;                  /* keepClock at its release */
} Kept;
_Static_assert(sizeof(Kept) <= NL_ALIGN,
               "the record of a kept block must fit in the smallest block");

/* Sixteen classes per power of two, counted without the NL_ALIGN bytes in
   front of the data of an array (nlbuffer.c), so that an array of 2^k
   bytes is not rounded up. Blocks above 2^CLASS_MAX + NL_ALIGN bytes have
   their exact size and share the last list, which is searched. Blocks below
   2^CLASS_MIN + NL_ALIGN bytes are never kept: the heap of the system
   serves them as fast, and lanes that make many small arrays would wait
   for each other at the lock (measured, #288). */
#define CLASS_BITS 4
#define CLASS_MIN 10              /* 1 KB */
#define CLASS_MAX 26              /* 64 MB */
#define NCLASSES (((CLASS_MAX - CLASS_MIN + 1) << CLASS_BITS) + 1)
#define NO_CLASS (-1)

/* A kept block goes back to the system once KEEP_UNUSED times the limit
   has been released after it (nlport.h) */
#define KEEP_UNUSED 4

/* Under AddressSanitizer and ThreadSanitizer nothing is kept by default:
   they find the use of a released block only if it goes back to them */
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define KEEP_DEFAULT 0
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define KEEP_DEFAULT 0
#endif
#endif
#if !defined(KEEP_DEFAULT)
#define KEEP_DEFAULT NL_KEEP_BYTES
#endif

/* Everything here is read and written only under the lock, except
   keepLimit, which is also read without it. With the limit 0 the store is
   empty. */
static Kept *keptClass[NCLASSES];
static Kept *newestKept, *oldestKept;
static int64_t keptBytes, keptBuffers;
static int64_t keepClock;         /* the bytes released so far; 2^63 are
                                     never reached */
static nl_AtomicI64 keepLimit = KEEP_DEFAULT;

/* For a block below this size a thread does not wait for another one that
   is in the store; it goes to the system instead (with four lanes that made
   arrays of 8 KB, waiting took longer than fresh memory, #288) */
#define KEEP_WAIT ((size_t)64 * 1024)

#if defined(_WIN32)
static SRWLOCK keepMutex = SRWLOCK_INIT;
static void keepLock(void) { AcquireSRWLockExclusive(&keepMutex); }
static int keepTryLock(void) {
  return TryAcquireSRWLockExclusive(&keepMutex) != 0;
}
static void keepUnlock(void) { ReleaseSRWLockExclusive(&keepMutex); }
#else
static pthread_mutex_t keepMutex = PTHREAD_MUTEX_INITIALIZER;
static void keepLock(void) { pthread_mutex_lock(&keepMutex); }
static int keepTryLock(void) {
  return pthread_mutex_trylock(&keepMutex) == 0;
}
static void keepUnlock(void) { pthread_mutex_unlock(&keepMutex); }
#endif

/* The lock for a block of this size: 1, or 0 if it is not worth waiting */
static int keepLockFor(size_t bytes) {
  if (bytes < KEEP_WAIT)
    return keepTryLock();
  keepLock();
  return 1;
}

/* The size of the block that serves a request of bytes = nl_allocSize(size),
   and its class or NO_CLASS. It depends on bytes alone, never on the limit,
   because nl_free computes the size of a block again from the size it is
   given. */
static size_t keepSize(size_t bytes, int *class) {
  size_t data = bytes - NL_ALIGN, unit;
  int e = CLASS_MIN;
  if (data < (size_t)1 << CLASS_MIN) {
    *class = NO_CLASS;
    return bytes;
  }
  if (data > (size_t)1 << CLASS_MAX) {
    *class = NCLASSES - 1;
    return bytes;
  }
  while (data >> (e + 1) != 0)    /* 2^e <= data < 2^(e + 1) */
    e++;
  unit = (size_t)1 << (e - CLASS_BITS);
  data = (data + unit - 1) & ~(unit - 1);
  /* data == 2^(e + 1) after rounding up gives the first class of e + 1 */
  *class = ((e - CLASS_MIN) << CLASS_BITS) + (int)(data / unit)
    - (1 << CLASS_BITS);
  return data + NL_ALIGN;
}

/* Takes a block out of the store; under the lock */
static void unlinkKept(Kept *k, int class) {
  if (k->prev != NULL)
    k->prev->next = k->next;
  else
    keptClass[class] = k->next;
  if (k->next != NULL)
    k->next->prev = k->prev;
  if (k->newer != NULL)
    k->newer->older = k->older;
  else
    newestKept = k->older;
  if (k->older != NULL)
    k->older->newer = k->newer;
  else
    oldestKept = k->newer;
  keptBytes -= (int64_t)k->bytes;
  keptBuffers--;
}

/* Takes out the oldest blocks while the store holds more than limit bytes
   or the oldest one has not been used for a long time; under the lock.
   Returns them as a list through next, for freeList after the lock. */
static Kept *trimKept(int64_t limit) {
  int64_t unused = limit > INT64_MAX / KEEP_UNUSED ? INT64_MAX
    : limit * KEEP_UNUSED;
  Kept *list = NULL, *k;
  while ((k = oldestKept) != NULL
         && (keptBytes > limit || keepClock - k->since > unused)) {
    int class;
    (void)keepSize(k->bytes, &class);
    unlinkKept(k, class);
    k->next = list;
    list = k;
  }
  return list;
}

static void freeList(Kept *k) {
  while (k != NULL) {
    Kept *next = k->next;
    rawFree(k);
    k = next;
  }
}

/* A kept block of this size, or NULL */
static void *takeKept(size_t bytes, int class) {
  Kept *k;
  if (class == NO_CLASS || nl_atomicLoad(&keepLimit) == 0
      || !keepLockFor(bytes))
    return NULL;
  k = keptClass[class];
  while (k != NULL && k->bytes != bytes)  /* only in the last list */
    k = k->next;
  if (k != NULL)
    unlinkKept(k, class);
  keepUnlock();
  return k;
}

/* Keeps a released block or gives it back to the system */
static void putKept(void *p, size_t bytes, int class) {
  int64_t size = (int64_t)bytes, limit;
  Kept *k = (Kept *)p, *list;
  if (class == NO_CLASS || nl_atomicLoad(&keepLimit) == 0
      || !keepLockFor(bytes)) {
    rawFree(p);
    return;
  }
  limit = nl_atomicLoad(&keepLimit);
  keepClock += size;
  if (size <= limit) {
    k->bytes = bytes;
    k->since = keepClock;
    k->prev = NULL;
    k->next = keptClass[class];
    if (k->next != NULL)
      k->next->prev = k;
    keptClass[class] = k;
    k->newer = NULL;
    k->older = newestKept;
    if (k->older != NULL)
      k->older->newer = k;
    else
      oldestKept = k;
    newestKept = k;
    keptBytes += size;
    keptBuffers++;
    p = NULL;
  }
  list = trimKept(limit);
  keepUnlock();
  if (p != NULL)
    rawFree(p);
  freeList(list);
}

int64_t nl_keepLimit(void) {
  return nl_atomicLoad(&keepLimit);
}

void nl_setKeepLimit(int64_t limit) {
  Kept *list;
  if (limit < 0)
    limit = 0;
  keepLock();
  nl_atomicStore(&keepLimit, limit);
  list = trimKept(limit);
  keepUnlock();
  freeList(list);
}

int nl_keepEmpty(void) {
  Kept *list;
  int empty;
  keepLock();
  list = trimKept(0);
  keepUnlock();
  empty = list == NULL;
  freeList(list);
  return !empty;
}

/* One attempt of nl_alloc: a kept block, a new one, and a new one again
   after the kept blocks have gone back to the system */
static void *attempt(size_t bytes, int class) {
  void *p;
#if defined(NL_TEST_HOOKS)
  if (failThisAttempt())
    return NULL;
#endif
  p = takeKept(bytes, class);
  if (p == NULL)
    p = rawAlloc(bytes);
  if (p == NULL && nl_keepEmpty())
    p = rawAlloc(bytes);
  return p;
}

void *nl_alloc(size_t size, const nl_LowMemory *lowMemory) {
  size_t bytes = nl_allocSize(size), block;
  int class;
  void *p;
  if (bytes == 0)
    return NULL;
  block = keepSize(bytes, &class);
  p = attempt(block, class);
  if (p == NULL && lowMemory != NULL && lowMemory->fn != NULL) {
    lowMemory->fn(lowMemory->ud);
    p = attempt(block, class);
  }
  if (p != NULL) {
    /* bytes <= PTRDIFF_MAX, see NL_ALLOC_MAX */
    raisePeak(&peakBytes,
              nl_atomicFetchAdd(&liveBytes, (int64_t)bytes)
              + (int64_t)bytes);
    raisePeak(&peakBuffers, nl_atomicFetchAdd(&liveBuffers, 1) + 1);
  }
  return p;
}

void nl_free(void *p, size_t size) {
  size_t bytes = nl_allocSize(size), block;
  int class;
  if (p == NULL)
    return;
  block = keepSize(bytes, &class);
  putKept(p, block, class);
  nl_atomicFetchAdd(&liveBytes, -(int64_t)bytes);
  nl_atomicFetchAdd(&liveBuffers, -1);
}

void nl_memStats(nl_MemStats *stats) {
  stats->liveBytes = nl_atomicLoad(&liveBytes);
  stats->liveBuffers = nl_atomicLoad(&liveBuffers);
  stats->peakBytes = nl_atomicLoad(&peakBytes);
  stats->peakBuffers = nl_atomicLoad(&peakBuffers);
  keepLock();
  stats->keptBytes = keptBytes;
  stats->keptBuffers = keptBuffers;
  keepUnlock();
}

void nl_memResetPeaks(void) {
  nl_atomicStore(&peakBytes, nl_atomicLoad(&liveBytes));
  nl_atomicStore(&peakBuffers, nl_atomicLoad(&liveBuffers));
}

/* ---- Once function ----------------------------------------------------- */

#if defined(_WIN32)

_Static_assert(sizeof(nl_OnceFlag) == sizeof(INIT_ONCE),
               "nl_OnceFlag must have the size of INIT_ONCE");

typedef struct OnceCall {
  void (*fn)(void);
} OnceCall;

static BOOL CALLBACK onceTrampoline(PINIT_ONCE once, PVOID param,
                                    PVOID *context) {
  (void)once;
  (void)context;
  ((const OnceCall *)param)->fn();
  return TRUE;                  /* FALSE would let the next caller run fn */
}

void nl_once(nl_OnceFlag *flag, void (*fn)(void)) {
  OnceCall call;
  call.fn = fn;
  InitOnceExecuteOnce((PINIT_ONCE)(void *)flag, onceTrampoline, &call,
                      NULL);
}

#else

void nl_once(nl_OnceFlag *flag, void (*fn)(void)) {
  pthread_once(flag, fn);
}

#endif

/* ---- Thread-exit hook -------------------------------------------------- */

/* The slot and onExit are written once by nl_threadHookInit before it
   sets hookReady; nl_threadHookArm reads them only after it has seen
   hookReady, so they need no atomics of their own */
static atomic_int hookReady;
static void (*hookExit)(void);
static const char hookMark = 1;   /* the non-NULL value of an armed slot */

#if defined(_WIN32)

static DWORD hookSlot = FLS_OUT_OF_INDEXES;

/* Runs when a fiber or thread with a non-NULL slot ends */
static void WINAPI hookCallback(PVOID value) {
  if (value != NULL)
    hookExit();
}

int nl_threadHookInit(void (*onExit)(void)) {
  if (atomic_load(&hookReady))
    return 1;
  hookExit = onExit;
  hookSlot = FlsAlloc(hookCallback);
  if (hookSlot == FLS_OUT_OF_INDEXES)
    return 0;
  atomic_store(&hookReady, 1);
  return 1;
}

int nl_threadHookArm(void) {
  if (!atomic_load(&hookReady))
    return 0;
  if (FlsGetValue(hookSlot) != NULL)
    return 1;
  return FlsSetValue(hookSlot, (PVOID)&hookMark) ? 1 : 0;
}

#else

static pthread_key_t hookSlot;

/* pthread runs a destructor only for a non-NULL value */
static void hookCallback(void *value) {
  (void)value;
  hookExit();
}

int nl_threadHookInit(void (*onExit)(void)) {
  if (atomic_load(&hookReady))
    return 1;
  hookExit = onExit;
  if (pthread_key_create(&hookSlot, hookCallback) != 0)
    return 0;
  atomic_store(&hookReady, 1);
  return 1;
}

int nl_threadHookArm(void) {
  if (!atomic_load(&hookReady))
    return 0;
  if (pthread_getspecific(hookSlot) != NULL)
    return 1;
  return pthread_setspecific(hookSlot, &hookMark) == 0;
}

#endif

/* ---- Entropy ----------------------------------------------------------- */

int nl_entropy(void *buf, size_t size) {
  unsigned char *p = buf;
  while (size > 0) {
    /* BCryptGenRandom takes a ULONG; getrandom fills up to 256 bytes
       without being interrupted */
    size_t chunk = size < 256 ? size : 256;
#if defined(_WIN32)
    if (!BCRYPT_SUCCESS(BCryptGenRandom(NULL, p, (ULONG)chunk,
                                        BCRYPT_USE_SYSTEM_PREFERRED_RNG)))
      return 0;
#else
    ssize_t n = getrandom(p, chunk, 0);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return 0;
    }
    chunk = (size_t)n;
#endif
    p += chunk;
    size -= chunk;
  }
  return 1;
}

/* ---- Memory of the process (test only) --------------------------------- */

#if defined(NL_TEST_HOOKS)
#if !defined(_WIN32)
/* The value of the line "<key>:" of /proc/self/status (kB) in bytes, or
   -1 */
static int64_t statusBytes(const char *text, const char *key) {
  size_t len = strlen(key);
  const char *p = text;
  while ((p = strstr(p, key)) != NULL) {
    if ((p == text || p[-1] == '\n') && p[len] == ':')
      return (int64_t)strtoll(p + len + 1, NULL, 10) * 1024;
    p += len;
  }
  return -1;
}
#endif

int nl_testProcessMemory(int64_t *resident, int64_t *privateBytes) {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS_EX pmc;
  memset(&pmc, 0, sizeof pmc);
  pmc.cb = sizeof pmc;
  if (K32GetProcessMemoryInfo(GetCurrentProcess(),
                              (PROCESS_MEMORY_COUNTERS *)&pmc, sizeof pmc)) {
    *resident = (int64_t)pmc.WorkingSetSize;
    *privateBytes = (int64_t)pmc.PrivateUsage;
    return 1;
  }
#else
  char text[8192];
  FILE *f = fopen("/proc/self/status", "r");
  if (f != NULL) {
    size_t n = fread(text, 1, sizeof text - 1, f);
    fclose(f);
    text[n] = '\0';
    *resident = statusBytes(text, "VmRSS");
    *privateBytes = statusBytes(text, "RssAnon");
    if (*resident >= 0 && *privateBytes >= 0)
      return 1;
  }
#endif
  *resident = -1;
  *privateBytes = -1;
  return 0;
}
#endif
