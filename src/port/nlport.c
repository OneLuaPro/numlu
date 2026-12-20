/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlport.c - the portability layer: allocation, once function,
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
#if defined(NL_TEST_HOOKS)
  if (failThisAttempt())
    return NULL;
#endif
#if defined(_WIN32)
  return _aligned_malloc(bytes, NL_ALIGN);
#else
  return aligned_alloc(NL_ALIGN, bytes);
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

void *nl_alloc(size_t size, const nl_LowMemory *lowMemory) {
  size_t bytes = nl_allocSize(size);
  void *p;
  if (bytes == 0)
    return NULL;
  p = rawAlloc(bytes);
  if (p == NULL && lowMemory != NULL && lowMemory->fn != NULL) {
    lowMemory->fn(lowMemory->ud);
    p = rawAlloc(bytes);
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
  if (p == NULL)
    return;
#if defined(_WIN32)
  _aligned_free(p);
#else
  free(p);
#endif
  nl_atomicFetchAdd(&liveBytes, -(int64_t)nl_allocSize(size));
  nl_atomicFetchAdd(&liveBuffers, -1);
}

void nl_memStats(nl_MemStats *stats) {
  stats->liveBytes = nl_atomicLoad(&liveBytes);
  stats->liveBuffers = nl_atomicLoad(&liveBuffers);
  stats->peakBytes = nl_atomicLoad(&peakBytes);
  stats->peakBuffers = nl_atomicLoad(&peakBuffers);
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
