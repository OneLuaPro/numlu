/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nltest.h - the test framework of numlu's C tests (design #40; G32)
**
** One test program per file of the core, without Lua and without a
** third-party library. Each test is a function; main runs them with
** NL_RUN and returns nlt_finish():
**
**   #include "nltest.h"
**
**   static void testShape(void) {
**     NL_CHECK(nDim == 2);
**     NL_CHECK_I64(size, ==, 12);
**   }
**
**   int main(void) {
**     NL_RUN(testShape);
**     return nlt_finish();
**   }
**
** A failed check prints "<file>:<line>: check failed: <text>" to stderr,
** in the form Emacs' compilation mode jumps to, counts the failure and
** goes on. nlt_finish prints the number of checks and failures and
** returns EXIT_FAILURE if a check failed or no check ran at all, so CTest
** counts the program as failed. The counters are atomic, so threads of a
** test may check too.
**
** Include this header in exactly one .c file per test program: the
** counters are static.
*/

#ifndef NLTEST_H
#define NLTEST_H

#include <inttypes.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>              /* _beginthreadex */
#else
#include <pthread.h>
#include <time.h>                 /* nanosleep */
#endif

static atomic_llong nltChecks;
static atomic_llong nltFailures;

/* Counts a failed check and prints where it failed; fmt describes it */
static void nlt_fail(const char *file, int line, const char *fmt, ...) {
  va_list ap;
  atomic_fetch_add(&nltFailures, 1);
  fprintf(stderr, "%s:%d: check failed: ", file, line);
  va_start(ap, fmt);
  vfprintf(stderr, fmt, ap);
  va_end(ap);
  fputc('\n', stderr);
  fflush(stderr);
}

/* Counts a check; returns ok */
static int nlt_count(int ok) {
  atomic_fetch_add(&nltChecks, 1);
  return ok;
}

/* Prints the summary; EXIT_FAILURE if a check failed or none ran */
static int nlt_finish(void) {
  long long checks = atomic_load(&nltChecks);
  long long failures = atomic_load(&nltFailures);
  if (checks == 0) {
    fprintf(stderr, "nltest: no check ran\n");
    return EXIT_FAILURE;
  }
  if (failures > 0) {
    fprintf(stderr, "nltest: %lld of %lld checks failed\n",
            failures, checks);
    return EXIT_FAILURE;
  }
  printf("nltest: %lld checks passed\n", checks);
  return EXIT_SUCCESS;
}

/* NL_RUN(fn): runs the test function fn (void fn(void)) */
#define NL_RUN(fn)                                                      \
  do {                                                                  \
    printf("run %s\n", #fn);                                            \
    fflush(stdout);                                                     \
    fn();                                                               \
  } while (0)

/* NL_CHECK(cond): cond must be true */
#define NL_CHECK(cond)                                                  \
  do {                                                                  \
    if (!nlt_count((cond) ? 1 : 0))                                     \
      nlt_fail(__FILE__, __LINE__, "%s", #cond);                        \
  } while (0)

/* NL_CHECK_MSG(cond, fmt, ...): as NL_CHECK, with a printf-style text
   instead of the condition */
#define NL_CHECK_MSG(cond, ...)                                         \
  do {                                                                  \
    if (!nlt_count((cond) ? 1 : 0))                                     \
      nlt_fail(__FILE__, __LINE__, __VA_ARGS__);                        \
  } while (0)

/* NL_CHECK_I64(a, op, b): a op b as int64_t, e.g. NL_CHECK_I64(n, <, 4);
   a and b are evaluated once and printed on failure */
#define NL_CHECK_I64(a, op, b)                                          \
  do {                                                                  \
    int64_t nltA_ = (int64_t)(a), nltB_ = (int64_t)(b);                 \
    if (!nlt_count(nltA_ op nltB_))                                     \
      nlt_fail(__FILE__, __LINE__,                                      \
               "%s %s %s (%" PRId64 " %s %" PRId64 ")",                 \
               #a, #op, #b, nltA_, #op, nltB_);                         \
  } while (0)

/* NL_CHECK_U64(a, op, b): a op b as uint64_t, printed in hexadecimal */
#define NL_CHECK_U64(a, op, b)                                          \
  do {                                                                  \
    uint64_t nltA_ = (uint64_t)(a), nltB_ = (uint64_t)(b);              \
    if (!nlt_count(nltA_ op nltB_))                                     \
      nlt_fail(__FILE__, __LINE__,                                      \
               "%s %s %s (0x%016" PRIx64 " %s 0x%016" PRIx64 ")",       \
               #a, #op, #b, nltA_, #op, nltB_);                         \
  } while (0)

/* NL_CHECK_F64(a, op, b): a op b as double, printed with 17 digits;
   compares exactly, a NaN fails every op except != */
#define NL_CHECK_F64(a, op, b)                                          \
  do {                                                                  \
    double nltA_ = (double)(a), nltB_ = (double)(b);                    \
    if (!nlt_count(nltA_ op nltB_))                                     \
      nlt_fail(__FILE__, __LINE__, "%s %s %s (%.17g %s %.17g)",         \
               #a, #op, #b, nltA_, #op, nltB_);                         \
  } while (0)

/* NL_CHECK_STR(a, b): the strings a and b are equal (NULL only equals
   NULL) */
#define NL_CHECK_STR(a, b)                                              \
  do {                                                                  \
    const char *nltA_ = (a), *nltB_ = (b);                              \
    int nltEq_ = (nltA_ == NULL || nltB_ == NULL)                       \
      ? nltA_ == nltB_ : strcmp(nltA_, nltB_) == 0;                     \
    if (!nlt_count(nltEq_))                                             \
      nlt_fail(__FILE__, __LINE__, "%s equals %s (\"%s\", \"%s\")",     \
               #a, #b, nltA_ ? nltA_ : "(null)",                        \
               nltB_ ? nltB_ : "(null)");                               \
  } while (0)

/* ---- Threads for tests of thread-safe code (port-header) ---------------
** nlt_threadStart(&t, fn, arg) runs fn(arg) in a new native thread and
** returns 1, or 0 if no thread could be started; nlt_threadJoin(t) waits
** for it to end. A test program that uses them links Threads::Threads. */
#if defined(_WIN32)
typedef HANDLE nlt_Thread;
#else
typedef pthread_t nlt_Thread;
#endif

typedef struct nlt_ThreadStart {
  void (*fn)(void *arg);
  void *arg;
} nlt_ThreadStart;

#if defined(_WIN32)
static inline unsigned __stdcall nlt_threadMain(void *p) {
#else
static inline void *nlt_threadMain(void *p) {
#endif
  nlt_ThreadStart s = *(nlt_ThreadStart *)p;
  free(p);
  s.fn(s.arg);
#if defined(_WIN32)
  return 0;
#else
  return NULL;
#endif
}

static inline int nlt_threadStart(nlt_Thread *t, void (*fn)(void *arg),
                                  void *arg) {
  nlt_ThreadStart *s = malloc(sizeof *s);
  if (s == NULL)
    return 0;
  s->fn = fn;
  s->arg = arg;
#if defined(_WIN32)
  /* _beginthreadex, not CreateThread: the thread uses the C runtime */
  *t = (HANDLE)_beginthreadex(NULL, 0, nlt_threadMain, s, 0, NULL);
  if (*t == NULL) {
#else
  if (pthread_create(t, NULL, nlt_threadMain, s) != 0) {
#endif
    free(s);
    return 0;
  }
  return 1;
}

static inline void nlt_threadJoin(nlt_Thread t) {
#if defined(_WIN32)
  WaitForSingleObject(t, INFINITE);
  CloseHandle(t);
#else
  pthread_join(t, NULL);
#endif
}

/* Sleeps for about ms milliseconds */
static inline void nlt_sleepMs(int ms) {
#if defined(_WIN32)
  Sleep((DWORD)ms);
#else
  struct timespec ts;
  ts.tv_sec = ms / 1000;
  ts.tv_nsec = (long)(ms % 1000) * 1000000L;
  nanosleep(&ts, NULL);
#endif
}

#endif
