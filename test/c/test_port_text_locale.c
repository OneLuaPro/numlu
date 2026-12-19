/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_port_text_locale.c - numbers and text under a German process locale
** (port-text; design section 13, #174, #237)
**
**   test_port_text_locale <module textmod> <locale name>
**
** The program sets the process locale to <locale name> (de_DE.UTF-8 on
** Linux, de-DE on Windows), checks that its own C runtime now writes and
** reads a decimal comma, and then calls the functions of nlport.h inside
** the module textmod, which is built like numlu: they must still write
** and read a decimal point. On Linux the module shares the C library with
** the program and is protected by uselocale; on Windows it has its own C
** runtime (/MT), whose locale stays "C". On Linux threads with a German
** locale of their own (uselocale) call it at the same time and must find
** their locale unchanged afterwards. If the locale is missing, the
** program says so and returns 77, which CTest shows as "Skipped".
*/

#include "nlport.h"

#include <errno.h>
#include <locale.h>
#include <math.h>                 /* isfinite, INFINITY: no libm */

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "nltest.h"

#define SKIPPED 77

typedef int (*ToTextFn)(char *buf, size_t size, double v, char conv,
                        int precision);
typedef int (*ToDoubleFn)(const char *s, size_t len, double *v);
typedef void (*ErrorTextFn)(int errnum, char *buf, size_t size);

static ToTextFn toText;
static ToDoubleFn toDouble;
static ErrorTextFn errorText;
static const char *localeName;

/* ---- Loading the module -------------------------------------------------- */

#if defined(_WIN32)
static void *loadSymbol(const char *path, const char *name) {
  static HMODULE m;
  FARPROC f;
  void *p;
  if (m == NULL) {
    char np[4096];
    size_t i;
    /* LoadLibraryA wants backslashes in a full path */
    for (i = 0; i + 1 < sizeof np && path[i] != '\0'; i++)
      np[i] = path[i] == '/' ? '\\' : path[i];
    np[i] = '\0';
    m = LoadLibraryA(np);
    if (m == NULL)
      return NULL;
  }
  f = GetProcAddress(m, name);
  memcpy(&p, &f, sizeof p);
  return p;
}
#else
static void *loadSymbol(const char *path, const char *name) {
  static void *m;
  if (m == NULL)
    m = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  return m != NULL ? dlsym(m, name) : NULL;
}
#endif

static int loadModule(const char *path) {
  void *p;
  p = loadSymbol(path, "textmodToText");
  memcpy(&toText, &p, sizeof p);
  p = loadSymbol(path, "textmodToDouble");
  memcpy(&toDouble, &p, sizeof p);
  p = loadSymbol(path, "textmodErrorText");
  memcpy(&errorText, &p, sizeof p);
  return toText != NULL && toDouble != NULL && errorText != NULL;
}

/* ---- Helpers ------------------------------------------------------------- */

static uint64_t rngNext(uint64_t *s) {
  /* splitmix64 */
  uint64_t z = (*s += 0x9E3779B97F4A7C15u);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
  return z ^ (z >> 31);
}

static uint64_t toBits(double d) {
  uint64_t u;
  memcpy(&u, &d, sizeof u);
  return u;
}

/* A random finite double from random bits */
static double rndDouble(uint64_t *s) {
  for (;;) {
    uint64_t u = rngNext(s);
    double d;
    memcpy(&d, &u, sizeof d);
    if (isfinite(d))
      return d;
  }
}

/* n random doubles through the module, with %.17g and in the shortest
   form; the number of failures */
static int roundTrips(uint64_t seed, int n) {
  char buf[NL_DOUBLE_TEXT_SIZE];
  int i, k, fails = 0;
  for (i = 0; i < n; i++) {
    double v = rndDouble(&seed);
    for (k = 0; k < 2; k++) {
      double back = 0.0;
      int len = toText(buf, sizeof buf, v, 'g', k == 0 ? 17 : NL_SHORTEST);
      if (len == 0 || strchr(buf, ',') != NULL
          || !toDouble(buf, (size_t)len, &back)
          || toBits(back) != toBits(v))
        fails++;
    }
  }
  return fails;
}

/* 1 if the C runtime of this program writes and reads a decimal comma */
static int ownRuntimeUsesComma(void) {
  char buf[32];
  snprintf(buf, sizeof buf, "%g", 0.5);
  return strcmp(buf, "0,5") == 0 && strtod("3,5", NULL) == 3.5
    && strtod("3.5", NULL) == 3.0;
}

/* ---- Tests ------------------------------------------------------------- */

static void testProcessLocale(void) {
  char buf[NL_DOUBLE_TEXT_SIZE];
  double v = 0.0;
  int fails;
  /* the danger is real: the program's own C runtime uses a comma */
  NL_CHECK_MSG(ownRuntimeUsesComma(),
               "the locale %s does not use a decimal comma", localeName);

  /* the module still writes and reads a point */
  NL_CHECK(toText(buf, sizeof buf, 0.5, 'g', 17) == 3);
  NL_CHECK_STR(buf, "0.5");
  NL_CHECK(toText(buf, sizeof buf, 1234567.5, 'f', 1) > 0);
  NL_CHECK_STR(buf, "1234567.5");
  NL_CHECK(toText(buf, sizeof buf, 0.1, 'e', 3) > 0);
  NL_CHECK_STR(buf, "1.000e-01");
  NL_CHECK(toText(buf, sizeof buf, 0.1, 'g', NL_SHORTEST) > 0);
  NL_CHECK_STR(buf, "0.1");
  NL_CHECK(toText(buf, sizeof buf, -INFINITY, 'f', 2) > 0);
  NL_CHECK_STR(buf, "-inf");
  NL_CHECK(toDouble("3.5", 3, &v) == 1);
  NL_CHECK_F64(v, ==, 3.5);
  v = 0.0;
  NL_CHECK(toDouble("3,5", 3, &v) == 0);
  NL_CHECK_F64(v, ==, 0.0);
  NL_CHECK(toDouble("-1.25e-3", 8, &v) == 1);
  NL_CHECK_F64(v, ==, -1.25e-3);
  NL_CHECK(toDouble("Infinity", 8, &v) == 1);
  NL_CHECK_F64(v, ==, INFINITY);

  /* error texts in English */
  errorText(ENOENT, buf, NL_ERROR_TEXT_SIZE);
  NL_CHECK_STR(buf, "No such file or directory");

  fails = roundTrips(7, 100000);
  NL_CHECK_MSG(fails == 0, "%d of 200000 round trips failed", fails);
  printf("info: 100000 doubles with %%.17g and in the shortest form read "
         "back bit for bit under %s\n", localeName);

  /* the call left the process locale alone */
  NL_CHECK(ownRuntimeUsesComma());
}

/* ---- Threads ------------------------------------------------------------- */

#define NTHREADS 8

typedef struct ThreadArg {
  uint64_t seed;
  int ownLocale;                  /* Linux: a German locale of its own */
  int fails;
  int localeKept;
} ThreadArg;

static void worker(void *p) {
  ThreadArg *a = p;
#if !defined(_WIN32)
  locale_t own = (locale_t)0;
  if (a->ownLocale) {
    own = newlocale(LC_ALL_MASK, localeName, (locale_t)0);
    if (own == (locale_t)0) {
      a->fails = -1;
      return;
    }
    uselocale(own);
  }
#endif
  a->fails = roundTrips(a->seed, 5000);
  a->localeKept = ownRuntimeUsesComma();
#if !defined(_WIN32)
  if (own != (locale_t)0) {
    uselocale(LC_GLOBAL_LOCALE);
    freelocale(own);
  }
#endif
}

static void testThreads(void) {
  nlt_Thread t[NTHREADS];
  ThreadArg a[NTHREADS];
  int i, started = 0;
  for (i = 0; i < NTHREADS; i++) {
    a[i].seed = (uint64_t)i + 100;
#if defined(_WIN32)
    a[i].ownLocale = 0;
#else
    a[i].ownLocale = i % 2;
#endif
    a[i].fails = 0;
    a[i].localeKept = 0;
    if (!nlt_threadStart(&t[i], worker, &a[i]))
      break;
    started++;
  }
  NL_CHECK_I64(started, ==, NTHREADS);
  for (i = 0; i < started; i++) {
    nlt_threadJoin(t[i]);
    NL_CHECK_MSG(a[i].fails == 0, "thread %d (own locale %d): %d "
                 "failures", i, a[i].ownLocale, a[i].fails);
    NL_CHECK_MSG(a[i].localeKept, "thread %d (own locale %d) lost its "
                 "locale", i, a[i].ownLocale);
  }
}

int main(int argc, char **argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s <module textmod> <locale name>\n", argv[0]);
    return EXIT_FAILURE;
  }
  localeName = argv[2];
  NL_CHECK_MSG(loadModule(argv[1]), "load %s", argv[1]);
  if (toText == NULL || toDouble == NULL || errorText == NULL)
    return nlt_finish();
  if (setlocale(LC_ALL, localeName) == NULL) {
    printf("skipped: the locale %s is not installed (on Linux: "
           "localedef -i de_DE -f UTF-8 de_DE.UTF-8, as "
           "tools/linux-deps.sh does)\n", localeName);
    return SKIPPED;
  }
  NL_RUN(testProcessLocale);
  NL_RUN(testThreads);
  return nlt_finish();
}
