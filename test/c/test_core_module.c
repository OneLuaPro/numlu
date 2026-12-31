/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_core_module.c - the core in a module built like numlu.so
** (test-linux-core; design sections 4 and 14, #243; G34, G59)
**
**   test_core_module <module>
**
** The module is coremod.c, which holds the whole core and the
** portability layer. The test loads it, calls its one function marked
** NL_EXPORT, which walks the core once, and checks that no function or
** table of the core or of the portability layer can be found in it: on
** Linux -fvisibility=hidden of numlu::options hides them, on Windows
** nothing is exported without __declspec(dllexport). On Linux it also
** checks that -z nodelete of numlu::module keeps the module loaded. The
** CTest test test_core_module_exports (Linux) reads the whole dynamic
** symbol table of the module with nm.
*/

#include "nlport.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <string.h>

#include "nlkernel.h"
#include "nltest.h"

typedef int64_t (*RunFn)(void);

static const char *modulePath;

/* Functions and tables with external linkage in the core and in the
   portability layer (the static inline helpers of the headers have no
   symbol anyway) */
static const char *const hidden[] = {
  "nl_alloc", "nl_free", "nl_allocSize", "nl_memStats",
  "nl_memResetPeaks", "nl_testFailAlloc", "nl_once", "nl_entropy",
  "nl_threadHookInit", "nl_threadHookArm", "nl_pinModuleOf",
  "nl_pinModuleOfFunction", "nl_pinSelf", "nl_textInit",
  "nl_doubleToText", "nl_textToDouble", "nl_errorText", "nl_dtype",
  "nl_dtypeFromName", "nl_dtypePromote", "nl_dtypeSameKind",
  "nl_dtypeOfKind", "nl_testDtypePromoteTable", "nl_bufferNew",
  "nl_bufferFromForeign", "nl_bufferRetain", "nl_bufferRelease",
  "nl_bufferRefs", "nl_bufferForeignStats", "nl_arrayCheckShape",
  "nl_arrayFortranStrides", "nl_arrayCheck", "nl_arrayView",
  "nl_arrayNew", "nl_arrayFromForeign", "nl_arrayClone",
  "nl_arrayRelease", "nl_arrayCount",
  "nl_arrayIsFortran", "nl_arrayIsContiguous", "nl_iterBroadcastShape",
  "nl_iterOverlap", "nl_iterInit", "nl_iterRuns", "nl_iterBlocks",
  "nl_iterFree", "nl_kernConvert", "nl_kernConvertMask", "nl_kernConj",
  "nl_kernFill", "nl_kernFillMask", "nl_kernEqual", "nl_kernIsclose",
  "nl_kernCount"
};

/* ---- Loading the module ------------------------------------------------- */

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

/* ---- Tests -------------------------------------------------------------- */

static void testModule(void) {
  Module m = load(modulePath);
  RunFn run = NULL;
  void *p;
  size_t i;
  NL_CHECK_MSG(m != NULL, "load %s", modulePath);
  if (m == NULL)
    return;

  /* the one export works and reaches the generated tables */
  p = symbol(m, "coremodRun");
  NL_CHECK(p != NULL);
  memcpy(&run, &p, sizeof p);
  if (run != NULL)
    NL_CHECK_I64(run(), ==, nl_kernCount);

  /* nothing of the core is visible */
  for (i = 0; i < sizeof hidden / sizeof hidden[0]; i++)
    NL_CHECK_MSG(symbol(m, hidden[i]) == NULL, "%s is visible",
                 hidden[i]);

  unload(m);
#if !defined(_WIN32)
  /* -z nodelete of numlu::module: dlclose leaves the module in place */
  NL_CHECK_MSG(isLoaded(modulePath), "the module stays loaded");
#endif
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: test_core_module <module>\n");
    return 2;
  }
  modulePath = argv[1];
  NL_RUN(testModule);
  return nlt_finish();
}
