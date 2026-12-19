/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_backend_module.c - the backend in a module built like numlu.so
** (be-base; design sections 4 and 14, #213, #245; G34, G56, G59)
**
**   test_backend_module <module>
**
** The module is bemod.c with the static libraries numlu::backend and
** bemodbe.c, which bring MKL statically. The test loads it, calls its one
** function marked NL_EXPORT, which runs the backend's load-time step and
** one VML walk, and checks that no function of the backend, of the core
** or of MKL can be found in it (on Linux --exclude-libs of numlu::module
** hides the objects of the MKL archives). It also checks that the module
** stays loaded after FreeLibrary or dlclose: be_init pins it, because the
** callback of the thread-exit hook lies in it (without the pin the
** process crashed at its end on Windows, in the callback of the main
** thread); the CTest test
** test_backend_module_exports (Linux) reads the whole dynamic symbol
** table of the module with nm.
*/

#include "nlport.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <string.h>

#include "nltest.h"

typedef int64_t (*RunFn)(void);

static const char *modulePath;

/* Functions with external linkage in the backend, its test half and the
   core, and functions of MKL that the module contains */
static const char *const hidden[] = {
  "be_name", "be_init", "be_threadArm", "be_vmlRun", "be_infoMessage",
  "bemodbeExp", "nl_iterInit", "nl_iterBlocks", "nl_alloc",
  "nl_threadHookArm", "vmdExp", "mkl_set_xerbla", "mkl_serv_xerbla",
  "MKL_Thread_Free_Buffers", "mkl_thread_free_buffers", "xerbla"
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

/* ---- Tests -------------------------------------------------------------- */

static void testModule(void) {
  Module m = load(modulePath);
  RunFn run = NULL;
  void *p;
  size_t i;
  NL_CHECK_MSG(m != NULL, "load %s", modulePath);
  if (m == NULL)
    return;

  /* the one export works: the step, then VML through the iterator */
  p = symbol(m, "bemodRun");
  NL_CHECK(p != NULL);
  memcpy(&run, &p, sizeof p);
  if (run != NULL)
    NL_CHECK_I64(run(), ==, 1);

  /* nothing of the backend, the core or MKL is visible */
  for (i = 0; i < sizeof hidden / sizeof hidden[0]; i++)
    NL_CHECK_MSG(symbol(m, hidden[i]) == NULL, "%s is visible",
                 hidden[i]);

  /* the module stays loaded: be_init pinned it (on Linux -z nodelete of
     numlu::module does that anyway), because the callback of the
     thread-exit hook lies in it and runs when the main thread ends */
  unload(m);
  NL_CHECK_MSG(isLoaded(modulePath), "the module stays loaded");
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: test_backend_module <module>\n");
    return 2;
  }
  modulePath = argv[1];
  NL_RUN(testModule);
  return nlt_finish();
}
