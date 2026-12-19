/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_port_pin.c - pinning modules and NL_EXPORT (port-header; design
** sections 6 and 14, #192, #195, #227; G34)
**
**   test_port_pin <pinned module> <control module>
**
** Both modules are copies of pinmod.c. The test loads both, pins the
** first through the address of its static data, unloads both and checks
** that the first stays loaded and its data readable, while the control is
** gone (which shows that the check of "loaded" works). It also checks
** that only the function marked NL_EXPORT is visible.
*/

#include "nlport.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "nltest.h"

typedef int *(*DataFn)(void);

static const char *pinnedPath, *controlPath;

/* ---- Loading modules ---------------------------------------------------- */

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

/* ---- Tests ------------------------------------------------------------ */

static void testPinModule(void) {
  Module pinned = load(pinnedPath), control = load(controlPath);
  DataFn pinnedData = NULL, controlData = NULL;
  void *p;
  int *data = NULL;
  NL_CHECK_MSG(pinned != NULL, "load %s", pinnedPath);
  NL_CHECK_MSG(control != NULL, "load %s", controlPath);
  if (pinned == NULL || control == NULL)
    return;

  /* NL_EXPORT: pinmodData is visible, pinmodHidden is not */
  p = symbol(pinned, "pinmodData");
  memcpy(&pinnedData, &p, sizeof p);
  p = symbol(control, "pinmodData");
  memcpy(&controlData, &p, sizeof p);
  NL_CHECK(pinnedData != NULL && controlData != NULL);
  NL_CHECK(symbol(pinned, "pinmodHidden") == NULL);
  if (pinnedData == NULL || controlData == NULL)
    return;

  /* pinned through the address of its static data, then once more
     through a function (twice is harmless) */
  data = pinnedData();
  NL_CHECK(*data == 12345);
  NL_CHECK(nl_pinModuleOf(data) == 1);
  NL_CHECK(nl_pinModuleOfFunction((void (*)(void))pinnedData) == 1);
  NL_CHECK(isLoaded(pinnedPath) && isLoaded(controlPath));

  unload(pinned);
  unload(control);
  NL_CHECK_MSG(isLoaded(pinnedPath), "the pinned module stays loaded");
  NL_CHECK_MSG(!isLoaded(controlPath), "the control module is unloaded");
  *data = 54321;                            /* still mapped and writable */
  NL_CHECK(*data == 54321);
}

static void testPinOther(void) {
  int onStack = 0;
  void *onHeap = malloc(16);
  /* no module contains the stack or the heap: 0, not an error (#195) */
  NL_CHECK(nl_pinModuleOf(&onStack) == 0);
  NL_CHECK(nl_pinModuleOf(onHeap) == 0);
  NL_CHECK(nl_pinModuleOf(NULL) == 0);
  free(onHeap);
  /* numlu itself: GetModuleHandleExW on Windows, -z nodelete on Linux */
  NL_CHECK(nl_pinSelf() == 1);
  /* the main program: 1 on Windows; on Linux 0 or 1, both fine (#195) */
#if defined(_WIN32)
  NL_CHECK(nl_pinModuleOfFunction(testPinOther) == 1);
#else
  printf("info: nl_pinModuleOfFunction(testPinOther) = %d on Linux\n",
         nl_pinModuleOfFunction(testPinOther));
#endif
}

int main(int argc, char **argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: test_port_pin <pinned module> <control>\n");
    return EXIT_FAILURE;
  }
  pinnedPath = argv[1];
  controlPath = argv[2];
  NL_RUN(testPinModule);
  NL_RUN(testPinOther);
  return nlt_finish();
}
