/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlpin.c - pinning modules (see nlport.h)
**
** On Linux glibc declares dladdr and Dl_info only with _GNU_SOURCE. CMake
** sets it for this one file as a property of the source file
** (src/port/CMakeLists.txt), never in a header: there it would also turn
** strerror_r into the GNU variant that returns char * (CONTRIBUTING.md,
** section 7; G34, G37).
*/

#include "nlport.h"

#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#if !defined(_GNU_SOURCE)
#error "nlpin.c needs _GNU_SOURCE (src/port/CMakeLists.txt)"
#endif
#include <dlfcn.h>
#endif

_Static_assert(sizeof(void (*)(void)) == sizeof(void *),
               "function and data pointers must have the same size");

int nl_pinModuleOf(const void *addr) {
#if defined(_WIN32)
  HMODULE h;
  return GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                            | GET_MODULE_HANDLE_EX_FLAG_PIN,
                            (LPCWSTR)addr, &h) ? 1 : 0;
#else
  Dl_info info;
  void *h;
  if (addr == NULL || dladdr(addr, &info) == 0 || info.dli_fname == NULL
      || info.dli_fname[0] == '\0')
    return 0;
  /* NOLOAD: only a module that is loaded already; NODELETE: from now on
     it is never unloaded. The handle adds a reference, which is never
     given back; with NODELETE that makes no difference. */
  h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE);
  return h != NULL;
#endif
}

int nl_pinModuleOfFunction(void (*fn)(void)) {
  /* ISO C has no cast from a function pointer to void *; both have the
     same size and representation on every target of numlu */
  const void *addr;
  memcpy(&addr, &fn, sizeof addr);
  return nl_pinModuleOf(addr);
}

#if defined(_WIN32)
static const char selfAnchor = 0;   /* an address inside this module */
#endif

int nl_pinSelf(void) {
#if defined(_WIN32)
  return nl_pinModuleOf(&selfAnchor);
#else
  return 1;                         /* -Wl,-z,nodelete (numlu::module) */
#endif
}
