/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** bufmod.c - the owner module of foreign memory for test_core_buffer.c,
** built three times (callback, data, control). Built like numlu:
** numlu::layer_port (on Linux -fvisibility=hidden) and NL_EXPORT on the
** exported functions. Its memory and its callback must outlive the
** unloading of the module through the pin of nl_bufferFromForeign
** (design #227).
*/

#include "nlport.h"

static double bufmodValues[4] = {1.0, 2.0, 3.0, 4.0};

/* Exported: static data inside this module */
NL_EXPORT double *bufmodData(void);

NL_EXPORT double *bufmodData(void) {
  return bufmodValues;
}

/* Exported: a release callback inside this module. ctx is an
   nl_AtomicI64 of the test program, incremented once per call; the data
   are set to -1 so that the test sees that the callback got them. */
NL_EXPORT void bufmodRelease(void *data, void *ctx);

NL_EXPORT void bufmodRelease(void *data, void *ctx) {
  *(double *)data = -1.0;
  nl_atomicFetchAdd((nl_AtomicI64 *)ctx, 1);
}
