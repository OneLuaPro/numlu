/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** bemodbe.c - the backend half of the test module bemod (see bemodbe.h)
*/

#include "bemodbe.h"

#include "bebase.h"
#include "bemkl.h"
#include "nliter.h"

static void expFloat64(void *ctx, int64_t n, char *const p[]) {
  (void)ctx;
  vmdExp((MKL_INT)n, (const double *)p[1], (double *)p[0], BE_VML_MODE);
}

int bemodbeExp(const nl_Array *y, const nl_Array *x) {
  const nl_Array *in[1];
  nl_Iter it;
  int st;
  in[0] = x;
  st = nl_iterInit(&it, y, 1, in, NL_ITER_BLOCKS, NULL);
  if (st == NL_OK)
    st = be_vmlRun(&it, expFloat64, NULL);
  nl_iterFree(&it);
  return st;
}
