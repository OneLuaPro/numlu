/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlkernel.c - Lua scalars as operands of the generated kernels (task
** gen-math; design section 9, #270). The kernels themselves come from
** tools/gen_kernels.lua.
*/

#include "nlport.h"

#include "nlkernel.h"

void nl_kernScalar(void *ctx, int64_t n, char *const p[],
                   const int64_t s[]) {
  const nl_ScalarCtx *c = (const nl_ScalarCtx *)ctx;
  char *q[NL_ITER_MAXOP];
  int64_t t[NL_ITER_MAXOP];
  int k, op = 1;
  q[0] = p[0];
  t[0] = s[0];
  for (k = 0; k < c->nin; k++) {
    if (c->value[k] != NULL) {
      /* only read: the scalar is an input */
      q[k + 1] = (char *)(uintptr_t)c->value[k];
      t[k + 1] = 0;
    } else {
      q[k + 1] = p[op];
      t[k + 1] = s[op];
      op++;
    }
  }
  c->run(c->ctx, n, q, t);
}
