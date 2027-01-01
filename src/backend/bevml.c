/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** bevml.c - conversions and Lua scalars for the generated VML block
** functions (task gen-math; design section 9, #228, #270)
**
** Blocks of any length are computed in pieces of NL_ITER_BUFFER elements
** where an operand needs a buffer; VML gives the same bits for every
** length of a call (val-iter, #228), so the pieces do not show.
*/

#include "nlport.h"

#include <string.h>

#include "bevml.h"
#include "bevmlgen.h"
#include "nlcomplex.h"
#include "nldtype.h"

void be_vmlWiden(int from, int to, int64_t n, char *src, char *dst) {
  nl_ConvCtx c = {NULL};
  char *p[2];
  int64_t s[2];
  p[0] = dst;
  p[1] = src;
  s[0] = (int64_t)nl_dtype(to)->size;
  s[1] = (int64_t)nl_dtype(from)->size;
  nl_kernConvert[from][to](&c, n, p, s);
}

void be_vmlMixed(nl_IterBlockFn block, int a, int b, int rep, int64_t n,
                 char *const p[]) {
  nl_Complex buf[2][NL_ITER_BUFFER];    /* aligned for every rep */
  const int in[2] = {a, b};
  int64_t es = (int64_t)nl_dtype(rep)->size, i, m;
  int k;
  for (i = 0; i < n; i += m) {
    char *q[3];
    m = n - i < NL_ITER_BUFFER ? n - i : NL_ITER_BUFFER;
    q[0] = p[0] + i * es;
    for (k = 0; k < 2; k++) {
      q[k + 1] = p[k + 1] + i * (int64_t)nl_dtype(in[k])->size;
      if (in[k] != rep) {
        be_vmlWiden(in[k], rep, m, q[k + 1], (char *)buf[k]);
        q[k + 1] = (char *)buf[k];
      }
    }
    block(NULL, m, q);
  }
}

int be_vmlPowxAvoid(double e) {
  return e == -0.5 || e == 1.5;
}

void be_vmlScalar(void *ctx, int64_t n, char *const p[]) {
  const be_ScalarCtx *c = (const be_ScalarCtx *)ctx;
  nl_Complex buf[NL_ITER_BUFFER];       /* aligned for every dtype */
  int a = c->at == 1 ? c->dtype : c->other;
  int b = c->at == 1 ? c->other : c->dtype;
  nl_IterBlockFn block = be_vmlBinary[c->fn][a][b];
  size_t vs = nl_dtype(c->dtype)->size;
  int64_t es = (int64_t)nl_dtype(nl_kernBinaryResult[c->fn][a][b])->size;
  int64_t as = (int64_t)nl_dtype(c->other)->size;
  int64_t i, m = n < NL_ITER_BUFFER ? n : NL_ITER_BUFFER;
  for (i = 0; i < m; i++)
    memcpy((char *)buf + (size_t)i * vs, c->value, vs);
  for (i = 0; i < n; i += m) {
    char *q[3];
    if (m > n - i)
      m = n - i;
    q[0] = p[0] + i * es;
    q[c->at] = (char *)buf;
    q[3 - c->at] = p[1] + i * as;
    block(NULL, m, q);
  }
}
