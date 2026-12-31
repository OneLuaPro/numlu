/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** bevmlgen.h - what the generated block functions of nlgen_vml.c share
** (task gen-math, #270); private to the backend, included only there and
** in bevml.c
*/

#ifndef BEVMLGEN_H
#define BEVMLGEN_H

#include "nlport.h"

#include "nlkernel.h"

/* Converts n contiguous elements of dtype from at src into dtype to at
   dst (bool, int64 or float64 into float64 or complex128, which refuses
   nothing). dst may be src if the elements have the same size. */
void be_vmlWiden(int from, int to, int64_t n, char *src, char *dst);

/* A block function of two inputs of the dtypes a and b, computed in dtype
   rep by block: converts the inputs of another dtype in pieces of
   NL_ITER_BUFFER elements on the C stack. The result has dtype rep. */
void be_vmlMixed(nl_IterBlockFn block, int a, int b, int rep, int64_t n,
                 char *const p[]);

#endif /* BEVMLGEN_H */
