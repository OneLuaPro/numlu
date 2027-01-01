/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** bevml.h - the tables of the elementwise functions computed by VML (task
** gen-math; design sections 9, 10 and 14, #165, #200, #202, #228, #232,
** #270, #274)
**
** tools/gen_kernels.lua writes the block functions from tools/kernels.lua
** into the build directory (nlgen_vml.c, part of numlu::backend). This
** header knows no MKL type, so the binding includes it next to bebase.h.
** The functions have the codes of nlkernel.h, and the tables the form of
** nl_kernUnary and nl_kernBinary: an entry is NULL where numlu computes
** itself or the catalog refuses the dtypes; nl_kernUnaryResult and
** nl_kernBinaryResult name the dtype of the result.
**
** Every entry is a block function of nl_iterBlocks, walked by be_vmlRun
** (bebase.h; NL_ITER_BLOCKS at nl_iterInit): p[0] the result, p[1] ...
** the inputs, n contiguous elements each. It calls the plain variant with
** BE_VML_MODE, never an I variant and never the libm, so the result does
** not depend on the layout. An input of another dtype than the one
** computed in (bool or int64, or a real one next to complex128) is
** converted first, block by block. ctx is not used, except in
** be_vmlPowx. In place p[0] may be an input.
*/

#ifndef BEVML_H
#define BEVML_H

#include "nlport.h"

#include "nlkernel.h"

/* [function][dtype]: exp ... erfc, and for complex128 sqrt and angle */
extern const nl_IterBlockFn be_vmlUnary[NL_NUNARY][NL_NDTYPES];

/* [function][dtype of a][dtype of b]: pow, hypot, atan2 (p[1] is y,
   p[2] x) */
extern const nl_IterBlockFn
  be_vmlBinary[NL_NBINARY][NL_NDTYPES][NL_NDTYPES];

/* pow with a Lua scalar as exponent, [dtype of the array][dtype of the
   exponent], the exponent float64 or complex128 (an integer is converted
   by the caller): p[1] the array, ctx the address of the exponent. An
   array as exponent, also of one element, goes through be_vmlBinary: for
   real values the two differ in the last digit, so the form of the call
   decides, never the layout (#200). The caller takes the exponents 2 and
   0.5 out before (NL_UN_SQUARE, NL_UN_SQRT), and for a float64 result the
   ones that be_vmlPowxAvoid names. */
extern const nl_IterBlockFn be_vmlPowx[NL_NDTYPES][NL_NDTYPES];

/* 1 if the real exponent e must go through be_vmlScalar instead, like an
   exponent array: for -0.5 and 1.5 vmdPowx computes with a square root and
   gives NaN for -Inf (right: 0 and Inf) and for -0.5 -Inf for -0.0 (right:
   Inf); vmdPow and vmzPowx are right (known defect M6, design section 15,
   #274) */
int be_vmlPowxAvoid(double e);

/* The number of block functions in the tables, as the generator counted
   them */
extern const int be_vmlCount;

/* A Lua scalar as one of two inputs (the base of pow, either side of
   hypot and atan2): be_vmlScalar is the block function for that. It fills
   a buffer on the C stack with the scalar and calls be_vmlBinary[fn] of
   the two dtypes in pieces of NL_ITER_BUFFER elements; the walk has the
   array as its only input. */
typedef struct be_ScalarCtx {
  int fn;                         /* NL_BIN_POW, NL_BIN_HYPOT, ... */
  int at;                         /* which input the scalar is: 1 or 2 */
  int dtype;                      /* the dtype of the scalar */
  int other;                      /* the dtype of the array */
  const void *value;              /* the address of the scalar */
} be_ScalarCtx;

/* ctx is a be_ScalarCtx (borrows it and the value) */
void be_vmlScalar(void *ctx, int64_t n, char *const p[]);

#endif /* BEVML_H */
