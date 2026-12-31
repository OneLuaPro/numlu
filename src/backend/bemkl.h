/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** bemkl.h - MKL in the backend (tasks be-base and gen-math; design sections
** 2, 10 and 14, #68, #164, #225, #228, #232, #245; G34, G64)
**
** Only sources of the backend include this header: it brings mkl.h, which
** only numlu::layer_backend can find (the binding includes bebase.h). It
** checks at compile time that MKL is the ILP64 interface and that the
** complex structs of the core have MKL's layout, so a target without
** MKL_ILP64 fails here instead of at the first gesv (G34).
**
** VML (section 10): only the plain variants with a mode per call, always
** with BE_VML_MODE, through block functions of nl_iterBlocks, walked by
** be_vmlRun (bebase.h). A block function gets n contiguous elements per
** operand, p[0] the result and p[1] ... the inputs (in a buffer or, for a
** contiguous run of at least NL_ITER_RUN elements, in the arrays
** themselves; in place p[0] may equal an input, which VML allows), and
** writes all n results:
**
**   static void expFloat64(void *ctx, int64_t n, char *const p[]) {
**     (void)ctx;
**     vmdExp((MKL_INT)n, (const double *)p[1], (double *)p[0],
**            BE_VML_MODE);
**   }
**
** The elementwise functions have theirs from the generator (nlgen_vml.c,
** tables in bevml.h, #270).
**
** Scalars come through ctx (vmdPowx). Never an I variant (vmdExpI): they
** are slower than the buffer and the complex ones give other bits, the
** float64 ones fail for increments beyond 2^31 - 1 (#225, #228, section
** 15, M1, M2). No code sets VML's state of the thread (vmlSetMode,
** vmlSetErrStatus, vmlClearErrStatus, vmlSetErrorCallBack; G64).
*/

#ifndef BEMKL_H
#define BEMKL_H

#include "nlport.h"

#include <stddef.h>

#include "mkl.h"

#include "nlcomplex.h"

#if !defined(MKL_ILP64)
/* MKL_ILP64 comes with MKL::MKL through numlu::layer_backend */
#error "the backend needs the ILP64 interface of MKL (MKL_ILP64)"
#endif

_Static_assert(sizeof(MKL_INT) == 8, "MKL_INT must have 64 bits (ILP64)");
_Static_assert(sizeof(nl_Complex) == sizeof(MKL_Complex16)
                 && offsetof(nl_Complex, re) == offsetof(MKL_Complex16, real)
                 && offsetof(nl_Complex, im) == offsetof(MKL_Complex16, imag),
               "nl_Complex must have the layout of MKL_Complex16");
_Static_assert(sizeof(nl_Complex64) == sizeof(MKL_Complex8)
                 && offsetof(nl_Complex64, re) == offsetof(MKL_Complex8, real)
                 && offsetof(nl_Complex64, im) == offsetof(MKL_Complex8, imag),
               "nl_Complex64 must have the layout of MKL_Complex8");

/* The one VML mode of numlu (#232, G64): high accuracy, errors ignored
   without touching the thread's error status, subnormal numbers kept.
   Every part of a mode left at 0 would fall back to the thread's
   setting. */
#define BE_VML_MODE (VML_HA | VML_ERRMODE_NOERR | VML_FTZDAZ_OFF)

#endif /* BEMKL_H */
