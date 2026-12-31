/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlkernel.h - the tables of the generated kernels and the contexts they
** take (task gen-base; design sections 7, 9 and 14, #229, #241, #242)
**
** tools/gen_kernels.lua writes the kernels from tools/kernels.lua into
** the build directory (nlgen_*.c, part of numlu::core); this header is
** the contract between them and their callers. Every kernel is a run
** function of nl_iterRuns (nliter.h): it gets its context, the n
** elements of one inner run, the address p[op] of the run's first element
** of operand op and its stride s[op] in bytes (0 for a stretched input).
** Operand 0 is the output, the inputs follow; a mask is the last input.
** Kernels have no restrict (G34): in place the output is an input, and
** every element is read before it is written.
**
** A table entry is NULL where design section 7 refuses the pair; the
** caller raises the error (with its hint to astype, real() or abs())
** before it looks the kernel up. Tables are indexed by dtype codes
** (nldtype.h). A bool element is true if its byte is not 0 (bool memory
** from foreign sources may hold other bytes); kernels write only 0 and 1.
** A mask is a bool operand: the kernel writes the elements where it is
** true and leaves the others.
**
** Every result is exact in the sense of design section 16, first tier:
** the same bits with every compiler and processor, NaN only as some NaN.
*/

#ifndef NLKERNEL_H
#define NLKERNEL_H

#include "nlport.h"

#include "nldtype.h"
#include "nliter.h"

/* ---- Conversions (astype, copy, concat, assign) -------------------------
** p[0] the target (dtype to), p[1] the source (dtype from); with a mask
** p[2]. The same dtype copies (bool as 0 or 1). To an integer dtype a
** floating-point value is truncated towards zero; NaN, Inf and values
** outside the target's range are refused, and so is an integer outside
** it. To bool: not 0, NaN is true. Float64 to float32 and complex128 to
** complex64 round as IEEE does (beyond the range of float32 +-Inf). Real
** to complex gets the imaginary part +0. */

/* The context of every conversion kernel. bad starts NULL; a kernel that
   meets a source element it refuses sets bad to its address and returns,
   and every later call with this context returns at once, so the walk
   writes nothing more. The elements written before stay written (the
   target of astype is a new array, which the caller drops). Kernels of
   pairs that cannot fail leave the context alone. */
typedef struct nl_ConvCtx {
  const char *bad;
} nl_ConvCtx;

/* [from][to]: every pair but complex to a dtype that is not complex,
   bool included (NULL; design section 7) */
extern const nl_IterRunFn nl_kernConvert[NL_NDTYPES][NL_NDTYPES];

/* [from][to], with the mask p[2]: the pairs that nl_dtypeSameKind
   allows (assign), NULL elsewhere; none of them can fail */
extern const nl_IterRunFn nl_kernConvertMask[NL_NDTYPES][NL_NDTYPES];

/* ---- Conjugate (adjoint, conj) ------------------------------------------
** p[0] the target, p[1] the source of the same dtype; ctx is not used.
** The real part is copied, the sign of the imaginary part turned, also of
** a zero. */

/* [dtype]: the complex dtypes, NULL elsewhere (a real element is its own
   conjugate; the caller takes nl_kernConvert[dtype][dtype]) */
extern const nl_IterRunFn nl_kernConj[NL_NDTYPES];

/* ---- Fill ---------------------------------------------------------------
** p[0] the target; with a mask p[1]. ctx is the address of one element
** of the target's dtype, the value already converted and checked by the
** caller (design section 7, writing rule); bool writes 0 or 1. */

/* [dtype] */
extern const nl_IterRunFn nl_kernFill[NL_NDTYPES];

/* [dtype], with the mask p[1] */
extern const nl_IterRunFn nl_kernFillMask[NL_NDTYPES];

/* ---- Comparisons (equal, isclose, allclose) -----------------------------
** [dtype of a][dtype of b]: every dtype with itself, storage types
** included, and every pair of two different computing or helper types
** (bool, int64, float64, complex128), compared in the dtype that
** nl_dtypePromote gives (int64 against float64 in float64, so above 2^53
** digits are lost, design section 7); NULL for every other pair (#179).
** A complex value is NaN if one of its parts is NaN. */

/* The context of equal. differ starts 0; the first pair of elements that
   are not equal sets it to 1, and every later call returns at once.
   equalNan: 0, NaN equals nothing; 1, NaN equals NaN (NumPy's
   array_equal). */
typedef struct nl_EqualCtx {
  int equalNan;
  int differ;
} nl_EqualCtx;

/* equal: p[0] the elements of a, p[1] those of b, both only read; the
   walk is made with NL_ITER_NOWRITE and a as operand 0 (the caller has
   checked that the shapes are the same). Integers and bool are compared
   exactly, floating-point values with ==, complex values part by
   part. */
extern const nl_IterRunFn nl_kernEqual[NL_NDTYPES][NL_NDTYPES];

/* The context of isclose: the tolerances and equal_nan */
typedef struct nl_CloseCtx {
  double rtol;
  double atol;
  int equalNan;
} nl_CloseCtx;

/* isclose: p[0] the bool result, p[1] a, p[2] b. Real values (bool,
   integers, float32 included) are computed in float64, complex values
   in complex128 through nlcomplex.h. If a and b are finite (complex:
   both parts), close means |a - b| <= atol + rtol * |b|, as NumPy
   writes it; otherwise close means equal (Inf only to the same Inf), or
   both NaN if equalNan. */
extern const nl_IterRunFn nl_kernIsclose[NL_NDTYPES][NL_NDTYPES];

/* The number of kernels in the tables, as the generator counted them */
extern const int nl_kernCount;

#endif /* NLKERNEL_H */
