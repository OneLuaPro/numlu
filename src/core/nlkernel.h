/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlkernel.h - the tables of the generated kernels and the contexts they
** take (tasks gen-base, gen-math and red-sum; design sections 7, 9, 11 and
** 14, #229, #241, #242, #270, #277)
**
** tools/gen_kernels.lua writes the kernels from tools/kernels.lua into
** the build directory (nlgen_*.c, part of numlu::core; those that call
** VML belong to numlu::backend, bevml.h); this header is the contract
** between them and their callers. Every kernel but those of the reductions
** is a run function of nl_iterRuns (nliter.h): it gets its context, the n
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
** the same bits with every compiler and processor, NaN only as some NaN;
** except where |z| of a complex value enters (abs, sign, isclose), which
** is the C library's hypot (nlcomplex.h), and for the floating-point
** reductions, which are second tier: their order may change.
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

/* ---- Elementwise functions (gen-math) ------------------------------------
** The functions of design section 9 with the result types of the API
** catalog, section 21. Each has a code; two tables per number of inputs
** answer what a caller asks, in this order:
**   nl_kern...Result  the dtype of the result, NL_NOTYPE where the
**                     catalog refuses the dtypes (the caller raises the
**                     error)
**   nl_kern...        the kernel of numlu's own, a run function; NULL if
**                     the function goes through VML there: then the block
**                     function is in the table of the same form in
**                     bevml.h (design section 9, computation path)
** So sqrt is an own kernel for real input and VML for complex128. The
** computation is done in the dtype the operands promote to, float64 at
** least where the function leads out of the integers; p[0] has the dtype
** of the result ({out} and in place with another dtype convert behind
** the kernel). In place p[0] may be an input. The operations themselves
** are the functions of nlmath.h and nlcomplex.h. */

/* One input (math-arith, math-own, math-vml, math-vml-complex) */
#define NL_UN_NEG       0
#define NL_UN_ABS       1
#define NL_UN_SQUARE    2         /* pow(A, 2): x * x, in float64 for bool
                                     and int64 */
#define NL_UN_SQRT      3
#define NL_UN_EXP       4
#define NL_UN_LOG       5
#define NL_UN_LOG10     6
#define NL_UN_LOG2      7
#define NL_UN_SIN       8
#define NL_UN_COS       9
#define NL_UN_TAN      10
#define NL_UN_ASIN     11
#define NL_UN_ACOS     12
#define NL_UN_ATAN     13
#define NL_UN_SINH     14
#define NL_UN_COSH     15
#define NL_UN_TANH     16
#define NL_UN_ASINH    17
#define NL_UN_ACOSH    18
#define NL_UN_ATANH    19
#define NL_UN_ERF      20
#define NL_UN_ERFC     21
#define NL_UN_FLOOR    22         /* the rounding functions copy integers */
#define NL_UN_CEIL     23
#define NL_UN_ROUND    24         /* halves away from zero */
#define NL_UN_RINT     25         /* halves to even */
#define NL_UN_TRUNC    26
#define NL_UN_SIGN     27
#define NL_UN_ANGLE    28
#define NL_UN_LOGICAL_NOT 29      /* bool only */
#define NL_UN_ISNAN    30         /* the last three: every dtype */
#define NL_UN_ISINF    31
#define NL_UN_ISFINITE 32
#define NL_NUNARY      33

/* Two inputs (math-arith, math-own, math-vml, math-compare) */
#define NL_BIN_ADD      0
#define NL_BIN_SUB      1
#define NL_BIN_MUL      2
#define NL_BIN_DIV      3
#define NL_BIN_FLOORDIV 4         /* int64: check the divisor first */
#define NL_BIN_MOD      5         /* (nl_kernZero) */
#define NL_BIN_POW      6         /* a scalar exponent: be_vmlPowx */
#define NL_BIN_HYPOT    7
#define NL_BIN_ATAN2    8
#define NL_BIN_MINIMUM  9
#define NL_BIN_MAXIMUM 10
#define NL_BIN_LOGICAL_AND 11     /* these three: bool only */
#define NL_BIN_LOGICAL_OR  12
#define NL_BIN_LOGICAL_XOR 13
#define NL_BIN_EQ      14
#define NL_BIN_NE      15
#define NL_BIN_LT      16
#define NL_BIN_LE      17
#define NL_BIN_GT      18
#define NL_BIN_GE      19
#define NL_NBINARY     20

/* [function][dtype]: p[0] the result, p[1] the input; ctx is not used */
extern const signed char nl_kernUnaryResult[NL_NUNARY][NL_NDTYPES];
extern const nl_IterRunFn nl_kernUnary[NL_NUNARY][NL_NDTYPES];

/* [function][dtype of a][dtype of b]: p[0] the result, p[1] a, p[2] b;
   ctx is not used. The result table answers for two arrays.
   The comparisons hold more kernels than it allows, for an array of a
   storage type against a Lua scalar (catalog section 21): an integer
   storage type against int64 and float64 (both exact), and lt, le, gt,
   ge of float32 against a scalar rounded to float32. The scalar is b;
   the caller turns the comparison round if it stands on the left. */
extern const signed char
  nl_kernBinaryResult[NL_NBINARY][NL_NDTYPES][NL_NDTYPES];
extern const nl_IterRunFn
  nl_kernBinary[NL_NBINARY][NL_NDTYPES][NL_NDTYPES];

/* clip, [dtype of A][dtype of lo and hi]: p[0] the result in the dtype
   the two promote to (int64 for two bool), p[1] A, p[2] lo, p[3] hi:
   the smaller of hi and the larger of A and lo, so hi wins where lo > hi,
   and a NaN anywhere gives NaN (NumPy). Real computing and helper
   types; NULL elsewhere */
extern const nl_IterRunFn nl_kernClip[NL_NDTYPES][NL_NDTYPES];

/* where(M, X, Y), [dtype of X][dtype of Y]: p[0] the result in the dtype
   of nl_dtypePromote, p[1] the mask M, p[2] X, p[3] Y. The pairs that
   nl_dtypePromote takes, a storage type with itself included; NULL
   elsewhere */
extern const nl_IterRunFn nl_kernWhere[NL_NDTYPES][NL_NDTYPES];

/* The context of the search for a zero divisor: bad starts NULL; the
   first element that is 0 sets it to its address, and every later call
   returns at once */
typedef struct nl_ZeroCtx {
  const char *bad;
} nl_ZeroCtx;

/* [dtype]: bool and int64, the dtypes whose // and % compute in int64.
   p[0] the divisor, only read: the walk is made with NL_ITER_NOWRITE and
   the divisor as operand 0, before anything is computed (design section
   7), so that nothing is half written when the caller raises the error.
   floordiv and mod give 0 for a divisor 0 and never trap. */
extern const nl_IterRunFn nl_kernZero[NL_NDTYPES];

/* ---- Reductions (red-sum, red-minmax, red-var, red-loc) ------------------
** The functions that make one value of many elements, along one axis or
** over a whole array (design section 11, #26, #61, #196, #277, #278, #279,
** #280). Their walk is nlreduce.h; no other file calls these kernels. */

#define NL_RED_SUM  0
#define NL_RED_PROD 1
#define NL_RED_MEAN 2             /* the kernels of a sum in float64 or
                                     complex128; the walk divides */
#define NL_RED_MIN  3             /* min and max keep the dtype of the
                                     elements; the first of equal elements
                                     and the first NaN count */
#define NL_RED_MAX  4
#define NL_RED_ALL  5             /* only bool */
#define NL_RED_ANY  6
#define NL_RED_COUNT 7            /* the elements that are not 0 */
#define NL_RED_VAR  8             /* the same kernels for both: the sum of
                                     the squared distances from the mean,
                                     float64; the walk does the rest */
#define NL_RED_STD  9
#define NL_RED_MINLOC 10          /* the kernels of min and max, whose
                                     accumulator has the dtype of the
                                     elements; the value is the place of
                                     the element, int64, which the walk
                                     finds */
#define NL_RED_MAXLOC 11
#define NL_NREDUCE  12

/* The most sequences of one call. A pairwise sum has up to 64 KB of partial
   sums for them, which should fit into the second cache beside the rows. */
#define NL_RED_STRIP 1024

/* Up to so many sequences its partial sums fit into the first cache */
#define NL_RED_NEAR 128

/* Reduces m sequences of n elements each (n >= 1, 1 <= m <=
   NL_RED_STRIP): element i of sequence j is at p + i * sn + j * sm, and
   acc[j], an accumulator of the dtype nl_ReduceKern.result (minloc and
   maxloc: of the dtype of the elements), gets its value.
   first: 1, acc is only written and begins with the elements i = 0; 0, acc
   goes on from the value it holds (never with leaf != 0). mean[j], read
   only by var and std, is the value of NL_RED_MEAN for sequence j, in the
   dtype of the accumulator of that function. The value of a sequence does
   not depend on m and the strides. */
typedef void (*nl_ReduceFn)(int first, int64_t n, int64_t m, void *acc,
                            const char *p, int64_t sn, int64_t sm,
                            const void *mean);

typedef struct nl_ReduceKern {
  nl_ReduceFn run;                /* NULL: the catalog refuses the dtype */
  int result;                     /* the dtype of the value and, except
                                     for minloc and maxloc, of the
                                     accumulator; NL_NOTYPE if refused */
  int leaf;                       /* 0: the elements are folded in their
                                     order, any n. Otherwise a pairwise
                                     sum: one call takes at most leaf
                                     elements, and the walk adds the
                                     halves of longer sequences; a split
                                     is at a multiple of leaf / 16, as in
                                     NumPy */
} nl_ReduceKern;

/* [function][dtype] */
extern const nl_ReduceKern nl_kernReduce[NL_NREDUCE][NL_NDTYPES];

/* ---- Cumulative functions (red-cum) --------------------------------------
** The functions that keep every value of a sum or a product on the way
** (design section 11, #281): value i is value i - 1 and element i, one
** operation each. Their walk is nl_cumulate of nlreduce.h; no other file
** calls these kernels. */

#define NL_CUM_SUM  0
#define NL_CUM_PROD 1
#define NL_NCUM     2

/* Goes on with one sequence by n >= 1 elements, element i at p + i * s: r[i]
   gets the value up to element i. The accumulator acc and r have the dtype
   nl_CumKern.result; r is contiguous and shares no memory with the
   elements. first: 1, the sequence begins here, its first value is the first
   element, and acc is only written; 0, acc holds the value before. acc gets
   the last value. */
typedef void (*nl_CumFn)(int first, int64_t n, void *acc, void *r,
                         const char *p, int64_t s);

typedef struct nl_CumKern {
  nl_CumFn run;                   /* NULL: the catalog refuses the dtype */
  int result;                     /* the dtype of the values, NL_NOTYPE if
                                     refused */
  int row;                        /* NL_BIN_*: the same operation on two
                                     arrays, nl_kernBinary[row][result]
                                     [dtype], for many sequences at once */
} nl_CumKern;

/* [function][dtype] */
extern const nl_CumKern nl_kernCum[NL_NCUM][NL_NDTYPES];

/* ---- Sorting and searching (sel-sort) ------------------------------------
** The order of the elements of a dtype (design section 11, #92, #283): that
** of the numbers, false before true, NaN behind all numbers and equal to
** every other NaN, -0.0 equal to 0.0. The complex dtypes have none. The
** walks are those of nlsort.h; no other file calls these kernels. Every
** pointer is to contiguous elements that share no memory with the others,
** except that of the array that is searched. */

typedef struct nl_SortKern {
  /* Sorts the n >= 0 elements of x; equal ones keep their order. work has
     room for n elements and is undefined afterwards. */
  void (*sort)(int64_t n, void *x, void *work);
  /* The same, and at[k] gets the place from 1 on that element k of the
     result had in x; atWork has room for n places */
  void (*argsort)(int64_t n, void *x, int64_t *at, void *work,
                  int64_t *atWork);
  /* Moves the first one of every group of equal elements of the sorted x to
     the front; returns the number of the groups */
  int64_t (*distinct)(int64_t n, void *x);
} nl_SortKern;

/* [dtype]; NULL for the complex ones */
extern const nl_SortKern nl_kernSort[NL_NDTYPES];

/* Searches the m values of v in the n >= 0 sorted elements, element i at a +
   i * s: at[j] gets the place from 1 on of the first element that is not
   before v[j], with right != 0 of the first one that is behind it, n + 1 if
   there is none. If the elements are not sorted, the places are any from 1
   to n + 1. */
typedef void (*nl_SearchFn)(int64_t n, const char *a, int64_t s, int right,
                            int64_t m, const void *v, int64_t *at);

typedef struct nl_SearchKern {
  nl_SearchFn i;                  /* v is int64; NULL for elements of a
                                     floating-point dtype */
  nl_SearchFn r;                  /* v is float64, and so the elements are
                                     compared; only int64 elements beyond
                                     2^53 are rounded for that */
} nl_SearchKern;

/* [dtype of the elements]; NULL for the complex ones */
extern const nl_SearchKern nl_kernSearch[NL_NDTYPES];

/* ---- Lua scalars and the count ------------------------------------------ */

/* Lua scalars: the iterator walks arrays only, so a scalar reaches a
   kernel as an operand of stride 0, which the kernels compute as fast as
   a contiguous one. nl_kernScalar is the run function for that: it calls
   run(ctx, ...) with the operands of the walk in their order and the
   scalars put between them. value[k] is the address of the scalar that
   is input k + 1 of the kernel (of the dtype the kernel was looked up
   with), or NULL if that input is the next array of the walk; nin counts
   the inputs of the kernel (1 ... NL_ITER_MAXIN). */
typedef struct nl_ScalarCtx {
  nl_IterRunFn run;
  void *ctx;
  int nin;
  const void *value[NL_ITER_MAXIN];
} nl_ScalarCtx;

/* ctx is an nl_ScalarCtx (borrows it and the values) */
void nl_kernScalar(void *ctx, int64_t n, char *const p[],
                   const int64_t s[]);

/* The number of kernels in the tables of this header, as the generator
   counted them */
extern const int nl_kernCount;

#endif /* NLKERNEL_H */
