/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nldtype.h - the dtypes of numlu (task core-dtype; design section 7,
** #18, #20, #61, #64, #179, #238)
**
** Every dtype has a fixed code, a name (the only form in which Lua sees a
** dtype, #64), an element size, an alignment, a kind (bool < int < float
** < complex) and one of three classes (computing, helper and storage
** types). The promotion table and same_kind are plain tables in
** nldtype.c, without computation; the functions below only look them up
** and apply the rule for storage types (#179). Everything else that
** depends on the dtype (kernels, conversions) comes from the kernel
** generator, which takes the same facts from its own table.
**
** Codes are fixed numbers, new ones are only appended (design section
** 4); capi-base publishes the same numbers in numlu.h. A function given
** a code that is not one of them returns NL_NOTYPE, NULL or 0.
*/

#ifndef NLDTYPE_H
#define NLDTYPE_H

#include "nlport.h"

/* ---- Codes, in the order of the API catalog (section 18) --------------- */
#define NL_BOOL        0
#define NL_INT8        1
#define NL_UINT8       2
#define NL_INT16       3
#define NL_UINT16      4
#define NL_INT32       5
#define NL_UINT32      6
#define NL_INT64       7
#define NL_FLOAT32     8
#define NL_FLOAT64     9
#define NL_COMPLEX64  10
#define NL_COMPLEX128 11
#define NL_NDTYPES    12          /* number of codes; valid: 0 ... 11 */
#define NL_NOTYPE     (-1)        /* no dtype: unknown name, no promotion */

/* ---- Kinds, ordered (design section 7) --------------------------------- */
#define NL_KIND_BOOL    0
#define NL_KIND_INT     1
#define NL_KIND_FLOAT   2
#define NL_KIND_COMPLEX 3
#define NL_NKINDS       4

/* ---- Classes (design section 7, #18) ------------------------------------
** Computing types compute everything, helper types (bool, int64) are
** for masks, indices and simple arithmetic, storage types (int8 ...
** uint32, and float32 and complex64 until after 1.0, #220) are stored,
** copied, converted and compared, but meet no array of another dtype
** except in astype (#179). */
#define NL_CLASS_COMPUTING 0
#define NL_CLASS_HELPER    1
#define NL_CLASS_STORAGE   2

/* The longest name ("complex128") without the terminating zero */
#define NL_DTYPE_NAME_MAX 10

/* The descriptor of a dtype; the descriptors are constant and live as
   long as the process */
typedef struct nl_DType {
  const char *name;               /* "float64": the name Lua sees (#64) */
  int code;                       /* NL_FLOAT64 */
  int kind;                       /* NL_KIND_FLOAT */
  int cls;                        /* NL_CLASS_COMPUTING */
  size_t size;                    /* bytes per element */
  size_t align;                   /* alignment of the base type: complex
                                     as its part, otherwise the size
                                     (design section 4, foreign buffers) */
} nl_DType;

/* The descriptor of code, or NULL if code is not a dtype code */
const nl_DType *nl_dtype(int code);

/* The code of the dtype with the name name[0 ... len-1], or NL_NOTYPE.
   Only the exact names count ("float64", not "Float64", "double" or
   "float"); name need not be terminated by a zero (borrows name). */
int nl_dtypeFromName(const char *name, size_t len);

/* The dtype that takes two inputs without computation: concat, stack,
   the values of where, and the start of every promotion of math-promote
   (design section 7). The same dtype gives itself (bool and bool give
   bool; + - * on bool give int64 by the operation rule of math-promote,
   #238). If one input is a storage type and the other one a different
   dtype, NL_NOTYPE (#179); otherwise the promotion table of design
   section 7. Commutative and associative, so the result over a list of
   inputs does not depend on their order. */
int nl_dtypePromote(int a, int b);

/* The dtype that a Lua scalar of the kind kind takes beside an array of
   dtype in an elementwise function or as a value of where (weak typing,
   design section 7): the dtype of the array if its kind is at least that
   of the scalar, otherwise the default dtype of the scalar's kind;
   complex64 for a complex scalar beside float32 (prepared, #220). The
   result then follows from the two dtypes as for two arrays, so a storage
   type refuses a scalar of a higher kind (#179). NL_NOTYPE for a dtype
   or kind that is none. */
int nl_dtypeScalar(int dtype, int kind);

/* 1 if an array of dtype from may be written into one of dtype to by the
   same_kind rule (assign, in place, {out}; design section 7): the same
   dtype, or neither of the two a storage type (#179) and the kind of to
   at least the kind of from (int64 into float64 yes, float64 into int64
   no). 0 otherwise, also for a code that is not a dtype code. */
int nl_dtypeSameKind(int from, int to);

/* The default dtype of a kind: bool, int64, float64, complex128 (the
   dtype a Lua value of that kind gets, design section 7); NL_NOTYPE for
   a number that is not a kind */
int nl_dtypeOfKind(int kind);

#if defined(NL_TEST_HOOKS)
/* The entry of the promotion table itself, before the rule for storage
   types: the rows and columns of float32 and complex64 are prepared for
   the time when they become computing types (#220). Only for the tests
   (NL_TEST_HOOKS, built with NUMLU_BUILD_TESTS). */
int nl_testDtypePromoteTable(int a, int b);
#endif

#endif /* NLDTYPE_H */
