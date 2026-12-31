/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nldtype.c - the descriptors, the promotion table and same_kind (task
** core-dtype; design section 7, #18, #20, #61, #179, #238). Plain tables
** without computation, tested over all pairs by test_core_dtype.c.
*/

#include "nlport.h"

#include <string.h>

#include "nlcomplex.h"
#include "nldtype.h"

/* The C types behind the sizes below (design sections 2 and 7) */
_Static_assert(sizeof(float) == 4 && sizeof(double) == 8,
               "numlu needs IEEE single and double precision");
_Static_assert(sizeof(nl_Complex64) == 8 && sizeof(nl_Complex) == 16,
               "complex structs must have no padding");

static const nl_DType dtypes[NL_NDTYPES] = {
  {"bool",       NL_BOOL,       NL_KIND_BOOL,    NL_CLASS_HELPER,    1, 1},
  {"int8",       NL_INT8,       NL_KIND_INT,     NL_CLASS_STORAGE,   1, 1},
  {"uint8",      NL_UINT8,      NL_KIND_INT,     NL_CLASS_STORAGE,   1, 1},
  {"int16",      NL_INT16,      NL_KIND_INT,     NL_CLASS_STORAGE,   2, 2},
  {"uint16",     NL_UINT16,     NL_KIND_INT,     NL_CLASS_STORAGE,   2, 2},
  {"int32",      NL_INT32,      NL_KIND_INT,     NL_CLASS_STORAGE,   4, 4},
  {"uint32",     NL_UINT32,     NL_KIND_INT,     NL_CLASS_STORAGE,   4, 4},
  {"int64",      NL_INT64,      NL_KIND_INT,     NL_CLASS_HELPER,    8, 8},
  /* storage types until after 1.0 (#220) */
  {"float32",    NL_FLOAT32,    NL_KIND_FLOAT,   NL_CLASS_STORAGE,   4, 4},
  {"float64",    NL_FLOAT64,    NL_KIND_FLOAT,   NL_CLASS_COMPUTING, 8, 8},
  {"complex64",  NL_COMPLEX64,  NL_KIND_COMPLEX, NL_CLASS_STORAGE,   8, 4},
  {"complex128", NL_COMPLEX128, NL_KIND_COMPLEX, NL_CLASS_COMPUTING, 16, 8}
};

/* The promotion table of design section 7 over all codes, symmetric. An
   integer storage type meets only itself. The rows and columns of
   float32 and complex64 are prepared for the time when they compute
   (#220); until then nl_dtypePromote stops at the rule for storage types
   before it reads them. bool and bool give bool here; + - * make int64 of
   it (math-promote, #238). */
#define X   NL_NOTYPE
#define B   NL_BOOL
#define I8  NL_INT8
#define U8  NL_UINT8
#define I16 NL_INT16
#define U16 NL_UINT16
#define I32 NL_INT32
#define U32 NL_UINT32
#define I64 NL_INT64
#define F32 NL_FLOAT32
#define F64 NL_FLOAT64
#define C64 NL_COMPLEX64
#define Z   NL_COMPLEX128
static const signed char promoteTable[NL_NDTYPES][NL_NDTYPES] = {
  /*            B    I8   U8   I16  U16  I32  U32  I64  F32  F64  C64  Z */
  /* bool    */ {B,   X,   X,   X,   X,   X,   X,   I64, F32, F64, C64, Z},
  /* int8    */ {X,   I8,  X,   X,   X,   X,   X,   X,   X,   X,   X,   X},
  /* uint8   */ {X,   X,   U8,  X,   X,   X,   X,   X,   X,   X,   X,   X},
  /* int16   */ {X,   X,   X,   I16, X,   X,   X,   X,   X,   X,   X,   X},
  /* uint16  */ {X,   X,   X,   X,   U16, X,   X,   X,   X,   X,   X,   X},
  /* int32   */ {X,   X,   X,   X,   X,   I32, X,   X,   X,   X,   X,   X},
  /* uint32  */ {X,   X,   X,   X,   X,   X,   U32, X,   X,   X,   X,   X},
  /* int64   */ {I64, X,   X,   X,   X,   X,   X,   I64, F64, F64, Z,   Z},
  /* float32 */ {F32, X,   X,   X,   X,   X,   X,   F64, F32, F64, C64, Z},
  /* float64 */ {F64, X,   X,   X,   X,   X,   X,   F64, F64, F64, Z,   Z},
  /* cplx64  */ {C64, X,   X,   X,   X,   X,   X,   Z,   C64, Z,   C64, Z},
  /* cplx128 */ {Z,   X,   X,   X,   X,   X,   X,   Z,   Z,   Z,   Z,   Z}
};
#undef X
#undef B
#undef I8
#undef U8
#undef I16
#undef U16
#undef I32
#undef U32
#undef I64
#undef F32
#undef F64
#undef C64
#undef Z

/* same_kind by kinds, [from][to]: the same or a higher kind */
static const unsigned char sameKindTable[NL_NKINDS][NL_NKINDS] = {
  /*            bool int float complex */
  /* bool    */ {1,   1,  1,    1},
  /* int     */ {0,   1,  1,    1},
  /* float   */ {0,   0,  1,    1},
  /* complex */ {0,   0,  0,    1}
};

/* The default dtype of each kind */
static const signed char kindDefault[NL_NKINDS] = {
  NL_BOOL, NL_INT64, NL_FLOAT64, NL_COMPLEX128
};

static int isCode(int code) {
  return code >= 0 && code < NL_NDTYPES;
}

const nl_DType *nl_dtype(int code) {
  return isCode(code) ? &dtypes[code] : NULL;
}

int nl_dtypeFromName(const char *name, size_t len) {
  int k;
  if (name == NULL || len == 0 || len > NL_DTYPE_NAME_MAX)
    return NL_NOTYPE;
  for (k = 0; k < NL_NDTYPES; k++) {
    if (strlen(dtypes[k].name) == len
        && memcmp(dtypes[k].name, name, len) == 0)
      return k;
  }
  return NL_NOTYPE;
}

int nl_dtypePromote(int a, int b) {
  if (!isCode(a) || !isCode(b))
    return NL_NOTYPE;
  if (a == b)
    return a;
  /* a storage type meets no other dtype (#179) */
  if (dtypes[a].cls == NL_CLASS_STORAGE || dtypes[b].cls == NL_CLASS_STORAGE)
    return NL_NOTYPE;
  return promoteTable[a][b];
}

int nl_dtypeScalar(int dtype, int kind) {
  if (!isCode(dtype) || kind < 0 || kind >= NL_NKINDS)
    return NL_NOTYPE;
  if (dtypes[dtype].kind >= kind)
    return dtype;
  return dtype == NL_FLOAT32 ? NL_COMPLEX64 : kindDefault[kind];
}

int nl_dtypeSameKind(int from, int to) {
  if (!isCode(from) || !isCode(to))
    return 0;
  if (from == to)
    return 1;
  if (dtypes[from].cls == NL_CLASS_STORAGE
      || dtypes[to].cls == NL_CLASS_STORAGE)
    return 0;
  return sameKindTable[dtypes[from].kind][dtypes[to].kind];
}

int nl_dtypeOfKind(int kind) {
  return kind >= 0 && kind < NL_NKINDS ? kindDefault[kind] : NL_NOTYPE;
}

#if defined(NL_TEST_HOOKS)
int nl_testDtypePromoteTable(int a, int b) {
  return isCode(a) && isCode(b) ? promoteTable[a][b] : NL_NOTYPE;
}
#endif
