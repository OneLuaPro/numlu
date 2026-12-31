/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_core_dtype.c - the dtypes and complex arithmetic of the core
** (core-dtype; design sections 2, 7 and 9, #179, #220, #238): the
** descriptors and names, the promotion table and same_kind over all
** pairs against tables written out here as in the design, their laws
** over all triples (so concat does not depend on the order of its
** inputs), and the complex basic operations against fixed bits and
** against the formula computed one rounded operation at a time.
*/

#include "nlport.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#include "nlcomplex.h"
#include "nldtype.h"
#include "nltest.h"

/* ---- Helpers ----------------------------------------------------------- */

/* The short names of the tables below, in the order of the codes */
static const char *const shortNames[NL_NDTYPES] = {
  "b", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "f32", "f64", "c64",
  "c128"
};

static int codeOfShort(const char *s) {
  int k;
  if (strcmp(s, "-") == 0)
    return NL_NOTYPE;
  for (k = 0; k < NL_NDTYPES; k++) {
    if (strcmp(s, shortNames[k]) == 0)
      return k;
  }
  return -2;                      /* a typo in a table of this file */
}

/* The next word of *row, separated by blanks, into tok (no sscanf, which
   the C runtime of Windows marks as deprecated) */
static void nextWord(const char **row, char tok[8]) {
  size_t n = 0;
  while (**row == ' ')
    (*row)++;
  while (**row != ' ' && **row != '\0') {
    if (n < 7)
      tok[n++] = **row;
    (*row)++;
  }
  tok[n] = '\0';
}

/* Reads one row of 12 short names, "-" for no dtype */
static void readRow(const char *row, int out[NL_NDTYPES]) {
  char tok[8];
  int k;
  for (k = 0; k < NL_NDTYPES; k++) {
    nextWord(&row, tok);
    out[k] = codeOfShort(tok);
  }
}

static const char *nameOf(int code) {
  const nl_DType *d = nl_dtype(code);
  return d != NULL ? d->name : "none";
}

static uint64_t toBits(double d) {
  uint64_t u;
  memcpy(&u, &d, sizeof u);
  return u;
}

typedef struct Rng {
  uint64_t s;
} Rng;

static uint64_t rnd(Rng *r) {
  /* splitmix64 */
  uint64_t z = (r->s += 0x9E3779B97F4A7C15u);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
  return z ^ (z >> 31);
}

/* A random double of either sign with a binary exponent in -40 ... 40,
   far from overflow and underflow; now and then a zero */
static double rndDouble(Rng *r) {
  uint64_t u = rnd(r);
  double m = (double)(u >> 11) * 0x1p-53;        /* 0 <= m < 1 */
  int e = (int)((u >> 3) % 81) - 40;
  if ((u & 0x3F) == 0)
    return (u & 0x40) ? -0.0 : 0.0;
  return ldexp((u & 1) ? -1.0 - m : 1.0 + m, e);
}

/* ---- Descriptors ------------------------------------------------------- */

typedef struct Expect {
  const char *name;
  int kind, cls;
  size_t size, align;
} Expect;

static void testDescriptors(void) {
  static const Expect expect[NL_NDTYPES] = {
    {"bool", NL_KIND_BOOL, NL_CLASS_HELPER, 1, 1},
    {"int8", NL_KIND_INT, NL_CLASS_STORAGE, 1, 1},
    {"uint8", NL_KIND_INT, NL_CLASS_STORAGE, 1, 1},
    {"int16", NL_KIND_INT, NL_CLASS_STORAGE, 2, 2},
    {"uint16", NL_KIND_INT, NL_CLASS_STORAGE, 2, 2},
    {"int32", NL_KIND_INT, NL_CLASS_STORAGE, 4, 4},
    {"uint32", NL_KIND_INT, NL_CLASS_STORAGE, 4, 4},
    {"int64", NL_KIND_INT, NL_CLASS_HELPER, 8, 8},
    {"float32", NL_KIND_FLOAT, NL_CLASS_STORAGE, 4, 4},
    {"float64", NL_KIND_FLOAT, NL_CLASS_COMPUTING, 8, 8},
    {"complex64", NL_KIND_COMPLEX, NL_CLASS_STORAGE, 8, 4},
    {"complex128", NL_KIND_COMPLEX, NL_CLASS_COMPUTING, 16, 8}
  };
  /* sizes and alignments of the C types of the elements */
  static const size_t cSize[NL_NDTYPES] = {
    sizeof(uint8_t), sizeof(int8_t), sizeof(uint8_t), sizeof(int16_t),
    sizeof(uint16_t), sizeof(int32_t), sizeof(uint32_t), sizeof(int64_t),
    sizeof(float), sizeof(double), sizeof(nl_Complex64), sizeof(nl_Complex)
  };
  static const size_t cAlign[NL_NDTYPES] = {
    _Alignof(uint8_t), _Alignof(int8_t), _Alignof(uint8_t),
    _Alignof(int16_t), _Alignof(uint16_t), _Alignof(int32_t),
    _Alignof(uint32_t), _Alignof(int64_t), _Alignof(float),
    _Alignof(double), _Alignof(float), _Alignof(double)
  };
  size_t longest = 0;
  int k;

  /* the codes are fixed numbers (design section 4) */
  NL_CHECK_I64(NL_BOOL, ==, 0);
  NL_CHECK_I64(NL_INT8, ==, 1);
  NL_CHECK_I64(NL_UINT8, ==, 2);
  NL_CHECK_I64(NL_INT16, ==, 3);
  NL_CHECK_I64(NL_UINT16, ==, 4);
  NL_CHECK_I64(NL_INT32, ==, 5);
  NL_CHECK_I64(NL_UINT32, ==, 6);
  NL_CHECK_I64(NL_INT64, ==, 7);
  NL_CHECK_I64(NL_FLOAT32, ==, 8);
  NL_CHECK_I64(NL_FLOAT64, ==, 9);
  NL_CHECK_I64(NL_COMPLEX64, ==, 10);
  NL_CHECK_I64(NL_COMPLEX128, ==, 11);
  NL_CHECK_I64(NL_NDTYPES, ==, 12);

  for (k = 0; k < NL_NDTYPES; k++) {
    const nl_DType *d = nl_dtype(k);
    NL_CHECK_MSG(d != NULL, "nl_dtype(%d) is NULL", k);
    if (d == NULL)
      continue;
    NL_CHECK_STR(d->name, expect[k].name);
    NL_CHECK_I64(d->code, ==, k);
    NL_CHECK_I64(d->kind, ==, expect[k].kind);
    NL_CHECK_I64(d->cls, ==, expect[k].cls);
    NL_CHECK_U64(d->size, ==, expect[k].size);
    NL_CHECK_U64(d->align, ==, expect[k].align);
    NL_CHECK_U64(d->size, ==, cSize[k]);
    NL_CHECK_U64(d->align, ==, cAlign[k]);
    /* the same descriptor every time */
    NL_CHECK(nl_dtype(k) == d);
    if (strlen(d->name) > longest)
      longest = strlen(d->name);
  }
  NL_CHECK_U64(longest, ==, NL_DTYPE_NAME_MAX);

  /* codes that are none */
  NL_CHECK(nl_dtype(NL_NOTYPE) == NULL);
  NL_CHECK(nl_dtype(NL_NDTYPES) == NULL);
  NL_CHECK(nl_dtype(INT_MIN) == NULL);
  NL_CHECK(nl_dtype(INT_MAX) == NULL);
}

/* ---- Names (design #64: dtypes only as strings) ------------------------ */

static void testNames(void) {
  static const char *const refused[] = {
    "Float64", "FLOAT64", "float", "double", "single", "int", "uint64",
    "complex", "complex32", "complex256", "float16", "bool_", "boolean",
    "f8", "d", "float64 ", " float64", "float6", "float644", "int 8",
    "numlu.float64", "Z"
  };
  char buf[32];
  size_t k;
  int c;

  for (c = 0; c < NL_NDTYPES; c++) {
    const char *name = nl_dtype(c)->name;
    size_t len = strlen(name);
    NL_CHECK_I64(nl_dtypeFromName(name, len), ==, c);
    /* not terminated by a zero: the length counts */
    memcpy(buf, name, len);
    memcpy(buf + len, "x\0", 2);
    NL_CHECK_I64(nl_dtypeFromName(buf, len), ==, c);
    NL_CHECK_I64(nl_dtypeFromName(buf, len + 1), ==, NL_NOTYPE);
    /* a prefix is not the name */
    NL_CHECK_I64(nl_dtypeFromName(name, len - 1), ==, NL_NOTYPE);
    /* a zero inside the length */
    memcpy(buf, name, len + 1);
    NL_CHECK_I64(nl_dtypeFromName(buf, len + 1), ==, NL_NOTYPE);
  }
  for (k = 0; k < sizeof refused / sizeof refused[0]; k++)
    NL_CHECK_MSG(nl_dtypeFromName(refused[k], strlen(refused[k]))
                 == NL_NOTYPE, "the name \"%s\" was taken", refused[k]);
  NL_CHECK_I64(nl_dtypeFromName("", 0), ==, NL_NOTYPE);
  NL_CHECK_I64(nl_dtypeFromName(NULL, 0), ==, NL_NOTYPE);
  NL_CHECK_I64(nl_dtypeFromName(NULL, 7), ==, NL_NOTYPE);
  NL_CHECK_I64(nl_dtypeFromName("complex128x", 11), ==, NL_NOTYPE);
  NL_CHECK_I64(nl_dtypeFromName("float64", SIZE_MAX), ==, NL_NOTYPE);
}

/* ---- Promotion (design section 7, #179, #238) -------------------------- */

/* The promotion as numlu applies it in phase 1 and up to 1.0: the same
   dtype gives itself, a storage type (int8 ... uint32, float32,
   complex64) meets no other dtype, otherwise the table of design section
   7 with bool + bool = bool (#238) */
static const char *const expectPromote[NL_NDTYPES] = {
  /*      b    i8   u8   i16  u16  i32  u32  i64  f32  f64  c64  c128 */
  /* b */ "b   -    -    -    -    -    -    i64  -    f64  -    c128",
  /* i8 */"-   i8   -    -    -    -    -    -    -    -    -    -",
  /* u8 */"-   -    u8   -    -    -    -    -    -    -    -    -",
  /* i16*/"-   -    -    i16  -    -    -    -    -    -    -    -",
  /* u16*/"-   -    -    -    u16  -    -    -    -    -    -    -",
  /* i32*/"-   -    -    -    -    i32  -    -    -    -    -    -",
  /* u32*/"-   -    -    -    -    -    u32  -    -    -    -    -",
  /* i64*/"i64 -    -    -    -    -    -    i64  -    f64  -    c128",
  /* f32*/"-   -    -    -    -    -    -    -    f32  -    -    -",
  /* f64*/"f64 -    -    -    -    -    -    f64  -    f64  -    c128",
  /* c64*/"-   -    -    -    -    -    -    -    -    -    c64  -",
  /*c128*/"c128 -   -    -    -    -    -    c128 -    c128 -    c128"
};

/* The table itself, with the rows and columns of float32 and complex64
   that wait until they compute (#220): design section 7 */
static const char *const expectTable[NL_NDTYPES] = {
  /*      b    i8   u8   i16  u16  i32  u32  i64  f32  f64  c64  c128 */
  /* b */ "b   -    -    -    -    -    -    i64  f32  f64  c64  c128",
  /* i8 */"-   i8   -    -    -    -    -    -    -    -    -    -",
  /* u8 */"-   -    u8   -    -    -    -    -    -    -    -    -",
  /* i16*/"-   -    -    i16  -    -    -    -    -    -    -    -",
  /* u16*/"-   -    -    -    u16  -    -    -    -    -    -    -",
  /* i32*/"-   -    -    -    -    i32  -    -    -    -    -    -",
  /* u32*/"-   -    -    -    -    -    u32  -    -    -    -    -",
  /* i64*/"i64 -    -    -    -    -    -    i64  f64  f64  c128 c128",
  /* f32*/"f32 -    -    -    -    -    -    f64  f32  f64  c64  c128",
  /* f64*/"f64 -    -    -    -    -    -    f64  f64  f64  c128 c128",
  /* c64*/"c64 -    -    -    -    -    -    c128 c64  c128 c64  c128",
  /*c128*/"c128 -   -    -    -    -    -    c128 c128 c128 c128 c128"
};

typedef int (*Promote)(int, int);

static int promoteTable(int a, int b) {
  return nl_testDtypePromoteTable(a, b);
}

static void checkTable(const char *what, Promote f,
                       const char *const rows[NL_NDTYPES]) {
  int a, b, row[NL_NDTYPES];
  for (a = 0; a < NL_NDTYPES; a++) {
    readRow(rows[a], row);
    for (b = 0; b < NL_NDTYPES; b++) {
      int got = f(a, b);
      NL_CHECK_MSG(row[b] != -2, "%s: bad expected row %d", what, a);
      NL_CHECK_MSG(got == row[b], "%s(%s, %s) is %s, expected %s", what,
                   nameOf(a), nameOf(b), nameOf(got), nameOf(row[b]));
    }
  }
}

/* Commutative, idempotent, associative over all triples, the codes
   without a dtype included, and NL_NOTYPE absorbs */
static void checkLaws(const char *what, Promote f) {
  int a, b, c, bad = 0;
  for (a = -1; a < NL_NDTYPES; a++) {
    if (f(a, NL_NOTYPE) != NL_NOTYPE || f(NL_NOTYPE, a) != NL_NOTYPE)
      bad++;
    if (a >= 0 && f(a, a) != a)
      bad++;
    for (b = -1; b < NL_NDTYPES; b++) {
      if (f(a, b) != f(b, a))
        bad++;
      for (c = -1; c < NL_NDTYPES; c++) {
        if (f(f(a, b), c) != f(a, f(b, c))) {
          if (bad++ == 0)
            NL_CHECK_MSG(0, "%s not associative for %s, %s, %s", what,
                         nameOf(a), nameOf(b), nameOf(c));
        }
      }
    }
  }
  NL_CHECK_MSG(bad == 0, "%s: %d violations of its laws", what, bad);
  NL_CHECK_I64(f(NL_NDTYPES, NL_BOOL), ==, NL_NOTYPE);
  NL_CHECK_I64(f(INT_MAX, INT_MAX), ==, NL_NOTYPE);
  NL_CHECK_I64(f(INT_MIN, NL_FLOAT64), ==, NL_NOTYPE);
}

static void testPromote(void) {
  int a, b;
  checkTable("nl_dtypePromote", nl_dtypePromote, expectPromote);
  checkTable("promoteTable", promoteTable, expectTable);
  checkLaws("nl_dtypePromote", nl_dtypePromote);
  checkLaws("promoteTable", promoteTable);

  /* the result takes both inputs by same_kind and has the higher kind */
  for (a = 0; a < NL_NDTYPES; a++) {
    for (b = 0; b < NL_NDTYPES; b++) {
      int r = nl_dtypePromote(a, b), ka, kb;
      if (r == NL_NOTYPE)
        continue;
      ka = nl_dtype(a)->kind;
      kb = nl_dtype(b)->kind;
      NL_CHECK_MSG(nl_dtypeSameKind(a, r) && nl_dtypeSameKind(b, r),
                   "promote(%s, %s) = %s not same_kind", nameOf(a),
                   nameOf(b), nameOf(r));
      NL_CHECK_MSG(nl_dtype(r)->kind == (ka > kb ? ka : kb),
                   "promote(%s, %s) = %s: wrong kind", nameOf(a),
                   nameOf(b), nameOf(r));
    }
  }

  /* examples from the design: section 7 and catalog section 21 */
  NL_CHECK_I64(nl_dtypePromote(NL_BOOL, NL_BOOL), ==, NL_BOOL);
  NL_CHECK_I64(nl_dtypePromote(NL_INT64, NL_FLOAT64), ==, NL_FLOAT64);
  NL_CHECK_I64(nl_dtypePromote(NL_FLOAT64, NL_COMPLEX128), ==,
               NL_COMPLEX128);
  NL_CHECK_I64(nl_dtypePromote(NL_INT16, NL_INT16), ==, NL_INT16);
  NL_CHECK_I64(nl_dtypePromote(NL_INT16, NL_INT32), ==, NL_NOTYPE);
  NL_CHECK_I64(nl_dtypePromote(NL_INT16, NL_FLOAT64), ==, NL_NOTYPE);
  NL_CHECK_I64(nl_dtypePromote(NL_FLOAT32, NL_FLOAT64), ==, NL_NOTYPE);
  NL_CHECK_I64(nl_dtypePromote(NL_COMPLEX64, NL_COMPLEX128), ==,
               NL_NOTYPE);
  NL_CHECK_I64(nl_dtypePromote(NL_UINT8, NL_BOOL), ==, NL_NOTYPE);
}

/* ---- same_kind (design section 7, #179) -------------------------------- */

/* [from] -> [to]: 1 allowed, 0 an error */
static const char *const expectSameKind[NL_NDTYPES] = {
  /*      b i8 u8 i16 u16 i32 u32 i64 f32 f64 c64 c128 */
  /* b */ "1 0  0  0   0   0   0   1   0   1   0   1",
  /* i8 */"0 1  0  0   0   0   0   0   0   0   0   0",
  /* u8 */"0 0  1  0   0   0   0   0   0   0   0   0",
  /* i16*/"0 0  0  1   0   0   0   0   0   0   0   0",
  /* u16*/"0 0  0  0   1   0   0   0   0   0   0   0",
  /* i32*/"0 0  0  0   0   1   0   0   0   0   0   0",
  /* u32*/"0 0  0  0   0   0   1   0   0   0   0   0",
  /* i64*/"0 0  0  0   0   0   0   1   0   1   0   1",
  /* f32*/"0 0  0  0   0   0   0   0   1   0   0   0",
  /* f64*/"0 0  0  0   0   0   0   0   0   1   0   1",
  /* c64*/"0 0  0  0   0   0   0   0   0   0   1   0",
  /*c128*/"0 0  0  0   0   0   0   0   0   0   0   1"
};

static void testScalar(void) {
  /* [dtype][kind of the scalar], written out from design section 7 */
  static const int expect[NL_NDTYPES][NL_NKINDS] = {
    {NL_BOOL, NL_INT64, NL_FLOAT64, NL_COMPLEX128},
    {NL_INT8, NL_INT8, NL_FLOAT64, NL_COMPLEX128},
    {NL_UINT8, NL_UINT8, NL_FLOAT64, NL_COMPLEX128},
    {NL_INT16, NL_INT16, NL_FLOAT64, NL_COMPLEX128},
    {NL_UINT16, NL_UINT16, NL_FLOAT64, NL_COMPLEX128},
    {NL_INT32, NL_INT32, NL_FLOAT64, NL_COMPLEX128},
    {NL_UINT32, NL_UINT32, NL_FLOAT64, NL_COMPLEX128},
    {NL_INT64, NL_INT64, NL_FLOAT64, NL_COMPLEX128},
    {NL_FLOAT32, NL_FLOAT32, NL_FLOAT32, NL_COMPLEX64},
    {NL_FLOAT64, NL_FLOAT64, NL_FLOAT64, NL_COMPLEX128},
    {NL_COMPLEX64, NL_COMPLEX64, NL_COMPLEX64, NL_COMPLEX64},
    {NL_COMPLEX128, NL_COMPLEX128, NL_COMPLEX128, NL_COMPLEX128}
  };
  int a, k;
  for (a = 0; a < NL_NDTYPES; a++) {
    for (k = 0; k < NL_NKINDS; k++) {
      int got = nl_dtypeScalar(a, k);
      NL_CHECK_MSG(got == expect[a][k], "%s with a scalar of kind %d gives "
                   "%d, expected %d", nl_dtype(a)->name, k, got,
                   expect[a][k]);
    }
  }
  NL_CHECK_I64(nl_dtypeScalar(NL_NOTYPE, NL_KIND_INT), ==, NL_NOTYPE);
  NL_CHECK_I64(nl_dtypeScalar(NL_NDTYPES, NL_KIND_INT), ==, NL_NOTYPE);
  NL_CHECK_I64(nl_dtypeScalar(NL_FLOAT64, -1), ==, NL_NOTYPE);
  NL_CHECK_I64(nl_dtypeScalar(NL_COMPLEX128, NL_NKINDS), ==, NL_NOTYPE);
}

static void testSameKind(void) {
  int a, b, c, bad = 0;
  for (a = 0; a < NL_NDTYPES; a++) {
    const char *row = expectSameKind[a];
    for (b = 0; b < NL_NDTYPES; b++) {
      char tok[8];
      int want, got = nl_dtypeSameKind(a, b);
      nextWord(&row, tok);
      want = strcmp(tok, "1") == 0 ? 1 : strcmp(tok, "0") == 0 ? 0 : -1;
      NL_CHECK_MSG(want >= 0, "same_kind: bad expected row %d", a);
      NL_CHECK_MSG(got == want, "same_kind(%s -> %s) is %d, expected %d",
                   nameOf(a), nameOf(b), got, want);
    }
  }
  /* reflexive and transitive */
  for (a = 0; a < NL_NDTYPES; a++) {
    if (!nl_dtypeSameKind(a, a))
      bad++;
    for (b = 0; b < NL_NDTYPES; b++)
      for (c = 0; c < NL_NDTYPES; c++)
        if (nl_dtypeSameKind(a, b) && nl_dtypeSameKind(b, c)
            && !nl_dtypeSameKind(a, c))
          bad++;
  }
  NL_CHECK_I64(bad, ==, 0);
  /* codes without a dtype */
  NL_CHECK_I64(nl_dtypeSameKind(NL_NOTYPE, NL_FLOAT64), ==, 0);
  NL_CHECK_I64(nl_dtypeSameKind(NL_FLOAT64, NL_NDTYPES), ==, 0);
  NL_CHECK_I64(nl_dtypeSameKind(NL_NOTYPE, NL_NOTYPE), ==, 0);
  NL_CHECK_I64(nl_dtypeSameKind(INT_MIN, INT_MAX), ==, 0);
}

/* ---- Kinds ------------------------------------------------------------- */

static void testKinds(void) {
  NL_CHECK(NL_KIND_BOOL < NL_KIND_INT && NL_KIND_INT < NL_KIND_FLOAT
           && NL_KIND_FLOAT < NL_KIND_COMPLEX);
  NL_CHECK_I64(nl_dtypeOfKind(NL_KIND_BOOL), ==, NL_BOOL);
  NL_CHECK_I64(nl_dtypeOfKind(NL_KIND_INT), ==, NL_INT64);
  NL_CHECK_I64(nl_dtypeOfKind(NL_KIND_FLOAT), ==, NL_FLOAT64);
  NL_CHECK_I64(nl_dtypeOfKind(NL_KIND_COMPLEX), ==, NL_COMPLEX128);
  NL_CHECK_I64(nl_dtypeOfKind(-1), ==, NL_NOTYPE);
  NL_CHECK_I64(nl_dtypeOfKind(NL_NKINDS), ==, NL_NOTYPE);
  NL_CHECK_I64(nl_dtypeOfKind(INT_MAX), ==, NL_NOTYPE);
}

/* ---- Complex: layout ------------------------------------------------- */

static void testComplexLayout(void) {
  NL_CHECK_U64(sizeof(nl_Complex), ==, 16);
  NL_CHECK_U64(offsetof(nl_Complex, re), ==, 0);
  NL_CHECK_U64(offsetof(nl_Complex, im), ==, 8);
  NL_CHECK_U64(_Alignof(nl_Complex), ==, _Alignof(double));
  NL_CHECK_U64(sizeof(nl_Complex64), ==, 8);
  NL_CHECK_U64(offsetof(nl_Complex64, re), ==, 0);
  NL_CHECK_U64(offsetof(nl_Complex64, im), ==, 4);
  NL_CHECK_U64(_Alignof(nl_Complex64), ==, _Alignof(float));
}

/* ---- Complex: fixed values --------------------------------------------- */

/* A NaN expected: only "is NaN", because IEEE leaves its sign and payload
   open (design section 9) */
#define NLT_NAN 1u

typedef struct Case {
  double a, b, c, d;
  uint64_t re, im;
} Case;

static void checkCase(const char *op, const Case *t, nl_Complex q) {
  int okRe = t->re == NLT_NAN ? isnan(q.re) : toBits(q.re) == t->re;
  int okIm = t->im == NLT_NAN ? isnan(q.im) : toBits(q.im) == t->im;
  NL_CHECK_MSG(okRe && okIm,
               "(%.17g%+.17gi) %s (%.17g%+.17gi) = %.17g%+.17gi "
               "(0x%016" PRIx64 " 0x%016" PRIx64 ")", t->a, t->b, op,
               t->c, t->d, q.re, q.im, toBits(q.re), toBits(q.im));
}

/* Expected bits computed one IEEE operation at a time from the formulas
   of design section 2 (Python floats) */
static void testComplexFixed(void) {
  static const Case mul[] = {
    {1.0, 2.0, 3.0, 4.0, 0xc014000000000000u, 0x4024000000000000u},
    {0.1, 0.2, 0.3, 0.4, 0xbfa999999999999cu, 0x3fb999999999999au},
    /* design section 9: (1 + 0i) * math.huge and (inf + 0i) * (1 + 0i) */
    {1.0, 0.0, INFINITY, 0.0, 0x7ff0000000000000u, NLT_NAN},
    {INFINITY, 0.0, 1.0, 0.0, 0x7ff0000000000000u, NLT_NAN},
    {-0.0, 0.0, 1.0, 0.0, 0x8000000000000000u, 0x0000000000000000u},
    {0.001, 7.0, -2.5, 1e-300, 0xbf647ae147ae147bu, 0xc031800000000000u},
    {1e+200, 1e+200, 1e+200, -1e+200, 0x7ff0000000000000u, NLT_NAN},
    {-1.5, 0.25, 0.75, -3.125, 0xbfd6000000000000u, 0x4013800000000000u},
    {0.3333333333333333, 0.6666666666666666, 0.42857142857142855,
     -0.45454545454545453, 0x3fdc896b7f7225adu, 0x3fc12d6fee44b5c0u}
  };
  static const Case div[] = {
    /* |c| < |d| and |c| > |d| and |c| = |d| */
    {1.0, 2.0, 3.0, 4.0, 0x3fdc28f5c28f5c29u, 0x3fb47ae147ae147bu},
    {1.0, 2.0, 4.0, 3.0, 0x3fd999999999999au, 0x3fc999999999999au},
    {1.0, 2.0, 2.0, 2.0, 0x3fe8000000000000u, 0x3fd0000000000000u},
    /* |c| = |d| takes the first branch: the second gives -0 + 1i */
    {1.0, 1.0, 1.0, -1.0, 0x0000000000000000u, 0x3ff0000000000000u},
    /* design section 9: (1 + 0i) / (0 + 0i) and (1 + 1i) / (inf + 0i) */
    {1.0, 0.0, 0.0, 0.0, NLT_NAN, NLT_NAN},
    {1.0, 1.0, INFINITY, 0.0, 0x0000000000000000u, 0x0000000000000000u},
    /* design section 2: Smith overflows near the largest double */
    {1e+308, 1e+308, 1e+308, 1e+308, NLT_NAN, 0x0000000000000000u},
    {0.1, 0.7, -0.3, 0.2, 0x3feb13b13b13b13bu, 0xbffc4ec4ec4ec4ebu},
    {-1.0, 0.0, -0.0, 1.0, 0x0000000000000000u, 0x3ff0000000000000u},
    {0.3333333333333333, 0.6666666666666666, 0.42857142857142855,
     -0.45454545454545453, 0xbfda44004b862890u, 0x3ff1ecad2c9f0377u},
    {5.0, -7.0, 1e-200, 3e-200, 0xe980b8e0acac4eafu, 0xe986fe34ed6cec30u},
    {0.0, 0.0, -2.0, 1.0, 0x8000000000000000u, 0x8000000000000000u}
  };
  size_t k;
  nl_Complex z, w;

  for (k = 0; k < sizeof mul / sizeof mul[0]; k++) {
    z = nl_complex(mul[k].a, mul[k].b);
    w = nl_complex(mul[k].c, mul[k].d);
    checkCase("*", &mul[k], nl_cmul(z, w));
  }
  for (k = 0; k < sizeof div / sizeof div[0]; k++) {
    z = nl_complex(div[k].a, div[k].b);
    w = nl_complex(div[k].c, div[k].d);
    checkCase("/", &div[k], nl_cdiv(z, w));
  }

  /* add, sub, neg, conj: signed zeros come through */
  z = nl_cadd(nl_complex(-0.0, 1.5), nl_complex(-0.0, -1.5));
  NL_CHECK_U64(toBits(z.re), ==, toBits(-0.0));
  NL_CHECK_U64(toBits(z.im), ==, toBits(0.0));
  z = nl_csub(nl_complex(0.0, -0.0), nl_complex(0.0, 0.0));
  NL_CHECK_U64(toBits(z.re), ==, toBits(0.0));
  NL_CHECK_U64(toBits(z.im), ==, toBits(-0.0));
  z = nl_cneg(nl_complex(0.0, -2.5));
  NL_CHECK_U64(toBits(z.re), ==, toBits(-0.0));
  NL_CHECK_F64(z.im, ==, 2.5);
  z = nl_cconj(nl_complex(-1.0, 0.0));
  NL_CHECK_F64(z.re, ==, -1.0);
  NL_CHECK_U64(toBits(z.im), ==, toBits(-0.0));
  z = nl_cadd(nl_complex(0.1, 1e16), nl_complex(0.2, 1.0));
  NL_CHECK_F64(z.re, ==, 0.1 + 0.2);
  NL_CHECK_F64(z.im, ==, 1e16);

  /* abs through hypot: exact cases and the special values of C99 */
  NL_CHECK_F64(nl_cabs(nl_complex(3.0, 4.0)), ==, 5.0);
  NL_CHECK_F64(nl_cabs(nl_complex(-5.0, 12.0)), ==, 13.0);
  NL_CHECK_U64(toBits(nl_cabs(nl_complex(-0.0, -0.0))), ==, 0u);
  NL_CHECK_F64(nl_cabs(nl_complex(INFINITY, NAN)), ==, INFINITY);
  NL_CHECK_F64(nl_cabs(nl_complex(NAN, -INFINITY)), ==, INFINITY);
  NL_CHECK(isnan(nl_cabs(nl_complex(NAN, 0.0))));
  /* no overflow where re^2 + im^2 would overflow */
  NL_CHECK(isfinite(nl_cabs(nl_complex(1e308, 1e308))));
  NL_CHECK_F64(nl_cabs(nl_complex(1e308, 1e308)), >, 1.4e308);
}

/* ---- Complex: the formula one rounded operation at a time -------------- */

/* The formulas of design section 2 with every intermediate result stored
   in a volatile double, so that each operation is rounded on its own
   whatever the compiler does with the inline functions */
static nl_Complex stepMul(double a, double b, double c, double d) {
  volatile double ac = a * c, bd = b * d, ad = a * d, bc = b * c;
  volatile double re = ac - bd, im = ad + bc;
  return nl_complex(re, im);
}

static nl_Complex stepDiv(double a, double b, double c, double d) {
  volatile double r, dr, n, br, ar, t, u, re, im;
  if (fabs(c) >= fabs(d)) {
    r = d / c;
    dr = d * r;
    n = c + dr;
    br = b * r;
    t = a + br;
    ar = a * r;
    u = b - ar;
  }
  else {
    r = c / d;
    dr = c * r;
    n = dr + d;
    ar = a * r;
    t = ar + b;
    br = b * r;
    u = br - a;
  }
  re = t / n;
  im = u / n;
  return nl_complex(re, im);
}

/* One call of the C library's hypot per value, never in a loop */
static NL_NOINLINE double scalarHypot(double x, double y) {
  return hypot(x, y);
}

#define NRANDOM 200000

static void testComplexRandom(void) {
  static nl_Complex z[NRANDOM], w[NRANDOM], p[NRANDOM], q[NRANDOM];
  static double m[NRANDOM];
  Rng rng = {20261219u};
  int64_t k, badMul = 0, badDiv = 0, badAbs = 0, ties = 0, branch1 = 0;

  for (k = 0; k < NRANDOM; k++) {
    z[k] = nl_complex(rndDouble(&rng), rndDouble(&rng));
    w[k] = nl_complex(rndDouble(&rng), rndDouble(&rng));
    if (k % 97 == 0)              /* |c| = |d|: the first branch */
      w[k].im = (k % 2) ? -w[k].re : w[k].re;
    if (w[k].re == 0.0 && w[k].im == 0.0)
      w[k].re = 1.0;
  }
  /* the operations in plain loops, as kernels will run them */
  for (k = 0; k < NRANDOM; k++)
    p[k] = nl_cmul(z[k], w[k]);
  for (k = 0; k < NRANDOM; k++)
    q[k] = nl_cdiv(z[k], w[k]);
  for (k = 0; k < NRANDOM; k++)
    m[k] = nl_cabs(z[k]);

  for (k = 0; k < NRANDOM; k++) {
    nl_Complex sp = stepMul(z[k].re, z[k].im, w[k].re, w[k].im);
    nl_Complex sq = stepDiv(z[k].re, z[k].im, w[k].re, w[k].im);
    double sm = scalarHypot(z[k].re, z[k].im);
    if (fabs(w[k].re) == fabs(w[k].im))
      ties++;
    if (fabs(w[k].re) >= fabs(w[k].im))
      branch1++;
    if (toBits(p[k].re) != toBits(sp.re) || toBits(p[k].im) != toBits(sp.im))
      if (badMul++ == 0)
        NL_CHECK_MSG(0, "product %" PRId64 " differs", k);
    if (toBits(q[k].re) != toBits(sq.re) || toBits(q[k].im) != toBits(sq.im))
      if (badDiv++ == 0)
        NL_CHECK_MSG(0, "quotient %" PRId64 " differs", k);
    if (toBits(m[k]) != toBits(sm))
      if (badAbs++ == 0)
        NL_CHECK_MSG(0, "abs %" PRId64 ": %.17g, hypot %.17g", k, m[k], sm);
  }
  NL_CHECK_I64(badMul, ==, 0);
  NL_CHECK_I64(badDiv, ==, 0);
  NL_CHECK_I64(badAbs, ==, 0);
  /* both branches of Smith and the tie were reached */
  NL_CHECK_I64(ties, >=, NRANDOM / 200);
  NL_CHECK_I64(branch1, >, NRANDOM / 3);
  NL_CHECK_I64(NRANDOM - branch1, >, NRANDOM / 3);
}

int main(void) {
  NL_RUN(testDescriptors);
  NL_RUN(testNames);
  NL_RUN(testPromote);
  NL_RUN(testScalar);
  NL_RUN(testSameKind);
  NL_RUN(testKinds);
  NL_RUN(testComplexLayout);
  NL_RUN(testComplexFixed);
  NL_RUN(testComplexRandom);
  return nlt_finish();
}
