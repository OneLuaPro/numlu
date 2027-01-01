/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlelem.c - the elementwise functions: one call of them (operands, dtype
** of the result, {out = A}, and the walk with an own kernel or a VML
** function; task math-promote), and the functions add, sub, mul, div,
** floordiv, mod, pow, neg, abs and sqrt (task math-arith), floor, ceil,
** round, rint, trunc, sign, conj, angle, minimum, maximum and clip (task
** math-own), exp, log, log10, log2, the trigonometric and hyperbolic
** functions with their inverses, atan2, hypot, erf and erfc (task math-vml),
** eq, ne, lt, le, gt, ge, the logical functions, isnan, isinf, isfinite and
** where (task math-compare; design sections 7, 9 and 11, #20, #32, #43, #61,
** #68, #93, #151, #152, #165, #179, #182, #200, #264, #270, #271, #272,
** #273, #274, #276)
**
** Their ldoc blocks are the fields doc of tools/kernels.lua, which the
** generator writes to nlgen_doc.c in the build directory.
*/

#include "lnlelem.h"

#include <math.h>
#include <string.h>

#include "bebase.h"
#include "bevml.h"
#include "lnlarray.h"
#include "lnlcall.h"
#include "lnlindex.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlkernel.h"

static const lnl_Option elemOpts[] = {
  {"out", LNL_OPT_ARRAY, NULL},
  {NULL, 0, NULL}
};

/* ---- The walk ------------------------------------------------------------ */

/* What computes the elements: an own kernel (run) or a VML function
   (block), each with its context. If the array of out has another dtype
   than the result, convert brings the elements into it, a piece of
   NL_ITER_BUFFER elements at a time through a buffer on the C stack. */
typedef struct Work {
  nl_IterRunFn run;
  nl_IterBlockFn block;
  void *ctx;
  nl_IterRunFn convert;           /* NULL: written directly */
  int nin;                        /* the arrays among the inputs */
  int divisor;                    /* the array among them that divides in
                                     int64 (1 or 2), 0 for none */
  int64_t size[1 + NL_ITER_MAXIN]; /* bytes per element: [0] the result
                                     before the conversion, then the
                                     arrays */
  int64_t outSize;                /* bytes per element of out */
} Work;

/* Converts the n results at from into the elements at to; no pair of
   same_kind refuses an element (nlkernel.h) */
static void convertPiece(const Work *w, int64_t n, char *to, int64_t stride,
                         lnl_Element *from) {
  nl_ConvCtx none = {NULL};
  char *p[2];
  int64_t s[2];
  p[0] = to;
  p[1] = (char *)from;
  s[0] = stride;
  s[1] = w->size[0];
  w->convert(&none, n, p, s);
}

static void convertRun(void *ctx, int64_t n, char *const p[],
                       const int64_t s[]) {
  const Work *w = (const Work *)ctx;
  lnl_Element piece[NL_ITER_BUFFER];
  int64_t i, m;
  for (i = 0; i < n; i += m) {
    char *q[1 + NL_ITER_MAXIN];
    int64_t t[1 + NL_ITER_MAXIN];
    int k;
    m = n - i < NL_ITER_BUFFER ? n - i : NL_ITER_BUFFER;
    q[0] = (char *)piece;
    t[0] = w->size[0];
    for (k = 1; k <= w->nin; k++) {
      q[k] = p[k] + i * s[k];
      t[k] = s[k];
    }
    w->run(w->ctx, m, q, t);
    convertPiece(w, m, p[0] + i * s[0], s[0], piece);
  }
}

static void convertBlock(void *ctx, int64_t n, char *const p[]) {
  const Work *w = (const Work *)ctx;
  lnl_Element piece[NL_ITER_BUFFER];
  int64_t i, m;
  for (i = 0; i < n; i += m) {
    char *q[1 + NL_ITER_MAXIN];
    int k;
    m = n - i < NL_ITER_BUFFER ? n - i : NL_ITER_BUFFER;
    q[0] = (char *)piece;
    for (k = 1; k <= w->nin; k++)
      q[k] = p[k] + i * w->size[k];
    w->block(w->ctx, m, q);
    convertPiece(w, m, p[0] + i * w->outSize, w->outSize, piece);
  }
}

/* Computes the elements of dtype result into out, which has that dtype or
   takes it by same_kind. The arrays are held. Returns the status of
   nl_iterInit: NL_OK or NL_ENOMEM. */
static int compute(lnl_Call *call, Work *w, int result, const nl_Array *out,
                   const nl_Array *const in[]) {
  nl_Iter it;
  int k, rc, own = w->run != NULL;
  void *ctx = w->ctx;
  w->convert = NULL;
  if (out->dtype != result) {
    w->convert = nl_kernConvert[result][out->dtype];
    w->size[0] = (int64_t)nl_dtype(result)->size;
    w->outSize = (int64_t)nl_dtype(out->dtype)->size;
    for (k = 0; k < w->nin; k++)
      w->size[k + 1] = (int64_t)nl_dtype(in[k]->dtype)->size;
    ctx = w;
  }
  rc = nl_iterInit(&it, out, w->nin, in, own ? 0 : NL_ITER_BLOCKS,
                   &call->lowMemory);
  if (rc != NL_OK)
    return rc;
  if (own)
    nl_iterRuns(&it, w->convert != NULL ? convertRun : w->run, ctx);
  else
    rc = be_vmlRun(&it, w->convert != NULL ? convertBlock : w->block, ctx);
  nl_iterFree(&it);
  return rc;
}

/* ---- Checks -------------------------------------------------------------- */

/* Reads the operand at argument arg into *o as lnl_checkOperand does;
   takesBool: a Lua Boolean is a value too. expected names in the error what
   the argument may be. */
static void readOperand(lua_State *L, int arg, const char *fname,
                        int takesBool, const char *expected,
                        lnl_Operand *o) {
  o->arg = 0;
  o->a = NULL;
  o->kind = lnl_valueKind(L, arg);
  if (o->kind == NL_KIND_INT || o->kind == NL_KIND_FLOAT
      || o->kind == NL_KIND_COMPLEX
      || (takesBool && o->kind == NL_KIND_BOOL))
    return;
  if (lnl_testArray(L, arg) == NULL && lua_type(L, arg) != LUA_TTABLE)
    luaL_typeerror(L, arg, expected);
  o->a = lnl_checkArray(L, arg, fname);
  o->arg = arg;
  o->kind = nl_dtype(o->a->dtype)->kind;
}

static const char numberExpected[] = "numlu.array, number or complex value";

void lnl_checkOperand(lua_State *L, int arg, const char *fname,
                      lnl_Operand *o) {
  readOperand(L, arg, fname, 0, numberExpected, o);
}

int lnl_checkOut(lua_State *L, const char *fname, int opts, int dtype,
                 int32_t ndim, const int64_t *shape) {
  const nl_DType *from = nl_dtype(dtype), *to;
  nl_Array *a;
  lnl_pushOption(L, opts, "out");
  a = lnl_testArray(L, -1);
  if (a == NULL || a->buffer == NULL)
    lnl_error(L, fname, "option 'out' is an array that " LNL_RELEASED);
  if (nl_arrayReadOnly(a))
    lnl_error(L, fname, "option 'out' is a read-only array; A:copy() gives "
              "one that can be written");
  to = nl_dtype(a->dtype);
  if (!nl_dtypeSameKind(from->code, to->code))
    lnl_error(L, fname, "option 'out' is an array of dtype %s, which does "
              "not take the %s result%s", to->name, from->name,
              to->cls == NL_CLASS_STORAGE
              ? ": a storage type meets only its own dtype" : "");
  if (a->ndim != ndim || memcmp(nl_arrayShape(a), shape,
                                (size_t)ndim * sizeof shape[0]) != 0)
    lnl_error(L, fname, "option 'out' has shape %s, the result has shape %s",
              lnl_pushShape(L, a->ndim, nl_arrayShape(a)),
              lnl_pushShape(L, ndim, shape));
  return lua_gettop(L);
}

int lnl_refuseStorage(lua_State *L, const char *fname, int dtype) {
  const nl_DType *d = nl_dtype(dtype);
  return lnl_error(L, fname, "%s is a storage type and does not compute; "
                   "convert with A:astype(\"%s\")", d->name,
                   d->kind == NL_KIND_COMPLEX ? "complex128" : "float64");
}

/* Raises the error for operands that the catalog refuses (section 21): a
   is the dtype of an array, b that of the other array or of the scalar,
   NL_NOTYPE with one operand. onlyBool: the function takes bool alone;
   noComplex: it has no result for complex values. The dtypes of two
   arrays that must not meet are checked by the caller. */
static int refuse(lua_State *L, const char *fname, int a, int b,
                  int onlyBool, int noComplex) {
  const nl_DType *da = nl_dtype(a), *db = nl_dtype(b == NL_NOTYPE ? a : b);
  if (onlyBool)
    return lnl_error(L, fname, "needs bool operands, got %s; A:ne(0) gives a "
                     "bool array",
                     (da->code != NL_BOOL ? da : db)->name);
  if (noComplex
      && (da->kind == NL_KIND_COMPLEX || db->kind == NL_KIND_COMPLEX))
    return lnl_error(L, fname, "is not defined for complex values; "
                     "A:real() and A:abs() give real ones");
  return lnl_refuseStorage(L, fname,
                           (da->cls == NL_CLASS_STORAGE ? da : db)->code);
}

/* ---- Division in int64 --------------------------------------------------- */

/* Whether an element of the divisor b (bool or int64, held) is 0. The walk
   of the iterator has its own order, so the first zero in column order,
   which the message names, is searched again: idx gets its indices. */
static int findZero(const nl_Array *b, int64_t *idx) {
  static const int64_t still[1] = {0};
  const nl_IterRunFn kern = nl_kernZero[b->dtype];
  nl_ZeroCtx ctx = {NULL};
  nl_Iter it;
  int64_t count = nl_arrayCount(b), offset = 0, i;
  int32_t k;
  if (nl_iterInit(&it, b, 0, NULL, NL_ITER_NOWRITE, NULL) != NL_OK)
    return 0;                                   /* never: b is an array, and
                                                   nothing is allocated */
  nl_iterRuns(&it, kern, &ctx);
  nl_iterFree(&it);
  if (ctx.bad == NULL)
    return 0;
  for (k = 0; k < b->ndim; k++)
    idx[k] = 1;
  for (i = 0; i < count; i++) {
    char *p[1];
    ctx.bad = NULL;
    p[0] = nl_arrayData(b) + offset;
    kern(&ctx, 1, p, still);
    if (ctx.bad != NULL)
      return 1;
    lnl_nextPlace(b, idx, &offset);
  }
  return 0;                                     /* another lane wrote into b
                                                   meanwhile */
}

/* The error of // and % for a divisor 0 in int64; place names it */
static int zeroDivisor(lua_State *L, const char *fname, const char *place,
                       int dtype) {
  return lnl_error(L, fname, "integer division by 0: %s is %s", place,
                   dtype == NL_BOOL ? "false" : "0");
}

/* ---- One call ------------------------------------------------------------ */

/* The end of every function: makes the result or takes the array of out
   (given: the option was given in the table at argument opts), holds the
   arrays at args[0 ... nin-1], looks for a zero divisor, computes and
   pushes the result */
static int finish(lnl_Call *call, Work *w, int result, int given, int opts,
                  int32_t ndim, const int64_t *shape, int *args) {
  lua_State *L = call->L;
  nl_ArrayStore held1, held2, held3, held4;
  nl_Array *const ops[1 + NL_ITER_MAXIN] = {&held1.a, &held2.a, &held3.a,
                                            &held4.a};
  nl_Array *made = NULL;
  const nl_Array *in[NL_ITER_MAXIN], *out;
  int64_t idx[NL_MAXDIM];
  int k, rc;
  if (given) {
    args[w->nin] = lnl_checkOut(L, call->fname, opts, result, ndim, shape);
    lnl_callHold(call, w->nin + 1, args, ops);
    out = ops[w->nin];
  } else {
    out = made = lnl_newArray(call, result, ndim, shape, 0);
    lnl_callHold(call, w->nin, args, ops);
  }
  for (k = 0; k < w->nin; k++)
    in[k] = ops[k];
  /* the whole divisor before anything is written, so that {out = A} is
     never half computed; a result without elements divides nothing */
  if (w->divisor != 0 && nl_arrayCount(out) > 0
      && findZero(in[w->divisor - 1], idx)) {
    int dtype = in[w->divisor - 1]->dtype;
    int32_t n = in[w->divisor - 1]->ndim;
    if (made != NULL)
      nl_arrayRelease(made);                    /* no script has seen it */
    lnl_callDrop(call);
    return zeroDivisor(L, call->fname, lnl_pushPlace(L, "B", n, idx), dtype);
  }
  rc = compute(call, w, result, out, in);
  lnl_callDrop(call);
  if (rc != NL_OK)                              /* NL_ENOMEM: everything
                                                   else is checked */
    return lnl_error(L, call->fname, "not enough memory for the temporary "
                     "memory of the call (buffers, or a copy of an operand "
                     "that shares memory with option 'out')");
  return 1;                                     /* the new array or the one
                                                   of out is on top */
}

int lnl_elemUnary(lua_State *L, const char *fname, int fn,
                  const char *scalar) {
  lnl_Call call;
  lnl_OptValue v[1];
  const nl_Array *a;
  Work w;
  int args[2] = {1, 0}, result;
  lnl_callBegin(L, &call, fname);
  if (scalar != NULL && lua_type(L, 1) == LUA_TNUMBER)
    return lnl_error(L, fname, "the argument is a Lua number; use %s",
                     scalar);
  a = lnl_checkArray(L, 1, fname);
  lnl_checkOptions(L, 2, fname, elemOpts, v);
  result = nl_kernUnaryResult[fn][a->dtype];
  if (result == NL_NOTYPE)
    return refuse(L, fname, a->dtype, NL_NOTYPE,
                  nl_kernUnaryResult[fn][NL_FLOAT64] == NL_NOTYPE,
                  nl_kernUnaryResult[fn][NL_COMPLEX128] == NL_NOTYPE);
  w.nin = 1;
  w.divisor = 0;
  w.ctx = NULL;
  w.run = nl_kernUnary[fn][a->dtype];
  w.block = be_vmlUnary[fn][a->dtype];
  return finish(&call, &w, result, v[0].type != 0, 2, a->ndim,
                nl_arrayShape(a), args);
}

#define NL_NOFUNCTION (-1)

/* pow with the Lua number 2 or 0.5 as the exponent at argument arg computes
   as x * x or sqrt(x), as NumPy does: A ^ 0.5 is A:sqrt() to the last bit
   (design section 9, #165, #200). Returns the function with one input,
   NL_NOFUNCTION for another exponent. An lcomplex value is none of the two
   numbers, also with the imaginary part 0. */
static int powShortcut(lua_State *L, int arg) {
  double e;
  if (lua_type(L, arg) != LUA_TNUMBER)
    return NL_NOFUNCTION;
  e = (double)lua_tonumber(L, arg);
  return e == 2.0 ? NL_UN_SQUARE : e == 0.5 ? NL_UN_SQRT : NL_NOFUNCTION;
}

/* The comparison that gives for (b, a) what fn gives for (a, b) */
static int turned(int fn) {
  switch (fn) {
  case NL_BIN_LT: return NL_BIN_GT;
  case NL_BIN_LE: return NL_BIN_GE;
  case NL_BIN_GT: return NL_BIN_LT;
  case NL_BIN_GE: return NL_BIN_LE;
  default: return fn;                           /* eq, ne */
  }
}

/* Brings the Lua number or complex value at idx to the form in which an
   array of the storage type dtype is compared with it, writes it to *v and
   returns its dtype, the second one of the kernel. Integer dtypes compare
   exactly, with int64 or float64; float32 and complex64 compare with the
   value rounded to them (design section 11, #152). A real array equals a
   complex value only if its imaginary part is 0, which is checked after
   the rounding; otherwise NaN takes its place, which equals nothing. */
static int compareValue(lua_State *L, int idx, int kind, int dtype,
                        lnl_Element *v) {
  const nl_DType *d = nl_dtype(dtype);
  int to = d->kind != NL_KIND_INT ? dtype
    : kind == NL_KIND_INT ? NL_INT64 : NL_FLOAT64;
  if (kind == NL_KIND_COMPLEX && d->kind != NL_KIND_COMPLEX) {
    if (to == NL_FLOAT32) {
      float part[2];
      lnl_toElement(L, idx, NL_COMPLEX64, v->bytes);
      memcpy(part, v->bytes, sizeof part);
      if (part[1] != 0.0f)
        part[0] = NAN;
      memcpy(v->bytes, part, sizeof part[0]);
    } else {
      lnl_toElement(L, idx, NL_COMPLEX128, v->bytes);
      v->d = v->z.im != 0.0 ? (double)NAN : v->z.re;
    }
    return to;
  }
  lnl_toElement(L, idx, to, v->bytes);          /* fits always */
  return to;
}

int lnl_elemBinary(lua_State *L, const char *fname, int fn) {
  /* the logical functions, which take bool alone, take a Lua Boolean too */
  const int onlyBool = nl_kernBinaryResult[fn][NL_FLOAT64][NL_FLOAT64]
    == NL_NOTYPE;
  const int noComplex = nl_kernBinaryResult[fn][NL_COMPLEX128][NL_COMPLEX128]
    == NL_NOTYPE;
  const char *expected = onlyBool ? "numlu.array or boolean"
    : numberExpected;
  lnl_Call call;
  lnl_OptValue v[1];
  lnl_Operand o[2];
  lnl_Element value;
  nl_ScalarCtx scalarRun;
  be_ScalarCtx scalarBlock;
  const nl_Array *in[2];
  Work w;
  int args[3], dtype[2], result, divides, shortcut, valueAt = 0, k;
  int anyComplex;
  int32_t ndim;
  int64_t shape[NL_MAXDIM];
  lnl_callBegin(L, &call, fname);
  readOperand(L, 1, fname, onlyBool, expected, &o[0]);
  readOperand(L, 2, fname, onlyBool, expected, &o[1]);
  lnl_checkOptions(L, 3, fname, elemOpts, v);
  anyComplex = o[0].kind == NL_KIND_COMPLEX || o[1].kind == NL_KIND_COMPLEX;
  w.nin = 0;
  for (k = 0; k < 2; k++) {
    if (o[k].a == NULL) {
      valueAt = k + 1;
      continue;
    }
    dtype[k] = o[k].a->dtype;
    in[w.nin] = o[k].a;
    args[w.nin++] = o[k].arg;
  }
  if (w.nin == 0)
    return lnl_error(L, fname, "A and B are both Lua values; at least one "
                     "must be an array");
  if (valueAt != 0)                             /* weak (design section 7) */
    dtype[valueAt - 1] = nl_dtypeScalar(dtype[2 - valueAt],
                                        o[valueAt - 1].kind);
  result = nl_kernBinaryResult[fn][dtype[0]][dtype[1]];
  w.ctx = NULL;
  w.block = NULL;
  if (valueAt != 0 && nl_dtype(in[0]->dtype)->cls == NL_CLASS_STORAGE) {
    /* only the comparisons have kernels for that: the array is their first
       operand, and the result is the one of every dtype */
    result = NL_NOTYPE;
    k = compareValue(L, valueAt, o[valueAt - 1].kind, in[0]->dtype, &value);
    scalarRun.run = nl_kernBinary[valueAt == 1 ? turned(fn) : fn]
      [in[0]->dtype][k];
    if (scalarRun.run != NULL && !(noComplex && anyComplex)) {
      scalarRun.ctx = NULL;
      scalarRun.nin = 2;
      scalarRun.value[0] = NULL;
      scalarRun.value[1] = value.bytes;
      w.run = nl_kernScalar;
      w.ctx = &scalarRun;
      w.divisor = 0;
      return finish(&call, &w,
                    nl_kernBinaryResult[fn][NL_FLOAT64][NL_FLOAT64],
                    v[0].type != 0, 3, in[0]->ndim, nl_arrayShape(in[0]),
                    args);
    }
  }
  if (result == NL_NOTYPE) {
    if (w.nin == 2 && !onlyBool && !(noComplex && anyComplex)) {
      lnl_checkPromote(L, fname, "", in[0], in[1]);
      if (nl_kernBinary[fn][dtype[0]][NL_INT64] != NULL
          || nl_kernBinary[fn][dtype[0]][dtype[0]] != NULL)
        /* lt, le, gt, ge: they have a kernel for a Lua number */
        return lnl_error(L, fname, "%s is a storage type and is ordered "
                         "only against a Lua number; convert both arrays "
                         "with A:astype(\"%s\")", nl_dtype(dtype[0])->name,
                         nl_dtype(nl_dtypeOfKind(o[0].kind))->name);
    }
    return refuse(L, fname, in[0]->dtype, dtype[valueAt == 1 ? 0 : 1],
                  onlyBool, noComplex);
  }
  divides = (fn == NL_BIN_FLOORDIV || fn == NL_BIN_MOD)
    && result == NL_INT64;
  if (divides && valueAt == 2 && lua_tointeger(L, 2) == 0
      && nl_arrayCount(in[0]) > 0)
    return zeroDivisor(L, fname, "B", NL_INT64);
  w.divisor = divides && valueAt != 2 ? w.nin : 0; /* B: the last array */
  w.run = nl_kernBinary[fn][dtype[0]][dtype[1]];
  w.block = be_vmlBinary[fn][dtype[0]][dtype[1]];
  if (fn == NL_BIN_POW && valueAt == 2
      && (shortcut = powShortcut(L, 2)) != NL_NOFUNCTION) {
    w.run = nl_kernUnary[shortcut][dtype[0]];
    w.block = be_vmlUnary[shortcut][dtype[0]];
  } else if (valueAt != 0) {
    int at = valueAt - 1;
    if (w.run != NULL) {
      scalarRun.run = w.run;
      scalarRun.ctx = NULL;
      scalarRun.nin = 2;
      scalarRun.value[at] = value.bytes;
      scalarRun.value[1 - at] = NULL;
      w.run = nl_kernScalar;
      w.ctx = &scalarRun;
    } else if (fn == NL_BIN_POW && valueAt == 2
               && !(result == NL_FLOAT64
                    && be_vmlPowxAvoid((double)lua_tonumber(L, 2)))) {
      /* a scalar exponent has functions of its own, for float64 and
         complex128 (bevml.h, #200) */
      dtype[1] = result;
      w.block = be_vmlPowx[dtype[0]][result];
      w.ctx = value.bytes;
    } else {
      scalarBlock.fn = fn;
      scalarBlock.at = valueAt;
      scalarBlock.dtype = dtype[at];
      scalarBlock.other = dtype[1 - at];
      scalarBlock.value = value.bytes;
      w.block = be_vmlScalar;
      w.ctx = &scalarBlock;
    }
    /* cannot fail: the dtype has at least the kind of the value and is no
       storage type */
    lnl_toElement(L, valueAt, dtype[at], value.bytes);
  }
  lnl_checkBroadcast(L, fname, w.nin, in, &ndim, shape);
  return finish(&call, &w, result, v[0].type != 0, 3, ndim, shape, args);
}

/* ---- conj and clip ------------------------------------------------------- */

/* conj(A [, {out}]) keeps the dtype of the array (API catalog section 21),
   so it is no function of the tables: nl_kernConj, and a copy for the
   dtypes that are not complex */
static int l_conj(lua_State *L) {
  static const char fname[] = "numlu.conj";
  lnl_Call call;
  lnl_OptValue v[1];
  nl_ConvCtx copy = {NULL};
  const nl_Array *a;
  Work w;
  int args[2] = {1, 0};
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  lnl_checkOptions(L, 2, fname, elemOpts, v);
  if (nl_dtype(a->dtype)->cls == NL_CLASS_STORAGE)
    return refuse(L, fname, a->dtype, NL_NOTYPE, 0, 0);
  w.nin = 1;
  w.divisor = 0;
  w.ctx = &copy;
  w.run = nl_kernConj[a->dtype];
  if (w.run == NULL)
    w.run = nl_kernConvert[a->dtype][a->dtype]; /* refuses no element */
  w.block = NULL;
  return finish(&call, &w, a->dtype, v[0].type != 0, 2, a->ndim,
                nl_arrayShape(a), args);
}

/* The kernels of clip take lo and hi in one dtype. Where the two are
   arrays of different dtypes, one of them has the dtype that both promote
   to already, and convert brings the other one, input at of the kernel,
   to it: a piece of NL_ITER_BUFFER elements at a time, through a buffer
   on the C stack. */
typedef struct Bounds {
  nl_IterRunFn run;               /* the kernel */
  nl_IterRunFn convert;
  int at;                         /* 2 (lo) or 3 (hi) */
  int64_t size;                   /* bytes per converted element */
} Bounds;

static void boundsRun(void *ctx, int64_t n, char *const p[],
                      const int64_t s[]) {
  const Bounds *b = (const Bounds *)ctx;
  lnl_Element piece[NL_ITER_BUFFER];
  int64_t i, m;
  for (i = 0; i < n; i += m) {
    nl_ConvCtx none = {NULL};
    char *q[1 + 3], *c[2];
    int64_t t[1 + 3], d[2];
    int k;
    m = n - i < NL_ITER_BUFFER ? n - i : NL_ITER_BUFFER;
    for (k = 0; k <= 3; k++) {
      q[k] = p[k] + i * s[k];
      t[k] = s[k];
    }
    c[0] = (char *)piece;
    c[1] = q[b->at];
    d[0] = b->size;
    d[1] = s[b->at];
    /* a stretched bound is one element */
    b->convert(&none, d[1] == 0 ? 1 : m, c, d);
    q[b->at] = c[0];
    t[b->at] = d[1] == 0 ? 0 : b->size;
    b->run(NULL, m, q, t);
  }
}

/* The Lua number at idx as text for a message */
static const char *pushValue(lua_State *L, int idx) {
  if (lua_isinteger(L, idx))
    return lua_pushfstring(L, "%I", (LUAI_UACINT)lua_tointeger(L, idx));
  return lnl_pushNumber(L, (double)lua_tonumber(L, idx));
}

/* clip(A, lo, hi [, {out}]): each of the three an array or a Lua number,
   at least one an array */
static int l_clip(lua_State *L) {
  static const char fname[] = "numlu.clip";
  lnl_Call call;
  lnl_OptValue v[1];
  lnl_Operand o[3];
  lnl_Element value[3];
  nl_ScalarCtx scalar;
  Bounds bounds;
  const nl_Array *in[3];
  Work w;
  int args[4], dtype[3], common = NL_NOTYPE, bound, k;
  int32_t ndim;
  int64_t shape[NL_MAXDIM];
  lnl_callBegin(L, &call, fname);
  lnl_checkOperand(L, 1, fname, &o[0]);
  if (lua_isnoneornil(L, 2) || lua_isnoneornil(L, 3))
    return lnl_error(L, fname, "needs both bounds, lo and hi; for one bound "
                     "use A:maximum(lo) or A:minimum(hi)");
  lnl_checkOperand(L, 2, fname, &o[1]);
  lnl_checkOperand(L, 3, fname, &o[2]);
  lnl_checkOptions(L, 4, fname, elemOpts, v);
  w.nin = 0;
  for (k = 0; k < 3; k++) {
    if (o[k].kind == NL_KIND_COMPLEX)
      return refuse(L, fname, NL_COMPLEX128, NL_NOTYPE, 0, 1);
    if (o[k].a == NULL)
      continue;
    dtype[k] = o[k].a->dtype;
    if (nl_dtype(dtype[k])->cls == NL_CLASS_STORAGE)
      return refuse(L, fname, dtype[k], NL_NOTYPE, 0, 1);
    common = w.nin == 0 ? dtype[k] : nl_dtypePromote(common, dtype[k]);
    in[w.nin] = o[k].a;
    args[w.nin++] = o[k].arg;
  }
  if (w.nin == 0)
    return lnl_error(L, fname, "A, lo and hi are all Lua numbers; at least "
                     "one must be an array");
  /* a mistake of the script; a NaN is above and below nothing */
  if (o[1].a == NULL && o[2].a == NULL && lua_compare(L, 3, 2, LUA_OPLT))
    return lnl_error(L, fname, "lo is %s and hi is %s; lo must not be above "
                     "hi", pushValue(L, 2), pushValue(L, 3));
  for (k = 0; k < 3; k++)                       /* weak (design section 7) */
    if (o[k].a == NULL)
      dtype[k] = nl_dtypeScalar(common, o[k].kind);
  bound = nl_dtypePromote(dtype[1], dtype[2]);
  w.divisor = 0;
  w.block = NULL;
  w.run = nl_kernClip[dtype[0]][bound];
  w.ctx = NULL;
  for (k = 1; k < 3; k++) {
    if (dtype[k] == bound)
      continue;
    if (o[k].a != NULL) {                       /* only one of the two */
      bounds.run = w.run;
      bounds.convert = nl_kernConvert[dtype[k]][bound];
      bounds.at = k + 1;
      bounds.size = (int64_t)nl_dtype(bound)->size;
      w.run = boundsRun;
      w.ctx = &bounds;
    }
    dtype[k] = bound;
  }
  if (w.nin < 3) {
    scalar.run = w.run;
    scalar.ctx = w.ctx;
    scalar.nin = 3;
    for (k = 0; k < 3; k++) {
      scalar.value[k] = NULL;
      if (o[k].a == NULL) {
        /* cannot fail: the dtype has at least the kind of the number */
        lnl_toElement(L, k + 1, dtype[k], value[k].bytes);
        scalar.value[k] = value[k].bytes;
      }
    }
    w.run = nl_kernScalar;
    w.ctx = &scalar;
  }
  common = nl_dtypePromote(dtype[0], bound);
  if (common == NL_BOOL)                        /* bool counts as int64 */
    common = NL_INT64;
  lnl_checkBroadcast(L, fname, w.nin, in, &ndim, shape);
  return finish(&call, &w, common, v[0].type != 0, 4, ndim, shape, args);
}

/* ---- isnan, isinf, isfinite and where ------------------------------------ */

/* The function fname(A [, {out}]) with the code fn, one of the three tests:
   lnl_elemUnary, but for a Lua number or an lcomplex value in place of the
   array it gives a Boolean (design section 8, #151), since Lua has no such
   test. */
static int testElements(lua_State *L, const char *fname, int fn) {
  static const int64_t still[2] = {0, 0};
  const int kind = lnl_valueKind(L, 1);
  if (kind == NL_KIND_INT || kind == NL_KIND_FLOAT
      || kind == NL_KIND_COMPLEX) {
    const int dtype = nl_dtypeOfKind(kind);
    lnl_Element value, answer;
    char *p[2];
    if (!lua_isnoneornil(L, 2))
      return lnl_error(L, fname, "the argument is a Lua value, for which the "
                       "result is a Boolean; a second argument goes only "
                       "with an array");
    lnl_toElement(L, 1, dtype, value.bytes);    /* fits always */
    p[0] = (char *)answer.bytes;
    p[1] = (char *)value.bytes;
    nl_kernUnary[fn][dtype](NULL, 1, p, still);
    lua_pushboolean(L, answer.b);
    return 1;
  }
  if (lnl_testArray(L, 1) == NULL && lua_type(L, 1) != LUA_TTABLE)
    luaL_typeerror(L, 1, numberExpected);
  return lnl_elemUnary(L, fname, fn, NULL);
}

/* The dtypes of X and Y (o[0], o[1] at arguments 2 and 3) for the kernel of
   where: arrays keep theirs, a Lua value is weak beside an array, and two
   Lua values take the default dtype of the higher kind (design section 7).
   A Boolean goes only with bool, as everywhere an element is written. */
static void whereTypes(lua_State *L, const char *fname,
                       const lnl_Operand o[2], int dtype[2]) {
  static const char *const name[2] = {"X", "Y"};
  int k;
  for (k = 0; k < 2; k++)
    if (o[k].a == NULL && o[k].kind == NL_KIND_BOOL
        && o[1 - k].kind != NL_KIND_BOOL)
      lnl_error(L, fname, "%s is a Boolean and %s is not; a Boolean goes "
                "only with a Boolean or a bool array", name[k],
                name[1 - k]);
  if (o[0].a != NULL && o[1].a != NULL) {
    lnl_checkPromote(L, fname, "", o[0].a, o[1].a);
    dtype[0] = o[0].a->dtype;
    dtype[1] = o[1].a->dtype;
  } else if (o[0].a == NULL && o[1].a == NULL) {
    dtype[0] = dtype[1] = nl_dtypeOfKind(o[0].kind > o[1].kind ? o[0].kind
                                         : o[1].kind);
  } else {
    const nl_DType *d;
    k = o[0].a != NULL ? 0 : 1;                 /* the array */
    d = nl_dtype(o[k].a->dtype);
    dtype[k] = d->code;
    dtype[1 - k] = nl_dtypeScalar(d->code, o[1 - k].kind);
    if (nl_dtypePromote(d->code, dtype[1 - k]) == NL_NOTYPE)
      lnl_error(L, fname, "%s is a %s, which the storage type %s of %s does "
                "not take; convert with %s:astype(\"%s\")", name[1 - k],
                o[1 - k].kind == NL_KIND_COMPLEX ? "complex value"
                : "Lua float", d->name, name[k], name[k],
                o[1 - k].kind == NL_KIND_COMPLEX ? "complex128"
                : "float64");
  }
}

/* where(M, X, Y [, {out}]): M a bool array, X and Y arrays or Lua values */
static int l_where(lua_State *L) {
  static const char fname[] = "numlu.where";
  static const char expected[] =
    "numlu.array, number, complex value or boolean";
  static const char *const name[2] = {"X", "Y"};
  lnl_Call call;
  lnl_OptValue v[1];
  lnl_Operand o[2];
  lnl_Element value[2];
  nl_ScalarCtx scalar;
  const nl_Array *in[3];
  Work w;
  int args[4], dtype[2], k;
  int32_t ndim;
  int64_t shape[NL_MAXDIM];
  lnl_callBegin(L, &call, fname);
  in[0] = lnl_checkArray(L, 1, fname);
  if (in[0]->dtype != NL_BOOL)
    return lnl_error(L, fname, "the mask M has dtype %s, it must be bool; "
                     "M:ne(0) gives a bool array",
                     nl_dtype(in[0]->dtype)->name);
  if (lua_isnoneornil(L, 2) || lua_isnoneornil(L, 3))
    return lnl_error(L, fname, "needs three arguments: the mask M, and X and "
                     "Y to choose from");
  args[0] = 1;
  w.nin = 1;
  for (k = 0; k < 2; k++) {
    readOperand(L, k + 2, fname, 1, expected, &o[k]);
    if (o[k].a != NULL) {
      in[w.nin] = o[k].a;
      args[w.nin++] = o[k].arg;
    }
  }
  lnl_checkOptions(L, 4, fname, elemOpts, v);
  whereTypes(L, fname, o, dtype);
  w.divisor = 0;
  w.block = NULL;
  w.ctx = NULL;
  w.run = nl_kernWhere[dtype[0]][dtype[1]];
  if (w.nin < 3) {
    scalar.run = w.run;
    scalar.ctx = NULL;
    scalar.nin = 3;
    scalar.value[0] = NULL;
    for (k = 0; k < 2; k++) {
      scalar.value[k + 1] = NULL;
      if (o[k].a == NULL) {
        int code = lnl_toElement(L, k + 2, dtype[k], value[k].bytes);
        if (code != LNL_ELEM_OK)                /* outside the range of an
                                                   integer storage type */
          return lnl_elementError(L, fname, code, k + 2, dtype[k], name[k]);
        scalar.value[k + 1] = value[k].bytes;
      }
    }
    w.run = nl_kernScalar;
    w.ctx = &scalar;
  }
  lnl_checkBroadcast(L, fname, w.nin, in, &ndim, shape);
  return finish(&call, &w, nl_dtypePromote(dtype[0], dtype[1]),
                v[0].type != 0, 4, ndim, shape, args);
}

/* ---- The functions ------------------------------------------------------- */

static int l_abs(lua_State *L) {
  return lnl_elemUnary(L, "numlu.abs", NL_UN_ABS, "math.abs(x)");
}

static int l_acos(lua_State *L) {
  return lnl_elemUnary(L, "numlu.acos", NL_UN_ACOS, "math.acos(x)");
}

static int l_acosh(lua_State *L) {
  return lnl_elemUnary(L, "numlu.acosh", NL_UN_ACOSH, NULL);
}

static int l_add(lua_State *L) {
  return lnl_elemBinary(L, "numlu.add", NL_BIN_ADD);
}

static int l_angle(lua_State *L) {
  return lnl_elemUnary(L, "numlu.angle", NL_UN_ANGLE, NULL);
}

static int l_asin(lua_State *L) {
  return lnl_elemUnary(L, "numlu.asin", NL_UN_ASIN, "math.asin(x)");
}

static int l_asinh(lua_State *L) {
  return lnl_elemUnary(L, "numlu.asinh", NL_UN_ASINH, NULL);
}

static int l_atan(lua_State *L) {
  return lnl_elemUnary(L, "numlu.atan", NL_UN_ATAN, "math.atan(x)");
}

static int l_atan2(lua_State *L) {
  return lnl_elemBinary(L, "numlu.atan2", NL_BIN_ATAN2);
}

static int l_atanh(lua_State *L) {
  return lnl_elemUnary(L, "numlu.atanh", NL_UN_ATANH, NULL);
}

static int l_ceil(lua_State *L) {
  return lnl_elemUnary(L, "numlu.ceil", NL_UN_CEIL, "math.ceil(x)");
}

static int l_cos(lua_State *L) {
  return lnl_elemUnary(L, "numlu.cos", NL_UN_COS, "math.cos(x)");
}

static int l_cosh(lua_State *L) {
  return lnl_elemUnary(L, "numlu.cosh", NL_UN_COSH, NULL);
}

static int l_div(lua_State *L) {
  return lnl_elemBinary(L, "numlu.div", NL_BIN_DIV);
}

static int l_eq(lua_State *L) {
  return lnl_elemBinary(L, "numlu.eq", NL_BIN_EQ);
}

static int l_erf(lua_State *L) {
  return lnl_elemUnary(L, "numlu.erf", NL_UN_ERF, NULL);
}

static int l_erfc(lua_State *L) {
  return lnl_elemUnary(L, "numlu.erfc", NL_UN_ERFC, NULL);
}

static int l_exp(lua_State *L) {
  return lnl_elemUnary(L, "numlu.exp", NL_UN_EXP, "math.exp(x)");
}

/* not l_floor: that is a macro of luaconf.h */
static int l_floorFn(lua_State *L) {
  return lnl_elemUnary(L, "numlu.floor", NL_UN_FLOOR, "math.floor(x)");
}

static int l_floordiv(lua_State *L) {
  return lnl_elemBinary(L, "numlu.floordiv", NL_BIN_FLOORDIV);
}

static int l_ge(lua_State *L) {
  return lnl_elemBinary(L, "numlu.ge", NL_BIN_GE);
}

static int l_gt(lua_State *L) {
  return lnl_elemBinary(L, "numlu.gt", NL_BIN_GT);
}

static int l_hypot(lua_State *L) {
  return lnl_elemBinary(L, "numlu.hypot", NL_BIN_HYPOT);
}

static int l_isfinite(lua_State *L) {
  return testElements(L, "numlu.isfinite", NL_UN_ISFINITE);
}

static int l_isinf(lua_State *L) {
  return testElements(L, "numlu.isinf", NL_UN_ISINF);
}

static int l_isnan(lua_State *L) {
  return testElements(L, "numlu.isnan", NL_UN_ISNAN);
}

static int l_le(lua_State *L) {
  return lnl_elemBinary(L, "numlu.le", NL_BIN_LE);
}

static int l_log(lua_State *L) {
  return lnl_elemUnary(L, "numlu.log", NL_UN_LOG, "math.log(x)");
}

static int l_log10(lua_State *L) {
  return lnl_elemUnary(L, "numlu.log10", NL_UN_LOG10, "math.log(x, 10)");
}

static int l_log2(lua_State *L) {
  return lnl_elemUnary(L, "numlu.log2", NL_UN_LOG2, "math.log(x, 2)");
}

static int l_logical_and(lua_State *L) {
  return lnl_elemBinary(L, "numlu.logical_and", NL_BIN_LOGICAL_AND);
}

static int l_logical_not(lua_State *L) {
  return lnl_elemUnary(L, "numlu.logical_not", NL_UN_LOGICAL_NOT, NULL);
}

static int l_logical_or(lua_State *L) {
  return lnl_elemBinary(L, "numlu.logical_or", NL_BIN_LOGICAL_OR);
}

static int l_logical_xor(lua_State *L) {
  return lnl_elemBinary(L, "numlu.logical_xor", NL_BIN_LOGICAL_XOR);
}

static int l_lt(lua_State *L) {
  return lnl_elemBinary(L, "numlu.lt", NL_BIN_LT);
}

static int l_maximum(lua_State *L) {
  return lnl_elemBinary(L, "numlu.maximum", NL_BIN_MAXIMUM);
}

static int l_minimum(lua_State *L) {
  return lnl_elemBinary(L, "numlu.minimum", NL_BIN_MINIMUM);
}

static int l_mod(lua_State *L) {
  return lnl_elemBinary(L, "numlu.mod", NL_BIN_MOD);
}

static int l_mul(lua_State *L) {
  return lnl_elemBinary(L, "numlu.mul", NL_BIN_MUL);
}

static int l_ne(lua_State *L) {
  return lnl_elemBinary(L, "numlu.ne", NL_BIN_NE);
}

static int l_neg(lua_State *L) {
  return lnl_elemUnary(L, "numlu.neg", NL_UN_NEG, "-x");
}

static int l_pow(lua_State *L) {
  return lnl_elemBinary(L, "numlu.pow", NL_BIN_POW);
}

static int l_rint(lua_State *L) {
  return lnl_elemUnary(L, "numlu.rint", NL_UN_RINT, NULL);
}

static int l_round(lua_State *L) {
  return lnl_elemUnary(L, "numlu.round", NL_UN_ROUND, NULL);
}

static int l_sign(lua_State *L) {
  return lnl_elemUnary(L, "numlu.sign", NL_UN_SIGN, NULL);
}

static int l_sin(lua_State *L) {
  return lnl_elemUnary(L, "numlu.sin", NL_UN_SIN, "math.sin(x)");
}

static int l_sinh(lua_State *L) {
  return lnl_elemUnary(L, "numlu.sinh", NL_UN_SINH, NULL);
}

static int l_sqrt(lua_State *L) {
  return lnl_elemUnary(L, "numlu.sqrt", NL_UN_SQRT, "math.sqrt(x)");
}

static int l_sub(lua_State *L) {
  return lnl_elemBinary(L, "numlu.sub", NL_BIN_SUB);
}

static int l_tan(lua_State *L) {
  return lnl_elemUnary(L, "numlu.tan", NL_UN_TAN, "math.tan(x)");
}

static int l_tanh(lua_State *L) {
  return lnl_elemUnary(L, "numlu.tanh", NL_UN_TANH, NULL);
}

static int l_trunc(lua_State *L) {
  return lnl_elemUnary(L, "numlu.trunc", NL_UN_TRUNC, NULL);
}

const luaL_Reg lnl_elemFuncs[] = {
  {"abs", l_abs},
  {"acos", l_acos},
  {"acosh", l_acosh},
  {"add", l_add},
  {"angle", l_angle},
  {"asin", l_asin},
  {"asinh", l_asinh},
  {"atan", l_atan},
  {"atan2", l_atan2},
  {"atanh", l_atanh},
  {"ceil", l_ceil},
  {"clip", l_clip},
  {"conj", l_conj},
  {"cos", l_cos},
  {"cosh", l_cosh},
  {"div", l_div},
  {"eq", l_eq},
  {"erf", l_erf},
  {"erfc", l_erfc},
  {"exp", l_exp},
  {"floor", l_floorFn},
  {"floordiv", l_floordiv},
  {"ge", l_ge},
  {"gt", l_gt},
  {"hypot", l_hypot},
  {"isfinite", l_isfinite},
  {"isinf", l_isinf},
  {"isnan", l_isnan},
  {"le", l_le},
  {"log", l_log},
  {"log10", l_log10},
  {"log2", l_log2},
  {"logical_and", l_logical_and},
  {"logical_not", l_logical_not},
  {"logical_or", l_logical_or},
  {"logical_xor", l_logical_xor},
  {"lt", l_lt},
  {"maximum", l_maximum},
  {"minimum", l_minimum},
  {"mod", l_mod},
  {"mul", l_mul},
  {"ne", l_ne},
  {"neg", l_neg},
  {"pow", l_pow},
  {"rint", l_rint},
  {"round", l_round},
  {"sign", l_sign},
  {"sin", l_sin},
  {"sinh", l_sinh},
  {"sqrt", l_sqrt},
  {"sub", l_sub},
  {"tan", l_tan},
  {"tanh", l_tanh},
  {"trunc", l_trunc},
  {NULL, NULL}
};

const luaL_Reg lnl_selectFuncs[] = {
  {"where", l_where},
  {NULL, NULL}
};
