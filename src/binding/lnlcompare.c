/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlcompare.c - comparing arrays with tolerances and as a whole: equal,
** allclose, isclose (task api-compare; design sections 7, 9 and 11, #26,
** #43, #115, #118, #138, #151, #152, #179, #196, #242, #260)
**
** Every function runs in an lnl_Call (lnlcall.h) and compares with the
** generated kernels nl_kernEqual and nl_kernIsclose through the iterator.
** equal and allclose create no array: their walk only reads
** (NL_ITER_NOWRITE), and allclose writes the result of the isclose kernel
** into a short buffer on the C stack, so it is isclose(...):all() without
** the bool array and ends at the first element that is not close.
**
** The functions are fields of the module table and, as the same C
** functions, methods of the arrays (lnl_arrayMeta).
*/

/***
@module numlu
*/

#include "lnlmodule.h"

#include <math.h>
#include <string.h>

#include "lnlarray.h"
#include "lnlcall.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlkernel.h"

/***
Comparing arrays.
Whole arrays as one Boolean and element by element with a tolerance (API
catalog section 6).
@section compare
*/

/* ---- isclose and allclose ----------------------------------------------- */

/* Elements per call of the kernel where a run goes through buffers on the
   C stack (at most 16 bytes each) */
#define CHUNK 256

/* One operand, A or B: an array, or a Lua number or complex value (then
   arg is 0) */
typedef struct Operand {
  int arg;                        /* the argument of the array */
  int kind;                       /* NL_KIND_* of the array or value */
  const nl_Array *a;              /* the Lua header, only for the checks */
} Operand;

/* The context of closeRun: what one call compares */
typedef struct Close {
  nl_IterRunFn kern;              /* nl_kernIsclose[...][...] */
  nl_CloseCtx tol;
  int valueAt;                    /* 1 or 2: A or B is the Lua value,
                                     which is no operand of the walk; 0:
                                     both are arrays */
  lnl_Element value;              /* as float64 or complex128 */
  nl_IterRunFn widen;             /* a storage type against a Lua value:
                                     the conversion of the array to
                                     float64 or complex128; else NULL */
  int64_t wideSize;               /* bytes of a widened element */
  int all;                        /* allclose: operand 0 is not written */
  int differ;                     /* allclose: an element is not close */
} Close;

/* One run of isclose (p[0] the bool result) or allclose (p[0] unused);
   then the arrays among A and B in this order. The kernel gets its three
   operands: the result or the flags on the C stack, and A and B with a
   Lua value as an operand of stride 0. */
static void closeRun(void *ctx, int64_t n, char *const p[],
                     const int64_t s[]) {
  Close *c = (Close *)ctx;
  unsigned char flags[CHUNK];
  lnl_Element wide[CHUNK];
  int64_t i, m;
  for (i = 0; i < n && !c->differ; i += m) {
    char *q[3];
    int64_t t[3];
    int k, op = 1;
    m = n - i;
    if ((c->all || c->widen != NULL) && m > CHUNK)
      m = CHUNK;
    q[0] = c->all ? (char *)flags : p[0] + i * s[0];
    t[0] = c->all ? 1 : s[0];
    for (k = 1; k <= 2; k++) {
      if (k == c->valueAt) {
        q[k] = (char *)c->value.bytes;
        t[k] = 0;
        continue;
      }
      q[k] = p[op] + i * s[op];
      t[k] = s[op];
      op++;
      if (c->widen != NULL) {                   /* never refuses a value */
        nl_ConvCtx conv = {NULL};
        char *cp[2];
        int64_t cs[2];
        cp[0] = (char *)wide;
        cp[1] = q[k];
        cs[0] = c->wideSize;
        cs[1] = t[k];
        c->widen(&conv, m, cp, cs);
        q[k] = cp[0];
        t[k] = cs[0];
      }
    }
    c->kern(&c->tol, m, q, t);
    if (c->all && memchr(flags, 0, (size_t)m) != NULL)
      c->differ = 1;
  }
}

/* The options rtol, atol and equal_nan at argument 3 */
static void closeOptions(lua_State *L, const char *fname, nl_CloseCtx *tol) {
  static const lnl_Option opts[] = {
    {"rtol", LNL_OPT_NUMBER, NULL},
    {"atol", LNL_OPT_NUMBER, NULL},
    {"equal_nan", LNL_OPT_BOOLEAN, NULL},
    {NULL, 0, NULL}
  };
  lnl_OptValue v[3];
  int i;
  lnl_checkOptions(L, 3, fname, opts, v);
  for (i = 0; i < 2; i++)
    if (v[i].type != 0 && !(v[i].n >= 0 && isfinite(v[i].n)))
      lnl_error(L, fname, "option '%s' must be a finite number >= 0, got "
                "%s", opts[i].name, lnl_pushNumber(L, (double)v[i].n));
  tol->rtol = v[0].type != 0 ? (double)v[0].n : 1e-5;
  tol->atol = v[1].type != 0 ? (double)v[1].n : 1e-8;
  tol->equalNan = v[2].type != 0 && v[2].b;
}

/* A or B at argument arg: an array, a Lua number or a complex value */
static void checkOperand(lua_State *L, int arg, const char *fname,
                         Operand *o) {
  o->arg = 0;
  o->a = NULL;
  o->kind = lnl_valueKind(L, arg);
  if (o->kind == NL_KIND_INT || o->kind == NL_KIND_FLOAT
      || o->kind == NL_KIND_COMPLEX)
    return;
  if (lnl_testArray(L, arg) == NULL && lua_type(L, arg) != LUA_TTABLE)
    luaL_typeerror(L, arg, "numlu.array, number or complex value");
  o->a = lnl_checkArray(L, arg, fname);
  o->arg = arg;
  o->kind = nl_dtype(o->a->dtype)->kind;
}

/* Prepares the comparison of an array with the Lua value at idx (valueAt
   is its place, A or B). The value is computed with as float64 or
   complex128. Against float32 and complex64 it is rounded to single
   precision first, as for eq (design section 11, #152). A storage type
   has no kernel for two different dtypes (#179), so its elements are
   widened, which is exact, a chunk at a time. */
static void prepareValue(lua_State *L, Close *c, const nl_Array *a, int idx,
                         int valueKind) {
  const nl_DType *dt = nl_dtype(a->dtype);
  int work = a->dtype;
  int to = valueKind == NL_KIND_COMPLEX ? NL_COMPLEX128 : NL_FLOAT64;
  if (dt->code == NL_FLOAT32 || dt->code == NL_COMPLEX64) {
    lnl_Element single;
    nl_ConvCtx conv = {NULL};
    char *p[2];
    static const int64_t s[2] = {0, 0};
    int from = valueKind == NL_KIND_COMPLEX ? NL_COMPLEX64 : NL_FLOAT32;
    lnl_toElement(L, idx, from, single.bytes);
    p[0] = (char *)c->value.bytes;
    p[1] = (char *)single.bytes;
    nl_kernConvert[from][to](&conv, 1, p, s);
  } else {
    lnl_toElement(L, idx, to, c->value.bytes);  /* fits always */
  }
  if (dt->cls == NL_CLASS_STORAGE) {
    work = dt->kind == NL_KIND_COMPLEX ? NL_COMPLEX128 : NL_FLOAT64;
    c->widen = nl_kernConvert[dt->code][work];
    c->wideSize = (int64_t)nl_dtype(work)->size;
  }
  c->kern = c->valueAt == 1 ? nl_kernIsclose[to][work]
    : nl_kernIsclose[work][to];
}

/* 1 if a has the shape (of the same ndim) */
static int hasShape(const nl_Array *a, const int64_t *shape) {
  return memcmp(nl_arrayShape(a), shape,
                (size_t)a->ndim * sizeof shape[0]) == 0;
}

/* isclose (all = 0) and allclose (all = 1) */
static int compareClose(lua_State *L, const char *fname, int all) {
  lnl_Call call;
  Close c;
  Operand o[2];
  int args[2], n = 0, i, rc;
  nl_ArrayStore held1, held2, lead;
  nl_Array *const ops[2] = {&held1.a, &held2.a};
  const nl_Array *in[2], *out = NULL;
  int32_t ndim;
  int64_t shape[NL_MAXDIM];
  nl_Iter it;
  lnl_callBegin(L, &call, fname);
  checkOperand(L, 1, fname, &o[0]);
  checkOperand(L, 2, fname, &o[1]);
  closeOptions(L, fname, &c.tol);
  for (i = 0; i < 2; i++)
    if (o[i].a != NULL) {
      in[n] = o[i].a;
      args[n++] = o[i].arg;
    }
  if (n == 0)
    return lnl_error(L, fname, "A and B are both Lua values; at least one "
                     "must be an array");
  c.valueAt = n == 2 ? 0 : o[0].a == NULL ? 1 : 2;
  c.widen = NULL;
  c.wideSize = 0;
  c.all = all;
  c.differ = 0;
  if (n == 2) {
    lnl_checkPromote(L, fname, "", in[0], in[1]);
    c.kern = nl_kernIsclose[in[0]->dtype][in[1]->dtype];
  } else {
    prepareValue(L, &c, in[0], c.valueAt, o[c.valueAt - 1].kind);
  }
  lnl_checkBroadcast(L, fname, n, in, &ndim, shape);
  if (!all)
    out = lnl_newArray(&call, NL_BOOL, ndim, shape, 0);
  lnl_callHold(&call, n, args, ops);
  in[0] = ops[0];
  in[1] = n == 2 ? ops[1] : NULL;
  lead.a.buffer = NULL;
  rc = NL_OK;
  if (all) {
    /* the walk needs an operand 0 of the result's shape, which only
       gives the order of the walk: an array that is not stretched, or,
       if both are (3x1 with 1x4), one byte stretched over the shape */
    if (hasShape(in[0], shape)) {
      out = in[0];
    } else if (hasShape(in[1], shape)) {
      out = in[1];
    } else {
      static const int64_t still[NL_MAXDIM] = {0};
      rc = nl_arrayView(&lead.a, in[0]->buffer, in[0]->offset, NL_BOOL,
                        ndim, shape, still, NL_ARRAY_READONLY);
      out = &lead.a;
    }
  }
  if (rc == NL_OK)
    rc = nl_iterInit(&it, out, n, in, all ? NL_ITER_NOWRITE : 0,
                     &call.lowMemory);
  if (rc == NL_OK) {
    nl_iterRuns(&it, closeRun, &c);
    nl_iterFree(&it);
  }
  nl_arrayRelease(&lead.a);
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* never: a new array
                                                   shares nothing, and a
                                                   walk that only reads
                                                   copies nothing */
    return lnl_error(L, fname, "not enough memory");
  if (all)
    lua_pushboolean(L, !c.differ);
  return 1;
}

/***
Tests element by element whether two arrays are equal within a tolerance.
The result is `true` where `|a - b| <= atol + rtol * |b|`, so `B` is the
reference the relative tolerance counts from, and `isclose(A, B)` may
differ from `isclose(B, A)`. An infinity is close only to the same
infinity. NaN is close to nothing; with `{equal_nan = true}` it is close
to NaN. A complex value counts as NaN if one of its parts is NaN, and
values with an infinite part are close only if both parts are equal.

`A` and `B` are arrays with the same number of axes, of which an axis of
length 1 is stretched, or one of them is a Lua number or an lcomplex
value. Every real dtype is computed in float64 and every complex one in
complex128, so int64 values above 2^53 lose digits (`equal` compares two
int64 arrays exactly). Arrays of different dtypes are compared by the
promotion table; a storage type (int8 to uint32, float32, complex64) meets
only an array of the same dtype. Against a float32 or complex64 array a
Lua number is rounded to float32 first.
Also available as method `A:isclose(B)`.
NumPy: `np.isclose(a, b)` (it computes float32 in float32) · Fortran:
`abs(A - B) <= atol + rtol * abs(B)`
@function isclose
@param A an array (`numlu.array`), a Lua number or an lcomplex value
@param B the reference, likewise; at least one of the two is an array
@tparam[opt] table opts `rtol` (default `1e-5`), `atol` (default `1e-8`),
both finite and not negative, and `equal_nan` (default `false`)
@return a new bool array (`numlu.array`) of the common shape
@raise an `error()` for shapes that do not match, dtypes that cannot be
combined and a tolerance that is negative, NaN or infinite
@usage local A = numlu.array{1, 2, 3}
local M = numlu.isclose(A, 2, {atol = 0.5})
print(M[1], M[2], M[3])      --> false  true  false
*/
static int l_isclose(lua_State *L) {
  return compareClose(L, "numlu.isclose", 0);
}

/***
Tests whether two arrays are equal within a tolerance everywhere.
The same as `isclose` with `true` for every element, but as one Boolean
and without an array for it: shapes, Lua numbers, dtypes and options as
there. So shapes that do not match are an error, not `false`, and an
array of length 1 is stretched; `equal` compares the shapes too. Arrays
without elements are close.
Also available as method `A:allclose(B)`.
NumPy: `np.allclose(a, b)` · Fortran:
`all(abs(A - B) <= atol + rtol * abs(B))`
@function allclose
@param A an array (`numlu.array`), a Lua number or an lcomplex value
@param B the reference, likewise; at least one of the two is an array
@tparam[opt] table opts `rtol` (default `1e-5`), `atol` (default `1e-8`),
both finite and not negative, and `equal_nan` (default `false`)
@treturn boolean `true` if every element is close
@raise an `error()` as for `isclose`
@usage local A = numlu.full(3, 0.1 + 0.2)
print(A:allclose(0.3))                       --> true
print(A:allclose(0.3, {rtol = 0, atol = 0})) --> false
*/
static int l_allclose(lua_State *L) {
  return compareClose(L, "numlu.allclose", 1);
}

/* ---- equal -------------------------------------------------------------- */

/***
Tests whether two arrays have the same shape and the same elements.
A different shape or number of axes gives `false`, never an error; nothing
is stretched. NaN is equal to nothing, so an array with a NaN is not equal
to itself; with `{equal_nan = true}` NaN is equal to NaN (a complex value
counts as NaN if one of its parts is NaN). `0.0` and `-0.0` are equal.

Arrays of the same dtype are compared exactly. Different dtypes are
compared by the promotion table, int64 with float64 in float64; a storage
type (int8 to uint32, float32, complex64) with another dtype is an error,
whatever the shapes are.
Also available as method `A:equal(B)`; `A == B` compares no elements.
NumPy: `np.array_equal(a, b)` · Fortran: `all(A == B)`
@function equal
@param A an array (`numlu.array`)
@param B an array (`numlu.array`); with a Lua number compare by `allclose`
@tparam[opt] table opts `equal_nan` (default `false`)
@treturn boolean `true` if shape and elements are equal
@raise an `error()` for dtypes that cannot be combined
@usage local A = numlu.array{1, 2, numlu.nan}
print(A:equal(A))                     --> false
print(A:equal(A, {equal_nan = true})) --> true
*/
static int l_equal(lua_State *L) {
  static const char FNAME[] = "numlu.equal";
  static const lnl_Option opts[] = {
    {"equal_nan", LNL_OPT_BOOLEAN, NULL},
    {NULL, 0, NULL}
  };
  static const int args[2] = {1, 2};
  lnl_Call call;
  lnl_OptValue v;
  nl_EqualCtx ctx;
  const nl_Array *a, *b;
  nl_ArrayStore held1, held2;
  nl_Array *const ops[2] = {&held1.a, &held2.a};
  nl_Iter it;
  int rc;
  lnl_callBegin(L, &call, FNAME);
  a = lnl_checkArray(L, 1, FNAME);
  b = lnl_checkArray(L, 2, FNAME);
  lnl_checkOptions(L, 3, FNAME, opts, &v);
  lnl_checkPromote(L, FNAME, "", a, b);         /* an error whatever the
                                                   shapes are */
  if (a->ndim != b->ndim || !hasShape(a, nl_arrayShape(b))) {
    lua_pushboolean(L, 0);
    return 1;
  }
  ctx.equalNan = v.type != 0 && v.b;
  ctx.differ = 0;
  lnl_callHold(&call, 2, args, ops);
  rc = nl_iterInit(&it, ops[0], 1, (const nl_Array *const *)&ops[1],
                   NL_ITER_NOWRITE, &call.lowMemory);
  if (rc == NL_OK) {
    nl_iterRuns(&it, nl_kernEqual[ops[0]->dtype][ops[1]->dtype], &ctx);
    nl_iterFree(&it);
  }
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* never: nothing is
                                                   allocated */
    return lnl_error(L, FNAME, "not enough memory");
  lua_pushboolean(L, !ctx.differ);
  return 1;
}

const luaL_Reg lnl_compareFuncs[] = {
  {"allclose", l_allclose},
  {"equal", l_equal},
  {"isclose", l_isclose},
  {NULL, NULL}
};
