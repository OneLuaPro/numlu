/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** cval: the prototype of val-lcomplex (PLAN.md, phase 0; design sections
** 2 and 9, #47, #91, #177, #184). A one-dimensional complex128 array
** userdata that stands in for numlu where it meets lcomplex:
**
** - numlu's own struct {double re, im} with the written-out formulas of
**   design section 2: plain multiplication, Smith division, abs through
**   hypot; the kernels are loops over the struct in functions of their
**   own, compiled with numlu's floating-point switches (numlu::options).
** - Element access: A[k] returns an lcomplex value (a 16-byte userdata with
**   the metatable "complex number", made here without calling lcomplex),
**   A[k] = v takes an lcomplex value or a Lua number (as v + 0i).
** - Operators +, -, *, / with an array, an lcomplex value or a Lua number
**   on either side; a Lua number s acts as s + 0i in the same formula.
**   lcomplex delegates z * A and the like to these metamethods (prep-
**   lcomplex); ^ and == raise errors that name both operands, so that a
**   test sees which metamethod ran and in which order.
** - The load-time check of design #91: require "lcomplex", the metatable
**   "complex number" exists, a value made by lcomplex has 16 bytes with
**   the parts where expected, and lcomplex reads a value made here.
** - cval.complex is the module of lcomplex: lanes.require "cval" then
**   registers lcomplex's functions under cval's name, so lcomplex values
**   pass between lanes without lanes.require "lcomplex". require
**   "cval.bare" (luaopen_cval_bare) gives the module without the field.
**
** Real arrays (the result of abs) only exist to hold real results: A[k]
** returns a Lua number, nothing else works on them.
**
** Lua API:
**   cval.new(n)                complex array of n zeros
**   cval.random(n, seed, kind) complex array, both parts from a fixed
**                              generator (splitmix64); kind "unit"
**                              (uniform in [-1, 1)), "wide" (normal
**                              numbers of any exponent and sign),
**                              "special" (half the parts from a list of
**                              special values, half scaled by 2^-40 ..
**                              2^40), "bits" (any 64-bit pattern)
**   cval.hypot(x, y)           C hypot of the module, one call per value
**   cval.udsize(v)             lua_rawlen of a full userdata, else nil
**   cval.isarray(v)
**   cval.complex               the module of lcomplex (not in cval.bare)
**   A:mul(B), A:div(B), A:add(B), A:sub(B)
**                              B an array of the same length, an lcomplex
**                              value or a Lua number; same as A * B ...
**   A:abs()                    real array, hypot(re, im) per element
**   A:conj(), A:neg()
**   A:get(k)                   re, im of element k as two Lua numbers
**   A:isreal()
**   #A, A[k], A[k] = v, tostring(A)
*/

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "lua.h"
#include "lauxlib.h"

/* The safeguards of design section 2, as in numlu's portability header
   and in lcomplex: no contraction into FMA, no fast-math */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif
#if defined(__FAST_MATH__)                                      \
  || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "cval must not be compiled with fast-math or finite-math-only"
#endif

/* lcomplex values are two LUA_NUMBER (design #47) */
#if LUA_FLOAT_TYPE != LUA_FLOAT_DOUBLE
#error "cval needs LUA_NUMBER double"
#endif

#if defined(_WIN32)
#define CVAL_EXPORT __declspec(dllexport)
#else
#define CVAL_EXPORT __attribute__((visibility("default")))
#endif

/* The exported function only calls a static one that is not inlined, and
   so do the kernels, so that the compiler cannot fold them into the
   bindings (G59, design #223) */
#if defined(__GNUC__) || defined(__clang__)
#define CVAL_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define CVAL_NOINLINE __declspec(noinline)
#else
#define CVAL_NOINLINE
#endif

#define CVAL_MT "cval.array"
#define LCOMPLEX_MT "complex number"
#define CVAL_MAXLEN ((int64_t)1 << 28)

/* ------------------------------------------------------------------------
** numlu's complex struct and its formulas (design section 2, #177, #184)
** ---------------------------------------------------------------------- */

typedef struct nl_Complex {
  double re, im;
} nl_Complex;

/* (a + bi)(c + di) = (ac - bd) + (ad + bc)i, every operation rounded on
   its own */
static nl_Complex nl_cmul(nl_Complex z, nl_Complex w) {
  nl_Complex r;
  r.re = z.re * w.re - z.im * w.im;
  r.im = z.re * w.im + z.im * w.re;
  return r;
}

/* Smith's method, written out as in design section 2; no reciprocal, no
   rearranging, Inf and NaN not post-processed */
static nl_Complex nl_cdiv(nl_Complex z, nl_Complex w) {
  double a = z.re, b = z.im, c = w.re, d = w.im, r, n;
  nl_Complex q;
  if (fabs(c) >= fabs(d)) {
    r = d / c;
    n = c + d * r;
    q.re = (a + b * r) / n;
    q.im = (b - a * r) / n;
  }
  else {
    r = c / d;
    n = c * r + d;
    q.re = (a * r + b) / n;
    q.im = (b * r - a) / n;
  }
  return q;
}

static nl_Complex nl_cadd(nl_Complex z, nl_Complex w) {
  nl_Complex r;
  r.re = z.re + w.re;
  r.im = z.im + w.im;
  return r;
}

static nl_Complex nl_csub(nl_Complex z, nl_Complex w) {
  nl_Complex r;
  r.re = z.re - w.re;
  r.im = z.im - w.im;
  return r;
}

/* ------------------------------------------------------------------------
** Kernels: plain loops as the generator will write them; stride 0 or 1
** for an operand, so that a scalar on either side uses the same loop
** ---------------------------------------------------------------------- */

enum { OP_ADD, OP_SUB, OP_MUL, OP_DIV };

static CVAL_NOINLINE void kMul(const nl_Complex *a, ptrdiff_t sa,
                               const nl_Complex *b, ptrdiff_t sb,
                               nl_Complex *c, int64_t n) {
  int64_t k;
  for (k = 0; k < n; k++)
    c[k] = nl_cmul(a[k * sa], b[k * sb]);
}

static CVAL_NOINLINE void kDiv(const nl_Complex *a, ptrdiff_t sa,
                               const nl_Complex *b, ptrdiff_t sb,
                               nl_Complex *c, int64_t n) {
  int64_t k;
  for (k = 0; k < n; k++)
    c[k] = nl_cdiv(a[k * sa], b[k * sb]);
}

static CVAL_NOINLINE void kAdd(const nl_Complex *a, ptrdiff_t sa,
                               const nl_Complex *b, ptrdiff_t sb,
                               nl_Complex *c, int64_t n) {
  int64_t k;
  for (k = 0; k < n; k++)
    c[k] = nl_cadd(a[k * sa], b[k * sb]);
}

static CVAL_NOINLINE void kSub(const nl_Complex *a, ptrdiff_t sa,
                               const nl_Complex *b, ptrdiff_t sb,
                               nl_Complex *c, int64_t n) {
  int64_t k;
  for (k = 0; k < n; k++)
    c[k] = nl_csub(a[k * sa], b[k * sb]);
}

/* The loop of complex abs; with fast-math icx turns it into a vector
   hypot from SVML, which differs from the C library's hypot (PLAN.md
   val-lcomplex) */
static CVAL_NOINLINE void kAbs(const nl_Complex *a, double *out, int64_t n) {
  int64_t k;
  for (k = 0; k < n; k++)
    out[k] = hypot(a[k].re, a[k].im);
}

static CVAL_NOINLINE void kConj(const nl_Complex *a, nl_Complex *c,
                                int64_t n) {
  int64_t k;
  for (k = 0; k < n; k++) {
    c[k].re = a[k].re;
    c[k].im = -a[k].im;
  }
}

static CVAL_NOINLINE void kNeg(const nl_Complex *a, nl_Complex *c,
                               int64_t n) {
  int64_t k;
  for (k = 0; k < n; k++) {
    c[k].re = -a[k].re;
    c[k].im = -a[k].im;
  }
}

/* One call of the C library's hypot per value, never in a loop */
static CVAL_NOINLINE double scalarHypot(double x, double y) {
  return hypot(x, y);
}

/* ------------------------------------------------------------------------
** The array userdata
** ---------------------------------------------------------------------- */

typedef struct cval_Array {
  int64_t n;
  int real;                     /* 1: n doubles (abs), 0: n nl_Complex */
  union {
    nl_Complex c[1];
    double d[1];
  } u;
} cval_Array;

static cval_Array *newArray(lua_State *L, int64_t n, int real) {
  size_t elem = real ? sizeof(double) : sizeof(nl_Complex);
  size_t size = offsetof(cval_Array, u) + (size_t)(n > 0 ? n : 1) * elem;
  cval_Array *a;
  if (n < 0 || n > CVAL_MAXLEN)
    luaL_error(L, "cval: invalid length %I", (LUAI_UACINT)n);
  a = (cval_Array *)lua_newuserdatauv(L, size, 0);
  memset(a, 0, size);
  a->n = n;
  a->real = real;
  luaL_setmetatable(L, CVAL_MT);
  return a;
}

static cval_Array *checkArray(lua_State *L, int idx) {
  return (cval_Array *)luaL_checkudata(L, idx, CVAL_MT);
}

static cval_Array *checkComplex(lua_State *L, int idx, const char *fn) {
  cval_Array *a = checkArray(L, idx);
  if (a->real)
    luaL_error(L, "cval.%s: real array (the result of abs)", fn);
  return a;
}

/* An lcomplex value made here, as numlu makes them: 16 bytes, no user
   value, the metatable by its name */
static void pushComplex(lua_State *L, nl_Complex z) {
  double *p = (double *)lua_newuserdatauv(L, 2 * sizeof(double), 0);
  p[0] = z.re;
  p[1] = z.im;
  luaL_setmetatable(L, LCOMPLEX_MT);
}

/* What an operand is, for error messages and the checks of the order */
static const char *kindOf(lua_State *L, int idx) {
  if (luaL_testudata(L, idx, CVAL_MT) != NULL)
    return "array";
  if (luaL_testudata(L, idx, LCOMPLEX_MT) != NULL)
    return "complex";
  return luaL_typename(L, idx);
}

/* A scalar operand: an lcomplex value or a Lua number (as s + 0i; a
   string is not a number here). Returns 0 if idx is neither. */
static int toScalar(lua_State *L, int idx, nl_Complex *z) {
  const double *p;
  if (lua_type(L, idx) == LUA_TNUMBER) {
    z->re = (double)lua_tonumber(L, idx);
    z->im = 0.0;
    return 1;
  }
  p = (const double *)luaL_testudata(L, idx, LCOMPLEX_MT);
  if (p != NULL) {
    z->re = p[0];
    z->im = p[1];
    return 1;
  }
  return 0;
}

/* Index k of A[k]: an integer, or a float with an integral value (#91) */
static int64_t checkIndex(lua_State *L, const cval_Array *a, int idx) {
  int isnum;
  lua_Integer k;
  if (lua_type(L, idx) != LUA_TNUMBER)
    luaL_error(L, "cval: index must be a number, got %s",
               luaL_typename(L, idx));
  k = lua_tointegerx(L, idx, &isnum);
  if (!isnum)
    luaL_error(L, "cval: index %f is not an integer",
               (LUAI_UACNUMBER)lua_tonumber(L, idx));
  if (k < 1 || k > a->n)
    luaL_error(L, "cval: index %I outside 1..%I", (LUAI_UACINT)k,
               (LUAI_UACINT)a->n);
  return (int64_t)k - 1;
}

/* The binary operations, for metamethods and methods alike: either side
   may be the array */
static int binop(lua_State *L, int op) {
  static const char *const names[] = {"add", "sub", "mul", "div"};
  cval_Array *x = (cval_Array *)luaL_testudata(L, 1, CVAL_MT);
  cval_Array *y = (cval_Array *)luaL_testudata(L, 2, CVAL_MT);
  nl_Complex sx, sy;
  const nl_Complex *pa, *pb;
  ptrdiff_t sa = 1, sb = 1;
  int64_t n;
  cval_Array *c;
  if ((x != NULL && x->real) || (y != NULL && y->real))
    return luaL_error(L, "cval.%s: real array (the result of abs)",
                      names[op]);
  if (x == NULL && !toScalar(L, 1, &sx))
    return luaL_error(L, "cval.%s: operand 1 must be an array, a number "
                      "or a complex number, got %s", names[op],
                      kindOf(L, 1));
  if (y == NULL && !toScalar(L, 2, &sy))
    return luaL_error(L, "cval.%s: operand 2 must be an array, a number "
                      "or a complex number, got %s", names[op],
                      kindOf(L, 2));
  if (x != NULL && y != NULL && x->n != y->n)
    return luaL_error(L, "cval.%s: lengths %I and %I differ", names[op],
                      (LUAI_UACINT)x->n, (LUAI_UACINT)y->n);
  n = x != NULL ? x->n : y->n;
  c = newArray(L, n, 0);
  if (x != NULL)
    pa = x->u.c;
  else {
    pa = &sx;
    sa = 0;
  }
  if (y != NULL)
    pb = y->u.c;
  else {
    pb = &sy;
    sb = 0;
  }
  switch (op) {
  case OP_ADD:
    kAdd(pa, sa, pb, sb, c->u.c, n);
    break;
  case OP_SUB:
    kSub(pa, sa, pb, sb, c->u.c, n);
    break;
  case OP_MUL:
    kMul(pa, sa, pb, sb, c->u.c, n);
    break;
  default:
    kDiv(pa, sa, pb, sb, c->u.c, n);
    break;
  }
  return 1;
}

static int l_add(lua_State *L) {
  return binop(L, OP_ADD);
}

static int l_sub(lua_State *L) {
  return binop(L, OP_SUB);
}

static int l_mul(lua_State *L) {
  return binop(L, OP_MUL);
}

static int l_div(lua_State *L) {
  return binop(L, OP_DIV);
}

/* ^ and ==: errors that name the operands in the order received */
static int l_pow(lua_State *L) {
  return luaL_error(L, "cval.__pow(%s, %s): ^ is not in the prototype",
                    kindOf(L, 1), kindOf(L, 2));
}

static int l_eq(lua_State *L) {
  return luaL_error(L, "cval.__eq(%s, %s): == is reserved, use eq or "
                    "equal", kindOf(L, 1), kindOf(L, 2));
}

static int l_abs(lua_State *L) {
  cval_Array *a = checkComplex(L, 1, "abs");
  cval_Array *r = newArray(L, a->n, 1);
  kAbs(a->u.c, r->u.d, a->n);
  return 1;
}

static int l_conj(lua_State *L) {
  cval_Array *a = checkComplex(L, 1, "conj");
  cval_Array *r = newArray(L, a->n, 0);
  kConj(a->u.c, r->u.c, a->n);
  return 1;
}

static int l_neg(lua_State *L) {
  cval_Array *a = checkComplex(L, 1, "neg");
  cval_Array *r = newArray(L, a->n, 0);
  kNeg(a->u.c, r->u.c, a->n);
  return 1;
}

static int l_get(lua_State *L) {
  cval_Array *a = checkArray(L, 1);
  int64_t k = checkIndex(L, a, 2);
  if (a->real) {
    lua_pushnumber(L, a->u.d[k]);
    return 1;
  }
  lua_pushnumber(L, a->u.c[k].re);
  lua_pushnumber(L, a->u.c[k].im);
  return 2;
}

static int l_isreal(lua_State *L) {
  lua_pushboolean(L, checkArray(L, 1)->real);
  return 1;
}

/* __index: an element as an lcomplex value (or a number for a real
   array), a method by name, anything else an error */
static int l_index(lua_State *L) {
  cval_Array *a = (cval_Array *)lua_touserdata(L, 1);
  if (lua_type(L, 2) == LUA_TNUMBER) {
    int64_t k = checkIndex(L, a, 2);
    if (a->real)
      lua_pushnumber(L, a->u.d[k]);
    else
      pushComplex(L, a->u.c[k]);
    return 1;
  }
  if (lua_type(L, 2) == LUA_TSTRING) {
    lua_pushvalue(L, 2);
    if (lua_rawget(L, lua_upvalueindex(1)) != LUA_TNIL)
      return 1;
    return luaL_error(L, "cval: no method '%s'", lua_tostring(L, 2));
  }
  return luaL_error(L, "cval: index must be a number, got %s",
                    luaL_typename(L, 2));
}

static int l_newindex(lua_State *L) {
  cval_Array *a = (cval_Array *)lua_touserdata(L, 1);
  int64_t k = checkIndex(L, a, 2);
  nl_Complex z;
  if (a->real)
    return luaL_error(L, "cval: real array (the result of abs) is "
                      "read-only");
  if (!toScalar(L, 3, &z))
    return luaL_error(L, "cval: value must be a number or a complex "
                      "number, got %s", kindOf(L, 3));
  a->u.c[k] = z;
  return 0;
}

static int l_len(lua_State *L) {
  lua_pushinteger(L, (lua_Integer)checkArray(L, 1)->n);
  return 1;
}

static int l_tostring(lua_State *L) {
  cval_Array *a = checkArray(L, 1);
  lua_pushfstring(L, "cval.array(%s, %I)", a->real ? "real" : "complex",
                  (LUAI_UACINT)a->n);
  return 1;
}

/* ------------------------------------------------------------------------
** Random parts (splitmix64), the same on every platform
** ---------------------------------------------------------------------- */

static uint64_t nextRandom(uint64_t *s) {
  uint64_t z = (*s += UINT64_C(0x9e3779b97f4a7c15));
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31);
}

static double fromBits(uint64_t u) {
  double x;
  memcpy(&x, &u, sizeof x);
  return x;
}

/* Bit patterns of the special values (IEEE 754 binary64) */
static const uint64_t specialBits[] = {
  UINT64_C(0x0000000000000000), /* 0 */
  UINT64_C(0x8000000000000000), /* -0 */
  UINT64_C(0x3ff0000000000000), /* 1 */
  UINT64_C(0xbff0000000000000), /* -1 */
  UINT64_C(0x7ff0000000000000), /* inf */
  UINT64_C(0xfff0000000000000), /* -inf */
  UINT64_C(0x7ff8000000000000), /* quiet NaN */
  UINT64_C(0x7fefffffffffffff), /* largest double */
  UINT64_C(0xffefffffffffffff), /* -largest double */
  UINT64_C(0x0010000000000000), /* smallest normal */
  UINT64_C(0x0000000000000001), /* smallest subnormal */
  UINT64_C(0x800fffffffffffff), /* -largest subnormal */
  UINT64_C(0x7fe1ccf385ebc8a0), /* 1e308 */
  UINT64_C(0x3fe0000000000000), /* 0.5 */
  UINT64_C(0x4000000000000000), /* 2 */
  UINT64_C(0x3fb999999999999a)  /* 0.1 */
};

static double randomPart(uint64_t *s, int kind) {
  uint64_t u = nextRandom(s);
  double unit = (double)(u >> 11) * 0x1p-52 - 1.0;   /* [-1, 1) */
  switch (kind) {
  case 0:
    return unit;
  case 1: {                     /* normal, exponent field 1..2046 */
    uint64_t e = 1 + (nextRandom(s) % 2046);
    return fromBits((u & UINT64_C(0x800fffffffffffff)) | (e << 52));
  }
  case 2:
    if (u & 1)
      return fromBits(specialBits[(u >> 1) % (sizeof specialBits
                                              / sizeof specialBits[0])]);
    return ldexp(unit, (int)(nextRandom(s) % 81) - 40);
  default:
    return fromBits(u);
  }
}

static int l_random(lua_State *L) {
  static const char *const kinds[] = {"unit", "wide", "special", "bits",
                                      NULL};
  lua_Integer n = luaL_checkinteger(L, 1);
  uint64_t s = (uint64_t)luaL_checkinteger(L, 2);
  int kind = luaL_checkoption(L, 3, "unit", kinds);
  cval_Array *a = newArray(L, (int64_t)n, 0);
  int64_t k;
  for (k = 0; k < a->n; k++) {
    a->u.c[k].re = randomPart(&s, kind);
    a->u.c[k].im = randomPart(&s, kind);
  }
  return 1;
}

static int l_new(lua_State *L) {
  newArray(L, (int64_t)luaL_checkinteger(L, 1), 0);
  return 1;
}

static int l_hypot(lua_State *L) {
  lua_pushnumber(L, scalarHypot((double)luaL_checknumber(L, 1),
                                (double)luaL_checknumber(L, 2)));
  return 1;
}

static int l_udsize(lua_State *L) {
  if (lua_type(L, 1) != LUA_TUSERDATA)
    return 0;
  lua_pushinteger(L, (lua_Integer)lua_rawlen(L, 1));
  return 1;
}

static int l_isarray(lua_State *L) {
  lua_pushboolean(L, luaL_testudata(L, 1, CVAL_MT) != NULL);
  return 1;
}

/* ------------------------------------------------------------------------
** The load-time check of design #91
** ---------------------------------------------------------------------- */

static void checkFailed(lua_State *L, const char *what) {
  luaL_error(L, "cval: lcomplex check failed: %s", what);
}

/* Calls the function mt[name] with the value on top; leaves the result */
static void callField(lua_State *L, int mt, const char *name) {
  if (lua_getfield(L, mt, name) != LUA_TFUNCTION)
    luaL_error(L, "cval: lcomplex check failed: no function '%s'", name);
  lua_insert(L, -2);
  lua_call(L, 1, 1);
}

/* Leaves the value that require "lcomplex" returned on the stack */
static void checkLcomplex(lua_State *L) {
  int top, mt;
  nl_Complex z = {0.75, -2.5};
  const double *p;
  lua_getglobal(L, "require");
  lua_pushliteral(L, "lcomplex");
  lua_call(L, 1, 1);            /* errors of require propagate */
  top = lua_gettop(L);
  if (luaL_getmetatable(L, LCOMPLEX_MT) != LUA_TTABLE)
    checkFailed(L, "no metatable \"" LCOMPLEX_MT "\"");
  mt = lua_gettop(L);
  /* a value made by lcomplex: 16 bytes, real part first */
  if (lua_getfield(L, mt, "new") != LUA_TFUNCTION)
    checkFailed(L, "no function 'new'");
  lua_pushnumber(L, 1.5);
  lua_pushnumber(L, -0.25);
  lua_call(L, 2, 1);
  p = (const double *)luaL_testudata(L, -1, LCOMPLEX_MT);
  if (p == NULL)
    checkFailed(L, "new(1.5, -0.25) did not return a complex number");
  if (lua_rawlen(L, -1) != 2 * sizeof(double))
    checkFailed(L, "a complex number does not have 16 bytes");
  if (p[0] != 1.5 || p[1] != -0.25)
    checkFailed(L, "the parts are not where expected");
  lua_pop(L, 1);
  /* a value made here: lcomplex reads its parts */
  pushComplex(L, z);
  callField(L, mt, "real");
  if (lua_tonumber(L, -1) != z.re)
    checkFailed(L, "lcomplex reads another real part");
  pushComplex(L, z);
  callField(L, mt, "imag");
  if (lua_tonumber(L, -1) != z.im)
    checkFailed(L, "lcomplex reads another imaginary part");
  lua_settop(L, top);
}

/* ------------------------------------------------------------------------
** Module
** ---------------------------------------------------------------------- */

static const luaL_Reg moduleFuncs[] = {
  {"new", l_new},
  {"random", l_random},
  {"hypot", l_hypot},
  {"udsize", l_udsize},
  {"isarray", l_isarray},
  {NULL, NULL}
};

static const luaL_Reg methods[] = {
  {"add", l_add},
  {"sub", l_sub},
  {"mul", l_mul},
  {"div", l_div},
  {"abs", l_abs},
  {"conj", l_conj},
  {"neg", l_neg},
  {"get", l_get},
  {"isreal", l_isreal},
  {NULL, NULL}
};

static const luaL_Reg metamethods[] = {
  {"__add", l_add},
  {"__sub", l_sub},
  {"__mul", l_mul},
  {"__div", l_div},
  {"__pow", l_pow},
  {"__unm", l_neg},
  {"__eq", l_eq},
  {"__newindex", l_newindex},
  {"__len", l_len},
  {"__tostring", l_tostring},
  {NULL, NULL}
};

/* withField: cval.complex = the value require "lcomplex" returned, so that
   lanes.require "cval" registers lcomplex's functions too (cval.bare
   leaves it out) */
static CVAL_NOINLINE int openModule(lua_State *L, int withField) {
  checkLcomplex(L);             /* leaves the module of lcomplex */
  luaL_newlib(L, moduleFuncs);
  if (withField) {
    lua_pushvalue(L, -2);
    lua_setfield(L, -2, "complex");
  }
  if (luaL_newmetatable(L, CVAL_MT)) {
    luaL_setfuncs(L, metamethods, 0);
    luaL_newlib(L, methods);
    lua_pushcclosure(L, l_index, 1);
    lua_setfield(L, -2, "__index");
  }
  lua_pop(L, 1);
  return 1;
}

CVAL_EXPORT int luaopen_cval(lua_State *L) {
  return openModule(L, 1);
}

CVAL_EXPORT int luaopen_cval_bare(lua_State *L) {
  return openModule(L, 0);
}
