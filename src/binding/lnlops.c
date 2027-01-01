/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlops.c - the operators of the arrays as metamethods (task ops-map; the
** mapping table of design section 9, #13, #43, #92, #271, #285; G115)
**
** An operator computes nothing of its own: + - * / ^ % // and the unary -
** are add, sub, mul, div, pow, mod, floordiv and neg, and & | ~ and the
** unary ~ are logical_and, logical_or, logical_xor and logical_not, one
** call of lnlelem.c each. They are C functions of their own, because Lua
** calls a metamethod with two arguments always, also for -A and ~M, where
** the second one would stand in the place of the options, and because a
** wrong operand is named by its side: with 2 - A there is no "argument #2".
** ==, < and <= are reserved and .. is not assigned: they only raise the
** error that names the function to take.
**
** The other metamethods (A[k], A(...), #A, pairs, tostring, ...) are in
** lnlarray.c. << and >> have none, so Lua raises its own error.
*/

#include "lnlarray.h"
#include "lnlelem.h"
#include "lnloptions.h"
#include "nlkernel.h"

/* Checks the two operands of the operator op before the function fname gets
   them. Either side may be the array: Lua also comes here for 2 * A, and
   lcomplex (z * A) and the strings of Lua ("x" * A) pass their operands on.
   logical: an operator of bool arrays, which takes Booleans, not numbers.
   Released arrays and wrong dtypes are left to the function. */
static void checkOperands(lua_State *L, const char *fname, const char *op,
                          int logical) {
  int arg;
  lua_settop(L, 2);
  for (arg = 1; arg <= 2; arg++) {
    const int kind = lnl_valueKind(L, arg);
    if ((kind >= 0 && (kind == NL_KIND_BOOL) == logical)
        || lnl_testArray(L, arg) != NULL)
      continue;
    if (lua_type(L, arg) == LUA_TTABLE)
      lnl_error(L, fname, "the %s operand of %s is a plain table; use "
                "numlu.array{...}", arg == 1 ? "left" : "right", op);
    lnl_error(L, fname, "the %s operand of %s is %s; it takes %s",
              arg == 1 ? "left" : "right", op, lnl_pushWhatIs(L, arg),
              logical ? "bool arrays and Booleans"
              : "arrays, numbers and complex values");
  }
}

static int arithmetic(lua_State *L, const char *fname, const char *op,
                      int fn) {
  checkOperands(L, fname, op, 0);
  return lnl_elemBinary(L, fname, fn);
}

static int logical(lua_State *L, const char *fname, const char *op, int fn) {
  checkOperands(L, fname, op, 1);
  return lnl_elemBinary(L, fname, fn);
}

static int m_add(lua_State *L) {
  return arithmetic(L, "numlu.add", "+", NL_BIN_ADD);
}

static int m_sub(lua_State *L) {
  return arithmetic(L, "numlu.sub", "-", NL_BIN_SUB);
}

static int m_mul(lua_State *L) {
  return arithmetic(L, "numlu.mul", "*", NL_BIN_MUL);
}

static int m_div(lua_State *L) {
  return arithmetic(L, "numlu.div", "/", NL_BIN_DIV);
}

static int m_idiv(lua_State *L) {
  return arithmetic(L, "numlu.floordiv", "//", NL_BIN_FLOORDIV);
}

static int m_mod(lua_State *L) {
  return arithmetic(L, "numlu.mod", "%", NL_BIN_MOD);
}

static int m_pow(lua_State *L) {
  return arithmetic(L, "numlu.pow", "^", NL_BIN_POW);
}

static int m_band(lua_State *L) {
  return logical(L, "numlu.logical_and", "&", NL_BIN_LOGICAL_AND);
}

static int m_bor(lua_State *L) {
  return logical(L, "numlu.logical_or", "|", NL_BIN_LOGICAL_OR);
}

static int m_bxor(lua_State *L) {
  return logical(L, "numlu.logical_xor", "~", NL_BIN_LOGICAL_XOR);
}

/* Lua passes the operand of a unary operator twice */
static int m_unm(lua_State *L) {
  lua_settop(L, 1);
  return lnl_elemUnary(L, "numlu.neg", NL_UN_NEG, "-x");
}

static int m_bnot(lua_State *L) {
  lua_settop(L, 1);
  return lnl_elemUnary(L, "numlu.logical_not", NL_UN_LOGICAL_NOT, NULL);
}

/* The reservation model of design section 9: Lua makes a Boolean of what
   __eq, __lt and __le return, so they cannot compare element by element.
   Lua calls __eq only for two userdata that are not the same one, and __lt
   and __le for > and >= with the operands exchanged. */
static int m_eq(lua_State *L) {
  return lnl_error(L, NULL, "arrays are not compared with == and ~=; "
                   "A:eq(B) compares the elements, A:equal(B) the whole "
                   "arrays");
}

static int m_lt(lua_State *L) {
  return lnl_error(L, NULL, "arrays are not compared with < and >; A:lt(B) "
                   "and A:gt(B) compare the elements");
}

static int m_le(lua_State *L) {
  return lnl_error(L, NULL, "arrays are not compared with <= and >=; "
                   "A:le(B) and A:ge(B) compare the elements");
}

static int m_concat(lua_State *L) {
  return lnl_error(L, NULL, "arrays are not joined with ..; tostring(A) "
                   "gives the text of an array, numlu.concat{A, B} joins "
                   "two arrays");
}

const luaL_Reg lnl_operators[] = {
  {"__add", m_add},
  {"__band", m_band},
  {"__bnot", m_bnot},
  {"__bor", m_bor},
  {"__bxor", m_bxor},
  {"__concat", m_concat},
  {"__div", m_div},
  {"__eq", m_eq},
  {"__idiv", m_idiv},
  {"__le", m_le},
  {"__lt", m_lt},
  {"__mod", m_mod},
  {"__mul", m_mul},
  {"__pow", m_pow},
  {"__sub", m_sub},
  {"__unm", m_unm},
  {NULL, NULL}
};
