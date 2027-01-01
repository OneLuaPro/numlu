/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlelem.h - one call of an elementwise function: the operands (arrays
** and Lua scalars), the dtype of the result and {out = A} (task
** math-promote), and the functions bound with it (from math-arith on;
** design sections 7, 9 and 11, #20, #61, #151, #152, #165, #200, #238, #270,
** #271, #272, #273, #276; G101, G102, G103, G106)
**
** A function of the reference is one line on top of it, for instance
**
**   static int l_div(lua_State *L) {
**     return lnl_elemBinary(L, "numlu.div", NL_BIN_DIV);
**   }
**
** The rules, in the order in which a call applies them:
** - A Lua scalar is weakly typed: beside an array it takes the dtype of
**   nl_dtypeScalar (nldtype.h), so an integer beside a float64 array is
**   float64 and a float beside an int64 array makes both float64. Booleans
**   are no operands, as in Lua, except of the logical functions and where.
** - The dtype of the result comes from the tables of the kernels
**   (nl_kernUnaryResult, nl_kernBinaryResult), which hold the rules of the
**   single operations: + - * on bool give int64, / and ^ lead bool and
**   int64 to float64, // and % keep int64. Storage types do not compute,
**   but eq, ne, lt, le, gt and ge compare them with a Lua number: the
**   integer ones exactly, float32 and complex64 with the number rounded to
**   them.
** - The shapes are broadcast by the strict rule (lnl_checkBroadcast).
** - The array of {out = A} has exactly the shape of the result, which is
**   computed in its own dtype and converted into the array by same_kind.
**   It may share memory with the operands, or be one of them.
** - floordiv and mod that compute in int64 look for a divisor 0 before
**   anything is written (nl_kernZero); the error names the first one in
**   column order. A result without elements divides nothing.
** - pow with the Lua number 2 or 0.5 as exponent is x * x or sqrt(x)
**   (NL_UN_SQUARE, NL_UN_SQRT), every other exponent goes through VML.
** - clip has three operands, each an array or a Lua number, by the same
**   rules; two numbers lo > hi are an error. conj keeps the dtype. where
**   takes a bool array and two operands that are only moved, so storage
**   types and Booleans too. The three are written out in lnlelem.c.
** - isnan, isinf and isfinite of a Lua number or an lcomplex value are a
**   Boolean.
*/

#ifndef LNLELEM_H
#define LNLELEM_H

#include "nlport.h"

#include <stdint.h>

#include "lua.h"
#include "lauxlib.h"

#include "nlarray.h"

/* An operand of a function that takes arrays and Lua numbers alike */
typedef struct lnl_Operand {
  int arg;                        /* the argument of the array; 0 for a
                                     Lua number or complex value */
  int kind;                       /* NL_KIND_* of the array or value */
  const nl_Array *a;              /* the Lua header, only for the checks;
                                     NULL for a value */
} lnl_Operand;

/* Reads the operand at argument arg into *o. Raises "bad argument #arg to
   'f' (numlu.array, number or complex value expected, got boolean)" and
   for a table or a released array the errors of lnl_checkArray. */
void lnl_checkOperand(lua_State *L, int arg, const char *fname,
                      lnl_Operand *o);

/* Pushes the array of the option out in the options table at argument opts,
   which lnl_checkOptions has checked (LNL_OPT_ARRAY), and returns its stack
   index, which lnl_callHold takes as an argument. dtype, ndim and shape
   are those of the result. Raises "numlu.<name>: option 'out' ..." for an
   array that has been released or is read-only, whose dtype cannot take
   the result by same_kind (nl_dtypeSameKind) or whose shape is not
   exactly that of the result; nothing has been written then.
   lnl_callHold charges a received array (borrows shape). */
int lnl_checkOut(lua_State *L, const char *fname, int opts, int dtype,
                 int32_t ndim, const int64_t *shape);

/* Raises "numlu.<name>: float32 is a storage type and does not compute;
   convert with A:astype("float64")", the error of every function that
   computes, for an array of dtype. Never returns; the result type is for
   "return lnl_refuseStorage(...)". */
int lnl_refuseStorage(lua_State *L, const char *fname, int dtype);

/* The function fname(A [, {out}]) with the code fn (NL_UN_*, nlkernel.h):
   checks the arguments, computes and pushes the result, a new array or
   the array of out itself. Raises a usage error otherwise; for a Lua
   number instead of the array "numlu.sqrt: the argument is a Lua number;
   use math.sqrt(x)" with scalar = "math.sqrt(x)", or Lua's own error with
   scalar NULL. Returns 1. */
int lnl_elemUnary(lua_State *L, const char *fname, int fn,
                  const char *scalar);

/* The function fname(A, B [, {out}]) with the code fn (NL_BIN_*); one of
   the two may be a Lua number or an lcomplex value, for a function of bool
   alone (logical_and ...) a Lua Boolean. Returns 1. */
int lnl_elemBinary(lua_State *L, const char *fname, int fn);

/* The elementwise functions of API catalog section 5 except where, ended by
   {NULL, NULL}; luaopen_numlu puts them into the core table and
   lnl_arrayMeta into the metatable of the arrays. A new one is added here,
   with its text in the field doc of tools/kernels.lua. */
extern const luaL_Reg lnl_elemFuncs[];

/* where, which is no method: its first argument is the mask; ended by
   {NULL, NULL}, only for the core table */
extern const luaL_Reg lnl_selectFuncs[];

#endif /* LNLELEM_H */
