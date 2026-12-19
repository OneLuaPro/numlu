/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlcomplex.h - lcomplex values, numlu's complex scalars (task
** bind-lcomplex; design sections 2 and 6, #47, #91, #224, #247; G77)
**
** numlu does not link against lcomplex. The two meet only through the
** name of lcomplex's metatable, "complex number", and the layout of its
** values: a full userdata of 16 bytes, the real part first, then the
** imaginary part, both LUA_NUMBER (double). luaopen_numlu loads lcomplex
** through require and checks this once per Lua state
** (lnl_complexLoad); every other place of the binding makes and reads
** lcomplex values only through lnl_pushComplex and lnl_toComplex.
*/

#ifndef LNLCOMPLEX_H
#define LNLCOMPLEX_H

#include "nlport.h"

#include "lua.h"

#include "nlcomplex.h"

/* The name of lcomplex's metatable in the registry */
#define LNL_COMPLEX_MT "complex number"

/* Loads lcomplex with the global require and checks that it fits numlu:
   the metatable LNL_COMPLEX_MT exists and has the functions new, cmplx,
   real and imag; a value from new(1.5, -0.25) is a full userdata of 16
   bytes with the parts in place; lcomplex reads both parts of a value
   made by lnl_pushComplex. Pushes the value require returned (the module
   of lcomplex). Raises "numlu: require "lcomplex" failed: ..." or
   "numlu: lcomplex check failed: ..." otherwise; it stores nothing, so a
   later call checks again. */
void lnl_complexLoad(lua_State *L);

/* Pushes z as a new lcomplex value (16 bytes, no user value, metatable
   LNL_COMPLEX_MT). Needs lnl_complexLoad in the same state before. */
void lnl_pushComplex(lua_State *L, nl_Complex z);

/* If the value at idx is an lcomplex value (metatable LNL_COMPLEX_MT, 16
   bytes), stores it in *z and returns 1; else returns 0 and leaves *z
   alone. A Lua number is not an lcomplex value here. Never raises. */
int lnl_toComplex(lua_State *L, int idx, nl_Complex *z);

#endif /* LNLCOMPLEX_H */
