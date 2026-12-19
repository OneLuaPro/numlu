/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlblas.c - the submodule numlu.blas (task bind-module; design section 4,
** #58, #223; G59): its function list and luaopen_numlu_blas. The functions
** come with their tasks (PLAN.md, phase 3).
*/

/***
numlu.blas: thin, almost 1:1 mapping of the BLAS routines.

Loaded with `require "numlu"` (field `numlu.blas`) or
`require "numlu.blas"`; both give the same table.
@module numlu.blas
*/

#include "lnlmodule.h"

const luaL_Reg lnl_blasFuncs[] = {
  {NULL, NULL}
};

static NL_NOINLINE int openBlas(lua_State *L) {
  return lnl_openSub(L, "blas");
}

NL_EXPORT int luaopen_numlu_blas(lua_State *L) {
  return openBlas(L);
}
