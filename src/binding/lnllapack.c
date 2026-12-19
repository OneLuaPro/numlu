/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnllapack.c - the submodule numlu.lapack (task bind-module; design section 4,
** #58, #223; G59): its function list and luaopen_numlu_lapack. The functions
** come with their tasks (PLAN.md, phase 3).
*/

/***
numlu.lapack: thin, almost 1:1 mapping of the LAPACK routines.

Loaded with `require "numlu"` (field `numlu.lapack`) or
`require "numlu.lapack"`; both give the same table.
@module numlu.lapack
*/

#include "lnlmodule.h"

const luaL_Reg lnl_lapackFuncs[] = {
  {NULL, NULL}
};

static NL_NOINLINE int openLapack(lua_State *L) {
  return lnl_openSub(L, "lapack");
}

NL_EXPORT int luaopen_numlu_lapack(lua_State *L) {
  return openLapack(L);
}
