/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnllinalg.c - the submodule numlu.linalg (task bind-module; design section 4,
** #58, #223; G59): its function list and luaopen_numlu_linalg. The functions
** come with their tasks (PLAN.md, phase 3).
*/

/***
numlu.linalg: convenient linear algebra (`solve`, `eig`, `svd`, `lstsq`, `inv`,
`det`, `matmul`).

Loaded with `require "numlu"` (field `numlu.linalg`) or
`require "numlu.linalg"`; both give the same table.
@module numlu.linalg
*/

#include "lnlmodule.h"

const luaL_Reg lnl_linalgFuncs[] = {
  {NULL, NULL}
};

static NL_NOINLINE int openLinalg(lua_State *L) {
  return lnl_openSub(L, "linalg");
}

NL_EXPORT int luaopen_numlu_linalg(lua_State *L) {
  return openLinalg(L);
}
