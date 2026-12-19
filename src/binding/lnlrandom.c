/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlrandom.c - the submodule numlu.random (task bind-module; design section 4,
** #58, #223; G59): its function list and luaopen_numlu_random. The functions
** come with their tasks (PLAN.md, phase 4).
*/

/***
numlu.random: random numbers (MKL VSL).

Loaded with `require "numlu"` (field `numlu.random`) or
`require "numlu.random"`; both give the same table.
@module numlu.random
*/

#include "lnlmodule.h"

const luaL_Reg lnl_randomFuncs[] = {
  {NULL, NULL}
};

static NL_NOINLINE int openRandom(lua_State *L) {
  return lnl_openSub(L, "random");
}

NL_EXPORT int luaopen_numlu_random(lua_State *L) {
  return openRandom(L);
}
