/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlio.c - the submodule numlu.io (task bind-module; design section 4,
** #58, #223; G59): its function list and luaopen_numlu_io. The functions
** come with their tasks (PLAN.md, phase 4).
*/

/***
numlu.io: files: `.npy`, CSV, raw binary, MATLAB `.mat`.

Loaded with `require "numlu"` (field `numlu.io`) or
`require "numlu.io"`; both give the same table.
@module numlu.io
*/

#include "lnlmodule.h"

const luaL_Reg lnl_ioFuncs[] = {
  {NULL, NULL}
};

static NL_NOINLINE int openIo(lua_State *L) {
  return lnl_openSub(L, "io");
}

NL_EXPORT int luaopen_numlu_io(lua_State *L) {
  return openIo(L);
}
