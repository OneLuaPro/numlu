/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlsignal.c - the submodule numlu.signal (task bind-module; design section 4,
** #58, #223; G59): its function list and luaopen_numlu_signal. The functions
** come with their tasks (PLAN.md, phase 5).
*/

/***
numlu.signal: window functions and `convolve`.

Loaded with `require "numlu"` (field `numlu.signal`) or
`require "numlu.signal"`; both give the same table.
@module numlu.signal
*/

#include "lnlmodule.h"

const luaL_Reg lnl_signalFuncs[] = {
  {NULL, NULL}
};

static NL_NOINLINE int openSignal(lua_State *L) {
  return lnl_openSub(L, "signal");
}

NL_EXPORT int luaopen_numlu_signal(lua_State *L) {
  return openSignal(L);
}
