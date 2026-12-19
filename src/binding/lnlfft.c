/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlfft.c - the submodule numlu.fft (task bind-module; design section 4,
** #58, #223; G59): its function list and luaopen_numlu_fft. The functions
** come with their tasks (PLAN.md, phase 5).
*/

/***
numlu.fft: FFT (MKL DFTI).

Loaded with `require "numlu"` (field `numlu.fft`) or
`require "numlu.fft"`; both give the same table.
@module numlu.fft
*/

#include "lnlmodule.h"

const luaL_Reg lnl_fftFuncs[] = {
  {NULL, NULL}
};

static NL_NOINLINE int openFft(lua_State *L) {
  return lnl_openSub(L, "fft");
}

NL_EXPORT int luaopen_numlu_fft(lua_State *L) {
  return openFft(L);
}
