/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlstats.c - the submodule numlu.stats (task bind-module; design section 4,
** #58, #223; G59): its function list and luaopen_numlu_stats. The functions
** come with their tasks (PLAN.md, phase 4).
*/

/***
numlu.stats: statistics for measurement data (quantiles, histograms, moments).

Loaded with `require "numlu"` (field `numlu.stats`) or
`require "numlu.stats"`; both give the same table.
@module numlu.stats
*/

#include "lnlmodule.h"

const luaL_Reg lnl_statsFuncs[] = {
  {NULL, NULL}
};

static NL_NOINLINE int openStats(lua_State *L) {
  return lnl_openSub(L, "stats");
}

NL_EXPORT int luaopen_numlu_stats(lua_State *L) {
  return openStats(L);
}
