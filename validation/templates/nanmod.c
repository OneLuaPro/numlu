/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nanmod: the Lua module of val-nan (PLAN.md val-nan; design section
** 14). Built like numlu (binding layer, numlu::module, numlu's own
** floating-point switches), so its arithmetic is that of numlu's kernels.
** val_nan.lua uses it in the main state of the installed interpreter and
** in lanes: is a subnormal product kept, is FTZ/DAZ of the control
** register set in the main thread of the interpreter, does a lane inherit
** it, and do the NaN checks hold in a module built with numlu's switches.
**
** Lua API:
**   nanmod.csr()        MXCSR of the calling thread (x86), else nil
**   nanmod.setcsr(v)    sets MXCSR of the calling thread (x86)
**   nanmod.mul(a, b)    a * b computed in C
**   nanmod.isnan(x)     isnan(x) in C
**   nanmod.selfne(x)    x != x in C
**   nanmod.threadid()   id of the calling thread
*/

#include <stdint.h>
#include <math.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define NANMOD_HAVE_CSR 1
#endif

#include "lua.h"
#include "lauxlib.h"

#if defined(_WIN32)
#define NANMOD_EXPORT __declspec(dllexport)
#else
#define NANMOD_EXPORT __attribute__((visibility("default")))
#endif

static int l_csr(lua_State *L) {
#if defined(NANMOD_HAVE_CSR)
  lua_pushinteger(L, (lua_Integer)_mm_getcsr());
#else
  lua_pushnil(L);
#endif
  return 1;
}

static int l_setcsr(lua_State *L) {
  lua_Integer v = luaL_checkinteger(L, 1);
#if defined(NANMOD_HAVE_CSR)
  _mm_setcsr((unsigned)v);
#else
  (void)v;
#endif
  return 0;
}

static int l_mul(lua_State *L) {
  double a = (double)luaL_checknumber(L, 1);
  double b = (double)luaL_checknumber(L, 2);
  lua_pushnumber(L, (lua_Number)(a * b));
  return 1;
}

static int l_isnan(lua_State *L) {
  double x = (double)luaL_checknumber(L, 1);
  lua_pushboolean(L, isnan(x) != 0);
  return 1;
}

static int l_selfne(lua_State *L) {
  double x = (double)luaL_checknumber(L, 1);
  lua_pushboolean(L, x != x);
  return 1;
}

static int l_threadid(lua_State *L) {
#if defined(_WIN32)
  lua_pushinteger(L, (lua_Integer)GetCurrentThreadId());
#else
  lua_pushinteger(L, (lua_Integer)(uintptr_t)pthread_self());
#endif
  return 1;
}

static const luaL_Reg moduleFuncs[] = {
  {"csr", l_csr},
  {"setcsr", l_setcsr},
  {"mul", l_mul},
  {"isnan", l_isnan},
  {"selfne", l_selfne},
  {"threadid", l_threadid},
  {NULL, NULL}
};

NANMOD_EXPORT int luaopen_nanmod(lua_State *L) {
  luaL_newlib(L, moduleFuncs);
  return 1;
}
