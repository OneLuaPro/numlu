/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlcomplex.c - lcomplex values, numlu's complex scalars (task
** bind-lcomplex; see lnlcomplex.h)
*/

#include "lnlcomplex.h"

#include <string.h>

#include "lauxlib.h"

/* lcomplex values are two LUA_NUMBER (design #47) */
#if LUA_FLOAT_TYPE != LUA_FLOAT_DOUBLE
#error "numlu needs LUA_NUMBER double (lcomplex values are two of them)"
#endif

_Static_assert(sizeof(nl_Complex) == 2 * sizeof(lua_Number),
               "an lcomplex value is an nl_Complex");

void lnl_pushComplex(lua_State *L, nl_Complex z) {
  void *p = lua_newuserdatauv(L, sizeof z, 0);
  memcpy(p, &z, sizeof z);
  luaL_setmetatable(L, LNL_COMPLEX_MT);
}

int lnl_toComplex(lua_State *L, int idx, nl_Complex *z) {
  const void *p = luaL_testudata(L, idx, LNL_COMPLEX_MT);
  if (p == NULL || lua_rawlen(L, idx) != sizeof *z)
    return 0;
  memcpy(z, p, sizeof *z);
  return 1;
}

/* ---- The check at load time (design section 2, #91, #224, #247) ------ */

static void checkFailed(lua_State *L, const char *what) {
  luaL_error(L, "numlu: lcomplex check failed: %s", what);
}

/* Pushes the function mt[name] of the metatable at index mt; raises if
   it is not a function */
static void pushField(lua_State *L, int mt, const char *name) {
  if (lua_getfield(L, mt, name) != LUA_TFUNCTION)
    luaL_error(L, "numlu: lcomplex check failed: no function '%s' in the "
               "metatable \"" LNL_COMPLEX_MT "\"", name);
}

/* Calls mt[name](z) and stores its result in *x; returns 0 if the result
   is not a number */
static int readPart(lua_State *L, int mt, const char *name, nl_Complex z,
                    lua_Number *x) {
  int isnum;
  pushField(L, mt, name);
  lnl_pushComplex(L, z);
  lua_call(L, 1, 1);
  *x = lua_tonumberx(L, -1, &isnum);
  lua_pop(L, 1);
  return isnum;
}

void lnl_complexLoad(lua_State *L) {
  static const char *const funcs[] = {"new", "cmplx", "real", "imag"};
  const nl_Complex made = {0.75, -2.5};
  nl_Complex got;
  lua_Number x;
  int mod, mt, i;
  luaL_checkstack(L, 6, NULL);
  /* 1. require "lcomplex", with numlu's name in front of its error */
  if (lua_getglobal(L, "require") != LUA_TFUNCTION)
    luaL_error(L, "numlu: require \"lcomplex\" failed: the global "
               "'require' is not a function");
  lua_pushliteral(L, "lcomplex");
  if (lua_pcall(L, 1, 1, 0) != LUA_OK) {
    if (lua_type(L, -1) != LUA_TSTRING)
      lua_error(L);                             /* as it came */
    luaL_error(L, "numlu: require \"lcomplex\" failed: %s",
               lua_tostring(L, -1));
  }
  mod = lua_gettop(L);
  /* 2. its metatable and the functions numlu and its users need */
  if (luaL_getmetatable(L, LNL_COMPLEX_MT) != LUA_TTABLE)
    checkFailed(L, "no metatable \"" LNL_COMPLEX_MT "\" in the registry");
  mt = lua_gettop(L);
  for (i = 0; i < (int)(sizeof funcs / sizeof funcs[0]); i++) {
    pushField(L, mt, funcs[i]);
    lua_pop(L, 1);
  }
  /* 3. a value made by lcomplex: 16 bytes, the real part first */
  pushField(L, mt, "new");
  lua_pushnumber(L, 1.5);
  lua_pushnumber(L, -0.25);
  lua_call(L, 2, 1);
  if (luaL_testudata(L, -1, LNL_COMPLEX_MT) == NULL)
    checkFailed(L, "new(1.5, -0.25) did not return a value with the "
                "metatable \"" LNL_COMPLEX_MT "\"");
  if (lua_rawlen(L, -1) != sizeof got)
    checkFailed(L, "a value from new(1.5, -0.25) does not have 16 bytes");
  if (!lnl_toComplex(L, -1, &got) || got.re != 1.5 || got.im != -0.25)
    checkFailed(L, "the parts of new(1.5, -0.25) are not where numlu "
                "expects them");
  lua_pop(L, 1);
  /* 4. a value made by numlu: lcomplex reads its parts */
  if (!readPart(L, mt, "real", made, &x) || x != made.re)
    checkFailed(L, "lcomplex reads another real part");
  if (!readPart(L, mt, "imag", made, &x) || x != made.im)
    checkFailed(L, "lcomplex reads another imaginary part");
  lua_settop(L, mod);
}
