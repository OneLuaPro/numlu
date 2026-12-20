/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** optmod.c - a Lua module for test/lua/process/options_spec.lua (task
** bind-options, design #251): it is built from the same lnloptions.c,
** lnlhint.c and lnlcomplex.c as numlu, and its functions call the helpers
** of lnloptions.h with fixed allow lists, so that the spec checks them
** before any function of numlu takes an option. Every function checks
** that the helper left the stack as it found it. Load numlu first:
** fakeArray needs its metatable, the complex options need lcomplex.
*/

#include "nlport.h"

#include "lua.h"
#include "lauxlib.h"

#include "lnlmodule.h"
#include "lnloptions.h"

NL_EXPORT int luaopen_optmod(lua_State *L);

static const char *const norms[] = {"backward", "ortho", "forward", NULL};

/* zeros: the allow list of numlu.zeros; all: every type */
static const lnl_Option zerosOpts[] = {
  {"dtype", LNL_OPT_DTYPE, NULL},
  {NULL, 0, NULL}
};

static const lnl_Option allOpts[] = {
  {"b", LNL_OPT_BOOLEAN, NULL},
  {"i", LNL_OPT_INTEGER, NULL},
  {"n", LNL_OPT_NUMBER, NULL},
  {"s", LNL_OPT_STRING, NULL},
  {"e", LNL_OPT_STRING, norms},
  {"d", LNL_OPT_DTYPE, NULL},
  {"a", LNL_OPT_ARRAY, NULL},
  {"t", LNL_OPT_TABLE, NULL},
  {"c", LNL_OPT_COMPLEX, NULL},
  {"z", LNL_OPT_NUMBER | LNL_OPT_COMPLEX, NULL},
  {"r", LNL_OPT_NUMBER | LNL_OPT_BOOLEAN, NULL},
  {"ia", LNL_OPT_INTEGER | LNL_OPT_ARRAY, NULL},
  {"in", LNL_OPT_INTEGER | LNL_OPT_NUMBER, NULL},
  {"st", LNL_OPT_STRING | LNL_OPT_TABLE, NULL},
  {NULL, 0, NULL}
};

static const lnl_Option noOpts[] = {
  {NULL, 0, NULL}
};

#define MAXOPTS 16

static void balanced(lua_State *L, int top, const char *what) {
  if (lua_gettop(L) != top)
    luaL_error(L, "optmod: %s left %d values on the stack", what,
               lua_gettop(L) - top);
}

static const char *typeText(unsigned type) {
  switch (type) {
  case LNL_OPT_BOOLEAN: return "boolean";
  case LNL_OPT_INTEGER: return "integer";
  case LNL_OPT_NUMBER: return "number";
  case LNL_OPT_STRING: return "string";
  case LNL_OPT_DTYPE: return "dtype";
  case LNL_OPT_ARRAY: return "array";
  case LNL_OPT_TABLE: return "table";
  case LNL_OPT_COMPLEX: return "complex";
  default: return "?";
  }
}

/* Checks the options at argument arg against opts with the name fname
   and returns the number given and a table name -> {type = ..., value =
   ..., index = ..., im = ...} */
static int checkWith(lua_State *L, int arg, const char *fname,
                     const lnl_Option *opts) {
  lnl_OptValue out[MAXOPTS];
  int top = lua_gettop(L), given, k, res;
  given = lnl_checkOptions(L, arg, fname, opts, out);
  balanced(L, top, "lnl_checkOptions");
  lua_pushinteger(L, given);
  lua_newtable(L);
  res = lua_gettop(L);
  for (k = 0; opts[k].name != NULL; k++) {
    if (out[k].type == 0)
      continue;
    lua_createtable(L, 0, 4);
    lua_pushstring(L, typeText(out[k].type));
    lua_setfield(L, -2, "type");
    switch (out[k].type) {
    case LNL_OPT_BOOLEAN:
      lua_pushboolean(L, out[k].b);
      break;
    case LNL_OPT_INTEGER:
      /* n must hold the same value */
      if (out[k].n != (lua_Number)out[k].i)
        return luaL_error(L, "optmod: n and i differ");
      lua_pushinteger(L, out[k].i);
      break;
    case LNL_OPT_NUMBER:
      lua_pushnumber(L, out[k].n);
      break;
    case LNL_OPT_STRING:
      lua_pushinteger(L, out[k].i);
      lua_setfield(L, -2, "index");
      lua_pushlstring(L, out[k].s, out[k].len);
      break;
    case LNL_OPT_DTYPE:
      lua_pushlstring(L, out[k].s, out[k].len);
      lua_setfield(L, -2, "name");
      lua_pushinteger(L, out[k].i);
      break;
    case LNL_OPT_COMPLEX:
      lua_pushnumber(L, out[k].z.im);
      lua_setfield(L, -2, "im");
      lua_pushnumber(L, out[k].z.re);
      break;
    default:                                    /* ARRAY, TABLE */
      lnl_pushOption(L, arg, opts[k].name);
      break;
    }
    lua_setfield(L, -2, "value");
    lua_setfield(L, res, opts[k].name);
  }
  return 2;
}

static const lnl_Option *specOf(lua_State *L, int arg) {
  static const char *const names[] = {"zeros", "all", "none", NULL};
  switch (luaL_checkoption(L, arg, NULL, names)) {
  case 0: return zerosOpts;
  case 1: return allOpts;
  default: return noOpts;
  }
}

/* check(spec, opts [, fname]) */
static int l_check(lua_State *L) {
  const lnl_Option *opts = specOf(L, 1);
  const char *fname = luaL_optstring(L, 3, "numlu.test");
  lua_settop(L, 3);
  return checkWith(L, 2, fname, opts);
}

/* method(self, opts): the allow list of zeros at argument 2, for a call
   as a method */
static int l_method(lua_State *L) {
  return checkWith(L, 2, "numlu.method", zerosOpts);
}

static int l_isOptions(lua_State *L) {
  int top = lua_gettop(L), r = lnl_isOptions(L, 1);
  balanced(L, top, "lnl_isOptions");
  lua_pushboolean(L, r);
  return 1;
}

/* pushOption(opts, name) */
static int l_pushOption(lua_State *L) {
  const char *name = luaL_checkstring(L, 2);
  lnl_pushOption(L, 1, name);
  return 1;
}

static int l_dtype(lua_State *L) {
  size_t len;
  const char *name = luaL_checklstring(L, 1, &len);
  int top = lua_gettop(L);
  int code = lnl_checkDtype(L, "numlu.astype", name, len);
  balanced(L, top, "lnl_checkDtype");
  lua_pushinteger(L, code);
  return 1;
}

static int checkNdim(lua_State *L, int arg) {
  lua_Integer ndim = luaL_checkinteger(L, arg);
  luaL_argcheck(L, ndim >= 1 && ndim <= 32, arg, "ndim 1..32");
  return (int)ndim;
}

/* axis(k, ndim [, fname]), position(k, ndim [, fname]) */
static int l_axis(lua_State *L) {
  lua_Integer k = luaL_checkinteger(L, 1);
  int ndim = checkNdim(L, 2), top = lua_gettop(L);
  int r = lnl_checkAxis(L, luaL_optstring(L, 3, "numlu.sum"), k, ndim);
  balanced(L, top, "lnl_checkAxis");
  lua_pushinteger(L, r);
  return 1;
}

static int l_position(lua_State *L) {
  lua_Integer k = luaL_checkinteger(L, 1);
  int ndim = checkNdim(L, 2), top = lua_gettop(L);
  int r = lnl_checkPosition(L, luaL_optstring(L, 3, "numlu.expand"), k,
                            ndim);
  balanced(L, top, "lnl_checkPosition");
  lua_pushinteger(L, r);
  return 1;
}

/* Reads the shape table at arg into shape; returns ndim */
static int shapeOf(lua_State *L, int arg, int64_t *shape) {
  int n, k;
  luaL_checktype(L, arg, LUA_TTABLE);
  n = (int)luaL_len(L, arg);
  luaL_argcheck(L, n >= 1 && n <= 32, arg, "ndim 1..32");
  for (k = 0; k < n; k++) {
    lua_geti(L, arg, k + 1);
    shape[k] = (int64_t)luaL_checkinteger(L, -1);
    lua_pop(L, 1);
  }
  return n;
}

/* oneAxis(k or nil, shape, pre, post [, fname]) */
static int l_oneAxis(lua_State *L) {
  int64_t shape[32];
  int given = !lua_isnoneornil(L, 1);
  lua_Integer k = given ? luaL_checkinteger(L, 1) : 0;
  int ndim = shapeOf(L, 2, shape), top, r;
  const char *pre = luaL_checkstring(L, 3), *post = luaL_checkstring(L, 4);
  const char *fname = luaL_optstring(L, 5, "numlu.cumsum");
  top = lua_gettop(L);
  r = lnl_oneAxis(L, fname, given, k, ndim, shape, pre, post);
  balanced(L, top, "lnl_oneAxis");
  lua_pushinteger(L, r);
  return 1;
}

static int l_shape(lua_State *L) {
  int64_t shape[32];
  int ndim = shapeOf(L, 1, shape);
  lnl_pushShape(L, ndim, shape);
  return 1;
}

static int l_number(lua_State *L) {
  lnl_pushNumber(L, luaL_checknumber(L, 1));
  return 1;
}

/* error(fname, text): lnl_error with "%s" */
static int l_error(lua_State *L) {
  return lnl_error(L, luaL_checkstring(L, 1), "%s", luaL_checkstring(L, 2));
}

/* fakeArray(): a userdata with the metatable of numlu's arrays, which
   the option helpers take for an array */
static int l_fakeArray(lua_State *L) {
  lua_newuserdatauv(L, 1, 0);
  if (luaL_getmetatable(L, LNL_ARRAY_MT) != LUA_TTABLE)
    return luaL_error(L, "optmod: load numlu first");
  lua_setmetatable(L, -2);
  return 1;
}

static const luaL_Reg funcs[] = {
  {"check", l_check},
  {"method", l_method},
  {"isOptions", l_isOptions},
  {"pushOption", l_pushOption},
  {"dtype", l_dtype},
  {"axis", l_axis},
  {"position", l_position},
  {"oneAxis", l_oneAxis},
  {"shape", l_shape},
  {"number", l_number},
  {"error", l_error},
  {"fakeArray", l_fakeArray},
  {NULL, NULL}
};

/* nl_doubleToText needs the "C" locale of this module's own copy of the
   portability layer (on Linux), which numlu's process-wide step does not
   create */
static nl_OnceFlag textOnce = NL_ONCE_INIT;
static int textOk;

static void textInit(void) {
  textOk = nl_textInit();
}

NL_EXPORT int luaopen_optmod(lua_State *L) {
  nl_once(&textOnce, textInit);
  if (!textOk)
    return luaL_error(L, "optmod: nl_textInit failed");
  luaL_newlib(L, funcs);
  return 1;
}
