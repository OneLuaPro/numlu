/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** scale.c - the example module of the manual page "The C API"
** (doc/ldoc/manual/22-c-api.md), built and called by
** test/lua/process/scale_spec.lua (task capi-base, design #266): a
** foreign C module that knows only numlu.h and the headers of Lua and does
** not link against numlu. scaled reads one array and creates another,
** ramp hands over memory of its own (capi-foreign, #267), polynomial holds
** an array beyond the call (capi-retain, #268). The spec checks that every
** C block of the page stands here with the same text; change both
** together.
*/

#include <stdlib.h>

#include <lua.h>
#include <lauxlib.h>

#include "numlu.h"

#if defined(_WIN32)
#define SCALE_EXPORT __declspec(dllexport)
#else
#define SCALE_EXPORT __attribute__((visibility("default")))
#endif

SCALE_EXPORT int luaopen_scale(lua_State *L);

static int l_scaled(lua_State *L) {
  const numlu_CAPI *api = lua_touserdata(L, lua_upvalueindex(1));
  numlu_Info in;
  const char *x;
  double f, *y;
  int64_t n, i;

  /* 1. check all arguments */
  api->checkArray(L, 1);
  f = luaL_checknumber(L, 2);
  in.size = sizeof(numlu_Info);
  if (api->info(L, 1, &in) != NUMLU_OK)
    return luaL_argerror(L, 1, "the array was freed");
  if (in.dtype != NUMLU_FLOAT64 || in.ndim != 1)
    return luaL_argerror(L, 1, "1-D float64 array expected");
  n = in.shape[0];                    /* a value, not the pointer */

  /* 2. create the output; this may run the collector */
  y = api->create(L, NUMLU_FLOAT64, 1, &n);

  /* 3. fetch the pointers of the input again and work without
     allocating; strides are in bytes and may be negative */
  if (api->info(L, 1, &in) != NUMLU_OK)
    return luaL_argerror(L, 1, "the array was freed");
  x = in.data;
  for (i = 0; i < n; i++)
    y[i] = f * *(const double *)(x + i * in.strides[0]);
  return 1;
}

static void releaseBlock(void *data, void *ctx) {
  (void)ctx;                          /* the last argument of fromForeign */
  free(data);
}

static int l_ramp(lua_State *L) {
  const numlu_CAPI *api = lua_touserdata(L, lua_upvalueindex(1));
  int64_t n = luaL_checkinteger(L, 1), i;
  double *y;
  luaL_argcheck(L, n >= 1 && n <= 1 << 27, 1, "out of range");

  /* memory of this module; if there is none, dropped arrays may hold it:
     collect them and try again */
  y = malloc((size_t)n * sizeof(double));
  if (y == NULL && api->lowMemory(L))
    y = malloc((size_t)n * sizeof(double));
  if (y == NULL)
    return luaL_error(L, "not enough memory");
  for (i = 0; i < n; i++)
    y[i] = (double)(i + 1);

  /* from here on the block belongs to numlu, also if this raises */
  api->fromForeign(L, y, NUMLU_FLOAT64, 1, &n, NULL, 0, releaseBlock,
                   NULL);
  return 1;
}

/* The object that scale.polynomial returns */
typedef struct Polynomial {
  numlu_Buffer *coef;
} Polynomial;

static int l_polynomial(lua_State *L) {
  const numlu_CAPI *api = lua_touserdata(L, lua_upvalueindex(1));
  numlu_Info in;
  Polynomial *p;
  api->checkArray(L, 1);

  /* first the object whose __gc releases the handle, then the handle:
     no error can leave it behind */
  p = lua_newuserdatauv(L, sizeof(Polynomial), 0);
  p->coef = NULL;
  luaL_setmetatable(L, "scale.polynomial");
  p->coef = api->retain(L, 1);

  in.size = sizeof(numlu_Info);
  api->bufferInfo(p->coef, &in);
  if (in.dtype != NUMLU_FLOAT64 || in.ndim != 1)
    return luaL_argerror(L, 1, "1-D float64 array expected");
  return 1;
}

/* p(x): the coefficients begin with the highest power */
static int polynomialCall(lua_State *L) {
  const numlu_CAPI *api = lua_touserdata(L, lua_upvalueindex(1));
  Polynomial *p = luaL_checkudata(L, 1, "scale.polynomial");
  double x = luaL_checknumber(L, 2), y = 0.0;
  numlu_Info in;
  int64_t k;
  in.size = sizeof(numlu_Info);
  if (api->bufferInfo(p->coef, &in) != NUMLU_OK)
    return luaL_argerror(L, 1, "the polynomial was closed");
  for (k = 0; k < in.shape[0]; k++)
    y = y * x + *(const double *)((const char *)in.data
                                  + k * in.strides[0]);
  lua_pushnumber(L, y);
  return 1;
}

static int polynomialGc(lua_State *L) {
  const numlu_CAPI *api = lua_touserdata(L, lua_upvalueindex(1));
  Polynomial *p = luaL_checkudata(L, 1, "scale.polynomial");
  api->release(p->coef);              /* does nothing for NULL */
  p->coef = NULL;
  return 0;
}

static const luaL_Reg polynomialMeta[] = {
  {"__call", polynomialCall},
  {"__gc", polynomialGc},
  {"__close", polynomialGc},
  {NULL, NULL}
};

static const luaL_Reg funcs[] = {
  {"scaled", l_scaled},
  {"ramp", l_ramp},
  {"polynomial", l_polynomial},
  {NULL, NULL}
};

SCALE_EXPORT int luaopen_scale(lua_State *L) {
  const numlu_CAPI *api = numlu_import(L);
  luaL_newlibtable(L, funcs);
  lua_pushlightuserdata(L, (void *)api);   /* the table as upvalue */
  luaL_setfuncs(L, funcs, 1);
  luaL_newmetatable(L, "scale.polynomial");
  lua_pushlightuserdata(L, (void *)api);
  luaL_setfuncs(L, polynomialMeta, 1);
  lua_pop(L, 1);
  return 1;
}
