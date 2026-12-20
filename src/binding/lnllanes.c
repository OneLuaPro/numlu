/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnllanes.c - __lanesclone of the arrays and the __lanesconvert of
** internal userdata (task bind-lanes; see lnllanes.h)
*/

#include "lnllanes.h"

#include <string.h>

#include "lauxlib.h"

#include "nlarray.h"

/* The error for arguments that lanes never passes */
static int notFromLanes(lua_State *L) {
  return luaL_error(L, "numlu: __lanesclone is called by lanes only, with "
                    "(clone, original, size)");
}

int lnl_lanesClone(lua_State *L) {
  nl_Array *dst = (nl_Array *)lua_touserdata(L, 1);
  const nl_Array *src = (const nl_Array *)lua_touserdata(L, 2);
  lua_Integer size;
  size_t n;
  if (lua_type(L, 1) != LUA_TLIGHTUSERDATA
      || lua_type(L, 2) != LUA_TLIGHTUSERDATA || dst == NULL
      || src == NULL || !lua_isinteger(L, 3))
    return notFromLanes(L);                     /* nothing written */
  size = lua_tointeger(L, 3);
  if (size <= 0)
    return notFromLanes(L);
  n = (size_t)size;
  if (n < NL_ARRAY_SIZE(0)) {                   /* no header fits: __gc
                                                   leaves it alone */
    memset(dst, 0, n);
    return notFromLanes(L);
  }
  if (src->ndim < 0 || src->ndim > NL_MAXDIM
      || n < NL_ARRAY_SIZE(src->ndim)) {        /* "no buffer", ndim 0 */
    memset(dst, 0, NL_ARRAY_SIZE(0));
    dst->dtype = NL_NOTYPE;
    return notFromLanes(L);
  }
  nl_arrayClone(dst, src);
  if (n > NL_ARRAY_SIZE(src->ndim))             /* never from lanes */
    memset((char *)dst + NL_ARRAY_SIZE(src->ndim), 0,
           n - NL_ARRAY_SIZE(src->ndim));
  if (dst->buffer != NULL)
    dst->flags |= NL_ARRAY_RECEIVED;
  return 0;
}

/* __lanesconvert of an internal userdata; upvalue 1 is its message */
static int refuse(lua_State *L) {
  lua_pushvalue(L, lua_upvalueindex(1));
  return lua_error(L);
}

void lnl_lanesRefuse(lua_State *L, int mt, const char *what) {
  mt = lua_absindex(L, mt);
  lua_pushfstring(L, "numlu: %s cannot be passed between lanes", what);
  lua_pushcclosure(L, refuse, 1);
  lua_setfield(L, mt, "__lanesconvert");
}
