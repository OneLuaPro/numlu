/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** fval_capi.h: the part of numlu's C API that val-foreign needs (PLAN.md,
** phase 0; design section 4, catalog section 18), as a prototype of
** numlu.h. fval (fval.c) stands in for numlu and stores the function
** table in the registry; fowner (fowner.c) stands in for a foreign module
** such as luadaqmx and fetches it with fval_import, without linking
** against fval. Names and signatures follow catalog section 18; the
** table holds only the three entries the validation uses, capi-base and
** capi-foreign settle the real table.
*/

#ifndef FVAL_CAPI_H
#define FVAL_CAPI_H

#include <stdint.h>

#include "lua.h"
#include "lauxlib.h"

#define FVAL_CAPI_MAJOR 0
#define FVAL_CAPI_MINOR 1
#define FVAL_CAPI_KEY "fval.capi.0"

/* dtype codes (fixed numbers, catalog section 18) */
#define FVAL_BOOL 1
#define FVAL_INT8 2
#define FVAL_UINT8 3
#define FVAL_INT16 4
#define FVAL_UINT16 5
#define FVAL_INT32 6
#define FVAL_UINT32 7
#define FVAL_INT64 8
#define FVAL_FLOAT32 9
#define FVAL_FLOAT64 10
#define FVAL_COMPLEX64 11
#define FVAL_COMPLEX128 12

/* returns and flags */
#define FVAL_OK 0
#define FVAL_EINVAL 1
#define FVAL_READONLY 1u

typedef struct fval_Info {
  int64_t size;                 /* set by the caller: sizeof(fval_Info) */
  void *data;                   /* element with index 1 in all axes */
  int32_t dtype;
  int32_t ndim;
  const int64_t *shape;
  const int64_t *strides;       /* bytes, signed */
  uint32_t flags;
} fval_Info;

typedef void (*fval_Release)(void *data, void *ctx);

typedef struct fval_CAPI {
  int32_t major;
  int32_t minor;
  int64_t size;                 /* sizeof(fval_CAPI) of the provider */
  int32_t (*info)(lua_State *L, int idx, fval_Info *out);
  void (*fromForeign)(lua_State *L, void *data, int32_t dtype,
                      int32_t ndim, const int64_t *shape,
                      const int64_t *strides, uint32_t flags,
                      fval_Release release, void *ctx);
  int32_t (*lowMemory)(lua_State *L);
} fval_CAPI;

/* require "fval", fetch the table from the registry, check the version:
   the same major, the same minor while the major is 0 (design section
   4, #222), a large enough table */
static inline const fval_CAPI *fval_import(lua_State *L) {
  const fval_CAPI *api;
  lua_getglobal(L, "require");
  lua_pushliteral(L, "fval");
  lua_call(L, 1, 0);
  lua_getfield(L, LUA_REGISTRYINDEX, FVAL_CAPI_KEY);
  api = (const fval_CAPI *)lua_touserdata(L, -1);
  lua_pop(L, 1);
  if (api == NULL || api->major != FVAL_CAPI_MAJOR
      || api->minor != FVAL_CAPI_MINOR
      || api->size < (int64_t)sizeof(fval_CAPI))
    luaL_error(L, "fval C API %d.%d not found", FVAL_CAPI_MAJOR,
               FVAL_CAPI_MINOR);
  return api;
}

#endif
