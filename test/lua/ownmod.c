/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** ownmod.c - a foreign C module that hands its own memory to numlu with
** the entry fromForeign (task capi-foreign, design section 4, #56, #192,
** #227, #267), for test/lua/process/capi_foreign_spec.lua and
** capi_unload_spec.lua. It knows only numlu.h and the headers of Lua and
** does not link against numlu. It is built without the settings that pin
** a module (test/lua/CMakeLists.txt), so closing the last Lua state that
** loaded it unloads it, unless numlu pinned it.
**
** Every block has a record as the context of the release callback, which
** checks and counts each call: released twice, with another data pointer,
** in another thread than the one that made the block. The shape and the
** strides that fromForeign gets lie in the record too; the callback
** overwrites and frees them, so numlu must not read them after it (ASan
** reports a read, the messages show wrong numbers without it).
** The counters are static and written with atomic operations, because the
** module runs in several lanes; a module that was unloaded and loaded
** again starts them from 0.
**
**   ownmod.make{dtype = 9, shape = {n, ...}, strides = {...},
**               offset = 0, misalign = 0, n = ..., flags = 0,
**               static = false, ndim = ..., noshape = false,
**               null = false}
**       a block of n elements (default: 64), element k of which is k
**       (bool: k % 3; complex: k - k i), and an array with data = block +
**       misalign bytes + offset elements; dtype a code of numlu.h,
**       strides in bytes (default NULL); ndim, noshape and null pass
**       wrong arguments; static = true takes the static block of 16
**       float64 elements 1, 2, ..., 16 without a callback; further
**       arguments are only on the stack
**   ownmod.like(...)     makes an array as make does, drops it, and makes
**                        one of its dtype on a new block with the shape and
**                        the strides of its info
**   ownmod.fullstack([height])
**                        fills the Lua stack until it cannot grow and
**                        returns its height; with this height it calls
**                        fromForeign there (each in a new coroutine)
**   ownmod.stats()       {created, released, twice, wrongdata,
**                        otherthread, live}
**   ownmod.live()        the blocks not yet released (no Lua object)
**   ownmod.touch()       counts its calls: 1 again after a new loading
**   ownmod.peek(k)       element k of the static block
**   ownmod.lowmem()      the result of lowMemory
**   ownmod.many(n, len [, limit])
**                        n vectors of len float64 elements in one call,
**                        each dropped at once, the memory not touched;
**                        with limit, lowMemory whenever so many blocks
**                        live; returns the largest number of live blocks
**   ownmod.withoutmemory(size, f, ...)
**                        pcall(f, ...) while every growing allocation of
**                        Lua to at least size bytes fails, and Lua's memory
**                        is overwritten before it is freed
*/

#include "numlu.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define OWNMOD_EXPORT __declspec(dllexport)
#else
#include <pthread.h>
#define OWNMOD_EXPORT __attribute__((visibility("default")))
#endif

OWNMOD_EXPORT int luaopen_ownmod(lua_State *L);

#define MAXDIM 40               /* above numlu's limit */
#define LIVE 0x6f776e6d6f640001 /* Record.state */
#define DEAD 0x6f776e6d6f640002

typedef struct Record {
  int64_t state;
  void *data;                   /* what fromForeign got */
  void *block;                  /* what malloc returned */
  uintptr_t thread;
  int64_t *dims;                /* shape and strides, for fromForeign */
} Record;

static atomic_llong created, released, twice, wrongData, otherThread;
static atomic_llong touched;
static double staticBlock[16] = {
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
};

static const size_t sizes[] = {1, 1, 1, 2, 2, 4, 4, 8, 4, 8, 8, 16};

static const numlu_CAPI *table(lua_State *L) {
  return (const numlu_CAPI *)lua_touserdata(L, lua_upvalueindex(1));
}

static uintptr_t threadId(void) {
#if defined(_WIN32)
  return (uintptr_t)GetCurrentThreadId();
#else
  return (uintptr_t)pthread_self();
#endif
}

/* The release callback: any thread, no Lua. A record of a block that is
   released twice is freed memory, which ASan and valgrind report; without
   them the state is usually still DEAD. */
static void releaseBlock(void *data, void *ctx) {
  Record *r = (Record *)ctx;
  int k;
  if (r->state != LIVE) {
    atomic_fetch_add(&twice, 1);
    return;
  }
  r->state = DEAD;
  if (r->data != data)
    atomic_fetch_add(&wrongData, 1);
  if (r->thread != threadId())
    atomic_fetch_add(&otherThread, 1);
  for (k = 0; k < 2 * MAXDIM; k++)
    r->dims[k] = -99;
  free(r->dims);
  free(r->block);
  free(r);
  atomic_fetch_add(&released, 1);
}

/* A block of bytes bytes with its record; NULL without memory */
static Record *newBlock(size_t bytes) {
  Record *r = (Record *)malloc(sizeof *r);
  int64_t *dims = (int64_t *)calloc(2 * MAXDIM, sizeof *dims);
  void *block = malloc(bytes);
  if (r == NULL || dims == NULL || block == NULL) {
    free(block);
    free(dims);
    free(r);
    return NULL;
  }
  r->state = LIVE;
  r->data = block;
  r->block = block;
  r->thread = threadId();
  r->dims = dims;
  atomic_fetch_add(&created, 1);
  return r;
}

/* Writes element k of a block with the value k; the address may be
   unaligned */
static void fillElement(char *p, int32_t dtype, int64_t k) {
#define PUT(code, type, value) \
  case code: { \
    type v = (type)(value); \
    memcpy(p, &v, sizeof v); \
    break; \
  }
#define PUTZ(code, type) \
  case code: { \
    type v[2]; \
    v[0] = (type)k; \
    v[1] = (type)-k; \
    memcpy(p, v, sizeof v); \
    break; \
  }
  switch (dtype) {
  PUT(NUMLU_BOOL, uint8_t, k % 3)
  PUT(NUMLU_INT8, int8_t, k)
  PUT(NUMLU_UINT8, uint8_t, k)
  PUT(NUMLU_INT16, int16_t, k)
  PUT(NUMLU_UINT16, uint16_t, k)
  PUT(NUMLU_INT32, int32_t, k)
  PUT(NUMLU_UINT32, uint32_t, k)
  PUT(NUMLU_INT64, int64_t, k)
  PUT(NUMLU_FLOAT32, float, k)
  PUT(NUMLU_FLOAT64, double, k)
  PUTZ(NUMLU_COMPLEX64, float)
  PUTZ(NUMLU_COMPLEX128, double)
  default:
    break;
  }
}

/* ---- Arguments ---------------------------------------------------------- */

static int64_t integerField(lua_State *L, const char *name, int64_t def) {
  int64_t v = def;
  if (lua_getfield(L, 1, name) != LUA_TNIL)
    v = (int64_t)luaL_checkinteger(L, -1);
  lua_pop(L, 1);
  return v;
}

static int booleanField(lua_State *L, const char *name) {
  int v;
  lua_getfield(L, 1, name);
  v = lua_toboolean(L, -1);
  lua_pop(L, 1);
  return v;
}

/* The integers of the list in field name; returns their number */
static int32_t listField(lua_State *L, const char *name, int64_t *out) {
  int32_t k, n = 0;
  if (lua_getfield(L, 1, name) == LUA_TTABLE) {
    n = (int32_t)luaL_len(L, -1);
    luaL_argcheck(L, n <= MAXDIM, 1, "too many axes");
    for (k = 0; k < n; k++) {
      lua_rawgeti(L, -1, (lua_Integer)k + 1);
      out[k] = (int64_t)luaL_checkinteger(L, -1);
      lua_pop(L, 1);
    }
  }
  lua_pop(L, 1);
  return n;
}

/* ---- Functions ---------------------------------------------------------- */

static int l_make(lua_State *L) {
  int64_t shape[MAXDIM], strides[MAXDIM], offset, misalign, n, k;
  int32_t dtype, ndim, nstrides;
  uint32_t flags;
  size_t size;
  int top, noshape, null;
  char *base;
  Record *r;
  luaL_checktype(L, 1, LUA_TTABLE);
  memset(shape, 0, sizeof shape);
  memset(strides, 0, sizeof strides);
  dtype = (int32_t)integerField(L, "dtype", NUMLU_FLOAT64);
  size = dtype >= 0 && dtype <= NUMLU_COMPLEX128 ? sizes[dtype] : 16;
  ndim = listField(L, "shape", shape);
  nstrides = listField(L, "strides", strides);
  luaL_argcheck(L, nstrides == 0 || nstrides == ndim, 1, "strides");
  ndim = (int32_t)integerField(L, "ndim", ndim);
  offset = integerField(L, "offset", 0);
  misalign = integerField(L, "misalign", 0);
  n = integerField(L, "n", 64);
  flags = (uint32_t)integerField(L, "flags", 0);
  noshape = booleanField(L, "noshape");
  null = booleanField(L, "null");
  top = lua_gettop(L);
  if (booleanField(L, "static")) {
    table(L)->fromForeign(L, staticBlock + offset, NUMLU_FLOAT64, ndim,
                          shape, nstrides > 0 ? strides : NULL, flags,
                          NULL, NULL);
  }
  else {
    r = newBlock((size_t)n * size + (size_t)misalign);
    if (r == NULL)
      return luaL_error(L, "ownmod: not enough memory");
    base = (char *)r->block + misalign;
    for (k = 0; k < n; k++)
      fillElement(base + (size_t)k * size, dtype, k + 1);
    r->data = null ? NULL : base + offset * (int64_t)size;
    memcpy(r->dims, shape, sizeof shape);
    memcpy(r->dims + MAXDIM, strides, sizeof strides);
    /* from here on r belongs to numlu, whatever happens */
    table(L)->fromForeign(L, r->data, dtype, ndim,
                          noshape ? NULL : r->dims,
                          nstrides > 0 ? r->dims + MAXDIM : NULL, flags,
                          releaseBlock, r);
  }
  if (lua_gettop(L) != top + 1)
    return luaL_error(L, "ownmod: fromForeign left %d values",
                      lua_gettop(L) - top);
  return 1;
}

static int l_like(lua_State *L) {
  numlu_Info in;
  Record *r;
  l_make(L);                    /* on the stack only: no register of Lua
                                   keeps it */
  in.size = sizeof in;
  if (table(L)->info(L, -1, &in) != NUMLU_OK)
    return luaL_error(L, "ownmod: no info");
  lua_pop(L, 1);
  r = newBlock(64 * sizes[in.dtype]);
  if (r == NULL)
    return luaL_error(L, "ownmod: not enough memory");
  memset(r->block, 0, 64 * sizes[in.dtype]);
  table(L)->fromForeign(L, r->data, in.dtype, in.ndim, in.shape, in.strides,
                        0, releaseBlock, r);
  return 1;
}

/* The first failure of lua_checkstack makes room for the message, so the
   next call succeeds: the first run finds the height, the second one, in
   another coroutine, leaves the failure to fromForeign */
static int l_fullstack(lua_State *L) {
  lua_Integer height = luaL_optinteger(L, 1, 0);
  int64_t n = 1;
  Record *r;
  lua_settop(L, 0);
  while ((height == 0 || lua_gettop(L) < height)
         && lua_checkstack(L, LUA_MINSTACK))
    lua_settop(L, lua_gettop(L) + LUA_MINSTACK / 2);
  if (height == 0) {
    lua_pushinteger(L, lua_gettop(L));
    return 1;
  }
  r = newBlock(sizeof(double));
  if (r == NULL)
    return luaL_error(L, "ownmod: not enough memory");
  table(L)->fromForeign(L, r->data, NUMLU_FLOAT64, 1, &n, NULL, 0,
                        releaseBlock, r);
  return 1;
}

static void setCount(lua_State *L, const char *name, long long v) {
  lua_pushinteger(L, (lua_Integer)v);
  lua_setfield(L, -2, name);
}

static int l_stats(lua_State *L) {
  long long c = atomic_load(&created), r = atomic_load(&released);
  lua_newtable(L);
  setCount(L, "created", c);
  setCount(L, "released", r);
  setCount(L, "twice", atomic_load(&twice));
  setCount(L, "wrongdata", atomic_load(&wrongData));
  setCount(L, "otherthread", atomic_load(&otherThread));
  setCount(L, "live", c - r);
  return 1;
}

static long long live(void) {
  return atomic_load(&created) - atomic_load(&released);
}

static int l_live(lua_State *L) {
  lua_pushinteger(L, (lua_Integer)live());
  return 1;
}

static int l_touch(lua_State *L) {
  lua_pushinteger(L, (lua_Integer)atomic_fetch_add(&touched, 1) + 1);
  return 1;
}

static int l_peek(lua_State *L) {
  lua_Integer k = luaL_checkinteger(L, 1);
  luaL_argcheck(L, k >= 1 && k <= 16, 1, "index");
  lua_pushnumber(L, staticBlock[k - 1]);
  return 1;
}

static int l_lowmem(lua_State *L) {
  lua_pushinteger(L, table(L)->lowMemory(L));
  return 1;
}

static int l_many(lua_State *L) {
  int64_t len = (int64_t)luaL_checkinteger(L, 2);
  lua_Integer k, n = luaL_checkinteger(L, 1);
  lua_Integer limit = luaL_optinteger(L, 3, 0);
  long long most = 0;
  for (k = 0; k < n; k++) {
    Record *r;
    if (limit > 0 && live() >= limit)
      table(L)->lowMemory(L);
    r = newBlock((size_t)len * sizeof(double));
    if (r == NULL)
      return luaL_error(L, "ownmod: not enough memory");
    r->dims[0] = len;
    table(L)->fromForeign(L, r->data, NUMLU_FLOAT64, 1, r->dims, NULL, 0,
                          releaseBlock, r);
    lua_pop(L, 1);
    if (live() > most)
      most = live();
  }
  lua_pushinteger(L, (lua_Integer)most);
  return 1;
}

typedef struct Allocator {
  lua_Alloc f;
  void *ud;
  size_t size;
} Allocator;

static void *failGrowth(void *ud, void *p, size_t osize, size_t nsize) {
  Allocator *a = (Allocator *)ud;
  if (nsize > (p == NULL ? 0 : osize) && nsize >= a->size)
    return NULL;
  if (nsize == 0 && p != NULL)
    memset(p, 0x5a, osize);
  return a->f(a->ud, p, osize, nsize);
}

static int l_withoutmemory(lua_State *L) {
  Allocator a;
  int status;
  a.size = (size_t)luaL_checkinteger(L, 1);
  luaL_checkany(L, 2);
  a.f = lua_getallocf(L, &a.ud);
  lua_setallocf(L, failGrowth, &a);
  status = lua_pcall(L, lua_gettop(L) - 2, LUA_MULTRET, 0);
  lua_setallocf(L, a.f, a.ud);
  lua_pushboolean(L, status == LUA_OK);
  lua_replace(L, 1);            /* the size */
  return lua_gettop(L);
}

static const luaL_Reg funcs[] = {
  {"fullstack", l_fullstack}, {"like", l_like}, {"live", l_live},
  {"lowmem", l_lowmem}, {"make", l_make}, {"many", l_many},
  {"peek", l_peek}, {"stats", l_stats}, {"touch", l_touch},
  {"withoutmemory", l_withoutmemory},
  {NULL, NULL}
};

OWNMOD_EXPORT int luaopen_ownmod(lua_State *L) {
  const numlu_CAPI *api = numlu_import(L);
  luaL_newlibtable(L, funcs);
  lua_pushlightuserdata(L, (void *)api);
  luaL_setfuncs(L, funcs, 1);
  return 1;
}
