/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** fowner - the foreign module of val-foreign and val-lanes (tasks
** val-foreign and val-port; design section 4, #56, #269). It stands in for
** a module such as luadaqmx that hands its own memory to numlu without a
** copy: it does not link against numlu, fetches the C API with
** numlu_import and creates arrays with fromForeign. Its memory comes from
** its own malloc (its own C runtime with /MT) and goes back through its
** release callback. It is not pinned by itself (no numlu::module, no
** -z nodelete), so that closing the last Lua state that loaded it unloads
** it, unless numlu pinned it.
**
** Each block gets a record as the context of the callback: the expected
** data pointer, the block, a sequence number and the creating thread.
** The callback checks them and counts: released, released twice (by
** sequence number), wrong data pointer, released in another thread.
** The counters are static: after the module was unloaded and loaded again
** they start from 0, which the runner uses as a second sign of unloading.
**
** Lua API:
**   fowner.make{dtype = "float64", shape = {n, ...}, strides = {...},
**               offset = 0, misalign = 0, n = ..., ro = false,
**               static = false, fill = true}
**       allocates a block of n elements (default: the elements the shape
**       and strides reach plus offset), fills element k of the block with
**       k (bool: k % 3, so bytes 0, 1 and 2; complex: k - k i) and passes
**       data = block + misalign bytes + offset elements; strides in bytes
**       (nil: column-major contiguous); static = true uses the static
**       block of 16 float64 (1, 2, ..., 16) with release == NULL
**   fowner.stats()   {created, released, twice, wrongdata, otherthread,
**                    live, instance} (instance: address of a static
**                    variable, to tell a reloaded image)
**   fowner.sum(A)    sum of a float64 array through the entry info
**   fowner.lowmem()  API->lowMemory(L)
**   fowner.live()    blocks created and not yet released (no table)
**   fowner.peek()    the first element of the static block
**   fowner.bench(n)  n arrays of 8 float64 elements from fromForeign,
**                    each dropped at once
**   fowner.raw(code) fromForeign with arguments the C API rejects:
**                    "dtype", "ndim", "nullshape"
**   fowner.exitreport()
**                    prints "fowner at exit: created c, released r, twice
**                    t" to stderr when the process ends, after lua.c has
**                    closed the main state
*/

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

#include "lua.h"
#include "lauxlib.h"

#include "numlu.h"

#if defined(_WIN32)
#define FOWNER_EXPORT __declspec(dllexport)
#else
#define FOWNER_EXPORT __attribute__((visibility("default")))
#endif

#if defined(__GNUC__) || defined(__clang__)
#define FOWNER_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define FOWNER_NOINLINE __declspec(noinline)
#else
#define FOWNER_NOINLINE
#endif

#define FOWNER_MAGIC 0x666f726569676e31ull
#define FOWNER_SEQMAX (1 << 20)

typedef struct Record {
  uint64_t magic;
  void *data;                   /* what fromForeign got */
  void *block;                  /* what malloc returned */
  int64_t seq;
  uintptr_t thread;
} Record;

/* set by every luaopen_fowner, possibly in several lanes at once */
static _Atomic(const numlu_CAPI *) capi;
#define API (atomic_load(&capi))
static atomic_llong created, released, twice, wrongData, otherThread;
static unsigned char seen[FOWNER_SEQMAX];       /* 1 live, 2 released */
static double staticBlock[16] = {
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
};

static const struct {
  const char *name;
  int32_t code;
  int size;
} dtypes[] = {
  {"bool", NUMLU_BOOL, 1}, {"int8", NUMLU_INT8, 1}, {"uint8", NUMLU_UINT8, 1},
  {"int16", NUMLU_INT16, 2}, {"uint16", NUMLU_UINT16, 2},
  {"int32", NUMLU_INT32, 4}, {"uint32", NUMLU_UINT32, 4},
  {"int64", NUMLU_INT64, 8}, {"float32", NUMLU_FLOAT32, 4},
  {"float64", NUMLU_FLOAT64, 8}, {"complex64", NUMLU_COMPLEX64, 8},
  {"complex128", NUMLU_COMPLEX128, 16}, {NULL, 0, 0}
};

static uintptr_t threadId(void) {
#if defined(_WIN32)
  return (uintptr_t)GetCurrentThreadId();
#else
  return (uintptr_t)pthread_self();
#endif
}

/* The release callback: any thread, no Lua */
static void releaseBlock(void *data, void *ctx) {
  Record *r = (Record *)ctx;
  if (r == NULL || r->magic != FOWNER_MAGIC) {
    atomic_fetch_add(&twice, 1);
    return;
  }
  if (r->data != data)
    atomic_fetch_add(&wrongData, 1);
  if (r->thread != threadId())
    atomic_fetch_add(&otherThread, 1);
  if (r->seq < FOWNER_SEQMAX) {
    if (seen[r->seq] != 1)
      atomic_fetch_add(&twice, 1);
    seen[r->seq] = 2;
  }
  atomic_fetch_add(&released, 1);
  r->magic = 0;
  free(r->block);
  free(r);
}

/* Writes element k of the block as dtype (unaligned blocks: memcpy) */
static void fillElement(char *p, int32_t dtype, int64_t k) {
  union {
    int8_t i8; uint8_t u8; int16_t i16; uint16_t u16; int32_t i32;
    uint32_t u32; int64_t i64; float f32; double f64; float c64[2];
    double c128[2];
  } v;
  size_t size = 0;
  switch (dtype) {
  case NUMLU_BOOL: v.u8 = (uint8_t)(k % 3); size = 1; break;
  case NUMLU_INT8: v.i8 = (int8_t)k; size = 1; break;
  case NUMLU_UINT8: v.u8 = (uint8_t)k; size = 1; break;
  case NUMLU_INT16: v.i16 = (int16_t)k; size = 2; break;
  case NUMLU_UINT16: v.u16 = (uint16_t)k; size = 2; break;
  case NUMLU_INT32: v.i32 = (int32_t)k; size = 4; break;
  case NUMLU_UINT32: v.u32 = (uint32_t)k; size = 4; break;
  case NUMLU_INT64: v.i64 = k; size = 8; break;
  case NUMLU_FLOAT32: v.f32 = (float)k; size = 4; break;
  case NUMLU_FLOAT64: v.f64 = (double)k; size = 8; break;
  case NUMLU_COMPLEX64:
    v.c64[0] = (float)k;
    v.c64[1] = -(float)k;
    size = 8;
    break;
  default:
    v.c128[0] = (double)k;
    v.c128[1] = -(double)k;
    size = 16;
    break;
  }
  memcpy(p, &v, size);
}

static int64_t optInt(lua_State *L, const char *name, int64_t def) {
  int64_t v;
  lua_getfield(L, 1, name);
  v = lua_isnil(L, -1) ? def : (int64_t)luaL_checkinteger(L, -1);
  lua_pop(L, 1);
  return v;
}

static int optBool(lua_State *L, const char *name) {
  int v;
  lua_getfield(L, 1, name);
  v = lua_toboolean(L, -1);
  lua_pop(L, 1);
  return v;
}

/* Reads a table of up to 4 integers from field name; returns the count */
static int32_t optInts(lua_State *L, const char *name, int64_t *out) {
  int32_t n = 0;
  lua_getfield(L, 1, name);
  if (lua_istable(L, -1)) {
    n = (int32_t)luaL_len(L, -1);
    luaL_argcheck(L, n <= 4, 1, "at most 4 axes");
    for (int32_t d = 0; d < n; d++) {
      lua_rawgeti(L, -1, d + 1);
      out[d] = (int64_t)luaL_checkinteger(L, -1);
      lua_pop(L, 1);
    }
  }
  lua_pop(L, 1);
  return n;
}

static int l_make(lua_State *L) {
  int64_t shape[4], strides[4], offset, misalign, n, need = 0, k;
  int32_t ndim, nstrides, dtype = -1, d;
  int size = 0, ro, isStatic, fill;
  const char *name;
  char *block = NULL, *base, *data;
  Record *r = NULL;
  luaL_checktype(L, 1, LUA_TTABLE);
  lua_getfield(L, 1, "dtype");
  name = luaL_optstring(L, -1, "float64");
  for (k = 0; dtypes[k].name != NULL; k++)
    if (strcmp(dtypes[k].name, name) == 0) {
      dtype = dtypes[k].code;
      size = dtypes[k].size;
    }
  lua_pop(L, 1);
  luaL_argcheck(L, dtype >= 0, 1, "unknown dtype");
  ndim = optInts(L, "shape", shape);
  nstrides = optInts(L, "strides", strides);
  luaL_argcheck(L, ndim >= 1, 1, "shape needed");
  luaL_argcheck(L, nstrides == 0 || nstrides == ndim, 1,
                "one stride per axis");
  offset = optInt(L, "offset", 0);
  misalign = optInt(L, "misalign", 0);
  ro = optBool(L, "ro");
  isStatic = optBool(L, "static");
  lua_getfield(L, 1, "fill");
  fill = lua_isnil(L, -1) || lua_toboolean(L, -1);
  lua_pop(L, 1);
  /* elements of the block the view reaches from element offset */
  for (d = 0, k = 1; d < ndim; d++) {
    int64_t step = nstrides ? strides[d] / size : k;
    if (shape[d] > 0 && step > 0)
      need += (shape[d] - 1) * step;
    k *= shape[d];
  }
  n = optInt(L, "n", offset + need + 1);
  if (isStatic) {
    data = (char *)staticBlock + misalign + offset * size;
  }
  else {
    block = (char *)malloc((size_t)(n * size + misalign));
    r = (Record *)malloc(sizeof *r);
    if (block == NULL || r == NULL) {
      free(block);
      free(r);
      return luaL_error(L, "fowner.make: not enough memory");
    }
    base = block + misalign;
    if (fill)
      for (k = 0; k < n; k++)
        fillElement(base + k * size, dtype, k + 1);
    data = base + offset * size;
    r->magic = FOWNER_MAGIC;
    r->data = data;
    r->block = block;
    r->seq = atomic_fetch_add(&created, 1);
    r->thread = threadId();
    if (r->seq < FOWNER_SEQMAX)
      seen[r->seq] = 1;
  }
  /* raises after calling releaseBlock if numlu rejects the arguments */
  API->fromForeign(L, data, dtype, ndim, shape, nstrides ? strides : NULL,
                   ro ? NUMLU_READONLY : 0u, isStatic ? NULL : releaseBlock,
                   r);
  return 1;
}

static int l_raw(lua_State *L) {
  const char *what = luaL_checkstring(L, 1);
  int64_t shape[1] = {4};
  char *block = (char *)malloc(64);
  Record *r = (Record *)malloc(sizeof *r);
  if (block == NULL || r == NULL) {
    free(block);
    free(r);
    return luaL_error(L, "fowner.raw: not enough memory");
  }
  r->magic = FOWNER_MAGIC;
  r->data = block;
  r->block = block;
  r->seq = atomic_fetch_add(&created, 1);
  r->thread = threadId();
  if (r->seq < FOWNER_SEQMAX)
    seen[r->seq] = 1;
  if (strcmp(what, "dtype") == 0)
    API->fromForeign(L, block, 99, 1, shape, NULL, 0u, releaseBlock, r);
  else if (strcmp(what, "ndim") == 0)
    API->fromForeign(L, block, NUMLU_FLOAT64, 0, shape, NULL, 0u,
                     releaseBlock, r);
  else
    API->fromForeign(L, block, NUMLU_FLOAT64, 1, NULL, NULL, 0u,
                     releaseBlock, r);
  return 1;
}

static int l_stats(lua_State *L) {
  long long c = atomic_load(&created), rel = atomic_load(&released);
  lua_createtable(L, 0, 7);
  lua_pushinteger(L, c);
  lua_setfield(L, -2, "created");
  lua_pushinteger(L, rel);
  lua_setfield(L, -2, "released");
  lua_pushinteger(L, atomic_load(&twice));
  lua_setfield(L, -2, "twice");
  lua_pushinteger(L, atomic_load(&wrongData));
  lua_setfield(L, -2, "wrongdata");
  lua_pushinteger(L, atomic_load(&otherThread));
  lua_setfield(L, -2, "otherthread");
  lua_pushinteger(L, c - rel);
  lua_setfield(L, -2, "live");
  lua_pushfstring(L, "%p", (void *)&created);
  lua_setfield(L, -2, "instance");
  return 1;
}

static int l_sum(lua_State *L) {
  numlu_Info info;
  double s = 0.0;
  int64_t k, n = 1;
  int32_t d;
  info.size = sizeof info;
  if (API->info(L, 1, &info) != NUMLU_OK || info.dtype != NUMLU_FLOAT64)
    return luaL_argerror(L, 1, "float64 array expected");
  for (d = 0; d < info.ndim; d++)
    n *= info.shape[d];
  /* no allocation while the pointers are in use (catalog section 18) */
  for (k = 0; k < n; k++) {
    const char *p = (const char *)info.data;
    int64_t rest = k;
    for (d = 0; d < info.ndim; d++) {
      p += (rest % info.shape[d]) * info.strides[d];
      rest /= info.shape[d];
    }
    s += *(const double *)p;
  }
  lua_pushnumber(L, s);
  return 1;
}

static int l_live(lua_State *L) {
  lua_pushinteger(L, atomic_load(&created) - atomic_load(&released));
  return 1;
}

static int l_peek(lua_State *L) {
  lua_pushnumber(L, staticBlock[0]);
  return 1;
}

static int l_lowmem(lua_State *L) {
  lua_pushinteger(L, API->lowMemory(L));
  return 1;
}

static int l_bench(lua_State *L) {
  lua_Integer i, n = luaL_checkinteger(L, 1);
  int64_t shape[1] = {8};
  for (i = 0; i < n; i++) {
    char *block = (char *)malloc(64);
    Record *r = (Record *)malloc(sizeof *r);
    if (block == NULL || r == NULL) {
      free(block);
      free(r);
      return luaL_error(L, "fowner.bench: not enough memory");
    }
    r->magic = FOWNER_MAGIC;
    r->data = block;
    r->block = block;
    r->seq = FOWNER_SEQMAX;     /* not tracked */
    r->thread = threadId();
    atomic_fetch_add(&created, 1);
    API->fromForeign(L, block, NUMLU_FLOAT64, 1, shape, NULL, 0u,
                     releaseBlock, r);
    lua_pop(L, 1);
  }
  return 0;
}

/* The module may be unloaded before the end of the process (Linux runs
   its atexit functions then), so the scripts that call this keep it
   pinned through an array whose release callback lies here */
static void exitReport(void) {
  fprintf(stderr, "fowner at exit: created %lld, released %lld, twice "
          "%lld\n", atomic_load(&created), atomic_load(&released),
          atomic_load(&twice));
  fflush(stderr);
}

static int l_exitreport(lua_State *L) {
  if (atexit(exitReport) != 0)
    return luaL_error(L, "fowner.exitreport: atexit failed");
  return 0;
}

static const luaL_Reg functions[] = {
  {"make", l_make}, {"raw", l_raw}, {"stats", l_stats}, {"sum", l_sum},
  {"lowmem", l_lowmem}, {"live", l_live},
  {"peek", l_peek}, {"bench", l_bench}, {"exitreport", l_exitreport},
  {NULL, NULL}
};

static FOWNER_NOINLINE int openFowner(lua_State *L) {
  atomic_store(&capi, numlu_import(L));
  luaL_newlib(L, functions);
  return 1;
}

FOWNER_EXPORT int luaopen_fowner(lua_State *L) {
  return openFowner(L);
}
