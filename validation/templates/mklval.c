/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** mklval: the Lua module of the val-mkl-link prototype (PLAN.md
** val-mkl-link; design sections 2, 6 and 14). It is linked as numlu.dll
** will be: this binding file and valimage.c on numlu::layer_binding
** and numlu::module, the MKL calls in the static library mklval_backend
** on numlu::layer_backend, MKL statically, ILP64 and sequential, the C
** runtime statically (/MT). luaopen_mklval does what luaopen_numlu will
** do with MKL: mkl_set_xerbla and nothing else.
**
** Lua API:
**   mklval.check(name)      true|false, message; name is "gemm", "gesv",
**                           "ilp64" (own xerbla, 64-bit MKL_INT),
**                           "vmdExp", "dfti" or "vsl"; "vsl" also
**                           returns the first four 64-bit words as a
**                           string of 16-digit hex numbers
**   mklval.gemm(n)          dgemm of two n x n matrices, returns seconds
**   mklval.call(op)         runs one small MKL call without a check:
**                           "gemm", "gesv", "vmdExp", "dfti" (create,
**                           commit, transform, free), "vsl" (stream and
**                           four numbers) and the service calls of
**                           mklval_backend.c; error for an unknown op
**   mklval.cbwrafter(op)    runs MKL call op as call(op), then
**                           mkl_cbwr_set(MKL_CBWR_COMPATIBLE); returns
**                           its status (0: success)
**   mklval.cbwrget()        mkl_cbwr_get(MKL_CBWR_ALL)
**   mklval.maxthreads()     mkl_get_max_threads()
**   mklval.memstat()        bytes, buffers of mkl_mem_stat
**   mklval.info()           {intsize, headerversion, versionstring}
**   mklval.imports()        array of the libraries the module imports
**   mklval.exports()        array of the symbols the module exports
**   mklval.clock()          monotonic clock in seconds
*/

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "lua.h"
#include "lauxlib.h"

#include "mklval_backend.h"
#include "valimage.h"

#if defined(_WIN32)
#define MKLVAL_EXPORT __declspec(dllexport)
#else
#define MKLVAL_EXPORT __attribute__((visibility("default")))
#endif

static int l_check(lua_State *L) {
  static const char *const names[] = {"gemm", "gesv", "ilp64", "vmdExp",
                                      "dfti", "vsl", NULL};
  int which = luaL_checkoption(L, 1, NULL, names);
  char msg[512];
  uint64_t w[4];
  int bad = 1;
  msg[0] = '\0';
  switch (which) {
  case 0: bad = mvbGemm(msg, sizeof msg); break;
  case 1: bad = mvbGesv(msg, sizeof msg); break;
  case 2: bad = mvbIlp64(msg, sizeof msg); break;
  case 3: bad = mvbExp(msg, sizeof msg); break;
  case 4: bad = mvbFft(msg, sizeof msg); break;
  default: bad = mvbVsl(w, msg, sizeof msg); break;
  }
  lua_pushboolean(L, !bad);
  lua_pushstring(L, msg);
  if (which == 5) {
    char hex[80];
    snprintf(hex, sizeof hex, "%016" PRIx64 " %016" PRIx64 " %016" PRIx64
             " %016" PRIx64, w[0], w[1], w[2], w[3]);
    lua_pushstring(L, hex);
    return 3;
  }
  return 2;
}

static int l_gemm(lua_State *L) {
  lua_Integer n = luaL_checkinteger(L, 1);
  double t0;
  luaL_argcheck(L, n >= 1 && n <= 20000, 1, "n out of range");
  t0 = viClock();
  mvbGemmRun((int64_t)n);
  lua_pushnumber(L, viClock() - t0);
  return 1;
}

static int l_call(lua_State *L) {
  const char *op = luaL_checkstring(L, 1);
  if (mvbCall(op) != 0)
    return luaL_argerror(L, 1, "unknown MKL call");
  return 0;
}

static int l_cbwrafter(lua_State *L) {
  lua_pushinteger(L, mvbCbwrAfter(luaL_checkstring(L, 1)));
  return 1;
}

static int l_cbwrget(lua_State *L) {
  lua_pushinteger(L, mvbCbwrGet());
  return 1;
}

static int l_maxthreads(lua_State *L) {
  lua_pushinteger(L, mvbMaxThreads());
  return 1;
}

static int l_memstat(lua_State *L) {
  int buffers = 0;
  int64_t bytes = mvbMemStat(&buffers);
  lua_pushinteger(L, (lua_Integer)bytes);
  lua_pushinteger(L, buffers);
  return 2;
}

static int l_info(lua_State *L) {
  char buf[256];
  lua_createtable(L, 0, 3);
  lua_pushinteger(L, mvbIntSize());
  lua_setfield(L, -2, "intsize");
  mvbHeaderVersion(buf, sizeof buf);
  lua_pushstring(L, buf);
  lua_setfield(L, -2, "headerversion");
  mvbVersionString(buf, sizeof buf);
  lua_pushstring(L, buf);
  lua_setfield(L, -2, "versionstring");
  return 1;
}

typedef struct Collect {
  lua_State *L;
  lua_Integer n;
} Collect;

static void collect(const char *name, void *ud) {
  Collect *c = (Collect *)ud;
  lua_pushstring(c->L, name);
  lua_rawseti(c->L, -2, ++c->n);
}

/* An object inside this module; its address finds the image */
static const char imageAnchor = 0;

static int pushList(lua_State *L, int (*walk)(const void *, viNameFn,
                                           void *)) {
  Collect c;
  c.L = L;
  c.n = 0;
  lua_newtable(L);
  if (walk(&imageAnchor, collect, &c) < 0)
    return luaL_error(L, "mklval: the module image was not found");
  return 1;
}

static int l_imports(lua_State *L) {
  return pushList(L, viImports);
}

static int l_exports(lua_State *L) {
  return pushList(L, viExports);
}

static int l_clock(lua_State *L) {
  lua_pushnumber(L, viClock());
  return 1;
}

static const luaL_Reg moduleFuncs[] = {
  {"check", l_check},
  {"gemm", l_gemm},
  {"call", l_call},
  {"cbwrafter", l_cbwrafter},
  {"cbwrget", l_cbwrget},
  {"maxthreads", l_maxthreads},
  {"memstat", l_memstat},
  {"info", l_info},
  {"imports", l_imports},
  {"exports", l_exports},
  {"clock", l_clock},
  {NULL, NULL}
};

MKLVAL_EXPORT int luaopen_mklval(lua_State *L) {
  mvbInit();
  luaL_newlib(L, moduleFuncs);
  return 1;
}
