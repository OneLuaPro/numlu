/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** subval: the val-submodule prototype (PLAN.md, phase 0). One module
** file holds the core and two submodules, as numlu.dll will (design
** section 4, #58): luaopen_subval, luaopen_subval_linalg and
** luaopen_subval_fft. require finds a submodule through the "all-in-one"
** searcher of Lua (searcher_Croot): for "subval.linalg" it loads the file
** of "subval" from the C path and calls luaopen_subval_linalg in it.
**
** - luaopen_subval creates the per-state record, the array metatable and
**   the module table, stores the table in package.loaded["subval"] and
**   then builds every submodule table at once, storing each in
**   package.loaded["subval.<sub>"] and in the field subval.<sub> (#58).
** - luaopen_subval_<sub> opens the core first (luaL_requiref, which does
**   nothing if it is already loaded) and returns the table the core
**   built. So require "subval.linalg" works without a prior
**   require "subval", and both ways give the same table.
** - State: process-wide counters (C statics, one copy per loaded image)
**   and a per-state record in the registry that the core creates and
**   every submodule function reads through the same key.
** - The array: a header userdata on a reference-counted buffer outside
**   Lua with __lanesclone, as rbuf, so that lanes can pass it.
** - The module pins itself (Windows: GetModuleHandleExW with PIN, Linux:
**   -z nodelete from numlu::module), as numlu does (design section 6).
**
** Lua API:
**   subval.new(n)            array of n float64 elements 1, 2, ..., n
**   subval.isarray(x)
**   subval.setoption(v)      per-state value; returns the previous one
**   subval.option()          the per-state value
**   subval.info()            {image, path, core_opens, sub_opens,
**                            state_records, state_core_opens, live}
**   subval.images(s)         paths of the loaded images whose path
**                            contains s
**   subval.exports()         the symbols this module exports
**   subval.__array_mt        the metatable (lanes looks it up by name)
**   A:sum(), #A
**   subval.linalg.dot(a, b)  sum of the products
**   subval.linalg.scale(a, s)
**                            a new array s * a, made in the submodule
**   subval.linalg.option()   the per-state value set through the core
**   subval.linalg.info       the same C function as subval.info
**   subval.fft.size(a)       #a, a function of a second submodule
*/

#if defined(__linux__)
#define _GNU_SOURCE             /* dladdr, dl_iterate_phdr */
#endif

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>              /* K32EnumProcessModules (kernel32) */
#else
#include <dlfcn.h>
#include <link.h>
#endif

#include "lua.h"
#include "lauxlib.h"

#include "mklval_image.h"

#if defined(_WIN32)
#define SUBVAL_EXPORT __declspec(dllexport)
#else
#define SUBVAL_EXPORT __attribute__((visibility("default")))
#endif

/* icx with /Qax (-ax) builds processor-specific copies of a function
   whose loops it vectorizes and exports them with the function:
   luaopen_subval.A, .V and .a beside luaopen_subval. So every exported
   function only calls a static one that the compiler must not inline
   into it (G59, design #223). */
#if defined(__GNUC__) || defined(__clang__)
#define SUBVAL_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define SUBVAL_NOINLINE __declspec(noinline)
#else
#define SUBVAL_NOINLINE
#endif

#define SUBVAL_MT "subval.array"
#define SUBVAL_PATHMAX 1024

typedef struct sv_Buffer {
  atomic_llong refs;
  int64_t n;
  double *data;
} sv_Buffer;

typedef struct sv_Array {
  sv_Buffer *buf;               /* NULL after __gc */
} sv_Array;

/* Per Lua state, created by luaopen_subval */
typedef struct sv_State {
  lua_Integer option;
  lua_Integer coreOpens;        /* calls of luaopen_subval in this state */
} sv_State;

/* Process-wide: one copy per loaded image of this module */
static atomic_llong liveBuffers;
static atomic_llong coreOpens, subOpens, stateRecords;
static atomic_flag onceFlag = ATOMIC_FLAG_INIT;
static const char stateKey = 0;  /* registry key; its address pins below */

static void initOnce(void) {
  if (atomic_flag_test_and_set(&onceFlag))
    return;
#if defined(_WIN32)
  {
    HMODULE self;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                       | GET_MODULE_HANDLE_EX_FLAG_PIN,
                       (LPCWSTR)(const void *)&stateKey, &self);
  }
#endif
}

/* The record of the calling state; raises if the core is not open */
static sv_State *getState(lua_State *L) {
  sv_State *s;
  lua_rawgetp(L, LUA_REGISTRYINDEX, &stateKey);
  s = (sv_State *)lua_touserdata(L, -1);
  lua_pop(L, 1);
  if (s == NULL)
    luaL_error(L, "subval: the core is not open in this state");
  return s;
}

/* ---- arrays ---------------------------------------------------------- */

static sv_Array *checkArray(lua_State *L, int idx) {
  sv_Array *a = (sv_Array *)luaL_checkudata(L, idx, SUBVAL_MT);
  luaL_argcheck(L, a->buf != NULL, idx, "array without a buffer");
  return a;
}

static void release(sv_Buffer *b) {
  if (b != NULL && atomic_fetch_sub(&b->refs, 1) == 1) {
    free(b->data);
    free(b);
    atomic_fetch_sub(&liveBuffers, 1);
  }
}

/* Pushes a new array of n elements, uninitialized */
static sv_Array *newArray(lua_State *L, lua_Integer n) {
  sv_Array *a = (sv_Array *)lua_newuserdatauv(L, sizeof *a, 0);
  sv_Buffer *b;
  a->buf = NULL;
  luaL_setmetatable(L, SUBVAL_MT);
  b = (sv_Buffer *)malloc(sizeof *b);
  if (b == NULL)
    luaL_error(L, "subval: not enough memory");
  b->data = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
  if (b->data == NULL) {
    free(b);
    luaL_error(L, "subval: not enough memory");
  }
  atomic_init(&b->refs, 1);
  b->n = (int64_t)n;
  a->buf = b;
  atomic_fetch_add(&liveBuffers, 1);
  return a;
}

static int l_new(lua_State *L) {
  lua_Integer n = luaL_checkinteger(L, 1);
  sv_Array *a;
  int64_t i;
  luaL_argcheck(L, n >= 0 && n <= ((lua_Integer)1 << 40), 1,
                "length out of range");
  a = newArray(L, n);
  for (i = 0; i < a->buf->n; i++)
    a->buf->data[i] = (double)(i + 1);
  return 1;
}

static int l_isarray(lua_State *L) {
  lua_pushboolean(L, luaL_testudata(L, 1, SUBVAL_MT) != NULL);
  return 1;
}

static int l_sum(lua_State *L) {
  sv_Array *a = checkArray(L, 1);
  double s = 0.0;
  int64_t i;
  for (i = 0; i < a->buf->n; i++)
    s += a->buf->data[i];
  lua_pushnumber(L, s);
  return 1;
}

static int l_len(lua_State *L) {
  lua_pushinteger(L, (lua_Integer)checkArray(L, 1)->buf->n);
  return 1;
}

static int l_gc(lua_State *L) {
  sv_Array *a = (sv_Array *)lua_touserdata(L, 1);
  if (a != NULL) {
    release(a->buf);
    a->buf = NULL;
  }
  return 0;
}

/* lanes: the copy shares the buffer */
static int l_lanesclone(lua_State *L) {
  sv_Array *to, *from;
  if (lua_gettop(L) == 0) {
    lua_pushinteger(L, (lua_Integer)sizeof(sv_Array));
    return 1;
  }
  to = (sv_Array *)lua_touserdata(L, 1);
  from = (sv_Array *)lua_touserdata(L, 2);
  to->buf = from->buf;
  if (to->buf != NULL)
    atomic_fetch_add(&to->buf->refs, 1);
  return 0;
}

/* ---- per-state option ------------------------------------------------ */

static int l_setoption(lua_State *L) {
  sv_State *s = getState(L);
  lua_Integer v = luaL_checkinteger(L, 1);
  lua_pushinteger(L, s->option);
  s->option = v;
  return 1;
}

static int l_option(lua_State *L) {
  lua_pushinteger(L, getState(L)->option);
  return 1;
}

/* ---- image ----------------------------------------------------------- */

/* Base address and file of the image that holds this code */
static void selfImage(const void **base, char *path, size_t size) {
  path[0] = '\0';
  *base = NULL;
#if defined(_WIN32)
  {
    HMODULE h = NULL;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                           | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCWSTR)(const void *)&stateKey, &h)) {
      *base = (const void *)h;
      if (GetModuleFileNameA(h, path, (DWORD)size) == 0)
        path[0] = '\0';
    }
  }
#else
  {
    Dl_info info;
    if (dladdr((const void *)&stateKey, &info) != 0) {
      *base = info.dli_fbase;
      if (info.dli_fname != NULL)
        snprintf(path, size, "%s", info.dli_fname);
    }
  }
#endif
}

static int l_info(lua_State *L) {
  const void *base;
  char path[SUBVAL_PATHMAX];
  sv_State *s;
  selfImage(&base, path, sizeof path);
  lua_rawgetp(L, LUA_REGISTRYINDEX, &stateKey);
  s = (sv_State *)lua_touserdata(L, -1);
  lua_pop(L, 1);
  lua_createtable(L, 0, 7);
  lua_pushfstring(L, "%p", base);
  lua_setfield(L, -2, "image");
  lua_pushstring(L, path);
  lua_setfield(L, -2, "path");
  lua_pushinteger(L, (lua_Integer)atomic_load(&coreOpens));
  lua_setfield(L, -2, "core_opens");
  lua_pushinteger(L, (lua_Integer)atomic_load(&subOpens));
  lua_setfield(L, -2, "sub_opens");
  lua_pushinteger(L, (lua_Integer)atomic_load(&stateRecords));
  lua_setfield(L, -2, "state_records");
  lua_pushinteger(L, s != NULL ? s->coreOpens : 0);
  lua_setfield(L, -2, "state_core_opens");
  lua_pushinteger(L, (lua_Integer)atomic_load(&liveBuffers));
  lua_setfield(L, -2, "live");
  return 1;
}

typedef struct Collect {
  lua_State *L;
  const char *part;
  lua_Integer n;
} Collect;

static void collect(const char *name, void *ud) {
  Collect *c = (Collect *)ud;
  if (strstr(name, c->part) != NULL) {
    lua_pushstring(c->L, name);
    lua_rawseti(c->L, -2, ++c->n);
  }
}

#if defined(_WIN32)
static void eachImage(Collect *c) {
  HMODULE mods[1024];
  DWORD bytes = 0, i;
  char path[SUBVAL_PATHMAX];
  if (!K32EnumProcessModules(GetCurrentProcess(), mods, sizeof mods,
                             &bytes))
    return;
  if (bytes > sizeof mods)
    bytes = sizeof mods;
  for (i = 0; i < bytes / sizeof mods[0]; i++)
    if (GetModuleFileNameA(mods[i], path, sizeof path) != 0)
      collect(path, c);
}
#else
static int phdrName(struct dl_phdr_info *info, size_t size, void *ud) {
  (void)size;
  if (info->dlpi_name != NULL && info->dlpi_name[0] != '\0')
    collect(info->dlpi_name, ud);
  return 0;
}

static void eachImage(Collect *c) {
  dl_iterate_phdr(phdrName, c);
}
#endif

static int l_images(lua_State *L) {
  Collect c;
  c.L = L;
  c.part = luaL_checkstring(L, 1);
  c.n = 0;
  lua_newtable(L);
  eachImage(&c);
  return 1;
}

static void collectAll(const char *name, void *ud) {
  Collect *c = (Collect *)ud;
  lua_pushstring(c->L, name);
  lua_rawseti(c->L, -2, ++c->n);
}

static int l_exports(lua_State *L) {
  Collect c;
  c.L = L;
  c.part = "";
  c.n = 0;
  lua_newtable(L);
  if (mvImageExports(collectAll, &c) < 0)
    return luaL_error(L, "subval: the module image was not found");
  return 1;
}

/* ---- submodule functions --------------------------------------------- */

static int l_dot(lua_State *L) {
  sv_Array *a = checkArray(L, 1), *b = checkArray(L, 2);
  double s = 0.0;
  int64_t i;
  luaL_argcheck(L, a->buf->n == b->buf->n, 2, "lengths differ");
  for (i = 0; i < a->buf->n; i++)
    s += a->buf->data[i] * b->buf->data[i];
  lua_pushnumber(L, s);
  return 1;
}

static int l_scale(lua_State *L) {
  sv_Array *a = checkArray(L, 1);
  double f = luaL_checknumber(L, 2);
  sv_Array *r = newArray(L, (lua_Integer)a->buf->n);
  int64_t i;
  for (i = 0; i < a->buf->n; i++)
    r->buf->data[i] = f * a->buf->data[i];
  return 1;
}

static int l_size(lua_State *L) {
  lua_pushinteger(L, (lua_Integer)checkArray(L, 1)->buf->n);
  return 1;
}

/* ---- tables ---------------------------------------------------------- */

static const luaL_Reg coreFuncs[] = {
  {"new", l_new},
  {"isarray", l_isarray},
  {"setoption", l_setoption},
  {"option", l_option},
  {"info", l_info},
  {"images", l_images},
  {"exports", l_exports},
  {NULL, NULL}
};

static const luaL_Reg methods[] = {
  {"sum", l_sum},
  {NULL, NULL}
};

static const luaL_Reg linalgFuncs[] = {
  {"dot", l_dot},
  {"scale", l_scale},
  {"option", l_option},
  {"info", l_info},             /* the same C function as subval.info */
  {NULL, NULL}
};

static const luaL_Reg fftFuncs[] = {
  {"size", l_size},
  {NULL, NULL}
};

static const struct {
  const char *field;            /* subval.<field> */
  const char *name;             /* package.loaded[<name>] */
  const luaL_Reg *funcs;
} subs[] = {
  {"linalg", "subval.linalg", linalgFuncs},
  {"fft", "subval.fft", fftFuncs},
};

static SUBVAL_NOINLINE int openCore(lua_State *L) {
  sv_State *s;
  size_t i;
  initOnce();
  atomic_fetch_add(&coreOpens, 1);
  lua_rawgetp(L, LUA_REGISTRYINDEX, &stateKey);
  s = (sv_State *)lua_touserdata(L, -1);
  lua_pop(L, 1);
  if (s == NULL) {
    s = (sv_State *)lua_newuserdatauv(L, sizeof *s, 0);
    memset(s, 0, sizeof *s);
    lua_rawsetp(L, LUA_REGISTRYINDEX, &stateKey);
    atomic_fetch_add(&stateRecords, 1);
  }
  s->coreOpens++;
  luaL_newlib(L, coreFuncs);                    /* M */
  if (luaL_newmetatable(L, SUBVAL_MT)) {        /* M mt */
    luaL_newlib(L, methods);
    lua_setfield(L, -2, "__index");
    lua_pushcfunction(L, l_len);
    lua_setfield(L, -2, "__len");
    lua_pushcfunction(L, l_gc);
    lua_setfield(L, -2, "__gc");
    lua_pushcfunction(L, l_lanesclone);
    lua_setfield(L, -2, "__lanesclone");
  }
  lua_setfield(L, -2, "__array_mt");            /* M */
  /* The core first, so that a submodule opened by the loop finds it */
  luaL_getsubtable(L, LUA_REGISTRYINDEX, LUA_LOADED_TABLE);  /* M loaded */
  lua_pushvalue(L, -2);
  lua_setfield(L, -2, "subval");
  for (i = 0; i < sizeof subs / sizeof subs[0]; i++) {
    lua_newtable(L);                            /* M loaded sub */
    luaL_setfuncs(L, subs[i].funcs, 0);
    lua_pushvalue(L, -1);
    lua_setfield(L, -3, subs[i].name);
    lua_setfield(L, -3, subs[i].field);         /* M loaded */
  }
  lua_pop(L, 1);                                /* M */
  return 1;
}

SUBVAL_EXPORT int luaopen_subval(lua_State *L) {
  return openCore(L);
}

/* Opens the core if needed and returns the submodule table it built */
static SUBVAL_NOINLINE int openSub(lua_State *L, const char *name) {
  atomic_fetch_add(&subOpens, 1);
  luaL_requiref(L, "subval", luaopen_subval, 0);
  lua_pop(L, 1);
  luaL_getsubtable(L, LUA_REGISTRYINDEX, LUA_LOADED_TABLE);
  if (lua_getfield(L, -1, name) != LUA_TTABLE)
    return luaL_error(L, "subval: package.loaded[\"subval\"] is not this "
                      "module's core, so '%s' is missing", name);
  return 1;
}

SUBVAL_EXPORT int luaopen_subval_linalg(lua_State *L) {
  return openSub(L, "subval.linalg");
}

SUBVAL_EXPORT int luaopen_subval_fft(lua_State *L) {
  return openSub(L, "subval.fft");
}
