/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** valmod - what the validation scripts need besides numlu and Lua (task
** val-port, design section 16, #269). A foreign C module like any other:
** it knows only numlu.h and the headers of Lua. Loading it does not load
** numlu; only instate fetches the C API.
**
**   valmod.clock()        a monotonic clock in seconds
**   valmod.threads(n, code)
**                         n native threads, each with a new Lua state with
**                         the standard libraries and the package paths of
**                         the caller; all wait for each other, then each
**                         runs the chunk code with its number 1..n.
**                         Returns a list with the string each chunk
**                         returned, or false and at n + k the message
**   valmod.instate(code)  runs the chunk code in a new Lua state in this
**                         thread and closes the state; returns the array
**                         the chunk returned. The array outlives its state
**                         through a handle (retain), whose memory comes
**                         back as an array through fromForeign
**   valmod.images(part)   the full names of the loaded modules that
**                         contain part
**   valmod.exports(f), valmod.imports(f)
**                         the exported symbols and the imported libraries
**                         of the module that holds the C function f
*/

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#else
#include <pthread.h>
#include <sched.h>
#endif

#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"

#include "numlu.h"
#include "valimage.h"

#if defined(_WIN32)
#define VALMOD_EXPORT __declspec(dllexport)
#else
#define VALMOD_EXPORT __attribute__((visibility("default")))
#endif
#if defined(_MSC_VER)
#define VALMOD_NOINLINE __declspec(noinline)
#else
#define VALMOD_NOINLINE __attribute__((noinline))
#endif

VALMOD_EXPORT int luaopen_valmod(lua_State *L);

#define MAXTHREADS 256

/* ---- Lua states --------------------------------------------------------- */

/* The package paths of the caller, which a new state gets */
typedef struct Paths {
  const char *path, *cpath;
} Paths;

/* Leaves both strings on the stack of L, so that they stay valid */
static void getPaths(lua_State *L, Paths *p) {
  lua_getglobal(L, "package");
  lua_getfield(L, -1, "path");
  p->path = luaL_checkstring(L, -1);
  lua_getfield(L, -2, "cpath");
  p->cpath = luaL_checkstring(L, -1);
}

/* In the new state, called in protected mode: (chunk, number, paths) */
static int stateMain(lua_State *S) {
  const Paths *p = (const Paths *)lua_touserdata(S, 3);
  luaL_openlibs(S);
  lua_getglobal(S, "package");
  lua_pushstring(S, p->path);
  lua_setfield(S, -2, "path");
  lua_pushstring(S, p->cpath);
  lua_setfield(S, -2, "cpath");
  if (luaL_loadstring(S, lua_tostring(S, 1)) != LUA_OK)
    return lua_error(S);
  lua_pushvalue(S, 2);
  lua_call(S, 1, 1);
  return 1;
}

/* Runs code in S; the result or the error object is on the stack of S */
static int runChunk(lua_State *S, const char *code, int number,
                    const Paths *p) {
  lua_pushcfunction(S, stateMain);
  lua_pushstring(S, code);
  lua_pushinteger(S, number);
  lua_pushlightuserdata(S, (void *)p);
  return lua_pcall(S, 3, 1, 0);
}

/* ---- Threads ------------------------------------------------------------ */

/* All threads arrive, then all go */
typedef struct Barrier {
  atomic_int arrived;
  atomic_int n;                 /* lowered when a thread did not start */
} Barrier;

typedef struct Job {
  Barrier *barrier;
  const char *code;
  const Paths *paths;
  int number, ok;
  char *out;                    /* malloc'ed result or message */
} Job;

#if defined(_WIN32)
typedef HANDLE Thread;
#else
typedef pthread_t Thread;
#endif

static void barrierWait(Barrier *b) {
  atomic_fetch_add(&b->arrived, 1);
  while (atomic_load(&b->arrived) < atomic_load(&b->n)) {
#if defined(_WIN32)
    SwitchToThread();
#else
    sched_yield();
#endif
  }
}

static void keepString(Job *job, const char *s) {
  size_t len = strlen(s);
  job->out = (char *)malloc(len + 1);
  if (job->out != NULL)
    memcpy(job->out, s, len + 1);
}

static void runJob(Job *job) {
  lua_State *S = luaL_newstate();
  const char *s;
  int status;
  barrierWait(job->barrier);    /* also when there is no state */
  if (S == NULL) {
    keepString(job, "no memory for a Lua state");
    return;
  }
  status = runChunk(S, job->code, job->number, job->paths);
  s = lua_tostring(S, -1);
  keepString(job, s != NULL ? s : "no string");
  job->ok = status == LUA_OK && s != NULL && job->out != NULL;
  lua_close(S);
}

#if defined(_WIN32)
static unsigned __stdcall threadMain(void *p) {
  runJob((Job *)p);
  return 0;
}
#else
static void *threadMain(void *p) {
  runJob((Job *)p);
  return NULL;
}
#endif

static int startThread(Thread *t, Job *job) {
#if defined(_WIN32)
  *t = (HANDLE)_beginthreadex(NULL, 0, threadMain, job, 0, NULL);
  return *t != NULL;
#else
  return pthread_create(t, NULL, threadMain, job) == 0;
#endif
}

static void joinThread(Thread t) {
#if defined(_WIN32)
  WaitForSingleObject(t, INFINITE);
  CloseHandle(t);
#else
  pthread_join(t, NULL);
#endif
}

static int l_threads(lua_State *L) {
  int n = (int)luaL_checkinteger(L, 1), k, started = 0;
  const char *code = luaL_checkstring(L, 2);
  Job jobs[MAXTHREADS];
  Thread threads[MAXTHREADS];
  Barrier barrier;
  Paths paths;
  luaL_argcheck(L, n >= 1 && n <= MAXTHREADS, 1, "1 to 256 threads");
  getPaths(L, &paths);
  atomic_init(&barrier.arrived, 0);
  atomic_init(&barrier.n, n);
  memset(jobs, 0, sizeof jobs);
  for (k = 0; k < n; k++) {
    jobs[k].barrier = &barrier;
    jobs[k].code = code;
    jobs[k].paths = &paths;
    jobs[k].number = k + 1;
  }
  while (started < n && startThread(&threads[started], &jobs[started]))
    started++;
  if (started < n)
    atomic_store(&barrier.n, started);
  for (k = 0; k < started; k++)
    joinThread(threads[k]);
  lua_createtable(L, 2 * n, 0);
  for (k = 0; k < n; k++) {
    const char *out = jobs[k].out;
    if (k >= started)
      out = "the thread did not start";
    else if (out == NULL)
      out = "no memory for the result";
    if (jobs[k].ok) {
      lua_pushstring(L, out);
    } else {
      lua_pushstring(L, out);
      lua_rawseti(L, -2, n + k + 1);
      lua_pushboolean(L, 0);
    }
    lua_rawseti(L, -2, k + 1);
    free(jobs[k].out);
  }
  return 1;
}

/* ---- An array from a state that is closed ------------------------------- */

/* The table is the same in every state of the process (numlu.h) */
static _Atomic(const numlu_CAPI *) capi;

static void releaseHandle(void *data, void *ctx) {
  (void)data;
  atomic_load(&capi)->release((numlu_Buffer *)ctx);
}

/* In the new state, called in protected mode: the array of the chunk;
   returns its handle */
static int holdArray(lua_State *S) {
  const numlu_CAPI *api = numlu_import(S);
  lua_pushlightuserdata(S, api->retain(S, 1));
  return 1;
}

static int l_instate(lua_State *L) {
  const char *code = luaL_checkstring(L, 1);
  const numlu_CAPI *api = numlu_import(L);
  numlu_Buffer *h;
  numlu_Info info;
  Paths paths;
  lua_State *S;
  atomic_store(&capi, api);
  getPaths(L, &paths);
  S = luaL_newstate();
  if (S == NULL)
    return luaL_error(L, "valmod.instate: no memory for a Lua state");
  if (runChunk(S, code, 1, &paths) == LUA_OK) {
    lua_pushcfunction(S, holdArray);
    lua_insert(S, -2);
    if (lua_pcall(S, 1, 1, 0) == LUA_OK) {
      h = (numlu_Buffer *)lua_touserdata(S, -1);
      lua_close(S);             /* unloads the modules only S loaded */
      info.size = sizeof info;
      api->bufferInfo(h, &info);
      api->fromForeign(L, info.data, info.dtype, info.ndim, info.shape,
                       info.strides, info.flags, releaseHandle, h);
      return 1;
    }
  }
  code = lua_tostring(S, -1);
  lua_pushfstring(L, "valmod.instate: %s", code != NULL ? code : "?");
  lua_close(S);
  return lua_error(L);
}

/* ---- Modules of the process --------------------------------------------- */

typedef struct Collect {
  lua_State *L;
  const char *part;             /* "" collects every name */
  lua_Integer n;
} Collect;

static void collect(const char *name, void *ud) {
  Collect *c = (Collect *)ud;
  if (strstr(name, c->part) != NULL) {
    lua_pushstring(c->L, name);
    lua_rawseti(c->L, -2, ++c->n);
  }
}

static int l_images(lua_State *L) {
  Collect c;
  c.L = L;
  c.part = luaL_checkstring(L, 1);
  c.n = 0;
  lua_newtable(L);
  if (viImages(collect, &c) < 0)
    return luaL_error(L, "valmod.images: the system does not tell");
  return 1;
}

static int names(lua_State *L,
                 int (*walk)(const void *, viNameFn, void *)) {
  lua_CFunction f;
  const void *addr = NULL;
  Collect c;
  luaL_argcheck(L, lua_iscfunction(L, 1), 1, "C function expected");
  f = lua_tocfunction(L, 1);
  memcpy(&addr, &f, sizeof addr);       /* no cast in ISO C */
  c.L = L;
  c.part = "";
  c.n = 0;
  lua_newtable(L);
  if (walk(addr, collect, &c) < 0)
    return luaL_error(L, "valmod: the module of the function was not "
                      "found");
  return 1;
}

static int l_exports(lua_State *L) {
  return names(L, viExports);
}

static int l_imports(lua_State *L) {
  return names(L, viImports);
}

static int l_clock(lua_State *L) {
  lua_pushnumber(L, viClock());
  return 1;
}

static const luaL_Reg functions[] = {
  {"clock", l_clock}, {"threads", l_threads}, {"instate", l_instate},
  {"images", l_images}, {"exports", l_exports}, {"imports", l_imports},
  {NULL, NULL}
};

static VALMOD_NOINLINE int openValmod(lua_State *L) {
  luaL_newlib(L, functions);
  return 1;
}

VALMOD_EXPORT int luaopen_valmod(lua_State *L) {
  return openValmod(L);
}
