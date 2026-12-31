/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** holdmod.c - a foreign C module that uses held arrays in threads of its
** own, as a measuring program with an acquisition thread does (task
** capi-retain, design section 4, #65, #106, #118, #268), for
** test/lua/process/capi_retain_spec.lua and capi_lanes_spec.lua. It knows
** only numlu.h and the headers of Lua and does not link against numlu.
** The threads have no Lua state: they call only bufferInfo and release.
**
**   holdmod.start(x, job, n)
**                        retains the float64 array x (1-D) and starts a
**                        thread that waits for holdmod.go, does its job n
**                        times, then releases the handle and ends; returns
**                        the worker, a light userdata, which must be given
**                        to holdmod.join. The jobs: "sum" adds up the
**                        elements, "fill" writes k * n into element k
**   holdmod.go(w)        lets the thread begin
**   holdmod.join(w)      go, waits until the thread has ended; returns the
**                        sum of the last round (0 for "fill") and the
**                        number of rounds in which bufferInfo failed, the
**                        description changed or the sum was another one
*/

#include "numlu.h"

#include <stdatomic.h>
#include <stdlib.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#define HOLDMOD_EXPORT __declspec(dllexport)
typedef HANDLE Thread;
#else
#include <pthread.h>
#include <sched.h>
#define HOLDMOD_EXPORT __attribute__((visibility("default")))
typedef pthread_t Thread;
#endif

HOLDMOD_EXPORT int luaopen_holdmod(lua_State *L);

typedef struct Worker {
  const numlu_CAPI *api;
  numlu_Buffer *h;              /* owned by the thread once it runs */
  int64_t rounds;
  int fill;
  atomic_int go;
  Thread thread;
  double sum;                   /* the results, read after the join */
  int64_t wrong;
} Worker;

static const numlu_CAPI *table(lua_State *L) {
  return (const numlu_CAPI *)lua_touserdata(L, lua_upvalueindex(1));
}

/* ---- The thread --------------------------------------------------------- */

static void yield(void) {
#if defined(_WIN32)
  SwitchToThread();
#else
  sched_yield();
#endif
}

static void work(Worker *w) {
  numlu_Info first, in;
  int64_t r, k;
  first.size = in.size = sizeof in;
  while (atomic_load(&w->go) == 0)
    yield();
  if (w->api->bufferInfo(w->h, &first) != NUMLU_OK)
    w->wrong++;
  for (r = 1; r <= w->rounds; r++) {
    double s = 0.0;
    if (w->api->bufferInfo(w->h, &in) != NUMLU_OK || in.ndim != 1
        || in.data != first.data || in.shape[0] != first.shape[0]
        || in.strides[0] != first.strides[0]) {
      w->wrong++;
      continue;
    }
    for (k = 0; k < in.shape[0]; k++) {
      char *p = (char *)in.data + k * in.strides[0];
      if (w->fill)
        *(double *)(void *)p = (double)((k + 1) * r);
      else
        s += *(const double *)(const void *)p;
    }
    if (r > 1 && s != w->sum)
      w->wrong++;
    w->sum = s;
  }
  w->api->release(w->h);
}

#if defined(_WIN32)
static unsigned __stdcall threadMain(void *p) {
  work((Worker *)p);
  return 0;
}
#else
static void *threadMain(void *p) {
  work((Worker *)p);
  return NULL;
}
#endif

/* 1, or 0 if no thread could be started */
static int startThread(Worker *w) {
#if defined(_WIN32)
  w->thread = (HANDLE)_beginthreadex(NULL, 0, threadMain, w, 0, NULL);
  return w->thread != NULL;
#else
  return pthread_create(&w->thread, NULL, threadMain, w) == 0;
#endif
}

static void joinThread(Worker *w) {
#if defined(_WIN32)
  WaitForSingleObject(w->thread, INFINITE);
  CloseHandle(w->thread);
#else
  pthread_join(w->thread, NULL);
#endif
}

/* ---- Functions ---------------------------------------------------------- */

static int l_start(lua_State *L) {
  static const char *const jobs[] = {"sum", "fill", NULL};
  const numlu_CAPI *api = table(L);
  int fill = luaL_checkoption(L, 2, NULL, jobs);
  int64_t rounds = (int64_t)luaL_checkinteger(L, 3);
  numlu_Info in;
  numlu_Buffer *h;
  Worker *w;
  in.size = sizeof in;
  h = api->retain(L, 1);
  /* nothing below allocates through Lua before h has its owner */
  if (api->bufferInfo(h, &in) != NUMLU_OK || in.dtype != NUMLU_FLOAT64
      || in.ndim != 1 || (fill && (in.flags & NUMLU_READONLY) != 0)) {
    api->release(h);
    return luaL_argerror(L, 1, "1-D float64 array expected");
  }
  w = (Worker *)malloc(sizeof *w);
  if (w == NULL) {
    api->release(h);
    return luaL_error(L, "holdmod: not enough memory");
  }
  w->api = api;
  w->h = h;
  w->rounds = rounds;
  w->fill = fill;
  atomic_init(&w->go, 0);
  w->sum = 0.0;
  w->wrong = 0;
  if (!startThread(w)) {
    api->release(h);
    free(w);
    return luaL_error(L, "holdmod: no thread");
  }
  lua_pushlightuserdata(L, w);
  return 1;
}

static Worker *worker(lua_State *L) {
  luaL_checktype(L, 1, LUA_TLIGHTUSERDATA);
  return (Worker *)lua_touserdata(L, 1);
}

static int l_go(lua_State *L) {
  atomic_store(&worker(L)->go, 1);
  return 0;
}

static int l_join(lua_State *L) {
  Worker *w = worker(L);
  atomic_store(&w->go, 1);
  joinThread(w);
  lua_pushnumber(L, w->sum);
  lua_pushinteger(L, (lua_Integer)w->wrong);
  free(w);
  return 2;
}

static const luaL_Reg funcs[] = {
  {"go", l_go}, {"join", l_join}, {"start", l_start},
  {NULL, NULL}
};

HOLDMOD_EXPORT int luaopen_holdmod(lua_State *L) {
  const numlu_CAPI *api = numlu_import(L);
  luaL_newlibtable(L, funcs);
  lua_pushlightuserdata(L, (void *)api);
  luaL_setfuncs(L, funcs, 1);
  return 1;
}
