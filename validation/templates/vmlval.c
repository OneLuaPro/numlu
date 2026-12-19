/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** vmlval: the Lua module of the val-vml-mode prototype (PLAN.md
** val-vml-mode; design sections 10 and 16). VML keeps a mode (accuracy,
** error mode, FTZ/DAZ, traps), an error status and an error callback per
** thread; numlu calls only the variants with a mode per call (#91). Does
** a new thread on Windows start with the default mode as on Linux, and
** which bits of the mode per call fall back to the thread's mode? Linked
** as numlu.dll will be: this binding file on numlu::layer_binding and
** numlu::module, the MKL calls in the static library vmlval_backend on
** numlu::layer_backend.
**
** Lua API:
**   vmlval.const(name)      value of the VML macro VML_<name>, or nil
**                           (names in vmlval_backend.h)
**   vmlval.mode()           vmlGetMode() of the calling thread
**   vmlval.setmode(m)       vmlSetMode(m), returns the old mode
**   vmlval.status()         vmlGetErrStatus() of the calling thread
**   vmlval.clearstatus()    vmlClearErrStatus()
**   vmlval.callback(on)     installs (true) or clears (false) the
**                           counting error callback of this thread
**   vmlval.callbackkind()   0 none, 1 the counting one, 2 another
**   vmlval.callbackcount()  calls of the counting callback, all threads
**   vmlval.run(fn, set, mode)
**                           runs VML function fn on input set (see
**                           vmlval_backend.h) with the mode per call, or
**                           with mode -1 the variant without a mode;
**                           returns the results as a string of doubles
**                           (native byte order) and errno after the call
**   vmlval.time(mode, n, reps)
**                           best time in ns of one vmdExp call on n
**                           elements with mode
**   vmlval.csr()            MXCSR of the calling thread (x86), else nil
**   vmlval.setcsr(v)        sets MXCSR of the calling thread (x86)
**   vmlval.csqrt(x)         sqrt(x) of the C library in this thread (for
**                           the counter-check that DAZ is on)
**   vmlval.thread(src)      runs the Lua chunk src in a new Lua state in
**                           a new native thread (CreateThread,
**                           pthread_create) and waits for its end; the
**                           state has the standard libraries and vmlval;
**                           returns the string the chunk returned, or
**                           nil and the error message
**   vmlval.threadid()       id of the calling thread
**   vmlval.version()        MKL's version string
*/

#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define VMLVAL_HAVE_CSR 1
#endif

#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"

#include "vmlval_backend.h"

#if defined(_WIN32)
#define VMLVAL_EXPORT __declspec(dllexport)
#define VMLVAL_NOINLINE __declspec(noinline)
#else
#define VMLVAL_EXPORT __attribute__((visibility("default")))
#define VMLVAL_NOINLINE __attribute__((noinline))
#endif

#define VMLVAL_CAP 2048

static atomic_flag onceFlag = ATOMIC_FLAG_INIT;

static int openModule(lua_State *L);

/* ------------------------------------------------------------------------
** A Lua chunk in a new state in a new native thread
*/

typedef struct {
  const char *src;
  size_t len;
  char *out;      /* malloc'ed result or error message */
  size_t outLen;
  int ok;
} ThreadJob;

static void keepString(ThreadJob *job, const char *s, size_t len) {
  job->out = (char *)malloc(len + 1);
  if (job->out != NULL) {
    memcpy(job->out, s, len);
    job->out[len] = '\0';
    job->outLen = len;
  }
}

static void runJob(ThreadJob *job) {
  lua_State *L = luaL_newstate();
  size_t len;
  const char *s;
  if (L == NULL) {
    keepString(job, "no memory for a Lua state", 25);
    return;
  }
  luaL_openlibs(L);
  luaL_requiref(L, "vmlval", openModule, 0);
  lua_pop(L, 1);
  if (luaL_loadbuffer(L, job->src, job->len, "=thread") != LUA_OK
      || lua_pcall(L, 0, 1, 0) != LUA_OK) {
    s = lua_tolstring(L, -1, &len);
    if (s == NULL)
      s = "error object is not a string", len = strlen(s);
    keepString(job, s, len);
  } else if ((s = lua_tolstring(L, -1, &len)) == NULL) {
    keepString(job, "the chunk returned no string", 28);
  } else {
    keepString(job, s, len);
    job->ok = job->out != NULL;
  }
  lua_close(L);
}

#if defined(_WIN32)
static DWORD WINAPI threadMain(LPVOID p) {
  runJob((ThreadJob *)p);
  return 0;
}
#else
static void *threadMain(void *p) {
  runJob((ThreadJob *)p);
  return NULL;
}
#endif

/* Starts one thread, waits for its end; -1 if it could not start */
static int runThread(ThreadJob *job) {
#if defined(_WIN32)
  HANDLE t = CreateThread(NULL, 0, threadMain, job, 0, NULL);
  if (t == NULL)
    return -1;
  WaitForSingleObject(t, INFINITE);
  CloseHandle(t);
#else
  pthread_t t;
  if (pthread_create(&t, NULL, threadMain, job) != 0)
    return -1;
  pthread_join(t, NULL);
#endif
  return 0;
}

/* ------------------------------------------------------------------------
** Lua functions
*/

static int l_const(lua_State *L) {
  int64_t v = vvbConst(luaL_checkstring(L, 1));
  if (v < 0)
    lua_pushnil(L);
  else
    lua_pushinteger(L, (lua_Integer)v);
  return 1;
}

static int l_mode(lua_State *L) {
  lua_pushinteger(L, (lua_Integer)vvbGetMode());
  return 1;
}

static int l_setmode(lua_State *L) {
  lua_Integer m = luaL_checkinteger(L, 1);
  luaL_argcheck(L, m >= 0 && m <= 0xFFFFFFFF, 1, "mode out of range");
  lua_pushinteger(L, (lua_Integer)vvbSetMode((int64_t)m));
  return 1;
}

static int l_status(lua_State *L) {
  lua_pushinteger(L, vvbGetStatus());
  return 1;
}

static int l_clearstatus(lua_State *L) {
  (void)L;
  vvbClearStatus();
  return 0;
}

static int l_callback(lua_State *L) {
  vvbCallback(lua_toboolean(L, 1));
  return 0;
}

static int l_callbackkind(lua_State *L) {
  lua_pushinteger(L, vvbCallbackKind());
  return 1;
}

static int l_callbackcount(lua_State *L) {
  lua_pushinteger(L, (lua_Integer)vvbCallbackCount());
  return 1;
}

static int l_run(lua_State *L) {
  const char *fn = luaL_checkstring(L, 1);
  const char *set = luaL_checkstring(L, 2);
  lua_Integer mode = luaL_checkinteger(L, 3);
  double y[VMLVAL_CAP];
  int64_t count;
  int err;
  luaL_argcheck(L, mode >= -1 && mode <= 0xFFFFFFFF, 3, "mode out of range");
  if (vvbRun(fn, set, (int64_t)mode, y, VMLVAL_CAP, &count, &err) != 0)
    return luaL_error(L, "vmlval: no function '%s' with set '%s'", fn, set);
  lua_pushlstring(L, (const char *)y, (size_t)count * sizeof(double));
  lua_pushinteger(L, err);
  return 2;
}

static int l_time(lua_State *L) {
  lua_Integer mode = luaL_checkinteger(L, 1);
  lua_Integer n = luaL_checkinteger(L, 2);
  lua_Integer reps = luaL_checkinteger(L, 3);
  luaL_argcheck(L, mode >= 0 && mode <= 0xFFFFFFFF, 1, "mode out of range");
  luaL_argcheck(L, n >= 1 && n <= 1024, 2, "n must be 1 .. 1024");
  luaL_argcheck(L, reps >= 1, 3, "reps must be positive");
  lua_pushnumber(L, vvbTime((int64_t)mode, (int64_t)n, (int64_t)reps));
  return 1;
}

static int l_csr(lua_State *L) {
#if defined(VMLVAL_HAVE_CSR)
  lua_pushinteger(L, (lua_Integer)_mm_getcsr());
#else
  lua_pushnil(L);
#endif
  return 1;
}

static int l_setcsr(lua_State *L) {
  lua_Integer v = luaL_checkinteger(L, 1);
#if defined(VMLVAL_HAVE_CSR)
  _mm_setcsr((unsigned)v);
#else
  (void)v;
#endif
  return 0;
}

static int l_csqrt(lua_State *L) {
  volatile double x = (double)luaL_checknumber(L, 1);
  lua_pushnumber(L, sqrt(x));
  return 1;
}

static int l_thread(lua_State *L) {
  ThreadJob job;
  job.src = luaL_checklstring(L, 1, &job.len);
  job.out = NULL;
  job.outLen = 0;
  job.ok = 0;
  if (runThread(&job) != 0)
    return luaL_error(L, "vmlval: the thread could not start");
  if (job.ok) {
    lua_pushlstring(L, job.out, job.outLen);
  } else {
    lua_pushnil(L);
    if (job.out != NULL)
      lua_pushlstring(L, job.out, job.outLen);
    else
      lua_pushliteral(L, "no memory for the result");
  }
  free(job.out);
  return job.ok ? 1 : 2;
}

static int l_threadid(lua_State *L) {
#if defined(_WIN32)
  lua_pushinteger(L, (lua_Integer)GetCurrentThreadId());
#else
  lua_pushinteger(L, (lua_Integer)(uintptr_t)pthread_self());
#endif
  return 1;
}

static int l_version(lua_State *L) {
  char buf[256];
  vvbVersion(buf, (int)sizeof buf);
  buf[sizeof buf - 1] = '\0';
  lua_pushstring(L, buf);
  return 1;
}

static const luaL_Reg moduleFuncs[] = {
  {"const", l_const},
  {"mode", l_mode},
  {"setmode", l_setmode},
  {"status", l_status},
  {"clearstatus", l_clearstatus},
  {"callback", l_callback},
  {"callbackkind", l_callbackkind},
  {"callbackcount", l_callbackcount},
  {"run", l_run},
  {"time", l_time},
  {"csr", l_csr},
  {"setcsr", l_setcsr},
  {"csqrt", l_csqrt},
  {"thread", l_thread},
  {"threadid", l_threadid},
  {"version", l_version},
  {NULL, NULL}
};

static VMLVAL_NOINLINE int openModule(lua_State *L) {
  if (!atomic_flag_test_and_set(&onceFlag))
    vvbInit();
  luaL_newlib(L, moduleFuncs);
  return 1;
}

VMLVAL_EXPORT int luaopen_vmlval(lua_State *L) {
  return openModule(L);
}
