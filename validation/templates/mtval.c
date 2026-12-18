/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** mtval: the Lua module of the val-mkl-threads prototype (PLAN.md
** val-mkl-threads; design section 16). Many lanes are started one after
** another, compute with MKL and end; the question is whether statically
** linked MKL (no DllMain on Windows) loses the buffers it keeps per
** thread, and which remedy works. Linked as numlu.dll will be: this
** binding file on numlu::layer_binding and numlu::module, the MKL calls
** in the static library mtval_backend on numlu::layer_backend. The
** module pins itself like numlu (design section 6), because its
** thread-exit hook and its __gc must stay valid until the process ends.
**
** Lua API:
**   mtval.work(n [, hook])  one round of MKL work with order n (see
**                           mtval_backend.h); hook = true first arms the
**                           thread-exit hook; returns ok, residual,
**                           mkl_mem_stat bytes and buffers after the work
**   mtval.memstat()         bytes, buffers of mkl_mem_stat
**   mtval.peakenable()      mkl_peak_mem_usage(MKL_PEAK_MEM_ENABLE)
**   mtval.peak()            mkl_peak_mem_usage(MKL_PEAK_MEM)
**   mtval.threadfree()      mkl_thread_free_buffers()
**   mtval.freebuffers()     mkl_free_buffers()
**   mtval.disablefastmm()   mkl_disable_fast_mm(), returns its result
**   mtval.cbwrafter(op)     service call op, then mkl_cbwr_set; status
**   mtval.hook()            arms the thread-exit hook for this thread:
**                           at thread end it calls mkl_thread_free_buffers
**                           (Windows: FlsAlloc callback, POSIX:
**                           pthread_key_create destructor)
**   mtval.threads(count, n [, hook])
**                           starts count native threads one after another
**                           (CreateThread, pthread_create), each runs
**                           work(n [, hook]) and ends, and joins each one
**                           before the next starts; returns the number of
**                           threads whose work failed
**   mtval.sentinel([free])  anchors a userdata in the registry of this
**                           state; its __gc runs when the state closes,
**                           counts whether that happens in the thread
**                           that created it, and with free = true calls
**                           mkl_thread_free_buffers there
**   mtval.stats()           {closes, closesame, hookruns, threadsrun}
**   mtval.proc()            memory of the process: {private, ws, threads,
**                           handles, heap}; Windows: PrivateUsage and
**                           WorkingSetSize of GetProcessMemoryInfo,
**                           threads from a toolhelp snapshot,
**                           GetProcessHandleCount, heap nil; Linux:
**                           RssAnon and VmRSS of /proc/self/status, its
**                           Threads, the entries of /proc/self/fd, heap =
**                           uordblks of glibc's mallinfo2
**   mtval.threadid()        id of the calling thread
**   mtval.clock()           monotonic clock in seconds
*/

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#define PSAPI_VERSION 2
#include <windows.h>
#include <psapi.h>
#include <tlhelp32.h>
#else
#include <dirent.h>
#include <pthread.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#endif

#include "lua.h"
#include "lauxlib.h"

#include "mtval_backend.h"

#if defined(_WIN32)
#define MTVAL_EXPORT __declspec(dllexport)
#define MTVAL_NOINLINE __declspec(noinline)
#else
#define MTVAL_EXPORT __attribute__((visibility("default")))
#define MTVAL_NOINLINE __attribute__((noinline))
#endif

#define MTVAL_SENTINEL "mtval.sentinel"

static atomic_llong closes, closeSame, hookRuns, threadsRun;
static atomic_flag onceFlag = ATOMIC_FLAG_INIT;
static const char sentinelKey = 0;

/* ------------------------------------------------------------------------
** Thread ids and the thread-exit hook
*/

static uint64_t threadId(void) {
#if defined(_WIN32)
  return (uint64_t)GetCurrentThreadId();
#else
  return (uint64_t)(uintptr_t)pthread_self();
#endif
}

#if defined(_WIN32)

static DWORD flsIndex = FLS_OUT_OF_INDEXES;
static INIT_ONCE hookOnce = INIT_ONCE_STATIC_INIT;
static char hookMark;

static void WINAPI hookCallback(PVOID value) {
  if (value != NULL) {
    mtbThreadFree();
    atomic_fetch_add(&hookRuns, 1);
  }
}

static BOOL CALLBACK hookInit(PINIT_ONCE once, PVOID param, PVOID *ctx) {
  (void)once;
  (void)param;
  (void)ctx;
  flsIndex = FlsAlloc(hookCallback);
  return flsIndex != FLS_OUT_OF_INDEXES;
}

static int hookArm(void) {
  if (!InitOnceExecuteOnce(&hookOnce, hookInit, NULL, NULL))
    return -1;
  if (FlsGetValue(flsIndex) == NULL && !FlsSetValue(flsIndex, &hookMark))
    return -1;
  return 0;
}

#else

static pthread_key_t hookKey;
static pthread_once_t hookOnce = PTHREAD_ONCE_INIT;
static int hookKeyOk = 0;

static void hookCallback(void *value) {
  if (value != NULL) {
    mtbThreadFree();
    atomic_fetch_add(&hookRuns, 1);
  }
}

static void hookInit(void) {
  hookKeyOk = pthread_key_create(&hookKey, hookCallback) == 0;
}

static int hookArm(void) {
  static char mark;
  pthread_once(&hookOnce, hookInit);
  if (!hookKeyOk)
    return -1;
  if (pthread_getspecific(hookKey) == NULL
      && pthread_setspecific(hookKey, &mark) != 0)
    return -1;
  return 0;
}

#endif

/* ------------------------------------------------------------------------
** Native threads
*/

typedef struct {
  int64_t n;
  int hook;
  int failed;
} ThreadJob;

static void runJob(ThreadJob *job) {
  double resid;
  if (job->hook && hookArm() != 0) {
    job->failed = 1;
    return;
  }
  job->failed = mtbWork(job->n, &resid);
  atomic_fetch_add(&threadsRun, 1);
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
** Memory of the process
*/

#if !defined(_WIN32)
/* Value in kB of the line "<key>:" of /proc/self/status, in bytes */
static int64_t statusField(const char *text, const char *key) {
  size_t len = strlen(key);
  const char *p = text;
  while ((p = strstr(p, key)) != NULL) {
    if ((p == text || p[-1] == '\n') && p[len] == ':')
      return (int64_t)strtoll(p + len + 1, NULL, 10)
             * (strcmp(key, "Threads") == 0 ? 1 : 1024);
    p += len;
  }
  return -1;
}
#endif

static void setField(lua_State *L, const char *name, int64_t v) {
  if (v >= 0)
    lua_pushinteger(L, (lua_Integer)v);
  else
    lua_pushnil(L);
  lua_setfield(L, -2, name);
}

static int l_proc(lua_State *L) {
  int64_t priv = -1, ws = -1, threads = -1, handles = -1, heap = -1;
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS_EX pmc;
  DWORD hc = 0;
  DWORD pid = GetCurrentProcessId();
  HANDLE snap;
  memset(&pmc, 0, sizeof pmc);
  pmc.cb = sizeof pmc;
  if (K32GetProcessMemoryInfo(GetCurrentProcess(),
                              (PROCESS_MEMORY_COUNTERS *)&pmc, sizeof pmc)) {
    priv = (int64_t)pmc.PrivateUsage;
    ws = (int64_t)pmc.WorkingSetSize;
  }
  if (GetProcessHandleCount(GetCurrentProcess(), &hc))
    handles = (int64_t)hc;
  snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
  if (snap != INVALID_HANDLE_VALUE) {
    THREADENTRY32 te;
    te.dwSize = sizeof te;
    threads = 0;
    if (Thread32First(snap, &te)) {
      do {
        if (te.th32OwnerProcessID == pid)
          threads++;
        te.dwSize = sizeof te;
      } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
  }
#else
  char text[8192];
  FILE *f = fopen("/proc/self/status", "r");
  DIR *d;
  if (f != NULL) {
    size_t n = fread(text, 1, sizeof text - 1, f);
    text[n] = '\0';
    fclose(f);
    priv = statusField(text, "RssAnon");
    ws = statusField(text, "VmRSS");
    threads = statusField(text, "Threads");
  }
  d = opendir("/proc/self/fd");
  if (d != NULL) {
    struct dirent *e;
    handles = 0;
    while ((e = readdir(d)) != NULL)
      if (e->d_name[0] != '.')
        handles++;
    closedir(d);
    handles--; /* the descriptor of opendir itself */
  }
#if defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 33)
  {
    struct mallinfo2 mi = mallinfo2();
    heap = (int64_t)mi.uordblks;
  }
#endif
#endif
  lua_createtable(L, 0, 5);
  setField(L, "private", priv);
  setField(L, "ws", ws);
  setField(L, "threads", threads);
  setField(L, "handles", handles);
  setField(L, "heap", heap);
  return 1;
}

/* ------------------------------------------------------------------------
** Lua functions
*/

static int64_t checkOrder(lua_State *L, int arg) {
  lua_Integer n = luaL_checkinteger(L, arg);
  luaL_argcheck(L, n >= 1 && n <= 4096, arg, "order must be 1 .. 4096");
  return (int64_t)n;
}

static int l_work(lua_State *L) {
  int64_t n = checkOrder(L, 1);
  double resid;
  int buffers, bad;
  int64_t bytes;
  if (lua_toboolean(L, 2) && hookArm() != 0)
    return luaL_error(L, "mtval: the thread-exit hook could not be armed");
  bad = mtbWork(n, &resid);
  bytes = mtbMemStat(&buffers);
  lua_pushboolean(L, !bad);
  lua_pushnumber(L, resid);
  lua_pushinteger(L, (lua_Integer)bytes);
  lua_pushinteger(L, buffers);
  return 4;
}

static int l_memstat(lua_State *L) {
  int buffers;
  int64_t bytes = mtbMemStat(&buffers);
  lua_pushinteger(L, (lua_Integer)bytes);
  lua_pushinteger(L, buffers);
  return 2;
}

static int l_peakenable(lua_State *L) {
  lua_pushinteger(L, mtbPeakEnable());
  return 1;
}

static int l_peak(lua_State *L) {
  lua_pushinteger(L, (lua_Integer)mtbPeak());
  return 1;
}

static int l_threadfree(lua_State *L) {
  (void)L;
  mtbThreadFree();
  return 0;
}

static int l_freebuffers(lua_State *L) {
  (void)L;
  mtbFreeAll();
  return 0;
}

static int l_disablefastmm(lua_State *L) {
  lua_pushinteger(L, mtbDisableFastMM());
  return 1;
}

static int l_cbwrafter(lua_State *L) {
  const char *op = luaL_checkstring(L, 1);
  int st = mtbCbwrAfter(op);
  if (st == -1000)
    return luaL_error(L, "mtval: unknown service call '%s'", op);
  lua_pushinteger(L, st);
  return 1;
}

static int l_hook(lua_State *L) {
  lua_pushboolean(L, hookArm() == 0);
  return 1;
}

static int l_threads(lua_State *L) {
  lua_Integer count = luaL_checkinteger(L, 1);
  ThreadJob job;
  lua_Integer k;
  int failed = 0;
  job.n = checkOrder(L, 2);
  job.hook = lua_toboolean(L, 3);
  for (k = 0; k < count; k++) {
    job.failed = 1;
    if (runThread(&job) != 0)
      return luaL_error(L, "mtval: thread %d could not start", (int)k + 1);
    failed += job.failed;
  }
  lua_pushinteger(L, failed);
  return 1;
}

typedef struct {
  uint64_t thread;
  int free;
} Sentinel;

static int l_sentinelgc(lua_State *L) {
  Sentinel *s = (Sentinel *)luaL_checkudata(L, 1, MTVAL_SENTINEL);
  if (s->free)
    mtbThreadFree();
  atomic_fetch_add(&closes, 1);
  if (s->thread == threadId())
    atomic_fetch_add(&closeSame, 1);
  return 0;
}

static int l_sentinel(lua_State *L) {
  Sentinel *s = (Sentinel *)lua_newuserdatauv(L, sizeof *s, 0);
  s->thread = threadId();
  s->free = lua_toboolean(L, 1);
  if (luaL_newmetatable(L, MTVAL_SENTINEL)) {
    lua_pushcfunction(L, l_sentinelgc);
    lua_setfield(L, -2, "__gc");
  }
  lua_setmetatable(L, -2);
  lua_rawsetp(L, LUA_REGISTRYINDEX, &sentinelKey);
  return 0;
}

static int l_stats(lua_State *L) {
  lua_createtable(L, 0, 4);
  setField(L, "closes", (int64_t)atomic_load(&closes));
  setField(L, "closesame", (int64_t)atomic_load(&closeSame));
  setField(L, "hookruns", (int64_t)atomic_load(&hookRuns));
  setField(L, "threadsrun", (int64_t)atomic_load(&threadsRun));
  return 1;
}

static int l_threadid(lua_State *L) {
  lua_pushinteger(L, (lua_Integer)threadId());
  return 1;
}

static int l_clock(lua_State *L) {
#if defined(_WIN32)
  LARGE_INTEGER t, f;
  QueryPerformanceCounter(&t);
  QueryPerformanceFrequency(&f);
  lua_pushnumber(L, (double)t.QuadPart / (double)f.QuadPart);
#else
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  lua_pushnumber(L, (double)t.tv_sec + 1e-9 * (double)t.tv_nsec);
#endif
  return 1;
}

static const luaL_Reg moduleFuncs[] = {
  {"work", l_work},
  {"memstat", l_memstat},
  {"peakenable", l_peakenable},
  {"peak", l_peak},
  {"threadfree", l_threadfree},
  {"freebuffers", l_freebuffers},
  {"disablefastmm", l_disablefastmm},
  {"cbwrafter", l_cbwrafter},
  {"hook", l_hook},
  {"threads", l_threads},
  {"sentinel", l_sentinel},
  {"stats", l_stats},
  {"proc", l_proc},
  {"threadid", l_threadid},
  {"clock", l_clock},
  {NULL, NULL}
};

static MTVAL_NOINLINE int openModule(lua_State *L) {
  if (!atomic_flag_test_and_set(&onceFlag)) {
#if defined(_WIN32)
    HMODULE self;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                       | GET_MODULE_HANDLE_EX_FLAG_PIN,
                       (LPCWSTR)(const void *)&sentinelKey, &self);
#endif
    mtbInit();
  }
  luaL_newlib(L, moduleFuncs);
  return 1;
}

MTVAL_EXPORT int luaopen_mtval(lua_State *L) {
  return openModule(L);
}
