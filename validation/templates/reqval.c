/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** reqval: the Lua modules of the val-require prototype (PLAN.md
** val-require; design section 6, #91). luaopen_numlu may run in several
** threads at the same time; its process-wide steps run exactly once
** through the once function of the portability header, prototyped here:
** InitOnceExecuteOnce on Windows, pthread_once elsewhere (with
** -DREQVAL_C11_ONCE call_once of <threads.h>, for the counter-check
** under ThreadSanitizer, which does not see glibc's call_once, #233).
** Linked as numlu.dll will be: this binding file on numlu::layer_binding
** and numlu::module, the MKL call in the static library reqval_backend
** on numlu::layer_backend.
**
** Two modules in one file, so that the runner can measure without
** loading the one under test:
**
**   require "reqval"        stands in for numlu: luaopen_reqval counts
**                           itself, waits the configured time, then runs
**                           the process-wide step through the once
**                           function: mkl_set_xerbla, the pin of the own
**                           DLL (Windows; numlu::module pins on Linux),
**                           the key of the thread-exit hook (FlsAlloc,
**                           pthread_key_create, #230), on Linux the "C"
**                           locale (newlocale). Afterwards it checks that
**                           every result of that step is visible (plain
**                           variables, no atomics) and raises if the step
**                           failed. Fields of the module table:
**                             ready   the step was complete when the once
**                                     function returned
**                             waitms  time spent in the once function
**                             thread  id of the thread that opened it
**
**   require "reqval.tools"  measurements, never runs the once function:
**     tools.config{opendelay = ms, initdelay = ms, naive = b, fail = k}
**                           process-wide: wait before the once function
**                           (opendelay) and inside the step (initdelay);
**                           naive = true replaces the once function by
**                           an atomic_flag test (the counter-check);
**                           fail = k lets step k fail (1 xerbla, 2 pin,
**                           3 hook, 4 locale; 0 none)
**     tools.stats()         table: initruns (runs of the step), opens
**                           (calls of luaopen_reqval), maxinflight (most
**                           luaopen_reqval at the same time), incomplete
**                           (opens that saw the step unfinished), maxwait
**                           (ms), xerbla (calls of the own xerbla),
**                           hookcalls (thread-exit callbacks), and once
**                           the step has run: result, pinned, hook,
**                           locale
**     tools.badcall()       arms the thread-exit hook of this thread,
**                           then dgesv with n = -1; returns info
**     tools.cbwr()          mkl_cbwr_set(MKL_CBWR_COMPATIBLE) accepted?
**     tools.threads(n, src) n native threads (CreateThread,
**                           pthread_create), each with a new Lua state
**                           with the standard libraries; all wait at a
**                           barrier, then each runs the chunk src with
**                           its number 1..n; returns a table with the
**                           string each chunk returned, or false and the
**                           error message at n + k
**     tools.stress(t, f)    t threads call the once function on f fresh
**                           flags in the same order; returns the number
**                           of flags whose function did not run exactly
**                           once, the number of returns that did not see
**                           its result, and the time in ms
**     tools.jump()          counter-check: a once function that raises a
**                           Lua error (longjmp out of it); then a second
**                           thread calls the once function on that flag;
**                           returns "returned" or "blocked" (after 2 s)
**                           and whether the error reached the caller
**     tools.oncecost(reps)  ns per call of the once function on a flag
**                           whose function has run
**     tools.threadid()      id of the calling thread
**     tools.version()       MKL's version string
*/

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <locale.h>
#include <pthread.h>
#include <sched.h>
#if defined(REQVAL_C11_ONCE)
#include <threads.h>
#endif
#include <time.h>
#endif

#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"

#include "reqval_backend.h"

#if defined(_WIN32)
#define REQVAL_EXPORT __declspec(dllexport)
#define REQVAL_NOINLINE __declspec(noinline)
#else
#define REQVAL_EXPORT __attribute__((visibility("default")))
#define REQVAL_NOINLINE __attribute__((noinline))
#endif

#define REQVAL_MAXTHREADS 256

/* ------------------------------------------------------------------------
** The once function as the portability header will have it:
**   rvOnce(&flag, fn) runs fn exactly once per flag in the process; every
**   other caller waits until fn has returned and then sees everything fn
**   wrote. fn takes and returns nothing (call_once's form), so it cannot
**   report a failure: it stores its result, the caller reads it.
*/

#if defined(_WIN32)
typedef INIT_ONCE rvOnceFlag;
#define RV_ONCE_INIT INIT_ONCE_STATIC_INIT

typedef struct {
  void (*fn)(void);
} OnceCall;

static BOOL CALLBACK onceTrampoline(PINIT_ONCE once, PVOID param,
                                    PVOID *context) {
  (void)once;
  (void)context;
  ((const OnceCall *)param)->fn();
  return TRUE;  /* FALSE would let the next caller run fn again */
}

static void rvOnce(rvOnceFlag *flag, void (*fn)(void)) {
  OnceCall call;
  call.fn = fn;
  InitOnceExecuteOnce(flag, onceTrampoline, &call, NULL);
}
#elif defined(REQVAL_C11_ONCE)
typedef once_flag rvOnceFlag;
#define RV_ONCE_INIT ONCE_FLAG_INIT

static void rvOnce(rvOnceFlag *flag, void (*fn)(void)) {
  call_once(flag, fn);
}
#else
typedef pthread_once_t rvOnceFlag;
#define RV_ONCE_INIT PTHREAD_ONCE_INIT

static void rvOnce(rvOnceFlag *flag, void (*fn)(void)) {
  pthread_once(flag, fn);
}
#endif

/* ------------------------------------------------------------------------
** Threads, time
*/

typedef void (*ThreadFn)(void *arg);

typedef struct {
  ThreadFn fn;
  void *arg;
#if defined(_WIN32)
  HANDLE h;
#else
  pthread_t t;
#endif
} Thread;

#if defined(_WIN32)
static DWORD WINAPI threadMain(LPVOID p) {
  Thread *t = (Thread *)p;
  t->fn(t->arg);
  return 0;
}
#else
static void *threadMain(void *p) {
  Thread *t = (Thread *)p;
  t->fn(t->arg);
  return NULL;
}
#endif

/* 0 if the thread started */
static int startThread(Thread *t, ThreadFn fn, void *arg) {
  t->fn = fn;
  t->arg = arg;
#if defined(_WIN32)
  t->h = CreateThread(NULL, 0, threadMain, t, 0, NULL);
  return t->h == NULL ? -1 : 0;
#else
  return pthread_create(&t->t, NULL, threadMain, t) != 0 ? -1 : 0;
#endif
}

static void joinThread(Thread *t) {
#if defined(_WIN32)
  WaitForSingleObject(t->h, INFINITE);
  CloseHandle(t->h);
#else
  pthread_join(t->t, NULL);
#endif
}

static void yieldThread(void) {
#if defined(_WIN32)
  SwitchToThread();
#else
  sched_yield();
#endif
}

static void sleepMs(int ms) {
#if defined(_WIN32)
  Sleep((DWORD)ms);
#else
  struct timespec ts;
  ts.tv_sec = ms / 1000;
  ts.tv_nsec = (long)(ms % 1000) * 1000000L;
  nanosleep(&ts, NULL);
#endif
}

static double nowNs(void) {
#if defined(_WIN32)
  LARGE_INTEGER c, f;
  QueryPerformanceCounter(&c);
  QueryPerformanceFrequency(&f);
  return (double)c.QuadPart * 1e9 / (double)f.QuadPart;
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
#endif
}

static long long threadId(void) {
#if defined(_WIN32)
  return (long long)GetCurrentThreadId();
#else
  return (long long)(uintptr_t)pthread_self();
#endif
}

/* All n threads arrive, then all go */
typedef struct {
  atomic_int arrived;
  atomic_int n;   /* lowered when a thread did not start */
} Barrier;

static void barrierWait(Barrier *b) {
  atomic_fetch_add(&b->arrived, 1);
  while (atomic_load(&b->arrived) < atomic_load(&b->n))
    yieldThread();
}

static void atomicMax(atomic_llong *m, long long v) {
  long long old = atomic_load(m);
  while (v > old && !atomic_compare_exchange_weak(m, &old, v)) {
  }
}

/* ------------------------------------------------------------------------
** The process-wide step of luaopen_numlu
*/

enum { STEP_NONE, STEP_XERBLA, STEP_PIN, STEP_HOOK, STEP_LOCALE };
static const char *const stepNames[] = {
  "none", "mkl_set_xerbla", "pin of the own DLL", "thread-exit hook",
  "C locale"
};

/* Settings of reqval.tools */
static atomic_int openDelay, initDelay, naiveOn, failStep;

/* Counters */
static atomic_llong initRuns, opens, inFlight, maxInFlight, incomplete;
static atomic_llong maxWaitNs, hookCalls;

/* Written only by the step, read after the once function: plain on
   purpose, the once function must make them visible */
static int initResult;           /* STEP_* that failed, STEP_NONE */
static int initDone;             /* 1 when the step has finished */
static int pinned, hookOk, localeOk;
static atomic_int initPublished; /* for tools.stats only */

#if defined(_WIN32)
static DWORD flsIndex = FLS_OUT_OF_INDEXES;
#else
static pthread_key_t exitKey;
static locale_t cLocale;
#endif

static rvOnceFlag initOnce = RV_ONCE_INIT;
static atomic_flag naiveFlag = ATOMIC_FLAG_INIT;
static const char selfAnchor = 0;  /* an address inside this module */

#if defined(_WIN32)
static void WINAPI threadExit(PVOID value) {
  if (value != NULL)
    atomic_fetch_add(&hookCalls, 1);
}
#else
static void threadExit(void *value) {
  if (value != NULL)
    atomic_fetch_add(&hookCalls, 1);
}
#endif

static int pinSelf(void) {
#if defined(_WIN32)
  HMODULE h;
  return GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                            | GET_MODULE_HANDLE_EX_FLAG_PIN,
                            (LPCWSTR)(const void *)&selfAnchor, &h) != 0;
#else
  (void)selfAnchor;
  return 1;  /* -Wl,-z,nodelete through numlu::module */
#endif
}

static int createHook(void) {
#if defined(_WIN32)
  flsIndex = FlsAlloc(threadExit);
  return flsIndex != FLS_OUT_OF_INDEXES;
#else
  return pthread_key_create(&exitKey, threadExit) == 0;
#endif
}

static int createLocale(void) {
#if defined(_WIN32)
  return 1;  /* /MT: the own C runtime stays in the "C" locale */
#else
  cLocale = newlocale(LC_ALL_MASK, "C", (locale_t)0);
  return cLocale != (locale_t)0;
#endif
}

/* The step: no Lua, nothing that raises; it records and returns */
static void processInit(void) {
  int fail = atomic_load(&failStep), d = atomic_load(&initDelay);
  atomic_fetch_add(&initRuns, 1);
  if (d > 0)
    sleepMs(d);
  if (fail == STEP_XERBLA) {
    initResult = STEP_XERBLA;
  } else {
    rvbSetXerbla();
    if (!(pinned = pinSelf() && fail != STEP_PIN))
      initResult = STEP_PIN;
    else if (!(hookOk = createHook() && fail != STEP_HOOK))
      initResult = STEP_HOOK;
    else if (!(localeOk = createLocale() && fail != STEP_LOCALE))
      initResult = STEP_LOCALE;
  }
  initDone = 1;
  atomic_store(&initPublished, 1);
}

/* Arms the thread-exit hook of the calling thread (#230) */
static void armHook(void) {
  static const char armed = 1;
#if defined(_WIN32)
  if (flsIndex != FLS_OUT_OF_INDEXES && FlsGetValue(flsIndex) == NULL)
    FlsSetValue(flsIndex, (PVOID)&armed);
#else
  if (hookOk && pthread_getspecific(exitKey) == NULL)
    pthread_setspecific(exitKey, &armed);
#endif
}

/* ------------------------------------------------------------------------
** reqval: the stand-in for numlu
*/

static const luaL_Reg reqvalFuncs[] = {
  {NULL, NULL}
};

static REQVAL_NOINLINE int openReqval(lua_State *L) {
  long long n = atomic_fetch_add(&inFlight, 1) + 1;
  int d = atomic_load(&openDelay), ready, result;
  double t0, waited;
  atomicMax(&maxInFlight, n);
  atomic_fetch_add(&opens, 1);
  if (d > 0)
    sleepMs(d);
  t0 = nowNs();
  if (atomic_load(&naiveOn)) {
    /* the counter-check: the pattern of the earlier templates */
    if (!atomic_flag_test_and_set(&naiveFlag))
      processInit();
  } else {
    rvOnce(&initOnce, processInit);
  }
  waited = nowNs() - t0;
  atomicMax(&maxWaitNs, (long long)waited);
  ready = initDone && (initResult != STEP_NONE
                       || (pinned && hookOk && localeOk));
  result = initDone ? initResult : STEP_NONE;
  if (!ready)
    atomic_fetch_add(&incomplete, 1);
  atomic_fetch_sub(&inFlight, 1);
  if (result != STEP_NONE)
    return luaL_error(L, "reqval: the process-wide initialization "
                      "failed (%s)", stepNames[result]);
  luaL_newlib(L, reqvalFuncs);
  lua_pushboolean(L, ready);
  lua_setfield(L, -2, "ready");
  lua_pushnumber(L, waited / 1e6);
  lua_setfield(L, -2, "waitms");
  lua_pushinteger(L, (lua_Integer)threadId());
  lua_setfield(L, -2, "thread");
  return 1;
}

REQVAL_EXPORT int luaopen_reqval(lua_State *L) {
  return openReqval(L);
}

/* ------------------------------------------------------------------------
** reqval.tools
*/

static int intField(lua_State *L, const char *name, int def) {
  lua_Integer v;
  int isnum;
  lua_getfield(L, 1, name);
  if (lua_isnil(L, -1)) {
    lua_pop(L, 1);
    return def;
  }
  if (lua_isboolean(L, -1))
    v = lua_toboolean(L, -1);
  else {
    v = lua_tointegerx(L, -1, &isnum);
    if (!isnum || v < 0 || v > 60000)
      return luaL_error(L, "config: bad value for '%s'", name);
  }
  lua_pop(L, 1);
  return (int)v;
}

static int l_config(lua_State *L) {
  luaL_checktype(L, 1, LUA_TTABLE);
  atomic_store(&openDelay, intField(L, "opendelay", 0));
  atomic_store(&initDelay, intField(L, "initdelay", 0));
  atomic_store(&naiveOn, intField(L, "naive", 0));
  atomic_store(&failStep, intField(L, "fail", 0));
  luaL_argcheck(L, atomic_load(&failStep) <= STEP_LOCALE, 1,
                "fail must be 0 to 4");
  return 0;
}

#define SETINT(name, v) \
  (lua_pushinteger(L, (lua_Integer)(v)), lua_setfield(L, -2, name))

static int l_stats(lua_State *L) {
  lua_newtable(L);
  SETINT("initruns", atomic_load(&initRuns));
  SETINT("opens", atomic_load(&opens));
  SETINT("maxinflight", atomic_load(&maxInFlight));
  SETINT("incomplete", atomic_load(&incomplete));
  lua_pushnumber(L, (double)atomic_load(&maxWaitNs) / 1e6);
  lua_setfield(L, -2, "maxwait");
  SETINT("xerbla", rvbXerblaCalls());
  SETINT("hookcalls", atomic_load(&hookCalls));
  if (atomic_load(&initPublished)) {
    lua_pushstring(L, stepNames[initResult]);
    lua_setfield(L, -2, "result");
    SETINT("pinned", pinned);
    SETINT("hook", hookOk);
    SETINT("locale", localeOk);
  }
  return 1;
}

static int l_badcall(lua_State *L) {
  armHook();
  lua_pushinteger(L, (lua_Integer)rvbBadCall());
  return 1;
}

static int l_cbwr(lua_State *L) {
  lua_pushboolean(L, rvbCbwrSet());
  return 1;
}

static int l_threadid(lua_State *L) {
  lua_pushinteger(L, (lua_Integer)threadId());
  return 1;
}

static int l_version(lua_State *L) {
  char buf[256];
  rvbVersion(buf, (int)sizeof buf);
  buf[sizeof buf - 1] = '\0';
  lua_pushstring(L, buf);
  return 1;
}

/* ---- tools.threads ----------------------------------------------------- */

typedef struct {
  Barrier *barrier;
  const char *src;
  size_t len;
  int index;
  char *out;      /* malloc'ed result or error message */
  int ok;
} StateJob;

static void keepString(StateJob *job, const char *s, size_t len) {
  job->out = (char *)malloc(len + 1);
  if (job->out != NULL) {
    memcpy(job->out, s, len);
    job->out[len] = '\0';
  }
}

static void runState(void *p) {
  StateJob *job = (StateJob *)p;
  lua_State *L = luaL_newstate();
  const char *s;
  size_t len;
  int st = LUA_ERRMEM;
  if (L != NULL) {
    luaL_openlibs(L);
    st = luaL_loadbuffer(L, job->src, job->len, "=thread");
  }
  barrierWait(job->barrier);  /* also when the state failed */
  if (L == NULL) {
    keepString(job, "no memory for a Lua state", 25);
    return;
  }
  if (st == LUA_OK) {
    lua_pushinteger(L, job->index);
    st = lua_pcall(L, 1, 1, 0);
  }
  s = lua_tolstring(L, -1, &len);
  if (st != LUA_OK) {
    if (s == NULL)
      s = "error object is not a string", len = strlen(s);
    keepString(job, s, len);
  } else if (s == NULL) {
    keepString(job, "the chunk returned no string", 28);
  } else {
    keepString(job, s, len);
    job->ok = job->out != NULL;
  }
  lua_close(L);
}

static int l_threads(lua_State *L) {
  lua_Integer n = luaL_checkinteger(L, 1);
  size_t len;
  const char *src = luaL_checklstring(L, 2, &len);
  StateJob jobs[REQVAL_MAXTHREADS];
  Thread threads[REQVAL_MAXTHREADS];
  Barrier barrier;
  int k, started = 0;
  luaL_argcheck(L, n >= 1 && n <= REQVAL_MAXTHREADS, 1,
                "1 to 256 threads");
  atomic_init(&barrier.arrived, 0);
  atomic_init(&barrier.n, (int)n);
  memset(jobs, 0, sizeof jobs);
  for (k = 0; k < n; k++) {
    jobs[k].barrier = &barrier;
    jobs[k].src = src;
    jobs[k].len = len;
    jobs[k].index = k + 1;
    if (startThread(&threads[k], runState, &jobs[k]) != 0)
      break;
    started++;
  }
  if (started < n)
    atomic_store(&barrier.n, started);  /* let the started ones pass */
  for (k = 0; k < started; k++)
    joinThread(&threads[k]);
  lua_createtable(L, (int)(2 * n), 0);
  for (k = 0; k < n; k++) {
    if (k >= started) {
      lua_pushboolean(L, 0);
      lua_rawseti(L, -2, k + 1);
      lua_pushstring(L, "thread did not start");
      lua_rawseti(L, -2, (lua_Integer)(n + k + 1));
    } else if (jobs[k].ok) {
      lua_pushstring(L, jobs[k].out);
      lua_rawseti(L, -2, k + 1);
    } else {
      lua_pushboolean(L, 0);
      lua_rawseti(L, -2, k + 1);
      lua_pushstring(L, jobs[k].out ? jobs[k].out : "no memory");
      lua_rawseti(L, -2, (lua_Integer)(n + k + 1));
    }
    free(jobs[k].out);
  }
  return 1;
}

/* ---- tools.stress ------------------------------------------------------ */

static rvOnceFlag *stressFlags;
static atomic_int *stressRuns;
static int *stressSeen;           /* plain: written by the once function */
static int stressCount;
static _Thread_local int stressIndex;

static void stressFn(void) {
  int i = stressIndex;
  volatile int spin = 0;
  while (spin < 200)
    spin = spin + 1;
  stressSeen[i] = i + 1;
  atomic_fetch_add(&stressRuns[i], 1);
}

typedef struct {
  Barrier *barrier;
  long long wrong;
} StressJob;

static void stressThread(void *p) {
  StressJob *job = (StressJob *)p;
  int i;
  barrierWait(job->barrier);
  for (i = 0; i < stressCount; i++) {
    stressIndex = i;
    rvOnce(&stressFlags[i], stressFn);
    if (stressSeen[i] != i + 1)
      job->wrong++;
  }
}

static int l_stress(lua_State *L) {
  static const rvOnceFlag fresh = RV_ONCE_INIT;
  lua_Integer t = luaL_checkinteger(L, 1);
  lua_Integer f = luaL_checkinteger(L, 2);
  StressJob jobs[REQVAL_MAXTHREADS];
  Thread threads[REQVAL_MAXTHREADS];
  Barrier barrier;
  long long runsWrong = 0, seenWrong = 0;
  int k, started = 0;
  double t0;
  luaL_argcheck(L, t >= 1 && t <= REQVAL_MAXTHREADS, 1, "1 to 256");
  luaL_argcheck(L, f >= 1 && f <= 1000000, 2, "1 to 10^6 flags");
  stressFlags = (rvOnceFlag *)malloc((size_t)f * sizeof *stressFlags);
  stressRuns = (atomic_int *)malloc((size_t)f * sizeof *stressRuns);
  stressSeen = (int *)calloc((size_t)f, sizeof *stressSeen);
  if (stressFlags == NULL || stressRuns == NULL || stressSeen == NULL) {
    free(stressFlags);
    free(stressRuns);
    free(stressSeen);
    return luaL_error(L, "stress: out of memory");
  }
  for (k = 0; k < f; k++) {
    memcpy(&stressFlags[k], &fresh, sizeof fresh);
    atomic_init(&stressRuns[k], 0);
  }
  stressCount = (int)f;
  atomic_init(&barrier.arrived, 0);
  atomic_init(&barrier.n, (int)t);
  t0 = nowNs();
  for (k = 0; k < t; k++) {
    jobs[k].barrier = &barrier;
    jobs[k].wrong = 0;
    if (startThread(&threads[k], stressThread, &jobs[k]) != 0)
      break;
    started++;
  }
  if (started < t)
    atomic_store(&barrier.n, started);
  for (k = 0; k < started; k++) {
    joinThread(&threads[k]);
    seenWrong += jobs[k].wrong;
  }
  for (k = 0; k < f; k++)
    if (atomic_load(&stressRuns[k]) != 1)
      runsWrong++;
  free(stressFlags);
  free(stressRuns);
  free(stressSeen);
  stressFlags = NULL;
  stressRuns = NULL;
  stressSeen = NULL;
  if (started < t)
    return luaL_error(L, "stress: only %d of %d threads started", started,
                      (int)t);
  lua_pushinteger(L, (lua_Integer)runsWrong);
  lua_pushinteger(L, (lua_Integer)seenWrong);
  lua_pushnumber(L, (nowNs() - t0) / 1e6);
  return 3;
}

/* ---- tools.jump -------------------------------------------------------- */

static rvOnceFlag jumpOnce = RV_ONCE_INIT;
static _Thread_local lua_State *jumpState;
static atomic_int jumpReturned, jumpSecondRan;

static void jumpRaise(void) {
  luaL_error(jumpState, "raised inside the once function");
}

static void jumpSecond(void) {
  atomic_store(&jumpSecondRan, 1);
}

static int jumpInner(lua_State *L) {
  jumpState = L;
  rvOnce(&jumpOnce, jumpRaise);
  return 0;
}

static void jumpThread(void *p) {
  (void)p;
  rvOnce(&jumpOnce, jumpSecond);
  atomic_store(&jumpReturned, 1);
}

static int l_jump(lua_State *L) {
  static Thread second;  /* may never end: it must outlive this call */
  int caught, k;
  lua_pushcfunction(L, jumpInner);
  caught = lua_pcall(L, 0, 0, 0) != LUA_OK;
  if (caught)
    lua_pop(L, 1);
  if (startThread(&second, jumpThread, NULL) != 0)
    return luaL_error(L, "jump: thread did not start");
  for (k = 0; k < 200 && !atomic_load(&jumpReturned); k++)
    sleepMs(10);
  if (atomic_load(&jumpReturned)) {
    joinThread(&second);
    lua_pushstring(L, atomic_load(&jumpSecondRan) ? "returned, ran"
                                                  : "returned");
  } else {
    lua_pushstring(L, "blocked");
  }
  lua_pushboolean(L, caught);
  return 2;
}

/* ---- tools.oncecost ---------------------------------------------------- */

static rvOnceFlag costOnce = RV_ONCE_INIT;
static void costFn(void) {
}

static int l_oncecost(lua_State *L) {
  lua_Integer reps = luaL_checkinteger(L, 1);
  lua_Integer k;
  double t0;
  luaL_argcheck(L, reps >= 1, 1, "at least 1");
  rvOnce(&costOnce, costFn);
  t0 = nowNs();
  for (k = 0; k < reps; k++)
    rvOnce(&costOnce, costFn);
  lua_pushnumber(L, (nowNs() - t0) / (double)reps);
  return 1;
}

static const luaL_Reg toolsFuncs[] = {
  {"config", l_config},
  {"stats", l_stats},
  {"badcall", l_badcall},
  {"cbwr", l_cbwr},
  {"threads", l_threads},
  {"stress", l_stress},
  {"jump", l_jump},
  {"oncecost", l_oncecost},
  {"threadid", l_threadid},
  {"version", l_version},
  {NULL, NULL}
};

static REQVAL_NOINLINE int openTools(lua_State *L) {
  luaL_newlib(L, toolsFuncs);
  return 1;
}

REQVAL_EXPORT int luaopen_reqval_tools(lua_State *L) {
  return openTools(L);
}
