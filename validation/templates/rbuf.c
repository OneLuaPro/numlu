/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** rbuf: the minimal array userdata of the phase-0 prototypes (PLAN.md,
** phase 0; design section 16). It stands in for numlu until the core
** exists; val-port moves the programs that use it onto the real numlu.
** It follows design section 6 where the validation needs it:
**
** - A buffer lives outside Lua: n float64 elements, 64-byte aligned, with
**   an atomic reference count. Its accounted size may be larger than what
**   is allocated (rbuf.new(n, bytes)), so that measurements with thousands
**   of 8 MB blocks or one 4 GB array run on any machine.
** - The Lua userdata is a small header (buffer, offset, length, flags).
**   __lanesclone copies it, takes a reference and sets the flag "received,
**   not yet charged" (#201). __gc, __close and free() release the reference
**   and leave the header in the state "no buffer" (#192, #203); __gc
**   touches neither the registry nor per-state data, because it also runs
**   in lanes keeper states, where rbuf is not loaded.
** - Accounting per Lua state: the counter "allocated since the last full
**   cycle" grows by the accounted bytes plus 128 per array object (#200).
**   When it exceeds min(max(threshold, factor x live bytes), cap), rbuf
**   runs LUA_GCCOLLECT, only while the collector runs, and resets the
**   counter only if the collection returned 0. The first call that gets a
**   received array charges it to the calling state (#201); an exempt
**   element access does so once and then runs the threshold test (#202).
** - Process-wide atomic counters: live buffers and live bytes with their
**   peaks, buffers created.
** - For val-gc: the bytes per array object can be set (objcharge), the
**   trigger can grow with the Lua heap measured after the last threshold
**   collection (heapfactor, a candidate rule), and a guard object whose
**   __gc runs at the end of each cycle of Lua's own collector counts those
**   cycles and the threshold collections that follow one within half a
**   trigger (guard = "watch"), or also resets the counter (guard =
**   "reset", the guard object of design section 6).
** - The module pins itself (Windows: GetModuleHandleExW with PIN, Linux:
**   -z nodelete from numlu::module), as numlu does (design section 6), so
**   that __gc stays valid in keeper states closed at process exit.
**
** Lua API (names as numlu's where numlu has them):
**   rbuf.new(n [, bytes])   array of n float64 elements 1, 2, ..., n;
**                           bytes (default 8 n) is the accounted size
**   rbuf.isarray(x)
**   rbuf.memstats([reset])  {live_buffers, peak_buffers, live_bytes,
**                           peak_bytes, created, since_gc, collections,
**                           charged, cycles, doubles}; the last five
**                           belong to the calling state; reset = true sets
**                           the peaks to the live values
**   rbuf.gcoptions{threshold, factor, heapfactor, cap, objcharge, charge,
**                 guard}
**                           per state; trigger min(max(threshold, factor x
**                           live bytes, heapfactor x Lua heap after the
**                           last threshold collection), cap); charge =
**                           false switches off the charging of received
**                           arrays, guard is "off", "watch" or "reset"
**                           (measurement only); returns the previous
**                           values
**   rbuf.exitreport()       print the live buffers to stderr at exit
**   rbuf.clock()            monotonic clock in seconds (QueryPerformance-
**                           Counter, clock_gettime); val-mkl-link times
**                           require with it
**   rbuf.__array_mt         the metatable (lanes looks it up by name)
**   A:sum()                 a reduction: charges, threshold test
**   A:view(i, j)            view of the elements i..j: a new header
**   A:free()                true if this call freed the memory
**   A[k], #A                exempt accesses (design section 6, rule 1)
*/

#include <inttypes.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#include <malloc.h>             /* _aligned_malloc */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "lua.h"
#include "lauxlib.h"

#if defined(_WIN32)
#define RBUF_EXPORT __declspec(dllexport)
#else
#define RBUF_EXPORT __attribute__((visibility("default")))
#endif

/* The exported function only calls a static one that is not inlined:
   icx with /Qax would export its processor-specific copies too
   (luaopen_rbuf.A, .V, .a; G59, design #223) */
#if defined(__GNUC__) || defined(__clang__)
#define RBUF_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define RBUF_NOINLINE __declspec(noinline)
#else
#define RBUF_NOINLINE
#endif

#define RBUF_MT "rbuf.array"
#define RBUF_RECEIVED 1u        /* received, not yet charged (#201) */
#define RBUF_OBJCHARGE 128      /* bytes per array object (#200) */
#define RBUF_ALIGN 64

typedef struct rbuf_Buffer {
  atomic_llong refs;
  int64_t n;                    /* elements allocated */
  int64_t bytes;                /* accounted size, >= 8 n */
  double *data;
} rbuf_Buffer;

typedef struct rbuf_Array {
  rbuf_Buffer *buf;             /* NULL: freed, or never had a buffer */
  int64_t offset;               /* first element (0-based) */
  int64_t len;
  uint32_t flags;
} rbuf_Array;

typedef struct rbuf_State {
  int64_t since;                /* allocated since the last full cycle */
  int64_t threshold;
  double factor;
  double heapfactor;            /* val-gc: times heapLive (0: off) */
  double heapLive;              /* Lua heap after the last collection */
  int64_t cap;
  int64_t objcharge;            /* bytes per array object (#200) */
  int64_t collections;          /* threshold collections that ran */
  int64_t charged;              /* received arrays charged */
  int64_t cycles;               /* guard: Lua's own cycles seen */
  int64_t doubles;              /* guard: collections soon after one */
  int64_t sinceCycle;           /* guard: since at the last own cycle */
  int charge;                   /* charge received arrays (default on) */
  int guard;                    /* RBUF_GUARD_* */
  int cycleSeen;                /* guard: own cycle since the last run */
  int inCollect;                /* inside the threshold LUA_GCCOLLECT */
} rbuf_State;

#define RBUF_GUARD_OFF 0
#define RBUF_GUARD_WATCH 1      /* count Lua's own cycles */
#define RBUF_GUARD_RESET 2      /* ... and reset the counter (#54) */

/* Process-wide counters and the one-time initialization (G18) */
static atomic_llong liveBuffers, peakBuffers, liveBytes, peakBytes;
static atomic_llong created;
static atomic_int exitReportOn;
static atomic_flag onceFlag = ATOMIC_FLAG_INIT;
static const char stateKey = 0;  /* registry key; its address pins below */
static const char guardKey = 0;  /* registry key of the guard metatable */

static void *alignedAlloc(size_t size) {
  size = size == 0 ? RBUF_ALIGN : (size + RBUF_ALIGN - 1)
    / RBUF_ALIGN * RBUF_ALIGN;
#if defined(_WIN32)
  return _aligned_malloc(size, RBUF_ALIGN);
#else
  return aligned_alloc(RBUF_ALIGN, size);
#endif
}

static void alignedFree(void *p) {
#if defined(_WIN32)
  _aligned_free(p);
#else
  free(p);
#endif
}

static void exitReport(void) {
  if (atomic_load(&exitReportOn))
    fprintf(stderr, "rbuf at exit: live buffers %" PRId64 " of %" PRId64
            " created\n", (int64_t)atomic_load(&liveBuffers),
            (int64_t)atomic_load(&created));
}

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
  atexit(exitReport);
}

/* The record of the calling state; NULL where rbuf is not loaded */
static rbuf_State *getState(lua_State *L) {
  rbuf_State *s;
  lua_rawgetp(L, LUA_REGISTRYINDEX, &stateKey);
  s = (rbuf_State *)lua_touserdata(L, -1);
  lua_pop(L, 1);
  return s;
}

static void gcCheck(lua_State *L, rbuf_State *s) {
  double trigger = s->factor * (double)atomic_load(&liveBytes);
  if (trigger < (double)s->threshold)
    trigger = (double)s->threshold;
  if (trigger < s->heapfactor * s->heapLive)
    trigger = s->heapfactor * s->heapLive;
  if (trigger > (double)s->cap)
    trigger = (double)s->cap;
  if ((double)s->since > trigger && lua_gc(L, LUA_GCISRUNNING) == 1) {
    int rc;
    s->collections++;
    if (s->cycleSeen && (double)(s->since - s->sinceCycle) < trigger / 2)
      s->doubles++;
    s->cycleSeen = 0;
    s->inCollect = 1;
    rc = lua_gc(L, LUA_GCCOLLECT);
    s->inCollect = 0;
    if (rc == 0) {
      s->since = 0;
      s->heapLive = 1024.0 * lua_gc(L, LUA_GCCOUNT) + lua_gc(L, LUA_GCCOUNTB);
    }
  }
}

/* val-gc: a guard object, garbage from birth, whose __gc tells that a
** cycle of Lua's own collector ended; it makes its successor there */
static void newGuard(lua_State *L) {
  lua_newuserdatauv(L, 0, 0);
  lua_rawgetp(L, LUA_REGISTRYINDEX, &guardKey);
  lua_setmetatable(L, -2);
  lua_pop(L, 1);
}

static int l_guardgc(lua_State *L) {
  rbuf_State *s = getState(L);
  if (s == NULL || s->guard == RBUF_GUARD_OFF)
    return 0;
  if (!s->inCollect) {
    s->cycles++;
    s->cycleSeen = 1;
    s->sinceCycle = s->since;
    if (s->guard == RBUF_GUARD_RESET)
      s->sinceCycle = s->since = 0;
  }
  newGuard(L);
  return 0;
}

static void charge(rbuf_State *s, rbuf_Array *a) {
  if (a->flags & RBUF_RECEIVED) {
    a->flags &= ~RBUF_RECEIVED;
    if (s->charge && a->buf) {
      s->since += a->buf->bytes + s->objcharge;
      s->charged++;
    }
  }
}

/* Releases the reference of a; returns 1 if that freed the buffer */
static int release(rbuf_Array *a) {
  rbuf_Buffer *b = a->buf;
  a->buf = NULL;
  a->flags = 0;
  if (b == NULL || atomic_fetch_sub(&b->refs, 1) != 1)
    return 0;
  atomic_fetch_sub(&liveBuffers, 1);
  atomic_fetch_sub(&liveBytes, b->bytes);
  alignedFree(b->data);
  alignedFree(b);
  return 1;
}

static rbuf_Array *checkArray(lua_State *L, int idx) {
  return (rbuf_Array *)luaL_checkudata(L, idx, RBUF_MT);
}

static rbuf_Array *checkLive(lua_State *L, rbuf_Array *a, const char *fn) {
  if (a->buf == NULL)
    luaL_error(L, "rbuf.%s: array has been freed", fn);
  return a;
}

static rbuf_Array *newArray(lua_State *L) {
  rbuf_Array *a = (rbuf_Array *)lua_newuserdatauv(L, sizeof *a, 0);
  memset(a, 0, sizeof *a);
  luaL_setmetatable(L, RBUF_MT);
  return a;
}

static int l_new(lua_State *L) {
  rbuf_State *s = getState(L);
  lua_Integer n = luaL_checkinteger(L, 1);
  lua_Integer bytes;
  rbuf_Array *a;
  rbuf_Buffer *b;
  long long live, peak;
  int64_t k;
  luaL_argcheck(L, n >= 0 && n <= INT64_MAX / 8, 1, "invalid length");
  bytes = luaL_optinteger(L, 2, n * 8);
  luaL_argcheck(L, bytes >= n * 8, 2, "smaller than 8 n");
  gcCheck(L, s);
  a = newArray(L);
  b = (rbuf_Buffer *)alignedAlloc(sizeof *b);
  if (b != NULL) {
    b->data = (double *)alignedAlloc((size_t)n * sizeof(double));
    if (b->data == NULL) {
      alignedFree(b);
      b = NULL;
    }
  }
  if (b == NULL)
    return luaL_error(L, "rbuf.new: not enough memory");
  atomic_init(&b->refs, 1);
  b->n = n;
  b->bytes = bytes;
  for (k = 0; k < n; k++)
    b->data[k] = (double)(k + 1);
  a->buf = b;
  a->len = n;
  atomic_fetch_add(&created, 1);
  live = atomic_fetch_add(&liveBytes, bytes) + bytes;
  peak = atomic_load(&peakBytes);
  while (live > peak
         && !atomic_compare_exchange_weak(&peakBytes, &peak, live)) {
  }
  live = atomic_fetch_add(&liveBuffers, 1) + 1;
  peak = atomic_load(&peakBuffers);
  while (live > peak
         && !atomic_compare_exchange_weak(&peakBuffers, &peak, live)) {
  }
  s->since += bytes + s->objcharge;
  return 1;
}

static int l_sum(lua_State *L) {
  rbuf_State *s = getState(L);
  rbuf_Array *a = checkArray(L, 1);
  const double *p;
  double acc = 0.0;
  int64_t k;
  charge(s, a);
  gcCheck(L, s);
  checkLive(L, a, "sum");     /* a finalizer may have freed it (#205) */
  p = a->buf->data + a->offset;
  for (k = 0; k < a->len; k++)
    acc += p[k];
  lua_pushnumber(L, acc);
  return 1;
}

static int l_view(lua_State *L) {
  rbuf_State *s = getState(L);
  rbuf_Array *a = checkArray(L, 1);
  lua_Integer i = luaL_checkinteger(L, 2);
  lua_Integer j = luaL_checkinteger(L, 3);
  rbuf_Array *v;
  charge(s, a);
  gcCheck(L, s);
  checkLive(L, a, "view");
  if (i < 1 || j < i - 1 || j > a->len)
    return luaL_error(L, "rbuf.view: range %I..%I outside 1..%I",
                      (LUAI_UACINT)i, (LUAI_UACINT)j,
                      (LUAI_UACINT)a->len);
  v = newArray(L);
  checkLive(L, a, "view");    /* read the header again (#205) */
  v->buf = a->buf;
  atomic_fetch_add(&v->buf->refs, 1);
  v->offset = a->offset + (i - 1);
  v->len = j - i + 1;
  s->since += s->objcharge;
  return 1;
}

static int l_free(lua_State *L) {
  lua_pushboolean(L, release(checkArray(L, 1)));
  return 1;
}

/* __gc and __close: no registry, no per-state data (keeper states) */
static int l_gc(lua_State *L) {
  rbuf_Array *a = (rbuf_Array *)lua_touserdata(L, 1);
  if (a != NULL)
    release(a);
  return 0;
}

/* __lanesclone(clone, source, size): lanes passes light userdata */
static int l_lanesclone(lua_State *L) {
  rbuf_Array *clone = (rbuf_Array *)lua_touserdata(L, 1);
  const rbuf_Array *src = (const rbuf_Array *)lua_touserdata(L, 2);
  *clone = *src;
  if (clone->buf != NULL) {
    atomic_fetch_add(&clone->buf->refs, 1);
    clone->flags |= RBUF_RECEIVED;
  }
  return 0;
}

/* Exempt accesses: charge and test once per received array (#202) */
static void exemptCharge(lua_State *L, rbuf_Array *a) {
  if (a->flags & RBUF_RECEIVED) {
    rbuf_State *s = getState(L);
    charge(s, a);
    gcCheck(L, s);
  }
}

static int l_index(lua_State *L) {
  rbuf_Array *a = (rbuf_Array *)lua_touserdata(L, 1);
  if (lua_type(L, 2) == LUA_TNUMBER && lua_isinteger(L, 2)) {
    lua_Integer k = lua_tointeger(L, 2);
    double x;
    exemptCharge(L, a);
    checkLive(L, a, "index");
    if (k < 1 || k > a->len)
      return luaL_error(L, "rbuf.index: index %I outside 1..%I",
                        (LUAI_UACINT)k, (LUAI_UACINT)a->len);
    x = a->buf->data[a->offset + k - 1];
    lua_pushnumber(L, x);
    return 1;
  }
  lua_pushvalue(L, 2);
  lua_rawget(L, lua_upvalueindex(1));
  return 1;
}

static int l_len(lua_State *L) {
  rbuf_Array *a = (rbuf_Array *)lua_touserdata(L, 1);
  lua_Integer n;
  exemptCharge(L, a);
  n = checkLive(L, a, "len")->len;
  lua_pushinteger(L, n);
  return 1;
}

static int l_isarray(lua_State *L) {
  lua_pushboolean(L, luaL_testudata(L, 1, RBUF_MT) != NULL);
  return 1;
}

static void setInt(lua_State *L, const char *k, int64_t v) {
  lua_pushinteger(L, (lua_Integer)v);
  lua_setfield(L, -2, k);
}

static int l_memstats(lua_State *L) {
  rbuf_State *s = getState(L);
  if (lua_toboolean(L, 1)) {
    atomic_store(&peakBuffers, atomic_load(&liveBuffers));
    atomic_store(&peakBytes, atomic_load(&liveBytes));
  }
  lua_createtable(L, 0, 10);
  setInt(L, "live_buffers", atomic_load(&liveBuffers));
  setInt(L, "peak_buffers", atomic_load(&peakBuffers));
  setInt(L, "live_bytes", atomic_load(&liveBytes));
  setInt(L, "peak_bytes", atomic_load(&peakBytes));
  setInt(L, "created", atomic_load(&created));
  setInt(L, "since_gc", s->since);
  setInt(L, "collections", s->collections);
  setInt(L, "charged", s->charged);
  setInt(L, "cycles", s->cycles);
  setInt(L, "doubles", s->doubles);
  return 1;
}

static const char *const guardNames[] = {"off", "watch", "reset", NULL};

static int l_gcoptions(lua_State *L) {
  rbuf_State *s = getState(L);
  rbuf_State old = *s;
  if (!lua_isnoneornil(L, 1)) {
    luaL_checktype(L, 1, LUA_TTABLE);
    if (lua_getfield(L, 1, "threshold") != LUA_TNIL)
      s->threshold = luaL_checkinteger(L, -1);
    if (lua_getfield(L, 1, "factor") != LUA_TNIL)
      s->factor = luaL_checknumber(L, -1);
    if (lua_getfield(L, 1, "heapfactor") != LUA_TNIL)
      s->heapfactor = luaL_checknumber(L, -1);
    if (lua_getfield(L, 1, "cap") != LUA_TNIL)
      s->cap = luaL_checkinteger(L, -1);
    if (lua_getfield(L, 1, "objcharge") != LUA_TNIL)
      s->objcharge = luaL_checkinteger(L, -1);
    if (lua_getfield(L, 1, "charge") != LUA_TNIL)
      s->charge = lua_toboolean(L, -1);
    if (lua_getfield(L, 1, "guard") != LUA_TNIL)
      s->guard = luaL_checkoption(L, -1, NULL, guardNames);
    lua_pop(L, 7);
    if (old.guard == RBUF_GUARD_OFF && s->guard != RBUF_GUARD_OFF)
      newGuard(L);
  }
  lua_createtable(L, 0, 7);
  setInt(L, "threshold", old.threshold);
  lua_pushnumber(L, old.factor);
  lua_setfield(L, -2, "factor");
  lua_pushnumber(L, old.heapfactor);
  lua_setfield(L, -2, "heapfactor");
  setInt(L, "cap", old.cap);
  setInt(L, "objcharge", old.objcharge);
  lua_pushboolean(L, old.charge);
  lua_setfield(L, -2, "charge");
  lua_pushstring(L, guardNames[old.guard]);
  lua_setfield(L, -2, "guard");
  return 1;
}

static int l_exitreport(lua_State *L) {
  (void)L;
  atomic_store(&exitReportOn, 1);
  return 0;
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
  {"new", l_new},
  {"isarray", l_isarray},
  {"memstats", l_memstats},
  {"gcoptions", l_gcoptions},
  {"exitreport", l_exitreport},
  {"clock", l_clock},
  {NULL, NULL}
};

static const luaL_Reg methods[] = {
  {"sum", l_sum},
  {"view", l_view},
  {"free", l_free},
  {NULL, NULL}
};

static RBUF_NOINLINE int openModule(lua_State *L) {
  rbuf_State *s;
  initOnce();
  s = (rbuf_State *)lua_newuserdatauv(L, sizeof *s, 0);
  memset(s, 0, sizeof *s);
  s->threshold = 64 * 1024 * 1024;
  s->factor = 0.0;
  s->cap = 1024 * 1024 * 1024;
  s->objcharge = RBUF_OBJCHARGE;
  s->charge = 1;
  lua_rawsetp(L, LUA_REGISTRYINDEX, &stateKey);
  lua_createtable(L, 0, 1);
  lua_pushcfunction(L, l_guardgc);
  lua_setfield(L, -2, "__gc");
  lua_rawsetp(L, LUA_REGISTRYINDEX, &guardKey);
  luaL_newlib(L, moduleFuncs);
  luaL_newmetatable(L, RBUF_MT);
  luaL_newlib(L, methods);
  lua_pushcclosure(L, l_index, 1);
  lua_setfield(L, -2, "__index");
  lua_pushcfunction(L, l_len);
  lua_setfield(L, -2, "__len");
  lua_pushcfunction(L, l_gc);
  lua_setfield(L, -2, "__gc");
  lua_pushcfunction(L, l_gc);
  lua_setfield(L, -2, "__close");
  lua_pushcfunction(L, l_lanesclone);
  lua_setfield(L, -2, "__lanesclone");
  lua_setfield(L, -2, "__array_mt");
  return 1;
}

RBUF_EXPORT int luaopen_rbuf(lua_State *L) {
  return openModule(L);
}
