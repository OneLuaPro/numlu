/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlcall.c - the frame of a binding function, the threshold GC, the
** low-memory callback, the charge of received arrays, numlu.config,
** numlu.gcoptions and numlu.memstats (tasks bind-gc, bind-lanes,
** capi-foreign and mem-keep; see lnlcall.h)
*/

/***
@module numlu
*/

#include "lnlcall.h"

#include <math.h>

#include "lnlarray.h"
#include "lnllanes.h"
#include "lnloptions.h"
#include "nlbuffer.h"

struct lnl_GcState {
  int64_t since;                  /* bytes allocated since numlu's last
                                     full collection */
  int64_t heap;                   /* the Lua heap right after it; 0
                                     before the first one */
  int64_t threshold;              /* numlu.gcoptions */
  double factor;
  int64_t cap;
};

/* Registry key of the userdata with the lnl_GcState of the state */
static const char gcKey = 0;

static lnl_GcState *gcState(lua_State *L) {
  lnl_GcState *gs;
  lua_rawgetp(L, LUA_REGISTRYINDEX, &gcKey);
  gs = (lnl_GcState *)lua_touserdata(L, -1);
  lua_pop(L, 1);
  return gs;
}

void lnl_callOpen(lua_State *L) {
  lnl_GcState *gs;
  if (gcState(L) != NULL)
    return;
  gs = (lnl_GcState *)lua_newuserdatauv(L, sizeof *gs, 0);
  gs->since = 0;
  gs->heap = 0;
  gs->threshold = LNL_GC_THRESHOLD;
  gs->factor = LNL_GC_FACTOR;
  gs->cap = LNL_GC_CAP;
  lua_rawsetp(L, LUA_REGISTRYINDEX, &gcKey);
}

/* The counters of the state, created if a C function of numlu runs in a
   state where luaopen_numlu never ran (it cannot, but a missing userdata
   must not crash) */
static lnl_GcState *needState(lua_State *L) {
  lnl_GcState *gs = gcState(L);
  if (gs == NULL) {
    lnl_callOpen(L);
    gs = gcState(L);
  }
  return gs;
}

/* The trigger min(max(threshold, factor x heap), cap) (#212) */
static int64_t triggerOf(const lnl_GcState *gs) {
  double t = gs->factor * (double)gs->heap;
  if (!(t > (double)gs->threshold))             /* also factor 0 */
    t = (double)gs->threshold;
  if (t >= (double)gs->cap)
    return gs->cap;
  return (int64_t)t;                            /* 0 <= t < cap */
}

/* A full collection of the state; resets the counter and measures the
   heap only if Lua ran it (0; -1 inside a finalizer, design section 6,
   rule (4)). Returns 1 if it ran, otherwise 0. */
static int collect(lua_State *L, lnl_GcState *gs) {
  if (lua_gc(L, LUA_GCCOLLECT) != 0)
    return 0;
  gs->since = 0;
  gs->heap = (int64_t)lua_gc(L, LUA_GCCOUNT) * 1024
    + (int64_t)lua_gc(L, LUA_GCCOUNTB);
  return 1;
}

int lnl_callCollect(lua_State *L) {
  lnl_GcState *gs = gcState(L);
  int ran = gs != NULL ? collect(L, gs) : lua_gc(L, LUA_GCCOLLECT) == 0;
  (void)nl_keepEmpty();         /* the caller's allocator gets the memory */
  return ran;
}

/* The low-memory callback of nl_alloc (design section 6): the emergency
   collection, also while the collector is stopped, as Lua's own; inside
   a finalizer Lua refuses it and nl_alloc then reports NL_ENOMEM. It
   runs inside the core call and raises nothing: lua_gc does not raise,
   and errors of finalizers become warnings. */
static void lowMemory(void *ud) {
  lnl_Call *call = (lnl_Call *)ud;
  (void)collect(call->L, call->gc);
}

/* Adds bytes to the counter (saturating; a negative value adds nothing) */
static void charge(lnl_GcState *gs, int64_t bytes) {
  if (bytes <= 0)
    return;
  gs->since = gs->since > INT64_MAX - bytes ? INT64_MAX
    : gs->since + bytes;
}

void lnl_callReceived(lua_State *L, nl_Array *a) {
  lnl_GcState *gs;
  if ((a->flags & NL_ARRAY_RECEIVED) == 0)
    return;
  gs = gcState(L);              /* never NULL where numlu is loaded; only
                                   lnl_callOpen creates it, which may
                                   raise */
  if (gs == NULL)
    return;
  a->flags &= ~NL_ARRAY_RECEIVED;
  if (a->buffer != NULL)        /* always: only an array with a buffer has
                                   the flag (nlarray.h) */
    charge(gs, (int64_t)a->buffer->size + LNL_ARRAY_CHARGE);
}

void lnl_callArguments(lua_State *L) {
  int k, top = lua_gettop(L);
  for (k = 1; k <= top; k++)
    if (lua_type(L, k) == LUA_TUSERDATA) {
      nl_Array *a = lnl_testArray(L, k);
      if (a != NULL)
        lnl_callReceived(L, a);
    }
}

void lnl_callBegin(lua_State *L, lnl_Call *call, const char *fname) {
  lnl_GcState *gs = needState(L);
  lnl_callArguments(L);         /* before the test */
  call->L = L;
  call->fname = fname;
  call->gc = gs;
  call->lowMemory.fn = lowMemory;
  call->lowMemory.ud = call;
  call->nheld = 0;
  call->held = NULL;
  if (gs->since > triggerOf(gs) && lua_gc(L, LUA_GCISRUNNING) == 1)
    (void)collect(L, gs);
}

void lnl_callCharge(lnl_Call *call, int64_t bytes) {
  charge(call->gc, bytes);
}

void lnl_callHold(lnl_Call *call, int n, const int *args,
                  nl_Array *const ops[]) {
  int k;
  for (k = 0; k < n; k++)                       /* may raise: nothing is
                                                   held yet */
    lnl_checkArray(call->L, args[k], call->fname);
  for (k = 0; k < n; k++)                       /* cannot raise, unlike a
                                                   second lnl_checkArray */
    nl_arrayClone(ops[k], (const nl_Array *)lua_touserdata(call->L,
                                                           args[k]));
  call->nheld = n;
  call->held = ops;
}

void lnl_callDrop(lnl_Call *call) {
  int k;
  for (k = 0; k < call->nheld; k++)
    nl_arrayRelease(call->held[k]);
  call->nheld = 0;
  call->held = NULL;
}

/* ---- config, gcoptions, memstats ---------------------------------------- */

/***
Memory.
numlu's arrays keep their data outside Lua, where Lua's collector does not
see them; numlu counts their bytes itself and runs a full collection when
needed. `A:free()` and `<close>` release an array at once.
@section memory
*/

static void setInteger(lua_State *L, const char *name, int64_t v) {
  lua_pushinteger(L, (lua_Integer)v);
  lua_setfield(L, -2, name);
}

/* Pushes the settings of gs as a table */
static void pushSettings(lua_State *L, const lnl_GcState *gs) {
  lua_createtable(L, 0, 3);
  setInteger(L, "threshold", gs->threshold);
  lua_pushnumber(L, (lua_Number)gs->factor);
  lua_setfield(L, -2, "factor");
  setInteger(L, "cap", gs->cap);
}

static const lnl_Option gcOpts[] = {
  {"threshold", LNL_OPT_INTEGER, NULL},
  {"factor", LNL_OPT_NUMBER, NULL},
  {"cap", LNL_OPT_INTEGER, NULL},
  {NULL, 0, NULL}
};

/* An integer option >= 0 of the function fname, or the old value */
static int64_t bytesOption(lua_State *L, const char *fname,
                           const lnl_OptValue *v, const char *name,
                           int64_t old) {
  if (v->type == 0)
    return old;
  if (v->i < 0)
    lnl_error(L, fname, "option '%s' must be >= 0, got %I", name,
              (LUAI_UACINT)v->i);
  return (int64_t)v->i;
}

static const lnl_Option configOpts[] = {
  {"keep_bytes", LNL_OPT_INTEGER, NULL},
  {NULL, 0, NULL}
};

/***
Sets or queries what applies to the whole process, all lanes included.
numlu keeps the memory of released arrays for the next arrays of about the
same size instead of giving it back to the system: memory that comes fresh
from the system has to be mapped and cleared page by page, which on Windows
takes longer than adding two arrays. `keep_bytes` is the most it keeps. It
gives kept memory back when the limit is exceeded (what was released first
goes first), when nobody has used it while numlu released 4 times the
limit, and before an allocation fails. `numlu.config{keep_bytes = 0}` gives
everything back at once and keeps nothing from then on. An array needs 64
bytes more than its data and is rounded up by at most 1/16, so an array of
64 MB or more is not kept by default; a loop over such arrays gains from a
higher limit, or from `{out = A}`. `numlu.memstats()` shows what is kept.
NumPy: – (keeps only small blocks) · Fortran: –
@function config
@tparam[opt] table opts `keep_bytes` (an integer ≥ 0, default 64 MB
= 67108864); without the table it only queries
@treturn table the settings before the call: `{keep_bytes}`
@raise an `error()` for an unknown option and a negative value
@usage local old = numlu.config{keep_bytes = 512 * 2^20}
-- ... a loop over arrays of 100 MB
numlu.config(old)
*/
static int l_config(lua_State *L) {
  static const char fname[] = "numlu.config";
  int64_t old = nl_keepLimit();
  lnl_OptValue v[1];
  if (lnl_checkOptions(L, 1, fname, configOpts, v) > 0)
    nl_setKeepLimit(bytesOption(L, fname, &v[0], "keep_bytes", old));
  lua_createtable(L, 0, 1);
  setInteger(L, "keep_bytes", old);
  return 1;
}

/***
Sets or queries when numlu runs a full collection.
numlu counts the bytes of the arrays a Lua state creates (each array also
with 128 bytes for its object) and, at the start of the next function of
numlu, runs `collectgarbage("collect")` once they exceed
`min(max(threshold, factor × heap), cap)`, `heap` being the size of Lua's
heap right after numlu's last full collection (0 before the first one).
So a loop over large temporary arrays frees them in time, and a state
with a large Lua heap does not collect too often. numlu collects only
while Lua's collector runs: not after `collectgarbage("stop")`, and not
inside a finalizer. When an allocation fails, numlu collects once and
tries again (also with a stopped collector), and only then raises
`not enough memory`. The settings belong to the Lua state; a new lane
starts with the defaults. Element access (`A[k]`, `#A`, the fields) never
collects.
NumPy: – (Python frees arrays by reference counting) · Fortran: –
@function gcoptions
@tparam[opt] table opts `threshold` (bytes, an integer ≥ 0, default 64 MB
= 67108864), `factor` (a number ≥ 0, default 2), `cap` (bytes, an
integer ≥ 0, default 1 GB = 1073741824); the options not given keep their
values; without the table it only queries
@treturn table the settings before the call: `{threshold, factor, cap}`
@raise an `error()` for an unknown option, a negative value and a factor
that is not finite
@usage local old = numlu.gcoptions{threshold = 256 * 2^20}
-- ... work with large temporaries
numlu.gcoptions(old)
*/
static int l_gcoptions(lua_State *L) {
  static const char fname[] = "numlu.gcoptions";
  lnl_GcState *gs = needState(L), old = *gs;
  lnl_OptValue v[3];
  int64_t threshold, cap;
  double factor = gs->factor;
  if (lnl_checkOptions(L, 1, fname, gcOpts, v) > 0) {
    threshold = bytesOption(L, fname, &v[0], "threshold", gs->threshold);
    if (v[1].type != 0) {
      factor = (double)v[1].n;
      if (!(isfinite(factor) && factor >= 0.0))
        return lnl_error(L, fname, "option 'factor' must be finite and "
                         ">= 0, got %s", lnl_pushNumber(L, factor));
    }
    cap = bytesOption(L, fname, &v[2], "cap", gs->cap);
    gs->threshold = threshold;
    gs->factor = factor;
    gs->cap = cap;
  }
  pushSettings(L, &old);
  return 1;
}

static const lnl_Option memOpts[] = {
  {"reset", LNL_OPT_BOOLEAN, NULL},
  {NULL, 0, NULL}
};

/***
Reports numlu's memory.
The counters `live_*`, `peak_*` and `foreign_*` are those of the whole
process (all lanes); `live_*` count numlu's own memory blocks (the data
of every array with a record of 64 bytes, rounded up to 64 bytes, the
work memory of a running function and the handles with which other modules
hold arrays), `foreign_*` the memory of other modules that arrays use
without a copy (C API). Both are 0 once every array and every handle is
gone, which is what a leak test checks. `kept_*` is memory of released
arrays that numlu keeps for the next ones, also of the whole process
(`numlu.config`). `since_gc` and
`gc_trigger` belong to the calling Lua state: the bytes counted since
numlu's last full collection, and the amount above which the next
function of numlu collects (`numlu.gcoptions`). With `{reset = true}` the
peak values are set to the live values after the table is filled, so
the table still holds the peaks of the phase that ended.
NumPy: – (`tracemalloc` counts NumPy's memory) · Fortran: –
@function memstats
@tparam[opt] table opts `{reset = true}` resets the peak values
@treturn table the fields `live_bytes`, `live_buffers`, `peak_bytes`,
`peak_buffers`, `kept_bytes`, `kept_buffers`, `foreign_bytes`,
`foreign_buffers`, `since_gc` and `gc_trigger`, all integers
@usage local before = numlu.memstats().live_bytes
do local A <close> = numlu.zeros(1000) end
assert(numlu.memstats().live_bytes == before)
*/
static int l_memstats(lua_State *L) {
  lnl_GcState *gs = needState(L);
  lnl_OptValue v[1];
  nl_MemStats m;
  nl_ForeignStats f;
  lnl_checkOptions(L, 1, "numlu.memstats", memOpts, v);
  nl_memStats(&m);
  nl_bufferForeignStats(&f);
  lua_createtable(L, 0, 10);
  setInteger(L, "live_bytes", m.liveBytes);
  setInteger(L, "live_buffers", m.liveBuffers);
  setInteger(L, "peak_bytes", m.peakBytes);
  setInteger(L, "peak_buffers", m.peakBuffers);
  setInteger(L, "kept_bytes", m.keptBytes);
  setInteger(L, "kept_buffers", m.keptBuffers);
  setInteger(L, "foreign_bytes", f.liveBytes);
  setInteger(L, "foreign_buffers", f.liveBuffers);
  setInteger(L, "since_gc", gs->since);
  setInteger(L, "gc_trigger", triggerOf(gs));
  if (v[0].type != 0 && v[0].b)
    nl_memResetPeaks();
  return 1;
}

#if defined(LNL_TEST_HOOKS)
/* numlu.__testuse(A) or numlu.__testuse({A}), only in the test copy of
   the module: a binding function that holds one array as the operand of
   a core call that does nothing, as a reduction would (task bind-lanes,
   #254); an array inside a table at argument 1 (t[1]) is reached only
   after lnl_callBegin, through lnl_checkArray. Returns the number of
   elements of the operand, read from its held copy. */
static int l_testuse(lua_State *L) {
  static const char fname[] = "numlu.__testuse";
  lnl_Call call;
  nl_ArrayStore store;
  nl_Array *op = &store.a;
  int arg = 1;
  int64_t count;
  lnl_callBegin(L, &call, fname);
  if (lua_type(L, 1) == LUA_TTABLE) {
    lua_geti(L, 1, 1);
    arg = lua_gettop(L);
  }
  lnl_checkArray(L, arg, fname);
  lnl_callHold(&call, 1, &arg, &op);
  count = nl_arrayCount(op);
  lnl_callDrop(&call);
  lua_pushinteger(L, (lua_Integer)count);
  return 1;
}

/* numlu.__testrefs(A), only in the test copy: the number of references to
   the buffer of A now, one per array object on it in any lane and one per
   operand held by a running call (task api-linear, #164, #259) */
static int l_testrefs(lua_State *L) {
  nl_Array *a = lnl_checkArray(L, 1, "numlu.__testrefs");
  lua_pushinteger(L, (lua_Integer)nl_bufferRefs(a->buffer));
  return 1;
}

/* numlu.__testinternal(), only in the test copy: a new userdata of the
   kind "numlu test object" whose metatable has the __lanesconvert of
   lnl_lanesRefuse, as the internal userdata of later tasks (random
   generators) will (#254) */
static int l_testinternal(lua_State *L) {
  lua_newuserdatauv(L, 1, 0);
  if (luaL_newmetatable(L, "numlu test object"))
    lnl_lanesRefuse(L, -1, "a numlu test object");
  lua_setmetatable(L, -2);
  return 1;
}

/* numlu.__testprocess(), only in the test copy: the memory of the
   process, {resident = bytes, private = bytes} (nl_testProcessMemory),
   for the long loops of test/lua/process/lanes_long_spec.lua (task
   test-lanes, #255); raises if the system does not tell */
static int l_testprocess(lua_State *L) {
  int64_t resident, priv;
  if (!nl_testProcessMemory(&resident, &priv))
    return luaL_error(L, "numlu.__testprocess: the system does not tell "
                      "the memory of the process");
  lua_createtable(L, 0, 2);
  setInteger(L, "resident", resident);
  setInteger(L, "private", priv);
  return 1;
}

/* numlu.__testfailalloc(n), only in the test copy of the module
   (src/binding/CMakeLists.txt): the n-th allocation attempt of nl_alloc
   from now on fails once (nl_testFailAlloc, design #199); 0 switches it
   off */
static int l_testfailalloc(lua_State *L) {
  nl_testFailAlloc((int64_t)luaL_checkinteger(L, 1));
  return 0;
}
#endif

const luaL_Reg lnl_callFuncs[] = {
  {"config", l_config},
  {"gcoptions", l_gcoptions},
  {"memstats", l_memstats},
#if defined(LNL_TEST_HOOKS)
  {"__testfailalloc", l_testfailalloc},
  {"__testinternal", l_testinternal},
  {"__testprocess", l_testprocess},
  {"__testrefs", l_testrefs},
  {"__testuse", l_testuse},
#endif
  {NULL, NULL}
};
