/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlmodule.c - luaopen_numlu, the module table and its strict
** metatables (task bind-module; see lnlmodule.h)
*/

/***
N-D arrays for Lua, part of OneLuaPro.

`require "numlu"` loads the core and every C submodule at once
(`numlu.linalg`, `numlu.blas`, `numlu.lapack`, `numlu.fft`,
`numlu.random`, `numlu.stats`, `numlu.io`, `numlu.signal`);
`require "numlu.linalg"` and so on give the same tables. `numlu.testing`
is a Lua file and is loaded only through `require "numlu.testing"`.
`require "numlu"` also loads lcomplex, whose values are numlu's complex
scalars (`numlu.complex`).

The module tables are strict: reading a field that does not exist raises
an error instead of returning `nil`, with a hint where numlu knows one
(`numlu.zeross does not exist; did you mean numlu.zeros?`,
`numlu.matmul does not exist; did you mean numlu.linalg.matmul?`,
`numlu.arange does not exist; use numlu.seq (stop is inclusive)`), and
adding a field raises an error too. `rawget(numlu, name)` tests for a
field without an error. Only `numlu.features` is a plain table.
@module numlu
*/

#include "lnlmodule.h"

#include <stdint.h>
#include <string.h>
#if defined(LNL_TEST_HOOKS)
#include <time.h>
#endif

#include "bebase.h"
#include "lnlarray.h"
#include "lnlcall.h"
#include "lnlcapi.h"
#include "lnlcomplex.h"
#include "lnlelem.h"
#include "lnlhint.h"
#include "nlstatus.h"

#if !defined(LNL_VERSION)
#error "LNL_VERSION (the version of numlu) comes from CMake"
#endif

/* ---- The process-wide step (design section 6, #233; G65) --------------
** Runs once per process through nl_once, whatever state and thread call
** luaopen_numlu first: the backend's part (be_init: the pin of the module,
** numlu's own xerbla, the key of the thread-exit hook, which it arms in
** the calling thread) and on Linux the "C" locale of the text functions
** (nl_textInit). It calls no Lua function and raises nothing; it stores
** the name of the step that failed, and every luaopen_numlu afterwards,
** in every state of the process, raises the same error without a retry.
** Apart from mkl_set_xerbla nothing of MKL runs, not even a version
** query, which would block a later mkl_cbwr_set (#186, #213). */

static nl_OnceFlag stepOnce = NL_ONCE_INIT;

/* Written only by processStep, read after nl_once, which makes it
   visible: NULL, or the name of the step that failed */
static const char *stepFailed;

static void processStep(void) {
  const char *step = NULL;
  if (be_init(&step) != NL_OK) {
    stepFailed = step != NULL ? step : "the backend";
    return;
  }
  if (!nl_textInit()) {
    stepFailed = "the \"C\" locale";
    return;
  }
#if defined(LNL_TEST_FAIL_STEP)
  /* the test copy of the module (test/lua/CMakeLists.txt): a step that
     always fails, after the real ones have run */
  stepFailed = "the test step LNL_TEST_FAIL_STEP";
#endif
}

#if defined(LNL_TEST_HOOKS)
/* The test copy of the module counts what every luaopen_numlu and the
   step do, for numlu.__teststep() (task val-port, val-require, #233,
   #269). The step takes 50 ms longer there, so that simultaneous calls
   really meet it unfinished. */
static nl_AtomicI64 testRuns, testOpens, testInFlight, testMaxInFlight,
  testIncomplete;
static int testStepDone;        /* plain, like stepFailed: nl_once must
                                   make it visible */

static void testStep(void) {
  struct timespec t0, t;
  nl_atomicFetchAdd(&testRuns, 1);
  (void)timespec_get(&t0, TIME_UTC);
  do {
    (void)timespec_get(&t, TIME_UTC);
  } while ((double)(t.tv_sec - t0.tv_sec) * 1e3
           + (double)(t.tv_nsec - t0.tv_nsec) * 1e-6 < 50.0);
  processStep();
  testStepDone = 1;
}

static void loadStep(void) {
  int64_t now = nl_atomicFetchAdd(&testInFlight, 1) + 1;
  int64_t most = nl_atomicLoad(&testMaxInFlight);
  while (now > most
         && !nl_atomicCompareExchange(&testMaxInFlight, &most, now)) {
  }
  nl_atomicFetchAdd(&testOpens, 1);
  nl_once(&stepOnce, testStep);
  if (!testStepDone)
    nl_atomicFetchAdd(&testIncomplete, 1);
  nl_atomicFetchAdd(&testInFlight, -1);
}

/* numlu.__teststep(), only in the test copy: runs of the process-wide
   step, calls of luaopen_numlu, the most of them in the step at the same
   time, and those that went on before the step was complete */
static int l_teststep(lua_State *L) {
  lua_pushinteger(L, (lua_Integer)nl_atomicLoad(&testRuns));
  lua_pushinteger(L, (lua_Integer)nl_atomicLoad(&testOpens));
  lua_pushinteger(L, (lua_Integer)nl_atomicLoad(&testMaxInFlight));
  lua_pushinteger(L, (lua_Integer)nl_atomicLoad(&testIncomplete));
  return 4;
}
#else
static void loadStep(void) {
  nl_once(&stepOnce, processStep);
}
#endif

/* ---- Strict tables (design section 8, #25, #97, #159, #246) ------------ */

/* The submodules in the order of the module structure (design section
   4): field of numlu, function list */
static const struct {
  const char *field;
  const luaL_Reg *funcs;
} subs[] = {
  {"linalg", lnl_linalgFuncs},
  {"blas", lnl_blasFuncs},
  {"lapack", lnl_lapackFuncs},
  {"fft", lnl_fftFuncs},
  {"random", lnl_randomFuncs},
  {"stats", lnl_statsFuncs},
  {"io", lnl_ioFuncs},
  {"signal", lnl_signalFuncs},
};
#define NSUBS ((int)(sizeof subs / sizeof subs[0]))

/* Known NumPy names, read only when a field is missing; kept in step
   with the migration page (#159, #180) */
static const struct {
  const char *name, *use, *note;
} numpyHints[] = {
  {"arange", "numlu.seq", " (stop is inclusive)"},
  {"argmax", "numlu.maxloc", ""},
  {"concatenate", "numlu.concat", ""},
  {"frombuffer", "numlu.io.frombytes", ""},
  {"matrix_rank", "numlu.linalg.rank", ""},
  {"set_printoptions", "numlu.printoptions", ""},
  {"trapezoid", "numlu.trapz", ""},
};

/* Registry key of the metatable of the core table, by which
   lnl_openSub recognizes numlu's table in package.loaded["numlu"] */
static const char coreMtKey = 0;

/* At most this many names in one "did you mean" */
#define HINT_SHOW 3

/* A proposed name: distance, rank of its table (0 the table that was
   indexed, 1 the core, 2 + i the submodule subs[i]) and the field */
typedef struct Cand {
  int d, rank;
  const char *name;
} Cand;

static int candBefore(const Cand *a, const Cand *b) {
  if (a->d != b->d)
    return a->d < b->d;
  if (a->rank != b->rank)
    return a->rank < b->rank;
  return strcmp(a->name, b->name) < 0;
}

/* Keeps the HINT_SHOW first candidates in order (independent of the
   order in which lua_next visits the fields) */
static void keepCand(Cand *best, int *n, int d, int rank,
                     const char *name) {
  Cand c;
  int i;
  c.d = d;
  c.rank = rank;
  c.name = name;
  if (*n == HINT_SHOW && !candBefore(&c, &best[HINT_SHOW - 1]))
    return;
  i = *n < HINT_SHOW ? (*n)++ : HINT_SHOW - 1;
  while (i > 0 && candBefore(&c, &best[i - 1])) {
    best[i] = best[i - 1];
    i--;
  }
  best[i] = c;
}

/* Adds the qualified name of table rank to the buffer (qual is the name
   of the table that was indexed) */
static void addTableName(luaL_Buffer *b, const char *qual, int rank) {
  if (rank == 0) {
    luaL_addstring(b, qual);
  } else {
    luaL_addstring(b, "numlu");
    if (rank > 1) {
      luaL_addchar(b, '.');
      luaL_addstring(b, subs[rank - 2].field);
    }
  }
}

/* "; did you mean A, B or C?" */
static void addCands(luaL_Buffer *b, const char *qual, const Cand *c,
                     int n) {
  int i;
  luaL_addstring(b, "; did you mean ");
  for (i = 0; i < n; i++) {
    if (i > 0)
      luaL_addstring(b, i == n - 1 ? " or " : ", ");
    addTableName(b, qual, c[i].rank);
    luaL_addchar(b, '.');
    luaL_addstring(b, c[i].name);
  }
  luaL_addchar(b, '?');
}

/* Scans the table at index t (rank) for the field key: exact matches
   (only in other tables) and close names, which the caller filters by
   distance afterwards */
static void scanTable(lua_State *L, int t, int rank, const char *key,
                      size_t klen, Cand *exact, int *nExact,
                      Cand *close, int *nClose) {
  int limit = lnl_hintLimit(klen);
  lua_pushnil(L);
  while (lua_next(L, t) != 0) {
    lua_pop(L, 1);                              /* the value */
    if (lua_type(L, -1) == LUA_TSTRING) {       /* never lua_tolstring on
                                                   another key type */
      size_t len;
      const char *name = lua_tolstring(L, -1, &len);
      if (len >= 2 && name[0] == '_' && name[1] == '_')
        continue;                               /* internal (__array_mt) */
      if (len == klen && memcmp(name, key, len) == 0) {
        if (rank != 0)
          keepCand(exact, nExact, 0, rank, name);
      } else {
        int d = lnl_hintDistance(key, klen, name, len);
        if (d <= limit)
          keepCand(close, nClose, d, rank, name);
      }
    }
  }
}

/* __index of every module table: the field does not exist. Upvalues: the
   qualified name of the table ("numlu", "numlu.linalg") and the core
   table. Raises with the position of the Lua code that read the
   field. */
static int l_strictIndex(lua_State *L) {
  const char *qual = lua_tostring(L, lua_upvalueindex(1));
  int core = lua_upvalueindex(2), i, msg, nExact = 0, nClose = 0;
  Cand exact[HINT_SHOW], close[HINT_SHOW];
  const char *key;
  size_t klen;
  luaL_Buffer b;
  if (lua_type(L, 2) != LUA_TSTRING) {
    luaL_where(L, 1);
    lua_pushfstring(L, "%s has no field with a key of type %s", qual,
                    luaL_typename(L, 2));
    lua_concat(L, 2);
    return lua_error(L);
  }
  key = lua_tolstring(L, 2, &klen);
  luaL_buffinit(L, &b);
  luaL_where(L, 1);
  luaL_addvalue(&b);
  luaL_addstring(&b, qual);
  luaL_addchar(&b, '.');
  luaL_addlstring(&b, key, klen);
  luaL_addstring(&b, " does not exist");
  /* 1. numlu.testing is a Lua file of its own (#164) */
  if (lua_rawequal(L, 1, core) && strcmp(key, "testing") == 0) {
    luaL_addstring(&b, "; use require \"numlu.testing\"");
    luaL_pushresult(&b);
    return lua_error(L);
  }
  /* 2. a known NumPy name (#159) */
  for (i = 0; i < (int)(sizeof numpyHints / sizeof numpyHints[0]); i++)
    if (strcmp(key, numpyHints[i].name) == 0) {
      luaL_addstring(&b, "; use ");
      luaL_addstring(&b, numpyHints[i].use);
      luaL_addstring(&b, numpyHints[i].note);
      luaL_pushresult(&b);
      return lua_error(L);
    }
  /* 3. the name in another table, 4. a close name in any table: the
     indexed table first, then the core, then the submodules; never in
     numlu.complex, the module of lcomplex, whose abs, sqrt, exp ... would
     be proposed beside numlu's own functions (#247). The scan needs
     stack slots of its own, so the buffer is finished first and
     continued afterwards. */
  luaL_pushresult(&b);
  msg = lua_gettop(L);                          /* the message so far */
  luaL_checkstack(L, 4, NULL);
  scanTable(L, 1, 0, key, klen, exact, &nExact, close, &nClose);
  if (!lua_rawequal(L, 1, core))
    scanTable(L, core, 1, key, klen, exact, &nExact, close, &nClose);
  for (i = 0; i < NSUBS; i++) {
    lua_pushstring(L, subs[i].field);
    if (lua_rawget(L, core) == LUA_TTABLE && !lua_rawequal(L, -1, 1))
      scanTable(L, lua_gettop(L), 2 + i, key, klen, exact, &nExact, close,
                &nClose);
    lua_pop(L, 1);
  }
  luaL_buffinit(L, &b);
  lua_pushvalue(L, msg);
  luaL_addvalue(&b);
  if (nExact > 0) {
    addCands(&b, qual, exact, nExact);
  } else if (nClose > 0) {
    int n = 1;
    while (n < nClose && close[n].d == close[0].d)
      n++;
    addCands(&b, qual, close, n);
  }
  luaL_pushresult(&b);
  return lua_error(L);
}

/* __newindex of every module table: a new field. Upvalue: the qualified
   name of the table. A field that exists is replaced by Lua without
   asking; a table cannot prevent that without a proxy, which lanes could
   not walk (design section 6). */
static int l_strictNewindex(lua_State *L) {
  const char *qual = lua_tostring(L, lua_upvalueindex(1));
  luaL_where(L, 1);
  if (lua_type(L, 2) == LUA_TSTRING)
    lua_pushfstring(L, "cannot add the field %s.%s; the module tables of "
                    "numlu take no new fields (use a table of your own)",
                    qual, lua_tostring(L, 2));
  else
    lua_pushfstring(L, "cannot add a key of type %s to %s; the module "
                    "tables of numlu take no new fields (use a table of "
                    "your own)", luaL_typename(L, 2), qual);
  lua_concat(L, 2);
  return lua_error(L);
}

/* Gives the table at index t a strict metatable for the qualified name
   qual (core at index core) and leaves the metatable on the stack */
static void setStrict(lua_State *L, int t, int core, const char *qual) {
  lua_createtable(L, 0, 2);                     /* mt */
  lua_pushstring(L, qual);
  lua_pushvalue(L, core);
  lua_pushcclosure(L, l_strictIndex, 2);
  lua_setfield(L, -2, "__index");
  lua_pushstring(L, qual);
  lua_pushcclosure(L, l_strictNewindex, 1);
  lua_setfield(L, -2, "__newindex");
  lua_pushvalue(L, -1);
  lua_setmetatable(L, t);
}

/* ---- Functions of the core table ------------------------------------- */

/***
Tests whether a value is a numlu array.
Never raises an error; a view is an array too, and so is a released
array. The metatable of the arrays is internal and no public way to test:
a userdata that only carries it is no array.
NumPy: `isinstance(x, np.ndarray)` · Fortran: –
@function isarray
@param x any value
@treturn boolean `true` for a numlu array (a view too), `false` for any
other value
@usage if numlu.isarray(x) then print(x.shape) end
*/
static int l_isarray(lua_State *L) {
  lua_pushboolean(L, lnl_testArray(L, 1) != NULL);
  return 1;
}

static const luaL_Reg coreFuncs[] = {
  {"isarray", l_isarray},
#if defined(LNL_TEST_HOOKS)
  {"__teststep", l_teststep},
#endif
  {NULL, NULL}
};

/***
Version of numlu, `"numlu MAJOR.MINOR.PATCH"`, e.g. `"numlu 0.1.0"`.
NumPy: `np.__version__` · Fortran: –
@field _VERSION
*/

/***
Name and version of the linked backend, e.g. `"MKL 2026.1"`: major
version and update of oneMKL as it was linked, taken at compile time
(numlu calls nothing from MKL to load).
NumPy: `np.show_config()` · Fortran: –
@field _BACKEND
*/

/***
A positive quiet NaN (bit pattern `0x7FF8000000000000`) as a Lua number,
e.g. for `A:fill(numlu.nan, {mask = M})`. `0/0` gives a NaN with the sign
bit set on x86; for Inf use `math.huge`.
NumPy: `np.nan` · Fortran: `ieee_value(x, ieee_quiet_nan)`
@field nan
*/

/***
The module of lcomplex, the type of numlu's complex scalars: the value
`require "lcomplex"` returned, its metatable "complex number" with
`cmplx`, `real`, `imag`, `abs` and the other functions of lcomplex.
`numlu.complex.cmplx(re, im)` makes a value (so does `new(re, im)` from
lcomplex 1.2.1 on). Through this field `lanes.require "numlu"` registers
lcomplex's functions too, so that lcomplex values pass between lanes.
`require "numlu"` fails if lcomplex cannot be loaded or its values do not
have the layout numlu expects.
NumPy: `np.complex128` (the scalar type) · Fortran: `cmplx`
@field complex
*/

/***
Build options as Booleans: `if numlu.features.hdf5 then … end`. A plain
table: a misspelled name gives `nil` here, not an error.
NumPy: `np.show_config()` · Fortran: –
@table features
@field hdf5 `io.h5read`, `io.h5write` and MAT v7.3 (phase 6; `false`)
*/

/* ---- luaopen_numlu ------------------------------------------------------ */

static NL_NOINLINE int openCore(lua_State *L) {
  uint64_t nanBits = UINT64_C(0x7FF8000000000000);
  double nan;
  int lcx, core, loaded, i;
  loadStep();
  if (stepFailed != NULL)
    return luaL_error(L, "numlu: loading failed in the process-wide step "
                      "(%s); it is not retried in this process",
                      stepFailed);
  /* lcomplex, checked in every state before numlu touches
     package.loaded (#91, #247) */
  lnl_complexLoad(L);                           /* lcomplex */
  lcx = lua_gettop(L);
  /* the counters of numlu's own byte accounting in this state (#253) */
  lnl_callOpen(L);
  lua_createtable(L, 0, 48 + NSUBS);           /* lcomplex numlu */
  core = lua_gettop(L);
  luaL_setfuncs(L, coreFuncs, 0);
  luaL_setfuncs(L, lnl_createFuncs, 0);
  luaL_setfuncs(L, lnl_compareFuncs, 0);
  luaL_setfuncs(L, lnl_viewFuncs, 0);
  luaL_setfuncs(L, lnl_copyFuncs, 0);
  luaL_setfuncs(L, lnl_joinFuncs, 0);
  luaL_setfuncs(L, lnl_elemFuncs, 0);
  luaL_setfuncs(L, lnl_selectFuncs, 0);
  luaL_setfuncs(L, lnl_reduceFuncs, 0);
  luaL_setfuncs(L, lnl_sortFuncs, 0);
  luaL_setfuncs(L, lnl_indexFuncs, 0);
  luaL_setfuncs(L, lnl_printFuncs, 0);
  luaL_setfuncs(L, lnl_callFuncs, 0);
  /* numlu.complex, through which lanes.require "numlu" registers
     lcomplex's functions too (design section 6, #224) */
  lua_pushvalue(L, lcx);
  lua_setfield(L, core, "complex");
  lua_pushstring(L, "numlu " LNL_VERSION);
  lua_setfield(L, core, "_VERSION");
  lua_pushstring(L, be_name());
  lua_setfield(L, core, "_BACKEND");
  memcpy(&nan, &nanBits, sizeof nan);
  lua_pushnumber(L, nan);
  lua_setfield(L, core, "nan");
  lua_createtable(L, 0, 1);                     /* numlu.features */
  lua_pushboolean(L, 0);                        /* NUMLU_WITH_HDF5 (#74) */
  lua_setfield(L, -2, "hdf5");
  lua_setfield(L, core, "features");
  /* the metatable of the arrays, which lanes finds through the module
     table (design section 6), with its metamethods and the
     methods (#252, #253) */
  luaL_newmetatable(L, LNL_ARRAY_MT);
  lnl_arrayMeta(L, -1);
  lua_setfield(L, core, "__array_mt");
  /* the core into package.loaded first, then the submodules (#223) */
  luaL_getsubtable(L, LUA_REGISTRYINDEX, LUA_LOADED_TABLE);
  loaded = lua_gettop(L);
  lua_pushvalue(L, core);
  lua_setfield(L, loaded, "numlu");
  for (i = 0; i < NSUBS; i++) {
    int sub, name;
    lua_newtable(L);
    sub = lua_gettop(L);
    luaL_setfuncs(L, subs[i].funcs, 0);
    lua_pushfstring(L, "numlu.%s", subs[i].field);
    name = lua_gettop(L);
    setStrict(L, sub, core, lua_tostring(L, name));
    lua_pushvalue(L, sub);
    lua_setfield(L, core, subs[i].field);
    lua_pushvalue(L, sub);
    lua_setfield(L, loaded, lua_tostring(L, name));
    lua_settop(L, loaded);
  }
  lua_pop(L, 1);                                /* numlu */
  /* strict last, so that the fields above went in without __newindex */
  setStrict(L, core, core, "numlu");
  lua_rawsetp(L, LUA_REGISTRYINDEX, &coreMtKey);
  /* the function table for other C modules (numlu.h, #266) */
  lnl_capiOpen(L);
  return 1;
}

NL_EXPORT int luaopen_numlu(lua_State *L) {
  return openCore(L);
}

int lnl_openSub(lua_State *L, const char *field) {
  luaL_requiref(L, "numlu", openCore, 0);       /* numlu */
  lua_rawgetp(L, LUA_REGISTRYINDEX, &coreMtKey);
  if (!lua_istable(L, -2) || !lua_getmetatable(L, -2)
      || !lua_rawequal(L, -1, -2))
    return luaL_error(L, "numlu.%s: package.loaded[\"numlu\"] is not the "
                      "module table of numlu", field);
  lua_pop(L, 2);                                /* numlu */
  lua_pushstring(L, field);
  lua_rawget(L, -2);                            /* numlu sub */
  return 1;
}
