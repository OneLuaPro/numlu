/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** fval: the val-foreign prototype (PLAN.md, phase 0; design sections 4
** and 6, #56, #108, #192, #195). It stands in for numlu where foreign
** buffers are concerned; val-port moves the programs onto the real numlu.
**
** - A buffer is numlu's own memory (fval.new) or foreign memory handed
**   over through the C API entry fromForeign (fval_capi.h): data pointer,
**   dtype, shape, strides, flags, release callback and context. An array
**   is a view on a buffer: data pointer of element 1, dtype, shape,
**   strides in bytes (signed), flags. A reference count on the buffer;
**   the last reference calls the release callback (any thread, no Lua).
** - fromForeign follows the contract of design section 4: ownership on
**   entry (every raise calls release exactly once before), alignment by
**   base type, strides multiples of the element size, stride 0 only with
**   FVAL_READONLY, read-only on the buffer, release == NULL for static
**   memory. It pins the module of the callback, or without a callback
**   the module that contains data (GetModuleHandleExW with FROM_ADDRESS
**   | PIN; dladdr and dlopen with RTLD_NOLOAD | RTLD_NODELETE); a module
**   that cannot be pinned is accepted (#195).
** - The parts that can raise (threshold GC, header, buffer record) run in
**   a protected call, so a memory error reaches release first.
** - Accounting as in rbuf.c, reduced: foreign bytes do not count towards
**   the live bytes but towards the counter "allocated since the last full
**   cycle" (#108), with 128 bytes per array object; received arrays are
**   charged on first use (#201). lowMemory runs the emergency GC.
** - For the measurements only: pinning can be switched off, and a guard
**   then checks before the release whether the module of the callback is
**   still loaded and skips the call if not (numlu has no such check);
**   fval.instate runs a chunk in a new Lua state and closes it, so that a
**   module loaded only there is unloaded; fval.withoutmemory makes every
**   allocation of Lua fail during a call.
**
** Lua API:
**   fval.new(n)              own float64 array 1, 2, ..., n
**   fval.isarray(x)
**   fval.memstats()          {live_buffers, live_bytes, live_foreign,
**                            foreign_bytes, foreign_created, releases,
**                            skipped, pinned, not_pinned, states, since,
**                            collections, charged}; since, collections
**                            and charged belong to the calling state
**   fval.config{pin, guard, charge, foreigncharge, threshold, exitreport,
**               nocrashbox}  pin and guard process-wide, the others per
**                            state; nocrashbox (Windows) switches off the
**                            error dialog of a crash
**   fval.where(A)            "loaded", "gone" or "none" (nothing to pin)
**                            for the module of the callback (without a
**                            callback: of data), and whether it was pinned
**   fval.instate(code)       runs code in a new state with the same
**                            package.path and package.cpath; code returns
**                            an array, which is transferred like
**                            __lanesclone; then closes the state
**   fval.withoutmemory(f, ...)  pcall(f, ...) with every growing
**                            allocation of Lua failing
**   fval.clock()             monotonic clock in seconds
**   fval.__array_mt          the metatable (lanes looks it up by name)
**   A[k], A[k] = v, A(i, j, ...), #A   elements (k in column order)
**   A:sum()                  sum (complex: real and imaginary part)
**   A:flip()                 view with every axis reversed
**   A:t()                    transposed view (2-D)
**   A:writable()             view without the read-only flag of the view
**                            (numlu has no such function; it shows the
**                            flag on the buffer)
**   A:fill(v), A:free(), A:info()
*/

#include <inttypes.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>              /* dladdr: _GNU_SOURCE (CMake) */
#endif

#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"

#include "fval_capi.h"

#if defined(_WIN32)
#define FVAL_EXPORT __declspec(dllexport)
#else
#define FVAL_EXPORT __attribute__((visibility("default")))
#endif

/* The exported function only calls a static one that is not inlined
   (G59, design #223) */
#if defined(__GNUC__) || defined(__clang__)
#define FVAL_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define FVAL_NOINLINE __declspec(noinline)
#else
#define FVAL_NOINLINE
#endif

#define FVAL_MT "fval.array"
#define FVAL_MAXDIM 4
#define FVAL_RECEIVED 0x100u    /* received, not yet charged (#201) */
#define FVAL_OBJCHARGE 128      /* bytes per array object (#200) */

typedef struct fval_Buffer {
  atomic_llong refs;
  int foreign;
  uint32_t flags;               /* FVAL_READONLY on the buffer */
  int pinned;
  int64_t bytes;                /* own: allocated; foreign: span */
  void *mem;                    /* own: allocation; foreign: data */
  fval_Release release;
  void *ctx;
  const void *module;           /* address whose module was pinned */
} fval_Buffer;

typedef struct fval_Array {
  fval_Buffer *buf;             /* NULL: freed */
  char *data;                   /* element with index 1 in all axes */
  int32_t dtype;
  int32_t ndim;
  uint32_t flags;               /* FVAL_READONLY, FVAL_RECEIVED */
  int64_t shape[FVAL_MAXDIM];
  int64_t strides[FVAL_MAXDIM];
} fval_Array;

typedef struct fval_State {
  int64_t since;                /* allocated since the last full cycle */
  int64_t threshold;
  int64_t collections;
  int64_t charged;
  int charge;                   /* charge received arrays */
  int foreigncharge;            /* foreign bytes count for the trigger */
} fval_State;

/* Process-wide counters and switches */
static atomic_llong liveBuffers, liveBytes, liveForeign, foreignBytes;
static atomic_llong foreignCreated, releases, skipped, pinnedCount;
static atomic_llong notPinned, states;
static atomic_int pinOn = 1, guardOn, exitReportOn;
static atomic_flag onceFlag = ATOMIC_FLAG_INIT;
static const char stateKey = 0;  /* registry key; its address pins */

/* ---- dtypes ---------------------------------------------------------- */

static const struct {
  const char *name;
  int size;
  int align;                    /* complex: of the base type */
} dtypes[] = {
  {NULL, 0, 0},
  {"bool", 1, 1}, {"int8", 1, 1}, {"uint8", 1, 1}, {"int16", 2, 2},
  {"uint16", 2, 2}, {"int32", 4, 4}, {"uint32", 4, 4}, {"int64", 8, 8},
  {"float32", 4, 4}, {"float64", 8, 8}, {"complex64", 8, 4},
  {"complex128", 16, 8}
};

#define FVAL_NDTYPES ((int32_t)(sizeof dtypes / sizeof dtypes[0]))

/* Reads element p as a double (complex: the real part in *re, the
   imaginary part in *im); bool memory: "not equal to 0" */
static void readElement(int32_t dtype, const char *p, double *re,
                        double *im) {
  *im = 0.0;
  switch (dtype) {
  case FVAL_BOOL: *re = *(const uint8_t *)p != 0; break;
  case FVAL_INT8: *re = *(const int8_t *)p; break;
  case FVAL_UINT8: *re = *(const uint8_t *)p; break;
  case FVAL_INT16: *re = *(const int16_t *)p; break;
  case FVAL_UINT16: *re = *(const uint16_t *)p; break;
  case FVAL_INT32: *re = *(const int32_t *)p; break;
  case FVAL_UINT32: *re = *(const uint32_t *)p; break;
  case FVAL_INT64: *re = (double)*(const int64_t *)p; break;
  case FVAL_FLOAT32: *re = *(const float *)p; break;
  case FVAL_FLOAT64: *re = *(const double *)p; break;
  case FVAL_COMPLEX64:
    *re = ((const float *)p)[0];
    *im = ((const float *)p)[1];
    break;
  default:
    *re = ((const double *)p)[0];
    *im = ((const double *)p)[1];
    break;
  }
}

static void writeElement(int32_t dtype, char *p, double v) {
  switch (dtype) {
  case FVAL_BOOL: *(uint8_t *)p = v != 0.0; break;
  case FVAL_INT8: *(int8_t *)p = (int8_t)v; break;
  case FVAL_UINT8: *(uint8_t *)p = (uint8_t)v; break;
  case FVAL_INT16: *(int16_t *)p = (int16_t)v; break;
  case FVAL_UINT16: *(uint16_t *)p = (uint16_t)v; break;
  case FVAL_INT32: *(int32_t *)p = (int32_t)v; break;
  case FVAL_UINT32: *(uint32_t *)p = (uint32_t)v; break;
  case FVAL_INT64: *(int64_t *)p = (int64_t)v; break;
  case FVAL_FLOAT32: *(float *)p = (float)v; break;
  case FVAL_FLOAT64: *(double *)p = v; break;
  case FVAL_COMPLEX64:
    ((float *)p)[0] = (float)v;
    ((float *)p)[1] = 0.0f;
    break;
  default:
    ((double *)p)[0] = v;
    ((double *)p)[1] = 0.0;
    break;
  }
}

/* ---- modules: pin, query --------------------------------------------- */

/* A function pointer as a data address (ISO C has no cast for it) */
static const void *codeAddress(fval_Release f) {
  const void *p;
  memcpy(&p, &f, sizeof p);
  return p;
}

/* Pins the module that contains addr; 0 if no module contains it or the
   module cannot be pinned (on Linux the main program, #195) */
static int pinModule(const void *addr) {
#if defined(_WIN32)
  HMODULE h;
  return GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                            | GET_MODULE_HANDLE_EX_FLAG_PIN,
                            (LPCWSTR)addr, &h) != 0;
#else
  Dl_info info;
  if (dladdr(addr, &info) == 0 || info.dli_fname == NULL)
    return 0;
  /* NOLOAD: only a module that is loaded; NODELETE: never unloaded */
  return dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE)
    != NULL;
#endif
}

/* 1 if a loaded module contains addr */
static int moduleLoaded(const void *addr) {
#if defined(_WIN32)
  HMODULE h;
  return GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                            | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCWSTR)addr, &h) != 0;
#else
  Dl_info info;
  return dladdr(addr, &info) != 0 && info.dli_fname != NULL;
#endif
}

/* ---- buffers --------------------------------------------------------- */

static void callRelease(fval_Release release, void *data, void *ctx) {
  if (release != NULL) {
    release(data, ctx);
    atomic_fetch_add(&releases, 1);
  }
}

/* Drops one reference; the last one frees the buffer. No Lua: runs in
   any state, the keeper states of lanes included */
static int dropBuffer(fval_Buffer *b) {
  if (atomic_fetch_sub(&b->refs, 1) != 1)
    return 0;
  if (b->foreign) {
    atomic_fetch_sub(&liveForeign, 1);
    atomic_fetch_sub(&foreignBytes, b->bytes);
    if (b->release != NULL && atomic_load(&guardOn)
        && !moduleLoaded(b->module))
      atomic_fetch_add(&skipped, 1);    /* measurement only */
    else
      callRelease(b->release, b->mem, b->ctx);
  }
  else {
    atomic_fetch_sub(&liveBuffers, 1);
    atomic_fetch_sub(&liveBytes, b->bytes);
    free(b->mem);
  }
  free(b);
  return 1;
}

static void exitReport(void) {
  if (atomic_load(&exitReportOn))
    fprintf(stderr, "fval at exit: live foreign %lld, releases %lld, "
            "skipped %lld, live own %lld\n",
            (long long)atomic_load(&liveForeign),
            (long long)atomic_load(&releases),
            (long long)atomic_load(&skipped),
            (long long)atomic_load(&liveBuffers));
}

static void initOnce(void) {
  if (atomic_flag_test_and_set(&onceFlag))
    return;
#if defined(_WIN32)
  pinModule(&stateKey);         /* numlu pins itself (design section 6) */
#endif
  atexit(exitReport);
}

/* ---- per-state record and accounting --------------------------------- */

static fval_State *getState(lua_State *L) {
  fval_State *s;
  lua_rawgetp(L, LUA_REGISTRYINDEX, &stateKey);
  s = (fval_State *)lua_touserdata(L, -1);
  lua_pop(L, 1);
  return s;
}

static int l_stategc(lua_State *L) {
  (void)L;
  atomic_fetch_sub(&states, 1);
  return 0;
}

static void gcCheck(lua_State *L, fval_State *s) {
  if (s->since > s->threshold && lua_gc(L, LUA_GCISRUNNING) == 1) {
    s->collections++;
    if (lua_gc(L, LUA_GCCOLLECT) == 0)
      s->since = 0;
  }
}

static void charge(fval_State *s, fval_Array *a) {
  if (a->flags & FVAL_RECEIVED) {
    a->flags &= ~FVAL_RECEIVED;
    if (s->charge && a->buf != NULL
        && (!a->buf->foreign || s->foreigncharge)) {
      s->since += a->buf->bytes + FVAL_OBJCHARGE;
      s->charged++;
    }
  }
}

/* ---- arrays ---------------------------------------------------------- */

static fval_Array *toArray(lua_State *L, int idx) {
  return (fval_Array *)luaL_testudata(L, idx, FVAL_MT);
}

static fval_Array *checkArray(lua_State *L, int idx) {
  return (fval_Array *)luaL_checkudata(L, idx, FVAL_MT);
}

static fval_Array *checkLive(lua_State *L, int idx) {
  fval_Array *a = checkArray(L, idx);
  if (a->buf == NULL)
    luaL_error(L, "fval: array has been freed");
  return a;
}

/* A function that is not exempt: charge, threshold test, then the
   header again (a finalizer may have freed it) */
static fval_Array *useArray(lua_State *L, int idx) {
  fval_State *s = getState(L);
  charge(s, checkLive(L, idx));
  gcCheck(L, s);
  return checkLive(L, idx);
}

static int64_t count(const fval_Array *a) {
  int64_t n = 1;
  int32_t d;
  for (d = 0; d < a->ndim; d++)
    n *= a->shape[d];
  return n;
}

static int readOnly(const fval_Array *a) {
  return (a->flags & FVAL_READONLY) || (a->buf->flags & FVAL_READONLY);
}

/* Address of the element with 0-based linear index k (column order) */
static char *elementAt(const fval_Array *a, int64_t k) {
  char *p = a->data;
  int32_t d;
  for (d = 0; d < a->ndim; d++) {
    p += (k % a->shape[d]) * a->strides[d];
    k /= a->shape[d];
  }
  return p;
}

static fval_Array *newHeader(lua_State *L) {
  fval_Array *a = (fval_Array *)lua_newuserdatauv(L, sizeof *a, 0);
  memset(a, 0, sizeof *a);
  luaL_setmetatable(L, FVAL_MT);
  return a;
}

/* A view of a: a new header on the same buffer */
static fval_Array *newView(lua_State *L, int idx) {
  fval_Array *v = newHeader(L);
  fval_Array *a = checkLive(L, idx);    /* after the userdata exists */
  *v = *a;
  v->flags &= ~FVAL_RECEIVED;
  atomic_fetch_add(&v->buf->refs, 1);
  getState(L)->since += FVAL_OBJCHARGE;
  return v;
}

/* ---- C API: fromForeign, info, lowMemory ----------------------------- */

typedef struct ForeignArgs {
  void *data;
  int32_t dtype;
  int32_t ndim;
  const int64_t *shape;
  const int64_t *strides;
  uint32_t flags;
  fval_Release release;
  void *ctx;
  int64_t strideBuf[FVAL_MAXDIM];
  int64_t span;                 /* bytes from the lowest to the highest */
} ForeignArgs;

/* Checks the arguments without raising; NULL or the message */
static const char *checkForeign(ForeignArgs *f) {
  int64_t n = 1, lo = 0, hi = 0, esize;
  int32_t d;
  if (f->dtype < 1 || f->dtype >= FVAL_NDTYPES)
    return "invalid dtype";
  if (f->ndim < 1 || f->ndim > FVAL_MAXDIM)
    return "invalid ndim";
  esize = dtypes[f->dtype].size;
  for (d = 0; d < f->ndim; d++) {
    if (f->shape[d] < 0)
      return "negative length";
    if (f->shape[d] > 0 && n > INT64_MAX / f->shape[d])
      return "too many elements";
    n *= f->shape[d];
  }
  for (d = 0; d < f->ndim; d++) {
    int64_t s = f->strides != NULL ? f->strides[d]
      : (d == 0 ? esize : f->strideBuf[d - 1] * f->shape[d - 1]);
    f->strideBuf[d] = s;
    if (s % esize != 0)
      return "stride not a multiple of the element size";
    if (s == 0 && !(f->flags & FVAL_READONLY))
      return "stride 0 needs FVAL_READONLY";
  }
  if (n > 0 && f->data == NULL)
    return "data is NULL";
  if ((uintptr_t)f->data % (uintptr_t)dtypes[f->dtype].align != 0)
    return "data not aligned to its base type";
  if (n > 0)
    for (d = 0; d < f->ndim; d++) {
      int64_t ext = (f->shape[d] - 1) * f->strideBuf[d];
      if (ext < 0)
        lo += ext;
      else
        hi += ext;
    }
  f->span = n > 0 ? hi - lo + esize : 0;
  return NULL;
}

/* The part of fromForeign that can raise, in a protected call */
static int protectedForeign(lua_State *L) {
  ForeignArgs *f = (ForeignArgs *)lua_touserdata(L, 1);
  fval_State *s = getState(L);
  fval_Array *a;
  fval_Buffer *b;
  const void *addr;
  if (s->foreigncharge)
    s->since += f->span + FVAL_OBJCHARGE;
  else
    s->since += FVAL_OBJCHARGE;
  gcCheck(L, s);
  a = newHeader(L);
  b = (fval_Buffer *)malloc(sizeof *b);
  if (b == NULL)
    return luaL_error(L, "fval.fromForeign: not enough memory");
  /* nothing below raises: the buffer owns the memory from here on */
  memset(b, 0, sizeof *b);
  atomic_init(&b->refs, 1);
  b->foreign = 1;
  b->flags = f->flags & FVAL_READONLY;
  b->bytes = f->span;
  b->mem = f->data;
  b->release = f->release;
  b->ctx = f->ctx;
  addr = f->release != NULL ? codeAddress(f->release) : f->data;
  b->module = addr;
  if (atomic_load(&pinOn) && addr != NULL && pinModule(addr)) {
    b->pinned = 1;
    atomic_fetch_add(&pinnedCount, 1);
  }
  else
    atomic_fetch_add(&notPinned, 1);
  a->buf = b;
  a->data = (char *)f->data;
  a->dtype = f->dtype;
  a->ndim = f->ndim;
  a->flags = b->flags;
  memcpy(a->shape, f->shape, (size_t)f->ndim * sizeof(int64_t));
  memcpy(a->strides, f->strideBuf, (size_t)f->ndim * sizeof(int64_t));
  atomic_fetch_add(&liveForeign, 1);
  atomic_fetch_add(&foreignBytes, f->span);
  atomic_fetch_add(&foreignCreated, 1);
  return 1;
}

static void capiFromForeign(lua_State *L, void *data, int32_t dtype,
                            int32_t ndim, const int64_t *shape,
                            const int64_t *strides, uint32_t flags,
                            fval_Release release, void *ctx) {
  ForeignArgs f;
  const char *msg;
  memset(&f, 0, sizeof f);
  f.data = data;
  f.dtype = dtype;
  f.ndim = ndim;
  f.shape = shape;
  f.strides = strides;
  f.flags = flags;
  f.release = release;
  f.ctx = ctx;
  /* ownership on entry: release exactly once before any raise */
  msg = (shape == NULL && ndim > 0) ? "shape is NULL" : checkForeign(&f);
  if (msg != NULL) {
    callRelease(release, data, ctx);
    luaL_error(L, "fval.fromForeign: %s", msg);
    return;
  }
  if (!lua_checkstack(L, 3)) {
    callRelease(release, data, ctx);
    luaL_error(L, "fval.fromForeign: stack overflow");
    return;
  }
  /* a light C function and a light userdata allocate nothing */
  lua_pushcfunction(L, protectedForeign);
  lua_pushlightuserdata(L, &f);
  if (lua_pcall(L, 1, 1, 0) != LUA_OK) {
    callRelease(release, data, ctx);
    lua_error(L);
  }
}

static int32_t capiInfo(lua_State *L, int idx, fval_Info *out) {
  fval_Array *a = toArray(L, idx);
  fval_Info info;
  if (a == NULL || a->buf == NULL || out->size < (int64_t)sizeof(int64_t))
    return FVAL_EINVAL;
  charge(getState(L), a);       /* never runs the collector (#203) */
  info.size = out->size < (int64_t)sizeof info ? out->size
    : (int64_t)sizeof info;
  info.data = a->data;
  info.dtype = a->dtype;
  info.ndim = a->ndim;
  info.shape = a->shape;
  info.strides = a->strides;
  info.flags = readOnly(a) ? FVAL_READONLY : 0u;
  memcpy(out, &info, (size_t)info.size);
  return FVAL_OK;
}

/* 1 if the full collection ran; 0 inside a finalizer, where Lua refuses
   it (design section 6, rule 4) */
static int32_t capiLowMemory(lua_State *L) {
  fval_State *s = getState(L);
  if (lua_gc(L, LUA_GCCOLLECT) != 0)
    return 0;
  if (s != NULL)
    s->since = 0;
  return 1;
}

static const fval_CAPI capi = {
  FVAL_CAPI_MAJOR, FVAL_CAPI_MINOR, (int64_t)sizeof(fval_CAPI),
  capiInfo, capiFromForeign, capiLowMemory
};

/* ---- Lua functions --------------------------------------------------- */

static int l_new(lua_State *L) {
  fval_State *s = getState(L);
  lua_Integer n = luaL_checkinteger(L, 1);
  fval_Array *a;
  fval_Buffer *b;
  lua_Integer k;
  luaL_argcheck(L, n >= 1 && n <= INT32_MAX, 1, "invalid length");
  s->since += 8 * n + FVAL_OBJCHARGE;
  gcCheck(L, s);
  a = newHeader(L);
  b = (fval_Buffer *)malloc(sizeof *b);
  if (b != NULL) {
    memset(b, 0, sizeof *b);
    b->mem = malloc((size_t)n * sizeof(double));
    if (b->mem == NULL) {
      free(b);
      b = NULL;
    }
  }
  if (b == NULL)
    return luaL_error(L, "fval.new: not enough memory");
  atomic_init(&b->refs, 1);
  b->bytes = 8 * n;
  for (k = 0; k < n; k++)
    ((double *)b->mem)[k] = (double)(k + 1);
  a->buf = b;
  a->data = (char *)b->mem;
  a->dtype = FVAL_FLOAT64;
  a->ndim = 1;
  a->shape[0] = n;
  a->strides[0] = 8;
  atomic_fetch_add(&liveBuffers, 1);
  atomic_fetch_add(&liveBytes, b->bytes);
  return 1;
}

static int l_isarray(lua_State *L) {
  lua_pushboolean(L, toArray(L, 1) != NULL);
  return 1;
}

#define SETINT(name, value)                     \
  (lua_pushinteger(L, (lua_Integer)(value)), lua_setfield(L, -2, name))

static int l_memstats(lua_State *L) {
  fval_State *s = getState(L);
  lua_createtable(L, 0, 13);
  SETINT("live_buffers", atomic_load(&liveBuffers));
  SETINT("live_bytes", atomic_load(&liveBytes));
  SETINT("live_foreign", atomic_load(&liveForeign));
  SETINT("foreign_bytes", atomic_load(&foreignBytes));
  SETINT("foreign_created", atomic_load(&foreignCreated));
  SETINT("releases", atomic_load(&releases));
  SETINT("skipped", atomic_load(&skipped));
  SETINT("pinned", atomic_load(&pinnedCount));
  SETINT("not_pinned", atomic_load(&notPinned));
  SETINT("states", atomic_load(&states));
  SETINT("since", s->since);
  SETINT("collections", s->collections);
  SETINT("charged", s->charged);
  return 1;
}

static int optBool(lua_State *L, const char *name, int old) {
  int v;
  lua_getfield(L, 1, name);
  v = lua_isnil(L, -1) ? old : lua_toboolean(L, -1);
  lua_pop(L, 1);
  return v;
}

static int l_config(lua_State *L) {
  fval_State *s = getState(L);
  luaL_checktype(L, 1, LUA_TTABLE);
  atomic_store(&pinOn, optBool(L, "pin", atomic_load(&pinOn)));
  atomic_store(&guardOn, optBool(L, "guard", atomic_load(&guardOn)));
  atomic_store(&exitReportOn,
               optBool(L, "exitreport", atomic_load(&exitReportOn)));
  s->charge = optBool(L, "charge", s->charge);
  s->foreigncharge = optBool(L, "foreigncharge", s->foreigncharge);
  lua_getfield(L, 1, "threshold");
  if (!lua_isnil(L, -1))
    s->threshold = luaL_checkinteger(L, -1);
  lua_pop(L, 1);
#if defined(_WIN32)
  if (optBool(L, "nocrashbox", 0))
    SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS
                 | SEM_NOGPFAULTERRORBOX);
#endif
  return 0;
}

static int l_where(lua_State *L) {
  fval_Array *a = checkLive(L, 1);
  const fval_Buffer *b = a->buf;
  if (!b->foreign || b->module == NULL)
    lua_pushliteral(L, "none");
  else if (moduleLoaded(b->module))
    lua_pushliteral(L, "loaded");
  else
    lua_pushliteral(L, "gone");
  lua_pushboolean(L, b->pinned);
  return 2;
}

/* The clone of an array in another state, as __lanesclone makes it */
static void cloneInto(fval_Array *dst, const fval_Array *src) {
  *dst = *src;
  if (dst->buf != NULL) {
    atomic_fetch_add(&dst->buf->refs, 1);
    dst->flags |= FVAL_RECEIVED;
  }
}

static void copyPath(lua_State *L, lua_State *S, const char *field) {
  lua_getglobal(L, "package");
  lua_getfield(L, -1, field);
  lua_getglobal(S, "package");
  lua_pushstring(S, lua_tostring(L, -1));
  lua_setfield(S, -2, field);
  lua_pop(S, 1);
  lua_pop(L, 2);
}

static int l_instate(lua_State *L) {
  const char *code = luaL_checkstring(L, 1);
  lua_State *S;
  fval_Array *src, *dst;
  dst = newHeader(L);           /* before S exists: may raise */
  S = luaL_newstate();
  if (S == NULL)
    return luaL_error(L, "fval.instate: no state");
  luaL_openlibs(S);
  copyPath(L, S, "path");
  copyPath(L, S, "cpath");
  if (luaL_dostring(S, code) != LUA_OK
      || (src = toArray(S, -1)) == NULL) {
    lua_pushstring(L, lua_isstring(S, -1) ? lua_tostring(S, -1)
                   : "code did not return an array");
    lua_close(S);
    return lua_error(L);
  }
  cloneInto(dst, src);
  lua_close(S);                 /* unloads what only S loaded */
  return 1;
}

/* fval.withoutmemory: Lua's allocator, failing every growth */
typedef struct NoMem {
  lua_Alloc f;
  void *ud;
} NoMem;

static void *failingAlloc(void *ud, void *ptr, size_t osize,
                          size_t nsize) {
  NoMem *m = (NoMem *)ud;
  if (nsize > (ptr == NULL ? 0 : osize))
    return NULL;
  return m->f(m->ud, ptr, osize, nsize);
}

static int l_withoutmemory(lua_State *L) {
  NoMem m;
  int status;
  luaL_checkany(L, 1);
  m.f = lua_getallocf(L, &m.ud);
  lua_setallocf(L, failingAlloc, &m);
  status = lua_pcall(L, lua_gettop(L) - 1, LUA_MULTRET, 0);
  lua_setallocf(L, m.f, m.ud);
  lua_pushboolean(L, status == LUA_OK);
  lua_insert(L, 1);
  return lua_gettop(L);
}

static int l_clock(lua_State *L) {
#if defined(_WIN32)
  LARGE_INTEGER c, f;
  QueryPerformanceCounter(&c);
  QueryPerformanceFrequency(&f);
  lua_pushnumber(L, (double)c.QuadPart / (double)f.QuadPart);
#else
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  lua_pushnumber(L, (double)t.tv_sec + 1e-9 * (double)t.tv_nsec);
#endif
  return 1;
}

/* ---- methods --------------------------------------------------------- */

static int pushElement(lua_State *L, const fval_Array *a, const char *p) {
  double re, im;
  readElement(a->dtype, p, &re, &im);
  if (a->dtype == FVAL_BOOL) {
    lua_pushboolean(L, re != 0.0);
    return 1;
  }
  lua_pushnumber(L, re);
  if (a->dtype == FVAL_COMPLEX64 || a->dtype == FVAL_COMPLEX128) {
    lua_pushnumber(L, im);
    return 2;
  }
  return 1;
}

static int m_sum(lua_State *L) {
  fval_Array *a = useArray(L, 1);
  double re = 0.0, im = 0.0, r, i;
  int64_t k, n = count(a);
  for (k = 0; k < n; k++) {
    readElement(a->dtype, elementAt(a, k), &r, &i);
    re += r;
    im += i;
  }
  lua_pushnumber(L, re);
  lua_pushnumber(L, im);
  return 2;
}

static int m_fill(lua_State *L) {
  fval_Array *a = useArray(L, 1);
  double v = luaL_checknumber(L, 2);
  int64_t k, n = count(a);
  if (readOnly(a))
    return luaL_error(L, "fval: array is read-only");
  for (k = 0; k < n; k++)
    writeElement(a->dtype, elementAt(a, k), v);
  return 0;
}

static int m_flip(lua_State *L) {
  fval_Array *v;
  int32_t d;
  useArray(L, 1);
  v = newView(L, 1);
  for (d = 0; d < v->ndim; d++)
    if (v->shape[d] > 0) {
      v->data += (v->shape[d] - 1) * v->strides[d];
      v->strides[d] = -v->strides[d];
    }
  return 1;
}

static int m_t(lua_State *L) {
  fval_Array *v;
  int64_t t;
  if (useArray(L, 1)->ndim != 2)
    return luaL_error(L, "fval: t needs 2 axes");
  v = newView(L, 1);
  t = v->shape[0]; v->shape[0] = v->shape[1]; v->shape[1] = t;
  t = v->strides[0]; v->strides[0] = v->strides[1]; v->strides[1] = t;
  return 1;
}

static int m_writable(lua_State *L) {
  fval_Array *v;
  useArray(L, 1);
  v = newView(L, 1);
  v->flags &= ~FVAL_READONLY;
  return 1;
}

static int m_free(lua_State *L) {
  fval_Array *a = checkArray(L, 1);
  fval_Buffer *b = a->buf;
  a->buf = NULL;
  a->flags = 0;
  lua_pushboolean(L, b != NULL && dropBuffer(b));
  return 1;
}

static int m_info(lua_State *L) {
  fval_Array *a = checkLive(L, 1);
  int32_t d;
  lua_createtable(L, 0, 6);
  lua_pushstring(L, dtypes[a->dtype].name);
  lua_setfield(L, -2, "dtype");
  lua_createtable(L, a->ndim, 0);
  for (d = 0; d < a->ndim; d++) {
    lua_pushinteger(L, a->shape[d]);
    lua_rawseti(L, -2, d + 1);
  }
  lua_setfield(L, -2, "shape");
  lua_createtable(L, a->ndim, 0);
  for (d = 0; d < a->ndim; d++) {
    lua_pushinteger(L, a->strides[d]);
    lua_rawseti(L, -2, d + 1);
  }
  lua_setfield(L, -2, "strides");
  lua_pushboolean(L, readOnly(a));
  lua_setfield(L, -2, "readonly");
  lua_pushboolean(L, (a->buf->flags & FVAL_READONLY) != 0);
  lua_setfield(L, -2, "bufreadonly");
  lua_pushboolean(L, a->buf->foreign);
  lua_setfield(L, -2, "foreign");
  return 1;
}

/* Exempt accesses: no charge, no threshold test (design section 6) */
static int64_t checkIndex(lua_State *L, const fval_Array *a, int arg) {
  lua_Integer k = luaL_checkinteger(L, arg);
  luaL_argcheck(L, k >= 1 && k <= count(a), arg, "index out of range");
  return (int64_t)k - 1;
}

static int mm_index(lua_State *L) {
  fval_Array *a;
  if (lua_type(L, 2) == LUA_TSTRING) {
    luaL_getmetafield(L, 1, "methods");
    lua_getfield(L, -1, lua_tostring(L, 2));
    return 1;
  }
  a = checkLive(L, 1);
  return pushElement(L, a, elementAt(a, checkIndex(L, a, 2)));
}

static int mm_newindex(lua_State *L) {
  fval_Array *a = checkLive(L, 1);
  int64_t k = checkIndex(L, a, 2);
  double v = luaL_checknumber(L, 3);
  if (readOnly(a))
    return luaL_error(L, "fval: array is read-only");
  writeElement(a->dtype, elementAt(a, k), v);
  return 0;
}

static int mm_call(lua_State *L) {
  fval_Array *a = checkLive(L, 1);
  char *p = a->data;
  int32_t d;
  luaL_argcheck(L, lua_gettop(L) - 1 == a->ndim, 2, "one index per axis");
  for (d = 0; d < a->ndim; d++) {
    lua_Integer i = luaL_checkinteger(L, d + 2);
    luaL_argcheck(L, i >= 1 && i <= a->shape[d], d + 2,
                  "index out of range");
    p += (i - 1) * a->strides[d];
  }
  return pushElement(L, a, p);
}

static int mm_len(lua_State *L) {
  lua_pushinteger(L, count(checkLive(L, 1)));
  return 1;
}

/* __gc and __close: no registry, no per-state data (keeper states) */
static int mm_gc(lua_State *L) {
  fval_Array *a = (fval_Array *)lua_touserdata(L, 1);
  fval_Buffer *b = a->buf;
  a->buf = NULL;
  a->flags = 0;
  if (b != NULL)
    dropBuffer(b);
  return 0;
}

/* __lanesclone(clone, source, size): lanes passes light userdata */
static int mm_lanesclone(lua_State *L) {
  fval_Array *dst = (fval_Array *)lua_touserdata(L, 1);
  const fval_Array *src = (const fval_Array *)lua_touserdata(L, 2);
  cloneInto(dst, src);
  return 0;
}

static const luaL_Reg methods[] = {
  {"sum", m_sum}, {"fill", m_fill}, {"flip", m_flip}, {"t", m_t},
  {"writable", m_writable}, {"free", m_free}, {"info", m_info},
  {NULL, NULL}
};

static const luaL_Reg functions[] = {
  {"new", l_new}, {"isarray", l_isarray}, {"memstats", l_memstats},
  {"config", l_config}, {"where", l_where}, {"instate", l_instate},
  {"withoutmemory", l_withoutmemory}, {"clock", l_clock},
  {NULL, NULL}
};

static FVAL_NOINLINE int openFval(lua_State *L) {
  fval_State *s;
  initOnce();
  if (getState(L) == NULL) {
    s = (fval_State *)lua_newuserdatauv(L, sizeof *s, 0);
    memset(s, 0, sizeof *s);
    s->threshold = 64 << 20;
    s->charge = 1;
    s->foreigncharge = 1;
    lua_createtable(L, 0, 1);
    lua_pushcfunction(L, l_stategc);
    lua_setfield(L, -2, "__gc");
    lua_setmetatable(L, -2);
    lua_rawsetp(L, LUA_REGISTRYINDEX, &stateKey);
    atomic_fetch_add(&states, 1);
    lua_pushlightuserdata(L, (void *)&capi);
    lua_setfield(L, LUA_REGISTRYINDEX, FVAL_CAPI_KEY);
  }
  luaL_newlib(L, functions);
  if (luaL_newmetatable(L, FVAL_MT)) {
    luaL_newlib(L, methods);
    lua_setfield(L, -2, "methods");
    lua_pushcfunction(L, mm_index);
    lua_setfield(L, -2, "__index");
    lua_pushcfunction(L, mm_newindex);
    lua_setfield(L, -2, "__newindex");
    lua_pushcfunction(L, mm_call);
    lua_setfield(L, -2, "__call");
    lua_pushcfunction(L, mm_len);
    lua_setfield(L, -2, "__len");
    lua_pushcfunction(L, mm_gc);
    lua_setfield(L, -2, "__gc");
    lua_pushcfunction(L, mm_gc);
    lua_setfield(L, -2, "__close");
    lua_pushcfunction(L, mm_lanesclone);
    lua_setfield(L, -2, "__lanesclone");
  }
  lua_setfield(L, -2, "__array_mt");
  return 1;
}

FVAL_EXPORT int luaopen_fval(lua_State *L) {
  return openFval(L);
}
