/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlcapi.c - the entries of the public C API (tasks capi-base,
** capi-foreign and capi-retain; see lnlcapi.h and include/numlu.h, which
** describes every entry)
**
** The entries run inside a C function of another module, on its stack:
** they leave the stack as they found it (create and fromForeign push
** their array) and find its arguments at 1 ... top. bufferInfo and release
** get no Lua state and run in any thread. No type of numlu's
** core appears in numlu.h; the checks below keep its numbers equal to the
** core's.
*/

#include "lnlcapi.h"

#include <stddef.h>
#include <string.h>

#include "numlu.h"

#include "lnlarray.h"
#include "lnlcall.h"
#include "lnloptions.h"
#include "nlarray.h"
#include "nldtype.h"
#include "nlstatus.h"

#define SAME(name) \
  _Static_assert(NUMLU_##name == NL_##name, "NUMLU_" #name " in numlu.h")
SAME(BOOL);
SAME(INT8);
SAME(UINT8);
SAME(INT16);
SAME(UINT16);
SAME(INT32);
SAME(UINT32);
SAME(INT64);
SAME(FLOAT32);
SAME(FLOAT64);
SAME(COMPLEX64);
SAME(COMPLEX128);
SAME(OK);
SAME(EINVAL);
SAME(ENOMEM);
_Static_assert(NUMLU_READONLY == NL_ARRAY_READONLY,
               "NUMLU_READONLY in numlu.h");

/* The bytes of numlu_Info up to its last field in the first version of
   the table; a module that says less has not set size */
#define INFO_FIRST (offsetof(numlu_Info, flags) + sizeof(uint32_t))

/* The first use of an array received from another lane, as in an exempt
   element access: charges it and runs the threshold test once, which may
   run the collector (design section 6, #202). lnl_callBegin charges the
   arguments 1 ... top; idx may be an upvalue, so its array is charged
   by name. */
static void firstUse(lua_State *L, nl_Array *a) {
  if ((a->flags & NL_ARRAY_RECEIVED) != 0) {
    lnl_Call call;
    lnl_callReceived(L, a);
    lnl_callBegin(L, &call, NULL);
  }
}

static int32_t testArray(lua_State *L, int idx) {
  nl_Array *a = lnl_testArray(L, idx);
  if (a == NULL)
    return 0;
  firstUse(L, a);
  return 1;
}

static void checkArray(lua_State *L, int idx) {
  nl_Array *a = lnl_testArray(L, idx);
  if (a == NULL)
    lnl_notArray(L, lua_absindex(L, idx));
  else
    firstUse(L, a);
}

/* Fills *out from the header a, for info and bufferInfo; a NULL or
   without a buffer gives NUMLU_EINVAL (borrows a, reads it only) */
static int32_t describe(const nl_Array *a, numlu_Info *out) {
  size_t size = out->size;
  numlu_Info r;
  if (size < INFO_FIRST)
    return NUMLU_EINVAL;
  memset(&r, 0, sizeof r);
  r.size = size;
  if (a != NULL && a->buffer != NULL) {
    r.data = nl_arrayData(a);
    r.dtype = a->dtype;
    r.ndim = a->ndim;
    r.shape = nl_arrayShape(a);
    r.strides = nl_arrayStrides(a);
    r.flags = a->flags & NL_ARRAY_READONLY;
  }
  memcpy(out, &r, size < sizeof r ? size : sizeof r);
  return r.data != NULL ? NUMLU_OK : NUMLU_EINVAL;
}

/* Never raises and never runs the collector: lnl_testArray finds the
   name of the metatable as an existing string, and the charge only
   adds */
static int32_t info(lua_State *L, int idx, numlu_Info *out) {
  nl_Array *a = lnl_testArray(L, idx);
  if (a != NULL && out->size >= INFO_FIRST)
    lnl_callReceived(L, a);
  return describe(a, out);
}

/* Checks dtype, ndim and shape as a module passes them and copies the
   lengths into dims (room for NL_MAXDIM): shape may belong to an info,
   whose array a finalizer may release while the new array is made */
static void checkShape(lua_State *L, const char *fname, int32_t dtype,
                       int32_t ndim, const int64_t *shape, int64_t *dims) {
  int32_t k;
  if (nl_dtype(dtype) == NULL)
    lnl_error(L, fname, "%d is no dtype code", (int)dtype);
  if (ndim < 1 || ndim > NL_MAXDIM)
    lnl_error(L, fname, "ndim is %d, an array has 1 to %d axes", (int)ndim,
              NL_MAXDIM);
  if (shape == NULL)
    lnl_error(L, fname, "shape is NULL");
  for (k = 0; k < ndim; k++) {
    if (shape[k] < 0)
      lnl_error(L, fname, "the length of axis %d is %I", (int)k + 1,
                (LUAI_UACINT)shape[k]);
    dims[k] = shape[k];
  }
}

static void *create(lua_State *L, int32_t dtype, int32_t ndim,
                    const int64_t *shape) {
  static const char fname[] = "numlu_CAPI.create";
  int64_t dims[NL_MAXDIM];
  lnl_Call call;
  checkShape(L, fname, dtype, ndim, shape, dims);
  luaL_checkstack(L, LUA_MINSTACK, fname);      /* a module may create any
                                                   number of arrays */
  lnl_callBegin(L, &call, fname);
  return nl_arrayData(lnl_newArray(&call, dtype, ndim, dims, 0));
}

static const char foreignName[] = "numlu_CAPI.fromForeign";

/* The arguments of fromForeign, and whether the core has taken over the
   memory */
typedef struct Foreign {
  nl_Foreign f;
  int taken;
} Foreign;

/* The part of fromForeign that can raise, in a protected call with the
   Foreign as a light userdata */
static int foreignPart(lua_State *L) {
  Foreign *p = (Foreign *)lua_touserdata(L, 1);
  nl_Foreign f = p->f;
  int64_t shape[NL_MAXDIM], strides[NL_MAXDIM];
  lnl_Call call;
  int32_t k;
  checkShape(L, foreignName, f.dtype, f.ndim, f.shape, shape);
  f.shape = shape;
  if (f.strides != NULL) {              /* a copy, as of shape */
    for (k = 0; k < f.ndim; k++)
      strides[k] = f.strides[k];
    f.strides = strides;
  }
  lnl_callBegin(L, &call, foreignName);
  lnl_newForeign(&call, &f, &p->taken);
  return 1;
}

/* numlu owns the memory on entry: whatever is raised here, release has
   been called exactly once before, because the caller cannot clean up
   after the jump (design section 4, #192, #227). shape and strides may
   lie in memory that release frees, so nothing reads them after it. */
static void fromForeign(lua_State *L, void *data, int32_t dtype,
                        int32_t ndim, const int64_t *shape,
                        const int64_t *strides, uint32_t flags,
                        void (*release)(void *data, void *ctx),
                        void *ctx) {
  Foreign p;
  int rc;
  p.f.data = data;
  p.f.dtype = dtype;
  p.f.ndim = ndim;
  p.f.shape = shape;
  p.f.strides = strides;
  p.f.flags = flags;
  p.f.release = release;
  p.f.ctx = ctx;
  p.taken = 0;
  if (!lua_checkstack(L, LUA_MINSTACK)) {
    if (release != NULL)
      release(data, ctx);
    luaL_error(L, "stack overflow (%s)", foreignName);
  }
  lnl_callArguments(L);                 /* the protected call does not see
                                           them */
  lua_pushcfunction(L, foreignPart);    /* these two allocate nothing */
  lua_pushlightuserdata(L, &p);
  rc = lua_pcall(L, 1, 1, 0);
  if (rc != LUA_OK) {
    if (!p.taken && release != NULL)
      release(data, ctx);
    /* numlu's own message without a position: it was raised in a function
       that a C function called. The message of Lua's memory error stays
       as it is, and so does a value that is no string (the cancellation
       of a lane) */
    if (rc == LUA_ERRRUN && lua_type(L, -1) == LUA_TSTRING) {
      luaL_where(L, 1);
      lua_insert(L, -2);
      lua_concat(L, 2);
    }
    lua_error(L);
  }
}

static int32_t lowMemory(lua_State *L) {
  return lnl_callCollect(L);
}

/* ---- Handles ------------------------------------------------------------
** The numlu_Buffer of numlu.h is a header copy (nl_Array) with a reference
** of its own in a block of nl_alloc, never seen by Lua. nl_memStats counts
** the block, so a handle that a module forgets shows up in live_buffers of
** numlu.memstats, also when it holds foreign memory. */

static const char retainName[] = "numlu_CAPI.retain";

static void collectNow(void *ud) {
  (void)lnl_callCollect((lua_State *)ud);
}

static numlu_Buffer *retain(lua_State *L, int idx) {
  nl_LowMemory lowMemory;
  nl_Array *a, *h = NULL;
  int full = 0;
  checkArray(L, idx);
  a = lnl_testArray(L, idx);            /* never NULL after the check */
  if (a->buffer != NULL) {
    lowMemory.fn = collectNow;
    lowMemory.ud = L;
    h = (nl_Array *)nl_alloc(NL_ARRAY_SIZE(a->ndim), &lowMemory);
    full = h == NULL;
  }
  /* read the header only now: the collections above may have run a
     finalizer that released the array; ndim stays */
  if (a->buffer == NULL) {
    nl_free(h, NL_ARRAY_SIZE(a->ndim));
    lnl_error(L, retainName, "the array " LNL_RELEASED);
  }
  if (full)
    lnl_error(L, retainName, "not enough memory");
  nl_arrayClone(h, a);
  return (numlu_Buffer *)h;
}

static int32_t bufferInfo(const numlu_Buffer *h, numlu_Info *out) {
  return describe((const nl_Array *)h, out);
}

static void releaseHandle(numlu_Buffer *h) {
  nl_Array *a = (nl_Array *)h;
  if (a == NULL)
    return;
  nl_arrayRelease(a);                   /* the last reference frees the
                                           elements */
  nl_free(a, NL_ARRAY_SIZE(a->ndim));
}

/* The table, in the fixed order of numlu.h (new entries only at the
   end; every change raises NUMLU_CAPI_MINOR while the major version is
   0, #222) */
static const numlu_CAPI capi = {
  NUMLU_CAPI_MAJOR,
  NUMLU_CAPI_MINOR,
  sizeof(numlu_CAPI),
  testArray,
  checkArray,
  info,
  create,
  fromForeign,
  lowMemory,
  retain,
  bufferInfo,
  releaseHandle
};

void lnl_capiOpen(lua_State *L) {
  lua_pushlightuserdata(L, (void *)&capi);      /* only read */
  lua_setfield(L, LUA_REGISTRYINDEX, NUMLU_CAPI_KEY);
}
