/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlcapi.c - the entries of the public C API (task capi-base; see
** lnlcapi.h and include/numlu.h, which describes every entry)
**
** The entries run inside a C function of another module, on its stack:
** they leave the stack as they found it (create pushes its array) and
** find its arguments at 1 ... top. No type of numlu's core appears in
** numlu.h; the checks below keep its numbers equal to the core's.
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

/* Never raises and never runs the collector: lnl_testArray finds the
   name of the metatable as an existing string, and the charge only
   adds */
static int32_t info(lua_State *L, int idx, numlu_Info *out) {
  nl_Array *a = lnl_testArray(L, idx);
  size_t size = out->size;
  numlu_Info r;
  if (size < INFO_FIRST)
    return NUMLU_EINVAL;
  memset(&r, 0, sizeof r);
  r.size = size;
  if (a != NULL && a->buffer != NULL) {
    lnl_callReceived(L, a);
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

static void *create(lua_State *L, int32_t dtype, int32_t ndim,
                    const int64_t *shape) {
  static const char fname[] = "numlu_CAPI.create";
  int64_t dims[NL_MAXDIM];
  lnl_Call call;
  int32_t k;
  if (nl_dtype(dtype) == NULL)
    lnl_error(L, fname, "%d is no dtype code", (int)dtype);
  if (ndim < 1 || ndim > NL_MAXDIM)
    lnl_error(L, fname, "ndim is %d, an array has 1 to %d axes", (int)ndim,
              NL_MAXDIM);
  if (shape == NULL)
    lnl_error(L, fname, "shape is NULL");
  /* a copy: shape may belong to an info, whose array a finalizer may
     release while the new array is made */
  for (k = 0; k < ndim; k++) {
    if (shape[k] < 0)
      lnl_error(L, fname, "the length of axis %d is %I", (int)k + 1,
                (LUAI_UACINT)shape[k]);
    dims[k] = shape[k];
  }
  luaL_checkstack(L, LUA_MINSTACK, fname);      /* a module may create any
                                                   number of arrays */
  lnl_callBegin(L, &call, fname);
  return nl_arrayData(lnl_newArray(&call, dtype, ndim, dims, 0));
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
  create
};

void lnl_capiOpen(lua_State *L) {
  lua_pushlightuserdata(L, (void *)&capi);      /* only read */
  lua_setfield(L, LUA_REGISTRYINDEX, NUMLU_CAPI_KEY);
}
