/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlarray.c - the Lua userdata of the arrays, element access, fields,
** size, pairs, free and <close>, __lanesclone, views, Lua values as
** elements, and the checks of two operands (tasks api-create, bind-gc,
** bind-lanes, api-index, api-linear, api-compare, api-write and
** capi-foreign; see lnlarray.h; A(...) is in lnlindex.c, print(A) in
** lnlprint.c, set, assign and fill are in lnlwrite.c, the methods that are
** functions of numlu or numlu.linalg too in the files of the functions)
*/

/***
@module numlu
*/

#include "lnlarray.h"

#include <assert.h>
#include <math.h>
#include <string.h>

#include "lauxlib.h"

#include "lnlcomplex.h"
#include "lnlelem.h"
#include "lnlhint.h"
#include "lnlindex.h"
#include "lnllanes.h"
#include "lnlmodule.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlkernel.h"

/* ---- The userdata ------------------------------------------------------- */

/* The header of the userdata at idx if it has the metatable of the arrays
   and room for a header: a userdata that the debug library gave the
   metatable is not taken for an array unless it is large enough (a
   failed nl_arrayNew leaves ndim 0 in a userdata sized for its shape) */
static nl_Array *toArray(lua_State *L, int idx) {
  nl_Array *a = (nl_Array *)luaL_testudata(L, idx, LNL_ARRAY_MT);
  size_t len;
  if (a == NULL)
    return NULL;
  len = lua_rawlen(L, idx);
  if (len < NL_ARRAY_SIZE(0) || a->ndim < 0 || a->ndim > NL_MAXDIM
      || len < NL_ARRAY_SIZE(a->ndim))
    return NULL;
  return a;
}

nl_Array *lnl_testArray(lua_State *L, int idx) {
  return toArray(L, idx);
}

int lnl_notArray(lua_State *L, int arg) {
  if (lua_type(L, arg) == LUA_TTABLE)
    return luaL_argerror(L, arg, "numlu.array expected, got a plain table; "
                         "use numlu.array{...}");
  return luaL_typeerror(L, arg, "numlu.array");
}

nl_Array *lnl_checkArray(lua_State *L, int arg, const char *fname) {
  nl_Array *a = toArray(L, arg);
  if (a == NULL)
    lnl_notArray(L, arg);
  if (a->buffer == NULL) {
    if (fname == NULL)                          /* A(...) */
      lnl_error(L, NULL, "the array " LNL_RELEASED);
    if (strncmp(fname, "A:", 2) == 0) {         /* a method */
      if (arg == 1)
        lnl_error(L, fname, "the array " LNL_RELEASED);
      arg--;
    }
    lnl_error(L, fname, "argument #%d is an array that " LNL_RELEASED, arg);
  }
  lnl_callReceived(L, a);                       /* an array inside a
                                                   table too (#254) */
  return a;
}

/* Raises an error if the elements of a shape without a negative length
   have more bytes than int64 counts */
static void checkBytes(lnl_Call *call, const nl_DType *dt, int32_t ndim,
                       const int64_t *shape) {
  if (nl_arrayCheckShape(ndim, shape, (int64_t)dt->size, NULL, NULL)
      != NL_OK)
    lnl_error(call->L, call->fname, "shape %s of %s needs more than "
              "2^63 - 1 bytes", lnl_pushShape(call->L, ndim, shape),
              dt->name);
}

nl_Array *lnl_newArray(lnl_Call *call, int dtype, int32_t ndim,
                       const int64_t *shape, int zero) {
  lua_State *L = call->L;
  const nl_DType *dt = nl_dtype(dtype);
  nl_Array *a;
  int rc;
  assert(call->nheld == 0);                     /* results before the
                                                   operands are held */
  checkBytes(call, dt, ndim, shape);
  /* the metatable only after nl_arrayNew: __gc must never see the
     uninitialized memory of the userdata; nothing between the two
     raises. The emergency collection that nl_alloc may run finds the
     userdata on the stack, without a metatable. */
  a = (nl_Array *)lua_newuserdatauv(L, NL_ARRAY_SIZE(ndim), 0);
  rc = nl_arrayNew(a, dtype, ndim, shape, zero, &call->lowMemory);
  luaL_setmetatable(L, LNL_ARRAY_MT);
  if (rc != NL_OK)                              /* NL_ENOMEM */
    lnl_error(L, call->fname, "not enough memory for an array of shape %s "
              "of %s", lnl_pushShape(L, ndim, shape), dt->name);
  lnl_callCharge(call, (int64_t)a->buffer->size + LNL_ARRAY_CHARGE);
  return a;
}

nl_Array *lnl_newView(lnl_Call *call, int arg, int64_t offset, int dtype,
                      int32_t ndim, const int64_t *shape,
                      const int64_t *strides, uint32_t flags) {
  lua_State *L = call->L;
  nl_Array *a, *src;
  int rc;
  assert(call->nheld == 0);
  /* the operand's header only after the userdata exists: a finalizer that
     runs while it is created may release the operand (design section 6,
     rule (1), #205). lnl_checkArray then raises, and the userdata has no
     metatable yet. */
  a = (nl_Array *)lua_newuserdatauv(L, NL_ARRAY_SIZE(ndim), 0);
  src = lnl_checkArray(L, arg, call->fname);
  rc = nl_arrayView(a, src->buffer, offset, dtype, ndim, shape, strides,
                    flags | (src->flags & NL_ARRAY_READONLY));
  luaL_setmetatable(L, LNL_ARRAY_MT);
  assert(rc == NL_OK);
  if (rc != NL_OK)
    lnl_error(L, call->fname, "internal error: a view outside its array");
  lnl_callCharge(call, LNL_ARRAY_CHARGE);
  return a;
}

nl_Array *lnl_newForeign(lnl_Call *call, const nl_Foreign *f, int *taken) {
  lua_State *L = call->L;
  const char *why;
  nl_Array *a;
  int rc;
  assert(call->nheld == 0);
  checkBytes(call, nl_dtype(f->dtype), f->ndim, f->shape);
  /* the metatable only after the header is filled, as in lnl_newArray */
  a = (nl_Array *)lua_newuserdatauv(L, NL_ARRAY_SIZE(f->ndim), 0);
  *taken = 1;                   /* the core releases it if it fails */
  rc = nl_arrayFromForeign(a, f, &call->lowMemory, &why);
  luaL_setmetatable(L, LNL_ARRAY_MT);
  if (rc != NL_OK)
    lnl_error(L, call->fname, "%s", why);
  lnl_callCharge(call, (int64_t)a->buffer->size + LNL_ARRAY_CHARGE);
  return a;
}

int lnl_convertInto(lnl_Call *call, const nl_Array *to,
                    const nl_Array *from, nl_ConvCtx *ctx) {
  nl_Iter it;
  int rc = nl_iterInit(&it, to, 1, &from, 0, &call->lowMemory);
  if (rc == NL_OK) {
    nl_iterRuns(&it, nl_kernConvert[from->dtype][to->dtype], ctx);
    nl_iterFree(&it);
  }
  return rc;
}

/* ---- Shapes and dtypes of the operands ---------------------------------- */

void lnl_checkMatrix(lua_State *L, const char *fname, const nl_Array *a,
                     const char *hint1, const char *hintN) {
  if (a->ndim != 2)
    lnl_error(L, fname, "a 2-D array is needed, got shape %s%s",
              lnl_pushShape(L, a->ndim, nl_arrayShape(a)),
              a->ndim == 1 ? hint1 : hintN);
}

int lnl_pushNotFinite(lua_State *L, const char *name,
                      const nl_NotFinite *bad) {
  char text[NL_FINITE_MESSAGE_SIZE];
  nl_finiteMessage(text, sizeof text, name, bad);
  lua_pushnil(L);
  lua_pushstring(L, text);
  return 2;
}

int lnl_checkPromote(lua_State *L, const char *fname, const char *where,
                     const nl_Array *a, const nl_Array *b) {
  const nl_DType *da = nl_dtype(a->dtype), *db = nl_dtype(b->dtype);
  int to = nl_dtypePromote(da->code, db->code);
  int both, kind;
  if (to != NL_NOTYPE)
    return to;
  /* the dtype the storage types convert to so that the pair is allowed
     and no kind is lost: the default dtype of the higher kind */
  kind = da->kind > db->kind ? da->kind : db->kind;
  both = da->cls == NL_CLASS_STORAGE && db->cls == NL_CLASS_STORAGE;
  return lnl_error(L, fname, "%sdtypes %s and %s cannot be combined: a "
                   "storage type meets only its own dtype; convert %s with "
                   "A:astype(\"%s\")", where, da->name, db->name,
                   both ? "both"
                   : da->cls == NL_CLASS_STORAGE ? da->name : db->name,
                   nl_dtype(nl_dtypeOfKind(kind))->name);
}

/* The numbers of axes of a and b differ: broadcasting is strict (design
   section 9) */
static void ndimDiffers(lua_State *L, const char *fname, const nl_Array *a,
                        const nl_Array *b) {
  if (a->ndim + b->ndim == 3)                   /* a matrix and a vector */
    lnl_error(L, fname, "ndim %d and %d differ; use v:expand(1) for a row "
              "or v:expand(2) for a column", (int)a->ndim, (int)b->ndim);
  lnl_error(L, fname, "ndim %d and %d differ (shapes %s and %s); "
            "A:expand(k) adds an axis of length 1", (int)a->ndim,
            (int)b->ndim, lnl_pushShape(L, a->ndim, nl_arrayShape(a)),
            lnl_pushShape(L, b->ndim, nl_arrayShape(b)));
}

void lnl_checkBroadcast(lua_State *L, const char *fname, int n,
                        const nl_Array *const in[], int32_t *ndim,
                        int64_t *shape) {
  const nl_Array *a = in[0], *b = in[n - 1];
  int i, j;
  if (nl_iterBroadcastShape(n, in, ndim, shape) == NL_OK)
    return;
  /* of three arrays two do not fit: the first such pair */
  for (j = 1; j < n; j++) {
    for (i = 0; i < j; i++) {
      const nl_Array *pair[2];
      pair[0] = in[i];
      pair[1] = in[j];
      if (nl_iterBroadcastShape(2, pair, ndim, shape) != NL_OK) {
        a = in[i];
        b = in[j];
        i = j = n;                              /* found */
      }
    }
  }
  if (a->ndim != b->ndim)
    ndimDiffers(L, fname, a, b);
  lnl_error(L, fname, "shapes %s and %s not broadcastable",
            lnl_pushShape(L, a->ndim, nl_arrayShape(a)),
            lnl_pushShape(L, b->ndim, nl_arrayShape(b)));
}

/* ---- Writing into an array ---------------------------------------------- */

void lnl_checkWritable(lua_State *L, const char *fname, const nl_Array *a) {
  if (nl_arrayReadOnly(a))
    lnl_error(L, fname, "the array is read-only; A:copy() gives one that can "
              "be written");
}

void lnl_checkSameKind(lua_State *L, const char *fname, const nl_Array *a,
                       const nl_Array *b, const char *name) {
  const nl_DType *to = nl_dtype(a->dtype), *from = nl_dtype(b->dtype);
  int storage;
  if (nl_dtypeSameKind(from->code, to->code))
    return;
  if (from->kind == NL_KIND_COMPLEX && to->kind != NL_KIND_COMPLEX)
    lnl_error(L, fname, "dtype %s does not go into %s; use %s:real() or "
              "%s:abs()", from->name, to->name, name, name); /* astype
                                                   refuses it too */
  storage = from->cls == NL_CLASS_STORAGE || to->cls == NL_CLASS_STORAGE;
  lnl_error(L, fname, "dtype %s does not go into %s%s; convert %s with "
            "%s:astype(\"%s\")", from->name, to->name,
            storage ? ": a storage type meets only its own dtype" : "",
            name, name, to->name);
}

/* ---- Masks ---------------------------------------------------------------- */

void lnl_checkMask(lua_State *L, const char *fname, const char *what,
                   const nl_Array *mask, const nl_Array *a) {
  if (mask->dtype != NL_BOOL)
    lnl_error(L, fname, "%s has dtype %s, it must be bool; M:ne(0) gives a "
              "bool array", what, nl_dtype(mask->dtype)->name);
  if (mask->ndim != a->ndim
      || memcmp(nl_arrayShape(mask), nl_arrayShape(a),
                (size_t)a->ndim * sizeof(int64_t)) != 0)
    lnl_error(L, fname, "%s has shape %s, the array has shape %s; they must "
              "be the same", what,
              lnl_pushShape(L, mask->ndim, nl_arrayShape(mask)),
              lnl_pushShape(L, a->ndim, nl_arrayShape(a)));
}

int lnl_optionMask(lua_State *L, const char *fname, int opts,
                   const nl_Array *a) {
  const nl_Array *mask;
  lnl_pushOption(L, opts, "mask");
  mask = lnl_testArray(L, -1);
  if (mask == NULL || mask->buffer == NULL)
    lnl_error(L, fname, "option 'mask' is an array that " LNL_RELEASED);
  lnl_checkMask(L, fname, "option 'mask'", mask, a);
  return lua_gettop(L);
}

void lnl_checkStretch(lua_State *L, const char *fname, const nl_Array *a,
                      const nl_Array *b) {
  const int64_t *to = nl_arrayShape(a), *from = nl_arrayShape(b);
  int32_t k;
  if (a->ndim != b->ndim)
    ndimDiffers(L, fname, a, b);
  for (k = 0; k < a->ndim; k++)
    if (from[k] != to[k] && from[k] != 1)
      lnl_error(L, fname, "shape %s does not fit into %s",
                lnl_pushShape(L, b->ndim, from),
                lnl_pushShape(L, a->ndim, to));
}

/* ---- Lua values and elements ------------------------------------------- */

int lnl_valueKind(lua_State *L, int idx) {
  nl_Complex z;
  switch (lua_type(L, idx)) {
  case LUA_TBOOLEAN:
    return NL_KIND_BOOL;
  case LUA_TNUMBER:
    return lua_isinteger(L, idx) ? NL_KIND_INT : NL_KIND_FLOAT;
  case LUA_TUSERDATA:
    return lnl_toComplex(L, idx, &z) ? NL_KIND_COMPLEX : -1;
  default:
    return -1;
  }
}

/* Converts one element of dtype from at src into dtype to at dst with the
   generated kernel; returns 0 if the kernel refused the value */
static int convertOne(int from, int to, void *dst, const void *src) {
  nl_ConvCtx ctx;
  char *p[2];
  int64_t s[2] = {0, 0};
  ctx.bad = NULL;
  p[0] = (char *)dst;
  p[1] = (char *)src;                           /* only read */
  nl_kernConvert[from][to](&ctx, 1, p, s);
  return ctx.bad == NULL;
}

int lnl_toElement(lua_State *L, int idx, int dtype, void *dst) {
  const nl_DType *dt = nl_dtype(dtype);
  lnl_Element src;
  int from;
  switch (lnl_valueKind(L, idx)) {
  case NL_KIND_BOOL:
    if (dt->kind != NL_KIND_BOOL)
      return LNL_ELEM_BOOL;
    src.b = (uint8_t)(lua_toboolean(L, idx) ? 1 : 0);
    from = NL_BOOL;
    break;
  case NL_KIND_INT:
    if (dt->kind == NL_KIND_BOOL)
      return LNL_ELEM_BOOL;
    src.i = (int64_t)lua_tointeger(L, idx);
    from = NL_INT64;
    break;
  case NL_KIND_FLOAT:
    if (dt->kind == NL_KIND_BOOL)
      return LNL_ELEM_BOOL;
    src.d = (double)lua_tonumber(L, idx);
    /* into an integer dtype only an integer value: the kernel itself
       would truncate, as astype does (design section 7) */
    if (dt->kind == NL_KIND_INT && !(isfinite(src.d)
                                     && floor(src.d) == src.d))
      return LNL_ELEM_FRACTION;
    from = NL_FLOAT64;
    break;
  case NL_KIND_COMPLEX:
    if (dt->kind == NL_KIND_BOOL)
      return LNL_ELEM_BOOL;
    if (dt->kind != NL_KIND_COMPLEX)
      return LNL_ELEM_COMPLEX;
    lnl_toComplex(L, idx, &src.z);
    from = NL_COMPLEX128;
    break;
  default:
    return LNL_ELEM_TYPE;
  }
  return convertOne(from, dtype, dst, src.bytes) ? LNL_ELEM_OK
    : LNL_ELEM_RANGE;
}

const char *lnl_pushWhatIs(lua_State *L, int idx) {
  idx = lua_absindex(L, idx);
  if (toArray(L, idx) != NULL)
    return lua_pushliteral(L, "a numlu array");
  switch (lua_type(L, idx)) {
  case LUA_TBOOLEAN:
    return lua_pushliteral(L, "a Boolean");
  case LUA_TNUMBER:
    return lua_pushliteral(L, "a number");
  case LUA_TNIL:
    return lua_pushliteral(L, "nil");
  case LUA_TUSERDATA:
    if (lnl_valueKind(L, idx) == NL_KIND_COMPLEX)
      return lua_pushliteral(L, "a complex value");
    switch (luaL_getmetafield(L, idx, "__name")) {
    case LUA_TSTRING:
      lua_pushfstring(L, "a %s", lua_tostring(L, -1));
      lua_remove(L, -2);
      return lua_tostring(L, -1);
    case LUA_TNIL:
      break;                                    /* nothing pushed */
    default:
      lua_pop(L, 1);                            /* a __name of another
                                                   type */
      break;
    }
    return lua_pushliteral(L, "a userdata");
  default:
    return lua_pushfstring(L, "a %s", luaL_typename(L, idx));
  }
}

int lnl_elementError(lua_State *L, const char *fname, int code, int idx,
                     int dtype, const char *what) {
  const char *name = nl_dtype(dtype)->name;
  idx = lua_absindex(L, idx);
  switch (code) {
  case LNL_ELEM_BOOL:
  case LNL_ELEM_COMPLEX:
    return lnl_error(L, fname, "%s is %s, which a %s array cannot hold",
                     what, lnl_pushWhatIs(L, idx), name);
  case LNL_ELEM_FRACTION:
    return lnl_error(L, fname, "%s is %s, which has no integer "
                     "representation for %s", what,
                     lnl_pushNumber(L, (double)lua_tonumber(L, idx)),
                     name);
  case LNL_ELEM_RANGE:
    if (lua_isinteger(L, idx))
      lua_pushfstring(L, "%I", (LUAI_UACINT)lua_tointeger(L, idx));
    else
      lnl_pushNumber(L, (double)lua_tonumber(L, idx));
    return lnl_error(L, fname, "%s is %s, outside the range of %s", what,
                     lua_tostring(L, -1), name);
  default:                                      /* LNL_ELEM_TYPE */
    return lnl_error(L, fname, "%s is %s; elements are numbers, Booleans "
                     "or complex values", what, lnl_pushWhatIs(L, idx));
  }
}

int lnl_readElement(int dtype, const char *p, lnl_Element *e) {
  int kind = nl_dtype(dtype)->kind;
  convertOne(dtype, nl_dtypeOfKind(kind), e->bytes, p); /* never refused:
                                                           into the dtype
                                                           of its kind */
  return kind;
}

void lnl_pushElement(lua_State *L, int dtype, const char *p) {
  lnl_Element e;
  switch (lnl_readElement(dtype, p, &e)) {
  case NL_KIND_BOOL:
    lua_pushboolean(L, e.b != 0);
    break;
  case NL_KIND_INT:
    lua_pushinteger(L, (lua_Integer)e.i);
    break;
  case NL_KIND_FLOAT:
    lua_pushnumber(L, (lua_Number)e.d);
    break;
  default:                                      /* NL_KIND_COMPLEX */
    lnl_pushComplex(L, e.z);
    break;
  }
}

/* ---- The metamethods ---------------------------------------------------- */

nl_Array *lnl_selfArray(lua_State *L) {
  nl_Array *a = toArray(L, 1);
  if (a == NULL)
    luaL_typeerror(L, 1, "numlu.array");
  if (a->buffer == NULL)
    lnl_error(L, NULL, "the array " LNL_RELEASED);
  return a;
}

/* lnl_callBegin charges a received array among the arguments and runs the
   threshold test; afterwards the flag is clear, so a loop over the
   elements pays one test of a bit per access */
nl_Array *lnl_exemptArray(lua_State *L, nl_Array *a) {
  if ((a->flags & NL_ARRAY_RECEIVED) != 0) {
    lnl_Call call;
    lnl_callBegin(L, &call, NULL);
    a = lnl_selfArray(L);
  }
  return a;
}

/* __gc: gives up the reference; the header stays in the state "no
   buffer", so that a finalizer of an older object that still reads the
   array gets the clear error (design section 6, #192). It runs in the
   keeper states of lanes too, where numlu is not loaded and the registry
   has no full metatable "numlu.array", so it does not use toArray: the
   value is an array if its metatable has this very function as __gc,
   read raw, and the userdata has room for its header (the keeper copy
   has the minimal metatable that lanes gives it, with this __gc, also
   when linda:receive releases it, lanes 5b34903 on, #254). A script can
   call it through numlu.__array_mt with any value, which is then left
   alone. */
static int m_gc(lua_State *L) {
  nl_Array *a = (nl_Array *)lua_touserdata(L, 1);
  size_t len;
  int own;
  if (a == NULL || lua_type(L, 1) != LUA_TUSERDATA
      || !lua_getmetatable(L, 1))
    return 0;
  lua_pushliteral(L, "__gc");
  lua_rawget(L, -2);
  own = lua_tocfunction(L, -1) == m_gc;
  lua_pop(L, 2);
  len = lua_rawlen(L, 1);
  if (own && len >= NL_ARRAY_SIZE(0) && a->ndim >= 0
      && a->ndim <= NL_MAXDIM && len >= NL_ARRAY_SIZE(a->ndim))
    nl_arrayRelease(a);
  return 0;
}

/* The header of argument 1 of free and __close: an array, released or
   not (A:free() on a released array fails earlier, in __index; free
   called through numlu.__array_mt returns false there) */
static nl_Array *anyArray(lua_State *L) {
  nl_Array *a = toArray(L, 1);
  if (a == NULL)
    luaL_typeerror(L, 1, "numlu.array");
  return a;
}

static int m_free(lua_State *L) {
  lua_pushboolean(L, nl_arrayRelease(anyArray(L)));
  return 1;
}

/* __close: the same as free(), for local A <close> = ...; an array
   released before is left alone */
static int m_close(lua_State *L) {
  nl_arrayRelease(anyArray(L));
  return 0;
}

/* __len: #A, the number of elements */
static int m_len(lua_State *L) {
  nl_Array *a = lnl_exemptArray(L, lnl_selfArray(L));
  lua_pushinteger(L, (lua_Integer)nl_arrayCount(a));
  return 1;
}

/* The address of element k (from 0, less than the number of elements) in
   column order (design section 8), from the shape and the strides of the
   header; it fits, being inside the checked view */
static char *elementAddress(nl_Array *a, int64_t k) {
  const int64_t *shape = nl_arrayShape(a), *strides = nl_arrayStrides(a);
  int64_t offset = 0;
  int32_t j;
  for (j = 0; j < a->ndim; j++) {
    offset += k % shape[j] * strides[j];
    k /= shape[j];
  }
  return nl_arrayData(a) + offset;
}

/* The linear index at argument 2, a number, of A[k] and A[k] = v; returns
   it counted from 0. One that is not an integer in 1 ... #A raises. */
static int64_t checkLinear(lua_State *L, const nl_Array *a) {
  int64_t count = nl_arrayCount(a);
  int isnum;
  lua_Integer key = lua_tointegerx(L, 2, &isnum);
  if (!isnum)
    lnl_error(L, NULL, "index %s is not an integer",
              lnl_pushNumber(L, (double)lua_tonumber(L, 2)));
  if (key < 0)
    lnl_error(L, NULL, "index %I: nothing counts from the end; the last "
              "element is A[#A]", (LUAI_UACINT)key);
  if (key == 0)
    lnl_error(L, NULL, "index 0: indices count from 1");
  if (key > count) {
    if (count == 0)
      lnl_error(L, NULL, "index %I: the array has no elements",
                (LUAI_UACINT)key);
    lnl_error(L, NULL, "index %I: the array has %I element%s",
              (LUAI_UACINT)key, (LUAI_UACINT)count, count == 1 ? "" : "s");
  }
  return (int64_t)key - 1;
}

/* The fields of an array, in the order of the reference */
static const char *const fieldNames[] = {"shape", "dtype", "ndim", NULL};

/* Known NumPy attributes and methods that numlu does not have, read
   only when a field is missing (real, imag and size are methods, so
   A.size is the method itself, as the migration page says) */
static const struct {
  const char *name, *use;
} numpyHints[] = {
  {"T", "A:transpose()"},
  {"dot", "A:matmul(B), for two vectors numlu.linalg.dot(x, y)"},
  {"flat", "pairs(A) or A[k]"},
  {"flatten", "A:ravel()"},
  {"itemsize", "A.dtype"},
  {"nbytes", "#A and A.dtype"},
  {"tolist", "A:totable()"},
};

/* At most this many names in one "did you mean" */
#define HINT_SHOW 3

/* A proposed name: distance, rank (0 a field, 1 a method) and name */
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

/* Keeps the HINT_SHOW first candidates in order, whatever the order in
   which lua_next visits the methods */
static void keepCand(Cand *best, int *n, const Cand *c) {
  int i;
  if (*n == HINT_SHOW && !candBefore(c, &best[HINT_SHOW - 1]))
    return;
  i = *n < HINT_SHOW ? (*n)++ : HINT_SHOW - 1;
  while (i > 0 && candBefore(c, &best[i - 1])) {
    best[i] = best[i - 1];
    i--;
  }
  best[i] = *c;
}

/* Raises "A.<key> does not exist", with a hint: a NumPy attribute, a
   function of numlu.linalg that is no method (A.svd), or the closest
   fields and methods (the methods are the fields of the metatable whose
   names do not begin with "__"; the names stay alive in the metatable
   while the message is built) */
static int noField(lua_State *L, const char *key, size_t klen) {
  Cand best[HINT_SHOW], c;
  int limit = lnl_hintLimit(klen), nbest = 0, i;
  luaL_Buffer b;
  for (i = 0; i < (int)(sizeof numpyHints / sizeof numpyHints[0]); i++)
    if (strcmp(key, numpyHints[i].name) == 0) {
      luaL_where(L, 1);
      lua_pushfstring(L, "A.%s does not exist; use %s", key,
                      numpyHints[i].use);
      lua_concat(L, 2);
      return lua_error(L);
    }
  for (i = 0; lnl_linalgFuncs[i].name != NULL; i++)
    if (strcmp(key, lnl_linalgFuncs[i].name) == 0) {
      luaL_where(L, 1);
      lua_pushfstring(L, "A.%s does not exist; use numlu.linalg.%s", key,
                      key);
      lua_concat(L, 2);
      return lua_error(L);
    }
  for (i = 0; fieldNames[i] != NULL; i++) {
    c.d = lnl_hintDistance(key, klen, fieldNames[i],
                           strlen(fieldNames[i]));
    c.rank = 0;
    c.name = fieldNames[i];
    if (c.d <= limit)
      keepCand(best, &nbest, &c);
  }
  luaL_checkstack(L, 4, NULL);
  if (lua_getmetatable(L, 1)) {
    int t = lua_gettop(L);
    lua_pushnil(L);
    while (lua_next(L, t) != 0) {
      lua_pop(L, 1);                            /* the value */
      if (lua_type(L, -1) == LUA_TSTRING) {     /* never lua_tolstring on
                                                   another key type */
        size_t len;
        const char *name = lua_tolstring(L, -1, &len);
        if (len >= 2 && name[0] == '_' && name[1] == '_')
          continue;                             /* a metamethod */
        c.d = lnl_hintDistance(key, klen, name, len);
        c.rank = 1;
        c.name = name;
        if (c.d <= limit)
          keepCand(best, &nbest, &c);
      }
    }
  }
  while (nbest > 1 && best[nbest - 1].d != best[0].d)
    nbest--;
  luaL_buffinit(L, &b);
  luaL_where(L, 1);
  luaL_addvalue(&b);
  luaL_addstring(&b, "A.");
  lnl_pushShown(L, key, klen);                  /* at most 64 bytes */
  luaL_addvalue(&b);
  luaL_addstring(&b, " does not exist");
  for (i = 0; i < nbest; i++) {
    luaL_addstring(&b, i == 0 ? "; did you mean "
                   : i == nbest - 1 ? " or " : ", ");
    luaL_addstring(&b, best[i].rank == 0 ? "A." : "A:");
    luaL_addstring(&b, best[i].name);
  }
  if (nbest > 0)
    luaL_addchar(&b, '?');
  luaL_pushresult(&b);
  return lua_error(L);
}

/* A.shape, A.dtype, A.ndim; the methods from the metatable */
static int fieldOf(lua_State *L, nl_Array *a) {
  size_t klen;
  const char *key = lua_tolstring(L, 2, &klen);
  int i;
  for (i = 0; fieldNames[i] != NULL; i++)      /* a field, not a method:
                                                   free() must not charge
                                                   (#203) */
    if (strcmp(key, fieldNames[i]) == 0 && klen == strlen(fieldNames[i])) {
      a = lnl_exemptArray(L, a);
      break;
    }
  if (strcmp(key, "shape") == 0 && klen == 5) {
    int64_t shape[NL_MAXDIM];
    int32_t ndim = a->ndim, j;
    memcpy(shape, nl_arrayShape(a), (size_t)ndim * sizeof shape[0]);
    lua_createtable(L, ndim, 0);
    for (j = 0; j < ndim; j++) {
      lua_pushinteger(L, (lua_Integer)shape[j]);
      lua_rawseti(L, -2, j + 1);
    }
    return 1;
  }
  if (strcmp(key, "dtype") == 0 && klen == 5) {
    lua_pushstring(L, nl_dtype(a->dtype)->name);  /* a constant string */
    return 1;
  }
  if (strcmp(key, "ndim") == 0 && klen == 4) {
    lua_pushinteger(L, (lua_Integer)a->ndim);
    return 1;
  }
  if (!(klen >= 2 && key[0] == '_' && key[1] == '_')
      && lua_getmetatable(L, 1)) {
    lua_pushvalue(L, 2);
    if (lua_rawget(L, -2) != LUA_TNIL)
      return 1;
    lua_pop(L, 2);
  }
  return noField(L, key, klen);
}

/* __index: an integer (also a float with an integer value) is an
   element, a string a field or a method; every other key is an error */
static int m_index(lua_State *L) {
  nl_Array *a = lnl_selfArray(L);
  switch (lua_type(L, 2)) {
  case LUA_TNUMBER:
    a = lnl_exemptArray(L, a);
    /* the element is read into a C variable before anything is pushed */
    lnl_pushElement(L, a->dtype, elementAddress(a, checkLinear(L, a)));
    return 1;
  case LUA_TSTRING:
    return fieldOf(L, a);
  default:
    return lnl_error(L, NULL, "an array has elements A[k] and fields "
                     "A.name; a key of type %s is neither",
                     luaL_typename(L, 2));
  }
}

/* __newindex with a key that is no number: only elements can be assigned
   (design section 8, #192) */
static int notAssignable(lua_State *L) {
  static const char only[] = "only elements can: A[k] = v or "
    "A:set(i, j, v)";
  const char *key;
  size_t klen;
  if (lua_type(L, 2) != LUA_TSTRING)
    return lnl_error(L, NULL, "a key of type %s cannot be assigned; %s",
                     luaL_typename(L, 2), only);
  key = lua_tolstring(L, 2, &klen);
  if (strcmp(key, "shape") == 0 && klen == 5)
    return lnl_error(L, NULL, "A.shape cannot be assigned; use "
                     "A:reshape(...)");
  if (strcmp(key, "dtype") == 0 && klen == 5)
    return lnl_error(L, NULL, "A.dtype cannot be assigned; use "
                     "A:astype(dtype)");
  return lnl_error(L, NULL, "A.%s cannot be assigned; %s",
                   lnl_pushShown(L, key, klen), only);
}

/* __newindex: A[k] = v writes element k in column order, by the writing
   rule of design section 7. An exempt access like A[k] (#164): no
   reference to the buffer, no threshold GC. Between the check of the
   header and the write nothing runs a finalizer, which could release the
   array: lnl_toElement only reads the value and compares its metatable.
   It writes the element last and only if the value fits, so an error
   leaves the array as it was. */
static int m_newindex(lua_State *L) {
  nl_Array *a = lnl_selfArray(L);
  int64_t k;
  int code;
  lua_settop(L, 3);                             /* a script can call it
                                                   with less */
  if (lua_type(L, 2) != LUA_TNUMBER)
    return notAssignable(L);
  a = lnl_exemptArray(L, a);
  k = checkLinear(L, a);
  lnl_checkWritable(L, NULL, a);
  code = lnl_toElement(L, 3, a->dtype, elementAddress(a, k));
  if (code != LNL_ELEM_OK)
    return lnl_elementError(L, NULL, code, 3, a->dtype,
                            lua_pushfstring(L, "the value for A[%I]",
                                            (LUAI_UACINT)(k + 1)));
  return 0;
}

/* The iterator of pairs(A): from the index k, 0 at the start, to k + 1 and
   its element; nil after the last one. It keeps no state: every step
   checks the array again, so a loop may write it, and one that frees it
   gets the usual error. */
static int nextElement(lua_State *L) {
  nl_Array *a = lnl_exemptArray(L, lnl_selfArray(L));
  lua_Integer k = luaL_checkinteger(L, 2);
  luaL_argcheck(L, k >= 0, 2, "an index from 0 on expected");
  if (k >= nl_arrayCount(a)) {
    lua_pushnil(L);
    return 1;
  }
  lua_pushinteger(L, k + 1);
  lnl_pushElement(L, a->dtype, elementAddress(a, (int64_t)k));
  return 2;
}

/* __pairs: nextElement, A, 0. A released array is not refused here but by
   the first step, whose error names the line of the loop; an error of
   __pairs itself would come from the function pairs and name none. */
static int m_pairs(lua_State *L) {
  anyArray(L);
  lua_pushcfunction(L, nextElement);
  lua_pushvalue(L, 1);
  lua_pushinteger(L, 0);
  return 3;
}

/* A:size(k), the length of axis k, and A:size(), the number of elements
   (#98). A nil that is written out is an error, not "no axis": it is
   mostly a mistyped name (as in the slice {a, nil}, #90). */
static int m_size(lua_State *L) {
  nl_Array *a = lnl_exemptArray(L, lnl_selfArray(L));
  int axis;
  if (lua_isnone(L, 2))
    return m_len(L);
  if (lua_type(L, 2) != LUA_TNUMBER)            /* no strings */
    return luaL_typeerror(L, 2, "number");
  axis = lnl_checkAxis(L, "A:size", luaL_checkinteger(L, 2), a->ndim);
  lua_pushinteger(L, (lua_Integer)nl_arrayShape(a)[axis]);
  return 1;
}

void lnl_arrayMeta(lua_State *L, int mt) {
  static const luaL_Reg metas[] = {
    {"__gc", m_gc},
    {"__call", lnl_arrayCall},
    {"__close", m_close},
    {"__index", m_index},
    {"__lanesclone", lnl_lanesClone},
    {"__len", m_len},
    {"__newindex", m_newindex},
    {"__pairs", m_pairs},
    {"__tostring", lnl_arrayToString},
    {"free", m_free},
    {"size", m_size},
    {NULL, NULL}
  };
  mt = lua_absindex(L, mt);
  lua_pushvalue(L, mt);
  luaL_setfuncs(L, metas, 0);
  luaL_setfuncs(L, lnl_operators, 0);           /* lnlops.c */
  luaL_setfuncs(L, lnl_writeMethods, 0);
  luaL_setfuncs(L, lnl_compareFuncs, 0);        /* the same functions as
                                                   numlu.equal ... */
  luaL_setfuncs(L, lnl_viewFuncs, 0);
  luaL_setfuncs(L, lnl_copyFuncs, 0);
  luaL_setfuncs(L, lnl_elemFuncs, 0);
  luaL_setfuncs(L, lnl_reduceFuncs, 0);
  luaL_setfuncs(L, lnl_sortFuncs, 0);
  luaL_setfuncs(L, lnl_indexFuncs, 0);
  luaL_setfuncs(L, lnl_linalgMethods, 0);       /* as numlu.linalg.det ... */
  lua_pop(L, 1);
}

/***
An N-D array: a userdata of numlu, made by the functions above and by
the methods; `numlu.isarray(x)` tests for one. `A[k]` is element k in
column order, for every shape; `#A` is the number of elements, so
`for k = 1, #A do … A[k] … end` walks every array. `k` counts from 1 to
`#A`; 0, a negative `k` and `k > #A` are an error (nothing counts from
the end: the last element is `A[#A]`); a float with an integer value
(`A[2.0]`) is the same as the integer. The element is a Lua value: a
Boolean for bool, an integer for the integer dtypes, a float for float32
and float64, an lcomplex value for the complex dtypes. Any other key is
one of the fields below (`A.shape`) or a method (`A:copy()`); an unknown
field is an error (`A.shpe does not exist; did you mean A.shape?`).
`A(i, j)` reads an element by one index per axis, and with a slice it
makes a view (`array:__call` below).

`A[k] = v` writes element k, also through a view, which shares its memory.
The value is converted to the dtype of the array: an integer dtype takes
integers and floats with an integer value inside its range, a real dtype
no complex value, bool only Booleans, and Booleans go only into bool; any
other value is an error and leaves the array as it was. A read-only array
cannot be written. An array does not grow (`A[#A + 1] = v` is an error),
and fields cannot be assigned: `A:reshape(…)` and `A:astype(…)` take the
place of NumPy's `a.shape = …` and `a.dtype = …`.

`for k, v in pairs(A) do … end` walks the elements in the same order, `k`
being the linear index; the loop may write `A[k]`. `ipairs(A)` is not
supported: it ends with the error of `A[#A + 1]`.

    local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
    print(#A, A[1], A[2], A[6]) --> 6  1.0  4.0  6.0
    A[2] = 40                   -- row 2, column 1
    for k, v in pairs(A) do
       A[k] = v / 2
    end
    print(A(2, 1))              --> 20.0

The functions of the sections "Views", "Copies and conversions",
"Elementwise functions" and "Comparing arrays" are methods as well:
`A:transpose()` is `numlu.transpose(A)`, `A:add(B)` is `numlu.add(A, B)`.
Of `numlu.linalg`, `matmul`, `solve`, `inv`, `det`, `norm` and `trace` are
methods: `A:solve(b)` is `numlu.linalg.solve(A, b)`.

NumPy: `np.ndarray`, `A[k]` is `a.T.flat[k - 1]` (`a[0]` is a row there),
`pairs(A)` is `enumerate(a.T.flat, 1)` · Fortran: an array of any rank,
`A[k]` is `A(k)` of a 1-D array (MATLAB's linear index `A(k)`)
@type array
*/

/***
`A(i, j, …)`: the element at one index per axis, or a view.
Takes exactly one argument per axis. With integers only the result is the
element as a Lua value, like `A[k]`. As soon as one argument is a slice,
the result is a view: a new array on the same memory, without a copy; an
axis with an integer is dropped, an axis with a slice stays, also with
length 1 or 0. A slice is

- `{a, b}`: `a` to `b`, both inclusive;
- `{a, b, s}`: with the step `s`, which may be negative (`{5, 1, -1}`);
- `":"`: the whole axis.

Both bounds lie in `0 … n + 1`, `n` being the length of the axis. The
length is `max(0, (b - a + s) // s)` as in Fortran; a range of length 0 is
empty, and every element of another range must lie in `1 … n`. So
`{k + 1, n}` with `k = n` is empty. Nothing counts from the end: write
`{a, #x}` for a 1-D array and `{a, A:size(k)}` for axis `k`.

Lists of indices and masks are not taken here: `A:take(idx, k)` and
`A:pack(M)` give a copy of the chosen elements.
NumPy: `a[i - 1, j - 1]`, `a[i - 1, :]`, `a[lo - 1:hi, :]` (the stop is
exclusive, bounds are cut to the axis, negative ones count from the end,
and `a[i]` is a row) · Fortran: `A(i, j)`, `A(i, :)`, `A(lo:hi, :)`
@function array:__call
@param ... per axis an integer, a slice table or `":"`
@return a Boolean, a number or an lcomplex value if every argument is an
integer, otherwise a view (`numlu.array`)
@raise an `error()` for another number of arguments than axes, an index
outside `1 … n`, a bound outside `0 … n + 1`, a range that hits an element
outside `1 … n`, the step 0, a slice table with one field or with other
keys, and any string but `":"`
@usage local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
print(A(2, 3))               --> 6.0
local row = A(2, ":")        -- 4 5 6, a 1-D view
local col = A(":", 3)        -- 3 6
local rev = A(1, {3, 1, -1}) -- 3 2 1
local blk = A(":", {2, 3})   -- 2 x 2
*/

/***
`A + B`, `-`, `*`, `/`, `^`, `%`, `//` and `-A`: elementwise arithmetic.
Each operator is the function of the same operation without its options:
`numlu.add`, `numlu.sub`, `numlu.mul`, `numlu.div`, `numlu.pow`, `numlu.mod`,
`numlu.floordiv` and `numlu.neg`. Their rules for shapes and dtypes hold
here too. One side may be a Lua number or an lcomplex value.

`A * B` is not the matrix product, as in Fortran and NumPy. Every operator
makes a new array; to write into one that exists, take the function:
`A:add(B, {out = A})`.
NumPy: the same operators, `**` for `^`; `//` rounds differently for a few
floats, see @{numlu.floordiv} · Fortran: `A + B`, `A * B`, `A ** B`
(MATLAB: `A .* B`, `A ./ B`, `A .^ B`)
@function array:__add
@param B an array (`numlu.array`), a Lua number or an lcomplex value
@return a new array (`numlu.array`)
@raise an `error()` for shapes that cannot be broadcast, for a storage type,
and for an operand that is no array and no number, such as a plain table
@usage local A = numlu.array{{1, 2}, {3, 4}}
local B = (A - 1) * A / 2 + A ^ 2
print(B(2, 1), B(2, 2))      --> 12.0  22.0
print((-A)[1], (1 / A)(2, 2)) --> -1.0  0.25
*/

/***
`M & N`, `M | N`, `M ~ N` and `~M`: the logical operators of bool arrays.
They are `numlu.logical_and`, `numlu.logical_or`, `numlu.logical_xor` and
`numlu.logical_not`, element by element; one side may be a Lua Boolean. They
bind tighter than `==` and weaker than `+`, and a comparison is a method,
so a condition needs no parentheses: `A:gt(0) & A:lt(5)`.

Lua's `and`, `or` and `not` cannot do this: `M and N` is `N`, and `not M` is
`false`. There are no operations on the bits of int64.
NumPy: `m & n`, `m | n`, `m ^ n`, `~m` · Fortran: `M .and. N`, `M .or. N`,
`M .neqv. N`, `.not. M`
@function array:__band
@param N a bool array (`numlu.array`) or a Lua Boolean
@return a new bool array (`numlu.array`)
@raise an `error()` for shapes that cannot be broadcast and for an operand
that is not bool; `<<` and `>>` are errors of Lua
@usage local x = numlu.array{-1, 2, 7, 30}
local M = x:gt(0) & ~x:gt(10)
print(M[1], M[2], M[3], M[4]) --> false  true  true  false
print(x:pack(M):sum())       --> 9.0
*/

/***
`A == B`, `A ~= B`, `A < B`, `A <= B`, `>` and `>=` are errors.
Lua turns the result of a comparison into one Boolean, so these operators
cannot compare element by element. Take `A:eq(B)`, `A:ne(B)`, `A:lt(B)`,
`A:le(B)`, `A:gt(B)` or `A:ge(B)` for a bool array, and `A:equal(B)` or
`A:allclose(B)` to compare whole arrays. `rawequal(A, B)` asks whether both
are the same Lua object.

In two cases Lua does not ask numlu and there is no error: an array and a
value of another type are never equal, so `A == 0` is always `false`, and
`A == A` is `true`. The error also comes from code that compares arbitrary
values, for instance a search in a table that holds arrays.
NumPy: `a == b`, `a < b` are elementwise · Fortran: `A == B`, `A < B` too
@function array:__eq
@raise always an `error()`, which names the methods
@usage local A, B = numlu.array{1, 2}, numlu.array{1, 3}
print(pcall(function() return A == B end)) --> false  an error message
print(A:eq(B):count(), A:equal(B)) --> 1  false
*/

/***
`..` is an error for arrays.
It names the two ways: `tostring(A)` is the text of an array, and
`numlu.concat{A, B}` joins two arrays.
NumPy: – · Fortran: –
@function array:__concat
@raise always an `error()`
@usage local A = numlu.array{1, 2}
print("A = " .. tostring(A)) --> A = numlu.array<float64>(2)
                             -->   1.0  2.0
*/

/***
`print(A)`, `tostring(A)`: the array as text.
The first line gives the dtype and the shape, then the elements follow row
by row as a matrix is written, whatever the order in memory. A 1-D array
goes on in the next line where a line is full.

- All floats have the same number of digits after the point, as many as
  they need, at most `precision` (4). One element from 10^8 on, or one other
  than 0 below 10^-precision, gives all of them an exponent. The digits are
  rounded; `A[k]` has the exact value.
- An array of 1000 elements or more (`threshold`) is shortened: every axis
  longer than 6 shows its first and last 3 places and `...` between them.
- Rows longer than 100 characters (`linewidth`) are printed in blocks of
  columns, `(:, 1:9)` above the first, `(:, 10:18)` above the second.
- More than two axes give one matrix after the other, `(:, :, k)` above
  each; a shortened array with more than 6 of them shows the first and last
  3 in column order.

`numlu.printoptions` changes the three numbers. An array without elements
is its first line only; one that has been released gives
`numlu.array (released)`, no error.
NumPy: `print(a)` (an N-D array there shows its last two axes as matrices)
· Fortran: `write (*, '(4f8.4)') transpose(A)`
@function array:__tostring
@treturn string the text, without a newline at the end
@usage print(numlu.array{{1, 2.5}, {-3, 100}})
--> numlu.array<float64>(2, 2)
-->    1.0    2.5
-->   -3.0  100.0
*/

/***
The shape, a new Lua table `{n1, n2, …}` of the lengths of the axes, on
every access (meant for the whole shape; `A:size(k)` gives one length
without a table).
NumPy: `a.shape` (a tuple) · Fortran: `shape(A)`
@field shape
*/

/***
The dtype as a name, e.g. `"float64"`, `"int16"`, `"complex128"`.
NumPy: `a.dtype` (an object) · Fortran: `kind(A)`
@field dtype
*/

/***
The number of axes, 1 to 32; there are no 0-D arrays.
NumPy: `a.ndim` · Fortran: `rank(A)`
@field ndim
*/

/***
The length of one axis, or the number of elements.
`A:size(k)` makes no table, unlike `A.shape[k]`; a slice to the end of
an axis is `A({a, A:size(1)}, ":")`. `A:size()` is the same as `#A`.
NumPy: `a.shape[k - 1]`, `a.size` · Fortran: `size(A, k)`, `size(A)`
@function array:size
@int[opt] k the axis, 1 to `A.ndim`; without it all elements count. A
`nil` written out (`A:size(nil)`) is an error.
@treturn integer the length of axis `k`, or the number of elements
@raise an `error()` for an axis outside `1 … A.ndim`; the last axis is
`A.ndim`
@usage local A = numlu.zeros(2, 3)
print(A:size(1), A:size(2), A:size()) --> 2  3  6
*/

/***
Writes one element at one index per axis.
`A:set(i, j, …, v)` is `A[k] = v` with an index for every axis in place
of the linear one: the value is converted by the same rule, the indices
count from 1 as in `A(i, j)`, and an error leaves the array as it was. A
slice is written through its view, with `assign` or `fill`.
NumPy: `a[i - 1, j - 1] = v` · Fortran: `A(i, j) = v`
@function array:set
@param ... one integer per axis, then the value: a number, a Boolean (only
into a bool array, which takes nothing else) or an lcomplex value (only
into a complex array)
@raise an `error()` for another number of arguments, an index outside
`1 … n`, a value the dtype cannot hold and a read-only array
@usage local A = numlu.zeros(2, 3)
A:set(2, 3, 7)      -- row 2, column 3
print(A(2, 3))      --> 7.0
*/

/***
Copies the elements of another array into this one.
Written for views, which share the memory of their array:
`A({2, 5}, ":"):assign(B)` replaces the rows 2 to 5 of `A`. `B` has the
same number of axes; an axis of length 1 is stretched, the target never.
`B` may share memory with the target: the result is that of reading all
of `B` first (numlu then works through a temporary copy).

With `{mask = M}` only the elements are written at which `M`, a bool array
of exactly the shape of the target, is true: after
`A:assign(B, {mask = A:isnan()})` the values of `B` stand in the place of
the NaN. `B` still has the shape of the target or is stretched to it; to
write a list of values one after the other into the chosen places, take
`A:put(M:ravel():nonzero(), values)`.

The dtype of `B` is that of the target or of a lower kind (bool, integer,
float, complex): int64 goes into float64, float64 not into int64. A
storage type (int8 to uint32, float32, complex64) meets only its own
dtype. Convert with `B:astype(…)` otherwise. One value for all elements is
`fill`.
NumPy: `a[1:5, :] = b` (it casts float to int silently and aligns
missing axes), `np.copyto(a, b, where=m)` · Fortran: `A(2:5, :) = B`,
`where (M) A = B`
@function array:assign
@param B the source, an array (`numlu.array`)
@tparam[opt] table opts `mask`, a bool array of the shape of the target
@raise an `error()` for shapes that do not match, a dtype that does not go
into the target, a mask of another dtype or shape and a read-only target;
the target is then unchanged
@usage local A = numlu.zeros(3, 4)
A(2, ":"):assign(numlu.array{1, 2, 3, 4})        -- row 2
A(":", {3, 4}):assign(numlu.array{{7}, {8}, {9}}) -- columns 3 and 4
print(A(2, 1), A(3, 4)) --> 1.0  9.0
*/

/***
Writes one value into every element.
Written for views, which share the memory of their array:
`A({2, 5}, ":"):fill(0)` sets the rows 2 to 5 of `A` to 0. The value is
converted once, by the rule of `A[k] = v`; an error leaves the array as it
was. The elements of an array are written with `assign`.

With `{mask = M}` only the elements are written at which `M`, a bool array
of exactly the shape of the target, is true: `A:fill(0, {mask = A:lt(0)})`
sets the negative elements to 0.
NumPy: `a[1:5, :] = 0`, `a.fill(0)`, `a[m] = 0` · Fortran: `A(2:5, :) = 0`,
`where (M) A = 0`
@function array:fill
@param x a number, a Boolean (only into a bool array, which takes nothing
else) or an lcomplex value (only into a complex array)
@tparam[opt] table opts `mask`, a bool array of the shape of the target
@raise an `error()` for a value the dtype cannot hold, a mask of another
dtype or shape and a read-only array
@usage local A = numlu.ones(3, 3)
A(":", 2):fill(0)       -- column 2
print(A(1, 1), A(1, 2)) --> 1.0  0.0
A:fill(9, {mask = A:eq(0)})
print(A(1, 1), A(1, 2)) --> 1.0  9.0
*/

/***
Gives up this array object's reference to its memory, at once.
The memory is freed when nothing else refers to it any more (a view, the
copy of the array in another lane, another C module that holds it); the
return value tells whether this call freed it. Afterwards the array is unusable: every
element access, field, method and function raises an error
(`the array has been released`), as Lua's `file:close()` does for a
closed file; a `<close>` at the end of the block leaves it alone.
`local A <close> = …` does the same as `A:free()` when the block ends.
Without either, the collector frees the array some time after its last
use; numlu runs a full collection itself when the arrays of a Lua state
have grown by the amount `numlu.gcoptions` sets.
NumPy: – (`del a` drops one Python reference) · Fortran: `deallocate(A)`
@function array:free
@treturn boolean `true` if this call freed the memory, `false` if it is
still in use
@usage local A = numlu.zeros(1000, 1000)
-- ... work with A
A:free()                  -- 8 MB free now, not at the next collection
*/
