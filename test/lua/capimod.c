/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** capimod.c - a foreign C module that calls every entry of numlu's C API
** (tasks capi-base, capi-foreign and capi-retain, design #266 to #268) for
** test/lua/process/capi_spec.lua, capi_foreign_spec.lua,
** capi_retain_spec.lua, capi_lanes_spec.lua and capi_order.lua. It knows
** only numlu.h, which it includes first (the header must stand alone), and
** the headers of Lua, and does not link against numlu. Every function
** checks that the entries leave the stack as numlu.h says.
**
**   capimod.version()        major, minor and size of the imported table,
**                            and sizeof(numlu_CAPI) here
**   capimod.import()         numlu_import again; returns nothing
**   capimod.fake(major, minor, bytes)
**                            a userdata with the first fields of a
**                            function table, for the registry
**   capimod.test(x)          testArray
**   capimod.check(x)         checkArray; returns nothing
**   capimod.info(x [, size [, neg]])
**                            info with out->size = size (default
**                            sizeof(numlu_Info)) into memory filled with
**                            0xAA: the return code, a table of the fields
**                            and the number of bytes changed; neg = true
**                            passes the index -1
**   capimod.upvalue(x)       a function that returns testArray and the
**                            code of info for its upvalue x; called with
**                            true it leaves out info
**   capimod.get(x, i, ...)   the element (i, ...) through data and
**                            strides, a complex one as two numbers
**   capimod.create(dtype, n, ...)
**                            create with the shape (n, ...) and element k
**                            = k (bool: k % 3, complex: k - k i)
**   capimod.raw(dtype, ndim, [length, ...])
**                            create with these arguments, shape NULL
**                            without a length
**   capimod.many(n)          n arrays in one call; returns how many
**                            values lie on the stack
**   capimod.like(x)          a float64 array of the shape of x, the shape
**                            passed on from info; every element 1
**   capimod.safe(x)          the sum of the float64 vector x in the safe
**                            order, or nil if x was released meanwhile
**   capimod.warned(x)        the same in the order numlu.h warns of: the
**                            pointer of x is fetched before create
**   capimod.two(a, b)        checkArray on both, then the codes of info
**   capimod.twotest(a, b)    the same with testArray
**   capimod.infos(a, b)      the codes of info without a check before
**   capimod.foreign(n, ...)  fromForeign: a float64 vector of n elements
**                            1, 2, ... on memory of this module, released
**                            with free; the full contract of the entry is
**                            tested with ownmod.c
**   capimod.lowmem()         the result of lowMemory
**   capimod.hold(x [, how])  retain: the handle as a light userdata, which
**                            nothing releases but capimod.drop; how =
**                            "negative" passes the index -1, "upvalue" an
**                            upvalue
**   capimod.held(h [, size]) bufferInfo of the handle h (nil: NULL); the
**                            same results as capimod.info
**   capimod.drop(h)          release of the handle h (nil: NULL)
**   capimod.retained(x)      the sum of the float64 vector x in the second
**                            safe order: retain, bufferInfo, create, then
**                            the sum with the pointers from before create
*/

#include "numlu.h"

#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define CAPIMOD_EXPORT __declspec(dllexport)
#else
#define CAPIMOD_EXPORT __attribute__((visibility("default")))
#endif

CAPIMOD_EXPORT int luaopen_capimod(lua_State *L);

#define MAXDIM 40               /* above numlu's limit */

/* The table is an upvalue of every function: no global state, so the
   module can run in several lanes at once */
static const numlu_CAPI *table(lua_State *L) {
  return (const numlu_CAPI *)lua_touserdata(L, lua_upvalueindex(1));
}

static void balanced(lua_State *L, int top, const char *what) {
  if (lua_gettop(L) != top)
    luaL_error(L, "capimod: %s left %d values on the stack", what,
               lua_gettop(L) - top);
}

/* ---- Import ------------------------------------------------------------- */

static int l_version(lua_State *L) {
  const numlu_CAPI *api = table(L);
  lua_pushinteger(L, api->major);
  lua_pushinteger(L, api->minor);
  lua_pushinteger(L, (lua_Integer)api->size);
  lua_pushinteger(L, (lua_Integer)sizeof(numlu_CAPI));
  return 4;
}

static int l_import(lua_State *L) {
  int top = lua_gettop(L);
  if (numlu_import(L) != table(L))
    return luaL_error(L, "capimod: another table");
  balanced(L, top, "numlu_import");
  return 0;
}

static int l_fake(lua_State *L) {
  numlu_CAPI *t;
  t = (numlu_CAPI *)lua_newuserdatauv(L, sizeof *t, 0);
  memset(t, 0, sizeof *t);
  t->major = (int32_t)luaL_checkinteger(L, 1);
  t->minor = (int32_t)luaL_checkinteger(L, 2);
  t->size = (size_t)(sizeof *t + (size_t)luaL_checkinteger(L, 3));
  return 1;
}

/* ---- testArray, checkArray, info ---------------------------------------- */

static int l_test(lua_State *L) {
  int top = lua_gettop(L);
  int32_t r = table(L)->testArray(L, 1);
  balanced(L, top, "testArray");
  lua_pushinteger(L, r);
  return 1;
}

static int l_check(lua_State *L) {
  int top = lua_gettop(L);
  table(L)->checkArray(L, 1);
  balanced(L, top, "checkArray");
  return 0;
}

static void pushList(lua_State *L, const int64_t *v, int32_t n) {
  int32_t k;
  lua_newtable(L);
  for (k = 0; k < n; k++) {
    lua_pushinteger(L, (lua_Integer)v[k]);
    lua_rawseti(L, -2, (lua_Integer)k + 1);
  }
}

/* info of the value at idx, or bufferInfo of h if idx is 0 */
static int describe(lua_State *L, int idx, const numlu_Buffer *h,
                    size_t size) {
  union {
    numlu_Info i;
    unsigned char bytes[2 * sizeof(numlu_Info)];
  } u;
  int64_t shape[MAXDIM], strides[MAXDIM];
  int top;
  int32_t code, k;
  size_t changed = sizeof u.bytes;
  if (idx < 0)
    lua_settop(L, 1);
  memset(u.bytes, 0xAA, sizeof u.bytes);
  u.i.size = size;
  top = lua_gettop(L);
  code = idx != 0 ? table(L)->info(L, idx, &u.i)
    : table(L)->bufferInfo(h, &u.i);
  balanced(L, top, "info");
  while (changed > sizeof(size_t) && u.bytes[changed - 1] == 0xAA)
    changed--;
  lua_pushinteger(L, code);
  if (code != NUMLU_OK) {
    lua_pushboolean(L, changed > sizeof(size_t) && u.i.data == NULL
                    && u.i.shape == NULL && u.i.strides == NULL
                    && u.i.ndim == 0);
    lua_pushinteger(L, (lua_Integer)changed);
    return 3;
  }
  if (u.i.ndim > MAXDIM)
    return luaL_error(L, "capimod: ndim is %d", (int)u.i.ndim);
  /* values first, then objects of Lua */
  for (k = 0; k < u.i.ndim; k++) {
    shape[k] = u.i.shape[k];
    strides[k] = u.i.strides[k];
  }
  lua_newtable(L);
  lua_pushinteger(L, (lua_Integer)u.i.size);
  lua_setfield(L, -2, "size");
  lua_pushinteger(L, u.i.dtype);
  lua_setfield(L, -2, "dtype");
  lua_pushinteger(L, u.i.ndim);
  lua_setfield(L, -2, "ndim");
  lua_pushinteger(L, (lua_Integer)u.i.flags);
  lua_setfield(L, -2, "flags");
  lua_pushinteger(L, (lua_Integer)((uintptr_t)u.i.data % 64));
  lua_setfield(L, -2, "align");
  pushList(L, shape, u.i.ndim);
  lua_setfield(L, -2, "shape");
  pushList(L, strides, u.i.ndim);
  lua_setfield(L, -2, "strides");
  lua_pushinteger(L, (lua_Integer)changed);
  return 3;
}

static int l_info(lua_State *L) {
  size_t size = (size_t)luaL_optinteger(L, 2, sizeof(numlu_Info));
  return describe(L, lua_toboolean(L, 3) ? -1 : 1, NULL, size);
}

static int l_ofUpvalue(lua_State *L) {
  int idx = lua_upvalueindex(2), top = lua_gettop(L);
  numlu_Info in;
  int32_t is = table(L)->testArray(L, idx), code;
  if (lua_toboolean(L, 1)) {
    lua_pushinteger(L, is);
    return 1;
  }
  in.size = sizeof in;
  code = table(L)->info(L, idx, &in);
  balanced(L, top, "an entry with an upvalue");
  lua_pushinteger(L, is);
  lua_pushinteger(L, code);
  return 2;
}

static int l_upvalue(lua_State *L) {
  lua_pushvalue(L, lua_upvalueindex(1));
  lua_pushvalue(L, 1);
  lua_pushcclosure(L, l_ofUpvalue, 2);
  return 1;
}

static int l_get(lua_State *L) {
  numlu_Info in;
  const char *p;
  int32_t k;
  in.size = sizeof in;
  table(L)->checkArray(L, 1);
  if (table(L)->info(L, 1, &in) != NUMLU_OK
      || lua_gettop(L) != in.ndim + 1)
    return luaL_error(L, "capimod: get: a released array or wrong indices");
  p = (const char *)in.data;
  for (k = 0; k < in.ndim; k++) {
    int64_t i = (int64_t)lua_tointeger(L, k + 2);
    if (i < 1 || i > in.shape[k])
      return luaL_error(L, "capimod: get: index");
    p += (i - 1) * in.strides[k];
  }
#define GET(code, type, push) \
  case code: push(L, *(const type *)(const void *)p); return 1
#define GETZ(code, type) \
  case code: { \
    type re = ((const type *)(const void *)p)[0]; \
    type im = ((const type *)(const void *)p)[1]; \
    lua_pushnumber(L, re); \
    lua_pushnumber(L, im); \
    return 2; \
  }
  switch (in.dtype) {
  GET(NUMLU_BOOL, uint8_t, lua_pushboolean);
  GET(NUMLU_INT8, int8_t, lua_pushinteger);
  GET(NUMLU_UINT8, uint8_t, lua_pushinteger);
  GET(NUMLU_INT16, int16_t, lua_pushinteger);
  GET(NUMLU_UINT16, uint16_t, lua_pushinteger);
  GET(NUMLU_INT32, int32_t, lua_pushinteger);
  GET(NUMLU_UINT32, uint32_t, lua_pushinteger);
  GET(NUMLU_INT64, int64_t, lua_pushinteger);
  GET(NUMLU_FLOAT32, float, lua_pushnumber);
  GET(NUMLU_FLOAT64, double, lua_pushnumber);
  GETZ(NUMLU_COMPLEX64, float)
  GETZ(NUMLU_COMPLEX128, double)
  default:
    return luaL_error(L, "capimod: dtype %d", (int)in.dtype);
  }
}

/* ---- create ------------------------------------------------------------- */

/* The lengths at the arguments first ... top; returns their number */
static int32_t lengths(lua_State *L, int first, int64_t *shape) {
  int k, n = lua_gettop(L) - first + 1;
  luaL_argcheck(L, n <= MAXDIM, first, "too many lengths");
  for (k = 0; k < n; k++)
    shape[k] = (int64_t)luaL_checkinteger(L, first + k);
  return n > 0 ? n : 0;
}

static int l_create(lua_State *L) {
  int64_t shape[MAXDIM], count = 1, k;
  int32_t dtype = (int32_t)luaL_checkinteger(L, 1);
  int32_t ndim = lengths(L, 2, shape);
  int top = lua_gettop(L), j;
  void *p = table(L)->create(L, dtype, ndim, shape);
  balanced(L, top + 1, "create");
  if (p == NULL)
    return luaL_error(L, "capimod: create returned NULL");
  for (j = 0; j < ndim; j++)
    count *= shape[j];
#define PUT(code, type, value) \
  case code: \
    for (k = 1; k <= count; k++) \
      ((type *)p)[k - 1] = (type)(value); \
    break
#define PUTZ(code, type) \
  case code: \
    for (k = 1; k <= count; k++) { \
      ((type *)p)[2 * k - 2] = (type)k; \
      ((type *)p)[2 * k - 1] = (type)-k; \
    } \
    break
  switch (dtype) {
  PUT(NUMLU_BOOL, uint8_t, k % 3);
  PUT(NUMLU_INT8, int8_t, k);
  PUT(NUMLU_UINT8, uint8_t, k);
  PUT(NUMLU_INT16, int16_t, k);
  PUT(NUMLU_UINT16, uint16_t, k);
  PUT(NUMLU_INT32, int32_t, k);
  PUT(NUMLU_UINT32, uint32_t, k);
  PUT(NUMLU_INT64, int64_t, k);
  PUT(NUMLU_FLOAT32, float, k);
  PUT(NUMLU_FLOAT64, double, k);
  PUTZ(NUMLU_COMPLEX64, float);
  PUTZ(NUMLU_COMPLEX128, double);
  default:
    return luaL_error(L, "capimod: dtype %d", (int)dtype);
  }
  return 1;
}

static int l_raw(lua_State *L) {
  int64_t shape[MAXDIM];
  int32_t n = lengths(L, 3, shape);
  table(L)->create(L, (int32_t)luaL_checkinteger(L, 1),
                   (int32_t)luaL_checkinteger(L, 2),
                   n > 0 ? shape : NULL);
  return 1;
}

static int l_many(lua_State *L) {
  int64_t two = 2;
  int k, n = (int)luaL_checkinteger(L, 1);
  for (k = 0; k < n; k++) {
    double *p = (double *)table(L)->create(L, NUMLU_FLOAT64, 1, &two);
    p[0] = p[1] = k;
  }
  lua_pushinteger(L, lua_gettop(L) - 1);
  return 1;
}

static int l_like(lua_State *L) {
  numlu_Info in;
  double *y;
  int64_t n = 1, k;
  in.size = sizeof in;
  table(L)->checkArray(L, 1);
  if (table(L)->info(L, 1, &in) != NUMLU_OK)
    return luaL_error(L, "capimod: like: a released array");
  for (k = 0; k < in.ndim; k++)
    n *= in.shape[k];
  y = (double *)table(L)->create(L, NUMLU_FLOAT64, in.ndim, in.shape);
  for (k = 0; k < n; k++)
    y[k] = 1.0;
  return 1;
}

/* ---- The orders --------------------------------------------------------- */

static double sumOf(const numlu_Info *in) {
  const char *p = (const char *)in->data;
  double s = 0.0;
  int64_t k;
  for (k = 0; k < in->shape[0]; k++)
    s += *(const double *)(const void *)(p + k * in->strides[0]);
  return s;
}

static int l_safe(lua_State *L) {
  static const int64_t two = 2;
  numlu_Info in;
  double *y;
  in.size = sizeof in;
  table(L)->checkArray(L, 1);
  y = (double *)table(L)->create(L, NUMLU_FLOAT64, 1, &two);
  y[0] = y[1] = 0.0;
  if (table(L)->info(L, 1, &in) != NUMLU_OK) {
    lua_pushnil(L);
    return 1;
  }
  lua_pushnumber(L, sumOf(&in));
  return 1;
}

static int l_warned(lua_State *L) {
  static const int64_t two = 2;
  numlu_Info in;
  double *y;
  in.size = sizeof in;
  table(L)->checkArray(L, 1);
  if (table(L)->info(L, 1, &in) != NUMLU_OK)
    return luaL_error(L, "capimod: warned: a released array");
  y = (double *)table(L)->create(L, NUMLU_FLOAT64, 1, &two);
  y[0] = y[1] = 0.0;
  lua_pushnumber(L, sumOf(&in));        /* wrong: in is from before */
  return 1;
}

static int codes(lua_State *L) {
  numlu_Info a, b;
  int32_t ca, cb;
  double s = 0.0;
  a.size = b.size = sizeof a;
  ca = table(L)->info(L, 1, &a);
  cb = table(L)->info(L, 2, &b);
  if (ca == NUMLU_OK)
    s += sumOf(&a);
  if (cb == NUMLU_OK)
    s += sumOf(&b);
  lua_pushinteger(L, ca);
  lua_pushinteger(L, cb);
  lua_pushnumber(L, s);
  return 3;
}

static int l_two(lua_State *L) {
  table(L)->checkArray(L, 1);
  table(L)->checkArray(L, 2);
  return codes(L);
}

static int l_twotest(lua_State *L) {
  if (!table(L)->testArray(L, 1) || !table(L)->testArray(L, 2))
    return luaL_error(L, "capimod: twotest: no array");
  return codes(L);
}

/* ---- fromForeign, lowMemory --------------------------------------------- */

static void freeBlock(void *data, void *ctx) {
  (void)ctx;
  free(data);
}

static int l_foreign(lua_State *L) {
  int64_t n = (int64_t)luaL_checkinteger(L, 1), k;
  int top = lua_gettop(L);
  double *p;
  luaL_argcheck(L, n >= 1 && n <= 1 << 20, 1, "length");
  p = (double *)malloc((size_t)n * sizeof *p);
  if (p == NULL)
    return luaL_error(L, "capimod: not enough memory");
  for (k = 0; k < n; k++)
    p[k] = (double)(k + 1);
  table(L)->fromForeign(L, p, NUMLU_FLOAT64, 1, &n, NULL, 0, freeBlock,
                        NULL);
  balanced(L, top + 1, "fromForeign");
  return 1;
}

static int l_lowmem(lua_State *L) {
  int top = lua_gettop(L);
  int32_t r = table(L)->lowMemory(L);
  balanced(L, top, "lowMemory");
  lua_pushinteger(L, r);
  return 1;
}

/* ---- retain, bufferInfo, release ---------------------------------------- */

/* The handle at argument 1, NULL for nil */
static numlu_Buffer *handle(lua_State *L) {
  if (lua_isnil(L, 1))
    return NULL;
  luaL_checktype(L, 1, LUA_TLIGHTUSERDATA);
  return (numlu_Buffer *)lua_touserdata(L, 1);
}

static int l_holdUpvalue(lua_State *L) {
  lua_pushlightuserdata(L, table(L)->retain(L, lua_upvalueindex(2)));
  return 1;
}

static int l_hold(lua_State *L) {
  const char *how = luaL_optstring(L, 2, "argument");
  int idx = *how == 'n' ? -1 : 1, top;
  numlu_Buffer *h;
  if (*how == 'u') {
    lua_pushvalue(L, lua_upvalueindex(1));
    lua_pushvalue(L, 1);
    lua_pushcclosure(L, l_holdUpvalue, 2);
    lua_replace(L, 1);
    lua_settop(L, 1);
    lua_call(L, 0, 1);
    return 1;
  }
  if (idx < 0)
    lua_settop(L, 1);
  top = lua_gettop(L);
  h = table(L)->retain(L, idx);
  balanced(L, top, "retain");
  if (h == NULL)
    return luaL_error(L, "capimod: retain returned NULL");
  lua_pushlightuserdata(L, h);
  return 1;
}

static int l_held(lua_State *L) {
  size_t size = (size_t)luaL_optinteger(L, 2, sizeof(numlu_Info));
  return describe(L, 0, handle(L), size);
}

static int l_drop(lua_State *L) {
  table(L)->release(handle(L));
  return 0;
}

static int l_retained(lua_State *L) {
  static const int64_t two = 2;
  numlu_Info in;
  numlu_Buffer *h;
  double *y, s;
  in.size = sizeof in;
  h = table(L)->retain(L, 1);
  table(L)->bufferInfo(h, &in);
  y = (double *)table(L)->create(L, NUMLU_FLOAT64, 1, &two);
  y[0] = y[1] = 0.0;
  s = sumOf(&in);               /* right: in belongs to the handle */
  table(L)->release(h);
  lua_pushnumber(L, s);
  return 1;
}

static const luaL_Reg funcs[] = {
  {"check", l_check}, {"create", l_create}, {"drop", l_drop},
  {"fake", l_fake}, {"foreign", l_foreign}, {"get", l_get},
  {"held", l_held}, {"hold", l_hold}, {"import", l_import},
  {"info", l_info}, {"infos", codes}, {"like", l_like},
  {"lowmem", l_lowmem}, {"many", l_many}, {"raw", l_raw},
  {"retained", l_retained}, {"safe", l_safe}, {"test", l_test}, {"two", l_two},
  {"twotest", l_twotest}, {"upvalue", l_upvalue}, {"version", l_version},
  {"warned", l_warned},
  {NULL, NULL}
};

CAPIMOD_EXPORT int luaopen_capimod(lua_State *L) {
  const numlu_CAPI *api = numlu_import(L);
  luaL_newlibtable(L, funcs);
  lua_pushlightuserdata(L, (void *)api);
  luaL_setfuncs(L, funcs, 1);
  return 1;
}
