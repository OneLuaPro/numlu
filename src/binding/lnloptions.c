/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnloptions.c - options tables, dtype names, shapes, axis numbers and the
** form of usage errors (tasks bind-options and api-views; see
** lnloptions.h)
*/

#include "lnloptions.h"

#include <stdarg.h>
#include <string.h>

#include "lauxlib.h"

#include "lnlcomplex.h"
#include "lnlhint.h"
#include "lnlmodule.h"
#include "nlarray.h"
#include "nldtype.h"

/* ---- Usage errors ------------------------------------------------------- */

int lnl_error(lua_State *L, const char *fname, const char *fmt, ...) {
  va_list ap;
  int n = 2;
  luaL_where(L, 1);
  if (fname != NULL) {
    lua_pushstring(L, fname);
    lua_pushliteral(L, ": ");
    n = 4;
  }
  va_start(ap, fmt);
  lua_pushvfstring(L, fmt, ap);
  va_end(ap);
  lua_concat(L, n);
  return lua_error(L);
}

lua_Integer lnl_checkInteger(lua_State *L, int arg) {
  if (lua_type(L, arg) != LUA_TNUMBER)
    luaL_typeerror(L, arg, "number");
  return luaL_checkinteger(L, arg);
}

void lnl_noArguments(lua_State *L, const char *fname, const char *hint) {
  int top = lua_gettop(L);
  if (top > 1 && !(top == 2 && lua_isnil(L, 2)))
    lnl_error(L, fname, "takes no argument besides the array; %s", hint);
}

void lnl_nothingAfter(lua_State *L, const char *fname, int last,
                      const char *text) {
  int i;
  for (i = last + 1; i <= lua_gettop(L); i++)
    if (!lua_isnil(L, i))
      lnl_error(L, fname, "takes only %s", text);
}

const char *lnl_pushNumber(lua_State *L, double v) {
  char buf[NL_DOUBLE_TEXT_SIZE];
  if (nl_doubleToText(buf, sizeof buf, v, 'g', NL_SHORTEST) == 0)
    return lua_pushliteral(L, "?");  /* no "C" locale: never after the
                                        process-wide step */
  return lua_pushstring(L, buf);
}

const char *lnl_pushShape(lua_State *L, int ndim, const int64_t *shape) {
  luaL_Buffer b;
  int k;
  luaL_buffinit(L, &b);
  for (k = 0; k < ndim; k++) {
    if (k > 0)
      luaL_addchar(&b, 'x');
    lua_pushfstring(L, "%I", (LUAI_UACINT)shape[k]);
    luaL_addvalue(&b);
  }
  luaL_pushresult(&b);
  return lua_tostring(L, -1);
}

const char *lnl_pushKey(lua_State *L, int idx) {
  size_t len;
  const char *s;
  switch (lua_type(L, idx)) {
  case LUA_TSTRING:
    s = lua_tolstring(L, idx, &len);
    lnl_pushShown(L, s, len);
    lua_pushfstring(L, "the key '%s'", lua_tostring(L, -1));
    lua_remove(L, -2);
    return lua_tostring(L, -1);
  case LUA_TNUMBER:
    if (lua_isinteger(L, idx))
      return lua_pushfstring(L, "the key %I",
                             (LUAI_UACINT)lua_tointeger(L, idx));
    lnl_pushNumber(L, (double)lua_tonumber(L, idx));
    lua_pushfstring(L, "the key %s", lua_tostring(L, -1));
    lua_remove(L, -2);
    return lua_tostring(L, -1);
  default:
    return lua_pushfstring(L, "a key of type %s", luaL_typename(L, idx));
  }
}

int lnl_strayKey(lua_State *L, int t, lua_Integer n) {
  lua_pushnil(L);
  while (lua_next(L, t) != 0) {
    lua_pop(L, 1);                              /* the value */
    if (lua_type(L, -1) == LUA_TNUMBER && lua_isinteger(L, -1)) {
      lua_Integer k = lua_tointeger(L, -1);
      if (k >= 1 && k <= n)
        continue;
    }
    return 1;                                   /* the key stays */
  }
  return 0;
}

/* The name of the type of the value at idx for "got ...": __name of its
   metatable if that is a string ("numlu.array", "complex number",
   "FILE*"), as luaL_typeerror does; pushes it */
static const char *pushTypeName(lua_State *L, int idx) {
  int mt;
  idx = lua_absindex(L, idx);
  mt = luaL_getmetafield(L, idx, "__name");
  if (mt == LUA_TSTRING)
    return lua_tostring(L, -1);
  if (mt != LUA_TNIL)
    lua_pop(L, 1);                              /* a __name of another type */
  if (lua_type(L, idx) == LUA_TLIGHTUSERDATA)
    return lua_pushliteral(L, "light userdata");
  return lua_pushstring(L, luaL_typename(L, idx));
}

/* Longer names given by a script are cut in messages */
#define SHOW_MAX 64

const char *lnl_pushShown(lua_State *L, const char *s, size_t len) {
  luaL_Buffer b;
  size_t k, n = len > SHOW_MAX ? SHOW_MAX : len;
  luaL_buffinit(L, &b);
  for (k = 0; k < n; k++) {
    unsigned char c = (unsigned char)s[k];
    if (c < 32 || c == 127) {
      lua_pushfstring(L, "\\%d", (int)c);
      luaL_addvalue(&b);
    } else {
      luaL_addchar(&b, (char)c);
    }
  }
  if (n < len)
    luaL_addstring(&b, "...");
  luaL_pushresult(&b);
  return lua_tostring(L, -1);
}

/* ---- Options tables ----------------------------------------------------- */

#define PLAIN_TABLE "expected an array or an options table, got a plain " \
  "table; use numlu.array{...}"

int lnl_isOptions(lua_State *L, int idx) {
  int t, ok = 1;
  if (!lua_istable(L, idx) || !lua_checkstack(L, 2))
    return 0;
  t = lua_absindex(L, idx);
  lua_pushnil(L);
  while (lua_next(L, t) != 0) {
    lua_pop(L, 1);                              /* the value */
    if (lua_type(L, -1) != LUA_TSTRING) {
      lua_pop(L, 1);                            /* the key */
      ok = 0;
      break;
    }
  }
  return ok;
}

/* Byte order of two names that need not end with '\0' */
static int nameBefore(const char *a, size_t la, const char *b, size_t lb) {
  int c = memcmp(a, b, la < lb ? la : lb);
  return c != 0 ? c < 0 : la < lb;
}

/* The index of the name in opts, or -1 */
static int findOption(const lnl_Option *opts, const char *name,
                      size_t len) {
  int k;
  for (k = 0; opts[k].name != NULL; k++)
    if (strlen(opts[k].name) == len && memcmp(opts[k].name, name, len) == 0)
      return k;
  return -1;
}

/* Raises the error for the unknown option name, with the allow list */
static int unknownOption(lua_State *L, const char *fname,
                         const lnl_Option *opts, const char *name,
                         size_t len) {
  luaL_Buffer b;
  int k;
  const char *shown = lnl_pushShown(L, name, len);
  luaL_buffinit(L, &b);
  if (opts[0].name == NULL) {
    luaL_addstring(&b, "this function takes no options");
  } else {
    luaL_addstring(&b, "allowed: ");
    for (k = 0; opts[k].name != NULL; k++) {
      if (k > 0)
        luaL_addstring(&b, ", ");
      luaL_addstring(&b, opts[k].name);
    }
  }
  luaL_pushresult(&b);
  return lnl_error(L, fname, "unknown option '%s' (%s)", shown,
                   lua_tostring(L, -1));
}

/* What the types of an option are, for "must be ...": "a boolean", "an
   integer or a string", ...; pushes it */
static const char *pushTypesText(lua_State *L, unsigned types) {
  static const struct {
    unsigned bit;
    const char *text;
  } names[] = {
    {LNL_OPT_BOOLEAN, "a boolean"},
    {LNL_OPT_INTEGER, "an integer"},
    {LNL_OPT_NUMBER, "a number"},
    {LNL_OPT_STRING, "a string"},
    {LNL_OPT_DTYPE, "a dtype name"},
    {LNL_OPT_ARRAY, "an array"},
    {LNL_OPT_TABLE, "a table"},
    {LNL_OPT_COMPLEX, "a complex number"},
  };
  const int nnames = (int)(sizeof names / sizeof names[0]);
  luaL_Buffer b;
  int k, n = 0, seen = 0;
  if ((types & LNL_OPT_NUMBER) != 0)
    types &= ~LNL_OPT_INTEGER;                  /* every integer is a number */
  for (k = 0; k < nnames; k++)
    if ((types & names[k].bit) != 0)
      n++;
  luaL_buffinit(L, &b);
  for (k = 0; k < nnames; k++)
    if ((types & names[k].bit) != 0) {
      if (seen > 0)
        luaL_addstring(&b, seen == n - 1 ? " or " : ", ");
      luaL_addstring(&b, names[k].text);
      seen++;
    }
  luaL_pushresult(&b);
  return lua_tostring(L, -1);
}

/* Raises "option 'x' must be <types>, got <got>" for the value at -1;
   got is the text of the value for an integer option given a number
   with a fraction, else the name of its type */
static int wrongType(lua_State *L, const char *fname, const lnl_Option *opt,
                     int showValue) {
  int v = lua_gettop(L);
  const char *types = pushTypesText(L, opt->types);
  const char *got = showValue ? lnl_pushNumber(L, lua_tonumber(L, v))
                              : pushTypeName(L, v);
  return lnl_error(L, fname, "option '%s' must be %s, got %s", opt->name,
                   types, got);
}

/* Raises "option 'norm' must be 'backward', 'ortho' or 'forward', got
   'orto'" */
static int wrongValue(lua_State *L, const char *fname,
                      const lnl_Option *opt, const char *s, size_t len) {
  luaL_Buffer b;
  int k, n = 0;
  const char *got = lnl_pushShown(L, s, len);
  while (opt->values[n] != NULL)
    n++;
  luaL_buffinit(L, &b);
  for (k = 0; k < n; k++) {
    if (k > 0)
      luaL_addstring(&b, k == n - 1 ? " or " : ", ");
    luaL_addchar(&b, '\'');
    luaL_addstring(&b, opt->values[k]);
    luaL_addchar(&b, '\'');
  }
  luaL_pushresult(&b);
  return lnl_error(L, fname, "option '%s' must be %s, got '%s'", opt->name,
                   lua_tostring(L, -1), got);
}

/* Checks the value at -1 for opt and fills *out */
static void checkValue(lua_State *L, const char *fname,
                       const lnl_Option *opt, lnl_OptValue *out) {
  unsigned m = opt->types;
  switch (lua_type(L, -1)) {
  case LUA_TBOOLEAN:
    if ((m & LNL_OPT_BOOLEAN) == 0)
      break;
    out->type = LNL_OPT_BOOLEAN;
    out->b = lua_toboolean(L, -1);
    return;
  case LUA_TNUMBER:
    if ((m & LNL_OPT_INTEGER) != 0) {
      int isint;
      lua_Integer i = lua_tointegerx(L, -1, &isint);
      if (isint) {
        out->type = LNL_OPT_INTEGER;
        out->i = i;
        out->n = (lua_Number)i;
        return;
      }
      if ((m & LNL_OPT_NUMBER) == 0)
        wrongType(L, fname, opt, 1);
    }
    if ((m & LNL_OPT_NUMBER) == 0)
      break;
    out->type = LNL_OPT_NUMBER;
    out->n = lua_tonumber(L, -1);
    return;
  case LUA_TSTRING: {
    size_t len;
    const char *s = lua_tolstring(L, -1, &len);
    if ((m & LNL_OPT_DTYPE) != 0) {
      out->type = LNL_OPT_DTYPE;
      out->i = lnl_checkDtype(L, fname, s, len);
    } else if ((m & LNL_OPT_STRING) != 0) {
      out->type = LNL_OPT_STRING;
      out->i = 0;
      if (opt->values != NULL) {
        int k;
        for (k = 0; opt->values[k] != NULL; k++)
          if (strlen(opt->values[k]) == len
              && memcmp(opt->values[k], s, len) == 0)
            break;
        if (opt->values[k] == NULL)
          wrongValue(L, fname, opt, s, len);
        out->i = k;
      }
    } else {
      break;
    }
    out->s = s;
    out->len = len;
    return;
  }
  case LUA_TTABLE:
    if ((m & LNL_OPT_TABLE) == 0)
      break;
    out->type = LNL_OPT_TABLE;
    return;
  case LUA_TUSERDATA:
    if ((m & LNL_OPT_ARRAY) != 0 && luaL_testudata(L, -1, LNL_ARRAY_MT)) {
      out->type = LNL_OPT_ARRAY;
      return;
    }
    if ((m & LNL_OPT_COMPLEX) != 0 && lnl_toComplex(L, -1, &out->z)) {
      out->type = LNL_OPT_COMPLEX;
      return;
    }
    break;
  default:
    break;
  }
  wrongType(L, fname, opt, 0);
}

int lnl_checkOptions(lua_State *L, int arg, const char *fname,
                     const lnl_Option *opts, lnl_OptValue *out) {
  int t, k, given = 0, badKey = LUA_TNONE;
  const char *unknown = NULL;
  size_t unknownLen = 0;
  for (k = 0; opts[k].name != NULL; k++)
    memset(&out[k], 0, sizeof out[k]);
  if (lua_isnoneornil(L, arg))
    return 0;
  if (!lua_istable(L, arg))
    return luaL_typeerror(L, arg, "options table");
  t = lua_absindex(L, arg);
  luaL_checkstack(L, 8, NULL);
  /* 1. the keys: a number key wins over every other error, then a key of
     another type, then the first unknown name in byte order; the
     strings stay valid, the table holds them */
  lua_pushnil(L);
  while (lua_next(L, t) != 0) {
    int kt = lua_type(L, -2);
    lua_pop(L, 1);                              /* the value */
    if (kt == LUA_TNUMBER) {
      lua_pop(L, 1);                            /* the key */
      return luaL_argerror(L, arg, PLAIN_TABLE);
    }
    if (kt != LUA_TSTRING) {
      if (badKey == LUA_TNONE)
        badKey = kt;
    } else {                                    /* lua_tolstring only on
                                                   a string key */
      size_t len;
      const char *name = lua_tolstring(L, -1, &len);
      if (findOption(opts, name, len) >= 0)
        given++;
      else if (unknown == NULL || nameBefore(name, len, unknown, unknownLen)) {
        unknown = name;
        unknownLen = len;
      }
    }
  }
  if (badKey != LUA_TNONE) {
    lua_pushfstring(L, "expected an array or an options table, got a "
                    "table with a key of type %s", lua_typename(L, badKey));
    return luaL_argerror(L, arg, lua_tostring(L, -1));
  }
  if (unknown != NULL)
    return unknownOption(L, fname, opts, unknown, unknownLen);
  /* 2. the values, in the order of the allow list */
  if (given > 0)
    for (k = 0; opts[k].name != NULL; k++) {
      lua_pushstring(L, opts[k].name);
      if (lua_rawget(L, t) != LUA_TNIL)
        checkValue(L, fname, &opts[k], &out[k]);
      lua_pop(L, 1);
    }
  return given;
}

void lnl_pushOption(lua_State *L, int arg, const char *name) {
  int t = lua_absindex(L, arg);
  if (!lua_istable(L, t)) {
    lua_pushnil(L);
    return;
  }
  lua_pushstring(L, name);
  lua_rawget(L, t);
}

/* ---- dtype names -------------------------------------------------------- */

/* Names of NumPy and C that are not dtype names of numlu */
static const struct {
  const char *name;
  int code;
} dtypeAliases[] = {
  {"float", NL_FLOAT64},
  {"double", NL_FLOAT64},
  {"single", NL_FLOAT32},
  {"int", NL_INT64},
  {"complex", NL_COMPLEX128},
};

/* At most this many names in one "did you mean" */
#define DTYPE_SHOW 3

int lnl_checkDtype(lua_State *L, const char *fname, const char *name,
                   size_t len) {
  int code = nl_dtypeFromName(name, len), k, n = 0, best;
  int cand[NL_NDTYPES];
  const char *shown;
  luaL_Buffer b;
  if (code != NL_NOTYPE)
    return code;
  shown = lnl_pushShown(L, name, len);
  luaL_buffinit(L, &b);
  for (k = 0; k < (int)(sizeof dtypeAliases / sizeof dtypeAliases[0]); k++)
    if (strlen(dtypeAliases[k].name) == len
        && memcmp(dtypeAliases[k].name, name, len) == 0) {
      cand[n++] = dtypeAliases[k].code;
      break;
    }
  if (n == 0) {
    /* the closest names within the limit, in the order of the codes */
    int limit = lnl_hintLimit(len);
    best = limit + 1;
    for (k = 0; k < NL_NDTYPES; k++) {
      const char *dn = nl_dtype(k)->name;
      int d = lnl_hintDistance(name, len, dn, strlen(dn));
      if (d > limit)
        continue;
      if (d < best) {
        best = d;
        n = 0;
      }
      if (d == best && n < DTYPE_SHOW)
        cand[n++] = k;
    }
  }
  if (n > 0) {
    luaL_addstring(&b, "did you mean ");
    for (k = 0; k < n; k++) {
      if (k > 0)
        luaL_addstring(&b, k == n - 1 ? " or " : ", ");
      luaL_addchar(&b, '\'');
      luaL_addstring(&b, nl_dtype(cand[k])->name);
      luaL_addchar(&b, '\'');
    }
    luaL_addchar(&b, '?');
  } else {
    luaL_addstring(&b, "dtypes: ");
    for (k = 0; k < NL_NDTYPES; k++) {
      if (k > 0)
        luaL_addstring(&b, ", ");
      luaL_addstring(&b, nl_dtype(k)->name);
    }
  }
  luaL_pushresult(&b);
  return lnl_error(L, fname, "unknown dtype '%s' (%s)", shown,
                   lua_tostring(L, -1));
}

/* ---- Shapes ------------------------------------------------------------- */

/* The length at idx for axis (from 1): a Lua number with an integer value;
   a negative one only if refuse is 0 */
static int64_t checkLength(lua_State *L, const char *fname, int idx,
                           int axis, int refuse) {
  int isnum;
  lua_Integer n = lua_tointegerx(L, idx, &isnum);
  if (!isnum)
    lnl_error(L, fname, "length %s of axis %d has no integer "
              "representation", lnl_pushNumber(L, (double)lua_tonumber(L,
                                                                    idx)),
              axis);
  if (n < 0 && refuse)
    lnl_error(L, fname, "length %I of axis %d is negative", (LUAI_UACINT)n,
              axis);
  return (int64_t)n;
}

void lnl_checkShape(lua_State *L, const char *fname, int first, int last,
                    int creates, int32_t *ndim, int64_t *shape) {
  int i;
  if (lua_type(L, first) == LUA_TTABLE) {
    lua_Integer n = (lua_Integer)lua_rawlen(L, first);
    if (last > first)
      lnl_error(L, fname, "a shape table and further %s; give the shape "
                "either as a table or as lengths",
                creates ? "lengths" : "arguments");
    if (lnl_strayKey(L, first, n)) {
      const char *key = lnl_pushKey(L, -1);
      if (creates && lua_type(L, -2) == LUA_TSTRING)
        lnl_error(L, fname, "the shape table has %s; the options table "
                  "follows the shape (%s({3, 4}, {dtype = ...}))", key,
                  fname);
      lnl_error(L, fname, "the shape table has %s besides its lengths 1 "
                "to %I", key, (LUAI_UACINT)n);
    }
    if (n == 0)
      lnl_error(L, fname, "the shape table is empty; an array has at "
                "least one axis");
    if (n > NL_MAXDIM)
      lnl_error(L, fname, "the shape table has %I lengths; an array has at "
                "most %d axes", (LUAI_UACINT)n, NL_MAXDIM);
    for (i = 1; i <= (int)n; i++) {
      if (lua_rawgeti(L, first, i) != LUA_TNUMBER)
        lnl_error(L, fname, "length %d of the shape table is %s, not a "
                  "number", i, luaL_typename(L, -1));
      shape[i - 1] = checkLength(L, fname, -1, i, creates);
      lua_pop(L, 1);
    }
    *ndim = (int32_t)n;
    return;
  }
  if (last - first + 1 > NL_MAXDIM)
    lnl_error(L, fname, "%d lengths; an array has at most %d axes",
              last - first + 1, NL_MAXDIM);
  for (i = first; i <= last; i++) {
    if (lua_type(L, i) != LUA_TNUMBER)
      luaL_typeerror(L, i, i == first ? "number or table" : "number");
    shape[i - first] = checkLength(L, fname, i, i - first + 1, creates);
  }
  *ndim = (int32_t)(last - first + 1);
}

/* ---- Axis numbers ------------------------------------------------------- */

int lnl_checkAxis(lua_State *L, const char *fname, lua_Integer k,
                  int ndim) {
  const char *range;
  if (k >= 1 && k <= ndim)
    return (int)(k - 1);
  range = ndim == 1 ? lua_pushliteral(L, "the only axis is 1")
                    : lua_pushfstring(L, "axes are 1..%d", ndim);
  if (k < 0)
    return lnl_error(L, fname, "axis %I: %s; the last axis is A.ndim",
                     (LUAI_UACINT)k, range);
  if (k == 0)
    return lnl_error(L, fname, "axis 0: %s (axes count from 1)", range);
  return lnl_error(L, fname, "axis %I: %s", (LUAI_UACINT)k, range);
}

int lnl_checkPosition(lua_State *L, const char *fname, lua_Integer k,
                      int ndim) {
  const char *range;
  if (k >= 1 && k <= (lua_Integer)ndim + 1)
    return (int)(k - 1);
  range = lua_pushfstring(L, "positions are 1..%d", ndim + 1);
  if (k < 0)
    return lnl_error(L, fname, "position %I: %s; the last position is "
                     "A.ndim + 1", (LUAI_UACINT)k, range);
  if (k == 0)
    return lnl_error(L, fname, "position 0: %s (positions count from 1)",
                     range);
  return lnl_error(L, fname, "position %I: %s", (LUAI_UACINT)k, range);
}

int lnl_oneAxis(lua_State *L, const char *fname, int given, lua_Integer k,
                int ndim, const int64_t *shape, const char *callPre,
                const char *callPost) {
  const char *s;
  if (given)
    return lnl_checkAxis(L, fname, k, ndim);
  if (ndim == 1)
    return 0;
  s = lnl_pushShape(L, ndim, shape);
  if (ndim == 2)
    return lnl_error(L, fname, "shape %s needs an axis: %s1%s runs down "
                     "each column, %s2%s along each row", s, callPre,
                     callPost, callPre, callPost);
  return lnl_error(L, fname, "shape %s needs an axis: %sk%s runs along "
                   "axis k, k = 1..%d", s, callPre, callPost, ndim);
}
