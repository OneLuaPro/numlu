/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnljoin.c - joining a list of arrays into a new one: concat, stack
** (task api-join; design sections 5, 7 and 8, #34, #95, #100, #107, #132,
** #138, #179, #217, #222, #264; G94)
**
** Both read the arrays of the list onto the Lua stack before they check
** anything else, so that nothing a finalizer does to the list or its
** arrays later can take a header away. The list may be longer than any
** array of operands on the C stack: after the result exists, the arrays
** are held and copied one after the other, each into its part of the
** result, a view on the C stack.
**
** The functions are fields of the module table only: their argument is a
** list, not an array.
*/

/***
@module numlu
*/

#include "lnlmodule.h"

#include <limits.h>
#include <string.h>

#include "lnlarray.h"
#include "lnlcall.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nlkernel.h"

/***
Joining arrays.
Functions that copy the arrays of a list into one new array (API catalog
section 3). The result has the dtype all of them fit into: bool with int64
gives int64, int64 with float64 float64, a complex array makes it complex.
A storage type (int8 to uint32, float32, complex64) joins only arrays of
its own dtype; convert the others with `A:astype(dtype)`.

Every call copies all elements. A loop that appends one row after the
other copies the rows before it again and again; collect the rows in a Lua
table and join them once.
@section joining
*/

/* ---- The list ------------------------------------------------------------ */

/* The stack index of array k (from 1) of the list after checkList */
#define ITEM(k) ((k) + 2)

/* The header of array k of the list; the array on the stack keeps it, also
   after a finalizer released the array */
static const nl_Array *itemOf(lua_State *L, int k) {
  return (const nl_Array *)lua_touserdata(L, ITEM(k));
}

/* Raises the error for array k of the list if it has no buffer */
static void checkBuffer(lua_State *L, const char *fname, int k) {
  if (itemOf(L, k)->buffer == NULL)
    lnl_error(L, fname, "t[%d] is an array that " LNL_RELEASED, k);
}

/* Raises the error for a list whose first hole is at k: the length of a
   table with holes is any of its borders, so checkList meets the hole
   among 1 ... n or right behind n, and the message is the same */
static int holeAt(lua_State *L, const char *fname, int k) {
  return lnl_error(L, fname, "t[%d] is nil; a list has no holes", k);
}

/* Reads the list at argument 1, a table of arrays 1 ... n read raw, and
   pushes its arrays to ITEM(1) ... ITEM(n); an argument after the second
   (NumPy's out) is an error. Returns n >= 1. */
static int checkList(lua_State *L, const char *fname) {
  lua_Unsigned len;
  int k, n;
  if (lnl_testArray(L, 1) != NULL)
    luaL_argerror(L, 1, lua_pushfstring(L, "list of arrays expected, got "
                                        "an array; use %s({A, B, ...})",
                                        fname));
  if (lua_type(L, 1) != LUA_TTABLE)
    luaL_typeerror(L, 1, "list of arrays");
  if (lua_gettop(L) > 3 || !lua_isnoneornil(L, 3))
    return lnl_error(L, fname, "takes only the list and the axis; the result "
                     "is always a new array");
  lua_settop(L, 2);
  len = lua_rawlen(L, 1);
  if (len > (lua_Unsigned)(INT_MAX - 2 * LUA_MINSTACK)
      || !lua_checkstack(L, (int)len + 2 * LUA_MINSTACK))
    return lnl_error(L, fname, "the list has %I elements, more than numlu "
                     "can join in one call", (LUAI_UACINT)len);
  n = (int)len;
  for (k = 1; k <= n; k++) {
    nl_Array *a;
    lua_rawgeti(L, 1, k);
    a = lnl_testArray(L, ITEM(k));
    if (lua_isnil(L, ITEM(k)))
      return holeAt(L, fname, k);
    if (a == NULL)
      return lnl_error(L, fname, "t[%d] is %s; the list holds numlu arrays "
                       "only", k, lnl_pushWhatIs(L, ITEM(k)));
    checkBuffer(L, fname, k);
    lnl_callReceived(L, a);                     /* an array inside a table
                                                   (#254) */
  }
  if (lnl_strayKey(L, 1, n)) {
    if (lua_isinteger(L, -1) && lua_tointeger(L, -1) > n)
      return holeAt(L, fname, n + 1);
    return lnl_error(L, fname, "t has %s; the list holds numlu arrays only, "
                     "the axis is the second argument: %s(t, axis)",
                     lnl_pushKey(L, -1), fname);
  }
  if (n == 0)
    return lnl_error(L, fname, "the list is empty; it needs at least one "
                     "array");
  return n;
}

/* The dtype of the result (design section 7). With a storage type all
   arrays must have the dtype of the first one, without any every pair can
   be combined: so the first array against each other one finds every
   refused list, and names two arrays of it. */
static int joinDtype(lua_State *L, const char *fname, int n) {
  const nl_Array *first = itemOf(L, 1);
  int dtype = first->dtype, k;
  for (k = 2; k <= n; k++) {
    const nl_Array *a = itemOf(L, k);
    if (nl_dtypePromote(first->dtype, a->dtype) == NL_NOTYPE)
      lnl_checkPromote(L, fname, lua_pushfstring(L, "t[1] and t[%d]: ", k),
                       first, a);               /* raises */
    dtype = nl_dtypePromote(dtype, a->dtype);
  }
  return dtype;
}

/* Raises "t[1] has shape 2x3, t[2] 3x3; <text>" for array k */
static int shapesDiffer(lua_State *L, const char *fname, int k,
                        const char *text) {
  const nl_Array *a = itemOf(L, 1), *b = itemOf(L, k);
  return lnl_error(L, fname, "t[1] has shape %s, t[%d] %s; %s",
                   lnl_pushShape(L, a->ndim, nl_arrayShape(a)), k,
                   lnl_pushShape(L, b->ndim, nl_arrayShape(b)), text);
}

/* Copies the arrays of the list one after the other into the new array r:
   along the axis of r, which the arrays do not have if stacked != 0. The
   result exists, so nothing allocates through Lua any more and no
   finalizer runs between the arrays (G31, G94). */
static int joinInto(lua_State *L, lnl_Call *call, nl_Array *r, int axis,
                    int stacked, int n) {
  const int64_t *strides = nl_arrayStrides(r);
  int64_t part[NL_MAXDIM], at = 0;
  int32_t j, ndim = 0;
  int k, rc = NL_OK;
  for (j = 0; j < r->ndim; j++)                 /* the strides of a part */
    if (!(stacked && j == axis))
      part[ndim++] = strides[j];
  for (k = 1; k <= n; k++)                      /* the creation may have
                                                   run a finalizer */
    checkBuffer(L, call->fname, k);
  for (k = 1; k <= n && rc == NL_OK; k++) {
    const int item = ITEM(k);
    nl_ArrayStore held, to;
    nl_Array *const ops[1] = {&held.a};
    nl_ConvCtx ctx = {NULL};
    lnl_callHold(call, 1, &item, ops);
    /* an array without elements has no place in r: its offset could lie
       outside the buffer */
    if (nl_arrayCount(ops[0]) > 0) {
      rc = nl_arrayView(&to.a, r->buffer, r->offset + at * strides[axis],
                        r->dtype, ndim, nl_arrayShape(ops[0]), part, 0);
      if (rc == NL_OK)
        rc = lnl_convertInto(call, &to.a, ops[0], &ctx);  /* refuses none */
      nl_arrayRelease(&to.a);
    }
    at += stacked ? 1 : nl_arrayShape(ops[0])[axis];
    lnl_callDrop(call);
  }
  if (rc != NL_OK)                              /* never */
    return lnl_error(L, call->fname, "not enough memory");
  return 1;
}

/* ---- concat -------------------------------------------------------------- */

/***
Joins arrays along an axis they have.
The arrays follow each other along `axis`: along axis 1 matrices stand one
below the other, along axis 2 side by side. All need the same number of
axes and, except along `axis`, the same lengths; nothing is broadcast. An
array of length 0 along `axis` adds nothing (but its dtype counts), so a
loop may start with `numlu.zeros(0, n)`.

A 1-D array is neither row nor column: `v:expand(1)` puts it below a
matrix as a row, `v:expand(2)` beside it as a column. To join arrays along
a new axis, take `stack`.
NumPy: `np.concatenate((a, b), axis=0)`, `np.vstack` and `np.hstack` for
matrices · Fortran: `[a, b]` for 1-D arrays (MATLAB `[A; B]`, `[A, B]`)
@function concat
@tparam table t the list `{A, B, …}` of one or more arrays
@int[opt=1] axis the axis, 1 to `A.ndim`
@return a new array (`numlu.array`)
@raise an `error()` for an empty list, a hole or another value in it, an
axis the arrays do not have, dtypes that cannot be combined, shapes that
differ on another axis, and further arguments
@usage local A = numlu.array{{1, 2}, {3, 4}}
local v = numlu.array{5, 6}
local B = numlu.concat({A, v:expand(1)})     -- 3 x 2, last row 5 6
local C = numlu.concat({A, v:expand(2)}, 2)  -- 2 x 3, last column 5 6
print(B(3, 1), C(1, 3))                      --> 5.0  5.0
*/
static int l_concat(lua_State *L) {
  static const char fname[] = "numlu.concat";
  lnl_Call call;
  const nl_Array *a;
  int64_t shape[NL_MAXDIM];
  int32_t j;
  int n, k, axis = 0, dtype;
  lnl_callBegin(L, &call, fname);
  n = checkList(L, fname);
  dtype = joinDtype(L, fname, n);
  a = itemOf(L, 1);
  for (k = 2; k <= n; k++)
    if (itemOf(L, k)->ndim != a->ndim)
      return shapesDiffer(L, fname, k, a->ndim + itemOf(L, k)->ndim == 3
                          ? "use v:expand(1) for a row or v:expand(2) for a "
                            "column"
                          : "all arrays need the same number of axes");
  if (!lua_isnoneornil(L, 2))
    axis = lnl_checkAxis(L, fname, lnl_checkInteger(L, 2), a->ndim);
  memcpy(shape, nl_arrayShape(a), (size_t)a->ndim * sizeof shape[0]);
  for (k = 2; k <= n; k++) {
    const int64_t *more = nl_arrayShape(itemOf(L, k));
    for (j = 0; j < a->ndim; j++)
      if (j != axis && more[j] != shape[j])
        return shapesDiffer(L, fname, k,
                            lua_pushfstring(L, "joined along axis %d, they "
                                            "may differ only there",
                                            axis + 1));
    if (nl_addOverflow(shape[axis], more[axis], &shape[axis]))
      return lnl_error(L, fname, "axis %d of the result is longer than "
                       "2^63 - 1", axis + 1);
  }
  return joinInto(L, &call, lnl_newArray(&call, dtype, a->ndim, shape, 0),
                  axis, 0, n);
}

/* ---- stack --------------------------------------------------------------- */

/***
Joins arrays of the same shape along a new axis.
The new axis has the length of the list. Without `axis` it is the last one:
two 1-D arrays of length n give an n × 2 matrix, every column one of them,
and matrices m × n an m × n × 2 array, `numlu.stack({A, B})(":", ":", 2)`
being `B`. `axis` is the position of the new axis in the result, 1 to
`A.ndim + 1`: `numlu.stack({v, w}, 1)` has the rows `v` and `w`.
NumPy: `np.stack((a, b), axis=-1)` (without `axis` the new axis is the
first one there), `np.column_stack` for 1-D arrays · Fortran: –
@function stack
@tparam table t the list `{A, B, …}` of one or more arrays
@int[opt] axis the position of the new axis; without it the last one
@return a new array (`numlu.array`) with one axis more
@raise an `error()` for an empty list, a hole or another value in it, a
position outside `1 … A.ndim + 1`, dtypes that cannot be combined, shapes
that differ, arrays that have 32 axes already, and further arguments
@usage local t = numlu.array{0, 1, 2}
local y = numlu.array{5, 6, 7}
local S = numlu.stack({t, y})     -- 3 x 2: time and value
print(S(3, 1), S(3, 2))           --> 2.0  7.0
print(numlu.stack({t, y}, 1)(2, 3)) --> 7.0
*/
static int l_stack(lua_State *L) {
  static const char fname[] = "numlu.stack";
  lnl_Call call;
  const nl_Array *a;
  int64_t shape[NL_MAXDIM];
  int32_t j;
  int n, k, axis, dtype;
  lnl_callBegin(L, &call, fname);
  n = checkList(L, fname);
  dtype = joinDtype(L, fname, n);
  a = itemOf(L, 1);
  axis = a->ndim;
  if (!lua_isnoneornil(L, 2))
    axis = lnl_checkPosition(L, fname, lnl_checkInteger(L, 2), a->ndim);
  for (k = 2; k <= n; k++) {
    const nl_Array *b = itemOf(L, k);
    if (b->ndim != a->ndim
        || memcmp(nl_arrayShape(b), nl_arrayShape(a),
                  (size_t)a->ndim * sizeof shape[0]) != 0)
      return shapesDiffer(L, fname, k, "all arrays need the same shape");
  }
  if (a->ndim == NL_MAXDIM)
    return lnl_error(L, fname, "the arrays have %d axes already, the most an "
                     "array can have", NL_MAXDIM);
  for (j = 0; j < a->ndim; j++)
    shape[j < axis ? j : j + 1] = nl_arrayShape(a)[j];
  shape[axis] = n;
  return joinInto(L, &call,
                  lnl_newArray(&call, dtype, a->ndim + 1, shape, 0), axis, 1,
                  n);
}

const luaL_Reg lnl_joinFuncs[] = {
  {"concat", l_concat},
  {"stack", l_stack},
  {NULL, NULL}
};
