/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlwrite.c - the methods that write into an array: A:set(i, j, v),
** V:assign(B), V:fill(x) (task api-write; design sections 5 to 9, #16,
** #61, #107, #151, #164, #179, #217, #222, #241, #242, #261), the last two
** with the option {mask = M} (task sel-index, #73, #149, #196, #284). Their
** reference is with the type array in lnlarray.c.
**
** One writing rule (design section 7) for all of them and for A[k] = v:
** a Lua value goes through lnl_toElement, an array only where
** nl_dtypeSameKind allows it. Every check comes before the first write,
** so an error leaves the array as it was.
**
** set is an exempt access like A[k] = v (design section 6, #164): no
** frame, no reference. assign and fill run in an lnl_Call and hold their
** arrays during the walk, because the emergency collection for the copy
** of a source or mask that shares memory with the target runs finalizers.
*/

#include "lnlarray.h"

#include "lnlcall.h"
#include "lnlindex.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlkernel.h"

/* ---- A:set(i, j, ..., v) ------------------------------------------------ */

/* Pushes "the value for A(2, 1)": the indices, which are checked */
static const char *pushValueFor(lua_State *L, int32_t ndim) {
  int64_t idx[NL_MAXDIM];
  int k;
  for (k = 0; k < ndim; k++)
    idx[k] = (int64_t)lua_tointeger(L, k + 2);
  return lua_pushfstring(L, "the value for %s",
                         lnl_pushPlace(L, "A", ndim, idx));
}

/* An index that is no number: a slice belongs into A(...) */
static void notAnIndex(lua_State *L, const char *fname, int idx) {
  int type = lua_type(L, idx);
  const char *what = lnl_pushWhatIs(L, idx);
  if (type == LUA_TTABLE || type == LUA_TSTRING)
    lnl_error(L, fname, "index on axis %d is %s; set writes one element, a "
              "slice is written with A(...):fill(x) or A(...):assign(B)",
              idx - 1, what);
  lnl_error(L, fname, "index on axis %d is %s, not an integer", idx - 1,
            what);
}

/* The checks in this order: released, the number of arguments, the
   indices, read-only, the value. Between the check of the header and the
   write nothing runs a finalizer, which could release the array (G89):
   lnl_indexElement and lnl_toElement allocate nothing that takes a step of
   the collector. */
static int m_set(lua_State *L) {
  static const char fname[] = "A:set";
  nl_Array *a = lnl_exemptArray(L, lnl_selfArray(L));
  int given = lua_gettop(L) - 1, value = a->ndim + 2;
  char *p;
  int k, code;
  if (given != a->ndim + 1)
    return lnl_error(L, fname, "shape %s needs %d %s and a value, got %d "
                     "argument%s",
                     lnl_pushShape(L, a->ndim, nl_arrayShape(a)),
                     (int)a->ndim, a->ndim == 1 ? "index" : "indices",
                     given, given == 1 ? "" : "s");
  for (k = 2; k < value; k++)
    if (lua_type(L, k) != LUA_TNUMBER)
      notAnIndex(L, fname, k);
  p = lnl_indexElement(L, fname, a);
  lnl_checkWritable(L, fname, a);
  code = lnl_toElement(L, value, a->dtype, p);
  if (code != LNL_ELEM_OK)
    return lnl_elementError(L, fname, code, value, a->dtype,
                            pushValueFor(L, a->ndim));
  return 0;
}

/* ---- V:assign(B), V:fill(x) --------------------------------------------- */

static const lnl_Option writeOpts[] = {
  {"mask", LNL_OPT_ARRAY, NULL},
  {NULL, 0, NULL}
};

/* The option mask of the table at argument 3 for the target a: pushes the
   mask and returns its place on the stack, or 0 without one */
static int maskArgument(lua_State *L, const char *fname, const nl_Array *a) {
  lnl_OptValue opt[1];
  lnl_checkOptions(L, 3, fname, writeOpts, opt);
  return opt[0].type != 0 ? lnl_optionMask(L, fname, 3, a) : 0;
}

static int m_assign(lua_State *L) {
  static const char fname[] = "A:assign";
  int args[3] = {1, 2, 0};
  lnl_Call call;
  const nl_Array *a, *b;
  nl_ArrayStore held1, held2, held3;
  nl_Array *const ops[3] = {&held1.a, &held2.a, &held3.a};
  nl_ConvCtx ctx = {NULL};
  nl_Iter it;
  int masked, rc;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  if (lnl_valueKind(L, 2) >= 0)
    return lnl_error(L, fname, "the source is %s; A:fill(x) writes one "
                     "value into every element", lnl_pushWhatIs(L, 2));
  b = lnl_checkArray(L, 2, fname);
  args[2] = maskArgument(L, fname, a);
  masked = args[2] != 0;
  lnl_checkWritable(L, fname, a);
  lnl_checkSameKind(L, fname, a, b, "B");
  lnl_checkStretch(L, fname, a, b);
  lnl_callHold(&call, masked ? 3 : 2, args, ops);
  rc = nl_iterInit(&it, ops[0], masked ? 2 : 1,
                   (const nl_Array *const *)&ops[1], 0, &call.lowMemory);
  if (rc == NL_OK) {
    /* never refuses an element: no pair of same_kind can (nlkernel.h) */
    nl_iterRuns(&it, (masked ? nl_kernConvertMask : nl_kernConvert)
                [ops[1]->dtype][ops[0]->dtype], &ctx);
    nl_iterFree(&it);
  }
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* NL_ENOMEM: everything
                                                   else is checked; shape
                                                   and dtype stay in the
                                                   released copy */
    return lnl_error(L, fname, "not enough memory for a copy of the source%s, "
                     "which shares memory with the target (shape %s of %s)",
                     masked ? " or the mask" : "",
                     lnl_pushShape(L, held2.a.ndim, nl_arrayShape(&held2.a)),
                     nl_dtype(held2.a.dtype)->name);
  return 0;
}

static int m_fill(lua_State *L) {
  static const char fname[] = "A:fill";
  int args[2] = {1, 0};
  lnl_Call call;
  const nl_Array *a;
  nl_ArrayStore held1, held2;
  nl_Array *const ops[2] = {&held1.a, &held2.a};
  lnl_Element x;
  nl_Iter it;
  int code, masked, rc;
  lnl_callBegin(L, &call, fname);
  a = lnl_checkArray(L, 1, fname);
  luaL_checkany(L, 2);
  args[1] = maskArgument(L, fname, a);
  masked = args[1] != 0;
  if (lnl_testArray(L, 2) != NULL)
    return lnl_error(L, fname, "the value is a numlu array; A:assign(B) "
                     "writes the elements of an array");
  lnl_checkWritable(L, fname, a);
  code = lnl_toElement(L, 2, a->dtype, x.bytes);
  if (code != LNL_ELEM_OK)
    return lnl_elementError(L, fname, code, 2, a->dtype, "the value");
  lnl_callHold(&call, masked ? 2 : 1, args, ops);
  rc = nl_iterInit(&it, ops[0], masked ? 1 : 0,
                   (const nl_Array *const *)&ops[1], 0, &call.lowMemory);
  if (rc == NL_OK) {
    nl_iterRuns(&it, (masked ? nl_kernFillMask : nl_kernFill)
                [ops[0]->dtype], x.bytes);
    nl_iterFree(&it);
  }
  lnl_callDrop(&call);
  if (rc != NL_OK)                              /* only for a mask that
                                                   shares memory with the
                                                   target */
    return lnl_error(L, fname, "not enough memory for a copy of the mask, "
                     "which shares memory with the array");
  return 0;
}

const luaL_Reg lnl_writeMethods[] = {
  {"assign", m_assign},
  {"fill", m_fill},
  {"set", m_set},
  {NULL, NULL}
};
