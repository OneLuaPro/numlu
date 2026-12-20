/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlcall.h - the frame of a binding function: numlu's own byte
** accounting with the threshold GC, the low-memory callback, the operands
** of the core call; numlu.gcoptions and numlu.memstats (task bind-gc;
** design section 6, #54, #55, #101, #107, #138, #164, #192, #196, #199,
** #200, #202, #203, #205, #212, #253; G31, G48, G49, G52, G83)
**
** Every binding function that creates an array or holds operands runs in
** an lnl_Call on its C stack, in this order (design section 6, rules (1)
** to (3)):
**
**   lnl_Call call;
**   lnl_callBegin(L, &call, "numlu.diag");  first: the threshold GC
**   ... check every argument (lnl_checkArray, lnl_checkOptions, ...)
**   ... create the results (lnl_newArray(&call, ...)) and every other
**       Lua object and buffer of the call
**   lnl_callHold(&call, n, args, stores, ops);  read the operand headers
**       again, take a reference and a header copy of each
**   ... fetch internal objects (DFTI cache, default generator) only now;
**       the core call with ops and call.lowMemory; no Lua API call that
**       can raise, nothing allocated through Lua (G31, G48)
**   lnl_callDrop(&call);
**   ... raise an error of the core call only now
**
** Exempt are the element access and the fields (A[k], #A, A.shape, ...):
** they take no reference and run no threshold GC (design section 6,
** #164). bind-lanes adds the charging of received arrays to
** lnl_callBegin, lnl_callHold and the exempt accesses (#202, #203).
**
** The counters of a state live in a userdata in its registry, which
** luaopen_numlu creates; the __gc of the arrays never touches them (it
** also runs in the keeper states of lanes, where numlu is not loaded).
*/

#ifndef LNLCALL_H
#define LNLCALL_H

#include "nlport.h"

#include <stdint.h>

#include "lua.h"
#include "lauxlib.h"

#include "nlarray.h"

/* The bytes every new array object adds to the counter "allocated since
   the last full collection" besides its buffer: its header and Lua's
   bookkeeping of the userdata (design section 6, #200) */
#define LNL_ARRAY_CHARGE 128

/* The defaults of numlu.gcoptions (#212): threshold 64 MB, factor 2,
   cap 1 GB */
#define LNL_GC_THRESHOLD ((int64_t)64 * 1024 * 1024)
#define LNL_GC_FACTOR 2.0
#define LNL_GC_CAP ((int64_t)1024 * 1024 * 1024)

/* The counters and settings of one Lua state (lnlcall.c) */
typedef struct lnl_GcState lnl_GcState;

/* The frame of one call of a binding function. lnl_callBegin fills it;
   the fields are read by the helpers of the binding, never written. */
typedef struct lnl_Call {
  lua_State *L;
  const char *fname;              /* "numlu.diag", for the messages */
  lnl_GcState *gc;                /* the counters of the state */
  nl_LowMemory lowMemory;         /* for every nl_alloc of the call: the
                                     emergency collection of the state */
  int nheld;                      /* operands held by lnl_callHold */
  nl_ArrayStore *held;            /* their header copies */
} lnl_Call;

/* Creates the counters of the state with the default settings, if they
   do not exist yet (luaopen_numlu; a second luaopen_numlu in the same
   state keeps them and their settings) */
void lnl_callOpen(lua_State *L);

/* Begins a call of the binding function fname: fills *call and runs the
   threshold GC: if the bytes allocated in this state since numlu's last
   full collection exceed min(max(threshold, factor x Lua heap after that
   collection), cap), it runs lua_gc(L, LUA_GCCOLLECT), but only while
   the collector runs (LUA_GCISRUNNING returns 1: not after
   collectgarbage("stop"), not inside a finalizer, where it returns -1),
   and resets the counter only if the collection returned 0. Must come
   before the binding reads the header of any array argument: the
   collection runs finalizers, which may release an argument. */
void lnl_callBegin(lua_State *L, lnl_Call *call, const char *fname);

/* Adds bytes to the counter "allocated since the last full collection"
   of the state (saturating; a negative value adds nothing).
   lnl_newArray charges every new array with its buffer bytes plus
   LNL_ARRAY_CHARGE; a view adds only LNL_ARRAY_CHARGE. */
void lnl_callCharge(lnl_Call *call, int64_t bytes);

/* Holds the operands of the core call, the arrays at the arguments
   args[0 ... n-1] (n >= 1): reads each header again and raises the
   error of lnl_checkArray if a finalizer released one since the
   arguments were checked, before any reference is taken; then copies
   each header into stores[k] with a reference of its own (nl_arrayClone)
   and sets ops[k] = &stores[k].a, which the core uses. Call it after the
   results and every buffer of the call exist; from here to lnl_callDrop
   nothing may raise or allocate through Lua (G31), and nothing reads the
   Lua header of an operand (#200). An array may be given twice (A:add(A)
   holds two references). stores must live until lnl_callDrop. */
void lnl_callHold(lnl_Call *call, int n, const int *args,
                  nl_ArrayStore *stores, nl_Array **ops);

/* Gives up the references of lnl_callHold; does nothing if none are
   held. Never raises. */
void lnl_callDrop(lnl_Call *call);

/* The functions gcoptions and memstats (and, in the test copy of the
   module built with LNL_TEST_HOOKS, __testfailalloc), ended by {NULL,
   NULL}; luaopen_numlu puts them into the core table */
extern const luaL_Reg lnl_callFuncs[];

#endif /* LNLCALL_H */
