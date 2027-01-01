/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlcall.h - the frame of a binding function: numlu's own byte
** accounting with the threshold GC, the low-memory callback, the operands
** of the core call; numlu.config, numlu.gcoptions and numlu.memstats
** (tasks bind-gc and mem-keep; design section 6, #54, #55, #101, #107,
** #138, #164, #192, #196, #199, #200, #201, #202, #203, #205, #212, #253,
** #254, #267, #288; G31, G48, G49, G52, G83, G84)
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
**   lnl_callHold(&call, n, args, ops);  read the operand headers
**       again, take a reference and a header copy of each
**   ... fetch internal objects (DFTI cache, default generator) only now;
**       the core call with ops and call.lowMemory; no Lua API call that
**       can raise, nothing allocated through Lua (G31, G48)
**   lnl_callDrop(&call);
**   ... raise an error of the core call only now
**
** Exempt are the element access and the fields (A[k], #A, A.shape, ...):
** they take no reference and run no threshold GC (design section 6,
** #164), except once on a received array (below).
**
** Received arrays (task bind-lanes; design section 6, #201 to #203,
** #254): __lanesclone marks the clone in the other state with
** NL_ARRAY_RECEIVED (nlarray.h). The state that holds it charges its
** counter with the buffer bytes plus LNL_ARRAY_CHARGE on the first use:
** lnl_callBegin for every array among the arguments of the call, before
** its threshold test; lnl_checkArray (and so lnl_callHold) for an array
** that the call reaches later, inside a table, whose charge the next
** threshold test sees; the exempt accesses, which then run lnl_callBegin
** once. nl_arrayRelease (free, __close, __gc) clears the flag without
** charging.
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
  nl_Array *const *held;          /* their header copies */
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
   and resets the counter only if the collection returned 0. Before the
   test it charges every received array among the arguments 1 ... top
   (lnl_callReceived). Must come before the binding reads the header of
   any array argument: the collection runs finalizers, which may release
   an argument. fname may be NULL (the exempt accesses). */
void lnl_callBegin(lua_State *L, lnl_Call *call, const char *fname);

/* Adds bytes to the counter "allocated since the last full collection"
   of the state (saturating; a negative value adds nothing).
   lnl_newArray charges every new array with its buffer bytes plus
   LNL_ARRAY_CHARGE; a view adds only LNL_ARRAY_CHARGE. */
void lnl_callCharge(lnl_Call *call, int64_t bytes);

/* Charges an array received from another Lua state (NL_ARRAY_RECEIVED)
   to the counter of the state L: clears the flag and adds the bytes of
   its buffer plus LNL_ARRAY_CHARGE; does nothing for an array without
   the flag. Runs no collection and never raises. lnl_callBegin,
   lnl_checkArray and the exempt accesses call it; a binding function
   needs it only for an array it finds without lnl_checkArray. */
void lnl_callReceived(lua_State *L, nl_Array *a);

/* Charges every received array among the arguments 1 ... top
   (lnl_callReceived), as lnl_callBegin does before its test. Runs no
   collection and never raises: for a function that has to call
   lnl_callBegin where the arguments are out of reach (fromForeign of the
   C API, lnlcapi.c). */
void lnl_callArguments(lua_State *L);

/* The emergency collection of the state outside a call: a full
   collection, also while the collector is stopped, which resets the
   counter as the threshold GC does; then the kept blocks go back to the
   system (nl_keepEmpty). Returns 1, or 0 if Lua refused it
   (inside a finalizer). Never raises (entry lowMemory of the C API,
   #108). */
int lnl_callCollect(lua_State *L);

/* Holds the operands of the core call, the arrays at the arguments
   args[0 ... n-1] (n >= 1): reads each header again and raises the
   error of lnl_checkArray if a finalizer released one since the
   arguments were checked, before any reference is taken; then copies
   each header with a reference of its own (nl_arrayClone) into *ops[k],
   which the core uses: ops[k] points to the .a of an nl_ArrayStore of
   the caller that holds no reference (one variable per operand: C allows
   no array of nl_ArrayStore, whose header ends in a flexible array). Call
   it after the
   results and every buffer of the call exist; from here to lnl_callDrop
   nothing may raise or allocate through Lua (G31), and nothing reads the
   Lua header of an operand (#200). An array may be given twice (A:add(A)
   holds two references). The stores and ops must live until
   lnl_callDrop. */
void lnl_callHold(lnl_Call *call, int n, const int *args,
                  nl_Array *const ops[]);

/* Gives up the references of lnl_callHold; does nothing if none are
   held. Never raises. */
void lnl_callDrop(lnl_Call *call);

/* The functions config, gcoptions and memstats (and, in the test copy of the
   module built with LNL_TEST_HOOKS, __testfailalloc, __testinternal,
   __testprocess, __testrefs and __testuse), ended by {NULL, NULL};
   luaopen_numlu puts them into the core table */
extern const luaL_Reg lnl_callFuncs[];

#endif /* LNLCALL_H */
