/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnllanes.h - what lanes calls: __lanesclone of the arrays and the
** __lanesconvert of internal userdata that a script can hold (task
** bind-lanes; design section 6, #11, #51, #81, #115, #201, #254; G84)
**
** lanes copies a full userdata whose metatable has __lanesclone into
** another Lua state: it creates a userdata of the same size there
** (lua_rawlen) and calls __lanesclone(clone, original, size) with both
** as light userdata, in the sending state for a direct transfer (lane
** arguments, results) and for linda:send into the keeper, in the
** receiving state for the way out of the keeper. The clone already has
** its metatable, with __gc, when lanes makes a direct transfer; so
** __lanesclone leaves it a valid header in every case.
**
** __lanesclone uses neither the registry nor upvalues nor the counters
** of a state: it also runs for keeper copies, and the keeper states of
** lanes have no numlu (G84). lanes never converts inside a keeper.
*/

#ifndef LNLLANES_H
#define LNLLANES_H

#include "nlport.h"

#include "lua.h"

/* __lanesclone of the arrays: copies the header of the original into
   the clone with a reference of its own to the buffer (nl_arrayClone)
   and marks the clone NL_ARRAY_RECEIVED, so that the state that receives
   it charges its counter on the first use (lnlcall.h); an original
   without a buffer (A:free()) gives a clone without one, no reference,
   no flag. Raises for arguments that lanes never passes (a script that
   calls it through numlu.__array_mt), and then leaves a clone of at
   least the size of a header in the state "no buffer". Like every
   __lanesclone it trusts the two pointers: a script that passes light
   userdata of its own (lanes.null) makes it read and write there. */
int lnl_lanesClone(lua_State *L);

/* Gives the metatable at index mt the field __lanesconvert: a function
   that raises "numlu: <what> cannot be passed between lanes" when lanes
   tries to transfer a userdata with this metatable (lanes calls it in
   the sending state before it copies anything; design section 6 names
   the one case in which lanes skips it). For internal userdata that a
   script can hold, e.g. the generators of random.new (task rand-base);
   what is a constant string such as "a random generator". */
void lnl_lanesRefuse(lua_State *L, int mt, const char *what);

#endif /* LNLLANES_H */
