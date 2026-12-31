/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlindex.h - A(...), the __call of the arrays: elements by one index
** per axis, and slices as views (task api-index; design section 8, #17,
** #53, #76, #89, #90, #102, #146, #196, #217, #222, #258; G88)
**
** A(...) takes exactly one argument per axis. Numbers only: the element,
** an exempt access without a frame, like A[k] (design section 6, #164).
** With a slice {a, b}, {a, b, s} or ":" on at least one axis: a view, made
** in an lnl_Call by lnl_newView; an axis with an index is dropped.
**
** The messages name no function, like those of A[k] (#252), but the axis:
** "index 4 on axis 2: the axis has length 3".
*/

#ifndef LNLINDEX_H
#define LNLINDEX_H

#include "nlport.h"

#include <stdint.h>

#include "lua.h"

#include "nlarray.h"

/* The index at idx, a Lua number, into the axis (from 0) of a: an integer
   or a float with an integer value in 1 ... n. Returns it from 0. Raises
   "index 0 on axis 2: indices count from 1", "index -1 on axis 2: nothing
   counts from the end; the last index is A:size(2) (here 3)" (#x for a
   1-D array), "index 4 on axis 2: the axis has length 3" or "index 1.5 on
   axis 2 is not an integer", with fname as lnl_error takes it. */
int64_t lnl_checkIndex(lua_State *L, const char *fname, const nl_Array *a,
                       int idx, int axis);

/* __call of the metatable of the arrays */
int lnl_arrayCall(lua_State *L);

#endif /* LNLINDEX_H */
