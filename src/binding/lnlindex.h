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
** A:set(i, j, v) (lnlwrite.c) finds its element with the same functions.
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

/* The address of the element of a at the indices in the arguments 2 ...
   ndim + 1, all of them Lua numbers (the caller checked their number and
   types), each checked by lnl_checkIndex with its messages. Allocates
   nothing (A(i, j) and A:set(i, j, v) take no reference). The address is
   inside the memory of a (borrows a). */
char *lnl_indexElement(lua_State *L, const char *fname, nl_Array *a);

/* Pushes "A(2, 1)", the element at the ndim indices idx (from 1) of the
   array called name in the reference ("A", "B"), for a message; returns
   it (borrows name and idx) */
const char *lnl_pushPlace(lua_State *L, const char *name, int32_t ndim,
                          const int64_t *idx);

/* Goes to the next element of a in column order: idx holds the indices of
   an element (from 1), *offset its bytes from element 1; both start at
   the first element, 1, 1, ... and 0. After the last element they are at
   the first again. For finding the element that a message names, never
   for a loop that computes (G72; borrows everything). */
void lnl_nextPlace(const nl_Array *a, int64_t *idx, int64_t *offset);

/* __call of the metatable of the arrays */
int lnl_arrayCall(lua_State *L);

#endif /* LNLINDEX_H */
