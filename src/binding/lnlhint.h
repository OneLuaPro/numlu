/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlhint.h - "did you mean" for misspelled names (task bind-module;
** design section 8, #25, #246, #251)
**
** The strict module table proposes the names closest to a misspelled
** field (numlu.zeross -> numlu.zeros); lnl_checkDtype (bind-options) uses
** the same rule for dtype names (unknown dtype 'flot32' (did you mean
** 'float32'?)). An unknown option name lists the allowed ones instead,
** which are few (#251).
*/

#ifndef LNLHINT_H
#define LNLHINT_H

#include "nlport.h"

#include <stddef.h>

/* Names longer than this are never proposed or matched */
#define LNL_HINT_MAXLEN 64

/* The distance between the names a (la bytes) and b (lb bytes): the
   least number of inserted, deleted or replaced bytes, or swaps of two
   neighbours, that turn a into b (optimal string alignment, case
   matters). Returns LNL_HINT_MAXLEN + 1 if a name is longer than
   LNL_HINT_MAXLEN. */
int lnl_hintDistance(const char *a, size_t la, const char *b, size_t lb);

/* The largest distance at which a name of len bytes gets a proposal: 0
   for one or two bytes (too many names are close), 1 up to four bytes,
   2 beyond */
int lnl_hintLimit(size_t len);

#endif /* LNLHINT_H */
