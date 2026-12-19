/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlhint.c - "did you mean" for misspelled names (task bind-module; see
** lnlhint.h)
*/

#include "lnlhint.h"

static int min3(int a, int b, int c) {
  int m = a < b ? a : b;
  return m < c ? m : c;
}

int lnl_hintDistance(const char *a, size_t la, const char *b, size_t lb) {
  /* three rows of the table: two rows back (for a swap), the previous
     one and the current one */
  int r0[LNL_HINT_MAXLEN + 1], r1[LNL_HINT_MAXLEN + 1];
  int r2[LNL_HINT_MAXLEN + 1];
  int *back = r0, *prev = r1, *cur = r2, *t;
  size_t i, j;
  if (la > LNL_HINT_MAXLEN || lb > LNL_HINT_MAXLEN)
    return LNL_HINT_MAXLEN + 1;
  for (j = 0; j <= lb; j++)
    prev[j] = (int)j;
  for (i = 1; i <= la; i++) {
    cur[0] = (int)i;
    for (j = 1; j <= lb; j++) {
      int cost = a[i - 1] == b[j - 1] ? 0 : 1;
      cur[j] = min3(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost);
      if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]
          && back[j - 2] + 1 < cur[j])
        cur[j] = back[j - 2] + 1;
    }
    t = back;
    back = prev;
    prev = cur;
    cur = t;
  }
  return prev[lb];
}

int lnl_hintLimit(size_t len) {
  if (len <= 2)
    return 0;
  return len <= 4 ? 1 : 2;
}
