/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** port_header.c - compiled with syntax checking only by the tests
** test_port_header_* (test/c/CMakeLists.txt): nlport.h stands alone, and
** under fast-math its #error stops the compilation.
*/

#include "nlport.h"

int portHeaderAlone(void);

int portHeaderAlone(void) {
  int64_t r;
  return nl_mulOverflow(INT64_MAX, 2, &r);
}
