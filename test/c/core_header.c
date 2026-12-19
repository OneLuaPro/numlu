/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** core_header.c - compiled with syntax checking only by the test
** test_core_header_alone (test/c/CMakeLists.txt): each header of the core
** stands alone, with nlport.h as its first include.
*/

#include "nlcomplex.h"
#include "nldtype.h"

int coreHeaderAlone(void);

int coreHeaderAlone(void) {
  nl_Complex z = nl_cdiv(nl_complex(1.0, 2.0), nl_complex(3.0, 4.0));
  return nl_dtypePromote(NL_INT64, NL_FLOAT64) == NL_FLOAT64 && z.re > 0;
}
