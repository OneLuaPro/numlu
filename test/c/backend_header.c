/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** backend_header.c - compiled with syntax checking only by the test
** test_backend_header_alone (test/c/CMakeLists.txt): bebase.h and
** bevml.h stand alone without the include path of MKL, as the binding
** sees them.
*/

#include "bebase.h"
#include "bevml.h"

int backendHeaderAlone(void);

int backendHeaderAlone(void) {
  char buf[BE_INFO_MESSAGE_SIZE];
  return be_infoMessage(buf, sizeof buf, "dgesv", -1, 0) == NL_EINFO
         && be_name() != NULL && NL_EINFO == 5
         && be_vmlUnary[NL_UN_EXP][NL_FLOAT64] != NULL;
}
