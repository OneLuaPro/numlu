/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** backend_header.c - compiled with syntax checking only by the test
** test_backend_header_alone (test/c/CMakeLists.txt): the headers of the
** backend, except bemkl.h, stand alone without the include path of MKL, as
** the binding sees them.
*/

#include "bebase.h"
#include "beblas.h"
#include "belapack.h"
#include "bevml.h"

int backendHeaderAlone(void);

int backendHeaderAlone(void) {
  char buf[BE_INFO_MESSAGE_SIZE];
  int (*matrix)(const nl_Array *, be_Matrix *, const char **) = be_matrix;
  be_Work w;
  return be_infoMessage(buf, sizeof buf, "dgesv", -1, 0) == NL_EINFO
         && be_name() != NULL && NL_EINFO == 5
         && be_vmlUnary[NL_UN_EXP][NL_FLOAT64] != NULL
         && matrix(NULL, NULL, NULL) == NL_OK
         && be_workAlloc(&w, NL_FLOAT64, 1, 1, 1, NULL) == NL_OK;
}
