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

#include "nlarray.h"
#include "nlbuffer.h"
#include "nlcomplex.h"
#include "nldtype.h"
#include "nlfinite.h"
#include "nliter.h"
#include "nlkernel.h"
#include "nlmath.h"
#include "nlreduce.h"
#include "nlselect.h"
#include "nlsort.h"
#include "nlstatus.h"

int coreHeaderAlone(void);

int coreHeaderAlone(void) {
  nl_Complex z = nl_cdiv(nl_complex(1.0, 2.0), nl_complex(3.0, 4.0));
  nl_ForeignStats f;
  nl_ArrayStore s;
  int64_t n = 3;
  nl_bufferForeignStats(&f);
  if (nl_arrayNew(&s.a, NL_FLOAT64, 1, &n, 1, NULL) == NL_OK)
    nl_arrayRelease(&s.a);
  return nl_dtypePromote(NL_INT64, NL_FLOAT64) == NL_FLOAT64 && z.re > 0
         && f.liveBuffers >= 0 && NL_OK == 0
         && sizeof(nl_Iter) > sizeof(nl_IterPlan) && NL_EBROADCAST == 4
         && NL_ITER_NOWRITE == 2 && sizeof(nl_ConvCtx) > 0
         && nl_kernConvert[NL_BOOL][NL_BOOL] != NULL
         && nl_kernUnaryResult[NL_UN_NEG][NL_BOOL] == NL_INT64
         && nl_imod(-7, 2) == 1
         && nl_reduceAll(NULL, NL_RED_SUM, NULL, &n) == NL_EINVAL
         && nl_cumulate(NULL, NULL, 0, NL_CUM_SUM, NULL) == NL_EINVAL
         && nl_finiteCheck(NULL, NULL) == NL_EINVAL;
}
