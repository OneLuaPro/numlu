/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** coremod.c - a module for test_core_module.c that holds the whole core
** and the portability layer, built like numlu.so: numlu::layer_core,
** numlu::core and numlu::module (on Linux -fvisibility=hidden,
** --exclude-libs and -z nodelete). Its one exported function is a thin
** wrapper (G59) around a walk through the core: a new array filled by a
** kernel, converted through the iterator, compared with equal. Nothing of
** the core may be visible from outside (test-linux-core, design #243).
*/

#include "nlport.h"

#include "nlarray.h"
#include "nliter.h"
#include "nlkernel.h"
#include "nlstatus.h"

/* Fills a (float64) with 3.0, converts it into b (int64) and compares
   the two; returns 0 if equal, otherwise the number of the step that
   failed */
static int walk(nl_Array *a, nl_Array *b) {
  const nl_Array *in[1] = {NULL};
  nl_Iter it;
  double three = 3.0;
  nl_ConvCtx conv = {NULL};
  nl_EqualCtx eq = {0, 0};
  if (nl_iterInit(&it, a, 0, in, 0, NULL) != NL_OK)
    return 3;
  nl_iterRuns(&it, nl_kernFill[NL_FLOAT64], &three);
  nl_iterFree(&it);
  in[0] = a;
  if (nl_iterInit(&it, b, 1, in, 0, NULL) != NL_OK)
    return 4;
  nl_iterRuns(&it, nl_kernConvert[NL_FLOAT64][NL_INT64], &conv);
  nl_iterFree(&it);
  if (conv.bad != NULL)
    return 5;
  in[0] = b;
  if (nl_iterInit(&it, a, 1, in, NL_ITER_NOWRITE, NULL) != NL_OK)
    return 6;
  nl_iterRuns(&it, nl_kernEqual[NL_FLOAT64][NL_INT64], &eq);
  nl_iterFree(&it);
  return eq.differ ? 7 : 0;
}

static NL_NOINLINE int64_t run(void) {
  nl_ArrayStore sa, sb;
  int64_t shape[2] = {3, 4};
  int step;
  if (nl_arrayNew(&sa.a, NL_FLOAT64, 2, shape, 0, NULL) != NL_OK)
    return -1;
  if (nl_arrayNew(&sb.a, NL_INT64, 2, shape, 0, NULL) != NL_OK) {
    nl_arrayRelease(&sa.a);
    return -2;
  }
  step = walk(&sa.a, &sb.a);
  nl_arrayRelease(&sa.a);
  nl_arrayRelease(&sb.a);
  return step != 0 ? -step : nl_kernCount;
}

/* Exported: nl_kernCount if the walk worked, otherwise minus the number
   of the step that failed */
NL_EXPORT int64_t coremodRun(void);

NL_EXPORT int64_t coremodRun(void) {
  return run();
}
