/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** bemod.c - a module for test_backend_module.c built like numlu.so
** (be-base, design #245; G56): this file on numlu::layer_binding, the
** backend numlu::backend and the backend half bemodbe.c as static
** libraries, and numlu::module. MKL reaches the module only as a
** link-only dependency of the static libraries: this file sees neither
** mkl.h nor MKL_ILP64. Its one exported function is a thin wrapper (G59)
** around the backend's load-time step and one VML walk; nothing of the
** backend or of MKL may be visible from outside.
*/

#include "nlport.h"

#include <math.h>
#include <string.h>

#include "bebase.h"
#include "bemodbe.h"
#include "nlarray.h"
#include "nlstatus.h"

#if defined(MKL_ILP64) || defined(_MKL_H_)
#error "the binding layer must not see MKL (G56)"
#endif

/* exp(0, 1, ..., 9) through the backend, against the C library's exp
   within 2 ulp; returns 0 or the number of the step that failed */
static int compute(void) {
  nl_ArrayStore x, y;
  int64_t n = 10, k;
  double *xd, *yd;
  int step = 0;
  if (nl_arrayNew(&x.a, NL_FLOAT64, 1, &n, 0, NULL) != NL_OK)
    return 2;
  if (nl_arrayNew(&y.a, NL_FLOAT64, 1, &n, 0, NULL) != NL_OK) {
    nl_arrayRelease(&x.a);
    return 3;
  }
  xd = (double *)nl_arrayData(&x.a);
  yd = (double *)nl_arrayData(&y.a);
  for (k = 0; k < n; k++)
    xd[k] = (double)k;
  if (bemodbeExp(&y.a, &x.a) != NL_OK)
    step = 4;
  for (k = 0; step == 0 && k < n; k++)
    if (!(fabs(yd[k] - exp(xd[k])) <= 4.5e-16 * exp(xd[k])))
      step = 5;
  nl_arrayRelease(&x.a);
  nl_arrayRelease(&y.a);
  return step;
}

static NL_NOINLINE int64_t run(void) {
  const char *step = NULL;
  int failed;
  if (be_init(&step) != NL_OK)
    return -1;
  if (strncmp(be_name(), "MKL ", 4) != 0)
    return -6;
  failed = compute();
  return failed != 0 ? -failed : 1;
}

/* Exported: 1 if the step and the walk worked, otherwise minus the number
   of the step that failed */
NL_EXPORT int64_t bemodRun(void);

NL_EXPORT int64_t bemodRun(void) {
  return run();
}
