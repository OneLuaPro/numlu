/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** bebase.c - the base of the backend (task be-base; see bebase.h)
*/

#include "bebase.h"

#include <stdio.h>

#include "bemkl.h"

/* ---- Name and version (#219) ------------------------------------------ */

#define BE_STR(x) #x
#define BE_XSTR(x) BE_STR(x)

const char *be_name(void) {
  return "MKL " BE_XSTR(__INTEL_MKL__) "." BE_XSTR(__INTEL_MKL_UPDATE__);
}

/* ---- xerbla and the thread-exit hook (section 10, #68, #230) ----------- */

/* numlu's own xerbla: prints nothing, returns instead of ending the
   program, remembers nothing (no state, so no thread-local data): the
   backend takes every error from info (be_infoMessage). MKL calls it
   from the thread of the failing routine, in every thread of the
   process. */
static void ownXerbla(const char *name, const int *num, const int len) {
  (void)name;
  (void)num;
  (void)len;
}

#if defined(NL_TEST_HOOKS)
static nl_AtomicI64 threadExits;

int64_t be_testThreadExits(void) {
  return nl_atomicLoad(&threadExits);
}
#endif

/* The callback of the thread-exit hook: frees MKL's buffers of the
   thread that ends (MKL on Windows keeps them otherwise, M4) */
static void threadExit(void) {
  mkl_thread_free_buffers();
#if defined(NL_TEST_HOOKS)
  nl_atomicFetchAdd(&threadExits, 1);
#endif
}

int be_init(const char **step) {
  XerblaEntry own = ownXerbla;
  /* the callbacks below lie in this module: pin it first (G62) */
  if (!nl_pinSelf()) {
    if (step != NULL)
      *step = "the pin of the module";
    return NL_EINVAL;
  }
  (void)mkl_set_xerbla(own);
  if (!nl_threadHookInit(threadExit)) {
    if (step != NULL)
      *step = "the key of the thread-exit hook";
    return NL_ENOMEM;
  }
  be_threadArm();
  return NL_OK;
}

void be_threadArm(void) {
  /* a failure leaves only the buffers of this thread behind (Windows);
     MKL works all the same, so it is no error of the call */
  (void)nl_threadHookArm();
}

/* ---- VML through the iterator (#228, #241) ----------------------------- */

int be_vmlRun(const nl_Iter *it, nl_IterBlockFn f, void *ctx) {
  be_threadArm();
  return nl_iterBlocks(it, f, ctx);
}

/* ---- Errors of LAPACK (section 10) ------------------------------------- */

int be_infoMessage(char *buf, size_t size, const char *routine,
                   int64_t info, int unchecked) {
  if (info >= 0) {
    if (size > 0)
      buf[0] = '\0';
    return NL_OK;
  }
  if (size > 0) {
    /* the magnitude in unsigned arithmetic, so that INT64_MIN does not
       overflow */
    unsigned long long arg = 0ULL - (unsigned long long)info;
    snprintf(buf, size, "%s: illegal value in argument %llu%s", routine,
             arg, unchecked ? " (input may contain NaN or Inf)" : "");
  }
  return NL_EINFO;
}
