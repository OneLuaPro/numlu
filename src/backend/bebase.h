/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** bebase.h - the base of the backend (task be-base; design sections 4, 6,
** 10 and 14, #68, #186, #213, #219, #228, #230, #232, #245; G56, G62,
** G64)
**
** The backend is the only layer that calls MKL. It is the static library
** numlu::backend, which links numlu::layer_backend privately and is
** linked into the module (G56); MKL::MKL reaches the module as a
** link-only dependency. This header knows no MKL type, so the binding
** includes it; the backend's own sources include bemkl.h as well, which
** brings mkl.h and the checks of the ILP64 interface.
**
** What every backend function relies on:
** - be_init, once per process from the process-wide step of
**   luaopen_numlu (through nl_once, section 6): numlu's own xerbla and
**   the thread-exit hook. Apart from mkl_set_xerbla it calls nothing from
**   MKL; every other call, mkl_get_version included, would block a later
**   mkl_cbwr_set (#186, #213).
** - be_threadArm first in every backend function that calls MKL: arms
**   the hook in the calling thread, so that MKL's buffers of that thread
**   are freed when it ends (statically linked MKL on Windows keeps them
**   otherwise, 9.2 MB per lane, #230; G62).
** - Errors of LAPACK only from info, never from the xerbla handler, which
**   prints nothing, returns and remembers nothing (section 10):
**   be_infoMessage turns a negative info into a message and NL_EINFO.
** - VML through the iterator: block functions of the form nl_IterBlockFn
**   (bemkl.h) walked by be_vmlRun, which applies the rule of #228 through
**   nl_iterBlocks (#241).
*/

#ifndef BEBASE_H
#define BEBASE_H

#include "nlport.h"

#include <stddef.h>
#include <stdint.h>

#include "nliter.h"
#include "nlstatus.h"

/* Name and version of the linked backend, the value of numlu._BACKEND:
   "MKL " plus major and update of oneMKL from the macros __INTEL_MKL__
   and __INTEL_MKL_UPDATE__ of mkl_version.h, e.g. "MKL 2026.1" (#219).
   With static linking header and library come from one installation, so
   this is the version of the linked library, without a call to MKL
   (mkl_get_version would block mkl_cbwr_set). A string constant. */
const char *be_name(void);

/* The backend's part of the process-wide step of luaopen_numlu (section
   6, #233): pins the module the backend is linked into (nl_pinSelf),
   sets numlu's own xerbla with mkl_set_xerbla and registers the
   thread-exit hook (nl_threadHookInit) with a callback that calls
   mkl_thread_free_buffers(), then arms it in the calling thread. The
   pin comes first: the hook's callback lies in this module, and a
   thread that ends after the module was unloaded would call into freed
   code (measured on Windows: FreeLibrary, then the FLS callback of the
   main thread at process end). Runs through nl_once of its caller,
   never raises, calls no Lua function. Returns NL_OK; NL_EINVAL if the
   module cannot be pinned, NL_ENOMEM if the system had no slot for the
   hook (nothing is registered then); *step (if not NULL) then names the
   step that failed. */
int be_init(const char **step);

/* Arms the thread-exit hook in the calling thread (G62): first in every
   backend function that calls MKL. One read of a thread-local slot after
   the first call. Before be_init, or if the slot cannot be set, it does
   nothing: MKL still works, only its buffers of that thread may stay
   after the thread ends (Windows). */
void be_threadArm(void);

/* Runs the block function f (a VML call, bemkl.h) over the iterator it
   by the rule of #228: arms the hook, then nl_iterBlocks (contiguous runs
   of at least NL_ITER_RUN elements directly, everything else through
   buffers of up to NL_ITER_BUFFER elements, tiles of NL_ITER_TILE x
   NL_ITER_TILE where an input is read across; never an I variant of VML,
   #225). it must come from nl_iterInit with NL_ITER_BLOCKS; returns
   NL_OK, or NL_EINVAL without calling f if its buffers are missing
   (borrows it). */
int be_vmlRun(const nl_Iter *it, nl_IterBlockFn f, void *ctx);

#if defined(NL_TEST_HOOKS)
/* Test-only, compiled only with NUMLU_BUILD_TESTS: how often the
   callback of the thread-exit hook has run in the process (on Linux MKL
   frees a thread's buffers itself, so only this shows that the hook
   ran) */
int64_t be_testThreadExits(void);
#endif

/* Room for every message of be_infoMessage with a routine name of up to
   32 characters */
#define BE_INFO_MESSAGE_SIZE 128

/* The error of a LAPACK routine that returned info < 0 (an illegal value
   in argument -info, which data can cause where the input was not
   checked for NaN and Inf, section 10): writes "<routine>: illegal value
   in argument <-info>" into buf, with " (input may contain NaN or Inf)"
   appended if unchecked is not 0 ({check_finite = false}), cut to size -
   1 characters, and returns NL_EINFO. routine is the name of the routine
   the backend called, as the message shall show it ("dgesdd"). For info
   >= 0 it returns NL_OK and writes an empty string (if size > 0). */
int be_infoMessage(char *buf, size_t size, const char *routine,
                   int64_t info, int unchecked);

#endif /* BEBASE_H */
