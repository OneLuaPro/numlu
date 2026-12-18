/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** Backend half of the val-mkl-threads prototype (mtval_backend.c): the
** only file that includes MKL headers, built as a static library on
** numlu::layer_backend and linked into the module mtval, as numlu's
** backend is linked into numlu.dll. No Lua here; mtval.c is the binding.
*/

#ifndef MTVAL_BACKEND_H
#define MTVAL_BACKEND_H

#include <stddef.h>
#include <stdint.h>

/* Load-time step of numlu (design section 6): only mkl_set_xerbla */
void mtbInit(void);

/* One round of MKL work as a lane of a script would do it, with matrices
   of order n (1 <= n <= 4096): dgemm, dgesv, vmdExp on n * n elements, a
   complex DFTI transform of length n * n (create, commit, compute, free)
   and a VSL Philox stream with n * n Gaussian numbers. Returns 0 if all
   calls succeeded and dgesv solved its system to 1e-10, else 1; *resid
   gets the largest error of the solution. */
int mtbWork(int64_t n, double *resid);

/* MKL's memory manager (design section 16, val-mkl-threads) */
int64_t mtbMemStat(int *buffers);       /* mkl_mem_stat */
int64_t mtbPeak(void);                  /* mkl_peak_mem_usage(PEAK_MEM) */
int mtbPeakEnable(void);                /* ... (PEAK_MEM_ENABLE) */
void mtbThreadFree(void);               /* mkl_thread_free_buffers */
void mtbFreeAll(void);                  /* mkl_free_buffers */
int mtbDisableFastMM(void);             /* mkl_disable_fast_mm */

/* Runs the service call op ("none", "disable_fast_mm",
   "thread_free_buffers", "free_buffers", "mem_stat", "peak_enable",
   "work"), then mkl_cbwr_set(MKL_CBWR_COMPATIBLE); returns its status,
   or -1000 for an unknown name */
int mtbCbwrAfter(const char *op);

#endif
