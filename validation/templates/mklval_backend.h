/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** Backend half of the val-mkl-link prototype (mklval_backend.c): the
** only file that includes MKL headers, built as a static library on
** numlu::layer_backend and linked into the module mklval, as numlu's
** backend is linked into numlu.dll. No Lua here; mklval.c is the binding.
**
** The check functions return 0 if the result is right, else 1, and write
** one line about the result into msg (at most len bytes).
*/

#ifndef MKLVAL_BACKEND_H
#define MKLVAL_BACKEND_H

#include <stddef.h>
#include <stdint.h>

/* Load-time step of numlu (design section 6): only mkl_set_xerbla */
void mvbInit(void);

/* sizeof(MKL_INT) as compiled; the version in numlu._BACKEND from the
   header macros; mkl_get_version_string (does not block mkl_cbwr_set) */
int mvbIntSize(void);
void mvbHeaderVersion(char *buf, size_t len);
void mvbVersionString(char *buf, size_t len);

/* Checks of one call each, small and with a known result */
int mvbGemm(char *msg, size_t len);
int mvbGesv(char *msg, size_t len);
int mvbIlp64(char *msg, size_t len);
int mvbExp(char *msg, size_t len);
int mvbFft(char *msg, size_t len);
int mvbVsl(uint64_t words[4], char *msg, size_t len);

/* dgemm of two n x n matrices (time measurement, no check) */
void mvbGemmRun(int64_t n);

/* Runs the MKL call named op (see mklval_backend.c, opNames), small and
   without a check; returns 0, or -1 for an unknown name */
int mvbCall(const char *op);
/* The same, then mkl_cbwr_set(MKL_CBWR_COMPATIBLE); returns its status,
   or -1000 for an unknown name */
int mvbCbwrAfter(const char *op);
/* mkl_cbwr_get(MKL_CBWR_ALL) */
int mvbCbwrGet(void);
/* mkl_get_max_threads, and mkl_mem_stat (bytes, buffers) */
int mvbMaxThreads(void);
int64_t mvbMemStat(int *buffers);

#endif
