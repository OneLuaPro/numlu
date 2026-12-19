/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** Backend half of the val-vml-mode prototype (vmlval_backend.c): the
** only file that includes MKL headers, built as a static library on
** numlu::layer_backend and linked into the module vmlval, as numlu's
** backend is linked into numlu.dll. No Lua here; vmlval.c is the binding.
*/

#ifndef VMLVAL_BACKEND_H
#define VMLVAL_BACKEND_H

#include <stdint.h>

/* Load-time step of numlu (design section 6): only mkl_set_xerbla */
void vvbInit(void);

/* MKL's version string (mkl_get_version_string, does not block
   mkl_cbwr_set) into buf */
void vvbVersion(char *buf, int len);

/* The value of a VML mode macro by its name without the prefix VML_
   ("HA", "LA", "EP", "ERRMODE_IGNORE", "ERRMODE_NOERR", "ERRMODE_ERRNO",
   "ERRMODE_STDERR", "ERRMODE_EXCEPT", "ERRMODE_CALLBACK",
   "ERRMODE_DEFAULT", "FTZDAZ_ON", "FTZDAZ_OFF", "FTZDAZ_CURRENT",
   "TRAP_INVALID", "TRAP_DIVBYZERO", "TRAP_OVERFLOW", "TRAP_UNDERFLOW",
   "STATUS_ERRDOM", "STATUS_SING", "STATUS_OVERFLOW",
   "STATUS_UNDERFLOW"); -1 for an unknown name */
int64_t vvbConst(const char *name);

/* The mode and the error status of the calling thread */
int64_t vvbGetMode(void);                 /* vmlGetMode */
int64_t vvbSetMode(int64_t mode);         /* vmlSetMode, the old mode */
int vvbGetStatus(void);                   /* vmlGetErrStatus */
void vvbClearStatus(void);                /* vmlClearErrStatus */

/* The error callback of the calling thread: on = 1 installs a callback
   that counts its calls in a counter of the process, on = 0 clears it
   (vmlSetErrorCallBack, vmlClearErrorCallBack) */
void vvbCallback(int on);
/* 0: no callback in this thread, 1: the counting one, 2: another */
int vvbCallbackKind(void);
/* Calls of the counting callback so far, all threads together */
int64_t vvbCallbackCount(void);

/* Runs one VML function on one input set, written by fixed formulas
   into a buffer (the same values on every system).
   fn:   "exp", "ln", "sqrt", "sin", "pow", "powx" (exponent 1.37, in the
         set "err" -0.5), "zexp", "zln" (complex, interleaved)
   set:  "grid" (1024 values over the useful range), "err" (values that
         raise each error status), "tiny" (results or inputs below
         DBL_MIN: exp and ln, sqrt of subnormal numbers)
   mode: >= 0 the variant with a mode per call (vmdExp(n, a, y, mode)),
         -1 the variant without (vdExp, the mode of the thread)
   Writes the results as doubles into y (up to cap), their number into
   *count and errno after the call (set to 0 before) into *err. Returns
   0, or -1 for an unknown function or set or a too small buffer. */
int vvbRun(const char *fn, const char *set, int64_t mode, double *y,
           int64_t cap, int64_t *count, int *err);

/* Best time in nanoseconds of one vmdExp call on n elements with the
   given mode (best of 5 rounds of reps calls) */
double vvbTime(int64_t mode, int64_t n, int64_t reps);

#endif
