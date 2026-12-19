/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** Backend half of the val-require prototype (reqval_backend.c): the only
** file that includes MKL headers, built as a static library on
** numlu::layer_backend and linked into the module reqval, as numlu's
** backend is linked into numlu.dll. No Lua here; reqval.c is the binding.
*/

#ifndef REQVAL_BACKEND_H
#define REQVAL_BACKEND_H

/* The process-wide MKL step of luaopen_numlu (design section 6): installs
   the own xerbla, which prints nothing and only counts its calls */
void rvbSetXerbla(void);

/* Calls of the own xerbla so far, all threads */
long long rvbXerblaCalls(void);

/* dgesv with n = -1: MKL calls xerbla for parameter 1; returns info */
long long rvbBadCall(void);

/* mkl_cbwr_set(MKL_CBWR_COMPATIBLE): 1 if MKL accepted it, 0 if not
   (a compute call or a version query before blocks it, #213) */
int rvbCbwrSet(void);

/* MKL's version string (mkl_get_version_string, does not block
   mkl_cbwr_set) into buf */
void rvbVersion(char *buf, int len);

#endif
