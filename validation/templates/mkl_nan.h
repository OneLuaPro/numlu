/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** Shared part of the val-lapack-nan program lapacknan (mkl_nan.c with
** main and the drivers, mkl_geev_xerbla.c with the geev cases and the
** reach of the xerbla handler). The program is single-threaded except
** for the thread case of mkl_geev_xerbla.c; the plain statics behind
** these functions are written only by the main thread.
*/

#ifndef MKL_NAN_H
#define MKL_NAN_H

#include <stdint.h>

/* One output line: tag (OK, FAIL, INFO, RESULT, CASES ...) and text */
void lnOut(const char *tag, const char *fmt, ...);

/* The own xerbla: counts the calls and keeps the first and the last
   routine with its parameter number ("DGEBAL#3"); prints nothing and
   returns, as numlu's backend will (design section 10). The real
   backend remembers nothing; the counters here are for the measurement
   only. lnXerblaUse(0) keeps MKL's own handler. */
void lnXerbla(const char *name, const int *num, const int len);
void lnXerblaUse(int own);
void lnXerblaReset(void);
int lnXerblaCount(void);
const char *lnXerblaFirst(void);
const char *lnXerblaLast(void);

/* Milliseconds since an arbitrary start (QueryPerformanceCounter,
   clock_gettime with CLOCK_MONOTONIC) */
double lnClockMs(void);

/* splitmix64, seeded per matrix size so that every case of one size
   gets the same matrix; uniform in [-0.5, 0.5) */
void lnSeed(uint64_t seed);
double lnUniform(void);

/* The value a case puts into the matrix: "nan", "inf", "-inf"; *imag
   tells whether it goes into the imaginary part ("nani", "infi").
   Returns 0 for "ok" (no change) and -1 for an unknown name. */
int lnBadValue(const char *name, double *value, int *imag);

/* The geev part (mkl_geev_xerbla.c): lists its cases, runs one */
void lnGeevList(void);
int lnGeevRun(int argc, char **argv);

#endif
