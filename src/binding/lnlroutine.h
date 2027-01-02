/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlroutine.h - what the functions of numlu.blas and numlu.lapack share:
** the checks of their arrays and the call of the backend (tasks
** blas-routines, lapack-solve, lapack-eig and lapack-svd-qr; design
** sections 5 and 10, #31, #59, #93, #167, #291, #292, #293, #294, #295;
** G121, G122, G123, G124, G125)
**
** A routine is an lnl_Routine, the table of its array arguments, and a
** function compute that makes the one call of beblas.h or belapack.h. The
** arrays are the arguments 1 to n of the Lua function. Every call runs in
** this order:
**
**   lnl_routineArrays()   the arrays: dtypes, number of axes, layout (by
**                         the helpers of beblas.h, so the check and the
**                         call cannot differ), the written ones writable
**                         and apart from the others
**   the function itself   options, scalars, the lengths that have to fit,
**                         then the arrays it returns (out)
**   lnl_routineRun()      holds the arrays, computes, gives them up again
**
** Nothing is converted or copied: an array that does not fit is an error
** that says what to do. The hint for a written array never lets the result
** go into a copy that the script does not hold.
*/

#ifndef LNLROUTINE_H
#define LNLROUTINE_H

#include "nlport.h"

#include <stdint.h>

#include "lua.h"

#include "belapack.h"
#include "lnlcall.h"
#include "lnloptions.h"
#include "nlarray.h"
#include "nlcomplex.h"
#include "nlselect.h"

#define LNL_MAXARRAYS 3
#define LNL_MAXOUT 4              /* new arrays that a routine returns */

/* The dtypes of a routine */
#define LNL_BOTH 0                /* float64 and complex128 */
#define LNL_REAL 1                /* float64 */
#define LNL_CPLX 2                /* complex128 */

/* What an array argument is */
#define LNL_VECTOR  1             /* a vector of BLAS: 1-D with any step */
#define LNL_MATRIX  2             /* LAPACK-ready (be_matrix) */
#define LNL_COLUMNS 3             /* a matrix, or 1-D with step 1 as its one
                                     column: right-hand sides */
#define LNL_PIVOTS  4             /* int64, 1-D with step 1; never the
                                     first argument and never written */
#define LNL_TAU     5             /* 1-D with step 1, of the dtype of the
                                     matrix: tau */

/* An array argument */
typedef struct lnl_Arg {
  const char *name;               /* "A", as in the reference */
  int form;                       /* LNL_VECTOR ... */
  int written;
  const char *trans;              /* what to pass the matrix itself with, in
                                     place of its transposed view:
                                     "{trans = \"T\"}"; NULL if the routine
                                     has nothing for it */
} lnl_Arg;

/* What the function gives to the routine and what the routine returns */
typedef struct lnl_Scalars {
  int opA, opB;                   /* BE_NOTRANS ... */
  int uplo, diag, norm;           /* the letters of belapack.h */
  nl_Complex alpha, beta;         /* alpha also the a of axpy and scal */
  int isReal;                     /* scal: a was a Lua number */
  int vectors;                    /* syevd, heevd: {jobz = "V"} */
  int jobz;                       /* gesdd: BE_NOVECTORS ... */
  double rcond;                   /* gelsd */
  const nl_Array *out[LNL_MAXOUT]; /* the new arrays for the routine to
                                     fill, as the function orders them;
                                     NULL for one that is not wanted */
  const nl_LowMemory *lowMemory;  /* set by lnl_routineRun */
  nl_Complex z;                   /* results */
  double d;
  int64_t k;                      /* an index, or info */
  int64_t rank;                   /* gelsd */
  nl_BadIndex bad;                /* a wrong pivot; at is 0 if there is
                                     none */
  nl_NotFinite notFinite;         /* geev: NaN or an infinity in the matrix;
                                     row is 0 if there is none */
} lnl_Scalars;

typedef struct lnl_Routine {
  const char *fname;              /* "numlu.blas.gemm" */
  int dtypes;
  const char *other;              /* LNL_REAL, LNL_CPLX: the routine for the
                                     other dtype */
  int n;                          /* the number of arrays */
  lnl_Arg args[LNL_MAXARRAYS];
  int (*compute)(nl_Array *const a[], lnl_Scalars *s);
} lnl_Routine;

/* Begins the call and checks its arrays, whose headers are in a afterwards:
   borrowed from the arguments, only for the checks. Must come first in the
   function (lnl_callBegin). */
void lnl_routineArrays(lua_State *L, lnl_Call *call, const lnl_Routine *r,
                       const nl_Array *a[]);

/* Holds the arrays, calls r->compute and gives the arrays up again. Nothing
   in between raises an error or allocates through Lua (G31). Raises the
   error for a status of compute that is not NL_OK. */
void lnl_routineRun(lnl_Call *call, const lnl_Routine *r, lnl_Scalars *s);

/* The values of an option trans, "N", "T" and "C", and the letter of
   beblas.h for it; "N" if it is not given */
extern const char *const lnl_transNames[];
int lnl_transOption(const lnl_OptValue *v);

#endif /* LNLROUTINE_H */
