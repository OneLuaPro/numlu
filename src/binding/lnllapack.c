/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnllapack.c - the submodule numlu.lapack: gesv, getrf, getrs, getri,
** potrf, potrs, trtrs, lange (task lapack-solve), geev, syevd, heevd (task
** lapack-eig), gesdd, gelsd, geqrf, orgqr, ungqr (task lapack-svd-qr;
** design sections 4, 5, 10 and 13, #31, #58, #59, #93, #104, #113, #157,
** #167, #223, #234, #291, #293, #294, #295; G59, G121, G122, G123, G124,
** G125)
**
** A routine is an lnl_Routine (lnlroutine.h), the table of its array
** arguments, with a function that makes the one call of belapack.h. The
** function returns the arrays that LAPACK writes into arguments of their
** own (ipiv, w, s, tau), then info, as LAPACK gave it. Nothing is converted or
** copied, and only geev looks for NaN and infinity.
*/

/***
numlu.lapack: thin, almost 1:1 mapping of the LAPACK routines.

Loaded with `require "numlu"` (field `numlu.lapack`) or
`require "numlu.lapack"`; both give the same table.

The functions are for those who know LAPACK and want its routines on memory
of their own, for instance to factor a matrix once and solve with it often.
They write into their arguments: where LAPACK overwrites a matrix, so do
they. Solving without touching the arguments, with a check of the input and
an error message, is the task of `numlu.linalg`.

**Names and arguments** are those of the Fortran 95 interface of LAPACK:
one name for float64 and complex128 (`gesv` is `dgesv` or `zgesv`); lengths
and leading dimensions come from the arrays, the workspace is allocated for
the call. The arrays stand first, the letters (`uplo`, `trans`, `jobz` ...) are
fields of the options table, in capitals: `lapack.potrf(A, {uplo = "L"})`.
Without `uplo` the routines take the upper triangle, as LAPACK95 and SciPy's
`scipy.linalg.lapack` do.

**Arrays:** all matrices of a call have the same dtype, float64 or
complex128. A matrix is a 2-D array whose columns lie in memory as Fortran
wants them: a whole matrix, a range of columns, a block such as
`A({2, 5}, {3, 4})`. Right-hand sides are the columns of a matrix; a single
one may be a 1-D array with step 1, such as a column `B(":", 2)`. A
transposed view or a row of a matrix is an error; take `A:copy()`. A written
array must be writable and share no memory with the other arrays, but blocks
of one matrix may be arguments of one call.

**info** is the last value a function returns, as LAPACK gives it: 0 if all
went well, `i > 0` for a numerical result such as an exactly singular matrix;
each function says what `i` means. It is no error, so a script has to look at
it. Wrong arguments, for which LAPACK has a negative `info`, raise an
`error()` before anything is computed. Only `gesdd` and `gelsd` can return a
negative `info`: LAPACK gives it for a NaN in their data.

NaN and infinity are not looked for: `getrf`, `gesv` and `syevd` can return
`info = 0` and NaN in the results, and `potrf` calls such a matrix not
positive definite. Only `geev` checks its matrix, because the routine behind
it would crash, and returns `nil` and a message. An empty matrix is no error.
@module numlu.lapack
*/

#include "lnlmodule.h"

#include <float.h>
#include <stdint.h>

#include "belapack.h"
#include "lnlarray.h"
#include "lnlcall.h"
#include "lnloptions.h"
#include "lnlroutine.h"
#include "nlcomplex.h"
#include "nldtype.h"
#include "nlstatus.h"

/* ---- Options ------------------------------------------------------------ */

static const char *const uploNames[] = {"U", "L", NULL};
static const char *const diagNames[] = {"N", "U", NULL};
static const char *const jobNames[] = {"N", "V", NULL};
static const char *const jobzNames[] = {"N", "S", "A", NULL};

static int uploOption(const lnl_OptValue *v) {
  return v->type != 0 && v->i == 1 ? BE_LOWER : BE_UPPER;
}

/* jobz, jobvl, jobvr: whether eigenvectors are wanted */
static int jobOption(const lnl_OptValue *v) {
  return v->type != 0 && v->i == 1;
}

/* ---- Shapes ------------------------------------------------------------- */

/* Argument 1 (A) must be square; returns its length */
static int64_t checkSquare(lua_State *L, const lnl_Routine *r,
                           const nl_Array *a) {
  const int64_t *n = nl_arrayShape(a);
  if (n[0] != n[1])
    lnl_error(L, r->fname, "argument 1 (A) must be square, got shape %s",
              lnl_pushShape(L, 2, n));
  return n[0];
}

/* The right-hand sides b at argument k must have n rows; why, which may be
   empty, ends the message */
static void checkSides(lua_State *L, const lnl_Routine *r, int k,
                       const nl_Array *b, const nl_Array *a, int64_t n,
                       const char *why) {
  const int64_t got = nl_arrayShape(b)[0];
  if (got != n)
    lnl_error(L, r->fname, "A (%s) needs %I %s in argument %d (%s), got "
              "%I%s", lnl_pushShape(L, 2, nl_arrayShape(a)), (LUAI_UACINT)n,
              b->ndim == 1 ? "elements" : "rows", k + 1, r->args[k].name,
              (LUAI_UACINT)got, why);
}

/* As many rows as the square matrix a */
static void checkRows(lua_State *L, const lnl_Routine *r, int k,
                      const nl_Array *b, const nl_Array *a) {
  checkSides(L, r, k, b, a, checkSquare(L, r, a), "");
}

static void checkPivotCount(lua_State *L, const lnl_Routine *r,
                            const nl_Array *ipiv, const nl_Array *a) {
  const int64_t n = checkSquare(L, r, a), got = nl_arrayShape(ipiv)[0];
  if (got != n)
    lnl_error(L, r->fname, "A (%s) needs %I pivots in argument 2 (ipiv), got "
              "%I", lnl_pushShape(L, 2, nl_arrayShape(a)), (LUAI_UACINT)n,
              (LUAI_UACINT)got);
}

/* ---- Return values ------------------------------------------------------ */

/* Pushes the new array for n pivots, for the routine to fill */
static void newPivots(lnl_Call *call, lnl_Scalars *s, int64_t n) {
  s->out[0] = lnl_newArray(call, NL_INT64, 1, &n, 0);
}

static int pushInfo(lua_State *L, const lnl_Scalars *s) {
  lua_pushinteger(L, (lua_Integer)s->k);
  return 1;
}

/* A wrong pivot comes back in s->bad, not as a status, because the message
   needs the length n of the matrix */
static int pivotStatus(int st) {
  return st == NL_EINDEX ? NL_OK : st;
}

static void checkBadPivot(lua_State *L, const lnl_Routine *r,
                          const lnl_Scalars *s, int64_t n) {
  if (s->bad.at > 0)
    lnl_error(L, r->fname, "ipiv[%I] is %I; the pivots of a matrix with %I "
              "row%s lie in 1..%I, as numlu.lapack.getrf returns them",
              (LUAI_UACINT)s->bad.at, (LUAI_UACINT)s->bad.value,
              (LUAI_UACINT)n, n == 1 ? "" : "s", (LUAI_UACINT)n);
}

/* ---- LU decomposition --------------------------------------------------- */

static int doGesv(nl_Array *const a[], lnl_Scalars *s) {
  return be_gesv(a[0], s->out[0], a[1], &s->k);
}

static int doGetrf(nl_Array *const a[], lnl_Scalars *s) {
  return be_getrf(a[0], s->out[0], &s->k);
}

static int doGetrs(nl_Array *const a[], lnl_Scalars *s) {
  return pivotStatus(be_getrs(s->opA, a[0], a[1], a[2], s->lowMemory, &s->k,
                              &s->bad));
}

static int doGetri(nl_Array *const a[], lnl_Scalars *s) {
  return pivotStatus(be_getri(a[0], a[1], s->lowMemory, &s->k, &s->bad));
}

/***
Solves `A X = B` for a square matrix.
`B` takes the solution, `A` its LU factors as from `getrf`, so that `getrs`
can solve with them again.

`info = i > 0`: `U(i, i)` is exactly 0, the matrix is singular; `B` is
unchanged then. A matrix that is only close to singular gives `info = 0` and
an inaccurate solution.
LAPACK: `dgesv`, `zgesv` · NumPy: `np.linalg.solve(a, b)`,
`scipy.linalg.lapack.dgesv` · Fortran: `call gesv(a, b, ipiv, info)`
@function gesv
@param A a square matrix (`numlu.array`), overwritten with its factors
@param B the right-hand sides, a matrix with as many rows as `A` or a 1-D
array, overwritten with the solution
@return the pivots, a new int64 array: row `k` was exchanged with row
`ipiv[k]`
@treturn integer `info`
@raise an `error()` for shapes that do not fit, different dtypes, an array
that does not lie in memory as LAPACK needs it or is read-only, and an `A`
and a `B` that share memory
@usage local lapack = numlu.lapack
local A = numlu.array{{2, 1}, {4, 4}}
local b = numlu.array{4, 12}
local ipiv, info = lapack.gesv(A, b)
print(info, b[1], b[2])        --> 0  1.0  2.0
*/
static int l_gesv(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.gesv", LNL_BOTH, NULL, 2,
    {{"A", LNL_MATRIX, 1, NULL}, {"B", LNL_COLUMNS, 1, NULL}}, doGesv
  };
  lnl_Call call;
  const nl_Array *a[LNL_MAXARRAYS];
  lnl_Scalars s;
  lnl_routineArrays(L, &call, &r, a);
  lnl_nothingAfter(L, r.fname, 2, "the matrix and the right-hand sides");
  checkRows(L, &r, 1, a[1], a[0]);
  newPivots(&call, &s, nl_arrayShape(a[0])[0]);
  lnl_routineRun(&call, &r, &s);
  return 1 + pushInfo(L, &s);
}

/***
LU decomposition with row exchanges: `A = P L U`.
`A` takes both factors: `U` in the upper triangle with the diagonal, `L`
below it; the ones on the diagonal of `L` are not stored. `A` may be
rectangular.

`info = i > 0`: `U(i, i)` is exactly 0. The factors are complete, but `getrs`
would divide by 0.
LAPACK: `dgetrf`, `zgetrf` · NumPy: `scipy.linalg.lu_factor(a)` (its pivots
count from 0) · Fortran: `call getrf(a, ipiv, info)`
@function getrf
@param A a matrix (`numlu.array`), overwritten with its factors
@return the pivots, a new int64 array as long as the shorter side of `A`:
row `k` was exchanged with row `ipiv[k]`, for `k` = 1, 2, ... in this order
@treturn integer `info`
@raise an `error()` for a dtype other than float64 and complex128 and an `A`
that does not lie in memory as LAPACK needs it or is read-only
@usage local A = numlu.array{{1, 2}, {4, 4}}
local ipiv, info = numlu.lapack.getrf(A)
print(A)
--> numlu.array<float64>(2, 2)
-->   4.00  4.00
-->   0.25  1.00
print(ipiv[1], ipiv[2], info)  --> 2  2  0
-- the determinant: the diagonal of U, and a sign for every exchange
local det = A(1, 1) * A(2, 2)
for k = 1, #ipiv do
   det = ipiv[k] ~= k and -det or det
end
print(det)                     --> -4.0
*/
static int l_getrf(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.getrf", LNL_BOTH, NULL, 1, {{"A", LNL_MATRIX, 1, NULL}},
    doGetrf
  };
  lnl_Call call;
  const nl_Array *a[LNL_MAXARRAYS];
  const int64_t *n;
  lnl_Scalars s;
  lnl_routineArrays(L, &call, &r, a);
  lnl_nothingAfter(L, r.fname, 1, "the matrix");
  n = nl_arrayShape(a[0]);
  newPivots(&call, &s, n[0] < n[1] ? n[0] : n[1]);
  lnl_routineRun(&call, &r, &s);
  return 1 + pushInfo(L, &s);
}

/***
Solves `op(A) X = B` with the factors from `getrf` or `gesv`.
`op(A)` is `A`, its transpose or its conjugate transpose, as `trans` says;
`A` is the matrix before the decomposition. Decomposing costs far more than
solving, so a script that solves with one matrix again and again calls
`getrf` once.

`info` is always 0: a zero on the diagonal of `U`, which `getrf` has
reported, gives infinities and NaN in `B`.
LAPACK: `dgetrs`, `zgetrs` · NumPy: `scipy.linalg.lu_solve((lu, piv), b)` ·
Fortran: `call getrs(a, ipiv, b, trans, info)`
@function getrs
@param A the factors (`numlu.array`)
@param ipiv the pivots
@param B the right-hand sides, a matrix with as many rows as `A` or a 1-D
array, overwritten with the solution
@tparam[opt] table opts `trans`: `"N"` (default), `"T"` for the transpose or
`"C"` for the conjugate transpose
@treturn integer `info`
@raise an `error()` for shapes that do not fit, different dtypes, an `ipiv`
that is no int64 array or has a number that is no row of `A`, an array that
does not lie in memory as LAPACK needs it, and a `B` that is read-only or
shares memory with the others
@usage local lapack = numlu.lapack
local A = numlu.array{{2, 1}, {4, 4}}
local ipiv, info = lapack.getrf(A)
assert(info == 0, "the matrix is singular")
for k = 1, 3 do
   local b = numlu.array{3 * k, 8 * k}
   lapack.getrs(A, ipiv, b)
   print(b[1], b[2])
end
--> 1.0  1.0
--> 2.0  2.0
--> 3.0  3.0
*/
static int l_getrs(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.getrs", LNL_BOTH, NULL, 3,
    {{"A", LNL_MATRIX, 0, NULL},
     {"ipiv", LNL_PIVOTS, 0, NULL},
     {"B", LNL_COLUMNS, 1, NULL}},
    doGetrs
  };
  static const lnl_Option opts[] = {
    {"trans", LNL_OPT_STRING, lnl_transNames},
    {NULL, 0, NULL}
  };
  lnl_Call call;
  lnl_OptValue v[1];
  const nl_Array *a[LNL_MAXARRAYS];
  lnl_Scalars s;
  int64_t n;
  lnl_routineArrays(L, &call, &r, a);
  lnl_checkOptions(L, 4, r.fname, opts, v);
  s.opA = lnl_transOption(&v[0]);
  checkPivotCount(L, &r, a[1], a[0]);
  checkRows(L, &r, 2, a[2], a[0]);
  n = nl_arrayShape(a[0])[0];
  s.bad.at = 0;
  lnl_routineRun(&call, &r, &s);
  checkBadPivot(L, &r, &s, n);
  return pushInfo(L, &s);
}

/***
Inverse of a matrix from the factors of `getrf`.
To solve a system, `getrs` is faster and more accurate than a product with
the inverse.

`info = i > 0`: `U(i, i)` is exactly 0, there is no inverse; `A` still has
the factors then.
LAPACK: `dgetri`, `zgetri` · NumPy: `np.linalg.inv(a)`,
`scipy.linalg.lapack.dgetri` · Fortran: `call getri(a, ipiv, info)`
@function getri
@param A the factors (`numlu.array`), overwritten with the inverse
@param ipiv the pivots
@treturn integer `info`
@raise an `error()` for an `A` that is not square, does not lie in memory as
LAPACK needs it or is read-only, and an `ipiv` that is no int64 array, has
another length or a number that is no row of `A`
@usage local A = numlu.array{{1, 2}, {4, 4}}
local ipiv, info = numlu.lapack.getrf(A)
if info == 0 then
   numlu.lapack.getri(A, ipiv)
end
print(A)
--> numlu.array<float64>(2, 2)
-->   -1.00   0.50
-->    1.00  -0.25
*/
static int l_getri(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.getri", LNL_BOTH, NULL, 2,
    {{"A", LNL_MATRIX, 1, NULL}, {"ipiv", LNL_PIVOTS, 0, NULL}}, doGetri
  };
  lnl_Call call;
  const nl_Array *a[LNL_MAXARRAYS];
  lnl_Scalars s;
  int64_t n;
  lnl_routineArrays(L, &call, &r, a);
  lnl_nothingAfter(L, r.fname, 2, "the factors and the pivots");
  checkPivotCount(L, &r, a[1], a[0]);
  n = nl_arrayShape(a[0])[0];
  s.bad.at = 0;
  lnl_routineRun(&call, &r, &s);
  checkBadPivot(L, &r, &s, n);
  return pushInfo(L, &s);
}

/* ---- Cholesky decomposition --------------------------------------------- */

static int doPotrf(nl_Array *const a[], lnl_Scalars *s) {
  return be_potrf(s->uplo, a[0], &s->k);
}

static int doPotrs(nl_Array *const a[], lnl_Scalars *s) {
  return be_potrs(s->uplo, a[0], a[1], &s->k);
}

/***
Cholesky decomposition of a symmetric or Hermitian positive definite matrix.
With `uplo = "U"`, the default, the upper triangle of `A` is read and
overwritten with `U`, `A = U^H U`; with `"L"` it is the lower one and
`A = L L^H`. The other triangle is neither read nor changed, so the factor
alone is `A:triu()` or `A:tril()`. Of a complex diagonal only the real part
is read.

`info = i > 0`: the matrix is not positive definite, which shows at its
leading `i` rows and columns; the triangle is overwritten in part then. A NaN
in the matrix has this result too.
LAPACK: `dpotrf`, `zpotrf` · NumPy: `np.linalg.cholesky(a)` (always the lower
triangle), `scipy.linalg.lapack.dpotrf` · Fortran:
`call potrf(a, uplo, info)`
@function potrf
@param A a square matrix (`numlu.array`), one triangle of which is
overwritten with the factor
@tparam[opt] table opts `uplo`: `"U"` (default) for the upper triangle or
`"L"` for the lower
@treturn integer `info`
@raise an `error()` for an `A` that is not square, does not lie in memory as
LAPACK needs it or is read-only, and a dtype other than float64 and
complex128
@usage local A = numlu.array{{4, 2}, {2, 10}}
print(numlu.lapack.potrf(A, {uplo = "L"})) --> 0
print(A:tril())
--> numlu.array<float64>(2, 2)
-->   2.0  0.0
-->   1.0  3.0
*/
static int l_potrf(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.potrf", LNL_BOTH, NULL, 1, {{"A", LNL_MATRIX, 1, NULL}},
    doPotrf
  };
  static const lnl_Option opts[] = {
    {"uplo", LNL_OPT_STRING, uploNames},
    {NULL, 0, NULL}
  };
  lnl_Call call;
  lnl_OptValue v[1];
  const nl_Array *a[LNL_MAXARRAYS];
  lnl_Scalars s;
  lnl_routineArrays(L, &call, &r, a);
  lnl_checkOptions(L, 2, r.fname, opts, v);
  s.uplo = uploOption(&v[0]);
  checkSquare(L, &r, a[0]);
  lnl_routineRun(&call, &r, &s);
  return pushInfo(L, &s);
}

/***
Solves `A X = B` with the factor from `potrf`.
`uplo` must be the same as in `potrf`; the other triangle is not read. `info`
is always 0.
LAPACK: `dpotrs`, `zpotrs` · NumPy: `scipy.linalg.cho_solve((c, lower), b)` ·
Fortran: `call potrs(a, b, uplo, info)`
@function potrs
@param A the matrix with the factor (`numlu.array`)
@param B the right-hand sides, a matrix with as many rows as `A` or a 1-D
array, overwritten with the solution
@tparam[opt] table opts `uplo`: `"U"` (default) or `"L"`, the triangle with
the factor
@treturn integer `info`
@raise an `error()` for shapes that do not fit, different dtypes, an array
that does not lie in memory as LAPACK needs it, and a `B` that is read-only
or shares memory with `A`
@usage local lapack = numlu.lapack
local A = numlu.array{{4, 2}, {2, 10}}
local b = numlu.array{8, 22}
assert(lapack.potrf(A) == 0, "the matrix is not positive definite")
lapack.potrs(A, b)
print(b[1], b[2])              --> 1.0  2.0
*/
static int l_potrs(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.potrs", LNL_BOTH, NULL, 2,
    {{"A", LNL_MATRIX, 0, NULL}, {"B", LNL_COLUMNS, 1, NULL}}, doPotrs
  };
  static const lnl_Option opts[] = {
    {"uplo", LNL_OPT_STRING, uploNames},
    {NULL, 0, NULL}
  };
  lnl_Call call;
  lnl_OptValue v[1];
  const nl_Array *a[LNL_MAXARRAYS];
  lnl_Scalars s;
  lnl_routineArrays(L, &call, &r, a);
  lnl_checkOptions(L, 3, r.fname, opts, v);
  s.uplo = uploOption(&v[0]);
  checkRows(L, &r, 1, a[1], a[0]);
  lnl_routineRun(&call, &r, &s);
  return pushInfo(L, &s);
}

/* ---- Triangular systems ------------------------------------------------- */

static int doTrtrs(nl_Array *const a[], lnl_Scalars *s) {
  return be_trtrs(s->uplo, s->opA, s->diag, a[0], a[1], &s->k);
}

/***
Solves `op(A) X = B` for a triangular matrix.
`uplo` says which triangle of `A` is the matrix; the other one is not read,
so the factors of `getrf` and `potrf` can be used where they are.

`info = i > 0`: `A(i, i)` is exactly 0, the matrix is singular; `B` is
unchanged then.
LAPACK: `dtrtrs`, `ztrtrs` · NumPy:
`scipy.linalg.solve_triangular(a, b, trans, lower, unit_diagonal)` ·
Fortran: `call trtrs(a, b, uplo, trans, diag, info)`
@function trtrs
@param A a square matrix (`numlu.array`)
@param B the right-hand sides, a matrix with as many rows as `A` or a 1-D
array, overwritten with the solution
@tparam[opt] table opts `uplo`: `"U"` (default) for the upper triangle or
`"L"` for the lower; `trans`: `"N"` (default), `"T"` for the transpose or
`"C"` for the conjugate transpose; `diag`: `"N"` (default), or `"U"` if the
diagonal is 1 and not to be read
@treturn integer `info`
@raise an `error()` for shapes that do not fit, different dtypes, an array
that does not lie in memory as LAPACK needs it, and a `B` that is read-only
or shares memory with `A`
@usage local A = numlu.array{{2, 1}, {9, 4}}   -- the 9 is not read
local b = numlu.array{4, 8}
print(numlu.lapack.trtrs(A, b))           --> 0
print(b[1], b[2])                         --> 1.0  2.0
*/
static int l_trtrs(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.trtrs", LNL_BOTH, NULL, 2,
    {{"A", LNL_MATRIX, 0, "the other uplo and {trans = \"T\"}"},
     {"B", LNL_COLUMNS, 1, NULL}},
    doTrtrs
  };
  static const lnl_Option opts[] = {
    {"uplo", LNL_OPT_STRING, uploNames},
    {"trans", LNL_OPT_STRING, lnl_transNames},
    {"diag", LNL_OPT_STRING, diagNames},
    {NULL, 0, NULL}
  };
  lnl_Call call;
  lnl_OptValue v[3];
  const nl_Array *a[LNL_MAXARRAYS];
  lnl_Scalars s;
  lnl_routineArrays(L, &call, &r, a);
  lnl_checkOptions(L, 3, r.fname, opts, v);
  s.uplo = uploOption(&v[0]);
  s.opA = lnl_transOption(&v[1]);
  s.diag = v[2].type != 0 && v[2].i == 1 ? BE_UNIT : BE_NONUNIT;
  checkRows(L, &r, 1, a[1], a[0]);
  lnl_routineRun(&call, &r, &s);
  return pushInfo(L, &s);
}

/* ---- Eigenvalues -------------------------------------------------------- */

/* As pivotStatus: the place comes back in s->notFinite */
static int doGeev(nl_Array *const a[], lnl_Scalars *s) {
  const int st = be_geev(a[0], s->out[0], s->out[1], s->out[2], s->out[3],
                         s->lowMemory, &s->k, &s->notFinite);
  return st == NL_ENOTFINITE ? NL_OK : st;
}

static int doSyevd(nl_Array *const a[], lnl_Scalars *s) {
  return be_syevd(s->uplo, s->vectors, a[0], s->out[0], s->lowMemory, &s->k);
}

/* nil and the message for data that cannot be computed with, in the form of
   numlu.linalg: without the name of the function (design section 10) */
static int pushNotFinite(lua_State *L, const be_NotFinite *bad) {
  lua_pushnil(L);
  lua_pushfstring(L, "input contains %s at (%I, %I)",
                  nl_isnan(bad->value) ? "NaN"
                  : bad->value > 0.0 ? "Inf" : "-Inf",
                  (LUAI_UACINT)bad->row, (LUAI_UACINT)bad->column);
  return 2;
}

/***
Eigenvalues of a general square matrix and, if asked for, its eigenvectors.
`VR` has the right eigenvectors in its columns, `A v = w v`, and `VL` the left
ones, `u^H A = w u^H`; each has length 1. The eigenvalues are in no particular
order. `A` is overwritten with numbers of no use.

For a **complex128** matrix the function returns `w, VL, VR, info`, all
complex128.

For a **float64** matrix it returns `wr, wi, VL, VR, info`, all float64: the
real and the imaginary parts of the eigenvalues. Complex ones come in
conjugate pairs, one after the other, the one with the positive imaginary part
first. If `k` and `k + 1` are such a pair, the eigenvector of the first is
`VR(":", k) + i VR(":", k + 1)`, that of the second its conjugate; `VL`
likewise.

`VL` and `VR` keep their places: without `jobvl = "V"` and `jobvr = "V"` there
is a `nil` instead.

**NaN and infinity:** the function looks for them first, since the `geev` of
oneMKL crashes or destroys memory with such a matrix. It returns `nil` and a
message like `input contains NaN at (2, 1)` then, without `info`, and `A` is
unchanged. So look at the first value, for instance with `assert`.

`info = i > 0`: the algorithm did not converge; only the eigenvalues from
`i + 1` on are right, and there are no eigenvectors.
LAPACK: `dgeev`, `zgeev` · NumPy: `np.linalg.eig(a)`,
`scipy.linalg.lapack.dgeev` (computes both kinds of eigenvectors unless told
otherwise) · Fortran: `call geev(a, wr, wi, vl, vr, info)`,
`call geev(a, w, vl, vr, info)`
@function geev
@param A a square matrix (`numlu.array`), overwritten
@tparam[opt] table opts `jobvl`: `"N"` (default), or `"V"` for the left
eigenvectors; `jobvr`: `"N"` (default), or `"V"` for the right ones
@return the eigenvalues: `w`, or `wr` and `wi`; `nil` if `A` has a NaN or an
infinity
@return `VL`, or `nil`; the message if `A` has a NaN or an infinity
@return `VR`, or `nil`
@treturn integer `info`
@raise an `error()` for an `A` that is not square, does not lie in memory as
LAPACK needs it or is read-only, and a dtype other than float64 and
complex128
@usage local A = numlu.array{{1, 2}, {0, 3}}
local wr, wi, VL, VR, info = numlu.lapack.geev(A, {jobvr = "V"})
print(wr[1], wr[2], info)      --> 1.0  3.0  0
print(wi:ne(0):any(), VL)      --> false  nil
print(VR)
--> numlu.array<float64>(2, 2)
-->   1.0000  0.7071
-->   0.0000  0.7071
print(numlu.lapack.geev(numlu.array{{1, 2}, {numlu.nan, 3}}))
--> nil  input contains NaN at (2, 1)
*/
static int l_geev(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.geev", LNL_BOTH, NULL, 1, {{"A", LNL_MATRIX, 1, NULL}},
    doGeev
  };
  static const lnl_Option opts[] = {
    {"jobvl", LNL_OPT_STRING, jobNames},
    {"jobvr", LNL_OPT_STRING, jobNames},
    {NULL, 0, NULL}
  };
  lnl_Call call;
  lnl_OptValue v[2];
  const nl_Array *a[LNL_MAXARRAYS];
  lnl_Scalars s;
  int64_t n[2];
  int dtype, k;
  lnl_routineArrays(L, &call, &r, a);
  lnl_checkOptions(L, 2, r.fname, opts, v);
  n[0] = n[1] = checkSquare(L, &r, a[0]);
  dtype = a[0]->dtype;
  s.out[0] = lnl_newArray(&call, dtype, 1, n, 0);
  s.out[1] = dtype == NL_FLOAT64
    ? lnl_newArray(&call, NL_FLOAT64, 1, n, 0) : NULL;
  for (k = 0; k < 2; k++) {
    s.out[2 + k] = NULL;
    if (jobOption(&v[k]))
      s.out[2 + k] = lnl_newArray(&call, dtype, 2, n, 0);
    else
      lua_pushnil(L);
  }
  s.notFinite.row = 0;
  lnl_routineRun(&call, &r, &s);
  if (s.notFinite.row > 0)
    return pushNotFinite(L, &s.notFinite);
  return (dtype == NL_FLOAT64 ? 4 : 3) + pushInfo(L, &s);
}

/* syevd and heevd: the same but for the dtype */
static int hermitian(lua_State *L, const lnl_Routine *r) {
  static const lnl_Option opts[] = {
    {"jobz", LNL_OPT_STRING, jobNames},
    {"uplo", LNL_OPT_STRING, uploNames},
    {NULL, 0, NULL}
  };
  lnl_Call call;
  lnl_OptValue v[2];
  const nl_Array *a[LNL_MAXARRAYS];
  lnl_Scalars s;
  int64_t n;
  lnl_routineArrays(L, &call, r, a);
  lnl_checkOptions(L, 2, r->fname, opts, v);
  s.vectors = jobOption(&v[0]);
  s.uplo = uploOption(&v[1]);
  n = checkSquare(L, r, a[0]);
  s.out[0] = lnl_newArray(&call, NL_FLOAT64, 1, &n, 0);
  lnl_routineRun(&call, r, &s);
  return 1 + pushInfo(L, &s);
}

/***
Eigenvalues of a symmetric matrix and, if asked for, its eigenvectors.
For float64; the routine for complex128 is `heevd`. The eigenvalues are real
and come in ascending order. With `jobz = "V"` `A` takes the eigenvectors:
column `k` belongs to `w[k]`, and the columns are orthonormal.

Only the triangle that `uplo` names is read: the upper one by default, while
`numlu.linalg.eigh` takes the lower one. Nothing checks that the matrix is
symmetric. Without eigenvectors this triangle is overwritten with numbers of
no use and the other one is not touched.

`info = i > 0`: the algorithm did not converge, `w` and `A` have no result. A
NaN or an infinity in the matrix can lead to this, and as well to `info = 0`
with NaN in the results.
LAPACK: `dsyevd` · NumPy: `np.linalg.eigh(a, UPLO="U")`,
`scipy.linalg.lapack.dsyevd` (computes the eigenvectors unless told
otherwise) · Fortran: `call syevd(a, w, jobz, uplo, info)`
@function syevd
@param A a square matrix (`numlu.array`), float64, overwritten
@tparam[opt] table opts `jobz`: `"N"` (default) for the eigenvalues alone, or
`"V"` for the eigenvectors too; `uplo`: `"U"` (default) for the upper triangle
or `"L"` for the lower
@return the eigenvalues, a new float64 array
@treturn integer `info`
@raise an `error()` for an `A` that is not square, does not lie in memory as
LAPACK needs it or is read-only, and a dtype other than float64
@usage local A = numlu.array{{2, 1}, {1, 2}}
local w, info = numlu.lapack.syevd(A, {jobz = "V"})
print(w[1], w[2], info)        --> 1.0  3.0  0
-- the sign of an eigenvector is arbitrary
print(A:abs())
--> numlu.array<float64>(2, 2)
-->   0.7071  0.7071
-->   0.7071  0.7071
*/
static int l_syevd(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.syevd", LNL_REAL, "numlu.lapack.heevd", 1,
    {{"A", LNL_MATRIX, 1, NULL}}, doSyevd
  };
  return hermitian(L, &r);
}

/***
Eigenvalues of a Hermitian matrix and, if asked for, its eigenvectors.
For complex128, otherwise like `syevd`: the eigenvalues are real, a float64
array in ascending order, and with `jobz = "V"` `A` takes the orthonormal
eigenvectors. The imaginary parts of the diagonal count as 0.
LAPACK: `zheevd` · NumPy: `np.linalg.eigh(a, UPLO="U")`,
`scipy.linalg.lapack.zheevd` · Fortran: `call heevd(a, w, jobz, uplo, info)`
@function heevd
@param A a square matrix (`numlu.array`), complex128, overwritten
@tparam[opt] table opts `jobz`: `"N"` (default) for the eigenvalues alone, or
`"V"` for the eigenvectors too; `uplo`: `"U"` (default) for the upper triangle
or `"L"` for the lower
@return the eigenvalues, a new float64 array
@treturn integer `info`, as for `syevd`
@raise an `error()` for an `A` that is not square, does not lie in memory as
LAPACK needs it or is read-only, and a dtype other than complex128
@usage local i = numlu.complex.cmplx(0, 1)
local A = numlu.array{{2, i}, {-i, 2}}
local w, info = numlu.lapack.heevd(A)
print(w[1], w[2], info)        --> 1.0  3.0  0
*/
static int l_heevd(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.heevd", LNL_CPLX, "numlu.lapack.syevd", 1,
    {{"A", LNL_MATRIX, 1, NULL}}, doSyevd
  };
  return hermitian(L, &r);
}

/* ---- Singular values ---------------------------------------------------- */

static int doGesdd(nl_Array *const a[], lnl_Scalars *s) {
  return be_gesdd(s->jobz, a[0], s->out[0], s->out[1], s->out[2],
                  s->lowMemory, &s->k);
}

/***
Singular values of a matrix and, if asked for, its singular vectors:
`A = U S VT`.
`s` has the `k = min(m, n)` singular values of the `m x n` matrix `A` in
descending order, a new float64 array; `S` is the matrix with them on its
diagonal. `jobz` says what else is computed:

- `"N"` (default): nothing, `U` and `VT` are `nil`
- `"S"`: the first `k` singular vectors, `U` is `m x k` and `VT` is `k x n`
- `"A"`: all of them, `U` is `m x m` and `VT` is `n x n`

The columns of `U` are the left singular vectors. `VT` is the transposed, for
complex128 the conjugate transposed matrix `V`: the right singular vectors
are its rows, for complex128 their conjugates. `numlu.linalg.svd` returns `V`
itself. `A` is overwritten with numbers of no use.

`info = i > 0`: the algorithm did not converge, there is no result.
`info = -4`: `A` has a NaN; it is unchanged, and the results are all NaN. An
infinity in `A` gives `info = 0` and NaN in the results.

LAPACK's `"O"`, which puts one of the two matrices into `A`, is not there.
LAPACK: `dgesdd`, `zgesdd` · NumPy: `np.linalg.svd(a)`,
`scipy.linalg.lapack.dgesdd` (computes `"A"` unless told otherwise) ·
Fortran: `call gesdd(a, s, u, vt, jobz, info)`
@function gesdd
@param A a matrix (`numlu.array`), overwritten
@tparam[opt] table opts `jobz`: `"N"` (default), `"S"` or `"A"`
@return the singular values `s`
@return `U`, or `nil`
@return `VT`, or `nil`
@treturn integer `info`
@raise an `error()` for an `A` that does not lie in memory as LAPACK needs it
or is read-only, and a dtype other than float64 and complex128
@usage local A = numlu.array{{0, 2}, {3, 0}, {0, 0}}
local s, U, VT, info = numlu.lapack.gesdd(A, {jobz = "S"})
print(s[1], s[2], info)        --> 3.0  2.0  0
-- the signs of a pair of singular vectors are arbitrary
print(U:abs())
--> numlu.array<float64>(3, 2)
-->   0.0  1.0
-->   1.0  0.0
-->   0.0  0.0
print(VT:abs())
--> numlu.array<float64>(2, 2)
-->   1.0  0.0
-->   0.0  1.0
*/
static int l_gesdd(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.gesdd", LNL_BOTH, NULL, 1, {{"A", LNL_MATRIX, 1, NULL}},
    doGesdd
  };
  static const lnl_Option opts[] = {
    {"jobz", LNL_OPT_STRING, jobzNames},
    {NULL, 0, NULL}
  };
  static const int jobs[] = {BE_NOVECTORS, BE_ECONOMY, BE_ALLVECTORS};
  lnl_Call call;
  lnl_OptValue v[1];
  const nl_Array *a[LNL_MAXARRAYS];
  lnl_Scalars s;
  int64_t n[2], k, shape[2];
  int dtype;
  lnl_routineArrays(L, &call, &r, a);
  lnl_checkOptions(L, 2, r.fname, opts, v);
  s.jobz = v[0].type == 0 ? BE_NOVECTORS : jobs[v[0].i];
  dtype = a[0]->dtype;
  n[0] = nl_arrayShape(a[0])[0];
  n[1] = nl_arrayShape(a[0])[1];
  k = n[0] < n[1] ? n[0] : n[1];
  s.out[0] = lnl_newArray(&call, NL_FLOAT64, 1, &k, 0);
  s.out[1] = s.out[2] = NULL;
  if (s.jobz == BE_NOVECTORS) {
    lua_pushnil(L);
    lua_pushnil(L);
  } else {
    shape[0] = n[0];
    shape[1] = s.jobz == BE_ALLVECTORS ? n[0] : k;
    s.out[1] = lnl_newArray(&call, dtype, 2, shape, 0);
    shape[0] = s.jobz == BE_ALLVECTORS ? n[1] : k;
    shape[1] = n[1];
    s.out[2] = lnl_newArray(&call, dtype, 2, shape, 0);
  }
  lnl_routineRun(&call, &r, &s);
  return 3 + pushInfo(L, &s);
}

/* ---- Least squares ------------------------------------------------------ */

static int doGelsd(nl_Array *const a[], lnl_Scalars *s) {
  return be_gelsd(a[0], a[1], s->out[0], s->rcond, s->lowMemory, &s->rank,
                  &s->k);
}

/* The option rcond; LAPACK takes the machine precision for a value >= 1 and
   for NaN, without a word */
static double rcondOption(lua_State *L, const lnl_Routine *r,
                          const lnl_OptValue *v) {
  const double rcond = v->type == 0 ? 100.0 * DBL_EPSILON : v->n;
  if (!(rcond < 1.0))
    lnl_error(L, r->fname, "option 'rcond' must be less than 1, got %s",
              lnl_pushNumber(L, rcond));
  return rcond;
}

/***
Least-squares solution of `A X = B` for a matrix of any shape and rank.
For every column `b` of `B` it finds the `x` with the smallest `|A x - b|`,
and if there are many, the shortest of them. It uses the singular values of
`A`.

`A` is `m x n` and **`B` has `max(m, n)` rows**, since it takes the solution
as well: the right-hand sides stand in the first `m` rows, the solution
afterwards in the first `n`. With `m > n` and `rank == n` the rows `n + 1` to
`m` tell how good the fit is: the sum of their squares (for complex128 of
their squared magnitudes) is `|A x - b|^2`. `A` is overwritten with numbers of
no use.

`rank` is the number of singular values greater than `rcond` times the
largest one; the others count as 0. Without the option `rcond` is 100 times
the machine precision, 2.2e-14, as in the Fortran 95 interface; 0 or a
negative number stands for the machine precision, 2.2e-16.

`info = i > 0`: the algorithm did not converge, there is no result.
`info = -4`: `A` has a NaN, `info = -6`: `B` has one; `A` and `B` are
unchanged then, `s` is NaN and `rank` 0. An infinity gives NaN in the
solution.
LAPACK: `dgelsd`, `zgelsd` · NumPy: `np.linalg.lstsq(a, b)` (its `rcond` is
`max(m, n)` times the machine precision), `scipy.linalg.lapack.dgelsd` ·
Fortran: `call gelsd(a, b, rank, s, rcond, info)`
@function gelsd
@param A a matrix (`numlu.array`), overwritten
@param B the right-hand sides, a matrix with `max(m, n)` rows or a 1-D array
with as many elements, overwritten with the solution
@tparam[opt] table opts `rcond`: a number less than 1
@return the singular values, descending, a new float64 array
@treturn integer the rank
@treturn integer `info`
@raise an `error()` for shapes that do not fit, different dtypes, an array
that does not lie in memory as LAPACK needs it or is read-only, and an `A`
and a `B` that share memory
@usage -- the line c1 + c2 x through four points
local A = numlu.array{{1, 0}, {1, 1}, {1, 2}, {1, 3}}
local b = numlu.array{1, 3, 4, 4}
local s, rank, info = numlu.lapack.gelsd(A, b)
print(rank, info)                        --> 2  0
print(b({1, 2}))
--> numlu.array<float64>(2)
-->   1.5  1.0
-- the sum of the squared distances
print(("%.3f"):format(b({3, 4}):pow(2):sum())) --> 1.000
*/
static int l_gelsd(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.gelsd", LNL_BOTH, NULL, 2,
    {{"A", LNL_MATRIX, 1, NULL}, {"B", LNL_COLUMNS, 1, NULL}}, doGelsd
  };
  static const lnl_Option opts[] = {
    {"rcond", LNL_OPT_NUMBER, NULL},
    {NULL, 0, NULL}
  };
  lnl_Call call;
  lnl_OptValue v[1];
  const nl_Array *a[LNL_MAXARRAYS];
  lnl_Scalars s;
  int64_t m, n;
  lnl_routineArrays(L, &call, &r, a);
  lnl_checkOptions(L, 3, r.fname, opts, v);
  s.rcond = rcondOption(L, &r, &v[0]);
  m = nl_arrayShape(a[0])[0];
  n = nl_arrayShape(a[0])[1];
  checkSides(L, &r, 1, a[1], a[0], m > n ? m : n, m < n
             ? "; B takes the solution, one row for every column of A"
             : "");
  if (n > m)
    n = m;
  s.out[0] = lnl_newArray(&call, NL_FLOAT64, 1, &n, 0);
  lnl_routineRun(&call, &r, &s);
  lua_pushinteger(L, (lua_Integer)s.rank);
  return 2 + pushInfo(L, &s);
}

/* ---- QR decomposition --------------------------------------------------- */

static int doGeqrf(nl_Array *const a[], lnl_Scalars *s) {
  return be_geqrf(a[0], s->out[0], s->lowMemory, &s->k);
}

static int doOrgqr(nl_Array *const a[], lnl_Scalars *s) {
  return be_orgqr(a[0], a[1], s->lowMemory, &s->k);
}

/***
QR decomposition `A = Q R`, `Q` with orthonormal columns, `R` upper
triangular.
`A` takes `R` in the upper triangle with the diagonal: `A:triu()` is `R`, or
its rows 1 to `n` if `A` has more rows than columns. Below the diagonal and in
`tau` stand the reflectors that make up `Q`; `orgqr` (`ungqr` for complex128)
turns them into the matrix. The diagonal of `R` can have negative elements.
`info` is always 0. NaN and infinity in `A` give NaN in the results.
LAPACK: `dgeqrf`, `zgeqrf` · NumPy: `np.linalg.qr(a, mode="raw")` (returns the
transposed matrix), `scipy.linalg.lapack.dgeqrf` · Fortran:
`call geqrf(a, tau, info)`
@function geqrf
@param A a matrix (`numlu.array`), overwritten
@return `tau`, a new array with the dtype of `A`, as long as its shorter side
@treturn integer `info`
@raise an `error()` for a dtype other than float64 and complex128 and an `A`
that does not lie in memory as LAPACK needs it or is read-only
@usage local lapack = numlu.lapack
local A = numlu.array{{3, 3}, {4, 4}, {0, 2}}
local tau, info = lapack.geqrf(A)
local R = A({1, 2}, ":"):triu()
lapack.orgqr(A, tau)                     -- A is Q now
-- the signs of a column of Q and its row of R belong together
print(A:abs())
--> numlu.array<float64>(3, 2)
-->   0.6  0.0
-->   0.8  0.0
-->   0.0  1.0
print(R:abs())
--> numlu.array<float64>(2, 2)
-->   5.0  5.0
-->   0.0  2.0
*/
static int l_geqrf(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.geqrf", LNL_BOTH, NULL, 1, {{"A", LNL_MATRIX, 1, NULL}},
    doGeqrf
  };
  lnl_Call call;
  const nl_Array *a[LNL_MAXARRAYS];
  const int64_t *n;
  lnl_Scalars s;
  int64_t k;
  lnl_routineArrays(L, &call, &r, a);
  lnl_nothingAfter(L, r.fname, 1, "the matrix");
  n = nl_arrayShape(a[0]);
  k = n[0] < n[1] ? n[0] : n[1];
  s.out[0] = lnl_newArray(&call, a[0]->dtype, 1, &k, 0);
  lnl_routineRun(&call, &r, &s);
  return 1 + pushInfo(L, &s);
}

/* orgqr and ungqr: the same but for the dtype */
static int columnsOfQ(lua_State *L, const lnl_Routine *r) {
  lnl_Call call;
  const nl_Array *a[LNL_MAXARRAYS];
  lnl_Scalars s;
  const int64_t *n;
  int64_t k;
  lnl_routineArrays(L, &call, r, a);
  lnl_nothingAfter(L, r->fname, 2, "the reflectors and tau");
  n = nl_arrayShape(a[0]);
  k = nl_arrayShape(a[1])[0];
  if (n[0] < n[1])
    lnl_error(L, r->fname, "argument 1 (A) must not have more columns than "
              "rows, got shape %s; Q has %I columns: pass A(\":\", {1, %I})",
              lnl_pushShape(L, 2, n), (LUAI_UACINT)n[0], (LUAI_UACINT)n[0]);
  if (k > n[1])
    lnl_error(L, r->fname, "A (%s) takes at most %I element%s in argument 2 "
              "(tau), got %I", lnl_pushShape(L, 2, n), (LUAI_UACINT)n[1],
              n[1] == 1 ? "" : "s", (LUAI_UACINT)k);
  lnl_routineRun(&call, r, &s);
  return pushInfo(L, &s);
}

/***
The matrix `Q` of a QR decomposition from the reflectors of `geqrf`.
For float64; the routine for complex128 is `ungqr`. `A`, an `m x n` matrix
with `m >= n`, takes the first `n` columns of `Q`, which are orthonormal.

To get `Q` as `geqrf` leaves it, call it with the same `A` and `tau`. If `A`
has more columns than rows, `Q` is square and its reflectors are in the
first `m` columns: pass `A(":", {1, m})`. For all `m` columns of `Q` of a
matrix with more rows than columns, copy `A` into the first columns of an
`m x m` matrix and pass that; the content of its other columns does not
matter.

`info` is always 0.
LAPACK: `dorgqr` · NumPy: `np.linalg.qr(a)` computes `Q` at once,
`scipy.linalg.lapack.dorgqr` · Fortran: `call orgqr(a, tau, info)`
@function orgqr
@param A the matrix from `geqrf` (`numlu.array`), float64, overwritten
@param tau the array from `geqrf`, or its first elements; at most `n`
@treturn integer `info`
@raise an `error()` for an `A` with more columns than rows, a `tau` that is
too long, a dtype other than float64, an array that does not lie in memory as
LAPACK needs it, and an `A` that is read-only or shares memory with `tau`
@usage local lapack = numlu.lapack
local A = numlu.array{{3}, {0}, {4}}
local tau = lapack.geqrf(A)
-- all three columns of Q
local Q = numlu.zeros(3, 3)
Q(":", {1, 1}):assign(A)
print(lapack.orgqr(Q, tau))              --> 0
print(Q:abs())
--> numlu.array<float64>(3, 3)
-->   0.6  0.0  0.8
-->   0.0  1.0  0.0
-->   0.8  0.0  0.6
*/
static int l_orgqr(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.orgqr", LNL_REAL, "numlu.lapack.ungqr", 2,
    {{"A", LNL_MATRIX, 1, NULL}, {"tau", LNL_TAU, 0, NULL}}, doOrgqr
  };
  return columnsOfQ(L, &r);
}

/***
The matrix `Q` of a QR decomposition from the reflectors of `geqrf`.
For complex128, otherwise like `orgqr`.
LAPACK: `zungqr` · NumPy: `np.linalg.qr(a)` computes `Q` at once,
`scipy.linalg.lapack.zungqr` · Fortran: `call ungqr(a, tau, info)`
@function ungqr
@param A the matrix from `geqrf` (`numlu.array`), complex128, overwritten
@param tau the array from `geqrf`, or its first elements; at most as many as
`A` has columns
@treturn integer `info`, always 0
@raise an `error()` for an `A` with more columns than rows, a `tau` that is
too long, a dtype other than complex128, an array that does not lie in memory
as LAPACK needs it, and an `A` that is read-only or shares memory with `tau`
@usage local i = numlu.complex.cmplx(0, 1)
local A = numlu.array{{3 * i}, {4}}
local tau = numlu.lapack.geqrf(A)
numlu.lapack.ungqr(A, tau)
print(A:abs())
--> numlu.array<float64>(2, 1)
-->   0.6
-->   0.8
*/
static int l_ungqr(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.ungqr", LNL_CPLX, "numlu.lapack.orgqr", 2,
    {{"A", LNL_MATRIX, 1, NULL}, {"tau", LNL_TAU, 0, NULL}}, doOrgqr
  };
  return columnsOfQ(L, &r);
}

/* ---- Norms -------------------------------------------------------------- */

static int doLange(nl_Array *const a[], lnl_Scalars *s) {
  return be_lange(s->norm, a[0], s->lowMemory, &s->d);
}

/* The letter at argument 2 */
static int checkNorm(lua_State *L, const lnl_Routine *r) {
  static const char letters[] = "M1IF";
  const char *got;
  size_t len;
  if (lua_isnone(L, 2))
    got = "no value";
  else if (lua_type(L, 2) != LUA_TSTRING)       /* the number 1 neither */
    got = lnl_pushWhatIs(L, 2);
  else {
    const char *s = lua_tolstring(L, 2, &len);
    int k;
    for (k = 0; len == 1 && letters[k] != '\0'; k++)
      if (s[0] == letters[k])
        return letters[k];
    got = lua_pushfstring(L, "'%s'", lnl_pushShown(L, s, len));
  }
  return lnl_error(L, r->fname, "argument 2 (norm) must be 'M', '1', 'I' or "
                   "'F', got %s", got);
}

/***
Norm of a matrix, one of four by a letter:

- `"M"`: the largest `|A(i, j)|`
- `"1"`: the largest column sum of `|A(i, j)|`, the 1-norm
- `"I"`: the largest row sum of `|A(i, j)|`, the infinity norm
- `"F"`: the square root of the sum of `|A(i, j)|^2`, the Frobenius norm

`|A(i, j)|` is the magnitude of complex elements too. A NaN in the matrix
gives NaN, an empty matrix 0. `lange` changes nothing and has no `info`.
LAPACK: `dlange`, `zlange` · NumPy: `np.linalg.norm(a, 1)`, `np.inf` or
`"fro"` in place of 1, `np.abs(a).max()` · Fortran: `lange(a, norm)`
@function lange
@param A a matrix (`numlu.array`)
@tparam string norm the letter, a string: `"1"`, not the number 1
@treturn number the norm
@raise an `error()` for another `norm`, a dtype other than float64 and
complex128 and an `A` that does not lie in memory as LAPACK needs it
@usage local A = numlu.array{{1, -7}, {-3, 4}}
for _, norm in ipairs{"M", "1", "I"} do
   print(norm, numlu.lapack.lange(A, norm))
end
--> M  7.0
--> 1  11.0
--> I  8.0
*/
static int l_lange(lua_State *L) {
  static const lnl_Routine r = {
    "numlu.lapack.lange", LNL_BOTH, NULL, 1, {{"A", LNL_MATRIX, 0, NULL}},
    doLange
  };
  lnl_Call call;
  const nl_Array *a[LNL_MAXARRAYS];
  lnl_Scalars s;
  lnl_routineArrays(L, &call, &r, a);
  lnl_nothingAfter(L, r.fname, 2, "the matrix and the norm");
  s.norm = checkNorm(L, &r);
  lnl_routineRun(&call, &r, &s);
  lua_pushnumber(L, s.d);
  return 1;
}

/* ---- The submodule ------------------------------------------------------ */

const luaL_Reg lnl_lapackFuncs[] = {
  {"geev", l_geev},
  {"gelsd", l_gelsd},
  {"geqrf", l_geqrf},
  {"gesdd", l_gesdd},
  {"gesv", l_gesv},
  {"getrf", l_getrf},
  {"getri", l_getri},
  {"getrs", l_getrs},
  {"heevd", l_heevd},
  {"lange", l_lange},
  {"orgqr", l_orgqr},
  {"potrf", l_potrf},
  {"potrs", l_potrs},
  {"syevd", l_syevd},
  {"trtrs", l_trtrs},
  {"ungqr", l_ungqr},
  {NULL, NULL}
};

static NL_NOINLINE int openLapack(lua_State *L) {
  return lnl_openSub(L, "lapack");
}

NL_EXPORT int luaopen_numlu_lapack(lua_State *L) {
  return openLapack(L);
}
