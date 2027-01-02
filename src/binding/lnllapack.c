/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnllapack.c - the submodule numlu.lapack: gesv, getrf, getrs, getri,
** potrf, potrs, trtrs, lange (task lapack-solve; design sections 4, 5, 10
** and 13, #31, #58, #59, #93, #113, #157, #167, #223, #291, #293; G59,
** G121, G122, G123)
**
** A routine is an lnl_Routine (lnlroutine.h), the table of its array
** arguments, with a function that makes the one call of belapack.h. The
** function returns the arrays that LAPACK writes into arguments of their
** own (ipiv), then info, as LAPACK gave it. Nothing is converted or copied,
** and NaN and infinity are not looked for.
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
the call. The arrays stand first, the letters `uplo`, `trans` and `diag` are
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
`error()` before anything is computed.

NaN and infinity are not looked for: `getrf` and `gesv` can return `info = 0`
and NaN in the results, and `potrf` calls such a matrix not positive
definite. An empty matrix is no error.
@module numlu.lapack
*/

#include "lnlmodule.h"

#include <stdint.h>

#include "belapack.h"
#include "lnlarray.h"
#include "lnlcall.h"
#include "lnloptions.h"
#include "lnlroutine.h"
#include "nldtype.h"
#include "nlstatus.h"

/* ---- Options ------------------------------------------------------------ */

static const char *const uploNames[] = {"U", "L", NULL};
static const char *const diagNames[] = {"N", "U", NULL};

static int uploOption(const lnl_OptValue *v) {
  return v->type != 0 && v->i == 1 ? BE_LOWER : BE_UPPER;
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

/* The right-hand sides b at argument k must have as many rows as the square
   matrix a */
static void checkRows(lua_State *L, const lnl_Routine *r, int k,
                      const nl_Array *b, const nl_Array *a) {
  const int64_t n = checkSquare(L, r, a), got = nl_arrayShape(b)[0];
  if (got != n)
    lnl_error(L, r->fname, "A (%s) needs %I %s in argument %d (%s), got %I",
              lnl_pushShape(L, 2, nl_arrayShape(a)), (LUAI_UACINT)n,
              b->ndim == 1 ? "elements" : "rows", k + 1, r->args[k].name,
              (LUAI_UACINT)got);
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
  s->ipiv = lnl_newArray(call, NL_INT64, 1, &n, 0);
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
  return be_gesv(a[0], s->ipiv, a[1], &s->k);
}

static int doGetrf(nl_Array *const a[], lnl_Scalars *s) {
  return be_getrf(a[0], s->ipiv, &s->k);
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
  {"gesv", l_gesv},
  {"getrf", l_getrf},
  {"getri", l_getri},
  {"getrs", l_getrs},
  {"lange", l_lange},
  {"potrf", l_potrf},
  {"potrs", l_potrs},
  {"trtrs", l_trtrs},
  {NULL, NULL}
};

static NL_NOINLINE int openLapack(lua_State *L) {
  return lnl_openSub(L, "lapack");
}

NL_EXPORT int luaopen_numlu_lapack(lua_State *L) {
  return openLapack(L);
}
