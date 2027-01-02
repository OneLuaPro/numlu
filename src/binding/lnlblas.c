/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlblas.c - the submodule numlu.blas: gemm, gemv, ger, geru, gerc, dot,
** dotu, dotc, axpy, copy, scal, nrm2, asum, iamax (task blas-routines;
** design sections 4, 5 and 10, #31, #58, #59, #93, #115, #158, #167, #197,
** #223, #225, #291, #292; G59, G121, G122)
**
** A routine is a Routine, the table of its array arguments, and a function
** compute that makes the one call of beblas.h. The arrays are the
** arguments 1 to n of the Lua function. Every call runs in this order:
**
**   arrays()   the arrays: dtypes, number of axes, layout (by the helpers
**              of beblas.h, so the check and the call cannot differ), the
**              written one writable and apart from the others
**   the function itself: options, scalars, the lengths that have to fit
**   run()      holds the arrays, computes, gives them up again
**
** Nothing is converted or copied: an array that does not fit is an error
** that says what to do. NaN and infinity are not looked for.
*/

/***
numlu.blas: thin, almost 1:1 mapping of the BLAS routines.

Loaded with `require "numlu"` (field `numlu.blas`) or
`require "numlu.blas"`; both give the same table.

The functions are for those who know BLAS and want its routines on memory
of their own: they write into an argument, make no array and convert
nothing. The matrix product as a method, with a new array as its result, is
the task of `numlu.linalg`.

**Names and arguments** are those of the Fortran 95 interface of BLAS: one
name for float64 and complex128 (`gemm` is `dgemm` or `zgemm`), lengths,
increments and leading dimensions come from the arrays. The arrays stand
first; the optional scalars and `trans` are fields of the options table:
`blas.gemm(A, B, C, {alpha = 2, transa = "T"})`. A scalar is a Lua number,
for complex128 arrays also an lcomplex value.

**Arrays:** all arrays of a call have the same dtype, float64 or
complex128. A vector is a 1-D array with any step, a row of a matrix
(`A(2, ":")`) or a reversed view too. A matrix is a 2-D array whose columns
lie in memory as Fortran wants them: a whole matrix, a range of columns, a
block such as `A({2, 5}, {3, 4})`. A transposed view or rows with a step are
an error; take the option `trans` or `A:copy()`.

**The written array** must be writable and share no memory with the other
arrays. Different rows, columns and blocks of one matrix are fine, also if
they interleave in memory; the arrays that are only read may overlap.

NaN and infinity are not looked for and not reported. An empty array is no
error.
@module numlu.blas
*/

#include "lnlmodule.h"

#include <stdint.h>

#include "beblas.h"
#include "lnlarray.h"
#include "lnlcall.h"
#include "lnlcomplex.h"
#include "lnloptions.h"
#include "nldtype.h"
#include "nliter.h"
#include "nlstatus.h"

/* ---- Routines ----------------------------------------------------------- */

#define MAXARRAYS 3

/* The dtypes of a routine */
#define BOTH 0                    /* float64 and complex128 */
#define REAL 1                    /* float64 */
#define CPLX 2                    /* complex128 */

/* An array argument */
typedef struct Arg {
  const char *name;               /* "A", as in the reference */
  int ndim;                       /* 1 a vector, 2 a matrix */
  int written;
  const char *trans;              /* the option that transposes it, or
                                     NULL */
} Arg;

/* The scalars of a call and what a routine returns */
typedef struct Scalars {
  int opA, opB;                   /* BE_NOTRANS ... */
  nl_Complex alpha, beta;         /* alpha also the a of axpy and scal */
  int isReal;                     /* scal: a was a Lua number */
  nl_Complex z;                   /* results */
  double d;
  int64_t k;
} Scalars;

typedef struct Routine {
  const char *fname;              /* "numlu.blas.gemm" */
  int dtypes;
  const char *other;              /* REAL, CPLX: the routine for the other
                                     dtype */
  int n;                          /* the number of arrays */
  Arg args[MAXARRAYS];
  int (*compute)(nl_Array *const a[], Scalars *s);
} Routine;

/* ---- Checks of the arrays ----------------------------------------------- */

static void checkDtype(lua_State *L, const Routine *r, int k,
                       const nl_Array *const a[]) {
  const nl_DType *d = nl_dtype(a[k]->dtype), *first = nl_dtype(a[0]->dtype);
  const Arg *arg = &r->args[k];
  if (d->code != NL_FLOAT64 && d->code != NL_COMPLEX128)
    lnl_error(L, r->fname, "argument %d (%s) has dtype %s; BLAS computes in "
              "float64 and complex128, and nothing is converted: use "
              "%s:astype(\"%s\")", k + 1, arg->name, d->name, arg->name,
              d->kind == NL_KIND_COMPLEX ? "complex128" : "float64");
  if (r->dtypes != BOTH
      && (d->code == NL_COMPLEX128) != (r->dtypes == CPLX) && k == 0)
    lnl_error(L, r->fname, "argument 1 (%s) is %s; this routine is for %s, "
              "use %s", arg->name, d->name,
              r->dtypes == CPLX ? "complex128" : "float64", r->other);
  if (d != first) {
    /* a converted copy of a written array would take the result */
    if (!arg->written && d->code == NL_FLOAT64)
      lnl_error(L, r->fname, "argument %d (%s) must be %s like argument 1 "
                "(%s), got %s; use %s:astype(\"%s\")", k + 1, arg->name,
                first->name, r->args[0].name, d->name, arg->name,
                first->name);
    lnl_error(L, r->fname, "argument %d (%s) must be %s like argument 1 "
              "(%s), got %s", k + 1, arg->name, first->name,
              r->args[0].name, d->name);
  }
}

/* Whether the matrix a would fit if its axes were exchanged: the transposed
   view of a matrix that fits */
static int isTransposed(const nl_Array *a) {
  const int64_t *n = nl_arrayShape(a), *s = nl_arrayStrides(a);
  const int64_t es = (int64_t)nl_dtype(a->dtype)->size;
  return s[1] == es && (n[0] == 1 || s[0] / es >= n[1]);
}

static void checkLayout(lua_State *L, const Routine *r, int k,
                        const nl_Array *a) {
  const Arg *arg = &r->args[k];
  const char *why;
  be_Matrix m;
  be_Vector v;
  const int st = arg->ndim == 2 ? be_matrix(a, &m, &why)
    : r->n == 1 ? be_blasOne(a, &v, &why) : be_blasTwo(a, &v, &why);
  if (st == NL_OK)
    return;
  if (st == NL_ESHAPE) {
    const char *shape = lnl_pushShape(L, a->ndim, nl_arrayShape(a));
    if (arg->ndim == 1 && a->ndim == 2)
      lnl_error(L, r->fname, "argument %d (%s): %s, got shape %s; %s(\":\", "
                "k) is a column, %s(k, \":\") a row", k + 1, arg->name, why,
                shape, arg->name, arg->name);
    if (arg->ndim == 2 && a->ndim == 1)
      lnl_error(L, r->fname, "argument %d (%s): %s, got shape %s; "
                "%s:expand(2) is a matrix with one column, %s:expand(1) one "
                "with one row", k + 1, arg->name, why, shape, arg->name,
                arg->name);
    lnl_error(L, r->fname, "argument %d (%s): %s, got shape %s", k + 1,
              arg->name, why, shape);
  }
  if (arg->written)
    lnl_error(L, r->fname, "argument %d (%s): %s; compute into a copy, T = "
              "%s:copy(), and write it back with %s:assign(T)", k + 1,
              arg->name, why, arg->name, arg->name);
  if (arg->trans != NULL && isTransposed(a))
    lnl_error(L, r->fname, "argument %d (%s): %s; for a transposed view "
              "pass the matrix itself with {%s = \"T\"}, or use %s:copy()",
              k + 1, arg->name, why, arg->trans, arg->name);
  lnl_error(L, r->fname, "argument %d (%s): %s; use %s:copy()", k + 1,
            arg->name, why, arg->name);
}

/* Begins the call and checks its arrays, whose headers are in a afterwards:
   borrowed from the arguments, only for the checks */
static void arrays(lua_State *L, lnl_Call *call, const Routine *r,
                   const nl_Array *a[]) {
  int k, w;
  lnl_callBegin(L, call, r->fname);
  for (k = 0; k < r->n; k++)
    a[k] = lnl_checkArray(L, k + 1, r->fname);
  for (k = 0; k < r->n; k++)
    checkDtype(L, r, k, a);
  for (k = 0; k < r->n; k++) {
    const char *name = r->args[k].name;
    if (r->args[k].written && nl_arrayReadOnly(a[k]))
      lnl_error(L, r->fname, "argument %d (%s) is read-only; %s:copy() gives "
                "an array that can be written", k + 1, name, name);
    checkLayout(L, r, k, a[k]);
  }
  for (w = 0; w < r->n; w++) {
    const char *name = r->args[w].name;
    if (!r->args[w].written)
      continue;
    for (k = 0; k < r->n; k++)
      if (k != w && nl_iterOverlap(a[w], a[k]) != NL_OVERLAP_NO)
        lnl_error(L, r->fname, "argument %d (%s) is written and shares "
                  "memory with argument %d (%s); use %s:copy()", w + 1, name,
                  k + 1, r->args[k].name, r->args[k].name);
  }
}

/* Holds the arrays, computes and gives them up again. Nothing in between
   raises an error or allocates through Lua (G31). */
static void run(lnl_Call *call, const Routine *r, Scalars *s) {
  static const int args[MAXARRAYS] = {1, 2, 3};
  nl_ArrayStore held1, held2, held3;
  nl_Array *const ops[MAXARRAYS] = {&held1.a, &held2.a, &held3.a};
  int st;
  lnl_callHold(call, r->n, args, ops);
  st = r->compute(ops, s);
  lnl_callDrop(call);
  if (st != NL_OK)                              /* never: all is checked */
    lnl_error(call->L, r->fname, "the backend refused the arguments (status "
              "%d)", st);
}

/* ---- Options and scalars ------------------------------------------------ */

#define SCALAR (LNL_OPT_NUMBER | LNL_OPT_COMPLEX)

static const char *const transNames[] = {"N", "T", "C", NULL};
static const int transOps[] = {BE_NOTRANS, BE_TRANS, BE_CONJTRANS};

static int transOption(const lnl_OptValue *v) {
  return v->type == 0 ? BE_NOTRANS : transOps[v->i];
}

/* The scalar option name, or the value none if it is not given; a is an
   array of the call */
static nl_Complex scalarOption(lua_State *L, const Routine *r,
                               const lnl_OptValue *v, const char *name,
                               double none, const nl_Array *a) {
  if (v->type == 0)
    return nl_complex(none, 0.0);
  if (v->type == LNL_OPT_NUMBER)
    return nl_complex(v->n, 0.0);
  if (a->dtype != NL_COMPLEX128)
    lnl_error(L, r->fname, "option '%s' is a complex value, but the arrays "
              "are float64", name);
  return v->z;
}

/* ---- Lengths ------------------------------------------------------------ */

/* Pushes "3x4", the shape of op(a) */
static const char *opShape(lua_State *L, const nl_Array *a, int op) {
  const int64_t *n = nl_arrayShape(a);
  int64_t t[2];
  t[0] = op == BE_NOTRANS ? n[0] : n[1];
  t[1] = op == BE_NOTRANS ? n[1] : n[0];
  return lnl_pushShape(L, 2, t);
}

/* Pushes "A (3x4)", or "the transpose of A (4x3)" */
static const char *opText(lua_State *L, const char *name, const nl_Array *a,
                          int op) {
  return lua_pushfstring(L, "%s%s (%s)",
                         op == BE_NOTRANS ? "" : "the transpose of ", name,
                         opShape(L, a, op));
}

/* The vector v at argument k must have n elements, for the matrix m */
static void checkLength(lua_State *L, const Routine *r, int k,
                        const nl_Array *v, int64_t n, const char *mname,
                        const nl_Array *m, int op) {
  const int64_t got = nl_arrayShape(v)[0];
  if (got != n)
    lnl_error(L, r->fname, "%s needs %I elements in argument %d (%s), got %I",
              opText(L, mname, m, op), (LUAI_UACINT)n, k + 1,
              r->args[k].name, (LUAI_UACINT)got);
}

/* ---- Matrix times matrix ------------------------------------------------ */

static int doGemm(nl_Array *const a[], Scalars *s) {
  return be_gemm(s->opA, s->opB, s->alpha, a[0], a[1], s->beta, a[2]);
}

/***
Matrix product: `C := alpha op(A) op(B) + beta C`.
`op(A)` is `A`, its transpose or its conjugate transpose, as `transa` says;
`op(B)` likewise. With `beta` 0, the default, the old elements of `C` are
not read, so a NaN in them does no harm.
NumPy: `np.matmul(a, b, out=c)`, `scipy.linalg.blas.dgemm` · Fortran:
`call gemm(a, b, c, transa, transb, alpha, beta)`
@function gemm
@param A a matrix (`numlu.array`)
@param B a matrix
@param C the matrix that takes the result
@tparam[opt] table opts `alpha` (default 1) and `beta` (default 0): a number,
for complex128 also an lcomplex value; `transa` and `transb`: `"N"`
(default), `"T"` for the transpose or `"C"` for the conjugate transpose
@raise an `error()` for shapes that do not fit, different dtypes, a matrix
that does not lie in memory as BLAS needs it, and a `C` that is read-only or
shares memory with `A` or `B`
@usage local blas = numlu.blas
local A = numlu.array{{1, 2}, {3, 4}}
local B = numlu.array{{1, 0}, {1, 1}}
local C = numlu.zeros(2, 2)
blas.gemm(A, B, C)
print(C)
--> numlu.array<float64>(2, 2)
-->   3.0  2.0
-->   7.0  4.0
blas.gemm(A, A, C, {transa = "T", alpha = -1, beta = 1})
print(C)
--> numlu.array<float64>(2, 2)
-->   -7.0  -12.0
-->   -7.0  -16.0
*/
static int l_gemm(lua_State *L) {
  static const Routine r = {
    "numlu.blas.gemm", BOTH, NULL, 3,
    {{"A", 2, 0, "transa"}, {"B", 2, 0, "transb"}, {"C", 2, 1, NULL}},
    doGemm
  };
  static const lnl_Option opts[] = {
    {"alpha", SCALAR, NULL},
    {"beta", SCALAR, NULL},
    {"transa", LNL_OPT_STRING, transNames},
    {"transb", LNL_OPT_STRING, transNames},
    {NULL, 0, NULL}
  };
  lnl_Call call;
  lnl_OptValue v[4];
  const nl_Array *a[MAXARRAYS];
  const int64_t *na, *nb, *nc;
  Scalars s;
  int ta, tb;
  arrays(L, &call, &r, a);
  lnl_checkOptions(L, 4, r.fname, opts, v);
  s.alpha = scalarOption(L, &r, &v[0], "alpha", 1.0, a[0]);
  s.beta = scalarOption(L, &r, &v[1], "beta", 0.0, a[0]);
  s.opA = transOption(&v[2]);
  s.opB = transOption(&v[3]);
  ta = s.opA != BE_NOTRANS;
  tb = s.opB != BE_NOTRANS;
  na = nl_arrayShape(a[0]);
  nb = nl_arrayShape(a[1]);
  nc = nl_arrayShape(a[2]);
  if (na[1 - ta] != nb[tb])
    return lnl_error(L, r.fname, "%s has %I columns, but %s has %I rows",
                     opText(L, "A", a[0], s.opA), (LUAI_UACINT)na[1 - ta],
                     opText(L, "B", a[1], s.opB), (LUAI_UACINT)nb[tb]);
  if (nc[0] != na[ta] || nc[1] != nb[1 - tb]) {
    int64_t want[2];
    want[0] = na[ta];
    want[1] = nb[1 - tb];
    return lnl_error(L, r.fname, "the product has shape %s, argument 3 (C) "
                     "has shape %s", lnl_pushShape(L, 2, want),
                     lnl_pushShape(L, 2, nc));
  }
  run(&call, &r, &s);
  return 0;
}

/* ---- Matrix times vector ------------------------------------------------ */

static int doGemv(nl_Array *const a[], Scalars *s) {
  return be_gemv(s->opA, s->alpha, a[0], a[1], s->beta, a[2]);
}

/***
Product of a matrix and a vector: `y := alpha op(A) x + beta y`.
`op(A)` is `A`, its transpose or its conjugate transpose, as `trans` says.
With `beta` 0, the default, the old elements of `y` are not read. If `A` has
no elements, `y` becomes `beta y`, as in `gemm`; BLAS itself leaves `y`
unchanged then.
NumPy: `np.matmul(a, x, out=y)`, `scipy.linalg.blas.dgemv` · Fortran:
`call gemv(a, x, y, alpha, beta, trans)`
@function gemv
@param A a matrix (`numlu.array`)
@param x a vector, as long as `op(A)` has columns
@param y the vector that takes the result, as long as `op(A)` has rows
@tparam[opt] table opts `alpha` (default 1) and `beta` (default 0): a number,
for complex128 also an lcomplex value; `trans`: `"N"` (default), `"T"` for
the transpose or `"C"` for the conjugate transpose
@raise an `error()` for lengths that do not fit, different dtypes, a matrix
that does not lie in memory as BLAS needs it, and a `y` that is read-only or
shares memory with `A` or `x`
@usage local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
local y = numlu.zeros(2)
numlu.blas.gemv(A, numlu.ones(3), y)
print(y[1], y[2])              --> 6.0  15.0
local z = numlu.zeros(3)
numlu.blas.gemv(A, y, z, {trans = "T"})
print(z[1], z[2], z[3])        --> 66.0  87.0  108.0
*/
static int l_gemv(lua_State *L) {
  static const Routine r = {
    "numlu.blas.gemv", BOTH, NULL, 3,
    {{"A", 2, 0, "trans"}, {"x", 1, 0, NULL}, {"y", 1, 1, NULL}}, doGemv
  };
  static const lnl_Option opts[] = {
    {"alpha", SCALAR, NULL},
    {"beta", SCALAR, NULL},
    {"trans", LNL_OPT_STRING, transNames},
    {NULL, 0, NULL}
  };
  lnl_Call call;
  lnl_OptValue v[3];
  const nl_Array *a[MAXARRAYS];
  const int64_t *n;
  Scalars s;
  int t;
  arrays(L, &call, &r, a);
  lnl_checkOptions(L, 4, r.fname, opts, v);
  s.alpha = scalarOption(L, &r, &v[0], "alpha", 1.0, a[0]);
  s.beta = scalarOption(L, &r, &v[1], "beta", 0.0, a[0]);
  s.opA = transOption(&v[2]);
  t = s.opA != BE_NOTRANS;
  n = nl_arrayShape(a[0]);
  checkLength(L, &r, 1, a[1], n[1 - t], "A", a[0], s.opA);
  checkLength(L, &r, 2, a[2], n[t], "A", a[0], s.opA);
  run(&call, &r, &s);
  return 0;
}

/* ---- Rank-1 update ------------------------------------------------------ */

static int doGeru(nl_Array *const a[], Scalars *s) {
  return be_ger(0, s->alpha, a[1], a[2], a[0]);
}

static int doGerc(nl_Array *const a[], Scalars *s) {
  return be_ger(1, s->alpha, a[1], a[2], a[0]);
}

static int update(lua_State *L, const Routine *r) {
  static const lnl_Option opts[] = {
    {"alpha", SCALAR, NULL},
    {NULL, 0, NULL}
  };
  lnl_Call call;
  lnl_OptValue v[1];
  const nl_Array *a[MAXARRAYS];
  Scalars s;
  arrays(L, &call, r, a);
  lnl_checkOptions(L, 4, r->fname, opts, v);
  s.alpha = scalarOption(L, r, &v[0], "alpha", 1.0, a[0]);
  checkLength(L, r, 1, a[1], nl_arrayShape(a[0])[0], "A", a[0], BE_NOTRANS);
  checkLength(L, r, 2, a[2], nl_arrayShape(a[0])[1], "A", a[0], BE_NOTRANS);
  run(&call, r, &s);
  return 0;
}

/***
Rank-1 update of a float64 matrix: `A(i, j) := A(i, j) + alpha x(i) y(j)`.
The vectors may be a column and a row of the same matrix, as long as they
lie outside the block that is updated. For complex128 there are `geru` and
`gerc`.
NumPy: `a += alpha * np.outer(x, y)`, `scipy.linalg.blas.dger` · Fortran:
`call ger(a, x, y, alpha)`
@function ger
@param A the matrix that is updated (`numlu.array`)
@param x a vector, as long as `A` has rows
@param y a vector, as long as `A` has columns
@tparam[opt] table opts `alpha`: a number (default 1)
@raise an `error()` for lengths that do not fit, a dtype other than float64, a
matrix that does not lie in memory as BLAS needs it, and an `A` that is
read-only or shares memory with `x` or `y`
@usage -- the LU decomposition without pivoting, in place
local A = numlu.array{{2, 1, 1}, {4, 3, 3}, {8, 7, 9}}
local n = A:size(1)
for k = 1, n - 1 do
   numlu.blas.scal(A({k + 1, n}, k), 1 / A(k, k))
   numlu.blas.ger(A({k + 1, n}, {k + 1, n}), A({k + 1, n}, k),
                  A(k, {k + 1, n}), {alpha = -1})
end
print(A)
--> numlu.array<float64>(3, 3)
-->   2.0  1.0  1.0
-->   2.0  1.0  1.0
-->   4.0  3.0  2.0
*/
static int l_ger(lua_State *L) {
  static const Routine r = {
    "numlu.blas.ger", REAL, "numlu.blas.geru or numlu.blas.gerc", 3,
    {{"A", 2, 1, NULL}, {"x", 1, 0, NULL}, {"y", 1, 0, NULL}}, doGeru
  };
  return update(L, &r);
}

/***
Rank-1 update of a complex128 matrix, without conjugation:
`A(i, j) := A(i, j) + alpha x(i) y(j)`.
As `ger` in everything else; `gerc` takes the conjugate of `y`.
NumPy: `a += alpha * np.outer(x, y)`, `scipy.linalg.blas.zgeru` · Fortran:
`call geru(a, x, y, alpha)`
@function geru
@param A the matrix that is updated (`numlu.array`)
@param x a vector, as long as `A` has rows
@param y a vector, as long as `A` has columns
@tparam[opt] table opts `alpha`: a number or an lcomplex value (default 1)
@raise an `error()` as for `ger`, and for a dtype other than complex128
@usage local i = numlu.complex.cmplx(0, 1)
local A = numlu.zeros(1, 1, {dtype = "complex128"})
local x, y = numlu.array{i}, numlu.array{i}
numlu.blas.geru(A, x, y)       -- i * i
print(A[1]:real(), A[1]:imag()) --> -1.0  0.0
*/
static int l_geru(lua_State *L) {
  static const Routine r = {
    "numlu.blas.geru", CPLX, "numlu.blas.ger", 3,
    {{"A", 2, 1, NULL}, {"x", 1, 0, NULL}, {"y", 1, 0, NULL}}, doGeru
  };
  return update(L, &r);
}

/***
Rank-1 update of a complex128 matrix with the conjugate of `y`:
`A(i, j) := A(i, j) + alpha x(i) conj(y(j))`.
As `ger` in everything else; `geru` does not conjugate.
NumPy: `a += alpha * np.outer(x, y.conj())`, `scipy.linalg.blas.zgerc` ·
Fortran: `call gerc(a, x, y, alpha)`
@function gerc
@param A the matrix that is updated (`numlu.array`)
@param x a vector, as long as `A` has rows
@param y a vector, as long as `A` has columns
@tparam[opt] table opts `alpha`: a number or an lcomplex value (default 1)
@raise an `error()` as for `ger`, and for a dtype other than complex128
@usage local i = numlu.complex.cmplx(0, 1)
local A = numlu.zeros(1, 1, {dtype = "complex128"})
local x, y = numlu.array{i}, numlu.array{i}
numlu.blas.gerc(A, x, y)       -- i * -i
print(A[1]:real(), A[1]:imag()) --> 1.0  0.0
*/
static int l_gerc(lua_State *L) {
  static const Routine r = {
    "numlu.blas.gerc", CPLX, "numlu.blas.ger", 3,
    {{"A", 2, 1, NULL}, {"x", 1, 0, NULL}, {"y", 1, 0, NULL}}, doGerc
  };
  return update(L, &r);
}

/* ---- Two vectors -------------------------------------------------------- */

static int doDotu(nl_Array *const a[], Scalars *s) {
  return be_dot(0, a[0], a[1], &s->z);
}

static int doDotc(nl_Array *const a[], Scalars *s) {
  return be_dot(1, a[0], a[1], &s->z);
}

static int doAxpy(nl_Array *const a[], Scalars *s) {
  return be_axpy(s->alpha, a[0], a[1]);
}

static int doCopy(nl_Array *const a[], Scalars *s) {
  (void)s;
  return be_copy(a[0], a[1]);
}

static void sameLength(lua_State *L, const Routine *r,
                       const nl_Array *const a[]) {
  const int64_t x = nl_arrayShape(a[0])[0], y = nl_arrayShape(a[1])[0];
  if (x != y)
    lnl_error(L, r->fname, "x has %I elements, y has %I", (LUAI_UACINT)x,
              (LUAI_UACINT)y);
}

/* dot, dotu, dotc */
static int product(lua_State *L, const Routine *r) {
  lnl_Call call;
  const nl_Array *a[MAXARRAYS];
  Scalars s;
  arrays(L, &call, r, a);
  lnl_nothingAfter(L, r->fname, 2, "the two vectors");
  sameLength(L, r, a);
  run(&call, r, &s);
  if (r->dtypes == REAL)
    lua_pushnumber(L, s.z.re);
  else
    lnl_pushComplex(L, s.z);
  return 1;
}

/***
Dot product of two float64 vectors: the sum of `x(i) y(i)`.
0 for empty vectors. For complex128 there are `dotu` and `dotc`.
NumPy: `np.dot(x, y)` · Fortran: `dot(x, y)`, `dot_product(x, y)`
@function dot
@param x a vector (`numlu.array`)
@param y a vector of the same length; it may be `x` itself
@treturn number the dot product
@raise an `error()` for different lengths and a dtype other than float64
@usage local x = numlu.array{1, 2, 3}
print(numlu.blas.dot(x, x))           --> 14.0
print(numlu.blas.dot(x, x:flip()))    --> 10.0
*/
static int l_dot(lua_State *L) {
  static const Routine r = {
    "numlu.blas.dot", REAL, "numlu.blas.dotu or numlu.blas.dotc", 2,
    {{"x", 1, 0, NULL}, {"y", 1, 0, NULL}}, doDotu
  };
  return product(L, &r);
}

/***
Dot product of two complex128 vectors without conjugation: the sum of
`x(i) y(i)`.
0 for empty vectors. `dotc` takes the conjugate of `x`.
NumPy: `np.dot(x, y)` · Fortran: `dotu(x, y)`
@function dotu
@param x a vector (`numlu.array`)
@param y a vector of the same length; it may be `x` itself
@return the dot product, an lcomplex value
@raise an `error()` for different lengths and a dtype other than complex128
@usage local x = numlu.array{numlu.complex.cmplx(3, 4)}
local z = numlu.blas.dotu(x, x)
print(z:real(), z:imag())      --> -7.0  24.0
*/
static int l_dotu(lua_State *L) {
  static const Routine r = {
    "numlu.blas.dotu", CPLX, "numlu.blas.dot", 2,
    {{"x", 1, 0, NULL}, {"y", 1, 0, NULL}}, doDotu
  };
  return product(L, &r);
}

/***
Dot product of two complex128 vectors with the conjugate of the first: the
sum of `conj(x(i)) y(i)`.
0 for empty vectors. `dotu` does not conjugate.
NumPy: `np.vdot(x, y)` · Fortran: `dotc(x, y)`, `dot_product(x, y)`
@function dotc
@param x a vector (`numlu.array`), whose conjugate is taken
@param y a vector of the same length; it may be `x` itself
@return the dot product, an lcomplex value
@raise an `error()` for different lengths and a dtype other than complex128
@usage local x = numlu.array{numlu.complex.cmplx(3, 4)}
local z = numlu.blas.dotc(x, x)
print(z:real(), z:imag())      --> 25.0  0.0
*/
static int l_dotc(lua_State *L) {
  static const Routine r = {
    "numlu.blas.dotc", CPLX, "numlu.blas.dot", 2,
    {{"x", 1, 0, NULL}, {"y", 1, 0, NULL}}, doDotc
  };
  return product(L, &r);
}

/***
Adds a multiple of a vector to another: `y := a x + y`.
NumPy: `y += a * x`, `scipy.linalg.blas.daxpy` · Fortran:
`call axpy(x, y, a)`
@function axpy
@param x a vector (`numlu.array`)
@param y the vector of the same length that takes the result
@tparam[opt] table opts `a`: a number, for complex128 also an lcomplex value
(default 1)
@raise an `error()` for different lengths or dtypes and a `y` that is
read-only or shares memory with `x`
@usage local A = numlu.array{{2, 1}, {4, 5}}
numlu.blas.axpy(A(1, ":"), A(2, ":"), {a = -2}) -- row 2 minus 2 * row 1
print(A(2, 1), A(2, 2))        --> 0.0  3.0
*/
static int l_axpy(lua_State *L) {
  static const Routine r = {
    "numlu.blas.axpy", BOTH, NULL, 2,
    {{"x", 1, 0, NULL}, {"y", 1, 1, NULL}}, doAxpy
  };
  static const lnl_Option opts[] = {
    {"a", SCALAR, NULL},
    {NULL, 0, NULL}
  };
  lnl_Call call;
  lnl_OptValue v[1];
  const nl_Array *a[MAXARRAYS];
  Scalars s;
  arrays(L, &call, &r, a);
  lnl_checkOptions(L, 3, r.fname, opts, v);
  s.alpha = scalarOption(L, &r, &v[0], "a", 1.0, a[0]);
  sameLength(L, &r, a);
  run(&call, &r, &s);
  return 0;
}

/***
Copies the elements of a vector into another: `y := x`.
This writes into `y`, which exists already; `numlu.copy` makes a new array,
and `A:assign(B)` writes arrays of any shape.
NumPy: `y[:] = x`, `scipy.linalg.blas.dcopy` · Fortran: `call copy(x, y)`
@function copy
@param x a vector (`numlu.array`)
@param y the vector of the same length that takes the elements
@raise an `error()` for different lengths or dtypes and a `y` that is
read-only or shares memory with `x`
@usage local x, y = numlu.array{1, 2, 3}, numlu.zeros(3)
numlu.blas.copy(x, y:flip())   -- backwards
print(y[1], y[2], y[3])        --> 3.0  2.0  1.0
*/
static int l_copy(lua_State *L) {
  static const Routine r = {
    "numlu.blas.copy", BOTH, NULL, 2,
    {{"x", 1, 0, NULL}, {"y", 1, 1, NULL}}, doCopy
  };
  lnl_Call call;
  const nl_Array *a[MAXARRAYS];
  Scalars s;
  arrays(L, &call, &r, a);
  lnl_nothingAfter(L, r.fname, 2, "the two vectors");
  sameLength(L, &r, a);
  run(&call, &r, &s);
  return 0;
}

/* ---- One vector --------------------------------------------------------- */

static int doScal(nl_Array *const a[], Scalars *s) {
  return be_scal(s->alpha, s->isReal, a[0]);
}

static int doNrm2(nl_Array *const a[], Scalars *s) {
  return be_nrm2(a[0], &s->d);
}

static int doAsum(nl_Array *const a[], Scalars *s) {
  return be_asum(a[0], &s->d);
}

static int doIamax(nl_Array *const a[], Scalars *s) {
  return be_iamax(a[0], &s->k);
}

/***
Multiplies a vector by a number: `x := a x`.
The factor is required and no option. A Lua number multiplies the real and
the imaginary parts of a complex128 vector on their own (`zdscal`), an
lcomplex value is a complex product (`zscal`).
NumPy: `x *= a`, `scipy.linalg.blas.dscal` · Fortran: `call scal(x, a)`
@function scal
@param x the vector that is multiplied (`numlu.array`)
@param a the factor, a number, for complex128 also an lcomplex value
@raise an `error()` for a dtype other than float64 and complex128 and an `x`
that is read-only
@usage local A = numlu.ones(2, 3)
numlu.blas.scal(A(2, ":"), 10) -- a row of A
print(A(1, 1), A(2, 1))        --> 1.0  10.0
*/
static int l_scal(lua_State *L) {
  static const Routine r = {
    "numlu.blas.scal", BOTH, NULL, 1, {{"x", 1, 1, NULL}}, doScal
  };
  lnl_Call call;
  const nl_Array *a[MAXARRAYS];
  Scalars s;
  arrays(L, &call, &r, a);
  lnl_nothingAfter(L, r.fname, 2, "the vector and the factor");
  s.isReal = lua_type(L, 2) == LUA_TNUMBER;     /* never a string */
  if (s.isReal)
    s.alpha = nl_complex((double)lua_tonumber(L, 2), 0.0);
  else if (!lnl_toComplex(L, 2, &s.alpha))
    return luaL_typeerror(L, 2, "number or complex value");
  else if (a[0]->dtype != NL_COMPLEX128)
    return lnl_error(L, r.fname, "the factor is a complex value, but the "
                     "array is float64");
  run(&call, &r, &s);
  return 0;
}

/***
Euclidean norm of a vector: the square root of the sum of `|x(i)|^2`.
Computed without overflow in between, so `nrm2` of `{1e200, 1e200}` is
right. 0 for an empty vector.
NumPy: `np.linalg.norm(x)` · Fortran: `nrm2(x)`, `norm2(x)`
@function nrm2
@param x a vector (`numlu.array`)
@treturn number the norm, real for complex128 too
@raise an `error()` for a dtype other than float64 and complex128
@usage print(numlu.blas.nrm2(numlu.array{3, 4})) --> 5.0
*/
static int l_nrm2(lua_State *L) {
  static const Routine r = {
    "numlu.blas.nrm2", BOTH, NULL, 1, {{"x", 1, 0, NULL}}, doNrm2
  };
  lnl_Call call;
  const nl_Array *a[MAXARRAYS];
  Scalars s;
  arrays(L, &call, &r, a);
  lnl_nothingAfter(L, r.fname, 1, "the vector");
  run(&call, &r, &s);
  lua_pushnumber(L, s.d);
  return 1;
}

/***
Sum of the magnitudes of a vector: the sum of `|x(i)|`.
For complex128 BLAS adds `|re| + |im|` of every element, which is not the
magnitude: the sum of those is `x:abs():sum()`. 0 for an empty vector.
NumPy: `np.abs(x).sum()` for real `x`, `scipy.linalg.blas.dasum` · Fortran:
`asum(x)`
@function asum
@param x a vector (`numlu.array`)
@treturn number the sum, real for complex128 too
@raise an `error()` for a dtype other than float64 and complex128
@usage print(numlu.blas.asum(numlu.array{1, -2, 3})) --> 6.0
local z = numlu.array{numlu.complex.cmplx(3, 4)}
print(numlu.blas.asum(z), z:abs():sum())      --> 7.0  5.0
*/
static int l_asum(lua_State *L) {
  static const Routine r = {
    "numlu.blas.asum", BOTH, NULL, 1, {{"x", 1, 0, NULL}}, doAsum
  };
  lnl_Call call;
  const nl_Array *a[MAXARRAYS];
  Scalars s;
  arrays(L, &call, &r, a);
  lnl_nothingAfter(L, r.fname, 1, "the vector");
  run(&call, &r, &s);
  lua_pushnumber(L, s.d);
  return 1;
}

/***
Index of the element with the largest magnitude.
The index counts from 1, as in Fortran (CBLAS counts from 0); it is 0 for an
empty vector. For complex128 the magnitude is `|re| + |im|`, as in `asum`.
Of equal magnitudes the first one counts, in a view with a negative step the
last one. With a NaN in `x` the index has no meaning; `numlu.maxloc` looks
for NaN.
NumPy: `np.argmax(np.abs(x)) + 1` for real `x` · Fortran: `iamax(x)`
@function iamax
@param x a vector (`numlu.array`)
@treturn integer the index, 0 for an empty vector
@raise an `error()` for a dtype other than float64 and complex128
@usage local A = numlu.array{{1, 2}, {-5, 3}, {4, 9}}
print(numlu.blas.iamax(A(":", 1)))   --> 2
*/
static int l_iamax(lua_State *L) {
  static const Routine r = {
    "numlu.blas.iamax", BOTH, NULL, 1, {{"x", 1, 0, NULL}}, doIamax
  };
  lnl_Call call;
  const nl_Array *a[MAXARRAYS];
  Scalars s;
  arrays(L, &call, &r, a);
  lnl_nothingAfter(L, r.fname, 1, "the vector");
  run(&call, &r, &s);
  lua_pushinteger(L, (lua_Integer)s.k);
  return 1;
}

/* ---- The submodule ------------------------------------------------------ */

const luaL_Reg lnl_blasFuncs[] = {
  {"asum", l_asum},
  {"axpy", l_axpy},
  {"copy", l_copy},
  {"dot", l_dot},
  {"dotc", l_dotc},
  {"dotu", l_dotu},
  {"gemm", l_gemm},
  {"gemv", l_gemv},
  {"ger", l_ger},
  {"gerc", l_gerc},
  {"geru", l_geru},
  {"iamax", l_iamax},
  {"nrm2", l_nrm2},
  {"scal", l_scal},
  {NULL, NULL}
};

static NL_NOINLINE int openBlas(lua_State *L) {
  return lnl_openSub(L, "blas");
}

NL_EXPORT int luaopen_numlu_blas(lua_State *L) {
  return openBlas(L);
}
