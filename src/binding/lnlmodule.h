/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlmodule.h - the module table of numlu and its submodules (task
** bind-module; design sections 4, 6 and 8, #25, #58, #97, #143, #159,
** #219, #223, #233, #246, #247, #252; G59, G76)
**
** numlu.dll holds the core and every C submodule (numlu.linalg,
** numlu.blas, numlu.lapack, numlu.fft, numlu.random, numlu.stats,
** numlu.io, numlu.signal). luaopen_numlu (lnlmodule.c) runs the
** process-wide step once per process, loads and checks lcomplex in every
** state (lnlcomplex.h, #247), stores the core table in
** package.loaded["numlu"] and then builds every submodule table at once
** into package.loaded["numlu.<sub>"] and the field numlu.<sub>.
** luaopen_numlu_<sub> (in the file of the submodule, lnl<sub>.c) opens the
** core with luaL_requiref, which does nothing if it is loaded, and
** returns the table the core built (#223). Every luaopen_* is a thin
** wrapper around a static NL_NOINLINE function (G59).
**
** The tables are strict: reading a field that does not exist and adding
** a new field raise an error with a hint where one is known (design
** section 8).
*/

#ifndef LNLMODULE_H
#define LNLMODULE_H

#include "nlport.h"

#include "lua.h"
#include "lauxlib.h"

/* The name of the metatable of the arrays in the registry
   (luaL_newmetatable, luaL_testudata), also its __name; the same table
   is the field numlu.__array_mt, through which lanes finds it (design
   section 6) */
#define LNL_ARRAY_MT "numlu.array"

/* The functions of the core that live in a file of their own, the list
   ended by {NULL, NULL}; luaopen_numlu puts them into the core table
   after coreFuncs of lnlmodule.c: lnl_createFuncs in lnlcreate.c (array,
   zeros, ones, full, eye, diag, seq, linspace; #252), lnl_compareFuncs in
   lnlcompare.c (allclose, equal, isclose, which are methods of the arrays
   too; #260), lnl_viewFuncs in lnlviews.c (diagonal, expand, flip, imag,
   permute, readonly, real, reshape, split, squeeze, transpose, methods
   too; #262), lnl_copyFuncs in lnlcopy.c (adjoint, astype, copy,
   iscontiguous, isfortran, ravel, totable, tril, triu, methods too; #263,
   #264), lnl_joinFuncs in lnljoin.c (concat, stack, no methods: they take
   a list; #264), lnl_elemFuncs in lnlelem.c (the elementwise functions,
   methods too; declared in lnlelem.h, #272), lnl_selectFuncs there (where,
   no method; #276), lnl_reduceFuncs in lnlreduce.c (the reductions and the
   cumulative functions, methods too; #277, #278, #281), lnl_sortFuncs in
   lnlsort.c (argsort, diff, searchsorted, sort, unique, methods too; #283),
   lnl_indexFuncs in lnlselect.c (nonzero, pack, put, take, methods too;
   #284), lnl_printFuncs in lnlprint.c (printoptions; #265), then
   lnl_callFuncs in lnlcall.c (config, gcoptions, memstats; declared in
   lnlcall.h, #253, #288) */
extern const luaL_Reg lnl_createFuncs[];
extern const luaL_Reg lnl_compareFuncs[];
extern const luaL_Reg lnl_viewFuncs[];
extern const luaL_Reg lnl_copyFuncs[];
extern const luaL_Reg lnl_joinFuncs[];
extern const luaL_Reg lnl_reduceFuncs[];
extern const luaL_Reg lnl_sortFuncs[];
extern const luaL_Reg lnl_indexFuncs[];
extern const luaL_Reg lnl_printFuncs[];

/* The functions of the submodules, each list in the file of its
   submodule, ended by {NULL, NULL}; luaopen_numlu puts them into the
   submodule tables */
extern const luaL_Reg lnl_linalgFuncs[];

/* Those of numlu.linalg that are methods of the arrays too: det, inv,
   matmul, norm, solve, trace (#301) */
extern const luaL_Reg lnl_linalgMethods[];

extern const luaL_Reg lnl_blasFuncs[];
extern const luaL_Reg lnl_lapackFuncs[];
extern const luaL_Reg lnl_fftFuncs[];
extern const luaL_Reg lnl_randomFuncs[];
extern const luaL_Reg lnl_statsFuncs[];
extern const luaL_Reg lnl_ioFuncs[];
extern const luaL_Reg lnl_signalFuncs[];

/* The body of luaopen_numlu_<sub>: opens the core in L if it is not
   loaded (luaL_requiref, which raises the error of a failed
   process-wide step) and pushes the table numlu.<sub> the core built.
   field is the name of the submodule ("linalg"). Raises if
   package.loaded["numlu"] holds a table that is not numlu's. Returns
   1. */
int lnl_openSub(lua_State *L, const char *field);

/* The exported functions, the only symbols of numlu.dll (G34) */
NL_EXPORT int luaopen_numlu(lua_State *L);
NL_EXPORT int luaopen_numlu_linalg(lua_State *L);
NL_EXPORT int luaopen_numlu_blas(lua_State *L);
NL_EXPORT int luaopen_numlu_lapack(lua_State *L);
NL_EXPORT int luaopen_numlu_fft(lua_State *L);
NL_EXPORT int luaopen_numlu_random(lua_State *L);
NL_EXPORT int luaopen_numlu_stats(lua_State *L);
NL_EXPORT int luaopen_numlu_io(lua_State *L);
NL_EXPORT int luaopen_numlu_signal(lua_State *L);

#endif /* LNLMODULE_H */
