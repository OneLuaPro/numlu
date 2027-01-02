/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlarray.h - the Lua userdata of the arrays, their element access and
** fields, views, the checks of two operands, and Lua values as elements
** (tasks api-create, bind-gc, bind-lanes, api-index, api-linear,
** api-compare, api-write, api-join, api-print, ops-map and linalg-norms;
** design sections 5 to 9, #17, #64, #92, #98, #164, #192, #196, #200,
** #202, #205, #217, #222, #252, #253, #254, #258, #259, #260, #261, #264,
** #265, #285, #301; G82, G83, G84, G88, G89, G90, G91, G94, G95, G115,
** G131)
**
** An array is a full userdata of exactly NL_ARRAY_SIZE(ndim) bytes that
** holds its nl_Array header (nlarray.h), without user values, with the
** metatable LNL_ARRAY_MT (lnlmodule.h). lnl_newArray makes one on a
** buffer of its own, lnl_newView one on the buffer of another,
** lnl_newForeign one on the memory of another module (C API); nothing
** else creates the userdata or sets the metatable, except lanes, which
** makes the clone in another state and fills it through __lanesclone
** (lnllanes.h). The metatable has __gc and __close (both give up the
** reference: the header goes to the state "no buffer", as after
** A:free()), __index (A[k] in column order, the fields shape, dtype,
** ndim and the methods, which live in the metatable under their names:
** free, size, the writing methods assign, fill and set (lnlwrite.c), and
** those that are functions of numlu too: allclose, equal, isclose, the
** functions of views (lnlviews.c), adjoint, astype, copy, iscontiguous,
** isfortran, ravel, totable, tril and triu (lnlcopy.c), take, put, pack and
** nonzero (lnlselect.c), det, inv, matmul, norm, solve and trace of
** numlu.linalg (lnllinalg.c), from later tasks the others),
** __newindex (A[k] = v; every other assignment is an error), __pairs (k
** and A[k] in column order), __call (A(...), lnlindex.h), __lanesclone,
** __len (#A, the number of elements), __tostring (print(A), lnlprint.c)
** and the operators (lnl_operators, lnlops.c). Element access, size and
** fields take no reference to the buffer and allocate nothing while they
** hold the data pointer: they read the element or the shape into C
** variables first, and A[k] = v converts the value without a call that
** could run a finalizer (design section 6); on a received array they first
** charge it and run the threshold test once (lnl_exemptArray).
**
** A Lua value becomes an element of a dtype only through lnl_toElement
** (the writing rule of design section 7) and an element becomes a Lua
** value only through lnl_pushElement, or text through lnl_readElement
** (lnlprint.c); all convert with the generated
** kernels nl_kernConvert (nlkernel.h), so the ranges of the dtypes and
** the conversions are those of the kernels.
*/

#ifndef LNLARRAY_H
#define LNLARRAY_H

#include "nlport.h"

#include <stdint.h>

#include "lua.h"

#include "lnlcall.h"
#include "nlarray.h"
#include "nlcomplex.h"
#include "nlfinite.h"
#include "nlkernel.h"

/* One element of any dtype, aligned for every dtype; the bytes of the
   element are at the start (u.bytes) */
typedef union lnl_Element {
  unsigned char bytes[16];
  uint8_t b;                      /* bool: 0 or 1 */
  int64_t i;                      /* int64, as Lua reads integers */
  double d;                       /* float64 */
  nl_Complex z;                   /* complex128 */
} lnl_Element;

/* What lnl_toElement found (design section 7, the writing rule) */
#define LNL_ELEM_OK       0       /* converted */
#define LNL_ELEM_TYPE     1       /* not a number, Boolean or lcomplex
                                     value */
#define LNL_ELEM_BOOL     2       /* a Boolean into a dtype other than
                                     bool, or a number or complex value
                                     into bool */
#define LNL_ELEM_COMPLEX  3       /* a complex value into a real dtype */
#define LNL_ELEM_FRACTION 4       /* a float without an integer value
                                     (NaN and Inf too) into an integer
                                     dtype */
#define LNL_ELEM_RANGE    5       /* outside the range of an integer
                                     dtype */

/* Fills the metatable at index mt with __gc, __call, __close, __index,
   __lanesclone, __len, __newindex, __pairs and the methods (called by
   luaopen_numlu on the table of LNL_ARRAY_MT) */
void lnl_arrayMeta(lua_State *L, int mt);

/* What every use of an array without a buffer says of it: "the array "
   LNL_RELEASED */
#define LNL_RELEASED \
  "has been released (A:free(), <close> or its finalizer)"

/* Pushes a new array of dtype and shape, column-major on a buffer of its
   own; zero != 0 sets every element to 0 bytes, otherwise the elements
   are undefined and the caller writes all of them before Lua sees the
   array. ndim must be 1 ... NL_MAXDIM and every length >= 0 (the caller
   checked them). The buffer comes from nl_alloc with the low-memory
   callback of the call (an emergency collection, then one more try), and
   the new array is charged to the counter of the state with its buffer
   bytes plus LNL_ARRAY_CHARGE (lnlcall.h). Raises "numlu.<name>: shape
   2x3 of float64 needs more than 2^63 - 1 bytes" for an overflowing size
   and "numlu.<name>: not enough memory for an array of shape ..." if the
   buffer cannot be allocated, with the name of the call ("numlu.zeros").
   Must not be called while the call holds operands (lnl_callHold).
   Returns the header in the userdata (borrows shape). */
nl_Array *lnl_newArray(lnl_Call *call, int dtype, int32_t ndim,
                       const int64_t *shape, int zero);

/* Pushes a new view on the buffer of the array at argument arg: dtype,
   shape, strides (NULL: column-major) and offset, the byte offset of its
   first element from the start of the buffer (not from the first element
   of the array), as nl_arrayView takes them. flags is NL_ARRAY_READONLY
   or 0; a view of a read-only array is read-only too. The caller
   computed them from the header of the array, which stays readable when
   a finalizer releases the array, and from arguments it checked; the
   header is read again after the userdata of the view exists, with the
   error of lnl_checkArray for a released array (design section 6, #205).
   Charges LNL_ARRAY_CHARGE. Must not be called while the call holds
   operands. Returns the header in the userdata (borrows shape and
   strides). */
nl_Array *lnl_newView(lnl_Call *call, int arg, int64_t offset, int dtype,
                      int32_t ndim, const int64_t *shape,
                      const int64_t *strides, uint32_t flags);

/* Pushes a new array on the foreign memory f (nl_arrayFromForeign), charged
   to the counter of the state with the bytes that its elements span plus
   LNL_ARRAY_CHARGE (#108). f->ndim must be 1 ... NL_MAXDIM, f->dtype a
   dtype code and every length >= 0 (the caller checked them); f->shape and
   f->strides must be copies that no finalizer can free. Sets *taken to 1
   right before the core takes over the memory: if an error is raised with
   *taken 0, the caller still owns it and calls f->release; with 1 it has
   been released. Raises "numlu_CAPI.fromForeign: " and the reason of
   nl_arrayFromForeign, or Lua's memory error. Must not be called while
   the call holds operands. Returns the header in the userdata (borrows
   f). */
nl_Array *lnl_newForeign(lnl_Call *call, const nl_Foreign *f, int *taken);

/* The header if the value at idx is a numlu array (also one that has
   been released), else NULL; never raises */
nl_Array *lnl_testArray(lua_State *L, int idx);

/* Raises the error for a value at argument arg that is no array, the
   first two messages of lnl_checkArray below (the C API, which accepts a
   released array) */
int lnl_notArray(lua_State *L, int arg);

/* The header of the array at argument arg. Raises Lua's "bad argument
   #arg to 'f' (numlu.array expected, got number)", for a Lua table
   "(numlu.array expected, got a plain table; use numlu.array{...})",
   and "numlu.<name>: argument #arg is an array that has been released
   (A:free(), <close> or its finalizer)" for an array without a
   buffer ("the array has been released ..." with fname NULL, for A(...),
   whose array is argument 1; for a method, fname "A:assign", argument 1 is
   "the array" too and the others count from it, as Lua counts them in "bad
   argument": argument 2 is #1). Charges a received array to the state
   (lnl_callReceived). */
nl_Array *lnl_checkArray(lua_State *L, int arg, const char *fname);

/* Writes the elements of from into to with nl_kernConvert: a new array or
   a view of one, of the same shape, for a pair of dtypes that has a
   kernel (every pair but complex to a dtype that is not complex). The
   operand is held (lnl_callHold). A refused element is in ctx->bad
   afterwards, which the caller set to NULL (nlkernel.h; only the integer
   targets refuse any). Returns the status of nl_iterInit, which is NL_OK:
   memory of its own shares nothing, so no copy of the source is needed
   (borrows to and from). */
int lnl_convertInto(lnl_Call *call, const nl_Array *to,
                    const nl_Array *from, nl_ConvCtx *ctx);

/* Raises "numlu.<name>: a 2-D array is needed, got shape 3<hint>" unless a
   is a matrix: hint1 for a 1-D array, hintN for three or more axes, each
   beginning with "; " or empty (borrows a) */
void lnl_checkMatrix(lua_State *L, const char *fname, const nl_Array *a,
                     const char *hint1, const char *hintN);

/* Pushes what a function returns for data that LAPACK must not get: nil and
   the text of nl_finiteMessage, without the name of the function (design
   section 10; borrows name, NULL or the argument's, and bad). Returns 2. */
int lnl_pushNotFinite(lua_State *L, const char *name,
                      const nl_NotFinite *bad);

/* The dtype two array operands are combined in (nl_dtypePromote). Raises
   "numlu.<name>: <where>dtypes int16 and float64 cannot be combined: a storage
   type meets only its own dtype; convert int16 with
   A:astype("float64")" for a pair that design section 7 refuses (#179)
   ("convert both with ..." for two storage types), so that the caller
   never meets a NULL entry of a kernel table. where names the two for a
   list ("t[1] and t[3]: "), otherwise it is "" (borrows a and b). */
int lnl_checkPromote(lua_State *L, const char *fname, const char *where,
                     const nl_Array *a, const nl_Array *b);

/* The shape of an elementwise result over the arrays in[0 ... n-1], n 1
   to 3, by nl_iterBroadcastShape (design section 9, strict): writes *ndim
   and the lengths (room for NL_MAXDIM). Raises, for the first two that do
   not fit, "numlu.<name>: shapes 3x4
   and 5x4 not broadcastable", "numlu.<name>: ndim 2 and 1 differ; use
   v:expand(1) for a row or v:expand(2) for a column" or, for other
   numbers of axes, "... ndim 3 and 1 differ (shapes 2x3x4 and 4);
   A:expand(k) adds an axis of length 1" (borrows in). */
void lnl_checkBroadcast(lua_State *L, const char *fname, int n,
                        const nl_Array *const in[], int32_t *ndim,
                        int64_t *shape);

/* The dtype of an array that is written into another one (assign; later in
   place and {out}): the same dtype, or same_kind without a storage type
   (nl_dtypeSameKind, design section 7, #179). Raises "A:assign: dtype
   float64 does not go into int64; convert B with B:astype("int64")",
   "... dtype int16 does not go into float64: a storage type meets only
   its own dtype; convert B with ..." or "... dtype complex128 does not go
   into float64; use B:real() or B:abs()", with name for the source; after
   it the entry of nl_kernConvert from b to a exists and refuses no element
   (borrows a, the target, and b, the source). */
void lnl_checkSameKind(lua_State *L, const char *fname, const nl_Array *a,
                       const nl_Array *b, const char *name);

/* The shape of a source that is stretched over a target (design section
   9; the target itself is never stretched): the same ndim, and on every
   axis the length of the target or 1. Raises "A:assign: shape 5x4 does
   not fit into 3x4" or, for another number of axes, the message of
   lnl_checkBroadcast (borrows a, the target, and b, the source). */
void lnl_checkStretch(lua_State *L, const char *fname, const nl_Array *a,
                      const nl_Array *b);

/* A mask for the elements of a: a bool array of exactly the shape of a,
   without stretching (design section 8, #149). Raises "numlu.<name>:
   <what> has dtype int64, it must be bool; M:ne(0) gives a bool array" or
   "... <what> has shape 3, the array has shape 3x4; they must be the same"
   (borrows mask and a). */
void lnl_checkMask(lua_State *L, const char *fname, const char *what,
                   const nl_Array *mask, const nl_Array *a);

/* Pushes the mask of the option mask in the options table at argument opts,
   which lnl_checkOptions has checked (LNL_OPT_ARRAY), and returns its
   place on the stack, which lnl_callHold takes as an argument. Raises
   "numlu.<name>: option 'mask' ..." for a released array and by
   lnl_checkMask. lnl_callHold charges a received array (borrows a). */
int lnl_optionMask(lua_State *L, const char *fname, int opts,
                   const nl_Array *a);

/* If a must not be written, raises "the array is read-only; A:copy()
   gives one that can be written", with fname ("A:set: ") in front if it
   is given (G89). Every function that writes into an array of the script
   calls it before the first write. */
void lnl_checkWritable(lua_State *L, const char *fname, const nl_Array *a);

/* The metamethods of the operators in lnlops.c, from __add to __unm, ended by
   {NULL, NULL}; lnl_arrayMeta puts them into the metatable */
extern const luaL_Reg lnl_operators[];

/* The methods assign, fill and set in lnlwrite.c, ended by {NULL, NULL};
   lnl_arrayMeta puts them into the metatable */
extern const luaL_Reg lnl_writeMethods[];

/* The header of argument 1 of a metamethod or an exempt access: an array
   with a buffer, else an error without a function name ("the array has
   been released ..."). The metatable is reachable through
   numlu.__array_mt, so a script can call a metamethod with anything. */
nl_Array *lnl_selfArray(lua_State *L);

/* The start of an exempt access (A[k], A[k] = v, A(i, j), A:set(i, j, v),
   #A, a step of pairs(A), A:size(k), the fields) to the array a of
   lnl_selfArray: an array received from another lane and not charged yet
   is charged now, and the threshold test runs once, as at the start of
   every other
   function; the header is then checked again, because the collection may
   have run a finalizer that released the array (design section 6, #202,
   #254). Returns a. */
nl_Array *lnl_exemptArray(lua_State *L, nl_Array *a);

/* The kind of the Lua value at idx as an element: NL_KIND_BOOL for a
   Boolean, NL_KIND_INT for a Lua integer, NL_KIND_FLOAT for a Lua float,
   NL_KIND_COMPLEX for an lcomplex value, -1 for anything else (a string
   too, which Lua would convert); never raises */
int lnl_valueKind(lua_State *L, int idx);

/* Converts the Lua value at idx into an element of dtype at dst by the
   writing rule of design section 7: a Boolean only into bool and bool
   only from a Boolean; a Lua integer into every other dtype (float32 and
   float64 rounded, integer dtypes checked against their range); a Lua
   float into the floating-point and complex dtypes (float32 rounded,
   beyond its range +-Inf as in NumPy) and into an integer dtype only if
   it has an integer value in its range; an lcomplex value only into the
   complex dtypes. dst has room and alignment for one element of dtype
   (an lnl_Element has both, and so has every element of an array of
   dtype); it is written only for LNL_ELEM_OK. Returns LNL_ELEM_*. Never
   raises and never runs a finalizer, so dst may be an element of an array
   without a reference to its buffer (A[k] = v). */
int lnl_toElement(lua_State *L, int idx, int dtype, void *dst);

/* Raises the error for the code of lnl_toElement: "numlu.<name>: <what>
   is a Boolean, which a float64 array cannot hold", "... is 2.5, which
   has no integer representation for int64", "... is 300, outside the
   range of uint8", "... is a string; elements are numbers, Booleans or
   complex values". what names the value ("t[2][3]", "the value"); idx
   is the value. Never returns. */
int lnl_elementError(lua_State *L, const char *fname, int code, int idx,
                     int dtype, const char *what);

/* Pushes what the value at idx is, for a message: "a Boolean", "a
   string", "nil", "a table", "a numlu array", "a complex value", "a
   FILE*" ...; returns it */
const char *lnl_pushWhatIs(lua_State *L, int idx);

/* Reads the element of dtype at p into *e, in the widest dtype of its
   kind: bool into e->b, the integer dtypes into e->i, float32 and float64
   into e->d, complex64 and complex128 into e->z. Returns the kind
   (NL_KIND_*). Never raises (borrows p). */
int lnl_readElement(int dtype, const char *p, lnl_Element *e);

/* The metamethod __tostring in lnlprint.c: pushes the array at argument 1
   as text by the settings of numlu.printoptions, "numlu.array (released)"
   for a released one */
int lnl_arrayToString(lua_State *L);

/* Pushes the element of dtype at p as a Lua value: bool as a Boolean,
   the integer dtypes as Lua integers, float32 and float64 as Lua floats,
   complex64 and complex128 as lcomplex values (through lnl_pushComplex).
   The element is read into a C variable before anything is pushed, so p
   may become invalid during the push (borrows p). */
void lnl_pushElement(lua_State *L, int dtype, const char *p);

#endif /* LNLARRAY_H */
