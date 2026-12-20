/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlarray.h - the Lua userdata of the arrays, their element access and
** fields, and Lua values as elements (task api-create; design sections
** 5 to 8, #17, #64, #98, #164, #192, #196, #200, #217, #222, #252; G82)
**
** An array is a full userdata of exactly NL_ARRAY_SIZE(ndim) bytes that
** holds its nl_Array header (nlarray.h), without user values, with the
** metatable LNL_ARRAY_MT (lnlmodule.h). lnl_newArray makes one; nothing
** else creates the userdata or sets the metatable. The metatable has
** __gc (gives up the reference: the header goes to the state "no
** buffer", as after A:free()), __index (A[k] in column order, the fields
** shape, dtype, ndim and, from later tasks, the methods, which live in
** the metatable under their names) and __len (#A, the number of
** elements). Element access and fields take no reference to the buffer
** and allocate nothing while they hold the data pointer: they read the
** element or the shape into C variables first (design section 6).
**
** A Lua value becomes an element of a dtype only through lnl_toElement
** (the writing rule of design section 7) and an element becomes a Lua
** value only through lnl_pushElement; both convert with the generated
** kernels nl_kernConvert (nlkernel.h), so the ranges of the dtypes and
** the conversions are those of the kernels.
*/

#ifndef LNLARRAY_H
#define LNLARRAY_H

#include "nlport.h"

#include <stdint.h>

#include "lua.h"

#include "nlarray.h"
#include "nlcomplex.h"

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

/* Fills the metatable at index mt with __gc, __index and __len (called
   by luaopen_numlu on the table of LNL_ARRAY_MT) */
void lnl_arrayMeta(lua_State *L, int mt);

/* Pushes a new array of dtype and shape, column-major on a buffer of its
   own; zero != 0 sets every element to 0 bytes, otherwise the elements
   are undefined and the caller writes all of them before Lua sees the
   array. ndim must be 1 ... NL_MAXDIM and every length >= 0 (the caller
   checked them). Raises "numlu.<name>: shape 2x3 of float64 needs more
   than 2^63 - 1 bytes" for an overflowing size and "numlu.<name>: not
   enough memory for an array of shape ..." if the buffer cannot be
   allocated; fname is the name for the message ("numlu.zeros"). Returns
   the header in the userdata (borrows shape). */
nl_Array *lnl_newArray(lua_State *L, const char *fname, int dtype,
                       int32_t ndim, const int64_t *shape, int zero);

/* The header if the value at idx is a numlu array (also one that has
   been released), else NULL; never raises */
nl_Array *lnl_testArray(lua_State *L, int idx);

/* The header of the array at argument arg. Raises Lua's "bad argument
   #arg to 'f' (numlu.array expected, got number)", for a Lua table
   "(numlu.array expected, got a plain table; use numlu.array{...})",
   and "numlu.<name>: argument #arg is an array that has been released
   (A:free(), <close> or its finalizer)" for an array without a
   buffer. */
nl_Array *lnl_checkArray(lua_State *L, int arg, const char *fname);

/* An operand of a core call (design section 6, rule (1)): a copy of the
   header of the array at argument arg with a reference of its own, in
   *store. Call it after the result and every buffer of the call exist
   (it reads the Lua header again, which a finalizer may have released
   meanwhile, and raises the error of lnl_checkArray then); between it
   and lnl_dropOperand only the core call runs, no Lua API call that can
   raise (G31). Returns &store->a. bind-gc turns this into the shared
   helper of every binding function. */
nl_Array *lnl_holdOperand(lua_State *L, int arg, const char *fname,
                          nl_ArrayStore *store);

/* Gives up the reference of lnl_holdOperand */
void lnl_dropOperand(nl_ArrayStore *store);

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
   raises. */
int lnl_toElement(lua_State *L, int idx, int dtype, void *dst);

/* Raises the error for the code of lnl_toElement: "numlu.<name>: <what>
   is a Boolean, which a float64 array cannot hold", "... is 2.5, which
   has no integer representation for int64", "... is 300, outside the
   range of uint8", "... is a string; elements are numbers, Booleans or
   complex values". what names the value ("t[2][3]", "the value"); idx
   is the value. Never returns. */
int lnl_elementError(lua_State *L, const char *fname, int code, int idx,
                     int dtype, const char *what);

/* Pushes the element of dtype at p as a Lua value: bool as a Boolean,
   the integer dtypes as Lua integers, float32 and float64 as Lua floats,
   complex64 and complex128 as lcomplex values (through lnl_pushComplex).
   The element is read into a C variable before anything is pushed, so p
   may become invalid during the push (borrows p). */
void lnl_pushElement(lua_State *L, int dtype, const char *p);

#endif /* LNLARRAY_H */
