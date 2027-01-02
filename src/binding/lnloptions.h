/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnloptions.h - options tables, dtype names, shapes, axis numbers and the
** form of usage errors (tasks bind-options and api-views; design sections
** 8, 11 and 13, #25, #63, #151, #200, #216, #217, #222, #251, #262; G19,
** G21, G81)
**
** Every binding function that takes an options table checks it with
** lnl_checkOptions against its allow list, which also checks the types
** of the values; a dtype name goes through lnl_checkDtype, an axis number
** through lnl_checkAxis (an existing axis) or lnl_checkPosition (a new
** axis, expand and stack), the axis of a function along one axis through
** lnl_oneAxis. A wrong type of an argument is Lua's own error
** (luaL_argerror, luaL_check*); every other usage error goes through
** lnl_error, which gives it the form "numlu.<name>: <text>" with the
** position of the calling Lua code. Numbers and shapes in messages are
** written by lnl_pushNumber and lnl_pushShape, never with %f; a name or
** string the script gave is shown with at most 64 bytes (then "...") and
** control bytes as \ddd.
*/

#ifndef LNLOPTIONS_H
#define LNLOPTIONS_H

#include "nlport.h"

#include <stddef.h>
#include <stdint.h>

#include "lua.h"

#include "nlcomplex.h"

/* ---- Usage errors -------------------------------------------------------
** fname is the name of the function as the reference writes it, with
** "numlu." in front ("numlu.zeros", "numlu.fft.fft"); a method uses the
** name of its function ("numlu.cumsum" for A:cumsum). */

/* Raises "<position>numlu.<name>: <text>": the position of the Lua code
   that called the binding function (luaL_where level 1), fname, ": " and
   fmt formatted as lua_pushfstring does (%s, %d, %I, %c, %p, %%; no %f,
   use lnl_pushNumber). fname NULL leaves out "numlu.<name>: ", for the
   element access and the fields of an array, which belong to no function
   ("index 0: indices count from 1", #252). Never returns; declared int
   for "return lnl_error(...)". */
int lnl_error(lua_State *L, const char *fname, const char *fmt, ...);

/* Raises "numlu.<name>: takes no argument besides the array; <hint>" if
   the function got more than its array at argument 1 (a single nil
   aside): an argument that NumPy's function of the name takes must not be
   ignored (G92) */
void lnl_noArguments(lua_State *L, const char *fname, const char *hint);

/* Raises "numlu.<name>: takes only <text>" for an argument after the one at
   last that is not nil: a function without an options table does not
   ignore one (G114, G122) */
void lnl_nothingAfter(lua_State *L, const char *fname, int last,
                      const char *text);

/* The integer at argument arg (an axis, a diagonal, a number of parts): a
   Lua number with an integer value, else Lua's own error; a string is
   refused too, which luaL_checkinteger alone would convert */
lua_Integer lnl_checkInteger(lua_State *L, int arg);

/* Pushes v as text in the shortest form that reads back exactly ("2.5",
   "0.1", "1e+300", "nan", "inf", "-inf"), independent of the locale, and
   returns it */
const char *lnl_pushNumber(lua_State *L, double v);

/* Pushes a name or string given by the script for a message, s[0 ...
   len-1]: at most 64 bytes and then "...", a control byte (a zero too,
   which %s would stop at) as \ddd; returns it */
const char *lnl_pushShown(lua_State *L, const char *s, size_t len);

/* Pushes the shape as text, the lengths joined by 'x' ("1x800", "2x3x4",
   "5" for 1-D), and returns it (borrows shape) */
const char *lnl_pushShape(lua_State *L, int ndim, const int64_t *shape);

/* Pushes the key of a table at idx for a message: "the key 'dtype'",
   "the key 4", "the key 2.5" or "a key of type boolean"; returns it */
const char *lnl_pushKey(lua_State *L, int idx);

/* If the table at the absolute index t has a key that is not one of the
   integers 1 ... n, pushes it and returns 1 (the first one lua_next
   meets; for a message), else 0. Reads the table raw, never raises. */
int lnl_strayKey(lua_State *L, int t, lua_Integer n);

/* ---- Options tables (design section 8, #25, #63, #151) ----------------
** An options table is a Lua table with string keys only; it may be empty.
** Its metatable is ignored: the table is read raw. */

/* The types an option accepts, ORed together */
#define LNL_OPT_BOOLEAN 0x01u     /* true or false */
#define LNL_OPT_INTEGER 0x02u     /* a Lua integer or a float with an
                                     integer value (2.0) */
#define LNL_OPT_NUMBER  0x04u     /* any Lua number, NaN and Inf too */
#define LNL_OPT_STRING  0x08u     /* a string, one of values if given */
#define LNL_OPT_DTYPE   0x10u     /* a dtype name (lnl_checkDtype); not
                                     together with LNL_OPT_STRING */
#define LNL_OPT_ARRAY   0x20u     /* a numlu array */
#define LNL_OPT_TABLE   0x40u     /* a Lua table (range = {lo, hi}) */
#define LNL_OPT_COMPLEX 0x80u     /* an lcomplex value; with
                                     LNL_OPT_NUMBER a scalar (alpha) */

/* One entry of an allow list; a list ends with an entry whose name is
   NULL. The order of the list is the order of the check and of
   "allowed: ..." in the message. */
typedef struct lnl_Option {
  const char *name;               /* "dtype" */
  unsigned types;                 /* LNL_OPT_DTYPE */
  const char *const *values;      /* LNL_OPT_STRING: the allowed strings,
                                     ended by NULL; NULL for any string */
} lnl_Option;

/* What lnl_checkOptions found for one entry of the allow list */
typedef struct lnl_OptValue {
  unsigned type;                  /* 0: not given; else the one
                                     LNL_OPT_* bit the value matched */
  int b;                          /* LNL_OPT_BOOLEAN */
  lua_Integer i;                  /* LNL_OPT_INTEGER; LNL_OPT_STRING with
                                     values: the index in values (from
                                     0); LNL_OPT_DTYPE: the dtype code */
  lua_Number n;                   /* LNL_OPT_NUMBER, LNL_OPT_INTEGER */
  const char *s;                  /* LNL_OPT_STRING, LNL_OPT_DTYPE:
                                     borrowed from the options table */
  size_t len;                     /* the length of s */
  nl_Complex z;                   /* LNL_OPT_COMPLEX */
} lnl_OptValue;

/* Returns 1 if the value at idx is a table whose keys are all strings
   (an empty table too), else 0; never raises. A constructor tells its
   shape table (integer keys) from its options table with it. */
int lnl_isOptions(lua_State *L, int idx);

/* Checks the options table at argument arg against the allow list opts
   and fills out[k] for opts[k] (out has one entry per entry of opts).
   An absent or nil argument gives no options. Raises, in this order:
   - not a table: "bad argument #arg to 'f' (options table expected, got
     number)" (luaL_typeerror);
   - a key that is a number: "bad argument #arg to 'f' (expected an array
     or an options table, got a plain table; use numlu.array{...})"
     (luaL_argerror), whatever other keys the table has;
   - another key that is not a string: "... (expected an array or an
     options table, got a table with a key of type boolean)";
   - an unknown name: "numlu.zeros: unknown option 'dtyp' (allowed:
     dtype)", the first unknown name in byte order, so that the message
     does not depend on the order of lua_next;
   - then for every entry of opts in order a value of the wrong type
     ("numlu.zeros: option 'dtype' must be a dtype name, got number"), an
     INTEGER option with a fraction ("... must be an integer, got 2.5"),
     a string not in values ("numlu.fft.fft: option 'norm' must be
     'backward', 'ortho' or 'forward', got 'orto'") or an unknown dtype
     (lnl_checkDtype).
   Ranges of values (rtol >= 0) are the caller's check. Returns the
   number of options given. Strings in out stay valid while the table
   stays on the stack unchanged; an ARRAY or TABLE value is pushed with
   lnl_pushOption. */
int lnl_checkOptions(lua_State *L, int arg, const char *fname,
                     const lnl_Option *opts, lnl_OptValue *out);

/* Pushes the value of the option name in the options table at argument
   arg (raw; nil if it is not given) */
void lnl_pushOption(lua_State *L, int arg, const char *name);

/* ---- dtype names (design section 7, #64) ------------------------------ */

/* Returns the code of the dtype named name[0 ... len-1] (name ends with
   '\0', as a Lua string does). Raises "numlu.zeros: unknown dtype
   'flot32' (did you mean 'float32'?)" otherwise: a few names of NumPy
   and C first (float and double -> float64, single -> float32, int ->
   int64, complex -> complex128), then the closest names by lnl_hint*,
   and without any "(dtypes: bool, int8, ...)" with all twelve. */
int lnl_checkDtype(lua_State *L, const char *fname, const char *name,
                   size_t len);

/* ---- Shapes ------------------------------------------------------------- */

/* Reads shape... from the arguments first ... last (last >= first): one
   shape table alone, read raw, or one or more lengths (API catalog, "how
   to read"); stores *ndim and the lengths (room for NL_MAXDIM). Raises
   "numlu.zeros: length 2.5 of axis 1 has no integer representation", "...
   the shape table is empty; an array has at least one axis" and so on, and
   for an argument that is no number Lua's own error. creates != 0 for the
   functions that make a new array: they refuse a negative length ("length
   -1 of axis 2 is negative") and point to the options table that follows
   the shape; with creates 0 (reshape) a negative length is stored and the
   caller refuses it. Whether the shape fits into int64 is the caller's
   check (nl_arrayCheckShape). */
void lnl_checkShape(lua_State *L, const char *fname, int first, int last,
                    int creates, int32_t *ndim, int64_t *shape);

/* ---- Axis numbers (design sections 8 and 11, #216, #217, #222) --------
** Axis numbers are 1 ... ndim (ndim 1 ... NL_MAXDIM); nothing counts from
** the end. The functions return the axis from 0, as the core counts. */

/* An existing axis: returns k - 1 for 1 <= k <= ndim. Raises otherwise:
   "numlu.sum: axis -1: axes are 1..2; the last axis is A.ndim",
   "numlu.sum: axis 0: axes are 1..2 (axes count from 1)",
   "numlu.sum: axis 3: axes are 1..2" ("the only axis is 1" for 1-D). */
int lnl_checkAxis(lua_State *L, const char *fname, lua_Integer k,
                  int ndim);

/* A new axis (expand, stack): the positions of the result, returns k - 1
   for 1 <= k <= ndim + 1. Raises otherwise: "numlu.expand: position -1:
   positions are 1..3; the last position is A.ndim + 1", "... position 0:
   positions are 1..3 (positions count from 1)", "... position 4:
   positions are 1..3". */
int lnl_checkPosition(lua_State *L, const char *fname, lua_Integer k,
                      int ndim);

/* The axis of a function along one axis (cumsum, sort, the 1-D FFTs,
   design section 11): given (given != 0) it is checked as by
   lnl_checkAxis; missing it is axis 1 for a 1-D array (returns 0), and
   for two or more axes an error that names the shape and both axes in
   the form of the call, which callPre and callPost give around the axis
   number ("A:cumsum(" and ")", "fft.fft(A, {axis = " and "})"):
   "numlu.cumsum: shape 1x800 needs an axis: A:cumsum(1) runs down each
   column, A:cumsum(2) along each row", for three or more axes
   "numlu.cumsum: shape 2x3x4 needs an axis: A:cumsum(k) runs along axis
   k, k = 1..3" (borrows shape). */
int lnl_oneAxis(lua_State *L, const char *fname, int given, lua_Integer k,
                int ndim, const int64_t *shape, const char *callPre,
                const char *callPost);

#endif /* LNLOPTIONS_H */
