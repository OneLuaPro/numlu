/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlfinite.h - the search for NaN and infinity in the matrices and vectors
** that LAPACK gets (task linalg-finite; design section 10, #104, #116,
** #118, #234, #294, #297; G127)
**
** numlu.linalg copies its arguments, because LAPACK overwrites them, and
** nl_finiteCopy checks them in the same pass. Where there is no copy
** ({overwrite = true}, numlu.lapack.geev) nl_finiteCheck only looks. Both
** name the first element in column order, whatever the layout of the array,
** and nl_finiteMessage makes the message of it.
**
** nl_finiteCopy looks at the elements it has written, not at those it has
** read: if another lane writes into the source at the same time, LAPACK
** still gets only what was found finite.
*/

#ifndef NLFINITE_H
#define NLFINITE_H

#include "nlport.h"

#include <stddef.h>
#include <stdint.h>

#include "nlarray.h"
#include "nlstatus.h"

/* An element that is not finite: its row and its column, from 1, the column
   0 in an array with one axis, and its value, NaN or an infinity; for
   complex128 the real part, or the imaginary part if the real one is
   finite. row is 0 if there is none. */
typedef struct nl_NotFinite {
  int64_t row, column;
  double value;
} nl_NotFinite;

/* Looks for NaN and infinity in a, float64 or complex128, one or two axes,
   any layout. Returns NL_OK if there is none, NL_ENOTFINITE for the first
   one in column order, which *bad (may be NULL) names; NL_EINVAL for
   another dtype or an array without a buffer, NL_ESHAPE for more axes.
   Stops at the first one (borrows a). */
int nl_finiteCheck(const nl_Array *a, nl_NotFinite *bad);

/* Writes the elements of from, bool, int64, float64 or complex128 in any
   layout, into to, float64 or complex128, as astype does, and looks for NaN
   and infinity on the way. to has the shape of from, one or two axes, is in
   column order (the rows in ascending order, each column behind the one
   before; gaps may be anywhere) and shares no memory with from. Returns
   NL_OK if every element is finite; NL_ENOTFINITE as nl_finiteCheck, with
   the first one in from in column order, and to is written in part, since
   the copy ends at the first one it meets; NL_EINVAL for other dtypes, a
   complex128 from with a float64 to, a to that is read-only or in another
   order, and arrays without a buffer; NL_ESHAPE for other shapes. Then
   nothing is written. Allocates nothing (borrows everything). */
int nl_finiteCopy(const nl_Array *to, const nl_Array *from,
                  nl_NotFinite *bad);

/* Room for every message of nl_finiteMessage with a name of up to 32
   characters */
#define NL_FINITE_MESSAGE_SIZE 128

/* Writes the message that a function returns behind nil into buf, cut to
   size - 1 characters: "input contains NaN at (2, 3)", "-Inf" and "Inf"
   likewise, "at (2)" for an array with one axis. name is the name of the
   argument if the function checks several ("input b contains ..."),
   otherwise NULL. */
void nl_finiteMessage(char *buf, size_t size, const char *name,
                      const nl_NotFinite *bad);

#endif /* NLFINITE_H */
