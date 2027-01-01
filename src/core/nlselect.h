/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlselect.h - elements chosen by index arrays and by masks: take, put,
** pack and nonzero (task sel-index; design sections 5 and 8, #73, #196,
** #217, #284)
**
** Indices are int64 and count from 1. Without an axis they count all
** elements in column order, whatever the layout of the array, like A[k];
** along an axis they are places on it. An index array may have any layout;
** its elements are used in column order.
**
** No index reaches memory unchecked: an address is computed only from a
** copy of the index that was checked after it was read. Another lane that
** writes into an index array or a mask at the same time can spoil the
** result, but never makes these functions touch memory outside of the
** arrays.
**
** The elements are moved as they are, by their size, for every dtype; a
** bool element is written as 0 or 1.
*/

#ifndef NLSELECT_H
#define NLSELECT_H

#include "nlport.h"

#include <stdint.h>

#include "nlarray.h"
#include "nlstatus.h"

/* The first index that is not in 1 ... n: its place in the index array, in
   column order from 1, and its value */
typedef struct nl_BadIndex {
  int64_t at;
  int64_t value;
} nl_BadIndex;

/* Writes the elements of a at the indices idx, an int64 array, into out, a
   column-major contiguous array of the dtype of a that shares no memory
   with a and idx. axis < 0: the indices count all elements, and out has the
   shape of idx. Otherwise they count along axis (from 0), and out has the
   shape of a with that axis replaced by the shape of idx. Returns NL_OK;
   NL_EINVAL for an axis that does not exist, a wrong dtype, an array without
   a buffer and an out that is read-only, of another form or shares memory;
   NL_ESHAPE for another shape of out; NL_EINDEX for an index outside of 1
   ... n, which *bad names; out is then written in part. The indices are
   checked also where out has no elements. Allocates nothing (borrows
   everything). */
int nl_take(const nl_Array *out, const nl_Array *a, const nl_Array *idx,
            int32_t axis, nl_BadIndex *bad);

/* Writes into the elements of a at the linear indices idx, an int64 array:
   the elements of values, in column order, of which there are as many as
   indices and whose dtype goes into that of a (nl_dtypeSameKind), or, with
   values NULL, the one element of the dtype of a at value. An index that
   comes twice gets the later value. idx and values may share memory with a:
   they are copied first. Returns NL_OK; NL_EINVAL for a wrong dtype, an
   array without a buffer and a read-only a; NL_ESHAPE for another number of
   values; NL_EINDEX for an index outside of 1 ... n, which *bad names;
   NL_ENOMEM without memory for a copy. Nothing is written unless it returns
   NL_OK (except when another thread changes the indices during the call;
   borrows everything; lowMemory may be NULL). */
int nl_put(const nl_Array *a, const nl_Array *idx, const nl_Array *values,
           const void *value, nl_BadIndex *bad,
           const nl_LowMemory *lowMemory);

/* Writes the elements of a at which mask, a bool array of the shape of a,
   is true (any byte but 0) in column order into out, a contiguous 1-D array
   of the dtype of a that shares no memory with them. The caller made out as
   long as the mask has true elements. If the mask has changed since, out
   gets no more elements than it has, or 0 bytes at its end. Returns NL_OK;
   NL_EINVAL for a wrong dtype, an array without a buffer and an out that is
   read-only, of another form or shares memory; NL_ESHAPE for a mask of
   another shape. Allocates nothing (borrows everything). */
int nl_pack(const nl_Array *out, const nl_Array *a, const nl_Array *mask);

/* Writes the places of the elements of a that are not 0 (bool: that are
   true; NaN is not 0) in column order: out[k], a contiguous 1-D int64 array,
   gets the index along axis k, from 1. There is one for each axis of a, all
   of the same length, the number of these elements (NL_RED_COUNT); if a has
   changed since, the rule of nl_pack holds. Every dtype. Returns NL_OK or
   NL_EINVAL, as nl_pack. Allocates nothing (borrows everything). */
int nl_nonzero(const nl_Array *const out[], const nl_Array *a);

#endif /* NLSELECT_H */
