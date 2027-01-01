/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlsort.h - sorting along one axis, the distinct elements and the search
** in a sorted array (task sel-sort; design section 11, #70, #92, #216,
** #283)
**
** The order is that of the numbers, with false before true. Every NaN
** stands behind all numbers, and NaNs are equal to each other, as are -0.0
** and 0.0. Complex values have no order. The sort is stable: equal elements
** keep the order of their index, so the result and the places are fully
** determined, whatever the layout of the array. It merges, so its time does
** not depend on the values beyond a factor of two or so, and an axis that is
** sorted already is the fastest case.
**
** The kernels are those of nl_kernSort and nl_kernSearch (nlkernel.h), which
** take contiguous elements; the functions here bring the elements together
** and write the results.
*/

#ifndef NLSORT_H
#define NLSORT_H

#include "nlport.h"

#include <stdint.h>

#include "nlarray.h"
#include "nlstatus.h"

/* 1 if the elements of dtype have an order (every dtype but the complex
   ones), 0 otherwise and for a code that is no dtype */
int nl_sortable(int dtype);

/* Writes the elements of a, sorted along axis (from 0), into out, which has
   the dtype and the shape of a. Needs memory for the elements of two
   sequences, or for a few more of short ones. Returns NL_OK; NL_EINVAL for
   an unknown axis, a dtype without an order, another dtype of out, an array
   without a buffer, a read-only out and one that shares memory with a;
   NL_ESHAPE for another shape of out; NL_ENOMEM, and then nothing is written
   (borrows out, a and lowMemory, which may be NULL). */
int nl_sort(const nl_Array *out, const nl_Array *a, int32_t axis,
            const nl_LowMemory *lowMemory);

/* Writes the places along axis, from 1 on, that the elements of the sorted
   array have in a: element k of a sequence of nl_sort is element out[k] of
   that sequence of a. out is int64; otherwise as nl_sort. */
int nl_argsort(const nl_Array *out, const nl_Array *a, int32_t axis,
               const nl_LowMemory *lowMemory);

/* Sorts the elements of x, a 1-D array of contiguous elements, and moves the
   first one of every group of equal elements to the front; *count gets the
   number of groups, and the elements behind them are undefined. Returns
   NL_OK; NL_EINVAL for a dtype without an order and for an x that has no
   buffer, is read-only or of another form; NL_ENOMEM, and then x is as
   before (borrows x and lowMemory, which may be NULL). */
int nl_unique(const nl_Array *x, int64_t *count,
              const nl_LowMemory *lowMemory);

/* The dtype, NL_INT64 or NL_FLOAT64, in which the elements of an array of
   dtype a are compared with a value of the kind v (NL_KIND_*): int64 if both
   are bool or integer, otherwise float64. This is exact, except for int64
   elements or values beyond 2^53 in float64. NL_NOTYPE if one of them is
   complex. */
int nl_searchDtype(int a, int v);

/* The place, from 1 to n + 1, at which *value goes into the n elements of a,
   a sorted 1-D array, so that it stays sorted: with right 0 before the
   elements equal to it, with 1 behind them. value has the dtype
   nl_searchDtype(a->dtype, its kind), which real names: 0 int64, 1 float64.
   a must have an order and a buffer. If a is not sorted the place is any
   from 1 to n + 1. Allocates nothing (borrows a and value). */
int64_t nl_searchValue(const nl_Array *a, int real, const void *value,
                       int right);

/* The place of every element of v, as nl_searchValue gives it, into out, an
   int64 array of the shape of v. Returns NL_OK; NL_EINVAL for an a that is
   not 1-D, a dtype without an order, another dtype of out, an array without
   a buffer, a read-only out and one that shares memory with a or v;
   NL_ESHAPE for another shape of out. Allocates nothing (borrows out, a and
   v). */
int nl_search(const nl_Array *out, const nl_Array *a, const nl_Array *v,
              int right);

#endif /* NLSORT_H */
