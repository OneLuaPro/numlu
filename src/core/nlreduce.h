/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlreduce.h - the walk of the reductions: sum, prod, mean (task red-sum),
** min, max, all, any, count (red-minmax), var, std (red-var), minloc,
** maxloc (red-loc), their options nan and mask (red-options), and of the
** cumulative functions cumsum and cumprod (red-cum; design section 11, #26,
** #35, #61, #92, #94, #139, #140, #149, #196, #277, #278, #279, #280, #281,
** #282)
**
** A reduction makes one value of many elements: over the whole array
** (nl_reduceAll) or along one axis, one value per place of the other axes
** (nl_reduceAxis). The kernels are those of nl_kernReduce (nlkernel.h),
** indexed by the codes NL_RED_*. The order of the elements decides the last
** digits of a floating-point value:
**
** - Along an axis they are taken in the order of their index, whatever the
**   layout of the array, so a view gives the bits of its copy and the
**   value for column j those of a 1-D array with the elements of column j.
** - Over the whole array they are taken in the order of their axes in
**   memory: the axis with the smallest stride first, each one from index
**   1 on. For a 1-D array this is the order of the index again, for a
**   new array column order. Gaps between the elements change nothing.
**
** A sum (and the mean) of floating-point values is pairwise, with the
** blocks and splits of NumPy, so a 1-D array and a contiguous one have the
** bits of np.sum. Along an axis that is not the one with the smallest
** stride NumPy adds the elements one after the other; numlu is pairwise
** there too. A product is computed one element after the other.
**
** var and std go over the elements twice: first for the mean, then for the
** pairwise sum of the squared distances from it, as np.var does; for a
** complex array these are real. The sum is divided by n - ddof.
**
** min and max give one of the elements: the first in this order that is the
** smallest or the largest, so -0.0 and 0.0 are equal, or the first NaN.
** all and any may stop at the first element that decides.
**
** minloc and maxloc give the place of this element, from 1 on: along an axis
** its index there, over the whole array its index in every axis. Over the
** whole array the first one is not that of the order above but, as in
** Fortran, the first in column order (the index of the first axis runs
** fastest), so the place does not depend on the layout.
**
** Without elements the sum and the count are 0, the product 1, the mean
** NaN, all true and any false; min, max, minloc and maxloc have no value
** (nl_reduceNeedsElement). var and std are NaN for n <= ddof elements. A
** sum of only -0.0 is 0.0, as in NumPy.
**
** With omitNan the elements that are NaN are left out, with a mask those
** where it is false; n is then the number of the others. The value is that
** of an array without the elements left out, only the last digits of a sum
** (mean, var, std) can differ from it: the sum has 0 in their place, so its
** blocks stay those of the whole array and its bits are those of
** np.nansum. An element that is left out is never computed with. If none
** is left the value is that of no elements; min and max of float64 are then
** NaN, of every other dtype there is no value (NL_ENOVALUE), and minloc and
** maxloc are 0.
**
** cumsum and cumprod (nl_cumulate) keep the shape: value i along the axis is
** the sum or the product of the elements 1 to i, computed one element after
** the other, as np.cumsum does. So the last value of cumsum can differ from
** the pairwise sum in its last digits; that of cumprod is the product. The
** first value is the first element itself, also -0.0.
*/

#ifndef NLREDUCE_H
#define NLREDUCE_H

#include "nlport.h"

#include <stdint.h>

#include "nlarray.h"
#include "nlstatus.h"

/* What a reduction can be told; NULL in place of it for the defaults */
typedef struct nl_ReduceOpts {
  int64_t ddof;                   /* >= 0: var and std divide by n - ddof;
                                     the default is 1, the other functions
                                     do not read it */
  int omitNan;                    /* 1: leaves out every NaN, a complex one
                                     with NaN in one part too; other dtypes
                                     have none. 0 is the default */
  const nl_Array *mask;           /* a bool array of the shape of the array:
                                     only the elements where it is true (any
                                     byte but 0) take part; NULL is the
                                     default (borrowed) */
} nl_ReduceOpts;

/* 1 if the function fn has no value without elements (min, max, minloc,
   maxloc), 0 otherwise and for an unknown function */
int nl_reduceNeedsElement(int fn);

/* 1 if the value of the function fn is a place (minloc, maxloc), 0
   otherwise and for an unknown function */
int nl_reduceLocates(int fn);

/* Reduces all elements of a with the function fn (NL_RED_*) into *value,
   which has room and alignment for one element of the dtype
   nl_kernReduce[fn][a->dtype].result; for minloc and maxloc value points to
   a->ndim int64 values, the index in every axis. Returns NL_OK;
   NL_EINVAL for an unknown function, a dtype it refuses, an array without
   a buffer, an empty one where the function needs an element, a negative
   ddof and a mask that is not bool or has no buffer; NL_ESHAPE for a mask of
   another shape; NL_ENOVALUE, and then nothing is written, for min and max
   if the options leave no element and the dtype is not float64.
   Allocates nothing (borrows a, which the caller holds, and opts). */
int nl_reduceAll(const nl_Array *a, int fn, const nl_ReduceOpts *opts,
                 void *value);

/* Reduces a along axis (from 0) into out, whose shape is that of a either
   without the axis or with length 1 there, and whose dtype takes the
   result by same_kind; the values are converted to it. out may share
   memory with a and with the mask: the values then go through a temporary
   array of the size of out. Returns NL_OK; NL_EINVAL for an unknown
   function or axis, a dtype that is refused, an array without a buffer, a
   read-only out, a negative ddof and a mask that is not bool or has no
   buffer; NL_EINVAL also for an axis of length 0 where the function needs an
   element, even if out is empty; NL_ESHAPE for another shape of out or of
   the mask; NL_ENOVALUE for min and max if the options leave no element for
   one of the values and the dtype of a is not float64; NL_ENOMEM without
   memory for the temporary array. Nothing is written unless it returns
   NL_OK (borrows out, a, opts and lowMemory, which may be NULL). */
int nl_reduceAxis(const nl_Array *out, const nl_Array *a, int32_t axis,
                  int fn, const nl_ReduceOpts *opts,
                  const nl_LowMemory *lowMemory);

/* Writes the values of the cumulative function fn (NL_CUM_*) of a along axis
   (from 0) into out, whose shape is that of a and whose dtype takes the
   dtype nl_kernCum[fn][a->dtype].result by same_kind; the values are
   computed in that dtype and converted. out may be a itself (the same
   view), without further memory, or share memory with it in another way: the
   values then go through a temporary array of the size of out. Returns
   NL_OK; NL_EINVAL for an unknown function or axis, a dtype that is
   refused, an array without a buffer and a read-only out; NL_ESHAPE for
   another shape of out; NL_ENOMEM without memory for the temporary array,
   and then nothing is written (borrows out, a and lowMemory, which may be
   NULL). */
int nl_cumulate(const nl_Array *out, const nl_Array *a, int32_t axis, int fn,
                const nl_LowMemory *lowMemory);

#endif /* NLREDUCE_H */
