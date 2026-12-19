/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** bemodbe.h - the backend half of the test module bemod (be-base): a
** static library on numlu::layer_backend, as the generated VML files of
** numlu will be; this header knows no MKL type, so bemod.c, which is
** built like the binding, includes it.
*/

#ifndef BEMODBE_H
#define BEMODBE_H

#include "nlport.h"

#include "nlarray.h"

/* exp of x into y (float64, same shape) through the iterator and VML;
   returns a status code (borrows both) */
int bemodbeExp(const nl_Array *y, const nl_Array *x);

#endif /* BEMODBE_H */
