/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** The loaded image of the module that contains this code (val-mkl-link):
** the libraries it imports and the symbols it exports, read from memory
** (Windows: PE import, delay-load and export directories; Linux: dynamic
** section, DT_NEEDED and the dynamic symbol table). No Lua, no MKL.
*/

#ifndef MKLVAL_IMAGE_H
#define MKLVAL_IMAGE_H

/* Calls fn once per name; returns the number of names, or -1 if the
   image was not found. Delay-loaded imports come with the prefix
   "delay:". Exports are the named ones (Windows) or the defined global
   symbols with default visibility (Linux). */
typedef void (*mvImageFn)(const char *name, void *ud);
int mvImageImports(mvImageFn fn, void *ud);
int mvImageExports(mvImageFn fn, void *ud);

/* Monotonic clock in seconds */
double mvClock(void);

#endif
