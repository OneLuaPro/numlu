/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** The modules loaded in this process, read from memory: the libraries a
** module imports and the symbols it exports (Windows: PE import,
** delay-load and export directories; Linux: dynamic section, DT_NEEDED
** and the dynamic symbol table). No Lua, no MKL. Used by valmod and, for
** val-mkl-link, by templates/mklval.c.
*/

#ifndef VALIMAGE_H
#define VALIMAGE_H

/* Each function calls fn once per name and returns the number of names, or
   -1 if there was nothing to read. addr is any address inside the module
   (of a function or a static object). */
typedef void (*viNameFn)(const char *name, void *ud);

/* The imported libraries; delay-loaded ones with the prefix "delay:" */
int viImports(const void *addr, viNameFn fn, void *ud);

/* The named exports (Windows) or the defined global symbols with default
   visibility (Linux) */
int viExports(const void *addr, viNameFn fn, void *ud);

/* The full names of all modules loaded in the process */
int viImages(viNameFn fn, void *ud);

/* Monotonic clock in seconds */
double viClock(void);

#endif /* VALIMAGE_H */
