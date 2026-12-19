/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlstatus.h - the status codes of core and backend (task core-buffer;
** CONTRIBUTING.md, section 4; design #239)
**
** Core and backend do not know Lua: a function that can fail returns one
** of these codes, and only the binding turns it into a Lua error. Codes
** are fixed numbers and new ones are only appended. The first three have
** the order of the return codes of the C API (catalog section 18:
** NUMLU_OK, NUMLU_EINVAL, NUMLU_ENOMEM), so that capi-base can publish
** the same numbers.
*/

#ifndef NLSTATUS_H
#define NLSTATUS_H

#include "nlport.h"

#define NL_OK      0            /* success */
#define NL_EINVAL  1            /* an invalid argument */
#define NL_ENOMEM  2            /* no memory, also for a size no block can
                                   have (nl_allocSize gives 0) */

#endif /* NLSTATUS_H */
