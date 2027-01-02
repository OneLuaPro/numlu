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
** the same numbers. Later codes stay inside numlu: the binding and the
** entries of the C API that take a lua_State turn them into Lua errors
** (#240).
*/

#ifndef NLSTATUS_H
#define NLSTATUS_H

#include "nlport.h"

#define NL_OK      0            /* success */
#define NL_EINVAL  1            /* an invalid argument */
#define NL_ENOMEM  2            /* no memory, also for a size no block can
                                   have (nl_allocSize gives 0) */
#define NL_ESHAPE  3            /* an invalid shape: ndim outside 1 ...
                                   NL_MAXDIM, a negative length, or more
                                   bytes than int64_t counts (core-array,
                                   #240); not a code of the C API */
#define NL_EBROADCAST 4         /* operands of an elementwise call that do
                                   not broadcast: different ndim, or two
                                   lengths that differ and are not 1
                                   (core-iter, #241); not a code of the C
                                   API */
#define NL_EINFO   5            /* a LAPACK routine reported an illegal
                                   argument through a negative info; the
                                   backend names routine and argument in
                                   the message (be-base, #245); not a code
                                   of the C API */
#define NL_ENOVALUE 6           /* a reduction whose options leave no
                                   element for a value that the dtype
                                   cannot mark as missing (red-options,
                                   #139, #282); not a code of the C API */
#define NL_EINDEX  7            /* an element of an index array that is no
                                   place of the array it is used for
                                   (sel-index, #284); not a code of the C
                                   API */
#define NL_ENOTFINITE 8         /* an array with NaN or an infinity for a
                                   routine that must not get one
                                   (nlfinite.h; lapack-eig, linalg-finite,
                                   #234, #294, #297); not a code of the C
                                   API */

#endif /* NLSTATUS_H */
