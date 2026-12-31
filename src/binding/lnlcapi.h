/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlcapi.h - the function table of the public C API (tasks capi-base,
** capi-foreign and capi-retain; design section 4, #49, #56, #65, #91,
** #106, #108, #118, #192, #203, #205, #218, #222, #266, #267, #268; catalog
** section 18; G96, G98)
**
** include/numlu.h is the interface other modules see; lnlcapi.c holds
** the entries and the one constant table of the process. The table lies in
** numlu.dll, which stays loaded until the process ends (its pin,
** design section 6), so every Lua state may hold its address.
*/

#ifndef LNLCAPI_H
#define LNLCAPI_H

#include "nlport.h"

#include "lua.h"

/* Stores the address of the table as a light userdata in the registry
   under NUMLU_CAPI_KEY (called by luaopen_numlu last, when everything the
   entries need exists) */
void lnl_capiOpen(lua_State *L);

#endif /* LNLCAPI_H */
