-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- luacheck configuration (CONTRIBUTING.md, section 5). Needs the fork
-- OneLuaPro/luacheck: luacheck 1.2.0 does not start under Lua 5.5.
std = "lua55"

-- the busted specs know busted's globals (describe, it, assert, ...)
files["test/lua/**/*_spec.lua"] = {std = "+busted"}
files["test/smoke/*_spec.lua"] = {std = "+busted"}
