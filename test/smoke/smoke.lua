-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- smoke.lua - the smoke test test_smoke_lua (task test-smoke, design
-- #83, #112): the interpreter of the install prefix, started with -E
-- as a user's script would be, finds numlu with its default paths there
-- and loads it with lcomplex (smokecheck.lua, which lies next to this
-- file). Prints where the modules came from; an error ends the
-- interpreter with exit code 1.

local dir = arg[0]:match("^(.*)[/\\]") or "."
local smokecheck = dofile(dir .. "/smokecheck.lua")

local _, report = smokecheck.load(require)
for _, line in ipairs(report) do
   print("smoke.lua: " .. line)
end
print("smoke.lua: passed")
