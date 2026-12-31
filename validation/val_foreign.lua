-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-foreign (design section 16): arrays on the memory of another C
-- module with a release callback, also after that module's last Lua state
-- has closed (design sections 4 and 6, #56, #108, #192, #195, #227), a
-- runner (valrun.lua). CTest: val_foreign. fowner (fowner.c) is the
-- foreign module. That a process does not survive without numlu's pin was
-- shown with the prototype (#227).

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))

val.start("val-foreign", "numlu", "fowner", "valmod", "lanes_core")
local step, section = val.step, val.section

section("the contract of fromForeign in one state")
step("foreign_contract.lua")

section("the owner module's last state closed before the last reference")
for _, case in ipairs{"none", "state-heap", "state-static", "lane-return",
                      "lane-linda", "keeper-exit"} do
   local out = step("foreign_unload.lua", case)
   if case == "keeper-exit" then
      local line = out:match("fowner at exit: [^\n]*")
      val.check(line == "fowner at exit: created 1, released 1, twice 0",
                "keeper-exit: " .. tostring(line))
   end
end

section("200 foreign blocks of 8 MB, each dropped at once")
for _, how in ipairs{"charge", "off", "lowmem"} do
   step("foreign_gc.lua", how)
end

val.finish()
