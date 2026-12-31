-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex (design section 16): lcomplex with numlu: the check when
-- numlu loads (#91), reading and writing elements, lcomplex values between
-- lanes (design sections 2, 4, 5 and 6, #47, #210, #224), a runner
-- (valrun.lua). CTest: val_lcomplex. The arithmetic, 10^6 random products,
-- quotients and absolute values bit for bit and the special values, still
-- runs on the prototype (the run target val-lcomplex of templates/) and
-- follows with ops-map.

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))

val.start("val-lcomplex", "numlu", "lcomplex", "lanes_core")
local step, section = val.step, val.section

section("load-time check of lcomplex")
for _, case in ipairs{"ok", "missing", "nometatable", "parts"} do
   step("lcomplex_load.lua", case)
end

section("reading and writing elements")
step("lcomplex_elements.lua")

section("lanes: lanes.require \"numlu\", required = {\"numlu\"}")
step("lcomplex_lanes.lua", "detail")

section("lanes: which registrations let an lcomplex value pass")
for _, main in ipairs{"numlu", "lcomplex", "both"} do
   for _, lane in ipairs{"numlu", "lcomplex", "both"} do
      step("lcomplex_lanes.lua", main, lane)
   end
end

val.finish()
