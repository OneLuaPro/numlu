-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex (design section 16): lcomplex with numlu: the check when
-- numlu loads (#91), reading and writing elements, the operators between
-- arrays, lcomplex values and Lua numbers, the special values, random
-- products, quotients and absolute values bit for bit (10^6 in a full run),
-- lcomplex values between lanes (design sections 2, 4, 5, 6 and 9, #47,
-- #177, #184, #210, #224, #285), a runner (valrun.lua). CTest:
-- val_lcomplex.

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))

val.start("val-lcomplex", "numlu", "lcomplex", "lanes_core")
local step, section = val.step, val.section

section("load-time check of lcomplex")
for _, case in ipairs{"ok", "missing", "nometatable", "parts"} do
   step("lcomplex_load.lua", case)
end

section("reading and writing elements")
step("lcomplex_elements.lua")

section("operators between arrays, lcomplex values and Lua numbers")
step("lcomplex_ops.lua")

section("special values (design sections 2 and 9)")
step("lcomplex_special.lua")

section("random values bit for bit")
for i, kind in ipairs{"unit", "wide", "special", "bits"} do
   step("lcomplex_bits.lua", kind, tostring(val.count(10000, 250000)),
        tostring(1000 * i))
end

section("lanes: lanes.require \"numlu\", required = {\"numlu\"}")
step("lcomplex_lanes.lua", "detail")

section("lanes: which registrations let an lcomplex value pass")
for _, main in ipairs{"numlu", "lcomplex", "both"} do
   for _, lane in ipairs{"numlu", "lcomplex", "both"} do
      step("lcomplex_lanes.lua", main, lane)
   end
end

val.finish()
