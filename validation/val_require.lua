-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-require (design section 16): numlu loaded by many lanes and threads
-- at the same time, and a process-wide step that fails (design section 6,
-- #91, #213, #233), a runner (valrun.lua). CTest: val_require. The parts
-- are described in require_once.lua. The once function alone and the
-- step's work in MKL are tested in test/c (test_port, test_backend).

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))

val.start("val-require", "numlu", "valmod", "lanes_core")
for _, part in ipairs{"lanes", "loadlib", "threads", "universes",
                      "fail"} do
   val.section(part)
   val.step("require_once.lua", part)
end
val.finish()
