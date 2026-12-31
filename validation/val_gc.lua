-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-gc (design section 16): numlu's threshold GC, which starts a full
-- collection when the arrays made since the last one reach the trigger
-- (design section 6), a runner (valrun.lua). CTest: val_gc. The scripts
-- gc_loop.lua and gc_lanes.lua describe the measurements.

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))

val.start("val-gc", "numlu", "lanes_core")
local step, section = val.step, val.section

local function loop(...)
   step("gc_loop.lua", ...)
end

section("cost of one full collection")
for _, heap in ipairs{"small", "medium", val.full and "large" or nil} do
   for _, place in ipairs{"main", "lane"} do
      loop(place, "full", heap)
   end
end

section("200 temporaries of 1 MB, without numlu's collection (Lua's "
           .. "collector alone)")
for _, place in ipairs{"main", "lane"} do
   loop(place, "off", "small")
   loop(place, "off", val.full and "large" or "medium")
end

section("200 temporaries of 1 MB, threshold 8 MB")
for _, heap in ipairs{"small", val.full and "large" or "medium"} do
   for _, place in ipairs{"main", "lane", "lane-gen"} do
      loop(place, "temps", heap)
   end
end

section("200 temporaries of 1 MB, other triggers")
for _, place in ipairs{"main", "lane"} do
   loop(place, "temps", "small", "threshold=2M")
   loop(place, "temps", "small", "threshold=32M")
   loop(place, "temps", "medium", "threshold=2M", "factor=1")
   loop(place, "temps", "medium", "threshold=2M", "factor=2")
end

section("many views, many arrays of 4 elements (threshold 4 MB)")
for _, work in ipairs{"views", "small"} do
   for _, place in ipairs{"main", "lane", "lane-gen"} do
      loop(place, work, "small", "threshold=4M", "factor=0")
   end
end
if val.full then
   for _, place in ipairs{"lane", "lane-gen"} do
      loop(place, "views", "large")
      loop(place, "views", "large", "factor=0")
   end
end

section("another lane holds 64 MB, and the cap")
for _, what in ipairs{"hold", "cap"} do
   for _, place in ipairs{"main", "lane"} do
      step("gc_lanes.lua", what, place)
   end
end

section("collectgarbage(\"stop\") and Linda calls")
for _, place in ipairs{"main", "lane"} do
   step("gc_lanes.lua", "stop", place)
end

val.finish()
