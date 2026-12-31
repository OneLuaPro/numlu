-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes: peak of live buffers that sit dead in a Linda keeper (design
-- section 6, #105, #118). The main state sends one block of 1 MB per
-- round; a lane receives it, computes with it, drops it and answers.
-- After each round both states have collected, so every live buffer is a
-- keeper copy nobody can reach. With both lanes fixes the keeper frees
-- its copy on receive: the peak is 0 for every keepers_gc_threshold.
-- "set" overwrites one Linda slot per round and is left to the keeper GC
-- (design: the lanes page recommends threshold 0).
--
-- Usage: lua keeper_gc.lua <keepers_gc_threshold> <plain|record|set> [n]
-- Prints one line starting with OK or FAIL (plain, record) or INFO (set).

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local threshold = math.tointeger(tonumber(arg[1])) or -1
local form = arg[2] or "plain"
local n = math.tointeger(tonumber(arg[3])) or val.count(50, 300)
local lanes = require("lanes").configure{keepers_gc_threshold = threshold}
local numlu = lanes.require("numlu")
local len = 131072              -- float64 elements, 1 MB

local function fullGc()
   collectgarbage()
   collectgarbage()
end

local linda = lanes.linda()
local wait = val.wait
local lane
if form ~= "set" then
   lane = lanes.gen("*", {required = {"numlu"}}, function(l, rounds, record)
      for i = 1, rounds do
         local _, v = l:receive(wait, "ping")
         local x = record and v.data or v
         assert(x:equal(x) and x[1] + x[#x] == 2 * i)
         v, x = nil, nil -- luacheck: no unused
         collectgarbage()
         collectgarbage()
         l:send("pong", i)
      end
      return true
   end)(linda, n, form == "record")
end

local peak = 0
for i = 1, n do
   local a = numlu.full({len}, i)
   if form == "set" then
      linda:set("slot", a)
   elseif form == "record" then
      linda:send("ping", {data = a, t = i})
   else
      linda:send("ping", a)
   end
   a = nil -- luacheck: no unused
   fullGc()
   if lane then
      assert(linda:receive(wait, "pong"), "the lane does not answer")
      fullGc()
   end
   local live = numlu.memstats().live_buffers
   if form == "set" then
      live = live - 1         -- the block in the slot is reachable
   end
   if live > peak then
      peak = live
   end
end
if lane then
   assert(lane[1] == true)
end
linda:set("slot")
lanes.collectgarbage()
fullGc()
local left = numlu.memstats().live_buffers

local line = string.format("keeper_gc threshold %2d %-6s n %d: peak of dead "
                              .. "buffers in the keeper %d, live at the end %d",
                           threshold, form, n, peak, left)
if form == "set" then
   print("INFO " .. line)
else
   print((peak == 0 and left == 0 and "OK   " or "FAIL ") .. line)
end
