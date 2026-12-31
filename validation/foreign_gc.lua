-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-foreign: many large foreign buffers (design section 6, #108). A
-- loop takes 200 blocks of 8 MB from fowner and drops each at once, as a
-- measurement module that delivers blocks without a copy would. The
-- blocks are allocated but not touched, so the peak costs address space,
-- not resident memory. The script keeps about 13 MB of Lua tables, as a
-- script with some data does, so Lua's own collector runs seldom.
--   charge     foreign bytes count for the trigger: with the threshold of
--              64 MB numlu's collection holds the peak near it
--   off        the same with numlu's collection switched off: Lua's
--              collector sees only the small headers
--   lowmem     as off, but the foreign module calls lowMemory whenever it
--              holds 32 blocks, as after a failed allocation
--
-- Usage: lua foreign_gc.lua <charge|off|lowmem>

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local numlu = require("numlu")
local fowner = require("fowner")
local clock = require("valmod").clock
local how = arg[1] or "charge"
if how == "charge" then
   numlu.gcoptions{threshold = 64 << 20, factor = 0}
else
   numlu.gcoptions{threshold = math.maxinteger, cap = math.maxinteger}
end

local blocks, elements = 200, 1024 * 1024
local peak, lowmem = 0, 0
-- no Lua allocation in the loop but the array header, so that Lua's own
-- collector sees as little as in a loop over numlu arrays
local options = {shape = {elements}, fill = false}
local data = {}
for i = 1, 200000 do
   data[i] = {i}
end
collectgarbage()
local t = clock()
for _ = 1, blocks do
   fowner.make(options) -- dropped at once
   local live = fowner.live()
   if live > peak then
      peak = live
   end
   if how == "lowmem" and live >= 32 then
      lowmem = lowmem + 1
      fowner.lowmem()
   end
end
t = clock() - t
collectgarbage()
local st = fowner.stats()
val.info(string.format("gc %s: %d lowMemory calls, %.0f us per block, Lua "
                          .. "heap %d KB", how, lowmem, 1e6 * t / blocks,
                       collectgarbage("count") // 1))
local limits = {charge = 10, off = blocks, lowmem = 32}
val.check(peak <= limits[how] and (how ~= "off" or peak == blocks),
          string.format("gc %s: peak %d live foreign blocks of 8 MB, "
                           .. "expected %s %d", how, peak,
                        how == "off" and "all" or "at most", limits[how]))
val.check(st.released == blocks and st.twice == 0
             and numlu.memstats().foreign_buffers == 0 and #data == 200000,
          string.format("gc %s: all %d blocks released once, 0 live", how,
                        st.released))
