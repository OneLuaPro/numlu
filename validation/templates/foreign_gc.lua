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
--   charge     foreign bytes count for the trigger (numlu's rule): the
--              threshold GC holds the peak near 64 MB
--   nocharge   they do not: Lua's collector sees only the small headers
--   lowmem     as nocharge, but the foreign module calls lowMemory
--              whenever it holds 32 blocks, as after a failed allocation
--
-- Usage: lua foreign_gc.lua <charge|nocharge|lowmem>

local fval = require("fval")
local fowner = require("fowner")
local how = arg[1] or "charge"
fval.config{foreigncharge = how == "charge"}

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
local t = fval.clock()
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
t = fval.clock() - t
collectgarbage()
local m = fval.memstats()
local st = fowner.stats()
print(string.format("INFO gc %s: peak %d live foreign blocks of 8 MB "
                       .. "(%d MB), %d threshold collections, %d "
                       .. "lowMemory calls, %.0f us per block, Lua heap %d "
                       .. "KB", how, peak, 8 * peak, m.collections, lowmem,
                    1e6 * t / blocks, collectgarbage("count") // 1))
local expect = {charge = peak <= 10, nocharge = peak == blocks,
                lowmem = peak <= 32}
print(string.format("%s gc %s: peak %d, as expected (%s)",
                    expect[how] and "OK  " or "FAIL", how, peak,
                    how == "charge" and "at most 10"
                       or how == "lowmem" and "at most 32" or "all 200"))
print(string.format("%s gc %s: all %d blocks released once, 0 live, "
                       .. "%d tables kept",
                    (st.released == blocks and st.twice == 0
                        and m.live_foreign == 0) and "OK  " or "FAIL",
                    how, st.released, #data))
