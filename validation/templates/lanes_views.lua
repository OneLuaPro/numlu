-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes: cost of charging received views (design section 6, #202).
-- One array of 4 GB (accounted, see rbuf.c); a worker lane gets tasks
-- through a Linda and reduces a view of 100 elements per task:
--   views   the main state sends one view per task: each view charges the
--           whole buffer, so every task runs one full collection;
--   ranges  the main state sends the array once and then index ranges;
--           the worker makes its views (128 bytes each).
-- The worker runs with a small Lua heap or with about 30 MB of ballast.
-- The time per task is measured inside the worker, from after receive to
-- after the reduction.
--
-- Usage: lua lanes_views.lua <views|ranges> <small|large> [tasks]
-- Prints one line starting with INFO (a measurement, no expectation) or
-- FAIL (wrong sums).

local how = arg[1] or "views"
local heap = arg[2] or "small"
local tasks = math.tointeger(tonumber(arg[3]))
   or (how == "views" and heap == "large" and 200 or 2000)
local lanes = require("lanes").configure()
local rbuf = lanes.require("rbuf")
local arrayBytes = 4 * 1024 * 1024 * 1024
local elems = 100000

local function worker(l, mode, ballastOn)
   local r = require("rbuf")
   local now = require("lanes").now_secs
   local ballast = {}
   if ballastOn then
      for i = 1, 300000 do
         ballast[i] = {i}
      end
   end
   local whole
   if mode == "ranges" then
      local _, a = l:receive("array")
      whole = a
   end
   local spent, acc, count = 0, 0, 0
   while true do
      local _, task = l:receive("task")
      if not task then
         break
      end
      local t0 = now()
      local v
      if mode == "ranges" then
         v = whole:view(task[1], task[2])
      else
         v = task
      end
      acc = acc + v:sum()
      spent = spent + (now() - t0)
      count = count + 1
   end
   local kb = collectgarbage("count")
   local s = r.memstats()
   return count, acc, spent, kb, s.collections, #ballast
end

local linda = lanes.linda()
linda:limit("task", 8)
local h = lanes.gen("*", {required = {"rbuf"}}, worker)(linda, how,
                                                       heap == "large")
local a = rbuf.new(elems, arrayBytes)
if how == "ranges" then
   linda:send("array", a)
end
local expected = 0
for t = 1, tasks do
   local i = (t * 997) % (elems - 100) + 1
   expected = expected + (i + i + 99) * 50
   if how == "ranges" then
      linda:send("task", {i, i + 99})
   else
      linda:send("task", a:view(i, i + 99))
   end
end
linda:send("task", false)
local count, acc, spent, kb, collections = h[1], h[2], h[3], h[4], h[5]
local line = string.format("views of a 4 GB array, %-6s worker heap %-5s "
                              .. "(%.0f KB): %d tasks, %.1f us per task, "
                              .. "%d full collections", how, heap, kb,
                           count, spent / count * 1e6, collections)
print((acc == expected and "INFO " or "FAIL ") .. line)
