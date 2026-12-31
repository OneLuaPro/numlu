-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes: cost of charging received views (design section 6, #202).
-- One array of 32 MB; a worker lane with a trigger of 1 MB gets tasks
-- through a Linda and reads a view of 100 elements per task:
--   views   the main state sends one view per task: each view charges the
--           whole buffer, so every task runs one full collection;
--   ranges  the main state sends the array once and then index ranges;
--           the worker makes its views (128 bytes each), which do not
--           reach the trigger in these few tasks: numlu's byte counter
--           goes on from the first task to the last.
-- The worker runs with a small Lua heap or with about 30 MB of ballast.
-- The time per task is measured inside the worker, from after receive to
-- after the reading.
--
-- Usage: lua lanes_views.lua <views|ranges> <small|large> [tasks]
-- Prints one line starting with OK, or FAIL (wrong sums, views without a
-- collection each, ranges with one).

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local how = arg[1] or "views"
local heap = arg[2] or "small"
local tasks = math.tointeger(tonumber(arg[3]))
   or (heap == "large" and val.count(50, 200) or val.count(500, 2000))
local lanes = require("lanes").configure()
local numlu = lanes.require("numlu")
local wait = val.wait
local len = 4 * 1024 * 1024     -- float64 elements, 32 MB
local sum = val.sum

local function worker(l, mode, ballastOn)
   local nl = require("numlu")
   nl.gcoptions{threshold = 1024 * 1024, factor = 0}
   local now = require("lanes").now_secs
   local ballast = {}
   if ballastOn then
      for i = 1, 300000 do
         ballast[i] = {i}
      end
   end
   local whole
   if mode == "ranges" then
      local _, a = l:receive(wait, "array")
      whole = a
   end
   local spent, acc, count, collections = 0, 0, 0, 0
   -- a guard object that every full collection finalizes and that then
   -- makes itself anew
   local guard = {}
   guard.__gc = function()
      collections = collections + 1
      setmetatable({}, guard)
   end
   setmetatable({}, guard)
   collectgarbage()
   collections = 0
   while true do
      local _, task = l:receive(wait, "task")
      if not task then
         break
      end
      local t0 = now()
      local v
      if mode == "ranges" then
         v = whole(task)
      else
         v = task
      end
      acc = acc + sum(v)
      spent = spent + (now() - t0)
      count = count + 1
   end
   return count, acc, spent, collectgarbage("count"), collections,
      nl.memstats().since_gc, #ballast
end

local linda = lanes.linda()
linda:limit("task", 8)
local h = lanes.gen("*", {required = {"numlu"}}, worker)(linda, how,
                                                       heap == "large")
local a = numlu.zeros(len)
if how == "ranges" then
   linda:send("array", a)
end
for k = 1, 100000 do
   a[k] = k
end
local expected = 0
for t = 1, tasks do
   local i = (t * 997) % (100000 - 100) + 1
   expected = expected + (i + i + 99) * 50
   if how == "ranges" then
      assert(linda:send(wait, "task", {i, i + 99}))
   else
      assert(linda:send(wait, "task", a({i, i + 99})))
   end
end
linda:send("task", false)
local count, acc, spent, kb, collections, since = h[1], h[2], h[3], h[4],
   h[5], h[6]
-- Every Linda call also lets Lua's own collector work, so a small heap
-- sees some collections more
local good
if how == "views" then
   good = collections >= tasks
else
   good = since >= 128 * (tasks - 1)
end
val.check(count == tasks and acc == expected and good,
          string.format("views of a 32 MB array, %-6s worker heap %-5s "
                           .. "(%.0f KB): %d tasks, %.1f us per task, "
                           .. "%d full collections, counter %d bytes", how,
                        heap, kb, count, spent / count * 1e6, collections,
                        since))
