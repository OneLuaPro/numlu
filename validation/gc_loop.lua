-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-gc: one loop of the threshold GC measurements (design section 6,
-- #54, #200, #212, #253), run in
--   main      the main state of lua.exe (lua.c switches it to the
--             generational collector)
--   lane      a lane (lane states collect incrementally)
--   lane-gen  a lane that calls collectgarbage("generational") first
-- with a Lua heap that is
--   small     only what the loop needs (well under 1 MB)
--   medium    plus 200 000 small tables (about 13 MB) that stay alive
--   large     plus 2 million small tables (about 130 MB)
-- The work:
--   full      five full collections, timed (collectgarbage())
--   temps     200 temporaries of 1 MB, each held as an operand (A:equal(A))
--   off       the same 200 temporaries with numlu's collection switched
--             off (threshold and cap at math.maxinteger)
--   views     views of 10 elements of one array, one element read from
--             each
--   small     arrays of 4 elements, one element read from each
-- Further arguments key=value go to numlu.gcoptions: threshold, factor
-- (times the Lua heap after numlu's last collection), cap. Numbers may
-- carry the suffix M or G (MiB, GiB). Without them the loop of the
-- temporaries has the threshold 8M and the factor 0, the others numlu's
-- defaults.
--
-- Usage: lua gc_loop.lua <place> <work> <heap> [key=value ...]
-- Prints one INFO line (the measurement) and, where the work has a bound,
-- one OK or FAIL line.

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local place, work, heap = arg[1] or "main", arg[2] or "temps",
   arg[3] or "small"
local opts, optText = {}, {}
if work == "temps" then
   opts.threshold, opts.factor = 8 << 20, 0
end
for i = 4, #arg do
   local k, v = arg[i]:match("^(%w+)=(.+)$")
   assert(k, "bad option " .. arg[i])
   local num, unit = v:match("^([%d%.]+)([MG]?)$")
   local scale = unit == "G" and 1 << 30 or unit == "M" and 1 << 20 or 1
   v = tonumber(num) * scale
   opts[k] = math.tointeger(v) or v
   optText[#optText + 1] = arg[i]
end
if work == "off" then
   opts.threshold, opts.cap = math.maxinteger, math.maxinteger
end
local iterations = {full = 5, temps = 200, off = 200,
                    views = val.count(200000, 5000000),
                    small = val.count(200000, 2000000)}

local lanes = require("lanes").configure()
lanes.require("numlu")
local MB = 1 << 20

-- The loop; runs in the main state or in a lane, returns a record
local function body(where, what, size, options, n)
   local nl = require("numlu")
   local now = require("lanes").now_secs
   if where == "lane-gen" then
      collectgarbage("generational")
   end
   local ballast = {}
   if size ~= "small" then
      for i = 1, size == "large" and 2000000 or 200000 do
         ballast[i] = {i}
      end
   end
   collectgarbage()
   collectgarbage()
   local mode = collectgarbage("incremental")
   collectgarbage(mode)
   local start = collectgarbage("count")
   local heapPeak = start
   local function sample()
      local kb = collectgarbage("count")
      if kb > heapPeak then
         heapPeak = kb
      end
   end
   nl.gcoptions(options)
   nl.memstats{reset = true}
   local acc, collections, before = 0, 0, nl.memstats().since_gc
   local t0 = now()
   -- the counter falls only when numlu has collected
   local function look()
      sample()
      local since = nl.memstats().since_gc
      if since < before then
         collections = collections + 1
      end
      before = since
   end
   if what == "full" then
      for _ = 1, n do
         collectgarbage()
      end
   elseif what == "temps" or what == "off" then
      for i = 1, n do
         local b = nl.full({131072}, i)
         assert(b:equal(b))
         acc = acc + b[1]
         look()
      end
   elseif what == "views" then
      local a = nl.ones(1000)
      for i = 1, n do
         local v = a({1, 10})
         acc = acc + v[1]
         if i % 1000 == 0 then
            look()
         end
      end
   elseif what == "small" then
      for i = 1, n do
         local v = nl.ones(4)
         acc = acc + v[1]
         if i % 1000 == 0 then
            look()
         end
      end
   else
      error("unknown work " .. tostring(what))
   end
   local dt = now() - t0
   sample()
   local s = nl.memstats()
   return {mode = mode, dt = dt, acc = acc, heap = heapPeak * 1024,
           start = start * 1024,
           ballast = #ballast, peakBuffers = s.peak_buffers,
           peakBytes = s.peak_bytes, collections = collections,
           gcopts = nl.gcoptions()}
end

local res
if place == "main" then
   res = body(place, work, heap, opts, iterations[work])
else
   local h = lanes.gen("*", {required = {"numlu"}}, body)(
      place, work, heap, opts, iterations[work])
   res = h[1]
   if type(res) ~= "table" then
      val.check(false, string.format("%s %s %s: lane ended with %s %s",
                                     place, work, heap, tostring(h.status),
                                     tostring(res)))
      os.exit(1)
   end
end

local n, o = iterations[work], res.gcopts
local label = string.format("%-8s %-6s %-6s %-14s", place, work, heap,
                            #optText > 0 and table.concat(optText, " ")
                               or "default")
if work == "full" then
   val.info(string.format("%s %s: %.3f ms per full collection, Lua heap "
                             .. "%.2f MB", label, res.mode,
                          res.dt / n * 1e3, res.heap / MB))
   return
end
val.info(string.format("%s %s: %.2f us per iteration, peak %d buffers "
                          .. "(%.1f MB), Lua heap up to %.2f MB, %d "
                          .. "collections seen", label, res.mode,
                       res.dt / n * 1e6, res.peakBuffers,
                       res.peakBytes / MB, res.heap / MB, res.collections))

-- Bounds: the trigger of design section 6 plus what one iteration can add
-- before the next test
local trigger = math.min(math.max(o.threshold, o.factor * res.heap), o.cap)
local bound, value, unit
if work == "temps" then
   -- the heap before the loop is a lower bound of the one numlu measured;
   -- half of it leaves room for collections that Lua starts itself
   local lower = math.min(math.max(o.threshold, o.factor * res.start), o.cap)
   if res.mode == "incremental" and lower < n * MB then
      val.check(res.peakBytes >= lower / 2,
                string.format("%s: peak %.0f MB, trigger at least %.0f MB",
                              label, res.peakBytes / MB, lower / MB))
   end
   bound, value, unit = trigger + 2 * (MB + 128), res.peakBytes, "bytes"
elseif work == "small" then
   bound, value, unit = trigger / (32 + 128) + 2, res.peakBuffers,
      "buffers"
elseif work == "views" then
   -- 128 bytes charged for each, less than 256 bytes of the Lua heap
   bound, value, unit = 2 * trigger + 2 * res.start, res.heap,
      "bytes of the Lua heap"
end
if bound then
   val.check(value <= bound and res.acc > 0,
             string.format("%s: peak %.0f %s, bound %.0f (trigger %.0f "
                              .. "MB)", label, value, unit, bound,
                           trigger / MB))
end
