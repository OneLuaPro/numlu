-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-gc: one loop of the threshold GC measurements (design section 6,
-- #54, #200), run in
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
--   temps     200 temporaries of 8 MB (allocated and filled), each
--             reduced with A:sum()
--   off       the same 200 temporaries with the accounting switched off
--             (threshold and cap at math.maxinteger), 8 MB accounted on
--             16 elements, so that the peak fits any machine
--   views     5 million views of 10 elements of one array, one element
--             read from each
--   small     2 million arrays of 4 elements, one element read from each
--   mixed     20 000 times: 200 small Lua tables and one temporary of 1 MB
--             (accounted), so that Lua's own collector completes cycles
--   window    as mixed, but each temporary stays alive for 8 iterations
--             in a ring, so that it dies old in the generational mode
-- Further arguments key=value go to rbuf.gcoptions: threshold, factor,
-- heapfactor (times the Lua heap after the last threshold collection),
-- cap, objcharge (bytes per array object, default 128), guard (off,
-- watch: count Lua's own cycles with a guard object whose __gc marks the
-- end of a cycle; reset: also reset the counter "since the last cycle"
-- there). Numbers in the options may carry the suffix M or G (MiB, GiB).
--
-- Usage: lua gc_loop.lua <place> <work> <heap> [key=value ...]
-- Prints one INFO line (the measurement) and, where the work has a bound,
-- one OK or FAIL line.

local place, work, heap = arg[1] or "main", arg[2] or "temps",
   arg[3] or "small"
local opts, optText = {}, {}
for i = 4, #arg do
   local k, v = arg[i]:match("^(%w+)=(.+)$")
   assert(k, "bad option " .. arg[i])
   local num, unit = v:match("^([%d%.]+)([MG]?)$")
   if num then
      local scale = unit == "G" and 1 << 30 or unit == "M" and 1 << 20 or 1
      v = tonumber(num) * scale
      v = math.tointeger(v) or v
   end
   opts[k] = v
   optText[#optText + 1] = arg[i]
end
if work == "off" then
   opts.threshold, opts.cap = math.maxinteger, math.maxinteger
end

local lanes = require("lanes").configure()
lanes.require("rbuf")
local MB = 1 << 20

-- The loop; runs in the main state or in a lane, returns a record
local function body(where, what, size, options)
   local r = require("rbuf")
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
   local heapPeak = collectgarbage("count")
   local function sample()
      local kb = collectgarbage("count")
      if kb > heapPeak then
         heapPeak = kb
      end
   end
   r.gcoptions(options)
   r.memstats(true)
   local acc, n = 0, 0
   local t0 = now()
   if what == "full" then
      n = 5
      for _ = 1, n do
         collectgarbage()
      end
   elseif what == "temps" then
      n = 200
      for _ = 1, n do
         local b = r.new(1 << 20)
         acc = acc + b:sum()
         sample()
      end
   elseif what == "off" then
      n = 200
      for _ = 1, n do
         local b = r.new(16, 8 << 20)
         acc = acc + b:sum()
         sample()
      end
   elseif what == "views" then
      n = 5000000
      local a = r.new(1000)
      for i = 1, n do
         local v = a:view(1, 10)
         acc = acc + v[1]
         if i % 10000 == 0 then
            sample()
         end
      end
   elseif what == "small" then
      n = 2000000
      for i = 1, n do
         local v = r.new(4)
         acc = acc + v[1]
         if i % 10000 == 0 then
            sample()
         end
      end
   elseif what == "mixed" or what == "window" then
      n = 20000
      local ring = {}
      for i = 1, n do
         local t = {}
         for k = 1, 200 do
            t[k] = {k}
         end
         local b = r.new(16, 1 << 20)
         if what == "window" then
            ring[i % 8 + 1] = b
         end
         acc = acc + b:sum() + #t
         if i % 100 == 0 then
            sample()
         end
      end
      acc = acc + #ring
   else
      error("unknown work " .. tostring(what))
   end
   local dt = now() - t0
   sample()
   local s = r.memstats()
   return {mode = mode, n = n, dt = dt, acc = acc, heap = heapPeak * 1024,
           ballast = #ballast, peakBuffers = s.peak_buffers,
           peakBytes = s.peak_bytes, collections = s.collections,
           cycles = s.cycles, doubles = s.doubles,
           gcopts = r.gcoptions()}
end

local res
if place == "main" then
   res = body(place, work, heap, opts)
else
   local h = lanes.gen("*", {required = {"rbuf"}}, body)(place, work, heap,
                                                         opts)
   res = h[1]
   if type(res) ~= "table" then
      print(string.format("FAIL %s %s %s: lane ended with %s %s", place,
                          work, heap, tostring(h.status), tostring(res)))
      os.exit(1)
   end
end

local o = res.gcopts
local label = string.format("%-8s %-6s %-6s %-16s", place, work, heap,
                            #optText > 0 and table.concat(optText, " ")
                               or "default")
if work == "full" then
   print(string.format("INFO %s %s: %.3f ms per full collection, Lua heap "
                          .. "%.2f MB", label, res.mode, res.dt / res.n * 1e3,
                       res.heap / MB))
   return
end
print(string.format("INFO %s %s: %.2f us per iteration, peak %d buffers "
                       .. "(%.0f MB), Lua heap up to %.2f MB, %d threshold "
                       .. "collections%s", label, res.mode,
                    res.dt / res.n * 1e6, res.peakBuffers,
                    res.peakBytes / MB, res.heap / MB, res.collections,
                    o.guard ~= "off" and string.format(
                       ", %d own cycles of Lua, %d collections soon after "
                          .. "one", res.cycles, res.doubles) or ""))

-- Bounds: the trigger of design section 6 (with the heap candidate)
-- plus what one iteration can add before the next test
local trigger = math.max(o.threshold, o.factor * res.peakBytes,
                         o.heapfactor * res.heap)
trigger = math.min(trigger, o.cap)
local bound, value, unit
if work == "temps" then
   bound, value, unit = trigger + 2 * (8 * MB + o.objcharge),
      res.peakBytes, "bytes"
elseif work == "small" and o.objcharge > 0 then
   bound, value, unit = trigger / (32 + o.objcharge) + 2,
      res.peakBuffers, "buffers"
end
if bound then
   print(string.format("%s %s: peak %.0f %s, bound %.0f (trigger %.0f MB)",
                       value <= bound and "OK  " or "FAIL", label, value,
                       unit, bound, trigger / MB))
end
