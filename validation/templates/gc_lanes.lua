-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-gc: the threshold GC with lanes and a stopped collector (design
-- section 6, #54, #151, #200), in the main state of lua.exe ("main",
-- generational) or in a lane ("lane", incremental):
--   hold   a second lane holds an array of 8 GB (accounted, see rbuf.c)
--          while the loop makes 1000 temporaries of 8 MB (accounted) and
--          reduces each; the live bytes of the trigger
--          min(max(threshold, factor x live bytes), cap) are process-wide
--          and include the 8 GB, so with a factor the cap limits the
--          garbage of the loop. Arguments: factor (default 0) and cap
--          (default 1 GB, "off" for math.maxinteger).
--   stop   collectgarbage("stop") switches the threshold GC off (100
--          temporaries stay alive), "restart" on again (the next call
--          collects), and a Linda call restarts a stopped collector.
--
-- Usage: lua gc_lanes.lua hold <main|lane> [factor] [cap|off]
--        lua gc_lanes.lua stop <main|lane>
-- Prints one INFO line and OK or FAIL lines.

local what, place = arg[1] or "hold", arg[2] or "main"
local factor = tonumber(arg[3]) or 0
local capOff = arg[4] == "off"
local lanes = require("lanes").configure()
lanes.require("rbuf")
local MB, GB = 1 << 20, 1 << 30
local block = 8 * MB

local function holder(l)
   local r = require("rbuf")
   local big = r.new(16, 8 << 30)
   l:send("ready", true)
   l:receive("done")
   return big:sum()
end

local function loop(f, cap)
   local r = require("rbuf")
   r.gcoptions{factor = f, cap = cap}
   r.memstats(true)
   local acc = 0
   for _ = 1, 1000 do
      local b = r.new(16, 8 << 20)
      acc = acc + b:sum()
   end
   local s = r.memstats()
   return s.peak_bytes, s.collections, r.gcoptions(), acc
end

local function stopped(l)
   local r = require("rbuf")
   local acc = 0
   collectgarbage()
   r.memstats(true)
   collectgarbage("stop")
   for _ = 1, 100 do
      local b = r.new(16, 8 << 20)
      acc = acc + b:sum()
   end
   local s1 = r.memstats()
   collectgarbage("restart")
   local b = r.new(16, 8 << 20)
   acc = acc + b:sum()
   local s2 = r.memstats()
   collectgarbage("stop")
   local before = collectgarbage("isrunning")
   l:send("k", 1)
   local after = collectgarbage("isrunning")
   collectgarbage("restart")
   return {s1.collections, s1.live_buffers, s2.collections,
           s2.live_buffers, before, after, acc}
end

local function call(f, ...)
   if place == "main" then
      return f(...)
   end
   local h = lanes.gen("*", {required = {"rbuf"}}, f)(...)
   local res = table.pack(h:join())
   if res[1] ~= true then
      print(string.format("FAIL %s %s: lane failed: %s", what, place,
                          tostring(res[2])))
      os.exit(1)
   end
   return table.unpack(res, 2, res.n)
end

local function check(ok, text)
   print((ok and "OK   " or "FAIL ") .. text)
end

local mode
do
   local m = collectgarbage("incremental")
   collectgarbage(m)
   mode = place == "main" and m or "incremental"
end
local linda = lanes.linda()

if what == "hold" then
   local h = lanes.gen("*", {required = {"rbuf"}}, holder)(linda)
   linda:receive("ready")
   local cap = capOff and math.maxinteger or GB
   local peak, collections, o = call(loop, factor, cap)
   linda:send("done", true)
   h:join()
   local held = 8 * GB
   local garbage = peak - held
   -- The test passes once "since" exceeds max(threshold, f (held + since))
   local trigger = math.max(o.threshold,
                            factor < 1 and factor * held / (1 - factor)
                               or math.huge)
   trigger = math.min(trigger, o.cap)
   local label = string.format("hold %-4s %s factor %.2f cap %s", place,
                               mode, factor, capOff and "off" or "1 GB")
   print(string.format("INFO %s: peak garbage of the loop %.0f MB, %d "
                          .. "threshold collections", label, garbage / MB,
                       collections))
   check(garbage <= trigger + 2 * (block + o.objcharge),
         string.format("%s: garbage %.0f MB, bound %.0f MB", label,
                       garbage / MB, trigger / MB + 16))
elseif what == "stop" then
   local r = call(stopped, linda)
   local label = string.format("stop %-4s %s", place, mode)
   print(string.format("INFO %s: stopped %d collections and %d live "
                          .. "buffers after 100 temporaries; after restart "
                          .. "%d collections, %d live", label, r[1], r[2],
                       r[3], r[4]))
   check(r[1] == 0 and r[2] >= 100,
         label .. ": no threshold collection while stopped")
   check(r[3] == 1 and r[4] <= 2,
         label .. ": the first call after restart collects")
   check(r[5] == false and r[6] == true,
         label .. ": a Linda call restarts a stopped collector")
else
   error("unknown measurement " .. tostring(what))
end
