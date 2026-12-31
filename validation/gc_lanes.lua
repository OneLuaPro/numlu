-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-gc: the threshold GC with lanes and a stopped collector (design
-- section 6, #54, #151, #200, #212), in the main state of lua.exe
-- ("main", generational) or in a lane ("lane", incremental):
--   hold   a second lane holds an array of 64 MB while the loop makes
--          temporaries of 1 MB with a threshold of 8 MB: the trigger
--          max(threshold, factor x Lua heap) looks only at the state's own
--          garbage, so the memory of the other lane does not raise it
--   cap    the loop keeps 200 000 small tables (about 13 MB), so that
--          with the factor 8 the trigger would be about 100 MB; the cap of
--          16 MB limits it
--   stop   collectgarbage("stop") switches the threshold GC off (100
--          temporaries stay alive), "restart" on again (the next call
--          collects), and a Linda call restarts a stopped collector.
--
-- Usage: lua gc_lanes.lua <hold|cap|stop> <main|lane>
-- Prints one INFO line and OK or FAIL lines.

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local what, place = arg[1] or "hold", arg[2] or "main"
local lanes = require("lanes").configure()
lanes.require("numlu")
local MB = 1 << 20

local wait = val.wait

local function holder(l)
   local big = require("numlu").ones(8 << 20)
   l:send("ready", true)
   l:receive(wait, "done")
   return big[1] + big[#big]
end

-- Peak of the garbage of n temporaries of 1 MB
local function loop(options, tables, n)
   local nl = require("numlu")
   local ballast = {}
   for i = 1, tables do
      ballast[i] = {i}
   end
   collectgarbage()
   nl.gcoptions(options)
   local held = nl.memstats{reset = true}.live_bytes
   for i = 1, n do
      local b = nl.full({131072}, i)
      assert(b:equal(b))
   end
   return nl.memstats().peak_bytes - held, #ballast
end

-- 100 temporaries with a stopped collector, one after "restart", then a
-- Linda call with a stopped collector
local function stopped(l)
   local nl = require("numlu")
   nl.gcoptions{threshold = 8 << 20, factor = 0}
   collectgarbage()
   collectgarbage("stop")
   for i = 1, 100 do
      local b = nl.full({131072}, i)
      assert(b:equal(b))
   end
   local alive = nl.memstats().live_buffers
   collectgarbage("restart")
   local b = nl.full({131072}, 1)
   assert(b:equal(b))
   local after = nl.memstats().live_buffers
   collectgarbage("stop")
   local before = collectgarbage("isrunning")
   l:send("k", 1)
   local running = collectgarbage("isrunning")
   collectgarbage("restart")
   return alive, after, before, running
end

local function call(f, ...)
   if place == "main" then
      return f(...)
   end
   local h = lanes.gen("*", {required = {"numlu"}}, f)(...)
   local res = table.pack(h:join())
   if res[1] ~= true then
      val.check(false, string.format("%s %s: lane failed: %s", what, place,
                                     tostring(res[2])))
      os.exit(1)
   end
   return table.unpack(res, 2, res.n)
end

local linda = lanes.linda()

if what == "hold" or what == "cap" then
   local options = {threshold = 8 * MB, factor = 0}
   local tables, limit, h = 0, 8 * MB, nil
   if what == "hold" then
      h = lanes.gen("*", {required = {"numlu"}}, holder)(linda)
      assert(linda:receive(wait, "ready"), "the lane does not answer")
   else
      options.factor, options.cap = 8, 16 * MB
      tables, limit = 200000, 16 * MB
   end
   local peak = call(loop, options, tables, 200)
   if h then
      linda:send("done", true)
      assert(h[1] == 2)
   end
   val.check(peak >= limit / 2 and peak <= limit + 2 * (MB + 128),
             string.format("%s %-4s: peak of the garbage %.1f MB, trigger "
                              .. "%d MB", what, place, peak / MB,
                           limit // MB))
elseif what == "stop" then
   local alive, after, before, running = call(stopped, linda)
   local label = string.format("stop %-4s", place)
   val.check(alive >= 100, string.format("%s: %d live buffers after 100 "
                                            .. "temporaries while stopped",
                                         label, alive))
   val.check(after <= 2, string.format("%s: the first calls after "
                                          .. "restart collect, %d live",
                                       label, after))
   val.check(before == false and running == true,
             label .. ": a Linda call restarts a stopped collector")
else
   error("unknown measurement " .. tostring(what))
end
