-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes: error paths when sending arrays (design section 6). A send
-- that fails after the array was cloned, a full Linda, a receiving lane
-- without numlu. Nothing may leak: after the keeper GC
-- (lanes.collectgarbage) the count of live buffers is back to 0.
--
-- Usage: lua lanes_errors.lua <keepers_gc_threshold>
-- Prints one line per check, starting with OK or FAIL.

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local threshold = math.tointeger(tonumber(arg[1])) or -1
local lanes = require("lanes").configure{keepers_gc_threshold = threshold}
local numlu = lanes.require("numlu")

local function check(name, ok, detail)
   val.check(ok, string.format("threshold %2d %s  (%s)", threshold, name,
                               detail))
end

local function live()
   val.collect()
   return numlu.memstats().live_buffers
end

-- Count after the keeper GC; a lane whose creation failed releases its
-- state, and the clones in it, a little later in its own thread
local function settled()
   local t0 = lanes.now_secs()
   repeat
      lanes.collectgarbage()
      if live() == 0 then
         break
      end
      lanes.sleep(0.01)
   until lanes.now_secs() - t0 > 2
   return live(), lanes.now_secs() - t0
end

local function short(err)
   return val.message(err):sub(1, 70)
end

local linda = lanes.linda()
local co = coroutine.create(print)

-- A coroutine cannot be transferred: the array before it in the same
-- call is already cloned into the keeper when the copy fails
local sends = {
   {"send(k, A, coroutine)", function()
       return linda:send("k", numlu.zeros(3), co)
   end},
   {"send(k, {A, coroutine})", function()
       return linda:send("k", {numlu.zeros(3), co})
   end},
   {"set(k, A, coroutine)", function()
       return linda:set("k", numlu.zeros(3), co)
   end},
}
for _, c in ipairs(sends) do
   local ok, err = pcall(c[2])
   local before = live()
   local after, secs = settled()
   check("failed " .. c[1], not ok and after == 0 and linda:count("k")
            == nil, string.format("live %d, after keeper GC %d (%.0f ms): "
                                     .. "%s", before, after, secs * 1000,
                                  short(err)))
end

-- A full Linda: the second send times out; its keeper copy waits for
-- the keeper GC like that of a failed send
do
   linda:limit("q", 1)
   local first = linda:send("q", numlu.zeros(3))
   local second, why = linda:send(0, "q", numlu.zeros(3))
   local held = live()
   linda:set("q")
   local after = settled()
   check("send on a full Linda", first == true and not second
            and after == 0, string.format("second send %s %s, "
                                              .. "live while full %d",
                                              tostring(second), why, held))
end

-- A lane without numlu cannot receive an array
do
   linda:send("e", numlu.zeros(3))
   local h = lanes.gen("*", function(l)
      local _, v = l:receive(1, "e")
      return v
   end)(linda)
   local _, err = h:join()
   h = nil -- luacheck: no unused
   local before = live()
   local after, secs = settled()
   check("receive in a lane without numlu", err ~= nil and after == 0,
         string.format("live %d, after keeper GC %d (%.0f ms): %s", before,
                       after, secs * 1000, short(err)))
end

-- A lane whose arguments cannot be copied: the arrays copied before the
-- failure sit in the state of the lane, which never runs, until its
-- thread closes it. The main state collects the failed lane's handle at
-- once (before the lane's thread has ended) or later. With the lanes
-- fork c78fb73 the first left that state open until the process ended
-- (a race in lanes, fixed in dbba8ef).
for _, early in ipairs{false, true} do
   local gen = lanes.gen("*", {required = {"numlu"}}, function()
      return true
   end)
   local failed, rounds = 0, val.count(5, 20)
   for _ = 1, rounds do
      if not pcall(gen, numlu.zeros(3), co) then
         failed = failed + 1
      end
      if early then
         live()
      end
      lanes.sleep(0.05)
   end
   local after, secs = settled()
   check(string.format("failed lane(A, coroutine) x %d, handle collected "
                          .. "%s", rounds, early and "at once" or "later"),
         failed == rounds and after == 0,
         string.format("%d failed, live after keeper GC %d (%.0f ms)",
                       failed, after, secs * 1000))
end
