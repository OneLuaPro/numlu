-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes: arrays passed between lanes directly (lane arguments, return
-- values) and through a Linda (send/receive, receive_batched, set/get),
-- plain and in records; a view, a freed array, the same array twice in
-- one send. After every case the count of live buffers is back to where
-- it was (design section 6, #71, #105, #118).
--
-- Usage: lua lanes_transfer.lua
-- Prints one line per check, starting with OK or FAIL.

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local lanes = require("lanes").configure()
local numlu = lanes.require("numlu")
local sum = val.sum

local function check(name, ok, detail)
   val.check(ok, name .. (detail and ("  (" .. detail .. ")") or ""))
end

local function live()
   val.collect()
   return numlu.memstats().live_buffers
end

local function newLane(f)
   return lanes.gen("*", {required = {"numlu"}}, f)
end

-- Lane argument and return values: the lane gets a clone (charged on its
-- first call), returns a sum, a view and the array itself
do
   local a = numlu.seq(1, 10)
   local h = newLane(function(x)
      local nl = require("numlu")
      local before = nl.memstats().since_gc
      local s = sum(x)
      return s, x({2, 3}), x, nl.memstats().since_gc - before
   end)(a)
   local s, v, back, charged = h[1], h[2], h[3], h[4]
   check("lane argument, return values",
         s == 55 and sum(v) == 5 and back[10] == 10
            and charged == 80 + 128 + 128,
         string.format("sum %s, view sum %s, %s bytes charged in "
                          .. "the lane",
                       s, sum(v), charged))
   a = nil -- luacheck: no unused
end
check("count after the direct transfer", live() == 0,
      "live " .. live())

-- Through a Linda in both directions, plain and in a record
local linda = lanes.linda()
local wait = val.wait
do
   local h = newLane(function(l)
      local _, x = l:receive(wait, "in")
      local _, rec = l:receive(wait, "in")
      l:send("out", x({1, 2}))
      l:send("out", {data = rec.data, t = rec.t + 1})
      return true
   end)(linda)
   local a = numlu.seq(1, 4)
   linda:send("in", a)
   linda:send("in", {data = a, t = 1})
   local _, v = linda:receive(wait, "out")
   local _, rec = linda:receive(wait, "out")
   check("Linda send/receive, plain and record",
         h[1] == true and sum(v) == 3 and sum(rec.data) == 10
            and rec.t == 2)
   a = nil -- luacheck: no unused
end
check("count after send/receive", live() == 0, "live " .. live())

-- receive_batched, the same array twice in one send and in one table
do
   local a, b = numlu.seq(1, 3), numlu.seq(1, 5)
   linda:send("k", a, b, a)
   local _, x, y, z = linda:receive_batched("k", 3)
   linda:send("k", {a, {a}, [a] = b})
   local _, t = linda:receive("k")
   check("receive_batched, duplicates in one send and one table",
         rawequal(x, z) and not rawequal(x, y) and sum(x) == 6
            and sum(y) == 15 and rawequal(t[1], t[2][1])
            and sum(t[t[1]]) == 15)
   a, b = nil, nil -- luacheck: no unused
end
lanes.collectgarbage()
check("count after duplicates (with keeper GC)", live() == 0,
      "live " .. live())

-- set/get: the keeper copy stays until the slot is overwritten or
-- cleared and the keeper collects (design #105)
do
   local a = numlu.seq(1, 6)
   linda:set("slot", a)
   local _, g = linda:get("slot")
   a = nil -- luacheck: no unused
   local held = live()
   linda:set("slot")
   lanes.collectgarbage()
   check("set/get", sum(g) == 21 and held == 1,
         "live while the slot holds it " .. held)
end
check("count after set/get and keeper GC", live() == 0,
      "live " .. live())

-- A view keeps its buffer alive after the original is dropped
do
   local a = numlu.seq(1, 8)
   local v = a({3, 4})
   a = nil -- luacheck: no unused
   live()
   local h = newLane(function(x)
      return sum(x)
   end)(v)
   check("view of a dropped array, sent to a lane", h[1] == 7)
end
check("count after the view", live() == 0, "live " .. live())

-- A freed array can still be sent; the receiver gets an unusable object
do
   local a = numlu.seq(1, 2)
   local freed = a:free()
   linda:send("f", a)
   local _, r = linda:receive("f")
   local ok, err = pcall(function()
      return sum(r)
   end)
   check("freed array sent through a Linda", freed and not ok
            and tostring(err):find("released", 1, true) ~= nil,
         val.message(err))
end
check("count at the end", live() == 0, "live " .. live())
