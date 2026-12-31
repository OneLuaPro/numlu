-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes: peak of live buffers when a producer lane sends n blocks of
-- 64 KB through a Linda (limit 4) to
--   reduce     a consumer that holds each block as an operand
--              (A:equal(A)), as a reduction does;
--   elements   a consumer that only reads two elements (A[1], A[#A]);
--   forward-*  a lane that forwards each block through a second Linda to
--              a reducing consumer: plain, close (local blk <close>),
--              record, record-close (local d <close> = rec.data),
--              record-free (rec.data:free() after send), touch (reads
--              one element before forwarding).
-- Every lane sets the trigger of numlu's collection to 512 KB = 8 blocks.
-- With the charge of received arrays (#201, #202) a consumer holds at
-- most that amount. A forwarding lane calls nothing from numlu and holds
-- every block until Lua's own collector runs, unless it closes or frees
-- it (#203).
--
-- Usage: lua lanes_consumer.lua <mode> [n]
-- Prints one line starting with OK (peak within the bound), FAIL (bound
-- exceeded) or INFO (the cases expected to hold everything).

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local mode = arg[1] or "reduce"
local n = math.tointeger(tonumber(arg[2])) or val.count(1000, 20000)
local lanes = require("lanes").configure()
local numlu = lanes.require("numlu")
local len = 8192                -- float64 elements, 64 KB
local trigger = 8 * len * 8
-- trigger amounts of producer, forwarder and consumer, the slots of two
-- Lindas and what each lane works on
local bound = 40

-- Linda operations that give up, so that a lane that has failed ends the
-- others too
local wait = val.wait

local function put(l, v)
   assert(l:send(wait, "d", v), "nobody receives")
end

local function take(l)
   local key, v = l:receive(wait, "d")
   assert(key == "d", "nobody sends")
   return v
end

local function producer(l, count, record, elements, threshold)
   local nl = require("numlu")
   nl.gcoptions{threshold = threshold, factor = 0}
   for i = 1, count do
      local b = nl.full({elements}, i)
      if record then
         put(l, {data = b, t = i})
      else
         put(l, b)
      end
   end
   put(l, false)
   return true
end

local function consumer(l, how, record, threshold)
   local nl = require("numlu")
   nl.gcoptions{threshold = threshold, factor = 0}
   local count, acc, collections, before = 0, 0, 0, 0
   while true do
      local b = take(l)
      if not b then
         break
      end
      if record then
         b = b.data
      end
      if how ~= "elements" then
         assert(b:equal(b))
      end
      acc = acc + b[1] + b[#b]
      count = count + 1
      -- the counter falls only when numlu has collected
      local since = nl.memstats().since_gc
      if since < before then
         collections = collections + 1
      end
      before = since
   end
   return count, acc, collections
end

local function forwarder(la, lb, variant, threshold)
   local nl = require("numlu")
   nl.gcoptions{threshold = threshold, factor = 0}
   local count = 0
   while true do
      if variant == "plain" or variant == "record" then
         local b = take(la)
         put(lb, b)
         if not b then
            break
         end
      elseif variant == "close" then
         local b <close> = take(la)
         put(lb, b)
         if not b then
            break
         end
      elseif variant == "record-close" then
         local rec = take(la)
         put(lb, rec)
         if not rec then
            break
         end
         local d <close> = rec.data -- luacheck: no unused
      elseif variant == "record-free" then
         local rec = take(la)
         put(lb, rec)
         if not rec then
            break
         end
         rec.data:free()
      elseif variant == "touch" then
         local b = take(la)
         if b then
            assert(b[1] == b[#b])
         end
         put(lb, b)
         if not b then
            break
         end
      end
      count = count + 1
   end
   return count, collectgarbage("count")
end

local function newLane(f)
   return lanes.gen("*", {required = {"numlu"}}, f)
end

numlu.memstats{reset = true}
local t0 = lanes.now_secs()
local fwd = mode:match("^forward%-(.+)$")
local record = mode:find("record", 1, true) ~= nil
local la = lanes.linda()
la:limit("d", 4)
local prod = newLane(producer)(la, n, record, len, trigger)
local cons, fw
if fwd then
   local lb = lanes.linda()
   lb:limit("d", 4)
   fw = newLane(forwarder)(la, lb, fwd, trigger)
   cons = newLane(consumer)(lb, "reduce", record, trigger)
else
   cons = newLane(consumer)(la, mode, record, trigger)
end
local count, acc, collections = cons[1], cons[2], cons[3]
assert(prod[1] == true and count == n, tostring(cons[1]))
assert(acc == n * (n + 1), "wrong elements")
local peak = numlu.memstats().peak_buffers
local line = string.format("%-20s n %d: peak live %5d of 64 KB, consumer "
                              .. "collections %d", mode, n, peak,
                           collections)
if fw then
   line = line .. string.format(", forwarder heap %.0f KB", fw[2])
end
line = line .. string.format(", %.1f s", lanes.now_secs() - t0)
if fwd == "plain" or fwd == "record" then
   val.info(line)
else
   val.check(peak <= bound, line)
end
