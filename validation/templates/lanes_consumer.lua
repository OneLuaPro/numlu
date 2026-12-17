-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes: peak of live buffers when a producer lane sends n blocks of
-- 8 MB (accounted, see rbuf.c) through a Linda (limit 4) to
--   reduce     a consumer that only reduces each block (A:sum());
--   elements   a consumer that only reads two elements (A[1], A[#A]);
--   forward-*  a lane that forwards each block through a second Linda to
--              a reducing consumer: plain, close (local blk <close>),
--              record, record-close (local d <close> = rec.data),
--              record-free (rec.data:free() after send), touch (one
--              A:sum() before forwarding).
-- With the charge of received arrays (#201, #202) a consumer holds at
-- most the trigger amount (64 MB = 8 blocks); with "nocharge" the
-- consumer state never charges them. A forwarding lane calls nothing
-- from rbuf and holds every block unless it closes or frees it (#203).
--
-- Usage: lua lanes_consumer.lua <mode> [nocharge] [n]
-- Prints one line starting with OK (peak within the bound of 64 buffers),
-- FAIL (bound exceeded) or INFO (the cases expected to hold everything).

local mode = arg[1] or "reduce"
local charge = arg[2] ~= "nocharge"
local n = math.tointeger(tonumber(arg[charge and 2 or 3])) or 20000
local lanes = require("lanes").configure()
local rbuf = lanes.require("rbuf")
local blockBytes = 8 * 1024 * 1024
local bound = 64

local function producer(l, count, record)
   local r = require("rbuf")
   for i = 1, count do
      local b = r.new(16, 8 * 1024 * 1024)
      if record then
         l:send("d", {data = b, t = i})
      else
         l:send("d", b)
      end
   end
   l:send("d", false)
   return true
end

local function consumer(l, how, record, chargeOn)
   local r = require("rbuf")
   r.gcoptions{charge = chargeOn}
   local count, acc = 0, 0
   while true do
      local _, b = l:receive("d")
      if not b then
         break
      end
      if record then
         b = b.data
      end
      if how == "elements" then
         acc = acc + b[1] + b[#b]
      else
         acc = acc + b:sum()
      end
      count = count + 1
   end
   local s = r.memstats()
   return count, acc, s.collections, s.charged
end

local function forwarder(la, lb, variant)
   local r = require("rbuf")
   local count = 0
   while true do
      if variant == "plain" or variant == "record" then
         local _, b = la:receive("d")
         lb:send("d", b)
         if not b then
            break
         end
      elseif variant == "close" then
         local _, b <close> = la:receive("d")
         lb:send("d", b)
         if not b then
            break
         end
      elseif variant == "record-close" then
         local _, rec = la:receive("d")
         lb:send("d", rec)
         if not rec then
            break
         end
         local d <close> = rec.data -- luacheck: no unused
      elseif variant == "record-free" then
         local _, rec = la:receive("d")
         lb:send("d", rec)
         if not rec then
            break
         end
         rec.data:free()
      elseif variant == "touch" then
         local _, b = la:receive("d")
         if b then
            b:sum()
         end
         lb:send("d", b)
         if not b then
            break
         end
      end
      count = count + 1
   end
   return count, collectgarbage("count"), r.memstats().collections
end

local function newLane(f)
   return lanes.gen("*", {required = {"rbuf"}}, f)
end

rbuf.memstats(true)
local t0 = lanes.now_secs()
local fwd = mode:match("^forward%-(.+)$")
local record = mode:find("record", 1, true) ~= nil
local la = lanes.linda()
la:limit("d", 4)
local prod = newLane(producer)(la, n, record)
local cons, fw
if fwd then
   local lb = lanes.linda()
   lb:limit("d", 4)
   fw = newLane(forwarder)(la, lb, fwd)
   cons = newLane(consumer)(lb, "reduce", record, charge)
else
   cons = newLane(consumer)(la, mode, record, charge)
end
local count, acc, collections, charged = cons[1], cons[2], cons[3],
   cons[4]
assert(prod[1] == true and count == n, tostring(cons[1]))
local expected = mode == "elements" and 17 * n or 136 * n
local peak = rbuf.memstats().peak_buffers
local line = string.format("%-20s %-8s n %d: peak live %5d (%d MB), "
                              .. "consumer collections %d, charged %d",
                           mode, charge and "charge" or "nocharge", n,
                           peak, peak * blockBytes // (1024 * 1024),
                           collections, charged)
if fw then
   line = line .. string.format(", forwarder heap %.0f KB, collections %d",
                                fw[2], fw[3])
end
line = line .. string.format(", %.1f s", lanes.now_secs() - t0)
assert(acc == expected, "wrong sums")
local holdsAll = not charge or fwd == "plain" or fwd == "record"
if holdsAll then
   print("INFO " .. line)
else
   print((peak <= bound and "OK   " or "FAIL ") .. line)
end
