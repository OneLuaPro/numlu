-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- lanes_long_spec.lua - long loops of arrays through lanes and Lindas
-- (task test-lanes, design section 6, #40, #193, #195, #201 to #203,
-- #255): consumers that only reduce or only read elements, forwarding
-- lanes with <close> (blocks and records), lanes whose results the main
-- state takes, producer lanes, a Linda slot overwritten with set, lanes that
-- fail or are cancelled while they hold arrays, and finalizers at the end
-- of a lane. Every test starts and ends with numlu's counters at 0
-- (numlu.memstats: no live buffer in the whole process) and bounds the
-- peak of the live buffers; the loops that start many lanes also check
-- that the private memory of the process (numlu.__testprocess) does not
-- grow after a first run. Runs in a process of its own against the test
-- copy of the module (src/binding/hooks/), whose numlu.__testuse(A) holds
-- an operand as a reduction will. CTest test test_busted_lanes_long,
-- label "long", not under ThreadSanitizer (test/lua/CMakeLists.txt);
-- exit code 77 (skipped) if lanes is not installed next to the
-- interpreter.
--
-- Environment:
--   NUMLU_TEST_ROUNDS    a whole number r >= 1 (default 1): every loop
--                        runs 1 + 3 r times, for a longer run by hand:
--                        NUMLU_TEST_ROUNDS=20 ctest -R lanes_long
--   NUMLU_TEST_WAIT      the seconds a Linda call or a cancel waits
--                        before the test fails (default 30; longer under
--                        valgrind)
--   NUMLU_TEST_SANITIZE  set by CTest to NUMLU_SANITIZE; with "address"
--                        in it the memory of the process is only
--                        printed, because ASan keeps freed memory in its
--                        quarantine, and the last test is left out,
--                        because LeakSanitizer rightly reports the arrays
--                        it leaves behind

require "nlspec"

local okLanes, lanes = pcall(require, "lanes")
if not okLanes then
   print("lanes_long_spec.lua: skipped, lanes is not installed next to "
            .. "the interpreter: " .. tostring(lanes))
   os.exit(77, true)
end
-- a collector step in the keeper after every Linda operation, so that a
-- copy that linda:set dropped is freed within a few operations (the
-- lanes page of the manual recommends it for large arrays in Lindas)
lanes = lanes.configure{keepers_gc_threshold = 0}
local numlu = lanes.require "numlu"

local rounds = 1
do
   local text = os.getenv("NUMLU_TEST_ROUNDS")
   if text and text ~= "" then
      rounds = math.tointeger(tonumber(text))
      if not rounds or rounds < 1 then
         error("lanes_long_spec.lua: NUMLU_TEST_ROUNDS must be a whole "
                  .. "number >= 1, got '" .. text .. "'")
      end
   end
end
local WAIT = 30
do
   local text = os.getenv("NUMLU_TEST_WAIT")
   if text and text ~= "" then
      WAIT = tonumber(text)
      if not WAIT or WAIT <= 0 then
         error("lanes_long_spec.lua: NUMLU_TEST_WAIT must be a number > 0, "
                  .. "got '" .. text .. "'")
      end
   end
end
local asan =
   (os.getenv("NUMLU_TEST_SANITIZE") or ""):find("address", 1, true) ~= nil

-- A block: 32768 float64 elements, 256 KB. Each lane that receives
-- blocks collects at 2 MB (factor 0), so it holds about 8 dead blocks.
local BLOCK = 32768
local TRIGGER = 2 * 1024 * 1024
local PER_TRIGGER = TRIGGER // (8 * BLOCK)

-- The private memory of the process may grow by this much between the
-- end of the first run of a loop and the end of the last (heaps of the
-- C runtime and of the threads settle; a lost lane state, a lost block
-- or a lost thread per run grows it by far more over the runs)
local GROWTH = 16 * 1024 * 1024

-- The functions that run in a lane are made by load with the environment
-- _G (see lanes_spec.lua); the code sees WAIT as a local
local function laneFunction(code, ...)
   return assert(load("local WAIT = " .. WAIT .. "\n" .. code, "=lane", "t",
                      _G))(...)
end

local function gen(code, ...)
   return lanes.gen("*", {required = {"numlu"}}, laneFunction(code, ...))
end

-- Gives the kept blocks back to the system too (numlu.config, #288), which
-- the private memory of the process would show
local function collect()
   collectgarbage()
   collectgarbage()
   local old = numlu.config{keep_bytes = 0}
   numlu.config(old)
end

local function counters()
   local s = numlu.memstats()
   return {live_bytes = s.live_bytes, live_buffers = s.live_buffers}
end

-- numlu's counters expected after each test: 0, except after the last
-- test of the file
local expected = {live_bytes = 0, live_buffers = 0}

local function peak()
   return numlu.memstats().peak_buffers
end

local function report(name, fmt, ...)
   print(string.format("lanes_long: %s: " .. fmt, name, ...))
end

-- Runs work(run) for run = 1 ... 1 + 3 * rounds and checks that the
-- private memory of the process after the last run exceeds that after
-- the first by at most GROWTH, and that numlu's counters are at 0 after
-- every run
local function steady(name, work)
   local runs = 1 + 3 * rounds
   local first
   for run = 1, runs do
      work(run)
      collect()
      assert.same({live_bytes = 0, live_buffers = 0}, counters(),
                  "after run " .. run)
      if run == 1 then
         first = numlu.__testprocess()
      end
   end
   local last = numlu.__testprocess()
   local growth = last.private - first.private
   report(name, "%d runs, private memory %.1f MB after the first, "
             .. "%+.1f MB after the last (resident %.1f MB, %+.1f MB)",
          runs, first.private / 2^20, growth / 2^20,
          first.resident / 2^20, (last.resident - first.resident) / 2^20)
   if not asan then
      assert.is_true(growth <= GROWTH, string.format(
                        "the private memory grew by %.1f MB over %d runs",
                        growth / 2^20, runs - 1))
   end
end

before_each(function()
   collect()
   assert.same(expected, counters(), "numlu's counters before the test")
   numlu.memstats{reset = true}
end)

after_each(function()
   collect()
   assert.same(expected, counters(), "numlu's counters after the test")
end)

-- ---------------------------------------------------------------------
describe("consumers of received blocks, four lanes at once", function()
   -- The main state sends n blocks full(BLOCK, i) through one slot with a
   -- limit of 8, then one false per lane; four lanes take them in turn,
   -- use each with use(nl, B, sum) and forget it. Each lane collects at
   -- its trigger, so the process holds at most about 4 * (8 + 2) dead
   -- blocks plus the 8 in the slot; without the charge of received arrays
   -- the lanes would hold nearly all n.
   local function consume(name, use, expect)
      local n = 2000
      local function run()
         local linda = lanes.linda()
         linda:limit("blk", 8)
         local g = gen([[
            local use, trigger = ...
            return function(l)
               local nl = require "numlu"
               nl.gcoptions{threshold = trigger, factor = 0}
               local f = assert(load("local nl, B, sum = ... " .. use))
               local count, sum = 0, 0
               while true do
                  local key, B = l:receive(WAIT, "blk")
                  assert(key == "blk", "no block in time")
                  if not B then
                     return count, sum
                  end
                  sum = f(nl, B, sum)
                  count = count + 1
               end
            end]], use, TRIGGER)
         local h = {}
         for k = 1, 4 do
            h[k] = g(linda)
         end
         for i = 1, n do
            local A = numlu.full(BLOCK, i)
            linda:send(WAIT, "blk", A)
            A:free()
         end
         for _ = 1, 4 do
            linda:send(WAIT, "blk", false)
         end
         local count, sum = 0, 0
         for k = 1, 4 do
            local r = table.pack(h[k]:join())
            assert.is_true(r[1], tostring(r[2]))
            count, sum = count + r[2], sum + r[3]
         end
         assert.equals(n, count)
         assert.equals(expect(n), sum)
      end
      steady(name, run)
      local p = peak()
      report(name, "peak of %d live buffers", p)
      assert.is_true(p <= 4 * (PER_TRIGGER + 4) + 8,
                     "peak of " .. p .. " buffers")
   end

   it("that only reduce hold at most their trigger amount", function()
      consume("reducers", "return sum + nl.__testuse(B)",
              function(n) return n * BLOCK end)
   end)

   it("that only read elements hold at most their trigger amount",
      function()
         consume("readers", "return sum + B[1] + B[#B]",
                 function(n) return n * (n + 1) end)
      end)
end)

-- ---------------------------------------------------------------------
describe("a forwarding lane", function()
   -- main -> forwarder -> main, n blocks; both slots have a limit of 4,
   -- and the main state keeps at most 8 blocks on their way, so at most
   -- about 8 + 2 blocks are alive at once. The forwarder calls nothing
   -- of numlu, so it is never charged and never runs numlu's collection;
   -- without <close> it would hold every block it passed on until Lua's
   -- own collector runs.
   local function forward(name, body, record)
      local n = 2000
      local function run()
         local linda = lanes.linda()
         linda:limit("in", 4)
         linda:limit("out", 4)
         local h = gen([[
            local body = ...
            return function(l, n)
               local nl = require "numlu"
               local f = assert(load("local l, WAIT = ... " .. body))
               local s0 = nl.memstats().since_gc
               for _ = 1, n do
                  f(l, WAIT)
               end
               return nl.memstats().since_gc - s0
            end]], body)(linda, n)
         local sent, got = 0, 0
         while got < n do
            -- keep the forwarder busy without blocking on a full slot
            while sent < n and sent - got < 8 do
               sent = sent + 1
               local A = numlu.full(BLOCK, sent)
               linda:send(WAIT, "in", record and {data = A, i = sent} or A)
               A:free()
            end
            local key, B = linda:receive(WAIT, "out")
            assert.equals("out", key)
            got = got + 1
            if record then
               assert.equals(got, B.i)
               B = B.data
            end
            assert.equals(got, B[BLOCK])
            B:free()
         end
         assert.same({n = 2, true, 0}, table.pack(h:join()))
      end
      steady(name, run)
      local p = peak()
      report(name, "peak of %d live buffers", p)
      assert.is_true(p <= 12, "peak of " .. p .. " buffers")
   end

   it("of blocks with <close> holds no block and is never charged",
      function()
         forward("forwarder", [[
            local key, blk <close> = l:receive(WAIT, "in")
            assert(key == "in", "no block in time")
            l:send(WAIT, "out", blk)]], false)
      end)

   it("of records that releases the array after the send holds no block",
      function()
         forward("records", [[
            local key, rec = l:receive(WAIT, "in")
            assert(key == "in", "no record in time")
            l:send(WAIT, "out", rec)
            local d <close> = rec.data]], true)
      end)
end)

-- ---------------------------------------------------------------------
describe("arrays that lanes hand to the main state", function()
   local old
   before_each(function()
      old = numlu.gcoptions{threshold = TRIGGER, factor = 0}
   end)
   after_each(function()
      numlu.gcoptions(old)
   end)

   it("as results: the main state takes them and frees them", function()
      -- 128 lanes per run, 8 at a time; each returns a block, a record
      -- with a block and a small array. The main state reads one element
      -- of each and forgets them; it collects at its trigger. A lane
      -- handle has a finalizer, so the results it keeps outlive it by
      -- one collection: the arrays of the previous 8 lanes are alive
      -- too.
      local g = gen([[
         return function(i)
            local nl = require "numlu"
            return nl.full(]] .. BLOCK .. [[, i),
               {data = nl.full(]] .. BLOCK .. [[, -i), i = i},
               nl.zeros(3)
         end]])
      local lanesPerRun = 128
      local function run()
         local i = 0
         while i < lanesPerRun do
            local h = {}
            for k = 1, 8 do
               h[k] = g(i + k)
            end
            for k = 1, 8 do
               local ok, A, rec, small = h[k]:join()
               assert.is_true(ok, tostring(A))
               assert.equals(i + k, A[BLOCK])
               assert.equals(-(i + k), rec.data[1])
               assert.equals(i + k, rec.i)
               assert.equals(0.0, small[3])
            end
            i = i + 8
         end
      end
      steady("results", run)
      local p = peak()
      report("results", "peak of %d live buffers", p)
      -- twice 8 lanes of 3 arrays, plus the dead blocks before a
      -- collection
      assert.is_true(p <= 2 * 8 * 3 + PER_TRIGGER + 4,
                     "peak of " .. p .. " buffers")
   end)

   it("through a Linda: four producer lanes, the main state consumes",
      function()
         -- lua.exe collects its main state in generational mode, whose
         -- minor collections free young received arrays by themselves;
         -- in incremental mode, as in a lane or a host program, only the
         -- charge of the received arrays bounds them
         local mode = collectgarbage("incremental")
         finally(function() collectgarbage(mode) end)
         local n = 500
         local function run()
            local linda = lanes.linda()
            linda:limit("blk", 8)
            local g = gen([[
               return function(l, k, n)
                  local nl = require "numlu"
                  for i = 1, n do
                     local A = nl.full(]] .. BLOCK .. [[, k * 1e6 + i)
                     l:send(WAIT, "blk", A)
                     A:free()
                  end
                  return true
               end]])
            local h = {}
            for k = 1, 4 do
               h[k] = g(linda, k, n)
            end
            local sum = 0
            for _ = 1, 4 * n do
               local key, B = linda:receive(WAIT, "blk")
               assert.equals("blk", key)
               sum = sum + B[1]
            end
            for k = 1, 4 do
               assert.same({n = 2, true, true}, table.pack(h[k]:join()))
            end
            assert.equals(1e6 * n * 10 + 4 * n * (n + 1) / 2, sum)
         end
         steady("producers", run)
         local p = peak()
         report("producers", "peak of %d live buffers", p)
         assert.is_true(p <= PER_TRIGGER + 4 + 8 + 4,
                        "peak of " .. p .. " buffers")
      end)
end)

-- ---------------------------------------------------------------------
describe("a Linda slot overwritten with set", function()
   it("while a lane reads it with get holds a bounded number of copies",
      function()
         -- the main state sets the slot n times and sends a tick after
         -- each set; for each tick the lane reads the current block with
         -- get and one element of it, and answers. Each set drops the
         -- keeper's copy, which the keeper's collector frees
         -- (keepers_gc_threshold = 0).
         local n = 2000
         local function run()
            local linda = lanes.linda()
            local h = gen([[
               local trigger = ...
               return function(l)
                  local nl = require "numlu"
                  nl.gcoptions{threshold = trigger, factor = 0}
                  local sum = 0
                  while true do
                     local key = l:receive(WAIT, "tick")
                     assert(key == "tick", "no tick in time")
                     local _, B = l:get("blk")
                     if not B then
                        return sum
                     end
                     sum = sum + B[1]
                     l:send("ack", true)
                  end
               end]], TRIGGER)(linda)
            for i = 1, n do
               local A = numlu.full(BLOCK, i)
               linda:set("blk", A)
               A:free()
               linda:send(WAIT, "tick", true)
               assert.equals("ack", (linda:receive(WAIT, "ack")))
            end
            linda:set("blk", false)
            linda:send(WAIT, "tick", true)
            assert.same({n = 2, true, n * (n + 1) / 2},
                        table.pack(h:join()))
            -- the copy that the last set dropped
            linda:collectgarbage()
         end
         steady("set", run)
         local p = peak()
         report("set", "peak of %d live buffers", p)
         assert.is_true(p <= PER_TRIGGER + 4 + 8,
                        "peak of " .. p .. " buffers")
      end)
end)

-- ---------------------------------------------------------------------
describe("lanes that end abnormally", function()
   it("release what they hold when they raise an error", function()
      -- each lane gets a block as an argument and one through a Linda,
      -- uses both, makes one more and raises
      local g = gen([[
         return function(A, l)
            local nl = require "numlu"
            local key, B = l:receive(WAIT, "blk")
            assert(key == "blk", "no block in time")
            local C = nl.full(]] .. BLOCK .. [[, A[1] + B[1])
            error("lane " .. math.tointeger(C[1]) .. " failed", 0)
         end]])
      local lanesPerRun = 128
      local function run()
         local linda = lanes.linda()
         local i = 0
         while i < lanesPerRun do
            local h = {}
            for k = 1, 8 do
               local A, B = numlu.full(BLOCK, i + k), numlu.full(BLOCK, 0)
               h[k] = g(A, linda)
               linda:send(WAIT, "blk", B)
               A:free()
               B:free()
            end
            for k = 1, 8 do
               local ok, msg = h[k]:join()
               assert.is_nil(ok)
               assert.equals("lane " .. (i + k) .. " failed", msg)
            end
            i = i + 8
         end
      end
      steady("errors", run)
   end)

   it("release what they hold when they are cancelled", function()
      -- each lane holds a received block and one of its own and waits
      -- in linda:receive until the main state cancels it
      local g = gen([[
         return function(A, l)
            local nl = require "numlu"
            local C = nl.full(]] .. BLOCK .. [[, A[1])
            l:send("ready", true)
            l:receive("never")
            return C
         end]])
      local lanesPerRun = 64
      local function run()
         local linda = lanes.linda()
         local i = 0
         while i < lanesPerRun do
            local h = {}
            for k = 1, 8 do
               local A = numlu.full(BLOCK, i + k)
               h[k] = g(A, linda)
               A:free()
            end
            for _ = 1, 8 do
               assert.equals("ready", (linda:receive(WAIT, "ready")))
            end
            for k = 1, 8 do
               local ok = h[k]:cancel("hard", WAIT)
               assert.is_true(ok)
               assert.equals("cancelled", h[k].status)
               assert.is_nil((h[k]:join()))
            end
            i = i + 8
         end
      end
      steady("cancelled", run)
   end)
end)

-- ---------------------------------------------------------------------
describe("finalizers at the end of a lane", function()
   it("leave nothing behind when they release what they create",
      function()
         -- each lane: a finalizer of lanes (set_finalizer), which runs
         -- before the state closes, makes an array and leaves it to the
         -- collector; the __gc of an object that lives until the state
         -- closes (when the main state joins the lane) uses an older
         -- array, then makes one and releases it with free() (Lua
         -- finalizes nothing a finalizer creates while the state closes,
         -- #193); the received argument is released at the close as well
         local g = gen([[
            return function(A, l, i)
               local nl = require "numlu"
               set_finalizer(function()
                  local B = nl.full(]] .. BLOCK .. [[, A[1])
                  l:send("fin", B[1])
               end)
               -- older than the owner, so still usable in its __gc
               -- (Lua finalizes in the reverse order of creation)
               local keep = nl.full(10, i)
               _G.owner = setmetatable({}, {__gc = function()
                  local B = nl.full(1000, keep[1] + 1)
                  local v = B[1000]
                  B:free()
                  l:send("gc", v)
               end})
               return true
            end]])
         local lanesPerRun = 128
         local function run()
            local linda = lanes.linda()
            local i = 0
            while i < lanesPerRun do
               local h = {}
               for k = 1, 8 do
                  local A = numlu.full(BLOCK, i + k)
                  h[k] = g(A, linda, i + k)
                  A:free()
               end
               local fin, gc = 0, 0
               for k = 1, 8 do
                  assert.same({n = 2, true, true}, table.pack(h[k]:join()))
                  fin = fin + select(2, linda:receive(WAIT, "fin"))
                  gc = gc + select(2, linda:receive(WAIT, "gc"))
               end
               -- sum over k = 1 .. 8 of i + k, and of i + k + 1
               assert.equals(8 * i + 36, fin)
               assert.equals(8 * i + 44, gc)
               i = i + 8
            end
         end
         steady("finalizers", run)
      end)

   -- The last test of the file: the arrays it checks stay allocated until
   -- the process ends, so numlu's counters are not 0 after it. Not under
   -- ASan, whose LeakSanitizer reports them at the end of the process.
   if asan then
      return
   end
   it("leave an array alive that a __gc creates at the close and does "
         .. "not release (#193, documented on the lanes page)", function()
      local g = gen([[
         return function()
            local nl = require "numlu"
            _G.owner = setmetatable({}, {__gc = function()
               _G.made = nl.zeros(100)
            end})
            return true
         end]])
      -- the bytes of one such array, measured in the main state
      local one = numlu.zeros(100)
      local bytes = numlu.memstats().live_bytes
      one:free()
      for _ = 1, 4 do
         assert.same({n = 2, true, true}, table.pack(g():join()))
      end
      collect()
      expected = {live_bytes = 4 * bytes, live_buffers = 4}
      assert.same(expected, counters())
   end)
end)
