-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- gc_spec.lua - memory: A:free(), <close>, numlu's own byte accounting
-- with the threshold GC, numlu.gcoptions and numlu.memstats (task
-- bind-gc), the store of released blocks and numlu.config (mem-keep;
-- design section 6, API catalog sections 2 and 3, #54, #55,
-- #138, #192, #200, #212, #253, #288). The emergency collection and the paths
-- of "not enough memory" need the test switch of nl_alloc and are in
-- process/hooks_spec.lua; the end of a lane in process/lanes_spec.lua.
-- Every test restores the settings, the collector and its mode.

require "nlspec"
local numlu = require "numlu"

local MB = 1024 * 1024
local mt = rawget(numlu, "__array_mt")

-- f() must raise an error; returns its message
local function errorOf(f)
   local ok, msg = pcall(f)
   assert.is_false(ok, "expected an error")
   assert.is_string(msg)
   return msg
end

local pos = "^[^\n]-gc_spec%.lua:%d+: "

-- f() must raise exactly "<position><text>", the position being the line
-- of this file that called numlu
local function usage(text, f)
   local msg = errorOf(f)
   local p = msg:match(pos)
   assert.is_not_nil(p, msg)
   assert.equals(text, msg:sub(#p + 1))
end

-- f() must raise Lua's "bad argument" form with the text
local function argError(text, f)
   local msg = errorOf(f)
   assert.matches(pos .. "bad argument #%d to '[%w_]+' %(", msg)
   assert.matches("(" .. text .. ")", msg, 1, true)
end

-- The bytes nl_alloc reserves for the buffer of n bytes of data: its
-- record of 64 bytes in front, rounded up to 64 (design section 6)
local function block(n)
   return (64 + n + 63) // 64 * 64
end

local released = "the array has been released (A:free(), <close> or its "
   .. "finalizer)"

-- The settings, the collector and its mode before each test, restored
-- after it
local saved
before_each(function()
   saved = {opts = numlu.gcoptions(), mode = collectgarbage("incremental")}
   collectgarbage(saved.mode)
end)
after_each(function()
   collectgarbage("restart")
   collectgarbage(saved.mode)
   numlu.gcoptions(saved.opts)
   collectgarbage()
end)

describe("A:free() and <close> (#55, #138)", function()
   it("free() releases at once and returns true", function()
      collectgarbage()
      local before = numlu.memstats()
      local A = numlu.zeros(1000)
      local mid = numlu.memstats()
      assert.equals(before.live_bytes + block(8000), mid.live_bytes)
      assert.equals(before.live_buffers + 1, mid.live_buffers)
      assert.is_true(A:free())
      local after = numlu.memstats()
      assert.equals(before.live_bytes, after.live_bytes)
      assert.equals(before.live_buffers, after.live_buffers)
      -- A is still an array, but unusable
      assert.is_true(numlu.isarray(A))
      usage(released, function() return A[1] end)
      usage(released, function() return #A end)
      usage(released, function() return A.shape end)
      usage(released, function() return A:free() end)
      usage("numlu.diag: argument #1 is an array that has been released "
               .. "(A:free(), <close> or its finalizer)",
            function() return numlu.diag(A) end)
   end)

   it("is a method of every array, also an empty one", function()
      assert.is_function(numlu.zeros(1).free)
      assert.equals(mt.free, numlu.ones(2).free)
      assert.is_true(numlu.array{}:free())
      assert.is_true(numlu.seq(1, 0):free())
      assert.equals(1, select("#", numlu.eye(2):free()))
   end)

   it("<close> releases at the end of the block", function()
      collectgarbage()
      local before = numlu.memstats().live_bytes
      local keep
      do
         local A <close> = numlu.ones(100, 100)
         keep = A
         assert.equals(before + block(80000), numlu.memstats().live_bytes)
      end
      assert.equals(before, numlu.memstats().live_bytes)
      usage(released, function() return keep[1] end)
   end)

   it("<close> also on an error and after free()", function()
      collectgarbage()
      local before = numlu.memstats().live_bytes
      local ok = pcall(function()
         local A <close> = numlu.zeros(500)
         error("stop " .. #A, 0)
      end)
      assert.is_false(ok)
      assert.equals(before, numlu.memstats().live_bytes)
      do
         local B <close> = numlu.zeros(500)
         assert.is_true(B:free())
      end                             -- __close leaves B alone
      assert.equals(before, numlu.memstats().live_bytes)
   end)

   it("checks self in free and __close", function()
      argError("numlu.array expected, got table",
               function() return mt.free({}) end)
      argError("numlu.array expected, got no value",
               function() return mt.free() end)
      argError("numlu.array expected, got number",
               function() return mt.__close(5) end)
      -- through the metatable free reaches a released array: false
      local A = numlu.zeros(2)
      assert.is_true(mt.free(A))
      assert.is_false(mt.free(A))
      mt.__close(A, nil)
   end)

   it("does not change the counter since_gc", function()
      collectgarbage("stop")
      local A = numlu.zeros(1000)
      local s = numlu.memstats().since_gc
      A:free()
      assert.equals(s, numlu.memstats().since_gc)
   end)
end)

describe("numlu.memstats (#54, #108, #239)", function()
   it("has the fields of the reference, all integers", function()
      local m = numlu.memstats()
      local names = {}
      for k, v in pairs(m) do
         names[#names + 1] = k
         assert.equals("integer", math.type(v), k)
         assert.is_true(v >= 0, k)
      end
      table.sort(names)
      assert.equals("foreign_buffers foreign_bytes gc_trigger kept_buffers "
                       .. "kept_bytes live_buffers live_bytes peak_buffers "
                       .. "peak_bytes since_gc",
                    table.concat(names, " "))
      assert.is_true(m.peak_bytes >= m.live_bytes)
      assert.is_true(m.peak_buffers >= m.live_buffers)
      -- no foreign memory without the C API
      assert.equals(0, m.foreign_bytes)
      assert.equals(0, m.foreign_buffers)
   end)

   it("resets the peak values after filling the table", function()
      collectgarbage()
      local base = numlu.memstats().live_bytes
      do
         local A <close> = numlu.zeros(4 * 1024)
         assert.equals(4096, #A)
      end
      local m = numlu.memstats{reset = true}
      assert.is_true(m.peak_bytes >= base + block(32768))
      local n = numlu.memstats()
      assert.equals(n.live_bytes, n.peak_bytes)
      assert.equals(n.live_buffers, n.peak_buffers)
      numlu.memstats{reset = false}
      numlu.memstats({})
   end)

   it("checks its options", function()
      usage("numlu.memstats: unknown option 'rest' (allowed: reset)",
            function() return numlu.memstats{rest = true} end)
      usage("numlu.memstats: option 'reset' must be a boolean, got number",
            function() return numlu.memstats{reset = 1} end)
      argError("options table expected, got boolean",
               function() return numlu.memstats(true) end)
   end)
end)

describe("numlu.config and the kept blocks (#287, #288)", function()
   -- the sanitizer builds start with 0 (see nlport.c)
   local sanitize = os.getenv("NUMLU_TEST_SANITIZE") or ""
   local default = (sanitize:find("address") or sanitize:find("thread"))
      and 0 or 64 * MB
   local old

   -- the process keeps nothing yet, and up to 1 MB from here on
   before_each(function()
      old = numlu.config{keep_bytes = 0}
      numlu.config{keep_bytes = MB}
   end)
   after_each(function()
      numlu.config{keep_bytes = 0}
      numlu.config(old)
   end)

   local function kept()
      local m = numlu.memstats()
      return m.kept_bytes, m.kept_buffers
   end

   it("returns the settings before the call", function()
      assert.same({keep_bytes = default}, old)
      assert.same({keep_bytes = MB}, numlu.config())
      assert.same({keep_bytes = MB}, numlu.config({}))
      assert.same({keep_bytes = MB}, numlu.config{keep_bytes = 2000.0})
      assert.equals("integer", math.type(numlu.config().keep_bytes))
      assert.same({keep_bytes = 2000},
                  numlu.config{keep_bytes = math.maxinteger})
      assert.same({keep_bytes = math.maxinteger}, numlu.config(nil))
   end)

   it("checks its options", function()
      usage("numlu.config: option 'keep_bytes' must be >= 0, got -1",
            function() return numlu.config{keep_bytes = -1} end)
      usage("numlu.config: option 'keep_bytes' must be an integer, got 0.5",
            function() return numlu.config{keep_bytes = 0.5} end)
      usage("numlu.config: unknown option 'keep' (allowed: keep_bytes)",
            function() return numlu.config{keep = 1} end)
      argError("options table expected, got number",
               function() return numlu.config(0) end)
      assert.same({keep_bytes = MB}, numlu.config())
   end)

   it("a released array leaves its memory to the next one", function()
      local live = numlu.memstats().live_bytes
      numlu.ones(10000):free()
      -- 80000 bytes, rounded up to a sixteenth of 64 KB, and the record
      assert.same({81920 + 64, 1}, {kept()})
      assert.equals(live, numlu.memstats().live_bytes)
      local A <close> = numlu.zeros(100, 100)
      assert.same({0, 0}, {kept()})
      assert.equals(live + block(80000), numlu.memstats().live_bytes)
      assert.equals(0.0, A:sum())           -- cleared
      numlu.zeros(100):free()               -- small ones are not kept
      assert.same({0, 0}, {kept()})
   end)

   it("so does one that the collector takes", function()
      collectgarbage()
      numlu.config{keep_bytes = 0}
      numlu.config{keep_bytes = MB}
      for _ = 1, 5 do
         numlu.ones(1000)
      end
      collectgarbage()
      assert.equals(5, (select(2, kept())))
   end)

   it("0 gives everything back and keeps nothing", function()
      numlu.ones(10000):free()
      assert.equals(1, (select(2, kept())))
      numlu.config{keep_bytes = 0}
      assert.same({0, 0}, {kept()})
      numlu.ones(10000):free()
      assert.same({0, 0}, {kept()})
   end)

   it("stays below the limit", function()
      for n = 1000, 30000, 1000 do
         numlu.ones(n):free()
         assert.is_true(kept() <= MB)
      end
      assert.is_true(kept() > MB // 2)
      numlu.ones(200000):free()             -- larger than the limit
      assert.is_true(kept() <= MB)
   end)

   it("results do not depend on what was in the memory", function()
      local x <close> = numlu.seq(1, 5000)
      local want <close> = (x * 2 + 1):cumsum()
      for _ = 1, 50 do
         numlu.full({5000}, numlu.nan):free()
         local got <close> = (x * 2 + 1):cumsum()
         assert.is_true(numlu.equal(want, got))
         local z <close> = numlu.zeros(5000)
         assert.equals(0, z:count())
      end
   end)
end)

describe("numlu.gcoptions (#54, #212)", function()
   it("has the defaults 64 MB, 2 and 1 GB", function()
      -- the busted process has not changed them before this spec
      assert.same({threshold = 64 * MB, factor = 2.0, cap = 1024 * MB},
                  saved.opts)
      assert.equals("float", math.type(saved.opts.factor))
      assert.equals("integer", math.type(saved.opts.threshold))
   end)

   it("returns the settings before the call", function()
      local d = numlu.gcoptions()
      assert.same(d, numlu.gcoptions{threshold = 1000})
      assert.same({threshold = 1000, factor = d.factor, cap = d.cap},
                  numlu.gcoptions{factor = 0.5, cap = 2000.0})
      assert.same({threshold = 1000, factor = 0.5, cap = 2000},
                  numlu.gcoptions{})
      assert.same({threshold = 1000, factor = 0.5, cap = 2000},
                  numlu.gcoptions(nil))
      -- each option keeps its value when it is not given
      numlu.gcoptions{threshold = 7}
      numlu.gcoptions{factor = 3}
      assert.same({threshold = 7, factor = 3.0, cap = 2000},
                  numlu.gcoptions{cap = 9})
      assert.same({threshold = 7, factor = 3.0, cap = 9}, numlu.gcoptions())
   end)

   it("checks every value before it sets one", function()
      local d = numlu.gcoptions()
      usage("numlu.gcoptions: option 'threshold' must be >= 0, got -1",
            function() return numlu.gcoptions{threshold = -1} end)
      usage("numlu.gcoptions: option 'cap' must be >= 0, got -5",
            function() return numlu.gcoptions{threshold = 1, cap = -5} end)
      usage("numlu.gcoptions: option 'threshold' must be an integer, got "
               .. "2.5", function() return numlu.gcoptions{threshold = 2.5}
            end)
      usage("numlu.gcoptions: option 'factor' must be finite and >= 0, got "
               .. "nan", function()
               return numlu.gcoptions{threshold = 1, factor = 0 / 0} end)
      usage("numlu.gcoptions: option 'factor' must be finite and >= 0, got "
               .. "inf", function()
               return numlu.gcoptions{factor = math.huge} end)
      usage("numlu.gcoptions: option 'factor' must be finite and >= 0, got "
               .. "-1", function() return numlu.gcoptions{factor = -1} end)
      usage("numlu.gcoptions: option 'factor' must be a number, got string",
            function() return numlu.gcoptions{factor = "2"} end)
      usage("numlu.gcoptions: unknown option 'treshold' (allowed: "
               .. "threshold, factor, cap)",
            function() return numlu.gcoptions{treshold = 1} end)
      argError("options table expected, got number",
               function() return numlu.gcoptions(5) end)
      assert.same(d, numlu.gcoptions())
   end)

   it("sets the trigger min(max(threshold, factor x heap), cap)",
      function()
         numlu.gcoptions{threshold = 1000, factor = 0, cap = 1024 * MB}
         assert.equals(1000, numlu.memstats().gc_trigger)
         numlu.gcoptions{cap = 500}
         assert.equals(500, numlu.memstats().gc_trigger)
         numlu.gcoptions{threshold = 0, cap = 0}
         assert.equals(0, numlu.memstats().gc_trigger)
      end)
end)

describe("the byte accounting (#200, #212)", function()
   it("charges each array with its bytes plus 128", function()
      collectgarbage("stop")         -- numlu collects nothing meanwhile
      local function charge(f)
         local s = numlu.memstats().since_gc
         f()
         return numlu.memstats().since_gc - s
      end
      assert.equals(8000 + 128, charge(function() numlu.zeros(1000) end))
      assert.equals(6 + 128, charge(function()
                       numlu.ones(3, {dtype = "int16"}) end))
      assert.equals(128, charge(function() numlu.array{} end))
      assert.equals(128, charge(function() numlu.zeros(0, 5) end))
      assert.equals(4 * 16 + 128, charge(function()
                       numlu.full(2, 2, numlu.complex.cmplx(1, 2)) end))
      assert.equals(9 * 8 + 128, charge(function()
                       numlu.diag(numlu.array{1, 2, 3}) end) - 24 - 128)
      assert.equals(11 * 8 + 128, charge(function()
                       numlu.seq(0, 1, 0.1) end))
      assert.equals(5 * 8 + 128, charge(function()
                       numlu.seq(1, 5, 1, {dtype = "int64"}) end))
      assert.equals(5 * 8 + 128, charge(function()
                       numlu.linspace(0, 1, 5) end))
      assert.equals(6 + 128, charge(function()
                       numlu.eye(2, 3, {dtype = "bool"}) end))
      -- a failed call charges nothing
      assert.equals(0, charge(function()
                       pcall(numlu.zeros, -1) end))
   end)

   it("runs a full collection above the trigger", function()
      numlu.gcoptions{threshold = 1 * MB, factor = 0}
      collectgarbage()
      local base = numlu.memstats().live_bytes
      local most, prev, drops = 0, numlu.memstats().since_gc, 0
      for _ = 1, 200 do
         numlu.zeros(32 * 1024)      -- 256 KB of garbage each
         local m = numlu.memstats()
         most = math.max(most, m.live_bytes - base)
         if m.since_gc < prev then
            -- a collection ran at the start of zeros: only above 1 MB
            assert.is_true(prev > 1 * MB, prev)
            assert.equals(262144 + 128, m.since_gc)
            drops = drops + 1
         end
         prev = m.since_gc
      end
      assert.is_true(drops >= 40, drops)
      -- at most the trigger and one array more are alive
      assert.is_true(most <= 1 * MB + 2 * block(262144), most)
   end)

   it("also in generational mode", function()
      collectgarbage("generational")
      numlu.gcoptions{threshold = 1 * MB, factor = 0}
      collectgarbage()
      local base = numlu.memstats().live_bytes
      local most = 0
      for _ = 1, 200 do
         numlu.zeros(32 * 1024)
         most = math.max(most, numlu.memstats().live_bytes - base)
      end
      assert.is_true(most <= 1 * MB + 2 * block(262144), most)
   end)

   it("collects for many small arrays through their 128 bytes",
      function()
         numlu.gcoptions{threshold = 64 * 1024, factor = 0}
         collectgarbage()
         local base = numlu.memstats().live_buffers
         local most = 0
         for _ = 1, 5000 do
            numlu.zeros(1)
            most = math.max(most, numlu.memstats().live_buffers - base)
         end
         -- 64 KB / (8 + 128 bytes) = 482 objects before each collection
         assert.is_true(most <= 490, most)
      end)

   it("does not collect while the collector is stopped", function()
      numlu.gcoptions{threshold = 1 * MB, factor = 0}
      collectgarbage()
      local base = numlu.memstats().live_bytes
      collectgarbage("stop")
      for _ = 1, 40 do
         numlu.zeros(32 * 1024)
      end
      local m = numlu.memstats()
      assert.equals(40 * block(262144), m.live_bytes - base)
      assert.is_true(m.since_gc >= 40 * (262144 + 128))
      -- running again: the next function of numlu collects first
      collectgarbage("restart")
      numlu.zeros(1)
      m = numlu.memstats()
      assert.equals(8 + 128, m.since_gc)
      assert.equals(block(8), m.live_bytes - base)
   end)

   it("measures the trigger against the Lua heap after its collection",
      function()
         numlu.gcoptions{threshold = 1 * MB, factor = 2}
         local keep = {}
         for i = 1, 100000 do
            keep[i] = {i}            -- several MB of Lua heap
         end
         collectgarbage()
         local heap = collectgarbage("count") * 1024
         assert.is_true(heap > 4 * MB, heap)
         -- force numlu's collection: the counter above 1 MB, the trigger
         -- 1 MB
         numlu.gcoptions{factor = 0}
         numlu.zeros(160 * 1024)
         numlu.zeros(1)              -- collects, then measures the heap
         assert.equals(8 + 128, numlu.memstats().since_gc)
         numlu.gcoptions{factor = 2}
         local t = numlu.memstats().gc_trigger
         assert.is_true(math.abs(t - 2 * heap) < 0.05 * 2 * heap,
                        t .. " " .. heap)
         -- the cap bounds it
         numlu.gcoptions{cap = 3 * MB}
         assert.equals(3 * MB, numlu.memstats().gc_trigger)
         assert.equals(100000, #keep)
      end)

   it("never collects in element access and fields (#164)", function()
      -- numlu's collection would reset the counter; Lua's own does not
      numlu.gcoptions{threshold = 0, factor = 0}
      local A = numlu.zeros(3)
      local s = numlu.memstats().since_gc
      assert.equals(24 + 128, s)
      for _ = 1, 100 do
         assert.equals(0.0, A[1])
         assert.equals(3, #A + #A.shape * 0 + A.ndim * 0)
         assert.is_true(A.dtype == "float64" and numlu.isarray(A))
      end
      assert.equals(s, numlu.memstats().since_gc)
      numlu.zeros(1)                 -- a function of numlu collects first
      assert.equals(8 + 128, numlu.memstats().since_gc)
   end)

   it("does not collect inside a finalizer", function()
      numlu.gcoptions{threshold = 0, factor = 0}
      local seen
      do
         setmetatable({}, {__gc = function()
            local s0 = numlu.memstats().since_gc
            local ok = pcall(function()
               numlu.zeros(10)
               numlu.zeros(10)
            end)
            seen = {ok, numlu.memstats().since_gc - s0}
         end})
      end
      collectgarbage()
      assert.same({true, 2 * (80 + 128)}, seen)
   end)
end)

describe("finalizers and released operands (#192, #200, #205)", function()
   it("give the clear error in generational mode, never a crash",
      function()
         -- Lua's own minor collections often; numlu's threshold GC off,
         -- so that the finalizers run inside Lua's allocations, now and
         -- then inside the one of the result of diag, after diag checked
         -- v (how often depends on Lua's heuristics; the sanitizers check
         -- that nothing reads freed memory). process/hooks_spec.lua makes
         -- it happen on purpose.
         collectgarbage("generational")
         local minormul = collectgarbage("param", "minormul", 5)
         finally(function() collectgarbage("param", "minormul", minormul) end)
         numlu.gcoptions{threshold = 1024 * MB}
         local free = mt.free
         -- garbage whose finalizer releases v at the next collection; made
         -- in a function of its own, so that no register of the loop keeps
         -- it alive
         local function arm(v)
            setmetatable({}, {__gc = function() free(v) end})
         end
         local outcomes = {ok = 0, released = 0}
         for _ = 1, 5000 do
            local v = numlu.ones(64)
            arm(v)
            local ok, r = pcall(numlu.diag, v)
            if ok then
               assert.equals(64 * 64, #r)
               outcomes.ok = outcomes.ok + 1
            else
               assert.matches("numlu.diag: argument #1 is an array that "
                                 .. "has been released", r, 1, true)
               outcomes.released = outcomes.released + 1
            end
         end
         assert.equals(5000, outcomes.ok + outcomes.released)
         assert.is_true(outcomes.ok > 0, outcomes.ok)
      end)
end)
