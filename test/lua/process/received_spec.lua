-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- received_spec.lua - arrays between lanes (task bind-lanes, design
-- section 6, #201 to #203, #254): __lanesclone shares the buffer, the
-- receiving state charges a received array on its first use, consumers
-- hold at most the trigger amount, the keeper copies are freed, internal
-- userdata cannot be sent. Runs in a process of its own against the test
-- copy of the module (src/binding/hooks/), whose numlu.__testuse(A)
-- holds an array as the operand of a core call, as a reduction will, and
-- whose numlu.__testinternal() makes a userdata with the __lanesconvert
-- of lnl_lanesRefuse. Also what of linear access (task api-linear, #259)
-- needs lanes or the test copy: the charge by A[k] = v, pairs(A) and
-- A:size(k), two lanes on one array (numlu.__testrefs counts the
-- references to its buffer) and read-only arrays (A:readonly()), and the
-- same of set, assign and fill (task api-write, #261), of the views (task
-- api-views, #262), of the copies (task api-copy, #263), of concat,
-- stack, triu, tril and adjoint (task api-join, #264), of take, put,
-- pack, nonzero and masks (task sel-index, #284), of numlu.blas (task
-- blas-routines, #292), of numlu.lapack (task lapack-solve, #293) and of
-- numlu.linalg (task linalg-products, #296).
-- Not under ThreadSanitizer (test/lua/CMakeLists.txt);
-- exit code 77 (skipped) if lanes is not installed next to the
-- interpreter.

require "nlspec"

local okLanes, lanes = pcall(require, "lanes")
if not okLanes then
   print("received_spec.lua: skipped, lanes is not installed next to the "
            .. "interpreter: " .. tostring(lanes))
   os.exit(77, true)
end
-- a collector step in the keeper after every Linda operation, so that a
-- copy that linda:set dropped is freed within a few operations
lanes = lanes.configure{keepers_gc_threshold = 0}
local numlu = lanes.require "numlu"

local mt = rawget(numlu, "__array_mt")
local released = "the array has been released (A:free(), <close> or its "
   .. "finalizer)"

-- The functions that run in a lane are made by load with the environment
-- _G (see lanes_spec.lua)
local function laneFunction(code, ...)
   return assert(load(code, "=lane", "t", _G))(...)
end

local function gen(code, ...)
   return lanes.gen("*", {required = {"numlu"}}, laneFunction(code, ...))
end

-- The charge of an array of n float64 elements: its buffer plus the 128
-- bytes of an array object (design section 6)
local function charge(n)
   return 8 * n + 128
end

local function live()
   return numlu.memstats().live_buffers
end

local base
before_each(function()
   collectgarbage()
   collectgarbage()
   base = live()
end)

describe("__lanesclone", function()
   it("is a C function of the metatable, which only lanes calls",
      function()
         assert.is_function(mt.__lanesclone)
         assert.is_nil(debug.getinfo(mt.__lanesclone, "S").source:match("@"))
         local ok, msg = pcall(mt.__lanesclone, 1, 2, 3)
         assert.is_false(ok)
         assert.matches("__lanesclone is called by lanes only", msg, 1, true)
      end)

   it("shares the buffer with a lane and back", function()
      local A = numlu.seq(1, 1000)
      local before = live()
      local r = table.pack(gen([[
         return function(B)
            local nl = require "numlu"
            return nl.memstats().live_buffers, B[1], B[1000], #B, B, B
         end]])(A):join())
      assert.is_true(r[1])
      assert.equals(before, r[2], "no new buffer in the lane")
      assert.same({1.0, 1000.0, 1000}, {r[3], r[4], r[5]})
      local C, D = r[6], r[7]
      assert.is_true(numlu.isarray(C))
      assert.is_false(rawequal(A, C))
      assert.is_true(rawequal(C, D), "one value twice is one clone")
      assert.same({1000}, C.shape)
      assert.equals(500.0, C[500])
      assert.equals(before, live())
      assert.is_false(A:free())
      assert.is_true(C:free())
      assert.equals(base, live())
   end)

   it("gives a released array to the receiver as a released one",
      function()
         local A = numlu.zeros(100)
         A:free()
         local r = table.pack(gen([[
            return function(B)
               local nl = require "numlu"
               local s = nl.memstats()
               local ok, msg = pcall(function() return B[1] end)
               local ok2, msg2 = pcall(function() return B:free() end)
               return nl.isarray(B), s.live_buffers, s.since_gc, ok, msg,
                  ok2, msg2, nl.memstats().since_gc
            end]])(A):join())
         assert.same({n = 9, true, true, base, r[4], false, r[6], false,
                      r[8], r[4]}, r)
         assert.matches(released, r[6], 1, true)
         assert.matches(released, r[8], 1, true)
      end)
end)

describe("the charge of a received array", function()
   -- each case receives an array of 1000 elements as a lane argument and
   -- reports since_gc before anything, after the first use and after a
   -- second one
   local function charged(first, second, dtype)
      local A = numlu.full(1000, dtype ~= "bool" and 1 or true,
                           {dtype = dtype})
      local r = table.pack(gen([[
         local first, second = ...
         return function(B)
            local nl = require "numlu"
            local f = assert(load("local nl, B = ... " .. first))
            local g = assert(load("local nl, B = ... " .. second))
            local s0 = nl.memstats().since_gc
            f(nl, B)
            local s1 = nl.memstats().since_gc
            g(nl, B)
            return s1 - s0, nl.memstats().since_gc - s1
         end]], first, second)(A):join())
      A:free()
      assert.is_true(r[1], tostring(r[2]))
      return r[2], r[3]
   end

   it("is charged once by an element access", function()
      assert.same({charge(1000), 0}, {charged("return B[1]", "return B[2]")})
   end)

   it("is charged once by A(i, j), and by a slice", function()
      assert.same({charge(1000), 0}, {charged("return B(1)", "return B(2)")})
      -- the view itself counts with 128 bytes
      assert.same({charge(1000) + 128, 128},
                  {charged("return B({1, 5})", "return B(':')")})
      assert.same({charge(1000), 0},
                  {charged("return pcall(B, {1, 0, 0})", "return B(1)")})
   end)

   it("is charged once by #A and the fields", function()
      assert.same({charge(1000), 0}, {charged("return #B", "return B.shape")})
      assert.same({charge(1000), 0},
                  {charged("return B.dtype", "return B.ndim")})
      assert.same({charge(1000), 0}, {charged("return B.ndim", "return #B")})
   end)

   it("is charged once by A[k] = v, pairs(A) and A:size(k)", function()
      assert.same({charge(1000), 0}, {charged("B[1] = 2", "B[2] = 3")})
      assert.same({charge(1000), 0},
                  {charged("return pcall(function() B[0] = 2 end)",
                           "return B[1]")})
      assert.same({charge(1000), 0},
                  {charged("for _ in pairs(B) do end", "return B[1]")})
      assert.same({charge(1000), 0},
                  {charged("return B:size(1)", "return B:size()")})
      assert.same({charge(1000), 0},
                  {charged("return B:size()", "B[1] = 2")})
   end)

   it("is charged by a function that holds it as an operand", function()
      assert.same({charge(1000), 0},
                  {charged("return nl.__testuse(B)", "return B[1]")})
   end)

   it("is charged by equal, allclose and isclose", function()
      assert.same({charge(1000), 0},
                  {charged("return B:equal(B)", "return B:allclose(1)")})
      assert.same({charge(1000), 0},
                  {charged("return nl.allclose(1, B)", "return B[1]")})
      -- the result of isclose: 1000 bool elements
      local n = 1000 + 128
      assert.same({charge(1000) + n, n},
                  {charged("return B:isclose(1)", "return B:isclose(B)")})
   end)

   it("is charged by set, assign and fill", function()
      assert.same({charge(1000), 0},
                  {charged("B:set(5, 2)", "B:set(6, 2)")})
      assert.same({charge(1000), 0}, {charged("B:fill(2)", "B[1] = 3")})
      assert.same({charge(1000), 0}, {charged("B:assign(B)", "B:fill(1)")})
      -- as the source; the other array is made in the lane
      assert.same({2 * charge(1000), charge(1000)},
                  {charged("nl.zeros(1000):assign(B)",
                           "nl.zeros(1000):assign(B)")})
   end)

   it("is charged by take, put, pack and nonzero, also as the mask of fill "
         .. "and assign", function()
      -- the first use with what the call makes, the second without B
      local two, all = charge(2), charge(1000)
      assert.same({all + 2 * two, 2 * two},
                  {charged("B:take({1, 2})", "B:take({1, 2}, 1)")})
      assert.same({all + two, two},
                  {charged("B:put({1, 2}, 5)", "B:put({1, 2}, 6)")})
      assert.same({2 * all, all}, {charged("B:nonzero()", "B:nonzero()")})
      -- as indices and as values
      local one = charge(1)
      assert.same({all + one + all, one},
                  {charged("nl.ones(1):take(B)", "nl.ones(1):put(B, 2)",
                           "int64")})
      assert.same({3 * all, 2 * all},
                  {charged("nl.ones(1000):put(nl.ones(1000, {dtype = "
                              .. "'int64'}), B)",
                           "nl.ones(1000):put(nl.ones(1000, {dtype = "
                              .. "'int64'}), B)")})
      -- as the mask; B has 1000 bytes
      local mask = 1000 + 128
      assert.same({all + mask + all, all},
                  {charged("nl.ones(1000):pack(B)",
                           "nl.ones(1000):fill(1, {mask = B})", "bool")})
      assert.same({all + mask, all},
                  {charged("nl.ones(1000):fill(1, {mask = B})",
                           "nl.ones(1000):fill(1, {mask = B})", "bool")})
      assert.same({all + one + mask, all + one},
                  {charged("nl.ones(1000):assign(nl.ones(1), {mask = B})",
                           "nl.ones(1000):assign(nl.ones(1), {mask = B})",
                           "bool")})
   end)

   it("is charged by the routines of numlu.blas", function()
      assert.same({charge(1000), 0},
                  {charged("nl.blas.nrm2(B)", "nl.blas.scal(B, 2)")})
      assert.same({charge(1000), 0},
                  {charged("nl.blas.dot(B, B)", "nl.blas.dot(B, B)")})
      -- as the second array; the first one is made in the lane
      assert.same({2 * charge(1000), charge(1000)},
                  {charged("nl.blas.copy(nl.ones(1000), B)",
                           "nl.blas.copy(nl.ones(1000), B)")})
   end)

   it("is charged by the routines of numlu.lapack", function()
      -- B has one axis, so it is the right-hand side
      assert.same({charge(1000 * 1000) + charge(1000), charge(1000 * 1000)},
                  {charged("nl.lapack.trtrs(nl.zeros(1000, 1000), B)",
                           "nl.lapack.trtrs(nl.zeros(1000, 1000), B)")})
   end)

   it("is charged by the products of numlu.linalg, its copy is not",
      function()
         assert.same({charge(1000), 0},
                     {charged("nl.linalg.dot(B, B)", "nl.linalg.dot(B, B)")})
         -- B as the second array is converted; the new array has 1 element
         assert.same({2 * charge(1000) + charge(1),
                      charge(1000) + charge(1)},
                     {charged("nl.linalg.matmul(nl.ones(1, 1000), B)",
                              "nl.linalg.matmul(nl.ones(1, 1000), B)",
                              "int64")})
      end)

   it("is charged by the functions of numlu.linalg on LAPACK", function()
      -- B has one axis, so it is the right-hand side; x has 1 element, s too
      assert.same({2 * charge(1000) + 2 * charge(1),
                   charge(1000) + 2 * charge(1)},
                  {charged("nl.linalg.lstsq(nl.ones(1000, 1), B)",
                           "nl.linalg.lstsq(nl.ones(1000, 1), B)")})
      -- norm makes no array, also as a method
      assert.same({charge(1000), 0},
                  {charged("B:norm(1)", "nl.linalg.norm(B)", "int64")})
   end)

   it("is charged as the operand and as {out} of an elementwise function",
      function()
         assert.same({charge(1000), 0},
                     {charged("nl.add(1, B, {out = B})",
                              "nl.neg(B, {out = B})")})
         -- as {out} alone, which only the options table names
         assert.same({2 * charge(1000), charge(1000)},
                     {charged("nl.neg(nl.ones(1000), {out = B})",
                              "nl.exp(nl.ones(1000), {out = B})")})
         -- as the operand of an operator, with the result
         assert.same({2 * charge(1000), charge(1000)},
                     {charged("return 1 + B", "return -B")})
      end)

   it("is charged when the call reaches it inside a table", function()
      assert.same({charge(1000), 0},
                  {charged("return nl.__testuse({B})",
                           "return nl.__testuse(B)")})
   end)

   it("is charged by the functions of views, once for itself and 128 bytes "
         .. "for each view", function()
      for call, views in pairs{
         ["B:transpose()"] = 1, ["B:permute(2, 1)"] = 1,
         ["B:reshape(1000)"] = 1, ["B:squeeze()"] = 1, ["B:expand(1)"] = 1,
         ["B:diagonal()"] = 1, ["B:flip(1)"] = 1, ["B:real()"] = 1,
         ["B:readonly()"] = 1, ["B:split(4)"] = 4,
      } do
         local r = table.pack(gen("return function(B) "
            .. "local nl = require 'numlu' "
            .. "local s0 = nl.memstats().since_gc "
            .. "local v = {" .. call .. "} "
            .. "local s1 = nl.memstats().since_gc "
            .. "return #v, s1 - s0, v[1][1] end")(
               numlu.ones(100, 10)):join())
         assert.same({n = 4, true, views, charge(1000) + 128 * views, 1.0},
                     r, call)
      end
   end)

   it("is charged by copy, astype, ravel, totable and the questions about "
         .. "the layout, besides their results", function()
      local own = charge(1000)
      for call, result in pairs{
         ["B:copy()"] = own, ["B:astype('int16')"] = 2000 + 128,
         ["B:ravel()"] = own, ["B:totable()"] = 128,
         ["B:isfortran()"] = 0, ["B:iscontiguous()"] = 0,
      } do
         assert.same({own + result, result},
                     {charged("return " .. call, "return " .. call)}, call)
      end
   end)

   it("is charged by triu, tril and adjoint and, once, in the list of "
         .. "concat and stack", function()
      local own = charge(1000)
      for call, result in pairs{
         ["nl.concat({B, B})"] = charge(2000),
         ["nl.stack({B, B, B}, 1)"] = charge(3000),
         ["B:expand(1):triu()"] = own + 128,       -- the view, the result
         ["B:expand(1):tril()"] = own + 128,
         ["B:expand(1):adjoint()"] = own + 128,
      } do
         assert.same({own + result, result},
                     {charged("return " .. call, "return " .. call)}, call)
      end
      -- a list that is refused charges what it has read
      assert.same({own, 0}, {charged("return pcall(nl.concat, {B, 1})",
                                     "return B[1]")})
   end)

   it("is charged by tostring, besides its view", function()
      assert.same({charge(1000) + 128, 128},
                  {charged("return tostring(B)", "return tostring(B)")})
   end)

   it("is charged by a function that raises on it", function()
      assert.same({charge(1000), 0},
                  {charged("return pcall(nl.array, B)", "return B[1]")})
   end)

   it("is not charged by memstats, isarray or a method lookup", function()
      assert.same({0, charge(1000)},
                  {charged("return nl.isarray(B), B.free, nl.memstats()",
                           "return B[1]")})
   end)

   it("is not charged by free() or <close>", function()
      assert.same({0, 0}, {charged("return B:free()",
                                   "return nl.isarray(B)")})
      assert.same({0, 0}, {charged("do local C <close> = B end",
                                   "return pcall(function() "
                                      .. "return B[1] end)")})
   end)

   it("is charged in the main state for an array a lane returns",
      function()
         local r = table.pack(gen([[
            return function()
               local nl = require "numlu"
               return nl.ones(10)
            end]])():join())
         local C = r[2]
         local s0 = numlu.memstats().since_gc
         assert.equals(1.0, C[10])
         assert.equals(charge(10), numlu.memstats().since_gc - s0)
         assert.equals(1.0, C[1])
         assert.equals(charge(10), numlu.memstats().since_gc - s0)
         assert.is_true(C:free())
      end)

   it("runs the threshold test once on an exempt access, which then "
         .. "sees an array its finalizer released", function()
      local A, D = numlu.ones(10), numlu.ones(10)
      local r = table.pack(gen([[
         return function(B, C)
            local nl = require "numlu"
            nl.gcoptions{threshold = 0, factor = 0}
            local ran = 0
            -- garbage with a finalizer, made in a coroutine that has
            -- ended, so that no register of this function keeps it
            local function garbage(f)
               coroutine.wrap(function() setmetatable({}, {__gc = f}) end)()
            end
            -- B: the access collects once, the finalizer runs, and the
            -- second access does not collect again
            garbage(function() ran = ran + 1 end)
            local v = B[1]
            local afterFirst = ran
            garbage(function() ran = ran + 1 end)
            local w = B[2]
            -- C: a finalizer that releases C during the collection of
            -- C's first access
            garbage(function() C:free() end)
            local ok, msg = pcall(function() return C[1] end)
            collectgarbage()
            return v, w, afterFirst, ran, ok, msg
         end]])(A, D):join())
      A:free()
      D:free()
      assert.same({true, 1.0, 1.0, 1, 2, false}, {r[1], r[2], r[3], r[4],
                                                   r[5], r[6]})
      assert.matches(released, r[7], 1, true)
      collectgarbage()
      assert.equals(base, live())
   end)
end)

describe("consumers of received arrays", function()
   -- The main state sends n blocks of 256 KB one after another through a
   -- Linda and drops each after the send; the lane receives each, uses it
   -- with use(nl, B) and forgets it. With a trigger of 2 MB in the lane at
   -- most about 9 dead blocks wait for its collector; without the charge
   -- the lane would collect only when Lua's own heap grows.
   local function peakOf(use, n)
      local linda = lanes.linda()
      local h = gen([[
         local use = ...
         return function(l, n)
            local nl = require "numlu"
            nl.gcoptions{threshold = 2 * 1024 * 1024, factor = 0}
            local f = assert(load("local nl, B = ... " .. use))
            for _ = 1, n do
               local _, B = l:receive(10, "blk")
               f(nl, B)
               l:send("ack", true)
            end
            return true
         end]], use)(linda, n)
      numlu.memstats{reset = true}
      for _ = 1, n do
         local A = numlu.zeros(32768)
         linda:send("blk", A)
         A:free()
         local key = linda:receive(10, "ack")
         assert.equals("ack", key)
      end
      assert.same({n = 2, true, true}, table.pack(h:join()))
      local peak = numlu.memstats().peak_buffers
      collectgarbage()
      assert.equals(base, live())
      return peak - base
   end

   it("that reduces holds at most the trigger amount", function()
      local peak = peakOf("return nl.__testuse(B)", 300)
      assert.is_true(peak <= 12, "peak of " .. peak .. " buffers")
   end)

   it("that only reads elements holds at most the trigger amount",
      function()
         local peak = peakOf("return B[1] + B[#B]", 300)
         assert.is_true(peak <= 12, "peak of " .. peak .. " buffers")
      end)

   it("that forwards with <close> is never charged and holds no block",
      function()
      -- the main state drops each block it gets back at once, so only
      -- the forwarder's reference could keep it
      local linda = lanes.linda()
      local h = gen([[
         return function(l, n)
            local nl = require "numlu"
            local s0 = nl.memstats().since_gc
            for _ = 1, n do
               local _, blk <close> = l:receive(10, "in")
               l:send("out", blk)
            end
            return nl.memstats().since_gc - s0
         end]])(linda, 50)
      numlu.memstats{reset = true}
      for _ = 1, 50 do
         local A = numlu.zeros(1000)
         linda:send("in", A)
         A:free()
         local _, B = linda:receive(10, "out")
         assert.equals(0.0, B[1000])
         B:free()
      end
      assert.same({n = 2, true, 0}, table.pack(h:join()))
      local peak = numlu.memstats().peak_buffers - base
      assert.is_true(peak <= 3, "peak of " .. peak .. " buffers")
      assert.equals(base, live())
   end)
end)

describe("one array in several lanes", function()
   it("is read element by element by two lanes without a reference per "
         .. "access (#164)", function()
      -- Both lanes read all elements again and again while the main state
      -- counts the references to the buffer: one per array object, here
      -- and in each lane. A reference taken per access would show up in
      -- the samples (and cost a shared cache line, 150 ns per element).
      local n, rounds = 2000, 200
      local A = numlu.zeros(n // 2, 2)
      for k = 1, n do
         A[k] = k
      end
      local linda = lanes.linda()
      local reader = gen([[
         return function(l, B, rounds)
            l:send("ready", true)
            l:receive(10, "go")
            local sum = 0
            for _ = 1, rounds do
               for k = 1, #B do
                  sum = sum + B[k]
               end
               for _, v in pairs(B) do
                  sum = sum + v
               end
               for j = 1, B:size(2) do
                  for i = 1, B:size(1) do
                     sum = sum + B(i, j)
                  end
               end
            end
            l:send("done", sum)
            l:receive(30, "end")
            return true
         end]])
      local h1, h2 = reader(linda, A, rounds), reader(linda, A, rounds)
      for _ = 1, 2 do
         assert.equals("ready", (linda:receive(10, "ready")))
      end
      assert.equals(3, numlu.__testrefs(A))
      linda:send("go", true)
      linda:send("go", true)
      local most, samples = 0, 0
      repeat
         for _ = 1, 100 do
            most = math.max(most, numlu.__testrefs(A))
            samples = samples + 1
         end
      until linda:count("done") == 2 or h1.status == "error"
         or h2.status == "error"
      assert.equals(3, most, "in " .. samples .. " samples")
      local expected = 3.0 * rounds * (n * (n + 1) // 2)
      for _ = 1, 2 do
         local _, sum = linda:receive(10, "done")
         assert.equals(expected, sum)
      end
      linda:send("end", true)
      linda:send("end", true)
      assert.same({n = 2, true, true}, table.pack(h1:join()))
      assert.same({n = 2, true, true}, table.pack(h2:join()))
      assert.is_true(A:free())
      assert.equals(base, live())
   end)

   it("shows the elements that lanes wrote into their parts", function()
      local A = numlu.zeros(2, 500)
      local writer = gen([[
         return function(V, sign)
            for k = 1, #V do
               V[k] = sign * k
            end
            return true
         end]])
      local h1, h2 = writer(A(1, ":"), 1), writer(A(2, ":"), -1)
      assert.same({n = 2, true, true}, table.pack(h1:join()))
      assert.same({n = 2, true, true}, table.pack(h2:join()))
      for j = 1, 500 do
         assert.equals(1.0 * j, A(1, j))
         assert.equals(-1.0 * j, A(2, j))
      end
      A:free()
   end)

   it("shows what lanes wrote with set, assign and fill", function()
      local A, B = numlu.zeros(300, 3), numlu.seq(1, 300)
      local function writer(code)
         return gen("return function(V, B) for _ = 1, 50 do " .. code
                       .. " end return true end")
      end
      local hs = {
         writer("V:fill(7)")(A(":", 1)),
         writer("V:assign(B)")(A(":", 2), B),
         writer("for i = 1, #V do V:set(i, B(i)) end")(A(":", 3), B),
      }
      for _, h in ipairs(hs) do
         assert.same({n = 2, true, true}, table.pack(h:join()))
      end
      assert.is_true(A(":", 1):allclose(7))
      assert.is_true(A(":", 2):equal(B))
      assert.is_true(A(":", 3):equal(B))
   end)
end)

describe("the views of an array in several lanes", function()
   it("write into the memory of the array", function()
      -- one part of a split per lane, and a view that a lane returns
      local A = numlu.zeros(100, 8)
      local writer = gen([[
         return function(V, i)
            V:transpose():flip(2)(":", 1):fill(i)     -- the last row
            V:diagonal():fill(-i)
            return V:permute(2, 1)
         end]])
      local hs = {}
      for i, part in ipairs{A:split(4, 2)} do
         hs[i] = writer(part, i)
      end
      for i, h in ipairs(hs) do
         local ok, V = h:join()
         assert.is_true(ok)
         assert.same({2, 100}, V.shape)
         assert.equals(1.0 * i, V(1, 100))
         assert.equals(-1.0 * i, A(1, 2 * i - 1))
         assert.equals(-1.0 * i, A(2, 2 * i))
         assert.equals(1.0 * i, A(100, 2 * i))
         V(1, ":"):fill(9)
         assert.equals(9.0, A(50, 2 * i - 1))
      end
   end)
end)

describe("a read-only array", function()
   local refused = "the array is read-only; A:copy() gives one that can "
      .. "be written"

   it("can be read but not written, also through a slice", function()
      local A = numlu.ones(2, 3)
      local R = A:readonly()
      for _, V in ipairs{R, R(1, ":"), R({2, 1, -1}, ":")} do
         local ok, msg = pcall(function() V[1] = 5 end)
         assert.is_false(ok)
         assert.matches("received_spec%.lua:%d+: ", msg)
         assert.equals(refused, msg:sub(-#refused))
         assert.equals(1.0, V[1])
      end
      -- the array itself stays writable, and the view shows it
      A[1] = 7
      assert.equals(7.0, R[1])
      for k, v in pairs(R) do
         assert.equals(A[k], v)
      end
      -- a wrong index is named first
      local _, msg = pcall(function() R[0] = 5 end)
      assert.matches("index 0: indices count from 1", msg, 1, true)
   end)

   it("is refused by set, assign and fill, but is a source (#261)",
      function()
         local A = numlu.ones(2, 3)
         local B = numlu.zeros(2, 3)
         local R = A:readonly()
         for name, f in pairs{
            ["A:set: "] = function() R:set(1, 1, 5) end,
            ["A:assign: "] = function() R(":", {1, 2}):assign(
                  B(":", {1, 2})) end,
            ["A:fill: "] = function() R:fill(5) end,
         } do
            local ok, msg = pcall(f)
            assert.is_false(ok)
            assert.matches("received_spec%.lua:%d+: A:", msg)
            assert.equals(name .. refused, msg:sub(-#refused - #name))
         end
         -- a wrong index is named before, a wrong value after it
         local _, msg = pcall(R.set, R, 3, 1, 5)
         assert.matches("A:set: index 3 on axis 1", msg, 1, true)
         _, msg = pcall(R.set, R, 1, 1, true)
         assert.matches(refused, msg, 1, true)
         assert.is_true(A:allclose(1))
         local a, b = numlu.__testrefs(A), numlu.__testrefs(B)
         B:assign(R)
         assert.is_true(B:equal(A))
         assert.equals(a, numlu.__testrefs(A), "no reference is left")
         assert.equals(b, numlu.__testrefs(B), "no reference is left")
      end)

   it("can be compared", function()
      local A = numlu.ones(3)
      local R = A:readonly()
      assert.is_true(R:equal(A))
      assert.is_true(R:equal(R))
      assert.is_true(R:allclose(1))
      assert.is_true(numlu.allclose(A, R))
      assert.is_true(R:isclose(R)[3])
      assert.equals(2, numlu.__testrefs(A), "no reference is left")
   end)

   it("stays read-only in a lane", function()
      local R = numlu.ones(3):readonly()
      local r = table.pack(gen([[
         return function(B)
            local ok, msg = pcall(function() B[1] = 5 end)
            return ok, msg, B[1]
         end]])(R):join())
      assert.is_true(r[1])
      assert.is_false(r[2])
      assert.matches(refused, r[3], 1, true)
      assert.equals(1.0, r[4])
   end)
end)

describe("the keeper copy of an array", function()
   it("is freed by linda:receive, also inside a record", function()
      local linda = lanes.linda()
      local A = numlu.ones(100)
      linda:send("k", A)
      assert.is_false(A:free(), "the keeper copy holds the buffer")
      local _, B = linda:receive(1, "k")
      assert.is_true(B:free(), "the keeper copy was freed by the receive")
      A = numlu.ones(100)
      linda:send("k", {data = A, t = 1})
      A:free()
      local _, rec = linda:receive(1, "k")
      assert.equals(1, rec.t)
      assert.equals(1.0, rec.data[100])
      assert.is_true(rec.data:free())
      assert.equals(base, live())
   end)

   it("is freed by the keeper's collector after linda:set drops it",
      function()
         local linda = lanes.linda()
         local A = numlu.ones(100)
         linda:set("k", A)
         A:free()
         local _, B = linda:get("k")
         assert.equals(1.0, B[1])
         B:free()
         assert.equals(base + 1, live())
         linda:set("k")                  -- the keeper drops its copy
         local ops = 0
         while live() > base and ops < 5000 do
            linda:set("other", ops)
            ops = ops + 1
         end
         assert.equals(base, live(), "after " .. ops .. " operations")
      end)
end)

describe("__gc of the arrays", function()
   it("leaves a userdata without numlu's metatable alone", function()
         -- a script can call it through numlu.__array_mt with any value
         local A = numlu.ones(10)
         debug.setmetatable(A, nil)
         mt.__gc(A)
         debug.setmetatable(A, mt)
         assert.equals(1.0, A[1], "still usable")
         assert.is_true(A:free())
      end)
end)

describe("an internal userdata", function()
   local refused = "numlu: a numlu test object cannot be passed between "
      .. "lanes"

   it("cannot be a lane argument", function()
      local ok, msg = pcall(gen([[return function(x) return x end]]),
                            numlu.__testinternal())
      assert.is_false(ok)
      assert.matches(refused, msg, 1, true)
   end)

   it("cannot be sent through a Linda, also inside a table", function()
      local linda = lanes.linda()
      local ok, msg = pcall(linda.send, linda, "k", numlu.__testinternal())
      assert.is_false(ok)
      assert.matches(refused, msg, 1, true)
      ok, msg = pcall(linda.send, linda, "k", {numlu.__testinternal()})
      assert.is_false(ok)
      assert.matches(refused, msg, 1, true)
      assert.equals(0, linda:get("k"), "nothing was sent")
   end)

   it("cannot be the result of a lane", function()
      local h = gen([[
         return function()
            local nl = require "numlu"
            return nl.__testinternal()
         end]])()
      local ok, msg = pcall(h.join, h)
      assert.is_false(ok)
      assert.matches(refused, msg, 1, true)
   end)
end)
