-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- hooks_spec.lua - the emergency collection and the paths of "not enough
-- memory" (task bind-gc, design section 6, #101, #199, #253). Runs in a
-- process of its own against the test copy of the module built with
-- LNL_TEST_HOOKS (src/binding/hooks/), which has the test switch of
-- nl_alloc as numlu.__testfailalloc(n): the n-th allocation attempt from
-- now on fails once. A finalizer that sets the switch again while the
-- emergency collection runs makes the retry fail too. The finalizers of
-- that collection also run inside the core call of assign (task
-- api-write, #107, #261). copy, astype and ravel make their result like
-- diag (task api-copy, #263), and so do concat, stack, triu, tril and
-- adjoint (task api-join, #264).

require "nlspec"
local numlu = require "numlu"

local failAlloc = numlu.__testfailalloc
local free = rawget(numlu, "__array_mt").free

-- f() must raise an error; returns its message
local function errorOf(f)
   local ok, msg = pcall(f)
   assert.is_false(ok, "expected an error")
   assert.is_string(msg)
   return msg
end

local pos = "^[^\n]-hooks_spec%.lua:%d+: "

-- f() must raise exactly "<position><text>"
local function usage(text, f)
   local msg = errorOf(f)
   local p = msg:match(pos)
   assert.is_not_nil(p, msg)
   assert.equals(text, msg:sub(#p + 1))
end

-- Garbage with a finalizer that calls fn; made in a function of its own,
-- so that no register of the caller keeps it alive
local function garbage(fn)
   setmetatable({}, {__gc = fn})
end

local saved
before_each(function()
   saved = collectgarbage("incremental")
   collectgarbage(saved)
   collectgarbage()
end)
after_each(function()
   failAlloc(0)
   collectgarbage("restart")
   collectgarbage(saved)
   collectgarbage()
end)

describe("the emergency collection", function()
   it("runs when an allocation fails, and the retry succeeds", function()
      local ran = false
      garbage(function() ran = true end)
      failAlloc(1)
      local A = numlu.zeros(10)
      assert.is_true(ran)
      assert.equals(10, #A)
      -- a full collection: the counter starts again with this array
      assert.equals(80 + 128, numlu.memstats().since_gc)
   end)

   it("runs also while the collector is stopped", function()
      collectgarbage("stop")
      local ran = false
      garbage(function() ran = true end)
      failAlloc(1)
      local A = numlu.ones(3)
      assert.is_true(ran)
      assert.equals(1.0, A[3])
      assert.is_false(collectgarbage("isrunning"))
   end)

   it("does nothing inside a finalizer, where Lua refuses it", function()
      -- the callback runs, Lua returns -1 and collects nothing; the
      -- retry of nl_alloc succeeds, because the switch fails only one
      -- attempt (without memory it would report "not enough memory")
      -- (and the counter is not reset)
      local inner, result
      local keep = numlu.zeros(1)        -- the counter above 0
      garbage(function()
         garbage(function() inner = true end)
         inner = false
         local before = numlu.memstats().since_gc
         failAlloc(1)
         local ok, A = pcall(numlu.zeros, 3)
         result = {ok, ok and #A, inner,
                   numlu.memstats().since_gc - before, before > 0}
      end)
      collectgarbage()
      assert.same({true, 3, false, 24 + 128, true}, result)
      assert.equals(1, #keep)
   end)
end)

describe("not enough memory", function()
   -- each function, the first allocation and its retry failing; an
   -- operand is made before the switch is set
   local cases = {
      {"zeros", "shape 2x3 of float64", function() return numlu.zeros(2, 3)
      end},
      {"ones", "shape 4 of int16", function()
          return numlu.ones(4, {dtype = "int16"}) end},
      {"full", "shape 2x2 of bool", function()
          return numlu.full(2, 2, true) end},
      {"eye", "shape 3x3 of float64", function() return numlu.eye(3) end},
      {"diag", "shape 2x2 of float64", function(A)
          return numlu.diag(A) end, numlu.ones(2)},
      {"array", "shape 2x2 of float64", function()
          return numlu.array{{1, 2}, {3, 4}} end},
      {"seq", "shape 5 of int64", function()
          return numlu.seq(1, 5, 1, {dtype = "int64"}) end},
      {"linspace", "shape 7 of float64", function()
          return numlu.linspace(0, 1, 7) end},
      {"isclose", "shape 3 of bool", function(A)
          return numlu.isclose(A, 1) end, numlu.ones(3)},
      {"copy", "shape 2x3 of float64", function(A)
          return A:copy() end, numlu.ones(2, 3)},
      {"astype", "shape 2x3 of int16", function(A)
          return A:astype("int16") end, numlu.ones(2, 3)},
      {"ravel", "shape 6 of float64", function(A)
          return A:ravel() end, numlu.ones(2, 3)},
      {"concat", "shape 4x3 of float64", function(A)
          return numlu.concat{A, A} end, numlu.ones(2, 3)},
      {"stack", "shape 2x3x2 of float64", function(A)
          return numlu.stack{A, A} end, numlu.ones(2, 3)},
      {"triu", "shape 2x3 of float64", function(A)
          return A:triu() end, numlu.ones(2, 3)},
      {"tril", "shape 2x3 of float64", function(A)
          return A:tril() end, numlu.ones(2, 3)},
      {"adjoint", "shape 3x2 of float64", function(A)
          return A:adjoint() end, numlu.ones(2, 3)},
   }
   for _, c in ipairs(cases) do
      it("in numlu." .. c[1] .. " after the emergency collection",
         function()
            local base = numlu.memstats()
            garbage(function() failAlloc(1) end)
            failAlloc(1)
            usage("numlu." .. c[1] .. ": not enough memory for an array of "
                     .. c[2], function() local R = c[3](c[4]) return R end)
            collectgarbage()
            local after = numlu.memstats()
            assert.equals(base.live_bytes, after.live_bytes)
            assert.equals(base.live_buffers, after.live_buffers)
         end)
   end
end)

describe("a finalizer of the emergency collection", function()
   for _, mode in ipairs{"incremental", "generational"} do
      it("that releases the operand gives the clear error (" .. mode .. ")",
         function()
            collectgarbage(mode)
            local base = numlu.memstats().live_bytes
            local v = numlu.ones(3)
            garbage(function() free(v) end)
            failAlloc(1)                 -- the buffer of the result
            usage("numlu.diag: argument #1 is an array that has been "
                     .. "released (A:free(), <close> or its finalizer)",
                  function() return numlu.diag(v) end)
            assert.is_false(free(v))
            collectgarbage()
            assert.equals(base, numlu.memstats().live_bytes)
         end)

      it("that releases the source of a copy gives it too (" .. mode .. ")",
         function()
            collectgarbage(mode)
            local base = numlu.memstats().live_bytes
            for name, call in pairs{
               copy = function(A) return A:copy{order = "C"} end,
               astype = function(A) return A:astype("int8") end,
               ravel = function(A) return A:ravel() end,
               triu = function(A) return A:triu() end,
               tril = function(A) return A:tril(-1) end,
               adjoint = function(A) return A:adjoint() end,
            } do
               local A = numlu.ones(2, 3)
               garbage(function() free(A) end)
               failAlloc(1)              -- the buffer of the result
               usage("numlu." .. name .. ": argument #1 is an array that "
                        .. "has been released (A:free(), <close> or its "
                        .. "finalizer)", function() return call(A) end)
            end
            collectgarbage()
            assert.equals(base, numlu.memstats().live_bytes)
         end)

      it("that releases an array of a list gives it too (" .. mode .. ")",
         function()
            collectgarbage(mode)
            local base = numlu.memstats().live_bytes
            for _, name in ipairs{"concat", "stack"} do
               local t = {numlu.ones(2, 3), numlu.ones(2, 3),
                          numlu.ones(2, 3)}
               local third = t[3]
               -- the list is empty then, its arrays are on Lua's stack
               garbage(function()
                  free(third)
                  t[1], t[2], t[3] = nil, nil, nil
               end)
               failAlloc(1)              -- the buffer of the result
               usage("numlu." .. name .. ": t[3] is an array that has been "
                        .. "released (A:free(), <close> or its finalizer)",
                     function() return numlu[name](t) end)
               -- without the release the result is complete
               t = {numlu.ones(2, 3), numlu.ones(2, 3)}
               garbage(function() t[1], t[2] = nil, nil end)
               failAlloc(1)
               local R = numlu[name](t)
               assert.is_nil(t[1])
               assert.is_true(R:equal(numlu.ones(R.shape)))
            end
            collectgarbage()
            assert.equals(base, numlu.memstats().live_bytes)
         end)
   end

   it("never runs in a function of views, which allocates no buffer",
      function()
         -- so the release of the operand while a view is created is tested
         -- with Lua's collector in views_spec.lua (#262)
         local ran = false
         local Z = numlu.zeros(2, 2, {dtype = "complex128"})
         garbage(function() ran = true end)
         failAlloc(1)
         local views = {Z:transpose(), Z:permute(2, 1), Z:reshape(4),
                        Z:squeeze(), Z:expand(1), Z:diagonal(), Z:flip(1),
                        Z:real(), Z:imag(), Z:readonly(), Z(":", 1),
                        Z:split(2)}
         assert.equals(13, #views)
         assert.is_false(ran)
         assert.equals(3, #numlu.zeros(3))      -- meets the switch
         assert.is_true(ran)
      end)

   it("that changes the table of array is caught by the second walk",
      function()
         local t = {{1, 2}, {3, 4}}
         garbage(function() t[2] = {5} end)
         failAlloc(1)
         local msg = errorOf(function() return numlu.array(t) end)
         assert.matches("numlu.array: t[2] has 1 element, t[1] has 2", msg,
                        1, true)
      end)
end)

-- assign holds its operands while the copy of a source that shares memory
-- with the target is allocated, the only allocation inside a core call so
-- far (task api-write, design section 6, rule (1), #107, #200, #261)
describe("a finalizer inside assign", function()
   local refs = numlu.__testrefs

   local function counted(n)
      local A = numlu.zeros(n)
      for k = 1, n do
         A[k] = k
      end
      return A
   end

   local function list(A)
      local t = {}
      for k = 1, #A do
         t[k] = A[k]
      end
      return t
   end

   for _, mode in ipairs{"incremental", "generational"} do
      it("may release both operands (" .. mode .. ")", function()
         collectgarbage(mode)
         local base = numlu.memstats().live_bytes
         local A = counted(6)
         local V, W = A({2, 6}), A({1, 5})
         local held
         garbage(function()
            free(V)
            free(W)
            held = refs(A)
         end)
         failAlloc(1)                    -- the copy of the source
         V:assign(W)
         assert.equals(3, held, "A and the two operands of the call")
         assert.equals(1, refs(A))
         assert.same({1.0, 1.0, 2.0, 3.0, 4.0, 5.0}, list(A))
         -- nothing in Lua refers to the memory any more: only the call
         V, W = A({2, 6}), A({1, 5})
         local last = {}
         garbage(function()
            last[1], last[2], last[3] = free(A), free(V), free(W)
         end)
         failAlloc(1)
         V:assign(W)
         assert.same({false, false, false}, last)
         collectgarbage()
         assert.equals(base, numlu.memstats().live_bytes)
      end)

      it("may use numlu, also the same arrays (" .. mode .. ")", function()
         collectgarbage(mode)
         local A, B = counted(6), counted(70)
         local ran
         garbage(function()
            B({2, 70}):assign(B({1, 69}))    -- a copy inside the copy
            A:set(6, 60)
            A({1, 1}):fill(10)
            ran = A({1, 5}):equal(A({1, 5})) and #numlu.zeros(1000)
         end)
         failAlloc(1)
         A({2, 5}):assign(A({1, 4}))
         assert.equals(1000, ran)
         assert.same({10.0, 10.0, 2.0, 3.0, 4.0, 60.0}, list(A))
         assert.equals(1.0, B[2])
         assert.equals(69.0, B[70])
      end)
   end

   it("cannot help if there is no memory: nothing is written", function()
      local A = counted(6)
      local V, W = A({2, 6}), A({1, 5})
      local base = numlu.memstats()
      garbage(function() failAlloc(1) end)
      failAlloc(1)
      usage("A:assign: not enough memory for a copy of the source, which "
               .. "shares memory with the target (shape 5 of float64)",
            function() V:assign(W) end)
      assert.same({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, list(A))
      assert.equals(3, refs(A))
      assert.equals(base.live_bytes, numlu.memstats().live_bytes)
      V:assign(W)
      assert.same({1.0, 1.0, 2.0, 3.0, 4.0, 5.0}, list(A))
   end)

   it("is not needed for a source with memory of its own", function()
      local A = counted(4)
      failAlloc(1)                       -- no allocation meets the switch
      A:assign(A:readonly())
      A({1, 2}):assign(A({3, 4}))
      A:fill(1)
      local ran = false
      garbage(function() ran = true end)
      local B = numlu.zeros(1)           -- this one does
      assert.is_true(ran)
      assert.equals(1, #B)
   end)
end)
