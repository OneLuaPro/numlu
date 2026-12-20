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
-- emergency collection runs makes the retry fail too.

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
   -- each function, the first allocation and its retry failing
   local cases = {
      {"zeros", "shape 2x3 of float64", function() return numlu.zeros(2, 3)
      end},
      {"ones", "shape 4 of int16", function()
          return numlu.ones(4, {dtype = "int16"}) end},
      {"full", "shape 2x2 of bool", function()
          return numlu.full(2, 2, true) end},
      {"eye", "shape 3x3 of float64", function() return numlu.eye(3) end},
      {"diag", "shape 2x2 of float64", function()
          return numlu.diag(numlu.ones(2)) end},
      {"array", "shape 2x2 of float64", function()
          return numlu.array{{1, 2}, {3, 4}} end},
      {"seq", "shape 5 of int64", function()
          return numlu.seq(1, 5, 1, {dtype = "int64"}) end},
      {"linspace", "shape 7 of float64", function()
          return numlu.linspace(0, 1, 7) end},
   }
   for _, c in ipairs(cases) do
      it("in numlu." .. c[1] .. " after the emergency collection",
         function()
            local base = numlu.memstats()
            local operand
            if c[1] == "diag" then
               operand = numlu.ones(2)     -- made before the switch is set
               c[3] = function() return numlu.diag(operand) end
            end
            garbage(function() failAlloc(1) end)
            failAlloc(1)
            usage("numlu." .. c[1] .. ": not enough memory for an array of "
                     .. c[2], c[3])
            operand = nil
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
   end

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
