-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- capi_retain_spec.lua - handles, which hold the elements of an array
-- beyond the call (task capi-retain, design section 4, #65, #106, #118,
-- #205, #268; catalog section 18): the entries retain, bufferInfo and
-- release through the foreign C modules capimod, holdmod (threads without a
-- Lua state) and ownmod (foreign memory). Runs against the test copy of the
-- module for numlu.__testfailalloc and numlu.__testrefs.

require "nlspec"

local suffix = package.config:sub(1, 1) == "\\" and "\\?.dll" or "/?.so"
package.cpath = os.getenv "NUMLU_TEST_CAPI" .. suffix .. ";"
   .. package.cpath

local numlu = require "numlu"
local capi = require "capimod"
local hold = require "holdmod"
local own = require "ownmod"

local OK, EINVAL = 0, 1

local function collect()
   collectgarbage()
   collectgarbage()
end

-- Garbage whose finalizer calls fn, made in a coroutine that ends, so
-- that no register keeps it alive
local function garbage(fn)
   coroutine.wrap(function() setmetatable({}, {__gc = fn}) end)()
end

local function errorOf(f, ...)
   local ok, msg = pcall(f, ...)
   assert.is_false(ok, "expected an error")
   assert.is_string(msg)
   return msg
end

local function blocks()
   return numlu.memstats().live_buffers
end

local base, old, mode
before_each(function()
   mode = collectgarbage("incremental")
   collect()
   base = numlu.memstats()
   old = numlu.gcoptions()
end)
after_each(function()
   numlu.__testfailalloc(0)
   numlu.gcoptions(old)
   collectgarbage(mode)
   collect()
   -- no array and no handle is left
   local now = numlu.memstats()
   for _, k in ipairs{"live_buffers", "live_bytes", "foreign_buffers",
                      "foreign_bytes"} do
      assert.equals(base[k], now[k], k)
   end
end)

-- bufferInfo of a new handle, after the array has been given up
local function held(A)
   local h = capi.hold(A)
   A:free()
   local code, t = capi.held(h)
   capi.drop(h)
   assert.equals(OK, code)
   return t
end

describe("retain and bufferInfo", function()
   it("describe an array of every dtype as info does", function()
      for _, name in ipairs{"bool", "int8", "uint8", "int16", "uint16",
                            "int32", "uint32", "int64", "float32",
                            "float64", "complex64", "complex128"} do
         local A = numlu.zeros(2, 3, 4, {dtype = name})
         local _, t = capi.info(A)
         assert.same(t, held(A), name)
      end
   end)

   it("describe views, read-only and empty arrays and 32 axes", function()
      local A = numlu.seq(1, 24):reshape(4, 6)
      local ones = {}
      for k = 1, 32 do ones[k] = 1 end
      for _, V in ipairs{A:transpose(), A({1, 4, 2}, ":"), A(2, ":"),
                         A:flip(2), A({3, 1, -1}, {2, 5, 3}), A:expand(2),
                         A:readonly(), numlu.zeros(3, 0, 2),
                         numlu.zeros(ones)} do
         local _, t = capi.info(V)
         assert.same(t, held(V))
      end
      assert.equals(1, held(A:readonly()).flags)
      assert.equals(0, held(A(":", ":")).flags)
   end)

   it("take a negative index and an upvalue, also in a coroutine",
      function()
         local A = numlu.ones(5)
         for _, how in ipairs{"argument", "negative", "upvalue"} do
            local h = coroutine.wrap(capi.hold)(A, how)
            assert.same({5}, select(2, capi.held(h)).shape)
            capi.drop(h)
         end
   end)

   it("fill at most the bytes the module asked for", function()
      local h = capi.hold(numlu.ones(3))
      local code, t, changed = capi.held(h, 96)
      assert.same({OK, 96, {3}}, {code, t.size, t.shape})
      assert.is_true(changed <= 48)
      code, t, changed = capi.held(h, 44)
      assert.same({OK, 44, 0}, {code, t.size, t.flags})
      assert.is_true(changed <= 44)
      for _, size in ipairs{0, 8, 43} do
         assert.same({EINVAL, false, 8}, {capi.held(h, size)})
         assert.same({EINVAL, false, 8}, {capi.held(nil, size)})
      end
      capi.drop(h)
   end)

   it("NULL is no handle, and release does nothing with it", function()
      local code, cleared = capi.held(nil)
      assert.same({EINVAL, true}, {code, cleared})
      capi.drop(nil)
   end)
end)

describe("a handle", function()
   it("keeps the elements when the array is gone", function()
      local A = numlu.seq(1, 1000)
      local w = hold.start(A, "sum", 1)
      assert.is_false(A:free())                 -- the memory stays
      collect()
      local x = numlu.zeros(1000)               -- would take it over
      assert.same({500500.0, 0}, {hold.join(w)})
      assert.equals(0.0, x[1])
      -- the same without free: the collector takes the array and its view
      w = coroutine.wrap(function()
         return hold.start(numlu.seq(1, 1000){1, 999, 2}:flip(), "sum", 2)
      end)()
      collect()
      assert.equals(base.live_buffers + 3, blocks())    -- x, two blocks
      assert.same({250000.0, 0}, {hold.join(w)})
      assert.equals(base.live_buffers + 1, blocks())
      x:free()
   end)

   it("is one reference and one block, every retain a new one", function()
      local A = numlu.ones(10)
      local before, h = blocks(), {}
      for k = 1, 100 do
         h[k] = capi.hold(A)
         assert.equals(1 + k, numlu.__testrefs(A))
         assert.equals(before + k, blocks())
      end
      for k = 1, 100 do
         assert.not_equals(h[k], h[k % 100 + 1])
         assert.same({10}, select(2, capi.held(h[k])).shape)
         capi.drop(h[k])
         assert.equals(101 - k, numlu.__testrefs(A))
      end
      assert.equals(before, blocks())
      assert.is_true(A:free())
   end)

   it("shares the elements with the arrays on them", function()
      local A = numlu.zeros(6)
      hold.join(hold.start(A{1, 6, 2}, "fill", 2))
      assert.same({2.0, 0.0, 4.0, 0.0, 6.0, 0.0}, A:totable())
      local w = hold.start(A, "sum", 1)
      A[2] = 100                                -- the thread still waits
      assert.same({112.0, 0}, {hold.join(w)})
      assert.is_false((pcall(hold.start, A:readonly(), "fill", 1)))
   end)

   it("lets nothing happen in Lua: no charge, no collection", function()
      local A = numlu.ones(10)
      numlu.gcoptions{threshold = 0, factor = 0}
      local ran = false
      garbage(function() ran = true end)
      local since = numlu.memstats().since_gc
      local h = capi.hold(A)
      assert.equals(since, numlu.memstats().since_gc)
      capi.drop(h)
      assert.equals(since, numlu.memstats().since_gc)
      assert.is_false(ran)
   end)

   it("holds foreign memory: its owner gets it back at the last release, "
         .. "in that thread", function()
      local function make()
         return own.make{shape = {3}, strides = {-8}, offset = 2}
      end
      local before = own.stats()
      -- released here
      local h = coroutine.wrap(function() return capi.hold(make()) end)()
      collect()
      assert.equals(before.released, own.stats().released)
      assert.equals(base.foreign_buffers + 1,
                    numlu.memstats().foreign_buffers)
      assert.same({-8}, select(2, capi.held(h)).strides)
      capi.drop(h)
      local now = own.stats()
      assert.equals(before.released + 1, now.released)
      assert.equals(before.otherthread, now.otherthread)
      -- released in a thread
      local w = coroutine.wrap(function()
         return hold.start(make(), "sum", 1)
      end)()
      collect()
      assert.equals(before.released + 1, own.stats().released)
      assert.same({6.0, 0}, {hold.join(w)})
      now = own.stats()
      assert.equals(before.released + 2, now.released)
      assert.equals(before.otherthread + 1, now.otherthread)
      assert.same({0, 0, 0}, {now.twice, now.wrongdata, now.live})
   end)
end)

describe("retain refuses", function()
   it("everything that is no array, as checkArray does", function()
      for _, x in ipairs{1, "x", true, {}, print, numlu,
                         numlu.complex.cmplx(1, 2), io.stdout} do
         local msg = errorOf(capi.hold, x)
         assert.matches("bad argument #1 to", msg, 1, true)
         assert.matches("numlu.array expected, got ", msg, 1, true)
      end
      assert.matches("got a plain table; use numlu.array{...}",
                     errorOf(capi.hold, {1}), 1, true)
   end)

   it("a released array", function()
      local A = numlu.ones(3)
      A:free()
      for _, how in ipairs{"argument", "negative", "upvalue"} do
         local msg = errorOf(function() return (capi.hold(A, how)) end)
         assert.matches("numlu_CAPI.retain: the array has been released "
                           .. "(A:free(), <close> or its finalizer)", msg,
                        1, true)
         if how == "argument" then
            assert.matches("^[^\n]*capi_retain_spec%.lua:%d+: numlu_CAPI",
                           msg)
         end
      end
   end)
end)

describe("retain without memory", function()
   it("collects and tries again, also with a stopped collector", function()
      local A, ran = numlu.ones(3), false
      garbage(function() ran = true end)
      collectgarbage("stop")
      numlu.__testfailalloc(1)
      local h = capi.hold(A)
      collectgarbage("restart")
      assert.is_true(ran)
      assert.same({3}, select(2, capi.held(h)).shape)
      capi.drop(h)
   end)

   it("raises 'not enough memory' if the second try fails too", function()
      local A = numlu.ones(3)
      garbage(function() numlu.__testfailalloc(1) end)
      numlu.__testfailalloc(1)
      assert.matches("numlu_CAPI.retain: not enough memory",
                     errorOf(capi.hold, A), 1, true)
      assert.equals(1, numlu.__testrefs(A))
      assert.equals(base.live_buffers + 1, blocks())
      A:free()
   end)

   it("notices an array that its own collection released", function()
      for _, again in ipairs{false, true} do
         local A = numlu.ones(3)
         garbage(function()
            A:free()
            if again then
               numlu.__testfailalloc(1)         -- no memory either
            end
         end)
         numlu.__testfailalloc(1)
         assert.matches("numlu_CAPI.retain: the array has been released",
                        errorOf(capi.hold, A), 1, true)
         assert.equals(base.live_buffers, blocks())
      end
   end)
end)

describe("the second safe order", function()
   for _, m in ipairs{"incremental", "generational"} do
      it("reads an array that the collection of create released, " .. m,
         function()
            collectgarbage(m)
            numlu.gcoptions{threshold = 0, factor = 0}
            for _ = 1, 50 do
               local A = numlu.ones(100)
               garbage(function() A:free() end)
               assert.equals(100.0, capi.retained(A))
               assert.equals("numlu.array (released)", tostring(A))
            end
      end)
   end
end)

describe("threads without a Lua state", function()
   it("read and release handles while Lua gives up the array", function()
      local T, sum = 8, 0
      for round = 1, 60 do
         local A = round % 2 == 0 and numlu.seq(1, 200)
            or own.make{shape = {60}, n = 60}
         local n = A.shape[1]
         local w = {}
         for t = 1, T do
            w[t] = hold.start(t % 2 == 0 and A or A:flip(), "sum",
                              1 + 5 * t)
         end
         for t = 1, T do hold.go(w[t]) end
         A:free()
         collectgarbage()
         for t = 1, T do
            local s, wrong = hold.join(w[t])
            assert.same({n * (n + 1) / 2, 0}, {s, wrong})
            sum = sum + s
         end
         collect()
         assert.equals(base.live_buffers, blocks())
      end
      assert.equals(8 * 30 * (20100 + 1830), sum)
      local s = own.stats()
      assert.same({0, 0, 0}, {s.live, s.twice, s.wrongdata})
   end)
end)
