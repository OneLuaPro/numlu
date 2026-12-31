-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- capi_lanes_spec.lua - the public C API with arrays received from other
-- lanes and with foreign C modules loaded in several lanes (task
-- capi-base, design section 6, #202, #203, #205, #266, #267), and handles
-- that go from lane to lane (capi-retain, #268). A lane that returns an
-- array gives the main state a received one. Runs in a process
-- of its own against the test copy of the module, not under
-- ThreadSanitizer (test/lua/CMakeLists.txt); exit code 77 (skipped) if
-- lanes is not installed next to the interpreter.

require "nlspec"

local suffix = package.config:sub(1, 1) == "\\" and "\\?.dll" or "/?.so"
package.cpath = os.getenv "NUMLU_TEST_CAPI" .. suffix .. ";"
   .. package.cpath

local okLanes, lanes = pcall(require, "lanes")
if not okLanes then
   print("capi_lanes_spec.lua: skipped, lanes is not installed next to the "
            .. "interpreter: " .. tostring(lanes))
   os.exit(77, true)
end
lanes = lanes.configure()
local numlu = lanes.require "numlu"
local capi = require "capimod"
local hold = require "holdmod"

local OK, EINVAL = 0, 1
local CHARGE = 8 * 1000 + 128   -- a vector of 1000 float64 elements

local function gen(code)
   return lanes.gen("*", {required = {"numlu"}},
                    assert(load(code, "=lane", "t", _G))())
end

-- a vector of n ones, received from a lane
local function received(n)
   local r = table.pack(gen([[
      return function(n) return require "numlu".ones(n) end]])(n):join())
   if not r[1] then
      error(r[2])
   end
   return r[2]                  -- no tostring(r[2]): it charges the array
end

local function garbage(fn)
   coroutine.wrap(function() setmetatable({}, {__gc = fn}) end)()
end

local function since()
   return numlu.memstats().since_gc
end

local base, old
before_each(function()
   collectgarbage()
   collectgarbage()
   base = numlu.memstats().live_buffers
   old = numlu.gcoptions()
end)
after_each(function()
   numlu.gcoptions(old)
   collectgarbage()
   collectgarbage()
   assert.equals(base, numlu.memstats().live_buffers)
end)

describe("a received array", function()
   it("is charged once by every entry", function()
      for name, f in pairs{test = capi.test, check = capi.check,
                           info = capi.info,
                           retain = function(x)
                              capi.drop(capi.hold(x))
                           end} do
         local B = received(1000)
         local s0 = since()
         f(B)
         assert.equals(CHARGE, since() - s0, name)
         f(B)
         assert.equals(CHARGE, since() - s0, name)
         B:free()
      end
   end)

   it("is charged as an upvalue too", function()
      local f = capi.upvalue(received(1000))
      local s0 = since()
      assert.equals(1, f(true))                 -- testArray alone
      assert.equals(CHARGE, since() - s0)
      assert.same({1, OK}, {f()})
      assert.equals(CHARGE, since() - s0)
   end)

   it("shows no flag of numlu's own", function()
      local code, t = capi.info(received(10))
      assert.same({OK, 0}, {code, t.flags})
   end)

   it("makes testArray, checkArray and retain collect once, info never",
      function()
      for name, f in pairs{test = capi.test, check = capi.check,
                           info = capi.info,
                           retain = function(x)
                              capi.drop(capi.hold(x))
                           end} do
         local B, ran = received(1000), 0
         numlu.gcoptions{threshold = 0, factor = 0}
         garbage(function() ran = ran + 1 end)
         -- the collector is running, but its own steps do not get here
         f(B)
         assert.equals(name == "info" and 0 or 1, ran, name)
         collectgarbage()
         garbage(function() ran = ran + 1 end)
         ran = 0
         f(B)
         assert.equals(0, ran, name)
         numlu.gcoptions(old)
         B:free()
      end
   end)

   -- The second argument is received: its check collects, and a finalizer
   -- releases the first one, which was checked already (#203)
   for _, name in ipairs{"two", "twotest"} do
      it("as the second argument: info notices the first one released, "
            .. name, function()
         local A, B = numlu.ones(1000), received(1000)
         numlu.gcoptions{threshold = 0, factor = 0}
         garbage(function() A:free() end)
         assert.same({EINVAL, OK, 1000.0}, {capi[name](A, B)})
      end)
   end

   it("released by the collection of its own retain gives an error",
      function()
         local B = received(1000)
         local blocks = numlu.memstats().live_buffers
         numlu.gcoptions{threshold = 0, factor = 0}
         garbage(function() B:free() end)
         local ok, msg = pcall(capi.hold, B)
         assert.is_false(ok)
         assert.matches("numlu_CAPI.retain: the array has been released",
                        msg, 1, true)
         assert.equals(blocks - 1, numlu.memstats().live_buffers)
   end)

   it("info alone releases nothing", function()
      local A, B = numlu.ones(1000), received(1000)
      numlu.gcoptions{threshold = 0, factor = 0}
      collectgarbage()
      collectgarbage("stop")
      garbage(function() A:free() end)
      assert.same({OK, OK, 2000.0}, {capi.infos(A, B)})
      collectgarbage("restart")
   end)

   it("among the arguments is charged by create, also unchecked", function()
      local B = received(1000)
      local s0 = since()
      capi.many(1, B)           -- one vector of 2 elements
      assert.equals(CHARGE + 2 * 8 + 128, since() - s0)
      assert.equals(1, capi.test(B))
      assert.equals(CHARGE + 2 * 8 + 128, since() - s0)
   end)

   it("among the arguments is charged by fromForeign", function()
      local own = require "ownmod"
      local B = received(1000)
      local s0 = since()
      own.make({shape = {2}}, B)
      assert.equals(CHARGE + 2 * 8 + 128, since() - s0)
      assert.equals(1, capi.test(B))
      assert.equals(CHARGE + 2 * 8 + 128, since() - s0)
   end)
end)

describe("a handle", function()
   it("holds the elements after the lane of its array has ended",
      function()
         local h = gen [[
            return function()
               local A = require "numlu".seq(1, 1000)
               return require "capimod".hold(A{2, 1000, 2})
            end]]()
         local ok, p = h:join()
         assert.is_true(ok, p)
         collectgarbage()
         local code, t = capi.held(p)
         assert.same({OK, {500}, {16}}, {code, t.shape, t.strides})
         -- the block of the elements and that of the handle
         assert.equals(base + 2, numlu.memstats().live_buffers)
         capi.drop(p)
         assert.equals(base, numlu.memstats().live_buffers)
   end)

   it("is released in a thread that outlives its lane", function()
      local h = gen [[
         return function()
            local A = require "numlu".seq(1, 1000)
            return require "holdmod".start(A, "sum", 3)
         end]]()
      local ok, w = h:join()
      assert.is_true(ok, w)
      collectgarbage()
      assert.equals(base + 2, numlu.memstats().live_buffers)
      assert.same({500500.0, 0}, {hold.join(w)})
      assert.equals(base, numlu.memstats().live_buffers)
   end)

   it("is released in another lane", function()
      local A = numlu.ones(1000)
      local p = capi.hold(A)
      A:free()
      local h = gen [[
         return function(q)
            local capi = require "capimod"
            local code, t = capi.held(q)
            capi.drop(q)
            return code, t.shape[1]
         end]](p)
      assert.same({true, OK, 1000}, {h:join()})
      assert.equals(base, numlu.memstats().live_buffers)
   end)
end)

describe("foreign modules in lanes", function()
   it("import the table in 8 lanes at the same time", function()
      local body = gen [[
         return function(x)
            local scale, capi = require "scale", require "capimod"
            local n = 0
            for k = 1, 200 do
               local y <close> = scale.scaled(x, k)
               n = n + (capi.safe(y) == 5050.0 * k and 1 or 0)
            end
            local major, minor = capi.version()
            return n, major, minor, scale.scaled(x, 3)
         end]]
      local x = numlu.seq(1, 100)
      local h = {}
      for k = 1, 8 do h[k] = body(x) end
      for k = 1, 8 do
         local r = table.pack(h[k]:join())
         assert.is_true(r[1], r[2])
         assert.same({200, 0, 3}, {r[2], r[3], r[4]})
         assert.equals(300.0, r[5][100])
      end
   end)

   it("load numlu in a lane that does not name it", function()
      local h = lanes.gen("*", assert(load([[
         return function()
            local loaded = package.loaded.numlu ~= nil
            local capi = require "capimod"
            local A = capi.create(9, 4)
            return loaded, A[4], package.loaded.numlu.isarray(A)
         end]], "=lane", "t", _G))())()
      assert.same({true, false, 4.0, true}, {h:join()})
   end)
end)
