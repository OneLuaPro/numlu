-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- lanes_spec.lua - the module in lanes: lanes.require "numlu", lanes that
-- load numlu at the same time, numlu's functions as upvalues of a lane,
-- lcomplex values to and from lanes (tasks bind-module and bind-lcomplex,
-- design section 6, #224, #246, #247; as a busted spec since test-lua,
-- #249). CTest runs it on its own, not under ThreadSanitizer
-- (test/lua/CMakeLists.txt); exit code 77 (skipped) if lanes is not
-- installed next to the interpreter.

require "nlspec"

local okLanes, lanes = pcall(require, "lanes")
if not okLanes then
   print("lanes_spec.lua: skipped, lanes is not installed next to the "
            .. "interpreter: " .. tostring(lanes))
   os.exit(77, true)
end
lanes = lanes.configure()
local numlu = lanes.require "numlu"

-- The functions that run in a lane are made by load with the environment
-- _G: a function of a spec file has busted's environment as its _ENV,
-- which lanes cannot copy into the lane ("userdata 'io/stdout' not found
-- in main destination transfer database").
local function laneFunction(code, ...)
   return assert(load(code, "=lane", "t", _G))(...)
end

describe("numlu in lanes", function()
   it("is a table after lanes.require 'numlu'", function()
      assert.is_table(numlu)
   end)

   it("loads in 16 lanes at the same time", function()
      local isarray, backend = numlu.isarray, numlu._BACKEND
      -- numlu's functions as upvalues, the strict table in the lane
      local body = laneFunction([[
         local isarray = ...
         return function(i)
            local nl = require "numlu"
            local ok, msg = pcall(function() return nl.zeross end)
            return i, isarray(nl), nl._BACKEND, nl.nan ~= nl.nan,
               rawequal(nl.linalg, require "numlu.linalg"), ok,
               tostring(msg):match("numlu%.zeross does not exist") ~= nil
         end]], isarray)
      local gen = lanes.gen("*", {required = {"numlu"}}, body)
      local handles = {}
      for i = 1, 16 do
         handles[i] = gen(i)
      end
      for i = 1, 16 do
         -- lanes 4: join returns true and the results of the lane
         local r = table.pack(handles[i]:join())
         assert.same({n = 8, true, i, false, backend, true, true, false,
                      true}, r)
      end
   end)

   it("passes a function of the core through a Linda", function()
      local linda = lanes.linda()
      linda:send("f", numlu.isarray)
      local _, f = linda:receive(1, "f")
      assert.equals(numlu.isarray, f)
   end)

   it("passes lcomplex values to and from a lane (#224, #247)",
      function()
         -- an argument, numlu.complex in the lane, a value made in the
         -- lane, and a Linda; the lane names only numlu
         local cmplx = numlu.complex.cmplx
         local function bits(v)
            return string.pack("<dd", v:real(), v:imag())
         end
         local linda = lanes.linda()
         local zin = cmplx(-0.0, math.huge)
         local cgen = lanes.gen("*", {required = {"numlu"}},
                                laneFunction([[
            return function(v, l)
               local nl = require "numlu"
               local c = nl.complex
               l:send("z", c.cmplx(0.5, -2.0))
               return rawequal(c, require "lcomplex"), getmetatable(v) == c,
                  v:real(), v:imag(), c.cmplx(math.huge, -0.0)
            end]]))
         local r = table.pack(cgen(zin, linda):join())
         assert.is_true(r[1])
         assert.is_true(r[2], "the argument is an lcomplex value")
         assert.is_true(r[3], "numlu.complex is lcomplex in the lane")
         assert.equals(bits(zin), string.pack("<dd", r[4], r[5]))
         assert.equals(numlu.complex, getmetatable(r[6]))
         assert.equals(bits(cmplx(math.huge, -0.0)), bits(r[6]))
         local _, zl = linda:receive(1, "z")
         assert.equals(numlu.complex, getmetatable(zl))
         assert.equals(bits(cmplx(0.5, -2.0)), bits(zl))
         linda:send("w", zin)
         local _, zw = linda:receive(1, "w")
         assert.equals(numlu.complex, getmetatable(zw))
         assert.equals(bits(zin), bits(zw))
      end)

   it("gives a new lane the default gcoptions and its own counter "
         .. "(bind-gc, #253)", function()
      local old = numlu.gcoptions{threshold = 12345, factor = 0.5, cap = 999}
      finally(function() numlu.gcoptions(old) end)
      local gen = lanes.gen("*", {required = {"numlu"}}, laneFunction([[
         return function()
            local nl = require "numlu"
            local o = nl.gcoptions()
            local before = nl.memstats().since_gc
            nl.zeros(10)
            return o.threshold, o.factor, o.cap,
               nl.memstats().since_gc - before
         end]]))
      local r = table.pack(gen():join())
      assert.same({n = 5, true, 64 * 1024 * 1024, 2.0, 1024 * 1024 * 1024,
                   80 + 128}, r)
      assert.same({threshold = 12345, factor = 0.5, cap = 999},
                  numlu.gcoptions())
   end)

   it("has one numlu.config and one store for all lanes (mem-keep, #288)",
      function()
         local old = numlu.config{keep_bytes = 0}
         finally(function() numlu.config(old) end)
         numlu.config{keep_bytes = 1000000}
         local gen = lanes.gen("*", {required = {"numlu"}}, laneFunction([[
            return function()
               local nl = require "numlu"
               nl.ones(10000):free()
               return nl.config{keep_bytes = 2000000}.keep_bytes,
                  nl.memstats().kept_buffers
            end]]))
         assert.same({n = 3, true, 1000000, 1}, table.pack(gen():join()))
         assert.same({keep_bytes = 2000000}, numlu.config())
         -- the block of the lane serves the main state
         local A <close> = numlu.zeros(10000)
         assert.equals(0, numlu.memstats().kept_buffers)
         assert.equals(0, A:count())
      end)

   it("gives a new lane the default printoptions (api-print, #265)",
      function()
         local old = numlu.printoptions{precision = 1, linewidth = 7}
         finally(function() numlu.printoptions(old) end)
         local gen = lanes.gen("*", {required = {"numlu"}}, laneFunction([[
            return function(B)
               local nl = require "numlu"
               local s = tostring(B)
               local o = nl.printoptions{precision = 0}
               return s, o.precision, o.threshold, o.linewidth, tostring(B)
            end]]))
         local A = numlu.array{0.25, 1}
         assert.same({n = 6, true, "numlu.array<float64>(2)\n  0.25  1.00",
                      4, 1000, 100,
                      "numlu.array<float64>(2)\n  2e-01  1e+00"},
                     table.pack(gen(A):join()))
         assert.same({precision = 1, threshold = 1000, linewidth = 7},
                     numlu.printoptions())
      end)

   it("releases an array before an older finalizer at the close of a "
         .. "lane (#192)", function()
      -- the lane's state closes when its results are taken; Lua then
      -- finalizes in reverse order of creation, so the array made after
      -- its owner is released first, and the owner's finalizer gets the
      -- clear error
      local linda = lanes.linda()
      local gen = lanes.gen("*", {required = {"numlu"}}, laneFunction([[
         return function(l)
            local nl = require "numlu"
            local owner = setmetatable({}, {__gc = function(o)
               local ok, msg = pcall(function() return o.A[1] end)
               l:send("seen", {ok, msg})
            end})
            owner.A = nl.zeros(3)
            _G.owner = owner             -- alive until the state closes
            return true
         end]]))
      collectgarbage()
      local base = numlu.memstats().live_bytes
      assert.same({n = 2, true, true}, table.pack(gen(linda):join()))
      local _, seen = linda:receive(5, "seen")
      assert.is_table(seen)
      assert.is_false(seen[1])
      assert.matches("the array has been released (A:free(), <close> or "
                        .. "its finalizer)", seen[2], 1, true)
      assert.equals(base, numlu.memstats().live_bytes)
   end)
end)
