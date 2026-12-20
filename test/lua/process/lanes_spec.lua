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
end)
