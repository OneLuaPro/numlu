-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- smoke_spec.lua - the smoke test test_smoke_busted (task test-smoke,
-- design #83, #112): busted of the install prefix finds numlu there
-- (smokecheck.lua), loads numlu.testing, and arrays and lcomplex values
-- go to a lane and back; a lane computes with subnormal numbers. lanes is
-- part of the installation the smoke test checks, so a missing lanes
-- fails it (test/lua skips instead). The later tasks add isnan
-- (math-compare), solve (linalg-solve) and one FFT (fft-1d).

local smokecheck = require "smokecheck"

local lanes = require("lanes").configure()
local numlu, report = smokecheck.load(lanes.require)

-- The functions that run in a lane are made by load with the environment
-- _G: a function of a spec file has busted's environment as its _ENV,
-- which lanes cannot copy into the lane (as in test/lua).
local function laneFunction(code)
   return assert(load(code, "=lane", "t", _G))()
end

describe("numlu in the installation", function()
   it("is loaded from the install prefix with lcomplex", function()
      for _, line in ipairs(report) do
         print("smoke_spec.lua: " .. line)
      end
      print("smoke_spec.lua: lanes          "
               .. tostring(package.searchpath("lanes", package.path)))
      assert.is_table(numlu)
      assert.equals(numlu.complex, require "lcomplex")
   end)

   it("loads numlu.testing", function()
      local testing = require "numlu.testing"
      assert.equals(require "luassert", testing)
      assert.has_error(function() assert.array_equal() end)
   end)

   it("passes arrays and lcomplex values to a lane and back", function()
      local cmplx = numlu.complex.cmplx
      local A = numlu.seq(1, 1000)
      local Z = numlu.array{cmplx(0.5, -1), cmplx(-2.5, math.huge)}
      local linda = lanes.linda()
      local gen = lanes.gen("*", {required = {"numlu"}}, laneFunction([[
         return function(A, Z, l)
            local nl = require "numlu"
            l:send("back", nl.array{A[#A], Z[2]})
            return nl._BACKEND, nl.isarray(A), #A, A[1], A[1000], Z.dtype,
               Z[2]:real(), Z[2]:imag(), nl.full(2, Z[1]), Z[1]
         end]]))
      local r = table.pack(gen(A, Z, linda):join())
      assert.same({n = 11, true, numlu._BACKEND, true, 1000, 1.0, 1000.0,
                   "complex128", -2.5, math.huge}, {
                     n = r.n, table.unpack(r, 1, 9)})
      -- an array made in the lane, an lcomplex value made in the lane
      local C, z = r[10], r[11]
      assert.is_true(numlu.isarray(C))
      assert.equals("complex128", C.dtype)
      assert.same({2}, C.shape)
      for k = 1, 2 do
         assert.equals(numlu.complex, getmetatable(C[k]))
         assert.same({0.5, -1}, {C[k]:real(), C[k]:imag()})
      end
      assert.equals(numlu.complex, getmetatable(z))
      assert.same({0.5, -1}, {z:real(), z:imag()})
      -- an array sent through a Linda
      local key, B = linda:receive(1, "back")
      assert.equals("back", key)
      assert.is_true(numlu.isarray(B))
      assert.equals("complex128", B.dtype)
      assert.same({1000, 0, -2.5, math.huge}, {B[1]:real(), B[1]:imag(),
                                               B[2]:real(), B[2]:imag()})
   end)

   it("computes with subnormal numbers in a lane (#231)", function()
      local gen = lanes.gen("*", {required = {"numlu"}}, laneFunction([[
         return function()
            return (require "numlu").array{1e-310}:mul(0.5)[1]
         end]]))
      local ok, r = gen():join()
      assert.is_true(ok, r)
      assert.equals(5e-311, r)
      assert.is_true(r > 0)
   end)
end)
