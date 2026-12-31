-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex: z * B in a lane, where the main state registered cval
-- with lanes.require (design sections 6 and 9, #47, #210, #224): lcomplex
-- values made by cval go to the lane, are written into an array there,
-- lcomplex delegates z * B to the array, and the products come back.
--
-- Usage: lua lcomplex_delegate.lua
-- Prints one line, starting with OK or FAIL.

local lanes = require("lanes").configure()
local cval = lanes.require("cval")
local lcomplex = require("lcomplex")

local function bits(z)
   return string.pack("<dd", lcomplex.real(z), lcomplex.imag(z))
end

local z = lcomplex.cmplx(0.5, 2)
local A = cval.random(8, 31, "unit")
local values = {}
for k = 1, #A do
   values[k] = A[k]
end
local h = lanes.gen("*", {required = {"cval"}}, function(vals, factor)
   local B = require("cval").new(#vals)
   for k, v in ipairs(vals) do
      B[k] = v
   end
   local P = factor * B
   local out = {}
   for k = 1, #vals do
      out[k] = P[k]
   end
   return out
end)(values, z)
local out, good = h[1], true
for k = 1, #A do
   good = good and bits(out[k]) == bits(z * A[k])
end
print((good and "OK   " or "FAIL ") .. "z * B delegated in a lane, the "
         .. "products bit-identical in the main state")
