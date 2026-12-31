-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex: reading and writing elements of a complex array (design
-- sections 5, 7 and 8, #47, #91). A[k] returns an lcomplex value that
-- numlu makes itself (metatable "complex number"); A[k] = v takes an
-- lcomplex value or a Lua number. Also: lcomplex.new and lcomplex.cmplx
-- build the same value.
--
-- Usage: lua lcomplex_elements.lua
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local numlu = require("numlu")
local lcomplex = require("lcomplex")
local real, imag, cmplx = lcomplex.real, lcomplex.imag, lcomplex.cmplx
local fmt, pack = string.format, string.pack

local check, msg = val.check, val.message

local function same(x, y)
   return pack("<d", x) == pack("<d", y)
end

-- Raises: true and the message contains the pattern
local function raises(f, pattern, line)
   local ok, err = pcall(f)
   check(not ok and msg(err):find(pattern, 1, true) ~= nil,
         fmt("%s: %s", line, ok and "no error" or msg(err)))
end

-- A complex128 array of n random bit patterns, NaN payloads included
local function randomBits(n)
   local A = numlu.zeros({n}, {dtype = "complex128"})
   local re, im = A:real(), A:imag()
   for k = 1, n do
      re[k] = string.unpack("<d", pack("<i8", math.random(0)))
      im[k] = string.unpack("<d", pack("<i8", math.random(0)))
   end
   return A, re, im
end

local seed = math.randomseed()
val.info(fmt("elements: random seed %d", seed))
local A = numlu.array({cmplx(1.5, -2), cmplx(-0.0, 0.0),
                       cmplx(math.huge, -1), cmplx(0.1, 4.9e-324),
                       cmplx(-1e300, 0.0 / 0.0)})
local Are, Aim = A:real(), A:imag()
local mt = getmetatable(lcomplex.I)

-- Reading
local z = A[3]
check(getmetatable(z) == mt,
      "A[k] is an lcomplex value: metatable \"complex number\"")
local good = true
for k = 1, #A do
   good = good and same(real(A[k]), Are[k]) and same(imag(A[k]), Aim[k])
end
check(good, "A[k]:real() and A[k]:imag() give the stored bits, k = 1..5")
check(same(real(A[2.0]), real(A[2])) and same(imag(A[2.0]), imag(A[2])),
      "A[2.0] is A[2] (#91)")
raises(function() return A[1.5] end, "not an integer", "A[1.5]")
raises(function() return A[0] end, "count from 1", "A[0]")
raises(function() return A[6] end, "has 5 elements", "A[6]")
raises(function() return A[true] end, "a key of type boolean", "A[true]")
check(type(tostring(A[1])) == "string" and A[1]:exp() ~= nil,
      "lcomplex methods work on a value made by numlu: " .. tostring(A[4]))
local p = A[1] * A[2]
check(getmetatable(p) == mt, "A[1] * A[2] is an lcomplex value")

-- Writing
local B = numlu.zeros({6}, {dtype = "complex128"})
local Bre, Bim = B:real(), B:imag()
B[1] = cmplx(1, -0.0)
B[2] = 2.5
B[3] = 7
B[4] = math.huge
B[5] = 0.0 / 0.0
B[6] = z
local function parts(k)
   return fmt("%a %a", Bre[k], Bim[k])
end
check(parts(1) == fmt("%a %a", 1.0, -0.0), "B[k] = lcomplex keeps the "
         .. "sign of zero: " .. parts(1))
check(parts(2) == fmt("%a %a", 2.5, 0.0), "B[k] = 2.5 gives 2.5 + 0i")
check(parts(3) == fmt("%a %a", 7.0, 0.0), "B[k] = 7 (integer) gives "
         .. "7.0 + 0i")
check(parts(4) == fmt("%a %a", math.huge, 0.0), "B[k] = math.huge gives "
         .. "inf + 0i")
check(Bre[5] ~= Bre[5] and same(Bim[5], 0.0), "B[k] = 0/0 gives NaN + 0i")
check(parts(6) == fmt("%a %a", real(z), imag(z)), "B[k] = A[j] copies "
         .. "the bits")
raises(function() B[1] = "1" end, "is a string", "B[1] = \"1\"")
raises(function() B[1] = {} end, "is a table", "B[1] = {}")
raises(function() B[1] = true end, "cannot hold", "B[1] = true")
raises(function() B[1] = A end, "is a numlu array", "B[1] = A (an array)")
raises(function() B[7] = 1 end, "has 6 elements", "B[7] = 1")

-- Round trip of any bit pattern, NaN payloads included
do
   local n = 10000
   local R, r1, i1 = randomBits(n)
   local C = numlu.zeros({n}, {dtype = "complex128"})
   local r2, i2 = C:real(), C:imag()
   for k = 1, n do
      C[k] = R[k]
   end
   local bad = 0
   for k = 1, n do
      if pack("<dd", r1[k], i1[k]) ~= pack("<dd", r2[k], i2[k]) then
         bad = bad + 1
      end
   end
   check(bad == 0, fmt("C[k] = R[k] for %d random bit patterns: %d "
                          .. "differ", n, bad))
end

-- new(x, y) sets the parts like cmplx(x, y) (lcomplex v1.2.1; up to
-- v1.2.0 it computed x + y * I: new(1, inf) was NaN + inf i)
for _, xy in ipairs{{1, math.huge}, {-0.0, 0.0}, {math.huge, 1},
                    {1, 0.0 / 0.0}, {0.0, -0.0}} do
   local x, y = xy[1], xy[2]
   local a, b = lcomplex.new(x, y), cmplx(x, y)
   check(pack("<dd", real(a), imag(a)) == pack("<dd", real(b), imag(b)),
         fmt("lcomplex.new(%g, %g) = cmplx bit for bit: %s %s", x, y,
             fmt("%g", real(a)), fmt("%g", imag(a))))
end
