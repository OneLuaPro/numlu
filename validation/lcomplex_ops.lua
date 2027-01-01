-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex: operators between arrays, lcomplex values and Lua numbers
-- (design sections 2 and 9, #47, #177, #285). Lua calls the metamethod of
-- the left operand first, so z * A reaches lcomplex, which gives the call
-- to the array's __mul with both operands in their order (prep-lcomplex).
-- Each result is compared element by element with lcomplex on A[k] (bit
-- for bit; where both are NaN only "is NaN", counted as INFO). lcomplex
-- hands on ^ and == as well.
--
-- Usage: lua lcomplex_ops.lua
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local numlu = require("numlu")
local lcomplex = require("lcomplex")
local fmt = string.format
local check, parts, compare = val.check, val.parts, val.compare

-- Raises: the message contains the pattern
local function raises(f, pattern, line)
   local ok, err = pcall(f)
   check(not ok and val.message(err):find(pattern, 1, true) ~= nil,
         fmt("%s: %s", line, ok and "no error" or val.message(err)))
end

-- The worse result of both parts
local function compareValues(v, w)
   local r1, i1 = parts(v)
   local r2, i2 = parts(w)
   return math.max(compare(r1, r2), compare(i1, i2))
end

local n = 1000
local A = val.random(n, 21, "special")
local A2 = val.random(n, 22, "special")
local R = A2:real():copy()
local z = lcomplex.cmplx(0.375, -1.25)
local s = 3

-- Element k of an operand: an array element or the scalar itself
local function at(x, k)
   if numlu.isarray(x) then
      return x[k]
   end
   return x
end

local ops = {
   {"+", function(x, y) return x + y end, "add"},
   {"-", function(x, y) return x - y end, "sub"},
   {"*", function(x, y) return x * y end, "mul"},
   {"/", function(x, y) return x / y end, "div"},
}
-- R is real (float64), the others complex128
local forms = {
   {"z op A", z, A}, {"A op z", A, z}, {"A op A2", A, A2},
   {"s op A", s, A}, {"A op s", A, s}, {"z op R", z, R}, {"R op z", R, z},
   {"A op R", A, R}, {"R op A", R, A},
}

for _, op in ipairs(ops) do
   local sym, f, name = op[1], op[2], op[3]
   for _, form in ipairs(forms) do
      local what, x, y = form[1]:gsub("op", sym), form[2], form[3]
      local ok, C = pcall(f, x, y)
      if not ok then
         check(false, fmt("%s: %s", what, val.message(C)))
      else
         local bad, nanBits = 0, 0
         for k = 1, n do
            local c = compareValues(C[k], f(at(x, k), at(y, k)))
            if c == 2 then
               bad = bad + 1
            elseif c == 1 then
               nanBits = nanBits + 1
            end
         end
         -- the function gives the same array
         local M, same = numlu[name](x, y), true
         for k = 1, n do
            same = same and compareValues(M[k], C[k]) == 0
         end
         check(C.dtype == "complex128" and bad == 0 and same,
               fmt("%s: %d elements bit-identical with lcomplex (%d "
                      .. "differ), = numlu.%s", what, n, bad, name))
         if nanBits > 0 then
            val.info(fmt("%s: %d elements with a NaN part whose bits "
                            .. "differ from lcomplex", what, nanBits))
         end
      end
   end
end

-- Unary minus
do
   local N, bad = -A, 0
   for k = 1, n do
      if compareValues(N[k], -A[k]) ~= 0 then
         bad = bad + 1
      end
   end
   check(bad == 0, fmt("-A: %d elements bit-identical with -A[k] (%d "
                          .. "differ)", n, bad))
end

-- ^ goes through VML and may differ from lcomplex in the last digits; the
-- order of the operands shows in the values
do
   local B = numlu.array{lcomplex.cmplx(1, 2), lcomplex.cmplx(-0.5, 0.25)}
   local P, Q = z ^ B, B ^ z
   local good = P.dtype == "complex128" and Q.dtype == "complex128"
   for k = 1, #B do
      local p, q = z ^ B[k], B[k] ^ z
      good = good and (P[k] - p):abs() <= 1e-14 * p:abs()
         and (Q[k] - q):abs() <= 1e-14 * q:abs()
   end
   check(good, "z ^ A given to the array, A ^ z: the operands in their "
            .. "order")
end

-- lcomplex hands on z == A; it has no <, .., % and //, so Lua asks the
-- array at once
raises(function() return z == A end, "not compared with ==",
       "z == A given to the array (reservation error)")
raises(function() return A == z end, "not compared with ==", "A == z")
raises(function() return z < A end, "not compared with <", "z < A")
raises(function() return z .. A end, "not joined with ..", "z .. A")
raises(function() return z % A end, "numlu.mod: is not defined", "z % A")
raises(function() return z // A end, "numlu.floordiv: is not defined",
       "z // A")
check(z == lcomplex.cmplx(0.375, -1.25) and z ~= lcomplex.cmplx(1, 0),
      "z == w between lcomplex values still compares")
check((z == 1) == false, "z == 1 is false without a metamethod call")

-- lcomplex hands on to any table or userdata with the metamethod; strings
-- and plain tables keep lcomplex's errors
do
   local t = setmetatable({}, {__mul = function(a, b)
      return fmt("t.__mul(%s, %s)", type(a), type(b))
   end})
   check(z * t == "t.__mul(userdata, table)",
         "z * t calls t's __mul with (z, t): " .. tostring(z * t))
end
raises(function() return z * "2" end, "cannot be a string",
       "z * \"2\" keeps lcomplex's error")
raises(function() return z * {} end, "complex number expected",
       "z * {} keeps lcomplex's error")

-- Errors of the array side
raises(function() return A + numlu.zeros(3) end,
       "shapes 1000 and 3 not broadcastable", "A + B with other lengths")
raises(function() return A * "2" end, "is a string", "A * \"2\"")
raises(function() return z * A:astype("complex64") end,
       "complex64 is a storage type", "z * A:astype(\"complex64\")")
