-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex: operators between arrays, lcomplex values and Lua numbers
-- (design sections 2 and 9, #47, #177). Lua calls the metamethod of the
-- left operand first, so z * A reaches lcomplex, which delegates to the
-- array's __mul with both operands in their order (prep-lcomplex). Each
-- result is compared element by element with lcomplex on A[k] (bit for
-- bit; where both are NaN only "is NaN", counted as INFO); ^ and ==
-- show by their error message which metamethod ran with which operands.
--
-- Usage: lua lcomplex_ops.lua
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local cval = require("cval")
local lcomplex = require("lcomplex")
local real, imag = lcomplex.real, lcomplex.imag
local fmt, pack = string.format, string.pack

local function check(cond, line)
   print((cond and "OK   " or "FAIL ") .. line)
end

local function msg(err)
   return (tostring(err):gsub("^.-:%d+: ", ""))
end

local function raises(f, pattern, line)
   local ok, err = pcall(f)
   check(not ok and msg(err):find(pattern, 1, true) ~= nil,
         fmt("%s: %s", line, ok and "no error" or msg(err)))
end

-- Parts of a Lua number or an lcomplex value
local function parts(v)
   if math.type(v) then
      return v + 0.0, 0.0
   end
   return real(v), imag(v)
end

-- 0: same bits; 1: both NaN, other bits; 2: different
local function cmp(x, y)
   if x == y then
      return (x ~= 0 or 1 / x == 1 / y) and 0 or 2
   end
   if x ~= x and y ~= y then
      return pack("<d", x) == pack("<d", y) and 0 or 1
   end
   return 2
end

-- The worse result of both parts
local function cmpValues(v, w)
   local r1, i1 = parts(v)
   local r2, i2 = parts(w)
   return math.max(cmp(r1, r2), cmp(i1, i2))
end

local n = 1000
local A = cval.random(n, 21, "special")
local A2 = cval.random(n, 22, "special")
local z = lcomplex.cmplx(0.375, -1.25)
local s = 3

-- Element k of an operand: an array element or the scalar itself
local function at(x, k)
   if cval.isarray(x) then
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
local forms = {
   {"z op A", z, A}, {"A op z", A, z}, {"A op A2", A, A2},
   {"s op A", s, A}, {"A op s", A, s},
}

for _, op in ipairs(ops) do
   local sym, f, method = op[1], op[2], op[3]
   for _, form in ipairs(forms) do
      local name, x, y = form[1]:gsub("op", sym), form[2], form[3]
      local ok, R = pcall(f, x, y)
      if not ok then
         check(false, fmt("%s: %s", name, msg(R)))
      else
         local bad, nanBits = 0, 0
         for k = 1, n do
            local c = cmpValues(R[k], f(at(x, k), at(y, k)))   -- lcomplex
            if c == 2 then
               bad = bad + 1
            elseif c == 1 then
               nanBits = nanBits + 1
            end
         end
         -- the method form gives the same array (cval's binop)
         local M = cval.isarray(x) and x[method](x, y)
         local same = true
         if M then
            for k = 1, n do
               same = same and cmpValues(M[k], R[k]) == 0
            end
         end
         check(cval.isarray(R) and bad == 0 and same,
               fmt("%s: array, %d elements bit-identical with lcomplex "
                      .. "(%d differ)%s", name, n, bad,
                   M and ", = A:" .. method .. "(...)" or ""))
         if nanBits > 0 then
            print(fmt("INFO %s: %d elements with a NaN part whose bits "
                         .. "differ from lcomplex", name, nanBits))
         end
      end
   end
end

-- Unary minus
do
   local R, bad = -A, 0
   for k = 1, n do
      if cmpValues(R[k], -A[k]) ~= 0 then
         bad = bad + 1
      end
   end
   check(bad == 0, fmt("-A: %d elements bit-identical with -A[k] (%d "
                          .. "differ)", n, bad))
end

-- Which metamethod ran, with which operands in which order
raises(function() return z ^ A end, "cval.__pow(complex, array)",
       "z ^ A delegated to the array, order kept")
raises(function() return A ^ z end, "cval.__pow(array, complex)",
       "A ^ z")
raises(function() return z == A end, "cval.__eq(complex, array)",
       "z == A delegated to the array (reservation error)")
raises(function() return A == z end, "cval.__eq(array, complex)",
       "A == z")
check(z == lcomplex.cmplx(0.375, -1.25) and z ~= lcomplex.cmplx(1, 0),
      "z == w between lcomplex values still compares")
check((z == 1) == false, "z == 1 is false without a metamethod call")

-- Delegation is generic in lcomplex: any table or userdata with the
-- metamethod; strings and plain tables keep lcomplex's errors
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
raises(function() return A + cval.new(3) end, "lengths 1000 and 3 differ",
       "A + B with other lengths")
raises(function() return A * "2" end, "got string", "A * \"2\"")
raises(function() return z * A:abs() end, "real array", "z * A:abs()")
