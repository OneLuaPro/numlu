-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex: the fixed special values of design section 9 (#177, #184)
-- and two more from section 2. Each case is computed four ways: lcomplex
-- alone, cval's kernel with two arrays, cval's kernel with the right
-- operand as a scalar (A op w), and with the left operand as a scalar
-- (z op B; lcomplex delegates to cval, a Lua number goes to cval
-- directly). All four must give the same bits (both NaN: INFO if the bits
-- of the NaN differ) and match the expected value of the design; a NaN
-- part is only checked to be NaN, because IEEE leaves its sign open.
--
-- Usage: lua lcomplex_special.lua
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local cval = require("cval")
local lcomplex = require("lcomplex")
-- cmplx, not new: new computes x + y * I, which turns new(1, math.huge)
-- into NaN + inf i and new(-0.0, 0) into +0 (lcomplex_elements.lua)
local new, real, imag = lcomplex.cmplx, lcomplex.real, lcomplex.imag
local fmt, pack = string.format, string.pack
local inf, nan = math.huge, 0.0 / 0.0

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

local function show(re, im)
   return fmt("%s %s", fmt("%.17g", re), fmt("%.17g", im))
end

-- Parts of a Lua number or an lcomplex value
local function parts(v)
   if math.type(v) then
      return v + 0.0, 0.0
   end
   return real(v), imag(v)
end

-- An array of one element
local function one(v)
   local A = cval.new(1)
   A[1] = v
   return A
end

local ops = {
   ["*"] = function(x, y) return x * y end,
   ["/"] = function(x, y) return x / y end,
}

-- z, w: Lua numbers or lcomplex values (at least one lcomplex); expected
-- re, im (NaN: only "is NaN")
local function case(name, z, op, w, ere, eim)
   local f = ops[op]
   local results = {}
   local l = f(z, w)
   results[1] = {"lcomplex", real(l), imag(l)}
   local K = f(one(z), one(w))
   results[2] = {"kernel A " .. op .. " B", K:get(1)}
   K = f(one(z), w)
   results[3] = {"kernel A " .. op .. " w", K:get(1)}
   K = f(z, one(w))
   results[4] = {"kernel z " .. op .. " B", K:get(1)}
   local worst, nanBits = 0, false
   for i = 2, #results do
      for p = 2, 3 do
         local c = cmp(results[1][p], results[i][p])
         if c > worst then
            worst = c
         end
         nanBits = nanBits or c == 1
      end
   end
   local re, im = results[1][2], results[1][3]
   local function matches(x, e)
      if e ~= e then
         return x ~= x
      end
      return cmp(x, e) == 0
   end
   local zr, zi = parts(z)
   local wr, wi = parts(w)
   local title = fmt("%s: (%s) %s (%s) = %s", name, show(zr, zi), op,
                     show(wr, wi), show(re, im))
   if worst == 2 then
      local all = {}
      for i, r in ipairs(results) do
         all[i] = fmt("%s %s", r[1], show(r[2], r[3]))
      end
      print("FAIL " .. title .. ": the four ways differ: "
               .. table.concat(all, ", "))
   elseif not (matches(re, ere) and matches(im, eim)) then
      print("FAIL " .. title .. ", expected " .. show(ere, eim))
   else
      print("OK   " .. title .. " in all four ways, as expected")
   end
   if nanBits then
      print("INFO " .. name .. ": a NaN part has other bits in one way")
   end
end

case("section 9", new(1, 0), "/", new(0, 0), nan, nan)
case("section 9, real scalar", new(1, 0), "*", inf, inf, nan)
case("section 9", new(inf, 0), "*", new(1, 0), inf, nan)
case("section 9", new(1, 1), "/", new(inf, 0), 0.0, 0.0)
case("section 2, Smith overflow", new(1e308, 1e308), "/",
     new(1e308, 1e308), nan, 0.0)
case("section 9, real scalar left", 1, "/", new(0, 0), nan, nan)
case("z * conj(z)", new(0.1, 0.7), "*", new(0.1, -0.7),
     0.1 * 0.1 + 0.7 * 0.7, 0.0)
case("Smith, |c| < |d|", new(3, -2), "/", new(0.5, -4),
     (3 * (0.5 / -4) + -2) / (0.5 * (0.5 / -4) + -4),
     (-2 * (0.5 / -4) - 3) / (0.5 * (0.5 / -4) + -4))
case("signed zero", new(-0.0, 0.0), "*", new(1, 0), -0.0, 0.0)
case("infinite imaginary part", new(1, inf), "*", new(2, 0), nan, inf)
