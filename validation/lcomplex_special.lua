-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex: the fixed special values of design section 9 (#177, #184)
-- and two more from section 2. Each case is computed four ways: lcomplex
-- alone, numlu with two arrays, with the right operand as a scalar
-- (A op w), and with the left operand as a scalar (z op B; lcomplex gives
-- the call to the array, for a Lua number Lua does). All four must give the
-- same bits (both NaN: INFO if the bits of the NaN differ) and match the
-- expected value of the design; a NaN part is only checked to be NaN,
-- because IEEE leaves its sign open.
--
-- Usage: lua lcomplex_special.lua
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local numlu = require("numlu")
local lcomplex = require("lcomplex")
-- cmplx: up to lcomplex v1.2.0 new computed x + y * I, which turned
-- new(1, math.huge) into NaN + inf i and new(-0.0, 0) into +0
local new = lcomplex.cmplx
local parts, compare = val.parts, val.compare
local fmt = string.format
local inf, nan = math.huge, 0.0 / 0.0

local function show(re, im)
   return fmt("%.17g %.17g", re, im)
end

-- A complex128 array of one element
local function one(v)
   return numlu.array({v}, {dtype = "complex128"})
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
   results[1] = {"lcomplex", parts(l)}
   local K = f(one(z), one(w))
   results[2] = {"A " .. op .. " B", parts(K[1])}
   K = f(one(z), w)
   results[3] = {"A " .. op .. " w", parts(K[1])}
   K = f(z, one(w))
   results[4] = {"z " .. op .. " B", parts(K[1])}
   local worst, nanBits = 0, false
   for i = 2, #results do
      for p = 2, 3 do
         local c = compare(results[1][p], results[i][p])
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
      return compare(x, e) == 0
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
      val.check(false, title .. ": the four ways differ: "
                   .. table.concat(all, ", "))
   elseif not (matches(re, ere) and matches(im, eim)) then
      val.check(false, title .. ", expected " .. show(ere, eim))
   else
      val.check(true, title .. " in all four ways, as expected")
   end
   if nanBits then
      val.info(name .. ": a NaN part has other bits in one way")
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
