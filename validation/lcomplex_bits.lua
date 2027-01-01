-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex: random products, quotients and absolute values bit for bit
-- (design sections 2 and 9, #177, #184). For every element three results
-- are compared:
--   array    A * B, A / B and A:abs() of numlu, compiled with its switches
--   lcomplex A[k] * B[k], A[k] / B[k], A[k]:abs()
--   formula  the same formula in Lua (each Lua operation is rounded on its
--            own, so no FMA). abs has none: lcomplex calls the C library's
--            hypot once per value, outside any loop, so a vector hypot in
--            the loop of numlu shows up as a difference to lcomplex
-- and the same for the scalar forms A * z, z / A (lcomplex gives the call
-- to the array), A / s and s / A with a Lua number s as s + 0i.
-- Bits must be equal; where both results are NaN only the bits of the NaN
-- may differ (IEEE leaves sign and payload open), counted as INFO.
--
-- Usage: lua lcomplex_bits.lua <kind> <n> <seed>
--   kind: unit, wide, special or bits (val.random of valrun.lua)
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local kind = arg[1] or "unit"
local n = math.tointeger(tonumber(arg[2] or "1000"))
local seed = math.tointeger(tonumber(arg[3] or "1"))
local lcomplex = require("lcomplex")
local real, imag, cabs = lcomplex.real, lcomplex.imag, lcomplex.abs
local compare, parts = val.compare, val.parts
local fmt = string.format
local clock = os.clock

-- One comparison: name, mismatches, NaN-only differences per pair
-- (lcomplex: array against lcomplex; ref: array against the formula),
-- first mismatch
local function newTally(name)
   return {name = name, diff = 0, nan = {lcomplex = 0, ref = 0}}
end

-- Values: array re, lcomplex re, array im, lcomplex im, then the same two
-- pairs against the formula; a real result is one pair, against lcomplex
local function tally(t, k, ...)
   local vals = {...}
   local worst = 0
   for i = 1, #vals, 2 do
      local c = compare(vals[i], vals[i + 1])
      if c > worst then
         worst = c
      end
      if c == 1 then
         local pair = i <= 4 and "lcomplex" or "ref"
         t.nan[pair] = t.nan[pair] + 1
      end
   end
   if worst == 2 then
      t.diff = t.diff + 1
      if not t.first then
         local hex = {}
         for i = 1, #vals do
            hex[i] = fmt("%a", vals[i])
         end
         t.first = fmt("k = %d: %s", k, table.concat(hex, " "))
      end
   end
end

local function report(t, what)
   if t.diff == 0 then
      val.check(true, fmt("%s: %d %s bit-identical (%s)", kind, n, t.name,
                          what))
   else
      val.check(false, fmt("%s: %d of %d %s differ (%s); first %s", kind,
                           t.diff, n, t.name, what, t.first))
   end
   for _, pair in ipairs{"lcomplex", "ref"} do
      if t.nan[pair] > 0 then
         val.info(fmt("%s: %s: %d NaN parts with other bits, array "
                         .. "against %s", kind, t.name, t.nan[pair],
                      pair == "ref" and "the formula" or "lcomplex"))
      end
   end
end

local A = val.random(n, seed, kind)
local B = val.random(n, seed + 1000, kind)
local z = B[1]                   -- lcomplex scalar
local s = real(B[2])             -- Lua number scalar (real part of B[2])
if s ~= s or s == 0 then
   s = 0.75
end

local t0 = clock()
local P, Q, R = A * B, A / B, A:abs()
local Pz, Qz, Qs, Qr = A * z, z / A, A / s, s / A
local tArrays = clock() - t0
local zr, zi = real(z), imag(z)

local tMul, tDiv, tAbs = newTally("products"), newTally("quotients"),
   newTally("absolute values")
local tMulZ, tDivZ = newTally("products A * z"),
   newTally("quotients z / A")
local tDivS, tDivR = newTally("quotients A / s"),
   newTally("quotients s / A")
local infs, nans = 0, 0

-- Smith's method in Lua (design section 2)
local function smith(a, b, c, d)
   if math.abs(c) >= math.abs(d) then
      local r = d / c
      local m = c + d * r
      return (a + b * r) / m, (b - a * r) / m
   end
   local r = c / d
   local m = c * r + d
   return (a * r + b) / m, (b * r - a) / m
end

t0 = clock()
for k = 1, n do
   local a, b = A[k], B[k]
   local ar, ai = real(a), imag(a)
   local br, bi = real(b), imag(b)
   -- products
   local l = a * b
   local kr, ki = parts(P[k])
   tally(tMul, k, kr, real(l), ki, imag(l),
         kr, ar * br - ai * bi, ki, ar * bi + ai * br)
   if kr ~= kr or ki ~= ki then
      nans = nans + 1
   elseif kr == math.huge or kr == -math.huge or ki == math.huge
      or ki == -math.huge then
      infs = infs + 1
   end
   -- quotients
   l = a / b
   kr, ki = parts(Q[k])
   local fr, fi = smith(ar, ai, br, bi)
   tally(tDiv, k, kr, real(l), ki, imag(l),
         kr, fr, ki, fi)
   -- absolute values
   tally(tAbs, k, R[k], cabs(a))
   -- scalar forms
   l = a * z
   kr, ki = parts(Pz[k])
   tally(tMulZ, k, kr, real(l), ki, imag(l),
         kr, ar * zr - ai * zi, ki, ar * zi + ai * zr)
   l = z / a
   kr, ki = parts(Qz[k])
   fr, fi = smith(zr, zi, ar, ai)
   tally(tDivZ, k, kr, real(l), ki, imag(l),
         kr, fr, ki, fi)
   l = a / s
   kr, ki = parts(Qs[k])
   fr, fi = smith(ar, ai, s, 0.0)
   tally(tDivS, k, kr, real(l), ki, imag(l),
         kr, fr, ki, fi)
   l = s / a
   kr, ki = parts(Qr[k])
   fr, fi = smith(s, 0.0, ar, ai)
   tally(tDivR, k, kr, real(l), ki, imag(l),
         kr, fr, ki, fi)
end
local tLoop = clock() - t0

report(tMul, "array = lcomplex = Lua formula")
report(tDiv, "array = lcomplex = Lua formula")
report(tAbs, "array = lcomplex = C hypot per value")
report(tMulZ, "z an lcomplex value")
report(tDivZ, "given to the array by lcomplex")
report(tDivS, "s a Lua number")
report(tDivR, "s a Lua number")

-- No contraction: z * conj(z) has an imaginary part of exactly +0 for
-- finite z (a * -b + b * a; with FMA the rounding error of one product)
if kind == "unit" then
   local C = A * A:conj()
   local bad, first = 0, nil
   for k = 1, n do
      local ci = imag(C[k])
      if compare(ci, 0.0) ~= 0 then
         bad = bad + 1
         first = first or fmt("k = %d: %a", k, ci)
      end
   end
   if bad == 0 then
      val.check(true, fmt("%s: z * conj(z) has imaginary part +0 for all %d "
                             .. "(no FMA)", kind, n))
   else
      val.check(false, fmt("%s: z * conj(z) has imaginary part ~= +0 for %d "
                              .. "of %d (FMA?); first %s", kind, bad, n,
                           first))
   end
end

val.info(fmt("%s: products with a NaN part %d, with an infinite part %d",
             kind, nans, infs))
val.info(fmt("%s: arrays %.1f ns per element and operation, comparison "
                .. "loop %.2f s", kind, tArrays / (7 * n) * 1e9, tLoop))
