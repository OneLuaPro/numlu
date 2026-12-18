-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex: random products, quotients and absolute values bit for bit
-- (design sections 2 and 9, #177, #184). For every element three results
-- are compared:
--   kernel   cval's loops over numlu's struct (A:mul(B), A:div(B),
--            A:abs()), compiled with numlu's switches
--   lcomplex A[k] * B[k], A[k] / B[k], A[k]:abs() with lcomplex v1.2.1
--   formula  the same formula in Lua (each Lua operation is rounded on
--            its own, so no FMA); for abs instead cval.hypot, one call of
--            the C library's hypot per value outside any loop: a vector
--            hypot in the kernel loop shows up as a difference here
-- and the same for the scalar forms A * z, z / A (lcomplex delegates to
-- cval), A / s and s / A with a Lua number s as s + 0i.
-- Bits must be equal; where both results are NaN only the bits of the NaN
-- may differ (IEEE leaves sign and payload open), counted as INFO.
--
-- Usage: lua lcomplex_bits.lua <kind> <n> <seed>
--   kind: unit, wide, special or bits (cval.random)
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local kind = arg[1] or "unit"
local n = math.tointeger(tonumber(arg[2] or "1000"))
local seed = math.tointeger(tonumber(arg[3] or "1"))
local cval = require("cval")
local lcomplex = require("lcomplex")
local real, imag, cabs = lcomplex.real, lcomplex.imag, lcomplex.abs
local pack, fmt = string.pack, string.format
local clock = os.clock

local function ok(line)
   print("OK   " .. line)
end

local function fail(line)
   print("FAIL " .. line)
end

local function info(line)
   print("INFO " .. line)
end

-- 0: same bits; 1: both NaN, other bits; 2: different
local function cmp(x, y)
   if x == y then
      if x ~= 0 or 1 / x == 1 / y then
         return 0
      end
      return 2
   end
   if x ~= x and y ~= y then
      return pack("<d", x) == pack("<d", y) and 0 or 1
   end
   return 2
end

-- One comparison: name, mismatches, NaN-only differences per pair
-- (lcomplex: kernel against lcomplex; ref: kernel against the formula
-- or the C hypot), first mismatch
local function newTally(name)
   return {name = name, diff = 0, nan = {lcomplex = 0, ref = 0}}
end

-- Values: kernel re, lcomplex re, kernel im, lcomplex im, then the same
-- pairs against the reference (a real result passes one part per pair)
local function tally(t, k, ...)
   local vals = {...}
   local worst, half = 0, #vals // 2
   for i = 1, #vals, 2 do
      local c = cmp(vals[i], vals[i + 1])
      if c > worst then
         worst = c
      end
      if c == 1 then
         local pair = i <= half and "lcomplex" or "ref"
         t.nan[pair] = t.nan[pair] + 1
      end
   end
   if worst == 2 then
      t.diff = t.diff + 1
      if not t.first then
         local parts = {}
         for i = 1, #vals do
            parts[i] = fmt("%a", vals[i])
         end
         t.first = fmt("k = %d: %s", k, table.concat(parts, " "))
      end
   end
end

local function report(t, what)
   if t.diff == 0 then
      ok(fmt("%s: %d %s bit-identical (%s)", kind, n, t.name, what))
   else
      fail(fmt("%s: %d of %d %s differ (%s); first %s", kind, t.diff, n,
               t.name, what, t.first))
   end
   for _, pair in ipairs{"lcomplex", "ref"} do
      if t.nan[pair] > 0 then
         info(fmt("%s: %s: %d NaN parts with other bits, kernel against "
                     .. "%s", kind, t.name, t.nan[pair],
                  pair == "ref" and "the reference" or "lcomplex"))
      end
   end
end

local A = cval.random(n, seed, kind)
local B = cval.random(n, seed + 1000, kind)
local get = A.get
local z = B[1]                   -- lcomplex scalar
local s = select(1, get(B, 2))   -- Lua number scalar (real part of B[2])
if s ~= s or s == 0 then
   s = 0.75
end

local t0 = clock()
local P, Q, R = A:mul(B), A:div(B), A:abs()
local Pz, Qz, Qs, Qr = A * z, z / A, A / s, s / A
local tKernel = clock() - t0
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
   local ar, ai = get(A, k)
   local br, bi = get(B, k)
   -- products
   local l = a * b
   local kr, ki = get(P, k)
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
   kr, ki = get(Q, k)
   local fr, fi = smith(ar, ai, br, bi)
   tally(tDiv, k, kr, real(l), ki, imag(l),
         kr, fr, ki, fi)
   -- absolute values
   local kv = get(R, k)
   tally(tAbs, k, kv, cabs(a), kv,
         cval.hypot(ar, ai))
   -- scalar forms
   l = a * z
   kr, ki = get(Pz, k)
   tally(tMulZ, k, kr, real(l), ki, imag(l),
         kr, ar * zr - ai * zi, ki, ar * zi + ai * zr)
   l = z / a
   kr, ki = get(Qz, k)
   fr, fi = smith(zr, zi, ar, ai)
   tally(tDivZ, k, kr, real(l), ki, imag(l),
         kr, fr, ki, fi)
   l = a / s
   kr, ki = get(Qs, k)
   fr, fi = smith(ar, ai, s, 0.0)
   tally(tDivS, k, kr, real(l), ki, imag(l),
         kr, fr, ki, fi)
   l = s / a
   kr, ki = get(Qr, k)
   fr, fi = smith(s, 0.0, ar, ai)
   tally(tDivR, k, kr, real(l), ki, imag(l),
         kr, fr, ki, fi)
end
local tLoop = clock() - t0

report(tMul, "kernel = lcomplex = Lua formula")
report(tDiv, "kernel = lcomplex = Lua formula")
report(tAbs, "kernel loop = lcomplex = C hypot per value")
report(tMulZ, "z an lcomplex value")
report(tDivZ, "delegated by lcomplex")
report(tDivS, "s a Lua number")
report(tDivR, "s a Lua number")

-- No contraction: z * conj(z) has an imaginary part of exactly +0 for
-- finite z (a * -b + b * a; with FMA the rounding error of one product)
if kind == "unit" then
   local C = A:mul(A:conj())
   local bad, first = 0, nil
   for k = 1, n do
      local _, ci = get(C, k)
      if cmp(ci, 0.0) ~= 0 then
         bad = bad + 1
         first = first or fmt("k = %d: %a", k, ci)
      end
   end
   if bad == 0 then
      ok(fmt("%s: z * conj(z) has imaginary part +0 for all %d (no FMA)",
             kind, n))
   else
      fail(fmt("%s: z * conj(z) has imaginary part ~= +0 for %d of %d "
                  .. "(FMA?); first %s", kind, bad, n, first))
   end
end

info(fmt("%s: products with a NaN part %d, with an infinite part %d",
         kind, nans, infs))
info(fmt("%s: kernels %.1f ns per element and operation, comparison "
            .. "loop %.2f s", kind, tKernel / (7 * n) * 1e9, tLoop))
