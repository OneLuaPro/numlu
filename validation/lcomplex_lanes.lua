-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex: lcomplex values between lanes (design sections 4 and 6,
-- #47, #210, #223, #224). lcomplex has __lanesclone (a memcpy); lanes
-- copies the metatable "complex number" with it and looks up its C
-- functions by the names each state registered (lanes.require in the main
-- state, "required" of a lane). numlu.complex is the module of lcomplex,
-- so lanes.require "numlu" registers lcomplex's functions under numlu's
-- name.
--
-- Usage: lua lcomplex_lanes.lua detail
--          lanes.require "numlu", required = {"numlu"}: lane arguments,
--          returns, Linda both ways, special values, values made by
--          numlu, 1000 random bit patterns, z * B in a lane
--        lua lcomplex_lanes.lua <main> <lane>
--          which registrations let an lcomplex value pass: main numlu
--          (lanes.require "numlu"), lcomplex (lanes.require "lcomplex",
--          plain require "numlu"), both (lanes.require "numlu", then
--          "lcomplex"); lane: required = {"numlu"}, {"lcomplex"} or
--          {"numlu", "lcomplex"}; one line: passes or fails as expected
--          (passes where both states give lcomplex's functions the same
--          name)

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local mode, laneReq = arg[1] or "detail", arg[2]
local lanes = require("lanes").configure()
local fmt, pack = string.format, string.pack
local check = val.check

local numlu
if mode == "lcomplex" then
   lanes.require("lcomplex")
   numlu = require("numlu")
else
   numlu = lanes.require("numlu")
   if mode == "both" then
      lanes.require("lcomplex")
   end
end
local lcomplex = require("lcomplex")
local real, imag, cmplx = lcomplex.real, lcomplex.imag, lcomplex.cmplx

local required = {
   numlu = {"numlu"}, lcomplex = {"lcomplex"}, both = {"numlu", "lcomplex"},
}
local opts = {required = required[laneReq or "numlu"]}

local function bits(z)
   return pack("<dd", real(z), imag(z))
end

if mode ~= "detail" then
   local z = cmplx(1.5, -2)
   local ok, res = pcall(function()
      local h = lanes.gen("*", opts, function(a)
         return a * a
      end)(z)
      return h[1]
   end)
   local works = ok and getmetatable(res) == getmetatable(z)
      and bits(res) == bits(z * z)
   -- The name lanes gives lcomplex's functions: "lcomplex/..." where
   -- lcomplex is registered (the shorter name wins), "numlu/complex/..."
   -- where only numlu is. It passes where both states use the same name.
   local names = {numlu = "numlu", lcomplex = "lcomplex",
                  both = "lcomplex"}
   check(works == (names[mode] == names[laneReq]),
         fmt("main %-8s lane %-8s: %s", mode, laneReq, works and "passes"
                or ("fails: " .. val.message(res):sub(1, 80))))
   return
end

local mt = getmetatable(lcomplex.I)
local inf, nan = math.huge, 0.0 / 0.0
local specials = {
   cmplx(inf, -inf), cmplx(nan, 1), cmplx(-0.0, 0.0), cmplx(0.0, -0.0),
   cmplx(4.9e-324, -2.2250738585072014e-308), cmplx(1.7976931348623157e308,
                                                    0.1),
}

-- 1. argument and return
do
   local z = cmplx(1.5, -2)
   local h = lanes.gen("*", opts, function(a)
      local l = require("lcomplex")
      return a * a, getmetatable(a) == getmetatable(l.I), l.cmplx(3, 4)
   end)(z)
   local p, sameMt, made = h[1], h[2], h[3]
   check(bits(p) == bits(z * z) and sameMt and getmetatable(p) == mt
            and bits(made) == bits(cmplx(3, 4)),
         "lane argument and returns: bits kept, metatable \"complex "
            .. "number\" on both sides")
end

-- 2. Linda both ways, special values in a record
do
   local linda = lanes.linda()
   local h = lanes.gen("*", opts, function(l)
      local _, rec = l:receive(5, "in")
      local back = {}
      for i, v in ipairs(rec.values) do
         back[i] = v
      end
      l:send("out", {values = back, first = rec.first})
      return true
   end)(linda)
   linda:send("in", {values = specials, first = specials[1]})
   local _, rec = linda:receive(5, "out")
   local good = rec ~= nil and getmetatable(rec.first) == mt
   for i, v in ipairs(specials) do
      good = good and bits(rec.values[i]) == bits(v)
   end
   check(good and h[1] == true, "Linda main -> lane -> main: inf, NaN, "
            .. "signed zeros, subnormal and largest values keep their bits")
end

-- 3. values made by numlu, written into an array in the lane
do
   local A = numlu.array(specials)
   local values = {}
   for k = 1, #A do
      values[k] = A[k]
   end
   local h = lanes.gen("*", opts, function(vals)
      local nl = require("numlu")
      local B = nl.zeros({#vals}, {dtype = "complex128"})
      for k, v in ipairs(vals) do
         B[k] = v
      end
      return B
   end)(values)
   local B, good = h[1], true
   for k = 1, #A do
      good = good and bits(B[k]) == bits(specials[k])
   end
   check(good, "values made by numlu: written into an array in the lane, "
            .. "the array back with the same bits")
end

-- 4. 1000 random bit patterns through a Linda and back
do
   local n = 1000
   math.randomseed(41)
   local linda = lanes.linda()
   local h = lanes.gen("*", opts, function(l, count)
      for _ = 1, count do
         local _, v = l:receive(5, "in")
         l:send("out", v)
      end
      return true
   end)(linda, n)
   local bad = 0
   for _ = 1, n do
      local w = pack("<i8i8", math.random(0), math.random(0))
      local re, im = string.unpack("<dd", w)
      linda:send("in", cmplx(re, im))
      local _, v = linda:receive(5, "out")
      if v == nil or bits(v) ~= w then
         bad = bad + 1
      end
   end
   check(h[1] == true and bad == 0, fmt("%d random bit patterns, NaN "
                                           .. "payloads included, through "
                                           .. "a Linda and back: %d differ",
                                        n, bad))
end

-- 5. z * B in a lane: lcomplex gives the call to the array there too
do
   local z = cmplx(0.5, 2)
   local A = val.random(8, 31, "unit")
   local values = {}
   for k = 1, #A do
      values[k] = A[k]
   end
   local h = lanes.gen("*", opts, function(vals, factor)
      local B = require("numlu").array(vals)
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
   check(good, "z * B in a lane: given to the array, the products with the "
            .. "same bits in the main state")
end
