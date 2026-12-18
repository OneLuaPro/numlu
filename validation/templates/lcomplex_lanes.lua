-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex: lcomplex values between lanes (design sections 4 and 6,
-- #47, #210, #223). lcomplex has __lanesclone (a memcpy, prep-lcomplex);
-- lanes copies the metatable "complex number" with it and looks up its C
-- functions by the names each state registered (lanes.require in the
-- main state, "required" of a lane). cval.complex is the module of
-- lcomplex, so lanes.require "cval" registers lcomplex's functions under
-- cval's name; cval.bare has no such field.
--
-- Usage: lua lcomplex_lanes.lua detail
--          lanes.require "cval", required = {"cval"}: lane arguments,
--          returns, Linda both ways, special values, values made by
--          cval, delegation inside a lane, 1000 random bit patterns
--        lua lcomplex_lanes.lua <main> <lane>
--          which registrations let an lcomplex value pass: main cval
--          (lanes.require "cval"), bare (lanes.require "cval.bare"),
--          lcomplex (lanes.require "lcomplex", plain require
--          "cval.bare"), both (lanes.require "cval", then "lcomplex");
--          lane: required = {"cval"}, {"cval.bare"}, {"lcomplex"} or
--          {"cval", "lcomplex"} (cval, bare, lcomplex, both); one line:
--          passes or fails as expected (passes where both states give
--          lcomplex's functions the same name)
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local mode, laneReq = arg[1] or "detail", arg[2]
local lanes = require("lanes").configure()
local fmt, pack = string.format, string.pack

local cval
if mode == "detail" or mode == "cval" then
   cval = lanes.require("cval")
elseif mode == "bare" then
   cval = lanes.require("cval.bare")
elseif mode == "lcomplex" then
   lanes.require("lcomplex")
   cval = require("cval.bare")
elseif mode == "both" then
   cval = lanes.require("cval")
   lanes.require("lcomplex")
else
   error("unknown mode " .. mode)
end
local lcomplex = require("lcomplex")
local real, imag, cmplx = lcomplex.real, lcomplex.imag, lcomplex.cmplx

local required = {
   cval = {"cval"}, bare = {"cval.bare"}, lcomplex = {"lcomplex"},
   both = {"cval", "lcomplex"},
}
local opts = {required = required[laneReq or "cval"]}

local function check(cond, line)
   print((cond and "OK   " or "FAIL ") .. line)
end

local function msg(err)
   return (tostring(err):gsub("^.-:%d+: ", ""):gsub("\n.*", " ..."))
end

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
   -- lcomplex is registered (the shorter name wins), "cval/complex/..."
   -- where only cval is; none with cval.bare alone. It passes where both
   -- states use the same name.
   local names = {cval = "cval", bare = nil, lcomplex = "lcomplex",
                  both = "lcomplex"}
   local expected = names[mode] ~= nil and names[mode] == names[laneReq]
   print(fmt("%s main %-8s lane %-8s: %s", works == expected and "OK  "
                or "FAIL", mode, laneReq, works and "passes"
                or ("fails: " .. msg(res):sub(1, 80))))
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

-- 3. values made by cval, delegation and element writes in the lane
do
   local A = cval.random(8, 31, "unit")
   local values = {}
   for k = 1, #A do
      values[k] = A[k]
   end
   local h = lanes.gen("*", opts, function(vals, z)
      local cv = require("cval")
      local B = cv.new(#vals)
      for k, v in ipairs(vals) do
         B[k] = v
      end
      local P = z * B                   -- lcomplex delegates in the lane
      local out = {}
      for k = 1, #vals do
         out[k] = P[k]
      end
      return out
   end)(values, cmplx(0.5, 2))
   local out, good = h[1], true
   for k = 1, #A do
      good = good and bits(out[k]) == bits(cmplx(0.5, 2) * A[k])
   end
   check(good, "values made by cval: written into an array in the lane, "
            .. "z * B delegated there, products back bit-identical")
end

-- 4. 1000 random bit patterns through a Linda and back
do
   local n = 1000
   local R = cval.random(n, 41, "bits")
   local linda = lanes.linda()
   local h = lanes.gen("*", opts, function(l, count)
      for _ = 1, count do
         local _, v = l:receive(5, "in")
         l:send("out", v)
      end
      return true
   end)(linda, n)
   local bad = 0
   for k = 1, n do
      linda:send("in", R[k])
      local _, v = linda:receive(5, "out")
      local r, i = R:get(k)
      if v == nil or bits(v) ~= pack("<dd", r, i) then
         bad = bad + 1
      end
   end
   check(h[1] == true and bad == 0, fmt("%d random bit patterns, NaN "
                                           .. "payloads included, through "
                                           .. "a Linda and back: %d differ",
                                        n, bad))
end
