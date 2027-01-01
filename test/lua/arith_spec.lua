-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- arith_spec.lua - the arithmetic functions add, sub, mul, div, floordiv,
-- mod, pow, neg, abs, sqrt and their operators (tasks math-arith and
-- ops-map; API catalog sections 5 and 21, design sections 7 and 9, #32, #61,
-- #92, #151, #165, #172, #177, #188, #200, #272, #285), bit for bit against Lua and lcomplex and against
-- NumPy's results in test/data/arith (gen_reference.py). The kernels
-- themselves are checked in test/c/test_core_math.c; the rules that all
-- elementwise functions share (operands, dtypes, broadcasting, {out = A})
-- in process/elem_spec.lua, those of the operators in ops_spec.lua.

require "nlspec"
local numlu = require "numlu"
local npy = require "npy"
require "numlu.testing"

local mt = rawget(numlu, "__array_mt")
local dataDir = debug.getinfo(1, "S").source:sub(2)
   :gsub("[^/\\]*$", "") .. "../data/arith/"
local cmplx = numlu.complex.cmplx
local cmt = numlu.complex
local inf, nan = math.huge, numlu.nan
local minint, maxint = math.mininteger, math.maxinteger
local I = {dtype = "int64"}

-- f() must raise exactly "<position><text>", the position being the line
-- of this file that called numlu
local function usage(text, f)
   local ok, msg = pcall(f)
   assert.is_false(ok, "expected an error")
   local p = msg:match("^[^\n]-arith_spec%.lua:%d+: ")
   assert.is_not_nil(p, msg)
   assert.equals(text, msg:sub(#p + 1))
end

-- a value as text: the bits of floats (any NaN), the integer subtype,
-- both parts of complex values
local function bitsOf(v)
   if getmetatable(v) == cmt then
      return "complex " .. bitsOf(v:real()) .. " " .. bitsOf(v:imag())
   elseif math.type(v) == "float" then
      return v ~= v and "nan" or ("float %a"):format(v)
   end
   return math.type(v) .. " " .. v
end

-- the elements of A are want(k), bit for bit
local function same(A, want, what)
   local bad
   for k = 1, #A do
      local w, r = bitsOf(want(k)), bitsOf(A[k])
      if w ~= r then
         bad = ("%s: element %d is %s, expected %s"):format(what, k, r, w)
         break
      end
   end
   assert.is_nil(bad, bad)
end

-- the operators, for numbers, lcomplex values and arrays alike
local BINARY = {
   add = function(a, b) return a + b end,
   sub = function(a, b) return a - b end,
   mul = function(a, b) return a * b end,
   div = function(a, b) return a / b end,
   floordiv = function(a, b) return a // b end,
   mod = function(a, b) return a % b end,
}
local names = {}
for name in pairs(BINARY) do names[#names + 1] = name end
table.sort(names)

local INTS = {0, 1, -1, 2, 3, 7, -7, 10, -10, (1 << 53) + 1, -(1 << 62),
              maxint, minint}
local DIVISORS = {1, -1, 2, -2, 3, -3, 7, (1 << 53) + 1, maxint, minint}
local FLOATS = {0.0, -0.0, 1.0, -1.0, 2.0, 0.1, -0.3, 0.7, -5.5, 7.25,
                1 / 3, 5e-324, 1e-310, 1e308, -1e308, inf, -inf, nan}

-- every a with every b, as two arrays of the shape #as x #bs
local function pairsOf(as, bs, opts)
   local A = numlu.zeros(#as, #bs, opts or {})
   local B = numlu.zeros(#as, #bs, opts or {})
   A:assign(numlu.array(as, opts):expand(2))
   B:assign(numlu.array(bs, opts):expand(1))
   return A, B
end

local function read(name)
   local t, err = npy.read(dataDir .. name .. ".npy")
   assert.is_table(t, err)
   return t
end

describe("the arithmetic functions", function()
   it("are methods too, the same functions", function()
      for _, name in ipairs{"abs", "add", "div", "floordiv", "mod", "mul",
                            "neg", "pow", "sqrt", "sub"} do
         assert.is_function(rawget(numlu, name), name)
         assert.equals(rawget(numlu, name), rawget(mt, name), name)
      end
      local A = numlu.array{1, 2, 3}
      assert.array_equal(numlu.array{2, 4, 6}, A:add(A))
      assert.array_equal(numlu.array{9, 8, 7}, numlu.sub(10, A))
   end)

   it("give NumPy's results", function()
      for _, set in ipairs{{"int", INTS, DIVISORS, I},
                           {"float", FLOATS, FLOATS}} do
         local kind, as, bs, opts = table.unpack(set)
         -- the lists here are those of gen_reference.py
         local ra = read(kind)
         local rb = kind == "int" and read "int_b" or ra
         same(numlu.array(as, opts), function(k) return ra[k] end, kind)
         same(numlu.array(bs, opts), function(k) return rb[k] end, kind)
         local A, B = pairsOf(as, bs, opts)
         for _, name in ipairs(names) do
            local ref = read(kind .. "_" .. name)
            local R = numlu[name](A, B)
            assert.equals(ref.dtype, R.dtype)
            assert.equals(#R, ref.n)
            if name == "mod" and kind == "float" then
               -- the sign of a zero differs, which equal does not see
               local W = numlu.array(table.move(ref, 1, ref.n, 1, {}))
                  :reshape(#as, #bs)
               assert.is_true(R:equal(W, {equal_nan = true}))
            else
               same(R, function(k) return ref[k] end, kind .. " " .. name)
               same(BINARY[name](A, B), function(k) return ref[k] end,
                    kind .. " " .. name .. " as operator")
            end
         end
      end
      local ref = read "float_sqrt"
      same(numlu.array(FLOATS):sqrt(), function(k) return ref[k] end, "sqrt")
   end)

   it("compute every element as Lua does, for arrays and scalars",
      function()
         for _, set in ipairs{{INTS, DIVISORS, I}, {FLOATS, FLOATS}} do
            local as, bs, opts = table.unpack(set)
            local A, B = pairsOf(as, bs, opts)
            local va, vb = numlu.array(as, opts), numlu.array(bs, opts)
            for _, name in ipairs(names) do
               local f, op = numlu[name], BINARY[name]
               same(f(A, B), function(k) return op(A[k], B[k]) end, name)
               same(op(A, B), function(k) return op(A[k], B[k]) end,
                    name .. " as operator")
               -- both arrays stretched
               same(f(va:expand(2), vb:expand(1)),
                    function(k) return op(A[k], B[k]) end,
                    name .. " broadcast")
               for _, s in ipairs(bs) do
                  same(f(va, s), function(k) return op(va[k], s) end,
                       name .. " with a scalar")
                  same(f(s, vb), function(k) return op(s, vb[k]) end,
                       name .. " of a scalar")
                  same(op(va, s), function(k) return op(va[k], s) end,
                       name .. " as operator with a scalar")
                  same(op(s, vb), function(k) return op(s, vb[k]) end,
                       name .. " as operator of a scalar")
               end
            end
            same(va:neg(), function(k) return -va[k] end, "neg")
            same(-va, function(k) return -va[k] end, "-A")
            same(va:abs(), function(k) return math.abs(va[k]) end, "abs")
            same(va:sqrt(), function(k) return math.sqrt(va[k]) end, "sqrt")
         end
      end)

   it("mix int64 and float64 as Lua does", function()
      local A = numlu.array(INTS, I):expand(2)
      local B = numlu.array(FLOATS):expand(1)
      for _, name in ipairs(names) do
         local op = BINARY[name]
         local R, S = numlu[name](A, B), numlu[name](B, A)
         assert.equals("float64", R.dtype)
         same(R, function(k)
            return op(INTS[(k - 1) % #INTS + 1],
                      FLOATS[(k - 1) // #INTS + 1])
         end, name)
         same(S, function(k)
            return op(FLOATS[(k - 1) // #INTS + 1],
                      INTS[(k - 1) % #INTS + 1])
         end, name)
      end
   end)

   it("compute in every layout and into {out = A}", function()
      local n = 7
      local A = numlu.seq(1, n * n):reshape(n, n)
      local B = numlu.linspace(-3, 4.5, n * n):reshape(n, n)
      for _, name in ipairs(names) do
         local op = BINARY[name]
         local T, F = B:transpose(), A:flip(1)
         local function want(k) return op(F[k], T[k]) end
         same(numlu[name](F, T), want, name)
         local Big = numlu.zeros(2 * n, n)
         local O = Big({2 * n, 2, -2}, ":")
         assert.is_true(rawequal(O, F[name](F, T, {out = O})))
         same(O, want, name .. " into a view")
         -- in place, the operand read before it is overwritten
         local C = B:copy()
         numlu[name](F, C:transpose(), {out = C})
         same(C, want, name .. " in place")
      end
   end)

   it("give the zero of mod the sign that Lua gives it (#188)", function()
      local R = numlu.array{-2.0, 2.0, -0.0}:mod(numlu.array{1.0, -1.0, 1.0})
      assert.equals("float -0x0p+0 float 0x0p+0 float -0x0p+0",
                    bitsOf(R[1]) .. " " .. bitsOf(R[2]) .. " "
                       .. bitsOf(R[3]))
   end)

   it("count bool as 0 and 1", function()
      local M = numlu.array{true, false, true}
      same(M:add(M), function(k) return ({2, 0, 2})[k] end, "add")
      same(M:sub(1), function(k) return ({0, -1, 0})[k] end, "sub")
      same(M:neg(), function(k) return ({-1, 0, -1})[k] end, "neg")
      same(M:abs(), function(k) return ({1, 0, 1})[k] end, "abs")
      same(M:div(2), function(k) return ({0.5, 0.0, 0.5})[k] end, "div")
      same(M:pow(2), function(k) return ({1.0, 0.0, 1.0})[k] end, "pow")
      same(M:sqrt(), function(k) return ({1.0, 0.0, 1.0})[k] end, "sqrt")
      same(M:floordiv(numlu.array{true, true, true}),
           function(k) return ({1, 0, 1})[k] end, "floordiv")
   end)

   it("say what they do not take", function()
      usage("numlu.sqrt: the argument is a Lua number; use math.sqrt(x)",
            function() return numlu.sqrt(2) end)
      usage("numlu.abs: the argument is a Lua number; use math.abs(x)",
            function() return numlu.abs(-2) end)
      usage("numlu.neg: the argument is a Lua number; use -x",
            function() return numlu.neg(2.5) end)
      usage("numlu.mul: A and B are both Lua values; at least one must be "
               .. "an array", function() return numlu.mul(2, 3) end)
      usage("bad argument #2 to 'add' (numlu.array, number or complex value "
               .. "expected, got boolean)",
            function() return numlu.add(numlu.ones(2), true) end)
      local Z = numlu.array{cmplx(1, 2)}
      for _, name in ipairs{"floordiv", "mod"} do
         local text = "numlu." .. name .. ": is not defined for complex "
            .. "values; A:real() and A:abs() give real ones"
         usage(text, function() return Z[name](Z, 2) end)
         usage(text, function()
            return numlu[name](numlu.ones(1), cmplx(1, 0))
         end)
      end
      usage("numlu.add: float32 is a storage type and does not compute; "
               .. "convert with A:astype(\"float64\")", function()
                  return numlu.ones(2, {dtype = "float32"}):add(1)
      end)
   end)
end)

describe("complex arithmetic (#177, #184)", function()
   -- the results of numlu's four ways equal those of lcomplex
   local function fourWays(op, z, w)
      local f, want = numlu[op], bitsOf(BINARY[op](z, w))
      local function arr(v)
         return numlu.array({v}, {dtype = "complex128"})
      end
      assert.equals(want, bitsOf(f(arr(z), arr(w))[1]))
      assert.equals(want, bitsOf(f(arr(z), w)[1]))
      assert.equals(want, bitsOf(f(z, arr(w))[1]))
      -- and as operators; for z op B lcomplex asks the array
      assert.equals(want, bitsOf(BINARY[op](arr(z), arr(w))[1]))
      assert.equals(want, bitsOf(BINARY[op](arr(z), w)[1]))
      assert.equals(want, bitsOf(BINARY[op](z, arr(w))[1]))
      -- a real operand as a real array
      if math.type(z) then
         assert.equals(want, bitsOf(f(numlu.array{z}, arr(w))[1]))
      elseif math.type(w) then
         assert.equals(want, bitsOf(f(arr(z), numlu.array{w})[1]))
      end
      return want
   end

   it("has the special values of the written-out formulas", function()
      for _, c in ipairs{
         {"div", cmplx(1, 0), cmplx(0, 0), nan, nan},
         {"mul", cmplx(1, 0), inf, inf, nan},
         {"mul", inf, cmplx(1, 0), inf, nan},
         {"mul", cmplx(inf, 0), cmplx(1, 0), inf, nan},
         {"div", cmplx(1, 1), cmplx(inf, 0), 0.0, 0.0},
         {"div", cmplx(1e308, 1e308), cmplx(1e308, 1e308), nan, 0.0},
         {"div", 1, cmplx(0, 0), nan, nan},
         {"div", cmplx(1, -2), 0, nan, nan},
         {"mul", cmplx(-0.0, 0.0), cmplx(1, 0), -0.0, 0.0},
         {"mul", cmplx(1, inf), cmplx(2, 0), nan, inf},
         {"add", cmplx(1, -0.0), 2, 3.0, 0.0},
         {"sub", 2, cmplx(1, 0.0), 1.0, 0.0},
         {"mul", cmplx(0.1, 0.7), cmplx(0.1, -0.7),
          0.1 * 0.1 + 0.7 * 0.7, 0.0},
      } do
         local op, z, w, re, im = table.unpack(c)
         assert.equals(bitsOf(cmplx(re, im)), fourWays(op, z, w))
      end
   end)

   it("equals lcomplex bit for bit", function()
      -- a fixed sequence of values of very different size
      local seed = 1
      local function random()
         seed = seed * 0x5851F42D4C957F2D + 0x14057B7EF767814F
         return (seed >> 11) * 2.0^-53
      end
      local function values(n)
         local t = {}
         for k = 1, n do
            local s = 2.0^(random() * 40 // 1 - 20)
            t[k] = cmplx((random() - 0.5) * s, random() - 0.5)
         end
         return numlu.array(t)
      end
      local Z, W = values(1500), values(1500)
      local V = W:real():copy()
      for _, op in ipairs{"add", "sub", "mul", "div"} do
         local f = BINARY[op]
         same(Z[op](Z, W), function(k) return f(Z[k], W[k]) end, op)
         same(f(Z, W), function(k) return f(Z[k], W[k]) end,
              op .. " as operator")
         same(Z[op](Z, V), function(k) return f(Z[k], V[k]) end,
              op .. " with a real array")
         same(numlu[op](V, W), function(k) return f(V[k], W[k]) end,
              op .. " of a real array")
         same(numlu[op](Z, 0.3), function(k) return f(Z[k], 0.3) end,
              op .. " with a number")
         same(numlu[op](cmplx(0.3, -0.7), W),
              function(k) return f(cmplx(0.3, -0.7), W[k]) end,
              op .. " of a complex value")
      end
      same(Z:neg(), function(k) return -Z[k] end, "neg")
      local R = Z:abs()
      assert.equals("float64", R.dtype)
      same(R, function(k) return Z[k]:abs() end, "abs")
      same(Z:pow(2), function(k) return Z[k] * Z[k] end, "pow 2")
   end)

   it("has the absolute value without overflow", function()
      local R = numlu.array{cmplx(3e200, -4e200), cmplx(-inf, nan)}:abs()
      assert.is_true(math.abs(R[1] / 5e200 - 1) < 1e-15)
      assert.equals(inf, R[2])
   end)
end)

describe("// and % on int64", function()
   local TEXT = "numlu.%s: integer division by 0: %s is %s"

   it("refuse a divisor 0 and name the first in column order", function()
      local A = numlu.seq(1, 6, I):reshape(2, 3)
      local D = numlu.array({{1, 2, 0}, {0, 5, 0}}, I)
      for _, name in ipairs{"floordiv", "mod"} do
         local f = numlu[name]
         usage(TEXT:format(name, "B(2, 1)", "0"),
               function() return f(A, D) end)
         -- a view that the walk reads in another order
         usage(TEXT:format(name, "B(3, 1)", "0"),
               function() return f(A:transpose(), D:transpose()) end)
         usage(TEXT:format(name, "B(1, 1)", "0"),
               function() return f(A, D(":", {3, 1, -1})) end)
         usage(TEXT:format(name, "B(1, 3)", "0"),
               function() return f(A, D({1, 1}, ":")) end)
         usage(TEXT:format(name, "B(2)", "0"),
               function() return f(7, D(1, {2, 3})) end)
         usage(TEXT:format(name, "B", "0"),
               function() return f(A, 0) end)
         usage(TEXT:format(name, "B(2)", "false"), function()
            return f(numlu.array({3, 4}, I), numlu.array{true, false})
         end)
         -- a long divisor, the zero far behind
         local L = numlu.ones(5000, I)
         L[4321] = 0
         usage(TEXT:format(name, "B(4321)", "0"),
               function() return f(1, L) end)
      end
   end)

   it("write nothing then, and keep no memory", function()
      local A = numlu.array({7, 8, 9}, I)
      local D = numlu.array({2, 3, 0}, I)
      collectgarbage()
      local base = numlu.memstats().live_buffers
      collectgarbage("stop")
      assert.is_false(pcall(numlu.floordiv, A, D))
      assert.is_false(pcall(numlu.mod, A, D, {out = A}))
      assert.is_false(pcall(numlu.mod, A, 0, {out = A}))
      assert.is_false(pcall(numlu.mod, A, D, {out = D}))
      local live = numlu.memstats().live_buffers
      collectgarbage("restart")
      assert.equals(base, live)
      assert.array_equal(numlu.array({7, 8, 9}, I), A)
      assert.array_equal(numlu.array({2, 3, 0}, I), D)
      -- the arrays are free again: nothing holds them
      assert.is_true(D:free())
   end)

   it("divide nothing for a result without elements", function()
      local E = numlu.zeros(0, 3, I)
      assert.same({0, 3}, E:floordiv(0).shape)
      assert.same({0, 3}, E:mod(numlu.zeros(1, 3, I)).shape)
      assert.same({0, 3}, numlu.mod(5, E).shape)
   end)

   it("compute a divisor -1 without a trap", function()
      local A = numlu.array({minint, 5, -5}, I)
      for _, d in ipairs{-1, numlu.array({-1, -1, -1}, I)} do
         assert.array_equal(numlu.array({minint, -5, 5}, I), A:floordiv(d))
         assert.array_equal(numlu.zeros(3, I), A:mod(d))
      end
   end)

   it("follow IEEE as soon as an operand is a float", function()
      local A = numlu.array({5, -5, 0}, I)
      same(A:floordiv(0.0), function(k) return ({inf, -inf, nan})[k] end,
           "floordiv")
      same(A:mod(numlu.zeros(3)), function() return nan end, "mod")
      same(numlu.ones(3):floordiv(0), function() return inf end, "floordiv")
      same(A:div(0), function(k) return ({inf, -inf, nan})[k] end, "div")
   end)
end)

describe("pow", function()
   local X = numlu.linspace(0.01, 50, 3000)

   it("computes the exponent 2 as mul and 0.5 as sqrt", function()
      local S, R = X:mul(X), X:sqrt()
      for _, e in ipairs{2, 2.0} do
         same(X:pow(e), function(k) return S[k] end, "pow 2")
         same(numlu.pow(X, e), function(k) return S[k] end, "pow 2")
         same(X ^ e, function(k) return S[k] end, "^ 2")
      end
      same(X:pow(0.5), function(k) return R[k] end, "pow 0.5")
      same(X ^ 0.5, function(k) return R[k] end, "^ 0.5")
      same(R, function(k) return math.sqrt(X[k]) end, "sqrt")
      -- in float64 for int64, whatever the size
      local K = numlu.array({3, -4, 4000000001, minint}, I)
      same(K:pow(2), function(k) return (K[k] + 0.0) * (K[k] + 0.0) end,
           "int64 pow 2")
      assert.equals("float64", K:abs():pow(0.5).dtype)
      -- in place, and into complex128
      local Y = X:copy()
      assert.is_true(rawequal(Y, Y:pow(2, {out = Y})))
      assert.array_equal(S, Y)
      local Z = numlu.zeros(#X, {dtype = "complex128"})
      X:pow(0.5, {out = Z})
      assert.array_equal(R, Z:real():copy())
   end)

   it("has the special values of sqrt for the exponent 0.5", function()
      local R = numlu.array{-inf, -0.0, inf, -1.0, nan}:pow(0.5)
      same(R, function(k) return ({nan, -0.0, inf, nan, nan})[k] end,
           "pow 0.5")
      same(numlu.array{-inf, -0.0, 1e200, nan}:pow(2),
           function(k) return ({inf, 0.0, inf, nan})[k] end, "pow 2")
   end)

   it("takes the shortcuts for complex arrays too", function()
      local Z = numlu.array{cmplx(1, 2), cmplx(-4, 0), cmplx(0.1, -0.7)}
      same(Z:pow(2), function(k) return Z[k] * Z[k] end, "pow 2")
      local R = Z:sqrt()
      assert.equals("complex128", R.dtype)
      same(Z:pow(0.5), function(k) return R[k] end, "pow 0.5")
      same(Z ^ 2, function(k) return Z[k] * Z[k] end, "^ 2")
      same(Z ^ 0.5, function(k) return R[k] end, "^ 0.5")
      assert.allclose(R:mul(R), Z, {rtol = 1e-14})
      assert.is_true(numlu.complex.abs(R[2] - cmplx(0, 2)) < 1e-14)
   end)

   it("computes every other exponent through VML", function()
      -- whole-number results are exact
      local K = numlu.seq(-9, 9, I)
      same(K:pow(3), function(k) return K[k]^3 end, "pow 3")
      same(K:pow(0), function() return 1.0 end, "pow 0")
      same(numlu.pow(2, K), function(k) return 2.0^K[k] end, "2 ^ K")
      for _, e in ipairs{-1.5, 0.3, 3, 1} do
         assert.allclose(numlu.array{0.2^e, 1.5^e, 40^e},
                         numlu.array{0.2, 1.5, 40}:pow(e), {rtol = 1e-14})
      end
      -- an array of exponents holds no shortcut, but the same values up
      -- to the last digit
      assert.allclose(X:pow(numlu.full(#X, 0.5)), X:sqrt(),
                      {rtol = 1e-15, atol = 0})
      -- an lcomplex exponent is not the number 2
      local Z = numlu.array{3}:pow(cmplx(2, 0))
      assert.equals("complex128", Z.dtype)
      assert.is_true(numlu.complex.abs(Z[1] - 9) < 1e-13)
      same(numlu.array{-8}:pow(1 / 3), function() return nan end, "root")
   end)
end)
