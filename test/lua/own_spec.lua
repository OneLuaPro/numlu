-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- own_spec.lua - the elementwise functions floor, ceil, round, rint, trunc,
-- sign, conj, angle, minimum, maximum and clip (task math-own; API catalog
-- sections 5 and 21, design sections 7, 9 and 11, #32, #93, #151, #164,
-- #173, #192, #264, #273) against NumPy's results in test/data/own
-- (gen_reference.py) and against their definitions in Lua. The kernels
-- themselves are checked in test/c/test_core_math.c; the rules that all
-- elementwise functions share (operands, dtypes, broadcasting, {out = A})
-- in process/elem_spec.lua. clip and conj go through these rules on their
-- own path, so they are checked here as well.

require "nlspec"
local numlu = require "numlu"
local npy = require "npy"
require "numlu.testing"

local mt = rawget(numlu, "__array_mt")
local dataDir = debug.getinfo(1, "S").source:sub(2)
   :gsub("[^/\\]*$", "") .. "../data/own/"
local cmplx = numlu.complex.cmplx
local cmt = numlu.complex
local inf, nan = math.huge, numlu.nan
local minint, maxint = math.mininteger, math.maxinteger
local I = {dtype = "int64"}
local Z = {dtype = "complex128"}
local STORAGE = {"int8", "uint8", "int16", "uint16", "int32", "uint32",
                 "float32", "complex64"}

-- f() must raise exactly "<position><text>", the position being the line
-- of this file that called numlu
local function usage(text, f)
   local ok, msg = pcall(f)
   assert.is_false(ok, "expected an error")
   local p = msg:match("^[^\n]-own_spec%.lua:%d+: ")
   assert.is_not_nil(p, msg)
   assert.equals(text, msg:sub(#p + 1))
end

-- a value as text: the bits of floats (any NaN), the integer subtype,
-- both parts of complex values; with zeros = true 0.0 and -0.0 are alike
local function bitsOf(v, zeros)
   if getmetatable(v) == cmt then
      return "complex " .. bitsOf(v:real(), zeros) .. " "
         .. bitsOf(v:imag(), zeros)
   elseif math.type(v) == "float" then
      return v ~= v and "nan" or zeros and v == 0 and "float 0"
         or ("float %a"):format(v)
   end
   return (math.type(v) or type(v)) .. " " .. tostring(v)
end

-- the elements of A are want(k), bit for bit
local function same(A, want, what, zeros)
   local bad
   for k = 1, #A do
      local w, r = bitsOf(want(k), zeros), bitsOf(A[k], zeros)
      if w ~= r then
         bad = ("%s: element %d is %s, expected %s"):format(what, k, r, w)
         break
      end
   end
   assert.is_nil(bad, bad)
end

local function read(name)
   local t, err = npy.read(dataDir .. name .. ".npy")
   assert.is_table(t, err)
   return t
end

-- a reference file as an array
local function readArray(name)
   local t = read(name)
   return numlu.array(table.move(t, 1, t.n, 1, {}), {dtype = t.dtype})
end

local ROUND = {"floor", "ceil", "round", "rint", "trunc"}
local UNARY = {"floor", "ceil", "round", "rint", "trunc", "sign", "angle",
               "conj"}

-- of two equal values the second, which only the sign of a zero shows
local function lmin(a, b) return (a < b or a ~= a) and a or b end
local function lmax(a, b) return (a > b or a ~= a) and a or b end
local function lclip(a, lo, hi) return lmin(lmax(a, lo), hi) end

describe("rounding, sign, conj, angle, minimum, maximum and clip",
         function()
   it("are methods too, the same functions", function()
      for _, name in ipairs{"angle", "ceil", "clip", "conj", "floor",
                            "maximum", "minimum", "rint", "round", "sign",
                            "trunc"} do
         assert.is_function(rawget(numlu, name), name)
         assert.equals(rawget(numlu, name), rawget(mt, name), name)
      end
   end)

   it("give NumPy's results", function()
      for _, set in ipairs{
         {"float", {"floor", "ceil", "round", "rint", "trunc", "sign",
                    "angle"}},
         {"int", {"sign"}},
         {"complex", {"conj"}},
      } do
         local kind, names = table.unpack(set)
         local A = readArray(kind)
         for _, name in ipairs(names) do
            local ref = read(kind .. "_" .. name)
            local R = A[name](A)
            assert.equals(ref.dtype, R.dtype)
            assert.equals(#A, ref.n)
            same(R, function(k) return ref[k] end, kind .. " " .. name)
         end
      end
      -- through hypot and VML: not bit for bit
      local V = readArray "complex"
      for _, name in ipairs{"sign", "angle"} do
         local ref = read("complex_" .. name)
         local R = V[name](V)
         assert.equals(ref.dtype, R.dtype)
         assert.is_true(readArray("complex_" .. name):allclose(R,
            {rtol = 1e-15, atol = 0, equal_nan = true}), name)
      end
   end)

   it("give NumPy's minimum, maximum and clip", function()
      for _, kind in ipairs{"float", "int"} do
         local A = readArray(kind)
         for _, name in ipairs{"minimum", "maximum"} do
            local ref = read(kind .. "_" .. name)
            local R = numlu[name](A:expand(2), A:expand(1))
            assert.equals(ref.dtype, R.dtype)
            assert.equals(#R, ref.n)
            -- which of two zeros is returned is not NumPy's rule
            same(R, function(k) return ref[k] end, kind .. " " .. name, true)
         end
         local ref, B = read(kind .. "_clip"), readArray(kind .. "_bounds")
         local n = #B
         local Lo, Hi = numlu.zeros(n, n, {dtype = B.dtype}),
            numlu.zeros(n, n, {dtype = B.dtype})
         Lo:assign(B:expand(2))
         Hi:assign(B:expand(1))
         local R = A:expand(2):clip(Lo:reshape(1, n * n),
                                    Hi:reshape(1, n * n))
         assert.equals(ref.dtype, R.dtype)
         assert.equals(#R, ref.n)
         same(R, function(k) return ref[k] end, kind .. " clip", true)
      end
   end)
end)

describe("the rounding functions", function()
   it("equal Lua's floor and ceil", function()
      local A = numlu.linspace(-3, 3, 97)
      same(A:floor(), function(k) return math.floor(A[k]) + 0.0 end, "floor",
           true)
      same(A:ceil(), function(k) return math.ceil(A[k]) + 0.0 end, "ceil",
           true)
   end)

   it("differ for halves", function()
      local A = numlu.array{0.5, 1.5, 2.5, -0.5, -1.5, -2.5}
      assert.array_equal(numlu.array{1, 2, 3, -1, -2, -3}, A:round())
      assert.array_equal(numlu.array{0, 2, 2, 0, -2, -2}, A:rint())
      assert.array_equal(numlu.array{0, 1, 2, 0, -1, -2}, A:trunc())
   end)

   it("keep int64 with every digit and make int64 of bool", function()
      local K = numlu.array({maxint, minint, (1 << 53) + 1, 0}, I)
      local M = numlu.array{true, false}
      for _, name in ipairs(ROUND) do
         local R = K[name](K)
         assert.equals("int64", R.dtype)
         assert.array_equal(K, R)
         R[1] = 0
         assert.equals(maxint, K[1], "a copy")
         assert.array_equal(numlu.array({1, 0}, I), M[name](M))
      end
   end)
end)

describe("sign and angle", function()
   it("take bool as 0 and 1", function()
      local M = numlu.array{true, false}
      assert.array_equal(numlu.array({1, 0}, I), M:sign())
      local R = M:angle()
      assert.equals("float64", R.dtype)
      assert.array_equal(numlu.zeros(2), R)
   end)

   it("of int64: the angle is 0 or pi", function()
      local K = numlu.array({5, 0, -5, minint}, I)
      same(K:angle(), function(k) return ({0.0, 0.0, math.pi, math.pi})[k] end,
           "angle")
      same(K:sign(), function(k) return ({1, 0, -1, -1})[k] end, "sign")
   end)

   it("of a complex array compose it again", function()
      local V = numlu.array{cmplx(1, 2), cmplx(-3, 0.5), cmplx(0.1, -7),
                            cmplx(0, 0)}
      assert.allclose(V, V:sign():mul(V:abs()), {rtol = 1e-15})
      for k = 1, #V do
         local want = math.atan(V[k]:imag(), V[k]:real())
         assert.is_true(math.abs(V:angle()[k] - want) < 1e-15)
      end
   end)
end)

describe("conj", function()
   it("turns the sign of the imaginary part, also of a zero", function()
      local V = numlu.array{cmplx(1, 2), cmplx(-0.0, 0.0), cmplx(3, -0.0),
                            cmplx(nan, -inf)}
      same(V:conj(), function(k) return cmplx(V[k]:real(), -V[k]:imag()) end,
           "conj")
      -- as the matrix function does
      local M = V:reshape(2, 2)
      assert.array_equal(M:adjoint(), M:transpose():conj(),
                         {equal_nan = true})
   end)

   it("copies every other array in its dtype", function()
      for _, A in ipairs{numlu.array{true, false},
                         numlu.array({minint, maxint}, I),
                         numlu.array{-0.0, 2.5}} do
         local R = A:conj()
         assert.equals(A.dtype, R.dtype)
         assert.array_equal(A, R)
         R[1] = R[2]
         assert.is_false(R:equal(A), "a copy")
      end
   end)

   it("writes into {out = A}, in every layout and in place", function()
      local n = 40
      local X = numlu.seq(1, n * n):reshape(n, n)
      local V = numlu.array({0}, Z):expand(1):add(X)
      V:imag():assign(X:transpose())
      local T = V:transpose():flip(2)
      local function want(k) return T[k]:conj() end
      same(T:conj(), want, "conj")
      local O = numlu.zeros(2 * n, n, Z)({2 * n, 2, -2}, ":")
      assert.is_true(rawequal(O, T:conj{out = O}))
      same(O, want, "conj into a view")
      local C = V:copy()
      C:transpose():flip(2):conj{out = C}
      same(C, want, "conj into its own memory")
      C = V:copy()
      C:conj{out = C}
      same(C, function(k) return V[k]:conj() end, "conj in place")
      -- into another dtype
      local R = numlu.zeros(n, n, Z)
      X:conj{out = R}
      assert.array_equal(X, R:real():copy())
      usage("numlu.conj: option 'out' is an array of dtype float64, which "
               .. "does not take the complex128 result",
            function() return V:conj{out = X} end)
   end)
end)

describe("minimum and maximum", function()
   it("propagate NaN from both sides", function()
      local A, B = numlu.array{nan, 1, nan}, numlu.array{1, nan, nan}
      for _, name in ipairs{"minimum", "maximum"} do
         same(numlu[name](A, B), function() return nan end, name)
         same(numlu[name](A, 5), function(k) return A[k] ~= A[k] and nan
            or (name == "minimum" and 1.0 or 5.0) end, name)
         same(numlu[name](nan, numlu.ones(3)), function() return nan end,
              name)
      end
   end)

   it("compare int64 exactly and give int64 for bool", function()
      local big = 1 << 53
      local K = numlu.array({big + 1, big}, I)
      assert.array_equal(numlu.array({big, big}, I), K:minimum(big))
      assert.array_equal(numlu.array({big + 1, big + 1}, I),
                         K:maximum(big + 1))
      -- a float makes both float64
      local R = K:maximum(0.5)
      assert.equals("float64", R.dtype)
      assert.equals(2.0^53, R[1])
      local M, N = numlu.array{true, false}, numlu.array{false, false}
      assert.array_equal(numlu.array({0, 0}, I), M:minimum(N))
      assert.array_equal(numlu.array({1, 0}, I), M:maximum(N))
   end)

   it("take numbers on either side and broadcast", function()
      local col, row = numlu.array{{1}, {5}}, numlu.array{{3, 4, 7}}
      assert.array_equal(numlu.array{{1, 1, 1}, {3, 4, 5}},
                         col:minimum(row))
      assert.array_equal(numlu.array{{3, 4, 7}, {5, 5, 7}},
                         numlu.maximum(row, col))
      assert.array_equal(numlu.array{{3, 4, 4}}, numlu.minimum(4, row))
   end)
end)

describe("clip", function()
   it("limits by numbers, by the definition", function()
      local A = readArray "float"
      for _, b in ipairs{{-1.5, 2.0}, {0.0, 0.0}, {-inf, inf}, {-inf, 1.5},
                         {nan, 1.0}, {0.0, nan}, {-2, 2}, {-1, 2.5}} do
         local lo, hi = b[1], b[2]
         same(A:clip(lo, hi),
              function(k) return lclip(A[k], lo + 0.0, hi + 0.0) end,
              ("clip(%s, %s)"):format(lo, hi))
      end
   end)

   it("takes every mixture of arrays and numbers", function()
      local V = {
         a = {numlu.array{true, false, true, true},
              numlu.array({-3, 0, 4, maxint}, I),
              numlu.array{-2.5, 0.25, nan, 1e300}, 1, 0.75},
         lo = {numlu.array{false, true, false, false},
               numlu.array({-1, 2, 0, 5}, I),
               numlu.array{-0.5, nan, 0.5, 3}, -1, 0.5},
         hi = {numlu.array{true, true, false, true},
               numlu.array({1, 1, 3, 6}, I),
               numlu.array{0.5, 2, 2.5, -1}, 2, 1.5},
      }
      local rank = {bool = 0, int64 = 1, float64 = 2, integer = 1, float = 2}
      local function at(X, k)
         if type(X) == "number" then return X end
         local v = X[k]
         if type(v) == "boolean" then return v and 1 or 0 end
         return v
      end
      local cases = 0
      for _, A in ipairs(V.a) do
         for _, Lo in ipairs(V.lo) do
            for _, Hi in ipairs(V.hi) do
               local r, arrays = 1, 0
               for _, X in ipairs{A, Lo, Hi} do
                  if type(X) ~= "number" then arrays = arrays + 1 end
                  r = math.max(r, rank[math.type(X) or X.dtype])
               end
               if arrays > 0 then
                  cases = cases + 1
                  local R = numlu.clip(A, Lo, Hi)
                  assert.equals(r == 1 and "int64" or "float64", R.dtype)
                  assert.same({4}, R.shape)
                  local add = r == 1 and 0 or 0.0
                  same(R, function(k)
                     return lclip(at(A, k) + add, at(Lo, k) + add,
                                  at(Hi, k) + add)
                  end, "clip " .. cases)
               end
            end
         end
      end
      assert.equals(5 * 5 * 5 - 2 * 2 * 2, cases)
   end)

   it("lets hi win between arrays, and refuses numbers lo > hi", function()
      local A = numlu.array{0, 5, 10}
      assert.array_equal(numlu.full(3, 2.0), A:clip(numlu.full(3, 6.0), 2))
      assert.array_equal(numlu.full(3, 2.0), A:clip(6, numlu.full(3, 2.0)))
      assert.array_equal(numlu.full(3, 6.0), A:clip(6, 6))
      local tail = "; lo must not be above hi"
      usage("numlu.clip: lo is 6 and hi is 2" .. tail,
            function() return A:clip(6, 2) end)
      usage("numlu.clip: lo is 0.1 and hi is -inf" .. tail,
            function() return A:clip(0.1, -inf) end)
      -- exactly, beyond the digits of a float
      usage("numlu.clip: lo is 9007199254740993 and hi is 9007199254740992"
               .. tail,
            function() return A:clip((1 << 53) + 1, 1 << 53) end)
      usage("numlu.clip: lo is 1 and hi is 0" .. tail,
            function() return numlu.zeros(0):clip(1, 0) end)
   end)

   it("keeps every digit of int64", function()
      local big = 1 << 53
      local K = numlu.array({minint, big + 1, maxint}, I)
      assert.array_equal(numlu.array({-big - 1, big + 1, big + 3}, I),
                         K:clip(-big - 1, big + 3))
      assert.equals("float64", K:clip(-inf, 0).dtype)
   end)

   it("broadcasts the three and names the two that do not fit", function()
      local A = numlu.seq(1, 6):reshape(2, 3)
      local lo = numlu.array{{2}, {3}}
      local hi = numlu.array({{3, 9, 4}}, I)
      local R = A:clip(lo, hi)
      same(R, function(k)
         local i, j = (k - 1) % 2 + 1, (k - 1) // 2 + 1
         return lclip(A[k], lo[i], hi[j] + 0.0)
      end, "clip")
      assert.same({2, 3}, numlu.clip(5, lo, hi).shape)
      assert.same({0, 3}, numlu.zeros(0, 3):clip(0, hi).shape)
      usage("numlu.clip: shapes 2x3 and 3x1 not broadcastable",
            function() return A:clip(numlu.ones(3, 1), hi) end)
      -- the first of several pairs
      usage("numlu.clip: shapes 2x3 and 3x1 not broadcastable",
            function() return A:clip(numlu.ones(3, 1), numlu.ones(4, 1)) end)
      usage("numlu.clip: shapes 2x1 and 3x3 not broadcastable",
            function() return numlu.clip(hi, lo, numlu.ones(3, 3)) end)
      usage("numlu.clip: shapes 3x1 and 2x3 not broadcastable",
            function() return numlu.clip(hi, numlu.ones(3, 1), A) end)
      usage("numlu.clip: ndim 2 and 1 differ; use v:expand(1) for a row or "
               .. "v:expand(2) for a column",
            function() return A:clip(0, numlu.ones(3)) end)
   end)

   it("computes in every layout, into {out = A} and in place", function()
      -- longer than the pieces of 1024 elements
      local m, n = 70, 60
      local A = numlu.linspace(-9, 9, m * n):reshape(m, n)
      local lo = numlu.seq(1, m * n, I):mod(7):sub(6):reshape(n, m)
         :transpose()
      local hi = numlu.linspace(-1, 6, m * n):reshape(m, n):flip(1)
      local L, H = lo:copy(), hi:copy()
      local function want(k)
         return lclip(A[k], L[k] + 0.0, H[k])
      end
      same(A:clip(lo, hi), want, "clip")
      same(A:clip(hi, lo),
           function(k) return lclip(A[k], H[k], L[k] + 0.0) end, "clip")
      -- contiguous, so that one run is longer than a piece
      local a, l, h = A:copy():reshape(m * n), L:reshape(m * n),
         H:reshape(m * n)
      same(a:clip(l, h), want, "clip of 1-D arrays")
      same(numlu.clip(1.5, l, h),
           function(k) return lclip(1.5, L[k] + 0.0, H[k]) end,
           "clip of a number")
      -- a stretched bound of the other dtype
      local one = numlu.array({{2}}, I)
      same(A:clip(hi, one), function(k) return lclip(A[k], H[k], 2.0) end,
           "clip with a stretched bound")
      local O = numlu.zeros(m, 2 * n)(":", {2 * n, 2, -2})
      assert.is_true(rawequal(O, A:clip(lo, hi, {out = O})))
      same(O, want, "clip into a view")
      -- the result converted into another dtype
      local C = numlu.zeros(m, n, Z)
      A:clip(lo, hi, {out = C})
      same(C:real(), want, "clip into complex128")
      local F = numlu.zeros(m, n)
      lo:clip(-3, one, {out = F})
      same(F, function(k) return lclip(L[k], -3, 2) + 0.0 end,
           "int64 into float64")
      -- each operand as the target
      C = A:copy()
      C:clip(lo, hi, {out = C})
      same(C, want, "clip in place")
      C = H:copy()
      A:clip(lo, C, {out = C})
      same(C, want, "clip into hi")
      C = A:copy()
      numlu.clip(C:flip(1):flip(2), lo, hi, {out = C})
      same(C, function(k)
         return lclip(A[#A + 1 - k], L[k] + 0.0, H[k])
      end, "clip into its own memory")
   end)

   it("holds nothing after the call", function()
      local A, lo, hi = numlu.ones(3), numlu.zeros(3), numlu.full(3, 2, I)
      local out = numlu.zeros(3)
      collectgarbage()
      local base = numlu.memstats().live_buffers
      A:clip(lo, hi, {out = out})
      A:conj{out = out}
      assert.is_false(pcall(A.clip, A, 1, 0))
      assert.is_false(pcall(A.clip, A, lo, numlu.ones(4)))
      collectgarbage()
      assert.equals(base, numlu.memstats().live_buffers)
      for _, X in ipairs{A, lo, hi, out} do assert.is_true(X:free()) end
   end)
end)

describe("what they do not take", function()
   it("a Lua number alone", function()
      usage("numlu.floor: the argument is a Lua number; use math.floor(x)",
            function() return numlu.floor(2.5) end)
      usage("numlu.ceil: the argument is a Lua number; use math.ceil(x)",
            function() return numlu.ceil(2.5) end)
      usage("bad argument #1 to 'round' (numlu.array expected, got number)",
            function() return numlu.round(2.5) end)
      usage("bad argument #1 to 'conj' (numlu.array expected, got number)",
            function() return numlu.conj(2.5) end)
      for _, name in ipairs{"rint", "trunc", "sign", "angle"} do
         assert.is_false(pcall(numlu[name], 2.5))
      end
      usage("numlu.minimum: A and B are both Lua values; at least one must "
               .. "be an array", function() return numlu.minimum(2, 3) end)
      usage("numlu.clip: A, lo and hi are all Lua numbers; at least one must "
               .. "be an array", function() return numlu.clip(5, 0, 3) end)
   end)

   it("one bound, and other values as bounds", function()
      local A = numlu.ones(3)
      local text = "numlu.clip: needs both bounds, lo and hi; for one bound "
         .. "use A:maximum(lo) or A:minimum(hi)"
      usage(text, function() return A:clip(0) end)
      usage(text, function() return A:clip(nil, 5) end)
      usage(text, function() return A:clip() end)
      usage("bad argument #3 to 'clip' (numlu.array, number or complex value "
               .. "expected, got boolean)",
            function() return numlu.clip(A, 0, true) end)
      usage("numlu.clip: unknown option 'axis' (allowed: out)",
            function() return A:clip(0, 1, {axis = 1}) end)
   end)

   it("complex values, except sign, angle and conj", function()
      local V = numlu.array{cmplx(1, 2)}
      local one = cmplx(1, 0)
      local tail = ": is not defined for complex values; A:real() and "
         .. "A:abs() give real ones"
      for _, name in ipairs(ROUND) do
         usage("numlu." .. name .. tail, function() return V[name](V) end)
      end
      for _, name in ipairs{"minimum", "maximum"} do
         usage("numlu." .. name .. tail, function() return V[name](V, 2) end)
         usage("numlu." .. name .. tail,
               function() return numlu[name](one, numlu.ones(1)) end)
      end
      for _, args in ipairs{{V, 0, 1}, {numlu.ones(1), one, 2},
                            {numlu.ones(1), 0, V}} do
         usage("numlu.clip" .. tail,
               function() return numlu.clip(table.unpack(args)) end)
      end
   end)

   it("storage types", function()
      for _, dtype in ipairs(STORAGE) do
         local S = numlu.ones(2, {dtype = dtype})
         local text = (": %s is a storage type and does not compute; convert "
            .. "with A:astype(\"%s\")"):format(dtype, dtype == "complex64"
               and "complex128" or "float64")
         for _, name in ipairs(UNARY) do
            local r = dtype == "complex64" and name ~= "sign"
               and name ~= "angle" and name ~= "conj"
               and ": is not defined for complex values; A:real() and "
                  .. "A:abs() give real ones" or text
            usage("numlu." .. name .. r, function() return S[name](S) end)
         end
         if dtype ~= "complex64" then
            usage("numlu.clip" .. text, function() return S:clip(0, 1) end)
            usage("numlu.clip" .. text,
                  function() return numlu.ones(2):clip(0, S) end)
            usage("numlu.maximum" .. text, function() return S:maximum(0) end)
         end
      end
   end)
end)
