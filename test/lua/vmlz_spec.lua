-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- vmlz_spec.lua - the elementwise functions that oneMKL computes for
-- complex arrays: sqrt, exp, log, log10, log2, the trigonometric and
-- hyperbolic functions with their inverses, angle, and pow (task
-- math-vml-complex; API catalog sections 5 and 21, design section 9, #68,
-- #165, #200, #202, #225, #275), against the values in test/data/vmlz
-- (gen_reference.py), and bit for bit between the layouts of an array. The
-- same functions of real arrays: vml_spec.lua; the block functions:
-- test/c/test_backend_vml.c; the rules that all elementwise functions
-- share: process/elem_spec.lua.

require "nlspec"
local numlu = require "numlu"
local npy = require "npy"
require "numlu.testing"

local dataDir = debug.getinfo(1, "S").source:sub(2)
   :gsub("[^/\\]*$", "") .. "../data/vmlz/"
local cmplx = numlu.complex.cmplx
local inf, nan, pi = math.huge, numlu.nan, math.pi
local I = {dtype = "int64"}
local Z = {dtype = "complex128"}

local UNARY = {"sqrt", "exp", "log", "log10", "log2", "sin", "cos", "tan",
               "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh",
               "acosh", "atanh", "angle"}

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

-- the two parts of a number; a real one has the imaginary part 0
local function parts(z)
   if math.type(z) then return z + 0.0, 0.0 end
   return z:real(), z:imag()
end

local function text(z)
   return ("(%a, %a)"):format(parts(z))
end

-- a float as an integer: neighbours are 1 apart, -0.0 is 0
local function place(x)
   local n = string.unpack("<i8", string.pack("<d", x))
   return n < 0 and math.mininteger - n or n
end

local function negative(x)
   return x < 0 or x == 0 and 1 / x < 0
end

-- r is w or at most ulps numbers away from it; a NaN is exact, an infinity
-- too, and both have the same sign, also zeros, unless anySign is true
local function near(r, w, ulps, anySign)
   if r ~= r or w ~= w then return r ~= r and w ~= w end
   if anySign then
      r, w = math.abs(r), math.abs(w)
   elseif negative(r) ~= negative(w) then
      return false
   end
   if r - r ~= 0 or w - w ~= 0 then return r == w end
   return math.abs(place(r) - place(w)) <= ulps
end

-- A and B are the same bit for bit (they hold no NaN; the sign of a zero
-- is not compared)
local function identical(A, B, what)
   assert.equals(A.dtype, B.dtype, what)
   assert.same(A.shape, B.shape, what)
   if A:equal(B) then return end
   for k = 1, #A do
      if A[k] ~= B[k] then
         error(("%s: element %d is %s, expected %s")
               :format(what, k, text(B[k]), text(A[k])), 2)
      end
   end
   error(what .. ": a NaN", 2)
end

-- Where the C standard leaves the value open or has changed it (C99
-- against C17), oneMKL may differ from the C library, which wrote the
-- reference data: one part is NaN instead of a zero or pi/2.
-- OPEN[name](re, im) says for which elements, and which part.
local function zeroBesideNoNumber(x, y) return x == 0 and y - y ~= 0 end
local OPEN = {
   tan = function(re, im) return zeroBesideNoNumber(im, re), "im" end,
   tanh = function(re, im) return zeroBesideNoNumber(re, im), "re" end,
   acosh = function(re, im) return re == 0 and im ~= im, "im" end,
}

describe("the complex functions of oneMKL", function()
   it("give the values of the reference, each part", function()
      local V = readArray "z"
      for _, name in ipairs(UNARY) do
         local ref = read("z_" .. name)
         local R = V[name](V)
         assert.equals(name == "angle" and "float64" or "complex128",
                       R.dtype)
         assert.equals(#V, ref.n)
         -- log2 is log times a constant: rounded twice
         local ulps = name == "log2" and 2 or 1
         local bad
         for k = 1, #V do
            local re, im = parts(V[k])
            local r, w = {}, {}
            r.re, r.im = parts(R[k])
            w.re, w.im = parts(ref[k])
            -- the sign of a zero or an infinity beside NaN is open in C
            local anySign = re ~= re or im ~= im or w.re ~= w.re
               or w.im ~= w.im
            -- exp loses the sign of an imaginary part -0.0 here (M7 in
            -- section 15 of the design)
            local lost = name == "exp" and im == 0 and re < 0
               and re >= -2.0^-54
            local open, part
            if OPEN[name] then open, part = OPEN[name](re, im) end
            for _, p in ipairs{"re", "im"} do
               if not (near(r[p], w[p], ulps,
                            anySign or lost and p == "im")
                       or open and p == part and r[p] ~= r[p]) then
                  bad = bad or ("%s of %s: %s, expected %s")
                     :format(name, text(V[k]), text(R[k]), text(ref[k]))
               end
            end
         end
         assert.is_nil(bad, bad)
      end
   end)

   it("give exact results where a script expects them", function()
      local function gives(name, z, re, im)
         local r = numlu.array({z}, Z)
         local x, y = parts(r[name](r)[1])
         assert.is_true(x == re and y == im,
                        ("%s of %s: (%a, %a)"):format(name, text(z), x, y))
      end
      gives("sqrt", -4, 0, 2)
      gives("log", -1, 0, pi)
      gives("log", cmplx(0, 1), 0, pi / 2)
      gives("log10", 1000, 3, 0)
      gives("exp", 0, 1, 0)
      gives("atan", 1, pi / 4, 0)
      gives("asin", 1, pi / 2, 0)
      gives("acos", -1, pi, 0)
      -- the roots of squares of whole numbers
      local X = numlu.seq(1, 20):expand(2)
      local Y = numlu.seq(-20, 20):expand(1)
      local W = Y:mul(cmplx(0, 1)):add(X)
      assert.array_equal(W, W:mul(W):sqrt())
      -- whole powers of 10
      local tens = {}
      for k = 0, 22 do tens[k + 1] = tonumber("1e" .. k) end
      assert.array_equal(numlu.seq(0, 22):astype("complex128"),
                         numlu.array(tens, Z):log10())
   end)

   it("take the side of a branch cut from the sign of a zero", function()
      -- {function, a point on the cut, the result for +0 in the other
      -- part}; for -0 the part that jumps has the other sign. The cut lies
      -- on the real axis, for atan and asinh on the imaginary one
      for _, c in ipairs{
         {"sqrt", -4, 0, 2, "im"},
         {"log", -1, 0, pi, "im"},
         {"log2", -2, 1, pi / math.log(2), "im"},
         {"log10", -10, 1, pi / math.log(10), "im"},
         {"angle", -3, pi, 0, "re"},
         {"asin", 2, pi / 2, 1.3169578969248167, "im"},
         {"asin", -2, -pi / 2, 1.3169578969248167, "im"},
         {"acos", 2, 0, -1.3169578969248167, "im"},
         {"acos", -2, pi, -1.3169578969248167, "im"},
         {"acosh", 0.5, 0, 1.0471975511965979, "im"},
         {"acosh", -2, 1.3169578969248167, pi, "im"},
         {"atanh", 2, 0.5493061443340548, pi / 2, "im"},
         {"atanh", -2, -0.5493061443340548, pi / 2, "im"},
         {"atan", 2, pi / 2, 0.5493061443340548, "re", "imaginary"},
         {"atan", -2, pi / 2, -0.5493061443340548, "re", "imaginary"},
         {"asinh", 2, 1.3169578969248167, pi / 2, "re", "imaginary"},
         {"asinh", -2, 1.3169578969248167, -pi / 2, "re", "imaginary"},
      } do
         local name, x, re, im, part, axis = table.unpack(c, 1, 6)
         for _, zero in ipairs{0.0, -0.0} do
            local z = axis and cmplx(zero, x) or cmplx(x, zero)
            local V = numlu.array{z}
            local r = {}
            r.re, r.im = parts(V[name](V)[1])
            local w = {re = re, im = im}
            if negative(zero) then w[part] = -w[part] end
            for _, p in ipairs{"re", "im"} do
               assert.is_true(math.abs(r[p] - w[p]) < 1e-15,
                              ("%s of %s: %s = %a"):format(name, text(z), p,
                                                           r[p]))
            end
         end
      end
      -- a converted real array lies on the side of +0
      local A = numlu.array{-1, -4}:astype("complex128")
      assert.equals(pi, A:log()[1]:imag())
      assert.equals(2.0, A:sqrt()[2]:imag())
   end)

   it("fit together", function()
      local V = numlu.array{cmplx(0.5, 0.25), cmplx(-1.5, 2), cmplx(1, -3),
                            cmplx(-0.75, -1.25)}
      local tol = {rtol = 1e-14}
      local i = cmplx(0, 1)
      assert.allclose(V, V:log():exp(), tol)
      assert.allclose(V, V:exp():log(), tol)
      assert.allclose(V, V:sqrt():pow(2), tol)
      for _, name in ipairs{"sin", "cos", "tan", "sinh", "cosh", "tanh"} do
         local inverse = "a" .. name
         assert.allclose(V, V[inverse](V)[name](V[inverse](V)), tol)
      end
      assert.allclose(V:mul(i):sinh(), V:sin():mul(i), tol)
      assert.allclose(V:mul(i):cosh(), V:cos(), tol)
      assert.allclose(V, V:mul(0):add(V:angle():mul(i)):exp():mul(V:abs()),
                      tol)
      assert.allclose(V:log():imag(), V:angle(), tol)
   end)
end)

describe("the complex pow", function()
   -- |r - w| relative to |w|, in units of 2^-52 (1 + |b ln a|): pow is
   -- exp(b ln a), so the rounding errors of b ln a count in full
   local function distance(r, w, a, b)
      local la, lb = numlu.array({a}, Z):log()[1], numlu.array({b}, Z)[1]
      local d = (r - w):abs() / w:abs()
      return d / (2.0^-52 * (1 + (la * lb):abs()))
   end

   it("gives the values of the reference", function()
      local A, B = readArray "base", readArray "exponent"
      local ref = read "power"
      local m, n = #A, #B
      assert.equals(m * n, ref.n)
      local R = A:expand(2):pow(B:expand(1))
      for j = 1, n do
         local P = A:pow(B[j])
         for i = 1, m do
            local w = ref[(j - 1) * m + i]
            local what = text(A[i]) .. " ^ " .. text(B[j])
            assert.is_true(distance(R(i, j), w, A[i], B[j]) <= 3, what)
            assert.is_true(distance(P[i], w, A[i], B[j]) <= 3,
                           what .. " (number)")
         end
      end
   end)

   it("is near the whole-number results, not always exact", function()
      local V = numlu.array{cmplx(-6, -6), cmplx(3, 4)}
      assert.allclose(V, V:pow(1), {rtol = 1e-15})
      assert.allclose(V, V:pow(numlu.array{{1}}:ravel()), {rtol = 1e-15})
      assert.allclose(V:mul(V):mul(V), V:pow(3), {rtol = 1e-14})
   end)

   it("computes the Lua numbers 2 and 0.5 as mul and sqrt", function()
      local V = numlu.array{cmplx(-6, -6), cmplx(3, 4), cmplx(0.3, -1.7),
                            cmplx(-1, 0)}
      for _, f in ipairs{numlu.pow, V.pow} do
         identical(V:mul(V), f(V, 2), "2")
         identical(V:mul(V), f(V, 2.0), "2.0")
         identical(V:sqrt(), f(V, 0.5), "0.5")
      end
      local function shown(R)
         return text(R[1]) .. text(R[2])
      end
      local O = numlu.zeros(2, Z)
      local E = numlu.zeros(2, Z)
      assert.equals(shown(E:sqrt()), shown(E:pow(0.5, {out = O})))
   end)

   it("gives NaN for 0, infinity and NaN to the power of 0",
      function()
         -- NumPy gives 1; not post-processed (#202)
         local V = numlu.array({0, cmplx(inf, 0), cmplx(nan, 0)}, Z)
         local zero = numlu.zeros(1, Z)
         for _, R in ipairs{V:pow(0), V:pow(cmplx(0, 0)), V:pow(zero)} do
            for k = 1, #V do
               local re, im = parts(R[k])
               assert.is_true(re ~= re and im ~= im, text(V[k]))
            end
         end
         local R = numlu.array{cmplx(-6, -6), cmplx(0, 1e300)}:pow(0)
         assert.array_equal(numlu.ones(2, Z), R)
         -- other powers of 0
         R = numlu.zeros(1, Z)
         assert.equals(cmplx(0, 0), R:pow(3)[1])
         assert.equals(inf, R:pow(-1)[1]:real())
      end)

   it("takes real and complex operands together", function()
      local K = numlu.seq(1, 5, I)
      local F = K:astype("float64")
      local M = numlu.array{true, true, true, true, true}
      local W = numlu.array{cmplx(0.5, 1), cmplx(-1, 2), cmplx(2, 0),
                            cmplx(0, -1), cmplx(1.5, 0.25)}
      local e = cmplx(0.5, -2)
      for _, A in ipairs{K, F, M} do
         local V = A:astype("complex128")
         local what = A.dtype .. " "
         identical(V:pow(W), A:pow(W), what .. "base")
         identical(W:pow(V), W:pow(A), what .. "exponent")
         identical(V:pow(e), A:pow(e), what .. "to a complex number")
         identical(numlu.pow(e, V), numlu.pow(e, A),
                   "a complex number to " .. A.dtype)
      end
      identical(W:pow(cmplx(3, 0)), W:pow(3), "a real number as exponent")
      identical(numlu.pow(cmplx(3, 0), W), numlu.pow(3, W),
                "a real number as base")
      -- the way to the complex root of a negative number
      local R = numlu.array{-8}:pow(cmplx(1 / 3, 0))
      assert.allclose(numlu.array{cmplx(1, math.sqrt(3))}, R,
                      {rtol = 1e-15})
   end)
end)

describe("the layout of complex arrays", function()
   -- 70 x 60 elements: more than four buffers of 1024, columns above and
   -- rows below the 64 elements from which a run needs no buffer
   local m, n = 70, 60
   local function values(factor, lo, hi)
      -- neighbours far apart, so that a swapped element shows
      local K = numlu.seq(0, m * n - 1, I):mul(factor):mod(m * n)
      return K:div(m * n):mul(hi - lo):add(lo):reshape(m, n)
   end
   local function complexValues(f, g, lo, hi)
      return values(g, lo, hi):mul(cmplx(0, 1)):add(values(f, lo, hi))
   end
   -- A's elements in other places of the memory, seen in the same order
   local function layouts(A)
      local rows = A:copy{order = "C"}
      local back = A:flip(1):copy():flip(1)
      local both = A:flip(1):flip(2):copy():flip(2):flip(1)
      local gaps = numlu.full({3 * m, 2 * n}, nan, Z)(
         {2, 3 * m, 3}, {1, 2 * n, 2})
      gaps:assign(A)
      local down = numlu.full({2 * m, n}, nan, Z)({2 * m, 2, -2}, ":")
      down:assign(A)
      return {rows = rows, back = back, both = both, gaps = gaps,
              down = down}
   end
   local A = complexValues(1009, 2003, -3.01, 3)
   local B = complexValues(1511, 811, -2.01, 2):flip(2):copy()

   it("does not change a digit of one array", function()
      local views = layouts(A)
      for _, name in ipairs(UNARY) do
         local f = numlu[name]
         local want = f(A)
         local dtype = {dtype = want.dtype}
         -- one contiguous run against element by element
         local line, wanted = A:reshape(m * n), want:reshape(m * n)
         for k = 1, m * n, 101 do
            identical(wanted({k, k}), f(line({k, k})),
                      name .. " of one element")
         end
         for what, V in pairs(views) do
            identical(want, f(V), name .. " " .. what)
         end
         identical(want, f(A:transpose()):transpose(),
                   name .. " transposed")
         identical(want, f(A:flip(1)):flip(1), name .. " flipped")
         -- into a view, and in place
         local O = numlu.zeros(m, 2 * n, dtype)(":", {2 * n, 2, -2})
         assert.is_true(rawequal(O, f(A, {out = O})))
         identical(want, O, name .. " into a view")
         want = want:astype("complex128")
         local C = A:copy()
         f(C, {out = C})
         identical(want, C, name .. " in place")
         C = A:copy()
         f(C:flip(2), {out = C})
         identical(want, C:flip(2), name .. " into its own memory")
      end
   end)

   it("does not change a digit of pow", function()
      local la, lb = layouts(A), layouts(B)
      local f = numlu.pow
      local want = f(A, B)
      for what, V in pairs(la) do
         identical(want, f(V, B), "first " .. what)
         identical(want, f(V, lb[what]), "both " .. what)
         identical(want, f(V, lb.rows), "mixed " .. what)
      end
      for what, V in pairs(lb) do
         identical(want, f(A, V), "second " .. what)
      end
      identical(want, f(A:transpose(), B:transpose()):transpose(),
                "transposed")
      local O = numlu.zeros(m, 2 * n, Z)(":", {2 * n, 2, -2})
      f(la.gaps, B, {out = O})
      identical(want, O, "into a view")
      local C = B:copy()
      f(A, C, {out = C})
      identical(want, C, "into the second")
      -- a number in every layout of the other operand
      local e = cmplx(0.7, -1.2)
      local P, Q = f(A, e), f(e, A)
      for what, V in pairs(la) do
         identical(P, f(V, e), "to a number, " .. what)
         identical(Q, f(e, V), "a number to " .. what)
      end
   end)

   it("lets a stretched array count as a full one", function()
      for _, e in ipairs{cmplx(0.3, 1), cmplx(2, 0), cmplx(0.5, 0),
                         cmplx(-1.7, 0.1)} do
         local full = numlu.full({m, n}, e, Z)
         local want = A:pow(full)
         identical(want, A:pow(numlu.array{{e}}), "one element")
         identical(want, A:pow(numlu.full({m, 1}, e, Z)), "a column")
         identical(want, A:pow(numlu.full({1, n}, e, Z)), "a row")
         identical(want, A:transpose():pow(numlu.array{{e}}):transpose(),
                   "one element, transposed")
         want = full:pow(A)
         identical(want, numlu.array{{e}}:pow(A), "one element in front")
         identical(want, numlu.pow(e, A), "a number in front")
      end
   end)

   it("may have no elements", function()
      local E = numlu.zeros(0, 3, Z)
      for _, name in ipairs(UNARY) do
         assert.same({0, 3}, E[name](E).shape)
      end
      assert.same({0, 3}, E:pow(numlu.ones(1, 3)).shape)
      assert.equals("complex128", E:pow(3).dtype)
   end)
end)

describe("complex64 arrays", function()
   it("are refused as a storage type", function()
      local S = numlu.ones(2, {dtype = "complex64"})
      for _, name in ipairs(UNARY) do
         local ok, msg = pcall(S[name], S)
         assert.is_false(ok, name)
         assert.is_not_nil(msg:find(
            "numlu." .. name .. ": complex64 is a storage type and does "
               .. "not compute; convert with A:astype(\"complex128\")", 1,
            true), msg)
      end
   end)
end)
