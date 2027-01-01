-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- vml_spec.lua - the real elementwise functions that oneMKL computes: exp,
-- log, log10, log2, the trigonometric and hyperbolic functions with their
-- inverses, atan2, hypot, erf, erfc, and pow with a general exponent (task
-- math-vml; API catalog sections 5 and 21, design sections 9 and 10, #32,
-- #68, #165, #200, #228, #232, #274), against the values in test/data/vml
-- (gen_reference.py), and bit for bit between the layouts of an array. The
-- block functions themselves are checked in test/c/test_backend_vml.c; the
-- rules that all elementwise functions share (operands, dtypes,
-- broadcasting, {out = A}) in process/elem_spec.lua.

require "nlspec"
local numlu = require "numlu"
local npy = require "npy"
require "numlu.testing"

local mt = rawget(numlu, "__array_mt")
local dataDir = debug.getinfo(1, "S").source:sub(2)
   :gsub("[^/\\]*$", "") .. "../data/vml/"
local cmplx = numlu.complex.cmplx
local inf, nan, pi = math.huge, numlu.nan, math.pi
local I = {dtype = "int64"}
local Z = {dtype = "complex128"}

local UNARY = {"exp", "log", "log10", "log2", "sin", "cos", "tan", "asin",
               "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh",
               "atanh", "erf", "erfc"}
local BINARY = {"pow", "hypot", "atan2"}

-- f() must raise exactly "<position><text>", the position being the line
-- of this file that called numlu
local function usage(text, f)
   local ok, msg = pcall(f)
   assert.is_false(ok, "expected an error")
   local p = msg:match("^[^\n]-vml_spec%.lua:%d+: ")
   assert.is_not_nil(p, msg)
   assert.equals(text, msg:sub(#p + 1))
end

-- a float as an integer: neighbours are 1 apart, -0.0 is 0
local function place(x)
   local n = string.unpack("<i8", string.pack("<d", x))
   return n < 0 and math.mininteger - n or n
end

-- r is a float, and w or one of its two neighbours; an infinity, a NaN and
-- a zero with its sign are exact
local function near(r, w)
   if math.type(r) ~= "float" then return false end
   if w ~= w or r ~= r then return w ~= w and r ~= r end
   if w == 0 or r == 0 or w - w ~= 0 or r - r ~= 0 then
      return r == w and 1 / r == 1 / w
         -- the smallest number beside a zero of its sign
         or r - r == 0 and math.abs(place(r) - place(w)) == 1
            and (r + w > 0) == (1 / (r + w) > 0)
   end
   return math.abs(place(r) - place(w)) <= 1
end

-- the elements of A are want(k), within one unit in the last place
local function allNear(A, want, what, arg)
   local bad
   for k = 1, #A do
      local w = want(k)
      if not near(A[k], w) then
         bad = ("%s of %s: %a, expected %a"):format(what, arg(k), A[k], w)
         break
      end
   end
   assert.is_nil(bad, bad)
end

-- A and B are the same bit for bit, any NaN equal to any other
local function identical(A, B, what)
   assert.equals("float64", A.dtype)
   assert.equals("float64", B.dtype)
   assert.same(A.shape, B.shape)
   local bad
   for k = 1, #A do
      local a, b = A[k], B[k]
      if not (a == b and (a ~= 0 or 1 / a == 1 / b) or a ~= a and b ~= b) then
         bad = ("%s: element %d is %a, expected %a"):format(what, k, b, a)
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

describe("the functions of oneMKL", function()
   it("are methods too, the same functions", function()
      for _, list in ipairs{UNARY, BINARY} do
         for _, name in ipairs(list) do
            assert.is_function(rawget(numlu, name), name)
            assert.equals(rawget(numlu, name), rawget(mt, name), name)
         end
      end
   end)

   it("of one array give the values of the reference", function()
      local X = readArray "x"
      for _, name in ipairs(UNARY) do
         local ref = read(name)
         local R = X[name](X)
         assert.equals("float64", R.dtype)
         assert.equals(#X, ref.n)
         allNear(R, function(k) return ref[k] end, name,
                 function(k) return X[k] end)
      end
   end)

   it("of two arrays give the values of the reference", function()
      local P = readArray "pair"
      local n = #P
      for _, name in ipairs(BINARY) do
         local ref = read(name)
         local R = numlu[name](P:expand(2), P:expand(1))
         assert.same({n, n}, R.shape)
         assert.equals(#R, ref.n)
         allNear(R, function(k) return ref[k] end, name, function(k)
            return P[(k - 1) % n + 1] .. ", " .. P[(k - 1) // n + 1]
         end)
      end
   end)

   it("give whole numbers exactly where the result is one", function()
      local K = numlu.seq(-1022, 1023)
      local P = numlu.pow(2, K)
      for k = 1, #K do assert.equals(2.0^K[k], P[k]) end
      assert.array_equal(K, P:log2())
      local tens = {}
      for k = 0, 22 do tens[k + 1] = tonumber("1e" .. k) end
      local T = numlu.array(tens)
      assert.array_equal(numlu.seq(0, 22), T:log10())
      assert.array_equal(T, numlu.pow(10, numlu.seq(0, 22)))
      -- Pythagorean triples
      local a, b, c = {}, {}, {}
      for p = 2, 20 do
         for q = 1, p - 1 do
            a[#a + 1], b[#b + 1], c[#c + 1] = p * p - q * q, 2 * p * q,
               p * p + q * q
         end
      end
      assert.array_equal(numlu.array(c),
                         numlu.hypot(numlu.array(a), numlu.array(b)))
      -- small bases and exponents
      local B, E = numlu.seq(-9, 9), numlu.seq(0, 13)
      local R = B:expand(2):pow(E:expand(1))
      for i = 1, #B do
         for j = 1, #E do assert.equals(B[i]^E[j], R(i, j)) end
      end
   end)

   it("give the angles of the axes and diagonals exactly", function()
      local X = numlu.array{0, 1, -1}
      assert.array_equal(numlu.array{0, pi / 2, -pi / 2}, X:asin())
      assert.array_equal(numlu.array{pi / 2, 0, pi}, X:acos())
      assert.array_equal(numlu.array{0, pi / 4, -pi / 4}, X:atan())
      -- Y comes first; the sign of a zero decides
      local Y = numlu.array{0.0, -0.0, 1, -1, 1, -1}
      X = numlu.array{-1, -1, 0, 0, 1, -1}
      assert.array_equal(numlu.array{pi, -pi, pi / 2, -pi / 2, pi / 4,
                                     -3 * pi / 4}, numlu.atan2(Y, X))
   end)

   it("give NaN or an infinity outside of the domain, no error", function()
      local X = numlu.array{-1, 0, 2, inf, -inf, nan}
      -- by NumPy: 0 stands for a finite number, "nan" for NaN
      for name, want in pairs{
         log = {"nan", -inf, 0, inf, "nan", "nan"},
         log2 = {"nan", -inf, 0, inf, "nan", "nan"},
         log10 = {"nan", -inf, 0, inf, "nan", "nan"},
         asin = {0, 0, "nan", "nan", "nan", "nan"},
         acosh = {"nan", "nan", 0, inf, "nan", "nan"},
         atanh = {-inf, 0, "nan", "nan", "nan", "nan"},
         sin = {0, 0, 0, "nan", "nan", "nan"},
      } do
         local R = X[name](X)
         for k = 1, #X do
            local r = R[k]
            assert.equals(want[k], r ~= r and "nan" or r - r == 0 and 0 or r,
                          name .. " of " .. X[k])
         end
      end
   end)
end)

describe("bool and int64", function()
   it("are computed in float64", function()
      local K = numlu.seq(-20, 20, I)
      local big = numlu.array({(1 << 53) + 1, math.maxinteger,
                               math.mininteger, 7}, I)
      local M = numlu.array{true, false, true}
      for _, A in ipairs{K, big, M} do
         local F = A:astype("int64"):astype("float64")
         for _, name in ipairs(UNARY) do
            identical(F[name](F), A[name](A), name .. " of " .. A.dtype)
         end
         for _, name in ipairs(BINARY) do
            local f, G = numlu[name], F:flip()
            local B = A:flip()
            local what = name .. " of " .. A.dtype
            identical(f(F, G), f(A, B), what)
            identical(f(F, G), f(A, G), what .. " and float64")
            identical(f(F, G), f(F, B), "float64 and " .. what)
            identical(f(F, 3.0), f(A, 3), what .. " and a number")
            identical(f(3.0, F), f(3, A), "a number and " .. what)
         end
      end
   end)
end)

describe("a Lua number", function()
   it("beside an array gives what an array full of it gives", function()
      local P = readArray "pair"
      for _, name in ipairs(BINARY) do
         local f = numlu[name]
         for k = 1, #P do
            local x = P[k]
            local X = numlu.full(#P, x)
            identical(f(X, P), f(x, P), name .. " with a number in front")
            if name ~= "pow" then
               identical(f(P, X), f(P, x), name .. " with a number behind")
            end
         end
      end
   end)

   it("as the exponent of pow gives the values of the reference",
      function()
         -- by a function of its own, so the last digit can differ from that
         -- of an exponent array; 2 and 0.5 are the shortcuts of math-arith
         local P, ref = readArray "pair", read "pow"
         local n = #P
         for j = 1, n do
            local e = P[j]
            if e ~= 2 and e ~= 0.5 then
               allNear(P:pow(e),
                       function(k) return ref[(j - 1) * n + k] end, "pow",
                       function(k) return P[k] .. ", " .. e end)
            end
         end
         for _, e in ipairs{3, -1, 0, 10} do   -- integers as floats
            identical(P:pow(e + 0.0), P:pow(e), "pow " .. e)
         end
         -- oneMKL's function for a number is wrong here: M6 of the known
         -- defects, design section 15
         local X = numlu.array{-inf, -0.0, 0.0, inf, -1}
         identical(numlu.array{0, inf, inf, 0, nan}, X:pow(-0.5), "-0.5")
         identical(numlu.array{inf, 0, 0, inf, nan}, X:pow(1.5), "1.5")
      end)
end)

describe("the layout of the arrays", function()
   -- 70 x 60 elements: more than four buffers of 1024, columns above and
   -- rows below the 64 elements from which a run needs no buffer
   local m, n = 70, 60
   local function values(lo, hi)
      -- neighbours far apart, so that a swapped element shows
      local K = numlu.seq(0, m * n - 1, I):mul(1009):mod(m * n)
      return K:div(m * n):mul(hi - lo):add(lo):reshape(m, n)
   end
   -- A's elements in other places of the memory, seen in the same order
   local function layouts(A)
      local rows = A:copy{order = "C"}
      local back = A:flip(1):copy():flip(1)
      local both = A:flip(1):flip(2):copy():flip(2):flip(1)
      local gaps = numlu.full(3 * m, 2 * n, nan)({2, 3 * m, 3}, {1, 2 * n, 2})
      gaps:assign(A)
      local down = numlu.full(2 * m, n, nan)({2 * m, 2, -2}, ":")
      down:assign(A)
      return {rows = rows, back = back, both = both, gaps = gaps,
              down = down}
   end
   local RANGE = {log = {0.01, 50}, log2 = {0.01, 50}, log10 = {0.01, 50},
                  asin = {-1, 1}, acos = {-1, 1}, acosh = {1, 50},
                  atanh = {-1, 1}}

   it("does not change a digit of one array", function()
      for _, name in ipairs(UNARY) do
         local A = values(table.unpack(RANGE[name] or {-6, 6}))
         local f = numlu[name]
         local want = f(A)
         -- one contiguous run against element by element
         for k = 1, m * n, 101 do
            identical(want:reshape(m * n)({k, k}),
                      f(A:reshape(m * n)({k, k})), name .. " of one element")
         end
         for what, V in pairs(layouts(A)) do
            assert.is_true(V:equal(A))
            identical(want, f(V), name .. " " .. what)
         end
         identical(want, f(A:transpose()):transpose(),
                   name .. " transposed")
         identical(want, f(A:flip(1)):flip(1), name .. " flipped")
         -- into a view, and in place
         local O = numlu.zeros(m, 2 * n)(":", {2 * n, 2, -2})
         assert.is_true(rawequal(O, f(A, {out = O})))
         identical(want, O, name .. " into a view")
         local C = A:copy()
         f(C, {out = C})
         identical(want, C, name .. " in place")
         C = A:copy()
         f(C:flip(2), {out = C})
         identical(want, C:flip(2), name .. " into its own memory")
      end
   end)

   it("does not change a digit of two arrays", function()
      local A, B = values(0.01, 9), values(-5, 5):flip(2):copy()
      local la, lb = layouts(A), layouts(B)
      for _, name in ipairs(BINARY) do
         local f = numlu[name]
         local want = f(A, B)
         for what, V in pairs(la) do
            identical(want, f(V, B), name .. " first " .. what)
            identical(want, f(V, lb[what]), name .. " both " .. what)
            identical(want, f(V, lb.rows), name .. " mixed " .. what)
         end
         for what, V in pairs(lb) do
            identical(want, f(A, V), name .. " second " .. what)
         end
         identical(want, f(A:flip(1), B:flip(1)):flip(1), name .. " flipped")
         identical(want, f(A:transpose(), B:transpose()):transpose(),
                   name .. " transposed")
         local O = numlu.zeros(m, 2 * n)(":", {2 * n, 2, -2})
         f(la.gaps, B, {out = O})
         identical(want, O, name .. " into a view")
         local C = B:copy()
         f(A, C, {out = C})
         identical(want, C, name .. " into the second")
      end
   end)

   it("lets a stretched array count as a full one", function()
      -- also as an exponent, where the numbers 2 and 0.5 have shortcuts
      local A = values(0.01, 9)
      local differ = 0
      for _, name in ipairs(BINARY) do
         local f = numlu[name]
         for _, e in ipairs{0.3, 2, 0.5, -1.7, 3} do
            local want = f(A, numlu.full(m, n, e))
            identical(want, f(A, numlu.array{{e}}), name .. " one element")
            identical(want, f(A, numlu.full(m, 1, e)), name .. " a column")
            identical(want, f(A, numlu.full(1, n, e)), name .. " a row")
            identical(want, f(A:transpose(), numlu.array{{e}}):transpose(),
                      name .. " one element, transposed")
            want = f(numlu.full(m, n, e), A)
            identical(want, f(numlu.array{{e}}, A), name .. " in front")
            if name == "pow" and (e == 2 or e == 0.5)
               and not f(A, e):equal(f(A, numlu.array{{e}})) then
               differ = differ + 1
            end
         end
      end
      -- the shortcuts belong to the Lua numbers 2 and 0.5: other digits here
      -- (for the other exponents only on the AVX-512 code path, so no test)
      assert.is_true(differ > 0)
      local row, col = values(-3, 3)({1, 1}, ":"), values(0.5, 4)(":", {2, 2})
      local Row, Col = numlu.zeros(m, n), numlu.zeros(m, n)
      Row:assign(row)
      Col:assign(col)
      for _, name in ipairs(BINARY) do
         identical(numlu[name](Col, Row), numlu[name](col, row),
                   name .. " of a column and a row")
      end
   end)

   it("may have no elements", function()
      local E = numlu.zeros(0, 3)
      for _, name in ipairs(UNARY) do
         local R = E[name](E)
         assert.same({0, 3}, R.shape)
         assert.equals("float64", R.dtype)
      end
      assert.same({0, 3}, E:hypot(numlu.ones(1, 3)).shape)
      assert.same({0, 3}, E:atan2(1).shape)
   end)
end)

describe("complex arrays", function()
   it("take all functions but erf, erfc, hypot and atan2", function()
      -- the values themselves: test_backend_vml.c, math-vml-complex
      local V = numlu.array{cmplx(0.5, 0.25), cmplx(-1.5, 2)}
      for _, name in ipairs(UNARY) do
         if not name:find "^erf" then
            assert.equals("complex128", V[name](V).dtype, name)
         end
      end
      assert.allclose(V, V:exp():log(), {rtol = 1e-14})
      assert.allclose(V, V:sinh():asinh():mul(numlu.array{1, -1})
                         :add(numlu.array{0, cmplx(0, pi)}), {rtol = 1e-14})
      -- the way to a complex result for a real array
      local R = numlu.array{-1}:astype("complex128"):log()
      assert.allclose(numlu.array{cmplx(0, pi)}, R)
   end)
end)

describe("what they do not take", function()
   it("a Lua number alone", function()
      local text = "numlu.%s: the argument is a Lua number; use %s"
      for _, name in ipairs{"exp", "log", "sin", "cos", "tan", "asin", "acos",
                            "atan"} do
         assert.is_function(math[name])
         usage(text:format(name, "math." .. name .. "(x)"),
               function() return numlu[name](0.5) end)
      end
      usage(text:format("log2", "math.log(x, 2)"),
            function() return numlu.log2(0.5) end)
      usage(text:format("log10", "math.log(x, 10)"),
            function() return numlu.log10(0.5) end)
      -- Lua has no function for the others
      for _, name in ipairs{"sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
                            "erf", "erfc"} do
         assert.is_nil(math[name])
         usage("bad argument #1 to '?' (numlu.array expected, got number)",
               function() local r = numlu[name](0.5) return r end)
      end
      for _, name in ipairs{"hypot", "atan2"} do
         usage("numlu." .. name .. ": A and B are both Lua values; at least "
                  .. "one must be an array",
               function() return numlu[name](3, 4) end)
      end
   end)

   it("the second arguments of math.atan and math.log", function()
      local A = numlu.ones(2)
      usage("bad argument #2 to 'atan' (options table expected, got "
               .. "numlu.array)",
            function() local r = numlu.atan(A, A) return r end)
      usage("bad argument #2 to 'log' (options table expected, got number)",
            function() local r = numlu.log(A, 10) return r end)
   end)

   it("complex values in erf, erfc, hypot and atan2", function()
      local V = numlu.zeros(2, Z)
      local tail = ": is not defined for complex values; A:real() and "
         .. "A:abs() give real ones"
      for _, name in ipairs{"erf", "erfc"} do
         usage("numlu." .. name .. tail, function() return V[name](V) end)
      end
      for _, name in ipairs{"hypot", "atan2"} do
         usage("numlu." .. name .. tail, function() return V[name](V, 1) end)
         usage("numlu." .. name .. tail,
               function() return numlu[name](numlu.ones(2), cmplx(1, 0)) end)
      end
   end)

   it("storage types", function()
      for _, dtype in ipairs{"int8", "uint8", "int16", "uint16", "int32",
                             "uint32", "float32"} do
         local S = numlu.ones(2, {dtype = dtype})
         local text = (": %s is a storage type and does not compute; convert "
            .. "with A:astype(\"float64\")"):format(dtype)
         for _, name in ipairs(UNARY) do
            usage("numlu." .. name .. text, function() return S[name](S) end)
         end
         for _, name in ipairs(BINARY) do
            usage("numlu." .. name .. text,
                  function() return S[name](S, 1) end)
         end
      end
   end)
end)
