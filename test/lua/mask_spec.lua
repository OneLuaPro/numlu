-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- mask_spec.lua - the functions that make and use bool arrays: eq, ne, lt,
-- le, gt, ge, the logical functions, isnan, isinf, isfinite and where (task
-- math-compare; API catalog sections 5 and 21, design sections 7, 9 and 11,
-- #26, #43, #115, #138, #152, #173, #179, #182, #276) against NumPy's
-- results in test/data/mask (gen_reference.py) and against Lua's own
-- operators, which compare integers and floats exactly. The kernels
-- themselves are checked in test/c/test_core_math.c; the rules that all
-- elementwise functions share (operands, dtypes, broadcasting, {out = A})
-- in process/elem_spec.lua. where goes through these rules on its own path,
-- so it is checked here as well.

require "nlspec"
local numlu = require "numlu"
local npy = require "npy"
require "numlu.testing"

local mt = rawget(numlu, "__array_mt")
local dataDir = debug.getinfo(1, "S").source:sub(2)
   :gsub("[^/\\]*$", "") .. "../data/mask/"
local cmplx = numlu.complex.cmplx
local cmt = numlu.complex
local inf, nan = math.huge, numlu.nan
local minint, maxint = math.mininteger, math.maxinteger
local I = {dtype = "int64"}
local Z = {dtype = "complex128"}
local ALL = {"bool", "int8", "uint8", "int16", "uint16", "int32", "uint32",
             "int64", "float32", "float64", "complex64", "complex128"}
local RANGE = {
   int8 = {-128, 127}, uint8 = {0, 255}, int16 = {-32768, 32767},
   uint16 = {0, 65535}, int32 = {-2147483648, 2147483647},
   uint32 = {0, 4294967295},
}

local OPS = {
   eq = function(a, b) return a == b end,
   ne = function(a, b) return a ~= b end,
   lt = function(a, b) return a < b end,
   le = function(a, b) return a <= b end,
   gt = function(a, b) return a > b end,
   ge = function(a, b) return a >= b end,
}
local LOGIC = {
   logical_and = function(a, b) return a and b end,
   logical_or = function(a, b) return a or b end,
   logical_xor = function(a, b) return a ~= b end,
}
local TESTS = {
   isnan = function(x) return x ~= x end,
   isinf = function(x) return x == inf or x == -inf end,
   isfinite = function(x) return x == x and x ~= inf and x ~= -inf end,
}

-- f() must raise exactly "<position><text>", the position being the line
-- of this file that called numlu
local function usage(text, f)
   local ok, msg = pcall(f)
   assert.is_false(ok, "expected an error")
   local p = msg:match("^[^\n]-mask_spec%.lua:%d+: ")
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
   return (math.type(v) or type(v)) .. " " .. tostring(v)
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

local function isBool(R, want, what)
   assert.equals("bool", R.dtype)
   same(R, want, what)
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

-- R holds the reference file name, element by element in column order
local function reference(name, R)
   local ref = read(name)
   assert.equals(ref.dtype, R.dtype)
   assert.equals(ref.n, #R)
   same(R, function(k) return ref[k] end, name)
end

describe("comparisons, logical functions, tests and where", function()
   it("are functions, and all but where are methods too", function()
      for _, list in ipairs{OPS, LOGIC, TESTS, {logical_not = true}} do
         for name in pairs(list) do
            assert.is_function(rawget(numlu, name), name)
            assert.equals(rawget(numlu, name), rawget(mt, name), name)
         end
      end
      assert.is_function(rawget(numlu, "where"))
      assert.is_nil(rawget(mt, "where"))
   end)

   it("give NumPy's results", function()
      local F, K, V = readArray "float", readArray "int",
         readArray "complex"
      for name in pairs(OPS) do
         local f = numlu[name]
         reference("float_" .. name, f(F:expand(2), F:expand(1)))
         reference("int_" .. name, f(K:expand(2), K:expand(1)))
         reference("mixed_" .. name, f(K:expand(2), F:expand(1)))
      end
      reference("complex_eq", V:expand(2):eq(V:expand(1)))
      reference("complex_ne", V:expand(2):ne(V:expand(1)))
      for name in pairs(TESTS) do
         reference("float_" .. name, F[name](F))
         reference("complex_" .. name, V[name](V))
      end
      local X = F:expand(2)
      reference("where", numlu.where(X:gt(0), X, K:expand(1)))
   end)

   it("round a number to float32 like NumPy", function()
      local S, c = readArray "single", read "scalars"
      assert.equals("float32", S.dtype)
      for name in pairs(OPS) do
         local R = numlu.zeros(#S, c.n, {dtype = "bool"})
         for j = 1, c.n do
            S[name](S, c[j], {out = R(":", j)})
         end
         reference("single_" .. name, R)
      end
   end)
end)

local TURNED = {eq = "eq", ne = "ne", lt = "gt", le = "ge", gt = "lt",
                ge = "le"}

describe("comparisons", function()
   it("of float32 with a Lua integer round it once, not through float64",
      function()
         local n = (1 << 60) + (1 << 36) + 1
         local F = numlu.array({2.0^60, 2.0^60 + 2.0^37},
                               {dtype = "float32"})
         isBool(F:eq(n), function(k) return k == 2 end, "eq")
         isBool(numlu.lt(n, F), function() return false end, "lt")
         isBool(numlu.gt(n, F), function(k) return k == 1 end, "gt")
      end)

   it("of int64 are exact, with a float they are made in float64",
      function()
         local big = 1 << 53
         local K = numlu.array({big, big + 1, maxint, minint}, I)
         isBool(K:eq(big + 1), function(k) return k == 2 end, "eq")
         isBool(K:gt(big), function(k) return k == 2 or k == 3 end, "gt")
         isBool(K:eq(2.0^53), function(k) return k <= 2 end, "eq float")
         isBool(K:eq(2.0^63), function(k) return k == 3 end, "eq 2^63")
      end)

   it("of integer storage types with a number are exact, as in Lua",
      function()
         local values = {0, 1, 2.0, 2.5, -1, -0.0, 127, 128, 255, 256, 300,
                         -128, -129, 65535.0, 65535.5, 2147483647,
                         2147483648, -2147483649, 4294967295, 4294967296,
                         4294967295.5, (1 << 53) + 1, maxint, minint, 2.0^63,
                         1e300, inf, -inf, nan}
         for dtype, r in pairs(RANGE) do
            local A = numlu.array({r[1], r[1] + 1, 1, 2, r[2] - 1, r[2]},
                                  {dtype = dtype})
            for name, op in pairs(OPS) do
               for _, x in ipairs(values) do
                  local what = ("%s %s %s"):format(dtype, name, x)
                  isBool(A[name](A, x),
                         function(k) return op(A[k], x) end, what)
                  isBool(numlu[name](x, A),
                         function(k) return op(x, A[k]) end,
                         what .. " turned")
               end
            end
         end
         local U = numlu.array({10, 255}, {dtype = "uint8"})
         assert.array_equal(numlu.array{false, false}, U:gt(300))
         assert.array_equal(numlu.array{false, false}, U:eq(2.5))
      end)

   it("of float32 with a number on the left turn round", function()
      local S, c = readArray "single", read "scalars"
      for name, other in pairs(TURNED) do
         for j = 1, c.n do
            assert.array_equal(S[other](S, c[j]), numlu[name](c[j], S))
         end
      end
      -- an integer is rounded once, not through float64
      local x = (1 << 54) + (1 << 30) + 1
      local F = numlu.array({x}, {dtype = "float32"})
      assert.is_true(F:eq(x)[1])
      assert.is_false(F:eq(x + 0.0)[1])
   end)

   it("with a complex value", function()
      local A = numlu.array{1, 2}
      local yes, no = numlu.array{false, true}, numlu.array{false, false}
      for _, dtype in ipairs{"uint8", "int32", "int64", "float32",
                             "float64", "complex64", "complex128"} do
         local X = A:astype(dtype)
         assert.array_equal(yes, X:eq(cmplx(2, 0)))
         assert.array_equal(yes, numlu.eq(cmplx(2, -0.0), X))
         for _, v in ipairs{cmplx(2, 1), cmplx(2, nan), cmplx(nan, 0),
                            cmplx(2, -inf)} do
            assert.array_equal(no, X:eq(v))
            assert.array_equal(no:logical_not(), X:ne(v))
            assert.array_equal(no:logical_not(), numlu.ne(v, X))
         end
      end
      -- rounded to single precision first, both parts
      local F = numlu.array({0.1}, {dtype = "float32"})
      local C = F:astype("complex64")
      assert.is_true(F:eq(cmplx(0.1, 1e-60))[1])
      assert.is_true(C:eq(cmplx(0.1, 1e-60))[1])
      assert.is_true(C:eq(0.1)[1])
      assert.is_false(C:ne(0.1)[1])
      assert.is_false(F:astype("float64"):eq(0.1)[1])
      assert.is_false(F:eq(cmplx(0.1, 1e-30))[1])
   end)

   it("of storage types among themselves: eq and ne of one dtype",
      function()
         for _, dtype in ipairs(ALL) do
            local A = numlu.array{true, false, true}
            if dtype ~= "bool" then
               A = numlu.array({1, 2, 3}, {dtype = dtype})
            end
            local C = A:flip(1)
            isBool(A:eq(C), function(k) return A[k] == C[k] end, dtype)
            isBool(A:ne(C), function(k) return A[k] ~= C[k] end, dtype)
         end
         local S, U = numlu.ones(2, {dtype = "int16"}),
            numlu.ones(2, {dtype = "uint8"})
         usage("numlu.eq: dtypes int16 and float64 cannot be combined: a "
                  .. "storage type meets only its own dtype; convert int16 "
                  .. "with A:astype(\"float64\")",
               function() return S:eq(numlu.ones(2)) end)
         assert.is_false(pcall(numlu.eq, S, U))
         for _, name in ipairs{"lt", "le", "gt", "ge"} do
            usage("numlu." .. name .. ": int16 is a storage type and is "
                     .. "ordered only against a Lua number; convert both "
                     .. "arrays with A:astype(\"int64\")",
                  function() return S[name](S, S) end)
            usage("numlu." .. name .. ": dtypes int16 and uint8 cannot be "
                     .. "combined: a storage type meets only its own dtype; "
                     .. "convert both with A:astype(\"int64\")",
                  function() return S[name](S, U) end)
         end
      end)

   it("do not order complex values", function()
      local V = numlu.array{cmplx(1, 2)}
      for _, name in ipairs{"lt", "le", "gt", "ge"} do
         local text = "numlu." .. name .. ": is not defined for complex "
            .. "values; A:real() and A:abs() give real ones"
         for _, dtype in ipairs{"complex64", "complex128"} do
            local X = V:astype(dtype)
            usage(text, function() return X[name](X, 1) end)
            usage(text, function() return X[name](X, X) end)
         end
         for _, dtype in ipairs{"uint8", "float32", "float64"} do
            local X = numlu.ones(1, {dtype = dtype})
            usage(text, function() return X[name](X, V[1]) end)
            usage(text, function() return numlu[name](V[1], X) end)
         end
      end
   end)

   it("take no Boolean, and storage types still do not compute", function()
      local M = numlu.array{true}
      usage("bad argument #1 to 'eq' (numlu.array, number or complex value "
               .. "expected, got boolean)",
            function() return M:eq(true) end)
      local U = numlu.ones(1, {dtype = "uint8"})
      for _, name in ipairs{"add", "minimum", "pow"} do
         usage("numlu." .. name .. ": uint8 is a storage type and does not "
                  .. "compute; convert with A:astype(\"float64\")",
               function() return U[name](U, 1) end)
      end
   end)

   it("work in every layout, into {out = A} and in place", function()
      local m, n = 70, 60                        -- more than a piece
      local A = numlu.seq(1, m * n, I):mod(251):reshape(m, n)
      for _, dtype in ipairs{"uint8", "int64", "float32", "float64"} do
         local X = A:astype(dtype):transpose():flip(1)
         local function want(k) return X[k] < 100 end
         isBool(X:lt(100), want, dtype)
         isBool(numlu.gt(100, X), want, dtype)
         local O = numlu.zeros(2 * n, m, {dtype = "bool"})(
            {2 * n, 2, -2}, ":")
         assert.is_true(rawequal(O, X:lt(100, {out = O})))
         isBool(O, want, dtype .. " into a view")
         local K = numlu.zeros(n, m, I)
         X:lt(100, {out = K})
         same(K, function(k) return want(k) and 1 or 0 end,
              dtype .. " into int64")
         usage("numlu.lt: option 'out' is an array of dtype int8, which "
                  .. "does not take the bool result: a storage type meets "
                  .. "only its own dtype",
               function()
                  return X:lt(100, {out = numlu.zeros(n, m,
                                                      {dtype = "int8"})})
               end)
      end
      local C = A:copy()
      C:lt(100, {out = C})
      same(C, function(k) return A[k] < 100 and 1 or 0 end, "in place")
      assert.same({0, 3}, numlu.zeros(0, 3, {dtype = "int8"}):eq(1).shape)
      usage("numlu.eq: option 'out' has shape 2, the result has shape 3",
            function()
               return numlu.ones(3, {dtype = "int8"}):eq(1,
                  {out = numlu.zeros(2, {dtype = "bool"})})
            end)
   end)
end)

describe("the logical functions", function()
   local A = numlu.array{true, true, false, false}
   local C = numlu.array{true, false, true, false}

   it("follow the truth table, with arrays and Booleans", function()
      for name, op in pairs(LOGIC) do
         isBool(numlu[name](A, C), function(k) return op(A[k], C[k]) end,
                name)
         for _, b in ipairs{true, false} do
            isBool(A[name](A, b), function(k) return op(A[k], b) end, name)
            isBool(numlu[name](b, A), function(k) return op(b, A[k]) end,
                   name)
         end
      end
      isBool(A:logical_not(), function(k) return not A[k] end, "not")
   end)

   it("broadcast and work in place", function()
      local R = A:expand(2):logical_and(C:expand(1))
      assert.same({4, 4}, R.shape)
      for i = 1, 4 do
         for j = 1, 4 do
            assert.equals(A[i] and C[j], R(i, j))
         end
      end
      local X = A:copy()
      X:logical_not{out = X}
      X:logical_or(C({4, 1, -1}), {out = X})
      isBool(X, function(k) return not A[k] or C[5 - k] end, "in place")
   end)

   it("take nothing but bool", function()
      local text = ": needs bool operands, got %s; A:ne(0) gives a bool "
         .. "array"
      for name in pairs(LOGIC) do
         usage("numlu." .. name .. text:format("float64"),
               function() return numlu[name](numlu.ones(4), true) end)
         usage("numlu." .. name .. text:format("uint8"), function()
            return numlu[name](A, numlu.ones(4, {dtype = "uint8"})) end)
         usage("numlu." .. name .. text:format("int64"),
               function() return numlu[name](A, 1) end)
         usage("numlu." .. name .. ": A and B are both Lua values; at least "
                  .. "one must be an array",
               function() return numlu[name](true, false) end)
      end
      usage("bad argument #2 to 'logical_or' (numlu.array or boolean "
               .. "expected, got nil)",
            function() return numlu.logical_or(A, nil) end)
      usage("numlu.logical_not" .. text:format("int64"),
            function() return numlu.ones(2, I):logical_not() end)
      usage("bad argument #1 to 'logical_not' (numlu.array expected, got "
               .. "boolean)", function() return numlu.logical_not(true) end)
   end)
end)

describe("isnan, isinf and isfinite", function()
   it("take every dtype", function()
      for name, test in pairs(TESTS) do
         for _, dtype in ipairs(ALL) do
            local t = {1, 0, 2}
            if dtype == "bool" then
               t = {true, false, true}
            elseif dtype:find("^float") then
               t = {1, nan, inf, -inf, 3e38, 0}
            elseif dtype:find("^complex") then
               t = {cmplx(1, 1), cmplx(nan, 0), cmplx(0, nan),
                    cmplx(inf, 0), cmplx(1, -inf), cmplx(nan, inf)}
            end
            local A = numlu.array(t, {dtype = dtype})
            local function want(k)
               local x = t[k]
               if dtype:find("^complex") then
                  local re, im = test(x:real()), test(x:imag())
                  if name == "isfinite" then return re and im end
                  return re or im
               end
               return test(type(x) == "boolean" and 0 or x)
            end
            isBool(A[name](A), want, name .. " " .. dtype)
            local n = #A
            isBool(A({n, 1, -1})[name](A({n, 1, -1})),
                   function(k) return want(n + 1 - k) end, name)
         end
      end
   end)

   it("give a Boolean for a Lua number or a complex value", function()
      for name, test in pairs(TESTS) do
         for _, x in ipairs{0, maxint, 1.5, 0 / 0, nan, inf, -inf} do
            assert.equals(test(x), numlu[name](x))
         end
      end
      assert.is_true(numlu.isnan(cmplx(1, nan)))
      assert.is_false(numlu.isnan(cmplx(1, inf)))
      assert.is_true(numlu.isinf(cmplx(-inf, nan)))
      assert.is_false(numlu.isfinite(cmplx(1, inf)))
      assert.is_true(numlu.isfinite(cmplx(1, 2)))
   end)

   it("write into {out = A}", function()
      local A = numlu.array{1, nan, 3}
      local O = numlu.zeros(3)
      assert.is_true(rawequal(O, A:isnan{out = O}))
      assert.array_equal(numlu.array{0, 1, 0}, O)
      A:isnan{out = A}
      assert.array_equal(numlu.array{0, 1, 0}, A)
   end)

   it("take nothing else", function()
      usage("numlu.isnan: the argument is a Lua value, for which the result "
               .. "is a Boolean; a second argument goes only with an array",
            function() return numlu.isnan(1, {}) end)
      for _, v in ipairs{true, "1", print} do
         usage("bad argument #1 to 'isinf' (numlu.array, number or complex "
                  .. "value expected, got " .. type(v) .. ")",
               function() return numlu.isinf(v) end)
      end
      usage("bad argument #1 to 'isfinite' (numlu.array expected, got a "
               .. "plain table; use numlu.array{...})",
            function() return numlu.isfinite{1, 2} end)
      usage("numlu.isnan: unknown option 'axis' (allowed: out)",
            function() return numlu.isnan(numlu.ones(1), {axis = 1}) end)
   end)
end)

describe("where", function()
   local M = numlu.array{true, false, true, false}
   local KIND = {bool = 0, int64 = 1, float64 = 2, complex128 = 3}
   local DTYPE = {[0] = "bool", "int64", "float64", "complex128"}

   -- four elements of a dtype; what numlu reads back
   local function sample(dtype, second)
      if dtype == "bool" then
         return second and numlu.array{true, true, false, false}
            or numlu.array{false, true, true, false}
      elseif dtype:find("^complex") then
         return numlu.array(second and {cmplx(1, 2), 3, cmplx(0, 4), 5}
                               or {6, cmplx(7, -0.0), cmplx(8, 9), 10},
                            {dtype = dtype})
      end
      return numlu.array(second and {1, 2, 3, 4} or {5, 6, 7, 8},
                         {dtype = dtype})
   end

   -- v as an element of dtype
   local function as(v, dtype)
      if dtype == "bool" then return v end
      if type(v) == "boolean" then v = v and 1 or 0 end
      if dtype == "float64" then return v + 0.0 end
      if dtype == "complex128" and type(v) == "number" then
         return cmplx(v, 0)
      end
      return v
   end

   it("chooses between arrays of every pair of dtypes", function()
      local computed = 0
      for _, dx in ipairs(ALL) do
         for _, dy in ipairs(ALL) do
            local X, Y = sample(dx), sample(dy, true)
            if dx == dy or KIND[dx] and KIND[dy] then
               local want = dx == dy and dx
                  or DTYPE[math.max(KIND[dx], KIND[dy])]
               local R = numlu.where(M, X, Y)
               assert.equals(want, R.dtype)
               same(R, function(k)
                  local v = M[k] and X[k] or not M[k] and Y[k]
                  return KIND[want] and as(v, want) or v
               end, dx .. " " .. dy)
               computed = computed + 1
            else
               local ok, msg = pcall(numlu.where, M, X, Y)
               assert.is_false(ok)
               assert.matches("numlu.where: dtypes " .. dx .. " and " .. dy
                                 .. " cannot be combined: a storage type "
                                 .. "meets only its own dtype", msg, 1, true)
            end
         end
      end
      assert.equals(16 + 8, computed)
   end)

   it("takes weak numbers beside an array, on both sides", function()
      -- {value, dtype of the result by the dtype of the array}
      local cases = {
         {3, {bool = "int64", int64 = "int64", float64 = "float64",
              complex128 = "complex128", uint8 = "uint8", int32 = "int32",
              float32 = "float32", complex64 = "complex64"}},
         {2.5, {bool = "float64", int64 = "float64", float64 = "float64",
                complex128 = "complex128", float32 = "float32",
                complex64 = "complex64"}},
         {cmplx(1, 2), {bool = "complex128", int64 = "complex128",
                        float64 = "complex128", complex128 = "complex128",
                        complex64 = "complex64"}},
         {true, {bool = "bool"}},
      }
      for _, case in ipairs(cases) do
         local v, row = table.unpack(case)
         for dtype, want in pairs(row) do
            local X = sample(dtype)
            local R, T = numlu.where(M, X, v), numlu.where(M, v, X)
            assert.equals(want, R.dtype)
            assert.equals(want, T.dtype)
            -- the same as with an array filled with the value
            local V = numlu.full(4, v, {dtype = want})
            local XX = X.dtype == want and X or X:astype(want)
            assert.array_equal(numlu.where(M, XX, V), R)
            assert.array_equal(numlu.where(M, V, XX), T)
            assert.is_true(R[2] == V[2] and T[1] == V[1]
                              and R[1] == XX[1] and T[2] == XX[2])
         end
      end
      -- every digit, and float32 rounded
      local K = numlu.array({1, 2, 3, 4}, I)
      assert.equals(maxint, numlu.where(M, K, maxint)[2])
      assert.equals(string.unpack("f", string.pack("f", 0.1)),
                    numlu.where(M, numlu.ones(4, {dtype = "float32"}),
                                0.1)[2])
   end)

   it("of two Lua values follows the kinds", function()
      for _, c in ipairs{
         {1, 0, "int64"}, {maxint, 0, "int64"}, {1, 0.5, "float64"},
         {1.5, 2, "float64"}, {nan, 0, "float64"}, {true, false, "bool"},
         {cmplx(1, 2), 3, "complex128"}, {0.5, cmplx(0, 1), "complex128"},
      } do
         local R = numlu.where(M, c[1], c[2])
         assert.equals(c[3], R.dtype)
         same(R, function(k)
            if M[k] then return as(c[1], c[3]) end
            return as(c[2], c[3])
         end, c[3])
      end
   end)

   it("keeps what it does not choose out of the result", function()
      local A = numlu.array{4, -1, nan, -0.0}
      same(numlu.where(A:isnan(), 0, A),
           function(k) return ({4.0, -1.0, 0.0, -0.0})[k] end, "nan")
      same(numlu.where(A:ge(0), A:sqrt(), -1),
           function(k) return ({2.0, -1.0, -1.0, -0.0})[k] end, "sqrt")
   end)

   it("broadcasts the three", function()
      local m = numlu.array{{true}, {false}}
      local x, y = numlu.array{{1, 2, 3}}, numlu.array{{10}, {20}}
      local R = numlu.where(m, x, y)
      assert.array_equal(numlu.array{{1, 2, 3}, {20, 20, 20}}, R)
      assert.array_equal(numlu.array{{10, 10, 10}, {1, 2, 3}},
                         numlu.where(m, y, x))
      assert.array_equal(numlu.array{{1, 2, 3}, {0, 0, 0}},
                         numlu.where(m, x, 0))
      assert.same({2, 1}, numlu.where(m, 1, 0).shape)
      assert.same({0, 3}, numlu.where(numlu.zeros(0, 1, {dtype = "bool"}),
                                      x, 1).shape)
      usage("numlu.where: shapes 2x1 and 3x1 not broadcastable",
            function() return numlu.where(m, x, numlu.ones(3, 1)) end)
      usage("numlu.where: shapes 2x3 and 1x2 not broadcastable", function()
         return numlu.where(m, numlu.ones(2, 3), numlu.ones(1, 2)) end)
      usage("numlu.where: ndim 2 and 1 differ; use v:expand(1) for a row or "
               .. "v:expand(2) for a column",
            function() return numlu.where(m, numlu.ones(2), 0) end)
   end)

   it("computes in every layout, into {out = A} and in place", function()
      local m, n = 70, 60                        -- more than a piece
      local X = numlu.linspace(-9, 9, m * n):reshape(m, n)
      local Y = numlu.seq(1, m * n, I):reshape(n, m):transpose():flip(1)
      local P = numlu.seq(1, m * n, I):mod(3):eq(0):reshape(m, n):flip(2)
      local function want(k) return P[k] and X[k] or Y[k] + 0.0 end
      same(numlu.where(P, X, Y), want, "where")
      local O = numlu.zeros(m, 2 * n)(":", {2 * n, 2, -2})
      assert.is_true(rawequal(O, numlu.where(P, X, Y, {out = O})))
      same(O, want, "into a view")
      local C = numlu.zeros(m, n, Z)
      numlu.where(P, X, Y, {out = C})
      same(C:real(), want, "into complex128")
      C = X:copy()
      numlu.where(P, C, Y, {out = C})
      same(C, want, "into X")
      C = Y:astype("float64")
      numlu.where(P, X, C, {out = C})
      same(C, want, "into Y")
      C = X:copy()
      numlu.where(P, C:flip(1):flip(2), 0, {out = C})
      same(C, function(k) return P[k] and X[#X + 1 - k] or 0.0 end,
           "into its own memory")
      C = P:copy()
      numlu.where(C, false, true, {out = C})
      same(C, function(k) return not P[k] end, "into the mask")
      -- a storage type stays itself
      local U = numlu.full(m, n, 7, {dtype = "uint8"})
      numlu.where(P, U, 255, {out = U})
      same(U, function(k) return P[k] and 7 or 255 end, "uint8")
      usage("numlu.where: option 'out' is an array of dtype float64, which "
               .. "does not take the uint8 result",
            function() return numlu.where(P, U, 0, {out = X}) end)
      usage("numlu.where: option 'out' has shape 2, the result has shape 4",
            function()
               return numlu.where(M, 1, 0, {out = numlu.zeros(2)})
            end)
   end)

   it("holds nothing after the call", function()
      local X, Y, O = numlu.ones(4), numlu.zeros(4, I), numlu.zeros(4)
      local P = M:copy()
      collectgarbage()
      local base = numlu.memstats().live_buffers
      numlu.where(P, X, Y, {out = O})
      assert.is_false(pcall(numlu.where, P, X, numlu.ones(3)))
      assert.is_false(pcall(numlu.where, P, X, Y, {out = Y}))
      collectgarbage()
      assert.equals(base, numlu.memstats().live_buffers)
      for _, A in ipairs{X, Y, O, P} do assert.is_true(A:free()) end
   end)

   it("says what it does not take", function()
      local X = numlu.ones(4)
      local U = numlu.ones(4, {dtype = "uint8"})
      local F = numlu.ones(4, {dtype = "float32"})
      usage("numlu.where: the mask M has dtype float64, it must be bool; "
               .. "M:ne(0) gives a bool array",
            function() return numlu.where(X, 1, 0) end)
      usage("bad argument #1 to 'where' (numlu.array expected, got boolean)",
            function() return numlu.where(true, X, 0) end)
      local three = "numlu.where: needs three arguments: the mask M, and X "
         .. "and Y to choose from"
      usage(three, function() return numlu.where(M) end)
      usage(three, function() return numlu.where(M, X) end)
      usage(three, function() return numlu.where(M, nil, X) end)
      usage("bad argument #3 to 'where' (numlu.array, number, complex value "
               .. "or boolean expected, got string)",
            function() return numlu.where(M, X, "0") end)
      usage("numlu.where: Y is 300, outside the range of uint8",
            function() return numlu.where(M, U, 300) end)
      usage("numlu.where: X is -1, outside the range of uint8",
            function() return numlu.where(M, -1, U) end)
      usage("numlu.where: Y is a Lua float, which the storage type uint8 of "
               .. "X does not take; convert with X:astype(\"float64\")",
            function() return numlu.where(M, U, 0.0) end)
      usage("numlu.where: X is a complex value, which the storage type "
               .. "float32 of Y does not take; convert with "
               .. "Y:astype(\"complex128\")",
            function() return numlu.where(M, cmplx(1, 1), F) end)
      local mixed = "numlu.where: %s is a Boolean and %s is not; a Boolean "
         .. "goes only with a Boolean or a bool array"
      usage(mixed:format("Y", "X"),
            function() return numlu.where(M, X, true) end)
      usage(mixed:format("X", "Y"),
            function() return numlu.where(M, false, 0) end)
      usage("numlu.where: unknown option 'axis' (allowed: out)",
            function() return numlu.where(M, X, 0, {axis = 1}) end)
   end)
end)
