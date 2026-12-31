-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- compare_spec.lua - equal, allclose, isclose (task api-compare; API
-- catalog section 6, design sections 7, 9 and 11, #115, #138, #151,
-- #152, #179, #196, #242, #260), against NumPy's results in
-- test/data/compare (gen_reference.py) and against the definition
-- computed here element by element. The kernels themselves are checked in
-- test/c/test_core_kernel.c, the assertions of numlu.testing in
-- testing_spec.lua, received and read-only arrays in
-- process/received_spec.lua.

require "nlspec"
local numlu = require "numlu"
local npy = require "npy"

local mt = rawget(numlu, "__array_mt")
local free = mt.free
local cmplx, real = numlu.complex.cmplx, numlu.complex.real
local nan, inf = numlu.nan, math.huge
local dataDir = debug.getinfo(1, "S").source:sub(2)
   :gsub("[^/\\]*$", "") .. "../data/compare/"

local dtypes = {"bool", "int8", "uint8", "int16", "uint16", "int32",
                "uint32", "int64", "float32", "float64", "complex64",
                "complex128"}
-- the computing and helper types, which meet each other (design section 7)
local mixing = {bool = 1, int64 = 2, float64 = 3, complex128 = 4}

local function arr(t, dtype)
   return numlu.array(t, {dtype = dtype})
end

-- f() must raise an error; returns its message
local function errorOf(f, ...)
   local ok, msg = pcall(f, ...)
   assert.is_false(ok, "expected an error")
   assert.is_string(msg)
   return msg
end

local pos = "^[^\n]-compare_spec%.lua:%d+: "

-- f() must raise exactly "<position><text>", the position being the line
-- of this file that called numlu
local function usage(text, f)
   local msg = errorOf(f)
   local p = msg:match(pos)
   assert.is_not_nil(p, msg)
   assert.equals(text, msg:sub(#p + 1))
end

-- f() must raise Lua's "bad argument" form with the number and the text
local function argError(n, text, f)
   local msg = errorOf(f)
   assert.matches(pos .. "bad argument #" .. n .. " to '[%w_%.]+' %(", msg)
   assert.matches("(" .. text .. ")", msg, 1, true)
end

local function list(A)
   local t = {}
   for k = 1, #A do
      t[k] = A[k]
   end
   return t
end

local function read(name)
   local t, err = npy.read(dataDir .. name)
   assert.is_table(t, err)
   return t
end

-- isclose of two Lua numbers by its definition (design #196)
local function closeTo(a, b, rtol, atol, equalNan)
   a, b = a + 0.0, b + 0.0
   if a ~= a or b ~= b then
      return a ~= a and b ~= b and equalNan == true
   end
   if a == inf or a == -inf or b == inf or b == -inf then
      return a == b
   end
   return math.abs(a - b) <= (atol or 1e-8) + (rtol or 1e-5) * math.abs(b)
end

-- a 2 x 3 x 4 array of dtype whose element k is k (bool: k odd)
local function cube(dtype)
   local A = numlu.zeros(2, 3, 4, {dtype = dtype})
   for k = 1, #A do
      if dtype == "bool" then
         A[k] = k % 2 == 1
      else
         A[k] = k
      end
   end
   return A
end

-- another value for the element v
local function other(v)
   if type(v) == "boolean" then
      return not v
   end
   return v + 1
end

describe("equal, allclose and isclose", function()
   it("are functions of numlu and the same functions as methods", function()
      for _, name in ipairs{"allclose", "equal", "isclose"} do
         assert.is_function(numlu[name])
         assert.equals(numlu[name], mt[name])
         assert.equals(numlu[name], numlu.zeros(1)[name])
      end
   end)
end)

describe("equal", function()
   it("compares every element of every dtype", function()
      for _, dtype in ipairs(dtypes) do
         local A, B = cube(dtype), cube(dtype)
         assert.is_true(A:equal(B), dtype)
         assert.is_true(numlu.equal(A, A), dtype)
         for k = 1, #A do
            local v = B[k]
            B[k] = other(v)
            assert.is_false(A:equal(B), dtype .. " " .. k)
            assert.is_false(B:equal(A), dtype .. " " .. k)
            B[k] = v
         end
         assert.is_true(A:equal(B), dtype)
      end
   end)

   it("compares views by their elements, whatever the strides", function()
      local A = cube("int16")
      local slices = {
         {":", ":", ":"}, {2, ":", ":"}, {":", {3, 1, -1}, 2},
         {{2, 1, -1}, {1, 3, 2}, {4, 1, -3}}, {1, 2, {2, 4}},
         {":", {2, 2}, ":"},
      }
      for n, args in ipairs(slices) do
         local V = A(table.unpack(args))
         local C = numlu.zeros(V.shape, {dtype = "int16"})
         for k = 1, #V do
            C[k] = V[k]
         end
         assert.is_true(V:equal(C), "slice " .. n)
         assert.is_true(C:equal(V), "slice " .. n)
         for k = 1, #V do
            C[k] = C[k] + 1
            assert.is_false(V:equal(C), "slice " .. n)
            C[k] = C[k] - 1
         end
      end
      local x = arr{1, 2, 3, 2, 1}
      assert.is_true(x:equal(x({5, 1, -1})))
      assert.is_false(x({1, 3}):equal(x({3, 5})))
   end)

   it("is false for another shape, without stretching", function()
      local A = numlu.ones(2, 3)
      for _, shape in ipairs{{3, 2}, {6}, {2, 3, 1}, {1, 2, 3}, {2, 1},
                             {1, 1}, {2, 0}, {2, 4}} do
         assert.is_false(A:equal(numlu.ones(shape)))
         assert.is_false(numlu.ones(shape):equal(A))
      end
      assert.is_true(numlu.zeros(0, 3):equal(numlu.ones(0, 3)))
      assert.is_false(numlu.zeros(0, 3):equal(numlu.zeros(3, 0)))
      assert.is_false(numlu.zeros(0):equal(numlu.zeros(0, 1)))
   end)

   it("treats NaN by equal_nan", function()
      local A, B = arr{1, nan, inf}, arr{1, -nan, inf}
      assert.is_false(A:equal(A))
      assert.is_false(A:equal(A, {}))
      assert.is_false(A:equal(A, {equal_nan = false}))
      assert.is_true(A:equal(A, {equal_nan = true}))
      assert.is_true(numlu.equal(A, B, {equal_nan = true}))
      assert.is_false(A:equal(arr{1, 2, inf}, {equal_nan = true}))
      assert.is_false(arr{1, 2, inf}:equal(A, {equal_nan = true}))
      assert.is_false(A:equal(arr{1, nan, -inf}, {equal_nan = true}))
      local F = arr({nan}, "float32")
      assert.is_false(F:equal(F))
      assert.is_true(F:equal(F, {equal_nan = true}))
      for _, dtype in ipairs{"complex64", "complex128"} do
         local Z = arr({cmplx(nan, 1)}, dtype)
         local W = arr({cmplx(2, nan)}, dtype)
         assert.is_false(Z:equal(W), dtype)
         assert.is_true(Z:equal(W, {equal_nan = true}), dtype)
      end
   end)

   it("compares the same dtype exactly", function()
      local big = 1 << 53
      assert.is_false(arr({big}, "int64"):equal(arr({big + 1}, "int64")))
      assert.is_false(arr({math.maxinteger}, "int64")
                         :equal(arr({math.maxinteger - 1}, "int64")))
      assert.is_true(arr{0.0}:equal(arr{-0.0}))
      assert.is_false(arr{0.1 + 0.2}:equal(arr{0.3}))
      assert.is_false(arr{cmplx(1, 2)}:equal(arr{cmplx(1, 3)}))
      assert.is_false(arr{cmplx(1, 2)}:equal(arr{cmplx(0, 2)}))
   end)

   it("compares different dtypes by the promotion table", function()
      local one = {bool = true, int64 = 1, float64 = 1, complex128 = 1}
      local zero = {bool = false, int64 = 0, float64 = 0, complex128 = 0}
      for a in pairs(mixing) do
         for b in pairs(mixing) do
            local A = arr({one[a], zero[a]}, a)
            assert.is_true(A:equal(arr({one[b], zero[b]}, b)), a .. b)
            assert.is_false(A:equal(arr({one[b], one[b]}, b)), a .. b)
         end
      end
      -- int64 with float64 in float64 (design section 7, known limit)
      local big = 1 << 53
      assert.is_true(arr({big + 1}, "int64"):equal(arr{big}))
      assert.is_false(arr({2}, "int64"):equal(arr{2.5}))
      assert.is_false(arr{1}:equal(arr{cmplx(1, 1)}))
   end)

   it("compares long arrays to the last element", function()
      for _, n in ipairs{255, 256, 257, 1000, 100000} do
         local A, B = numlu.zeros(n), numlu.zeros(n)
         assert.is_true(A:equal(B))
         B[n] = 1
         assert.is_false(A:equal(B))
      end
   end)

   it("needs two arrays", function()
      local A = numlu.ones(2)
      argError(1, "numlu.array expected, got number",
               function() return numlu.equal(1, A) end)
      argError(2, "numlu.array expected, got number",
               function() return numlu.equal(A, 1) end)
      argError(1, "numlu.array expected, got no value",
               function() return A:equal() end)
      argError(2, "numlu.array expected, got a plain table; use "
                  .. "numlu.array{...}",
               function() return numlu.equal(A, {1, 1}) end)
   end)

   it("checks its options", function()
      local A = numlu.ones(2)
      usage("numlu.equal: unknown option 'rtol' (allowed: equal_nan)",
            function() return A:equal(A, {rtol = 1}) end)
      argError(3, "options table expected, got boolean",
               function() return numlu.equal(A, A, true) end)
      local msg = errorOf(function()
         return A:equal(A, {equal_nan = 1})
      end)
      assert.matches("numlu.equal: option 'equal_nan' must be ", msg, 1,
                     true)
   end)
end)

describe("two dtypes", function()
   local calls = {
      equal = function(A, B) return A:equal(B) end,
      isclose = function(A, B) return A:isclose(B)[1] end,
      allclose = function(A, B) return A:allclose(B) end,
   }

   it("are compared exactly where the promotion allows them", function()
      for _, a in ipairs(dtypes) do
         for _, b in ipairs(dtypes) do
            local A, B = cube(a)({1, 1}, 1, 1), cube(b)({1, 1}, 1, 1)
            for name, f in pairs(calls) do
               local what = name .. " " .. a .. " " .. b
               local ok, r = pcall(f, A, B)
               if a == b or mixing[a] and mixing[b] then
                  assert.is_true(ok, what)
                  assert.is_true(r, what)
               else
                  assert.is_false(ok, what)
                  assert.matches("numlu." .. name .. ": dtypes " .. a
                                    .. " and " .. b .. " cannot be "
                                    .. "combined: a storage type meets "
                                    .. "only its own dtype; convert ",
                                 r, 1, true)
               end
            end
         end
      end
   end)

   it("are refused with the conversion that helps", function()
      local function text(a, b, what, to)
         usage(("numlu.equal: dtypes %s and %s cannot be combined: a "
                   .. "storage type meets only its own dtype; convert %s "
                   .. 'with A:astype("%s")'):format(a, b, what, to),
               function()
                  return (numlu.zeros(2, {dtype = a})
                             :equal(numlu.zeros(2, {dtype = b})))
               end)
      end
      text("int16", "float64", "int16", "float64")
      text("float64", "int16", "int16", "float64")
      text("bool", "uint8", "uint8", "int64")
      text("int64", "float32", "float32", "float64")
      text("int8", "uint8", "both", "int64")
      text("float32", "int8", "both", "float64")
      text("complex64", "float32", "both", "complex128")
      text("complex64", "bool", "complex64", "complex128")
   end)

   it("are checked before the shapes", function()
      local A = numlu.zeros(2)
      for name, f in pairs(calls) do
         assert.matches("numlu." .. name .. ": dtypes ",
                        errorOf(f, A, numlu.zeros(3, {dtype = "int8"})),
                        1, true)
         assert.matches("numlu." .. name .. ": dtypes ",
                        errorOf(f, A, numlu.zeros(2, 1, {dtype = "int8"})),
                        1, true)
      end
   end)
end)

-- (rtol, atol, equal_nan) of the files compare/*_<k>.npy, as
-- CLOSE_OPTIONS in gen_reference.py
local options = {
   {rtol = 1e-5, atol = 1e-8, equal_nan = false},
   {rtol = 1e-5, atol = 1e-8, equal_nan = true},
   {rtol = 0, atol = 0, equal_nan = false},
   {rtol = 0.5, atol = 0, equal_nan = false},
   {rtol = 0, atol = 0.5, equal_nan = true},
}

describe("isclose", function()
   it("gives NumPy's results for every pair of values", function()
      for _, kind in ipairs{"real", "complex"} do
         local v = read(kind .. ".npy")
         local n = v.n
         local A = numlu.zeros(n, 1, {dtype = v.dtype})
         local B = numlu.zeros(1, n, {dtype = v.dtype})
         for i = 1, n do
            A[i], B[i] = v[i], v[i]
         end
         for k, opts in ipairs(options) do
            local ref = read(("%s_%d.npy"):format(kind, k))
            local M = A:isclose(B, opts)
            assert.same({n, n}, M.shape)
            assert.same(ref.shape, M.shape)
            local all = true
            for i = 1, #M do
               local what = ("%s %d: a = %s, b = %s"):format(
                  kind, k, tostring(v[(i - 1) % n + 1]),
                  tostring(v[(i - 1) // n + 1]))
               assert.equals(ref[i], M[i], what)
               all = all and ref[i]
            end
            assert.equals(all, A:allclose(B, opts))
            -- the same with one of the two a Lua value, for isclose and
            -- allclose
            local x, y = A(":", 1), B(1, ":")
            for i = 1, n do
               local col, row = x:isclose(v[i], opts),
                  numlu.isclose(v[i], y, opts)
               for j = 1, n do
                  assert.equals(ref[(i - 1) * n + j], col[j])
                  assert.equals(ref[(j - 1) * n + i], row[j])
                  assert.equals(ref[(i - 1) * n + j],
                                x({j, j}):allclose(v[i], opts))
                  assert.equals(ref[(j - 1) * n + i],
                                numlu.allclose(v[i], y({j, j}), opts))
               end
            end
         end
         -- the defaults are the options of the first file
         assert.same(list(A:isclose(B, options[1])), list(A:isclose(B)))
         assert.same(list(A:isclose(B, options[1])),
                     list(A:isclose(B, {})))
      end
   end)

   it("treats infinities as NumPy (#196)", function()
      assert.is_true(arr{inf}:isclose(inf)[1])
      assert.is_true(arr{-inf}:isclose(arr{-inf})[1])
      assert.is_false(arr{inf}:isclose(-inf)[1])
      assert.is_false(arr{1e308}:isclose(inf)[1])
      assert.is_false(arr{inf}:isclose(arr{1e308})[1])
      assert.is_true(arr{1, inf}:allclose(arr{1, inf}))
   end)

   it("takes the tolerance from B", function()
      local opts = {rtol = 0.1, atol = 0}
      assert.is_true(arr{9}:isclose(arr{10}, opts)[1])
      assert.is_false(arr{10}:isclose(arr{9}, opts)[1])
      assert.is_true(arr{9}:isclose(10, opts)[1])
      assert.is_false(numlu.isclose(10, arr{9}, opts)[1])
      assert.is_true(numlu.allclose(9, arr{10}, opts))
      assert.is_false(numlu.allclose(10, arr{9}, opts))
   end)

   it("makes a new bool array and leaves A and B alone", function()
      local A, B = cube("float64"), cube("float64")
      local a, b = list(A), list(B)
      local M = A:isclose(B)
      assert.is_true(numlu.isarray(M))
      assert.equals("bool", M.dtype)
      assert.same({2, 3, 4}, M.shape)
      M[1] = false
      assert.same(a, list(A))
      assert.same(b, list(B))
      assert.is_true(A:isclose(A)[1])
   end)

   it("stretches axes of length 1 of either operand", function()
      local A = arr{{1, 2, 3}, {4, 5, 6}}
      local M = A:isclose(arr{{1, 5, 3}})
      assert.same({2, 3}, M.shape)
      assert.same({true, false, false, true, true, false}, list(M))
      M = arr{{1}, {5}}:isclose(A)
      assert.same({true, false, false, true, false, false}, list(M))
      M = arr{{1}, {2}}:isclose(arr{{1, 2, 3}})
      assert.same({2, 3}, M.shape)
      assert.same({true, false, false, true, false, false}, list(M))
      assert.same({2, 0}, arr{{1}, {2}}:isclose(numlu.zeros(1, 0)).shape)
      assert.same({0}, numlu.zeros(0):isclose(1).shape)
   end)

   it("follows its definition on views of every real dtype", function()
      -- the elements of A in reverse on axis 2 and every second on axis 3
      for _, dtype in ipairs(dtypes) do
         if dtype ~= "bool" and not dtype:match("complex") then
            local A = cube(dtype)
            local V = A(":", {3, 1, -1}, {1, 4, 2})
            local W = A(":", ":", {2, 3})
            local opts = {rtol = 0.25, atol = 0.5}
            local M = V:isclose(W, opts)
            assert.same({2, 3, 2}, M.shape)
            local all = true
            for k = 1, #M do
               local want = closeTo(V[k], W[k], 0.25, 0.5)
               assert.equals(want, M[k], dtype .. " " .. k)
               all = all and want
            end
            assert.equals(all, V:allclose(W, opts))
         end
      end
   end)
end)

describe("a Lua value as an operand", function()
   it("is compared with every numeric dtype", function()
      for _, dtype in ipairs(dtypes) do
         if dtype ~= "bool" then
            local A = cube(dtype)(":", {3, 1, -1}, ":")
            for _, v in ipairs{3, 3.0, 2.5, -1, 300, 1e10, inf, nan} do
               local opts = {rtol = 0.1, atol = 0.5}
               local M, N = A:isclose(v, opts), numlu.isclose(v, A, opts)
               assert.same(A.shape, M.shape)
               for k = 1, #A do
                  local x = A[k]
                  if type(x) == "userdata" then
                     x = real(x)
                  end
                  assert.equals(closeTo(x, v, 0.1, 0.5), M[k], dtype)
                  assert.equals(closeTo(v, x, 0.1, 0.5), N[k], dtype)
               end
            end
            assert.is_true(A:allclose(0, {atol = 24}), dtype)
            assert.is_false(A:allclose(0, {atol = 23.5}), dtype)
         end
      end
   end)

   it("may be complex, also with a real array", function()
      for _, dtype in ipairs(dtypes) do
         if dtype ~= "bool" then
            local A = arr({3, 4}, dtype)
            local opts = {rtol = 0, atol = 1}
            assert.same({true, false}, list(A:isclose(cmplx(3, 1), opts)),
                        dtype)
            assert.same({false, true},
                        list(numlu.isclose(cmplx(4, -1), A, opts)), dtype)
            assert.is_false(A:allclose(cmplx(3, 1), opts), dtype)
         end
      end
   end)

   it("is a number for a bool array, never a Boolean", function()
      local M = arr{true, false}
      assert.same({true, false}, list(M:isclose(1)))
      assert.same({false, true}, list(M:isclose(0.0)))
      argError(1, "numlu.array, number or complex value expected, got "
                  .. "boolean", function() return M:isclose(true) end)
   end)

   it("is rounded to float32 against float32 and complex64 (#152)",
      function()
         local exact = {rtol = 0, atol = 0}
         assert.is_true(arr({0.1}, "float32"):allclose(0.1, exact))
         assert.is_true(numlu.allclose(0.1, arr({0.1}, "float32"), exact))
         assert.is_true(arr({0.1}, "complex64"):allclose(0.1, exact))
         assert.is_true(arr({cmplx(0.1, 0.2)}, "complex64")
                           :allclose(cmplx(0.1, 0.2), exact))
         assert.is_false(arr({0.1}, "float32")
                            :allclose(0.1 + 1e-8, exact))
         assert.is_true(arr{0.1}:allclose(0.1, exact))
         assert.is_false(arr{0.1}:allclose(0.1 + 1e-16, exact))
      end)

   it("is not converted to an integer dtype", function()
      local exact = {rtol = 0, atol = 0}
      local U = arr({2, 255}, "uint8")
      assert.same({false, false}, list(U:isclose(2.5, exact)))
      assert.same({false, false}, list(U:isclose(-1, exact)))
      assert.same({false, false}, list(U:isclose(511, exact)))
      assert.same({false, true}, list(U:isclose(255, exact)))
   end)
end)

describe("allclose", function()
   it("is isclose for every element", function()
      local A = numlu.array{{1, 2}, {3, 4}}
      assert.is_true(A:allclose(A))
      assert.is_true(numlu.allclose(A, A(":", ":")))
      assert.is_true(numlu.ones(3, 1):allclose(numlu.ones(1, 4)))
      assert.is_true(numlu.ones(3, 4):allclose(numlu.ones(1, 4)))
      assert.is_true(numlu.ones(1, 4):allclose(numlu.ones(3, 4)))
      assert.is_true(numlu.ones(1):allclose(1))
      assert.is_false(arr{nan}:allclose(arr{nan}))
      assert.is_true(arr{nan}:allclose(arr{nan}, {equal_nan = true}))
   end)

   it("finds a single element anywhere", function()
      -- around the chunks of 256 elements, contiguous and not, with and
      -- without a conversion
      for _, dtype in ipairs{"float64", "int16"} do
         local n = 600
         local A = numlu.ones(2, n, {dtype = dtype})
         local x, row = numlu.ones(n, {dtype = dtype}), A(2, ":")
         for _, k in ipairs{1, 2, 255, 256, 257, 511, 512, 513, 599, 600} do
            for _, V in ipairs{x, row, row({n, 1, -1})} do
               V[k] = 9
               assert.is_false(V:allclose(1), dtype .. " " .. k)
               assert.is_false(numlu.allclose(1, V), dtype .. " " .. k)
               assert.is_false(V:allclose(numlu.ones(1, {dtype = dtype})))
               local M = V:isclose(1)
               for i = 1, n do
                  assert.equals(i ~= k, M[i], dtype .. " " .. i)
               end
               V[k] = 1
               assert.is_true(V:allclose(1), dtype .. " " .. k)
            end
         end
         assert.is_true(A:allclose(1))
      end
      -- both stretched
      local c, r = numlu.ones(3, 1), numlu.ones(1, 300)
      for _, k in ipairs{1, 257, 300} do
         r[k] = 2
         assert.is_false(c:allclose(r))
         r[k] = 1
      end
      c[3] = 2
      assert.is_false(c:allclose(r))
      assert.is_false(r:allclose(c))
   end)

   it("is true without elements", function()
      assert.is_true(numlu.zeros(0):allclose(numlu.ones(0)))
      assert.is_true(numlu.zeros(0):allclose(1))
      assert.is_true(numlu.zeros(0, 3):allclose(numlu.ones(1, 3)))
      assert.is_true(numlu.zeros(3, 1):allclose(numlu.ones(1, 0)))
   end)

   it("makes no array, and neither does equal", function()
      local A, B = numlu.ones(1000), numlu.ones(1000)
      local c, r = numlu.ones(3, 1), numlu.ones(1, 5)
      local F = numlu.ones(1000, {dtype = "float32"})
      collectgarbage()
      collectgarbage()
      numlu.memstats{reset = true}
      local before = numlu.memstats()
      assert.is_true(A:allclose(B) and A:allclose(1) and c:allclose(r)
                        and F:allclose(1) and A:equal(B))
      local after = numlu.memstats()
      assert.equals(before.live_buffers, after.peak_buffers)
      assert.equals(before.live_bytes, after.peak_bytes)
      assert.equals(before.since_gc, after.since_gc)
      for _, X in ipairs{A, B, c, r, F} do
         X:free()
      end
      assert.equals(before.live_buffers - 5, numlu.memstats().live_buffers,
                    "no reference is left")
   end)
end)

describe("shapes that do not match", function()
   it("are an error of isclose and allclose", function()
      local A = numlu.ones(2, 3)
      for name, f in pairs{isclose = numlu.isclose,
                           allclose = numlu.allclose} do
         local p = "numlu." .. name .. ": "
         usage(p .. "shapes 2x3 and 3x2 not broadcastable",
               function() f(A, numlu.ones(3, 2)) end)
         usage(p .. "shapes 0 and 2 not broadcastable",
               function() f(numlu.ones(0), numlu.ones(2)) end)
         usage(p .. "ndim 2 and 1 differ; use v:expand(1) for a row or "
                  .. "v:expand(2) for a column",
               function() f(A, numlu.ones(3)) end)
         usage(p .. "ndim 1 and 2 differ; use v:expand(1) for a row or "
                  .. "v:expand(2) for a column",
               function() f(numlu.ones(3), A) end)
         usage(p .. "ndim 3 and 1 differ (shapes 1x2x3 and 3); "
                  .. "A:expand(k) adds an axis of length 1",
               function() f(numlu.ones(1, 2, 3), numlu.ones(3)) end)
      end
   end)
end)

describe("the arguments of isclose and allclose", function()
   it("are arrays, numbers and complex values, at least one array",
      function()
         local A = numlu.ones(2)
         for name, f in pairs{isclose = numlu.isclose,
                              allclose = numlu.allclose} do
            for _, args in ipairs{{1, 2}, {1, cmplx(1, 1)}} do
               usage("numlu." .. name .. ": A and B are both Lua values; "
                        .. "at least one must be an array",
                     function() f(args[1], args[2]) end)
            end
            local text = "numlu.array, number or complex value expected, "
               .. "got "
            argError(2, text .. "string", function() f(A, "1") end)
            argError(1, text .. "FILE*", function() f(io.stdout, A) end)
            argError(2, text .. "no value", function() f(A) end)
            argError(2, "numlu.array expected, got a plain table; use "
                        .. "numlu.array{...}", function() f(A, {1, 1}) end)
         end
      end)

   it("are followed by the options rtol, atol, equal_nan", function()
      local A = numlu.ones(2)
      usage("numlu.isclose: unknown option 'tol' (allowed: rtol, atol, "
               .. "equal_nan)", function() A:isclose(A, {tol = 1}) end)
      for _, name in ipairs{"rtol", "atol"} do
         for v, text in pairs{[-1] = "-1", [-0.5] = "-0.5", [inf] = "inf",
                              [-inf] = "-inf"} do
            usage(("numlu.allclose: option '%s' must be a finite number "
                      .. ">= 0, got %s"):format(name, text),
                  function() A:allclose(A, {[name] = v}) end)
         end
         usage(("numlu.isclose: option '%s' must be a finite number >= 0, "
                   .. "got nan"):format(name),
               function() A:isclose(1, {[name] = nan}) end)
         assert.is_true(A:allclose(A, {[name] = -0.0}))
      end
      argError(3, "options table expected, got number",
               function() numlu.allclose(A, A, 1e-9) end)
   end)
end)

describe("a released operand", function()
   local text = "is an array that has been released (A:free(), <close> or "
      .. "its finalizer)"
   local saved
   before_each(function()
      saved = numlu.gcoptions()
      collectgarbage()
      collectgarbage()
   end)
   after_each(function() numlu.gcoptions(saved) end)

   it("is an error", function()
      local A, B = numlu.ones(2), numlu.ones(2)
      B:free()
      for _, name in ipairs{"equal", "isclose", "allclose"} do
         local f = numlu[name]
         usage("numlu." .. name .. ": argument #2 " .. text,
               function() f(A, B) end)
         usage("numlu." .. name .. ": argument #1 " .. text,
               function() f(B, A) end)
      end
   end)

   -- garbage whose finalizer releases A; made in a function of its own, so
   -- that no register of the caller keeps it alive
   local function arm(A, note)
      setmetatable({}, {__gc = function()
         note.ran = true
         free(A)
      end})
   end

   it("is seen when a finalizer releases it while the result of isclose "
         .. "is created (#205)", function()
      -- as in index_spec.lua: Lua's collector works at every allocation
      numlu.gcoptions{threshold = 1 << 40, cap = 1 << 40}
      local mode = collectgarbage("incremental")
      local old = {}
      for name, v in pairs{pause = 0, stepmul = 1000, stepsize = 1} do
         old[name] = collectgarbage("param", name, v)
      end
      collectgarbage()           -- the parameters count only from here on
      finally(function()
         for name, v in pairs(old) do
            collectgarbage("param", name, v)
         end
         collectgarbage(mode)
      end)
      local inside, live = 0, numlu.memstats().live_buffers
      for _ = 1, 30 do
         local A, B = numlu.ones(4), numlu.ones(4)
         local note = {ran = false}
         arm(B, note)
         local before = note.ran
         local ok, r = pcall(numlu.isclose, A, B)
         if ok then
            assert.equals(4, #r)
         else
            assert.equals("numlu.isclose: argument #2 " .. text, r)
            inside = inside + (before and 0 or 1)
         end
      end
      assert.is_true(inside > 0, "no finalizer ran inside the call")
      collectgarbage()
      collectgarbage()
      -- the registers may still hold the arrays of the last round
      assert.is_true(numlu.memstats().live_buffers <= live + 3)
   end)

   it("is seen after the threshold GC of equal and allclose", function()
      numlu.gcoptions{threshold = 0, factor = 0}
      for _, name in ipairs{"equal", "allclose"} do
         local A, B = numlu.ones(4), numlu.ones(4)
         local f = numlu[name]
         arm(B, {})
         usage("numlu." .. name .. ": argument #2 " .. text,
               function() f(A, B) end)
      end
   end)
end)
