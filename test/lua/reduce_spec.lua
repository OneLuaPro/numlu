-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- reduce_spec.lua - the reductions sum, prod and mean (task red-sum), min,
-- max, all, any and count (task red-minmax), var and std (task red-var),
-- minloc and maxloc (task red-loc), their options nan and mask (task
-- red-options), and the cumulative functions cumsum and cumprod (task
-- red-cum; API catalog sections 7 and 21, design sections 5, 8 and 11, #24,
-- #26, #35, #61, #72, #92, #94, #138, #139, #140, #149, #196, #216, #222,
-- #277, #278, #279, #280, #281, #282) against NumPy's results in
-- test/data/reduce, test/data/minmax and test/data/omit (gen_reference.py),
-- bit by bit, and against the rules for axis, {keepdims}, {out}, {nan},
-- {mask}, empty arrays and storage types. The walk in
-- every layout is checked in test/c/test_core_reduce.c, memory errors and
-- references in process/elem_spec.lua.

require "nlspec"
local numlu = require "numlu"
local npy = require "npy"
require "numlu.testing"

local mt = rawget(numlu, "__array_mt")
local dataDir = debug.getinfo(1, "S").source:sub(2)
   :gsub("[^/\\]*$", "") .. "../data/"
local cmplx = numlu.complex.cmplx
local cmt = numlu.complex
local sum, prod, mean = numlu.sum, numlu.prod, numlu.mean
local FUNCS = {sum = sum, prod = prod, mean = mean}
local var, std = numlu.var, numlu.std
-- those that compute, so not for storage types
local COMPUTE = {sum = sum, prod = prod, mean = mean, var = var, std = std}
local min, max, count = numlu.min, numlu.max, numlu.count
local minloc, maxloc = numlu.minloc, numlu.maxloc
-- every reduction
local EVERY = {sum = sum, prod = prod, mean = mean, min = min, max = max,
               all = numlu.all, any = numlu.any, count = count,
               var = var, std = std, minloc = minloc, maxloc = maxloc}
local I = {dtype = "int64"}
local Z = {dtype = "complex128"}
local KEEP = {keepdims = true}

-- API catalog, section 21
local RESULT = {
   sum = {bool = "int64", int64 = "int64", float64 = "float64",
          complex128 = "complex128"},
   mean = {bool = "float64", int64 = "float64", float64 = "float64",
           complex128 = "complex128"},
   var = {bool = "float64", int64 = "float64", float64 = "float64",
          complex128 = "float64"},
}
RESULT.prod = RESULT.sum
RESULT.std = RESULT.var
-- what the functions give for no elements (NaN is "nan" below)
local EMPTY = {
   sum = {int64 = 0, float64 = 0.0, complex128 = cmplx(0, 0)},
   prod = {int64 = 1, float64 = 1.0, complex128 = cmplx(1, 0)},
   mean = {float64 = numlu.nan, complex128 = cmplx(numlu.nan, numlu.nan)},
   var = {float64 = numlu.nan},
   std = {float64 = numlu.nan},
}
local STORAGE = {"int8", "uint8", "int16", "uint16", "int32", "uint32",
                 "float32", "complex64"}
local REAL = {"bool", "int64", "float64", table.unpack(STORAGE, 1, 7)}

-- f(...) must raise an error with the position of this file and exactly
-- this text; the name in Lua's own "bad argument #1 to '...'" is that of
-- the local variable f, for which '?' stands in the texts here
local function usage(text, f, ...)
   local args = table.pack(...)
   local ok, msg = pcall(function()
      local r = f(table.unpack(args, 1, args.n))
      return r
   end)
   assert.is_false(ok, "expected an error")
   local p = msg:match("^[^\n]-reduce_spec%.lua:%d+: ")
   assert.is_not_nil(p, msg)
   msg = msg:sub(#p + 1):gsub("^(bad argument #%d to )'[^']*'", "%1'?'")
   assert.equals(text, msg)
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

local function same(want, got, what)
   assert.equals(bitsOf(want), bitsOf(got), what)
end

-- R has the dtype, the shape and, in column order, the elements
local function is(dtype, shape, elements, R, what)
   assert.is_true(numlu.isarray(R), what)
   assert.equals(dtype, R.dtype, what)
   assert.same(shape, R.shape, what)
   assert.equals(#elements, #R, what)
   for k = 1, #R do
      same(elements[k], R[k], (what or "") .. " element " .. k)
   end
end

local function read(name)
   if not name:find("/", 1, true) then
      name = "reduce/" .. name
   end
   local t, err = npy.read(dataDir .. name .. ".npy")
   assert.is_table(t, err)
   return t
end

local function readArray(name)
   local t = read(name)
   return numlu.array(table.move(t, 1, t.n, 1, {}), {dtype = t.dtype})
end

-- an array of ones that the reduction takes: bool for all and any
local function onesFor(name, ...)
   local A = numlu.ones(...)
   if name == "all" or name == "any" then
      return A:ne(0)
   end
   return A
end

describe("sum, prod, mean, var and std", function()
   it("are functions and methods, as every reduction", function()
      for name, f in pairs(EVERY) do
         assert.is_function(rawget(numlu, name))
         assert.equals(f, rawget(mt, name))
      end
   end)

   it("give NumPy's results, bit by bit", function()
      local lengths = read "lengths"
      for _, kind in ipairs{"float", "complex", "int", "bool"} do
         local A = readArray(kind)
         local n = #A
         -- every second element of a longer array, and a row of a matrix
         local V = numlu.zeros(2 * n, {dtype = A.dtype})
         V({1, 2 * n, 2}):assign(A)
         V = V({1, 2 * n, 2})
         local R = numlu.zeros(3, n, {dtype = A.dtype})
         R(2, ":"):assign(A)
         for name, f in pairs(COMPUTE) do
            local ref = read(kind .. "_" .. name)
            assert.equals(RESULT[name][A.dtype], ref.dtype)
            for k = 1, lengths.n do
               local m = lengths[k]
               local what = ("%s of %d %s"):format(name, m, kind)
               same(ref[k], f(A({1, m})), what)
               same(ref[k], f(V({1, m})), what .. ", a gap")
               same(ref[k], f(A({1, m}), 1), what .. ", axis 1")
               same(ref[k], f(R(":", {1, m}), 2)[2], what .. ", a row")
               same(ref[k], f(R({2, 2}, {1, m})), what .. ", 1 x n")
            end
         end
         local ref = read(kind .. "_var0")      -- NumPy's own default
         for k = 1, lengths.n do
            same(ref[k], A({1, lengths[k]}):var({ddof = 0}), "var0 " .. kind)
            same(ref[k], R(":", {1, lengths[k]}):var(2, {ddof = 0})[2])
         end
      end
   end)

   it("go along one axis or over all elements", function()
      local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
      same(21.0, A:sum())
      same(720.0, A:prod())
      same(3.5, A:mean())
      is("float64", {3}, {5.0, 7.0, 9.0}, A:sum(1))
      is("float64", {2}, {6.0, 15.0}, A:sum(2))
      is("float64", {3}, {4.0, 10.0, 18.0}, A:prod(1))
      is("float64", {2}, {6.0, 120.0}, A:prod(2))
      is("float64", {3}, {2.5, 3.5, 4.5}, A:mean(1))
      is("float64", {2}, {2.0, 5.0}, A:mean(2))
      -- nil stands for a missing axis, a float may be one
      same(21.0, A:sum(nil))
      same(21.0, A:sum(nil, {}))
      same(21.0, A:sum({}))
      same(21.0, A:sum(nil, nil))
      is("float64", {2}, {6.0, 15.0}, A:sum(2.0, nil))
      -- three axes; the element (i, j, k) is ijk
      local T = numlu.zeros(2, 3, 4)
      for i = 1, 2 do
         for j = 1, 3 do
            for k = 1, 4 do
               T:set(i, j, k, 100 * i + 10 * j + k)
            end
         end
      end
      local S = T:sum(2)
      assert.same({2, 4}, S.shape)
      assert.equals(3 * 200 + 60 + 9, S(2, 3))
      S = T:permute(3, 2, 1):sum(1)
      assert.same({3, 2}, S.shape)
      assert.equals(4 * 220 + 10, S(2, 2))
   end)

   it("return a Lua value along the only axis", function()
      local x = numlu.array({3, 4, 5}, I)
      same(12, x:sum(1))
      same(60, x:prod(1))
      same(4.0, x:mean(1))
      is("int64", {1}, {12}, x:sum(1, KEEP))
      is("int64", {1}, {12}, x:sum(KEEP))
      -- a matrix with one column has two axes
      is("int64", {1}, {12}, x:expand(2):sum(1))
   end)

   it("have the result dtypes of the catalog", function()
      for name, f in pairs(COMPUTE) do
         for dtype, want in pairs(RESULT[name]) do
            local A = numlu.ones(2, 3, {dtype = dtype})
            local value = A:sum() and f(A)
            assert.equals(want, f(A, 1).dtype)
            assert.equals(want, f(A, KEEP).dtype)
            if want == "complex128" then
               assert.equals(cmt, getmetatable(value))
            else
               assert.equals(want == "int64" and "integer" or "float",
                             math.type(value))
            end
         end
      end
      local M = numlu.array{true, false, true, true}
      same(3, M:sum())
      same(0, M:prod())
      same(0.75, M:mean())
   end)

   it("wrap around in int64, but not in the mean", function()
      local big = numlu.array({math.maxinteger, 1, 1}, I)
      same(math.mininteger + 1, big:sum())
      same(2.0^63 / 3, big:mean())
      same(-2, numlu.array({math.maxinteger, 2}, I):prod())
      is("float64", {1}, {2.0^63 / 3}, big:expand(2):mean(1))
   end)

   it("keep the axes with {keepdims = true}", function()
      local A = numlu.array{{1, 2, 3}, {4, 5, 9}}
      is("float64", {1, 3}, {5.0, 7.0, 12.0}, A:sum(1, KEEP))
      is("float64", {2, 1}, {6.0, 18.0}, A:sum(2, KEEP))
      is("float64", {1, 1}, {24.0}, A:sum(KEEP))
      is("float64", {1, 1}, {24.0}, A:sum(nil, KEEP))
      is("complex128", {1, 1, 1}, {cmplx(8, 0)},
         numlu.ones(2, 2, 2, Z):sum(KEEP))
      is("float64", {3}, {5.0, 7.0, 12.0}, A:sum(1, {keepdims = false}))
      -- the result fits the array: every column without its mean
      local C = A:sub(A:mean(1, KEEP))
      is("float64", {3}, {0.0, 0.0, 0.0}, C:sum(1))
   end)

   it("have a value for no elements", function()
      for name, f in pairs(COMPUTE) do
         for dtype, result in pairs(RESULT[name]) do
            local D = {dtype = dtype}
            local e = EMPTY[name][result]
            same(e, f(numlu.zeros(0, D)))
            same(e, f(numlu.zeros(0, D), 1))
            same(e, f(numlu.zeros(3, 0, D)))
            is(result, {3}, {e, e, e}, f(numlu.zeros(3, 0, D), 2))
            is(result, {3, 1}, {e, e, e}, f(numlu.zeros(3, 0, D), 2, KEEP))
            is(result, {1, 1}, {e}, f(numlu.zeros(3, 0, D), KEEP))
            is(result, {0}, {}, f(numlu.zeros(3, 0, D), 1))
            is(result, {1, 0}, {}, f(numlu.zeros(3, 0, D), 1, KEEP))
         end
      end
   end)

   it("follow IEEE for NaN, infinities and -0.0", function()
      local nan, inf = numlu.nan, math.huge
      for _, f in pairs(FUNCS) do
         same(nan, f(numlu.array{1, nan, 2}))
         is("float64", {2}, {nan, 1.0},
            f(numlu.array{{nan, 1}}, 1))
         same(inf, f(numlu.array{1, inf, 2}))
      end
      same(nan, sum(numlu.array{inf, -inf}))
      same(0.0, sum(numlu.array{-0.0, -0.0}))
      same(-0.0, prod(numlu.array{-0.0}))
   end)

   it("do not read or write beside a view", function()
      local A = numlu.seq(1, 24):reshape(4, 6)
      local V = A({4, 1, -2}, {2, 6, 2})
      is("float64", {3}, {8.0 + 6, 16.0 + 14, 24.0 + 22}, V:sum(1))
      is("float64", {2}, {8.0 + 16 + 24, 6.0 + 14 + 22}, V:sum(2))
      same(90.0, V:sum())
      local B = numlu.zeros(5, 2)
      V:sum(1, {out = B({5, 1, -2}, 2)})
      is("float64", {10}, {0.0, 0.0, 0.0, 0.0, 0.0,
                           46.0, 0.0, 30.0, 0.0, 14.0}, B:ravel())
   end)
end)

describe("var and std", function()
   it("divide by N - 1, or by N - ddof", function()
      local A = numlu.array{{1, 2, 3}, {5, 2, 8}, {3, 8, 1}}
      is("float64", {3}, {4.0, 12.0, 13.0}, A:var(1))
      is("float64", {3}, {1.0, 9.0, 13.0}, A:var(2))
      is("float64", {3}, {2.0, math.sqrt(12), math.sqrt(13)}, A:std(1))
      is("float64", {1, 3}, {2.0, math.sqrt(12), math.sqrt(13)},
         A:std(1, KEEP))
      local x = A(":", 1)                       -- 1, 5, 3
      same(4.0, x:var())
      same(4.0, x:var(1))
      same(4.0, x:var({ddof = 1}))
      same(4.0, x:var(1, {ddof = 1.0}))
      same(8 / 3, x:var({ddof = 0}))
      same(8.0, x:var(nil, {ddof = 2}))
      same(math.sqrt(8 / 3), x:std({ddof = 0}))
      is("float64", {1}, {8.0}, x:var(1, {ddof = 2, keepdims = true}))
      is("float64", {1, 1}, {A:ravel():std()}, A:std(KEEP))
      local B = numlu.zeros(3, Z)
      assert.is_true(rawequal(B, A:var(1, {out = B, ddof = 0})))
      is("complex128", {3}, {cmplx(8 / 3, 0), cmplx(8, 0),
                             cmplx(26 / 3, 0)}, B)
      A:var(1, {out = A(1, ":"), ddof = 0})     -- in the array itself
      is("float64", {3}, {8 / 3, 8.0, 26 / 3}, A(1, ":"))
   end)

   it("are NaN for too few elements", function()
      local nan = numlu.nan
      for _, f in ipairs{var, std} do
         for _, dtype in ipairs{"bool", "int64", "float64", "complex128"} do
            local one = numlu.ones(1, {dtype = dtype})
            same(nan, f(one))
            same(0.0, f(one, {ddof = 0}))
            local A = numlu.ones(2, 3, {dtype = dtype})
            is("float64", {3}, {0.0, 0.0, 0.0}, f(A, 1))
            is("float64", {3}, {nan, nan, nan}, f(A, 1, {ddof = 2}))
            is("float64", {2}, {0.0, 0.0}, f(A, 2, {ddof = 2}))
         end
         -- NumPy gives inf here
         same(nan, f(numlu.array{1, 2}, {ddof = 2}))
         same(nan, f(numlu.array{1, 2}, {ddof = 3}))
         same(nan, f(numlu.array{1, 2}, {ddof = math.maxinteger}))
         same(nan, f(numlu.zeros(0), {ddof = 0}))
      end
   end)

   it("are real for complex arrays", function()
      local z = numlu.array{cmplx(1, 2), cmplx(1, -2), cmplx(4, 0)}
      same(7.0, z:var())
      same(math.sqrt(7), z:std(1))
      -- the distance does not change when the plane is turned
      same(7.0, z:mul(cmplx(0, 1)):var())
      same(7.0, z:real():var() + z:imag():var())
   end)

   it("add int64 and bool in float64", function()
      local big = numlu.array({math.maxinteger, math.mininteger}, I)
      same(2.0^127, big:var())
      same(2.0^126, big:var({ddof = 0}))
      same(0.25, numlu.array{true, false, true, false}:var({ddof = 0}))
      -- time stamps in ns: float64 rounds them to multiples of 256
      local t = numlu.array({1750000000000000001, 1750000000000000002,
                             1750000000000000003}, I)
      same(0.0, t:var())
      same(1.0, t:sub(t[1]):var())
   end)

   it("follow IEEE for NaN and infinities", function()
      local nan, inf = numlu.nan, math.huge
      for _, f in ipairs{var, std} do
         for _, x in ipairs{nan, inf, -inf} do
            same(nan, f(numlu.array{1, x, 2}))
            is("float64", {2}, {nan, 0.0},
               f(numlu.array{{x, 1}, {3, 1}}, 1))
            same(nan, f(numlu.array({cmplx(0, x), cmplx(1, 1)}, Z)))
         end
         same(inf, f(numlu.array{1e200, -1e200}))       -- overflow
         same(0.0, f(numlu.array{-0.0, 0.0}))
      end
   end)

   it("refuse a wrong ddof", function()
      local A = numlu.ones(2, 3)
      for name, f in pairs{var = var, std = std} do
         local p = "numlu." .. name .. ": "
         usage(p .. "option 'ddof' must be >= 0, got -1", f, A, {ddof = -1})
         usage(p .. "option 'ddof' must be an integer, got 1.5",
               f, A, 1, {ddof = 1.5})
         usage(p .. "option 'ddof' must be an integer, got string",
               f, A, 1, {ddof = "1"})
         usage(p .. "unknown option 'dof' (allowed: keepdims, out, nan, "
                  .. "mask, ddof)",
               f, A, {dof = 0})
      end
      usage("numlu.mean: unknown option 'ddof' (allowed: keepdims, out, "
               .. "nan, mask)",
            mean, A, {ddof = 0})
   end)
end)

describe("min, max, all, any and count", function()
   it("give NumPy's results, bit by bit", function()
      local lengths = read "minmax/lengths"
      -- f over the first elements of A and of a row of a matrix, against
      -- the file ref
      local function compare(f, A, ref)
         local n, what = #A, ref
         ref = read("minmax/" .. ref)
         local V = numlu.zeros(3, n, {dtype = A.dtype})
         V(2, ":"):assign(A)
         for k = 1, lengths.n do
            local m = lengths[k]
            local text = what .. " of " .. m
            same(ref[k], f(A({1, m})), text)
            same(ref[k], f(V(2, {1, m})), text .. ", a row")
            same(ref[k], (select(-1, f(V({2, 2}, {1, m})))),
                 text .. ", 1 x n")
            same(ref[k], f(V(":", {1, m}), 2)[2], text .. ", axis 2")
            same(ref[k], f(V({2, 2}, {1, m}):transpose(), 1,
                           {keepdims = true})[1], text .. ", axis 1")
         end
      end
      for _, dtype in ipairs{"complex64", "complex128",
                             table.unpack(REAL)} do
         local A = readArray("minmax/" .. dtype)
         assert.equals(dtype, A.dtype)
         compare(count, A, dtype .. "_count")
         if dtype:sub(1, 7) ~= "complex" then
            compare(min, A, dtype .. "_min")
            compare(max, A, dtype .. "_max")
            compare(minloc, A, dtype .. "_minloc")
            compare(maxloc, A, dtype .. "_maxloc")
         end
      end
      local M = readArray "minmax/bool"
      compare(numlu.all, M, "bool_all")
      compare(numlu.any, M:logical_not(), "bool_any")
   end)

   it("go along one axis or over all elements", function()
      local A = numlu.array{{4, 1, 3}, {2, 5, 6}}
      same(1.0, A:min())
      same(6.0, A:max())
      is("float64", {3}, {2.0, 1.0, 3.0}, A:min(1))
      is("float64", {2}, {1.0, 2.0}, A:min(2))
      is("float64", {3}, {4.0, 5.0, 6.0}, A:max(1))
      is("float64", {2}, {4.0, 6.0}, A:max(2))
      is("float64", {2, 1}, {4.0, 6.0}, A:max(2, KEEP))
      is("float64", {1, 1}, {6.0}, A:max(KEEP))
      local M = A:gt(2)                 -- {{true, false, true},
      same(false, M:all())              --  {false, true, true}}
      same(true, M:any())
      same(4, M:count())
      is("bool", {3}, {false, false, true}, M:all(1))
      is("bool", {2}, {false, false}, M:all(2))
      is("bool", {3}, {true, true, true}, M:any(1))
      is("bool", {1, 3}, {false, false, true}, M:all(1, KEEP))
      is("int64", {3}, {1, 1, 2}, M:count(1))
      is("int64", {2}, {2, 2}, M:count(2))
      is("int64", {1, 1}, {4}, M:count(KEEP))
      -- along the only axis a Lua value
      local x = numlu.array({3, 0, 5}, I)
      same(0, x:min(1))
      same(5, x:max(1))
      same(2, x:count(1))
      same(true, x:ge(0):all(1))
      is("int64", {1}, {5}, x:max(1, KEEP))
   end)

   it("have the result dtypes of the catalog", function()
      for _, dtype in ipairs(REAL) do
         local A = numlu.zeros(2, 3, {dtype = dtype})
         for _, f in ipairs{min, max} do
            assert.equals(dtype, f(A, 1).dtype)
            assert.equals(dtype, f(A, KEEP).dtype)
            same(A[1], f(A))
         end
      end
      for _, dtype in ipairs{"complex64", "complex128",
                             table.unpack(REAL)} do
         local A = numlu.zeros(2, 3, {dtype = dtype})
         assert.equals("int64", A:count(1).dtype)
         same(0, A:count())
      end
      -- unlike minimum, which computes bool as int64 (#93)
      local M = numlu.array{true, false}
      same(false, M:min())
      same(true, M:max())
      same(0, M:minimum(M)[2])
   end)

   it("keep every digit and the limits of the dtype", function()
      local A = numlu.array({math.maxinteger, math.maxinteger - 1,
                             math.mininteger, math.mininteger + 1}, I)
      same(math.maxinteger, A:max())
      same(math.mininteger, A:min())
      local U = numlu.array({0, 4294967295, 2147483648}, {dtype = "uint32"})
      same(4294967295, U:max())
      same(0, U:min())
      local F = numlu.array({0.1, -0.1}, {dtype = "float32"})
      same(F[1], F:max())
      same(F[2], F:min())
   end)

   it("have a value for no elements, but not min and max", function()
      local D = {dtype = "bool"}
      for name, e in pairs{all = true, any = false, count = 0} do
         local f = EVERY[name]
         local result = name == "count" and "int64" or "bool"
         same(e, f(numlu.zeros(0, D)))
         same(e, f(numlu.zeros(0, D), 1))
         is(result, {3}, {e, e, e}, f(numlu.zeros(3, 0, D), 2))
         is(result, {1, 1}, {e}, f(numlu.zeros(3, 0, D), KEEP))
         is(result, {0}, {}, f(numlu.zeros(3, 0, D), 1))
      end
      local E = numlu.zeros(3, 0)
      for name, f in pairs{min = min, max = max, minloc = minloc,
                           maxloc = maxloc} do
         local p = "numlu." .. name .. ": "
         usage(p .. "an array of shape 3x0 has no elements, so there is no "
                  .. "value", f, E)
         usage(p .. "an array of shape 3x0 has no elements, so there is no "
                  .. "value", f, E, KEEP)
         usage(p .. "axis 2 of an array of shape 3x0 has length 0, so there "
                  .. "is no value", f, E, 2)
         usage(p .. "axis 1 of an array of shape 0x0 has length 0, so there "
                  .. "is no value", f, numlu.zeros(0, 0), 1)
         usage(p .. "axis 1 of an array of shape 0 has length 0, so there is "
                  .. "no value", f, numlu.zeros(0), 1)
         usage(p .. "axis 2 of an array of shape 3x0 has length 0, so there "
                  .. "is no value", f, E, 2, {out = numlu.zeros(3)})
         -- empty only along the other axis
         local result = name:find("loc") and "int64" or "float64"
         is(result, {0}, {}, f(E, 1))
         is(result, {1, 0}, {}, f(E, 1, KEEP))
      end
   end)

   it("treat NaN and -0.0 by one rule", function()
      local nan, inf = numlu.nan, math.huge
      for _, dtype in ipairs{"float64", "float32"} do
         local D = {dtype = dtype}
         for at = 1, 200 do             -- at every place, also alone
            local A = numlu.ones(200, D)
            A[at] = nan
            same(nan, A:min())
            same(nan, A:max())
            same(200, A:count())
            same(nan, A({at, at}):min())
            same(nan, A({1, at}):max())
         end
         is(dtype, {2}, {nan, 1.0}, min(numlu.array({{nan, 1}, {2, 3}}, D),
                                        1))
         same(-inf, min(numlu.array({1, -inf, inf}, D)))
         same(inf, max(numlu.array({1, -inf, inf}, D)))
         -- equal: the first one counts, in short and in long arrays
         for _, n in ipairs{2, 300} do
            for at = 2, n, 7 do
               for _, z in ipairs{0.0, -0.0} do
                  local A = numlu.full(n, z, D)
                  A[at] = -z
                  same(z, A:min())
                  same(z, A:max())
                  A[1] = 1              -- the smallest is now A[2]
                  same(A[2], A:min())
                  A[1] = -1
                  same(A[2], A:max())
               end
            end
         end
      end
      same(1, numlu.array{0.0, -0.0, nan}:count())
      same(2, count(numlu.array({cmplx(0, 0), cmplx(0, 1), cmplx(nan, 0),
                                 cmplx(-0.0, -0.0)}, Z)))
   end)

   it("agree with the other functions", function()
      local A = numlu.seq(1, 24):reshape(4, 6)
      local B = A:add(1e-9)
      same(numlu.allclose(A, B), numlu.isclose(A, B):all())
      B:set(3, 4, 0)
      same(numlu.allclose(A, B), numlu.isclose(A, B):all())
      same(A:equal(A), A:eq(A):all())
      same(1, B:sub(A):abs():gt(1):count())
      local M = A:mod(5):lt(2)
      same(M:sum(), M:count())
      same(M:logical_not():any(), not M:all())
      same(24 - A:mod(5):eq(0):count(), A:mod(5):count())
   end)

   it("take {out} by the rules of the result dtype", function()
      local M = numlu.array{{true, false}, {true, true}}
      local B = numlu.zeros(2, {dtype = "bool"})
      assert.is_true(rawequal(B, M:all(1, {out = B})))
      is("bool", {2}, {true, false}, B)
      B = numlu.zeros(2, I)
      M:any(1, {out = B})
      is("int64", {2}, {1, 1}, B)
      B = numlu.zeros(2)
      M:count(1, {out = B})
      is("float64", {2}, {2.0, 1.0}, B)
      local S = numlu.array({{5, -3}, {7, 2}}, {dtype = "int16"})
      B = numlu.zeros(2, {dtype = "int16"})
      S:min(1, {out = B})
      is("int16", {2}, {5, -3}, B)
      S:max(2, {out = S(":", 2)})       -- in the array itself
      is("int16", {4}, {5, 7, 5, 7}, S:ravel())
      usage("numlu.max: option 'out' is an array of dtype float64, which "
               .. "does not take the int16 result",
            max, S, 1, {out = numlu.zeros(2)})
      usage("numlu.count: option 'out' is an array of dtype bool, which does "
               .. "not take the int64 result", count, M, 1,
            {out = numlu.zeros(2, {dtype = "bool"})})
   end)
end)

describe("minloc and maxloc", function()
   -- f(...) returns exactly these Lua integers
   local function places(want, ...)
      local got = table.pack(...)
      assert.equals(#want, got.n)
      for k = 1, #want do
         same(want[k], got[k])
      end
   end

   it("return one index for each axis", function()
      local A = numlu.array{{4, 1, 3}, {2, 5, 6}}
      places({1, 2}, A:minloc())
      places({2, 3}, A:maxloc())
      places({2, 3}, maxloc(A, nil, {}))
      places({3, 2}, A:transpose():maxloc())
      same(6.0, A(A:maxloc()))
      local x = numlu.array({3, 0, 5, 0, 5}, I)
      places({2}, x:minloc())
      places({3}, x:maxloc())
      places({3}, x:maxloc(1))
      same(5, x[x:maxloc()])
      -- an index counts in the view, not in the array behind it
      places({3}, x({5, 1, -1}):maxloc({}) + 2)
      places({1, 1, 1, 1}, numlu.zeros(1, 1, 1, 1):maxloc())
      local T = numlu.zeros(2, 3, 4)
      T:set(2, 1, 3, -1)
      places({2, 1, 3}, T:minloc())
      places({3, 1, 2}, T:permute(3, 2, 1):minloc())
      places({1, 3, 2}, T:permute(2, 3, 1):minloc())
      places({1, 1, 1}, T:permute(2, 3, 1):maxloc())
      -- as many as an array can have axes
      local shape, want = {}, {}
      for k = 1, 32 do
         shape[k] = k % 8 == 0 and 2 or 1
         want[k] = shape[k]
      end
      local W = numlu.seq(1, 16):reshape(table.unpack(shape))
      places(want, W:maxloc())
   end)

   it("return an int64 array along an axis", function()
      local A = numlu.array{{4, 1, 3}, {2, 5, 6}}
      is("int64", {3}, {2, 1, 1}, A:minloc(1))
      is("int64", {2}, {2, 1}, A:minloc(2))
      is("int64", {3}, {1, 2, 2}, A:maxloc(1))
      is("int64", {2}, {1, 3}, A:maxloc(2))
      is("int64", {1, 3}, {1, 2, 2}, A:maxloc(1, KEEP))
      is("int64", {2, 1}, {1, 3}, A:maxloc(2, KEEP))
      for _, dtype in ipairs(REAL) do
         local B = numlu.ones(2, 3, {dtype = dtype})
         if dtype == "bool" then
            B:set(1, 2, false)
         else
            B:set(1, 2, 0)
         end
         is("int64", {3}, {1, 1, 1}, B:minloc(1))
         is("int64", {3}, {1, 2, 1}, B:maxloc(1))
         places({1, 2}, B:minloc())
         places({1, 1}, B:maxloc())
      end
   end)

   it("keep the axes with {keepdims = true}", function()
      local A = numlu.array{{4, 1, 3}, {2, 5, 6}}
      local R = table.pack(A:maxloc(KEEP))      -- one array for each axis
      assert.equals(2, R.n)
      is("int64", {1, 1}, {2}, R[1])
      is("int64", {1, 1}, {3}, R[2])
      R = table.pack(A:ravel():maxloc(KEEP))
      assert.equals(1, R.n)
      is("int64", {1}, {6}, R[1])
      is("int64", {1}, {6}, A:ravel():maxloc(1, KEEP))
   end)

   it("give the first of equal elements in column order", function()
      local A = numlu.array{{2, 1, 7}, {1, 7, 1}}
      -- NumPy, in row order: (1, 2) and (1, 3)
      places({2, 1}, A:minloc())
      places({2, 2}, A:maxloc())
      -- whatever the layout is
      local C = A:copy({order = "C"})
      assert.is_false(C:isfortran())
      places({2, 1}, C:minloc())
      places({2, 2}, C:maxloc())
      places({2, 1}, A:transpose():copy():transpose():minloc())
      places({2, 1}, A({2, 1, -1}, ":"):copy()({2, 1, -1}, ":"):minloc())
      -- the transposed array has another column order
      places({2, 1}, A:transpose():minloc())
      places({3, 1}, A:transpose():maxloc())
      is("int64", {3}, {2, 1, 2}, C:minloc(1))
      is("int64", {2}, {2, 1}, C:minloc(2))
      -- signed zeros are equal
      places({1}, numlu.array{0.0, -0.0}:minloc())
      places({1}, numlu.array{-0.0, 0.0}:maxloc())
   end)

   it("give the place of the first NaN", function()
      local nan, inf = numlu.nan, math.huge
      for _, f in ipairs{minloc, maxloc} do
         for _, dtype in ipairs{"float64", "float32"} do
            local A = numlu.array({{1, -inf, nan}, {nan, inf, 0}},
                                  {dtype = dtype})
            places({2, 1}, f(A))
            places({2, 1}, f(A:copy({order = "C"})))
            places({3, 1}, f(A:transpose()))
            is("int64", {2}, {3, 1}, f(A, 2))
            same(2, f(A, 1)[1])
            same(1, f(A, 1)[3])
         end
      end
   end)

   it("give the place of min and max", function()
      local A = numlu.seq(1, 24):mul(7):mod(13):reshape(4, 6)
      for _, B in ipairs{A, A:transpose(), A({4, 1, -2}, {2, 6, 2})} do
         same(B:min(), B(B:minloc()))
         same(B:max(), B(B:maxloc()))
         local m, at = B:max(1), B:maxloc(1)
         for j = 1, #m do
            same(m[j], B(at[j], j))
         end
      end
   end)

   it("take {out} by the rules of an int64 result", function()
      local A = numlu.array({{4, 1, 3}, {2, 5, 6}}, I)
      local B = numlu.zeros(3)
      assert.is_true(rawequal(B, A:maxloc(1, {out = B})))
      is("float64", {3}, {1.0, 2.0, 2.0}, B)
      B = numlu.zeros(1, I)
      assert.is_true(rawequal(B, A(1, ":"):maxloc(
                                 1, {out = B, keepdims = true})))
      is("int64", {1}, {1}, B)
      A:maxloc(2, {out = A(":", 1)})    -- in the array itself
      is("int64", {6}, {1, 3, 1, 5, 3, 6}, A:ravel())
      usage("numlu.minloc: option 'out' is an array of dtype bool, which does "
               .. "not take the int64 result", minloc, A, 1,
            {out = numlu.zeros(3, {dtype = "bool"})})
   end)
end)

describe("{nan = 'omit'} and {mask = M} of a reduction", function()
   local nan, inf = numlu.nan, math.huge
   local OMIT = {nan = "omit"}

   it("give NumPy's results, bit by bit", function()
      local lengths = read "omit/lengths"
      for kind, names in pairs{
         float = {"sum", "prod", "count", "mean", "var", "std", "min", "max",
                  "minloc", "maxloc"},
         complex = {"sum", "prod", "count", "mean", "var", "std"}} do
         local A = readArray("omit/" .. kind)
         local n = #A
         local M = A:isnan():logical_not()
         -- numbers in the place of NaN, which only the mask hides
         local B = numlu.where(M, A, 1e6)
         local R = numlu.zeros(3, n, {dtype = A.dtype})
         local S = numlu.ones(3, n):gt(0)
         R(2, ":"):assign(B)
         S(2, ":"):assign(M)
         for _, name in ipairs(names) do
            local f = EVERY[name]
            local ref = read("omit/" .. kind .. "_" .. name)
            for k = 1, lengths.n do
               local m = lengths[k]
               local what = ("%s of %d %s"):format(name, m, kind)
               same(ref[k], f(A({1, m}), OMIT), what .. ", nan")
               same(ref[k], f(B({1, m}), {mask = M({1, m})}), what)
               same(ref[k], f(A({1, m}), 1, {mask = M({1, m}),
                                             nan = "omit"}), what .. ", both")
               same(ref[k], f(R(":", {1, m}), 2,
                              {mask = S(":", {1, m})})[2], what .. ", a row")
            end
         end
      end
   end)

   it("take the elements where the mask is true", function()
      local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
      local M = numlu.array{{true, false, true}, {false, false, true}}
      local K = {mask = M}
      same(10.0, A:sum(K))
      same(18.0, A:prod(nil, K))
      same(3, A:count(K))
      same(10 / 3, A:mean(K))
      is("float64", {3}, {1.0, 0.0, 9.0}, A:sum(1, K))
      is("float64", {2}, {4.0, 6.0}, A:sum(2, K))
      is("float64", {3}, {1.0, 1.0, 18.0}, A:prod(1, K))
      is("float64", {3}, {1.0, nan, 4.5}, A:mean(1, K))
      is("float64", {3}, {nan, nan, 4.5}, A:var(1, K))
      is("float64", {3}, {0.0, nan, 2.25}, A:var(1, {mask = M, ddof = 0}))
      is("float64", {3}, {1.0, nan, 3.0}, A:min(1, K))
      is("float64", {3}, {1.0, nan, 6.0}, A:max(1, K))
      is("int64", {3}, {1, 0, 1}, A:minloc(1, K))
      is("int64", {3}, {1, 0, 2}, A:maxloc(1, K))
      is("int64", {3}, {1, 0, 2}, A:count(1, K))
      is("float64", {1, 3}, {1.0, 0.0, 9.0},
         A:sum(1, {mask = M, keepdims = true}))
      is("float64", {1, 1}, {10.0}, A:sum{mask = M, keepdims = true})
      assert.same({2, 3}, {A:maxloc(K)})
      assert.same({1, 1}, {A:minloc(K)})
      -- as the option of the example in the reference
      is("float64", {3}, {4.0, 5.0, 4.5}, A:mean(1, {mask = A:gt(2)}))
      -- bool arrays, with a mask that hides what would decide
      local T = numlu.array{true, false, true}
      same(true, T:all{mask = T})
      same(false, T:any{mask = T:logical_not()})
      same(2, T:sum{mask = T})
      same(1.0, T:mean{mask = T})
      -- the layout of the mask does not matter
      is("float64", {3}, {1.0, 0.0, 9.0},
         A:sum(1, {mask = M:transpose():copy():transpose()}))
   end)

   it("leave out NaN, but not infinities", function()
      local x = numlu.array{nan, 3, inf, nan, -1}
      same(inf, x:sum(OMIT))
      same(-inf, x:prod(OMIT))
      same(-1.0, x:min(OMIT))
      same(inf, x:max(OMIT))
      same(5, x:minloc(OMIT))
      same(3, x:maxloc(OMIT))
      same(3, x:count(OMIT))
      same(5, x:count())
      same(1.0, x:mean{nan = "omit", mask = x:ne(inf)})
      -- a NaN that the mask selects stays NaN
      same(nan, x:sum{mask = x:ne(inf)})
      same(nan, x:max{mask = x:ne(inf)})
      same(1, x:maxloc{mask = x:ne(inf)})
      -- a complex value is NaN if one of its parts is
      local z = numlu.array{cmplx(1, 2), cmplx(nan, 1), cmplx(1, nan),
                            cmplx(3, -1)}
      same(cmplx(4, 1), z:sum(OMIT))
      same(cmplx(2, 0.5), z:mean(OMIT))
      same(2, z:count(OMIT))
      -- what is left out is not computed with
      same(cmplx(inf, 0), numlu.array{cmplx(5, 5), cmplx(inf, 0)}:prod{
         mask = numlu.array{false, true}})
      -- dtypes without NaN have nothing to leave out
      same(6, numlu.array({1, 2, 3}, I):sum(OMIT))
      same(false, numlu.array{true, false}:all(OMIT))
      same(1, numlu.array({1, 2, 3}, {dtype = "int16"}):min(OMIT))
      -- float32 has
      local s = numlu.array({nan, 2, 3}, {dtype = "float32"})
      same(2.0, s:min(OMIT))
      same(3, s:maxloc(OMIT))
      same(2, s:count(OMIT))
   end)

   it("have a value where nothing is left", function()
      local A = numlu.array{{nan, 1}, {nan, 3}}
      local none = A:gt(5)
      for name, want in pairs{sum = 0.0, prod = 1.0, mean = nan, var = nan,
                              std = nan, min = nan, max = nan, minloc = 0,
                              maxloc = 0, count = 0} do
         local f = EVERY[name]
         same(want, f(A, 1, OMIT)[1], name)
         same(want, f(A(":", 1), OMIT), name)
         same(want, f(A(":", 1), 1, OMIT), name)
         same(want, f(A, {mask = none}), name)
         same(want, f(A, {mask = none, keepdims = true})[1], name)
      end
      assert.same({0, 0}, {A:minloc{mask = none}})
      assert.same({0, 0, 0}, {numlu.ones(2, 3, 4):maxloc{
         mask = numlu.zeros(2, 3, 4):ne(0)}})
      same(true, none:all{mask = none})
      same(false, none:any{mask = none})
      local z = numlu.array{cmplx(nan, 0)}
      same(cmplx(0, 0), z:sum(OMIT))
      same(cmplx(1, 0), z:prod(OMIT))
      same(cmplx(nan, nan), z:mean(OMIT))
   end)

   it("are an error for min and max that cannot be NaN", function()
      for name, f in pairs{min = min, max = max} do
         for _, dtype in ipairs(REAL) do
            if dtype ~= "float64" then
               local B = numlu.ones(2, 3, {dtype = dtype})
               local M = numlu.array{{1, 0, 0}, {1, 0, 1}}:gt(0)
               local out = numlu.ones(3, {dtype = dtype})
               usage(("numlu.%s: option 'mask' leaves no element along axis "
                         .. "1 for some place of the result, which is an "
                         .. "error for dtype %s; A:astype(\"float64\") gives "
                         .. "NaN there"):format(name, dtype), f, B, 1,
                     {mask = M, out = out})
               assert.array_equal(numlu.ones(3, {dtype = dtype}), out)
               usage(("numlu.%s: option 'mask' leaves no element, which is "
                         .. "an error for dtype %s; A:astype(\"float64\") "
                         .. "gives NaN"):format(name, dtype), f, B,
                     {mask = M:logical_xor(M), nan = dtype ~= "float32"
                         and "omit" or nil})
               assert.equals(dtype, f(B, 2, {mask = M}).dtype)
            end
         end
      end
      local S = numlu.array({{nan, 1}}, {dtype = "float32"})
      local M = S:eq(1)
      usage("numlu.min: option 'nan' leaves no element along axis 1 for "
               .. "some place of the result, which is an error for dtype "
               .. 'float32; A:astype("float64") gives NaN there',
            min, S, 1, OMIT)
      usage("numlu.max: the options 'nan' and 'mask' leave no element, "
               .. "which is an error for dtype float32; "
               .. 'A:astype("float64") gives NaN',
            max, S(1, ":"), 1, {nan = "omit", mask = M(1, ":"):logical_not()})
      is("float64", {2}, {nan, 1.0}, S:astype("float64"):min(1, OMIT))
   end)

   it("keep the rules for empty arrays", function()
      local E = numlu.zeros(0, 3)
      local none = E:gt(0)
      same(0.0, E:sum{mask = none, nan = "omit"})
      is("float64", {3}, {nan, nan, nan}, E:mean(1, {mask = none}))
      is("float64", {0}, {}, E:max(2, {mask = none}))
      for _, name in ipairs{"min", "max", "minloc", "maxloc"} do
         usage("numlu." .. name .. ": an array of shape 0x3 has no elements, "
                  .. "so there is no value", EVERY[name], E, {mask = none})
         usage("numlu." .. name .. ": axis 1 of an array of shape 0x3 has "
                  .. "length 0, so there is no value", EVERY[name], E, 1,
               OMIT)
      end
   end)

   it("go with {out}, also into the mask", function()
      local A = numlu.array{{1, nan}, {2, 5}}
      local S = numlu.zeros(2)
      assert.is_true(rawequal(S, A:sum(1, {out = S, nan = "omit"})))
      is("float64", {2}, {3.0, 5.0}, S)
      A:sum(1, {out = A(2, ":"), mask = A:gt(1)})
      is("float64", {4}, {1.0, 2.0, nan, 5.0}, A:ravel())
      local M = numlu.array{{true, false}, {true, true}}
      local N = numlu.array{{false, true}, {true, true}}
      N:all(1, {out = M(1, ":"), mask = M})
      is("bool", {4}, {false, true, true, true}, M:ravel())
   end)

   it("refuse a wrong value", function()
      local A = numlu.ones(2, 3)
      for name, f in pairs(EVERY) do
         local p = "numlu." .. name .. ": option "
         local B = onesFor(name, 2, 3)
         usage(p .. "'nan' must be 'omit', got 'skip'", f, B,
               {nan = "skip"})
         usage(p .. "'nan' must be a string, got boolean", f, B, 1,
               {nan = true})
         usage(p .. "'mask' must be an array, got boolean", f, B, 1,
               {mask = true})
         usage(p .. "'mask' has dtype float64, it must be bool; M:ne(0) "
                  .. "gives a bool array", f, B, {mask = A})
         usage(p .. "'mask' has shape 3, the array has shape 2x3; they must "
                  .. "be the same", f, B, 1, {mask = numlu.ones(3):gt(0)})
         usage(p .. "'mask' has shape 1x3, the array has shape 2x3; they "
                  .. "must be the same", f, B, {mask = numlu.ones(1, 3):gt(0)})
      end
      usage("numlu.sum: option 'mask' has shape 2x1, the array has shape 2; "
               .. "they must be the same", sum, numlu.ones(2),
            {mask = numlu.ones(2, 1):gt(0)})
      local M = A:gt(0)
      M:free()
      usage("numlu.sum: option 'mask' is an array that has been released "
               .. "(A:free(), <close> or its finalizer)", sum, A, {mask = M})
      usage("numlu.cumsum: unknown option 'nan' (allowed: out)",
            numlu.cumsum, A, 1, OMIT)
   end)
end)

describe("cumsum and cumprod", function()
   local cumsum, cumprod = numlu.cumsum, numlu.cumprod
   local CUM = {cumsum = cumsum, cumprod = cumprod}

   it("are functions and methods", function()
      for name, f in pairs(CUM) do
         assert.is_function(rawget(numlu, name))
         assert.equals(f, rawget(mt, name))
      end
   end)

   it("give NumPy's results, bit by bit", function()
      for _, kind in ipairs{"float", "complex", "int", "bool"} do
         for name, f in pairs(CUM) do
            local ref = read(kind .. "_" .. name)
            local A = readArray(kind)({1, ref.n})
            local what = name .. " " .. kind
            assert.equals(RESULT.sum[A.dtype], ref.dtype)
            is(ref.dtype, {ref.n}, ref, f(A), what)
            is(ref.dtype, {ref.n}, ref, f(A, 1), what .. ", axis 1")
            -- backwards in memory
            is(ref.dtype, {ref.n}, ref,
               f(A({ref.n, 1, -1}):copy()({ref.n, 1, -1})), what)
            -- one of few rows and one of many
            for _, m in ipairs{2, 9} do
               local R = numlu.zeros(m, ref.n, {dtype = A.dtype})
               R(2, ":"):assign(A)
               is(ref.dtype, {ref.n}, ref, f(R, 2)(2, ":"),
                  what .. ", a row")
               is(ref.dtype, {ref.n}, ref, f(R:transpose(), 1)(":", 2),
                  what .. ", a column")
            end
         end
      end
   end)

   it("go along one axis and keep the shape", function()
      local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
      is("float64", {2, 3}, {1.0, 5.0, 2.0, 7.0, 3.0, 9.0}, A:cumsum(1))
      is("float64", {2, 3}, {1.0, 4.0, 3.0, 9.0, 6.0, 15.0}, A:cumsum(2))
      is("float64", {2, 3}, {1.0, 4.0, 2.0, 10.0, 3.0, 18.0}, A:cumprod(1))
      is("float64", {2, 3}, {1.0, 4.0, 2.0, 20.0, 6.0, 120.0},
         A:cumprod(2.0))
      is("float64", {2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0},
         numlu.ones(6):cumsum():reshape(2, 3))
      local T = numlu.ones(2, 3, 4)
      for axis = 1, 3 do
         local S = T:cumsum(axis)
         assert.same({2, 3, 4}, S.shape)
         for i = 1, 2 do
            for j = 1, 3 do
               for k = 1, 4 do
                  assert.equals(({i, j, k})[axis], S(i, j, k))
               end
            end
         end
      end
      -- for 1-D the axis, nil or nothing
      local x = numlu.array({1, 2, 3}, I)
      for _, R in ipairs{x:cumsum(), x:cumsum(1), x:cumsum(nil),
                         x:cumsum({}), x:cumsum(nil, {}), x:cumsum(1, nil)} do
         is("int64", {3}, {1, 3, 6}, R)
      end
      -- a new array, also for one element
      local one = numlu.array{5}
      local R = one:cumsum()
      R[1] = 7
      same(5.0, one[1])
   end)

   it("end with the value of the reduction", function()
      local A = numlu.array({{3, -1, 4}, {1, 5, -9}, {2, 6, 5}}, I)
      for axis = 1, 2 do
         assert.array_equal(A:sum(axis),
                            A:cumsum(axis):permute(3 - axis, axis)(
                               ":", 3))
         assert.array_equal(A:prod(axis),
                            A:cumprod(axis):permute(3 - axis, axis)(
                               ":", 3))
      end
   end)

   it("count, and wrap around in int64", function()
      local M = numlu.array{true, false, true, true}
      is("int64", {4}, {1, 1, 2, 3}, M:cumsum())
      is("int64", {4}, {1, 0, 0, 0}, M:cumprod())
      local big = numlu.array({math.maxinteger, 1, 1}, I)
      is("int64", {3}, {math.maxinteger, math.mininteger,
                        math.mininteger + 1}, big:cumsum())
      is("int64", {2}, {math.maxinteger, -2},
         numlu.array({math.maxinteger, 2}, I):cumprod())
   end)

   it("follow IEEE for NaN, infinities and -0.0", function()
      local nan, inf = numlu.nan, math.huge
      is("float64", {4}, {1.0, nan, nan, nan},
         numlu.array{1, nan, 2, 3}:cumsum())
      is("float64", {4}, {1.0, inf, inf, nan},
         numlu.array{1, inf, 2, -inf}:cumsum())
      is("float64", {3}, {2.0, 0.0, nan}, numlu.array{2, 0, inf}:cumprod())
      -- the first value is the first element itself
      is("float64", {3}, {-0.0, -0.0, 0.0},
         numlu.array{-0.0, -0.0, 0.0}:cumsum())
      is("float64", {2, 1}, {-0.0, nan},
         numlu.array{{-0.0}, {nan}}:cumsum(2))
   end)

   it("give an empty array for no elements", function()
      for _, f in pairs(CUM) do
         for dtype, result in pairs(RESULT.sum) do
            local D = {dtype = dtype}
            is(result, {0}, {}, f(numlu.zeros(0, D)))
            is(result, {3, 0}, {}, f(numlu.zeros(3, 0, D), 1))
            is(result, {3, 0}, {}, f(numlu.zeros(3, 0, D), 2))
         end
      end
   end)

   it("take {out}, also the array itself", function()
      local A = numlu.array({{1, 2, 3}, {4, 5, 6}}, I)
      for _, dtype in ipairs{"int64", "float64", "complex128"} do
         local B = numlu.zeros(2, 3, {dtype = dtype})
         assert.is_true(rawequal(B, A:cumsum(2, {out = B})))
         assert.array_equal(numlu.array({{1, 3, 6}, {4, 9, 15}},
                                        {dtype = dtype}), B)
      end
      local x = numlu.array{1, 2, 3, 4}
      assert.is_true(rawequal(x, x:cumsum({out = x})))
      is("float64", {4}, {1.0, 3.0, 6.0, 10.0}, x)
      -- another part of the same array
      x:cumsum({out = x({4, 1, -1})})
      is("float64", {4}, {20.0, 10.0, 4.0, 1.0}, x)
      x({1, 3}):cumsum({out = x({2, 4})})
      is("float64", {4}, {20.0, 20.0, 30.0, 34.0}, x)
      local p = "numlu.cumsum: option 'out' "
      usage(p .. "has shape 3x2, the result has shape 2x3",
            cumsum, A, 1, {out = numlu.zeros(3, 2)})
      usage(p .. "is an array of dtype bool, which does not take the int64 "
               .. "result", cumsum, A, 1,
            {out = numlu.zeros(2, 3, {dtype = "bool"})})
      usage(p .. "is a read-only array; A:copy() gives one that can be "
               .. "written", cumsum, A, 1, {out = A:readonly()})
      usage(p .. "must be an array, got number", cumsum, A, 1, {out = 1})
   end)

   it("need the axis for two or more axes", function()
      for name, f in pairs(CUM) do
         local p = "numlu." .. name .. ": "
         usage(p .. "shape 1x800 needs an axis: A:" .. name .. "(1) runs "
                  .. "down each column, A:" .. name .. "(2) along each row",
               f, numlu.ones(1, 800))
         usage(p .. "shape 2x3x4 needs an axis: A:" .. name .. "(k) runs "
                  .. "along axis k, k = 1..3", f, numlu.ones(2, 3, 4),
               {out = numlu.ones(2, 3, 4)})
         local A = numlu.ones(2, 3)
         usage(p .. "axis 0: axes are 1..2 (axes count from 1)", f, A, 0)
         usage(p .. "axis -1: axes are 1..2; the last axis is A.ndim",
               f, A, -1)
         usage(p .. "axis 2: the only axis is 1", f, A:ravel(), 2)
      end
   end)

   it("refuse other arguments and storage types", function()
      local A = numlu.ones(2, 3)
      usage("bad argument #2 to '?' (number has no integer representation)",
            cumsum, A, 1.5)
      usage("bad argument #2 to '?' (axis or options table expected, got "
               .. "string)", cumsum, A, "1")
      usage("bad argument #3 to '?' (options table expected, got number)",
            cumsum, A, 1, 2)
      usage("bad argument #3 to '?' (nothing follows the options table)",
            cumsum, A:ravel(), {}, 1)
      usage("bad argument #1 to '?' (numlu.array expected, got number)",
            cumprod, 5)
      usage("numlu.cumsum: unknown option 'keepdims' (allowed: out)",
            cumsum, A, 1, KEEP)
      for name, f in pairs(CUM) do
         for _, dtype in ipairs(STORAGE) do
            usage(("numlu.%s: %s is a storage type and does not compute; "
                      .. 'convert with A:astype("%s")'):format(
                      name, dtype, dtype == "complex64" and "complex128"
                      or "float64"), f, numlu.ones(2, {dtype = dtype}))
         end
      end
   end)
end)

describe("{out = B} of a reduction", function()
   it("takes the result and is returned", function()
      local A = numlu.array({{1, 2, 3}, {4, 5, 6}}, I)
      for _, dtype in ipairs{"int64", "float64", "complex128"} do
         local B = numlu.zeros(3, {dtype = dtype})
         assert.is_true(rawequal(B, A:sum(1, {out = B})))
         assert.array_equal(numlu.array({5, 7, 9}, {dtype = dtype}), B)
      end
      local B = numlu.zeros(2, 1)
      assert.is_true(rawequal(B, A:mean(2, {out = B, keepdims = true})))
      is("float64", {2, 1}, {2.0, 5.0}, B)
      B = numlu.zeros(1, I)
      numlu.array({2, 3}, I):prod(1, {out = B, keepdims = true})
      is("int64", {1}, {6}, B)
   end)

   it("may be a part of the array", function()
      local A = numlu.array{{1, 2}, {3, 4}}
      A:sum(2, {out = A(":", 1)})
      is("float64", {4}, {3.0, 7.0, 2.0, 4.0}, A:ravel())
      A:sum(1, {out = A(2, ":")})
      is("float64", {4}, {3.0, 10.0, 2.0, 6.0}, A:ravel())
   end)

   it("needs a result that is an array", function()
      local B = numlu.zeros(1)
      for name, f in pairs(EVERY) do
         local A = onesFor(name, 2, 3)
         local none = "numlu." .. name .. ": option 'out' needs an axis; the "
            .. "result over all elements is a Lua value"
         usage(none, f, A, {out = B})
         usage(none, f, A, nil, {out = B})
         usage(none, f, A, {out = numlu.zeros(1, 1), keepdims = true})
         usage("numlu." .. name .. ": option 'out': along the only axis the "
                  .. "result is a Lua value; {keepdims = true} makes it an "
                  .. "array of length 1", f, A:ravel(), 1, {out = B})
      end
      assert.equals(0.0, B[1])
   end)

   it("has exactly the shape and a dtype for the result", function()
      local A = numlu.ones(2, 3)
      usage("numlu.sum: option 'out' has shape 2, the result has shape 3",
            sum, A, 1, {out = numlu.zeros(2)})
      usage("numlu.sum: option 'out' has shape 3, the result has shape 1x3",
            sum, A, 1, {out = numlu.zeros(3), keepdims = true})
      usage("numlu.mean: option 'out' has shape 1x3, the result has shape 3",
            mean, A, 1, {out = numlu.zeros(1, 3)})
      usage("numlu.sum: option 'out' is an array of dtype int64, which does "
               .. "not take the float64 result",
            sum, A, 1, {out = numlu.zeros(3, I)})
      usage("numlu.prod: option 'out' is an array of dtype float32, which "
               .. "does not take the float64 result: a storage type meets "
               .. "only its own dtype",
            prod, A, 1, {out = numlu.zeros(3, {dtype = "float32"})})
      usage("numlu.sum: option 'out' is a read-only array; A:copy() gives "
               .. "one that can be written",
            sum, A, 1, {out = numlu.zeros(3):readonly()})
   end)
end)

describe("a reduction refuses", function()
   local A = numlu.ones(2, 3)

   it("an axis that does not exist", function()
      for name, f in pairs(EVERY) do
         local p = "numlu." .. name .. ": axis "
         local B = onesFor(name, 2, 3)
         usage(p .. "0: axes are 1..2 (axes count from 1)", f, B, 0)
         usage(p .. "-1: axes are 1..2; the last axis is A.ndim", f, B, -1)
         usage(p .. "3: axes are 1..2", f, B, 3, KEEP)
         usage(p .. "2: the only axis is 1", f, B:ravel(), 2)
      end
   end)

   it("another argument", function()
      usage("bad argument #2 to '?' (number has no integer representation)",
            sum, A, 1.5)
      usage("bad argument #2 to '?' (axis or options table expected, got "
               .. "string)", sum, A, "1")
      usage("bad argument #2 to '?' (axis or options table expected, got "
               .. "numlu.array)", sum, A, A)
      usage("bad argument #2 to '?' (axis or options table expected, got "
               .. "boolean)", sum, A, true)
      usage("bad argument #2 to '?' (expected an array or an options table, "
               .. "got a plain table; use numlu.array{...})", sum, A, {1, 2})
      usage("bad argument #3 to '?' (options table expected, got number)",
            sum, A, 1, 2)
      usage("bad argument #3 to '?' (nothing follows the options table)",
            sum, A, KEEP, 1)
      usage("bad argument #1 to '?' (numlu.array expected, got number)",
            sum, 5)
   end)

   it("an unknown option", function()
      usage("numlu.sum: unknown option 'keepdim' (allowed: keepdims, out, "
               .. "nan, mask)", sum, A, 1, {keepdim = true})
      usage("numlu.mean: option 'keepdims' must be a boolean, got number",
            mean, A, {keepdims = 1})
      usage("numlu.sum: option 'out' must be an array, got number",
            sum, A, 1, {out = 1})
   end)

   it("numbers where it needs truth values", function()
      for _, name in ipairs{"all", "any"} do
         for _, dtype in ipairs{"int64", "float64", "complex128",
                                table.unpack(STORAGE)} do
            usage(("numlu.%s: needs a bool array, got %s; A:ne(0) gives "
                      .. "one"):format(name, dtype), EVERY[name],
                  numlu.ones(2, 2, {dtype = dtype}))
         end
      end
   end)

   it("complex values where it compares", function()
      for _, name in ipairs{"min", "max", "minloc", "maxloc"} do
         for _, dtype in ipairs{"complex64", "complex128"} do
            usage("numlu." .. name .. ": is not defined for complex values; "
                     .. "A:real() and A:abs() give real ones", EVERY[name],
                  numlu.ones(2, {dtype = dtype}), 1)
         end
      end
   end)

   it("storage types where it computes", function()
      for name, f in pairs(COMPUTE) do
         for _, dtype in ipairs(STORAGE) do
            local S = numlu.ones(2, 2, {dtype = dtype})
            usage(("numlu.%s: %s is a storage type and does not compute; "
                      .. 'convert with A:astype("%s")'):format(
                      name, dtype, dtype == "complex64" and "complex128"
                      or "float64"), f, S, 1)
         end
      end
   end)
end)
