-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- reduce_spec.lua - the reductions sum, prod and mean (task red-sum; API
-- catalog sections 7 and 21, design sections 5, 8 and 11, #24, #26, #61,
-- #72, #92, #94, #138, #196, #222, #277) against NumPy's results in
-- test/data/reduce (gen_reference.py), bit by bit, and against the rules
-- for axis, {keepdims}, {out}, empty arrays and storage types. The walk in
-- every layout is checked in test/c/test_core_reduce.c, memory errors and
-- references in process/elem_spec.lua.

require "nlspec"
local numlu = require "numlu"
local npy = require "npy"
require "numlu.testing"

local mt = rawget(numlu, "__array_mt")
local dataDir = debug.getinfo(1, "S").source:sub(2)
   :gsub("[^/\\]*$", "") .. "../data/reduce/"
local cmplx = numlu.complex.cmplx
local cmt = numlu.complex
local sum, prod, mean = numlu.sum, numlu.prod, numlu.mean
local FUNCS = {sum = sum, prod = prod, mean = mean}
local I = {dtype = "int64"}
local Z = {dtype = "complex128"}
local KEEP = {keepdims = true}

-- API catalog, section 21
local RESULT = {
   sum = {bool = "int64", int64 = "int64", float64 = "float64",
          complex128 = "complex128"},
   mean = {bool = "float64", int64 = "float64", float64 = "float64",
           complex128 = "complex128"},
}
RESULT.prod = RESULT.sum
-- what the functions give for no elements (NaN is "nan" below)
local EMPTY = {
   sum = {int64 = 0, float64 = 0.0, complex128 = cmplx(0, 0)},
   prod = {int64 = 1, float64 = 1.0, complex128 = cmplx(1, 0)},
   mean = {float64 = numlu.nan, complex128 = cmplx(numlu.nan, numlu.nan)},
}
local STORAGE = {"int8", "uint8", "int16", "uint16", "int32", "uint32",
                 "float32", "complex64"}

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
   local t, err = npy.read(dataDir .. name .. ".npy")
   assert.is_table(t, err)
   return t
end

local function readArray(name)
   local t = read(name)
   return numlu.array(table.move(t, 1, t.n, 1, {}), {dtype = t.dtype})
end

describe("sum, prod and mean", function()
   it("are functions and methods", function()
      for name, f in pairs(FUNCS) do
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
         for name, f in pairs(FUNCS) do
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
      for name, f in pairs(FUNCS) do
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
      for name, f in pairs(FUNCS) do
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
      local A, B = numlu.ones(2, 3), numlu.zeros(1)
      for name, f in pairs(FUNCS) do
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
      for name, f in pairs(FUNCS) do
         local p = "numlu." .. name .. ": axis "
         usage(p .. "0: axes are 1..2 (axes count from 1)", f, A, 0)
         usage(p .. "-1: axes are 1..2; the last axis is A.ndim", f, A, -1)
         usage(p .. "3: axes are 1..2", f, A, 3, KEEP)
         usage(p .. "2: the only axis is 1", f, A:ravel(), 2)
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
      usage("numlu.sum: unknown option 'keepdim' (allowed: keepdims, out)",
            sum, A, 1, {keepdim = true})
      usage("numlu.mean: option 'keepdims' must be a boolean, got number",
            mean, A, {keepdims = 1})
      usage("numlu.sum: option 'out' must be an array, got number",
            sum, A, 1, {out = 1})
   end)

   it("storage types", function()
      for name, f in pairs(FUNCS) do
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
