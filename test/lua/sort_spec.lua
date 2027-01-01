-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- sort_spec.lua - sort, argsort, unique, searchsorted and diff (task
-- sel-sort; API catalog sections 8 and 21, design sections 5, 8 and 11,
-- #61, #70, #92, #95, #152, #179, #216, #222, #283) against NumPy's
-- results in test/data/sort (gen_reference.py), bit by bit, and against the
-- rules for the axis, NaN, signed zeros, equal elements, empty arrays and
-- storage types. Lengths and layouts are checked at length in
-- test/c/test_core_sort.c, memory errors and references in
-- process/elem_spec.lua.

require "nlspec"
local numlu = require "numlu"
local npy = require "npy"
require "numlu.testing"

local mt = rawget(numlu, "__array_mt")
local dataDir = debug.getinfo(1, "S").source:sub(2)
   :gsub("[^/\\]*$", "") .. "../data/sort/"
local cmplx = numlu.complex.cmplx
local nan, inf = numlu.nan, math.huge
local sort, argsort, unique = numlu.sort, numlu.argsort, numlu.unique
local searchsorted, diff = numlu.searchsorted, numlu.diff
local I = {dtype = "int64"}
local RIGHT = {side = "right"}
local REAL = {"bool", "int8", "uint8", "int16", "uint16", "int32", "uint32",
              "int64", "float32", "float64"}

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
   local p = msg:match("^[^\n]-sort_spec%.lua:%d+: ")
   assert.is_not_nil(p, msg)
   msg = msg:sub(#p + 1):gsub("^(bad argument #%d to )'[^']*'", "%1'?'")
   assert.equals(text, msg)
end

-- a value as text: the bits of floats (any NaN), the integer subtype
local function bitsOf(v)
   if math.type(v) == "float" then
      return v ~= v and "nan" or ("float %a"):format(v)
   end
   return (math.type(v) or type(v)) .. " " .. tostring(v)
end

-- R has the dtype, the shape and, in column order, the elements
local function is(dtype, shape, elements, R, what)
   assert.is_true(numlu.isarray(R), what)
   assert.equals(dtype, R.dtype, what)
   assert.same(shape, R.shape, what)
   assert.equals(#elements, #R, what)
   for k = 1, #R do
      local want, got = bitsOf(elements[k]), bitsOf(R[k])
      if want ~= got then             -- an assertion for each takes long
         assert.equals(want, got, (what or "") .. " element " .. k)
      end
   end
end

local function read(name)
   local t, err = npy.read(dataDir .. name .. ".npy")
   assert.is_table(t, err)
   return t
end

local function toArray(t)
   local A = numlu.array(table.move(t, 1, t.n, 1, {}), {dtype = t.dtype})
   return #t.shape == 2 and A:reshape(t.shape[1], t.shape[2]) or A
end

-- R is what the file has
local function isFile(name, R, what)
   local t = read(name)
   is(t.dtype, t.shape, t, R, (what or "") .. name)
end

-- the elements of a 1-D array in every layout: as they are, with a gap, and
-- backwards in memory
local function layouts(A)
   local n = #A
   local V = numlu.zeros(3 * n, {dtype = A.dtype})
   V({1, 3 * n, 3}):assign(A)
   return {plain = A, gap = V({1, 3 * n, 3}), back = A:flip(1):copy():flip(1)}
end

describe("sort, argsort, unique, searchsorted and diff", function()
   it("are functions and methods", function()
      for _, name in ipairs{"sort", "argsort", "unique", "searchsorted",
                            "diff"} do
         assert.is_function(rawget(numlu, name))
         assert.equals(rawget(numlu, name), rawget(mt, name))
      end
   end)

   it("give NumPy's results for every dtype, bit by bit", function()
      for _, dtype in ipairs(REAL) do
         local A = toArray(read(dtype))
         local C = A:copy()
         for name, V in pairs(layouts(A)) do
            local what = name .. ": "
            isFile(dtype .. "_sort", V:sort(), what)
            isFile(dtype .. "_sort", V:sort(1), what)
            isFile(dtype .. "_argsort", V:argsort(), what)
            isFile(dtype .. "_unique", V:unique(), what)
            -- as the rows of a matrix
            local M = numlu.zeros(2, #A, {dtype = dtype})
            M(2, ":"):assign(V)
            isFile(dtype .. "_sort", M:sort(2)(2, ":"), what)
            isFile(dtype .. "_argsort", M:argsort(2)(2, ":"), what)
         end
         assert.array_equal(C, A)               -- unchanged
      end
   end)

   it("give NumPy's places of a search", function()
      for _, dtype in ipairs(REAL) do
         local ref = read(dtype .. "_search")
         local want = toArray(ref)
         local V = toArray(read(dtype .. "_values"))
         for name, a in pairs(layouts(toArray(read(dtype .. "_sort")))) do
            for name2, v in pairs(layouts(V)) do
               local what = ("%s %s %s"):format(dtype, name, name2)
               assert.array_equal(want(":", 1), a:searchsorted(v), what)
               assert.array_equal(want(":", 2), a:searchsorted(v, RIGHT),
                                  what)
            end
            if dtype ~= "bool" then             -- no Lua number is a bool
               local same = true
               for k = 1, #V do
                  same = same and want(k, 1) == a:searchsorted(V[k])
                     and want(k, 2) == a:searchsorted(V[k], RIGHT)
               end
               assert.is_true(same, dtype .. " " .. name .. " numbers")
            end
         end
      end
   end)

   it("go along one axis as in NumPy", function()
      local M = toArray(read "matrix")
      for axis = 1, 2 do
         for _, V in ipairs{M, M:transpose():copy():transpose(),
                            M:flip(1):copy():flip(1)} do
            isFile("matrix_sort" .. axis, sort(V, axis))
            isFile("matrix_argsort" .. axis, argsort(V, axis))
            isFile("matrix_diff" .. axis, diff(V, axis))
         end
      end
      -- three axes: each column along the second one by itself
      local T = numlu.zeros(3, 8, 5)
      for j = 1, 5 do
         T(":", ":", j):assign(M({3 * j, 3 * j + 2}, {j, j + 7}))
      end
      local S, P, D = T:sort(2), T:argsort(2), T:diff(2)
      assert.same({3, 8, 5}, P.shape)
      assert.same({3, 7, 5}, D.shape)
      for i = 1, 3 do
         for j = 1, 5 do
            local x = T(i, ":", j)
            assert.array_equal(x:sort(), S(i, ":", j))
            assert.array_equal(x:argsort(), P(i, ":", j))
            assert.array_equal(x:diff(), D(i, ":", j))
         end
      end
   end)

   it("need the axis for two or more axes (#216, #222)", function()
      local A = numlu.zeros(3, 4)
      for name, f in pairs{sort = sort, argsort = argsort, diff = diff} do
         usage(("numlu.%s: shape 3x4 needs an axis: A:%s(1) runs down each "
                   .. "column, A:%s(2) along each row")
                  :format(name, name, name), f, A)
         usage(("numlu.%s: axis 3: axes are 1..2"):format(name), f, A, 3)
         usage(("numlu.%s: axis 0: axes are 1..2 (axes count from 1)")
                  :format(name), f, A, 0)
         usage("bad argument #2 to '?' (number expected, got string)", f, A,
               "1")
         -- a column is a matrix too, a 1-D array has only one axis
         assert.is_false((pcall(f, numlu.zeros(3, 1))))
         assert.is_true((pcall(f, A(":", 1))))
         assert.array_equal(f(A, 2), f(A, 2.0, nil, nil))
         usage(("numlu.%s: axis 2: the only axis is 1"):format(name), f,
               A(":", 1), 2)
      end
   end)

   it("refuse further arguments and tell what to do", function()
      local A = numlu.zeros(3, 4)
      local b = A(":", 1)
      local turn = "numlu.sort: takes only the array and the axis; "
         .. "A:sort(k):flip(k) gives the descending order"
      usage(turn, sort, A, 1, true)
      usage(turn, sort, b, nil, "descend")
      usage(turn, sort, A, 1, nil, {})
      usage("numlu.argsort: takes only the array and the axis; "
               .. "A:neg():argsort(k) gives the places for the descending "
               .. "order", argsort, A, 1, {out = b})
      usage("numlu.diff: takes only the array and the axis; "
               .. "A:diff(k):diff(k) gives the second differences", diff, A,
            1, 2)
      usage("numlu.unique: takes no argument besides the array; the result "
               .. "is always 1-D; A(\":\", k):unique() gives the values of "
               .. "column k", unique, A, 1)
      -- what the texts advise
      local x = numlu.array{2, nan, 3, 1}
      is("float64", {4}, {nan, 3.0, 2.0, 1.0}, x:sort():flip(1))
      is("int64", {4}, {3, 1, 4, 2}, x:neg():argsort())
      is("float64", {2}, {2.0, 2.0}, numlu.array{1, 4, 9, 16}:diff():diff())
   end)

   it("have no order for complex values", function()
      local text = "is not defined for complex values; A:real() and "
         .. "A:abs() give real ones"
      for _, dtype in ipairs{"complex64", "complex128"} do
         local Z = numlu.zeros(3, {dtype = dtype})
         usage("numlu.sort: " .. text, sort, Z)
         usage("numlu.argsort: " .. text, argsort, Z, 1)
         usage("numlu.unique: " .. text, unique, Z)
         usage("numlu.searchsorted: " .. text, searchsorted, Z, 1)
         usage("numlu.searchsorted: is not defined for complex values",
               searchsorted, numlu.ones(3), Z)
      end
      usage("numlu.searchsorted: is not defined for complex values",
            searchsorted, numlu.ones(3), cmplx(1, 0))
   end)

   it("take only arrays", function()
      for _, f in ipairs{sort, argsort, unique, searchsorted, diff} do
         usage("bad argument #1 to '?' (numlu.array expected, got number)",
               f, 3, 1)
         usage("bad argument #1 to '?' (numlu.array expected, got a plain "
                  .. "table; use numlu.array{...})", f, {1, 2}, 1)
      end
   end)

   it("accept arrays without elements", function()
      for _, dtype in ipairs(REAL) do
         local opts = {dtype = dtype}
         local none = numlu.zeros(0, opts)
         is(dtype, {0}, {}, none:sort())
         is("int64", {0}, {}, none:argsort())
         is(dtype, {0}, {}, none:unique())
         is(dtype, {0}, {}, numlu.zeros(3, 0, 2, opts):unique())
         is(dtype, {3, 0}, {}, numlu.zeros(3, 0, opts):sort(1))
         is(dtype, {3, 0}, {}, numlu.zeros(3, 0, opts):sort(2))
         is("int64", {3, 0}, {}, numlu.zeros(3, 0, opts):argsort(2))
         is("int64", {2, 0}, {},
            numlu.zeros(4, opts):searchsorted(numlu.zeros(2, 0, opts)))
         is("int64", {2}, {1, 1}, none:searchsorted(numlu.ones(2, opts)))
      end
      assert.equals(1, numlu.zeros(0):searchsorted(5))
      assert.equals(1, numlu.zeros(0):searchsorted(nan, RIGHT))
      is("float64", {0}, {}, numlu.zeros(0):diff())
      is("float64", {0}, {}, numlu.ones(1):diff())
      is("float64", {0, 3}, {}, numlu.zeros(0, 3):diff(1))
      is("float64", {0, 2}, {}, numlu.zeros(0, 3):diff(2))
      is("int64", {3, 0}, {}, numlu.ones(3, 1, I):diff(2))
   end)
end)

describe("sort and argsort", function()
   it("put NaN last and keep the order of equal elements", function()
      local x = numlu.array{0.0, nan, inf, -0.0, 1, -inf, nan, 0.0, 1}
      is("float64", {9}, {-inf, 0.0, -0.0, 0.0, 1.0, 1.0, inf, nan, nan},
         x:sort())
      is("int64", {9}, {6, 1, 4, 8, 5, 9, 3, 2, 7}, x:argsort())
      is("int64", {3}, {1, 2, 3}, numlu.full(3, nan):argsort())
   end)

   it("fit together: x[p[k]] is element k of the sorted array", function()
      local x = numlu.seq(1, 2000):mul(7919):mod(641)   -- many equal ones
      local s, p = x:sort(), x:argsort()
      local good = true
      for k = 1, #x do
         good = good and s[k] == x[p[k]]
            and (k == 1 or s[k - 1] < s[k]
                    or s[k - 1] == s[k] and p[k - 1] < p[k])
      end
      assert.is_true(good)
   end)

   it("keep int64 values exact", function()
      local big = 1 << 53
      local x = numlu.array({big + 1, big, math.maxinteger, math.mininteger,
                             big + 2}, I)
      is("int64", {5}, {math.mininteger, big, big + 1, big + 2,
                        math.maxinteger}, x:sort())
      is("int64", {5}, {4, 2, 1, 5, 3}, x:argsort())
   end)

   it("give a new array that can be written", function()
      local x = numlu.array{2, 1}:readonly()
      local s = x:sort()
      s[1] = 7
      is("float64", {2}, {2.0, 1.0}, x)
      is("float64", {2}, {7.0, 2.0}, s)
   end)
end)

describe("unique", function()
   it("gives every value once, in one axis", function()
      local A = numlu.array{{3, nan, 1}, {1, nan, 3}}
      is("float64", {3}, {1.0, 3.0, nan}, unique(A))
      is("float64", {3}, {1.0, 3.0, nan}, unique(A:transpose()))
      is("float64", {1}, {nan}, unique(numlu.full(2, 2, nan)))
      is("bool", {2}, {false, true}, unique(A:gt(1)))
      is("bool", {1}, {true}, unique(A:eq(A):logical_or(true)))
      is("int64", {4}, {1, 2, 3, 4}, unique(numlu.array({4, 2, 1, 3}, I)))
   end)

   it("keeps the first of equal elements in column order", function()
      local A = numlu.array{{0.0, -0.0}, {1, 0.0}}
      for _, V in ipairs{A, A:transpose():copy():transpose(),
                         A:flip(2):copy():flip(2)} do
         is("float64", {2}, {0.0, 1.0}, unique(V))
         is("float64", {2}, {-0.0, 1.0}, unique(V:flip(2)))
         is("float64", {2}, {0.0, 1.0}, unique(V:transpose()))
      end
   end)

   it("gives back the memory of the elements that are gone", function()
      local A = numlu.ones(1000, 10)
      collectgarbage()
      local before = numlu.memstats().live_bytes
      local u = unique(A)
      assert.equals(1, #u)
      assert.is_true(numlu.memstats().live_bytes - before < 1000)
   end)
end)

describe("searchsorted", function()
   local a = numlu.array{10, 20, 20, 30, nan}

   it("gives a Lua integer for a number", function()
      for v, want in pairs{[5] = {1, 1}, [10] = {1, 2}, [20] = {2, 4},
                           [25.5] = {4, 4}, [30] = {4, 5}, [inf] = {5, 5},
                           [-inf] = {1, 1}} do
         assert.equals(bitsOf(want[1]), bitsOf(searchsorted(a, v)))
         assert.equals(want[1], a:searchsorted(v, {}))
         assert.equals(want[1], a:searchsorted(v, {side = "left"}))
         assert.equals(want[2], a:searchsorted(v, RIGHT))
      end
      assert.equals(5, a:searchsorted(nan))
      assert.equals(6, a:searchsorted(nan, RIGHT))
      local z = numlu.array{-0.0, 0.0}
      assert.equals(1, z:searchsorted(0.0))
      assert.equals(3, z:searchsorted(-0.0, RIGHT))
   end)

   it("gives an int64 array of the shape of v", function()
      local v = numlu.array{{20, nan}, {5, 30}, {31, 10}}
      is("int64", {3, 2}, {2, 1, 5, 5, 4, 1}, searchsorted(a, v))
      is("int64", {3, 2}, {4, 1, 5, 6, 5, 2}, searchsorted(a, v, RIGHT))
      is("int64", {2, 3}, {2, 5, 1, 4, 5, 1},
         searchsorted(a, v:transpose()))
      assert.array_equal(a:searchsorted(v),
                         a({5, 1, -1}):copy():flip(1):searchsorted(v))
   end)

   it("compares bool and int64 exactly, with float64 in float64",
      function()
         local big = 1 << 53
         local n = numlu.array({0, 1, big, big + 1, big + 2}, I)
         assert.equals(4, n:searchsorted(big + 1))
         is("int64", {2}, {4, 5},
            n:searchsorted(numlu.array({big + 1, big + 2}, I)))
         assert.equals(3, n:searchsorted(big + 0.0))
         assert.equals(5, n:searchsorted(big + 0.0, RIGHT)) -- as by lt
         assert.equals(5, n:searchsorted(numlu.array{big + 0.0}, RIGHT)[1])
         assert.equals(2, n:searchsorted(0.5))
         is("int64", {2}, {1, 2}, n:searchsorted(numlu.array{0, 1}:ne(0)))
         is("int64", {3}, {1, 2, 3}, numlu.array{0, 1}:ne(0):searchsorted(
            numlu.array({0, 1, 2}, I)))
         assert.equals(2, numlu.array{0, 1}:ne(0):searchsorted(0.5))
         is("int64", {2}, {3, 1},
            numlu.array{0.5, 1, 1.5}:searchsorted(numlu.array({2, 0}, I))
               :sub(numlu.array({1, 0}, I)))
      end)

   it("compares a storage type with numbers and its own dtype", function()
      local b = numlu.array({-5, 0, 7}, {dtype = "int8"})
      assert.equals(3, b:searchsorted(6.5))
      assert.equals(4, b:searchsorted(1000))    -- not in the range of int8
      assert.equals(1, b:searchsorted(-1e300))
      assert.equals(4, b:searchsorted(nan))
      local f = numlu.array({0.1, 0.2}, {dtype = "float32"})
      assert.equals(1, f:searchsorted(0.1))     -- rounded to float32
      assert.equals(2, f:searchsorted(0.1, RIGHT))
      is("int64", {1}, {2}, f:searchsorted(numlu.array({0.2},
                                                 {dtype = "float32"})))
      usage("numlu.searchsorted: dtypes int8 and float64 cannot be combined: "
               .. "a storage type meets only its own dtype; convert int8 "
               .. "with A:astype(\"float64\")", searchsorted, b, a)
      usage("numlu.searchsorted: dtypes float64 and int8 cannot be combined: "
               .. "a storage type meets only its own dtype; convert int8 "
               .. "with A:astype(\"float64\")", searchsorted, a, b)
   end)

   it("checks its arguments", function()
      usage("numlu.searchsorted: a sorted 1-D array is needed, got shape 2x3",
            searchsorted, numlu.zeros(2, 3), 1)
      usage("numlu.searchsorted: option 'side' must be 'left' or 'right', "
               .. "got 'both'", searchsorted, a, 1, {side = "both"})
      usage("numlu.searchsorted: unknown option 'sid' (allowed: side)",
            searchsorted, a, 1, {sid = "left"})
      usage("bad argument #3 to '?' (options table expected, got string)",
            searchsorted, a, 1, "right")
      for v, got in pairs{[true] = "boolean", x = "string"} do
         usage("bad argument #2 to '?' (numlu.array, number or complex "
                  .. "value expected, got " .. got .. ")", searchsorted, a, v)
      end
   end)

   it("gives some place in an array that is not sorted", function()
      local x = numlu.seq(1, 100):mul(37):mod(101)
      local p = x:searchsorted(x)
      assert.is_true(p:min() >= 1 and p:max() <= 101)
   end)
end)

describe("diff", function()
   it("gives NumPy's differences", function()
      isFile("int64_diff", toArray(read "int64"):diff())
      isFile("bool_diff", toArray(read "bool"):diff(1))
      local z = numlu.array{cmplx(1, 2), cmplx(4, 0)}:diff()
      assert.equals("complex128", z.dtype)
      assert.equals(cmplx(3, -2), z[1])
   end)

   it("wraps int64 around and keeps the float64 rules", function()
      is("int64", {1}, {math.mininteger},
         numlu.array({-1, math.maxinteger}, I):diff())
      is("float64", {3}, {inf, nan, nan}, numlu.array{1, inf, inf, nan}
         :diff())
   end)

   it("refuses the storage types", function()
      for _, dtype in ipairs{"int8", "uint8", "int16", "uint16", "int32",
                             "uint32", "float32", "complex64"} do
         usage(("numlu.diff: %s is a storage type and does not compute; "
                   .. "convert with A:astype(\"%s\")"):format(dtype,
                  dtype == "complex64" and "complex128" or "float64"),
               diff, numlu.zeros(1, {dtype = dtype}))
      end
   end)
end)
