-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- select_spec.lua - take, put, pack and nonzero (task sel-index; API
-- catalog section 8, design sections 5, 7 and 8, #73, #99, #138, #149,
-- #151, #196, #217, #284) against NumPy's results in test/data/select
-- (gen_reference.py), bit by bit, and against the rules for indices, masks,
-- shapes, dtypes and shared memory. {mask = M} of assign and fill is in
-- write_spec.lua. Lengths and layouts are checked at length in
-- test/c/test_core_select.c, memory errors and references in
-- process/elem_spec.lua.

require "nlspec"
local numlu = require "numlu"
local npy = require "npy"
require "numlu.testing"

local mt = rawget(numlu, "__array_mt")
local dataDir = debug.getinfo(1, "S").source:sub(2)
   :gsub("[^/\\]*$", "") .. "../data/select/"
local cmplx = numlu.complex.cmplx
local nan = numlu.nan
local take, put, pack = numlu.take, numlu.put, numlu.pack
local nonzero = numlu.nonzero
local maxint, minint = math.maxinteger, math.mininteger
local I = {dtype = "int64"}
local ALL = {"bool", "int8", "uint8", "int16", "uint16", "int32", "uint32",
             "int64", "float32", "float64", "complex64", "complex128"}
local RELEASED = "has been released (A:free(), <close> or its finalizer)"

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
   local p = msg:match("^[^\n]-select_spec%.lua:%d+: ")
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

-- the same elements in other layouts: as they are, with gaps, backwards
-- along the last axis, and with the axes the other way round in memory
local function layouts(A)
   local shape = A.shape
   local wide, every = {}, {}
   for k, n in ipairs(shape) do
      wide[k], every[k] = 2 * n + 1, {2, 2 * n, 2}
   end
   local W = numlu.zeros(wide, {dtype = A.dtype})(table.unpack(every))
   W:assign(A)
   local T = A
   if #shape == 2 then
      T = A:transpose():copy():transpose()
   end
   return {plain = A, gaps = W, back = A:flip(#shape):copy():flip(#shape),
           turned = T}
end

describe("take, put, pack and nonzero", function()
   it("are functions and methods", function()
      for _, name in ipairs{"take", "put", "pack", "nonzero"} do
         assert.is_function(rawget(numlu, name))
         assert.equals(rawget(numlu, name), rawget(mt, name))
      end
   end)

   it("give NumPy's results for every dtype, bit by bit", function()
      local idx, mask = toArray(read("idx")), toArray(read("mask"))
      local rows, cols = toArray(read("rows")), toArray(read("cols"))
      local M = layouts(mask)
      for _, dtype in ipairs(ALL) do
         local A = toArray(read(dtype))
         local C = A:copy()
         for name, V in pairs(layouts(A)) do
            local what = name .. ": "
            isFile(dtype .. "_take", V:take(idx), what)
            isFile(dtype .. "_take", V:take(layouts(idx)[name]), what)
            isFile(dtype .. "_rows", V:take(rows, 1), what)
            isFile(dtype .. "_cols", V:take(cols, 2), what)
            isFile(dtype .. "_pack", V:pack(mask), what)
            isFile(dtype .. "_pack", V:pack(M[name]), what)
            local P = V:copy()
            local T = V:take(idx)
            P:put(idx, T:ravel():flip(1))
            isFile(dtype .. "_put", P, what)
            -- pack is take of the true places
            is(dtype, {mask:count()}, V:pack(mask):totable(),
               V:take(mask:ravel():nonzero()), what)
         end
         assert.array_equal(C, A)               -- unchanged
         for name, V in pairs(layouts(C)) do
            V:put(idx, A:take(idx):ravel():flip(1))
            isFile(dtype .. "_put", V, name .. ": ")
         end
      end
   end)

   it("fill and assign with a mask as np.copyto does", function()
      local mask = toArray(read("mask"))
      for _, dtype in ipairs(ALL) do
         local A = toArray(read(dtype))
         for name, M in pairs(layouts(mask)) do
            local V = layouts(A)[name]
            V:fill(A[1], {mask = M})
            isFile(dtype .. "_fill", V, name .. ": ")
            A = toArray(read(dtype))
            V = layouts(A)[name]
            V:assign(A:flip(2), {mask = mask})
            isFile(dtype .. "_assign", V, name .. ": ")
            A = toArray(read(dtype))
         end
      end
   end)

   it("find NumPy's places of the true elements", function()
      local want = toArray(read("nonzero"))
      for name, M in pairs(layouts(toArray(read("mask")))) do
         local i, j = M:nonzero()
         assert.array_equal(want(":", 1), i, name)
         assert.array_equal(want(":", 2), j, name)
         isFile("linear", M:ravel():nonzero(), name .. ": ")
      end
   end)
end)

describe("numlu.take", function()
   local A = numlu.array{{1, 4, 7}, {2, 5, 8}, {3, 6, 9}}

   it("has the shape of the indices without an axis", function()
      is("float64", {3}, {9.0, 1.0, 1.0}, A:take({9, 1, 1}))
      is("float64", {3}, {9.0, 1.0, 1.0}, take(A, numlu.array({9, 1, 1}, I)))
      is("float64", {2, 2}, {1.0, 3.0, 2.0, 4.0},
         A:take(numlu.array({{1, 2}, {3, 4}}, I)))
      is("float64", {1}, {5.0}, A:take({5}, nil))
      is("float64", {1}, {5.0}, A:take({5}, nil, nil))
   end)

   it("puts the shape of the indices in the place of the axis", function()
      is("float64", {2, 3}, {3.0, 1.0, 6.0, 4.0, 9.0, 7.0},
         A:take({3, 1}, 1))
      is("float64", {3, 1}, {4.0, 5.0, 6.0}, A:take({2}, 2))
      local B = numlu.seq(1, 24):reshape(2, 3, 4)
      local idx = numlu.array({{3, 1}, {2, 2}, {1, 3}, {1, 1}, {3, 3}}, I)
      local R = B:take(idx, 2)
      assert.same({2, 5, 2, 4}, R.shape)
      local same = true
      for i = 1, 2 do
         for p = 1, 5 do
            for q = 1, 2 do
               for k = 1, 4 do
                  same = same and R(i, p, q, k) == B(i, idx(p, q), k)
               end
            end
         end
      end
      assert.is_true(same)
   end)

   it("sorts rows and selects them by a condition", function()
      local M = numlu.array{{3, 30}, {1, 10}, {-2, 20}}
      is("float64", {3, 2}, {-2.0, 1.0, 3.0, 20.0, 10.0, 30.0},
         M:take(M(":", 1):argsort(), 1))
      is("float64", {2, 2}, {3.0, 1.0, 30.0, 10.0},
         M:take(M(":", 1):gt(0):nonzero(), 1))
   end)

   it("always returns an array of its own", function()
      local x = numlu.array{1, 2, 3}
      local y = x:take({1, 2, 3})
      y:fill(0)
      is("float64", {3}, {1.0, 2.0, 3.0}, x)
      local r = x:readonly():take({2})
      r[1] = 5                                  -- not read-only
      assert.equals(2.0, x[2])
   end)

   it("works without elements", function()
      is("float64", {0}, {}, A:take({}))
      is("float64", {0, 3}, {}, A:take({}, 1))
      is("float64", {3, 0}, {}, A:take(numlu.zeros(0, I), 2))
      local E = numlu.zeros(0, 3)
      is("float64", {0}, {}, E:take({}))
      is("float64", {0, 2}, {}, E:take({3, 1}, 2))
      usage("numlu.take: idx[1] is 1: axis 1 has length 0", take, E, {1}, 1)
      usage("numlu.take: idx[1] is 1: the array has no elements", take, E,
            {1})
      -- the indices count although the result has no elements
      usage("numlu.take: idx[2] is 4: axis 2 has length 3", take, E, {3, 4},
            2)
   end)

   it("names the first index that does not exist (#217)", function()
      usage("numlu.take: idx[2] is 10: the array has 9 elements", take, A,
            {1, 10, 0})
      usage("numlu.take: idx[1] is 2: the array has 1 element", take,
            numlu.ones(1), {2})
      usage("numlu.take: idx[3] is 0: indices count from 1", take, A,
            {1, 9, 0, -1})
      usage("numlu.take: idx[1] is -1: nothing counts from the end; the last "
               .. "element is A[#A]", take, A, {-1})
      usage("numlu.take: idx[1] is -1: nothing counts from the end; the last "
               .. "index is A:size(2) (here 3)", take, A, {-1}, 2)
      usage("numlu.take: idx[1] is 0: indices count from 1", take, A, {0}, 2)
      usage("numlu.take: idx[2] is 4: axis 1 has length 3", take, A, {1, 4},
            1)
      for _, k in ipairs{maxint, minint} do
         assert.has_error(function() A:take({k}) end)
         assert.has_error(function() A:take({1, k}, 2) end)
      end
      -- in an index array the place counts in column order
      local idx = numlu.array({{1, 1}, {1, 12}, {77, 1}}, I)
      usage("numlu.take: idx[3] is 77: the array has 9 elements", take, A,
            idx)
   end)

   it("takes int64 indices only", function()
      usage("numlu.take: the index array has dtype float64, it must be "
               .. "int64; idx:astype(\"int64\") converts it", take, A,
            numlu.array{1, 2})
      usage("numlu.take: the index array has dtype int32, it must be "
               .. "int64; idx:astype(\"int64\") converts it", take, A,
            numlu.array({1, 2}, {dtype = "int32"}))
      usage("numlu.take: the indices are a bool array; A:pack(M) gives the "
               .. "elements where M is true", take, A, A:gt(3))
      usage("numlu.take: the indices are a single number; A[k] gives one "
               .. "element, a slice A(k, \":\") one row", take, A, 3)
      for _, v in ipairs{"1", true, print} do
         usage("bad argument #2 to '?' (int64 array or table of indices "
                  .. "expected, got " .. type(v) .. ")", take, A, v)
      end
      usage("bad argument #2 to '?' (value expected)", take, A)
   end)

   it("reads a table of integers", function()
      is("float64", {2}, {1.0, 2.0}, A:take({1.0, 2.0}))
      usage("numlu.take: idx[2] is 2.5, not an integer", take, A, {1, 2.5})
      usage("numlu.take: idx[1] is a string, not an integer", take, A, {"1"})
      usage("numlu.take: idx[1] is a table, not an integer", take, A,
            {{1, 2}})
      usage("numlu.take: idx[2] is nil; a list has no holes", take, A,
            {1, nil, 3})
      usage("numlu.take: idx has the key 'axis'; a list of indices has the "
               .. "integers 1 ... n as keys", take, A, {1, 2, axis = 1})
      usage("numlu.take: idx has the key 0; a list of indices has the "
               .. "integers 1 ... n as keys", take, A, {[0] = 1, 2})
      -- read raw
      local quiet = setmetatable({2}, {
         __index = function() error("called") end,
         __len = function() error("called") end})
      is("float64", {1}, {2.0}, A:take(quiet))
   end)

   it("checks the axis and its other arguments", function()
      usage("numlu.take: axis 3: axes are 1..2", take, A, {1}, 3)
      usage("numlu.take: takes only the array, the indices and the axis; the "
               .. "result is always a new array", take, A, {1}, 1,
            {out = A})
      usage("bad argument #1 to '?' (numlu.array expected, got a plain "
               .. "table; use numlu.array{...})", take, {1}, {1})
      local many = {}
      for k = 1, 32 do
         many[k] = 1
      end
      local B = numlu.ones(many)
      usage("numlu.take: the result would have 33 axes; an array has at "
               .. "most 32", take, B, numlu.array({{1}}, I), 1)
      assert.equals(32, B:take({1}, 32).ndim)
      assert.equals(1, B:take({1}).ndim)
      local X, k = numlu.ones(3), numlu.ones(3, I)
      k:free()
      usage("numlu.take: argument #2 is an array that " .. RELEASED, take, X,
            k)
      X:free()
      usage("numlu.take: argument #1 is an array that " .. RELEASED, take, X,
            {1})
   end)
end)

describe("numlu.put", function()
   it("writes one value or as many as there are indices", function()
      local x = numlu.zeros(5)
      assert.equals(0, select("#", x:put({1, 5}, 7)))
      put(x, numlu.array({2, 3}, I), numlu.array{0.5, 1.5})
      is("float64", {5}, {7.0, 0.5, 1.5, 0.0, 7.0}, x)
      local M = numlu.zeros(2, 2)
      M:put({4, 1, 2}, numlu.array{{1}, {2}, {3}})      -- any shape
      is("float64", {2, 2}, {2.0, 3.0, 0.0, 1.0}, M)
      M:put(numlu.array({{1, 2}, {3, 4}}, I), numlu.array{5, 6, 7, 8})
      is("float64", {2, 2}, {5.0, 7.0, 6.0, 8.0}, M)
      M:put({}, 9)
      M:put({}, numlu.zeros(0))
      is("float64", {2, 2}, {5.0, 7.0, 6.0, 8.0}, M)
      M:put({1}, 3, nil)
      assert.equals(3.0, M[1])
   end)

   it("keeps the later value of an index that comes twice", function()
      local x = numlu.zeros(3)
      x:put({2, 1, 2, 2}, numlu.array{1, 2, 3, 4})
      is("float64", {3}, {2.0, 4.0, 0.0}, x)
   end)

   it("writes through a view", function()
      local A = numlu.zeros(3, 4)
      A({1, 3, 2}, {4, 1, -1}):put({1, 4, 8}, numlu.array{1, 2, 3})
      assert.equals(1.0, A(1, 4))
      assert.equals(2.0, A(3, 3))
      assert.equals(3.0, A(3, 1))
      assert.equals(6.0, A:sum())
   end)

   it("converts by the rule of A[k] = v (#61, #151)", function()
      local k = numlu.zeros(3, I)
      k:put({1, 2}, 3.0)
      k:put({3}, numlu.array({true}))
      is("int64", {3}, {3, 3, 1}, k)
      usage("numlu.put: the value is 1.5, which has no integer "
               .. "representation for int64", put, k, {1}, 1.5)
      usage("numlu.put: dtype float64 does not go into int64; convert "
               .. "values with values:astype(\"int64\")", put, k, {1},
            numlu.array{1})
      local z = numlu.zeros(2, {dtype = "complex128"})
      z:put({2}, cmplx(1, 2))
      z:put({1}, numlu.array{4})
      assert.equals(cmplx(1, 2), z[2])
      assert.equals(cmplx(4, 0), z[1])
      local b = numlu.zeros(2, {dtype = "bool"})
      b:put({2}, true)
      is("bool", {2}, {false, true}, b)
      local f = numlu.zeros(2, {dtype = "float32"})
      f:put({1, 2}, 1e300)
      f:put({1}, numlu.array({0.5}, {dtype = "float32"}))
      is("float32", {2}, {0.5, math.huge}, f)
      usage("numlu.put: dtype float64 does not go into float32: a storage "
               .. "type meets only its own dtype; convert values with "
               .. "values:astype(\"float32\")", put, f, {1}, numlu.array{1})
      is("int64", {3}, {3, 3, 1}, k)
   end)

   it("writes nothing after an error", function()
      local x = numlu.zeros(3)
      usage("numlu.put: idx[2] is 4: the array has 3 elements", put, x,
            {1, 4}, 5)
      usage("numlu.put: idx[3] is -1: nothing counts from the end; the last "
               .. "element is A[#A]", put, x, {1, 2, -1}, numlu.ones(3))
      usage("numlu.put: idx[1] is 0: indices count from 1", put, x, {0}, 1)
      usage("numlu.put: idx[1] is 1: the array has no elements", put,
            numlu.zeros(0), {1}, 1)
      usage("numlu.put: there are 2 indices, but values has 3 elements", put,
            x, {1, 2}, numlu.ones(3))
      usage("numlu.put: there are 2 indices, but values has 1 element; the "
               .. "Lua value values[1] goes to every index", put, x, {1, 2},
            numlu.ones(1))
      usage("numlu.put: the indices are a bool array; A:fill(x, {mask = M}) "
               .. "and A:assign(B, {mask = M}) write where M is true", put,
            x, x:eq(0), 1)
      usage("numlu.put: the indices are a single number; A[k] = v writes one "
               .. "element", put, x, 1, 1)
      usage("numlu.put: takes only the array, the indices and the values",
            put, x, {1}, 1, {mode = "clip"})
      usage("numlu.put: the array is read-only; A:copy() gives one that can "
               .. "be written", put, x:readonly(), {1}, 1)
      usage("bad argument #3 to '?' (value expected)", put, x, {1})
      usage("bad argument #3 to '?' (numlu.array expected, got a plain "
               .. "table; use numlu.array{...})", put, x, {1}, {1})
      assert.has_error(function() x:put({1}, "1") end)
      assert.has_error(function() x:put({1}, nil) end)
      is("float64", {3}, {0.0, 0.0, 0.0}, x)
   end)

   it("reads values from the memory of the array before it writes (#99)",
      function()
         local x = numlu.array({1, 2, 3, 4, 5, 6}, I)
         x:put({1, 2, 3, 4, 5, 6}, x:flip(1))
         is("int64", {6}, {6, 5, 4, 3, 2, 1}, x)
         x({2, 6}):put({1, 2, 3, 4, 5}, x({1, 5}))
         is("int64", {6}, {6, 6, 5, 4, 3, 2}, x)
      end)

   it("reads the indices from the memory of the array before it writes "
         .. "(#138)", function()
      local x = numlu.array({3, 1, 2, 4}, I)
      x:put(x, 4)
      is("int64", {4}, {4, 4, 4, 4}, x)
      x = numlu.array({2, 3, 4, 1}, I)
      x:put(x, numlu.array({10, 20, 30, 40}, I))
      is("int64", {4}, {40, 10, 20, 30}, x)
      x = numlu.array({2, 3, 4, 1}, I)
      x:put(x, x)
      is("int64", {4}, {1, 2, 3, 4}, x)
   end)
end)

describe("numlu.pack", function()
   it("gives the elements in column order, always in one axis", function()
      local A = numlu.array{{1, -2}, {-3, 4}}
      is("float64", {2}, {-3.0, -2.0}, A:pack(A:lt(0)))
      is("float64", {0}, {}, pack(A, A:gt(9)))
      is("float64", {4}, {1.0, -3.0, -2.0, 4.0}, A:pack(A:lt(9), nil))
      is("float64", {0}, {}, numlu.zeros(0, 3):pack(
            numlu.zeros(0, 3, {dtype = "bool"})))
      local B = A:gt(0)
      is("bool", {2}, {true, true}, B:pack(B))
   end)

   it("takes a bool array of exactly the shape (#149)", function()
      local A = numlu.ones(2, 3)
      usage("numlu.pack: the mask has dtype float64, it must be bool; "
               .. "M:ne(0) gives a bool array", pack, A, A)
      for _, shape in ipairs{{2, 1}, {3, 2}, {6}, {2, 3, 1}} do
         usage(("numlu.pack: the mask has shape %s, the array has shape 2x3; "
                   .. "they must be the same")
                  :format(table.concat(shape, "x")), pack, A,
               numlu.full(shape, true))
      end
      usage("numlu.pack: takes only the array and the mask; "
               .. "A:take(m:nonzero(), k) selects along axis k", pack, A,
            A:gt(0), 1)
      usage("bad argument #2 to '?' (numlu.array expected, got a plain "
               .. "table; use numlu.array{...})", pack, A, {true})
      usage("bad argument #2 to '?' (numlu.array expected, got no value)",
            pack, A)
   end)
end)

describe("numlu.nonzero", function()
   it("returns one index array for each axis", function()
      assert.equals(1, select("#", nonzero(numlu.ones(3))))
      assert.equals(3, select("#", nonzero(numlu.zeros(2, 3, 4))))
      local A = numlu.seq(1, 24):reshape(2, 3, 4)
      local i, j, k = A:mod(5):eq(0):nonzero()
      is("int64", {4}, {1, 2, 1, 2}, i)
      is("int64", {4}, {3, 2, 2, 1}, j)
      is("int64", {4}, {1, 2, 3, 4}, k)
      local e, f = numlu.zeros(0, 3):nonzero()
      is("int64", {0}, {}, e)
      is("int64", {0}, {}, f)
      assert.equals(32, select("#", numlu.ones(table.move(
         numlu.ones(32, I):totable(), 1, 32, 1, {})):nonzero()))
   end)

   it("finds what count counts, in every dtype", function()
      for _, dtype in ipairs(ALL) do
         local x = numlu.zeros(70, {dtype = dtype})
         is("int64", {0}, {}, x:nonzero())
         local one = dtype == "bool" or 1
         x[3], x[64], x[70] = one, one, one
         is("int64", {3}, {3, 64, 70}, x:nonzero(), dtype)
         assert.equals(3, x:count())
      end
      is("int64", {2}, {2, 4},
         numlu.array{0.0, nan, -0.0, 1e-320}:nonzero())
      is("int64", {2}, {1, 2},
         numlu.array{cmplx(0, 1), cmplx(nan, 0), cmplx(0, 0)}:nonzero())
   end)

   it("gives linear indices of the 1-D copy", function()
      local A = numlu.array{{0, 5}, {3, 0}}
      local k = A:ravel():nonzero()
      is("int64", {2}, {2, 3}, k)
      A:put(k, numlu.array{1, 2})
      is("float64", {2, 2}, {0.0, 1.0, 2.0, 0.0}, A)
      usage("numlu.nonzero: takes no argument besides the array; "
               .. "M:ravel():nonzero() gives linear indices for take and put",
            nonzero, A, 1)
      usage("bad argument #1 to '?' (numlu.array expected, got a plain "
               .. "table; use numlu.array{...})", nonzero, {1})
   end)
end)
