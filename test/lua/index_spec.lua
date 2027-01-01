-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- index_spec.lua - A(...): elements by one index per axis, slices as
-- views (task api-index; API catalog section 2, design section 8, #17,
-- #89, #90, #102, #146, #196, #217, #222, #258). The ranges are compared
-- with an enumeration of the elements they hit, the views with the
-- elements A[k] that the index lists of their axes name.

require "nlspec"
local numlu = require "numlu"

local mt = rawget(numlu, "__array_mt")
local cmplx = numlu.complex.cmplx
local maxint, minint = math.maxinteger, math.mininteger

-- f() must raise an error; returns its message
local function errorOf(f, ...)
   local ok, msg = pcall(f, ...)
   assert.is_false(ok, "expected an error")
   assert.is_string(msg)
   return msg
end

local pos = "^[^\n]-index_spec%.lua:%d+: "

-- f() must raise exactly "<position><text>", the position being the line
-- of this file that called the array
local function usage(text, f)
   local msg = errorOf(f)
   local p = msg:match(pos)
   assert.is_not_nil(p, msg)
   assert.equals(text, msg:sub(#p + 1))
end

-- an array of the shape whose element k is k
local function numbered(...)
   local shape, n = {...}, 1
   for _, len in ipairs(shape) do
      n = n * len
   end
   -- without reshape (api-views) through nested tables: level a = axis a
   local function build(axis, first, step)
      if axis > #shape then
         return first
      end
      local t = {}
      for i = 1, shape[axis] do
         t[i] = build(axis + 1, first + (i - 1) * step, step * shape[axis])
      end
      return t
   end
   local A = n == 0 and numlu.zeros(shape) or numlu.array(build(1, 1, 1))
   assert.same(shape, A.shape)
   assert.is_true(n == 0 or (A[1] == 1 and A[n] == n))
   return A
end

-- the elements of a 1-D array as a table
local function list(x)
   local t = {}
   for k = 1, #x do
      t[k] = x[k]
   end
   return t
end

describe("A(i, j) with integers", function()
   local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
   local x = numlu.array{10, 20, 30}

   it("is the element in row i, column j", function()
      assert.equals(1.0, A(1, 1))
      assert.equals(3.0, A(1, 3))
      assert.equals(4.0, A(2, 1))
      assert.equals(6.0, A(2, 3))
      assert.equals(20.0, x(2))
      assert.equals(1, select("#", A(1, 1)))
   end)

   it("agrees with A[k] on every element of a 3-D array", function()
      local B = numbered(2, 3, 4)
      local k = 0
      for c = 1, 4 do
         for b = 1, 3 do
            for a = 1, 2 do
               k = k + 1
               assert.equals(B[k], B(a, b, c))
            end
         end
      end
      assert.equals(#B, k)
   end)

   it("takes floats with an integer value", function()
      assert.equals(6.0, A(2.0, 3))
      assert.equals(30.0, x(3.0))
   end)

   it("gives the Lua value of every kind of dtype", function()
      assert.is_true(numlu.array{false, true}(2))
      local I = numlu.full(2, 2, 7, {dtype = "int16"})
      assert.equals("integer", math.type(I(2, 1)))
      assert.equals(7, I(2, 1))
      local F = numlu.full(1, 0.5, {dtype = "float32"})
      assert.equals("float", math.type(F(1)))
      assert.equals(0.5, F(1))
      local Z = numlu.array{cmplx(1, 2), cmplx(3, -4)}
      assert.equals(cmplx(3, -4), Z(2))
      assert.is_true(rawequal(getmetatable(cmplx(0, 0)),
                              getmetatable(Z(2))))
   end)

   it("works with 32 axes", function()
      local shape, idx, sl = {}, {}, {}
      for k = 1, 32 do
         shape[k], idx[k], sl[k] = 1, 1, ":"
      end
      shape[32], idx[32] = 3, 2
      local H = numlu.full(shape, 5)
      assert.equals(5.0, H(table.unpack(idx)))
      assert.same(shape, H(table.unpack(sl)).shape)
      sl[1] = 1
      assert.equals(31, H(table.unpack(sl)).ndim)
   end)

   it("refuses indices outside 1 .. n (#217, #222)", function()
      usage("index -1 on axis 1: nothing counts from the end; the last "
               .. "index is A:size(1) (here 2)",
            function() return A(-1, 2) end)
      usage("index -2 on axis 2: nothing counts from the end; the last "
               .. "index is A:size(2) (here 3)",
            function() return A(1, -2) end)
      usage("index -1 on axis 1: nothing counts from the end; the last "
               .. "index is #x (here 3)", function() return x(-1) end)
      usage("index 0 on axis 1: indices count from 1",
            function() return A(0, 2) end)
      usage("index 3 on axis 1: the axis has length 2",
            function() return A(3, 1) end)
      usage("index 4 on axis 2: the axis has length 3",
            function() return A(2, 4) end)
      usage("index " .. maxint .. " on axis 1: the axis has length 3",
            function() return x(maxint) end)
      usage("index 1 on axis 1: the axis has length 0",
            function() return numlu.zeros(0, 3)(1, 1) end)
      usage("index 1.5 on axis 2 is not an integer",
            function() return A(1, 1.5) end)
      usage("index nan on axis 1 is not an integer",
            function() return A(numlu.nan, 1) end)
      -- the same beside a slice
      usage("index -1 on axis 1: nothing counts from the end; the last "
               .. "index is A:size(1) (here 2)",
            function() return A(-1, ":") end)
      usage("index 4 on axis 2: the axis has length 3",
            function() return A(":", 4) end)
      -- A[k] keeps its own message
      usage("index -1: nothing counts from the end; the last element is "
               .. "A[#A]", function() return A[-1] end)
   end)
end)

describe("the strict index rule (#17)", function()
   local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
   local x = numlu.array{10, 20, 30}

   it("needs one index or slice per axis", function()
      local tail = " (a whole axis is \":\")"
      local two = "shape 2x3 needs 2 indices or slices, one per axis, got "
      usage(two .. "0" .. tail, function() return A() end)
      usage(two .. "1" .. tail, function() return A(1) end)
      usage(two .. "1" .. tail, function() return A({1, 2}) end)
      usage(two .. "3", function() return A(1, 2, 3) end)
      usage(two .. "3", function() return A(1, 2, ":") end)
      usage("shape 3 needs 1 index or slice, one per axis, got 2",
            function() return x(1, 1) end)
      -- a nil counts as an argument, also at the end
      usage(two .. "3", function() return A(1, 2, nil) end)
   end)

   it("refuses every other type of argument", function()
      local tail = "; use an integer, a slice {a, b} or {a, b, s}, or \":\""
      usage("index on axis 2 is nil" .. tail,
            function() return A(1, nil) end)
      usage("index on axis 1 is a Boolean" .. tail,
            function() return A(true, 1) end)
      -- an index array or a mask (#73)
      usage("index on axis 1 is a numlu array; A:take(idx, 1) gives the "
               .. "places idx along the axis", function() return x(x) end)
      usage("index on axis 2 is a numlu array; A:take(idx, 2) gives the "
               .. "places idx along the axis",
            function() return A(1, x) end)
      usage("index on axis 1 is a bool array; A:pack(M) gives the elements "
               .. "where M is true, A:take(m:nonzero(), 1) the places along "
               .. "the axis", function() return x(x:gt(10)) end)
      usage("A(...) takes no array; A:pack(M) gives the elements where M is "
               .. "true, A:take(idx) those at the indices idx",
            function() return A(A:gt(2)) end)
      usage("index on axis 1 is a complex value" .. tail,
            function() return x(cmplx(1, 0)) end)
      usage("index on axis 1 is a function" .. tail,
            function() return x(print) end)
   end)

   it("refuses every string but ':' (#53, #76)", function()
      local tail = "'; the only string is \":\", the whole axis (a slice "
         .. "is a table: {a, b} or {a, b, s})"
      for _, s in ipairs{"2:3", "::", "", "1", ": ", "end"} do
         usage("index on axis 1 is the string '" .. s .. tail,
               function() return x(s) end)
      end
      usage("index on axis 2 is the string ':\\0" .. tail,
            function() return A(1, ":\0") end)
   end)
end)

describe("one range {a, b, s} (#89, #217)", function()
   -- The rule of design section 8 by enumeration: the elements the range
   -- hits, or nil for an error
   local function hits(n, a, b, s)
      if s == 0 or a < 0 or b < 0 or a > n + 1 or b > n + 1 then
         return nil
      end
      local t, i = {}, a
      while (s > 0 and i <= b) or (s < 0 and i >= b) do
         if i < 1 or i > n then
            return nil
         end
         t[#t + 1] = i
         -- a step that leaves the range ends it, without wrap-around
         if (s > 0 and s > b - i) or (s < 0 and s < b - i) then
            break
         end
         i = i + s
      end
      return t
   end

   it("follows the enumeration for every small range", function()
      local steps = {minint, minint + 1, -5, -3, -2, -1, 0, 1, 2, 3, 5,
                     maxint - 1, maxint}
      local good, bad, empty = 0, 0, 0
      for n = 0, 6 do
         local x = n == 0 and numlu.zeros(0) or numlu.seq(1, n)
         for a = -2, n + 3 do
            for b = -2, n + 3 do
               for _, s in ipairs(steps) do
                  local want = hits(n, a, b, s)
                  local ok, v = pcall(x, {a, b, s})
                  if ok ~= (want ~= nil)
                     or ok and table.concat(list(v), " ")
                               ~= table.concat(want, ".0 ")
                                  .. (#want > 0 and ".0" or "") then
                     error(("n = %d: {%d, %d, %d}"):format(n, a, b, s))
                  end
                  if s == 1 then          -- the step 1 is the default
                     local ok2, v2 = pcall(x, {a, b})
                     if ok2 ~= ok or ok and #v2 ~= #v then
                        error(("n = %d: {%d, %d}"):format(n, a, b))
                     end
                  end
                  if not ok then
                     bad = bad + 1
                  elseif #v == 0 then
                     empty = empty + 1
                  else
                     good = good + 1
                  end
               end
            end
         end
      end
      assert.is_true(good > 500 and bad > 2000 and empty > 500,
                     good .. " " .. bad .. " " .. empty)
   end)

   local x = numlu.seq(1, 5)

   it("gives the examples of the design for n = 5", function()
      assert.same({2.0, 3.0, 4.0}, list(x({2, 4})))
      assert.same({1.0, 3.0, 5.0}, list(x({1, 5, 2})))
      assert.same({5.0, 4.0, 3.0, 2.0, 1.0}, list(x({5, 1, -1})))
      assert.same({3.0}, list(x({3, 3})))
      assert.same({1.0, 2.0, 3.0, 4.0, 5.0}, list(x(":")))
      assert.same({4.0, 5.0}, list(x({4, #x})))
      assert.same({2.0, 4.0}, list(x({2.0, 4.0, 2.0})))
      for _, r in ipairs{{5, 1}, {2, 0}, {1, 0}, {6, 5}, {4, 2}} do
         assert.same({0}, x(r).shape)
      end
      -- bounds that no element hits
      assert.same({5.0, 3.0, 1.0}, list(x({5, 0, -2})))
      assert.same({1.0, 3.0, 5.0}, list(x({1, 6, 2})))
   end)

   it("computes the length without wrap-around (#196)", function()
      assert.same({1.0}, list(x({1, 5, maxint})))
      assert.same({5.0}, list(x({5, 1, minint})))
      -- an axis of length 2^63 - 1 (no element, so no memory)
      local H = numlu.zeros(0, maxint, {dtype = "bool"})
      assert.same({0, maxint}, H(":", ":").shape)
      assert.same({0, maxint}, H(":", {1, maxint}).shape)
      assert.same({0, maxint}, H(":", {maxint, 1, -1}).shape)
      assert.same({0, 1}, H(":", {maxint, maxint}).shape)
      assert.same({0, 2}, H(":", {1, maxint, maxint - 1}).shape)
      usage("slice {0, " .. maxint .. "} on axis 2 hits index 0; indices "
               .. "are 1.." .. maxint,
            function() return H(":", {0, maxint}) end)
      usage("slice {" .. maxint .. ", 0, -1} on axis 2 hits index 0; "
               .. "indices are 1.." .. maxint,
            function() return H(":", {maxint, 0, -1}) end)
   end)

   it("needs no special case on an empty axis (#146, #217)", function()
      local e = numlu.zeros(0)
      local n = #e
      assert.same({0}, e(":").shape)
      assert.same({0}, e({1, n}).shape)
      assert.same({0}, e({1, 0}).shape)
      usage("slice {1, 1} on axis 1 hits index 1; the axis has length 0",
            function() return e({1, 1}) end)
      usage("slice {2, 1} on axis 1: bound 2 is outside 0..1 (the axis has "
               .. "length 0)", function() return e({2, 1}) end)
      -- "from k + 1 to the end" with k = n
      assert.same({0}, x({#x + 1, #x}).shape)
   end)

   it("refuses bounds outside 0 .. n + 1 and elements outside 1 .. n",
      function()
         usage("slice {7, 3} on axis 1: bound 7 is outside 0..6 (the axis "
                  .. "has length 5)", function() return x({7, 3}) end)
         usage("slice {2, 100} on axis 1: bound 100 is outside 0..6 (the "
                  .. "axis has length 5)",
               function() return x({2, 100}) end)
         usage("slice {0, 3} on axis 1 hits index 0; indices are 1..5",
               function() return x({0, 3}) end)
         usage("slice {0, 0} on axis 1 hits index 0; indices are 1..5",
               function() return x({0, 0}) end)
         usage("slice {4, 6} on axis 1 hits index 6; indices are 1..5",
               function() return x({4, 6}) end)
         usage("slice {3, 0, -1} on axis 1 hits index 0; indices are 1..5",
               function() return x({3, 0, -1}) end)
         usage("slice {1, 5, 0} on axis 1: the step is 0",
               function() return x({1, 5, 0}) end)
      end)

   it("refuses a negative bound and names the length (#217, #222)",
      function()
         local A = numlu.zeros(2, 800)
         local from = ": nothing counts from the end; "
         usage("slice {-2, 8} on axis 1: bound -2" .. from
                  .. "to the end use {a, #x} (here 5)",
               function() return x({-2, 8}) end)
         usage("slice {1, -1} on axis 1: bound -1" .. from
                  .. "to the end use {1, #x} (here 5)",
               function() return x({1, -1}) end)
         usage("slice {3, -1} on axis 2: bound -1" .. from
                  .. "to the end use {3, A:size(2)} (here 800)",
               function() return A(1, {3, -1}) end)
         usage("slice {1, -1, 2} on axis 2: bound -1" .. from
                  .. "to the end use {1, A:size(2), 2} (here 800)",
               function() return A(":", {1, -1, 2}) end)
         -- going down, the end is no help
         usage("slice {5, -1, -1} on axis 1: bound -1" .. from
                  .. "indices are 1..5",
               function() return x({5, -1, -1}) end)
         usage("slice {" .. minint .. ", 1} on axis 1: bound " .. minint
                  .. from .. "to the end use {a, #x} (here 5)",
               function() return x({minint, 1}) end)
      end)
end)

describe("a slice table (#90, #222)", function()
   local A = numlu.zeros(2, 800)
   local x = numlu.seq(1, 5)

   it("without a second bound names the length", function()
      usage("slice {3} on axis 2 has no second bound (nil?); to the end use "
               .. "{3, A:size(2)} (here 800)",
            function() return A(1, {3}) end)
      usage("slice {3} on axis 1 has no second bound (nil?); to the end use "
               .. "{3, #x} (here 5)", function() return x({3}) end)
      usage("slice {-3} on axis 1 has no second bound (nil?); to the end "
               .. "use {a, #x} (here 5)", function() return x({-3}) end)
      usage("the slice on axis 1 is an empty table; the whole axis is \":\"",
            function() return A({}, 1) end)
   end)

   it("holds two or three integers", function()
      usage("field 2 of the slice on axis 1 is nil, not an integer",
            function() return x({1, nil, 2}) end)
      usage("field 1 of the slice on axis 1 is nil, not an integer",
            function() return x({nil, 2}) end)
      usage("field 1 of the slice on axis 2 is a string, not an integer",
            function() return A(1, {"1", 2}) end)
      usage("field 3 of the slice on axis 1 is a Boolean, not an integer",
            function() return x({1, 2, false}) end)
      usage("field 2 of the slice on axis 1 is 2.5, not an integer",
            function() return x({1, 2.5}) end)
      usage("field 2 of the slice on axis 1 is inf, not an integer",
            function() return x({1, math.huge}) end)
   end)

   it("has no other key", function()
      local tail = "; a slice is {a, b} or {a, b, s}"
      usage("the slice on axis 1 has the key 4" .. tail,
            function() return x({1, 2, 3, 4}) end)
      usage("the slice on axis 1 has the key 0" .. tail,
            function() return x({[0] = 1, 1, 2}) end)
      usage("the slice on axis 2 has the key 'step'" .. tail,
            function() return A(1, {1, 2, step = 2}) end)
      usage("the slice on axis 1 has a key of type boolean" .. tail,
            function() return x({1, 2, [true] = 1}) end)
   end)

   it("is read raw", function()
      local t = setmetatable({}, {__index = function() return 1 end,
                                  __len = function() return 2 end})
      usage("the slice on axis 1 is an empty table; the whole axis is \":\"",
            function() return x(t) end)
      local s = setmetatable({2, 3}, {__index = {[3] = -1}})
      assert.same({2.0, 3.0}, list(x(s)))
   end)
end)

describe("a view A(...)", function()
   it("drops the axes with an index and keeps the others", function()
      local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
      local row, col = A(2, ":"), A(":", 3)
      assert.same({3}, row.shape)
      assert.same({4.0, 5.0, 6.0}, list(row))
      assert.same({2}, col.shape)
      assert.same({3.0, 6.0}, list(col))
      assert.same({1, 3}, A({2, 2}, ":").shape)
      assert.same({2, 1}, A(":", {3, 3}).shape)
      assert.same({2, 0}, A(":", {4, 3}).shape)
      assert.same({0}, A({2, 1}, 1).shape)
      assert.equals("float64", row.dtype)
      assert.is_true(numlu.isarray(row))
      -- a whole view is another object
      local B = A(":", ":")
      assert.is_false(rawequal(A, B))
      assert.same({2, 3}, B.shape)
   end)

   it("keeps every dtype", function()
      for _, dtype in ipairs{"bool", "int8", "uint8", "int16", "uint16",
                             "int32", "uint32", "int64", "float32",
                             "float64", "complex64", "complex128"} do
         local one = numlu.eye(3, {dtype = dtype})
         local v = one({3, 1, -2}, {2, 3})
         assert.equals(dtype, v.dtype)
         assert.equals(one(1, 1), v(1, 2), dtype)
         assert.equals(one(1, 2), v(1, 1), dtype)
      end
   end)

   -- Random slices of an array and slices of these views against the
   -- index lists of their axes. pick(n) returns an argument for an axis
   -- of length n, the list of indices it selects and whether it keeps
   -- the axis.
   it("selects the elements of the index lists, also of a view",
      function()
         local seed = 12345          -- own generator: the same cases always
         local function rnd(lo, hi)
            seed = (seed * 1103515245 + 12345) % 2^31 // 1
            return lo + (seed >> 8) % (hi - lo + 1)
         end
         local function pick(n)
            local kind = rnd(1, 6)
            if kind == 1 and n > 0 then
               local i = rnd(1, n)
               return i, {i}, false
            elseif kind <= 3 or n == 0 then
               local all = {}
               for i = 1, n do
                  all[i] = i
               end
               return ":", all, true
            end
            local a, b = rnd(1, n), rnd(1, n)
            local s = a <= b and rnd(1, 3) or -rnd(1, 3)
            if kind == 6 and rnd(1, 4) == 1 then
               s = -s                     -- empty, or one element
            end
            local idx = {}
            for i = a, b, s do
               idx[#idx + 1] = i
            end
            return {a, b, s}, idx, true
         end
         -- V is the view whose axis k selects lists[k] of A; the elements
         -- of A are their own linear indices
         local function compare(V, lists, keep, strides)
            local shape = {}
            for k = 1, #lists do
               if keep[k] then
                  shape[#shape + 1] = #lists[k]
               end
            end
            assert.same(shape, V.shape)
            local count = 0
            local function walk(k, element, args)
               if k > #lists then
                  -- column order wants the first axis fastest, so the
                  -- element is read by its indices and compared again
                  -- through A[k] below
                  count = count + 1
                  if V(table.unpack(args, 1, #shape)) ~= element then
                     error("wrong element " .. table.concat(args, ", "))
                  end
                  local lin, step = 1, 1
                  for j = 1, #shape do
                     lin = lin + (args[j] - 1) * step
                     step = step * shape[j]
                  end
                  if V[lin] ~= element then
                     error("wrong V[" .. lin .. "]")
                  end
                  return
               end
               for i, v in ipairs(lists[k]) do
                  local n = #args
                  if keep[k] then
                     args[n + 1] = i
                  end
                  walk(k + 1, element + (v - 1) * strides[k], args)
                  args[n + 1] = nil
               end
            end
            walk(1, 1, {})
            assert.equals(count, #V)
         end
         local views, seconds = 0, 0
         for _, shape in ipairs{{7}, {5, 6}, {4, 1, 5}, {3, 4, 2, 3},
                                {4, 0, 3}} do
            local A = numbered(table.unpack(shape))
            local strides, step = {}, 1
            for k = 1, #shape do
               strides[k], step = step, step * shape[k]
            end
            for _ = 1, 60 do
               local args, lists, keep, any = {}, {}, {}, false
               for k = 1, #shape do
                  args[k], lists[k], keep[k] = pick(shape[k])
                  any = any or keep[k]
               end
               if any then
                  local V = A(table.unpack(args))
                  compare(V, lists, keep, strides)
                  views = views + 1
                  -- a slice of the view: the lists of its axes are lists
                  -- of the lists
                  local args2, lists2, keep2, any2 = {}, {}, {}, false
                  for k = 1, #shape do
                     lists2[k], keep2[k] = lists[k], false
                     if keep[k] then
                        local idx
                        args2[#args2 + 1], idx, keep2[k] = pick(#lists[k])
                        lists2[k] = {}
                        for i, v in ipairs(idx) do
                           lists2[k][i] = lists[k][v]
                        end
                        any2 = any2 or keep2[k]
                     end
                  end
                  if any2 then
                     compare(V(table.unpack(args2)), lists2, keep2, strides)
                     seconds = seconds + 1
                  end
               end
            end
         end
         assert.is_true(views > 200 and seconds > 150,
                        views .. " " .. seconds)
      end)

   it("is an operand like any array", function()
      local x = numlu.seq(1, 5)
      local D = numlu.diag(x({5, 1, -2}))
      assert.same({3, 3}, D.shape)
      assert.same({5.0, 3.0, 1.0}, {D(1, 1), D(2, 2), D(3, 3)})
      assert.equals(0.0, D(1, 2))
      assert.same({0, 0}, numlu.diag(x({3, 2})).shape)
   end)

   it("shares the memory and keeps it alive", function()
      collectgarbage()
      collectgarbage()
      local before = numlu.memstats()
      local A = numbered(4, 5)
      local s = numlu.memstats()
      assert.equals(before.live_buffers + 1, s.live_buffers)
      local v = A(3, ":")
      local w = v({2, 4})
      local e = A({3, 2}, ":")
      local t = numlu.memstats()
      assert.equals(s.live_buffers, t.live_buffers)
      -- each view counts with the 128 bytes of an array object (#200)
      assert.equals(s.since_gc + 3 * 128, t.since_gc)
      assert.is_false(A:free())
      assert.same({3.0, 7.0, 11.0, 15.0, 19.0}, list(v))
      assert.is_false(v:free())
      assert.same({7.0, 11.0, 15.0}, list(w))
      -- an empty view holds the memory like any other
      assert.is_false(w:free())
      assert.is_true(e:free())
      assert.equals(before.live_buffers, numlu.memstats().live_buffers)
   end)

   it("closes with <close> without freeing the original", function()
      local A = numbered(2, 2)
      do
         local v <close> = A(1, ":")
         assert.equals(3.0, v[2])
      end
      assert.equals(4.0, A(2, 2))
   end)
end)

describe("A(...) and the memory rules (design section 6)", function()
   local free = mt.free
   local released = "the array has been released (A:free(), <close> or its "
      .. "finalizer)"
   local saved
   before_each(function()
      saved = numlu.gcoptions()
      collectgarbage()
      collectgarbage()
   end)
   after_each(function() numlu.gcoptions(saved) end)

   it("raises on a released array", function()
      local A = numlu.zeros(2, 2)
      A:free()
      usage(released, function() return A(1, 1) end)
      usage(released, function() return A(1, ":") end)
      usage(released, function() return A(1) end)
   end)

   it("checks self", function()
      for _, args in ipairs{{5, 1}, {{}, ":"}, {io.stdout, 1}} do
         local msg = errorOf(function()
            return mt.__call(table.unpack(args))
         end)
         assert.matches("numlu.array expected, got", msg, 1, true)
      end
   end)

   it("collects for a view, never for an element (#164)", function()
      numlu.gcoptions{threshold = 0, factor = 0}
      local A = numlu.zeros(3)
      assert.equals(24 + 128, numlu.memstats().since_gc)
      for _ = 1, 100 do
         assert.equals(0.0, A(2))
      end
      assert.equals(24 + 128, numlu.memstats().since_gc)
      local v = A(":")               -- collects first, then counts itself
      assert.equals(128, numlu.memstats().since_gc)
      assert.equals(0.0, v(3))
   end)

   -- garbage whose finalizer releases A; made in a function of its own, so
   -- that no register of the caller keeps it alive
   local function arm(A, note)
      setmetatable({}, {__gc = function()
         note.ran = true
         free(A)
      end})
   end

   it("sees an array that the threshold GC released", function()
      numlu.gcoptions{threshold = 0, factor = 0}
      local A = numlu.zeros(3)
      arm(A, {})
      usage(released, function() return A(":") end)
      collectgarbage()
   end)

   it("sees an array that a finalizer releases while the view is created "
         .. "(#205)", function()
      -- With the pause 0 and the smallest step Lua's collector works at
      -- every allocation, and the first one after arm() is the userdata of
      -- the view; the threshold GC is off. note.ran tells whether the
      -- finalizer ran before the call.
      numlu.gcoptions{threshold = 1 << 40, cap = 1 << 40}
      local mode = collectgarbage("incremental")
      local old = {}
      for name, v in pairs{pause = 0, stepmul = 1000, stepsize = 1} do
         old[name] = collectgarbage("param", name, v)
      end
      -- The credit of the last cycle holds until the collector works again,
      -- whatever the parameters say: a full cycle sets it anew, to 0.
      collectgarbage()
      finally(function()
         for name, v in pairs(old) do
            collectgarbage("param", name, v)
         end
         collectgarbage(mode)
      end)
      local inside, live = 0, numlu.memstats().live_buffers
      for _ = 1, 30 do
         local A = numlu.ones(4)
         local note = {ran = false}
         arm(A, note)
         local before = note.ran
         local ok, r = pcall(A, ":")
         if ok then
            assert.equals(4, #r)
         else
            assert.equals(released, r)
            inside = inside + (before and 0 or 1)
         end
      end
      assert.is_true(inside > 0)
      collectgarbage()
      collectgarbage()
      assert.is_true(numlu.memstats().live_buffers <= live + 1)
   end)
end)
