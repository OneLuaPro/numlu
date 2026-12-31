-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- join_spec.lua - concat, stack, triu, tril, adjoint (task api-join; API
-- catalog section 3, design sections 5, 7 and 8, #34, #91, #95, #100, #107,
-- #132, #173, #179, #205, #217, #222, #264). Every result is compared with
-- the definition in Lua, element by element through A(i, j, ...). The
-- kernels are checked in test/c/test_core_kernel.c; finalizers of the
-- emergency collection in process/hooks_spec.lua, received arrays in
-- process/received_spec.lua.

require "nlspec"
require "numlu.testing"
local numlu = require "numlu"

local mt = rawget(numlu, "__array_mt")
local free = mt.free
local cmplx = numlu.complex.cmplx
local nan, inf = numlu.nan, math.huge
local released = "has been released (A:free(), <close> or its finalizer)"

local dtypes = {"bool", "int8", "uint8", "int16", "uint16", "int32",
                "uint32", "int64", "float32", "float64", "complex64",
                "complex128"}
-- the dtypes that are no storage types, in the order of their kinds
local rank = {bool = 1, int64 = 2, float64 = 3, complex128 = 4}
local byRank = {"bool", "int64", "float64", "complex128"}

local function isComplex(dtype)
   return dtype:find("complex") ~= nil
end

-- f() must raise an error; returns its message
local function errorOf(f, ...)
   local ok, msg = pcall(f, ...)
   assert.is_false(ok, "expected an error")
   assert.is_string(msg)
   return msg
end

local pos = "^[^\n]-join_spec%.lua:%d+: "

-- f() must raise exactly "<position><text>", the position being the line
-- of this file that called the function
local function usage(text, f)
   local msg = errorOf(f)
   local p = msg:match(pos)
   assert.is_not_nil(p, msg)
   assert.equals(text, msg:sub(#p + 1))
end

-- f() must raise Lua's "bad argument" form with the number and the text
local function argError(n, text, f)
   local msg = errorOf(f)
   assert.matches(pos .. "bad argument #" .. n .. " to '[%w_%.%?]+' %(", msg)
   assert.matches("(" .. text .. ")", msg, 1, true)
end

-- x and y are the same value, in type too, zeros with their sign; NaN is
-- NaN, also as a part of a complex value
local function same(x, y)
   if type(x) == "userdata" and type(y) == "userdata" then
      return same(x:real(), y:real()) and same(x:imag(), y:imag())
   elseif x ~= x then
      return y ~= y
   end
   return x == y and math.type(x) == math.type(y)
      and (x ~= 0 or math.type(x) == "integer" or 1 / x == 1 / y)
end

-- R must be a new array in column order of the shape and the dtype whose
-- element at the indices i (a table) is want(i)
local function check(R, shape, dtype, want, what)
   assert.same(shape, R.shape, what)
   assert.equals(dtype, R.dtype, what)
   assert.is_true(R:isfortran(), what)
   local i = {}
   for a = 1, #shape do
      i[a] = 1
   end
   for k = 1, #R do
      local v = want(i)
      if not same(v, R[k]) then
         assert.equals(v, R[k], (what or "") .. ", element ("
                          .. table.concat(i, ", ") .. ")")
      end
      for a = 1, #shape do
         i[a] = i[a] + 1
         if i[a] <= shape[a] then
            break
         end
         i[a] = 1
      end
   end
end

local seed = 0        -- so that no two arrays have the same elements

-- an array of the shape with distinct elements where the dtype can hold
-- them (bool: a pattern)
local function counted(shape, dtype)
   dtype = dtype or "int64"
   local A = numlu.zeros(shape, {dtype = dtype})
   for k = 1, #A do
      seed = seed + 1
      if dtype == "bool" then
         A[k] = seed % 3 == 0 or seed % 5 == 0
      elseif isComplex(dtype) then
         A[k] = cmplx(seed % 10007, -1 - seed % 101)
      else
         A[k] = dtype:find("8$") and seed % 127 + 1 or seed % 30011 + 1
      end
   end
   return A
end

-- a view of the shape on a new array in one of several layouts
local function laidOut(shape, dtype, layout)
   local n = #shape
   layout = layout or math.random(1, 5)
   if layout == 1 then
      return counted(shape, dtype)
   elseif layout == 2 then                -- by rows
      local back, p = {}, {}
      for a = 1, n do
         back[a], p[a] = shape[n + 1 - a], n + 1 - a
      end
      return counted(back, dtype):permute(p)
   elseif layout == 3 then                -- backwards
      return counted(shape, dtype):flip(math.random(1, n))
   elseif layout == 4 then                -- with gaps
      local wide, args = {}, {}
      for a = 1, n do
         wide[a] = 2 * shape[a] + 1
         args[a] = {2, 2 * shape[a], 2}
      end
      return counted(wide, dtype)(table.unpack(args))
   end
   return counted(shape, dtype):readonly()
end

-- the value v of an array as an element of dtype to
local function as(v, to)
   if type(v) == "boolean" and to ~= "bool" then
      v = v and 1 or 0
   end
   if to == "bool" or to:find("int") or type(v) == "userdata" then
      return v
   elseif isComplex(to) then
      return cmplx(v, 0)
   end
   return v + 0.0
end

-- numlu.concat(t, axis) against the definition: the arrays one after the
-- other along the axis
local function checkConcat(t, axis, dtype, what)
   local shape = t[1].shape
   shape[axis or 1] = 0
   for _, A in ipairs(t) do
      shape[axis or 1] = shape[axis or 1] + A:size(axis or 1)
   end
   local R = numlu.concat(t, axis)
   check(R, shape, dtype, function(i)
      local j, p = i[axis or 1], 1
      while j > t[p]:size(axis or 1) do
         j = j - t[p]:size(axis or 1)
         p = p + 1
      end
      local idx = {table.unpack(i)}
      idx[axis or 1] = j
      return as(t[p](table.unpack(idx)), dtype)
   end, what)
   return R
end

-- numlu.stack(t, axis) against the definition
local function checkStack(t, axis, dtype, what)
   local at = axis or t[1].ndim + 1
   local shape = t[1].shape
   table.insert(shape, at, #t)
   local R = numlu.stack(t, axis)
   check(R, shape, dtype, function(i)
      local idx = {table.unpack(i)}
      local p = table.remove(idx, at)
      return as(t[p](table.unpack(idx)), dtype)
   end, what)
   return R
end

describe("the functions of api-join", function()
   it("are functions; those of one array are methods too", function()
      for _, name in ipairs{"adjoint", "tril", "triu"} do
         assert.is_function(numlu[name], name)
         assert.is_true(rawequal(numlu[name], mt[name]), name)
      end
      for _, name in ipairs{"concat", "stack"} do
         assert.is_function(numlu[name], name)
         assert.is_nil(mt[name], name)
      end
   end)

   it("take an array first, or a list", function()
      for _, name in ipairs{"adjoint", "tril", "triu"} do
         argError(1, "numlu.array expected, got a plain table; use "
                     .. "numlu.array{...}",
                  function() numlu[name]({{1, 2}, {3, 4}}) end)
         local A = numlu.zeros(2, 2)
         A:free()
         usage("numlu." .. name .. ": argument #1 is an array that "
                  .. released, function() numlu[name](A) end)
      end
      local A = numlu.ones(2)
      for _, name in ipairs{"concat", "stack"} do
         argError(1, "list of arrays expected, got an array; use numlu."
                     .. name .. "({A, B, ...})",
                  function() numlu[name](A, A) end)
         argError(1, "list of arrays expected, got number",
                  function() numlu[name](1) end)
         argError(1, "list of arrays expected, got no value",
                  function() numlu[name]() end)
      end
   end)
end)

-- ---- The list of concat and stack ----------------------------------------

describe("the list of concat and stack", function()
   for _, name in ipairs{"concat", "stack"} do
      local join = numlu[name]
      local A, B = numlu.ones(2), numlu.zeros(2)

      it("holds arrays only (" .. name .. ")", function()
         local only = "; the list holds numlu arrays only"
         usage("numlu." .. name .. ": the list is empty; it needs at least "
                  .. "one array", function() join{} end)
         for what, v in pairs{["a number"] = 1, ["a table"] = {1, 2},
                              ["a string"] = "A", ["a Boolean"] = false,
                              ["a complex value"] = cmplx(1, 2)} do
            usage("numlu." .. name .. ": t[2] is " .. what .. only,
                  function() join{A, v, B} end)
         end
         -- whichever border Lua takes for the length of such a table
         for k, t in pairs{[1] = {nil, B}, [2] = {A, nil, B},
                           [3] = {A, B, [4] = B, [5] = B}} do
            usage("numlu." .. name .. ": t[" .. k .. "] is nil; a list has "
                     .. "no holes", function() join(t) end)
         end
         usage("numlu." .. name .. ": t[2] is nil; a list has no holes",
               function() join{A, [4] = B} end)
         -- a hole in front of the border, which __index does not fill
         local holed = {A, B, A}
         assert.equals(3, #holed)
         holed[2] = nil
         usage("numlu." .. name .. ": t[2] is nil; a list has no holes",
               function() join(holed) end)
         setmetatable(holed, {__index = function() return B end})
         usage("numlu." .. name .. ": t[2] is nil; a list has no holes",
               function() join(holed) end)
         usage("numlu." .. name .. ": t has the key 'axis'" .. only
                  .. ", the axis is the second argument: numlu." .. name
                  .. "(t, axis)", function() join{A, B, axis = 1} end)
         usage("numlu." .. name .. ": t has the key 0" .. only
                  .. ", the axis is the second argument: numlu." .. name
                  .. "(t, axis)", function() join{[0] = A, B} end)
         local C = numlu.ones(2)
         C:free()
         usage("numlu." .. name .. ": t[3] is an array that " .. released,
               function() join{A, B, C} end)
         -- found before its dtype and its shape are
         usage("numlu." .. name .. ": t[2] is an array that " .. released,
               function() join{numlu.ones(3, {dtype = "int16"}), C} end)
      end)

      it("is read raw and left alone (" .. name .. ")", function()
         local t = setmetatable({A, B}, {
            __index = function() error("__index") end,
            __len = function() return 7 end,
         })
         assert.equals(4, #join(t))
         assert.is_true(rawequal(t[1], A) and rawequal(t[2], B))
         assert.equals(2, rawlen(t))
      end)

      it("may be long, and name an array several times (" .. name .. ")",
         function()
            local n = 3000
            local t = {}
            for k = 1, n do
               t[k] = numlu.full(1, k)
            end
            t[n + 1] = t[1]
            t[n + 2] = t[1]
            local R = join(t)
            assert.equals(n + 2, #R)
            local wrong = 0
            for k = 1, n do
               wrong = wrong + (R[k] == k and 0 or 1)
            end
            assert.equals(0, wrong)
            assert.equals(1.0, R[n + 1])
            assert.equals(1.0, R[n + 2])
            -- more than Lua's stack takes: an error, no crash
            for k = 1, 1100000 do
               t[k] = A
            end
            usage("numlu." .. name .. ": the list has 1100000 elements, more "
                     .. "than numlu can join in one call",
                  function() join(t) end)
         end)

      it("takes an integer as axis (" .. name .. ")", function()
         argError(2, "number expected, got string",
                  function() join({A, B}, "1") end)
         argError(2, "number expected, got table",
                  function() join({A, B}, {axis = 1}) end)
         argError(2, "number has no integer representation",
                  function() join({A, B}, 1.5) end)
         assert.array_equal(join({A, B}, 1), join({A, B}, 1.0))
         assert.array_equal(join{A, B}, join({A, B}, nil, nil))
         -- nothing else (NumPy's out)
         for _, more in ipairs{{A}, {nil, 1}} do
            usage("numlu." .. name .. ": takes only the list and the axis; "
                     .. "the result is always a new array", function()
               join({A, B}, 1, table.unpack(more, 1, 2))
            end)
         end
         usage("numlu." .. name .. ": takes only the list and the axis; "
                  .. "the result is always a new array",
               function() join({A, B}, 1, A) end)
      end)
   end
end)

-- ---- The dtype -----------------------------------------------------------

describe("the dtype of concat and stack (design section 7, #179)", function()
   it("is the promoted one, and a storage type meets only itself",
      function()
         local refused = 0
         for _, a in ipairs(dtypes) do
            for _, b in ipairs(dtypes) do
               local t = {counted({3, 2}, a), counted({3, 2}, b)}
               local what = a .. " with " .. b
               local to = a == b and a or rank[a] and rank[b]
                  and byRank[math.max(rank[a], rank[b])]
               if to then
                  checkConcat(t, 2, to, what)
                  checkStack(t, nil, to, what)
               else
                  refused = refused + 1
                  for _, name in ipairs{"concat", "stack"} do
                     local msg = errorOf(numlu[name], t)
                     assert.matches("numlu." .. name .. ": t[1] and t[2]: "
                                       .. "dtypes " .. a .. " and " .. b
                                       .. " cannot be combined: a storage "
                                       .. "type meets only its own dtype",
                                    msg, 1, true)
                  end
               end
            end
         end
         -- 12 equal pairs and 12 of the four other dtypes
         assert.equals(144 - 24, refused)
      end)

   it("does not depend on the order of the list", function()
      local b = numlu.array{true, false}
      local i = numlu.array({3, 4}, {dtype = "int64"})
      local f = numlu.array{0.5, 1.5}
      local z = numlu.array{cmplx(1, 2), cmplx(3, 4)}
      for _, t in ipairs{{b, i, f}, {f, b, i}, {i, f, b}, {f, i, b}} do
         checkConcat(t, nil, "float64")
         checkStack(t, 1, "float64")
      end
      for _, t in ipairs{{b, z, i}, {z, f, b}, {f, f, z}, {b, b, z}} do
         checkConcat(t, nil, "complex128")
         checkStack(t, 2, "complex128")
      end
      checkConcat({b, b, b}, nil, "bool")
      checkConcat({b, b, i}, nil, "int64")
   end)

   it("names the array that does not fit", function()
      local f = numlu.ones(2)
      local i64 = numlu.ones(2, {dtype = "int64"})
      local i16 = numlu.ones(2, {dtype = "int16"})
      local u8 = numlu.ones(2, {dtype = "uint8"})
      local text = " cannot be combined: a storage type meets only its own "
         .. "dtype; convert "
      usage("numlu.concat: t[1] and t[3]: dtypes float64 and int16" .. text
               .. "int16 with A:astype(\"float64\")",
            function() numlu.concat{f, i64, i16, u8} end)
      usage("numlu.stack: t[1] and t[2]: dtypes int16 and float64" .. text
               .. "int16 with A:astype(\"float64\")",
            function() numlu.stack{i16, f, i16} end)
      usage("numlu.stack: t[1] and t[3]: dtypes int16 and uint8" .. text
               .. "both with A:astype(\"int64\")",
            function() numlu.stack{i16, i16, u8} end)
      -- also without elements, and before the shapes
      usage("numlu.concat: t[1] and t[2]: dtypes float64 and int16" .. text
               .. "int16 with A:astype(\"float64\")",
            function()
               numlu.concat{f, numlu.zeros(0, 3, {dtype = "int16"})}
            end)
   end)
end)

-- ---- concat --------------------------------------------------------------

describe("numlu.concat", function()
   it("joins along axis 1 by default", function()
      local A = numlu.array{{1, 2}, {3, 4}}
      local v = numlu.array{5, 6}
      assert.array_equal(numlu.array{{1, 2}, {3, 4}, {5, 6}},
                         numlu.concat{A, v:expand(1)})
      assert.array_equal(numlu.array{{1, 2, 5}, {3, 4, 6}},
                         numlu.concat({A, v:expand(2)}, 2))
      assert.array_equal(numlu.array{5, 6, 5, 6, 1},
                         numlu.concat{v, v, numlu.ones(1)})
   end)

   it("is the definition for views in every layout, every axis and dtype",
      function()
         for _, dt in ipairs(dtypes) do
            for axis = 1, 3 do
               local t = {}
               for p = 1, 5 do
                  local shape = {3, 4, 2}
                  shape[axis] = p
                  t[p] = laidOut(shape, dt, p)
               end
               checkConcat(t, axis, dt, dt .. ", axis " .. axis)
            end
         end
      end)

   it("is the definition for random lists", function()
      for _ = 1, 300 do
         local n = math.random(1, 4)
         local shape, t = {}, {}
         for a = 1, n do
            shape[a] = math.random(0, 9) == 0 and 0 or math.random(1, 4)
         end
         local axis = math.random(1, n)
         local top = 1
         for p = 1, math.random(1, 5) do
            local s = {table.unpack(shape)}
            s[axis] = math.random(0, 3)
            local dt = byRank[math.random(1, 4)]
            top = math.max(top, rank[dt])
            t[p] = laidOut(s, dt)
         end
         checkConcat(t, axis, byRank[top], "axis " .. axis)
      end
   end)

   it("copies a list of one array", function()
      local A = counted{3, 4}
      local R = checkConcat({A:transpose()}, nil, "int64")
      R:fill(0)
      assert.equals(12, #A)
      assert.not_equals(0, A[1])
   end)

   it("skips arrays without elements, but not their shape", function()
      local E, A = numlu.zeros(0, 3), numlu.ones(2, 3)
      assert.array_equal(A, numlu.concat{E, A})
      assert.array_equal(A, numlu.concat{A, E, E})
      assert.same({0, 3}, numlu.concat{E, E}.shape)
      assert.same({0, 6}, numlu.concat({E, E}, 2).shape)
      assert.same({0, 7}, numlu.concat({E, numlu.zeros(0, 4)}, 2).shape)
      assert.same({0}, numlu.concat{numlu.zeros(0)}.shape)
      assert.same({2, 0, 9}, numlu.concat({numlu.zeros(2, 0, 4),
                                           numlu.zeros(2, 0, 5)}, 3).shape)
      -- the dtype of an empty array counts
      assert.equals("float64",
                    numlu.concat{numlu.array{true}, numlu.zeros(0)}.dtype)
      usage("numlu.concat: t[1] has shape 0x3, t[2] 2x4; joined along axis "
               .. "1, they may differ only there",
            function() numlu.concat{E, numlu.ones(2, 4)} end)
   end)

   it("refuses other shapes and names the array", function()
      local A = numlu.ones(2, 3)
      usage("numlu.concat: t[1] has shape 2x3, t[3] 3x3; joined along axis "
               .. "2, they may differ only there",
            function() numlu.concat({A, A, numlu.ones(3, 3)}, 2) end)
      usage("numlu.concat: t[1] has shape 2x3, t[2] 1x1; joined along axis "
               .. "1, they may differ only there",
            function() numlu.concat{A, numlu.ones(1, 1)} end)
      usage("numlu.concat: t[1] has shape 2x3, t[2] 3; use v:expand(1) for "
               .. "a row or v:expand(2) for a column",
            function() numlu.concat{A, numlu.ones(3)} end)
      usage("numlu.concat: t[1] has shape 3, t[2] 2x3; use v:expand(1) for "
               .. "a row or v:expand(2) for a column",
            function() numlu.concat{numlu.ones(3), A} end)
      usage("numlu.concat: t[1] has shape 2x3, t[2] 2x3x1; all arrays need "
               .. "the same number of axes",
            function() numlu.concat{A, numlu.ones(2, 3, 1)} end)
   end)

   it("refuses an axis the arrays do not have", function()
      local A = numlu.ones(2, 3)
      usage("numlu.concat: axis 3: axes are 1..2",
            function() numlu.concat({A, A}, 3) end)
      usage("numlu.concat: axis 0: axes are 1..2 (axes count from 1)",
            function() numlu.concat({A, A}, 0) end)
      usage("numlu.concat: axis -1: axes are 1..2; the last axis is A.ndim",
            function() numlu.concat({A, A}, -1) end)
      usage("numlu.concat: axis 2: the only axis is 1",
            function() numlu.concat({A(1, ":"), A(2, ":")}, 2) end)
   end)

   it("refuses a result that no array can have", function()
      local E = numlu.zeros(0, 1 << 62, {dtype = "bool"})
      usage("numlu.concat: axis 2 of the result is longer than 2^63 - 1",
            function() numlu.concat({E, E}, 2) end)
      local F = numlu.zeros(0, 1 << 59)
      usage("numlu.concat: shape 0x1152921504606846976 of float64 needs more "
               .. "than 2^63 - 1 bytes",
            function() numlu.concat({F, F}, 2) end)
   end)

   it("undoes split, also for large arrays", function()
      for _, V in ipairs{counted{70, 66}, counted{66, 70}:transpose()} do
         assert.array_equal(V, numlu.concat{V:split(7)})
         assert.array_equal(V, numlu.concat({V:split(3, 2)}, 2))
      end
   end)
end)

-- ---- stack ---------------------------------------------------------------

describe("numlu.stack", function()
   it("makes a new last axis by default (#132)", function()
      local v, w = numlu.array{0, 1, 2}, numlu.array{5, 6, 7}
      assert.array_equal(numlu.array{{0, 5}, {1, 6}, {2, 7}},
                         numlu.stack{v, w})
      assert.array_equal(numlu.array{{0, 1, 2}, {5, 6, 7}},
                         numlu.stack({v, w}, 1))
      local A, B = counted{2, 3}, counted{2, 3}
      local S = numlu.stack{A, B}
      assert.same({2, 3, 2}, S.shape)
      assert.array_equal(B, S(":", ":", 2))
      assert.same({3, 1}, numlu.stack{v}.shape)
   end)

   it("is the definition for views in every layout, position and dtype",
      function()
         for _, dt in ipairs(dtypes) do
            local t = {}
            for p = 1, 5 do
               t[p] = laidOut({3, 4}, dt, p)
            end
            for axis = 1, 3 do
               checkStack(t, axis, dt, dt .. ", position " .. axis)
            end
            checkStack(t, nil, dt, dt)
         end
      end)

   it("is the definition for random lists", function()
      for _ = 1, 300 do
         local n = math.random(1, 4)
         local shape, t = {}, {}
         for a = 1, n do
            shape[a] = math.random(0, 9) == 0 and 0 or math.random(1, 4)
         end
         local top = 1
         for p = 1, math.random(1, 5) do
            local dt = byRank[math.random(1, 4)]
            top = math.max(top, rank[dt])
            t[p] = laidOut(shape, dt)
         end
         local axis = math.random(1, n + 1)
         checkStack(t, axis, byRank[top], "position " .. axis)
      end
   end)

   it("refuses different shapes and names the array", function()
      local v = numlu.ones(3)
      usage("numlu.stack: t[1] has shape 3, t[3] 4; all arrays need the same "
               .. "shape", function() numlu.stack{v, v, numlu.ones(4)} end)
      usage("numlu.stack: t[1] has shape 3, t[2] 1x3; all arrays need the "
               .. "same shape", function() numlu.stack{v, v:expand(1)} end)
      usage("numlu.stack: t[1] has shape 3, t[2] 3x2; all arrays need the "
               .. "same shape", function() numlu.stack{v, numlu.ones(3, 2)} end)
      usage("numlu.stack: t[1] has shape 2x3, t[2] 3x2; all arrays need the "
               .. "same shape",
            function() numlu.stack{numlu.ones(2, 3), numlu.ones(3, 2)} end)
   end)

   it("refuses other positions", function()
      local A = numlu.ones(2, 3)
      usage("numlu.stack: position 4: positions are 1..3",
            function() numlu.stack({A, A}, 4) end)
      usage("numlu.stack: position 0: positions are 1..3 (positions count "
               .. "from 1)", function() numlu.stack({A, A}, 0) end)
      usage("numlu.stack: position -1: positions are 1..3; the last position "
               .. "is A.ndim + 1", function() numlu.stack({A, A}, -1) end)
   end)

   it("makes at most 32 axes", function()
      local shape = {}
      for a = 1, 31 do
         shape[a] = 1
      end
      local A = numlu.ones(shape)
      local S = numlu.stack({A, A}, 7)
      assert.equals(32, S.ndim)
      assert.equals(2, S:size(7))
      usage("numlu.stack: the arrays have 32 axes already, the most an array "
               .. "can have", function() numlu.stack{S, S} end)
      assert.equals(4, numlu.concat({S, S}, 7):size(7))
   end)
end)

-- ---- triu, tril ----------------------------------------------------------

describe("A:triu(k) and A:tril(k)", function()
   -- both against the definition
   local function checkBoth(A, k, what)
      local zero = as(false, A.dtype)
      local K = k or 0
      check(A:triu(k), A.shape, A.dtype, function(i)
         return i[2] - i[1] >= K and A(i[1], i[2]) or zero
      end, "triu, " .. what)
      check(A:tril(k), A.shape, A.dtype, function(i)
         return i[2] - i[1] <= K and A(i[1], i[2]) or zero
      end, "tril, " .. what)
   end

   it("keep the main diagonal by default", function()
      local A = numlu.array{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}
      assert.array_equal(numlu.array{{1, 2, 3}, {0, 5, 6}, {0, 0, 9}},
                         A:triu())
      assert.array_equal(numlu.array{{1, 0, 0}, {4, 5, 0}, {7, 8, 9}},
                         A:tril())
      assert.array_equal(numlu.array{{0, 2, 3}, {0, 0, 6}, {0, 0, 0}},
                         numlu.triu(A, 1))
      assert.array_equal(numlu.array{{0, 0, 0}, {4, 0, 0}, {7, 8, 0}},
                         numlu.tril(A, -1))
      assert.array_equal(A:triu(), A:triu(nil))
      assert.array_equal(A:triu(1), A:triu(1.0))
   end)

   it("are the definition for every k, shape and layout", function()
      for _, shape in ipairs{{4, 4}, {3, 6}, {6, 3}, {1, 4}, {4, 1},
                             {1, 1}, {0, 3}, {3, 0}} do
         for layout = 1, 5 do
            local A = laidOut(shape, "int64", layout)
            checkBoth(A, nil, "no k")
            for k = -shape[1] - 2, shape[2] + 2 do
               checkBoth(A, k, table.concat(shape, "x") .. ", k = " .. k)
            end
            for _, k in ipairs{math.mininteger, math.mininteger + 1,
                               math.maxinteger - 1, math.maxinteger} do
               checkBoth(A, k, table.concat(shape, "x") .. ", k = " .. k)
            end
         end
      end
   end)

   it("are the definition for every dtype", function()
      for _, dt in ipairs(dtypes) do
         for layout = 1, 5 do
            for k = -1, 1 do
               checkBoth(laidOut({4, 5}, dt, layout), k, dt)
            end
         end
      end
   end)

   it("are the definition for large arrays", function()
      checkBoth(counted{70, 65}, -3, "70x65")
      checkBoth(counted({65, 70}, "float64"):transpose(), 2, "transposed")
   end)

   it("leave no NaN and no sign in the other triangle", function()
      local A = numlu.full(3, 3, nan)
      for _, R in ipairs{A:triu(1), A:tril(-1), A:triu(9), A:tril(-9)} do
         for k = 1, 9 do
            assert.is_true(R[k] ~= R[k] or 1 / R[k] == inf)
         end
      end
      assert.array_equal(numlu.zeros(3, 3), A:triu(3))
      -- elements that are kept stay as they are
      assert.equals(-inf, 1 / numlu.full(2, 2, -0.0):triu()[1])
   end)

   it("have memory of their own", function()
      local A = numlu.ones(3, 3)
      local U = A:readonly():triu()
      U:fill(5)
      assert.array_equal(numlu.ones(3, 3), A)
   end)

   it("return at once for an array without rows", function()
      assert.same({0, 1 << 50}, numlu.zeros(0, 1 << 50):triu().shape)
      assert.same({1 << 50, 0}, numlu.zeros(1 << 50, 0):tril(3).shape)
   end)

   it("need a matrix and an integer", function()
      for _, name in ipairs{"triu", "tril"} do
         usage("numlu." .. name .. ": a 2-D array is needed, got shape 3",
               function() numlu[name](numlu.ones(3)) end)
         usage("numlu." .. name .. ": a 2-D array is needed, got shape 2x3x4",
               function() numlu[name](numlu.ones(2, 3, 4)) end)
         argError(2, "number expected, got string",
                  function() numlu[name](numlu.ones(2, 2), "1") end)
         argError(2, "number has no integer representation",
                  function() numlu[name](numlu.ones(2, 2), 0.5) end)
      end
   end)
end)

-- ---- adjoint -------------------------------------------------------------

describe("A:adjoint()", function()
   local function checkAdjoint(A, what)
      local shape = A.shape
      check(A:adjoint(), {shape[2], shape[1]}, A.dtype, function(i)
         local v = A(i[2], i[1])
         return isComplex(A.dtype) and cmplx(v:real(), -v:imag()) or v
      end, what)
   end

   it("is the conjugate transpose, for real arrays the transpose",
      function()
         local Z = numlu.array{{cmplx(1, 2), cmplx(3, 4)},
                               {cmplx(5, 6), cmplx(7, 8)}}
         assert.array_equal(numlu.array{{cmplx(1, -2), cmplx(5, -6)},
                                        {cmplx(3, -4), cmplx(7, -8)}},
                            Z:adjoint())
         local A = counted{3, 2}
         assert.array_equal(A:transpose(), numlu.adjoint(A))
      end)

   it("is the definition for every dtype, shape and layout", function()
      for _, dt in ipairs(dtypes) do
         for _, shape in ipairs{{3, 5}, {5, 3}, {1, 4}, {4, 1}, {0, 3},
                                {3, 0}} do
            for layout = 1, 5 do
               local A = laidOut(shape, dt, layout)
               local what = dt .. " " .. table.concat(shape, "x")
                  .. ", layout " .. layout
               checkAdjoint(A, what)
               assert.array_equal(A, A:adjoint():adjoint())
            end
         end
      end
   end)

   it("is the definition for large arrays", function()
      for _, dt in ipairs{"float64", "complex128", "complex64"} do
         checkAdjoint(counted({70, 65}, dt), dt)
         checkAdjoint(counted({65, 70}, dt):transpose(), dt)
      end
   end)

   it("turns the sign of a zero, keeps NaN and Inf", function()
      local Z = numlu.array{{cmplx(-0.0, 0.0), cmplx(nan, inf)},
                            {cmplx(inf, nan), cmplx(1, -0.0)}}
      checkAdjoint(Z, "special values")
      checkAdjoint(Z:astype("complex64"), "special values, complex64")
      assert.equals(-inf, 1 / Z:adjoint()[1]:imag())
   end)

   it("has memory of its own, also for real arrays (#91)", function()
      for _, dt in ipairs{"float64", "complex128"} do
         local A = numlu.ones(2, 3, {dtype = dt})
         local H = A:readonly():adjoint()
         H:fill(5)
         assert.array_equal(numlu.ones(2, 3, {dtype = dt}), A)
      end
   end)

   it("needs a matrix and nothing else", function()
      usage("numlu.adjoint: a 2-D array is needed, got shape 3; use "
               .. "v:expand(1) for a row or v:expand(2) for a column",
            function() numlu.ones(3):adjoint() end)
      usage("numlu.adjoint: a 2-D array is needed, got shape 2x3x4; "
               .. "A:permute(p...) reorders the axes of any array",
            function() numlu.ones(2, 3, 4):adjoint() end)
      usage("numlu.adjoint: takes no argument besides the array; it swaps "
               .. "the two axes of a matrix",
            function() numlu.ones(2, 2):adjoint(1) end)
   end)
end)

-- ---- Memory --------------------------------------------------------------

describe("the memory of api-join", function()
   local saved
   before_each(function()
      saved = numlu.gcoptions()
      collectgarbage()
      collectgarbage()
   end)
   after_each(function() numlu.gcoptions(saved) end)

   local names = {"adjoint", "concat", "stack", "tril", "triu"}
   -- each on A, for a list together with other arrays, A being t[2]
   local other = numlu.ones(4, 4)
   local calls = {
      adjoint = function(A) return A:adjoint() end,
      concat = function(A) return numlu.concat{other, A, other} end,
      stack = function(A) return numlu.stack{other, A, other} end,
      tril = function(A) return A:tril() end,
      triu = function(A) return A:triu() end,
   }
   local function message(name)
      return "numlu." .. name .. (calls[name] and (name == "concat"
                                                   or name == "stack")
                                     and ": t[2] is an array that "
                                     or ": argument #1 is an array that ")
         .. released
   end

   it("is one new buffer", function()
      collectgarbage("stop")
      finally(function() collectgarbage("restart") end)
      for _, name in ipairs(names) do
         local A = numlu.ones(4, 4)
         local s = numlu.memstats()
         local R = calls[name](A)
         local t = numlu.memstats()
         assert.equals(1, t.live_buffers - s.live_buffers, name)
         assert.equals(8 * #R + 128, t.since_gc - s.since_gc, name)
         assert.is_true(A:free(), name)       -- nobody else holds it
         assert.equals(1.0, R[1])
         assert.is_true(R:free())
      end
      assert.is_true(numlu.isarray(other) and other[16] == 1.0)
   end)

   it("is not taken for a call that is refused", function()
      collectgarbage("stop")
      finally(function() collectgarbage("restart") end)
      local A, v = numlu.ones(4, 4), numlu.ones(4)
      local s = numlu.memstats()
      for _, f in ipairs{
         function() numlu.concat{A, v} end, function() numlu.stack{A, v} end,
         function() numlu.concat({A, A}, 3) end, function() v:triu() end,
         function() v:adjoint() end, function() A:tril("x") end} do
         errorOf(f)
      end
      assert.equals(s.live_buffers, numlu.memstats().live_buffers)
      assert.is_true(A:free())
   end)

   -- garbage whose finalizer releases A; made in a function of its own, so
   -- that no register of the caller keeps it alive
   local function arm(A, note)
      setmetatable({}, {__gc = function()
         note.ran = true
         free(A)
      end})
   end

   it("may be released by the threshold GC before the call", function()
      for _, name in ipairs(names) do
         numlu.gcoptions{threshold = 0, factor = 0}
         local A = numlu.zeros(4, 4)
         arm(A, {})
         usage(message(name), function() calls[name](A) end)
         numlu.gcoptions(saved)
         collectgarbage()
      end
   end)

   -- Lua's own collector works at every allocation; the full collection
   -- makes the parameters take effect (index_spec.lua)
   local function eager()
      numlu.gcoptions{threshold = 1 << 40, cap = 1 << 40}
      local mode = collectgarbage("incremental")
      local old = {}
      for name, v in pairs{pause = 0, stepmul = 1000, stepsize = 1} do
         old[name] = collectgarbage("param", name, v)
      end
      collectgarbage()
      return function()
         for name, v in pairs(old) do
            collectgarbage("param", name, v)
         end
         collectgarbage(mode)
      end
   end

   it("may lose an operand while the result is created (#205)", function()
      finally(eager())
      for _, name in ipairs(names) do
         local call, inside, tries = calls[name], 0, 0
         while inside == 0 and tries < 60 do
            tries = tries + 1
            local A = numlu.ones(4, 4)
            local note = {ran = false}
            local t = {other, A, other}       -- made before arm
            arm(A, note)
            local before = note.ran
            local ok, r
            if name == "concat" or name == "stack" then
               ok, r = pcall(numlu[name], t)
            else
               ok, r = pcall(call, A)
            end
            if ok then
               assert.equals(1.0, r[1])
            else
               assert.equals(message(name), (r:gsub(pos, "")))
               inside = inside + (before and 0 or 1)
            end
         end
         assert.is_true(inside > 0, name)
      end
   end)
end)
