-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- copy_spec.lua - copy, astype, ravel, totable, isfortran, iscontiguous
-- (task api-copy; API catalog section 3, design sections 5 to 8, #33, #34,
-- #61, #78, #151, #164, #173, #179, #205, #240, #242, #263). The elements
-- are compared one by one with those of the source, read by A[k] and
-- A(i, j); the conversions with their definition in Lua. The kernels
-- themselves are checked in test/c/test_core_kernel.c, the contiguity in
-- test_core_array.c; finalizers of the emergency collection in
-- process/hooks_spec.lua, received arrays in process/received_spec.lua.

require "nlspec"
require "numlu.testing"
local numlu = require "numlu"

local mt = rawget(numlu, "__array_mt")
local free = mt.free
local cmplx = numlu.complex.cmplx
local nan, inf = numlu.nan, math.huge
local maxint, minint = math.maxinteger, math.mininteger
local released = "has been released (A:free(), <close> or its finalizer)"

local dtypes = {"bool", "int8", "uint8", "int16", "uint16", "int32",
                "uint32", "int64", "float32", "float64", "complex64",
                "complex128"}
local names = {"astype", "copy", "iscontiguous", "isfortran", "ravel",
               "totable"}
local size = {bool = 1, int8 = 1, uint8 = 1, int16 = 2, uint16 = 2,
              int32 = 4, uint32 = 4, int64 = 8, float32 = 4, float64 = 8,
              complex64 = 8, complex128 = 16}
local range = {int8 = {-128, 127}, uint8 = {0, 255},
               int16 = {-32768, 32767}, uint16 = {0, 65535},
               int32 = {-(1 << 31), (1 << 31) - 1},
               uint32 = {0, (1 << 32) - 1}, int64 = {minint, maxint}}

local function arr(t, dtype)
   return numlu.array(t, {dtype = dtype})
end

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

local pos = "^[^\n]-copy_spec%.lua:%d+: "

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

local function list(A)
   local t = {}
   for k = 1, #A do
      t[k] = A[k]
   end
   return t
end

-- x and y are the same value, in type too; NaN is NaN, also as a part of
-- a complex value
local function same(x, y)
   if type(x) == "userdata" and type(y) == "userdata" then
      return same(x:real(), y:real()) and same(x:imag(), y:imag())
   end
   return x == y and math.type(x) == math.type(y) or x ~= x and y ~= y
end

local function sameValues(t, A, what)
   assert.equals(#t, #A, what)
   for k, v in ipairs(t) do
      local x = A[k]
      if not same(x, v) then
         assert.equals(v, x, (what or "") .. ", element " .. k)
      end
   end
end

-- an array of the shape whose element k is k (bool: true for every third,
-- complex: k - k i, small integer types: k modulo 100)
local function counted(shape, dtype)
   dtype = dtype or "int64"
   local A = numlu.zeros(shape, {dtype = dtype})
   for k = 1, #A do
      if dtype == "bool" then
         A[k] = k % 3 == 0
      elseif isComplex(dtype) then
         A[k] = cmplx(k, -k)
      else
         A[k] = size[dtype] < 4 and k % 100 or k
      end
   end
   return A
end

-- the axes n, n - 1, ..., 1
local function reversed(A)
   local p = {}
   for a = 1, A.ndim do
      p[a] = A.ndim + 1 - a
   end
   return A:permute(p)
end

-- Views of a 3 x 4 x 5 array in many layouts
local cubeViews = {
   function(A) return A end,
   function(A) return A(2, ":", ":") end,
   function(A) return A(":", 3, ":") end,
   function(A) return A(":", ":", {2, 4}) end,
   function(A) return A(":", {4, 1, -3}, 2) end,
   function(A) return A(1, 2, {5, 1, -2}) end,
   function(A) return A({3, 3}, {2, 2}, {5, 5}) end,
   function(A) return A(":", {2, 1}, ":") end,
   function(A) return A:permute(3, 1, 2) end,
   function(A) return A:permute(3, 2, 1) end,
   function(A) return A:permute(2, 1, 3)(":", {1, 3, 2}, ":") end,
   function(A) return A:flip(1):flip(3) end,
   function(A) return A(":", ":", 1):transpose():expand(2) end,
   function(A) return A(":", ":", 4):diagonal() end,
   function(A) return A:readonly() end,
}

-- a random view of a new int64 array with 1 to 4 axes
local function randomView()
   local shape = {}
   for a = 1, math.random(1, 4) do
      shape[a] = math.random(1, 5)
   end
   local V = counted(shape)
   for _ = 1, math.random(0, 3) do
      local what = math.random(1, 4)
      if what == 1 then
         V = V:flip(math.random(1, V.ndim))
      elseif what == 2 then
         V = reversed(V)
      elseif what == 3 and V.ndim < 5 then
         V = V:expand(math.random(1, V.ndim + 1))
      else
         local args = {}
         for a = 1, V.ndim do
            local n = V:size(a)
            local lo = math.random(1, n)
            args[a] = {lo, math.random(lo, n), math.random(1, 2)}
         end
         V = V(table.unpack(args))
      end
   end
   return V
end

describe("the functions of copies", function()
   it("are functions and, the same ones, methods", function()
      for _, name in ipairs(names) do
         assert.is_function(numlu[name], name)
         assert.is_true(rawequal(numlu[name], mt[name]), name)
      end
   end)

   it("take an array first", function()
      for _, name in ipairs(names) do
         argError(1, "numlu.array expected, got number",
                  function() numlu[name](1, "int8") end)
         argError(1, "numlu.array expected, got a plain table; use "
                     .. "numlu.array{...}",
                  function() numlu[name]({1, 2}, "int8") end)
         local A = numlu.zeros(2)
         A:free()
         usage("numlu." .. name .. ": argument #1 is an array that "
                  .. released, function() numlu[name](A, "int8") end)
      end
   end)
end)

describe("A:copy()", function()
   it("has shape, dtype and elements of every view, in either order",
      function()
         for _, dt in ipairs(dtypes) do
            local A = counted({3, 4, 5}, dt)
            for n, view in ipairs(cubeViews) do
               local V = view(A)
               local what = dt .. ", view " .. n
               local t = list(V)
               for _, B in ipairs{V:copy(), V:copy{order = "F"},
                                  V:copy{order = "C"}} do
                  assert.same(V.shape, B.shape)
                  assert.equals(dt, B.dtype)
                  sameValues(t, B, what)
                  assert.is_true(B:iscontiguous(), what)
               end
               assert.is_true(V:copy():isfortran(), what)
               assert.is_true(reversed(V:copy{order = "C"}):isfortran(),
                              what)
            end
         end
      end)

   it("lays the elements out by rows with {order = 'C'} (#78)", function()
      local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
      local C = A:copy{order = "C"}
      assert.is_false(C:isfortran())
      assert.is_true(C:iscontiguous())
      -- the transposed view shows the memory in its order
      assert.same({1.0, 2.0, 3.0, 4.0, 5.0, 6.0},
                  list(C:transpose():reshape(6)))
      assert.same({1.0, 4.0, 2.0, 5.0, 3.0, 6.0}, list(C))
      assert.same({1.0, 4.0, 2.0, 5.0, 3.0, 6.0}, list(C:copy():reshape(6)))
      -- one axis or no element: both orders at once
      assert.is_true(A(1, ":"):copy{order = "C"}:isfortran())
      assert.is_true(numlu.zeros(2, 0, 3):copy{order = "C"}:isfortran())
      assert.is_true(A:copy{}:isfortran())
      assert.is_true(A:copy(nil):isfortran())
   end)

   it("has memory of its own that can be written", function()
      for _, order in ipairs{"F", "C"} do
         local A = counted{2, 3}
         local B = A:copy{order = order}
         A:fill(0)
         assert.same({1, 2, 3, 4, 5, 6}, list(B))
         B:fill(7)
         assert.same({0, 0, 0, 0, 0, 0}, list(A))
         local R = A:readonly():copy{order = order}
         R:set(2, 3, 9)
         assert.equals(9, R[6])
      end
      local v = counted{4}
      assert.is_false(rawequal(v, v:copy()))
   end)

   it("copies large arrays in every layout", function()
      local A = counted{70, 65, 3}
      for _, V in ipairs{A, A:permute(2, 1, 3), A:permute(3, 2, 1),
                         A:flip(1), A({1, 69, 2}, ":", ":")} do
         for _, order in ipairs{"F", "C"} do
            local B = V:copy{order = order}
            assert.is_true(B:equal(V))
            assert.equals(V(3, 2, 1), B(3, 2, 1))
         end
      end
      for _, n in ipairs{1, 63, 64, 65, 1023, 1024, 1025, 4099} do
         assert.array_equal(numlu.seq(1, n), numlu.seq(1, n):copy())
      end
   end)

   it("keeps NaN, infinities and the sign of zero", function()
      for _, dt in ipairs{"float32", "float64"} do
         local B = arr({nan, inf, -inf, -0.0, 0.0}, dt):copy()
         assert.is_true(B[1] ~= B[1])
         assert.equals(inf, B[2])
         assert.equals(-inf, B[3])
         assert.equals(-inf, 1 / B[4])
         assert.equals(inf, 1 / B[5])
      end
   end)

   it("refuses other options", function()
      local A = numlu.zeros(2, 2)
      usage("numlu.copy: option 'order' must be 'F' or 'C', got 'K'",
            function() A:copy{order = "K"} end)
      usage("numlu.copy: unknown option 'dtype' (allowed: order)",
            function() A:copy{dtype = "int8"} end)
      argError(1, "options table expected, got string",
               function() A:copy("C") end)
   end)
end)

-- the value v of an array as an element of dtype to, read back as a Lua
-- value; or nil and what the message says (design section 7)
local function converted(v, to)
   if type(v) == "boolean" and to ~= "bool" then
      v = v and 1 or 0
   end
   if to == "bool" then
      if type(v) == "boolean" then
         return v
      end
      return v ~= 0
   elseif range[to] then
      if v ~= v or v == inf or v == -inf then
         return nil, ", which has no integer representation for " .. to
      end
      local whole = v >= 0 and math.floor(v) or math.ceil(v)
      if whole < range[to][1] or whole > range[to][2] then
         return nil, ", outside the range of " .. to
      end
      return math.tointeger(whole)
   end
   local function part(x)
      if to == "float32" or to == "complex64" then
         return (string.unpack("f", string.pack("f", x)))
      end
      return x + 0.0
   end
   if not isComplex(to) then
      return part(v)
   elseif type(v) == "userdata" then
      return cmplx(part(v:real()), part(v:imag()))
   end
   return cmplx(part(v), 0)
end

-- the edges of every range and what lies between
local edges = {
   0, 1, -1, 100, 127, 128, -128, -129, 255, 256, 32767, 32768, -32768,
   -32769, 65535, 65536, (1 << 31) - 1, 1 << 31, -(1 << 31),
   -(1 << 31) - 1, (1 << 32) - 1, 1 << 32, 1 << 53, maxint, minint,
}
local floats = {
   -0.0, 0.25, 0.99, -0.99, -1.0, 1.5, -1.5, 127.9, 128.0, -128.9, -129.0,
   255.99, 256.0, 32767.5, -32769.0, 65535.5, 2147483647.5, 2147483648.0,
   -2147483648.9, 4294967295.5, 4294967296.0, 2.0 ^ 53,
   9223372036854774784.0, 2.0 ^ 63, -2.0 ^ 63, -9223372036854777856.0,
   0.1, 3.4e38, 3.5e38, -1e300, 1e-50, inf, -inf, nan,
}

local function sources(dtype)
   if dtype == "bool" then
      return {true, false}
   elseif isComplex(dtype) then
      return {cmplx(0, 0), cmplx(1.5, -2.25), cmplx(0.1, 1e300),
              cmplx(-3.5e38, 1e-50), cmplx(inf, -inf)}
   elseif not range[dtype] then
      return floats
   end
   local t = {}
   for _, v in ipairs(edges) do
      if v >= range[dtype][1] and v <= range[dtype][2] then
         t[#t + 1] = v
      end
   end
   return t
end

describe("A:astype(dtype)", function()
   it("converts every dtype into every other by the rules (#61, #151)",
      function()
         local pairsRefused = 0
         for _, from in ipairs(dtypes) do
            local A = arr(sources(from), from)
            for _, to in ipairs(dtypes) do
               local what = from .. " to " .. to
               if isComplex(from) and not isComplex(to) then
                  pairsRefused = pairsRefused + 1
                  usage("numlu.astype: dtype " .. from
                           .. " does not go into " .. to .. "; use "
                           .. (to == "bool" and "A:ne(0)"
                                  or "A:real() or A:abs()"),
                        function() A:astype(to) end)
               else
                  local fits, expected = {}, {}
                  for k = 1, #A do
                     local want, text = converted(A[k], to)
                     if want == nil then
                        local msg = errorOf(A({k, k}).astype, A({k, k}), to)
                        local shown = msg:match("^numlu%.astype: A%(1%) is "
                                                   .. "([%w%.%+%-]+), ")
                        assert.is_not_nil(shown, msg)
                        assert.equals(text, msg:sub(-#text))
                        if A[k] ~= A[k] then
                           assert.equals("nan", shown)
                        elseif math.abs(A[k]) == inf then
                           assert.equals(A[k] > 0 and "inf" or "-inf",
                                         shown)
                        else
                           assert.is_true(A[k] == tonumber(shown), msg)
                        end
                     else
                        fits[#fits + 1] = A[k]
                        expected[#expected + 1] = want
                     end
                  end
                  local B = arr(fits, from):astype(to)
                  assert.equals(to, B.dtype)
                  sameValues(expected, B, what)
               end
            end
         end
         assert.equals(20, pairsRefused)
      end)

   it("rounds int64 to float32 once", function()
      -- through float64 the last 1 would be lost, and the tie rounded down
      local I = arr({(1 << 60) + (1 << 36) + 1}, "int64")
      assert.equals(2.0 ^ 60 + 2.0 ^ 37, I:astype("float32")[1])
   end)

   it("gives infinities for float32 beyond its range (#151)", function()
      local A = numlu.array{1e39, -1e39, 3.4028234663852886e38}
      assert.same({inf, -inf, 3.4028234663852886e38},
                  list(A:astype("float32")))
      local Z = numlu.array{cmplx(1e39, -1)}:astype("complex64")
      assert.equals(cmplx(inf, -1), Z[1])
   end)

   it("keeps the sign of zero and gives the imaginary part +0", function()
      local A = numlu.array{-0.0}
      assert.equals(-inf, 1 / A:astype("float32")[1])
      assert.equals(-inf, 1 / A:astype("float64")[1])
      assert.equals(inf, 1 / A:astype("complex128"):imag()[1])
      assert.equals(-inf, 1 / A:astype("complex64"):real()[1])
   end)

   it("always gives a new array in column order", function()
      for _, dt in ipairs(dtypes) do
         local A = counted({3, 4, 5}, dt)
         for n, view in ipairs(cubeViews) do
            local V = view(A)
            local targets = isComplex(dt) and {dt, "complex128"}
               or {dt, "float64"}
            for _, to in ipairs(targets) do
               local B = V:astype(to)
               local t = list(V)
               for k, v in ipairs(t) do
                  t[k] = converted(v, to)
               end
               sameValues(t, B, dt .. ", view " .. n)
               assert.same(V.shape, B.shape)
               assert.is_true(B:isfortran())
               B:fill(to == "bool" or 0)
            end
         end
         sameValues(list(counted({3, 4, 5}, dt)), A, dt)  -- never written
      end
   end)

   it("names the first element in column order that does not fit",
      function()
         local A = numlu.array{{1, 2, 300}, {4, nan, 6}}
         usage("numlu.astype: A(2, 2) is nan, which has no integer "
                  .. "representation for uint8",
               function() A:astype("uint8") end)
         usage("numlu.astype: A(3, 1) is 300, outside the range of uint8",
               function() A:transpose():astype("uint8") end)
         usage("numlu.astype: A(3) is -1, outside the range of uint32",
               function() arr({1, 2, -1}, "int64"):astype("uint32") end)
         math.randomseed(263)
         for _ = 1, 100 do
            local W = reversed(randomView():astype("float64"))
            W:fill(-128)
            for _ = 1, 3 do
               W[math.random(1, #W)] = 1000 + math.random(1, 9)
            end
            local first = 1
            while W[first] < 1000 do
               first = first + 1
            end
            local idx, k = {}, first - 1
            for a = 1, W.ndim do
               idx[a] = k % W:size(a) + 1
               k = k // W:size(a)
            end
            usage("numlu.astype: A(" .. table.concat(idx, ", ") .. ") is "
                     .. math.tointeger(W[first])
                     .. ", outside the range of int8",
                  function() W:astype("int8") end)
         end
      end)

   it("finds the last element of a large array", function()
      local A = numlu.zeros(100, 101)
      A:set(100, 101, inf)
      usage("numlu.astype: A(100, 101) is inf, which has no integer "
               .. "representation for int64",
            function() A:astype("int64") end)
      usage("numlu.astype: A(101, 100) is inf, which has no integer "
               .. "representation for int64",
            function() A:transpose():astype("int64") end)
   end)

   it("converts an array without elements, but no complex one to real",
      function()
         local E = numlu.zeros(0, 3)
         assert.same({0, 3}, E:astype("int8").shape)
         assert.equals("int8", E:astype("int8").dtype)
         usage("numlu.astype: dtype complex128 does not go into int64; use "
                  .. "A:real() or A:abs()", function()
                  numlu.zeros(0, {dtype = "complex128"}):astype("int64")
               end)
      end)

   it("takes one dtype name and nothing else", function()
      local A = numlu.zeros(2)
      usage("numlu.astype: unknown dtype 'flot32' (did you mean "
               .. "'float32'?)", function() A:astype("flot32") end)
      argError(1, "dtype name expected, got no value",
               function() A:astype() end)
      argError(1, "dtype name expected, got table",
               function() A:astype{dtype = "int8"} end)
      local more = "numlu.astype: takes no argument besides the dtype; the "
         .. "values are always checked and always copied"
      usage(more, function() A:astype("int8", {copy = false}) end)
      usage(more, function() A:astype("int8", nil, 1) end)
      assert.equals("int8", A:astype("int8", nil).dtype)
   end)
end)

describe("A:ravel()", function()
   it("gives the elements in the order of A[k]", function()
      for _, dt in ipairs(dtypes) do
         local A = counted({3, 4, 5}, dt)
         for n, view in ipairs(cubeViews) do
            local V = view(A)
            local r = V:ravel()
            assert.same({#V}, r.shape)
            assert.equals(dt, r.dtype)
            sameValues(list(V), r, dt .. ", view " .. n)
         end
      end
   end)

   it("is always a copy (#34)", function()
      local v = counted{3}
      local r = v:ravel()
      r:fill(0)
      assert.same({1, 2, 3}, list(v))
      v:readonly():ravel():fill(0)                 -- can be written
      local A = counted{40, 70}
      assert.array_equal(A:reshape(2800), A:ravel())
      assert.array_equal(A:transpose():copy():reshape(2800),
                         A:transpose():ravel())
      assert.same({0}, numlu.zeros(3, 0, 2):ravel().shape)
   end)

   it("takes no order", function()
      usage("numlu.ravel: takes no argument besides the array; the elements "
               .. "come in column order; A:transpose():ravel() gives a "
               .. "matrix row by row",
            function() numlu.zeros(2, 2):ravel("C") end)
   end)
end)

-- the tables of A:totable() from A(i, j, ...)
local function nested(A, idx)
   idx = idx or {}
   local a, t = #idx + 1, {}
   for i = 1, A:size(a) do
      idx[a] = i
      if a < A.ndim then
         t[i] = nested(A, idx)
      else
         t[i] = A(table.unpack(idx))
      end
   end
   idx[a] = nil
   return t
end

describe("A:totable()", function()
   it("nests the axes as numlu.array reads them", function()
      assert.same({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}},
                  numlu.array{{1, 2, 3}, {4, 5, 6}}:totable())
      for _, dt in ipairs(dtypes) do
         local A = counted({3, 4, 5}, dt)
         for n, view in ipairs(cubeViews) do
            local V = view(A)
            local t = V:totable()
            assert.same(nested(V), t, dt .. ", view " .. n)
            if #V > 0 then
               local B = arr(t, dt)
               assert.is_true(B:equal(V))
               assert.same(V.shape, B.shape)
            end
         end
      end
   end)

   it("gives the Lua values of A[k]", function()
      assert.equals("integer", math.type(counted({1}, "uint8"):totable()[1]))
      assert.equals("float", math.type(counted({1}, "float32"):totable()[1]))
      assert.is_true(counted({3}, "bool"):totable()[3])
      assert.equals(cmplx(1, -1), counted({1}, "complex64"):totable()[1])
      local t = numlu.array{nan, inf, 0.1}:totable()
      assert.is_true(t[1] ~= t[1])
      assert.equals(inf, t[2])
      assert.equals(0.1, t[3])
   end)

   it("gives empty tables for an axis of length 0", function()
      assert.same({}, numlu.array{}:totable())
      assert.same({}, numlu.zeros(0, 3):totable())
      assert.same({{}, {}, {}}, numlu.zeros(3, 0):totable())
      assert.same({{{}, {}}}, numlu.zeros(1, 2, 0):totable())
   end)

   it("works with 32 axes", function()
      local shape = {}
      for a = 1, 32 do
         shape[a] = a > 30 and 2 or 1
      end
      local t = counted(shape):totable()
      for _ = 1, 30 do
         assert.equals(1, #t)
         t = t[1]
      end
      assert.same({{1, 3}, {2, 4}}, t)
   end)
end)

describe("isfortran and iscontiguous", function()
   it("tell the layout (#78, #240)", function()
      local A = numlu.zeros(3, 4)
      local both, column, row, none = {true, true}, {true, true},
         {false, true}, {false, false}
      for i, c in ipairs{
         {A, column}, {A:transpose(), row}, {A(":", {2, 3}), column},
         {A(":", 2), both}, {A(1, ":"), none}, {A({1, 2}, ":"), none},
         {A({2, 2}, ":"), none}, {A(":", {1, 4, 2}), none},
         {A:flip(1), none}, {A(":", 1):flip(), none},
         {A({2, 2}, {3, 3}), both}, {A({2, 1}, ":"), both},
         {A(":", 1):expand(1), both}, {A(":", 1):expand(2), both},
         {A:transpose()({2, 3}, ":"), row}, {A:diagonal(), none},
         {numlu.zeros(2, 3, 4):permute(3, 2, 1), row},
         {numlu.zeros(2, 3, 4):permute(1, 3, 2), none},
         {numlu.zeros(2, {dtype = "complex128"}):real(), none},
         {A:readonly(), column},
      } do
         assert.same(c[2], {c[1]:isfortran(), c[1]:iscontiguous()},
                     "case " .. i)
      end
   end)

   it("agree with reshape and the reversed axes on random views",
      function()
         math.randomseed(78)
         local seen = {0, 0, 0}
         for _ = 1, 400 do
            local V = randomView()
            local f, c = V:isfortran(), V:iscontiguous()
            assert.equals(pcall(V.reshape, V, #V), f)
            assert.equals(f or pcall(V.reshape, reversed(V), #V), c)
            local i = f and 1 or c and 2 or 3
            seen[i] = seen[i] + 1
            -- and all copies of such a view
            local t = list(V)
            sameValues(t, V:copy())
            sameValues(t, V:copy{order = "C"})
            sameValues(t, V:ravel())
            assert.same(nested(V), V:totable())
         end
         assert.is_true(seen[1] > 20 and seen[2] > 20 and seen[3] > 20)
      end)
end)

-- ---- Memory -------------------------------------------------------------

describe("the memory of the copies", function()
   local saved
   before_each(function()
      saved = numlu.gcoptions()
      collectgarbage()
      collectgarbage()
   end)
   after_each(function() numlu.gcoptions(saved) end)

   local calls = {
      astype = function(A) return A:astype("complex64") end,
      copy = function(A) return A:copy() end,
      iscontiguous = function(A) return A:iscontiguous() end,
      isfortran = function(A) return A:isfortran() end,
      ravel = function(A) return A:ravel() end,
      totable = function(A) return A:totable() end,
   }
   -- the bytes of the result for 8 x 16 complex128 elements, and the
   -- array objects the call makes
   local bytes = {astype = 1024, copy = 2048, ravel = 2048}
   local objects = {astype = 1, copy = 1, ravel = 1, totable = 1}

   it("is one new buffer, and none for tables and questions", function()
      collectgarbage("stop")
      finally(function() collectgarbage("restart") end)
      for _, name in ipairs(names) do
         local A = numlu.full(8, 16, 3, {dtype = "complex128"})
         local s = numlu.memstats()
         local r = calls[name](A)
         local t = numlu.memstats()
         assert.equals(bytes[name] and 1 or 0,
                       t.live_buffers - s.live_buffers, name)
         -- a buffer has a record of 64 bytes in front of its elements
         assert.equals(bytes[name] and bytes[name] + 64 or 0,
                       t.live_bytes - s.live_bytes, name)
         assert.equals((bytes[name] or 0) + 128 * (objects[name] or 0),
                       t.since_gc - s.since_gc, name)
         assert.is_true(A:free(), name)       -- nobody else holds it
         if bytes[name] then
            assert.equals(cmplx(3, 0), r[128])
            assert.is_true(r:free())
         end
         assert.equals(s.live_buffers - 1, numlu.memstats().live_buffers)
      end
   end)

   it("is given back at once if astype refuses an element", function()
      collectgarbage("stop")
      finally(function() collectgarbage("restart") end)
      local A = numlu.full(100, 100, 300)
      local s = numlu.memstats()
      errorOf(A.astype, A, "int8")
      local t = numlu.memstats()
      assert.equals(s.live_buffers, t.live_buffers)
      assert.equals(s.live_bytes, t.live_bytes)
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

   local function message(name)
      return "numlu." .. name .. ": argument #1 is an array that "
         .. released
   end

   it("may be released by the threshold GC before the call", function()
      for _, name in ipairs(names) do
         numlu.gcoptions{threshold = 0, factor = 0}
         local A = numlu.zeros(2, 2)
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

   it("may lose its source while the result is created (#205)", function()
      finally(eager())
      for _, name in ipairs{"astype", "copy", "ravel"} do
         local call, inside, tries = calls[name], 0, 0
         while inside == 0 and tries < 30 do
            tries = tries + 1
            local A = numlu.ones(2, 2)
            local note = {ran = false}
            arm(A, note)
            local before = note.ran
            local ok, r = pcall(call, A)
            if ok then
               assert.equals(cmplx(1, 0), r[4] + cmplx(0, 0))
            else
               assert.equals(message(name), (r:gsub(pos, "")))
               inside = inside + (before and 0 or 1)
            end
         end
         assert.is_true(inside > 0, name)
      end
   end)

   it("may lose its source while totable makes tables: the result is "
         .. "complete", function()
      -- 90 000 lcomplex values are several cycles of the collector with
      -- its usual parameters, so the release comes in the middle
      local n = 300
      local live = numlu.memstats().live_buffers
      local done, tries = 0, 0
      while done < 2 and tries < 20 do
         tries = tries + 1
         local A = numlu.full(n, n, cmplx(tries, 1),
                              {dtype = "complex128"})
         local note = {ran = false}
         arm(A, note)
         local before = note.ran
         local ok, t = pcall(A.totable, A)
         if ok then
            done = done + (note.ran and not before and 1 or 0)
            local wrong, want = 0, cmplx(tries, 1)
            for i = 1, n do
               for j = 1, n do
                  if t[i][j] ~= want then
                     wrong = wrong + 1
                  end
               end
            end
            assert.equals(0, wrong)
            if note.ran then      -- the call gave its view back
               assert.is_false(free(A))
            end
         else
            assert.equals(message("totable"), (t:gsub(pos, "")))
         end
      end
      assert.equals(2, done)
      collectgarbage()
      collectgarbage()
      assert.is_true(numlu.memstats().live_buffers <= live + 1)
   end)
end)
