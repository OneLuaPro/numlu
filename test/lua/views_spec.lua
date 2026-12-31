-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- views_spec.lua - transpose, permute, reshape, squeeze, expand,
-- diagonal, flip, real, imag, readonly, split (task api-views; API catalog
-- section 3, design sections 5, 8 and 11, #34, #78, #91, #115, #124, #164,
-- #205, #216, #217, #222, #262). Every view is compared element by element
-- with a model: a shape and a Lua function from the indices to the element
-- of the first array. Slices are in index_spec.lua, read-only and received
-- arrays in lanes in process/received_spec.lua.

require "nlspec"
require "numlu.testing"
local numlu = require "numlu"

local mt = rawget(numlu, "__array_mt")
local free = mt.free
local cmplx = numlu.complex.cmplx
local maxint, minint = math.maxinteger, math.mininteger
local released = "has been released (A:free(), <close> or its finalizer)"
local readOnly = "the array is read-only; A:copy() gives one that can be "
   .. "written"

local dtypes = {"bool", "int8", "uint8", "int16", "uint16", "int32",
                "uint32", "int64", "float32", "float64", "complex64",
                "complex128"}

local names = {"diagonal", "expand", "flip", "imag", "permute", "readonly",
               "real", "reshape", "split", "squeeze", "transpose"}

-- f() must raise an error; returns its message
local function errorOf(f, ...)
   local ok, msg = pcall(f, ...)
   assert.is_false(ok, "expected an error")
   assert.is_string(msg)
   return msg
end

local pos = "^[^\n]-views_spec%.lua:%d+: "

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

local function count(shape)
   local n = 1
   for _, len in ipairs(shape) do
      n = n * len
   end
   return n
end

-- an int64 array of the shape (lengths or a table) whose element k is k
local function counted(...)
   local shape = type(...) == "table" and ... or {...}
   local A = numlu.zeros(shape, {dtype = "int64"})
   for k = 1, #A do
      A[k] = k
   end
   return A
end

-- ---- The model: {shape = {...}, at = function(idx) -> element} ----------

-- calls fn(k, idx) for every element of the shape in column order; idx is
-- the same table each time
local function each(shape, fn)
   local idx = {}
   for a = 1, #shape do
      idx[a] = 1
   end
   for k = 1, count(shape) do
      fn(k, idx)
      for a = 1, #shape do
         idx[a] = idx[a] + 1
         if idx[a] <= shape[a] then
            break
         end
         idx[a] = 1
      end
   end
end

local function modelOf(shape)
   return {shape = shape, at = function(idx)
      local k, step = 1, 1
      for a, len in ipairs(shape) do
         k = k + (idx[a] - 1) * step
         step = step * len
      end
      return k
   end}
end

-- the elements of a model in column order
local function values(M)
   local t = {}
   each(M.shape, function(k, idx) t[k] = M.at(idx) end)
   return t
end

local function check(M, V)
   assert.same(M.shape, V.shape)
   assert.equals(#M.shape, V.ndim)
   assert.same(values(M), list(V))
end

-- a copy of the list with its element at place a taken out or put in
local function without(t, a)
   local r = table.move(t, 1, #t, 1, {})
   table.remove(r, a)
   return r
end
local function with(t, a, v)
   local r = table.move(t, 1, #t, 1, {})
   table.insert(r, a, v)
   return r
end
local function changed(t, a, v)
   local r = table.move(t, 1, #t, 1, {})
   r[a] = v
   return r
end

-- each function on a model, written down from its definition
local model = {}

function model.permute(M, p)
   local shape = {}
   for a = 1, #p do
      shape[a] = M.shape[p[a]]
   end
   return {shape = shape, at = function(idx)
      local old = {}
      for a = 1, #p do
         old[p[a]] = idx[a]
      end
      return M.at(old)
   end}
end

function model.transpose(M)
   return model.permute(M, {2, 1})
end

function model.expand(M, a)
   return {shape = with(M.shape, a, 1), at = function(idx)
      return M.at(without(idx, a))
   end}
end

function model.squeeze(M)
   for a = #M.shape, 1, -1 do
      if M.shape[a] == 1 and #M.shape > 1 then
         local old = M
         M = {shape = without(old.shape, a), at = function(idx)
            return old.at(with(idx, a, 1))
         end}
      end
   end
   return M
end

function model.diagonal(M, k)
   k = k or 0
   local n = 0
   while 1 + n + math.max(-k, 0) <= M.shape[1]
      and 1 + n + math.max(k, 0) <= M.shape[2] do
      n = n + 1
   end
   return {shape = {n}, at = function(idx)
      return M.at{idx[1] + math.max(-k, 0), idx[1] + math.max(k, 0)}
   end}
end

function model.flip(M, a)
   a = a or 1
   return {shape = M.shape, at = function(idx)
      return M.at(changed(idx, a, M.shape[a] + 1 - idx[a]))
   end}
end

function model.reshape(M, shape)
   local v, linear = values(M), modelOf(shape)
   return {shape = shape, at = function(idx) return v[linear.at(idx)] end}
end

-- part i of n along axis a
function model.part(M, n, a, i)
   local len = M.shape[a] // n
   return {shape = changed(M.shape, a, len), at = function(idx)
      return M.at(changed(idx, a, idx[a] + (i - 1) * len))
   end}
end

-- the slice {lo, hi, s} on axis a, not empty
function model.slice(M, a, lo, hi, s)
   local len = (hi - lo + s) // s
   return {shape = changed(M.shape, a, len), at = function(idx)
      return M.at(changed(idx, a, lo + (idx[a] - 1) * s))
   end}
end

-- A model of a view of counted(...) has consecutive elements exactly if
-- the view is contiguous in column order
local function isfortran(M)
   local v = values(M)
   for k = 2, #v do
      if v[k] ~= v[k - 1] + 1 then
         return false
      end
   end
   return true
end

-- ---- The functions one by one -------------------------------------------

describe("the functions of views", function()
   it("are methods too, the same functions", function()
      for _, name in ipairs(names) do
         assert.is_function(numlu[name])
         assert.equals(numlu[name], numlu.zeros(1)[name], name)
      end
   end)

   it("check their first argument", function()
      for _, name in ipairs(names) do
         local f = numlu[name]
         argError(1, "numlu.array expected, got number",
                  function() f(5) end)
         argError(1, "numlu.array expected, got no value",
                  function() f() end)
         argError(1, "numlu.array expected, got a plain table; use "
                     .. "numlu.array{...}", function() f({1, 2}, 1) end)
         local A = numlu.zeros(2, 2)
         A:free()
         usage("numlu." .. name .. ": argument #1 is an array that "
                  .. released, function() f(A, 1) end)
      end
   end)
end)

describe("transpose", function()
   it("swaps the axes of a matrix", function()
      local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
      local T = A:transpose()
      assert.same({3, 2}, T.shape)
      assert.same({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, list(T))
      assert.equals(A(1, 3), T(3, 1))
      T:set(3, 1, 30)
      assert.equals(30.0, A(1, 3))
      assert.array_equal(A, T:transpose())
   end)

   it("refuses other arrays and further arguments (#91)", function()
      usage("numlu.transpose: a 2-D array is needed, got shape 3; use "
               .. "v:expand(1) for a row or v:expand(2) for a column",
            function() return numlu.zeros(3):transpose() end)
      usage("numlu.transpose: a 2-D array is needed, got shape 2x3x4; "
               .. "A:permute(p...) reorders the axes of any array",
            function() return numlu.zeros(2, 3, 4):transpose() end)
      local text = "numlu.transpose: takes no argument besides the array; "
         .. "A:permute(p...) takes an order of the axes"
      local A = numlu.zeros(2, 3)
      usage(text, function() return A:transpose(1, 2) end)
      usage(text, function() return A:transpose({2, 1}) end)
      usage(text, function() return A:transpose(nil, 1) end)
      assert.same({3, 2}, A:transpose(nil).shape)
   end)
end)

describe("permute", function()
   it("gives every order of three axes", function()
      local A, M = counted(2, 3, 4), modelOf{2, 3, 4}
      for _, p in ipairs{{1, 2, 3}, {1, 3, 2}, {2, 1, 3}, {2, 3, 1},
                         {3, 1, 2}, {3, 2, 1}} do
         check(model.permute(M, p), A:permute(p))
         check(model.permute(M, p), A:permute(table.unpack(p)))
      end
      assert.equals(A(2, 3, 4), A:permute(3, 1, 2)(4, 2, 3))
      assert.same({4, 2, 3}, A:permute(3.0, 1, 2.0).shape)
      assert.same({4, 2, 3}, A:permute{3.0, 1, 2}.shape)
   end)

   it("takes one axis and 32 axes", function()
      assert.same({1, 2, 3}, list(counted(3):permute(1)))
      local shape, p = {}, {}
      for a = 1, 32 do
         shape[a], p[a] = 1, 33 - a
      end
      shape[1], shape[2] = 2, 3
      local P = counted(shape):permute(p)
      assert.equals(3, P:size(31))
      assert.equals(2, P:size(32))
      assert.same({1, 3, 5, 2, 4, 6}, list(P))
   end)

   it("refuses a list that is no order of the axes", function()
      local A = numlu.zeros(2, 3, 4)
      local function bad(text, ...)
         local args = table.pack(...)
         usage("numlu.permute: " .. text, function()
            A:permute(table.unpack(args, 1, args.n))
         end)
      end
      bad("shape 2x3x4 needs 3 axis numbers, got 0")
      bad("shape 2x3x4 needs 3 axis numbers, got 2", 1, 2)
      bad("shape 2x3x4 needs 3 axis numbers, got 4", 1, 2, 3, 4)
      bad("shape 2x3x4 needs 3 axis numbers, got 0", {})
      bad("shape 2x3x4 needs 3 axis numbers, got 2", {2, 1})
      usage("numlu.permute: shape 5 needs 1 axis number, got 2",
            function() numlu.zeros(5):permute(1, 2) end)
      bad("axis 2 is given twice; every axis 1..3 stands in the order "
             .. "once", 2, 1, 2)
      bad("axis 1 is given twice; every axis 1..3 stands in the order "
             .. "once", {1, 1, 3})
      bad("axis 0: axes are 1..3 (axes count from 1)", 0, 1, 2)
      bad("axis -1: axes are 1..3; the last axis is A.ndim", 1, 2, -1)
      bad("axis 4: axes are 1..3", {1, 2, 4})
      bad("a table of axes and further arguments; give the axes either as "
             .. "a table or as numbers", {1, 2, 3}, 1)
      bad("the table of axes has the key 'order' besides its axes 1 to 3",
          {1, 2, 3, order = "C"})
      bad("element 2 of the table of axes is a string, not an integer",
          {1, "2", 3})
      bad("element 3 of the table of axes is 2.5, not an integer",
          {1, 2, 2.5})
      argError(1, "number expected, got string",
               function() A:permute("1", 2, 3) end)
      argError(2, "number expected, got nil",
               function() A:permute(1, nil, 3) end)
      argError(3, "number has no integer representation",
               function() A:permute(1, 2, 2.5) end)
   end)
end)

describe("reshape", function()
   it("keeps the elements in column order", function()
      local v = numlu.seq(1, 6)
      local A = v:reshape(2, 3)
      assert.array_equal(numlu.array{{1, 3, 5}, {2, 4, 6}}, A)
      assert.array_equal(numlu.array{{1, 4}, {2, 5}, {3, 6}},
                         A:reshape{3, 2})
      assert.same({2, 1, 3, 1}, A:reshape(2, 1, 3, 1).shape)
      assert.same({6}, A:reshape(6.0).shape)
      A:reshape(6)[5] = 50
      assert.equals(50.0, v[5])
      assert.equals(50.0, A(1, 3))
   end)

   it("takes every view that is contiguous in column order", function()
      local A = counted(4, 6)
      assert.same({5, 6, 7, 8, 9, 10, 11, 12},
                  list(A(":", {2, 3}):reshape(2, 2, 2)))
      assert.same({6, 7}, list(A({2, 3}, 2):reshape(2, 1)))
      assert.same({14}, list(A({2, 2}, {4, 4}):reshape(1)))
      assert.same({14}, list(A:transpose()({4, 4}, {2, 2}):reshape(1, 1)))
      assert.same({1, 2, 3}, list(counted(1, 3):transpose():reshape(3)))
      assert.same({3, 0}, A({3, 2}, ":"):reshape(3, 0).shape)
      assert.same({0, 7}, A:transpose()({3, 2}, ":"):reshape(0, 7).shape)
   end)

   it("is an error where a copy would be needed (#78)", function()
      local A = counted(4, 6)
      local text = "numlu.reshape: the array is not contiguous in column "
         .. "order (A:isfortran()), so no view has the new shape; use "
         .. "A:copy():reshape(...)"
      usage(text, function() A:transpose():reshape(24) end)
      usage(text, function() A:transpose():reshape(6, 4) end)
      usage(text, function() A(2, ":"):reshape(2, 3) end)
      usage(text, function() A({1, 3}, ":"):reshape(18) end)
      usage(text, function() A(":", {6, 1, -1}):reshape(24) end)
      usage(text, function() counted(6):flip():reshape(2, 3) end)
      usage(text, function()
         numlu.zeros(4, {dtype = "complex128"}):real():reshape(2, 2)
      end)
   end)

   it("has no open axis and names the length that fits", function()
      local A = numlu.zeros(4, 6)
      local function bad(text, ...)
         local args = table.pack(...)
         usage("numlu.reshape: " .. text, function()
            A:reshape(table.unpack(args, 1, args.n))
         end)
      end
      local open = " is negative; there is no open axis, write the length "
         .. "out"
      bad("length -1 of axis 2" .. open .. " (here 8)", 3, -1)
      bad("length -1 of axis 1" .. open .. " (here 24)", -1)
      bad("length -1 of axis 1" .. open .. " (here 2)", {-1, 3, 4})
      bad("length -5 of axis 2" .. open .. " (here 8)", 3, -5)
      bad("length -1 of axis 2" .. open, 5, -1)
      bad("length -1 of axis 1" .. open, -1, -1)
      bad("length -2 of axis 2" .. open, 3, -2, -1)
      bad("length -1 of axis 1" .. open, -1, 0)
      bad("length " .. minint .. " of axis 1" .. open .. " (here 24)",
          minint)
      usage("numlu.reshape: length -1 of axis 1" .. open .. " (here 0)",
            function() numlu.zeros(0):reshape(-1, 3) end)
      -- an error of the shape comes before that of the layout
      usage("numlu.reshape: length -1 of axis 1" .. open .. " (here 24)",
            function() A:transpose():reshape(-1) end)
   end)

   it("refuses a shape that does not fit", function()
      local A = numlu.zeros(2, 3)
      local function bad(text, ...)
         local args = table.pack(...)
         usage("numlu.reshape: " .. text, function()
            A:reshape(table.unpack(args, 1, args.n))
         end)
      end
      bad("shape 2x3 has 6 elements, the new shape 4x2 has 8", 4, 2)
      bad("shape 2x3 has 6 elements, the new shape 0 has 0", 0)
      usage("numlu.reshape: shape 1 has 1 element, the new shape 2 has 2",
            function() numlu.zeros(1):reshape(2) end)
      bad("shape 4294967296x4294967296 of float64 needs more than 2^63 - 1 "
             .. "bytes", 1 << 32, 1 << 32)
      bad("no shape given")
      bad("the shape table is empty; an array has at least one axis", {})
      bad("a shape table and further arguments; give the shape either as a "
             .. "table or as lengths", {3, 2}, {order = "F"})
      bad("the shape table has the key 'order' besides its lengths 1 to 2",
          {3, 2, order = "F"})
      bad("length 2 of the shape table is string, not a number", {3, "2"})
      bad("length 1.5 of axis 2 has no integer representation", 4, 1.5)
      bad("33 lengths; an array has at most 32 axes",
          table.unpack(list(numlu.ones(33))))
      argError(2, "number expected, got table",
               function() A:reshape(6, {order = "F"}) end)
      argError(1, "number or table expected, got string",
               function() A:reshape("6") end)
      argError(1, "number or table expected, got nil",
               function() A:reshape(nil) end)
   end)

   it("reaches 32 axes", function()
      local shape = {}
      for a = 1, 32 do
         shape[a] = a <= 10 and 2 or 1
      end
      local H = counted(1024):reshape(shape)
      assert.same(shape, H.shape)
      assert.equals(1024, H[1024])
   end)
end)

describe("squeeze", function()
   it("drops the axes of length 1", function()
      assert.same({5}, numlu.zeros(1, 5, 1):squeeze().shape)
      assert.same({2, 3}, numlu.zeros(2, 1, 1, 3):squeeze().shape)
      assert.same({2, 3}, numlu.zeros(2, 3):squeeze().shape)
      assert.same({0, 2}, numlu.zeros(1, 0, 2):squeeze().shape)
      local A = counted(3, 1, 2)
      assert.same({2, 5}, list(A({2, 2}, ":", ":"):squeeze()))
   end)

   it("keeps one axis: there are no 0-D arrays (#115)", function()
      for ndim = 1, 4 do
         local shape = {}
         for a = 1, ndim do
            shape[a] = 1
         end
         local S = numlu.full(shape, 7):squeeze()
         assert.same({1}, S.shape)
         assert.equals(7.0, S[1])
      end
   end)

   it("refuses NumPy's axis", function()
      usage("numlu.squeeze: takes no argument besides the array; every "
               .. "axis of length 1 is dropped, a certain one by the index "
               .. "1: A(\":\", 1)",
            function() numlu.zeros(1, 1, 3):squeeze(1) end)
   end)
end)

describe("expand", function()
   it("makes rows and columns of a 1-D array", function()
      local v = numlu.array{1, 2, 3}
      assert.array_equal(numlu.array{{1, 2, 3}}, v:expand(1))
      assert.array_equal(numlu.array{{1}, {2}, {3}}, v:expand(2))
      -- also where reshape is an error
      local w = counted(6)({5, 1, -2})
      assert.same({1, 3}, w:expand(1).shape)
      assert.same({5, 3, 1}, list(w:expand(1)))
      assert.same({5, 3, 1}, list(w:expand(2)))
   end)

   it("puts the axis at every position and stays writable", function()
      local A, M = counted(2, 3), modelOf{2, 3}
      for a = 1, 3 do
         check(model.expand(M, a), A:expand(a))
      end
      assert.same({2, 1, 3}, A:expand(2.0).shape)
      A:expand(1):set(1, 2, 3, -6)
      assert.equals(-6, A(2, 3))
   end)

   it("refuses other positions", function()
      local A = numlu.zeros(2, 3)
      usage("numlu.expand: position 0: positions are 1..3 (positions count "
               .. "from 1)", function() A:expand(0) end)
      usage("numlu.expand: position -1: positions are 1..3; the last "
               .. "position is A.ndim + 1", function() A:expand(-1) end)
      usage("numlu.expand: position 4: positions are 1..3",
            function() A:expand(4) end)
      argError(1, "number expected, got no value",
               function() A:expand() end)
      argError(1, "number expected, got string",
               function() A:expand("1") end)
      argError(1, "number has no integer representation",
               function() A:expand(1.5) end)
   end)

   it("ends at 32 axes", function()
      local A = counted(3)
      for a = 2, 32 do
         A = A:expand(a % 2 == 0 and 1 or a)
         assert.equals(a, A.ndim)
      end
      assert.same({1, 2, 3}, list(A))
      usage("numlu.expand: the array has 32 axes already, the most an "
               .. "array can have", function() A:expand(33) end)
      usage("numlu.expand: position 34: positions are 1..33",
            function() A:expand(34) end)
      assert.same({3}, A:squeeze().shape)
   end)
end)

describe("diagonal", function()
   it("is every diagonal of every small matrix", function()
      for m = 0, 4 do
         for n = 0, 4 do
            local A, M = counted(m, n), modelOf{m, n}
            for k = -m, n do
               check(model.diagonal(M, k), A:diagonal(k))
               check(model.diagonal(model.transpose(M), -k),
                     A:transpose():diagonal(-k))
            end
            check(model.diagonal(M), A:diagonal())
            check(model.diagonal(M), A:diagonal(nil))
            for _, k in ipairs{-m - 1, n + 1, minint, maxint} do
               usage("numlu.diagonal: diagonal " .. k .. " does not exist; "
                        .. "shape " .. m .. "x" .. n .. " has the diagonals "
                        .. -m .. ".." .. n,
                     function() A:diagonal(k) end)
            end
         end
      end
   end)

   it("is the inverse of diag and can be written", function()
      local v = numlu.array{1, 2, 3}
      for k = -2, 2 do
         assert.array_equal(v, numlu.diag(v, k):diagonal(k))
      end
      local A = numlu.zeros(3, 3)
      A:diagonal():fill(1)
      assert.array_equal(numlu.eye(3), A)
      A:diagonal(-1):assign(numlu.array{5, 6})
      assert.array_equal(numlu.array{{1, 0, 0}, {5, 1, 0}, {0, 6, 1}}, A)
   end)

   it("refuses other arrays and offsets", function()
      usage("numlu.diagonal: a 2-D array is needed, got shape 3; the matrix "
               .. "with v on its diagonal is numlu.diag(v)",
            function() numlu.zeros(3):diagonal() end)
      usage("numlu.diagonal: a 2-D array is needed, got shape 2x2x2",
            function() numlu.zeros(2, 2, 2):diagonal() end)
      argError(1, "number has no integer representation",
               function() numlu.eye(2):diagonal(0.5) end)
      argError(1, "number expected, got table",
               function() numlu.eye(2):diagonal({k = 1}) end)
   end)
end)

describe("flip", function()
   it("reverses one axis", function()
      assert.same({3, 2, 1}, list(counted(3):flip()))
      assert.same({3, 2, 1}, list(counted(3):flip(1)))
      assert.same({3, 2, 1}, list(counted(3):flip(nil)))
      assert.same({1}, list(counted(1):flip()))
      local A, M = counted(2, 3, 4), modelOf{2, 3, 4}
      for a = 1, 3 do
         check(model.flip(M, a), A:flip(a))
         check(M, A:flip(a):flip(a))
      end
      assert.array_equal(A({2, 1, -1}, ":", ":"), A:flip(1))
   end)

   it("needs the axis for two or more axes (#216)", function()
      usage("numlu.flip: shape 1x800 needs an axis: A:flip(1) runs down "
               .. "each column, A:flip(2) along each row",
            function() numlu.zeros(1, 800):flip() end)
      usage("numlu.flip: shape 2x3x4 needs an axis: A:flip(k) runs along "
               .. "axis k, k = 1..3",
            function() numlu.zeros(2, 3, 4):flip() end)
      usage("numlu.flip: axis 0: axes are 1..2 (axes count from 1)",
            function() numlu.zeros(2, 3):flip(0) end)
      usage("numlu.flip: axis -1: axes are 1..2; the last axis is A.ndim",
            function() numlu.zeros(2, 3):flip(-1) end)
      usage("numlu.flip: axis 2: the only axis is 1",
            function() numlu.zeros(3):flip(2) end)
      argError(1, "number expected, got table",
               function() numlu.zeros(2, 3):flip({1, 2}) end)
      argError(1, "number has no integer representation",
               function() numlu.zeros(2, 3):flip(1.5) end)
   end)
end)

describe("real and imag", function()
   it("are the parts of a complex array", function()
      for _, c in ipairs{{"complex128", "float64"},
                         {"complex64", "float32"}} do
         local Z = numlu.zeros(2, 3, {dtype = c[1]})
         for k = 1, 6 do
            Z[k] = cmplx(k, -10 * k)
         end
         local R, I = Z:real(), Z:imag()
         assert.equals(c[2], R.dtype)
         assert.equals(c[2], I.dtype)
         assert.same({2, 3}, I.shape)
         for k = 1, 6 do
            assert.equals(1.0 * k, R[k])
            assert.equals(-10.0 * k, I[k])
         end
         R:fill(0)
         assert.equals(cmplx(0, -60), Z(2, 3))
         I:set(2, 3, 5)
         assert.equals(cmplx(0, 5), Z(2, 3))
         assert.equals(cmplx(0, -10), Z(1, 1))
         local T = Z:transpose()({3, 1, -2}, ":"):imag()
         assert.same({2, 2}, T.shape)
         assert.same({-50.0, -10.0, 5.0, -20.0}, list(T))
         assert.same({0, 3}, Z({2, 1}, ":"):imag().shape)
         -- an empty array whose buffer has no bytes
         assert.same({0}, numlu.zeros(0, {dtype = c[1]}):imag().shape)
      end
   end)

   it("on other dtypes: real is the array itself, imag an error (#64)",
      function()
         for _, dt in ipairs(dtypes) do
            if not dt:find("complex", 1, true) then
               local A = numlu.ones(2, 3, {dtype = dt})
               local R = A:real()
               assert.equals(dt, R.dtype)
               assert.array_equal(A, R)
               R[4] = dt ~= "bool" and 0 or false
               assert.is_false(A:equal(numlu.ones(2, 3, {dtype = dt})))
               usage("numlu.imag: a " .. dt .. " array has no imaginary "
                        .. "parts", function() A:imag() end)
            end
         end
      end)
end)

describe("readonly", function()
   it("shows the array but writes nothing", function()
      local A = counted(2, 3)
      local R = A:readonly()
      check(modelOf{2, 3}, R)
      usage(readOnly, function() R[1] = 5 end)
      usage("A:set: " .. readOnly, function() R:set(1, 1, 5) end)
      usage("A:fill: " .. readOnly, function() R:fill(5) end)
      usage("A:assign: " .. readOnly, function() R:assign(A) end)
      A[1] = 7
      assert.equals(7, R[1])
      check(R:permute(1, 2) and {shape = {2, 3}, at = function(idx)
         return A(idx[1], idx[2])
      end}, R:readonly())
   end)

   it("passes on to every view of the view", function()
      local Z = numlu.zeros(2, 2, {dtype = "complex128"})
      local R = Z:readonly()
      local a, b = R:split(2)
      for name, V in pairs{
         slice = R(1, ":"), transpose = R:transpose(),
         permute = R:permute(2, 1), reshape = R:reshape(4),
         squeeze = R:squeeze(), expand = R:expand(1),
         diagonal = R:diagonal(), flip = R:flip(1), real = R:real(),
         imag = R:imag(), readonly = R:readonly(), split1 = a, split2 = b,
      } do
         local ok, msg = pcall(function() V[1] = 1 end)
         assert.is_false(ok, name)
         assert.equals(readOnly, msg:sub(-#readOnly))
      end
      assert.array_equal(numlu.zeros(2, 2, {dtype = "complex128"}), Z)
      -- the views of the array itself stay writable
      Z:transpose()[1] = 1
      assert.equals(cmplx(1, 0), R[1])
   end)
end)

describe("split", function()
   it("returns the parts one after the other (#124)", function()
      local A, M = counted(4, 6), modelOf{4, 6}
      for axis = 1, 2 do
         for n = 1, 6 do
            if M.shape[axis] % n == 0 then
               local parts = {A:split(n, axis)}
               assert.equals(n, #parts)
               for i = 1, n do
                  check(model.part(M, n, axis, i), parts[i])
               end
            end
         end
      end
      assert.equals(2, select("#", A:split(2)))
      local up, down = A:split(2.0, nil)
      check(model.part(M, 2, 1, 1), up)
      check(model.part(M, 2, 1, 2), down)
      down[1] = -3
      assert.equals(-3, A(3, 1))
      -- backwards, and an axis without elements
      assert.same({2, 1}, list((select(3, counted(6):flip():split(3)))))
      local e = {numlu.zeros(0, 4):split(3)}
      assert.equals(3, #e)
      assert.same({0, 4}, e[3].shape)
      e = {numlu.zeros(0, 4):split(2, 2)}
      assert.same({0, 2}, e[2].shape)
   end)

   it("refuses parts of different lengths and other numbers", function()
      local A = numlu.zeros(7, 4)
      usage("numlu.split: 3 parts of equal length do not fit: axis 1 has "
               .. "length 7; parts of different lengths are slices: "
               .. "A({a, b}, ...)", function() A:split(3) end)
      usage("numlu.split: 8 parts of equal length do not fit: axis 2 has "
               .. "length 4; parts of different lengths are slices: "
               .. "A({a, b}, ...)", function() A:split(8, 2) end)
      usage("numlu.split: 0 parts; at least 1 is needed",
            function() A:split(0) end)
      usage("numlu.split: -1 parts; at least 1 is needed",
            function() A:split(-1) end)
      usage("numlu.split: the number of parts is a table; parts of "
               .. "different lengths are slices: A({a, b}, ...)",
            function() A:split({2, 5}) end)
      usage("numlu.split: axis 3: axes are 1..2",
            function() A:split(2, 3) end)
      argError(1, "number expected, got no value",
               function() A:split() end)
      argError(1, "number has no integer representation",
               function() A:split(1.5) end)
      argError(2, "number expected, got string",
               function() A:split(7, "1") end)
   end)

   it("ends at the number of results Lua can return", function()
      local v = counted(100000)
      local t = {v:split(100000)}
      assert.equals(100000, #t)
      assert.same({100000}, list(t[100000]))
      local E = numlu.zeros(0)
      for _, n in ipairs{2000000, 1 << 31, maxint} do
         usage("numlu.split: " .. n .. " parts are more results than Lua "
                  .. "can return", function() E:split(n) end)
      end
   end)
end)

-- ---- Views of views -----------------------------------------------------

describe("a chain of views", function()
   -- Random chains of all functions and of slices on int64 arrays with one
   -- to four axes: every step is compared with the model, reshape works
   -- exactly on the views that are contiguous in column order, and what is
   -- written through the last view arrives in the first array.
   it("has the elements of the model", function()
      math.randomseed(20261231, 95)
      local rnd = math.random
      local used, refused = {}, 0
      local steps = {
         transpose = function(M, V)
            if #M.shape == 2 then
               return model.transpose(M), V:transpose()
            end
         end,
         permute = function(M, V)
            local p = {}
            for a = 1, #M.shape do
               table.insert(p, rnd(#p + 1), a)
            end
            return model.permute(M, p), V:permute(p)
         end,
         expand = function(M, V)
            if #M.shape < 5 then
               local a = rnd(#M.shape + 1)
               return model.expand(M, a), V:expand(a)
            end
         end,
         squeeze = function(M, V)
            return model.squeeze(M), V:squeeze()
         end,
         diagonal = function(M, V)
            if #M.shape == 2 then
               local k = rnd(-M.shape[1], M.shape[2])
               return model.diagonal(M, k), V:diagonal(k)
            end
         end,
         flip = function(M, V)
            local a = rnd(#M.shape)
            return model.flip(M, a), V:flip(a)
         end,
         real = function(M, V)
            return M, V:real()
         end,
         split = function(M, V)
            local a, n = rnd(#M.shape), rnd(3)
            if M.shape[a] % n == 0 then
               local i = rnd(n)
               return model.part(M, n, a, i), (select(i, V:split(n, a)))
            end
         end,
         slice = function(M, V)
            local a = rnd(#M.shape)
            local len = M.shape[a]
            if len > 0 then
               local lo, hi = rnd(len), rnd(len)
               local s = rnd(2) * (hi >= lo and 1 or -1)
               local args = {}
               for b = 1, #M.shape do
                  args[b] = ":"
               end
               args[a] = {lo, hi, s}
               return model.slice(M, a, lo, hi, s), V(table.unpack(args))
            end
         end,
         reshape = function(M, V)
            -- the factors of the number of elements, spread at random
            local n = count(M.shape)
            local shape = {}
            for a = 1, rnd(3) do
               shape[a] = 1
            end
            if n == 0 then
               shape[rnd(#shape)] = 0
            end
            local f = 2
            while n > 1 do
               if n % f == 0 then
                  local a = rnd(#shape)
                  shape[a] = shape[a] * f
                  n = n // f
               else
                  f = f + 1
               end
            end
            if isfortran(M) then
               return model.reshape(M, shape), V:reshape(shape)
            end
            assert.matches("is not contiguous in column order",
                           errorOf(V.reshape, V, shape), 1, true)
            refused = refused + 1
         end,
      }
      local order = {}
      for name in pairs(steps) do
         order[#order + 1] = name
         used[name] = 0
      end
      table.sort(order)
      for _ = 1, 400 do
         local shape = {}
         for a = 1, rnd(4) do
            shape[a] = rnd(20) == 1 and 0 or rnd(6)
         end
         local A = counted(shape)
         local M, V = modelOf(shape), A
         for _ = 1, 6 do
            local name = order[rnd(#order)]
            local m, v = steps[name](M, V)
            if m then
               M, V = m, v
               used[name] = used[name] + 1
               check(M, V)
            end
         end
         local expected = list(A)
         for k, e in ipairs(values(M)) do
            V[k] = -e
            expected[e] = -e
         end
         assert.same(expected, list(A))
      end
      for name, n in pairs(used) do
         assert.is_true(n > 30, name .. " only " .. n .. " times")
      end
      assert.is_true(refused > 50)
   end)

   it("works on every dtype", function()
      for _, dt in ipairs(dtypes) do
         local A = numlu.zeros(2, 3, {dtype = dt})
         A[4] = dt == "bool" or 1
         local V = A:transpose():flip(1):expand(2)
         assert.equals(dt, V.dtype)
         assert.same({3, 1, 2}, V.shape)
         -- element 4 is A(2, 2), so V(2, 1, 2)
         assert.equals(A[4], V(2, 1, 2))
         assert.equals(A[1], V(1, 1, 1))
         assert.equals(A[4], A:reshape(6)[4])
         assert.equals(A[4], A:diagonal()[2])
      end
   end)

   it("computes no address of an array without elements", function()
      -- an axis so long that a stride times an index leaves int64
      local n = 1 << 59
      local E = numlu.zeros(0, n)
      assert.same({0, n}, E:flip(2).shape)
      assert.same({0, n}, E:flip(1).shape)
      assert.same({n, 0}, E:transpose().shape)
      assert.same({n, 0}, E:transpose():flip(1):flip(2).shape)
      assert.same({0}, E:diagonal(n).shape)
      assert.same({0}, E:transpose():diagonal(-n).shape)
      assert.same({0, n // 4}, (select(4, E:split(4, 2))).shape)
      assert.same({0, 1, n}, E:expand(2).shape)
      assert.same({n, 0}, E:reshape(n, 0).shape)
      assert.same({0, n}, E:real():readonly():permute(1, 2).shape)
      assert.same({0, 1 << 58}, numlu.zeros(0, 1 << 58,
                                            {dtype = "complex128"}):imag()
                     .shape)
   end)
end)

describe("a view of the target as the source of assign", function()
   it("gives the result of reading the source first (#241)", function()
      -- the case of the core's overlap test: the element sizes differ
      local n = 40
      local Z = numlu.zeros(n, {dtype = "complex128"})
      for k = 1, n do
         Z[k] = cmplx(k, 100 + k)
      end
      Z({2, n}):assign(Z({1, n - 1}):imag())
      assert.equals(cmplx(1, 101), Z[1])
      for k = 2, n do
         assert.equals(cmplx(99 + k, 0), Z[k])
      end
      -- one part into the other: no shared bytes
      Z:real():assign(Z:imag())
      assert.equals(cmplx(101, 101), Z[1])
      assert.equals(cmplx(0, 0), Z[2])
   end)

   it("works for transposed, flipped and random views", function()
      local A = counted(5, 5)
      A:assign(A:transpose())
      check(model.transpose(modelOf{5, 5}), A)
      A = counted(5, 4)
      A:assign(A:flip(1))
      check(model.flip(modelOf{5, 4}, 1), A)
      -- rows of the lower half from the diagonal and so on: two random
      -- views of one shape on one complex array
      math.randomseed(95, 20261231)
      local rnd = math.random
      local function pick(V, len)
         local pickers = {
            function() return V(rnd(6), {1, len}) end,
            function() return V({len, 1, -1}, rnd(6)) end,
            function() return V:diagonal()({1, len}) end,
            function() return V:transpose()({2, len + 1}, rnd(6)) end,
            function() return V:flip(1):diagonal()({1, len}) end,
            function() return V:reshape(36)({rnd(10), 36})({1, len}) end,
         }
         local W = pickers[rnd(#pickers)]()
         local part = rnd(3)
         return part == 1 and W:real() or part == 2 and W:imag() or W
      end
      local done = 0
      while done < 300 do
         local Z = numlu.zeros(6, 6, {dtype = "complex128"})
         for k = 1, 36 do
            Z[k] = cmplx(k, -k)
         end
         local len = rnd(5)
         local T, S = pick(Z, len), pick(Z, len)
         if T.dtype == "complex128" or S.dtype == "float64" then
            local source = list(S)
            local Y = numlu.zeros(6, 6, {dtype = "complex128"})
            Y:assign(Z)
            T:assign(S)
            for k = 1, len do
               assert.equals(T.dtype == "complex128"
                                and source[k] + cmplx(0, 0) or source[k],
                             T[k])
            end
            -- nothing else was written: as many elements differ as T has
            -- at most
            local differ = 0
            for k = 1, 36 do
               differ = differ + (Y[k] ~= Z[k] and 1 or 0)
            end
            assert.is_true(differ <= len)
            done = done + 1
         end
      end
   end)
end)

-- ---- Memory -------------------------------------------------------------

describe("the memory of the views", function()
   local saved
   before_each(function()
      saved = numlu.gcoptions()
      collectgarbage()
      collectgarbage()
   end)
   after_each(function() numlu.gcoptions(saved) end)

   -- a call of every function on a 2 x 2 complex array
   local calls = {
      diagonal = function(A) return A:diagonal() end,
      expand = function(A) return A:expand(1) end,
      flip = function(A) return A:flip(1) end,
      imag = function(A) return A:imag() end,
      permute = function(A) return A:permute(2, 1) end,
      readonly = function(A) return A:readonly() end,
      real = function(A) return A:real() end,
      reshape = function(A) return A:reshape(4) end,
      split = function(A) return A:split(2) end,
      squeeze = function(A) return A:squeeze() end,
      transpose = function(A) return A:transpose() end,
   }

   it("is that of the array, which each keeps alive", function()
      for _, name in ipairs(names) do
         collectgarbage()
         local before = numlu.memstats()
         local A = numlu.full(2, 2, 3, {dtype = "complex128"})
         local s = numlu.memstats()
         local v, w = calls[name](A)
         local t = numlu.memstats()
         assert.equals(s.live_buffers, t.live_buffers)
         assert.equals(s.live_bytes, t.live_bytes)
         assert.equals(s.since_gc + (w and 2 or 1) * 128, t.since_gc,
                       name)
         assert.is_false(A:free())
         assert.equals(name == "imag" and 0.0
                          or name == "real" and 3.0 or cmplx(3, 0), v[1])
         if w then
            assert.is_false(w:free())
         end
         assert.is_true(v:free())
         assert.equals(before.live_buffers, numlu.memstats().live_buffers)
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

   local function message(name)
      return "numlu." .. name .. ": argument #1 is an array that "
         .. released
   end

   it("may be released by the threshold GC before the call", function()
      for _, name in ipairs(names) do
         numlu.gcoptions{threshold = 0, factor = 0}
         local A = numlu.zeros(2, 2, {dtype = "complex128"})
         arm(A, {})
         usage(message(name), function() calls[name](A) end)
         numlu.gcoptions(saved)
         collectgarbage()
      end
   end)

   it("may be released while the view is created (#205)", function()
      -- Making a view allocates no buffer, so the emergency collection of
      -- numlu never runs in it (numlu.__testfailalloc does not reach it):
      -- Lua's own collector works at every allocation instead, as in
      -- index_spec.lua. The full collection makes the parameters take
      -- effect.
      numlu.gcoptions{threshold = 1 << 40, cap = 1 << 40}
      local mode = collectgarbage("incremental")
      local old = {}
      for name, v in pairs{pause = 0, stepmul = 1000, stepsize = 1} do
         old[name] = collectgarbage("param", name, v)
      end
      collectgarbage()
      finally(function()
         for name, v in pairs(old) do
            collectgarbage("param", name, v)
         end
         collectgarbage(mode)
      end)
      local live = numlu.memstats().live_buffers
      for _, name in ipairs(names) do
         -- a try runs a whole cycle of the collector; the first that hits
         -- the call is enough
         local call, inside, tries = calls[name], 0, 0
         while inside == 0 and tries < 30 do
            tries = tries + 1
            local A = numlu.ones(2, 2, {dtype = "complex128"})
            local note = {ran = false}
            arm(A, note)
            local before = note.ran
            local ok, r = pcall(call, A)
            if ok then
               assert.is_true(#r > 0)
            else
               assert.equals(message(name), (r:gsub(pos, "")))
               inside = inside + (before and 0 or 1)
            end
         end
         assert.is_true(inside > 0, name)
      end
      collectgarbage()
      collectgarbage()
      assert.is_true(numlu.memstats().live_buffers <= live + 1)
   end)
end)
