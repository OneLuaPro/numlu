-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- write_spec.lua - A:set(i, j, v), V:assign(B), V:fill(x) (task api-write;
-- API catalog section 2, design sections 5 to 9, #16, #61, #107, #151,
-- #164, #179, #217, #222, #241, #242, #261). A[k] = v, the same writing
-- rule, is in linear_spec.lua; the emergency collection inside assign in
-- process/hooks_spec.lua; {mask = M} of assign and fill (task sel-index,
-- #73, #149, #196, #284) is here and, against NumPy's results, in
-- select_spec.lua; received and read-only arrays in
-- process/received_spec.lua; the kernels themselves are checked in
-- test/c/test_core_kernel.c, the overlap test in test_core_iter.c.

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
-- the computing and helper types by kind (design section 7)
local kindOf = {bool = 1, int64 = 2, float64 = 3, complex128 = 4}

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

local pos = "^[^\n]-write_spec%.lua:%d+: "

-- f() must raise exactly "<position><text>", the position being the line
-- of this file that called the method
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

-- an array of the shape whose element k is k
local function counted(...)
   local A = numlu.zeros(...)
   for k = 1, #A do
      A[k] = k
   end
   return A
end

-- which elements of an array of the shape the view A(args) shows, in
-- column order
local function shown(shape, args)
   local t = list(counted(shape)(table.unpack(args, 1, #shape)))
   for k, v in ipairs(t) do
      t[k] = math.tointeger(v)
   end
   return t
end

-- two different values that dtype holds exactly
local function two(dtype)
   if dtype == "bool" then
      return true, false
   elseif dtype:find("complex") then
      return cmplx(1.5, -2), cmplx(0, 7)
   elseif dtype:find("float") then
      return -2.5, 7
   end
   return 100, 7
end

-- Slices of a 2 x 3 x 4 array: whole, planes, columns and rows, steps in
-- both directions, single elements that keep their axes, no element
local cubeViews = {
   {":", ":", ":"}, {2, ":", ":"}, {":", {3, 1, -1}, 2}, {":", 2, 3},
   {1, ":", 4}, {{2, 1, -1}, {1, 3, 2}, {4, 1, -3}}, {1, 2, {2, 4}},
   {":", {2, 2}, ":"}, {{1, 1}, {3, 3}, {4, 4}}, {":", {2, 1}, ":"},
}

describe("A:set(i, j, v)", function()
   it("writes the element A(i, j)", function()
      local A = numlu.zeros(2, 3, 4)
      for l = 1, 4 do
         for j = 1, 3 do
            for i = 1, 2 do
               A:set(i, j, l, 100 * i + 10 * j + l)
            end
         end
      end
      for l = 1, 4 do
         for j = 1, 3 do
            for i = 1, 2 do
               assert.equals(100.0 * i + 10 * j + l, A(i, j, l))
            end
         end
      end
      local v = numlu.zeros(3)
      v:set(2, 5)
      v:set(3.0, 6)              -- a float with an integer value
      assert.same({0.0, 5.0, 6.0}, list(v))
      assert.equals(0, select("#", v:set(1, 1)))
   end)

   it("writes through a view", function()
      local A = numlu.zeros(3, 4)
      A({3, 1, -2}, {2, 4}):set(1, 3, 9)
      assert.equals(9.0, A(3, 4))
      A(":", 2):set(2, 8)
      assert.equals(8.0, A(2, 2))
      local sum = 0
      for _, x in pairs(A) do
         sum = sum + x
      end
      assert.equals(17.0, sum)
   end)

   it("converts the value by the rule of A[k] = v (#61, #151)", function()
      local values = {
         true, false, 0, 1, -1, 127, 128, 255, 256, -32769, 65535, 65536,
         1 << 31, 1 << 32, maxint, minint, 0.5, -0.0, 3.0, 1e300, 2.0 ^ 63,
         inf, -inf, nan, cmplx(1, 2), "1", {}, print,
      }
      for _, dt in ipairs(dtypes) do
         local start = two(dt)
         for i, v in ipairs(values) do
            local A = numlu.full(2, 3, start, {dtype = dt})
            local B = numlu.full(2, 3, start, {dtype = dt})
            local ok, msg = pcall(A.set, A, 2, 2, v)
            local ok2, msg2 = pcall(mt.__newindex, B, 4, v)
            local what = dt .. ", value " .. i
            assert.equals(ok2, ok, what)
            if not ok then
               assert.equals("A:set: "
                                .. msg2:gsub("A%[4%]", "A(2, 2)"), msg)
            end
            assert.is_true(A:equal(B, {equal_nan = true}), what)
            if dt == "float64" and v == 0 then
               assert.equals(1 / v, 1 / A[4])       -- the sign of -0.0
            end
         end
      end
   end)

   it("names the element whose value does not fit", function()
      local U = numlu.zeros(2, 3, {dtype = "uint8"})
      usage("A:set: the value for A(2, 1) is 300, outside the range of uint8",
            function() U:set(2, 1, 300) end)
      usage("A:set: the value for A(2, 3) is nil; elements are numbers, "
               .. "Booleans or complex values",
            function() U:set(2.0, 3, nil) end)
      usage("A:set: the value for A(1) is a Boolean, which a float64 array "
               .. "cannot hold", function() numlu.zeros(1):set(1, true) end)
      assert.same({0, 0, 0, 0, 0, 0}, list(U))
   end)

   it("checks every index before it writes (#217)", function()
      local A = counted(2, 3)
      local V = A({1, 1}, {2, 2})          -- a wrong address would hit A
      usage("A:set: index -1 on axis 1: nothing counts from the end; the "
               .. "last index is A:size(1) (here 2)",
            function() A:set(-1, 2, 9) end)
      usage("A:set: index -1 on axis 2: nothing counts from the end; the "
               .. "last index is A:size(2) (here 1)",
            function() V:set(1, -1, 9) end)
      usage("A:set: index 0 on axis 2: indices count from 1",
            function() V:set(1, 0, 9) end)
      usage("A:set: index 2 on axis 1: the axis has length 1",
            function() V:set(2, 1, 9) end)
      usage("A:set: index 1.5 on axis 1 is not an integer",
            function() V:set(1.5, 1, 9) end)
      usage("A:set: index " .. maxint .. " on axis 2: the axis has length 1",
            function() V:set(1, maxint, 9) end)
      usage("A:set: index -1 on axis 1: nothing counts from the end; the "
               .. "last index is #x (here 3)",
            function() A(1, ":"):set(-1, 9) end)
      usage("A:set: index 1 on axis 2: the axis has length 0",
            function() numlu.zeros(2, 0):set(1, 1, 9) end)
      -- the index is checked before the value
      usage("A:set: index 0 on axis 1: indices count from 1",
            function() V:set(0, 1, "x") end)
      assert.same(list(counted(2, 3)), list(A))
   end)

   it("takes one index per axis and a value", function()
      local A = counted(2, 3)
      usage("A:set: shape 2x3 needs 2 indices and a value, got 2 arguments",
            function() A:set(1, 9) end)
      usage("A:set: shape 2x3 needs 2 indices and a value, got 4 arguments",
            function() A:set(1, 1, 1, 9) end)
      usage("A:set: shape 2x3 needs 2 indices and a value, got 0 arguments",
            function() A:set() end)
      usage("A:set: shape 6 needs 1 index and a value, got 1 argument",
            function() counted(6):set(9) end)
      local no = "; set writes one element, a slice is written with "
         .. "A(...):fill(x) or A(...):assign(B)"
      usage("A:set: index on axis 1 is a table" .. no,
            function() A:set({1, 2}, 1, 9) end)
      usage("A:set: index on axis 2 is a string" .. no,
            function() A:set(1, ":", 9) end)
      usage("A:set: index on axis 2 is nil, not an integer",
            function() A:set(1, nil, 9) end)
      usage("A:set: index on axis 1 is a numlu array, not an integer",
            function() A:set(A, 1, 9) end)
      argError(1, "numlu.array expected, got table",
               function() mt.set({}, 1, 9) end)
      assert.same(list(counted(2, 3)), list(A))
   end)
end)

describe("V:fill(x)", function()
   it("writes every element the view shows and no other", function()
      for _, dt in ipairs(dtypes) do
         local a, b = two(dt)
         for n, args in ipairs(cubeViews) do
            local A = numlu.full(2, 3, 4, a, {dtype = dt})
            local expected = list(A)
            A(table.unpack(args)):fill(b)
            for _, k in ipairs(shown({2, 3, 4}, args)) do
               expected[k] = numlu.full(1, b, {dtype = dt})[1]
            end
            for k = 1, #A do
               assert.is_true(A[k] == expected[k],
                              dt .. ", view " .. n .. ", element " .. k)
            end
         end
      end
   end)

   it("fills long arrays to the last element", function()
      for _, n in ipairs{1, 63, 64, 65, 1023, 1025, 4099} do
         local A = numlu.zeros(n + 2, {dtype = "int16"})
         A({2, n + 1}):fill(-7)
         assert.equals(0, A[1])
         assert.equals(0, A[n + 2])
         assert.is_true(A({2, n + 1}):allclose(-7))
      end
      local B = numlu.zeros(100, 100)
      B({1, 100, 3}, {100, 1, -2}):fill(2)
      for j = 1, 100 do
         for i = 1, 100 do
            assert.equals((i % 3 == 1 and j % 2 == 0) and 2.0 or 0.0,
                          B(i, j))
         end
      end
   end)

   it("converts the value by the rule of A[k] = v (#61, #151)", function()
      local no = "; elements are numbers, Booleans or complex values"
      local cases = {
         {"float64", true, "a Boolean, which a float64 array cannot hold"},
         {"bool", 0, "a number, which a bool array cannot hold"},
         {"int64", 2.5, "2.5, which has no integer representation for "
             .. "int64"},
         {"int64", nan, "nan, which has no integer representation for "
             .. "int64"},
         {"uint8", 300, "300, outside the range of uint8"},
         {"uint8", -1.0, "-1, outside the range of uint8"},
         {"float64", cmplx(1, 2), "a complex value, which a float64 array "
             .. "cannot hold"},
         {"float64", "0", "a string" .. no},
         {"float64", nil, "nil" .. no},
         {"float64", {0}, "a table" .. no},
      }
      for _, c in ipairs(cases) do
         local A = numlu.full(2, 2, (two(c[1])), {dtype = c[1]})
         local before = list(A)
         usage("A:fill: the value is " .. c[3], function() A:fill(c[2]) end)
         assert.same(before, list(A))
         -- the value is checked also where there is nothing to write
         usage("A:fill: the value is " .. c[3],
               function() numlu.zeros(0, {dtype = c[1]}):fill(c[2]) end)
      end
      local F = numlu.zeros(2, {dtype = "float32"})
      F:fill(1e300)                              -- as astype (#179)
      assert.same({inf, inf}, list(F))
      local I = numlu.zeros(2, {dtype = "int64"})
      I:fill(3.0)
      assert.same({3, 3}, list(I))
      assert.equals("integer", math.type(I[1]))
      I:fill(maxint)
      assert.same({maxint, maxint}, list(I))
      local X = numlu.ones(3)
      X:fill(nan)
      assert.is_true(X[1] ~= X[1] and X[3] ~= X[3])
      X:fill(-0.0)
      assert.equals(-inf, 1 / X[3])
   end)

   it("checks its arguments and returns nothing", function()
      local A = numlu.ones(2, 2)
      assert.equals(0, select("#", A:fill(1)))
      assert.equals(0, select("#", A:fill(1, nil)))
      argError(1, "value expected", function() A:fill() end)
      argError(2, "options table expected, got number",
               function() A:fill(1, 2) end)
      usage("A:fill: the value is a numlu array; A:assign(B) writes the "
               .. "elements of an array", function() A:fill(A) end)
      argError(1, "numlu.array expected, got a plain table; use "
                  .. "numlu.array{...}", function() mt.fill({}, 1) end)
      assert.same({1.0, 1.0, 1.0, 1.0}, list(A))
   end)

   it("has no counting from the end in its slices (#217)", function()
      local A = numlu.ones(8)
      usage("slice {-2, 8} on axis 1: bound -2: nothing counts from the "
               .. "end; to the end use {a, #x} (here 8)",
            function() A({-2, 8}):fill(0) end)
      assert.is_true(A:allclose(1))
   end)
end)

describe("V:assign(B)", function()
   it("copies the elements of every allowed pair of dtypes and refuses "
         .. "every other one (#61, #179)", function()
      local pairsAllowed = 0
      for _, from in ipairs(dtypes) do
         local x, y = two(from)
         local B = arr({{x, y, y}, {y, x, y}}, from)
         for _, to in ipairs(dtypes) do
            local A = numlu.full(2, 3, (two(to)), {dtype = to})
            local before = list(A)
            local what = from .. " into " .. to
            local kf, kt = kindOf[from], kindOf[to]
            if from == to or (kf and kt and kf <= kt) then
               pairsAllowed = pairsAllowed + 1
               A:assign(B)
               for k = 1, #A do
                  local v = B[k]
                  if from == "bool" and to ~= "bool" then
                     v = v and 1 or 0
                  end
                  assert.is_true(A[k] == v
                                    or to == "complex128"
                                    and A[k] == cmplx(v, 0), what)
               end
            else
               local text = "A:assign: dtype " .. from .. " does not go into "
                  .. to
               if from:find("complex") and not to:find("complex") then
                  text = text .. "; use B:real() or B:abs()"
               else
                  if not (kf and kt) then
                     text = text .. ": a storage type meets only its own "
                        .. "dtype"
                  end
                  text = text .. "; convert B with B:astype(\"" .. to .. "\")"
               end
               usage(text, function() A:assign(B) end)
               assert.same(before, list(A), what)
            end
         end
      end
      assert.equals(18, pairsAllowed)
   end)

   it("copies long arrays to the last element", function()
      for _, n in ipairs{1, 63, 64, 65, 1025, 4099} do
         local B = numlu.seq(1, n, 1, {dtype = "int64"})
         local A = numlu.zeros(n + 2)
         A({2, n + 1}):assign(B)
         assert.is_true(A({2, n + 1}):equal(B))
         assert.equals(0.0, A[1])
         assert.equals(0.0, A[n + 2])
         A({n + 1, 2, -1}):assign(B)
         assert.equals(1.0 * n, A[2])
         assert.equals(1.0, A[n + 1])
      end
      -- across: rows of the target from columns of the source
      local A, B = numlu.zeros(70, 90), counted(70, 90)
      for i = 1, 70 do
         A(i, ":"):assign(B(71 - i, {90, 1, -1}))
      end
      for j = 1, 90 do
         for i = 1, 70 do
            assert.equals(B(71 - i, 91 - j), A(i, j))
         end
      end
   end)

   it("stretches the source's axes of length 1, never the target",
      function()
         local lens = {2, 3, 4}
         for bits = 0, 7 do
            local shape = {}
            for j = 1, 3 do
               shape[j] = bits >> (j - 1) & 1 == 1 and 1 or lens[j]
            end
            local B = counted(shape)
            local A = numlu.zeros(lens)
            A:assign(B)
            local function at(j, i)
               return shape[j] == 1 and 1 or i
            end
            for l = 1, 4 do
               for j = 1, 3 do
                  for i = 1, 2 do
                     assert.equals(B(at(1, i), at(2, j), at(3, l)),
                                   A(i, j, l))
                  end
               end
            end
            if bits > 0 then
               local text = "A:assign: shape 2x3x4 does not fit into "
                  .. table.concat(shape, "x")
               usage(text, function() B:assign(A) end)
               assert.same(list(counted(shape)), list(B))
            end
         end
      end)

   it("names shapes that do not match (#72)", function()
      local A = numlu.zeros(3, 4)
      usage("A:assign: shape 4x3 does not fit into 3x4",
            function() A:assign(numlu.ones(4, 3)) end)
      usage("A:assign: shape 3x0 does not fit into 3x4",
            function() A:assign(numlu.ones(3, 0)) end)
      local expand = "A:assign: ndim %d and %d differ; use v:expand(1) for "
         .. "a row or v:expand(2) for a column"
      usage(expand:format(2, 1), function() A:assign(numlu.ones(4)) end)
      usage(expand:format(1, 2),
            function() A(1, ":"):assign(numlu.ones(1, 4)) end)
      usage("A:assign: ndim 2 and 3 differ (shapes 3x4 and 3x4x1); "
               .. "A:expand(k) adds an axis of length 1",
            function() A:assign(numlu.ones(3, 4, 1)) end)
      -- the dtypes come first
      usage("A:assign: dtype complex128 does not go into float64; use "
               .. "B:real() or B:abs()", function()
                  A:assign(numlu.ones(4, {dtype = "complex128"})) end)
      assert.is_true(A:allclose(0))
   end)

   it("writes nothing into a target without elements", function()
      local A = numlu.zeros(3, 0)
      A:assign(numlu.ones(3, 0))
      A:assign(numlu.ones(1, 1))
      A:assign(numlu.ones(3, 1))
      assert.equals(0, #A)
      local B = counted(3, 4)
      B({2, 1}, ":"):assign(B({2, 1}, ":"))
      assert.same(list(counted(3, 4)), list(B))
   end)

   it("checks its arguments and returns nothing", function()
      local A = numlu.ones(2)
      local B = numlu.zeros(2)
      assert.equals(0, select("#", A:assign(A)))
      assert.equals(0, select("#", A:assign(A, nil)))
      local use = "; A:fill(x) writes one value into every element"
      usage("A:assign: the source is a number" .. use,
            function() A:assign(5) end)
      usage("A:assign: the source is a Boolean" .. use,
            function() A:assign(true) end)
      usage("A:assign: the source is a complex value" .. use,
            function() A:assign(cmplx(1, 2)) end)
      argError(1, "numlu.array expected, got a plain table; use "
                  .. "numlu.array{...}", function() A:assign({1, 2}) end)
      argError(1, "numlu.array expected, got no value",
               function() A:assign() end)
      argError(1, "numlu.array expected, got string",
               function() A:assign("x") end)
      argError(2, "options table expected, got numlu.array",
               function() A:assign(B, B) end)
      assert.same({1.0, 1.0}, list(A))
   end)
end)

describe("V:assign(B) from the same memory (#241)", function()
   it("reads the source before it writes", function()
      local v = counted(6)
      v({2, 6}):assign(v({1, 5}))
      assert.same({1.0, 1.0, 2.0, 3.0, 4.0, 5.0}, list(v))
      v = counted(6)
      v({1, 5}):assign(v({2, 6}))
      assert.same({2.0, 3.0, 4.0, 5.0, 6.0, 6.0}, list(v))
      v = counted(5)
      v:assign(v({5, 1, -1}))
      assert.same({5.0, 4.0, 3.0, 2.0, 1.0}, list(v))
      -- one row of the target over all, itself included
      local A = counted(2, 3)
      A:assign(A({2, 2}, ":"))
      assert.same({2.0, 2.0, 4.0, 4.0, 6.0, 6.0}, list(A))
      A:assign(A)
      assert.same({2.0, 2.0, 4.0, 4.0, 6.0, 6.0}, list(A))
   end)

   it("gives the result of separate arrays for random slices", function()
      -- a generator of its own, so every run tests the same slices
      local seed = 20261231
      local function rnd(lo, hi)
         seed = (seed * 1103515245 + 12345) % 2147483648
         return lo + (seed >> 8) % (hi - lo + 1)
      end
      -- a slice of len elements of an axis of n
      local function slice(n, len)
         local s = len > 1 and rnd(1, (n - 1) // (len - 1)) or 1
         local a = rnd(1, n - (len - 1) * s)
         local b = a + (len - 1) * s
         if rnd(0, 1) == 1 then
            return {b, a, -s}
         end
         return {a, b, s}
      end
      local copies = 0
      collectgarbage("stop")               -- live_buffers counts garbage
      finally(function() collectgarbage("restart") end)
      for round = 1, 400 do
         local shape, to, from, len, flen = {}, {}, {}, {}, {}
         for j = 1, rnd(1, 3) do
            shape[j] = rnd(1, 6)
            len[j] = rnd(1, shape[j])
            flen[j] = rnd(1, 5) == 1 and 1 or len[j]
            to[j] = slice(shape[j], len[j])
            from[j] = slice(shape[j], flen[j])
         end
         local at, src = shown(shape, to), shown(shape, from)
         local A = counted(shape)
         local expected = list(A)
         for k = 1, #at do
            local rest, p, step = k - 1, 1, 1
            for j = 1, #shape do
               local i = rest % len[j]
               rest = rest // len[j]
               if flen[j] > 1 then
                  p = p + i * step
               end
               step = step * flen[j]
            end
            expected[at[k]] = 1.0 * src[p]
         end
         numlu.memstats{reset = true}
         local before = numlu.memstats().live_buffers
         A(table.unpack(to)):assign(A(table.unpack(from)))
         local s = numlu.memstats()
         assert.equals(before, s.live_buffers)
         copies = copies + s.peak_buffers - before
         assert.same(expected, list(A), "round " .. round)
      end
      assert.is_true(copies > 50 and copies < 350, "copies: " .. copies)
   end)
end)

describe("the option {mask = M} of assign and fill (#73, #284)", function()
   -- every third element, from the second one
   local function third(...)
      local M = numlu.zeros(..., {dtype = "bool"})
      for k = 2, #M, 3 do
         M[k] = true
      end
      return M
   end

   it("writes where the mask is true and nowhere else", function()
      local A = numlu.zeros(2, 3)
      assert.equals(0, select("#", A:fill(7, {mask = third({2, 3})})))
      assert.same({0.0, 7.0, 0.0, 0.0, 7.0, 0.0}, list(A))
      assert.equals(0, select("#", A:assign(numlu.ones(2, 3),
                                            {mask = A:eq(0)})))
      assert.same({1.0, 7.0, 1.0, 1.0, 7.0, 1.0}, list(A))
      A:fill(0, {mask = A:lt(0)})
      A:fill(0, {})
      assert.same({0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, list(A))
      -- through a view
      A(2, ":"):fill(5, {mask = numlu.array({true, false, true})})
      assert.same({0.0, 5.0, 0.0, 0.0, 0.0, 5.0}, list(A))
      local E = numlu.zeros(0, 3)
      E:fill(1, {mask = E:eq(0)})
      E:assign(E, {mask = E:eq(0)})
   end)

   it("converts like assign without it, for every pair of dtypes", function()
      local M = third(50)
      local wrong = {}
      for _, to in ipairs(dtypes) do
         for _, from in ipairs(dtypes) do
            local B = numlu.ones(50, {dtype = from})
            local A = numlu.zeros(50, {dtype = to})
            local W = numlu.zeros(50, {dtype = to})
            local ok, msg = pcall(W.assign, W, B)
            local ok2, msg2 = pcall(A.assign, A, B, {mask = M})
            if ok ~= ok2 or not ok and msg ~= msg2 then
               wrong[#wrong + 1] = from .. " -> " .. to .. ": " .. msg2
            end
            for k = 1, 50 do
               local want = W[k]                 -- 1, or 0 after an error
               if k % 3 ~= 2 then
                  want = numlu.zeros(1, {dtype = to})[1]
               end
               if A[k] ~= want then
                  wrong[#wrong + 1] = from .. " -> " .. to .. ": " .. k
               end
            end
         end
      end
      assert.same({}, wrong)
   end)

   it("writes long arrays to the last element", function()
      local A, B = numlu.zeros(1000, 7), numlu.seq(1, 7000):reshape(1000, 7)
      local M = third({1000, 7})
      A:assign(B, {mask = M})
      assert.array_equal(numlu.where(M, B, 0):astype("float64"), A)
      A:fill(-1, {mask = M})
      assert.array_equal(numlu.where(M, -1.0, 0.0), A)
   end)

   it("stretches the source, never the mask (#149)", function()
      local A = numlu.zeros(2, 3)
      A:assign(numlu.array{{1, 2, 3}}, {mask = third({2, 3})})
      assert.same({0.0, 1.0, 0.0, 0.0, 3.0, 0.0}, list(A))
      for _, shape in ipairs{{1, 3}, {2, 1}, {3, 2}, {6}, {2, 3, 1}} do
         for name, f in pairs{fill = function(o) A:fill(1, o) end,
                              assign = function(o) A:assign(A, o) end} do
            usage(("A:%s: option 'mask' has shape %s, the array has shape "
                      .. "2x3; they must be the same")
                     :format(name, table.concat(shape, "x")),
                  function() f({mask = numlu.full(shape, true)}) end)
         end
      end
      assert.same({0.0, 1.0, 0.0, 0.0, 3.0, 0.0}, list(A))
   end)

   it("is a bool array, and the only option", function()
      local A = numlu.zeros(3)
      local M = A:eq(0)
      for name, f in pairs{fill = function(o) A:fill(1, o) end,
                           assign = function(o)
                              A:assign(numlu.ones(3), o)
                           end} do
         local fn = "A:" .. name .. ": "
         usage(fn .. "option 'mask' has dtype float64, it must be bool; "
                  .. "M:ne(0) gives a bool array",
               function() f({mask = A}) end)
         assert.matches(fn .. "option 'mask'", errorOf(f, {mask = true}), 1,
                        true)
         assert.matches(fn .. "unknown option 'where'",
                        errorOf(f, {where = M}), 1, true)
         local F = M:copy()
         F:free()
         usage(fn .. "option 'mask' is an array that " .. released,
               function() f({mask = F}) end)
      end
      usage("A:fill: the array is read-only; A:copy() gives one that can be "
               .. "written", function()
                  A:readonly():fill(1, {mask = M}) end)
      -- a value that does not fit is an error also where M is false
      usage("A:fill: the value is 1.5, which has no integer representation "
               .. "for int64", function()
                  numlu.zeros(3, {dtype = "int64"})
                     :fill(1.5, {mask = numlu.zeros(3, {dtype = "bool"})})
               end)
      assert.same({0.0, 0.0, 0.0}, list(A))
   end)

   it("may share memory with the target (#99, #138)", function()
      -- the mask is the target, or is moved by one element
      local M = numlu.array{true, false, true, true, false}
      M:fill(false, {mask = M})
      assert.same({false, false, false, false, false}, list(M))
      local b = {true, false, true, true, false, true, false, false}
      M = numlu.array(b)
      M({2, 8}):fill(false, {mask = M({1, 7})})
      assert.same({true, false, true, false, false, true, false, false},
                  list(M))
      M = numlu.array(b)
      M({1, 7}):assign(numlu.zeros(7, {dtype = "bool"}),
                       {mask = M({2, 8})})
      assert.same({true, false, false, true, false, true, false, false},
                  list(M))
      -- source and mask both
      M = numlu.array(b)
      M({2, 8}):assign(M({1, 7}), {mask = M:flip(1)({1, 7})})
      -- reversed: f f t f t t f
      assert.same({true, false, true, true, false, false, true, false},
                  list(M))
      -- the source alone
      local v = counted(6)
      v({2, 6}):assign(v({1, 5}), {mask = numlu.array{true, true, false,
                                                      true, true}})
      assert.same({1.0, 1.0, 2.0, 4.0, 4.0, 5.0}, list(v))
   end)
end)

describe("writing and the memory rules (design section 6)", function()
   it("set never collects and allocates no array (#164)", function()
      local saved = numlu.gcoptions{threshold = 0, factor = 0}
      finally(function() numlu.gcoptions(saved) end)
      local A = numlu.zeros(2, 2)
      local s = numlu.memstats()
      for i = 1, 100 do
         A:set(2, 1, i)
      end
      local t = numlu.memstats()
      assert.equals(100.0, A(2, 1))
      assert.equals(32 + 128, s.since_gc)
      assert.equals(s.since_gc, t.since_gc)
      assert.equals(s.live_buffers, t.live_buffers)
   end)

   it("assign and fill keep no memory and no reference", function()
      collectgarbage()
      local base = numlu.memstats().live_bytes
      local A, B = numlu.zeros(100), numlu.ones(100)
      local since = numlu.memstats().since_gc
      A:assign(B)
      A:fill(3)
      A({2, 100}):assign(A({1, 99}))       -- through a copy
      pcall(A.assign, A, numlu.nan)
      pcall(A.fill, A, true)
      -- two views of 128 bytes each; the copy is work memory
      assert.equals(since + 256, numlu.memstats().since_gc)
      collectgarbage()
      assert.is_true(A:free())             -- the last reference
      assert.is_true(B:free())
      assert.equals(base, numlu.memstats().live_bytes)
   end)

   it("raise on a released array", function()
      local A, B = numlu.ones(2), numlu.ones(2)
      local set, assign, fill = A.set, A.assign, A.fill
      A:free()
      usage("the array " .. released, function() A:set(1, 1) end)
      usage("the array " .. released, function() A:fill(1) end)
      usage("the array " .. released, function() set(A, 1, 1) end)
      usage("A:fill: the array " .. released, function() fill(A, 1) end)
      usage("A:assign: the array " .. released,
            function() assign(A, B) end)
      usage("A:assign: argument #1 is an array that " .. released,
            function() B:assign(A) end)
      assert.same({1.0, 1.0}, list(B))
   end)
end)

describe("a finalizer during a collection of numlu (#107)", function()
   -- garbage with a finalizer that calls fn; made in a function of its
   -- own, so that no register of the caller keeps it alive
   local function garbage(fn)
      setmetatable({}, {__gc = fn})
   end

   local saved
   before_each(function()
      collectgarbage()
      -- every function of numlu with a frame collects at its start
      saved = numlu.gcoptions{threshold = 0, factor = 0}
   end)
   after_each(function()
      numlu.gcoptions(saved)
      collectgarbage()
   end)

   it("that releases the target or the source gives the clear error",
      function()
         local base = numlu.memstats().live_bytes
         local A, B = numlu.ones(4), numlu.zeros(4)
         garbage(function() free(B) end)
         usage("A:assign: argument #1 is an array that " .. released,
               function() A:assign(B) end)
         assert.same({1.0, 1.0, 1.0, 1.0}, list(A))
         B = numlu.zeros(4)
         garbage(function() free(A) end)
         usage("A:assign: the array " .. released,
               function() A:assign(B) end)
         assert.is_true(free(B))
         A = numlu.ones(1)
         garbage(function() free(A) end)
         usage("A:fill: the array " .. released, function() A:fill(2) end)
         assert.equals(base, numlu.memstats().live_bytes)
      end)

   it("that calls numlu again, also on the same arrays", function()
      local A, B = numlu.zeros(6), counted(6)
      local ran = 0
      local function reenter()
         ran = ran + 1
         -- a source that shares memory, a new array, a slice, an error
         B({2, 6}):assign(B({1, 5}))
         A:fill(-1)
         A:set(1, 5)
         assert(numlu.ones(1000):allclose(1))
         assert(not pcall(A.fill, A, true))
      end
      garbage(reenter)
      A:assign(B)                -- reads B after the finalizer wrote it
      assert.equals(1, ran)
      assert.same({1.0, 1.0, 2.0, 3.0, 4.0, 5.0}, list(A))
      local keep = numlu.zeros(1)          -- the counter above 0
      garbage(reenter)
      A({2, 3}):fill(8)
      assert.equals(2, ran)
      assert.same({5.0, 8.0, 8.0, -1.0, -1.0, -1.0}, list(A))
      assert.equals(1, #keep)
   end)
end)
