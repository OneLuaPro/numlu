-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- create_spec.lua - creating arrays and reading them back (task
-- api-create; API catalog sections 1 and 2, design sections 5 to 9,
-- #252): array, zeros, ones, full, eye, diag, seq, linspace, the element
-- access A[k], #A and the fields shape, dtype, ndim, and the simple __gc.
-- The edge values of every dtype and the 2x3x4 grid come from the files
-- of test/data/npy, linspace from test/data/create (gen_reference.py).

require "nlspec"
local numlu = require "numlu"
local npy = require "npy"

local here = debug.getinfo(1, "S").source:sub(2):match("^(.*)[/\\]")
local dataDir = here .. "/../data/"

local cmplx = numlu.complex.cmplx
local cmt = getmetatable(cmplx(0, 0))
local inf, nan = math.huge, 0 / 0

-- f() must raise an error; returns its message
local function errorOf(f)
   local ok, msg = pcall(f)
   assert.is_false(ok, "expected an error")
   assert.is_string(msg)
   return msg
end

local pos = "^[^\n]-create_spec%.lua:%d+: "

-- f() must raise exactly "<position><text>", the position being the line
-- of this file that called numlu
local function usage(text, f)
   local msg = errorOf(f)
   local p = msg:match(pos)
   assert.is_not_nil(p, msg)
   assert.equals(text, msg:sub(#p + 1))
end

-- f() must raise Lua's "bad argument" form with the text
local function argError(text, f)
   local msg = errorOf(f)
   assert.matches(pos .. "bad argument #%d to '[%w_]+' %(", msg)
   assert.matches("(" .. text .. ")", msg, 1, true)
end

-- the same value: bits of floats (any NaN, -0.0), the integer subtype,
-- both parts of complex values
local function bitsOf(v)
   if getmetatable(v) == cmt then
      return "complex " .. bitsOf(v:real()) .. " " .. bitsOf(v:imag())
   elseif math.type(v) == "float" then
      if v ~= v then
         return "float nan"
      end
      return ("float %q"):format(v) .. (1 / v < 0 and " (-)" or "")
   end
   return math.type(v) and ("integer " .. v) or tostring(v)
end

-- the array has dtype, shape and the elements want in column order
local function check(A, dtype, shape, want, what)
   what = what or dtype
   assert.is_true(numlu.isarray(A), what)
   assert.equals(dtype, A.dtype, what)
   assert.same(shape, A.shape, what)
   assert.equals(#shape, A.ndim, what)
   assert.equals(#want, #A, what)
   for k = 1, #want do
      assert.equals(bitsOf(want[k]), bitsOf(A[k]), what .. ": A[" .. k
                       .. "]")
   end
end

-- n copies of v
local function rep(v, n)
   local t = {}
   for k = 1, n do
      t[k] = v
   end
   return t
end

local function read(name)
   local t, err = npy.read(dataDir .. name)
   assert.is_table(t, err)
   return t
end

local allDtypes = {"bool", "int8", "uint8", "int16", "uint16", "int32",
                   "uint32", "int64", "float32", "float64", "complex64",
                   "complex128"}

-- a Lua number rounded to float32
local function f32(x)
   return (string.unpack("<f", string.pack("<f", x)))
end

describe("numlu.array", function()
   it("takes the inner tables as rows, level k as axis k", function()
      check(numlu.array{1, 2, 3}, "float64", {3}, {1.0, 2.0, 3.0})
      check(numlu.array{{1, 2, 3}, {4, 5, 6}}, "float64", {2, 3},
            {1.0, 4.0, 2.0, 5.0, 3.0, 6.0})
      check(numlu.array{{1}, {2}}, "float64", {2, 1}, {1.0, 2.0})
      check(numlu.array{{1, 2}}, "float64", {1, 2}, {1.0, 2.0})
      -- t[a][b][c] = 100 a + 10 b + c against the files of NumPy, which
      -- npy.lua gives in column order, from C and from Fortran order
      local t = {}
      for a = 1, 2 do
         t[a] = {}
         for b = 1, 3 do
            t[a][b] = {}
            for c = 1, 4 do
               t[a][b][c] = 100 * a + 10 * b + c
            end
         end
      end
      for _, name in ipairs({"npy/float64_c_2x3x4.npy",
                             "npy/float64_f_2x3x4.npy"}) do
         local ref = read(name)
         check(numlu.array(t), "float64", {2, 3, 4}, ref, name)
      end
   end)

   it("finds the dtype without the option", function()
      check(numlu.array{1, 2.5, -3}, "float64", {3}, {1.0, 2.5, -3.0})
      check(numlu.array{true, false}, "bool", {2}, {true, false})
      check(numlu.array{cmplx(1, 2)}, "complex128", {1}, {cmplx(1, 2)})
      check(numlu.array{1, cmplx(0, -1), 2.5}, "complex128", {3},
            {cmplx(1, 0), cmplx(0, -1), cmplx(2.5, 0)})
      check(numlu.array{{true}, {false}}, "bool", {2, 1}, {true, false})
      -- Lua integers give float64, as every constructor (design section 7)
      check(numlu.array{math.maxinteger}, "float64", {1}, {2.0^63})
      check(numlu.array{nan, inf, -0.0}, "float64", {3}, {nan, inf, -0.0})
   end)

   it("makes 1-D of length 0 from an empty table", function()
      check(numlu.array{}, "float64", {0}, {})
      check(numlu.array({}, {dtype = "int16"}), "int16", {0}, {})
      check(numlu.array({}, {}), "float64", {0}, {})
   end)

   it("converts the edge values of every dtype exactly", function()
      for _, dtype in ipairs(allDtypes) do
         local ref = read("npy/" .. dtype .. "_le.npy")
         local values = {}
         for k = 1, ref.n do
            values[k] = ref[k]
         end
         check(numlu.array(values, {dtype = dtype}), dtype, {ref.n}, ref,
               dtype)
      end
      -- float32 and complex64 round; beyond the range of float32 +-inf
      check(numlu.array({0.1, 1e300, -1e300}, {dtype = "float32"}),
            "float32", {3}, {f32(0.1), inf, -inf})
      check(numlu.array({cmplx(0.1, 1e300), 2}, {dtype = "complex64"}),
            "complex64", {2}, {cmplx(f32(0.1), inf), cmplx(2, 0)})
      -- integers and integral floats into the integer dtypes
      check(numlu.array({1, 2.0, -0.0, 3e3}, {dtype = "int16"}), "int16",
            {4}, {1, 2, 0, 3000})
      check(numlu.array({math.mininteger, -2.0^63}, {dtype = "int64"}),
            "int64", {2}, {math.mininteger, math.mininteger})
      -- numbers into complex, into the floats
      check(numlu.array({1, 2.5}, {dtype = "complex128"}), "complex128",
            {2}, {cmplx(1, 0), cmplx(2.5, 0)})
      check(numlu.array({3}, {dtype = "float64"}), "float64", {1}, {3.0})
   end)

   it("refuses what the dtype cannot hold (writing rule)", function()
      usage("numlu.array: t[1] is 1.5, which has no integer representation"
               .. " for int64",
            function() return numlu.array({1.5}, {dtype = "int64"}) end)
      usage("numlu.array: t[2] is nan, which has no integer representation"
               .. " for int8",
            function() return numlu.array({1, nan}, {dtype = "int8"}) end)
      usage("numlu.array: t[1] is inf, which has no integer representation"
               .. " for uint32",
            function() return numlu.array({inf}, {dtype = "uint32"}) end)
      usage("numlu.array: t[1][2] is 256, outside the range of uint8",
            function()
               return numlu.array({{255, 256}}, {dtype = "uint8"})
            end)
      usage("numlu.array: t[1] is -1, outside the range of uint16",
            function() return numlu.array({-1}, {dtype = "uint16"}) end)
      usage("numlu.array: t[1] is 9.223372036854776e+18, outside the "
               .. "range of int64",
            function() return numlu.array({2.0^63}, {dtype = "int64"}) end)
      usage("numlu.array: t[1] is a number, which a bool array cannot "
               .. "hold",
            function() return numlu.array({1}, {dtype = "bool"}) end)
      usage("numlu.array: t[2] is a Boolean, which a float64 array cannot "
               .. "hold",
            function()
               return numlu.array({1, true}, {dtype = "float64"})
            end)
      usage("numlu.array: t[1] is a complex value, which a float64 array "
               .. "cannot hold",
            function()
               return numlu.array({cmplx(1, 0)}, {dtype = "float64"})
            end)
      usage("numlu.array: t[1] is a complex value, which a bool array "
               .. "cannot hold",
            function()
               return numlu.array({cmplx(1, 0)}, {dtype = "bool"})
            end)
   end)

   it("refuses Booleans mixed with numbers (#196)", function()
      usage("numlu.array: t[2] is a Boolean, t[1] a number; Booleans do "
               .. "not mix with numbers or complex values",
            function() return numlu.array{1, true} end)
      usage("numlu.array: t[2][1] is a complex value, t[1][1] a Boolean; "
               .. "Booleans do not mix with numbers or complex values",
            function() return numlu.array{{true}, {cmplx(1, 1)}} end)
      usage("numlu.array: t[3] is a Boolean, t[1] a complex value; "
               .. "Booleans do not mix with numbers or complex values",
            function() return numlu.array{cmplx(1, 1), 2, false} end)
   end)

   it("refuses ragged rows, wrong elements and stray keys", function()
      usage("numlu.array: t[2] has 1 element, t[1] has 2 (all rows need "
               .. "the same length)",
            function() return numlu.array{{1, 2}, {3}} end)
      usage("numlu.array: t[1][2] has 3 elements, t[1][1] has 2 (all rows "
               .. "need the same length)",
            function() return numlu.array{{{1, 2}, {3, 4, 5}}} end)
      usage("numlu.array: t[1] is an empty table; only t itself may be "
               .. "empty (numlu.array{} is 1-D of length 0)",
            function() return numlu.array{{}} end)
      usage("numlu.array: t[2] is a table where t[1] is a value (all rows "
               .. "need the same depth)",
            function() return numlu.array{1, {2}} end)
      usage("numlu.array: t[2] is a number where t[1] is a table (all rows "
               .. "need the same depth)",
            function() return numlu.array{{1}, 2} end)
      local A = numlu.zeros(2)
      usage("numlu.array: t[1] is a numlu array; join arrays with "
               .. "numlu.stack or numlu.concat",
            function() return numlu.array{A, A} end)
      usage("numlu.array: t[2] is a numlu array; join arrays with "
               .. "numlu.stack or numlu.concat",
            function() return numlu.array{1, A} end)
      usage("numlu.array: t[2] is a numlu array; join arrays with "
               .. "numlu.stack or numlu.concat",
            function() return numlu.array{{1}, A} end)
      usage("numlu.array: argument 1 is a numlu array already; copy it "
               .. "with A:copy()",
            function() return numlu.array(A) end)
      usage("numlu.array: t[2] is a string; elements are numbers, "
               .. "Booleans or complex values",
            function() return numlu.array{1, "2"} end)
      usage("numlu.array: t[1] is a FILE*; elements are numbers, Booleans "
               .. "or complex values",
            function() return numlu.array{io.stdout} end)
      usage("numlu.array: t has the key 'dtype'; the options go into the "
               .. "second argument: numlu.array(t, {dtype = ...})",
            function() return numlu.array{1, 2, dtype = "int64"} end)
      usage("numlu.array: t[1] has the key 'x' besides its 2 elements",
            function() return numlu.array{{1, 2, x = 0}} end)
      usage("numlu.array: t has the key 0 besides its 1 element",
            function() return numlu.array{[0] = 1, 2} end)
      usage("numlu.array: t has the key 1.5 besides its 1 element",
            function() return numlu.array{[1.5] = 1, 2} end)
      usage("numlu.array: t has a key of type boolean besides its 0 "
               .. "elements",
            function() return numlu.array{[true] = 1} end)
      local holes = {1}
      holes[3] = 3
      local msg = errorOf(function() return numlu.array(holes) end)
      -- the length of a table with a hole is any border (Lua manual
      -- 3.4.7): either t[2] is nil, or the key 3 lies after the hole
      assert.is_truthy(msg:find("numlu.array: t[2] is nil", 1, true), msg)
      -- 33 levels
      local deep = 1
      for _ = 1, 33 do
         deep = {deep}
      end
      usage("numlu.array: t is nested more than 32 levels deep; an array "
               .. "has at most 32 axes",
            function() return numlu.array(deep) end)
      deep = deep[1]
      check(numlu.array(deep), "float64", rep(1, 32), {1.0}, "32 levels")
   end)

   it("checks its arguments", function()
      argError("table expected, got number",
               function() return numlu.array(5) end)
      argError("table expected, got no value",
               function() return numlu.array() end)
      argError("options table expected, got string",
               function() return numlu.array({1}, "int64") end)
      usage("numlu.array: unknown option 'dtyp' (allowed: dtype)",
            function() return numlu.array({1}, {dtyp = "int64"}) end)
      usage("numlu.array: unknown dtype 'flot32' (did you mean 'float32'?)",
            function() return numlu.array({1}, {dtype = "flot32"}) end)
   end)

   it("reads the tables raw and survives a finalizer that changes them",
      function()
         -- __index and __len of a metatable are not called
         local t = setmetatable({1, 2}, {
            __index = function() error("__index called") end,
            __len = function() error("__len called") end})
         check(numlu.array(t), "float64", {2}, {1.0, 2.0})
         -- a finalizer that runs while the array is created changes the
         -- table: the second walk checks again (never a wrong write)
         for _ = 1, 200 do
            local rows = {{1, 2}, {3, 4}}
            setmetatable({}, {__gc = function() rows[2] = {5} end})
            local ok, r = pcall(numlu.array, rows)
            if ok then
               assert.equals(4, #r)
            else
               assert.matches("t%[2%] has 1 element, t%[1%] has 2", r)
            end
         end
      end)
end)

describe("numlu.zeros, numlu.ones", function()
   it("take the shape as lengths or as one table", function()
      check(numlu.zeros(3), "float64", {3}, rep(0.0, 3))
      check(numlu.zeros(2, 3), "float64", {2, 3}, rep(0.0, 6))
      check(numlu.zeros({2, 3}), "float64", {2, 3}, rep(0.0, 6))
      check(numlu.zeros(2.0, 1), "float64", {2, 1}, rep(0.0, 2))
      check(numlu.zeros(0), "float64", {0}, {})
      check(numlu.zeros(3, 0, 2), "float64", {3, 0, 2}, {})
      check(numlu.ones(2, 2), "float64", {2, 2}, rep(1.0, 4))
      check(numlu.ones({4}), "float64", {4}, rep(1.0, 4))
      -- the shape of another array
      local A = numlu.zeros(2, 3, 4)
      check(numlu.ones(A.shape), "float64", {2, 3, 4}, rep(1.0, 24))
      check(numlu.zeros(table.unpack(rep(1, 32))), "float64", rep(1, 32),
            {0.0})
   end)

   it("make every dtype", function()
      local zero = {bool = false, float32 = 0.0, float64 = 0.0,
                    complex64 = cmplx(0, 0), complex128 = cmplx(0, 0)}
      local one = {bool = true, float32 = 1.0, float64 = 1.0,
                   complex64 = cmplx(1, 0), complex128 = cmplx(1, 0)}
      for _, dtype in ipairs(allDtypes) do
         local z, o = zero[dtype], one[dtype]
         if z == nil then
            z, o = 0, 1
         end
         check(numlu.zeros(2, 3, {dtype = dtype}), dtype, {2, 3},
               rep(z, 6))
         check(numlu.zeros({5}, {dtype = dtype}), dtype, {5}, rep(z, 5))
         check(numlu.ones(3, 2, {dtype = dtype}), dtype, {3, 2}, rep(o, 6))
      end
      -- an empty options table after the shape
      check(numlu.zeros(2, {}), "float64", {2}, rep(0.0, 2))
      check(numlu.ones({2}, {}), "float64", {2}, rep(1.0, 2))
   end)

   it("refuse a wrong shape", function()
      usage("numlu.zeros: the shape table is empty; an array has at least "
               .. "one axis", function() return numlu.zeros({}) end)
      usage("numlu.ones: the shape table is empty; an array has at least "
               .. "one axis", function() return numlu.ones({}, {}) end)
      usage("numlu.zeros: no shape given",
            function() return numlu.zeros() end)
      argError("number or table expected, got nil",
               function() return numlu.zeros(nil) end)
      usage("numlu.zeros: length -1 of axis 2 is negative",
            function() return numlu.zeros(3, -1) end)
      usage("numlu.ones: length -2 of axis 1 is negative",
            function() return numlu.ones({-2, 3}) end)
      usage("numlu.zeros: length 2.5 of axis 1 has no integer "
               .. "representation",
            function() return numlu.zeros(2.5) end)
      usage("numlu.zeros: length nan of axis 3 has no integer "
               .. "representation",
            function() return numlu.zeros(1, 1, nan) end)
      usage("numlu.zeros: length inf of axis 1 has no integer "
               .. "representation",
            function() return numlu.zeros({inf}) end)
      usage("numlu.zeros: length 1e+300 of axis 1 has no integer "
               .. "representation",
            function() return numlu.zeros(1e300) end)
      -- an overflowing product (catalog section 1, #200), before any
      -- allocation
      usage("numlu.zeros: shape 1099511627776x1099511627776 of float64 "
               .. "needs more than 2^63 - 1 bytes",
            function() return numlu.zeros(2^40, 2^40) end)
      usage("numlu.ones: shape 4611686018427387904x0x4 of int16 needs more "
               .. "than 2^63 - 1 bytes",
            function()
               return numlu.ones(1 << 62, 0, 4, {dtype = "int16"})
            end)
      usage("numlu.zeros: shape 1152921504606846976 of float64 needs more "
               .. "than 2^63 - 1 bytes",
            function() return numlu.zeros(1 << 60) end)
      usage("numlu.zeros: 33 lengths; an array has at most 32 axes",
            function() return numlu.zeros(table.unpack(rep(1, 33))) end)
      usage("numlu.zeros: the shape table has 33 lengths; an array has at "
               .. "most 32 axes",
            function() return numlu.zeros(rep(1, 33)) end)
      usage("numlu.zeros: a shape table and further lengths; give the shape"
               .. " either as a table or as lengths",
            function() return numlu.zeros({2}, 3) end)
      usage("numlu.zeros: the shape table has the key 'dtype'; the options "
               .. "table follows the shape (numlu.zeros({3, 4}, {dtype = "
               .. "...}))",
            function() return numlu.zeros({dtype = "int64"}) end)
      usage("numlu.zeros: the shape table has the key 5 besides its "
               .. "lengths 1 to 1",
            function() return numlu.zeros({3, [5] = 1}) end)
      usage("numlu.zeros: length 2 of the shape table is string, not a "
               .. "number",
            function() return numlu.zeros({3, "4"}) end)
      argError("number expected, got string",
               function() return numlu.zeros(3, "4") end)
      argError("number or table expected, got string",
               function() return numlu.zeros("3") end)
      argError("number expected, got nil",
               function() return numlu.zeros(3, nil, 4) end)
      argError("number expected, got table",
               function() return numlu.zeros(3, {4}, {}) end)
      argError("number or table expected, got numlu.array",
               function() return numlu.zeros(numlu.zeros(2)) end)
   end)

   it("check their options", function()
      usage("numlu.zeros: unknown option 'dtyp' (allowed: dtype)",
            function() return numlu.zeros(3, {dtyp = "int64"}) end)
      usage("numlu.ones: option 'dtype' must be a dtype name, got number",
            function() return numlu.ones(3, {dtype = 8}) end)
      usage("numlu.zeros: unknown dtype 'double' (did you mean "
               .. "'float64'?)",
            function() return numlu.zeros(3, {dtype = "double"}) end)
   end)
end)

describe("numlu.full", function()
   it("takes the value after the shape", function()
      check(numlu.full(3, 4, 7), "float64", {3, 4}, rep(7.0, 12))
      check(numlu.full({2, 2}, 2.5), "float64", {2, 2}, rep(2.5, 4))
      check(numlu.full(2, true), "bool", {2}, {true, true})
      check(numlu.full(2, cmplx(1, -1)), "complex128", {2},
            rep(cmplx(1, -1), 2))
      check(numlu.full(2, nan), "float64", {2}, {nan, nan})
      check(numlu.full(0, 1), "float64", {0}, {})
      -- the trap of the reference (#194): three fours
      check(numlu.full(3, 4), "float64", {3}, rep(4.0, 3))
   end)

   it("converts the value to the dtype", function()
      check(numlu.full(2, 300, {dtype = "int16"}), "int16", {2},
            {300, 300})
      check(numlu.full(2, 2.0, {dtype = "uint8"}), "uint8", {2}, {2, 2})
      check(numlu.full(1, 0.1, {dtype = "float32"}), "float32", {1},
            {f32(0.1)})
      check(numlu.full(1, 5, {dtype = "complex64"}), "complex64", {1},
            {cmplx(5, 0)})
      check(numlu.full(2, false, {}), "bool", {2}, {false, false})
      check(numlu.full({1}, math.maxinteger, {dtype = "int64"}), "int64",
            {1}, {math.maxinteger})
   end)

   it("refuses a missing value and one the dtype cannot hold", function()
      usage("numlu.full: no value given: numlu.full(shape..., value)",
            function() return numlu.full({3, 4}) end)
      usage("numlu.full: no value given: numlu.full(shape..., value)",
            function() return numlu.full(3, {}) end)
      usage("numlu.full: no shape given",
            function() return numlu.full() end)
      usage("numlu.full: the value is 300, outside the range of uint8",
            function() return numlu.full(2, 300, {dtype = "uint8"}) end)
      usage("numlu.full: the value is 2.5, which has no integer "
               .. "representation for int64",
            function() return numlu.full(2, 2.5, {dtype = "int64"}) end)
      usage("numlu.full: the value is a Boolean, which a int64 array cannot"
               .. " hold",
            function() return numlu.full(2, true, {dtype = "int64"}) end)
      usage("numlu.full: the value is a number, which a bool array cannot "
               .. "hold",
            function() return numlu.full(2, 1, {dtype = "bool"}) end)
      usage("numlu.full: the value is a complex value, which a float64 "
               .. "array cannot hold",
            function()
               return numlu.full(2, cmplx(1, 0), {dtype = "float64"})
            end)
      usage("numlu.full: the value is a string; elements are numbers, "
               .. "Booleans or complex values",
            function() return numlu.full(2, "x") end)
      usage("numlu.full: the value is a table; elements are numbers, "
               .. "Booleans or complex values",
            function() return numlu.full(2, {1}) end)
      usage("numlu.full: length -2 of axis 1 is negative",
            function() return numlu.full(-2, 1) end)
   end)
end)

describe("numlu.eye, numlu.diag", function()
   it("eye has ones on the main diagonal, rows first (#126)", function()
      check(numlu.eye(2), "float64", {2, 2}, {1.0, 0.0, 0.0, 1.0})
      check(numlu.eye(2, 3), "float64", {2, 3},
            {1.0, 0.0, 0.0, 1.0, 0.0, 0.0})
      check(numlu.eye(3, 2), "float64", {3, 2},
            {1.0, 0.0, 0.0, 0.0, 1.0, 0.0})
      check(numlu.eye({2, 3}), "float64", {2, 3},
            {1.0, 0.0, 0.0, 1.0, 0.0, 0.0})
      check(numlu.eye({1}), "float64", {1, 1}, {1.0})
      check(numlu.eye(0), "float64", {0, 0}, {})
      check(numlu.eye(2, 0), "float64", {2, 0}, {})
      check(numlu.eye(2, {dtype = "bool"}), "bool", {2, 2},
            {true, false, false, true})
      check(numlu.eye(1, 2, {dtype = "complex128"}), "complex128", {1, 2},
            {cmplx(1, 0), cmplx(0, 0)})
      check(numlu.eye(2, {dtype = "uint8"}), "uint8", {2, 2}, {1, 0, 0, 1})
   end)

   it("eye takes one or two lengths", function()
      usage("numlu.eye: 3 lengths; eye takes m or m, n",
            function() return numlu.eye(1, 2, 3) end)
      usage("numlu.eye: length -1 of axis 2 is negative",
            function() return numlu.eye(2, -1) end)
      usage("numlu.eye: unknown option 'k' (allowed: dtype)",
            function() return numlu.eye(3, {k = 1}) end)
      usage("numlu.eye: no shape given", function() return numlu.eye() end)
   end)

   it("diag puts v on the k-th diagonal", function()
      local v = numlu.array{1, 2, 3}
      check(numlu.diag(v), "float64", {3, 3},
            {1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0})
      check(numlu.diag(v, 0), "float64", {3, 3},
            {1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0})
      -- above: element (i, i + k); below: (i + |k|, i)
      check(numlu.diag(numlu.array{1, 2}, 1), "float64", {3, 3},
            {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0})
      check(numlu.diag(numlu.array{1, 2}, -1), "float64", {3, 3},
            {0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0})
      check(numlu.diag(numlu.array{7}, 2.0), "float64", {3, 3},
            {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0})
      check(numlu.diag(numlu.array{}, 2), "float64", {2, 2}, rep(0.0, 4))
      check(numlu.diag(numlu.array{}), "float64", {0, 0}, {})
      check(numlu.diag(numlu.array{1}, nil), "float64", {1, 1}, {1.0})
      -- the dtype of v, storage types too
      check(numlu.diag(numlu.array({-5, 6}, {dtype = "int8"})), "int8",
            {2, 2}, {-5, 0, 0, 6})
      check(numlu.diag(numlu.array{true, true}, -1), "bool", {3, 3},
            {false, true, false, false, false, true, false, false, false})
      check(numlu.diag(numlu.array{cmplx(1, 2)}, 1), "complex128", {2, 2},
            {cmplx(0, 0), cmplx(0, 0), cmplx(1, 2), cmplx(0, 0)})
   end)

   it("diag takes only a 1-D array", function()
      usage("numlu.diag: v is 2-D (shape 2x3); the diagonal of a matrix "
               .. "is A:diagonal(k)",
            function() return numlu.diag(numlu.zeros(2, 3)) end)
      usage("numlu.diag: v must be 1-D, got shape 2x3x4",
            function() return numlu.diag(numlu.zeros(2, 3, 4)) end)
      argError("numlu.array expected, got a plain table; use "
                  .. "numlu.array{...}",
               function() return numlu.diag({1, 2}) end)
      argError("numlu.array expected, got number",
               function() return numlu.diag(3) end)
      argError("number expected, got string",
               function() return numlu.diag(numlu.zeros(2), "1") end)
      usage("numlu.diag: k is 0.5, which has no integer representation",
            function() return numlu.diag(numlu.zeros(2), 0.5) end)
      usage("numlu.diag: k = -9223372036854775808 leaves the range of int64"
               .. " for a vector of length 2",
            function()
               return numlu.diag(numlu.zeros(2), math.mininteger)
            end)
      usage("numlu.diag: k = 9223372036854775807 leaves the range of int64"
               .. " for a vector of length 2",
            function()
               return numlu.diag(numlu.zeros(2), math.maxinteger)
            end)
      usage("numlu.diag: shape 4294967296x4294967296 of float64 needs more "
               .. "than 2^63 - 1 bytes",
            function() return numlu.diag(numlu.zeros(1), (1 << 32) - 1) end)
   end)
end)

-- seq by the formula of design section 9, written out again in Lua for
-- the comparison: the count by the three branches of MATLAB's colonop.m,
-- the end point snapped to stop, the elements filled from both ends
local function seqFormula(a, b, d)
   d = d or 1
   local tol = 2 * 2.0^-52 * math.max(math.abs(a), math.abs(b))
   local sig = d > 0 and 1 or -1
   local n
   if (a < b and d < 0) or (b < a and d > 0) then
      return {}
   elseif a == math.floor(a) and d == 1 then
      n = math.floor(b) - a
   elseif a == math.floor(a) and d == math.floor(d) then
      local q = math.floor(a / d)
      local r = a - q * d
      n = math.floor((b - r) / d) - q
   else
      local x = (b - a) / d
      n = x < 0 and -math.floor(-x + 0.5) or math.floor(x + 0.5)
      if sig * (a + n * d - b) > tol then
         n = n - 1
      end
   end
   n = math.tointeger(n) or n
   local c = a + n * d
   if sig * (b - c) <= tol then
      c = b
   end
   local x = {}
   for k = 0, n // 2 do
      x[1 + k] = a + k * d
      x[n + 1 - k] = c - k * d
   end
   if n % 2 == 0 then
      x[n // 2 + 1] = (a + c) / 2
   end
   for k = 1, #x do
      x[k] = x[k] + 0.0
   end
   return x
end

describe("numlu.seq", function()
   it("gives the fixed test vectors of design section 9", function()
      local cases = {
         -- start, stop, step, the number of elements, the last element
         {0, 1, 0.1, 11, 1.0},
         {1, 0, -0.1, 11, 0.0},
         {0, 0.3, 0.1, 4, 0.3},
         {1e6, 1e6 + 1, 0.1, 11, 1e6 + 1},
         -- the integer branch without a tolerance: 34, not 35
         {27, 60.99999999999999, 1, 34, 60.0},
         {0, 1, 0.3, 4, 0.8999999999999999},
         -- colonop.m ends in stop although start and step are integral
         {1, 3.0000000000000004, 1, 3, 3.0000000000000004},
         -- stop - r rounds by one ulp: one element more, snapped to stop
         {-19, -7.000000000000001, 2, 7, -7.000000000000001},
         {5, 3.0000000000000004, -2, 2, 3.0000000000000004},
      }
      for _, c in ipairs(cases) do
         local what = ("seq(%.17g, %.17g, %.17g)"):format(c[1], c[2], c[3])
         local x = numlu.seq(c[1], c[2], c[3])
         check(x, "float64", {c[4]}, seqFormula(c[1], c[2], c[3]), what)
         assert.equals(c[1] + 0.0, x[1], what)
         assert.equals(c[5], x[#x], what)
         -- symmetric: x[1 + k] - start = stop' - x[n + 1 - k]
         for k = 1, #x do
            assert.is_true(math.abs((x[k] - x[1]) - (x[#x] - x[#x + 1 - k]))
                              <= 4 * 2.0^-52 * math.max(1, math.abs(x[1]),
                                                        math.abs(x[#x])),
                           what .. " symmetric at " .. k)
         end
      end
      check(numlu.seq(0, 1, 0.1), "float64", {11},
            {0.0, 0.1, 0.2, 0.30000000000000004, 0.4, 0.5, 0.6, 0.7, 0.8,
             0.9, 1.0})
      check(numlu.seq(0, 1, 0.3), "float64", {4},
            {0.0, 0.3, 0.5999999999999999, 0.8999999999999999})
   end)

   it("counts integers and takes the step 1 by default", function()
      check(numlu.seq(1, 5), "float64", {5}, {1.0, 2.0, 3.0, 4.0, 5.0})
      check(numlu.seq(1, 5.5), "float64", {5}, {1.0, 2.0, 3.0, 4.0, 5.0})
      check(numlu.seq(-2, 2, 2), "float64", {3}, {-2.0, 0.0, 2.0})
      check(numlu.seq(3, 3), "float64", {1}, {3.0})
      check(numlu.seq(0.5, 2.5), "float64", {3}, {0.5, 1.5, 2.5})
      check(numlu.seq(1, 10, 3), "float64", {4}, {1.0, 4.0, 7.0, 10.0})
      check(numlu.seq(10, 1, -4), "float64", {3}, {10.0, 6.0, 2.0})
      check(numlu.seq(1, 2, nil, {}), "float64", {2}, {1.0, 2.0})
      check(numlu.seq(1, 2, {dtype = "float64"}), "float64", {2},
            {1.0, 2.0})
      -- against the direction: empty (MATLAB, NumPy's arange)
      check(numlu.seq(5, 1), "float64", {0}, {})
      check(numlu.seq(0, 1, -0.1), "float64", {0}, {})
      check(numlu.seq(1, 0, 2, {dtype = "int64"}), "int64", {0}, {})
   end)

   it("matches the formula on many ranges", function()
      local steps = {0.1, 0.25, 0.3, 1 / 3, 0.7, 2, 3, -0.1, -0.3, -2}
      for _, d in ipairs(steps) do
         for a = -3, 3, 0.5 do
            for _, len in ipairs({0, 0.2, 1, 2.9, 5.0000000000000009}) do
               local b = a + (d > 0 and len or -len)
               local what = ("seq(%.17g, %.17g, %.17g)"):format(a, b, d)
               local x = numlu.seq(a, b, d)
               local want = seqFormula(a, b, d)
               check(x, "float64", {#want}, want, what)
            end
         end
      end
   end)

   it("computes int64 in integer arithmetic (#192)", function()
      local t = 1765636126123456789
      check(numlu.seq(t, t + 4, 1, {dtype = "int64"}), "int64", {5},
            {t, t + 1, t + 2, t + 3, t + 4})
      check(numlu.seq(math.mininteger, math.maxinteger, 1 << 62,
                      {dtype = "int64"}), "int64", {4},
            {math.mininteger, -(1 << 62), 0, 1 << 62})
      check(numlu.seq(math.maxinteger, math.mininteger, math.mininteger,
                      {dtype = "int64"}), "int64", {2},
            {math.maxinteger, -1})
      check(numlu.seq(1, 10, 4, {dtype = "int64"}), "int64", {3},
            {1, 5, 9})
      check(numlu.seq(5, -5, -5, {dtype = "int64"}), "int64", {3},
            {5, 0, -5})
      check(numlu.seq(2.0, 4, {dtype = "int64"}), "int64", {3}, {2, 3, 4})
      check(numlu.seq(7, 7, 100, {dtype = "int64"}), "int64", {1}, {7})
   end)

   it("refuses NaN, Inf, step 0 and too many elements (#200)", function()
      usage("numlu.seq: start is nan; start, stop and step must be finite",
            function() return numlu.seq(nan, 1) end)
      usage("numlu.seq: stop is inf; start, stop and step must be finite",
            function() return numlu.seq(0, inf) end)
      usage("numlu.seq: step is -inf; start, stop and step must be finite",
            function() return numlu.seq(0, 1, -inf) end)
      usage("numlu.seq: stop is nan; start, stop and step must be finite",
            function() return numlu.seq(0, nan, 1, {dtype = "int64"}) end)
      usage("numlu.seq: step is 0", function() return numlu.seq(0, 1, 0) end)
      usage("numlu.seq: step is 0",
            function() return numlu.seq(0, 1, -0.0) end)
      usage("numlu.seq: step is 0",
            function() return numlu.seq(0, 1, 0, {dtype = "int64"}) end)
      usage("numlu.seq: 1e+300 elements need more than 2^63 - 1 bytes",
            function() return numlu.seq(0, 1e300) end)
      usage("numlu.seq: 9.999999999999999e+300 elements need more than "
               .. "2^63 - 1 bytes",
            function() return numlu.seq(0, 1, 1e-301) end)
      usage("numlu.seq: 1.8446744073709552e+19 elements need more than "
               .. "2^63 - 1 bytes",
            function()
               return numlu.seq(math.mininteger, math.maxinteger, 1,
                                {dtype = "int64"})
            end)
   end)

   it("checks its arguments and the dtype", function()
      usage("numlu.seq: dtype must be float64 or int64, got 'float32' "
               .. "(convert the result with astype)",
            function() return numlu.seq(1, 2, {dtype = "float32"}) end)
      usage("numlu.seq: stop is 2.5; with dtype int64 start, stop and step"
               .. " are integers",
            function() return numlu.seq(1, 2.5, {dtype = "int64"}) end)
      usage("numlu.seq: step is 0.5; with dtype int64 start, stop and step"
               .. " are integers",
            function() return numlu.seq(1, 2, 0.5, {dtype = "int64"}) end)
      usage("numlu.seq: start is 1e+19; with dtype int64 start, stop and "
               .. "step are integers",
            function() return numlu.seq(1e19, 2, {dtype = "int64"}) end)
      usage("numlu.seq: unknown option 'type' (allowed: dtype)",
            function() return numlu.seq(1, 2, 1, {type = "int64"}) end)
      argError("number expected, got string",
               function() return numlu.seq("1", 2) end)
      argError("number expected, got no value",
               function() return numlu.seq(1) end)
      argError("number expected, got boolean",
               function() return numlu.seq(1, 2, true) end)
      argError("options table expected, got number",
               function() return numlu.seq(1, 2, 1, 5) end)
   end)
end)

describe("numlu.linspace", function()
   -- the cases of LINSPACE in test/data/gen_reference.py
   local cases = {
      {0.0, 1.0, 5},
      {1.0, 0.0, 7},
      {-3.5, 7.25, 50},
      {1e6, 1e6 + 1, 10},
      {0.0, 1e-323, 11},
      {2.0, 2.0, 4},
      {-1.0, 1.0, 2},
      {3.0, 4.0, 1},
      {0.3, 1.9, 11},
   }

   it("gives the values of NumPy bit for bit", function()
      for k, c in ipairs(cases) do
         local ref = read(("create/linspace_%d.npy"):format(k))
         check(numlu.linspace(c[1], c[2], c[3]), "float64", {c[3]}, ref,
               ("linspace(%.17g, %.17g, %d)"):format(c[1], c[2], c[3]))
      end
   end)

   it("gives a for n = 1, nothing for n = 0", function()
      check(numlu.linspace(3, 4, 1), "float64", {1}, {3.0})
      check(numlu.linspace(3, 4, 0), "float64", {0}, {})
      check(numlu.linspace(0, 1, 3.0, {dtype = "float64"}), "float64", {3},
            {0.0, 0.5, 1.0})
      check(numlu.linspace(0, 1, 2, {}), "float64", {2}, {0.0, 1.0})
   end)

   it("checks its arguments", function()
      usage("numlu.linspace: n is -1; the number of values cannot be "
               .. "negative",
            function() return numlu.linspace(0, 1, -1) end)
      usage("numlu.linspace: n is 2.5, which has no integer representation",
            function() return numlu.linspace(0, 1, 2.5) end)
      usage("numlu.linspace: a is nan; a and b must be finite",
            function() return numlu.linspace(nan, 1, 3) end)
      usage("numlu.linspace: b is -inf; a and b must be finite",
            function() return numlu.linspace(0, -inf, 3) end)
      usage("numlu.linspace: b - a is inf; the span from a to b must be "
               .. "finite",
            function() return numlu.linspace(-1e308, 1e308, 3) end)
      usage("numlu.linspace: dtype must be float64, got 'complex128' "
               .. "(convert the result with astype)",
            function()
               return numlu.linspace(0, 1, 3, {dtype = "complex128"})
            end)
      usage("numlu.linspace: 1.152921504606847e+18 elements need more than"
               .. " 2^63 - 1 bytes",
            function() return numlu.linspace(0, 1, 1 << 60) end)
      argError("number expected, got no value",
               function() return numlu.linspace(0, 1) end)
      argError("number expected, got string",
               function() return numlu.linspace(0, "1", 3) end)
   end)
end)

describe("element access and fields (API catalog section 2)", function()
   local A = numlu.array{{1, 2, 3}, {4, 5, 6}}

   it("reads A[k] in column order, integral floats too", function()
      assert.equals(1.0, A[1])
      assert.equals(4.0, A[2])
      assert.equals(6.0, A[#A])
      assert.equals(5.0, A[4.0])
      assert.equals(6, #A)
      local seen = {}
      for k = 1, #A do
         seen[k] = A[k]
      end
      assert.same({1.0, 4.0, 2.0, 5.0, 3.0, 6.0}, seen)
      assert.equals("float", math.type(A[1]))
      assert.equals("integer",
                    math.type(numlu.array({1}, {dtype = "uint8"})[1]))
   end)

   it("has the fields shape, dtype and ndim", function()
      assert.same({2, 3}, A.shape)
      assert.are_not.equal(A.shape, A.shape)  -- a new table every time
      assert.equals("float64", A.dtype)
      assert.equals(2, A.ndim)
      assert.equals("integer", math.type(A.ndim))
      assert.equals("integer", math.type(A.shape[1]))
      local B = numlu.zeros(2, 0, 3)
      assert.same({2, 0, 3}, B.shape)
      assert.equals(0, #B)
   end)

   it("refuses indices outside 1 .. #A (#217, #222)", function()
      usage("index 0: indices count from 1", function() return A[0] end)
      usage("index -1: nothing counts from the end; the last element is "
               .. "A[#A]", function() return A[-1] end)
      usage("index -9223372036854775808: nothing counts from the end; the "
               .. "last element is A[#A]",
            function() return A[math.mininteger] end)
      usage("index 7: the array has 6 elements",
            function() return A[7] end)
      usage("index 2: the array has 1 element",
            function() return numlu.zeros(1)[2] end)
      usage("index 1: the array has no elements",
            function() return numlu.zeros(0)[1] end)
      usage("index 1.5 is not an integer", function() return A[1.5] end)
      usage("index nan is not an integer", function() return A[nan] end)
      usage("index 1e+100 is not an integer",
            function() return A[1e100] end)
      usage("an array has elements A[k] and fields A.name; a key of type "
               .. "boolean is neither", function() return A[true] end)
      usage("an array has elements A[k] and fields A.name; a key of type "
               .. "table is neither", function() return A[{}] end)
   end)

   it("refuses unknown fields with a hint", function()
      usage("A.shpe does not exist; did you mean A.shape?",
            function() return A.shpe end)
      usage("A.dtyp does not exist; did you mean A.dtype?",
            function() return A.dtyp end)
      usage("A.nidm does not exist; did you mean A.ndim?",
            function() return A.nidm end)
      usage("A.foo does not exist", function() return A.foo end)
      usage("A.T does not exist; use A:transpose()",
            function() return A.T end)
      usage("A.flat does not exist; use pairs(A) or A[k]",
            function() return A.flat end)
      usage("A.itemsize does not exist; use A.dtype",
            function() return A.itemsize end)
      usage("A.nbytes does not exist; use #A and A.dtype",
            function() return A.nbytes end)
      usage("A.flatten does not exist; use A:ravel()",
            function() return A:flatten() end)
      usage("A.tolist does not exist; use A:totable()",
            function() return A:tolist() end)
      usage("A.__gc does not exist", function() return A.__gc end)
      usage("A.1 does not exist", function() return A["1"] end)
      -- a long name is cut, a control byte written as \ddd (G81)
      local long = ("x"):rep(70)
      usage("A." .. ("x"):rep(64) .. "... does not exist",
            function() return A[long] end)
      usage("A.a\\0b does not exist",
            function() return A["a\0b"] end)
   end)

   it("checks self in the metamethods", function()
      local mt = rawget(numlu, "__array_mt")
      argError("numlu.array expected, got table",
               function() return mt.__index({}, 1) end)
      argError("numlu.array expected, got number",
               function() return mt.__len(5) end)
      -- __gc ignores what is not an array: the file stays usable
      mt.__gc({})
      mt.__gc(io.stdout)
      mt.__gc(5)
      mt.__gc()
      assert.is_true(io.type(io.stdout) == "file")
      assert.is_truthy(io.stdout:write(""))
      -- and a userdata that only carries the metatable, too small for a
      -- header
      local source = debug.getinfo(1, "S").source:sub(2)
      local f = assert(io.open(source, "r"))
      debug.setmetatable(f, mt)
      mt.__gc(f)
      assert.is_false(numlu.isarray(f))
      debug.setmetatable(f, getmetatable(io.stdout))
      assert.equals("-- ", f:read(3))
      f:close()
      -- an array whose metatable was replaced is left alone too: __gc
      -- knows an array by its own function in the metatable
      local B = numlu.ones(2)
      debug.setmetatable(B, {})
      mt.__gc(B)
      debug.setmetatable(B, mt)
      assert.equals(1.0, B[2])
   end)
end)

describe("the simple __gc (design section 6, #192)", function()
   it("leaves the array released for an older finalizer", function()
      local seen
      do
         -- the owner is marked for finalization before the array, so Lua
         -- finalizes the array first (reverse order) and the owner then
         -- reads an array without a buffer
         local owner = setmetatable({}, {__gc = function(o)
            local A = o.A
            seen = {pcall(function() return A[1] end)}
            seen[3] = select(2, pcall(function() return #A end))
            seen[4] = select(2, pcall(function() return A.shape end))
            seen[5] = select(2, pcall(numlu.diag, A))
         end})
         owner.A = numlu.zeros(3)
      end
      collectgarbage()
      collectgarbage()
      assert.is_table(seen)
      assert.is_false(seen[1])
      for k = 2, 4 do
         assert.matches("the array has been released %(A:free%(%), "
                           .. "<close> or its finalizer%)$", seen[k])
      end
      assert.matches("numlu.diag: argument #1 is an array that has been "
                        .. "released", seen[5], 1, true)
   end)

   it("frees many arrays without growing (checked by the sanitizers)",
      function()
         for _ = 1, 2000 do
            numlu.zeros(100)
            numlu.array{{1, 2}, {3, 4}}
            numlu.seq(0, 1, 0.01)
         end
         collectgarbage()
      end)
end)
