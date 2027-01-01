-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- linear_spec.lua - linear access: A[k] = v, pairs(A), A:size(k) and the
-- errors of assignments (task api-linear; API catalog section 2, design
-- sections 6 to 8, #17, #61, #92, #98, #151, #164, #192, #217, #259).
-- Reading A[k] and the fields are in create_spec.lua; the charge of a
-- received array, two lanes on one array and read-only arrays in
-- process/received_spec.lua.

require "nlspec"
local numlu = require "numlu"

local mt = rawget(numlu, "__array_mt")
local cmplx = numlu.complex.cmplx
local nan, inf = numlu.nan, math.huge
local maxint, minint = math.maxinteger, math.mininteger
local released = "the array has been released (A:free(), <close> or its "
   .. "finalizer)"

-- f() must raise an error; returns its message
local function errorOf(f, ...)
   local ok, msg = pcall(f, ...)
   assert.is_false(ok, "expected an error")
   assert.is_string(msg)
   return msg
end

local pos = "^[^\n]-linear_spec%.lua:%d+: "

-- f() must raise exactly "<position><text>", the position being the line
-- of this file that used the array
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

-- the elements of an array in column order as a table
local function list(A)
   local t = {}
   for k = 1, #A do
      t[k] = A[k]
   end
   return t
end

-- a 2 x 3 x 4 array whose element k is k
local function cube()
   local A = numlu.zeros(2, 3, 4)
   for k = 1, #A do
      A[k] = k
   end
   return A
end

describe("A[k] = v", function()
   it("writes element k in column order", function()
      local A = numlu.zeros(2, 3)
      for k = 1, 6 do
         A[k] = 10 * k
      end
      local k = 0
      for j = 1, 3 do
         for i = 1, 2 do
            k = k + 1
            assert.equals(10.0 * k, A(i, j))
         end
      end
      A[2.0] = -1                -- a float with an integer value
      assert.same({10.0, -1.0, 30.0, 40.0, 50.0, 60.0}, list(A))
   end)

   it("writes through a view into the elements the view shows", function()
      local views = {
         {":", ":", ":"}, {2, ":", ":"}, {":", {3, 1, -1}, 2},
         {{2, 1, -1}, {1, 3, 2}, {4, 1, -3}}, {1, 2, {2, 4}},
         {":", {2, 2}, ":"},
      }
      for n, args in ipairs(views) do
         local A = cube()
         local V = A(table.unpack(args))
         -- which element of A each element of V is, by its value
         local at = list(V)
         local expected = list(A)
         for k = 1, #V do
            V[k] = -k
            expected[math.tointeger(at[k])] = -1.0 * k
         end
         assert.same(expected, list(A), "view " .. n)
      end
   end)

   it("holds the edge values of every dtype", function()
      local cases = {
         {"bool", true, false},
         {"int8", -128, 127, 5.0},
         {"int16", -32768, 32767},
         {"int32", -2147483648, 2147483647, -7.0},
         {"int64", minint, maxint, -2.0 ^ 63},
         {"uint8", 0, 255, 255.0},
         {"uint16", 0, 65535},
         {"uint32", 0, 4294967295},
         {"float32", 0.5, inf, -inf, 3},
         {"float64", 0.1, -inf, 5e-324, 1 << 53},
         {"complex64", cmplx(0.5, -2), 3, 0.25},
         {"complex128", cmplx(0.1, inf), -7, 0.1},
      }
      for _, c in ipairs(cases) do
         local dt = c[1]
         local A = numlu.zeros(#c + 1, {dtype = dt})
         local zero = A[1]
         for k = 2, #c do
            A[k] = c[k]
         end
         for k = 2, #c do
            local want = c[k]
            if dt:find("complex") and math.type(want) then
               want = cmplx(want, 0)
            end
            assert.is_true(A[k] == want, dt .. " " .. tostring(want))
            assert.equals(math.type(A[1]), math.type(A[k]))
         end
         -- the neighbours keep their bytes
         assert.is_true(A[1] == zero and A[#A] == zero, dt)
      end
      local x = numlu.zeros(1)
      x[1] = nan
      assert.is_true(x[1] ~= x[1])
      x[1] = -0.0
      assert.equals(-inf, 1 / x[1])
   end)

   it("rounds to float32 as astype does, beyond its range to Inf",
      function()
         local F = numlu.zeros(3, {dtype = "float32"})
         F[1], F[2], F[3] = 0.1, 1e300, -1e300
         assert.equals(string.unpack("<f", string.pack("<f", 0.1)), F[1])
         assert.equals(inf, F[2])
         assert.equals(-inf, F[3])
      end)

   it("refuses what the dtype cannot hold and leaves the array as it "
         .. "was (#61, #151)", function()
      local z = cmplx(1, 2)
      local no = "; elements are numbers, Booleans or complex values"
      local cases = {
         {"float64", true, "a Boolean, which a float64 array cannot hold"},
         {"float64", z, "a complex value, which a float64 array cannot "
             .. "hold"},
         {"float64", "1", "a string" .. no},
         {"float64", {1}, "a table" .. no},
         {"float64", nil, "nil" .. no},
         {"float64", numlu.ones(1), "a numlu array" .. no},
         {"complex128", false, "a Boolean, which a complex128 array cannot "
             .. "hold"},
         {"bool", 0, "a number, which a bool array cannot hold"},
         {"bool", 1.0, "a number, which a bool array cannot hold"},
         {"bool", z, "a complex value, which a bool array cannot hold"},
         {"int64", 2.5, "2.5, which has no integer representation for "
             .. "int64"},
         {"int64", nan, "nan, which has no integer representation for "
             .. "int64"},
         {"int64", 2.0 ^ 63, "9.223372036854776e+18, outside the range "
             .. "of int64"},
         {"int32", 2147483648, "2147483648, outside the range of int32"},
         {"int16", -32769, "-32769, outside the range of int16"},
         {"int8", 128.0, "128, outside the range of int8"},
         {"uint8", 300, "300, outside the range of uint8"},
         {"uint8", -1, "-1, outside the range of uint8"},
         {"uint16", 65536, "65536, outside the range of uint16"},
         {"uint32", -1, "-1, outside the range of uint32"},
      }
      for _, c in ipairs(cases) do
         local dt, v, text = c[1], c[2], c[3]
         local one = dt == "bool" and true or 1
         local A = numlu.full(3, one, {dtype = dt})
         local before = list(A)
         usage("the value for A[2] is " .. text, function() A[2] = v end)
         for k = 1, 3 do
            assert.is_true(A[k] == before[k], dt)
         end
      end
   end)

   it("refuses indices outside 1 .. #A and writes nothing (#217)",
      function()
         local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
         -- a view in the middle: a wrong address would hit A
         local v = A(1, {2, 3})
         local before = list(A)
         usage("index -1: nothing counts from the end; the last element is "
                  .. "A[#A]", function() v[-1] = 9 end)
         usage("index 0: indices count from 1", function() v[0] = 9 end)
         usage("index 3: the array has 2 elements",
               function() v[#v + 1] = 9 end)
         usage("index " .. minint .. ": nothing counts from the end; the "
                  .. "last element is A[#A]", function() v[minint] = 9 end)
         usage("index " .. maxint .. ": the array has 2 elements",
               function() v[maxint] = 9 end)
         usage("index 1.5 is not an integer", function() v[1.5] = 9 end)
         usage("index nan is not an integer", function() v[nan] = 9 end)
         usage("index 1: the array has no elements",
               function() numlu.zeros(0)[1] = 9 end)
         -- the index is checked before the value
         usage("index 0: indices count from 1", function() v[0] = "x" end)
         assert.same(before, list(A))
      end)

   it("cannot assign fields or other keys (#192)", function()
      local A = numlu.zeros(2, 3)
      local only = "; only elements can: A[k] = v or A:set(i, j, v)"
      usage("A.shape cannot be assigned; use A:reshape(...)",
            function() A.shape = {3, 2} end)
      usage("A.dtype cannot be assigned; use A:astype(dtype)",
            function() A.dtype = "int64" end)
      usage("A.ndim cannot be assigned" .. only,
            function() A.ndim = 1 end)
      usage("A.free cannot be assigned" .. only,
            function() A.free = print end)
      usage("A.foo cannot be assigned" .. only, function() A.foo = 1 end)
      usage("A.1 cannot be assigned" .. only, function() A["1"] = 1 end)
      usage("A.shape\\0 cannot be assigned" .. only,
            function() A["shape\0"] = 1 end)
      usage("A.: cannot be assigned" .. only, function() A[":"] = 1 end)
      usage("a key of type table cannot be assigned" .. only,
            function() A[{1, 2}] = 1 end)
      usage("a key of type nil cannot be assigned" .. only,
            function() A[nil] = 1 end)
      usage("a key of type boolean cannot be assigned" .. only,
            function() A[true] = 1 end)
      assert.same({2, 3}, A.shape)
      assert.equals("float64", A.dtype)
      assert.is_function(A.free)
   end)

   it("checks self and the number of arguments", function()
      argError("numlu.array expected, got table",
               function() return mt.__newindex({}, 1, 2) end)
      local A = numlu.ones(2)
      usage("the value for A[1] is nil; elements are numbers, Booleans or "
               .. "complex values", function() mt.__newindex(A, 1) end)
      assert.equals(1.0, A[1])
      mt.__newindex(A, 1, 5, "ignored")
      assert.equals(5.0, A[1])
      A:free()
      usage(released, function() A[1] = 1 end)
      usage(released, function() A.shape = {1} end)
   end)
end)

describe("pairs(A)", function()
   it("gives the linear index and the element in column order (#92)",
      function()
         local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
         local keys, vals = {}, {}
         for k, v in pairs(A) do
            assert.equals("integer", math.type(k))
            keys[#keys + 1], vals[#vals + 1] = k, v
         end
         assert.same({1, 2, 3, 4, 5, 6}, keys)
         assert.same({1.0, 4.0, 2.0, 5.0, 3.0, 6.0}, vals)
      end)

   it("walks views and every kind of dtype like A[k]", function()
      local arrays = {
         cube()({2, 1, -1}, {1, 3, 2}, ":"),
         numlu.array{true, false, true},
         numlu.array({7, 8}, {dtype = "uint16"}),
         numlu.array{cmplx(1, 2), cmplx(3, 4)},
         numlu.zeros(1),
      }
      for _, A in ipairs(arrays) do
         local n = 0
         for k, v in pairs(A) do
            n = n + 1
            assert.equals(n, k)
            assert.is_true(v == A[k])
            assert.equals(math.type(A[k]), math.type(v))
         end
         assert.equals(#A, n)
      end
   end)

   it("ends at once on an array without elements", function()
      for _, A in ipairs{numlu.zeros(0), numlu.zeros(3, 0, 2)} do
         for _ in pairs(A) do
            error("an element of an empty array")
         end
      end
   end)

   it("does not stop at false, NaN or 0", function()
      local n = 0
      for _ in pairs(numlu.array{false, false}) do
         n = n + 1
      end
      for _ in pairs(numlu.array{nan, 0, nan}) do
         n = n + 1
      end
      assert.equals(5, n)
   end)

   it("sees what the loop writes", function()
      local A = numlu.array{1, 2, 3}
      local seen = {}
      for k, v in pairs(A) do
         seen[k] = v
         A[k] = 10 * v
         if k < #A then
            A[k + 1] = v + 100
         end
      end
      assert.same({1.0, 101.0, 201.0}, seen)
      assert.same({10.0, 1010.0, 2010.0}, list(A))
   end)

   it("has an iterator without a state of its own", function()
      local A = numlu.array{5, 6}
      local f, s, k, close = pairs(A)
      assert.is_true(rawequal(A, s))
      assert.equals(0, k)
      assert.is_nil(close)
      assert.is_true(rawequal(f, (pairs(numlu.ones(1)))))
      assert.same({n = 2, 2, 6.0}, table.pack(f(A, 1)))
      assert.same({n = 1}, table.pack(f(A, 2)))
      assert.same({n = 1}, table.pack(f(A, maxint)))
      argError("an index from 0 on expected",
               function() return (f(A, -1)) end)
      argError("numlu.array expected, got table",
               function() return (f({}, 0)) end)
      argError("numlu.array expected, got table",
               function() return (mt.__pairs({})) end)
   end)

   it("names the line of the loop when the array is released", function()
      local A = numlu.ones(3)
      local steps = 0
      usage(released, function()
         for _ in pairs(A) do
            steps = steps + 1
            A:free()
         end
      end)
      assert.equals(1, steps)
      usage(released, function()
         for _ in pairs(A) do
            steps = steps + 1
         end
      end)
      assert.equals(1, steps)
   end)

   it("ipairs(A) ends with the error of A[#A + 1] (#92)", function()
      local n = 0
      local msg = errorOf(function()
         for _ in ipairs(numlu.ones(3)) do
            n = n + 1
         end
      end)
      assert.equals(3, n)
      assert.matches("index 4: the array has 3 elements", msg, 1, true)
   end)
end)

describe("A:size([k]) (#98)", function()
   local A = numlu.zeros(2, 3, 4)

   it("is the length of axis k as an integer", function()
      assert.equals(2, A:size(1))
      assert.equals(3, A:size(2))
      assert.equals(4, A:size(3))
      assert.equals(4, A:size(A.ndim))
      assert.equals(3, A:size(2.0))
      assert.equals("integer", math.type(A:size(1)))
      assert.equals(1, select("#", A:size(1)))
      assert.equals(0, numlu.zeros(3, 0):size(2))
      assert.equals(2, A(":", 1, {4, 1, -3}):size(2))
   end)

   it("is the number of elements without k", function()
      assert.equals(24, A:size())
      assert.equals("integer", math.type(A:size()))
      assert.equals(0, numlu.zeros(3, 0):size())
      assert.equals(#A, A:size())
   end)

   it("gives the bound of a slice to the end", function()
      assert.same({1, 3, 4}, A({2, A:size(1)}, ":", ":").shape)
   end)

   it("refuses axes outside 1 .. ndim (#217)", function()
      usage("A:size: axis 0: axes are 1..3 (axes count from 1)",
            function() return (A:size(0)) end)
      usage("A:size: axis -1: axes are 1..3; the last axis is A.ndim",
            function() return (A:size(-1)) end)
      usage("A:size: axis 4: axes are 1..3",
            function() return (A:size(4)) end)
      usage("A:size: axis 2: the only axis is 1",
            function() return (numlu.zeros(5):size(2)) end)
   end)

   it("refuses what is no axis number, also a nil", function()
      argError("number expected, got nil",
               function() return (A:size(nil)) end)
      argError("number expected, got string",
               function() return (A:size("1")) end)
      argError("number has no integer representation",
               function() return (A:size(1.5)) end)
      argError("numlu.array expected, got no value",
               function() return (A.size()) end)
   end)

   it("raises on a released array", function()
      local B = numlu.zeros(2)
      local size = B.size
      B:free()
      usage(released, function() return (B:size(1)) end)
      usage(released, function() return (size(B)) end)
   end)

   it("is proposed for a mistyped name", function()
      usage("A.sizes does not exist; did you mean A:size?",
            function() return A.sizes end)
   end)
end)

describe("linear access and the memory rules (design section 6)", function()
   it("never collects and allocates no array (#164)", function()
      local saved = numlu.gcoptions{threshold = 0, factor = 0}
      finally(function() numlu.gcoptions(saved) end)
      local A = numlu.zeros(3)
      local s = numlu.memstats()
      for _ = 1, 100 do
         A[2] = A[2] + 1
         assert.equals(3, A:size(1) + A:size() - 3)
         for k, v in pairs(A) do
            A[k] = v
         end
      end
      assert.equals(100.0, A[2])
      local t = numlu.memstats()
      assert.equals(24 + 128, s.since_gc)
      assert.equals(s.since_gc, t.since_gc)
      assert.equals(s.live_buffers, t.live_buffers)
   end)

   it("writes nothing into memory that a finalizer released", function()
      -- As in index_spec.lua: with these parameters Lua's collector works
      -- at every step that can collect, and a full cycle makes them take
      -- effect at once. The write itself has no such step, so it fails
      -- exactly if the finalizer ran before the call; a write into freed
      -- memory would be reported by the sanitizers and valgrind.
      local free, write = mt.free, mt.__newindex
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
      local z = cmplx(1, 2)
      -- no assertion in the loop: the collector goes through the whole heap
      -- again and again meanwhile, which took most of the time of the suite
      local wrote, wrong = 0, nil
      for _ = 1, 100 do
         local A = numlu.zeros(4, {dtype = "complex128"})
         local note = {ran = false}
         -- in a function of its own: no register keeps the garbage alive
         local function arm()
            setmetatable({}, {__gc = function()
               note.ran = true
               free(A)
            end})
         end
         arm()
         local before = note.ran
         local ok, msg = pcall(write, A, 4, z)
         if ok == before or not ok and msg ~= released then
            wrong = wrong or {before, ok, msg}
         end
         wrote = wrote + (ok and 1 or 0)
      end
      assert.is_nil(wrong)
      assert.is_true(wrote > 0)
   end)
end)
