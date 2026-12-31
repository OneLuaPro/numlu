-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- print_spec.lua - tostring(A), print(A) and numlu.printoptions (task
-- api-print; API catalog section 4, design section 8, #39, #87, #107,
-- #205, #265). The rules are checked with texts written out; then a model
-- in Lua, which builds the whole table of element texts first, is compared
-- with numlu on random views of every dtype. The conversion of one number
-- is checked in test/c/test_port_text.c, its independence of the locale in
-- test_port_text_locale.c; received arrays in process/received_spec.lua,
-- the settings of a new lane in process/lanes_spec.lua.

require "nlspec"
require "numlu.testing"
local numlu = require "numlu"

local mt = rawget(numlu, "__array_mt")
local free = mt.free
local cmplx = numlu.complex.cmplx
local nan, inf = numlu.nan, math.huge
local maxint, minint = math.maxinteger, math.mininteger
local released = "has been released (A:free(), <close> or its finalizer)"
local default = {precision = 4, threshold = 1000, linewidth = 100}

local function arr(t, dtype)
   return numlu.array(t, {dtype = dtype})
end

-- tostring(A) must be exactly the lines
local function shows(A, ...)
   assert.equals(table.concat({...}, "\n"), tostring(A))
end

-- the elements of the 1-D array of t, as the one line shows them
local function line(t, dtype)
   local s = tostring(arr(t, dtype))
   return (s:match("^numlu%.array<%w+>%(%d+%)\n  ([^\n]*)$")
              or error("not one line: " .. s))
end

-- numlu.printoptions for the calls in f only
local function with(opts, f)
   local old = numlu.printoptions(opts)
   local ok, msg = pcall(f)
   numlu.printoptions(old)
   if not ok then
      error(msg, 0)
   end
end

-- ---- The text ------------------------------------------------------------

describe("tostring(A) (#39)", function()
   it("has a header line and the rows as they are read", function()
      shows(numlu.array{{1, 2, 3}, {4, 5, 6}},
            "numlu.array<float64>(2, 3)",
            "  1.0  2.0  3.0",
            "  4.0  5.0  6.0")
      -- independent of the order in memory
      shows(numlu.array{{1, 2, 3}, {4, 5, 6}}:transpose(),
            "numlu.array<float64>(3, 2)",
            "  1.0  4.0",
            "  2.0  5.0",
            "  3.0  6.0")
      shows(numlu.array{{1, 2, 3}, {4, 5, 6}}:copy{order = "C"},
            "numlu.array<float64>(2, 3)",
            "  1.0  2.0  3.0",
            "  4.0  5.0  6.0")
      shows(numlu.array{1, 2, 3},
            "numlu.array<float64>(3)",
            "  1.0  2.0  3.0")
      shows(numlu.array{{1}, {2}},
            "numlu.array<float64>(2, 1)",
            "  1.0",
            "  2.0")
      shows(numlu.array{{1, 2}, {3, 4}}:readonly()(":", 2),
            "numlu.array<float64>(2)",
            "  2.0  4.0")
   end)

   it("is what print and %s use", function()
      local A = numlu.array{1, 2}
      assert.equals("<numlu.array<float64>(2)\n  1.0  2.0>",
                    ("<%s>"):format(A))
      assert.equals(tostring(A), mt.__tostring(A))
   end)

   it("shows Booleans and integers flush right", function()
      shows(numlu.array{{true, false}, {true, true}},
            "numlu.array<bool>(2, 2)",
            "   true  false",
            "   true   true")
      shows(numlu.array{true, true}, "numlu.array<bool>(2)", "  true  true")
      shows(arr({{1, -20}, {300, 4}}, "int16"),
            "numlu.array<int16>(2, 2)",
            "    1  -20",
            "  300    4")
      shows(arr({maxint, minint, 0}, "int64"),
            "numlu.array<int64>(3)",
            "   9223372036854775807  -9223372036854775808"
               .. "                     0")
      assert.equals("4294967295", line({(1 << 32) - 1}, "uint32"))
      assert.equals("-128   127", line({-128, 127}, "int8"))
   end)

   it("shows complex numbers with the signs below each other", function()
      shows(numlu.array{{cmplx(1, 2), cmplx(-10.5, -3.25)},
                        {cmplx(0, 100), cmplx(-0.0, -0.0)}},
            "numlu.array<complex128>(2, 2)",
            "    1.00+2.00i    -10.50-3.25i",
            "    0.00+100.00i   -0.00-0.00i")
      shows(arr({cmplx(nan, -inf), cmplx(inf, nan)}, "complex64"),
            "numlu.array<complex64>(2)",
            "  nan-infi  inf+nani")
      shows(numlu.array{cmplx(1, 1e-9)},
            "numlu.array<complex128>(1)",
            "  1.0e+00+1.0e-09i")
   end)

   it("of an array without elements is the header", function()
      shows(numlu.zeros(0), "numlu.array<float64>(0)")
      shows(numlu.zeros(3, 0, 2, {dtype = "bool"}),
            "numlu.array<bool>(3, 0, 2)")
      shows(numlu.zeros(0, 1 << 60, {dtype = "int8"}),
            "numlu.array<int8>(0, 1152921504606846976)")
      shows(numlu.ones(4, 4)({3, 2}, ":"), "numlu.array<float64>(0, 4)")
   end)

   it("of a released array is no error", function()
      local A = numlu.ones(2)
      A:free()
      assert.equals("numlu.array (released)", tostring(A))
   end)

   it("refuses what is no array", function()
      for _, bad in ipairs{{}, 1, "x", io.stdout,
                           setmetatable({}, {__index = mt})} do
         local ok, msg = pcall(mt.__tostring, bad)
         assert.is_false(ok)
         assert.matches("numlu.array expected, got", msg, 1, true)
      end
      assert.is_false((pcall(mt.__tostring)))
   end)
end)

-- ---- Numbers -------------------------------------------------------------

describe("the format of the floats", function()
   it("has the digits they need, at most precision", function()
      assert.equals("1.0  2.0", line{1, 2})
      assert.equals("1.0  2.5", line{1, 2.5})
      assert.equals("1.00  2.25", line{1, 2.25})
      assert.equals("0.3333  1.0000", line{1 / 3, 1})
      assert.equals("3.1416", line{math.pi})
      assert.equals("-0.0   0.0", line{-0.0, 0.0})
      -- zeros that rounding makes are left out too
      assert.equals("1.0  2.0", line{0.99999999, 2.00000001})
      assert.equals("0.3  0.1", line{0.1 + 0.2, 0.1})
      assert.equals("12345678.1235", line{12345678.12345678})
   end)

   it("is that of the float32 number, not of its float64 value", function()
      with({precision = 17}, function()
         assert.equals("0.1", line({0.1}, "float32"))
         assert.equals("0.1  0.2", line{0.1, 0.2})
         assert.equals("0.33333334", line({1 / 3}, "float32"))
         assert.equals("0.3333333333333333", line{1 / 3})
         assert.equals("0.30000000000000004", line{0.1 + 0.2})
         assert.equals("16777216.0", line({16777216}, "float32"))
         assert.equals("3.4028235e+38",
                       line({3.4028234663852886e38}, "float32"))
         assert.equals("1.4013e-45",
                       line({1.401298464324817e-45}, "float32"))
         assert.equals("4.94065645841247e-324",
                       line{4.940656458412465e-324})
         assert.equals("0.1+0.2i", line({cmplx(0.1, 0.2)}, "complex64"))
      end)
   end)

   it("has an exponent from 1e8 on", function()
      assert.equals("99999999.0  1.0", (line{99999999, 1}:gsub(" +", "  ")))
      assert.equals("1.0e+08  1.0e+00", line{1e8, 1})
      assert.equals("99999999.9", line{99999999.9})
      assert.equals("9.9999e+07  1.2346e+12", line{99999000, 1.23456e12})
      assert.equals("-1.0e+300    0.0e+00", line{-1e300, 0})
      assert.equals("1.7977e+308", line{1.7976931348623157e308})
   end)

   it("has an exponent for a number below 10^-precision, but not for 0",
      function()
         assert.equals("0.0001  1.0000", line{1e-4, 1})
         assert.equals("9.99e-05  1.00e+00", line{9.99e-5, 1})
         assert.equals("0.0001", line{9.99999e-5})     -- rounded
         assert.equals("1.2346e-07  0.0000e+00", line{1.23456e-7, 0})
         assert.equals("0.0  1.0", line{0, 1})
         assert.equals("0.0001", line({1e-4}, "float32"))
         with({precision = 2}, function()
            assert.equals("0.01  0.10", line{0.012, 0.1})
            assert.equals("9.0e-03  1.0e-01", line{0.009, 0.1})
         end)
         with({precision = 6}, function()
            assert.equals("0.00005  1.00000", line{5e-5, 1})
         end)
      end)

   it("has no decimals with precision 0", function()
      with({precision = 0}, function()
         assert.equals("1  2", line{1, 2.4})
         assert.equals("2  4", line{2.5, 3.5})         -- ties to even
         assert.equals("3e-01  1e+00", line{0.3, 1})
         assert.equals("1e+09", line{1.2e9})
         assert.equals("1+2i", line{cmplx(1, 2)})
      end)
   end)

   it("takes no notice of NaN and infinities", function()
      assert.equals("1.0  nan  inf", line{1, nan, inf})
      assert.equals("-inf   2.5", line{-inf, 2.5})
      assert.equals("nan  nan", line{nan, 0 / 0})
   end)

   it("depends on the elements shown only", function()
      local A = numlu.ones(1000)
      A[500] = 1e-30
      shows(A, "numlu.array<float64>(1000)",
            "  1.0  1.0  1.0  ...  1.0  1.0  1.0")
      A[1000] = 0.5
      A[4] = 1.25
      A[997] = 100
      shows(A, "numlu.array<float64>(1000)",
            "  1.0  1.0  1.0  ...  1.0  1.0  0.5")
   end)
end)

-- ---- Long arrays ---------------------------------------------------------

describe("an array with threshold elements or more", function()
   it("shows both ends of the axes", function()
      shows(numlu.seq(1, 1000),
            "numlu.array<float64>(1000)",
            "     1.0     2.0     3.0  ...   998.0   999.0  1000.0")
      assert.is_nil(tostring(numlu.seq(1, 999)):find("...", 1, true))
      shows(numlu.seq(1, 1000):reshape(20, 50),
            "numlu.array<float64>(20, 50)",
            "     1.0    21.0    41.0  ...   941.0   961.0   981.0",
            "     2.0    22.0    42.0  ...   942.0   962.0   982.0",
            "     3.0    23.0    43.0  ...   943.0   963.0   983.0",
            "  ...",
            "    18.0    38.0    58.0  ...   958.0   978.0   998.0",
            "    19.0    39.0    59.0  ...   959.0   979.0   999.0",
            "    20.0    40.0    60.0  ...   960.0   980.0  1000.0")
   end)

   it("shows an axis of up to 6 places in full", function()
      with({threshold = 0}, function()
         shows(arr({{1, 2, 3, 4, 5, 6}}, "int8"),
               "numlu.array<int8>(1, 6)",
               "  1  2  3  4  5  6")
         shows(arr({1, 2, 3, 4, 5, 6, 7}, "int8"),
               "numlu.array<int8>(7)",
               "  1  2  3  ...  5  6  7")
         shows(arr({1, 2, 3, 4, 5, 6, 7}, "int8"):expand(2),
               "numlu.array<int8>(7, 1)",
               "  1", "  2", "  3", "  ...", "  5", "  6", "  7")
      end)
   end)

   it("shows the first and the last three of its matrices", function()
      with({threshold = 1}, function()
         -- 2 x 4 = 8 matrices of one element
         shows(arr({1, 2, 3, 4, 5, 6, 7, 8}, "int8"):reshape(1, 1, 2, 4),
               "numlu.array<int8>(1, 1, 2, 4)",
               "(:, :, 1, 1)", "  1",
               "(:, :, 2, 1)", "  2",
               "(:, :, 1, 2)", "  3",
               "...",
               "(:, :, 2, 3)", "  6",
               "(:, :, 1, 4)", "  7",
               "(:, :, 2, 4)", "  8")
      end)
      -- the text stays short for any number of axes
      local shape = {}
      for k = 1, 20 do shape[k] = 2 end
      local s = tostring(numlu.zeros(shape, {dtype = "bool"}))
      assert.is_true(#s < 1000)
      assert.matches("\n...\n(:, :, 2, 1" .. (", 2"):rep(16) .. ")\n", s, 1,
                     true)
   end)

   it("is shown in full with threshold = math.maxinteger", function()
      with({threshold = maxint}, function()
         local s = tostring(numlu.seq(1, 5000))
         local n = 0
         for x in s:gmatch("%f[%d]%d+%.0") do
            n = n + 1
            assert.equals(n + 0.0, tonumber(x))
         end
         assert.equals(5000, n)
      end)
   end)
end)

describe("rows longer than linewidth", function()
   it("go on in the next line for a 1-D array", function()
      with({linewidth = 15}, function()          -- 3 x 5 characters
         shows(numlu.seq(1, 7),
               "numlu.array<float64>(7)",
               "  1.0  2.0  3.0",
               "  4.0  5.0  6.0",
               "  7.0")
      end)
      with({linewidth = 14}, function()
         shows(numlu.seq(1, 4),
               "numlu.array<float64>(4)",
               "  1.0  2.0",
               "  3.0  4.0")
      end)
   end)

   it("make blocks of columns for a matrix", function()
      with({linewidth = 9}, function()
         shows(numlu.seq(1, 10, {dtype = "int64"}):reshape(2, 5),
               "numlu.array<int64>(2, 5)",
               "(:, 1:2)",
               "   1   3",
               "   2   4",
               "(:, 3:4)",
               "   5   7",
               "   6   8",
               "(:, 5)",
               "   9",
               "  10")
         shows(numlu.seq(1, 12, {dtype = "int64"}):reshape(1, 3, 4)(
                  ":", ":", {1, 2}),
               "numlu.array<int64>(1, 3, 2)",
               "(:, :, 1)",
               "  1  2  3",
               "(:, :, 2)",
               "  4  5  6")
         shows(numlu.seq(9, 14, {dtype = "int64"}):reshape(1, 3, 2),
               "numlu.array<int64>(1, 3, 2)",
               "(:, 1:2, 1)",
               "   9  10",
               "(:, 3, 1)",
               "  11",
               "(:, 1:2, 2)",
               "  12  13",
               "(:, 3, 2)",
               "  14")
      end)
   end)

   it("count the dots between the columns", function()
      local A = arr({{1, 2, 3, 4, 5, 6, 7}}, "int8")
      local head = "numlu.array<int8>(1, 7)"
      for w, want in pairs{
         [23] = {"  1  2  3  ...  5  6  7"},
         [22] = {"(:, 1:6)", "  1  2  3  ...  5  6", "(:, 7)", "  7"},
         [14] = {"(:, 1:3)", "  1  2  3  ...", "(:, 5:7)", "  5  6  7"},
         [13] = {"(:, 1:3)", "  1  2  3", "(:, 5:6)", "  ...  5  6",
                 "(:, 7)", "  7"},
         -- at least one element in every block, whatever the width is
         [1] = {"(:, 1)", "  1", "(:, 2)", "  2", "(:, 3)", "  3",
                "(:, 5)", "  ...  5", "(:, 6)", "  6", "(:, 7)", "  7"},
      } do
         with({threshold = 0, linewidth = w}, function()
            shows(A, head, table.unpack(want))
         end)
      end
   end)
end)

describe("more than two axes", function()
   it("give one matrix after the other", function()
      shows(numlu.seq(1, 12, {dtype = "int64"}):reshape(2, 3, 2),
            "numlu.array<int64>(2, 3, 2)",
            "(:, :, 1)",
            "   1   3   5",
            "   2   4   6",
            "(:, :, 2)",
            "   7   9  11",
            "   8  10  12")
      local shape = {}
      for k = 1, 32 do shape[k] = 1 end
      shows(arr({7}, "uint8"):reshape(shape),
            "numlu.array<uint8>(" .. ("1, "):rep(31) .. "1)",
            "(:, :" .. (", 1"):rep(30) .. ")",
            "  7")
   end)
end)

-- ---- printoptions --------------------------------------------------------

describe("numlu.printoptions", function()
   -- f() must raise "<position>numlu.printoptions: <text>"
   local function usage(text, opts)
      local ok, msg = pcall(function() numlu.printoptions(opts) end)
      assert.is_false(ok, text)
      local at = msg:match("^[^\n]-print_spec%.lua:%d+: ")
      assert.is_not_nil(at, msg)
      assert.equals("numlu.printoptions: " .. text, msg:sub(#at + 1))
   end

   it("has the defaults of the design and returns the values before",
      function()
         assert.same(default, numlu.printoptions())
         assert.same(default, numlu.printoptions{precision = 2.0})
         finally(function() numlu.printoptions(default) end)
         local r = numlu.printoptions{threshold = 5, linewidth = 1}
         assert.same({precision = 2, threshold = 1000, linewidth = 100}, r)
         for _, v in pairs(r) do
            assert.equals("integer", math.type(v))
         end
         assert.same({precision = 2, threshold = 5, linewidth = 1},
                     numlu.printoptions{})
         assert.same({precision = 2, threshold = 5, linewidth = 1},
                     numlu.printoptions(r))
         assert.same(r, numlu.printoptions(nil))
      end)

   it("checks every value before it sets any", function()
      usage("option 'precision' must be 0..17, got -1", {precision = -1})
      usage("option 'precision' must be 0..17, got 18", {precision = 18})
      usage("option 'precision' must be an integer, got 2.5",
            {precision = 2.5})
      usage("option 'threshold' must be >= 0, got -1",
            {precision = 1, threshold = -1})
      usage("option 'threshold' must be an integer, got inf",
            {threshold = inf})
      usage("option 'linewidth' must be >= 1, got 0",
            {precision = 1, threshold = 1, linewidth = 0})
      usage("option 'linewidth' must be an integer, got string",
            {linewidth = "80"})
      usage("unknown option 'width' (allowed: precision, threshold, "
               .. "linewidth)", {width = 80})
      assert.matches("options table expected, got number",
                     select(2, pcall(numlu.printoptions, 5)), 1, true)
      assert.same(default, numlu.printoptions())
   end)
end)

-- ---- Against a model -----------------------------------------------------

-- The digits after the point without zeros at the end, and the exponent
local function decimalsOf(s)
   local frac = s:match("%.(%d*)") or ""
   return #(frac:gsub("0+$", "")), tonumber(s:match("e(.*)$") or 0)
end

local function sameNumber(a, b, single)
   if single then
      return string.pack("<f", a) == string.pack("<f", b)
   end
   return a == b
end

-- What the format of the numbers in the list is: the format string
local function formatOf(numbers, precision, single)
   local fixed, expo, conv = 0, 0, "f"
   for _, v in ipairs(numbers) do
      if v == v and v ~= inf and v ~= -inf then
         local s
         for d = single and 5 or 14, 16 do       -- the shortest form
            s = ("%." .. d .. "e"):format(v)
            if sameNumber(tonumber(s), v, single) then break end
         end
         local digits, x = decimalsOf(s)
         fixed = math.max(fixed, math.min(math.max(digits - x, 0),
            (decimalsOf(("%." .. precision .. "f"):format(v)))))
         local short, rounded = decimalsOf(
            ("%." .. precision .. "e"):format(v))
         expo = math.max(expo, math.min(digits, short))
         if digits <= precision then rounded = x end
         if x >= 8 or rounded < -precision then
            conv = "e"
         end
      end
   end
   local d = conv == "e" and expo or fixed
   return "%." .. math.max(d, math.min(precision, 1)) .. conv
end

local function numberText(v, fmt)
   if v ~= v then return "nan" end
   if v == inf then return "inf" end
   if v == -inf then return "-inf" end
   return fmt:format(v)
end

-- The places of an axis that are shown; false for the dots
local function places(n, shorten)
   local t = {}
   for i = 1, n do
      if not shorten or n <= 6 or i <= 3 or i > n - 3 then
         t[#t + 1] = i
      elseif i == 4 then
         t[#t + 1] = false
      end
   end
   return t
end

-- The text of A by the rules of the reference
local function model(A, o)
   local shape, dtype = A.shape, A.dtype
   local out = {("numlu.array<%s>(%s)"):format(dtype,
                                               table.concat(shape, ", "))}
   if #A == 0 then return out[1] end
   local matrix = #shape > 1
   local shorten = #A >= o.threshold
   local rows = places(matrix and shape[1] or 1, shorten)
   local ncols = matrix and shape[2] or shape[1]
   local cols = places(ncols, shorten)
   local slices = places(#A // (matrix and shape[1] or 1) // ncols, shorten)
   -- the indices behind the first two of slice s
   local function rest(s)
      local t = {}
      s = s - 1
      for k = 3, #shape do
         t[#t + 1] = s % shape[k] + 1
         s = s // shape[k]
      end
      return t
   end
   local isComplex = dtype:find("complex") ~= nil
   -- all shown elements, then their texts, then the widths
   local elements, numbers = {}, {}
   for _, s in ipairs(slices) do
      elements[s] = s and {}
      for _, i in ipairs(s and rows or {}) do
         elements[s][i] = i and {}
         for _, j in ipairs(i and cols or {}) do
            if j then
               local v = A[j]
               if matrix then v = A(i, j, table.unpack(rest(s))) end
               elements[s][i][j] = v
               if isComplex then
                  numbers[#numbers + 1] = v:real()
                  numbers[#numbers + 1] = v:imag()
               elseif math.type(v) == "float" then
                  numbers[#numbers + 1] = v
               end
            end
         end
      end
   end
   local fmt = formatOf(numbers, o.precision,
                        dtype == "float32" or dtype == "complex64")
   local wl, wr = 0, 0
   local function texts(v)
      if isComplex then
         local im = numberText(v:imag(), fmt)
         return numberText(v:real(), fmt),
            (im:sub(1, 1) == "-" and "" or "+") .. im .. "i"
      elseif math.type(v) == "float" then
         return numberText(v, fmt), ""
      end
      return tostring(v), ""
   end
   for _, slice in pairs(elements) do
      for _, row in pairs(slice or {}) do
         for _, v in pairs(row or {}) do
            local l, r = texts(v)
            wl, wr = math.max(wl, #l), math.max(wr, #r)
         end
      end
   end
   -- the blocks of columns
   local blocks, used, some = {{}}, 0, false
   for _, j in ipairs(cols) do
      local w = 2 + (j and wl + wr or 3)
      if some and used + w > o.linewidth then
         blocks[#blocks + 1], used, some = {}, 0, false
      end
      table.insert(blocks[#blocks], j)
      used, some = used + w, some or j ~= false
   end
   for _, s in ipairs(slices) do
      for _, block in ipairs(s and blocks or {}) do
         if #shape > 2 or #shape == 2 and #blocks > 1 then
            local head = {":", ":"}
            if #blocks > 1 then
               local lo = block[1] or block[2]
               local hi = block[#block] or block[#block - 1]
               head[2] = lo == hi and lo or lo .. ":" .. hi
            end
            table.move(rest(s), 1, 32, 3, head)
            out[#out + 1] = "(" .. table.concat(head, ", ") .. ")"
         end
         for _, i in ipairs(rows) do
            local text = {}
            for _, j in ipairs(i and block or {false}) do
               if j then
                  local l, r = texts(elements[s][i][j])
                  text[#text + 1] = "  " .. (" "):rep(wl - #l) .. l .. r
                     .. (" "):rep(wr - #r)
               else
                  text[#text + 1] = "  ..."
               end
            end
            out[#out + 1] = table.concat(text):gsub(" +$", "")
         end
      end
      if not s then out[#out + 1] = "..." end
   end
   return table.concat(out, "\n")
end

local dtypes = {"bool", "int8", "uint8", "int16", "uint16", "int32",
                "uint32", "int64", "float32", "float64", "complex64",
                "complex128"}

describe("random arrays", function()
   local random = math.random
   setup(function() math.randomseed(20261231) end)

   -- a number whose size and digits are those of the case
   local function number(case)
      local r = random(40)
      if r == 1 then return nan end
      if r == 2 then return random(2) == 1 and inf or -inf end
      if r == 3 then return random(2) == 1 and 0.0 or -0.0 end
      local v = (random() - 0.5) * 10.0 ^ random(case.lo, case.hi)
      if case.digits then
         v = tonumber(("%." .. case.digits .. "g"):format(v))
      end
      return v
   end

   local function element(dtype, case)
      if dtype == "bool" then return random(2) == 1 end
      if dtype:find("complex") then
         return cmplx(number(case), number(case))
      end
      if dtype:find("float") then return number(case) end
      local top = dtype:sub(1, 1) == "u" and 200 or 127
      return random(dtype:sub(1, 1) == "u" and 0 or -128, top)
   end

   it("are shown as the model says", function()
      finally(function() numlu.printoptions(default) end)
      local cut, wrapped, exponent, deep = 0, 0, 0, 0
      for round = 1, 1200 do
         local dtype = dtypes[round % #dtypes + 1]
         local lo = random(-9, 7)
         local case = {lo = lo, hi = math.min(lo + random(0, 5), 11),
                       digits = random(3) > 1 and random(1, 6) or nil}
         local shape = {}
         for k = 1, random(1, 4) do
            shape[k] = random(1, k == 2 and 12 or 9)
         end
         if random(30) == 1 then shape[random(#shape)] = 0 end
         local A = numlu.zeros(shape, {dtype = dtype})
         for k = 1, #A do A[k] = element(dtype, case) end
         -- other layouts than column order
         if A.ndim > 1 and random(2) == 1 then
            local p = {}
            for k = 1, A.ndim do table.insert(p, random(k), k) end
            A = A:permute(p)
         end
         if random(2) == 1 then A = A:flip(random(A.ndim)) end
         if A:size(1) > 2 and random(3) == 1 then
            local s = {{1, A:size(1), 2}}
            for k = 2, A.ndim do s[k] = ":" end
            A = A(table.unpack(s))
         end
         local o = {precision = random(3) == 1 and random(0, 17) or 4,
                    threshold = random(0, 300),
                    linewidth = random(2) == 1 and random(1, 60) or 100}
         numlu.printoptions(o)
         local s = tostring(A)
         assert.equals(model(A, o), s)
         assert.is_nil(s:find(" \n", 1, true) or s:find("[ \n]$"))
         cut = cut + (s:find("...", 1, true) and 1 or 0)
         wrapped = wrapped + (s:find("%(:, %d+:%d+") and 1 or 0)
         exponent = exponent + (s:find("%de[+-]") and 1 or 0)
         deep = deep + (s:find("\n...\n", 1, true) and 1 or 0)
      end
      -- the cases that matter came up often enough
      assert.is_true(cut > 200, cut)
      assert.is_true(wrapped > 100, wrapped)
      assert.is_true(exponent > 100, exponent)
      assert.is_true(deep > 30, deep)
   end)
end)

-- ---- Memory --------------------------------------------------------------

describe("the memory of tostring", function()
   local saved
   before_each(function()
      saved = numlu.gcoptions()
      collectgarbage()
      collectgarbage()
   end)
   after_each(function() numlu.gcoptions(saved) end)

   it("takes no buffer and leaves no reference", function()
      collectgarbage("stop")
      finally(function() collectgarbage("restart") end)
      local A = numlu.ones(40, 40)
      local s = numlu.memstats()
      assert.is_true(#tostring(A) > 100)
      local t = numlu.memstats()
      assert.equals(s.live_buffers, t.live_buffers)
      assert.equals(s.since_gc + 128, t.since_gc)     -- its view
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

   it("sees the release by the threshold GC before the call", function()
      local A = numlu.ones(2)
      numlu.gcoptions{threshold = 0, factor = 0}
      arm(A, {})
      assert.equals("numlu.array (released)", tostring(A))
   end)

   -- Every try leaves garbage whose finalizers release the array that is
   -- being printed; the random garbage puts the steps of the collector, in
   -- which they run, at any place of the call
   it("may lose its array while the text is made: the text is complete",
      function()
         local current, ran
         local function trap()
            setmetatable({}, {__gc = function()
               if current then
                  ran = true
                  free(current)
               end
            end})
         end
         numlu.printoptions{threshold = maxint}
         numlu.gcoptions{threshold = 1 << 40, cap = 1 << 40}
         local mode = collectgarbage("incremental")
         local old = {}
         for name, v in pairs{pause = 0, stepmul = 100, stepsize = 4096} do
            old[name] = collectgarbage("param", name, v)
         end
         collectgarbage()         -- makes the parameters take effect
         finally(function()
            current = nil
            numlu.printoptions(default)
            for name, v in pairs(old) do
               collectgarbage("param", name, v)
            end
            collectgarbage(mode)
         end)
         local buffers = numlu.memstats().live_buffers
         local want = tostring(numlu.full(2000, 7, {dtype = "int64"}))
         local inside, tries = 0, 0
         while inside < 100 and tries < 20000 do
            tries = tries + 1
            local A = numlu.full(2000, 7, {dtype = "int64"})
            for _ = 1, 20 do trap() end
            for _ = 1, math.random(0, 100) do local _ = {} end
            current, ran = A, false
            local ok, s = pcall(tostring, A)
            current = nil
            if not ok then                       -- while the view was made
               assert.equals("the array " .. released, s)
            elseif s ~= "numlu.array (released)" then
               assert.is_true(want == s)         -- long: no message
               inside = inside + (ran and 1 or 0)
            end
            free(A)
         end
         assert.equals(100, inside)
         assert.equals(buffers, numlu.memstats().live_buffers)
      end)
end)
