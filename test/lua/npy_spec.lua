-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- npy_spec.lua - the reader test/lua/npy.lua with the files of
-- test/data/npy, which test/data/gen_reference.py writes with NumPy, and
-- with damaged files made here (task test-lua, design #249). The values
-- below are those of EDGE_VALUES and grid() in gen_reference.py.

local npy = require "npy"
local lcomplex = require "lcomplex"

local here = debug.getinfo(1, "S").source:sub(2):match("^(.*)[/\\]")
local dataDir = here .. "/../data/npy/"

local inf, nan = math.huge, 0 / 0
local cmplx = lcomplex.cmplx

-- a Lua number rounded to float32
local function f32(x)
   return (string.unpack("<f", string.pack("<f", x)))
end

local edgeValues = {
   bool = {true, false, true, true},
   int8 = {-128, -1, 0, 1, 127},
   uint8 = {0, 1, 128, 255},
   int16 = {-32768, -1, 0, 1, 32767},
   uint16 = {0, 1, 32768, 65535},
   int32 = {-(1 << 31), -1, 0, 1, (1 << 31) - 1},
   uint32 = {0, 1, 1 << 31, (1 << 32) - 1},
   int64 = {math.mininteger, -1, 0, 1, math.maxinteger},
   float32 = {0.0, -0.0, 1.5, -2.25, f32(0.1), inf, -inf, nan, 2.0^-149,
              (2 - 2.0^-23) * 2.0^127},
   float64 = {0.0, -0.0, 1.5, -2.25, 0.1, inf, -inf, nan, 2.0^-1074,
              1.7976931348623157e308},
   complex64 = {cmplx(1.5, -2.25), cmplx(-0.0, inf), cmplx(nan, 0.5)},
   complex128 = {cmplx(1.5, -2.25), cmplx(-0.0, inf), cmplx(nan, 0.1),
                 cmplx(0.0, -0.0)},
}

-- the same value: bits of floats (NaN by kind, -0.0), integer subtype,
-- both parts of complex values
local function bitsOf(v)
   if getmetatable(v) == lcomplex then
      return "complex " .. bitsOf(v:real()) .. " " .. bitsOf(v:imag())
   elseif math.type(v) == "float" then
      if v ~= v then
         return "float nan"
      end
      return ("float %q"):format(v) .. (1 / v < 0 and " (-)" or "")
   end
   return math.type(v) and ("integer " .. v) or tostring(v)
end

local function assertElements(want, t, what)
   assert.equals(#want, t.n, what .. ": number of elements")
   for k = 1, #want do
      assert.equals(bitsOf(want[k]), bitsOf(t[k]),
                    what .. ": element " .. k)
   end
end

local function read(name)
   local t, err = npy.read(dataDir .. name)
   assert.is_table(t, err)
   return t
end

local function refused(name, text)
   local t, err = npy.read(dataDir .. name)
   assert.is_nil(t)
   assert.matches(text, err, 1, true)
   assert.matches(name, err, 1, true)
end

describe("npy.read", function()
   it("reads every dtype in both byte orders", function()
      for dtype, want in pairs(edgeValues) do
         for _, order in ipairs({"le", "be"}) do
            local name = dtype .. "_" .. order .. ".npy"
            local f = io.open(dataDir .. name, "rb")
            if f then
               f:close()
               local t = read(name)
               assert.equals(dtype, t.dtype, name)
               assert.same({#want}, t.shape, name)
               assertElements(want, t, name)
            else
               -- one-byte types have no big-endian file
               assert.is_true(dtype == "bool" or dtype == "int8"
                                 or dtype == "uint8", name)
            end
         end
      end
   end)

   it("reads uint64 as int64 up to 2^63 - 1", function()
      for _, order in ipairs({"le", "be"}) do
         local t = read("uint64_" .. order .. ".npy")
         assert.equals("int64", t.dtype)
         assertElements({0, 1, math.maxinteger}, t, order)
      end
      refused("uint64_big.npy",
              "element 2 of the uint64 file is above 2^63 - 1")
   end)

   it("gives the elements in column order", function()
      local want = {}
      for c = 1, 4 do
         for b = 1, 3 do
            for a = 1, 2 do
               want[#want + 1] = 100.0 * a + 10 * b + c
            end
         end
      end
      for _, name in ipairs({"float64_c_2x3x4.npy",
                             "float64_f_2x3x4.npy"}) do
         local t = read(name)
         assert.equals("float64", t.dtype)
         assert.same({2, 3, 4}, t.shape)
         assertElements(want, t, name)
      end
      local t = read("int16_f_2x3.npy")
      assert.equals("int16", t.dtype)
      assert.same({2, 3}, t.shape)
      assertElements({11, 21, 12, 22, 13, 23}, t, "int16_f_2x3.npy")
      t = read("complex128_c_3x2_be.npy")
      assert.equals("complex128", t.dtype)
      assert.same({3, 2}, t.shape)
      assertElements({cmplx(1, 1), cmplx(2, 1), cmplx(3, 1), cmplx(1, 2),
                      cmplx(2, 2), cmplx(3, 2)}, t,
                     "complex128_c_3x2_be.npy")
   end)

   it("reads 0-D and empty files", function()
      local t = read("float64_0d.npy")
      assert.same({}, t.shape)
      assertElements({2.5}, t, "float64_0d.npy")
      t = read("float64_0x3.npy")
      assert.same({0, 3}, t.shape)
      assert.equals(0, t.n)
   end)

   it("reads the format versions 2.0 and 3.0", function()
      for _, name in ipairs({"float64_v2.npy", "float64_v3.npy"}) do
         assertElements({1.0, 2.0}, read(name), name)
      end
   end)

   it("refuses float16, structured and string dtypes", function()
      refused("float16.npy", "float16 ('<f2') is not supported")
      refused("structured.npy", "a structured dtype")
      refused("unicode.npy", "the dtype '<U3' is not supported")
   end)

   it("gives the message of io.open for a missing file", function()
      local t, err = npy.read(dataDir .. "missing.npy")
      assert.is_nil(t)
      assert.matches("missing.npy", err, 1, true)
   end)
end)

describe("npy.decode of damaged files", function()
   -- a file of format version <major>.<minor> with the header text and
   -- the data
   local function file(header, data, major, minor)
      major = major or 1
      local len = major == 1 and string.pack("<I2", #header)
         or string.pack("<I4", #header)
      return "\x93NUMPY" .. string.char(major, minor or 0) .. len
         .. header .. (data or "")
   end
   local function header(descr, fortran, shape)
      return ("{'descr': '%s', 'fortran_order': %s, 'shape': %s, }\n")
         :format(descr, fortran, shape)
   end
   local two = string.pack("<dd", 1.5, -2.5)
   local good = header("<f8", "False", "(2,)")

   local function damaged(s, text)
      local t, err = npy.decode(s, "x.npy")
      assert.is_nil(t, text)
      assert.matches("x.npy: " .. text, err, 1, true)
   end

   it("reads the file the cases start from", function()
      local t = assert(npy.decode(file(good, two), "x.npy"))
      assertElements({1.5, -2.5}, t, "good")
      -- Python 2 wrote lengths with an L; blanks anywhere
      t = assert(npy.decode(file("{ \"shape\" : ( 2L , ) ,'descr':'<f8',"
                                    .. "'fortran_order':True}", two)))
      assertElements({1.5, -2.5}, t, "Python 2")
   end)

   it("refuses a wrong preamble", function()
      damaged("\x93NUMPZ" .. file(good, two):sub(7), "not a .npy file")
      damaged(file(good, two):sub(1, 9), "the file ends inside the preamble")
      damaged(file(good, two, 4), "format version 4.0 is not supported")
      damaged(file(good, two, 1, 1), "format version 1.1 is not supported")
      damaged(file(good, two):sub(1, 30), "the file ends inside the header")
      damaged(file(good:gsub("descr", "d\200scr"), two),
              "a byte above 127 in the header of format version 1.0")
   end)

   it("refuses a wrong header", function()
      damaged(file("['descr']", two), "'{' expected")
      damaged(file("{'descr': '<f8', 'fortran_order': False, "
                      .. "'shape': (2,), 'x': 1}", two),
              "a value expected")
      damaged(file("{'descr': '<f8', 'fortran_order': False, "
                      .. "'shape': (2,), 'x': True}", two),
              "an unknown key 'x' in the header")
      damaged(file("{'descr': '<f8', 'shape': (2,)}", two),
              "no Boolean 'fortran_order' in the header")
      damaged(file("{'descr': '<f8', 'descr': '<f8', 'fortran_order': "
                      .. "False, 'shape': (2,)}", two),
              "the key 'descr' twice in the header")
      damaged(file(good .. "x", two), "text after the dict in the header")
      damaged(file(header("<f8", "False", "(2, -1)"), two),
              "a length expected")
      damaged(file(header("<f8", "False", "(2 3)"), two),
              "',' or ')' expected")
      damaged(file(header("<f8", "False", "(99999999999999999999,)"), two),
              "a length beyond the integers")
      damaged(file("{'descr': '<f8 , 'fortran_order': False}", two),
              "',' or '}' expected")
   end)

   it("refuses dtypes without a byte order or unknown ones", function()
      damaged(file(header("=f8", "False", "(2,)"), two),
              "the dtype '=f8' has no byte order")
      damaged(file(header("|f8", "False", "(2,)"), two),
              "the dtype '|f8' has no byte order")
      damaged(file(header("<f16", "False", "(2,)"), two),
              "the dtype '<f16' is not supported")
      damaged(file(header("|O", "False", "(2,)"), two),
              "the dtype '|O' is not supported")
   end)

   it("refuses data that do not match the shape", function()
      damaged(file(good, two:sub(1, 15)),
              "the data have 15 bytes, the shape needs 16")
      damaged(file(good, two .. "\0"),
              "the data have 17 bytes, the shape needs 16")
      damaged(file(header("<f8", "False", "(4294967296, 4294967296)"),
                   two),
              "the shape needs more bytes than a Lua integer counts")
      damaged(file(header("<f8", "False", "(1024, 1024, 1024)"), two),
              "the data have 16 bytes, the shape needs 8589934592")
   end)

   it("reads a bool byte other than 0 as true", function()
      local t = assert(npy.decode(file(header("|b1", "False", "(3,)"),
                                       "\0\1\255")))
      assertElements({false, true, true}, t, "bool bytes")
   end)
end)
