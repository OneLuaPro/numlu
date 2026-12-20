-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- npy.lua - a reader of NumPy's .npy files in plain Lua, so that the
-- tests can load the reference data of test/data before numlu.io exists,
-- and afterwards as a check of io.load that shares no code with it (task
-- test-lua; design sections 11 and 15, #151, #249).
--
--   local npy = require "npy"
--   local t, err = npy.read(name)          -- a file
--   local t, err = npy.decode(s [, name])  -- the content of a file
--
-- t.dtype is the numlu dtype name, t.shape a table of the lengths ({}
-- for a 0-D file, which has one element), t.n the number of elements,
-- and t[1] ... t[t.n] the elements in column order, as numlu's A[k]
-- gives them, whatever the order in the file: bool as Booleans, the
-- integer types as Lua integers, float32 and float64 as Lua floats,
-- complex64 and complex128 as lcomplex values made with cmplx (loaded
-- only for a complex file). The rules are those of io.load (design
-- section 11): format versions 1 to 3, both byte orders, C and Fortran
-- order; uint64 becomes int64 with a range check; float16, structured
-- and all other types are refused. Anything the file content gets wrong
-- gives nil and a message that starts with the name; a file whose size
-- does not match its header too, also when it is longer.

local npy = {}

-- descr without the byte order -> numlu dtype, string.unpack format,
-- size in bytes
local types = {
   b1 = {"bool", "B", 1},
   i1 = {"int8", "i1", 1},
   u1 = {"uint8", "I1", 1},
   i2 = {"int16", "i2", 2},
   u2 = {"uint16", "I2", 2},
   i4 = {"int32", "i4", 4},
   u4 = {"uint32", "I4", 4},
   i8 = {"int64", "i8", 8},
   u8 = {"int64", "i8", 8}, -- with a range check below
   f4 = {"float32", "f", 4},
   f8 = {"float64", "d", 8},
   c8 = {"complex64", "f", 8},
   c16 = {"complex128", "d", 16},
}

-- ---------------------------------------------------------------------
-- The header: a Python dict literal with the keys descr, fortran_order
-- and shape, e.g. {'descr': '<f8', 'fortran_order': False,
-- 'shape': (3, 4), }

-- parseHeader(text) -> dict or nil, message
local function parseHeader(text)
   local pos = 1
   local function skip()
      pos = text:find("[^ \t\r\n]", pos) or #text + 1
   end
   local function expect(c)
      skip()
      if text:sub(pos, pos) ~= c then
         error(("'%s' expected at byte %d of the header"):format(c, pos), 0)
      end
      pos = pos + 1
   end
   local function str()
      skip()
      local q = text:sub(pos, pos)
      if q ~= "'" and q ~= '"' then
         error(("a string expected at byte %d of the header"):format(pos),
               0)
      end
      local e = text:find(q, pos + 1, true)
      if not e then
         error("an unterminated string in the header", 0)
      end
      local s = text:sub(pos + 1, e - 1)
      pos = e + 1
      return s
   end
   local function value()
      skip()
      local c = text:sub(pos, pos)
      if c == "'" or c == '"' then
         return str()
      elseif text:find("^True", pos) then
         pos = pos + 4
         return true
      elseif text:find("^False", pos) then
         pos = pos + 5
         return false
      elseif c == "(" then
         pos = pos + 1
         local t = {}
         skip()
         while text:sub(pos, pos) ~= ")" do
            -- Python 2 wrote long integers with an L
            local digits, e = text:match("^(%d+)L?()", pos)
            if not digits then
               error(("a length expected at byte %d of the header")
                        :format(pos), 0)
            end
            local n = math.tointeger(tonumber(digits))
            if not n then
               error("a length beyond the integers: " .. digits, 0)
            end
            t[#t + 1] = n
            pos = e
            skip()
            if text:sub(pos, pos) == "," then
               pos = pos + 1
               skip()
            elseif text:sub(pos, pos) ~= ")" then
               error(("',' or ')' expected at byte %d of the header")
                        :format(pos), 0)
            end
         end
         pos = pos + 1
         return t
      elseif c == "[" then
         error("a structured dtype (a list in 'descr') is not supported",
               0)
      end
      error(("a value expected at byte %d of the header"):format(pos), 0)
   end

   local ok, dict = pcall(function()
         local d = {}
         expect("{")
         skip()
         while text:sub(pos, pos) ~= "}" do
            local k = str()
            if d[k] ~= nil then
               error("the key '" .. k .. "' twice in the header", 0)
            end
            expect(":")
            d[k] = value()
            skip()
            if text:sub(pos, pos) == "," then
               pos = pos + 1
               skip()
            elseif text:sub(pos, pos) ~= "}" then
               error(("',' or '}' expected at byte %d of the header")
                        :format(pos), 0)
            end
         end
         pos = pos + 1
         skip()
         if pos <= #text then
            error("text after the dict in the header", 0)
         end
         return d
   end)
   if not ok then
      return nil, dict
   end
   for k in pairs(dict) do
      if k ~= "descr" and k ~= "fortran_order" and k ~= "shape" then
         return nil, "an unknown key '" .. k .. "' in the header"
      end
   end
   if type(dict.descr) ~= "string" then
      return nil, "no string 'descr' in the header"
   end
   if type(dict.fortran_order) ~= "boolean" then
      return nil, "no Boolean 'fortran_order' in the header"
   end
   if type(dict.shape) ~= "table" then
      return nil, "no tuple 'shape' in the header"
   end
   return dict
end

-- ---------------------------------------------------------------------
-- The elements

-- the column-order positions of the elements in file order
local function filePositions(shape, fortran, n)
   local pos = {}
   if fortran or #shape <= 1 then
      for k = 1, n do
         pos[k] = k
      end
      return pos
   end
   -- C order: the last axis runs fastest in the file; colStride[a] is
   -- the step of axis a in column order
   local ndim = #shape
   local colStride, idx = {}, {}
   colStride[1] = 1
   for a = 2, ndim do
      colStride[a] = colStride[a - 1] * shape[a - 1]
   end
   for a = 1, ndim do
      idx[a] = 0
   end
   local col = 1
   for k = 1, n do
      pos[k] = col
      -- next index, last axis first
      for a = ndim, 1, -1 do
         idx[a] = idx[a] + 1
         col = col + colStride[a]
         if idx[a] < shape[a] then
            break
         end
         col = col - idx[a] * colStride[a]
         idx[a] = 0
      end
   end
   return pos
end

function npy.decode(s, name)
   name = name or "npy"
   local function fail(msg)
      return nil, name .. ": " .. msg
   end
   if s:sub(1, 6) ~= "\x93NUMPY" then
      return fail("not a .npy file (no magic string \\x93NUMPY)")
   end
   if #s < 10 then
      return fail("the file ends inside the preamble")
   end
   local major, minor = s:byte(7, 8)
   local hlen, dataStart
   if major == 1 then
      hlen = string.unpack("<I2", s, 9)
      dataStart = 11 + hlen
   elseif major == 2 or major == 3 then
      if #s < 12 then
         return fail("the file ends inside the preamble")
      end
      hlen = string.unpack("<I4", s, 9)
      dataStart = 13 + hlen
   else
      return fail(("format version %d.%d is not supported (1.0, 2.0 and "
                      .. "3.0 are)"):format(major, minor))
   end
   if minor ~= 0 then
      return fail(("format version %d.%d is not supported (1.0, 2.0 and "
                      .. "3.0 are)"):format(major, minor))
   end
   if #s < dataStart - 1 then
      return fail("the file ends inside the header")
   end
   local header = s:sub(dataStart - hlen, dataStart - 1)
   if major < 3 and header:find("[\128-\255]") then
      return fail("a byte above 127 in the header of format version "
                     .. major .. ".0")
   end
   local dict, err = parseHeader(header)
   if not dict then
      return fail(err)
   end

   local order, code = dict.descr:match("^([<>|=])(%a%d+)$")
   if not order then
      return fail("the dtype '" .. dict.descr .. "' is not supported")
   end
   local ty = types[code]
   if not ty then
      if code == "f2" then
         return fail("float16 ('" .. dict.descr .. "') is not supported")
      end
      return fail("the dtype '" .. dict.descr .. "' is not supported")
   end
   local dtype, fmt, size = ty[1], ty[2], ty[3]
   if order == "=" or (order == "|" and size ~= 1) then
      return fail("the dtype '" .. dict.descr .. "' has no byte order")
   end
   local endian = order == ">" and ">" or "<"

   -- the number of elements, checked against the data before anything
   -- is read
   local dataLen = #s - dataStart + 1
   local shape, n = {}, 1
   for a, len in ipairs(dict.shape) do
      shape[a] = len
   end
   for _, len in ipairs(shape) do
      if len == 0 then
         n = 0
         break
      end
   end
   if n ~= 0 then
      for _, len in ipairs(shape) do
         if n > math.maxinteger // size // len then
            return fail("the shape needs more bytes than a Lua integer "
                           .. "counts")
         end
         n = n * len
      end
   end
   if n * size ~= dataLen then
      return fail(("the data have %d bytes, the shape needs %d")
                     :format(dataLen, n * size))
   end

   local t = {dtype = dtype, shape = shape, n = n}
   local pos = filePositions(shape, dict.fortran_order, n)
   local p = dataStart
   if dtype == "complex64" or dtype == "complex128" then
      local cmplx = require("lcomplex").cmplx
      local f = endian .. fmt .. fmt
      for k = 1, n do
         local re, im
         re, im, p = string.unpack(f, s, p)
         t[pos[k]] = cmplx(re, im)
      end
   elseif dtype == "bool" then
      for k = 1, n do
         -- a byte other than 0 counts as true, as in numlu (section 7)
         t[pos[k]] = s:byte(p) ~= 0
         p = p + 1
      end
   else
      local f = endian .. fmt
      for k = 1, n do
         local v
         v, p = string.unpack(f, s, p)
         if code == "u8" and v < 0 then
            -- string.unpack gives the bits of an uint64 above 2^63 - 1
            -- as a negative integer
            return fail(("element %d of the uint64 file is above "
                            .. "2^63 - 1, the largest int64"):format(k))
         end
         t[pos[k]] = v
      end
   end
   return t
end

function npy.read(name)
   local f, err = io.open(name, "rb")
   if not f then
      return nil, err
   end
   local s = f:read("a")
   f:close()
   return npy.decode(s, name)
end

return npy
