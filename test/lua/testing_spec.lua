-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- testing_spec.lua - the skeleton of numlu.testing (task test-lua, API
-- catalog section 17, design #87, #249): where it is loaded from, what
-- require returns, the registered assertions, their argument and option
-- checks. The comparisons follow with api-compare.

local nlspec = require "nlspec"
local numlu = require "numlu"
local testing = require "numlu.testing"

local here = debug.getinfo(1, "S").source:sub(2)

-- a userdata with numlu's metatable, until api-create makes arrays: a
-- closed file whose own metatable is replaced
local function fakeArray()
   local f = assert(io.open(here, "r"))
   f:close()
   debug.setmetatable(f, rawget(numlu, "__array_mt"))
   return f
end

-- f() must raise an error with the text, at the position of the call in
-- this file
local function usage(text, f)
   local ok, msg = pcall(f)
   assert.is_false(ok, "expected an error")
   msg = tostring(msg)
   assert.matches("^[^\n]*testing_spec%.lua:%d+: numlu%.testing: ", msg)
   assert.matches(text, msg, 1, true)
end

describe("require 'numlu.testing'", function()
   it("loads the file under test and returns luassert", function()
      assert.equals(nlspec.testingFile,
                    package.searchpath("numlu.testing", package.path))
      assert.equals(require "luassert", testing)
      assert.equals(testing, package.loaded["numlu.testing"])
      -- not a field of numlu (#87, #159)
      assert.is_nil(rawget(numlu, "testing"))
   end)

   it("registers array_equal and allclose with luassert", function()
      assert.is_not_nil(assert.array_equal)
      assert.is_not_nil(assert.allclose)
      assert.is_not_nil(testing.is_not.array_equal)
   end)
end)

describe("assert.array_equal", function()
   it("needs two arrays", function()
      usage("assert.array_equal: argument 1 (expected) must be a numlu "
               .. "array, got number",
            function() assert.array_equal(1, fakeArray()) end)
      usage("assert.array_equal: argument 2 (actual) must be a numlu "
               .. "array, got table",
            function() assert.array_equal(fakeArray(), {}) end)
      usage("assert.array_equal: argument 2 (actual) must be a numlu "
               .. "array, got nil",
            function() assert.array_equal(fakeArray()) end)
      usage("assert.array_equal: argument 1 (expected) must be a numlu "
               .. "array, got FILE*",
            function() assert.array_equal(io.stdout, fakeArray()) end)
      usage("argument 1 (expected) must be a numlu array",
            function() assert.is_not.array_equal(1, 2) end)
   end)

   it("compares arrays only from api-compare on", function()
      usage("assert.array_equal: comparing arrays comes with numlu.equal "
               .. "(task api-compare)",
            function() assert.array_equal(fakeArray(), fakeArray()) end)
   end)
end)

describe("assert.allclose", function()
   it("needs two arrays", function()
      usage("assert.allclose: argument 1 (expected) must be a numlu "
               .. "array, got string",
            function() assert.allclose("x", fakeArray()) end)
      usage("assert.allclose: argument 2 (actual) must be a numlu array, "
               .. "got boolean",
            function() assert.allclose(fakeArray(), true) end)
   end)

   it("checks the options rtol and atol", function()
      local a, b = fakeArray(), fakeArray()
      usage("assert.allclose: argument 3 must be an options table, got "
               .. "number", function() assert.allclose(a, b, 1e-9) end)
      usage("assert.allclose: argument 3 must be an options table, got "
               .. "a numlu array",
            function() assert.allclose(a, b, fakeArray()) end)
      usage("assert.allclose: unknown option 'rtl' (known: atol, rtol)",
            function() assert.allclose(a, b, {rtl = 1e-9}) end)
      usage("assert.allclose: unknown option key of type number",
            function() assert.allclose(a, b, {1e-9}) end)
      for _, bad in ipairs({-1, math.huge, 0 / 0, "1e-9", true}) do
         usage("must be a finite number >= 0, got " .. tostring(bad),
               function() assert.allclose(a, b, {atol = bad}) end)
      end
   end)

   it("compares arrays only from api-compare on", function()
      local a, b = fakeArray(), fakeArray()
      for _, opts in ipairs({false, {}, {rtol = 0, atol = 1e-12}}) do
         usage("assert.allclose: comparing arrays comes with "
                  .. "numlu.allclose (task api-compare)",
               function() assert.allclose(a, b, opts or nil) end)
      end
   end)
end)
