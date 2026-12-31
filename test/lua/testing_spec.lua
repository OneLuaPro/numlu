-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- testing_spec.lua - numlu.testing (tasks test-lua and api-compare, API
-- catalog section 17, design #87, #249, #260): where it is loaded from,
-- what require returns, the registered assertions, their argument and
-- option checks, the comparisons and the messages of failed assertions.

local nlspec = require "nlspec"
local numlu = require "numlu"
local testing = require "numlu.testing"

local nan, inf = numlu.nan, math.huge

-- an array to pass where the assertions take one
local function anArray()
   return numlu.zeros(2)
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

-- the assertion in f() must fail at the position of the call in this file
-- with a message that begins with first and contains text
local function fails(first, text, f)
   local ok, msg = pcall(f)
   assert.is_false(ok, "expected a failure")
   msg = tostring(msg)
   local rest = msg:match("^[^\n]*testing_spec%.lua:%d+: (.*)$")
   assert.is_not_nil(rest, msg)
   assert.equals(first, rest:match("^[^\n]*"))
   assert.matches(text, rest, 1, true)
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
            function() assert.array_equal(1, anArray()) end)
      usage("assert.array_equal: argument 2 (actual) must be a numlu "
               .. "array, got table",
            function() assert.array_equal(anArray(), {}) end)
      usage("assert.array_equal: argument 2 (actual) must be a numlu "
               .. "array, got nil",
            function() assert.array_equal(anArray()) end)
      usage("assert.array_equal: argument 1 (expected) must be a numlu "
               .. "array, got FILE*",
            function() assert.array_equal(io.stdout, anArray()) end)
      usage("argument 1 (expected) must be a numlu array",
            function() assert.is_not.array_equal(1, 2) end)
   end)

   it("compares shape and elements, NaN with NaN", function()
      local A = numlu.array{{1, nan, 3}, {4, 5, inf}}
      assert.array_equal(A, A)
      assert.array_equal(A, numlu.array{{1, -nan, 3}, {4, 5, inf}})
      assert.array_equal(numlu.zeros(0, 3), numlu.zeros(0, 3))
      -- a dtype that the promotion table combines need not be the same
      assert.array_equal(numlu.ones(2), numlu.ones(2, {dtype = "int64"}))
      assert.is_not.array_equal(A, numlu.zeros(2, 3))
      assert.is_not.array_equal(numlu.zeros(0, 3), numlu.zeros(3, 0))
      assert.is_not.array_equal(numlu.ones(2), numlu.ones(2, 1))
   end)

   it("names the elements that differ", function()
      local A = numlu.array{{1, nan, 3}, {4, 5, 6}}
      local B = numlu.array{{1, nan, 3}, {4, 5.5, 7}}
      fails("2 of 6 elements differ, first (2, 2): expected 5.0, got 5.5",
            "Expected the arrays to be equal.",
            function() assert.array_equal(A, B) end)
      fails("1 of 2 elements differ, first (1): expected nan, got 1.0",
            "Expected the arrays to be equal.",
            function()
               assert.array_equal(numlu.array{nan, 2}, numlu.array{1, 2})
            end)
      local C = numlu.zeros(2, 3, 4)
      C[2 + 1 * 2 + 3 * 6] = 1                   -- C(2, 2, 4)
      fails("1 of 24 elements differ, first (2, 2, 4): expected 0.0, "
               .. "got 1.0", "Expected the arrays to be equal.",
            function() assert.array_equal(numlu.zeros(2, 3, 4), C) end)
      -- as numlu.equal compares, not Lua: 2^53 + 1 is 2^53 in float64
      local big = numlu.array({(1 << 53) + 1, 2}, {dtype = "int64"})
      fails("1 of 2 elements differ, first (2): expected 2, got 3.0",
            "Expected the arrays to be equal.",
            function()
               assert.array_equal(big, numlu.array{1 << 53, 3})
            end)
   end)

   it("names the shapes that differ, whatever the dtypes are", function()
      fails("the shapes differ: expected 2x3, got 6",
            "Expected the arrays to be equal.",
            function()
               assert.array_equal(numlu.zeros(2, 3),
                                  numlu.zeros(6, {dtype = "int8"}))
            end)
   end)

   it("shows the actual array as passed in", function()
      local A, B = numlu.zeros(1), numlu.ones(1)
      local _, msg = pcall(function() assert.array_equal(A, B) end)
      -- as tostring(A) shows them (api-print, #265)
      assert.matches("Passed in:\n[^\n]*numlu.array<float64>%(1%)\n  1.0"
                        .. "[^\n]*\nExpected:\n[^\n]*"
                        .. "numlu.array<float64>%(1%)\n  0.0", msg)
      fails("Expected the arrays to differ.", "Did not expect:",
            function() assert.is_not.array_equal(A, A) end)
   end)

   it("raises for dtypes that numlu does not combine and for a released "
         .. "array", function()
      local I = numlu.ones(2, {dtype = "int16"})
      local text = "dtypes float64 and int16 cannot be combined: a storage "
         .. "type meets only its own dtype; convert int16 with "
         .. 'A:astype("float64")'
      usage("numlu.testing: assert.array_equal: " .. text,
            function() assert.array_equal(anArray(), I) end)
      usage("numlu.testing: assert.array_equal: " .. text,
            function() assert.is_not.array_equal(anArray(), I) end)
      local R = numlu.ones(2)
      R:free()
      usage("numlu.testing: assert.array_equal: the array has been released",
            function() assert.array_equal(anArray(), R) end)
   end)
end)

describe("assert.allclose", function()
   it("needs two arrays", function()
      usage("assert.allclose: argument 1 (expected) must be a numlu "
               .. "array, got string",
            function() assert.allclose("x", anArray()) end)
      usage("assert.allclose: argument 2 (actual) must be a numlu array, "
               .. "got boolean",
            function() assert.allclose(anArray(), true) end)
   end)

   it("checks the options rtol and atol", function()
      local a, b = anArray(), anArray()
      usage("assert.allclose: argument 3 must be an options table, got "
               .. "number", function() assert.allclose(a, b, 1e-9) end)
      usage("assert.allclose: argument 3 must be an options table, got "
               .. "a numlu array",
            function() assert.allclose(a, b, anArray()) end)
      usage("assert.allclose: unknown option 'rtl' (known: atol, rtol)",
            function() assert.allclose(a, b, {rtl = 1e-9}) end)
      usage("assert.allclose: unknown option key of type number",
            function() assert.allclose(a, b, {1e-9}) end)
      for _, bad in ipairs({-1, math.huge, 0 / 0, "1e-9", true}) do
         usage("must be a finite number >= 0, got " .. tostring(bad),
               function() assert.allclose(a, b, {atol = bad}) end)
      end
   end)

   it("compares with the tolerance relative to expected", function()
      local expected, actual = numlu.array{10, 1}, numlu.array{9, 1}
      assert.allclose(expected, actual, {rtol = 0.1})
      assert.is_not.allclose(actual, expected, {rtol = 0.1})
      assert.allclose(actual, expected, {atol = 1})
      -- the defaults: rtol = 1e-7, atol = 0
      assert.allclose(numlu.ones(2), numlu.full(2, 1 + 0.9e-7))
      assert.is_not.allclose(numlu.ones(2), numlu.full(2, 1 + 1.1e-7))
      assert.is_not.allclose(numlu.zeros(2), numlu.full(2, 1e-300))
      assert.allclose(numlu.ones(2), numlu.full(2, 1 + 0.9e-7), {})
   end)

   it("takes Inf in expected, and NaN as equal", function()
      local A = numlu.array{1, inf, -inf, nan}
      assert.allclose(A, A)
      assert.allclose(A, numlu.array{1 + 1e-9, inf, -inf, nan})
      assert.is_not.allclose(numlu.array{inf}, numlu.array{1e308})
      assert.is_not.allclose(numlu.array{inf}, numlu.array{-inf})
      assert.is_not.allclose(numlu.array{nan}, numlu.array{1})
   end)

   it("needs the same shape, unlike numlu.allclose", function()
      assert.is_true(numlu.ones(1, 3):allclose(numlu.ones(2, 3)))
      fails("the shapes differ: expected 1x3, got 2x3",
            "Expected the arrays to be close.",
            function()
               assert.allclose(numlu.ones(1, 3), numlu.ones(2, 3))
            end)
      assert.is_not.allclose(numlu.ones(3), numlu.ones(3, 1))
   end)

   it("names the elements that are not close", function()
      local A = numlu.array{{1, 2}, {3, 4}}
      local B = numlu.array{{1.01, 2}, {3.2, 5}}
      fails("2 of 4 elements differ, first (2, 1): expected 3.0, got 3.2",
            "Expected the arrays to be close.",
            function() assert.allclose(A, B, {atol = 0.1}) end)
      fails("Expected the arrays not to be close.", "Did not expect:",
            function() assert.is_not.allclose(A, B, {atol = 1}) end)
   end)

   it("raises for dtypes that numlu does not combine", function()
      usage("numlu.testing: assert.allclose: dtypes int16 and float64 "
               .. "cannot be combined",
            function()
               assert.allclose(anArray(), numlu.ones(2, {dtype = "int16"}))
            end)
   end)
end)
