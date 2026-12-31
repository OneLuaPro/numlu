-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

--- luassert extensions for tests of code that uses numlu (API catalog,
-- section 17; design #87, #249). The only Lua file numlu ships, installed
-- as share/lua/5.5/numlu/testing.lua and loaded only through
-- require "numlu.testing", which registers the assertions with luassert
-- (busted's assert) and returns luassert:
--
--   require "numlu.testing"
--   assert.array_equal(expected, actual)
--   assert.allclose(expected, actual, {rtol = 1e-7, atol = 0})
--
-- Both need the same shape; NaN counts as equal, as in numpy.testing.
-- array_equal compares with numlu.equal, allclose with numlu.allclose,
-- both with {equal_nan = true}; the tolerance of allclose is relative to
-- the expected array. A failed assertion names the shapes, or how many
-- elements differ and the first of them (#260). Two dtypes that numlu
-- does not combine (int16 with float64) are a wrong use of the
-- assertion, an error at the position of the test.
-- @module numlu.testing

local numlu = require "numlu"
local luassert = require "luassert"
local say = require "say"

local isarray = numlu.isarray

-- the defaults of numpy.testing.assert_allclose
local allcloseDefaults = {rtol = 1e-7, atol = 0}

-- A usage error of an assertion: the message names the assertion, and
-- the position is that of the test that called it. luassert passes the
-- level of that call as seen from its own caller of the assertion; every
-- function below takes the level as seen from itself and adds 1 for each
-- function it calls.
local function usage(name, level, fmt, ...)
   error(("numlu.testing: assert.%s: " .. fmt):format(name, ...), level)
end

local function checkArray(name, level, v, i, what)
   if not isarray(v) then
      local got = type(v)
      if got == "userdata" or got == "table" then
         local mt = getmetatable(v)
         got = type(mt) == "table" and type(mt.__name) == "string"
            and mt.__name or got
      end
      usage(name, level + 1, "argument %d (%s) must be a numlu array, "
               .. "got %s", i, what, got)
   end
end

-- the options of allclose with their defaults filled in
local function allcloseOptions(level, opts)
   if opts == nil then
      return allcloseDefaults
   end
   if type(opts) ~= "table" or isarray(opts) then
      usage("allclose", level + 1, "argument 3 must be an options table, "
               .. "got %s", isarray(opts) and "a numlu array" or type(opts))
   end
   local r = {}
   for k, v in pairs(opts) do
      if allcloseDefaults[k] == nil then
         usage("allclose", level + 1, "unknown option %s (known: atol, "
                  .. "rtol)", type(k) == "string" and ("'" .. k .. "'")
                  or ("key of type " .. type(k)))
      end
      if type(v) ~= "number" or not (v >= 0 and v < math.huge) then
         usage("allclose", level + 1, "option %s must be a finite number "
                  .. ">= 0, got %s", k, tostring(v))
      end
      r[k] = v
   end
   for k, v in pairs(allcloseDefaults) do
      if r[k] == nil then
         r[k] = v
      end
   end
   return r
end

-- Calls a function below on the arrays; an error of numlu there (dtypes
-- that cannot be combined, a released array) becomes a usage error of the
-- assertion, without the position in this file and numlu's "numlu.equal: "
local function compare(name, level, f, ...)
   local ok, r = pcall(f, ...)
   if not ok then
      r = tostring(r):gsub("^.-testing%.lua:%d+: ", "")
      r = r:gsub("^numlu%.%w+: ", "")
      usage(name, level + 1, "%s", r)
   end
   return r
end

-- The shape as in numlu's messages, "2x3"
local function shapeText(A)
   return table.concat(A.shape, "x")
end

-- The indices of element k in column order, "(2, 1)"
local function indexText(A, k)
   local t = {}
   k = k - 1
   for i, n in ipairs(A.shape) do
      t[i] = k % n + 1
      k = k // n
   end
   return "(" .. table.concat(t, ", ") .. ")"
end

-- One element as an array of length 1, for a second look by the function
-- that compared the arrays
local function element(A, k)
   return numlu.array({A[k]}, {dtype = A.dtype})
end

-- What differs between two arrays of the same shape, for the message of a
-- failed assertion; same(e, a) compares two arrays of length 1
local function difference(expected, actual, same)
   local count, first = 0, nil
   for k = 1, #expected do
      -- elements that Lua finds equal need no second look
      if expected[k] ~= actual[k]
         and not same(element(expected, k), element(actual, k)) then
         count = count + 1
         first = first or k
      end
   end
   return ("%d of %d elements differ, first %s: expected %s, got %s")
      :format(count, #expected, indexText(expected, first),
              tostring(expected[first]), tostring(actual[first]))
end

-- The common part of both assertions: the same shape, then same(expected,
-- actual). Returns the result; if the assertion fails, luassert gets the
-- difference as the first line of its message and the two arrays in the
-- order of its texts (as its own equals does). Not to be tail-called,
-- which would take a level away.
local function check(state, arguments, name, level, same)
   local expected, actual = arguments[1], arguments[2]
   local shape = compare(name, level + 1, shapeText, expected)
   local other = compare(name, level + 1, shapeText, actual)
   local result, why = false, nil
   if shape ~= other then
      why = ("the shapes differ: expected %s, got %s"):format(shape, other)
   else
      result = compare(name, level + 1, same, expected, actual)
      if not result and state.mod then
         why = difference(expected, actual, same)
      end
   end
   if state.mod then
      state.failure_message = why
   end
   arguments[1], arguments[2] = actual, expected
   return result
end

-- assert.array_equal(expected, actual)
local function arrayEqual(state, arguments, level)
   level = (level or 1) + 1
   checkArray("array_equal", level + 1, arguments[1], 1, "expected")
   checkArray("array_equal", level + 1, arguments[2], 2, "actual")
   local result = check(state, arguments, "array_equal", level + 1,
                        function(e, a)
                           return numlu.equal(e, a, {equal_nan = true})
                        end)
   return result
end

-- assert.allclose(expected, actual [, {rtol = 1e-7, atol = 0}])
local function allclose(state, arguments, level)
   level = (level or 1) + 1
   checkArray("allclose", level + 1, arguments[1], 1, "expected")
   checkArray("allclose", level + 1, arguments[2], 2, "actual")
   local opts = allcloseOptions(level + 1, arguments[3])
   opts = {rtol = opts.rtol, atol = opts.atol, equal_nan = true}
   local result = check(state, arguments, "allclose", level + 1,
                        function(e, a)
                           -- the tolerance is relative to the second
                           -- operand
                           return numlu.allclose(a, e, opts)
                        end)
   return result
end

say:set("assertion.array_equal.positive",
        "Expected the arrays to be equal.\nPassed in:\n%s\nExpected:\n%s")
say:set("assertion.array_equal.negative",
        "Expected the arrays to differ.\nPassed in:\n%s\nDid not "
           .. "expect:\n%s")
say:set("assertion.allclose.positive",
        "Expected the arrays to be close.\nPassed in:\n%s\nExpected:\n%s")
say:set("assertion.allclose.negative",
        "Expected the arrays not to be close.\nPassed in:\n%s\nDid not "
           .. "expect:\n%s")
luassert:register("assertion", "array_equal", arrayEqual,
                  "assertion.array_equal.positive",
                  "assertion.array_equal.negative")
luassert:register("assertion", "allclose", allclose,
                  "assertion.allclose.positive",
                  "assertion.allclose.negative")

return luassert
