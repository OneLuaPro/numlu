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
-- The comparison itself comes with the task api-compare (A:equal and
-- A:allclose with {equal_nan = true}); until then this file checks the
-- arguments and the options and raises an error for two arrays (task
-- test-lua).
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

local function notYet(name, level)
   usage(name, level + 1, "comparing arrays comes with numlu.%s "
            .. "(task api-compare)", name == "array_equal" and "equal"
            or "allclose")
end

-- assert.array_equal(expected, actual)
local function arrayEqual(_, arguments, level)
   level = (level or 1) + 1
   checkArray("array_equal", level + 1, arguments[1], 1, "expected")
   checkArray("array_equal", level + 1, arguments[2], 2, "actual")
   notYet("array_equal", level + 1)
end

-- assert.allclose(expected, actual [, {rtol = 1e-7, atol = 0}])
local function allclose(_, arguments, level)
   level = (level or 1) + 1
   checkArray("allclose", level + 1, arguments[1], 1, "expected")
   checkArray("allclose", level + 1, arguments[2], 2, "actual")
   allcloseOptions(level + 1, arguments[3])
   notYet("allclose", level + 1)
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
