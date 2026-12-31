-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- scale_spec.lua - the example module of the manual page "The C API"
-- (task capi-base, design #266): test/lua/scale.c, a foreign C module,
-- which loads numlu itself. Runs in a process of its own, because numlu
-- must not be loaded before.

require "nlspec"

local suffix = package.config:sub(1, 1) == "\\" and "\\?.dll" or "/?.so"
package.cpath = os.getenv "NUMLU_TEST_CAPI" .. suffix .. ";"
   .. package.cpath

local loadedBefore = package.loaded.numlu ~= nil
local scale = require "scale"
local numlu = package.loaded.numlu

local function read(name)
   local f = assert(io.open(assert(os.getenv(name)), "rb"))
   local s = f:read "a"
   f:close()
   return (s:gsub("\r\n", "\n"))
end

describe("scale", function()
   it("loads numlu through numlu_import", function()
      assert.is_false(loadedBefore)
      assert.is_table(numlu)
      assert.is_true(rawequal(numlu, require "numlu"))
   end)

   it("scales a vector into a new array", function()
      local x = numlu.array{1, 2.5, -4}
      local y = scale.scaled(x, 2)
      assert.is_true(numlu.isarray(y))
      assert.equals("float64", y.dtype)
      assert.same({2.0, 5.0, -8.0}, y:totable())
      assert.same({1.0, 2.5, -4.0}, x:totable())
      y[1] = 7
      assert.equals(7.0, y[1])
   end)

   it("reads views with any step", function()
      local x = numlu.seq(1, 10)
      assert.same({10.0, 40.0, 70.0, 100.0},
                  scale.scaled(x{1, 10, 3}, 10):totable())
      assert.same({9.0, 6.0, 3.0},
                  scale.scaled(x{1, 3}:flip(), 3):totable())
      local M = numlu.seq(1, 6):reshape(2, 3)
      assert.same({2.0, 4.0, 6.0}, scale.scaled(M(2, ":"), 1):totable())
   end)

   it("takes a vector without elements", function()
      assert.same({0}, scale.scaled(numlu.zeros(0), 2).shape)
   end)

   it("hands over a block of its own", function()
      local before = numlu.memstats()
      local y = scale.ramp(1000)
      assert.equals("float64", y.dtype)
      assert.same({1000}, y.shape)
      assert.equals(1000.0, y[1000])
      assert.same({1.0, 500.0, 999.0}, y{1, 999, 499}:totable())
      y[2] = -1
      assert.equals(-3.0, scale.scaled(y, 3)[2])
      local now = numlu.memstats()
      assert.equals(before.foreign_bytes + 8000, now.foreign_bytes)
      assert.equals(before.foreign_buffers + 1, now.foreign_buffers)
      y = nil -- luacheck: ignore 311
      collectgarbage()
      collectgarbage()
      assert.equals(before.foreign_bytes, numlu.memstats().foreign_bytes)
      assert.is_false((pcall(scale.ramp, 0)))
   end)

   it("holds the coefficients of a polynomial", function()
      local before = numlu.memstats().live_buffers
      assert.equals(7.0, scale.polynomial(numlu.array{1, 0, -2})(3))
      local c = numlu.array{4, 0, 3, 0, 2, 0, 1}
      local p = scale.polynomial(c{1, 7, 2})    -- 4 x^3 + 3 x^2 + 2 x + 1
      assert.equals(49.0, p(2))
      c[7] = 5                                  -- not copied
      assert.equals(53.0, p(2))
      assert.is_false(c:free())
      collectgarbage()
      collectgarbage()
      assert.equals(5.0, p(0))
      assert.equals(before + 2, numlu.memstats().live_buffers)
      p = nil -- luacheck: ignore 311
      collectgarbage()
      collectgarbage()
      assert.equals(before, numlu.memstats().live_buffers)
      do
         local q <close> = scale.polynomial(numlu.zeros(0))
         assert.equals(0.0, q(3))
         p = q
      end
      local ok, msg = pcall(p, 1)
      assert.is_false(ok)
      assert.matches("the polynomial was closed", msg, 1, true)
      for _, x in ipairs{numlu.ones(2, 2), numlu.ones(2, {dtype = "int8"}),
                         {1, 2}, "x"} do
         assert.is_false((pcall(scale.polynomial, x)))
      end
      ok, msg = pcall(scale.polynomial)
      assert.is_false(ok)
      assert.matches("numlu.array expected, got no value", msg, 1, true)
      collectgarbage()
      collectgarbage()
      assert.equals(before, numlu.memstats().live_buffers)
   end)

   it("refuses other arguments", function()
      local function refuses(text, ...)
         local ok, msg = pcall(scale.scaled, ...)
         assert.is_false(ok)
         assert.matches(text, msg, 1, true)
      end
      refuses("bad argument #1 to", 1, 2)
      refuses("numlu.array expected, got number", 1, 2)
      refuses("numlu.array expected, got a plain table; use "
                 .. "numlu.array{...}", {1, 2}, 2)
      refuses("number expected, got no value", numlu.ones(3))
      refuses("1-D float64 array expected", numlu.ones(3, 3), 2)
      refuses("1-D float64 array expected",
              numlu.ones(3, {dtype = "int64"}), 2)
      local x = numlu.ones(3)
      x:free()
      refuses("the array was freed", x, 2)
   end)
end)

describe("the manual page", function()
   it("shows the code that is tested here", function()
      local page = read "NUMLU_TEST_CAPI_PAGE"
      local source = read "NUMLU_TEST_CAPI_SCALE"
      local n = 0
      for block in page:gmatch("\n```c\n(.-)\n```\n") do
         n = n + 1
         assert.is_truthy(source:find("\n" .. block .. "\n", 1, true),
                          "not in scale.c:\n" .. block)
      end
      assert.equals(5, n)
   end)
end)
