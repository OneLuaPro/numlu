-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- capi_unload_spec.lua - arrays on the memory of a C module that is loaded
-- only in lanes, which have ended (task capi-foreign, design section 4,
-- #56, #192, #227, #267): numlu keeps the module of the release callback,
-- or without a callback the module that contains the data, loaded. The
-- main state never loads ownmod itself before the last test. Without the
-- pin the reads and the release go into unmapped memory and end the
-- process. Runs in a process of its own, not under ThreadSanitizer
-- (test/lua/CMakeLists.txt); exit code 77 (skipped) if lanes is not
-- installed next to the interpreter.

require "nlspec"

local suffix = package.config:sub(1, 1) == "\\" and "\\?.dll" or "/?.so"
package.cpath = os.getenv "NUMLU_TEST_CAPI" .. suffix .. ";"
   .. package.cpath

local okLanes, lanes = pcall(require, "lanes")
if not okLanes then
   print("capi_unload_spec.lua: skipped, lanes is not installed next to "
            .. "the interpreter: " .. tostring(lanes))
   os.exit(77, true)
end
lanes = lanes.configure()
local numlu = lanes.require "numlu"

-- Runs code in a new lane, which alone loads ownmod, and waits for its
-- end; returns its results. The lane has closed its state, and so
-- unloaded its modules, before join returns.
local function inLane(code, ...)
   local f = assert(load("return function(...) local own = require "
                            .. "'ownmod'; " .. code .. " end", "=lane", "t",
                         _G))()
   local h = lanes.gen("*", {required = {"numlu"}}, f)(...)
   local r = table.pack(h:join())
   if not r[1] then
      error(r[2])
   end
   return table.unpack(r, 2, r.n)
end

local function collect()
   collectgarbage()
   collectgarbage()
end

local base = numlu.memstats()

describe("a module that only lanes load", function()
   -- first, because an array pins the module for the rest of the process
   it("is unloaded with the lane as long as numlu has no array of it",
      function()
         for _ = 1, 3 do
            assert.equals(1, inLane "return own.touch()")
         end
         -- a refused array does not pin it either
         assert.is_false(inLane "return (pcall(own.make, {shape = {-1}}))")
         assert.equals(1, inLane "return own.touch()")
      end)

   it("stays for the static data of an array", function()
      local A = inLane [[
         own.touch()
         local A = own.make{static = true, shape = {4, 4}}
         A[1] = 100
         return A]]
      assert.is_nil(package.loaded.ownmod)
      assert.equals(100.0, A[1])
      assert.equals(16.0, A(4, 4))
      A[2] = 200
      -- the same image: its counter goes on
      assert.equals(2, inLane "return own.touch()")
      assert.equals(200.0, inLane "return own.peek(2)")
      assert.is_true(A:free())
   end)
end)

describe("release in a module whose lane has ended", function()
   it("runs when the main state drops the last reference", function()
      local A = inLane "return own.make{shape = {3, 4}}"
      assert.is_nil(package.loaded.ownmod)
      assert.equals(12.0, A[12])
      assert.equals(base.foreign_buffers + 1,
                    numlu.memstats().foreign_buffers)
      assert.equals(0, inLane "return own.stats().released")
      A = nil -- luacheck: ignore 311
      collect()
      local n, other = inLane [[
         return own.stats().released, own.stats().otherthread]]
      assert.same({1, 1}, {n, other})
      assert.equals(base.foreign_buffers, numlu.memstats().foreign_buffers)
   end)

   it("runs after a transfer through a Linda", function()
      local linda = lanes.linda()
      inLane([[
         (...):send("A", own.make{shape = {5}, strides = {-8}, offset = 4})
      ]], linda)
      collect()
      local _, A = linda:receive(10, "A")
      assert.same({5.0, 4.0, 3.0, 2.0, 1.0}, A:totable())
      assert.is_true(A:free())
      assert.equals(2, inLane "return own.stats().released")
   end)

   it("ran once for every block, with its own data", function()
      local own = require "ownmod"
      local s = own.stats()
      assert.same({created = 2, released = 2, live = 0, twice = 0,
                   wrongdata = 0, otherthread = 2}, s)
      assert.equals(base.foreign_bytes, numlu.memstats().foreign_bytes)
   end)
end)

-- the last reference is a copy inside a Linda, finalized when lanes
-- closes its states at the end of the process, after this state: a crash
-- there fails the test through the exit code
it("an array left in a Linda is released at the end of the process",
   function()
      local linda = lanes.linda()
      _G.keptLinda = linda      -- luacheck: ignore 122
      inLane([[
         (...):send("A", own.make{shape = {5}})]], linda)
      assert.equals(base.foreign_buffers + 1,
                    numlu.memstats().foreign_buffers)
   end)
