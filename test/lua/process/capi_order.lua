-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- capi_order.lua - the orders of a C function that reads an array and
-- creates one (tasks capi-base and capi-retain, design #205, #266, #268),
-- run by CTest only under AddressSanitizer: lua capi_order.lua
-- safe|retained|warned. A finalizer releases the argument while create
-- collects, in generational mode. The safe order (create, then info)
-- notices it and must give no report; the second safe order (retain and
-- bufferInfo, then create) reads the held elements all the same, without a
-- report; the order that numlu.h warns of (info, then create) reads freed
-- memory, and the report of AddressSanitizer is what the test expects.

local suffix = package.config:sub(1, 1) == "\\" and "\\?.dll" or "/?.so"
package.cpath = os.getenv "NUMLU_TEST_CMOD" .. suffix .. ";"
   .. os.getenv "NUMLU_TEST_CAPI" .. suffix .. ";" .. package.cpath

local capimod = require "capimod"
local numlu = require "numlu"
local order = ...
local call = assert(({safe = capimod.safe, retained = capimod.retained,
                      warned = capimod.warned})[order])

collectgarbage("generational")
-- every function of numlu that creates an array collects first
numlu.gcoptions{threshold = 0, factor = 0}

local released = 0
for _ = 1, 100 do
   local A = numlu.ones(1000)
   -- in a coroutine that ends, so that no register keeps the garbage
   coroutine.wrap(function()
      setmetatable({}, {__gc = function() A:free() end})
   end)()
   local s = call(A)
   if tostring(A) == "numlu.array (released)" then
      released = released + 1
      -- only the first safe order has to do without the elements
      assert(s == (order ~= "safe" and 1000 or nil))
   else
      assert(s == 1000)
   end
end
assert(released == 100, "the finalizer never ran inside create")
print("capi_order: " .. order .. " order done")
