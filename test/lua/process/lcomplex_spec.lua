-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- lcomplex_spec.lua - the check of lcomplex at load time: lcomplex
-- missing, a global require that is not a function, modules that do not
-- fit, then the real lcomplex again (task bind-lcomplex, #91, #224, #247;
-- as a busted spec since test-lua, #249). Loads stand-ins for lcomplex
-- into a process in which numlu and lcomplex were never loaded, so CTest
-- runs it on its own (test/lua/CMakeLists.txt).

local nlspec = require "nlspec"

local registry = debug.getregistry()

local function reset()
   package.loaded.lcomplex = nil
   package.preload.lcomplex = nil
   registry["complex number"] = nil
end

-- require "numlu" must fail with the message, leave numlu out of
-- package.loaded and fail the same way a second time (nothing is stored)
local function refused(text)
   local ok, first = pcall(require, "numlu")
   assert.is_false(ok)
   first = tostring(first)
   assert.matches("numlu: " .. text, first, 1, true)
   assert.matches("^numlu: ", first) -- no position
   assert.is_nil(package.loaded.numlu)
   local ok2, second = pcall(require, "numlu")
   assert.is_false(ok2)
   assert.equals(first, tostring(second))
end

-- a stand-in for lcomplex: a metatable "complex number" with the given
-- fields
local function standIn(fields)
   package.preload.lcomplex = function()
      registry["complex number"] = fields
      return fields
   end
end

describe("the check of lcomplex when numlu loads", function()
   -- every case but the last leaves numlu unloaded
   before_each(function()
      assert.is_nil(package.loaded.numlu)
   end)
   after_each(reset)

   it("refuses a missing lcomplex", function()
      assert.is_nil(package.loaded.lcomplex)
      package.cpath = nlspec.cpathEntry
      refused("require \"lcomplex\" failed: module 'lcomplex' not found")
      package.cpath = nlspec.cpathEntry .. ";" .. nlspec.defaultCpath
      assert.is_nil(package.loaded.lcomplex)
   end)

   it("refuses a global require that is not a function", function()
      -- luaopen_numlu called directly
      local open = package.loadlib(nlspec.moduleFile, "luaopen_numlu")
      assert.is_function(open)
      local saved = _G.require
      _G.require = nil -- luacheck: ignore 122
      local ok, msg = pcall(open)
      _G.require = saved -- luacheck: ignore 122
      assert.is_false(ok)
      assert.matches("numlu: require \"lcomplex\" failed: the global "
                        .. "'require' is not a function", tostring(msg),
                     1, true)
      assert.is_nil(package.loaded.numlu)
   end)

   it("passes an error object of lcomplex as it is", function()
      local errobj = {}
      package.preload.lcomplex = function() error(errobj) end
      local ok, msg = pcall(require, "numlu")
      assert.is_false(ok)
      assert.equals(errobj, msg)
   end)

   it("refuses a module that registers no metatable", function()
      package.preload.lcomplex = function() return {} end
      refused("lcomplex check failed: no metatable \"complex number\" "
                 .. "in the registry")
   end)

   it("refuses a metatable without cmplx", function()
      standIn({new = print, real = print, imag = print})
      refused("lcomplex check failed: no function 'cmplx' in the "
                 .. "metatable \"complex number\"")
   end)

   it("refuses a new() that returns a number", function()
      standIn({real = print, imag = print, cmplx = print,
               new = function(re) return re end})
      refused("lcomplex check failed: new(1.5, -0.25) did not return a "
                 .. "value with the metatable")
   end)

   it("refuses a foreign userdata of 16 bytes", function()
      -- a file handle (luaL_Stream) with the metatable
      local mt = {real = print, imag = print, cmplx = print}
      mt.new = function()
         local source = debug.getinfo(1, "S").source:sub(2)
         local f = assert(io.open(source, "r"))
         f:close()
         debug.setmetatable(f, mt)
         return f
      end
      standIn(mt)
      refused("lcomplex check failed: the parts of new(1.5, -0.25) are "
                 .. "not where numlu expects them")
   end)

   it("refuses an lcomplex that reads other parts, then loads",
      function()
         local lcomplex = require "lcomplex"
         local real, imag = lcomplex.real, lcomplex.imag
         lcomplex.real = function(v) return real(v) + 1 end
         refused("lcomplex check failed: lcomplex reads another real part")
         lcomplex.real = function() return "x" end
         refused("lcomplex check failed: lcomplex reads another real part")
         lcomplex.real = real
         lcomplex.imag = function(v) return 2 * imag(v) end
         refused("lcomplex check failed: lcomplex reads another imaginary "
                    .. "part")
         lcomplex.imag = imag

         -- then require "numlu" works in the same state
         local numlu = require "numlu"
         assert.is_table(numlu)
         assert.equals(lcomplex, numlu.complex)
         assert.equals(numlu.fft, require "numlu.fft")
      end)
end)
