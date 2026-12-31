-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex: the load-time check of design #91. luaopen_numlu requires
-- lcomplex and checks that the metatable "complex number" exists, that a
-- value made by lcomplex has 16 bytes with the real part first, and that
-- lcomplex reads a value made by numlu; otherwise require "numlu" fails.
--   ok           the installed lcomplex: require works, version, field
--   missing      lcomplex not on the paths: require "numlu" fails
--   nometatable  a module "lcomplex" that registers no metatable
--   parts        a metatable "complex number" whose new() returns a
--                foreign 16-byte userdata (a file handle, luaL_Stream)
--
-- Usage: lua lcomplex_load.lua <ok|missing|nometatable|parts>
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local case = arg[1] or "ok"
local fmt = string.format

local check, msg = val.check, val.message

local function expectFailure(pattern)
   local ok, err = pcall(require, "numlu")
   check(not ok and msg(err):find(pattern, 1, true) ~= nil,
         fmt("%s: require \"numlu\" fails: %s", case,
             ok and "no error" or msg(err)))
end

if case == "ok" then
   local numlu = require("numlu")
   local lcomplex = require("lcomplex")
   check(numlu.complex == lcomplex, "ok: require \"numlu\" loads lcomplex, "
            .. "numlu.complex is its module")
   val.info("ok: " .. tostring(lcomplex._VERSION) .. ", "
            .. tostring(package.searchpath("lcomplex", package.cpath)))
   local major, minor, patch = lcomplex._VERSION:match("(%d+)%.(%d+)%.(%d+)")
   check((major * 100 + minor) * 100 + patch >= 10201,
         "ok: lcomplex 1.2.1 or newer, whose new(x, y) keeps the parts")
elseif case == "missing" then
   local file = package.searchpath("numlu", package.cpath)
   package.cpath = file:gsub("numlu(%.%w+)$", "?%1")
   package.path = ""
   expectFailure("module 'lcomplex' not found")
elseif case == "nometatable" then
   package.preload.lcomplex = function()
      return {}
   end
   expectFailure("lcomplex check failed: no metatable")
elseif case == "parts" then
   package.preload.lcomplex = function()
      local mt = {}
      mt.new = function()
         local f = assert(io.open(arg[0], "r"))
         debug.setmetatable(f, mt)
         return f
      end
      mt.cmplx, mt.real, mt.imag = print, print, print
      debug.getregistry()["complex number"] = mt
      return mt
   end
   expectFailure("lcomplex check failed: the parts of new(1.5, -0.25) "
                    .. "are not where numlu expects them")
else
   error("unknown case " .. case)
end
