-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex: the load-time check of design #91. luaopen_cval requires
-- lcomplex and checks that the metatable "complex number" exists, that a
-- value made by lcomplex has 16 bytes with the real part first, and that
-- lcomplex reads a value made by cval; otherwise require "cval" fails.
--   ok           the installed lcomplex: require works, version, field
--   missing      lcomplex not on the paths: require "cval" fails
--   nometatable  a module "lcomplex" that registers no metatable
--   parts        a metatable "complex number" whose new() returns a
--                foreign 16-byte userdata (a file handle, luaL_Stream)
--
-- Usage: lua lcomplex_load.lua <ok|missing|nometatable|parts>
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local case = arg[1] or "ok"
local fmt = string.format

local function check(cond, line)
   print((cond and "OK   " or "FAIL ") .. line)
end

local function msg(err)
   return (tostring(err):gsub("^.-:%d+: ", ""):gsub("\n.*", " ..."))
end

local function expectFailure(pattern)
   local ok, err = pcall(require, "cval")
   check(not ok and msg(err):find(pattern, 1, true) ~= nil,
         fmt("%s: require \"cval\" fails: %s", case,
             ok and "no error" or msg(err)))
end

if case == "ok" then
   local cval = require("cval")
   local lcomplex = require("lcomplex")
   check(cval.complex == lcomplex, "ok: require \"cval\" loads lcomplex, "
            .. "cval.complex is its module")
   check(require("cval.bare").complex == nil, "ok: cval.bare has no "
            .. "field complex")
   print("INFO ok: " .. tostring(lcomplex._VERSION) .. ", "
            .. tostring(package.searchpath("lcomplex", package.cpath)))
   check(lcomplex._VERSION == "lcomplex 1.2.0", "ok: lcomplex 1.2.0")
elseif case == "missing" then
   local dir = package.searchpath("cval", package.cpath):match("^(.*[/\\])")
   package.cpath = dir .. "?" .. package.searchpath("cval", package.cpath)
      :match("%.%w+$")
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
      debug.getregistry()["complex number"] = mt
      return mt
   end
   expectFailure("lcomplex check failed: the parts are not where "
                    .. "expected")
else
   error("unknown case " .. case)
end
