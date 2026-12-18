-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-submodule: require of the core and its submodules from one module
-- file (design section 4, #58, #87). subval (subval.c) stands in for
-- numlu: luaopen_subval, luaopen_subval_linalg and luaopen_subval_fft in
-- one file; require finds a submodule through the all-in-one searcher.
--
-- Usage: lua submodule_require.lua <case> [<shadow root>]
--   sub-first    require "subval.linalg" before require "subval"
--   core-first   require "subval", then the submodules
--   missing      a submodule the file does not have
--   foreign      package.loaded["subval"] holds another table
--   shadow-sub   <root>/sub/subval/linalg.lua on package.path
--   shadow-late  the same, but require "subval" first
--   shadow-init  <root>/init/subval/init.lua on package.path
--   lua-sub      <root>/lua/subval/testing.lua: a Lua submodule (as
--                numlu.testing) next to the C module
--   copy-sub, copy-core
--                a copy of the module file as <root>/copy/subval/linalg
--                on the C path, submodule or core first
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local case, root = arg[1], arg[2]
local sep = package.config:sub(1, 1)

local function report(ok, text)
   print((ok and "OK   " or "FAIL ") .. case .. ": " .. text)
end

local function info(text)
   print("INFO " .. case .. ": " .. text)
end

-- package.path or cpath with one more directory in front
local function prepend(dir, templates)
   local t = {}
   for _, tmpl in ipairs(templates) do
      t[#t + 1] = root .. sep .. dir .. sep .. tmpl
   end
   return table.concat(t, ";") .. ";"
end

-- Entries of Lua's table of loaded C libraries (registry._CLIBS) whose
-- path contains "subval"
local function clibs()
   local n = 0
   for k in pairs(debug.getregistry()._CLIBS or {}) do
      if type(k) == "string" and k:find("subval", 1, true) then
         n = n + 1
      end
   end
   return n
end

-- Checks shared by the cases that load the real module
local function common(s, l)
   local i = s.info()
   report(#s.images("subval") == 1 and clibs() == 1,
          string.format("one image (%d loaded, %d in package CLIBS), "
                           .. "core opened %d time(s) in this state",
                        #s.images("subval"), clibs(), i.state_core_opens))
   report(i.state_core_opens == 1 and i.core_opens == 1,
          "luaopen_subval ran once")
   local a = s.new(3)
   local b = l.scale(a, 2)
   report(l.dot(a, a) == 14 and s.isarray(b) and b:sum() == 12
             and #b == 3,
          "core array into the submodule and back (same metatable)")
   s.setoption(7)
   report(l.option() == 7 and l.info == s.info,
          "submodule reads the per-state record set through the core")
   local ex = s.exports()
   table.sort(ex)
   report(table.concat(ex, " ")
             == "luaopen_subval luaopen_subval_fft luaopen_subval_linalg",
          #ex .. " symbol(s) exported: " .. table.concat(ex, " "))
end

if case == "sub-first" then
   local l, where = require("subval.linalg")
   local s = package.loaded.subval
   report(type(l) == "table" and type(l.dot) == "function",
          "require \"subval.linalg\" without require \"subval\"")
   info("loader data of require \"subval.linalg\": " .. tostring(where))
   report(type(s) == "table" and s.linalg == l
             and package.loaded["subval.linalg"] == l
             and require("subval") == s,
          "the submodule opened the core; subval.linalg is the same table")
   local f = require("subval.fft")
   report(f == s.fft and s.info().sub_opens == 1,
          "require \"subval.fft\" afterwards comes from package.loaded "
             .. "(luaopen of a submodule ran " .. s.info().sub_opens
             .. " time(s))")
   common(s, l)
elseif case == "core-first" then
   local s = require("subval")
   report(package.loaded["subval.linalg"] == s.linalg
             and package.loaded["subval.fft"] == s.fft
             and type(s.linalg.dot) == "function",
          "require \"subval\" loads every submodule at once")
   local l = require("subval.linalg")
   report(l == s.linalg and require("subval.fft") == s.fft
             and s.info().sub_opens == 0,
          "require of a submodule returns the same table, luaopen of a "
             .. "submodule did not run")
   common(s, l)
elseif case == "missing" then
   local ok, err = pcall(require, "subval.nosuch")
   local line = tostring(err):match("no module 'subval.nosuch' in file "
                                       .. "'[^']*'")
   report(not ok and line ~= nil,
          "require of a missing submodule raises: " .. tostring(line))
elseif case == "foreign" then
   package.loaded.subval = {}
   local ok, err = pcall(require, "subval.linalg")
   report(not ok and tostring(err):find("is not this module's core", 1,
                                         true) ~= nil,
          "another table as package.loaded[\"subval\"]: "
             .. tostring(err):gsub("^.-subval: ", ""))
elseif case == "shadow-sub" or case == "shadow-late" then
   package.path = prepend("sub", {"?.lua", "?" .. sep .. "init.lua"})
      .. package.path
   local s = case == "shadow-late" and require("subval") or nil
   local l = require("subval.linalg")
   if s then
      report(l == s.linalg and type(l.dot) == "function",
             "after require \"subval\" the C submodule wins over "
                .. "subval/linalg.lua (package.loaded comes first)")
   else
      report(type(l) == "table" and l.shadow == "linalg.lua"
                and package.loaded.subval == nil,
             "subval/linalg.lua on package.path hides the C submodule "
                .. "(the Lua searcher runs before the C searchers)")
   end
elseif case == "shadow-init" then
   package.path = prepend("init", {"?.lua", "?" .. sep .. "init.lua"})
      .. package.path
   local s = require("subval")
   report(type(s) == "table" and s.shadow == "init.lua",
          "subval/init.lua on package.path hides the C core")
   local ok, err = pcall(require, "subval.linalg")
   report(not ok, "and then require \"subval.linalg\" fails: "
             .. tostring(err):gsub("^.-subval: ", ""))
elseif case == "lua-sub" then
   package.path = prepend("lua", {"?.lua", "?" .. sep .. "init.lua"})
      .. package.path
   local s = require("subval")
   report(s.testing == nil and package.loaded["subval.testing"] == nil,
          "require \"subval\" does not load the Lua submodule")
   local t = require("subval.testing")
   report(type(t) == "table" and t.shadow == "testing.lua"
             and s.testing == nil,
          "require \"subval.testing\" loads it from package.path "
             .. "(as numlu.testing, #87)")
elseif case == "copy-sub" or case == "copy-core" then
   local ext = package.cpath:match("%?(%.%a+)") or ".so"
   package.cpath = prepend("copy", {"?" .. ext}) .. package.cpath
   local s = case == "copy-core" and require("subval") or nil
   local ok, l = pcall(require, "subval.linalg")
   s = s or package.loaded.subval
   local images = s and s.images("subval") or {}
   local served = s and s.info().path or "?"
   info(string.format("copy as subval%slinalg%s on the C path, %s first: "
                         .. "require %s, %d image(s) loaded, core from %s",
                      sep, ext, case == "copy-core" and "core"
                         or "submodule",
                      ok and "works" or "fails", #images,
                      served:match("[^/\\]+[/\\][^/\\]+$") or served))
   report(ok and type(l) == "table" and l == s.linalg,
          "require \"subval.linalg\" returns the core's table")
else
   error("unknown case " .. tostring(case))
end
