-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-submodule: require of the core and its submodules from one module
-- file (design section 4, #58, #87, #223): luaopen_numlu,
-- luaopen_numlu_linalg and so on lie in one file; require finds a
-- submodule through the all-in-one searcher.
--
-- Usage: lua submodule_require.lua <case> [<shadow root>]
--   sub-first    require "numlu.linalg" before require "numlu"
--   core-first   require "numlu", then the submodules
--   missing      a submodule the file does not have
--   foreign      package.loaded["numlu"] holds another table
--   shadow-sub   <root>/sub/numlu/linalg.lua on package.path
--   shadow-late  the same, but require "numlu" first
--   shadow-init  <root>/init/numlu/init.lua on package.path
--   lua-sub      numlu.testing, a Lua file next to the C module
--   copy-sub, copy-core
--                a copy of the module file as <root>/copy/numlu/linalg
--                on the C path, submodule or core first
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local case, root = arg[1], arg[2]
local sep = val.sep
local valmod = require("valmod")
local file = sep .. "numlu" .. val.suffix
local SUBMODULES = {"blas", "fft", "io", "lapack", "linalg", "random",
                    "signal", "stats"}

local function report(ok, text)
   val.check(ok, case .. ": " .. text)
end

-- package.path or cpath with one more directory in front
local function prepend(dir, templates)
   local t = {}
   for _, tmpl in ipairs(templates) do
      t[#t + 1] = root .. sep .. dir .. sep .. tmpl
   end
   return table.concat(t, ";") .. ";"
end

local LUA_TEMPLATES = {"?.lua", "?" .. sep .. "init.lua"}

-- Entries of Lua's table of loaded C libraries (registry._CLIBS) that are
-- the module file
local function clibs()
   local n = 0
   for k in pairs(debug.getregistry()._CLIBS or {}) do
      if type(k) == "string" and k:sub(-#file) == file then
         n = n + 1
      end
   end
   return n
end

-- Checks shared by the cases that load the real module: nl is the core
local function common(nl)
   report(#valmod.images(file) == 1 and clibs() == 1,
          string.format("one image (%d loaded, %d in package CLIBS)",
                        #valmod.images(file), clibs()))
   local same, names = true, {}
   for i, name in ipairs(SUBMODULES) do
      same = same and rawget(nl, name) ~= nil
         and package.loaded["numlu." .. name] == nl[name]
         and require("numlu." .. name) == nl[name]
      names[i] = "luaopen_numlu_" .. name
   end
   report(same, "require of each of the 8 submodules gives the table in "
             .. "the core")
   -- nothing else of numlu, MKL or the compiler leaves the module (G34,
   -- G59)
   table.insert(names, 1, "luaopen_numlu")
   local exported = valmod.exports(nl.isarray)
   table.sort(exported)
   report(table.concat(exported, " ") == table.concat(names, " "),
          #exported .. " symbol(s) exported: "
             .. table.concat(exported, " "))
end

if case == "sub-first" then
   local l, where = require("numlu.linalg")
   local nl = package.loaded.numlu
   report(type(l) == "table" and type(nl) == "table" and nl.linalg == l
             and require("numlu") == nl,
          "require \"numlu.linalg\" without require \"numlu\" opens the "
             .. "core; numlu.linalg is the same table")
   val.info(case .. ": loader data of require \"numlu.linalg\": "
               .. tostring(where))
   common(nl)
elseif case == "core-first" then
   local nl = require("numlu")
   report(package.loaded["numlu.linalg"] == nl.linalg
             and package.loaded["numlu.fft"] == nl.fft,
          "require \"numlu\" loads every submodule at once")
   common(nl)
elseif case == "missing" then
   local ok, err = pcall(require, "numlu.nosuch")
   local line = tostring(err):match("no module 'numlu.nosuch' in file "
                                       .. "'[^']*'")
   report(not ok and line ~= nil,
          "require of a missing submodule raises: " .. tostring(line))
elseif case == "foreign" then
   package.loaded.numlu = {}
   local ok, err = pcall(require, "numlu.linalg")
   report(not ok and tostring(err):find("is not the module table of numlu",
                                        1, true) ~= nil,
          "another table as package.loaded[\"numlu\"]: "
             .. val.message(err))
elseif case == "shadow-sub" or case == "shadow-late" then
   package.path = prepend("sub", LUA_TEMPLATES) .. package.path
   local nl = case == "shadow-late" and require("numlu") or nil
   local l = require("numlu.linalg")
   if nl then
      report(l == nl.linalg and rawget(l, "shadow") == nil,
             "after require \"numlu\" the C submodule wins over "
                .. "numlu/linalg.lua (package.loaded comes first)")
   else
      report(type(l) == "table" and l.shadow == "linalg.lua"
                and package.loaded.numlu == nil,
             "numlu/linalg.lua on package.path hides the C submodule "
                .. "(the Lua searcher runs before the C searchers)")
   end
elseif case == "shadow-init" then
   package.path = prepend("init", LUA_TEMPLATES) .. package.path
   local nl = require("numlu")
   report(type(nl) == "table" and nl.shadow == "init.lua",
          "numlu/init.lua on package.path hides the C core")
   local ok, err = pcall(require, "numlu.linalg")
   report(not ok, "and then require \"numlu.linalg\" fails: "
             .. val.message(err))
elseif case == "lua-sub" then
   local nl = require("numlu")
   report(rawget(nl, "testing") == nil
             and package.loaded["numlu.testing"] == nil,
          "require \"numlu\" does not load numlu.testing")
   local t, where = require("numlu.testing")
   report(type(t) == "table" and rawget(nl, "testing") == nil
             and tostring(where):find("testing.lua", 1, true) ~= nil,
          "require \"numlu.testing\" loads the Lua file from "
             .. "package.path (#87)")
elseif case == "copy-sub" or case == "copy-core" then
   package.cpath = prepend("copy", {"?" .. val.suffix}) .. package.cpath
   local nl = case == "copy-core" and require("numlu") or nil
   local ok, l = pcall(require, "numlu.linalg")
   nl = nl or package.loaded.numlu
   local copies = valmod.images(sep .. "numlu" .. sep .. "linalg"
                                   .. val.suffix)
   val.info(string.format("%s: copy as numlu%slinalg%s on the C path: "
                             .. "require %s, %d copy and %d module file(s) "
                             .. "loaded", case, sep, val.suffix,
                          ok and "works" or "fails", #copies,
                          #valmod.images(file)))
   report(ok and type(l) == "table" and l == nl.linalg
             and nl.isarray(nl.ones(2)),
          "require \"numlu.linalg\" returns the core's table"
             .. (ok and "" or ": " .. val.message(l)))
else
   error("unknown case " .. tostring(case))
end
