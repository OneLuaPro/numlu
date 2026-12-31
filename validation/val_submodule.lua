-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-submodule (design section 16): numlu and its submodules from one
-- module file, also in lanes, and Lua files or copies that hide them
-- (design section 4, #58, #87, #164, #223), a runner (valrun.lua). CTest:
-- val_submodule.

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))

val.start("val-submodule", "numlu", "valmod", "lanes_core")
local step, section, sep = val.step, val.section, val.sep

-- The shadow tree in the build directory: Lua files with the names of the
-- core and of a submodule, a copy of the module file. An absolute path:
-- OneLuaPro's lua.exe calls SetDllDirectoryW, after which Windows does not
-- look for the DLL of a relative path in the current directory.
local root = val.directory("NUMLU_VAL_DIR") .. sep .. "val-submodule"
local function mkdir(path)
   if val.windows then
      os.execute(val.shell("mkdir \"" .. path .. "\" 2>nul"))
   else
      os.execute("mkdir -p \"" .. path .. "\"")
   end
end

local function writeFile(path, text)
   mkdir(path:match("^(.*)[/\\]"))
   local f = assert(io.open(path, "wb"))
   assert(f:write(text))
   assert(f:close())
end

local function place(...)
   return table.concat({root, ...}, sep)
end

writeFile(place("sub", "numlu", "linalg.lua"),
          'return {shadow = "linalg.lua"}\n')
writeFile(place("init", "numlu", "init.lua"),
          'return {shadow = "init.lua"}\n')
do
   local f = assert(io.open(package.searchpath("numlu", package.cpath),
                            "rb"))
   writeFile(place("copy", "numlu", "linalg" .. val.suffix), f:read("a"))
   f:close()
end

section("require in one state")
for _, case in ipairs{"sub-first", "core-first", "missing", "foreign"} do
   step("submodule_require.lua", case)
end

section("Lua files and copies with the names of the module")
for _, case in ipairs{"shadow-sub", "shadow-late", "shadow-init",
                      "lua-sub", "copy-sub", "copy-core"} do
   step("submodule_require.lua", case, root)
end

section("lanes: lanes.require \"numlu\", required = {\"numlu\"}")
step("submodule_lanes.lua", "detail")

section("lanes: which names the main state and the lane register")
for _, main in ipairs{"root", "plain", "sub", "both"} do
   for _, lane in ipairs{"root", "sub", "both", "none"} do
      step("submodule_lanes.lua", main, lane)
   end
end

val.finish()
