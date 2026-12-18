-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-submodule (PLAN.md, phase 0): require "numlu.linalg" from the one
-- module file, also in a second lane, on Linux and Windows (design
-- section 4, #58, #87, #164). subval (subval.c) stands in for numlu.
-- Runs every case in its own process (each needs a fresh package.loaded
-- and its own lanes.configure), shows the output and counts the lines:
-- OK and FAIL are checks, INFO are measurements without an expectation.
-- Exits with 1 if a check failed or a process did not end with code 0.
--
-- Usage: lua val_submodule.lua
-- subval must be on the C path, e.g. LUA_CPATH_5_5="<build>/validation/
-- ?.dll;;" (the CMake target val-submodule sets it). The shadow cases
-- write a few files under <build>/validation/val-submodule/.

local sep = package.config:sub(1, 1)
local windows = sep == "\\"
local dir = arg[0]:match("^(.*)[/\\]") or "."
local interpreter
do
   local i = -1
   while arg[i - 1] do
      i = i - 1
   end
   interpreter = arg[i]
end

local counts = {OK = 0, FAIL = 0, INFO = 0}
local t0 = os.time()

local function quote(s)
   return '"' .. s .. '"'
end

local function shell(cmd)
   if windows then
      cmd = '"' .. cmd .. '"' -- cmd.exe strips the outer quotes
   end
   return cmd
end

-- Runs one script; returns its output and exit code
local function run(script, ...)
   local cmd = quote(interpreter) .. " " .. quote(dir .. sep .. script)
   for _, a in ipairs{...} do
      cmd = cmd .. " " .. quote(a)
   end
   local f = assert(io.popen(shell(cmd .. " 2>&1")))
   local out = f:read("a")
   local _, _, code = f:close()
   return out, code
end

local function report(tag, line)
   counts[tag] = counts[tag] + 1
   print(tag == "OK" and "OK   " .. line or tag .. " " .. line)
end

-- Shows the output of a script, counts its tagged lines, checks the code
local function step(script, ...)
   local out, code = run(script, ...)
   for line in out:gmatch("[^\r\n]+") do
      local tag = line:match("^(%u+) ")
      if counts[tag] then
         counts[tag] = counts[tag] + 1
      end
      print(line)
   end
   if code ~= 0 then
      report("FAIL", string.format("%s %s: exit code %s", script,
                                   table.concat({...}, " "), code))
   end
end

local function writeFile(path, text, mode)
   local f = assert(io.open(path, mode or "w"))
   f:write(text)
   f:close()
end

local module = package.searchpath("subval", package.cpath)
local lanesCore = package.searchpath("lanes_core", package.cpath)
print(string.format("val-submodule: %s, %s", _VERSION,
                    windows and "Windows" or "POSIX"))
print("  subval     " .. tostring(module))
print("  lanes_core " .. tostring(lanesCore))
print("  " .. interpreter)
if not module then
   report("FAIL", "subval is not on the C path")
   os.exit(1)
end

-- The shadow tree next to the module: Lua files with the names of the
-- core and of a submodule, a Lua submodule, a copy of the module file
local root = module:match("^(.*)[/\\]") .. sep .. "val-submodule"
local function mkdir(path)
   if windows then
      os.execute(shell("mkdir " .. quote(path) .. " 2>nul"))
   else
      os.execute("mkdir -p " .. quote(path))
   end
end
for _, d in ipairs{"sub", "init", "lua", "copy"} do
   mkdir(root .. sep .. d .. sep .. "subval")
end
writeFile(root .. sep .. table.concat({"sub", "subval", "linalg.lua"}, sep),
          'return {shadow = "linalg.lua"}\n')
writeFile(root .. sep .. table.concat({"init", "subval", "init.lua"}, sep),
          'return {shadow = "init.lua"}\n')
writeFile(root .. sep .. table.concat({"lua", "subval", "testing.lua"}, sep),
          'return {shadow = "testing.lua"}\n')
do
   local f = assert(io.open(module, "rb"))
   local bytes = f:read("a")
   f:close()
   writeFile(root .. sep .. "copy" .. sep .. "subval" .. sep .. "linalg"
                .. module:match("%.%a+$"), bytes, "wb")
end

-- Where a Lua file could hide the module: the default path entries that
-- are relative to the working directory
local relative = {}
for entry in package.path:gmatch("[^;]+") do
   if entry:sub(1, 1) == "." then
      relative[#relative + 1] = entry
   end
end
report("INFO", "package.path entries relative to the working directory: "
          .. (#relative > 0 and table.concat(relative, " ") or "none"))

print("\n== require in one state")
for _, case in ipairs{"sub-first", "core-first", "missing", "foreign"} do
   step("submodule_require.lua", case)
end

print("\n== Lua files and copies with the names of the module")
for _, case in ipairs{"shadow-sub", "shadow-late", "shadow-init",
                      "lua-sub", "copy-sub", "copy-core"} do
   step("submodule_require.lua", case, root)
end

print("\n== lanes: lanes.require \"subval\", required = {\"subval\"}")
step("submodule_lanes.lua", "detail")

print("\n== lanes: which names the main state and the lane register")
for _, main in ipairs{"root", "sub", "both"} do
   for _, lane in ipairs{"root", "sub", "both", "none"} do
      step("submodule_lanes.lua", main, lane)
   end
end
step("submodule_lanes.lua", "plain", "root")

print(string.format("\nval-submodule: %d OK, %d FAIL, %d INFO in %d s",
                    counts.OK, counts.FAIL, counts.INFO,
                    os.difftime(os.time(), t0)))
os.exit(counts.FAIL == 0 and 0 or 1)
