-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-foreign (PLAN.md, phase 0): a foreign buffer with a release
-- callback, the owner module unloaded before the last reference (design
-- sections 4 and 6, #56, #108, #192, #195). fval (fval.c) stands in for
-- numlu, fowner (fowner.c) for a foreign module that hands over its own
-- memory through the C API. Runs every case in its own process, shows the
-- output and counts the lines: OK and FAIL are checks, INFO are
-- measurements without an expectation. Exits with 1 if a check failed or
-- a process did not end as expected.
--
-- The crash cases switch pinning off on purpose: the process must end
-- abnormally (on Linux SIGSEGV, on Windows an access violation; fval
-- switches off the Windows error dialog for these processes).
--
-- Usage: lua val_foreign.lua
-- fval and fowner must be on the C path, e.g. LUA_CPATH_5_5="<build>/
-- validation/?.dll;;" (the CMake target val-foreign sets it).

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

-- Runs one script; returns its output (stdout and stderr) and whether
-- it ended normally, with the kind and the code of the ending
local function run(script, ...)
   local cmd = quote(interpreter) .. " " .. quote(dir .. sep .. script)
   for _, a in ipairs{...} do
      cmd = cmd .. " " .. quote(a)
   end
   local f = assert(io.popen(shell(cmd .. " 2>&1")))
   local out = f:read("a")
   local ok, what, code = f:close()
   return out, ok, what, code
end

local function report(tag, line)
   counts[tag] = counts[tag] + 1
   print(tag == "OK" and "OK   " .. line or tag .. " " .. line)
end

-- Shows the output of a script and counts its tagged lines; returns the
-- output and the ending
local function show(script, ...)
   local out, ok, what, code = run(script, ...)
   for line in out:gmatch("[^\r\n]+") do
      local tag = line:match("^(%u+) ")
      if counts[tag] then
         counts[tag] = counts[tag] + 1
      end
      print(line)
   end
   return out, ok, what, code
end

-- A script that must end with exit code 0
local function step(script, ...)
   local out, ok, what, code = show(script, ...)
   if not ok then
      report("FAIL", string.format("%s %s: %s %s", script,
                                   table.concat({...}, " "), what, code))
   end
   return out
end

local fval = package.searchpath("fval", package.cpath)
local fowner = package.searchpath("fowner", package.cpath)
local lanesCore = package.searchpath("lanes_core", package.cpath)
print(string.format("val-foreign: %s, %s", _VERSION,
                    windows and "Windows" or "POSIX"))
print("  fval       " .. tostring(fval))
print("  fowner     " .. tostring(fowner))
print("  lanes_core " .. tostring(lanesCore))
print("  " .. interpreter)
if not fval or not fowner then
   report("FAIL", "fval or fowner is not on the C path")
   os.exit(1)
end

print("\n== The contract of fromForeign in one state")
step("foreign_contract.lua")

local cases = {"state-heap", "state-static", "lane-return", "lane-linda",
               "keeper-exit"}

print("\n== Owner module unloaded before the last reference: pinned "
         .. "(numlu), and not pinned with fval's guard")
for _, case in ipairs(cases) do
   for _, mode in ipairs{"pin", "nopin"} do
      local out = step("foreign_unload.lua", case, mode)
      if case == "keeper-exit" then
         local want = mode == "pin" and "releases 1, skipped 0"
            or "releases 0, skipped 1"
         local line = out:match("fval at exit: [^\r\n]*")
         report(line and line:find("live foreign 0, " .. want, 1, true)
                   and "OK" or "FAIL",
                string.format("keeper-exit %s: at exit %s", mode,
                              tostring(line)))
      end
   end
end

print("\n== Not pinned, no guard: the process must not survive")
for _, case in ipairs(cases) do
   local out, ok, what, code = show("foreign_unload.lua", case, "crash")
   report((not ok and not out:find("survived", 1, true)) and "OK"
             or "FAIL",
          string.format("%s crash: the process ended with %s %s", case,
                        tostring(what), tostring(code)))
end

print("\n== 200 foreign blocks of 8 MB, each dropped at once")
for _, how in ipairs{"charge", "nocharge", "lowmem"} do
   step("foreign_gc.lua", how)
end

print(string.format("\nval-foreign: %d OK, %d FAIL, %d INFO in %d s",
                    counts.OK, counts.FAIL, counts.INFO,
                    os.difftime(os.time(), t0)))
os.exit(counts.FAIL == 0 and 0 or 1)
