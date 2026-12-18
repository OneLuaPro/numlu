-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lcomplex (PLAN.md, phase 0): lcomplex with numlu: z * A through the
-- delegation of lcomplex, reading and writing elements, lcomplex values
-- between lanes, 10^6 random products, quotients and absolute values bit
-- for bit against numlu's struct formulas, the special values of design
-- section 9, and that the loop of complex abs does not use a vector
-- hypot (design sections 2 and 9, #47, #91, #177, #184). cval (cval.c)
-- stands in for numlu. Runs every script in its own process, shows the
-- output and counts the lines: OK and FAIL are checks, INFO are
-- measurements without an expectation. Exits with 1 if a check failed or
-- a process did not end with code 0.
--
-- Usage: lua val_lcomplex.lua
-- cval must be on the C path, e.g. LUA_CPATH_5_5="<build>/validation/
-- ?.dll;;" (the CMake target val-lcomplex sets it), lcomplex and lanes on
-- the default C path of the interpreter.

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

local module = package.searchpath("cval", package.cpath)
print(string.format("val-lcomplex: %s, %s", _VERSION,
                    windows and "Windows" or "POSIX"))
print("  cval       " .. tostring(module))
print("  lcomplex   " .. tostring(package.searchpath("lcomplex",
                                                      package.cpath)))
print("  lanes_core " .. tostring(package.searchpath("lanes_core",
                                                      package.cpath)))
print("  " .. interpreter)
if not module then
   report("FAIL", "cval is not on the C path")
   os.exit(1)
end

print("\n== load-time check of lcomplex (#91)")
for _, case in ipairs{"ok", "missing", "nometatable", "parts"} do
   step("lcomplex_load.lua", case)
end

print("\n== reading and writing elements")
step("lcomplex_elements.lua")

print("\n== operators and the delegation of lcomplex")
step("lcomplex_ops.lua")

print("\n== special values (design sections 2 and 9)")
step("lcomplex_special.lua")

print("\n== 10^6 random values bit for bit, 250000 of each kind")
for i, kind in ipairs{"unit", "wide", "special", "bits"} do
   step("lcomplex_bits.lua", kind, "250000", tostring(1000 * i))
end

print("\n== lanes: lanes.require \"cval\", required = {\"cval\"}")
step("lcomplex_lanes.lua", "detail")

print("\n== lanes: which registrations let an lcomplex value pass")
for _, main in ipairs{"cval", "bare", "lcomplex", "both"} do
   for _, lane in ipairs{"cval", "bare", "lcomplex", "both"} do
      step("lcomplex_lanes.lua", main, lane)
   end
end

print(string.format("\nval-lcomplex: %d OK, %d FAIL, %d INFO in %d s",
                    counts.OK, counts.FAIL, counts.INFO,
                    os.difftime(os.time(), t0)))
os.exit(counts.FAIL == 0 and 0 or 1)
