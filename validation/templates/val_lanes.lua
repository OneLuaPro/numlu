-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes (PLAN.md, phase 0): runs every lanes measurement in its own
-- process (each needs its own lanes.configure), shows the output and
-- counts the lines: OK and FAIL are checks, INFO are measurements without
-- an expectation. Exits with 1 if a check failed or a process did not end
-- with code 0.
--
-- Usage: lua val_lanes.lua [quick]
-- rbuf (the module built from rbuf.c) must be on the C path, e.g.
-- LUA_CPATH_5_5="<build>/validation/?.dll;;" (the CMake target val-lanes
-- sets it). "quick" runs the consumer cases with 2000 instead of 20 000
-- blocks.

local quick = arg[1] == "quick"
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

local lanes = require("lanes").configure()
local counts = {OK = 0, FAIL = 0, INFO = 0}
local t0 = lanes.now_secs()

local function quote(s)
   return '"' .. s .. '"'
end

-- Runs one script; returns its output and exit code
local function run(script, ...)
   local cmd = quote(interpreter) .. " " .. quote(dir .. sep .. script)
   for _, a in ipairs{...} do
      cmd = cmd .. " " .. a
   end
   cmd = cmd .. " 2>&1"
   if windows then
      cmd = '"' .. cmd .. '"' -- cmd.exe strips the outer quotes
   end
   local f = assert(io.popen(cmd))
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
   return out, code
end

print(string.format("val-lanes: %s, lanes %s, %s", _VERSION,
                    lanes.ABOUT.version, windows and "Windows" or "POSIX"))
print("  rbuf       " .. tostring(package.searchpath("rbuf",
                                                     package.cpath)))
print("  lanes_core " .. tostring(package.searchpath("lanes_core",
                                                     package.cpath)))
print("  " .. interpreter)

print("\n== direct and through a Linda")
step("lanes_transfer.lua")

print("\n== dead buffers in the keeper (ping-pong, 64 MB blocks)")
for _, threshold in ipairs{"-1", "0"} do
   for _, form in ipairs{"plain", "record", "set"} do
      step("keeper_gc.lua", threshold, form)
   end
end

print("\n== consumers and forwarders (8 MB blocks, trigger 64 MB)")
local n = quick and "2000" or "20000"
for _, mode in ipairs{"reduce", "elements"} do
   step("lanes_consumer.lua", mode, n)
   step("lanes_consumer.lua", mode, "nocharge", n)
end
for _, variant in ipairs{"plain", "close", "record", "record-close",
                         "record-free", "touch"} do
   step("lanes_consumer.lua", "forward-" .. variant, n)
end

print("\n== received views of a 4 GB array")
for _, how in ipairs{"views", "ranges"} do
   for _, heap in ipairs{"small", "large"} do
      step("lanes_views.lua", how, heap)
   end
end

print("\n== error paths")
step("lanes_errors.lua", "-1")
step("lanes_errors.lua", "0")

print("\n== loading the module (\"ret\" aborts the process unless the order"
         .. " is \"lanes\")")
for _, order in ipairs{"lanes", "plain", "before", "before-lr"} do
   for _, case in ipairs{"send", "lrecv", "arg", "lsend", "ret"} do
      if order == "lanes" or case ~= "ret" then
         step("lanes_require.lua", order, case)
      end
   end
end

print("\n== process exit with arrays in a Linda")
for _, how in ipairs{"end", "close", "lane", "exit"} do
   local out, code = step("lanes_exit.lua", how)
   local left = tonumber(out:match("rbuf at exit: live buffers (%d+)"))
   local line = string.format("exit %-5s: exit code %s, live buffers at "
                                 .. "exit %s", how, code, left)
   if how == "exit" then
      report("INFO", line .. " (no lua_close)")
   else
      report((code == 0 and left == 0) and "OK" or "FAIL", line)
   end
end

print(string.format("\nval-lanes: %d OK, %d FAIL, %d INFO in %.0f s",
                    counts.OK, counts.FAIL, counts.INFO,
                    lanes.now_secs() - t0))
os.exit(counts.FAIL == 0 and 0 or 1)
