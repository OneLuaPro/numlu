-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-gc (PLAN.md, phase 0): runs every measurement of the threshold GC
-- (design section 6) in its own process, shows the output and counts the
-- lines: OK and FAIL are checks, INFO are measurements without an
-- expectation. Exits with 1 if a check failed or a process did not end
-- with code 0. The scripts gc_loop.lua and gc_lanes.lua describe the
-- measurements.
--
-- Usage: lua val_gc.lua
-- rbuf (the module built from rbuf.c) must be on the C path, e.g.
-- LUA_CPATH_5_5="<build>/validation/?.dll;;" (the CMake target val-gc
-- sets it).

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
      counts.FAIL = counts.FAIL + 1
      print(string.format("FAIL %s %s: exit code %s", script,
                          table.concat({...}, " "), code))
   end
end

local function loop(...)
   step("gc_loop.lua", ...)
end

print(string.format("val-gc: %s, lanes %s, %s", _VERSION,
                    lanes.ABOUT.version, windows and "Windows" or "POSIX"))
print("  rbuf       " .. tostring(package.searchpath("rbuf",
                                                     package.cpath)))
print("  " .. interpreter)

print("\n== cost of one full collection")
for _, heap in ipairs{"small", "medium", "large"} do
   for _, place in ipairs{"main", "lane"} do
      loop(place, "full", heap)
   end
end

print("\n== 200 temporaries of 8 MB, accounting off (Lua's collector alone)")
for _, heap in ipairs{"small", "large"} do
   for _, place in ipairs{"main", "lane"} do
      loop(place, "off", heap)
   end
end

print("\n== 200 temporaries of 8 MB, threshold 64 MB")
for _, heap in ipairs{"small", "large"} do
   for _, place in ipairs{"main", "lane", "lane-gen"} do
      loop(place, "temps", heap)
   end
end

print("\n== 200 temporaries of 8 MB, other thresholds (small heap)")
for _, t in ipairs{"16M", "256M"} do
   for _, place in ipairs{"main", "lane"} do
      loop(place, "temps", "small", "threshold=" .. t)
   end
end

print("\n== 200 temporaries of 8 MB, trigger at least heapfactor x Lua heap")
for _, h in ipairs{"1", "2", "4"} do
   for _, place in ipairs{"main", "lane"} do
      loop(place, "temps", "large", "heapfactor=" .. h)
   end
end

print("\n== 5 million views, 2 million arrays of 4 elements")
for _, work in ipairs{"views", "small"} do
   for _, place in ipairs{"main", "lane", "lane-gen"} do
      loop(place, work, "small")
      loop(place, work, "small", "objcharge=0")
   end
end
for _, place in ipairs{"lane", "lane-gen"} do
   loop(place, "views", "large")
   loop(place, "views", "large", "heapfactor=2")
end

print("\n== Lua's own cycles: full collections soon after one, guard object")
for _, work in ipairs{"mixed", "window"} do
   for _, place in ipairs{"main", "lane"} do
      for _, guard in ipairs{"watch", "reset"} do
         loop(place, work, "small", "guard=" .. guard)
      end
   end
end
for _, place in ipairs{"main", "lane"} do
   loop(place, "mixed", "medium", "guard=watch")
end

print("\n== a second lane holds 8 GB: factor and cap")
for _, place in ipairs{"main", "lane"} do
   step("gc_lanes.lua", "hold", place)
   step("gc_lanes.lua", "hold", place, "0.25")
   step("gc_lanes.lua", "hold", place, "0.25", "off")
end

print("\n== collectgarbage(\"stop\") and Linda calls")
for _, place in ipairs{"main", "lane"} do
   step("gc_lanes.lua", "stop", place)
end

print(string.format("\nval-gc: %d OK, %d FAIL, %d INFO in %.0f s",
                    counts.OK, counts.FAIL, counts.INFO,
                    lanes.now_secs() - t0))
os.exit(counts.FAIL == 0 and 0 or 1)
