-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-strides (PLAN.md, phase 0): BLAS and VML with negative and large
-- increments through the prototype of the backend's normalization
-- helper (design section 10, #59). Runs the program strides (strides.c)
-- once per group, one process each, so that a crash shows as a FAIL of
-- its group: raw MKL behavior, level 1, level 2 and VML in three passes
-- (MKL's default code path, MKL_CBWR=COMPATIBLE and
-- MKL_ENABLE_INSTRUCTIONS=AVX2), then the large increments, one process
-- per case, and the probes of the VML I variants at the limits of their
-- 32-bit arithmetic, one process per call (a wrong address may end the
-- process; that counts as a wrong result). Counts the lines: OK and FAIL
-- are checks, INFO are measurements without an expectation. Exits with 1
-- if a check failed or a process did not end with code 0.
--
-- Usage: lua val_strides.lua <path of strides>

local windows = package.config:sub(1, 1) == "\\"
local exe = assert(arg[1], "usage: lua val_strides.lua <path of strides>")

local counts = {OK = 0, FAIL = 0, INFO = 0}
local t0 = os.time()

local function tagged(tag, text)
   counts[tag] = counts[tag] + 1
   print(tag .. " " .. text)
end

local function check(ok, text)
   tagged(ok and "OK" or "FAIL", text)
end

-- Runs strides with the arguments, with an environment variable if
-- asked; returns its output and exit code
local function run(args, env)
   local cmd = '"' .. exe .. '" ' .. args
   if env then
      if windows then
         cmd = 'set "' .. env .. '" && ' .. cmd
      else
         cmd = env .. " " .. cmd
      end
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

-- Runs one group and passes its lines on, with a prefix for the pass
local function group(args, env, prefix)
   local out, code = run(args, env)
   for line in out:gmatch("[^\r\n]+") do
      local tag, text = line:match("^(%u+) (.*)$")
      if counts[tag] then
         tagged(tag, (prefix or "") .. text)
      elseif not line:match("^CASES") and not line:match("^PROBES") then
         print(line)
      end
   end
   if code ~= 0 then
      tagged("FAIL", string.format("%sstrides %s: exit code %s (a crash "
                                      .. "ends the group early)",
                                   prefix or "", args, tostring(code)))
   end
   return out
end

print(string.format("val-strides: %s, %s", _VERSION,
                    windows and "Windows" or "POSIX"))
print("  " .. exe)

print("-- MKL")
local info = group("info")
local cases = {}
for c in (info:match("CASES([^\r\n]*)") or ""):gmatch("%S+") do
   cases[#cases + 1] = c
end
if #cases == 0 then
   tagged("FAIL", "strides info named no large cases")
end
local probes = {}
for name, want in (info:match("PROBES([^\r\n]*)") or ""):gmatch(
   "(%S+)=(%a+)") do
   probes[#probes + 1] = {name, want}
end

print("-- raw MKL, without the normalization helper")
group("raw")

local passes = {
   {nil, ""},
   {"MKL_CBWR=COMPATIBLE", "[MKL_CBWR=COMPATIBLE] "},
   {"MKL_ENABLE_INSTRUCTIONS=AVX2", "[AVX2] "},
}
for _, p in ipairs(passes) do
   print("-- level 1, level 2 and VML" .. (p[1] and " with " .. p[1] or ""))
   for _, g in ipairs{"blas1", "blas2", "vml"} do
      group(g, p[1], p[2])
   end
end

print("-- large increments and leading dimensions, one process per case")
for _, c in ipairs(cases) do
   group("large " .. c)
end

print("-- the VML I variants alone at their limits, one process per call")
for _, p in ipairs(probes) do
   local name, want = p[1], p[2]
   -- quoted: cmd.exe would take the ^ in the names as its escape
   local out, code = run('probe "' .. name .. '"')
   local got = out:match("PROBE (%S+ %a+)")
   if got and got:match("^%S+") == name then
      got = got:match("(%a+)$")
   else
      got = nil
   end
   if got == "skipped" then
      tagged("INFO", string.format("probe %s: skipped (expected on Linux: "
                                      .. "%s)", name, want))
   elseif got == nil and code == 0 then
      -- the process ended normally without a result: the call did not run
      tagged("FAIL", string.format("probe %s: no result\n%s", name, out))
   else
      local text = got or string.format("ended with exit code %s",
                                         tostring(code))
      local right = got == "right" and code == 0
      local ok = (want == "right") == right
      check(ok, string.format("probe %s: %s (expected %s%s)", name, text,
                              want, want == "wrong" and " or ended" or ""))
      if not ok and right then
         print("  this MKL may have fixed a known defect: see the table "
                  .. "of known defects in doc/DESIGN.md, section 15")
      end
   end
end

print(string.format("val-strides: %d OK, %d FAIL, %d INFO, %d s",
                    counts.OK, counts.FAIL, counts.INFO,
                    os.time() - t0))
os.exit(counts.FAIL == 0 and 0 or 1)
