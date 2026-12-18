-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-iter (PLAN.md, phase 0): elementwise functions on strided N-D
-- views through the prototype of the iterator (design sections 9 and
-- 10, #80, #165, #225). Runs the program iter (iter.c) once per group,
-- one process each: the iterator on random views, the bits of every way
-- in three passes (MKL's default code path, MKL_CBWR=COMPATIBLE and
-- MKL_ENABLE_INSTRUCTIONS=AVX2), then the run times and the sweeps over
-- buffer size, tile size and run length. Counts the lines: OK and FAIL
-- are checks, INFO are measurements without an expectation. Exits with 1
-- if a check failed or a process did not end with code 0.
--
-- Usage: lua val_iter.lua <path of iter> [quick]
--   quick: without the run times and sweeps (a few seconds)

local windows = package.config:sub(1, 1) == "\\"
local exe = assert(arg[1], "usage: lua val_iter.lua <path of iter> [quick]")
local quick = arg[2] == "quick"

local counts = {OK = 0, FAIL = 0, INFO = 0}
local t0 = os.time()

local function tagged(tag, text)
   counts[tag] = counts[tag] + 1
   print(tag .. " " .. text)
end

-- Runs iter with the arguments, with an environment variable if asked;
-- returns its output and exit code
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

-- The hashes of the own kernels that IEEE rounds exactly, measured on
-- the Linux test stand (gcc, clang, icx, icx with -ax): the same bits on
-- every compiler, processor and system (design section 16, first tier).
-- zabs goes through the C runtime's hypot and the VML functions depend
-- on MKL's code path, so their hashes are only printed.
local exact = {
   {"add", "54fdb6673a512041"},
   {"div", "8d17b596628ff83d"},
   {"sqrt", "7c0278f5f8c46dc2"},
   {"zmul", "ac581c3682fc88b2"},
   {"zdiv", "ccefb1dd63d052bf"},
}

-- Runs one group and passes its lines on, with a prefix for the pass;
-- returns the output
local function group(args, env, prefix)
   local out, code = run(args, env)
   local lines = 0
   for line in out:gmatch("[^\r\n]+") do
      local tag, text = line:match("^(%u+) (.*)$")
      if counts[tag] then
         tagged(tag, (prefix or "") .. text)
         lines = lines + 1
      else
         print(line)
      end
   end
   if code ~= 0 then
      tagged("FAIL", string.format("%siter %s: exit code %s (a crash "
                                      .. "ends the group early)",
                                   prefix or "", args, tostring(code)))
   elseif lines == 0 then
      tagged("FAIL", string.format("%siter %s: no result", prefix or "",
                                   args))
   end
   return out
end

print(string.format("val-iter: %s, %s", _VERSION,
                    windows and "Windows" or "POSIX"))
print("  " .. exe)

print("-- MKL")
group("info")

print("-- the iterator on random views and the plans of the layouts")
group("iter")

local passes = {
   {nil, ""},
   {"MKL_CBWR=COMPATIBLE", "[MKL_CBWR=COMPATIBLE] "},
   {"MKL_ENABLE_INSTRUCTIONS=AVX2", "[AVX2] "},
}
for _, p in ipairs(passes) do
   print("-- bits of every way" .. (p[1] and " with " .. p[1] or ""))
   local out = group("bits", p[1], p[2])
   for _, e in ipairs(exact) do
      local name, want = e[1], e[2]
      local got = out:match("hash own " .. name .. " (%x+)")
      tagged(got == want and "OK" or "FAIL",
             string.format("%sown kernel %s gives the bits of the Linux "
                              .. "test stand (hash %s, expected %s)", p[2],
                           name, tostring(got), want))
   end
end

if not quick then
   print("-- run times, about 2^20 elements per layout")
   group("time")
   print("-- sweeps: buffer size, tile size, run length")
   group("sweep")
end

print(string.format("val-iter: %d OK, %d FAIL, %d INFO, %d s",
                    counts.OK, counts.FAIL, counts.INFO,
                    os.time() - t0))
os.exit(counts.FAIL == 0 and 0 or 1)
