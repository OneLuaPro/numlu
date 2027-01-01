-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- valrun.lua - what the validation scripts share (task val-port, design
-- section 16, #269). Every script loads it from its own directory:
--
--   local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
--
-- It puts the module under test, numlu/testing.lua and the helper modules
-- in front of package.cpath and package.path. The CTest tests name them
-- (validation/CMakeLists.txt):
--
--   NUMLU_VAL_CMOD      the directory of numlu.so or numlu.dll
--   NUMLU_VAL_HOOKS     that of the test copy with the test functions
--   NUMLU_VAL_FAILSTEP  that of the test copy whose loading fails
--   NUMLU_VAL_LMOD      the directory that holds numlu/testing.lua
--   NUMLU_VAL_DIR       the directory of valmod and fowner
--   NUMLU_VAL_FULL      1: the long measurements; otherwise the scripts
--                       take short loops, enough for the checks
--
-- A script val_<name>.lua is a runner: it runs every case in a process of
-- its own, because lanes.configure, the once function and the loading
-- order need a fresh one. The cases print lines that start with OK or
-- FAIL (checks) or INFO (measurements without an expectation); the
-- runner shows and counts them. It exits with 1 if a check failed or a
-- process did not end with code 0, with 77 (skipped) if lanes is needed
-- and not installed next to the interpreter.

local val = {}

local sep = package.config:sub(1, 1)
val.sep = sep
val.windows = sep == "\\"
val.dir = arg[0]:match("^(.*)[/\\]") or "."
val.suffix = val.windows and ".dll" or ".so"
val.full = os.getenv("NUMLU_VAL_FULL") == "1"
do
   local i = -1
   while arg[i - 1] do
      i = i - 1
   end
   val.interpreter = arg[i]
end

-- The directory in the environment variable name, with native separators
-- (LoadLibraryExA needs them)
function val.directory(name)
   local v = os.getenv(name)
   if not v or v == "" then
      error("valrun: the environment variable " .. name .. " is not set; "
               .. "run ctest -L validation", 0)
   end
   return (v:gsub("[/\\]", sep):gsub("[/\\]$", ""))
end

-- Puts the module in the directory of an environment variable in front
function val.use(name)
   package.cpath = val.directory(name) .. sep .. "?" .. val.suffix .. ";"
      .. package.cpath
end

val.use("NUMLU_VAL_DIR")
val.use("NUMLU_VAL_CMOD")
package.path = val.directory("NUMLU_VAL_LMOD") .. sep .. "?.lua;"
   .. package.path

-- n in a full run, otherwise the short count
function val.count(short, n)
   return val.full and n or short
end

-- Seconds after which a Linda operation of a script gives up: longer than
-- any lane needs, so that a lane that has failed fails the script instead
-- of blocking it
val.wait = 20

-- ------------------------------------------------------------------
-- Lines
-- ------------------------------------------------------------------

local counts = {OK = 0, FAIL = 0, INFO = 0}

local function line(tag, text)
   counts[tag] = counts[tag] + 1
   print((tag == "OK" and "OK   " or tag .. " ") .. text)
end

function val.check(ok, text)
   line(ok and "OK" or "FAIL", text)
   return ok
end

function val.info(text)
   line("INFO", text)
end

-- The number of failed checks of this process so far, for a script that
-- CTest also runs without a runner
function val.failed()
   return counts.FAIL
end

-- An error message without its position and the rest of its lines
function val.message(err)
   return (tostring(err):gsub("^.-:%d+: ", ""):gsub("\n.*", " ..."))
end

-- ------------------------------------------------------------------
-- Arrays and elements
-- ------------------------------------------------------------------

function val.collect()
   for _ = 1, 4 do
      collectgarbage()
   end
end

-- The sum of the elements in Lua, until numlu has reductions. A function
-- without upvalues, so lanes can pass it to a lane.
function val.sum(A)
   local s = 0
   for k = 1, #A do
      s = s + A[k]
   end
   return s
end

-- The parts of a Lua number or an lcomplex value
function val.parts(v)
   if math.type(v) then
      return v + 0.0, 0.0
   end
   return v:real(), v:imag()
end

-- Two floats: 0 the same bits, 1 both NaN with other bits (IEEE leaves the
-- sign and the payload of a NaN open), 2 different
function val.compare(x, y)
   if x == y then
      return (x ~= 0 or 1 / x == 1 / y) and 0 or 2
   end
   if x ~= x and y ~= y then
      return string.pack("<d", x) == string.pack("<d", y) and 0 or 1
   end
   return 2
end

local specialValues = {
   0.0, -0.0, 1.0, -1.0, math.huge, -math.huge, 0.0 / 0.0,
   0x1.fffffffffffffp+1023, -0x1.fffffffffffffp+1023,
   0x1p-1022, 0x1p-1074, -0x0.fffffffffffffp-1022, 1e308, 0.5, 2.0, 0.1,
}

-- A complex128 array of n elements whose parts are random, the same for a
-- seed on every system (splitmix64). kind: "unit" uniform in [-1, 1),
-- "wide" normal numbers of any exponent, "special" one half special values
-- and the other of very different size, "bits" any bit pattern
function val.random(n, seed, kind)
   local function bits()
      seed = seed + 0x9e3779b97f4a7c15
      local z = (seed ~ (seed >> 30)) * 0xbf58476d1ce4e5b9
      z = (z ~ (z >> 27)) * 0x94d049bb133111eb
      return z ~ (z >> 31)
   end
   local function double(u)
      return (string.unpack("<d", string.pack("<i8", u)))
   end
   local function part()
      local u = bits()
      if kind == "bits" then
         return double(u)
      elseif kind == "wide" then
         local e = 1 + (bits() >> 1) % 2046   -- the exponent field
         return double((u & 0x800fffffffffffff) | (e << 52))
      end
      local unit = (u >> 11) * 0x1p-52 - 1.0
      if kind == "unit" then
         return unit
      elseif u & 1 == 1 then
         return specialValues[(u >> 1) % #specialValues + 1]
      end
      return unit * 2.0^((bits() >> 1) % 81 - 40)
   end
   local Z = require("numlu").zeros({n}, {dtype = "complex128"})
   local re, im = Z:real(), Z:imag()
   for k = 1, n do
      re[k] = part()
      im[k] = part()
   end
   return Z
end

-- ------------------------------------------------------------------
-- Processes
-- ------------------------------------------------------------------

local function quote(s)
   return '"' .. s .. '"'
end

function val.shell(cmd)
   if val.windows then
      cmd = '"' .. cmd .. '"'   -- cmd.exe strips the outer quotes
   end
   return cmd
end

-- Runs a script of this directory in a new process; shows its output and
-- counts its lines. Returns the output (stdout and stderr) and the exit
-- code.
function val.step(script, ...)
   local cmd = quote(val.interpreter) .. " "
      .. quote(val.dir .. sep .. script)
   for _, a in ipairs{...} do
      cmd = cmd .. " " .. quote(a)
   end
   local f = assert(io.popen(val.shell(cmd .. " 2>&1")))
   local out = f:read("a"):gsub("\r", "")
   local _, _, code = f:close()
   for text in out:gmatch("[^\n]+") do
      local tag = text:match("^(%u+) ")
      if counts[tag] then
         counts[tag] = counts[tag] + 1
      end
      print(text)
   end
   if code ~= 0 then
      line("FAIL", string.format("%s %s: exit code %s", script,
                                 table.concat({...}, " "), code))
   end
   io.stdout:flush()
   return out, code
end

function val.section(text)
   print("\n== " .. text)
   io.stdout:flush()
end

-- Starts a runner: prints what it tests; without the modules it needs it
-- ends the process
function val.start(name, ...)
   print(string.format("%s: %s, %s, %s", name, _VERSION,
                       val.windows and "Windows" or "POSIX",
                       val.full and "full run" or "short run"))
   print("  " .. val.interpreter)
   for _, module in ipairs{...} do
      local file = package.searchpath(module, package.cpath)
      print(string.format("  %-10s %s", module, tostring(file)))
      if not file and module == "lanes_core" then
         print(name .. ": skipped, lanes is not installed next to the "
                  .. "interpreter")
         os.exit(77)
      elseif not file then
         line("FAIL", module .. " is not on the C path")
         os.exit(1)
      end
   end
   val.name, val.t0 = name, os.time()
end

-- Ends a runner
function val.finish()
   print(string.format("\n%s: %d OK, %d FAIL, %d INFO in %d s", val.name,
                       counts.OK, counts.FAIL, counts.INFO,
                       os.difftime(os.time(), val.t0)))
   os.exit(counts.FAIL == 0 and counts.OK > 0 and 0 or 1)
end

return val
