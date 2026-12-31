-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-mkl-link (PLAN.md, phase 0): static MKL (ILP64, sequential) in a
-- module DLL with the static C runtime. Shows the link command, the size
-- of the module, its checks (mkl_checks.lua), which MKL calls block a
-- later mkl_cbwr_set (mkl_cbwr.lua, one process per call) and the load
-- time with the first MKL call (mkl_load.lua, 55 processes). Counts the
-- lines: OK and FAIL are checks, INFO are measurements without an
-- expectation. Exits with 1 if a check failed or a process did not end
-- with code 0.
--
-- Usage: lua val_mkl_link.lua [<ninja> <build dir>]
-- valmod and mklval must be on the C path, e.g.
-- LUA_CPATH_5_5="<build>/validation/?.dll;;" (the CMake target
-- val-mkl-link sets it and passes Ninja and the build directory, or "-"
-- for other generators).

local sep = package.config:sub(1, 1)
local windows = sep == "\\"
local dir = arg[0]:match("^(.*)[/\\]") or "."
local ninja, buildDir = arg[1], arg[2]
local interpreter
do
   local i = -1
   while arg[i - 1] do
      i = i - 1
   end
   interpreter = arg[i]
end

local counts = {OK = 0, FAIL = 0, INFO = 0}
local clock = require("system").monotime
local t0 = clock()

-- MKL calls that block mkl_cbwr_set on the Linux test stand (oneMKL
-- 2026.1, gcc, clang and icx); the others do not
local LINUX_BLOCKS = {
   get_version = true, gemm = true, gesv = true, vmdExp = true,
   dfti_create = true, dfti = true, vsl_newstream = true, vsl = true,
}
local CBWR_OPS = {
   "none", "set_xerbla", "get_version_string", "get_version", "cbwr_get",
   "malloc", "get_max_threads", "mem_stat", "free_buffers", "gemm", "gesv",
   "vmdExp", "dfti_create", "dfti", "vsl_newstream", "vsl",
}
-- numlu calls these at load time (design section 6); they must not block
local LOAD_TIME = {none = true, set_xerbla = true}

local function quote(s)
   return '"' .. s .. '"'
end

local function tagged(tag, text)
   counts[tag] = counts[tag] + 1
   print(tag .. " " .. text)
end

local function check(ok, text)
   tagged(ok and "OK" or "FAIL", text)
end

-- Runs a command; returns its output and exit code
local function run(cmd)
   cmd = cmd .. " 2>&1"
   if windows then
      cmd = '"' .. cmd .. '"' -- cmd.exe strips the outer quotes
   end
   local f = assert(io.popen(cmd))
   local out = f:read("a")
   local _, _, code = f:close()
   return out, code
end

-- Runs a script of this directory, with an environment variable if asked
local function script(name, args, env)
   local cmd = quote(interpreter) .. " " .. quote(dir .. sep .. name)
   if args then
      cmd = cmd .. " " .. args
   end
   if env then
      if windows then
         cmd = 'set "' .. env .. '" && ' .. cmd
      else
         cmd = env .. " " .. cmd
      end
   end
   local out, code = run(cmd)
   if code ~= 0 then
      tagged("FAIL", string.format("%s %s: exit code %s\n%s", name,
                                   args or "", code, out))
   end
   return out
end

local function fileSize(path)
   local f = path and io.open(path, "rb")
   if not f then
      return nil
   end
   local n = f:seek("end")
   f:close()
   return n
end

local mklvalPath = package.searchpath("mklval", package.cpath)
local valmodPath = package.searchpath("valmod", package.cpath)
print(string.format("val-mkl-link: %s, %s", _VERSION,
                    windows and "Windows" or "POSIX"))
print("  mklval     " .. tostring(mklvalPath))
print("  " .. interpreter)

-- 1. Link command (Ninja only)
print("-- link command of mklval")
if ninja and ninja ~= "-" and buildDir then
   local out = run(quote(ninja) .. " -C " .. quote(buildDir)
                      .. " -t commands mklval")
   local link
   for line in out:gmatch("[^\r\n]+") do
      link = line             -- the last command links the module
   end
   link = link or ""
   tagged("INFO", "link: " .. link)
   -- With a response file (@...) the libraries are not on the command
   -- line; the build statement of mklval in build.ninja names them
   local libs = ""
   local f = io.open(buildDir .. sep .. "build.ninja", "r")
   if f then
      local inside = false
      for line in f:lines() do
         if line:match("^build ") then
            inside = line:match("^build validation[/\\]mklval%.")
               and line:match("LINKER") ~= nil
         elseif inside then
            local v = line:match("^%s+LINK_LIBRARIES = (.*)$")
            if v then
               libs = v
            end
         end
      end
      f:close()
   end
   if link:find("@", 1, true) then
      tagged("INFO", "link libraries (response file): " .. libs)
   end
   local low = (link .. " " .. libs):lower()
   for _, lib in ipairs{"mkl_intel_ilp64", "mkl_sequential", "mkl_core"} do
      check(low:find(lib, 1, true) ~= nil, "links " .. lib)
   end
   local others = {}
   for _, lib in ipairs{"mkl_rt", "mkl_intel_lp64", "mkl_intel_thread",
                        "mkl_tbb_thread", "mkl_gnu_thread", "iomp5",
                        "tbb12"} do
      if low:find(lib, 1, true) then
         others[#others + 1] = lib
      end
   end
   check(#others == 0, "links no dynamic, LP64 or threaded MKL library"
            .. (#others == 0 and "" or ": " .. table.concat(others, " ")))
else
   tagged("INFO", "link: not a Ninja build; see "
             .. "cmake --build <build> --target mklval -v")
end

-- 2. Size
print("-- size")
local size, vsize = fileSize(mklvalPath), fileSize(valmodPath)
check(size ~= nil, "mklval found on the C path")
if size then
   tagged("INFO", string.format("mklval %d bytes (%.1f MB), valmod without "
                                   .. "MKL %d bytes", size,
                                size / 2 ^ 20, vsize or -1))
end

-- 3. Checks in one process
print("-- checks")
local out = script("mkl_checks.lua")
for line in out:gmatch("[^\r\n]+") do
   local tag, text = line:match("^(%u+) (.*)$")
   if counts[tag] then
      tagged(tag, text)
   else
      print(line)
   end
end

-- 4. mkl_cbwr_set after one call, one process per call
print("-- mkl_cbwr_set(MKL_CBWR_COMPATIBLE) after one MKL call")
for _, op in ipairs(CBWR_OPS) do
   local res = script("mkl_cbwr.lua", op)
   local status, before, after = res:match("CBWR %S+ (%-?%d+) (%-?%d+) "
                                              .. "(%-?%d+)")
   status = tonumber(status)
   if status == nil then
      tagged("FAIL", op .. ": no result\n" .. res)
   else
      local blocks = status ~= 0
      local text = string.format("%-18s %s (status %d, mkl_cbwr_get %s "
                                    .. "-> %s)", op,
                                 blocks and "blocks" or "does not block",
                                 status, before, after)
      if LOAD_TIME[op] then
         check(not blocks, text)
      else
         local same = blocks == (LINUX_BLOCKS[op] == true)
         tagged("INFO", text .. (same and ", as on Linux"
                                    or ", DIFFERENT from Linux"))
      end
      local gemm = res:match("GEMM (%a+)")
      if gemm then
         check(gemm == "ok", op .. ": dgemm right after mkl_cbwr_set")
      end
   end
end
do
   local res = script("mkl_cbwr.lua", "none", "MKL_CBWR=COMPATIBLE")
   local status, before = res:match("CBWR none (%-?%d+) (%-?%d+)")
   check(tonumber(before) == 3, "MKL_CBWR=COMPATIBLE in the environment: "
            .. "mkl_cbwr_get " .. tostring(before)
            .. " (MKL_CBWR_COMPATIBLE = 3), mkl_cbwr_set "
            .. tostring(status))
end

-- 5. Load time and first MKL call: 11 rounds of one process per call,
-- the very first process reported on its own (the file cache may still
-- be cold after the build)
local LOAD_OPS = {"gemm", "gesv", "vmdExp", "dfti", "vsl"}
print("-- load time and first MKL call (" .. 11 * #LOAD_OPS
         .. " processes)")
local loads = {lcomplex = {}, mklval = {}}
local calls = {}
for _, op in ipairs(LOAD_OPS) do
   calls[op] = {first = {}, second = {}}
end
local firstProcess = true
for _ = 1, 11 do
   for _, op in ipairs(LOAD_OPS) do
      local res = script("mkl_load.lua", op)
      local r, m = res:match("LOAD (%S+) (%S+)")
      local first, second = res:match("CALL %S+ (%S+) (%S+)")
      if not (r and first) then
         tagged("FAIL", "mkl_load.lua " .. op .. ": no result\n" .. res)
      elseif firstProcess then
         firstProcess = false
         tagged("INFO", string.format("first process: require lcomplex "
                                         .. "%.3f ms, mklval %.3f ms",
                                      1e3 * tonumber(r), 1e3 * tonumber(m)))
      else
         if tonumber(r) >= 0 then
            table.insert(loads.lcomplex, tonumber(r))
         end
         table.insert(loads.mklval, tonumber(m))
         table.insert(calls[op].first, tonumber(first))
         table.insert(calls[op].second, tonumber(second))
      end
   end
end

local function stats(t)
   table.sort(t)
   if #t == 0 then
      return "no data"
   end
   return string.format("min %.3f, median %.3f, max %.3f ms", 1e3 * t[1],
                        1e3 * t[(#t + 1) // 2], 1e3 * t[#t])
end

tagged("INFO", "require \"lcomplex\" (no MKL): "
          .. stats(loads.lcomplex))
tagged("INFO", "require \"mklval\":            " .. stats(loads.mklval))
for _, op in ipairs(LOAD_OPS) do
   tagged("INFO", string.format("%-6s as first MKL call: %s", op,
                                stats(calls[op].first)))
   tagged("INFO", string.format("%-6s second call:       %s", op,
                                stats(calls[op].second)))
end

print(string.format("val-mkl-link: %d OK, %d FAIL, %d INFO, %.0f s",
                    counts.OK, counts.FAIL, counts.INFO, clock() - t0))
os.exit(counts.FAIL == 0 and 0 or 1)
