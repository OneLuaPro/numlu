-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-mkl-threads (PLAN.md, phase 0): many lanes started one after
-- another compute with statically linked MKL and end. Does MKL lose the
-- buffers it keeps per thread (Windows: no DllMain of MKL), and which
-- remedy works? Each variant of mkl_threads.lua runs in a process of its
-- own; this runner reads its samples (mkl_mem_stat and the memory of the
-- process every `every` lanes) and judges the growth per lane from the
-- slope of a least-squares line over the samples after the first 20 %.
-- Counts the lines: OK and FAIL are checks, INFO are measurements
-- without an expectation. Exits with 1 if a check failed or a process
-- did not end with code 0.
--
-- Usage: lua val_mkl_threads.lua [count] [order]
-- mtval must be on the C path, e.g. LUA_CPATH_5_5="<build>/validation/
-- ?.dll;;" (the CMake target val-mkl-threads sets it).

local sep = package.config:sub(1, 1)
local windows = sep == "\\"
local dir = arg[0]:match("^(.*)[/\\]") or "."
local COUNT = math.tointeger(tonumber(arg[1])) or 1000
local ORDER = math.tointeger(tonumber(arg[2])) or 128
local EVERY = math.max(COUNT // 20, 1)
-- Growth per thread above which memory counts as lost: a lost MKL pool
-- holds megabytes (measured: 4.3 MB after one round of order 128)
local LIMIT = 4096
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

-- Runs mkl_threads.lua with the given arguments; returns the samples
-- {done, memstat, buffers, private, ws, threads, handles, heap} and the
-- results R as a table, or nil after a FAIL line
local function child(...)
   local args = table.concat({...}, " ")
   local out, code = run(quote(interpreter) .. " "
                            .. quote(dir .. sep .. "mkl_threads.lua")
                            .. " " .. args)
   if code ~= 0 then
      tagged("FAIL", string.format("mkl_threads.lua %s: exit code %s\n%s",
                                   args, code, out))
      return nil
   end
   local samples, r = {}, {}
   for line in out:gmatch("[^\r\n]+") do
      if line:match("^S ") then
         local s = {}
         for v in line:gmatch("%-?%d+") do
            s[#s + 1] = math.tointeger(tonumber(v))
         end
         samples[#samples + 1] = s
      else
         local k, v = line:match("^R (%S+) (.*)$")
         if k then
            r[k] = tonumber(v) or v
         end
      end
   end
   return samples, r, out
end

-- Least-squares slope of column col over the samples after 20 %
local function slope(samples, col)
   local n, sx, sy, sxx, sxy = 0, 0, 0, 0, 0
   for _, s in ipairs(samples) do
      if s[1] >= COUNT // 5 and s[col] >= 0 then
         local x, y = s[1], s[col]
         n, sx, sy = n + 1, sx + x, sy + y
         sxx, sxy = sxx + x * x, sxy + x * y
      end
   end
   if n < 2 or n * sxx == sx * sx then
      return nil
   end
   return (n * sxy - sx * sy) / (n * sxx - sx * sx)
end

local function kb(x)
   return x and string.format("%.2f KB", x / 1024) or "n/a"
end

local function mb(x)
   return x and x >= 0 and string.format("%.1f MB", x / 1048576) or "n/a"
end

print(string.format("val-mkl-threads: %s, %s, %d threads per variant, "
                       .. "order %d, sample every %d", _VERSION,
                    windows and "Windows" or "POSIX", COUNT, ORDER, EVERY))
print("  mtval      "
         .. tostring(package.searchpath("mtval", package.cpath)))
print("  " .. interpreter)

-- 1. mkl_cbwr_set after the service calls of a remedy (fresh process
-- each): they must not block it, as numlu would call them at load time
-- or in every lane; one round of work does (counter-check)
print("-- mkl_cbwr_set after the service calls")
for _, op in ipairs{"none", "disable_fast_mm", "thread_free_buffers",
                    "free_buffers", "mem_stat", "peak_enable", "work"} do
   local _, r = child("cbwr", op)
   if r then
      if op == "work" then
         check(r.cbwr ~= 0, "mkl_cbwr_set after one round of work is "
                  .. "blocked (counter-check), status " .. tostring(r.cbwr))
      else
         check(r.cbwr == 0, string.format("mkl_cbwr_set after %s: "
                                             .. "status %s", op,
                                          tostring(r.cbwr)))
      end
   end
end

-- 2. The variants
local VARIANTS = {
   {"lanes", "lanes without MKL work"},
   {"plain", "MKL work, nothing else"},
   {"close", "mkl_thread_free_buffers in __gc at state close"},
   {"mainfree", "main state calls mkl_free_buffers after each lane"},
   {"free", "mkl_thread_free_buffers at the end of the lane body"},
   {"hook", "thread-exit hook calls mkl_thread_free_buffers"},
   {"nofastmm", "mkl_disable_fast_mm once in the main state"},
   {"raw", "native threads, no lanes"},
   {"rawhook", "native threads with the thread-exit hook"},
}
-- Expected growth: on Linux MKL frees the buffers of a thread when it
-- ends, nothing grows; statically linked on Windows it keeps them (design
-- section 15, M4), so there the variants without a working remedy grow.
-- mainfree frees from the main state; it is not a remedy numlu can use
-- (design #230), its result is only shown.
local GROWS_ON_WINDOWS = {plain = true, close = true, raw = true}
local results = {}

for _, v in ipairs(VARIANTS) do
   local name, what = v[1], v[2]
   print(string.format("-- %s: %s", name, what))
   local samples, r = child(name, COUNT, ORDER, EVERY)
   if samples then
      local first, last = samples[1], samples[#samples]
      local maxMem, maxThreads = 0, 0
      for _, s in ipairs(samples) do
         maxMem = math.max(maxMem, s[2])
         maxThreads = math.max(maxThreads, s[6] - first[6])
      end
      local res = {
         memLast = last[2], memMax = maxMem,
         priv = slope(samples, 4), ws = slope(samples, 5),
         heap = slope(samples, 8), handles = last[7] - first[7],
         privTotal = last[4] - first[4],
      }
      results[name] = res
      check(#samples == COUNT // EVERY + 1 and r.count == COUNT,
            string.format("%s: %d threads, %d samples", name,
                          r.count or -1, #samples))
      check(r.failed == 0, string.format("%s: work right in every thread "
                                            .. "(%s failed)", name,
                                         tostring(r.failed)))
      -- A thread per lane must not stay; a pool thread of the system may
      -- (Windows), so up to 2 more threads than at the start count as ended
      check(maxThreads <= 2, string.format(
               "%s: no thread stays behind (at most %d more threads than "
                  .. "at the start, longest wait %.1f ms)", name, maxThreads,
               r.settle_max_ms or -1))
      check(res.handles <= 16, string.format("%s: handles %d -> %d", name,
                                             first[7], last[7]))
      tagged("INFO", string.format(
                "%s: %.3f ms per thread; mkl_mem_stat at the end %d bytes "
                   .. "(max %d); private %s -> %s (%s per thread), working"
                   .. " set %s per thread, heap %s per thread", name,
                r.ms_per_thread or -1, res.memLast, res.memMax,
                mb(first[4]), mb(last[4]), kb(res.priv), kb(res.ws),
                kb(res.heap)))
      if name == "lanes" then
         check(res.priv and res.priv < LIMIT,
               "lanes alone: private memory grows less than "
                  .. kb(LIMIT) .. " per lane (" .. kb(res.priv) .. ")")
      else
         local base = results.lanes and results.lanes.priv or 0
         local excess = res.priv and res.priv - (name:match("^raw") and 0
                                                    or base)
         local grows = res.memLast > 0 or excess == nil or excess >= LIMIT
         local verdict = string.format(
            "%s: %s (mkl_mem_stat %d bytes after %d threads, private %s "
               .. "per thread beyond %s)", name,
            grows and "MKL memory grows" or "nothing grows", res.memLast,
            COUNT, kb(excess), name:match("^raw") and "zero"
               or "lanes alone")
         if name == "mainfree" then
            tagged("INFO", verdict)
         elseif windows and GROWS_ON_WINDOWS[name] then
            check(grows, verdict .. " (expected on Windows, M4)")
         else
            check(not grows, verdict)
         end
         res.grows = grows
      end
      if name ~= "raw" and name ~= "rawhook" and name ~= "lanes" then
         tagged("INFO", string.format("%s: a lane holds %d bytes in %d "
                                         .. "MKL buffers after its work",
                                      name, r.lane_memstat or -1,
                                      r.lane_buffers or -1))
      end
      if name == "close" then
         check(r.closes == COUNT, string.format(
                  "close: %s lane states closed", tostring(r.closes)))
         tagged("INFO", string.format(
                   "close: %d of %d joined lane states closed in the lane's"
                      .. " own thread (the others in the joining thread, "
                      .. "where mkl_thread_free_buffers frees nothing of "
                      .. "the lane)", r.closesame or -1, COUNT))
      end
      if name == "hook" or name == "rawhook" then
         check(r.hookruns == COUNT, string.format(
                  "%s: the hook ran at the end of %s of %d threads", name,
                  tostring(r.hookruns), COUNT))
      end
      if name == "nofastmm" then
         check(r.disablefastmm == 1, "mkl_disable_fast_mm() returned "
                  .. tostring(r.disablefastmm))
         check(r.lane_memstat == 0, string.format(
                  "nofastmm: a lane holds no MKL buffer after its work "
                     .. "(%s bytes)", tostring(r.lane_memstat)))
      end
   end
end

-- 3. Cost of the remedies: one round of work in the main thread, median
-- of three processes per case
print("-- cost of one round of work in one thread (median of 3 processes)")
for _, o in ipairs{{16, 2000}, {64, 300}, {256, 20}} do
   local line = {}
   for _, how in ipairs{"fastmm", "nofastmm", "threadfree", "hook"} do
      local t = {}
      for _ = 1, 3 do
         local _, r = child("cost", how, o[1], o[2])
         if r and r.us then
            t[#t + 1] = r.us
         end
      end
      table.sort(t)
      line[#line + 1] = string.format("%s %.1f", how, t[2] or -1)
   end
   tagged("INFO", string.format("order %d: %s us", o[1],
                                table.concat(line, ", ")))
end

print(string.format("val-mkl-threads: %d OK, %d FAIL, %d INFO, %.0f s",
                    counts.OK, counts.FAIL, counts.INFO, clock() - t0))
os.exit(counts.FAIL == 0 and 0 or 1)
