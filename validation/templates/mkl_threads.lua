-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-mkl-threads: one variant in a process of its own (the runner
-- val_mkl_threads.lua starts it). Starts count lanes (or native threads)
-- one after another; each computes with MKL (mtval.work: dgemm, dgesv,
-- vmdExp, DFTI, VSL with matrices of the given order) and ends. Every
-- `every` threads the process collects twice, waits until its thread
-- count is back at the start value (at most 0.25 s: on Windows a pool
-- thread of the system can stay for about a minute after the first lane)
-- and prints a sample of mkl_mem_stat and of the process memory
-- (mtval.proc). The time per thread leaves the samples out.
--
-- Variants:
--   lanes     lanes without MKL work (what lanes itself leaves behind)
--   plain     MKL work, nothing else
--   free      mkl_thread_free_buffers() at the end of the lane body
--   close     mkl_thread_free_buffers() in a __gc that runs when the
--             lane's Lua state closes
--   hook      thread-exit hook armed before the work (FlsAlloc callback,
--             pthread key destructor) calls mkl_thread_free_buffers()
--   nofastmm  mkl_disable_fast_mm() once in the main state first
--   mainfree  the main state calls mkl_free_buffers() after each lane
--   raw       native threads (CreateThread, pthread_create), no lanes
--   rawhook   native threads with the thread-exit hook
-- Every lane anchors a sentinel (mtval.sentinel) that counts whether
-- its state closes in the lane's own thread.
--
--   cbwr <op>          a service call, then mkl_cbwr_set (fresh process)
--   cost <how> [order] [reps]
--                      time of mtval.work in the main thread; how is
--                      fastmm, nofastmm, threadfree (after every call)
--                      or hook
--
-- Usage: lua mkl_threads.lua <variant> [count] [order] [every]
-- Output: lines "S <threads done> <mem_stat bytes> <buffers> <private>
-- <ws> <threads> <handles> <heap>" and "R <key> <value>".

local variant = arg[1] or "plain"
local m = require("mtval")

local function R(key, value)
   print("R " .. key .. " " .. tostring(value))
end

if variant == "cbwr" then
   R("cbwr", m.cbwrafter(arg[2] or "none"))
   return
end

if variant == "cost" then
   local how = arg[2] or "fastmm"
   local order = math.tointeger(tonumber(arg[3])) or 64
   local reps = math.tointeger(tonumber(arg[4])) or 200
   if how == "nofastmm" then
      R("disablefastmm", m.disablefastmm())
   end
   local hook = how == "hook"
   m.work(order, hook)
   local t0 = m.clock()
   for _ = 1, reps do
      m.work(order, hook)
      if how == "threadfree" then
         m.threadfree()
      end
   end
   R("us", (m.clock() - t0) / reps * 1e6)
   R("memstat", (m.memstat()))
   return
end

local count = math.tointeger(tonumber(arg[2])) or 1000
local order = math.tointeger(tonumber(arg[3])) or 128
local every = math.tointeger(tonumber(arg[4])) or 50
local raw = variant == "raw" or variant == "rawhook"

local lanes = require("lanes").configure()
lanes.require("mtval")

if variant == "nofastmm" then
   R("disablefastmm", m.disablefastmm())
end

local function body(v, n)
   local mt = require("mtval")
   mt.sentinel(v == "close")
   if v == "lanes" then
      return true, 0, 0, 0
   end
   local ok, resid, bytes, buffers = mt.work(n, v == "hook")
   if v == "free" then
      mt.threadfree()
   end
   return ok, resid, bytes, buffers
end
local gen = lanes.gen("*", {required = {"mtval"}}, body)

local failed, done = 0, 0
local laneBytes, laneBuffers = 0, 0

local function runOne()
   local h = gen(variant, order)
   local st, ok, _, bytes, buffers = h:join()
   if not (st and ok) then
      failed = failed + 1
      if failed <= 3 then
         io.stderr:write("lane failed: ", tostring(ok), "\n")
      end
   end
   laneBytes, laneBuffers = bytes or 0, buffers or 0
   h = nil -- luacheck: ignore (dropped so that collect frees it)
   if variant == "mainfree" then
      m.freebuffers()
   end
end

local startThreads
local settleMax = 0

-- Waits until the native threads have ended (at most 0.25 s)
local function settle()
   collectgarbage()
   collectgarbage()
   local t0 = m.clock()
   local p = m.proc()
   while p.threads and startThreads and p.threads > startThreads
      and m.clock() - t0 < 0.25 do
      lanes.sleep(0.001)
      collectgarbage()
      p = m.proc()
   end
   settleMax = math.max(settleMax, m.clock() - t0)
   return p
end

local function sample()
   local p = settle()
   local bytes, buffers = m.memstat()
   print(string.format("S %d %d %d %d %d %d %d %d", done, bytes, buffers,
                       p.private or -1, p.ws or -1, p.threads or -1,
                       p.handles or -1, p.heap or -1))
   return p
end

startThreads = m.proc().threads
sample()
local elapsed = 0
while done < count do
   local k = math.min(every, count - done)
   local t0 = m.clock()
   if raw then
      failed = failed + m.threads(k, order, variant == "rawhook")
   else
      for _ = 1, k do
         runOne()
      end
   end
   elapsed = elapsed + (m.clock() - t0)
   done = done + k
   sample()
end

local s = m.stats()
R("count", count)
R("failed", failed)
R("ms_per_thread", elapsed / count * 1000)
R("settle_max_ms", settleMax * 1000)
R("lane_memstat", laneBytes)
R("lane_buffers", laneBuffers)
R("closes", s.closes)
R("closesame", s.closesame)
R("hookruns", s.hookruns)
R("threadsrun", s.threadsrun)
