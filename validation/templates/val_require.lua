-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-require (PLAN.md, phase 0): simultaneous require "numlu" in many
-- lanes and threads. luaopen_numlu runs its process-wide step
-- (mkl_set_xerbla, the pin of the own DLL, the key of the thread-exit
-- hook, on Linux the "C" locale) through the once function of the
-- portability header: InitOnceExecuteOnce on Windows, call_once
-- elsewhere (design section 6, #88, #91, #164). The module reqval
-- stands in for numlu, reqval.tools measures (see reqval.c). Every part
-- runs in a fresh process, so that the step has not run yet:
--
--   lanes      16 lanes at once with required = {"reqval"}, then 16 with
--              require in the lane body: the step runs once, every lane
--              sees it complete; how many luaopen run at the same time
--   loadlib    16 lanes at once that open the module with package.loadlib
--   threads    64 native threads, each with its own Lua state, all
--              require at once after a barrier, then 64 more
--   universes  4 native threads, each with its own lanes (its own lanes
--              universe), each starting 8 lanes that require
--   naive      counter-check: an atomic_flag test instead of the once
--              function (the pattern of the earlier templates) lets
--              callers go on before the step has finished
--   fail       the step fails (one process per step): every require
--              raises the same error, also later ones and in a lane
--   mkl        after simultaneous requires mkl_cbwr_set still works; the
--              own xerbla is in effect in every lane, MKL prints nothing;
--              the thread-exit hook runs in every lane that armed it; a
--              process without the step as the counter-check
--   stress     the once function alone: many threads on many fresh flags
--   jump       counter-check: a once function left by a Lua error
--   cost       time of the once function after its function has run
--
-- Counts the lines: OK and FAIL are checks, INFO are measurements
-- without an expectation. Exits with 1 if a check failed.
--
-- Usage: lua val_require.lua [part]...
--   part: lanes, loadlib, threads, universes, naive, fail, mkl, stress,
--         jump, cost (default: all)
-- reqval must be on the C path, e.g. LUA_CPATH_5_5="<build>/validation/
-- ?.dll;;" (the CMake target val-require sets it).
-- Internal: lua val_require.lua child <part> [arg] runs one part.

local sep = package.config:sub(1, 1)
local windows = sep == "\\"
local PARTS = {"lanes", "loadlib", "threads", "universes", "naive",
               "fail", "mkl", "stress", "jump", "cost"}

local counts = {OK = 0, FAIL = 0, INFO = 0}

local function tagged(tag, text)
   counts[tag] = counts[tag] + 1
   print(tag .. " " .. text)
end

local function check(ok, text)
   tagged(ok and "OK" or "FAIL", text)
   return ok
end

local function info(text)
   tagged("INFO", text)
end

-- ------------------------------------------------------------------
-- Helpers of the parts (run in the child process)
-- ------------------------------------------------------------------

local function getLanes()
   return require("lanes").configure()
end

-- Joins the lanes; returns the first result of each, or false and the
-- error
local function joinAll(hs)
   local res, errs = {}, {}
   for i, h in ipairs(hs) do
      local ok, a = h:join()
      if ok then
         res[i] = a
      else
         res[i], errs[#errs + 1] = false, tostring(a)
      end
   end
   return res, errs
end

local function countTrue(t, n)
   local c = 0
   for i = 1, n do
      if t[i] == true or t[i] == "true" then
         c = c + 1
      end
   end
   return c
end

-- The checks every simultaneous require ends with
local function stepChecks(s, opens, what)
   check(s.initruns == 1, string.format("%s: the step ran %d time(s)",
                                        what, s.initruns))
   check(s.opens == opens, string.format("%s: luaopen_reqval ran %d "
                                            .. "times (expected %d)",
                                         what, s.opens, opens))
   check(s.incomplete == 0, string.format("%s: %d opens saw the step "
                                             .. "unfinished", what,
                                          s.incomplete))
   check(s.result == "none" and s.pinned == 1 and s.hook == 1
            and s.locale == 1,
         string.format("%s: step result %s, pinned %s, hook key %s, "
                          .. "locale %s", what, tostring(s.result),
                       tostring(s.pinned), tostring(s.hook),
                       tostring(s.locale)))
end

local REQUIRE_CHUNK = [[
local r = require("reqval")
return tostring(r.ready)
]]

local run = {}

function run.lanes(t)
   t.config{opendelay = 20, initdelay = 50}
   local lanes = getLanes()
   local g1 = lanes.gen("*", {required = {"reqval"}}, function()
      return package.loaded.reqval.ready
   end)
   local t0 = lanes.now_secs()
   local hs = {}
   for i = 1, 16 do
      hs[i] = g1()
   end
   local res, errs = joinAll(hs)
   local wall = lanes.now_secs() - t0
   check(countTrue(res, 16) == 16 and #errs == 0, string.format(
            "16 lanes with required = {\"reqval\"} at once: %d see the "
               .. "step complete, %d errors %s", countTrue(res, 16),
            #errs, table.concat(errs, "; ")))
   local s = t.stats()
   stepChecks(s, 16, "16 lanes")
   check(s.maxinflight == 1, string.format(
            "lanes serializes require in one universe: at most %d "
               .. "luaopen_reqval at the same time", s.maxinflight))
   info(string.format("16 lanes: longest wait in the once function "
                         .. "%.1f ms, all 16 took %.0f ms (16 x 20 ms "
                         .. "before the once function + 50 ms in the "
                         .. "step if serialized)", s.maxwait,
                      wall * 1000))
   local g2 = lanes.gen("*", function()
      return require("reqval").ready
   end)
   hs = {}
   for i = 1, 16 do
      hs[i] = g2()
   end
   res, errs = joinAll(hs)
   check(countTrue(res, 16) == 16 and #errs == 0, string.format(
            "16 more lanes with require in the body: %d see the step "
               .. "complete, %d errors", countTrue(res, 16), #errs))
   s = t.stats()
   stepChecks(s, 32, "32 lanes")
   check(s.maxinflight == 1, string.format(
            "also with require in the lane body at most %d at once",
            s.maxinflight))
   local r = lanes.require("reqval")
   check(r.ready and t.stats().initruns == 1,
         "lanes.require \"reqval\" in the main state afterwards: ready, "
            .. "the step still ran once")
end

function run.loadlib(t)
   t.config{opendelay = 20, initdelay = 50}
   local lanes = getLanes()
   local path = assert(package.searchpath("reqval", package.cpath))
   local g = lanes.gen("*", function(p)
      local r = assert(package.loadlib(p, "luaopen_reqval"))()
      return r.ready, r.waitms
   end)
   local hs = {}
   for i = 1, 16 do
      hs[i] = g(path)
   end
   local waited, ready, errs = 0, 0, {}
   for i = 1, 16 do
      local ok, a, w = hs[i]:join()
      if not ok then
         errs[#errs + 1] = tostring(a)
      else
         if a then
            ready = ready + 1
         end
         if w >= 10 then
            waited = waited + 1
         end
      end
   end
   check(ready == 16 and #errs == 0, string.format(
            "16 lanes with package.loadlib at once: %d see the step "
               .. "complete, %d errors %s", ready, #errs,
            table.concat(errs, "; ")))
   local s = t.stats()
   stepChecks(s, 16, "16 lanes with package.loadlib")
   check(s.maxinflight > 1, string.format(
            "package.loadlib bypasses the serialized require: %d "
               .. "luaopen_reqval at the same time", s.maxinflight))
   info(string.format("%d of 16 lanes waited at least 10 ms in the once "
                         .. "function for the step of another lane "
                         .. "(longest %.1f ms)", waited, s.maxwait))
end

function run.threads(t)
   t.config{opendelay = 20, initdelay = 50}
   local r = t.threads(64, REQUIRE_CHUNK)
   check(countTrue(r, 64) == 64, string.format(
            "64 native threads with their own state, require at once: %d "
               .. "see the step complete%s", countTrue(r, 64),
            r[65] and ", error " .. tostring(r[65]) or ""))
   local s = t.stats()
   stepChecks(s, 64, "64 threads")
   check(s.maxinflight > 1, string.format(
            "threads with their own state are not serialized: %d "
               .. "luaopen_reqval at the same time", s.maxinflight))
   info(string.format("64 threads: longest wait in the once function "
                         .. "%.1f ms", s.maxwait))
   t.config{initdelay = 50}
   r = t.threads(64, REQUIRE_CHUNK)
   s = t.stats()
   check(countTrue(r, 64) == 64 and s.initruns == 1 and s.opens == 128,
         string.format("64 threads more, after the first states were "
                          .. "closed: %d ready, the step ran %d time(s), "
                          .. "%d opens", countTrue(r, 64), s.initruns,
                       s.opens))
end

function run.universes(t)
   t.config{opendelay = 10, initdelay = 50}
   local r = t.threads(4, [[
local k = ...
local lanes = require("lanes").configure()
local g = lanes.gen("*", {required = {"reqval"}}, function()
   return package.loaded.reqval.ready
end)
local hs = {}
for i = 1, 8 do
   hs[i] = g()
end
local n = 0
for i = 1, 8 do
   local ok, ready = hs[i]:join()
   if ok and ready then
      n = n + 1
   end
end
return k .. ":" .. n
]])
   local good = 0
   for k = 1, 4 do
      if r[k] == k .. ":8" then
         good = good + 1
      end
   end
   check(good == 4, string.format(
            "4 threads with their own lanes, 8 lanes each: %d of 4 "
               .. "universes with 8 ready lanes (%s)", good,
            table.concat({tostring(r[1]), tostring(r[2]), tostring(r[3]),
                          tostring(r[4]), tostring(r[5])}, " ")))
   local s = t.stats()
   stepChecks(s, 32, "4 universes")
   check(s.maxinflight > 1 and s.maxinflight <= 4, string.format(
            "lanes serializes require per universe only: %d "
               .. "luaopen_reqval at the same time", s.maxinflight))
end

function run.naive(t)
   t.config{opendelay = 20, initdelay = 50, naive = true}
   local r = t.threads(16, REQUIRE_CHUNK)
   local s = t.stats()
   check(s.incomplete > 0 and countTrue(r, 16) < 16, string.format(
            "counter-check: with an atomic_flag test instead of the once "
               .. "function %d of 16 threads went on before the step had "
               .. "finished", s.incomplete))
end

local STEPS = {"mkl_set_xerbla", "pin of the own DLL", "thread-exit hook",
               "C locale"}

function run.fail(t, k)
   k = math.tointeger(tonumber(k))
   t.config{fail = k}
   local ok1, e1 = pcall(require, "reqval")
   local ok2, e2 = pcall(require, "reqval")
   local s = t.stats()
   local want = "(" .. STEPS[k] .. ")"
   check(not ok1 and not ok2 and e1 == e2
            and e1:find(want, 1, true) ~= nil, string.format(
            "step %s fails: both requires raise %q", STEPS[k],
            tostring(e1)))
   check(package.loaded.reqval == nil and s.initruns == 1
            and s.opens == 2 and s.result == STEPS[k],
         string.format("step %s fails: package.loaded.reqval %s, the "
                          .. "step ran %d time(s), not again",
                       STEPS[k], tostring(package.loaded.reqval),
                       s.initruns))
   local lanes = getLanes()
   local g = lanes.gen("*", function()
      local ok, e = pcall(require, "reqval")
      return ok, e
   end)
   local ok, a, b = g():join()
   check(ok and a == false and b == e1, string.format(
            "step %s fails: require in a lane raises the same error",
            STEPS[k]))
end

function run.mkl(t, variant)
   if variant == "noinit" then
      -- counter-check: no require "reqval", so MKL's own xerbla
      local info0 = t.badcall()
      io.stdout:flush()
      print("MARK info " .. info0)
      return
   end
   t.config{initdelay = 20}
   local r = t.threads(8, REQUIRE_CHUNK)
   check(countTrue(r, 8) == 8 and t.stats().initruns == 1,
         "8 threads require at once, the step ran once")
   check(t.cbwr(), "after the simultaneous requires mkl_cbwr_set("
            .. "MKL_CBWR_COMPATIBLE) succeeds")
   local lanes = getLanes()
   local g = lanes.gen("*", {required = {"reqval"}}, function()
      return require("reqval.tools").badcall()
   end)
   local hs = {}
   for i = 1, 4 do
      hs[i] = g()
   end
   local res, errs = joinAll(hs)
   local infos = 0
   for i = 1, 4 do
      if res[i] == -1 then
         infos = infos + 1
      end
   end
   local s = t.stats()
   check(infos == 4 and #errs == 0 and s.xerbla == 4, string.format(
            "dgesv with n = -1 in 4 lanes: info -1 in %d, own xerbla "
               .. "called %d times, %d errors", infos, s.xerbla, #errs))
   local hooks = s.hookcalls
   for _ = 1, 200 do
      if hooks >= 4 then
         break
      end
      lanes.sleep(0.01)
      hooks = t.stats().hookcalls
   end
   check(hooks == 4, string.format(
            "the thread-exit hook, its key made in the step, ran in %d of "
               .. "the 4 ended lanes that armed it", hooks))
   io.stdout:flush()
end

function run.stress(t)
   local cases = {{32, 20000}, {4, 100000}, {64, 2000}}
   for _, c in ipairs(cases) do
      local runsWrong, seenWrong, ms = t.stress(c[1], c[2])
      check(runsWrong == 0 and seenWrong == 0, string.format(
               "%d threads on %d fresh flags: %d functions did not run "
                  .. "exactly once, %d returns did not see the result "
                  .. "(%.0f ms)", c[1], c[2], runsWrong, seenWrong, ms))
   end
end

function run.jump(t)
   local how, caught = t.jump()
   check(caught, "counter-check: the Lua error raised in a once function "
            .. "reaches the pcall of the caller")
   check(how == "blocked" or how == "returned, ran", string.format(
            "counter-check: after the longjmp out of the once function "
               .. "the flag is not done: a second caller %s", how))
   info("a once function left by longjmp: the next caller " .. how
           .. (how == "blocked" and " (waits forever)"
                  or " (runs the function again)"))
   io.stdout:flush()
   os.exit(counts.FAIL == 0 and 0 or 1, false) -- the second may block
end

function run.cost(t)
   info(string.format("once function after its function has run: %.2f ns "
                         .. "per call", t.oncecost(10000000)))
end

-- ------------------------------------------------------------------
-- Child process: one part
-- ------------------------------------------------------------------

if arg[1] == "child" then
   local part = arg[2]
   local t = require("reqval.tools")
   assert(run[part], part)
   run[part](t, arg[3])
   print("CHILD DONE")
   os.exit(counts.FAIL == 0 and 0 or 1)
end

-- ------------------------------------------------------------------
-- The parent: one child process per part
-- ------------------------------------------------------------------

local parts = {}
if #arg >= 1 then
   for i = 1, #arg do
      parts[arg[i]] = true
   end
else
   for _, p in ipairs(PARTS) do
      parts[p] = true
   end
end

local interpreter
do
   local i = -1
   while arg[i - 1] do
      i = i - 1
   end
   interpreter = arg[i]
end

local function child(part, extra)
   local cmd = '"' .. interpreter .. '" "' .. arg[0] .. '" child ' .. part
      .. (extra and " " .. extra or "") .. " 2>&1"
   if windows then
      cmd = '"' .. cmd .. '"' -- cmd.exe strips the outer quotes
   end
   local f = assert(io.popen(cmd))
   local out = f:read("a"):gsub("\r", "")
   local _, _, code = f:close()
   return out, code
end

local function shown(out)
   out = out:gsub("\n$", ""):gsub("\n", " | ")
   return '"' .. (#out > 200 and out:sub(1, 200) .. "..." or out) .. '"'
end

-- Runs a part in a child and relays its lines
local function relay(part, extra)
   local out, code = child(part, extra)
   local done = false
   for line in out:gmatch("[^\n]+") do
      local tag, text = line:match("^(%u+) (.*)$")
      if counts[tag] then
         tagged(tag, text)
      elseif line == "CHILD DONE" then
         done = true
      else
         print("  | " .. line)
      end
   end
   if part ~= "jump" then
      check(done and code == 0, string.format(
               "part %s%s: the process ended normally, exit code %s",
               part, extra and " " .. extra or "", tostring(code)))
   else
      check(code == 0, string.format("part jump: exit code %s",
                                     tostring(code)))
   end
   return out
end

local t0 = os.time()
do
   local t = require("reqval.tools")
   print(string.format("val-require: %s, %s, %s", _VERSION,
                       windows and "Windows" or "POSIX", t.version()))
end
print("  reqval     "
         .. tostring(package.searchpath("reqval", package.cpath)))
print("  " .. interpreter)

for _, part in ipairs(PARTS) do
   if parts[part] then
      print("-- " .. part)
      if part == "fail" then
         for k = 1, 4 do
            relay("fail", tostring(k))
         end
      elseif part == "mkl" then
         local out = relay("mkl")
         check(not out:find("DGESV", 1, true)
                  and not out:find("MKL ERROR", 1, true),
               "with the step MKL printed nothing for the bad calls")
         local out2, code = child("mkl", "noinit")
         check(code == 0 and out2:find("MARK info -1", 1, true) ~= nil
                  and out2:find("DGESV", 1, true) ~= nil, string.format(
                  "counter-check: without the step MKL's xerbla prints, "
                     .. "exit code %s, output %s", tostring(code),
                  shown(out2)))
      else
         relay(part)
      end
   end
end

print(string.format("val-require: %d OK, %d FAIL, %d INFO, %d s",
                    counts.OK, counts.FAIL, counts.INFO, os.time() - t0))
os.exit(counts.FAIL == 0 and 0 or 1)
