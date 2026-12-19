-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-vml-mode (PLAN.md, phase 0): VML keeps a mode (accuracy, error
-- mode, FTZ/DAZ, traps), an error status and an error callback per
-- thread; numlu calls only the variants with a mode per call (design
-- section 10, #91, #164). Does a new thread on Windows start with the
-- default mode as on Linux, and which bits of a mode per call fall back
-- to the mode of the thread? Compares the earlier backend constant
-- VML_HA | VML_ERRMODE_IGNORE (OLD) with numlu's constant VML_HA |
-- VML_ERRMODE_NOERR | VML_FTZDAZ_OFF (NEW, #232) on 8 VML functions:
--
--   contexts  the probe below in the main thread, in a native thread and
--             in a lane: the mode, error status and callback a fresh
--             thread starts with, results, errno, status and callback
--             calls with OLD, NEW, VML_LA, VML_EP and without a mode;
--             then a foreign mode set in that thread (VML_LA or VML_EP,
--             FTZ/DAZ on, errno and callback) and the same again
--   mxcsr     FTZ/DAZ set in MXCSR of a native thread: VML with NEW, OLD
--             and without a mode on subnormal numbers
--   parallel  8 lanes at once, each with its own mode, compute with NEW
--   stderr    a process with VML_ERRMODE_STDERR as the thread's mode:
--   trap      a process with VML_TRAP_* as the thread's mode: does a
--             call with OLD or NEW print or trap? (one process per case)
--   cost      time of one vmdExp call with OLD and NEW
--
-- Counts the lines: OK and FAIL are checks, INFO are measurements
-- without an expectation. Exits with 1 if a check failed.
--
-- Usage: lua val_vml_mode.lua [part]...
--   part: contexts, mxcsr, parallel, stderr, trap, cost (default: all)
-- vmlval must be on the C path, e.g. LUA_CPATH_5_5="<build>/validation/
-- ?.dll;;" (the CMake target val-vml-mode sets it).
-- Internal: lua val_vml_mode.lua child <case> runs one child process.

local sep = package.config:sub(1, 1)
local windows = sep == "\\"
local v = require("vmlval")

local function C(name)
   return assert(v.const(name), name)
end
local HA, LA, EP = C("HA"), C("LA"), C("EP")
local IGNORE, NOERR = C("ERRMODE_IGNORE"), C("ERRMODE_NOERR")
local ERRNO, CALLBACK = C("ERRMODE_ERRNO"), C("ERRMODE_CALLBACK")
local STDERR, DEFAULT = C("ERRMODE_STDERR"), C("ERRMODE_DEFAULT")
local FTZON, FTZOFF = C("FTZDAZ_ON"), C("FTZDAZ_OFF")
local TRAPS = C("TRAP_INVALID") | C("TRAP_DIVBYZERO")
   | C("TRAP_OVERFLOW")
local FTZMASK = FTZON | FTZOFF
local OLD = HA | IGNORE
local NEW = HA | NOERR | FTZOFF
local FNS = {"exp", "ln", "sqrt", "sin", "pow", "powx", "zexp", "zln"}

-- ------------------------------------------------------------------
-- Child processes (stderr, trap): print MARK lines, nothing else
-- ------------------------------------------------------------------

if arg[1] == "child" then
   local case = arg[2]
   local what, mode = case:match("^(%a+)%-(%a+)$")
   local per = ({old = OLD, new = NEW, thread = -1})[mode]
   assert(per and (what == "stderr" or what == "trap"), case)
   v.setmode(HA | (what == "stderr" and STDERR or TRAPS))
   io.stdout:setvbuf("no")
   print("MARK start")
   if per == -1 then
      v.run("ln", "err", -1)
   else
      for _, f in ipairs(FNS) do
         v.run(f, "err", per)
      end
   end
   print("MARK done")
   os.exit(0)
end

local parts = {}
if #arg >= 1 then
   for i = 1, #arg do
      parts[arg[i]] = true
   end
else
   for _, p in ipairs({"contexts", "mxcsr", "parallel", "stderr", "trap",
                       "cost"}) do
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

local counts = {OK = 0, FAIL = 0, INFO = 0}
local t0 = os.time()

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

local function hex(m)
   return m and string.format("0x%x", m) or "nil"
end

-- Number of the 8-byte values that differ between two result strings
-- (nil: the strings have other lengths)
local function ndiff(a, b)
   if not a or not b or #a ~= #b then
      return nil
   end
   local n = 0
   for i = 1, #a, 8 do
      if a:sub(i, i + 7) ~= b:sub(i, i + 7) then
         n = n + 1
      end
   end
   return n
end

-- FNV-1a over the bytes, to compare results between systems
local function fnv(s)
   local h = -3750763034362895579 -- 0xcbf29ce484222325
   for i = 1, #s do
      h = (h ~ s:byte(i)) * 1099511628211
   end
   return string.format("%016x", h)
end

local function doubles(s)
   local t = {}
   for i = 1, #s, 8 do
      t[#t + 1] = string.format("%.17g", (string.unpack("<d", s, i)))
   end
   return table.concat(t, ", ")
end

print(string.format("val-vml-mode: %s, %s, %s", _VERSION,
                    windows and "Windows" or "POSIX", v.version()))
print("  vmlval     "
         .. tostring(package.searchpath("vmlval", package.cpath)))
print("  " .. interpreter)

-- ------------------------------------------------------------------
-- The probe: one chunk for the main thread, a native thread and a
-- lane; FOREIGN is the mode it sets in its thread halfway through.
-- Returns its results as a chunk that builds a table.
-- ------------------------------------------------------------------

local PROBE = [==[
local FOREIGN = ...
local v = require("vmlval")
local function C(name) return assert(v.const(name), name) end
local HA, LA, EP = C("HA"), C("LA"), C("EP")
local IGNORE = C("ERRMODE_IGNORE")
local OLD = HA | IGNORE
local NEW = HA | C("ERRMODE_NOERR") | C("FTZDAZ_OFF")
local FNS = {"exp", "ln", "sqrt", "sin", "pow", "powx", "zexp", "zln"}
local TINY = {"exp", "ln", "sqrt"}
local r = {}
local function results(tag, mode)
   for _, f in ipairs(FNS) do
      r[tag .. " grid " .. f] = v.run(f, "grid", mode)
   end
   for _, f in ipairs(TINY) do
      r[tag .. " tiny " .. f] = v.run(f, "tiny", mode)
   end
end
-- every error set once: last errno, status, callback calls; then one
-- call without an error: is the status still set?
local function errors(tag, mode)
   v.clearstatus()
   local c0, e = v.callbackcount(), 0
   for _, f in ipairs(FNS) do
      local _, err = v.run(f, "err", mode)
      if err ~= 0 then e = err end
   end
   r[tag .. " errno"] = e
   r[tag .. " status"] = v.status()
   r[tag .. " calls"] = v.callbackcount() - c0
   v.run("exp", "grid", mode)
   r[tag .. " sticky"] = v.status()
   v.clearstatus()
end
r.tid = v.threadid()
r.mode0, r.status0, r.cb0, r.csr0 = v.mode(), v.status(),
   v.callbackkind(), v.csr()
results("new", NEW)
results("old", OLD)
results("la", LA | IGNORE)
results("ep", EP | IGNORE)
results("none", -1)
errors("new", NEW)
errors("old", OLD)
errors("none", -1)
r.setret = v.setmode(FOREIGN)
v.callback(true)
r.mode1, r.cb1 = v.mode(), v.callbackkind()
results("fnew", NEW)
results("fold", OLD)
results("fonly", IGNORE)
results("fnone", -1)
errors("fnew", NEW)
errors("fold", OLD)
errors("fnone", -1)
r.csr1 = v.csr()
v.run("ln", "err", OLD) -- leaves an error status behind
r.status1 = v.status()
local out = {"return {"}
for k, x in pairs(r) do
   out[#out + 1] = string.format("[%q] = %q,", k, x)
end
out[#out + 1] = "}"
return table.concat(out, "\n")
]==]

local lanesModule
local function getLanes()
   if not lanesModule then
      lanesModule = require("lanes").configure()
      lanesModule.require("vmlval")
   end
   return lanesModule
end

local function decode(s, where)
   local f, err = load(s, "=" .. where)
   if not f then
      return nil, err
   end
   return f()
end

local function runProbe(foreign)
   local f = assert(load(PROBE, "=probe"))
   return decode(f(foreign), "main")
end

-- probe chunk with FOREIGN fixed, for a native thread (no arguments)
local function probeSource(foreign)
   return "return (function(...)\n" .. PROBE .. "\nend)("
      .. math.tointeger(foreign) .. ")"
end

-- ------------------------------------------------------------------
-- contexts
-- ------------------------------------------------------------------

local REF -- results of the main thread before its foreign mode
local CTRL = 0xFFC0 -- MXCSR without the six exception flags

local function judge(where, r, foreign, foreignName)
   local fresh = HA | DEFAULT
   check(r.mode0 == fresh, string.format(
            "%s: starts with VML's default mode VML_HA | "
               .. "VML_ERRMODE_DEFAULT (%s), mode %s", where, hex(fresh),
            hex(r.mode0)))
   check(r.status0 == 0 and r.cb0 == 0, string.format(
            "%s: starts with error status 0 (%s) and no error callback "
               .. "(kind %s)", where, tostring(r.status0),
            tostring(r.cb0)))
   -- vmlSetMode returns the old mode with the FTZ/DAZ bits of
   -- VML_FTZDAZ_OFF, which vmlGetMode leaves out (measured on Linux)
   check(r.setret & ~FTZMASK == fresh and r.mode1 == foreign
            and r.cb1 == 1,
         string.format("%s: vmlSetMode(%s) returns the old mode %s, mode "
                          .. "now %s, callback installed", where,
                       foreignName, hex(r.setret), hex(r.mode1)))
   -- the same bits as the main thread before its foreign mode
   local function same(tagR, tagRef, sets, text)
      local bad = {}
      for _, f in ipairs(FNS) do
         for _, set in ipairs(sets) do
            local key = " " .. set .. " " .. f
            local a, b = r[tagR .. key], REF[tagRef .. key]
            if a or b then
               local d = ndiff(a, b)
               if d ~= 0 then
                  bad[#bad + 1] = f .. " " .. set .. " "
                     .. tostring(d)
               end
            end
         end
      end
      check(#bad == 0, where .. ": " .. text
               .. (#bad > 0 and " (differ: " .. table.concat(bad, ", ")
                   .. ")" or ""))
   end
   if r ~= REF then
      same("new", "new", {"grid", "tiny"},
           "at the start, NEW: bits of the main thread")
      same("old", "old", {"grid", "tiny"},
           "at the start, OLD: bits of the main thread")
   end
   same("none", "old", {"grid", "tiny"},
        "at the start, no mode per call: bits of OLD (VML_HA)")
   same("fnew", "new", {"grid", "tiny"},
        "after " .. foreignName .. ", NEW: bits unchanged")
   same("fold", "old", {"grid"},
        "after " .. foreignName .. ", OLD on the grid: bits unchanged "
           .. "(the accuracy is in the mode)")
   local acc = foreign & 0xF
   local accRef = acc == LA and "la" or "ep"
   same("fonly", accRef, {"grid"},
        "after " .. foreignName .. ", VML_ERRMODE_IGNORE alone: the "
           .. "accuracy of the thread (G37)")
   same("fnone", accRef, {"grid"},
        "after " .. foreignName .. ", no mode per call: the accuracy "
           .. "of the thread")
   -- FTZ/DAZ: OLD has no FTZ/DAZ bits and takes the thread's
   local x = r["fold tiny exp"]
   local flushed = x and string.unpack("<d", x, 1) == 0
   check(flushed, string.format(
            "%s: after %s, OLD flushes exp(-740) to 0 (the FTZ/DAZ bits "
               .. "fall back to the thread's mode): %s", where,
            foreignName, x and doubles(x) or "nil"))
   info(string.format("%s: after %s, OLD on subnormal numbers: exp %d, "
                         .. "ln %d, sqrt %d of 4, 3, 3 values differ from "
                         .. "the start", where, foreignName,
                      ndiff(r["fold tiny exp"], REF["old tiny exp"]) or -1,
                      ndiff(r["fold tiny ln"], REF["old tiny ln"]) or -1,
                      ndiff(r["fold tiny sqrt"], REF["old tiny sqrt"])
                         or -1))
   -- errors
   for _, tag in ipairs({"new", "fnew"}) do
      local label = tag == "new" and "at the start" or "after "
         .. foreignName
      check(r[tag .. " errno"] == 0 and r[tag .. " status"] == 0
               and r[tag .. " calls"] == 0, string.format(
               "%s: %s, NEW on every error: errno %s, status %s, callback "
                  .. "calls %s, all 0", where, label,
               tostring(r[tag .. " errno"]), tostring(r[tag .. " status"]),
               tostring(r[tag .. " calls"])))
   end
   for _, tag in ipairs({"old", "fold"}) do
      local label = tag == "old" and "at the start" or "after "
         .. foreignName
      check(r[tag .. " errno"] == 0 and r[tag .. " calls"] == 0
               and r[tag .. " status"] ~= 0
               and r[tag .. " sticky"] == r[tag .. " status"],
            string.format("%s: %s, OLD on every error: errno %s, callback "
                             .. "calls %s, but it sets the thread's error "
                             .. "status (%s), which stays after a call "
                             .. "without an error (%s)", where, label,
                          tostring(r[tag .. " errno"]),
                          tostring(r[tag .. " calls"]),
                          tostring(r[tag .. " status"]),
                          tostring(r[tag .. " sticky"])))
   end
   check(r["none errno"] ~= 0 and r["none status"] ~= 0
            and r["none calls"] == 0, string.format(
            "%s: counter-check, at the start without a mode per call: "
               .. "errno %s, status %s, no callback installed",
            where, tostring(r["none errno"]),
            tostring(r["none status"])))
   check(r["fnone errno"] ~= 0 and r["fnone calls"] > 0, string.format(
            "%s: counter-check, after %s without a mode per call: errno "
               .. "%s, callback calls %s", where, foreignName,
            tostring(r["fnone errno"]), tostring(r["fnone calls"])))
   if r.csr0 then
      check(r.csr0 & CTRL == r.csr1 & CTRL, string.format(
               "%s: MXCSR control bits unchanged by all VML calls: %s -> "
                  .. "%s", where, hex(r.csr0), hex(r.csr1)))
   end
end

if parts.contexts or parts.mxcsr or parts.parallel then
   REF = runProbe(LA | DEFAULT | FTZON)
end

if parts.contexts then
   print("-- contexts")
   local mainForeign = LA | DEFAULT | FTZON
   judge("main thread", REF, mainForeign,
         "VML_LA | VML_ERRMODE_DEFAULT | VML_FTZDAZ_ON")
   local laDiff, epDiff = {}, {}
   for _, f in ipairs(FNS) do
      laDiff[#laDiff + 1] = f .. " "
         .. ndiff(REF["la grid " .. f], REF["new grid " .. f])
      epDiff[#epDiff + 1] = f .. " "
         .. ndiff(REF["ep grid " .. f], REF["new grid " .. f])
   end
   info("values of 1024 that differ from VML_HA, VML_LA: "
           .. table.concat(laDiff, ", "))
   info("values of 1024 that differ from VML_HA, VML_EP: "
           .. table.concat(epDiff, ", "))
   check(ndiff(REF["la grid exp"], REF["new grid exp"]) > 0
            and ndiff(REF["ep grid exp"], REF["new grid exp"]) > 0,
         "precondition: VML_LA and VML_EP give other bits than VML_HA "
            .. "for exp")
   local hashes = {}
   for _, f in ipairs(FNS) do
      hashes[#hashes + 1] = f .. " " .. fnv(REF["new grid " .. f])
   end
   info("FNV-1a of the NEW results (compare between systems): "
           .. table.concat(hashes, ", "))
   info("NEW, exp of -740, -745, -720, -708.5: "
           .. doubles(REF["new tiny exp"]))

   -- a native thread, started while the main thread has its foreign
   -- mode, a callback and an error status
   local thForeign = EP | ERRNO | CALLBACK | FTZON
   local s, err = v.thread(probeSource(thForeign))
   local T = s and decode(s, "thread")
   if check(T ~= nil, "native thread ran the probe"
               .. (err and ": " .. err or "")) then
      check(T.tid ~= REF.tid, "the native thread is another thread")
      judge("native thread", T, thForeign,
            "VML_EP | VML_ERRMODE_ERRNO | VML_ERRMODE_CALLBACK | "
               .. "VML_FTZDAZ_ON")
   end

   -- a lane
   local lanes = getLanes()
   local gen = lanes.gen("*", {required = {"vmlval"}},
                         function(src, foreign)
                            return load(src, "=lane")(foreign)
                         end)
   local laneForeign = LA | ERRNO | CALLBACK | FTZON
   local h = gen(PROBE, laneForeign)
   local ok, ls = h:join()
   local L = ok == true and decode(ls, "lane")
   if check(L ~= nil, "lane ran the probe"
               .. (ok ~= true and ": " .. tostring(ls) or "")) then
      check(L.tid ~= REF.tid,
            "the lane runs in another thread")
      judge("lane", L, laneForeign,
            "VML_LA | VML_ERRMODE_ERRNO | VML_ERRMODE_CALLBACK | "
               .. "VML_FTZDAZ_ON")
   end

   -- nothing of the other threads came back into the main thread
   check(v.mode() == mainForeign and v.callbackkind() == 1
            and v.status() == REF.status1 and REF.status1 ~= 0,
         string.format("main thread after the native thread and the lane: "
                          .. "its own mode %s, callback and status %s",
                       hex(v.mode()), tostring(v.status())))
end

-- ------------------------------------------------------------------
-- mxcsr: FTZ/DAZ in MXCSR of a fresh native thread
-- ------------------------------------------------------------------

if parts.mxcsr then
   print("-- mxcsr")
   local src = [==[
local v = require("vmlval")
local function C(name) return assert(v.const(name), name) end
local OLD = C("HA") | C("ERRMODE_IGNORE")
local NEW = C("HA") | C("ERRMODE_NOERR") | C("FTZDAZ_OFF")
local c = v.csr()
if not c then return "return {}" end
local r = {mode = v.mode(), csr0 = c}
v.setcsr(c | 0x8040)
r.csqrt = v.csqrt(tonumber("1e-310"))
for _, f in ipairs({"exp", "ln", "sqrt"}) do
   r["new " .. f] = v.run(f, "tiny", NEW)
   r["old " .. f] = v.run(f, "tiny", OLD)
   r["none " .. f] = v.run(f, "tiny", -1)
end
r.csr1 = v.csr()
v.setcsr(c)
local out = {"return {"}
for k, x in pairs(r) do
   out[#out + 1] = string.format("[%q] = %q,", k, x)
end
out[#out + 1] = "}"
return table.concat(out, "\n")
]==]
   local s, err = v.thread(src)
   local M = s and decode(s, "mxcsr")
   if not check(M ~= nil, "native thread for MXCSR ran"
                   .. (err and ": " .. err or "")) then
      M = {}
   end
   if M.csr0 then
      check(M.csqrt == 0, string.format(
               "counter-check: with FTZ/DAZ in MXCSR the C library's "
                  .. "sqrt(1e-310) is %.17g", M.csqrt))
      local bad = {}
      for _, f in ipairs({"exp", "ln", "sqrt"}) do
         if ndiff(M["new " .. f], REF["new tiny " .. f]) ~= 0 then
            bad[#bad + 1] = f
         end
      end
      check(#bad == 0, "MXCSR with FTZ/DAZ, NEW: subnormal numbers kept, "
               .. "bits as without FTZ/DAZ"
               .. (#bad > 0 and " (differ: " .. table.concat(bad, ", ")
                   .. ")" or ""))
      for _, w in ipairs({"old", "none"}) do
         info(string.format("MXCSR with FTZ/DAZ, %s: values that differ "
                               .. "from the thread without FTZ/DAZ: exp %d, "
                               .. "ln %d, sqrt %d; exp %s",
                            w == "old" and "OLD" or "no mode per call",
                            ndiff(M[w .. " exp"], REF["old tiny exp"]) or -1,
                            ndiff(M[w .. " ln"], REF["old tiny ln"]) or -1,
                            ndiff(M[w .. " sqrt"], REF["old tiny sqrt"])
                               or -1, doubles(M[w .. " exp"])))
      end
      check(M.csr1 & CTRL == (M.csr0 | 0x8040) & CTRL, string.format(
               "VML leaves FTZ/DAZ of MXCSR as it found them: %s -> %s",
               hex(M.csr0 | 0x8040), hex(M.csr1)))
   else
      info("no x86 control register on this processor")
   end
end

-- ------------------------------------------------------------------
-- parallel: 8 lanes at once, each with its own mode
-- ------------------------------------------------------------------

if parts.parallel then
   print("-- parallel")
   local lanes = getLanes()
   local linda = lanes.linda()
   local body = function(mode, ref, rounds, l)
      local m = require("vmlval")
      local nm = m.const("HA") | m.const("ERRMODE_NOERR")
         | m.const("FTZDAZ_OFF")
      m.setmode(mode)
      l:send("ready", 1)
      l:receive("go")
      local wrongBits, wrongMode = 0, 0
      for _ = 1, rounds do
         if m.run("exp", "grid", nm) ~= ref then
            wrongBits = wrongBits + 1
         end
         if m.mode() ~= mode then
            wrongMode = wrongMode + 1
         end
      end
      return wrongBits, wrongMode
   end
   local gen = lanes.gen("*", {required = {"vmlval"}}, body)
   local modes = {}
   for _, a in ipairs({HA, LA, EP, HA}) do
      for _, z in ipairs({FTZON, FTZOFF}) do
         modes[#modes + 1] = a | z | ERRNO
      end
   end
   local ROUNDS = 2000
   local hs = {}
   for i, m in ipairs(modes) do
      hs[i] = gen(m, REF["new grid exp"], ROUNDS, linda)
   end
   for _ = 1, #modes do
      linda:receive("ready")
   end
   for _ = 1, #modes do
      linda:send("go", 1)
   end
   local bits, wrongMode, ran = 0, 0, 0
   for _, h in ipairs(hs) do
      local ok, b, w = h:join()
      if ok == true then
         ran, bits, wrongMode = ran + 1, bits + b, wrongMode + w
      else
         print("   lane error: " .. tostring(b))
      end
   end
   check(ran == #modes, string.format("%d of %d lanes ran", ran, #modes))
   check(bits == 0 and wrongMode == 0, string.format(
            "%d lanes at once, %d calls each with NEW while each lane has "
               .. "its own mode: %d results with other bits, %d times "
               .. "another mode read back", #modes, ROUNDS, bits,
            wrongMode))
end

-- ------------------------------------------------------------------
-- stderr, trap: one child process per case
-- ------------------------------------------------------------------

local function child(case)
   local cmd = '"' .. interpreter .. '" "' .. arg[0] .. '" child ' .. case
      .. " 2>&1"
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
   return '"' .. (#out > 160 and out:sub(1, 160) .. "..." or out) .. '"'
end

if parts.stderr then
   print("-- stderr")
   for _, m in ipairs({"old", "new"}) do
      local out, code = child("stderr-" .. m)
      check(code == 0 and out == "MARK start\nMARK done\n", string.format(
               "thread mode VML_ERRMODE_STDERR, %s on every error: "
                  .. "nothing on stderr, exit code %s, output %s",
               m:upper(), tostring(code), shown(out)))
   end
   local out, code = child("stderr-thread")
   check(code == 0 and out:find("VML_STATUS_ERRDOM", 1, true) ~= nil,
         string.format("counter-check: without a mode per call VML "
                          .. "writes to stderr, exit code %s, output %s",
                       tostring(code), shown(out)))
end

if parts.trap then
   print("-- trap")
   for _, m in ipairs({"old", "new"}) do
      local out, code = child("trap-" .. m)
      check(code == 0 and out == "MARK start\nMARK done\n", string.format(
               "thread mode VML_TRAP_INVALID | _DIVBYZERO | _OVERFLOW, "
                  .. "%s on every error: no trap, exit code %s, output %s",
               m:upper(), tostring(code), shown(out)))
   end
   local out, code = child("trap-thread")
   check(code ~= 0 and out:find("MARK start", 1, true) ~= nil
            and not out:find("MARK done", 1, true), string.format(
            "counter-check: without a mode per call ln(-1) traps, exit "
               .. "code %s, output %s", tostring(code), shown(out)))
end

-- ------------------------------------------------------------------
-- cost
-- ------------------------------------------------------------------

if parts.cost then
   print("-- cost")
   for _, n in ipairs({1, 64, 1024}) do
      local reps = n == 1 and 200000 or n == 64 and 50000 or 10000
      local tOld = v.time(OLD, n, reps)
      local tNew = v.time(NEW, n, reps)
      info(string.format("vmdExp n = %d: OLD %.1f ns, NEW %.1f ns per "
                            .. "call", n, tOld, tNew))
   end
end

print(string.format("val-vml-mode: %d OK, %d FAIL, %d INFO, %d s",
                    counts.OK, counts.FAIL, counts.INFO, os.time() - t0))
os.exit(counts.FAIL == 0 and 0 or 1)
