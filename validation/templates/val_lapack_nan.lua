-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lapack-nan (PLAN.md, phase 0): the LAPACK drivers behind
-- numlu.linalg with NaN and Inf in the input, statically linked MKL with
-- the own xerbla (design section 10, #104, #118). Starts the program
-- lapacknan (mkl_nan.c, mkl_geev_xerbla.c) once per case, so that a
-- crash or a hang ends only its case:
--
--   drivers  every driver, n = 6, 50, 500, with the unchanged matrix
--            (checks: info 0, finite outputs, the invariant), then with
--            NaN, Inf and -Inf in A (complex: also NaN in the imaginary
--            part) and in b where the driver takes one; the outcome of
--            each case as INFO, a table at the end
--   geev     why geev crashes (gebal leaves ilo and ihi unset after its
--            xerbla), geevx with each kind of balancing, other job
--            arguments and precisions, the same cases under
--            MKL_CBWR=COMPATIBLE and MKL_ENABLE_INSTRUCTIONS=AVX2
--   xerbla   the own handler catches LAPACK and CBLAS argument errors,
--            also in a new thread, and MKL prints nothing; MKL's handler
--            prints
--
-- Counts the lines: OK and FAIL are checks, INFO are measurements
-- without an expectation. Exits with 1 if a check failed.
--
-- Usage: lua val_lapack_nan.lua <path of lapacknan> [part ...]
--   parts: drivers geev xerbla (default all)

local windows = package.config:sub(1, 1) == "\\"
local exe = assert(arg[1], "usage: lua val_lapack_nan.lua <lapacknan>")
local timeout = 60 -- seconds per case, the watchdog of lapacknan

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

local parts = {}
for i = 2, #arg do
   parts[arg[i]] = true
end
if next(parts) == nil then
   parts = {drivers = true, geev = true, xerbla = true}
end

-- Runs lapacknan with the arguments, with an environment variable if
-- asked. Returns the output and how the process ended: "exit" or
-- "signal" and the number. A shell that does not exec the program
-- reports a signal as exit code 128 + signal.
local function run(args, env, seconds)
   local cmd = '"' .. exe .. '" -t ' .. (seconds or timeout) .. " " .. args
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
   local _, how, code = f:close()
   if not windows and how == "exit" and code > 128 then
      how, code = "signal", code - 128
   end
   return out, how, code
end

-- The fields of the RESULT line, the other lines, and the outcome:
-- "returned", "hang" or "crash" with a text
local function outcome(out, how, code, seconds)
   local fields, stray = nil, {}
   for line in out:gmatch("[^\r\n]+") do
      local rest = line:match("^RESULT (.*)$")
      if rest then
         fields = {case = rest:match("^(%S+)")}
         for k, v in rest:gmatch("(%S+)=(%S+)") do
            fields[k] = v
         end
      elseif line ~= "HANG" and line:match("%S") then
         stray[#stray + 1] = line
      end
   end
   local text
   if how == "exit" and code == 124 then
      return fields, stray, "hang",
         "hang (watchdog " .. (seconds or timeout) .. " s)"
   elseif how == "signal" then
      text = "signal " .. code
   elseif windows and code ~= 0 then
      text = string.format("exit code 0x%08X", code % 2 ^ 32)
   elseif code ~= 0 then
      text = "exit code " .. code
   end
   if text then
      return fields, stray, "crash", "crash (" .. text .. ")"
   end
   return fields, stray, fields and "returned" or "crash",
      fields and "returned" or "no result"
end

print(string.format("val-lapack-nan: %s, %s", _VERSION,
                    windows and "Windows" or "POSIX"))
print("  " .. exe)
do
   local out = run("info")
   for line in out:gmatch("[^\r\n]+") do
      print("  " .. line:gsub("^INFO ", ""))
   end
end

local listing = run("list")
local drivers, geevCases = {}, {}
for name, kind in (listing:match("DRIVERS([^\r\n]*)") or ""):gmatch(
   "(%S+):(%a+)") do
   drivers[#drivers + 1] = {name = name, cplx = kind:sub(1, 1) == "z",
                            rhs = kind:find("b") ~= nil}
end
for name in (listing:match("GEEV([^\r\n]*)") or ""):gmatch("%S+") do
   geevCases[name] = true
end
check(#drivers == 26 and next(geevCases) ~= nil,
      string.format("lapacknan list: %d drivers, geev cases %s", #drivers,
                    next(geevCases) and "present" or "missing"))

local sizes = {6, 50, 500}

-- numlu.linalg functions behind each driver (design section 10)
local users = {
   gesv = "solve", getrf = "det, lu", getri = "inv", potrf = "cholesky",
   geqrf = "qr", orgqr = "qr", ungqr = "qr", ["syevd-V"] = "eigh",
   ["syevd-N"] = "eigh{vectors=false}", ["heevd-V"] = "eigh",
   ["heevd-N"] = "eigh{vectors=false}", ["gesdd-S"] = "svd, pinv",
   ["gesdd-N"] = "cond, rank, norm 2", gelsd = "lstsq",
   ["geev-NV"] = "eig", ["geev-NN"] = "eig{vectors=false}",
}

-- The routine a driver calls first: "dgesdd-S" -> "DGESDD"
local function routine(name)
   return name:match("^(%a+)"):upper()
end

-- Outcome letter for the table
local function letter(kind, f)
   if kind == "crash" then
      return "C"
   elseif kind == "hang" then
      return "H"
   end
   local info = tonumber(f.info)
   if info < 0 then
      return "X"
   elseif info > 0 then
      return "P"
   end
   local bad = tonumber(f.nonfinite:match("^(%d+)"))
   return bad > 0 and "N" or "F"
end

local crashed, strays, negative, inner, innerOnly = {}, {}, {}, {}, {}
local geevReturned = {}

if parts.drivers then
   print("-- drivers with the unchanged matrix")
   for _, d in ipairs(drivers) do
      local worst, bad, ms = 0, nil, {}
      for _, n in ipairs(sizes) do
         local f, stray, kind, text = outcome(
            run(string.format("run %s %d A ok", d.name, n)))
         local err = f and tonumber(f.err)
         if kind ~= "returned" or f.info ~= "0" or #stray > 0
            or not f.nonfinite:match("^0/") or (err and err > 1e-10) then
            bad = bad or string.format("n=%d: %s %s", n, text,
                                       f and (f.info and "info=" .. f.info
                                              .. " nonfinite="
                                              .. f.nonfinite .. " err="
                                              .. f.err) or "")
         end
         if err and err > worst then
            worst = err
         end
         ms[#ms + 1] = f and f.ms or "-"
      end
      check(bad == nil, string.format(
               "%s ok: info 0, outputs finite, invariant error %s%s "
                  .. "(n = 6, 50, 500: %s ms)", d.name,
               d.name:find("getrf") and "not checked" or
                  string.format("%.1e", worst), bad and "; " .. bad or "",
               table.concat(ms, ", ")))
   end

   print("-- drivers with NaN and Inf (C crash, H hang, X info < 0, "
            .. "P info > 0, N info 0 and NaN/Inf out, F info 0 and all "
            .. "finite)")
   local rows = {}
   for _, d in ipairs(drivers) do
      local values = d.cplx and {"nan", "inf", "-inf", "nani"}
         or {"nan", "inf", "-inf"}
      local cols = {}
      local function one(where, v)
         local codes = {}
         for _, n in ipairs(sizes) do
            local args = string.format("run %s %d %s %s", d.name, n, where,
                                       v)
            local f, stray, kind, text = outcome(run(args))
            local tag = string.format("%s n=%d %s=%s", d.name, n, where, v)
            local code = letter(kind, f)
            codes[#codes + 1] = code
            if kind ~= "returned" then
               crashed[#crashed + 1] = {driver = d.name, tag = tag,
                                        text = text}
               tagged("INFO", tag .. ": " .. text .. (f and
                         " after its result" or ""))
            else
               tagged("INFO", string.format(
                         "%s: info=%s xerbla=%s%s nonfinite=%s %s ms%s",
                         tag, f.info, f.xerbla,
                         f.xerbla ~= "0" and " (" .. f.first
                            .. (f.last ~= f.first and " .. " .. f.last
                                   or "") .. ")" or "",
                         f.nonfinite, f.ms,
                         f.rank and " rank=" .. f.rank or ""))
               if d.name:find("geev") then
                  geevReturned[#geevReturned + 1] = {tag = tag, f = f}
               end
               local info = tonumber(f.info)
               if info < 0 then
                  local want = routine(d.name) .. "#" .. -info
                  negative[#negative + 1] = {tag = tag, f = f,
                                             ok = f.first == want
                                                or f.last == want}
                  if not negative[#negative].ok and f.xerbla ~= "0" then
                     inner[#inner + 1] = string.format(
                        "%s (info %s, xerbla %s)", tag, f.info, f.first)
                  end
               end
            end
            -- after a crash the shell may print its own line
            if #stray > 0 and kind == "returned" then
               strays[#strays + 1] = tag .. ": " .. stray[1]
            end
            if kind == "returned" and tonumber(f.info) >= 0
               and f.xerbla ~= "0" then
               innerOnly[#innerOnly + 1] = string.format(
                  "%s (info %s, %s)", tag, f.info, f.first)
            end
         end
         cols[#cols + 1] = string.format("%s%s %s",
                                         where == "b" and "b:" or "", v,
                                         table.concat(codes))
      end
      for _, v in ipairs(values) do
         one("A", v)
      end
      if d.rhs then
         for _, v in ipairs(values) do
            one("b", v)
         end
      end
      local suffix = d.name:sub(2)
      rows[#rows + 1] = string.format("  %-9s %-28s %s", d.name,
                                      users[suffix] or "?",
                                      table.concat(cols, "  "))
   end

   print("-- table: per value the letters for n = 6, 50, 500")
   for _, r in ipairs(rows) do
      print(r)
   end

   local outside = {}
   for _, c in ipairs(crashed) do
      if not c.driver:find("geev") then
         outside[#outside + 1] = c.tag .. ": " .. c.text
      end
   end
   check(#outside == 0, string.format(
            "crashes and hangs only in geev (eig and lapack.geev always "
               .. "check): %d cases crashed or hung%s", #crashed,
            #outside > 0 and ", outside geev: "
               .. table.concat(outside, "; ") or ""))
   check(#strays == 0, string.format(
            "with the own xerbla MKL printed nothing%s",
            #strays > 0 and ": " .. table.concat(strays, "; ") or ""))
   local named, silent = 0, {}
   for _, c in ipairs(negative) do
      if c.ok then
         named = named + 1
      elseif c.f.xerbla == "0" then
         silent[#silent + 1] = c.tag
      end
   end
   tagged("INFO", string.format(
             "negative info in %d cases: the own xerbla named the driver "
                .. "and the parameter in %d, an inner routine in %d%s, "
                .. "no xerbla call in %d%s", #negative, named,
             #inner, #inner > 0 and " ("
                .. table.concat(inner, "; ") .. ")" or "", #silent,
             #silent > 0 and " (" .. table.concat(silent, ", ") .. ")"
                or ""))
   tagged("INFO", string.format(
             "the own xerbla was called from an inner routine and the "
                .. "driver returned info >= 0 in %d cases%s", #innerOnly,
             #innerOnly > 0 and ": " .. table.concat(innerOnly, "; ")
                or ""))
   local geevRuns, geevCrashed, geevClean = 0, 0, {}
   for _, d in ipairs(drivers) do
      if d.name:find("geev") then
         geevRuns = geevRuns + #sizes * (d.cplx and 4 or 3)
      end
   end
   for _, c in ipairs(crashed) do
      if c.driver:find("geev") then
         geevCrashed = geevCrashed + 1
      end
   end
   -- with NaN gebal leaves ilo and ihi unset and geev goes on with what
   -- its stack held: a crash or info < 0 from hseqr, depending on the
   -- compiler and even the environment (Linux: 32 to 42 of 42, Windows
   -- 37)
   for _, c in ipairs(geevReturned) do
      if tonumber(c.f.info) >= 0 then
         geevClean[#geevClean + 1] = c.tag .. " info=" .. c.f.info
      end
   end
   tagged("INFO", string.format(
             "geev (dgeev, zgeev; jobvl N) crashed or hung in %d of %d "
                .. "cases with NaN or Inf, info < 0 in %d", geevCrashed,
             geevRuns, #geevReturned))
   -- known defect M5 (design section 15): a fixed MKL makes this fail
   check(#geevClean == 0 and geevCrashed + #geevReturned == geevRuns,
         "known defect M5 still there: geev never returned info >= 0 "
            .. "with NaN or Inf" .. (#geevClean > 0 and " (returned: "
                                        .. table.concat(geevClean, "; ")
                                        .. "; see the table of known "
                                        .. "defects in doc/DESIGN.md, "
                                        .. "section 15)" or ""))
end

-- One case of the geev part; returns the fields, the outcome and a text
local function geev(case, n, v, xerbla, env, seconds)
   local out, how, code = run(string.format("geev %s %d %s %s", case, n, v,
                                            xerbla), env, seconds)
   local f, stray, kind, text = outcome(out, how, code, seconds)
   local line
   if kind == "returned" then
      line = string.format("info=%s xerbla=%s%s ilo=%s ihi=%s%s",
                           f.info, f.xerbla, f.xerbla ~= "0" and " ("
                              .. f.first .. ")" or "", f.ilo, f.ihi,
                           f.ms and " " .. f.ms .. " ms" or "")
   else
      line = text
   end
   return f, kind, line, stray
end

if parts.geev then
   print("-- the cause of the geev crash: gebal with NaN and Inf, n = 6")
   for _, job in ipairs{"B", "S", "P", "N"} do
      for _, v in ipairs{"nan", "inf"} do
         local case = "gebal-" .. job
         local f, kind, line = geev(case, 6, v, "own")
         local scales = job == "B" or job == "S"
         if v == "nan" and scales then
            check(kind == "returned" and f.info == "-3"
                     and f.first == "DGEBAL#3" and f.ilo == "-7"
                     and f.ihi == "-7", string.format(
                        "dgebal job %s with NaN: info -3 through the own "
                           .. "xerbla, ilo and ihi not set (%s)", job,
                        line))
         else
            check(kind == "returned" and f.info == "0" and f.ilo ~= "-7",
                  string.format("dgebal job %s with %s: info 0, ilo and "
                                   .. "ihi set (%s)", job, v, line))
         end
      end
   end
   do
      local f, kind, line = geev("zgebal-B", 6, "nan", "own")
      check(kind == "returned" and f.info == "-3"
               and f.first == "ZGEBAL#3" and f.ilo == "-7",
            "zgebal job B with NaN: info -3 through the own xerbla, ilo "
               .. "and ihi not set (" .. line .. ")")
   end

   -- without scaling the QR iteration runs on NaN until its limit:
   -- 6 s at n = 50 on the Linux test stand, far longer at n = 500, so
   -- n = 500 only once, with a short watchdog
   print("-- geevx with each kind of balancing, NaN and Inf")
   for _, b in ipairs{"N", "P", "S", "B"} do
      for _, v in ipairs{"nan", "inf"} do
         for _, n in ipairs{6, 50} do
            local _, _, line = geev("geevx-" .. b, n, v, "own")
            tagged("INFO", string.format("dgeevx balanc=%s n=%d %s: %s", b,
                                         n, v, line))
         end
      end
   end
   do
      local _, _, line = geev("geevx-N", 500, "nan", "own", nil, 20)
      tagged("INFO", "dgeevx balanc=N n=500 nan: " .. line)
   end

   print("-- other job arguments and precisions")
   for _, c in ipairs{"dgeev-VV", "dgeev-VN", "sgeev-NV", "cgeev-NV",
                      "zgeev-VV"} do
      for _, v in ipairs{"nan", "inf"} do
         for _, n in ipairs(sizes) do
            local _, _, line = geev(c, n, v, "own")
            tagged("INFO", string.format("%s n=%d %s: %s", c, n, v, line))
         end
      end
   end

   print("-- dgeev and zgeev with NaN on other code paths of MKL")
   for _, env in ipairs{"MKL_CBWR=COMPATIBLE",
                        "MKL_ENABLE_INSTRUCTIONS=AVX2"} do
      for _, c in ipairs{"dgeev-VV", "zgeev-VV"} do
         for _, n in ipairs(sizes) do
            local _, _, line = geev(c, n, "nan", "own", env)
            tagged("INFO", string.format("[%s] %s n=%d nan: %s", env, c, n,
                                         line))
         end
      end
   end
end

if parts.xerbla then
   print("-- reach of the own xerbla")
   local f, kind, line, stray = geev("xerbla-lapack", 6, "ok", "own")
   check(kind == "returned" and f.info == "-1" and f.xerbla == "1"
            and f.first == "DGESV#1" and #stray == 0,
         "dgesv with n = -1: info -1, the own xerbla saw DGESV#1, MKL "
            .. "printed nothing (" .. line .. ")")
   do
      local fm, kindm, _, straym = geev("xerbla-lapack", 6, "ok", "mkl")
      check(kindm == "returned" and fm.info == "-1" and #straym > 0
               and straym[1]:find("Parameter 1"), string.format(
                  "with MKL's xerbla the same call prints \"%s\"",
                  straym[1] or "nothing"))
   end
   f, kind, line, stray = geev("xerbla-cblas", 6, "ok", "own")
   check(kind == "returned" and f.xerbla == "1"
            and f.first == "cblas_dgemm#9" and #stray == 0,
         "cblas_dgemm with lda = 1: the own xerbla saw cblas_dgemm#9, MKL "
            .. "printed nothing (" .. line .. ")")
   f, kind, line, stray = geev("xerbla-thread", 6, "ok", "own")
   check(kind == "returned" and f.xerbla == "2" and f.first == "DGESV#1"
            and f.last == "cblas_dgemm#9" and #stray == 0,
         "both in a new native thread: the own xerbla saw both, the "
            .. "handler is process-wide (" .. line .. ")")
   local out = run("geev xerbla-prev 6 ok own")
   tagged("INFO", "mkl_set_xerbla returns: "
             .. (out:match("RESULT xerbla%-prev (.-)%s*$") or out))
end

print(string.format("val-lapack-nan: %d OK, %d FAIL, %d INFO, %d s",
                    counts.OK, counts.FAIL, counts.INFO, os.time() - t0))
os.exit(counts.FAIL == 0 and 0 or 1)
