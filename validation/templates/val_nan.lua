-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-nan (PLAN.md, phase 0): the floating-point model of numlu with the
-- compiler of this build (design section 14, #88, #109, #177, #184).
-- Compiles small programs with many sets of switches and runs them;
-- five parts:
--
--   switches  numlu's own switches (NUMLU_FP_FLAGS of CMakeLists.txt):
--             accepted without a warning, contraction "off" in the
--             command line of the compiler (-###), no FMA instruction
--             in the assembler of fma_contract.c with every instruction
--             set, with and without the pragma, also after a switch that
--             turns contraction on; which spellings of the switch work
--   modes     every model (precise, fast, ...) with and without the
--             pragma: the contraction mode the compiler uses and the
--             FMA instructions it emits; does the pragma still act
--             under precise without the switch, and under /Qfma?
--   zconj     fma_contract.c linked with fma_main.c and run:
--             z * conj(z) real, complex products and a * b + c as the
--             references with two roundings, per model and instruction
--             set
--   nan       nanval.c per model: NaN checks, signed zero, the macros
--             __FAST_MATH__ and __FINITE_MATH_ONLY__, FTZ/DAZ when main
--             starts, 1e-310 * 0.5 in main and in a native thread, and
--             whether a new thread inherits FTZ/DAZ
--   lanes     the module nanmod (built with numlu's switches) in this
--             interpreter: 1e-310 * 0.5 and NaN checks in the main state
--             and in a lane, then FTZ/DAZ set in the main thread: does
--             a lane started afterwards inherit it?
--
-- Counts the lines: OK and FAIL are checks, INFO are measurements
-- without an expectation. Exits with 1 if a check failed.
--
-- Usage: lua val_nan.lua <val_nan_config.lua> [part]...
--   part: switches, modes, zconj, nan, lanes (default: all)

local windows = package.config:sub(1, 1) == "\\"
local cfgPath = arg[1]
assert(cfgPath, "usage: lua val_nan.lua <val_nan_config.lua> [part]...")
local cfg = dofile(cfgPath)

local parts = {}
if #arg >= 2 then
   for i = 2, #arg do
      parts[arg[i]] = true
   end
else
   for _, p in ipairs({"switches", "modes", "zconj", "nan", "lanes"}) do
      parts[p] = true
   end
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

-- ------------------------------------------------------------------
-- Helpers
-- ------------------------------------------------------------------

local function q(s)
   return '"' .. s .. '"'
end

-- Runs a command line (parts already quoted); returns output and code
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

local function readFile(path)
   local f = io.open(path, "rb")
   if not f then
      return nil
   end
   local s = f:read("a")
   f:close()
   return s
end

local function firstLine(s)
   return (s:match("[^\r\n]+") or ""):gsub("%s+$", "")
end

-- The diagnostics in compiler output, without the lines a driver prints
-- for itself (icx on Windows echoes the file name like cl)
local function diagnostics(out)
   local lines = {}
   for line in out:gmatch("[^\r\n]+") do
      if line:find("warning") or line:find("error") then
         lines[#lines + 1] = line
      end
   end
   return lines
end

-- FMA instructions in an assembler listing (AT&T and Intel syntax)
local function fmaCount(asm)
   local n = 0
   asm = asm:lower()
   for _, p in ipairs({"vfmadd", "vfmsub", "vfnmadd", "vfnmsub"}) do
      for _ in asm:gmatch(p) do
         n = n + 1
      end
   end
   return n
end

-- FMA instructions per kernel of fma_contract.c (labels fcZConj, fcCMul,
-- fcMadd, with a suffix for the code paths of /Qax)
local function fmaByKernel(asm)
   local n, cur = {fcZConj = 0, fcCMul = 0, fcMadd = 0}, nil
   for line in asm:gmatch("[^\r\n]+") do
      local label = line:match("^(fc%a+)[%w%.$_]*:")
      if label then
         cur = n[label] and label or nil
      elseif cur and fmaCount(line) > 0 then
         n[cur] = n[cur] + 1
      end
   end
   return string.format("zconj %d, cmul %d, madd %d", n.fcZConj, n.fcCMul,
                        n.fcMadd)
end

local function parseResults(out)
   local r = {}
   for name, value in out:gmatch("([%w%.]+) ([^\r\n]+)") do
      r[name] = value
   end
   return r
end

-- ------------------------------------------------------------------
-- The switches of this compiler
-- ------------------------------------------------------------------
-- family: "icx-msvc" (icx on Windows), "icx" (icx on Linux), "clang",
-- "gcc". arch: base = /arch:AVX of the superbuild, ax = the superbuild's
-- /arch:AVX /Qax..., x2 = AVX2 directly (FMA on every path). modes: the
-- floating-point models under test, "numlu" are the switches of
-- CMakeLists.txt; contracting = the model that contracts by default;
-- spellings = other ways to switch contraction off; raise = a switch
-- that turns contraction on, passed in before numlu's switches.

local fam
if cfg.id == "IntelLLVM" then
   fam = cfg.msvc and "icx-msvc" or "icx"
elseif cfg.id == "Clang" then
   fam = "clang"
else
   fam = "gcc"
end
local msvc = fam == "icx-msvc"

local F
if fam == "icx-msvc" then
   F = {
      std = "-Qstd:c11 /O2",
      arch = {base = "/arch:AVX",
              ax = "/arch:AVX /QaxCORE-AVX2,CORE-AVX512",
              x2 = "/QxCORE-AVX2"},
      modes = {{"numlu", cfg.fpflags}, {"precise", "/fp:precise"},
               {"fma", "/fp:precise /Qfma"}, {"default", ""},
               {"fast", "/fp:fast"}, {"fast2", "/fp:fast=2"},
               {"strict", "/fp:strict"}},
      contracting = "precise",
      spellings = {"/fp:precise /Qfma-", "/fp:precise -ffp-contract=off",
                   "/fp:precise /clang:-ffp-contract=off",
                   "/fp:precise /Qfma- -Wno-overriding-option"},
      raise = "/fp:precise /Qfma",
   }
elseif fam == "icx" then
   F = {
      std = "-std=c11 -O2",
      arch = {base = "-mavx", ax = "-mavx -axCORE-AVX2,CORE-AVX512",
              x2 = "-xCORE-AVX2"},
      modes = {{"numlu", cfg.fpflags}, {"precise", "-ffp-model=precise"},
               {"fma", "-ffp-model=precise -fma"}, {"default", ""},
               {"fast", "-ffp-model=fast"}, {"fast2", "-fp-model=fast=2"},
               {"strict", "-ffp-model=strict"}},
      contracting = "precise",
      spellings = {"-ffp-model=precise -ffp-contract=off",
                   "-ffp-model=precise -no-fma",
                   "-ffp-model=precise -ffp-contract=off "
                      .. "-Wno-overriding-option"},
      raise = "-ffp-model=precise -fma",
   }
else
   F = {
      std = "-std=c11 -O2",
      arch = {base = "-mavx", x2 = "-mavx2 -mfma"},
      modes = {{"numlu", cfg.fpflags}, {"default", ""},
               {"fma", "-ffp-contract=fast"}, {"fast", "-ffast-math"}},
      contracting = fam == "clang" and "default" or "fma",
      spellings = {"-ffp-contract=off"},
      raise = "-ffp-contract=fast",
   }
   if fam == "clang" then
      table.insert(F.modes, {"strict", "-ffp-model=strict"})
   end
end
local archs = F.arch.ax and {"base", "ax", "x2"} or {"base", "x2"}
local mainArch = F.arch.ax and "ax" or "base"
local modeFlags = {}
for _, m in ipairs(F.modes) do
   modeFlags[m[1]] = m[2]
end

local exeExt = windows and ".exe" or ""
local objExt = msvc and ".obj" or ".o"
local asmExt = msvc and ".asm" or ".s"
local cc = q(cfg.cc) .. (cfg.ccargs ~= "" and " " .. cfg.ccargs or "")
local tpl = cfg.templates .. "/"
local work = cfg.work .. "/"

local function flags(arch, fp, pragma)
   local s = F.std .. " " .. F.arch[arch]
   if fp ~= "" then
      s = s .. " " .. fp
   end
   if pragma then
      s = s .. (msvc and " /DUSE_PRAGMA" or " -DUSE_PRAGMA")
   end
   return s
end

local function nologo()
   return msvc and " /nologo " or " "
end

-- Compiles src to assembler; returns the listing (nil on error) and the
-- compiler output
local function compileAsm(src, fl, name)
   local asm, obj = work .. name .. asmExt, work .. name .. objExt
   os.remove(asm)
   local cmd
   if msvc then
      cmd = cc .. nologo() .. fl .. " /c /FA " .. q("/Fa" .. asm) .. " "
         .. q("/Fo" .. obj) .. " " .. q(src)
   else
      cmd = cc .. " " .. fl .. " -S -o " .. q(asm) .. " " .. q(src)
   end
   local out, code = run(cmd)
   if code ~= 0 then
      return nil, out
   end
   return readFile(asm), out
end

local function compileObj(src, fl, name)
   local obj = work .. name .. objExt
   local cmd
   if msvc then
      cmd = cc .. nologo() .. fl .. " /c " .. q("/Fo" .. obj) .. " "
         .. q(src)
   else
      cmd = cc .. " " .. fl .. " -c -o " .. q(obj) .. " " .. q(src)
   end
   local out, code = run(cmd)
   return code == 0 and obj or nil, out
end

local function link(objs, fl, name)
   local exe = work .. name .. exeExt
   local list = {}
   for i, o in ipairs(objs) do
      list[i] = q(o)
   end
   local cmd
   if msvc then
      cmd = cc .. nologo() .. fl .. " " .. table.concat(list, " ") .. " "
         .. q("/Fe" .. exe)
   else
      cmd = cc .. " " .. fl .. " -o " .. q(exe) .. " "
         .. table.concat(list, " ") .. " -lm -pthread"
   end
   local out, code = run(cmd)
   return code == 0 and exe or nil, out
end

-- What the driver passes on to the compiler proper (-###): contraction
-- mode and the assumptions about NaN, Inf and subnormal numbers
local function driverView(fl)
   local obj = work .. "driver" .. objExt
   local cmd
   if msvc then
      cmd = cc .. " -###" .. nologo() .. fl .. " /c " .. q("/Fo" .. obj)
         .. " " .. q(tpl .. "fma_contract.c")
   else
      cmd = cc .. " -### " .. fl .. " -c -o " .. q(obj) .. " "
         .. q(tpl .. "fma_contract.c")
   end
   local out = run(cmd)
   local contract = "default"
   for m in out:gmatch("%-ffp%-contract=([%w%-]+)") do
      contract = m
   end
   local extra = {}
   for _, f in ipairs({"-menable-no-nans", "-menable-no-infs",
                       "-ffinite-math-only", "-ffast-math"}) do
      if out:find(f, 1, true) then
         extra[#extra + 1] = f
      end
   end
   local denormal = out:match("%-fdenormal%-fp%-math=([%w%-,]+)")
   if denormal then
      extra[#extra + 1] = "denormal " .. denormal
   end
   return contract, table.concat(extra, " ")
end

local version = run(cc .. " --version")
info("compiler: " .. firstLine(version) .. " (" .. fam .. ")")
info("numlu's switches: " .. cfg.fpflags)

-- ------------------------------------------------------------------
-- switches
-- ------------------------------------------------------------------

if parts.switches then
   local kernel = tpl .. "fma_contract.c"
   for _, arch in ipairs(archs) do
      for _, pragma in ipairs({false, true}) do
         local asm, out = compileAsm(kernel,
                                     flags(arch, cfg.fpflags, pragma),
                                     "sw_" .. arch)
         local label = arch .. (pragma and ", pragma" or "")
         if check(asm ~= nil, "numlu's switches compile (" .. label .. ")")
         then
            check(fmaCount(asm) == 0, "numlu's switches: no FMA "
                     .. "instruction (" .. label .. "), found "
                     .. fmaCount(asm))
            if not pragma then
               local d = diagnostics(out)
               check(#d == 0, "numlu's switches: no warning (" .. arch
                        .. ")" .. (d[1] and ": " .. d[1] or ""))
            end
         else
            print(out)
         end
      end
   end
   if fam ~= "gcc" then
      local contract = driverView(flags("x2", cfg.fpflags, false))
      check(contract == "off", "numlu's switches: the driver passes "
               .. "-ffp-contract=off, found " .. contract)
   end
   local asm = compileAsm(kernel,
                          flags("x2", F.raise .. " " .. cfg.fpflags, false),
                          "sw_raise")
   check(asm ~= nil and fmaCount(asm) == 0,
         "numlu's switches after \"" .. F.raise .. "\" passed in: no FMA "
            .. "instruction (x2), found " .. (asm and fmaCount(asm) or "-"))
   asm = compileAsm(kernel, flags("x2", modeFlags[F.contracting], false),
                    "sw_counter")
   if fam == "gcc" then
      info("counter-check: model \"" .. F.contracting .. "\" (x2): "
              .. (asm and fmaCount(asm) or "-") .. " FMA instructions")
   else
      check(asm ~= nil and fmaCount(asm) > 0, "counter-check: model \""
               .. F.contracting .. "\" without the switch contracts (x2), "
               .. (asm and fmaCount(asm) or "-") .. " FMA instructions")
   end
   for i, sp in ipairs(F.spellings) do
      local a, out = compileAsm(kernel, flags("x2", sp, false),
                                "sw_spell" .. i)
      local contract = fam ~= "gcc" and driverView(flags("x2", sp, false))
         or "-"
      local d = diagnostics(out)
      info("spelling \"" .. sp .. "\": " .. (a and "compiles" or "error")
              .. ", contraction " .. contract .. ", FMA "
              .. (a and fmaCount(a) or "-")
              .. (d[1] and ", " .. d[1] or ", no warning"))
   end
end

-- ------------------------------------------------------------------
-- modes
-- ------------------------------------------------------------------

if parts.modes then
   local kernel = tpl .. "fma_contract.c"
   local pragmaActs = {}
   for _, m in ipairs(F.modes) do
      local name, fp = m[1], m[2]
      local contract, extra = "-", ""
      if fam ~= "gcc" then
         contract, extra = driverView(flags(mainArch, fp, false))
      end
      local n = {}
      for _, arch in ipairs({mainArch, "x2"}) do
         for _, pragma in ipairs({false, true}) do
            local asm = compileAsm(kernel, flags(arch, fp, pragma), "mode")
            n[#n + 1] = arch .. (pragma and "+pragma " or " ")
               .. (asm and fmaCount(asm) or "error")
            if arch == "x2" and asm then
               pragmaActs[name] = pragmaActs[name] or {}
               pragmaActs[name][pragma] = fmaCount(asm)
               if pragma then
                  pragmaActs[name].kernels = fmaByKernel(asm)
               end
            end
         end
      end
      info("model " .. name .. " (\"" .. fp .. "\"): contraction "
              .. contract .. (extra ~= "" and ", " .. extra or "")
              .. "; FMA " .. table.concat(n, ", "))
   end
   for _, name in ipairs({"precise", "default", "fma"}) do
      local p = pragmaActs[name]
      if p and p[false] and p[true] then
         info("pragma under model " .. name .. " (x2): FMA " .. p[false]
                 .. " without, " .. p[true] .. " with the pragma -> "
                 .. (p[false] == 0 and "no contraction anyway"
                     or p[true] == 0 and "the pragma acts"
                     or p[true] < p[false] and "the pragma acts in part"
                     or "the pragma is ignored")
                 .. " (with the pragma per kernel: " .. p.kernels .. ")")
      end
   end
end

-- ------------------------------------------------------------------
-- zconj
-- ------------------------------------------------------------------

if parts.zconj then
   local mainObj, out = compileObj(tpl .. "fma_main.c",
                                   flags("base", cfg.fpflags, false),
                                   "fma_main")
   if check(mainObj ~= nil, "fma_main.c compiles with numlu's switches")
   then
      local variants = {}
      for _, arch in ipairs(archs) do
         variants[#variants + 1] = {"numlu", arch}
      end
      for _, arch in ipairs(archs) do
         variants[#variants + 1] = {F.contracting, arch}
      end
      if F.contracting ~= "fma" then
         variants[#variants + 1] = {"fma", mainArch}
      end
      if modeFlags.default and F.contracting ~= "default" then
         variants[#variants + 1] = {"default", mainArch}
      end
      if modeFlags.fast then
         variants[#variants + 1] = {"fast", mainArch}
      end
      local cpuFma
      for _, v in ipairs(variants) do
         local model, arch = v[1], v[2]
         local label = model .. ", " .. arch
         local fl = flags(arch, modeFlags[model], false)
         local kObj, kout = compileObj(tpl .. "fma_contract.c", fl,
                                       "fma_kernel")
         local exe, lout
         if kObj then
            exe, lout = link({mainObj, kObj}, fl, "fma_" .. model .. "_"
                                .. arch)
         end
         local r = {}
         if exe then
            r = parseResults(run(q(exe)))
         else
            print(kout, lout)
         end
         cpuFma = cpuFma or r.cpufma
         local text = "z * conj(z) not real " .. (r.zconj or "-")
            .. " of 4096 (largest |im|/re " .. (r.zconjmax or "-")
            .. "), complex products off " .. (r.cmul or "-")
            .. ", a * b + c off " .. (r.madd or "-")
         if model == "numlu" then
            check(r.zconj == "0" and r.cmul == "0" and r.madd == "0",
                  "numlu's switches (" .. arch .. "): " .. text)
         elseif model == F.contracting and arch == "x2"
            and r.cpufma == "1" and fam ~= "gcc" then
            check(r.zconj ~= nil and r.zconj ~= "0", "counter-check: "
                     .. label .. " contracts on this processor: " .. text)
         else
            info(label .. ": " .. text)
         end
      end
      info("processor has FMA instructions: "
              .. (cpuFma == "1" and "yes" or cpuFma == "0" and "no"
                  or "-"))
   else
      print(out)
   end
end

-- ------------------------------------------------------------------
-- nan
-- ------------------------------------------------------------------

-- The bit patterns of NaN, Inf, 1, -0 and 1e-310 (see nanval.c)
local nanArgs = " 7ff8000000000000 7ff0000000000000 3ff0000000000000"
   .. " 8000000000000000 000012688b70e62b"

local nanChecks = {"isnan", "selfne", "selfeq", "order", "isinf",
                   "isfinite", "fmax", "infops", "xminusx", "xtimes0",
                   "signzero", "count", "countisnan", "skipsum",
                   "propagate", "maxnan", "sort"}

local function csrBits(s)
   local v = s and tonumber(s)
   if not v then
      return "-"
   end
   local t = {}
   if v & 0x8000 ~= 0 then
      t[#t + 1] = "FTZ"
   end
   if v & 0x40 ~= 0 then
      t[#t + 1] = "DAZ"
   end
   return string.format("0x%04x", v)
      .. (#t > 0 and " " .. table.concat(t, "+") or "")
end

local function hasFtz(s)
   local v = s and tonumber(s)
   return v ~= nil and (v & 0x8040) ~= 0
end

if parts.nan then
   local inherit
   for _, m in ipairs(F.modes) do
      local name, fp = m[1], m[2]
      if name ~= "fma" then
         local fl = flags(mainArch, fp, false)
         local exe
         local src = q(tpl .. "nanval.c")
         local path = work .. "nanval_" .. name .. exeExt
         local cmd
         if msvc then
            cmd = cc .. nologo() .. fl .. " " .. src .. " "
               .. q("/Fe" .. path) .. " " .. q("/Fo" .. work .. "nanval"
                                                 .. objExt)
         else
            cmd = cc .. " " .. fl .. " -o " .. q(path) .. " " .. src
               .. " -lm -pthread"
         end
         local out, code = run(cmd)
         if code == 0 then
            exe = path
         end
         local r = {}
         if exe then
            local rout, rcode = run(q(exe) .. nanArgs)
            r = parseResults(rout)
            if rcode ~= 0 then
               info("model " .. name .. ": nanval exits with " .. rcode
                       .. ": " .. firstLine(rout))
            end
         end
         local failed = {}
         for _, c in ipairs(nanChecks) do
            if r["nan." .. c] ~= "1" then
               failed[#failed + 1] = c
            end
         end
         local macros = "__FAST_MATH__ " .. (r["macro.fastmath"] == "1"
                                              and "defined" or "undef")
            .. ", __FINITE_MATH_ONLY__ " .. (r["macro.finite"] or "-")
         local subs = "1e-310 * 0.5 = " .. (r["sub.main"] or "-")
            .. " in main, " .. (r["sub.thread"] or "-")
            .. " in a new thread"
         if name == "numlu" then
            if check(exe ~= nil, "nanval.c builds with numlu's switches")
            then
               check(#failed == 0, "numlu's switches: all "
                        .. #nanChecks .. " NaN checks hold"
                        .. (#failed > 0 and ", failed: "
                            .. table.concat(failed, " ") or ""))
               check(r["macro.fastmath"] == "0"
                        and (r["macro.finite"] == "undef"
                             or r["macro.finite"] == "0"),
                     "numlu's switches: " .. macros)
               check(not hasFtz(r["csr.main"]), "numlu's switches: no "
                        .. "FTZ/DAZ when main starts, MXCSR "
                        .. csrBits(r["csr.main"]))
               check(tonumber(r["sub.main"] or "0") ~= 0
                        and tonumber(r["sub.thread"] or "0") ~= 0,
                     "numlu's switches: " .. subs)
               if r["csr.main"] ~= "-" then
                  check(tonumber(r["sub.mainftz"] or "1") == 0,
                        "counter-check: with FTZ/DAZ set in main the "
                           .. "product is " .. (r["sub.mainftz"] or "-"))
               end
               inherit = r
            else
               print(out)
            end
         else
            info("model " .. name .. ": " .. (exe and "" or "no build; ")
                    .. "NaN checks failed: "
                    .. (#failed > 0 and table.concat(failed, " ")
                        or "none") .. "; " .. macros .. "; MXCSR at main "
                    .. csrBits(r["csr.main"]) .. "; " .. subs)
         end
      end
   end
   if inherit and inherit["csr.inherit"] ~= "-" then
      info("a native thread started after FTZ/DAZ was set in main: "
              .. "MXCSR " .. csrBits(inherit["csr.inherit"])
              .. ", product " .. (inherit["sub.inherit"] or "-") .. " -> "
              .. (hasFtz(inherit["csr.inherit"]) and "inherits"
                  or "does not inherit") .. " FTZ/DAZ")
   end
end

-- ------------------------------------------------------------------
-- lanes
-- ------------------------------------------------------------------

if parts.lanes then
   local nm = require("nanmod")
   local lanes = require("lanes").configure()
   lanes.require("nanmod")
   local small = tonumber("1e-310")
   local zero = tonumber("0")

   local function probe(s, z)
      local m = require("nanmod")
      local nan = z / z
      return m.csr(), s * 0.5, m.mul(s, 0.5), m.isnan(nan), m.selfne(nan),
         nan ~= nan, m.threadid()
   end
   local gen = lanes.gen("*", {required = {"nanmod"}}, probe)

   local function report(where, csr, lua, c, isn, ne, lne)
      local subOk = lua ~= 0 and c ~= 0
      check(subOk, where .. ": 1e-310 * 0.5 kept, Lua "
               .. string.format("%.17g", lua) .. ", C "
               .. string.format("%.17g", c) .. ", MXCSR "
               .. csrBits(csr))
      check(isn and ne and lne, where .. ": NaN checks in C (isnan, "
               .. "x != x) and in Lua (x ~= x)")
   end

   local mainCsr = nm.csr()
   local m = {probe(small, zero)}
   report("main thread of the interpreter", table.unpack(m, 1, 6))
   -- join returns true and then the results of the lane body
   local h = gen(small, zero)
   local l = {h:join()}
   if check(l[1] == true, "lane ran") then
      report("lane", table.unpack(l, 2, 7))
      check(l[8] ~= m[7], "the lane ran in another thread")
   end

   if mainCsr then
      nm.setcsr(mainCsr | 0x8040)
      local c = nm.mul(small, 0.5)
      check(c == 0, "counter-check: with FTZ/DAZ set in the main thread "
               .. "the product there is " .. string.format("%.17g", c))
      h = gen(small, zero)
      l = {h:join()}
      nm.setcsr(mainCsr)
      if l[1] == true then
         info("a lane started after FTZ/DAZ was set in the main thread: "
                 .. "MXCSR " .. csrBits(l[2]) .. ", product "
                 .. string.format("%.17g", l[4]) .. " -> "
                 .. (hasFtz(l[2]) and "inherits" or "does not inherit")
                 .. " FTZ/DAZ")
      else
         check(false, "lane after FTZ/DAZ ran")
      end
      check(nm.mul(small, 0.5) ~= 0, "main thread after restoring MXCSR: "
               .. "product kept")
   else
      info("no x86 control register on this processor")
   end
end

print(string.format("val-nan: %d OK, %d FAIL, %d INFO, %d s", counts.OK,
                    counts.FAIL, counts.INFO, os.time() - t0))
os.exit(counts.FAIL == 0 and 0 or 1)
