-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-gen (PLAN.md, phase 0): the prototype of the kernel generator
-- through add_custom_command (design section 14, #79, #88). Four parts:
--
--   kernels    genval (genval.c) checks the generated kernels against
--              its references, one process per group; the hashes of the
--              exact results must be those of the Linux test stand
--   files      the generated files of this build: the same bytes as on
--              the Linux test stand, 80 columns, no tabs, no paths, one
--              comment with the line in kernels.lua per kernel
--   generator  gen_kernels.lua run directly: the same bytes in five
--              processes, errors in the table name its line and change
--              no file, the list of files from CMake is checked
--   chain      a scratch project (genchain/, a path with a space) built
--              with the compiler and generator of this build: which
--              changes rerun the generator and what they recompile,
--              errors, deleted files, clean; then the rule without its
--              depfile and with the generated files as OUTPUT
--
-- Counts the lines: OK and FAIL are checks, INFO are measurements
-- without an expectation. Exits with 1 if a check failed.
--
-- Usage: lua val_gen.lua <val_gen_config.lua> <path of genval>
--          [generator]...
--   generator: further CMake generators for the chain, e.g.
--   "Unix Makefiles" or "NMake Makefiles" (default: the one of the
--   numlu build)

local windows = package.config:sub(1, 1) == "\\"
local cfgPath, genval = arg[1], arg[2]
assert(genval, "usage: lua val_gen.lua <val_gen_config.lua> "
          .. "<path of genval> [generator]...")
local cfg = dofile(cfgPath)
local generators = {cfg.generator}
for i = 3, #arg do
   generators[#generators + 1] = arg[i]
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

local function writeFile(path, text)
   local f = assert(io.open(path, "wb"))
   f:write(text)
   f:close()
end

local function cmakeE(...)
   local parts = {q(cfg.cmake), "-E"}
   for _, a in ipairs{...} do
      parts[#parts + 1] = q(a)
   end
   return run(table.concat(parts, " "))
end

-- A second passes for every file system's time stamps
local function pause()
   cmakeE("sleep", "1")
end

-- FNV-1a, 64 bits
local function fnv(s)
   local h = 0xcbf29ce484222325
   for i = 1, #s do
      h = (h ~ s:byte(i)) * 0x100000001b3
   end
   return string.format("%016x", h)
end

local FILES = {"gen_kernels.h", "gen_convert.c", "gen_compare.c",
               "gen_arith.c", "gen_vml.h", "gen_vml.c"}
local SOURCES = {"gen_kernels.lua", "gen_dtypes.lua", "kernels.lua",
                 "gen_rule.cmake"}

-- The generator run directly: returns output and code
local function generate(tablePath, dir, files, report)
   local parts = {q(cfg.lua), "-E", q(cfg.templates .. "/gen_kernels.lua")}
   if report then
      parts[#parts + 1] = "--report"
   end
   for _, a in ipairs{tablePath, dir, dir .. "/gen.d", dir .. "/gen.stamp"} do
      parts[#parts + 1] = q(a)
   end
   for _, name in ipairs(files or FILES) do
      parts[#parts + 1] = name
   end
   return run(table.concat(parts, " "))
end

print(string.format("val-gen: %s, %s", _VERSION,
                    windows and "Windows" or "POSIX"))
print("  " .. genval)

-- ------------------------------------------------------------------
-- kernels
-- ------------------------------------------------------------------

-- The hashes of the exact results, measured on the Linux test stand
-- (gcc, clang, icx, icx with -ax): the same on every compiler,
-- processor and system (design section 16, first tier; NaNs made equal)
local exact = {conv = "d93972071215069a", arith = "cb35a7b2d45d2892"}

local kernelCount
print("-- the generated kernels against genval's references")
for _, g in ipairs{"info", "conv", "cmp", "arith", "vml"} do
   local out, code = run(q(genval) .. " " .. g)
   local lines = 0
   for line in out:gmatch("[^\r\n]+") do
      local tag, text = line:match("^(%u+) (.*)$")
      if counts[tag] then
         tagged(tag, text)
         lines = lines + 1
      else
         print(line)
      end
   end
   if code ~= 0 or lines == 0 then
      tagged("FAIL", string.format("genval %s: exit code %s, %d lines", g,
                                   tostring(code), lines))
   end
   local c1, c2, c3, c4 = out:match("kernels: (%d+) conversions, (%d+) "
                                       .. "comparisons, (%d+) basic "
                                       .. "operations, (%d+) VML")
   if c1 then
      kernelCount = c1 + c2 + c3 + c4
   end
   if exact[g] then
      local got = out:match("hash " .. g .. " (%x+)")
      check(got == exact[g], string.format("exact results of %s give the "
                                              .. "hash of the Linux test "
                                              .. "stand (%s, expected %s)",
                                           g, tostring(got), exact[g]))
   end
end

-- ------------------------------------------------------------------
-- files
-- ------------------------------------------------------------------

-- The generated files of the Linux test stand: the same bytes everywhere
local hashes = {
   ["gen_kernels.h"] = "61398fa0ca8a25c0",
   ["gen_convert.c"] = "38b6cdc223de562e",
   ["gen_compare.c"] = "6e1c36d588257925",
   ["gen_arith.c"] = "45298d363f6cc659",
   ["gen_vml.h"] = "6b27f218ad17ef0c",
   ["gen_vml.c"] = "513bbd2f3e7122c0",
}

print("-- the generated files of this build")
do
   local comments, long, tabs, trail, cr, paths = 0, 0, 0, 0, 0, 0
   local function variants(p)
      return {p, (p:gsub("/", "\\"))}
   end
   for _, name in ipairs(FILES) do
      local text = readFile(cfg.gendir .. "/" .. name) or ""
      local h = fnv(text)
      check(h == hashes[name], string.format("%s has the bytes of the "
                                                .. "Linux test stand (%s, "
                                                .. "expected %s)", name, h,
                                             hashes[name]))
      for line in text:gmatch("([^\n]*)\n") do
         if #line > 80 then
            long = long + 1
         end
         if line:find("\t") then
            tabs = tabs + 1
         end
         if line:find("%s$") then
            trail = trail + 1
         end
         if line:find("\r") then
            cr = cr + 1
         end
         if line:find("^/%* kernels%.lua:%d+: ") then
            comments = comments + 1
         end
      end
      for _, dir in ipairs{cfg.templates, cfg.gendir} do
         for _, p in ipairs(variants(dir)) do
            if text:find(p, 1, true) then
               paths = paths + 1
            end
         end
      end
   end
   check(long + tabs + trail + cr == 0,
         string.format("generated lines within 80 columns, no tabs, no "
                          .. "trailing blanks, no \\r (%d, %d, %d, %d)",
                       long, tabs, trail, cr))
   check(paths == 0, "no path of the source or build tree in the "
            .. "generated files")
   check(kernelCount and comments == kernelCount,
         string.format("one comment with its line in kernels.lua per "
                          .. "kernel (%d comments, %s kernels)", comments,
                       tostring(kernelCount)))
   local stray = 0
   for _, name in ipairs(FILES) do
      if readFile(cfg.templates .. "/" .. name) then
         stray = stray + 1
      end
   end
   check(stray == 0, "no generated file in the source tree")
end

-- ------------------------------------------------------------------
-- generator
-- ------------------------------------------------------------------

print("-- the generator run directly")
local work = cfg.work
cmakeE("rm", "-rf", work)
cmakeE("make_directory", work)
local table0 = cfg.templates .. "/kernels.lua"
local good = {}
for _, name in ipairs(FILES) do
   good[name] = readFile(cfg.gendir .. "/" .. name)
end

do
   local same, runs = 0, 5
   for k = 1, runs do
      local dir = work .. "/det-" .. k
      cmakeE("make_directory", dir)
      local _, code = generate(table0, dir)
      local equal = code == 0
      for _, name in ipairs(FILES) do
         equal = equal and readFile(dir .. "/" .. name) == good[name]
      end
      same = same + (equal and 1 or 0)
   end
   check(same == runs, string.format("%d of %d runs, each a process of its "
                                        .. "own, write the bytes of the "
                                        .. "build", same, runs))
   -- Why pairs() must not decide the order of the output
   local probe = work .. "/pairs_order.lua"
   writeFile(probe, "local t = {}\nfor i = 1, 40 do t['k' .. i] = i end\n"
                .. "local o = {}\nfor k in pairs(t) do o[#o + 1] = k end\n"
                .. "io.write(table.concat(o, ' '))\n")
   local orders = {}
   local n = 0
   for _ = 1, 10 do
      local out = run(q(cfg.lua) .. " -E " .. q(probe))
      if not orders[out] then
         orders[out] = true
         n = n + 1
      end
   end
   tagged("INFO", string.format("pairs() over 40 string keys: %d different "
                                   .. "orders in 10 processes (the hash "
                                   .. "order of Lua varies per process)",
                                n))
   local src = readFile(cfg.templates .. "/gen_kernels.lua")
   local stripped = src:gsub("%-%-[^\n]*", "")
   check(not stripped:find("%f[%w_]pairs%s*%("), "gen_kernels.lua calls no "
            .. "pairs()")
   local out, code = generate(table0, work .. "/det-1", nil, true)
   check(code == 0, "the generator with --report")
   tagged("INFO", (out:gsub("[\r\n]+$", "")))
end

-- Errors in the table: the message names the line, nothing is written
do
   local base = readFile(table0)
   local _, nlines = base:gsub("\n", "")
   local L = nlines + 1 -- the line of an appended entry
   local cases = {
      {'binary{"add", "float16", expr = "a + b"}',
       "unknown dtype or group 'float16'", L},
      {'binary{"pow", "float64", exp = "a"}', "unknown field 'exp'", L},
      {'binay{"add", "float64", expr = "a + b"}',
       "unknown declaration 'binay'", L},
      {'binary{"add", "float64", expr = "a + b"}',
       "nl_addFloat64 already made by the entry in line", L},
      {'binary{"div", "int64", expr = "a / b; abort()"}',
       "expr must be one C expression", L},
      {'binary{"add", "float64", expr = "a + b"', "expected", L + 1},
   }
   -- a long path: Lua cuts chunk names in its messages to 60 characters
   local dir = work .. "/err-" .. string.rep("long", 16)
   cmakeE("make_directory", dir)
   local path = dir .. "/kernels.lua"
   local function prepare()
      for _, name in ipairs(FILES) do
         writeFile(dir .. "/" .. name, good[name])
      end
      os.remove(dir .. "/gen.stamp")
   end
   local function untouched()
      for _, name in ipairs(FILES) do
         if readFile(dir .. "/" .. name) ~= good[name] then
            return false
         end
      end
      return readFile(dir .. "/gen.stamp") == nil
   end
   for _, c in ipairs(cases) do
      prepare()
      writeFile(path, base .. c[1] .. "\n")
      local out, code = generate(path, dir)
      local where = path .. ":" .. c[3] .. ":"
      check(code ~= 0 and out:find(where, 1, true) ~= nil
               and out:find(c[2], 1, true) ~= nil and untouched(),
            string.format("table error \"%s\" fails with \"kernels.lua:%d: "
                             .. "%s\", no file written, no stamp", c[1],
                          c[3], c[2]))
      if code == 0 or not out:find(where, 1, true) then
         print("  " .. out:gsub("[\r\n]+$", ""))
      end
   end
   -- The list of files from CMake
   local lists = {
      {{"gen_kernels.h", "gen_convert.c", "gen_compare.c", "gen_vml.h",
        "gen_vml.c"}, "not listed: gen_arith.c"},
      {{"gen_kernels.h", "gen_convert.c", "gen_compare.c", "gen_arith.c",
        "gen_vml.h", "gen_vml.c", "gen_extra.c"}, "not written: gen_extra.c"},
   }
   for _, l in ipairs(lists) do
      prepare()
      local out, code = generate(table0, dir, l[1])
      check(code ~= 0 and out:find(l[2], 1, true) ~= nil and untouched(),
            "a CMake list of files that differs fails (\"" .. l[2]
               .. "\"), no file written")
   end
end

-- ------------------------------------------------------------------
-- chain
-- ------------------------------------------------------------------

local src = work .. "/src"
local exeName = windows and "main.exe" or "main"

-- A fresh copy of the scratch project and the generator's files
local function setup()
   cmakeE("rm", "-rf", src)
   for _, d in ipairs{src, src .. "/core", src .. "/backend"} do
      cmakeE("make_directory", d)
   end
   for _, f in ipairs{"CMakeLists.txt", "main.c", "core/CMakeLists.txt",
                      "backend/CMakeLists.txt"} do
      writeFile(src .. "/" .. f, readFile(cfg.templates .. "/genchain/"
                                             .. f))
   end
   for _, f in ipairs(SOURCES) do
      writeFile(src .. "/" .. f, readFile(cfg.templates .. "/" .. f))
   end
end

-- Configures the scratch project into a new build directory
local function configure(gen, variant)
   local tag = gen:gsub("%W", "") .. (variant ~= "" and "-" .. variant
                                         or "")
   local build = work .. "/build " .. tag
   cmakeE("rm", "-rf", build)
   local init = work .. "/init-" .. tag .. ".cmake"
   local lines = {
      "set(CMAKE_C_COMPILER [==[" .. cfg.cc .. "]==] CACHE FILEPATH \"\")",
      "set(CMAKE_BUILD_TYPE Release CACHE STRING \"\")",
      "set(LUA_EXECUTABLE [==[" .. cfg.lua .. "]==] CACHE FILEPATH \"\")",
      "set(GENCHAIN_MKL_INCLUDE [==[" .. cfg.mklinc
         .. "]==] CACHE PATH \"\")",
      "set(GENCHAIN_VARIANT \"" .. variant .. "\" CACHE STRING \"\")",
   }
   if gen == cfg.generator then
      lines[#lines + 1] = "set(CMAKE_MAKE_PROGRAM [==[" .. cfg.make
         .. "]==] CACHE FILEPATH \"\")"
   end
   writeFile(init, table.concat(lines, "\n") .. "\n")
   local out, code = run(table.concat({q(cfg.cmake), "-C", q(init), "-S",
                                       q(src), "-B", q(build), "-G",
                                       q(gen)}, " "))
   return build, out, code
end

-- Builds; returns code, generator runs, compiled files, output
local function build(dir, target)
   local out, code = run(q(cfg.cmake) .. " --build " .. q(dir)
                            .. (target and " --target " .. target or ""))
   local _, gen = out:gsub("Generating kernels from kernels%.lua", "")
   local _, comp = out:gsub("Building C object", "")
   return code, gen, comp, out
end

local function exeOutput(dir)
   local out = run(q(dir .. "/" .. exeName))
   return out:match("(%d+) comparisons")
end

local function chain(gen)
   print("-- the build chain with " .. gen .. " (scratch project)")
   setup()
   local b, out, code = configure(gen, "")
   if not check(code == 0, "configure the scratch project in a path with a "
                   .. "space") then
      print(out)
      return
   end
   local function step(what, wantCode, wantGen, wantComp)
      local c, g, n, o = build(b)
      -- wantComp: a number, false for "some", nil for "any"
      local comp = wantComp == nil or (wantComp == false and n > 0)
         or n == wantComp
      local ok = (wantCode == 0) == (c == 0) and g == wantGen and comp
      check(ok, string.format("%s: %s, generator %d, compiled %d", what,
                              c == 0 and "built" or "failed", g, n))
      if not ok then
         print("  " .. o:gsub("\n", "\n  "))
      end
      return c, g, n, o
   end
   local function touch(name)
      pause()
      writeFile(src .. "/" .. name, readFile(src .. "/" .. name))
   end
   local base = readFile(src .. "/kernels.lua")
   local _, nlines = base:gsub("\n", "")
   step("first build", 0, 1, false)
   check(exeOutput(b) == "22", "the program sees the table (22 "
            .. "comparisons)")
   step("second build does nothing", 0, 0, 0)
   touch("kernels.lua")
   step("kernels.lua touched: generator runs, nothing compiled", 0, 1, 0)
   step("then nothing", 0, 0, 0)
   touch("gen_kernels.lua")
   step("gen_kernels.lua touched: generator runs, nothing compiled", 0, 1,
        0)
   touch("gen_dtypes.lua")
   step("helper gen_dtypes.lua (only in the depfile) touched: generator "
           .. "runs, nothing compiled", 0, 1, 0)
   pause()
   local more = base .. 'compare{"le", "float", expr = "a <= b"}\n'
   writeFile(src .. "/kernels.lua", more)
   local _, _, n = step("entry added to kernels.lua: generator runs, files "
                           .. "recompiled", 0, 1, false)
   tagged("INFO", string.format("entry added: %d files recompiled (those "
                                   .. "that include the changed header)",
                                n))
   check(exeOutput(b) == "24", "the program sees the new entry (24 "
            .. "comparisons)")
   local snap = {}
   for _, name in ipairs(FILES) do
      snap[name] = readFile(b .. "/gen/" .. name)
   end
   pause()
   writeFile(src .. "/kernels.lua", more
                .. 'binary{"add", "float16", expr = "a + b"}\n')
   local _, _, _, o = step("unknown dtype in the table: the build fails", 1,
                           1)
   local where = "kernels.lua:" .. (nlines + 2) .. ": unknown dtype"
   check(o:find(where, 1, true) ~= nil, "the build output names \"" .. where
            .. "\"")
   local same = true
   for _, name in ipairs(FILES) do
      same = same and readFile(b .. "/gen/" .. name) == snap[name]
   end
   check(same, "the generated files of the last good run are unchanged")
   step("built again without a fix: generator runs again, fails again", 1,
        1)
   pause()
   writeFile(src .. "/kernels.lua", more)
   step("table fixed: generator runs, nothing compiled", 0, 1, 0)
   pause()
   writeFile(src .. "/kernels.lua", more
                .. 'binary{"div", "int64", expr = "a +/ b"}\n')
   _, _, _, o = step("a C expression with an error: the compiler fails", 1,
                     1)
   local line = tonumber(o:match("gen_arith%.c[:(](%d+)"))
   local entry
   if line then
      local k = 0
      for l in (readFile(b .. "/gen/gen_arith.c") or ""):gmatch("([^\n]*)\n")
      do
         k = k + 1
         if k > line then
            break
         end
         entry = tonumber(l:match("^/%* kernels%.lua:(%d+): ")) or entry
      end
   end
   check(entry == nlines + 2,
         string.format("the compiler names gen_arith.c line %s, below the "
                          .. "comment \"kernels.lua:%s\" (entry in line %d)",
                       tostring(line), tostring(entry), nlines + 2))
   pause()
   writeFile(src .. "/kernels.lua", more)
   step("table fixed again", 0, 1, false)
   os.remove(b .. "/gen/gen_compare.c")
   if gen:find("Ninja") then
      step("gen_compare.c deleted: generator runs", 0, 1, false)
      check(readFile(b .. "/gen/gen_compare.c") ~= nil, "gen_compare.c is "
               .. "back")
   else
      -- Makefiles know no rule for a byproduct: the file comes back only
      -- when the stamp is gone (clean, or deleted by hand)
      local c1, g = build(b)
      os.remove(b .. "/gen/gen.stamp")
      local c2, g2 = build(b)
      tagged("INFO", string.format("gen_compare.c deleted: exit %d, "
                                      .. "generator %d; then gen.stamp "
                                      .. "deleted: exit %d, generator %d",
                                   c1, g, c2, g2))
   end
   local c = build(b, "clean")
   local gone = 0
   for _, name in ipairs(FILES) do
      gone = gone + (readFile(b .. "/gen/" .. name) and 0 or 1)
   end
   tagged("INFO", string.format("target clean: exit %d, %d of %d "
                                   .. "generated files removed",
                                c, gone, #FILES))
   step("after clean: generator runs", 0, 1, false)

   -- Counter-checks: the rule without one of its parts
   setup()
   b = configure(gen, "nodepfile")
   build(b)
   touch("gen_dtypes.lua")
   local _, g = build(b)
   check(g == 0, string.format("counter-check: without DEPFILE a touched "
                                  .. "helper module goes unnoticed "
                                  .. "(generator %d)", g))
   setup()
   b = configure(gen, "outputs")
   local runs = {}
   _, runs[1] = build(b)
   touch("kernels.lua")
   for k = 2, 4 do
      _, runs[k] = build(b)
   end
   tagged("INFO", string.format("generated files as OUTPUT, no stamp: "
                                   .. "generator runs per build %d, then "
                                   .. "kernels.lua touched: %d, %d, %d "
                                   .. "(Makefiles: on every build)",
                                runs[1], runs[2], runs[3], runs[4]))
end

for _, gen in ipairs(generators) do
   chain(gen)
end

print(string.format("val-gen: %d OK, %d FAIL, %d INFO, %d s",
                    counts.OK, counts.FAIL, counts.INFO,
                    os.time() - t0))
os.exit(counts.FAIL == 0 and 0 or 1)
