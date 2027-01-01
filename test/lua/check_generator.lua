-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- Check of the kernel generator (task gen-math, design section 14, #242,
-- #270), run by the CTest test test_generator with the Lua of LUA_HINTS;
-- plain Lua 5.5, no modules:
--   lua -E check_generator.lua <tools dir> <file>...
-- <tools dir> holds gen_kernels.lua, its helper modules and kernels.lua,
-- <file>... are the names the CMake rule expects. The generator runs in
-- this process, in an environment whose io and os stand in for the real
-- ones, so nothing is written to disk. It checks that
--   1. the table of the repository gives exactly those files, a stamp and
--      a depfile, and a second run writes only the stamp;
--   2. the field doc puts its text into nlgen_doc.c, in table order, and
--      changes no other file; every text of the repository documents the
--      function whose declaration it stands in;
--   3. an error in the table is reported with its path and line, ends with
--      exit code 1 and leaves every file as it was, and so does a list of
--      files that differs.
-- Each failure is a line "check_generator: <what>"; the exit code is 1 if
-- any.

local toolsDir = arg[1]
if not arg[2] then
   io.stderr:write("usage: lua check_generator.lua <tools dir> <file>...\n")
   os.exit(2)
end
local FILES = table.move(arg, 2, #arg, 1, {})

local checks, failures = 0, 0
local function check(ok, fmt, ...)
   checks = checks + 1
   if not ok then
      failures = failures + 1
      io.write("check_generator: ", string.format(fmt, ...), "\n")
   end
   return ok
end

local function readFile(name)
   local f <close> = assert(io.open(name, "rb"))
   return f:read("a")
end

-- ---- One run ---------------------------------------------------------

local TABLE = "somewhere/with a blank/kernels.lua"
local EXIT = {}         -- raised in place of os.exit

-- Runs the generator with the text of a table, the files that exist
-- (name -> text, changed by the run) and the file list. Returns the exit
-- code, what it printed to stderr and stdout, and the names it wrote.
local function run(tableText, disk, files)
   local err, out, wrote, code = {}, {}, {}, 0
   local env = setmetatable({}, {__index = _G})
   env.arg = table.move(files, 1, #files, 6,
                        {[0] = toolsDir .. "/gen_kernels.lua", "--report",
                         TABLE, "out", "out/gen.d", "out/gen.stamp"})
   env.os = {clock = os.clock, exit = function(c)
      code = c
      error(EXIT, 0)
   end}
   env.print = function(s) out[#out + 1] = s end
   env.io = {
      stderr = {write = function(_, ...) err[#err + 1] = table.concat{...} end},
      open = function(name, mode)
         if mode == "wb" then
            local parts = {}
            return {
               write = function(_, s) parts[#parts + 1] = s end,
               close = function()
                  disk[name] = table.concat(parts)
                  wrote[#wrote + 1] = name
               end}
         end
         local text = name == TABLE and tableText or disk[name]
         return text and {read = function() return text end,
                          close = function() end}
      end}
   local chunk = assert(loadfile(toolsDir .. "/gen_kernels.lua", "t", env))
   local ok, e = xpcall(chunk, function(m)
      return m == EXIT and m or debug.traceback(m)
   end)
   if not ok and e ~= EXIT then
      code, err[#err + 1] = "crash", tostring(e)
   end
   return code, table.concat(err), table.concat(out, "\n"), wrote
end

local function outName(name)
   return "out/" .. name
end

local good = readFile(toolsDir .. "/kernels.lua")
local _, goodLines = good:gsub("\n", "")

-- ---- 1. The table of the repository ----------------------------------

local disk = {}
local code, err, report, wrote = run(good, disk, FILES)
check(code == 0 and err == "", "the table of the repository: exit code %s, %s",
      code, err)
check(#wrote == #FILES + 2 and wrote[#wrote] == "out/gen.stamp",
      "%d files written, the last is %s", #wrote, wrote[#wrote])
for _, name in ipairs(FILES) do
   check(disk[outName(name)], "%s not written", name)
end
local kernels, vml = report:match("(%d+) kernels, (%d+) VML functions")
check(disk["out/nlgen_select.c"]:find("nl_kernCount = " .. tostring(kernels)
                                         .. ";", 1, true)
         and disk["out/nlgen_vml.c"]:find("be_vmlCount = " .. tostring(vml)
                                             .. ";", 1, true),
      "the counts of the report: %s", report)
-- the depfile names what the generator loads, blanks escaped
local dep = disk["out/gen.d"]
for _, name in ipairs{"gen_kernels.lua", "gen_dtypes.lua", "gen_math.lua",
                      "gen_reduce.lua", "gen_order.lua",
                      "somewhere/with\\ a\\ blank/kernels.lua"} do
   check(dep:find(name, 1, true), "the depfile does not name %s", name)
end
_, _, _, wrote = run(good, disk, FILES)
check(#wrote == 1 and wrote[1] == "out/gen.stamp",
      "a second run writes %s", table.concat(wrote, " "))

-- ---- 2. The field doc ------------------------------------------------

local function edited(from, to, text)
   local s, n = (text or good):gsub(from, (to:gsub("%%", "%%%%")))
   assert(n == 1, "check_generator: edit of the table: " .. from)
   return s
end

do
   local texts = 0
   for name, block in disk["out/nlgen_doc.c"]:gmatch(
      "/%* kernels%.lua:%d+: ([%w_]+) %*/\n/%*%*%*\n(.-)\n%*/\n") do
      texts = texts + 1
      check(block:find("\n@function " .. name .. "\n", 1, true),
            "the doc text of %s has no line '@function %s'", name, name)
   end
   local _, docs = good:gsub("doc = %[%[\n", "")
   check(texts > 0 and texts == docs, "%d texts in nlgen_doc.c, %d in "
            .. "the table", texts, docs)
end

do
   -- the table without its texts has a file without blocks
   local bare = good:gsub(",?%s*doc = %[%[.-%]%]", "")
   local plain, new = {}, {}
   code, err = run(bare, plain, FILES)
   check(code == 0 and not plain["out/nlgen_doc.c"]:find("/***", 1, true),
         "the table without doc: exit code %s, %s", code, err)
   local text = edited("\nwhere{}", "\nwhere{doc = '\\nPicks.\\n@tparam M\\n'}",
                       bare)
   text = edited('unary{"neg", ', 'unary{"neg", doc = "Negates.", ', text)
   code, err = run(text, new, FILES)
   check(code == 0, "a table with doc: %s", err)
   local doc = new["out/nlgen_doc.c"] or ""
   local a = doc:find("@module numlu", 1, true)
   local b = doc:find("@section elementwise", 1, true)
   local c = doc:find("/***\nNegates.\n*/", 1, true)
   local d = doc:find("/***\nPicks.\n@tparam M\n*/", 1, true)
   check(a and b and c and d and a < b and b < c and c < d,
         "nlgen_doc.c with two texts:\n%s", doc)
   for _, name in ipairs(FILES) do
      if name ~= "nlgen_doc.c" then
         check(new[outName(name)] == plain[outName(name)],
               "a doc text changes %s", name)
      end
   end
end

-- ---- 3. Errors ---------------------------------------------------------

-- The run must fail with a message that begins with want, and write
-- nothing
local function mustFail(what, text, want, files)
   local before = {}
   for k, v in next, disk do
      before[k] = v
   end
   local c, e, _, w = run(text, disk, files or FILES)
   check(c == 1 and e:sub(1, #want) == want, "%s: exit code %s, %q instead "
            .. "of %q", what, c, e, want)
   check(#w == 0, "%s: %s written", what, table.concat(w, " "))
   for k, v in next, before do
      check(disk[k] == v, "%s: %s changed", what, k)
   end
end

-- Each entry is put behind the table, on a line of its own
for _, case in ipairs{
   {'unary{"neg", real = "x"}', "neg already declared in line "},
   {'binary{"Bad", real = "x"}', "name of the function expected"},
   {'unary{real = "x"}', "name of the function expected"},
   {'unary{"new"}', "new has no form (bool, int, real, complex)"},
   {'unary{"new", rael = "x"}', "unknown field 'rael'"},
   {'unary{"new", real = 5}',
    "field 'real' must be a C expression or vml(...)"},
   {'unary{"new", int = vml("Exp")}',
    "VML computes only real and complex values"},
   {'unary{"new", real = vml("exp")}',
    "vml: name of a VML function expected"},
   {'unary{"new", real = vml("Ln", {scale = "NL_PI"})}',
    "vml: scale is for the complex form"},
   {'unary{"new", complex = vml("Arg", {result = "float32"})}',
    "vml: result must be float64 or complex128"},
   {'unary{"new", real = "x", result = "float65"}',
    "unknown dtype 'float65'"},
   {'unary{"new", real = "x", storage = "array"}',
    "field 'storage' must be true or false"},
   {'binary{"new", real = "x", storage = "all"}',
    "field 'storage' must be 'array' or 'scalar'"},
   {'unary{"new", real = "x", doc = "a */ b"}',
    "field 'doc' must be a text without '*/'"},
   {'unary{"new", real = "x", doc = 1}', "field 'doc' must be a string"},
   {'conj{doc = "ends */ here"}',
    "field 'doc' must be a text without '*/'"},
   {'clip{int = "x"}', "clip already declared in line "},
   {'where{}', "where already declared in line "},
   {'zero{mask = true}', "unknown field 'mask'"},
   {'convert{mask = 1}', "field 'mask' must be true or false"},
   {'fill{}', "fill already declared in line "},
   {'reduce{"sum", int = "x"}', "reduction sum already declared in line "},
   {'reduce{"Bad", int = "x"}', "name of the function expected"},
   {'reduce{"new"}', "new has no form (bool, int, real, complex, select)"},
   {'reduce{"new", storage = "x"}', "unknown field 'storage'"},
   {'reduce{"new", select = "<="}', "field 'select' must be '<' or '>'"},
   {'reduce{"new", select = "<", int = "x"}',
    "field 'int' does not go with 'select'"},
   {'reduce{"new", as = "int", int = "x"}', "field 'as' must be 'bool'"},
   {'reduce{"new", as = "bool"}', "as = 'bool' needs the int form"},
   {'reduce{"new", as = "bool", int = "x", real = "x"}',
    "field 'real' does not go with 'as'"},
   {'reduce{"new", about = "sum", real = pairwise}',
    "field 'about' must be 'mean'"},
   {'reduce{"new", about = "mean"}', "about = 'mean' needs real = pairwise"},
   {'reduce{"new", about = "mean", real = "x"}',
    "about = 'mean' needs real = pairwise"},
   {'reduce{"new", about = "mean", real = pairwise, complex = pairwise}',
    "field 'complex' does not go with 'about'"},
   {'reduce{"new", about = "mean", select = "<", real = pairwise}',
    "only one of 'select', 'as' and 'about'"},
   {'reduce{"new", place = true, int = "x"}',
    "field 'place' needs 'select'"},
   {'reduce{"new", place = "<", select = "<"}',
    "field 'place' must be true or false"},
   {'reduce{"new", bool = pairwise}',
    "pairwise is for the real and the complex form"},
   {'reduce{"new", int = pairwise}',
    "pairwise is for the real and the complex form"},
   {'reduce{"new", real = vml("Exp")}',
    "field 'real' must be a C expression or pairwise"},
   {'accumulate{"cumsum", row = "add", int = "x", real = "x", complex = "x"}',
    "reduction cumsum already declared in line "},
   {'accumulate{"new"}',
    "name of the function expected, cum and what is cumulated"},
   {'accumulate{"cumnew", int = "x", real = "x", complex = "x"}',
    "cumnew needs the fields int, real, complex and row"},
   {'accumulate{"cumnew", row = "add", int = "x", real = pairwise}',
    "field 'real' must be a string"},
   {'accumulate{"cumnew", bool = "x"}', "unknown field 'bool'"},
   {'sort{}', "sort already declared in line "},
   {'search{}', "search already declared in line "},
   {'sort{"sort"}', "unknown field '1'"},
   {'unray{"new"}', "unknown declaration 'unray'"},
   {'unary{"new", real = "x"', "'}' expected near <eof>"}
} do
   mustFail(case[1], good .. case[1],
            "gen_kernels: " .. TABLE .. ":" .. goodLines + 1 .. ": "
               .. case[2])
end
mustFail("no zero{}", edited("\nzero{}", "\n"), "gen_kernels: ")
mustFail("no search{}", edited("\nsearch{}", "\n"), "gen_kernels: ")
mustFail("a generated line that is too long",
         edited('real = "x / y"', 'real = "x' .. (" + y"):rep(30) .. '"'),
         "gen_kernels: nlgen_binary.c:")
do
   local fewer = table.move(FILES, 2, #FILES, 1, {})
   mustFail("a file not listed", good, "gen_kernels: the CMake rule lists "
               .. "other files than the generator writes; not listed: "
               .. FILES[1] .. "\n", fewer)
   local more = table.move(FILES, 1, #FILES, 1, {})
   more[#more + 1] = "nlgen_more.c"
   mustFail("a file not written", good, "gen_kernels: the CMake rule lists "
               .. "other files than the generator writes; not written: "
               .. "nlgen_more.c\n", more)
end

if failures > 0 then
   io.write(string.format("check_generator: %d of %d checks failed\n",
                          failures, checks))
   os.exit(1)
end
print(string.format("check_generator: %d checks passed (%s kernels, %s VML "
                       .. "functions)", checks, kernels, vml))
