-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- The kernel generator of numlu (tasks gen-base, gen-math, red-sum and
-- sel-sort; design section 14, "Generation of the kernels", #79, #88, #229,
-- #242, #270, #277, #283).
-- Reads the kernel table (kernels.lua) and writes plain C files into the
-- build directory: the kernels as run functions of nl_iterRuns and the
-- tables of src/core/nlkernel.h that hold them (this file: the kernels
-- without computation; gen_math.lua: the elementwise functions;
-- gen_reduce.lua: the reductions and the cumulative functions;
-- gen_order.lua: sorting and searching), the block functions that call
-- VML with the tables of src/backend/bevml.h, and the ldoc blocks of the
-- table.
-- Standard Lua 5.5 only, run with
-- lua -E by the interpreter of LUA_HINTS (LUA_PATH and LUA_INIT of the
-- environment ignored); helper modules are loaded by path with loadfile.
-- The prototype was validation/templates/gen_kernels.lua (val-gen).
--
-- The rules the build chain relies on (tools/gen_kernels.cmake; G61):
--   * Every output is computed in memory first; nothing is written if the
--     table has an error, so the build fails and the files of the last
--     good run stay.
--   * A file is written only if its content changed, so a touched table
--     or a change without effect recompiles nothing.
--   * The stamp file is written last; it is the OUTPUT of the custom
--     command, the generated files are its BYPRODUCTS.
--   * The depfile names every Lua file the generator loaded, so a new
--     helper module needs no change of DEPENDS.
--   * The generated text depends only on the table: no paths, no time,
--     no order from pairs() (Lua randomizes the hash order per process),
--     numbers only as decimal integers (the C runtimes print %a
--     differently), "\n" line ends on every system ("wb"), no line
--     longer than 80 columns.
--   * The files the CMake rule lists must be the files the generator
--     writes, otherwise an error names the difference.
--
-- Errors in the table are reported as "<path of kernels.lua>:<line>:
-- <message>", the form compilers use, so that Emacs' compilation mode
-- jumps to the entry; the generated C names the line of its entry in a
-- comment above each kernel.
--
-- Usage: lua -E gen_kernels.lua [--report] <kernels.lua> <out dir>
--          <depfile> <stamp> <file>...
--   <file>...  the names of the generated files the CMake rule expects
--   --report   print the number of kernels, lines and bytes and the CPU
--              time to stdout (the build runs without it)

local USAGE = "usage: lua -E gen_kernels.lua [--report] <kernels.lua> "
   .. "<out dir> <depfile> <stamp> <file>..."

local function fail(msg)
   io.stderr:write("gen_kernels: ", msg, "\n")
   os.exit(1)
end

local args = {}
local report = false
for i = 1, #arg do
   if arg[i] == "--report" then
      report = true
   else
      args[#args + 1] = arg[i]
   end
end
local tablePath, outDir, depPath, stampPath = args[1], args[2], args[3],
   args[4]
if not stampPath or not args[5] then
   fail(USAGE)
end
local expected = {}
for i = 5, #args do
   expected[#expected + 1] = args[i]
end

-- Every Lua file loaded goes into the depfile
local loaded = {}
local function loadTracked(path)
   local chunk, err = loadfile(path, "t")
   if not chunk then
      fail(err)
   end
   loaded[#loaded + 1] = path
   return chunk
end

local genDir = arg[0]:match("^(.*)[/\\]") or "."
loaded[1] = arg[0]
local dtypes = loadTracked(genDir .. "/gen_dtypes.lua")()

-- ------------------------------------------------------------------
-- dtypes
-- ------------------------------------------------------------------

local KINDS = {bool = 0, int = 1, float = 2, complex = 3}

for i, d in ipairs(dtypes) do
   d.code = i - 1
   d.macro = "NL_" .. d.name:upper()
   d.rank = KINDS[d.kind]
end

-- Range of an integer dtype as Lua integers (uint32 fits int64)
local function intRange(d)
   if d.kind == "bool" then
      return 0, 1
   elseif d.signed then
      if d.bits == 64 then
         return math.mininteger, math.maxinteger
      end
      return -(1 << (d.bits - 1)), (1 << (d.bits - 1)) - 1
   else
      return 0, (1 << d.bits) - 1
   end
end

-- The pairs of design section 7. same_kind (assign, in place): the same
-- dtype, or no storage type and the kind of to not lower than that of
-- from. Comparable (equal, isclose): the same dtype, or two computing or
-- helper types (#179).
local function sameKind(from, to)
   return from == to or (from.class ~= "storage" and to.class ~= "storage"
                         and to.rank >= from.rank)
end

local function comparable(a, b)
   return a == b or (a.class ~= "storage" and b.class ~= "storage")
end

-- ------------------------------------------------------------------
-- The table: one declaration per family, each records its line
-- ------------------------------------------------------------------

local families = {} -- family name -> line of its entry
local order = {}    -- family names in table order

local function entryError(line, msg)
   error(tablePath .. ":" .. line .. ": " .. msg, 0)
end

local function checkKeys(t, line, allowed)
   if type(t) ~= "table" then
      entryError(line, "table expected")
   end
   for k, v in next, t do
      if not allowed[k] then
         entryError(line, "unknown field '" .. tostring(k) .. "'")
      end
      if allowed[k] == "boolean" and type(v) ~= "boolean" then
         entryError(line, "field '" .. k .. "' must be true or false")
      elseif (allowed[k] == "string" or allowed[k] == "doc")
         and type(v) ~= "string" then
         entryError(line, "field '" .. k .. "' must be a string")
      elseif allowed[k] == "doc" and v:find("*/", 1, true) then
         entryError(line, "field 'doc' must be a text without '*/'")
      end
   end
end

local function addFamily(name, line)
   if families[name] then
      entryError(line, name .. " already declared in line "
                    .. families[name])
   end
   families[name] = line
   order[#order + 1] = name
end

local env = {}

function env.convert(t)
   local line = debug.getinfo(2, "l").currentline
   checkKeys(t, line, {mask = "boolean"})
   addFamily(t.mask and "convertMask" or "convert", line)
end

local conjDoc           -- conj is an elementwise function: its text goes
                        -- into their section of the reference (#273)
function env.conj(t)
   local line = debug.getinfo(2, "l").currentline
   checkKeys(t, line, {doc = "doc"})
   addFamily("conj", line)
   conjDoc = {name = "conj", line = line, doc = t.doc}
end

function env.fill(t)
   local line = debug.getinfo(2, "l").currentline
   checkKeys(t, line, {mask = "boolean"})
   addFamily(t.mask and "fillMask" or "fill", line)
end

function env.equal(t)
   local line = debug.getinfo(2, "l").currentline
   checkKeys(t, line, {})
   addFamily("equal", line)
end

function env.isclose(t)
   local line = debug.getinfo(2, "l").currentline
   checkKeys(t, line, {})
   addFamily("isclose", line)
end

-- unary, binary, clip, where, zero and vml: the elementwise functions
local mathGen = loadTracked(genDir .. "/gen_math.lua")()
local elementwise = mathGen.declare(env, {
   dtypes = dtypes, entryError = entryError, checkKeys = checkKeys,
   addFamily = addFamily, families = families})

-- reduce, pairwise and accumulate: the reductions and the cumulative
-- functions
local reductions = loadTracked(genDir .. "/gen_reduce.lua")().declare(env, {
   dtypes = dtypes, entryError = entryError, checkKeys = checkKeys})

-- sort and search
local ordering = loadTracked(genDir .. "/gen_order.lua")().declare(env, {
   dtypes = dtypes, checkKeys = checkKeys, addFamily = addFamily,
   families = families})

setmetatable(env, {__index = function(_, k)
   error("unknown declaration '" .. tostring(k) .. "'", 2)
end})

-- The table is loaded under the short chunk name "kernels.lua" and the
-- path put back in front of Lua's own messages (syntax errors, unknown
-- declarations): Lua cuts a chunk name to 60 characters and puts "..."
-- before the rest, so a long path would not reach Emacs whole
local function tableError(msg)
   msg = tostring(msg)
   if msg:sub(1, 12) == "kernels.lua:" then
      msg = tablePath .. msg:sub(12)
   end
   fail(msg)
end

do
   local f = io.open(tablePath, "rb")
   if not f then
      fail("cannot read " .. tablePath)
   end
   local text = f:read("a")
   f:close()
   local chunk, err = load(text, "=kernels.lua", "t", env)
   if not chunk then
      tableError(err)
   end
   loaded[#loaded + 1] = tablePath
   local ok
   ok, err = pcall(chunk)
   if not ok then
      tableError(err)
   end
end

-- Every family of nlkernel.h must be declared: its table is extern there
for _, name in ipairs{"convert", "convertMask", "conj", "fill",
                      "fillMask", "equal", "isclose", "clip", "where",
                      "zero", "sort", "search"} do
   if not families[name] then
      fail(tablePath .. ":1: the table of nlkernel.h for '" .. name
              .. "' is not declared")
   end
end

-- ------------------------------------------------------------------
-- C text
-- ------------------------------------------------------------------

-- The header of every C file (CONTRIBUTING.md, section 6) plus the note
local LICENSE = [[
/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** Generated by gen_kernels.lua from kernels.lua - do not edit.
*/
]]
local HEAD = LICENSE .. '\n#include "nlport.h"\n'

-- A function head: the parameters continue under the opening parenthesis
-- if the line would pass 80 columns
local PARAMS = {"void *ctx", "int64_t n", "char *const p[]",
                "const int64_t s[]"}

local function head(name)
   local first = "static void " .. name .. "("
   local lines, cur = {}, first
   for i, par in ipairs(PARAMS) do
      local piece = par .. (i < #PARAMS and "," or ") {")
      if cur:sub(-1) ~= "(" and #cur + 1 + #piece > 80 then
         lines[#lines + 1] = cur
         cur = string.rep(" ", #first) .. piece
      else
         cur = cur .. ((cur:sub(-1) == "(") and "" or " ") .. piece
      end
   end
   lines[#lines + 1] = cur
   return table.concat(lines, "\n")
end

-- The checks of the dtype facts against the core, at the top of every
-- generated file: codes from nldtype.h, sizes of the C types
local function factChecks(out)
   for _, d in ipairs(dtypes) do
      out[#out + 1] = "_Static_assert(" .. d.macro .. " == " .. d.code
         .. ", \"gen_dtypes.lua: " .. d.name .. "\");"
   end
   out[#out + 1] = "_Static_assert(NL_NDTYPES == " .. #dtypes
      .. ", \"gen_dtypes.lua: all dtypes\");"
   for _, d in ipairs(dtypes) do
      out[#out + 1] = "_Static_assert(sizeof(" .. d.ctype .. ") == "
         .. d.size .. ", \"gen_dtypes.lua: " .. d.name .. "\");"
   end
   out[#out + 1] = ""
end

-- One kernel. k: name (C name), line, what (comment), ops (the C type
-- of each operand), ctx (lines before the loops), body(ind, ref, i)
-- (the lines for element i; ref(op) the element of operand op as an
-- lvalue); the loop runs over typed pointers if every operand is
-- contiguous, otherwise over byte offsets i * s[op] (no pointer beyond
-- the last element is formed)
local function kernel(k, out)
   out[#out + 1] = "/* kernels.lua:" .. k.line .. ": " .. k.what .. " */"
   out[#out + 1] = head(k.name)
   out[#out + 1] = "  int64_t i;"
   for _, l in ipairs(k.ctx) do
      out[#out + 1] = "  " .. l
   end
   local cond = {}
   for op, t in ipairs(k.ops) do
      cond[#cond + 1] = "s[" .. (op - 1) .. "] == " .. t.size
   end
   local test = "  if (" .. table.concat(cond, " && ") .. ") {"
   if #test > 80 then
      test = "  if (" .. table.concat(cond, " && ", 1, 2) .. "\n      && "
         .. table.concat(cond, " && ", 3) .. ") {"
   end
   out[#out + 1] = test
   for op, t in ipairs(k.ops) do
      local q = t.read and "const " or ""
      out[#out + 1] = "    " .. q .. t.ctype .. " *q" .. (op - 1)
         .. " = (" .. q .. t.ctype .. " *)p[" .. (op - 1) .. "];"
   end
   out[#out + 1] = "    for (i = 0; i < n; i++) {"
   k.body("      ", function(op)
      return "q" .. op .. "[i]"
   end)
   out[#out + 1] = "    }"
   out[#out + 1] = "  } else {"
   out[#out + 1] = "    for (i = 0; i < n; i++) {"
   k.body("      ", function(op)
      local t = k.ops[op + 1]
      return "(*(" .. (t.read and "const " or "") .. t.ctype .. " *)(p["
         .. op .. "] + i * s[" .. op .. "]))"
   end)
   out[#out + 1] = "    }"
   out[#out + 1] = "  }"
   out[#out + 1] = "}"
   out[#out + 1] = ""
end

local function emit(out, ind, line)
   out[#out + 1] = ind .. line
end

-- An operand: the dtype's C type, or bool's for a mask or a result
local function operand(d, read)
   return {ctype = d.ctype, size = d.size, read = read}
end
local MASK = {ctype = "uint8_t", size = 1, read = true}
local BOOLOUT = {ctype = "uint8_t", size = 1, read = false}

-- ---- Conversions ---------------------------------------------------

-- The exclusive bounds a floating-point value must lie between to
-- convert to the integer dtype d, as C literals: the integers next to
-- the range, all exact in double; int64 has an inclusive lower bound,
-- because -2^63 - 1 is not a double
local function floatBounds(d)
   if d.bits == 64 then
      return "x >= -9223372036854775808.0 && x < 9223372036854775808.0"
   end
   local lo, hi = intRange(d)
   return string.format("x > %d.0 && x < %d.0", lo - 1, hi + 1)
end

-- Check and value of one conversion, x the source element: cond (the
-- refusal, or nil) and one expression, or two for a complex target. A
-- complex source has a complex target (complex to real has no kernel)
local function conversion(from, to)
   if to.kind == "bool" then
      return nil, {"(uint8_t)(x != 0)"}
   end
   local src = from.kind == "bool" and "(x != 0)" or "x"
   if to.kind == "complex" then
      if from.kind == "complex" then
         return nil, {"(" .. to.part .. ")x.re", "(" .. to.part .. ")x.im"}
      end
      return nil, {"(" .. to.part .. ")" .. src, "0"}
   end
   local cond
   if to.kind == "int" then
      if from.kind == "int" then
         local slo, shi = intRange(from)
         local dlo, dhi = intRange(to)
         local t = {}
         if slo < dlo then
            t[#t + 1] = string.format("(int64_t)x < INT64_C(%d)", dlo)
         end
         if shi > dhi then
            t[#t + 1] = string.format("(int64_t)x > INT64_C(%d)", dhi)
         end
         if #t > 0 then
            cond = table.concat(t, " || ")
         end
      elseif from.kind == "float" then
         cond = "!(" .. floatBounds(to) .. ")"
      end
   end
   return cond, {"(" .. to.ctype .. ")" .. src}
end

local function convertKernel(from, to, masked, line, out)
   local cond, val = conversion(from, to)
   local ops = {operand(to, false), operand(from, true)}
   if masked then
      ops[3] = MASK
   end
   local ctx
   if cond then
      ctx = {"nl_ConvCtx *c = (nl_ConvCtx *)ctx;", "if (c->bad != NULL)",
             "  return;"}
   else
      ctx = {"(void)ctx;"}
   end
   kernel({
      name = (masked and "convMask" or "conv") .. from.id .. "To" .. to.id,
      line = line,
      what = (masked and "convert with a mask " or "convert ") .. from.name
         .. " to " .. to.name,
      ops = ops, ctx = ctx,
      body = function(ind, ref)
         local i2 = ind
         if masked then
            emit(out, ind, "if (" .. ref(2) .. " != 0) {")
            i2 = ind .. "  "
         end
         emit(out, i2, "const " .. from.ctype .. " x = " .. ref(1) .. ";")
         if cond then
            local test = "if (" .. cond .. ") {"
            if #i2 + #test > 80 then
               test = test:gsub(" || ", "\n" .. i2 .. "    || ")
            end
            emit(out, i2, test)
            emit(out, i2, "  c->bad = p[1] + i * s[1];")
            emit(out, i2, "  return;")
            emit(out, i2, "}")
         end
         if #val == 2 then
            emit(out, i2, ref(0) .. ".re = " .. val[1] .. ";")
            emit(out, i2, ref(0) .. ".im = " .. val[2] .. ";")
         else
            emit(out, i2, ref(0) .. " = " .. val[1] .. ";")
         end
         if masked then
            emit(out, ind, "}")
         end
      end}, out)
   return "conv" .. (masked and "Mask" or "") .. from.id .. "To" .. to.id
end

-- ---- Conjugate -----------------------------------------------------

-- complex128 through nl_cconj (G69); complex64 has no arithmetic of its
-- own, turning a sign computes nothing
local function conjKernel(d, line, out)
   local name = "conj" .. d.id
   kernel({
      name = name, line = line, what = "conjugate " .. d.name,
      ops = {operand(d, false), operand(d, true)}, ctx = {"(void)ctx;"},
      body = function(ind, ref)
         emit(out, ind, "const " .. d.ctype .. " x = " .. ref(1) .. ";")
         if d.part == "double" then
            emit(out, ind, ref(0) .. " = nl_cconj(x);")
            return
         end
         emit(out, ind, ref(0) .. ".re = x.re;")
         emit(out, ind, ref(0) .. ".im = -x.im;")
      end}, out)
   return name
end

-- ---- Fill ----------------------------------------------------------

local function fillKernel(d, masked, line, out)
   local ops = {operand(d, false)}
   if masked then
      ops[2] = MASK
   end
   local value = "*(const " .. d.ctype .. " *)ctx"
   if d.kind == "bool" then
      value = "(uint8_t)(" .. value .. " != 0)"
   end
   local name = (masked and "fillMask" or "fill") .. d.id
   kernel({
      name = name, line = line,
      what = (masked and "fill with a mask " or "fill ") .. d.name,
      ops = ops, ctx = {"const " .. d.ctype .. " v = " .. value .. ";"},
      body = function(ind, ref)
         if masked then
            emit(out, ind, "if (" .. ref(1) .. " != 0)")
            emit(out, ind, "  " .. ref(0) .. " = v;")
         else
            emit(out, ind, ref(0) .. " = v;")
         end
      end}, out)
   return name
end

-- ---- Comparisons ---------------------------------------------------

-- The value of element x of dtype d in the representation r: "bool"
-- (int, 0 or 1), "int" (int64_t), "real" (double), "complex" (nl_Complex)
local function valueAs(d, x, r)
   if r == "bool" then
      return "(" .. x .. " != 0)"
   elseif r == "int" then
      return d.kind == "bool" and "(int64_t)(" .. x .. " != 0)"
         or "(int64_t)" .. x
   elseif r == "real" then
      return d.kind == "bool" and "(double)(" .. x .. " != 0)"
         or "(double)" .. x
   elseif d.kind == "complex" then
      return d.part == "double" and x
         or "nl_complex((double)" .. x .. ".re, (double)" .. x .. ".im)"
   end
   return "nl_complex(" .. valueAs(d, x, "real") .. ", 0.0)"
end

-- The helpers of the comparisons, once at the top of nlgen_compare.c
local COMPARE_HELPERS = [[
static int equalReal(double a, double b, int equalNan) {
  return a == b || (equalNan && isnan(a) && isnan(b));
}

static int equalComplex(nl_Complex a, nl_Complex b, int equalNan) {
  return (a.re == b.re && a.im == b.im)
         || (equalNan && nl_cisnan(a) && nl_cisnan(b));
}

/* NumPy's isclose: the formula for finite values, otherwise equal */
static uint8_t closeReal(double a, double b, const nl_CloseCtx *c) {
  if (isfinite(a) && isfinite(b))
    return (uint8_t)(fabs(a - b) <= c->atol + c->rtol * fabs(b));
  return (uint8_t)equalReal(a, b, c->equalNan);
}

static uint8_t closeComplex(nl_Complex a, nl_Complex b,
                            const nl_CloseCtx *c) {
  if (nl_cisfinite(a) && nl_cisfinite(b))
    return (uint8_t)(nl_cabs(nl_csub(a, b))
                     <= c->atol + c->rtol * nl_cabs(b));
  return (uint8_t)equalComplex(a, b, c->equalNan);
}
]]

-- The representation two dtypes are compared in: equal by their
-- promoted kind, isclose real or complex
local function equalRep(a, b)
   local rank = math.max(a.rank, b.rank)
   return ({[0] = "bool", "int", "real", "complex"})[rank]
end

local function closeRep(a, b)
   return math.max(a.rank, b.rank) == 3 and "complex" or "real"
end

-- The C type of a representation
local REP_CTYPE = {bool = "int", int = "int64_t", real = "double",
                   complex = "nl_Complex"}

-- The lines that load the elements x of a and y of b and convert them to
-- u and w in the representation r
local function loadPair(out, ind, a, b, ra, rb, r)
   emit(out, ind, "const " .. a.ctype .. " x = " .. ra .. ";")
   emit(out, ind, "const " .. b.ctype .. " y = " .. rb .. ";")
   emit(out, ind, "const " .. REP_CTYPE[r] .. " u = " .. valueAs(a, "x", r)
           .. ";")
   emit(out, ind, "const " .. REP_CTYPE[r] .. " w = " .. valueAs(b, "y", r)
           .. ";")
end

local function equalKernel(a, b, line, out)
   local r = equalRep(a, b)
   local name = "equal" .. a.id .. b.id
   local test = ({bool = "u != w", int = "u != w",
                  real = "!equalReal(u, w, c->equalNan)",
                  complex = "!equalComplex(u, w, c->equalNan)"})[r]
   kernel({
      name = name, line = line,
      what = "equal " .. a.name .. " " .. b.name,
      ops = {operand(a, true), operand(b, true)},
      ctx = {"nl_EqualCtx *c = (nl_EqualCtx *)ctx;", "if (c->differ)",
             "  return;"},
      body = function(ind, ref)
         loadPair(out, ind, a, b, ref(0), ref(1), r)
         emit(out, ind, "if (" .. test .. ") {")
         emit(out, ind, "  c->differ = 1;")
         emit(out, ind, "  return;")
         emit(out, ind, "}")
      end}, out)
   return name
end

local function closeKernel(a, b, line, out)
   local r = closeRep(a, b)
   local name = "isclose" .. a.id .. b.id
   local fn = r == "real" and "closeReal" or "closeComplex"
   kernel({
      name = name, line = line,
      what = "isclose " .. a.name .. " " .. b.name,
      ops = {BOOLOUT, operand(a, true), operand(b, true)},
      ctx = {"const nl_CloseCtx *c = (const nl_CloseCtx *)ctx;"},
      body = function(ind, ref)
         loadPair(out, ind, a, b, ref(1), ref(2), r)
         emit(out, ind, ref(0) .. " = " .. fn .. "(u, w, c);")
      end}, out)
   return name
end

-- ---- Tables --------------------------------------------------------

-- A two-dimensional table [a][b] of the names in made, NULL elsewhere
local function table2(out, name, made)
   out[#out + 1] = "const nl_IterRunFn " .. name
      .. "[NL_NDTYPES][NL_NDTYPES] = {"
   for _, a in ipairs(dtypes) do
      out[#out + 1] = "  { /* " .. a.name .. " */"
      for _, b in ipairs(dtypes) do
         out[#out + 1] = "    " .. (made[a.code * 100 + b.code] or "NULL")
            .. ","
      end
      out[#out + 1] = "  },"
   end
   out[#out + 1] = "};"
   out[#out + 1] = ""
end

-- A table [d] of the names in made, NULL elsewhere
local function table1(out, name, made)
   out[#out + 1] = "const nl_IterRunFn " .. name .. "[NL_NDTYPES] = {"
   for _, d in ipairs(dtypes) do
      out[#out + 1] = "  " .. (made[d.code] or "NULL") .. ","
   end
   out[#out + 1] = "};"
   out[#out + 1] = ""
end

local files = {}
local count = 0

-- nlgen_convert.c
do
   local out = {HEAD, '#include "nlcomplex.h"', '#include "nlkernel.h"',
                ""}
   factChecks(out)
   for _, masked in ipairs{false, true} do
      local made = {}
      local line = families[masked and "convertMask" or "convert"]
      for _, from in ipairs(dtypes) do
         for _, to in ipairs(dtypes) do
            local ok
            if masked then
               ok = sameKind(from, to)
            else
               ok = not (from.kind == "complex" and to.kind ~= "complex")
            end
            if ok then
               made[from.code * 100 + to.code] =
                  convertKernel(from, to, masked, line, out)
               count = count + 1
            end
         end
      end
      table2(out, masked and "nl_kernConvertMask" or "nl_kernConvert",
             made)
   end
   local made = {}
   for _, d in ipairs(dtypes) do
      if d.kind == "complex" then
         made[d.code] = conjKernel(d, families.conj, out)
         count = count + 1
      end
   end
   table1(out, "nl_kernConj", made)
   files["nlgen_convert.c"] = out
end

-- nlgen_fill.c
do
   local out = {HEAD, '#include "nlcomplex.h"', '#include "nlkernel.h"',
                ""}
   factChecks(out)
   for _, masked in ipairs{false, true} do
      local made = {}
      local line = families[masked and "fillMask" or "fill"]
      for _, d in ipairs(dtypes) do
         made[d.code] = fillKernel(d, masked, line, out)
         count = count + 1
      end
      table1(out, masked and "nl_kernFillMask" or "nl_kernFill", made)
   end
   files["nlgen_fill.c"] = out
end

-- nlgen_compare.c, with the count of all kernels
do
   local out = {HEAD, '#include <math.h>', "", '#include "nlcomplex.h"',
                '#include "nlkernel.h"', ""}
   factChecks(out)
   out[#out + 1] = COMPARE_HELPERS
   for _, f in ipairs{{"equal", equalKernel, "nl_kernEqual"},
                      {"isclose", closeKernel, "nl_kernIsclose"}} do
      local made = {}
      for _, a in ipairs(dtypes) do
         for _, b in ipairs(dtypes) do
            if comparable(a, b) then
               made[a.code * 100 + b.code] = f[2](a, b, families[f[1]], out)
               count = count + 1
            end
         end
      end
      table2(out, f[3], made)
   end
   files["nlgen_compare.c"] = out
end

-- nlgen_reduce.c and nlgen_order.c, then nlgen_unary.c, nlgen_binary.c,
-- nlgen_select.c (with the count of all kernels), nlgen_vml.c and
-- nlgen_doc.c
local vmlCount
count = reductions:write(files, count, {
   HEAD = HEAD, factChecks = factChecks, valueAs = valueAs,
   REP_CTYPE = REP_CTYPE})
count = ordering:write(files, count, {
   HEAD = HEAD, factChecks = factChecks, valueAs = valueAs,
   REP_CTYPE = REP_CTYPE})
elementwise.conj = conjDoc
count, vmlCount = elementwise:write(files, count, {
   HEAD = HEAD, LICENSE = LICENSE, factChecks = factChecks, kernel = kernel,
   head = head, operand = operand, valueAs = valueAs, REP_CTYPE = REP_CTYPE,
   table1 = table1, table2 = table2, comparable = comparable})

local fileOrder = {"nlgen_convert.c", "nlgen_fill.c", "nlgen_compare.c",
                   "nlgen_unary.c", "nlgen_binary.c", "nlgen_select.c",
                   "nlgen_reduce.c", "nlgen_order.c", "nlgen_vml.c",
                   "nlgen_doc.c"}

-- The text of each file; every line at most 80 columns, no tab, no
-- trailing blank (CONTRIBUTING.md, section 4)
for _, name in ipairs(fileOrder) do
   local text = table.concat(files[name], "\n"):gsub("\n+$", "") .. "\n"
   local n = 0
   for l in text:gmatch("([^\n]*)\n") do
      n = n + 1
      if #l > 80 or l:find("\t") or l:find(" $") then
         fail(name .. ":" .. n .. ": generated line breaks the layout "
                 .. "rules: " .. l)
      end
   end
   files[name] = text
end

-- ------------------------------------------------------------------
-- The files the CMake rule expects must be the files written here
-- ------------------------------------------------------------------

do
   local want, missing, extra = {}, {}, {}
   for _, name in ipairs(expected) do
      want[name] = true
      if not files[name] then
         extra[#extra + 1] = name
      end
   end
   for _, name in ipairs(fileOrder) do
      if not want[name] then
         missing[#missing + 1] = name
      end
   end
   if #missing > 0 or #extra > 0 then
      fail("the CMake rule lists other files than the generator writes"
              .. (#missing > 0 and "; not listed: "
                     .. table.concat(missing, " ") or "")
              .. (#extra > 0 and "; not written: "
                     .. table.concat(extra, " ") or ""))
   end
end

-- ------------------------------------------------------------------
-- Write: changed files only, then the depfile, the stamp last
-- ------------------------------------------------------------------

local function writeIfChanged(path, text)
   local f = io.open(path, "rb")
   if f then
      local old = f:read("a")
      f:close()
      if old == text then
         return false
      end
   end
   f = io.open(path, "wb")
   if not f then
      fail("cannot write " .. path)
   end
   f:write(text)
   f:close()
   return true
end

local written, lines, bytes = 0, 0, 0
for _, name in ipairs(fileOrder) do
   if writeIfChanged(outDir .. "/" .. name, files[name]) then
      written = written + 1
   end
   local _, nl = files[name]:gsub("\n", "")
   lines, bytes = lines + nl, bytes + #files[name]
end

-- Make syntax, read by Ninja and by CMake's Makefiles: "\ " for a space
local function depName(path)
   return (path:gsub("\\", "/"):gsub("[ #]", "\\%0"):gsub("%$", "$$"))
end
local dep = {depName(stampPath) .. ":"}
for _, path in ipairs(loaded) do
   dep[#dep + 1] = depName(path)
end
writeIfChanged(depPath, table.concat(dep, " \\\n  ") .. "\n")

local f = io.open(stampPath, "wb")
if not f then
   fail("cannot write " .. stampPath)
end
f:write("gen_kernels.lua\n")
f:close()

if report then
   print(string.format("gen_kernels: %d kernels, %d VML functions, "
                          .. "%d files (%d written), %d lines, %d bytes, "
                          .. "%.1f ms CPU", count, vmlCount,
                       #fileOrder, written, lines, bytes,
                       os.clock() * 1000))
end
