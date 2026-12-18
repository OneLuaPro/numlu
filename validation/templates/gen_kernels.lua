-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-gen (PLAN.md, phase 0; design section 14, #79, #88): prototype of
-- the kernel generator. Reads the kernel table (kernels.lua) and writes
-- plain C files into the build directory: the core loops (conversions,
-- comparisons, basic operations; no MKL) and the backend's VML calls in
-- files of their own, as the layers require (CONTRIBUTING.md, section 7).
-- Standard Lua 5.5 only, run with lua -E (LUA_PATH and LUA_INIT of the
-- environment ignored); helper modules are loaded by path with loadfile.
--
-- The rules the build chain relies on (validation/gen_rule.cmake):
--   * Every output is computed in memory first; nothing is written if the
--     table has an error, so the build fails and the files of the last
--     good run stay.
--   * A file is written only if its content changed, so a touched table
--     or a change without effect recompiles nothing (Ninja's restat on
--     the byproducts).
--   * The stamp file is written last; it is the OUTPUT of the custom
--     command, the generated files are its BYPRODUCTS.
--   * The depfile names every Lua file the generator loaded, so a new
--     helper module needs no change of DEPENDS.
--   * The generated text depends only on the table: no paths, no time,
--     no order from pairs() (Lua randomizes the hash order per process),
--     numbers only as decimal integers (the C runtimes print %a
--     differently), "\n" line ends on every system ("wb").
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
local function loadTracked(path, env)
   local chunk, err = loadfile(path, "t", env)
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

local byName = {}
for i, d in ipairs(dtypes) do
   d.code = i - 1
   if d.kind == "bool" then
      d.size = 1
   elseif d.kind == "int" then
      d.size = d.bits // 8
   elseif d.ctype == "float" then
      d.size = 4
   elseif d.ctype == "double" then
      d.size = 8
   else
      d.size = d.part == "float" and 8 or 16
   end
   d.macro = "NL_" .. d.name:upper()
   byName[d.name] = d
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

-- ------------------------------------------------------------------
-- The table: four declarations, each records its line
-- ------------------------------------------------------------------

local entries = {}
local seen = {} -- C name -> line of the entry that made it

local function entryError(line, msg)
   error(tablePath .. ":" .. line .. ": " .. msg, 0)
end

local groups = {
   all = function(d) return d ~= nil end,
   bool = function(d) return d.kind == "bool" end,
   int = function(d) return d.kind == "int" end,
   float = function(d) return d.kind == "float" end,
   complex = function(d) return d.kind == "complex" end,
}

local function dtypesOf(spec, line)
   if type(spec) ~= "string" then
      entryError(line, "dtype or group expected, got " .. type(spec))
   end
   local list = {}
   if groups[spec] then
      for _, d in ipairs(dtypes) do
         if groups[spec](d) then
            list[#list + 1] = d
         end
      end
   elseif byName[spec] then
      list[1] = byName[spec]
   else
      entryError(line, "unknown dtype or group '" .. spec .. "'")
   end
   return list
end

local function checkKeys(t, line, allowed)
   if type(t) ~= "table" then
      entryError(line, "table expected")
   end
   for k in next, t do
      if not allowed[k] then
         entryError(line, "unknown field '" .. tostring(k) .. "'")
      end
   end
end

local function addEntry(e)
   if seen[e.cname] then
      entryError(e.line, e.cname .. " already made by the entry in line "
                    .. seen[e.cname])
   end
   seen[e.cname] = e.line
   entries[#entries + 1] = e
end

local function checkName(name, line)
   if type(name) ~= "string" or not name:match("^%l%w*$") then
      entryError(line, "name expected (lower-case letters and digits)")
   end
end

local function checkExpr(expr, line, parts)
   local list = type(expr) == "string" and {expr} or expr
   if type(list) ~= "table" or #list ~= parts then
      entryError(line, parts == 1 and "expr must be a string"
                    or "expr must be two strings (real, imaginary part)")
   end
   for _, s in ipairs(list) do
      if type(s) ~= "string" or s:find("[\n;{}]") then
         entryError(line, "expr must be one C expression")
      end
   end
   return list
end

local env = {}

function env.convert(t)
   local line = debug.getinfo(2, "l").currentline
   checkKeys(t, line, {})
   for _, from in ipairs(dtypes) do
      for _, to in ipairs(dtypes) do
         if not (from.kind == "complex" and to.kind ~= "complex") then
            addEntry{kind = "convert", line = line, from = from, to = to,
                     cname = "nl_conv" .. from.id .. "To" .. to.id}
         end
      end
   end
end

function env.compare(t)
   local line = debug.getinfo(2, "l").currentline
   checkKeys(t, line, {[1] = true, [2] = true, expr = true})
   checkName(t[1], line)
   local expr = checkExpr(t.expr, line, 1)
   for _, d in ipairs(dtypesOf(t[2], line)) do
      addEntry{kind = "compare", line = line, name = t[1], dtype = d,
               expr = expr[1], cname = "nl_" .. t[1] .. d.id}
   end
end

function env.binary(t)
   local line = debug.getinfo(2, "l").currentline
   checkKeys(t, line, {[1] = true, [2] = true, expr = true})
   checkName(t[1], line)
   for _, d in ipairs(dtypesOf(t[2], line)) do
      if d.kind == "bool" then
         entryError(line, "binary kernels on bool are not computed")
      end
      local expr = checkExpr(t.expr, line, d.kind == "complex" and 2 or 1)
      addEntry{kind = "binary", line = line, name = t[1], dtype = d,
               expr = expr, cname = "nl_" .. t[1] .. d.id}
   end
end

function env.vml(t)
   local line = debug.getinfo(2, "l").currentline
   checkKeys(t, line, {[1] = true, [2] = true, [3] = true})
   checkName(t[1], line)
   local d = dtypesOf(t[2], line)[1]
   local prefix = ({float64 = "vmd", complex128 = "vmz"})[d.name]
   if #dtypesOf(t[2], line) ~= 1 or not prefix then
      entryError(line, "vml needs float64 or complex128")
   end
   if type(t[3]) ~= "string"
      or not t[3]:match("^" .. prefix .. "%u%a*%d*$") then
      entryError(line, "VML routine " .. prefix .. "<Name> expected")
   end
   addEntry{kind = "vml", line = line, name = t[1], dtype = d,
            routine = t[3],
            cname = "be_vml" .. t[1]:sub(1, 1):upper() .. t[1]:sub(2)
               .. d.id}
end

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

-- ------------------------------------------------------------------
-- C text
-- ------------------------------------------------------------------

-- The header of every C file (CONTRIBUTING.md, section 6) plus the note
local HEAD = [[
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

-- A function head in GNU style: the parameters continue under the
-- opening parenthesis if the line would pass 80 columns
local PARAMS = {"int64_t n", "char *const p[]", "const int64_t s[]"}

local function head(ret, name, suffix)
   local first = ret .. " " .. name .. "("
   local lines, cur = {}, first
   for i, par in ipairs(PARAMS) do
      local piece = par .. (i < #PARAMS and "," or ")" .. suffix)
      if cur ~= first and cur:sub(-1) ~= "(" and #cur + 1 + #piece > 80 then
         lines[#lines + 1] = cur
         cur = string.rep(" ", #first) .. piece
      else
         cur = cur .. ((cur:sub(-1) == "(") and "" or " ") .. piece
      end
   end
   lines[#lines + 1] = cur
   return table.concat(lines, "\n")
end

local function comment(e)
   local what
   if e.kind == "convert" then
      what = "convert " .. e.from.name .. " to " .. e.to.name
   elseif e.kind == "vml" then
      what = "vml " .. e.name .. " " .. e.dtype.name .. " " .. e.routine
   else
      what = e.kind .. " " .. e.name .. " " .. e.dtype.name
   end
   return "/* kernels.lua:" .. e.line .. ": " .. what .. " */"
end

-- The contiguous test for the operands' element sizes
local function contig(sizes)
   local t = {}
   for i, sz in ipairs(sizes) do
      t[i] = "s[" .. (i - 1) .. "] == " .. sz
   end
   return "if (" .. table.concat(t, " && ") .. ") {"
end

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

-- Check and value of one conversion, x the source element:
-- cond (or nil) and one expression, or two for a complex target
local function conversion(from, to)
   if to.kind == "bool" then
      if from.kind == "complex" then
         return nil, {"(uint8_t)(x.re != 0 || x.im != 0)"}
      end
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

-- The place of the result element: r[i] in the contiguous loop, else
-- through the byte pointer r; part "re" or "im" for complex results
local function store(ctype, indexed)
   return function(part)
      if indexed then
         return "r[i]" .. (part and "." .. part or "")
      elseif part then
         return "((" .. ctype .. " *)r)->" .. part
      end
      return "*(" .. ctype .. " *)r"
   end
end

local function convertKernel(e, out)
   local from, to = e.from, e.to
   local cond, val = conversion(from, to)
   local function body(ind, load, place)
      out[#out + 1] = ind .. "const " .. from.ctype .. " x = " .. load .. ";"
      if cond then
         out[#out + 1] = ind .. "if (" .. cond .. ")"
         out[#out + 1] = ind .. "  return i;"
      end
      if #val == 2 then
         out[#out + 1] = ind .. place("re") .. " = " .. val[1] .. ";"
         out[#out + 1] = ind .. place("im") .. " = " .. val[2] .. ";"
      else
         out[#out + 1] = ind .. place() .. " = " .. val[1] .. ";"
      end
   end
   out[#out + 1] = comment(e)
   out[#out + 1] = head("int64_t", e.cname, " {")
   out[#out + 1] = "  int64_t i;"
   out[#out + 1] = "  " .. contig({to.size, from.size})
   out[#out + 1] = "    " .. to.ctype .. " *r = (" .. to.ctype .. " *)p[0];"
   out[#out + 1] = "    const " .. from.ctype .. " *a = (const "
      .. from.ctype .. " *)p[1];"
   out[#out + 1] = "    for (i = 0; i < n; i++) {"
   body("      ", "a[i]", store(to.ctype, true))
   out[#out + 1] = "    }"
   out[#out + 1] = "  } else {"
   out[#out + 1] = "    char *r = p[0];"
   out[#out + 1] = "    const char *a = p[1];"
   out[#out + 1] = "    for (i = 0; i < n; i++, r += s[0], a += s[1]) {"
   body("      ", "*(const " .. from.ctype .. " *)a", store(to.ctype))
   out[#out + 1] = "    }"
   out[#out + 1] = "  }"
   out[#out + 1] = "  return -1;"
   out[#out + 1] = "}"
   out[#out + 1] = ""
end

-- compare and binary: r = f(a, b); the elements are copied into a and b
-- first, so that an output that is also an input (in place, no restrict)
-- is read before it is written
local function elementKernel(e, out)
   local d = e.dtype
   local rt = e.kind == "compare" and "uint8_t" or d.ctype
   local rs = e.kind == "compare" and 1 or d.size
   local function body(ind, la, lb, place)
      out[#out + 1] = ind .. "const " .. d.ctype .. " a = " .. la .. ";"
      out[#out + 1] = ind .. "const " .. d.ctype .. " b = " .. lb .. ";"
      if e.kind == "compare" then
         out[#out + 1] = ind .. place() .. " = (uint8_t)(" .. e.expr .. ");"
      elseif #e.expr == 2 then
         out[#out + 1] = ind .. place("re") .. " = " .. e.expr[1] .. ";"
         out[#out + 1] = ind .. place("im") .. " = " .. e.expr[2] .. ";"
      else
         out[#out + 1] = ind .. place() .. " = " .. e.expr[1] .. ";"
      end
   end
   out[#out + 1] = comment(e)
   out[#out + 1] = head("void", e.cname, " {")
   out[#out + 1] = "  int64_t i;"
   out[#out + 1] = "  " .. contig({rs, d.size, d.size})
   out[#out + 1] = "    " .. rt .. " *r = (" .. rt .. " *)p[0];"
   out[#out + 1] = "    const " .. d.ctype .. " *pa = (const " .. d.ctype
      .. " *)p[1];"
   out[#out + 1] = "    const " .. d.ctype .. " *pb = (const " .. d.ctype
      .. " *)p[2];"
   out[#out + 1] = "    for (i = 0; i < n; i++) {"
   body("      ", "pa[i]", "pb[i]", store(rt, true))
   out[#out + 1] = "    }"
   out[#out + 1] = "  } else {"
   out[#out + 1] = "    char *r = p[0];"
   out[#out + 1] = "    const char *pa = p[1], *pb = p[2];"
   out[#out + 1] = "    for (i = 0; i < n;"
   out[#out + 1] = "         i++, r += s[0], pa += s[1], pb += s[2]) {"
   body("      ", "*(const " .. d.ctype .. " *)pa",
        "*(const " .. d.ctype .. " *)pb", store(rt))
   out[#out + 1] = "    }"
   out[#out + 1] = "  }"
   out[#out + 1] = "}"
   out[#out + 1] = ""
end

-- VML: the plain variant on contiguous data, otherwise blockwise through
-- a buffer (design #228; never the I variants)
local function vmlKernel(e, out)
   local d = e.dtype
   local vt = d.kind == "complex" and "MKL_Complex16" or "double"
   out[#out + 1] = comment(e)
   out[#out + 1] = head("void", e.cname, " {")
   out[#out + 1] = "  " .. contig({d.size, d.size})
   out[#out + 1] = "    " .. e.routine .. "((MKL_INT)n, (const " .. vt
      .. " *)p[1], (" .. vt .. " *)p[0],"
   out[#out + 1] = "    " .. string.rep(" ", #e.routine) .. " GEN_VML_MODE);"
   out[#out + 1] = "  } else {"
   out[#out + 1] = "    " .. vt .. " bi[GEN_VML_BUF], bo[GEN_VML_BUF];"
   out[#out + 1] = "    char *r = p[0];"
   out[#out + 1] = "    const char *a = p[1];"
   out[#out + 1] = "    int64_t i, k, m;"
   out[#out + 1] = "    for (i = 0; i < n; i += m) {"
   out[#out + 1] = "      m = n - i < GEN_VML_BUF ? n - i : GEN_VML_BUF;"
   out[#out + 1] = "      for (k = 0; k < m; k++, a += s[1])"
   out[#out + 1] = "        bi[k] = *(const " .. vt .. " *)a;"
   out[#out + 1] = "      " .. e.routine
      .. "((MKL_INT)m, bi, bo, GEN_VML_MODE);"
   out[#out + 1] = "      for (k = 0; k < m; k++, r += s[0])"
   out[#out + 1] = "        *(" .. vt .. " *)r = bo[k];"
   out[#out + 1] = "    }"
   out[#out + 1] = "  }"
   out[#out + 1] = "}"
   out[#out + 1] = ""
end

local function ofKind(kind)
   local list = {}
   for _, e in ipairs(entries) do
      if e.kind == kind then
         list[#list + 1] = e
      end
   end
   return list
end

-- A table of {name, dtype, function} for the test program, in table
-- order, ending with {NULL, 0, NULL}
local function kernelList(out, ctype, name, list)
   out[#out + 1] = "const " .. ctype .. " " .. name .. "[] = {"
   for _, e in ipairs(list) do
      out[#out + 1] = '  {"' .. e.name .. '", ' .. e.dtype.macro .. ", "
         .. e.cname .. "},"
   end
   out[#out + 1] = "  {NULL, 0, NULL}"
   out[#out + 1] = "};"
end

local files = {}

-- gen_kernels.h: types, dtype codes and the core kernels
do
   local out = {HEAD .. "#ifndef GEN_KERNELS_H\n#define GEN_KERNELS_H\n",
                "#include <stddef.h>", "#include <stdint.h>", "",
                "typedef struct {", "  float re, im;", "} nl_Complex64;",
                "typedef struct {", "  double re, im;", "} nl_Complex128;",
                "", "_Static_assert(sizeof(nl_Complex64) == 8, "
                   .. '"nl_Complex64");',
                "_Static_assert(sizeof(nl_Complex128) == 16, "
                   .. '"nl_Complex128");', "", "enum {"}
   for _, d in ipairs(dtypes) do
      out[#out + 1] = "  " .. d.macro .. ","
   end
   out[#out + 1] = "  NL_NDTYPES"
   out[#out + 1] = "};"
   out[#out + 1] = ""
   out[#out + 1] = "/* r = p[0], inputs p[1], p[2]; s byte strides */"
   out[#out + 1] = "typedef void (*nl_Kernel)(int64_t n, char *const p[],"
   out[#out + 1] = "                          const int64_t s[]);"
   out[#out + 1] = "/* returns -1, or the index of the first element out of"
   out[#out + 1] = "   the target's range (NaN, Inf included) */"
   out[#out + 1] = "typedef int64_t (*nl_ConvKernel)(int64_t n, "
      .. "char *const p[],"
   out[#out + 1] = "                                 const int64_t s[]);"
   out[#out + 1] = "typedef struct {"
   out[#out + 1] = "  const char *name;"
   out[#out + 1] = "  int dtype;"
   out[#out + 1] = "  nl_Kernel fn;"
   out[#out + 1] = "} nl_KernelEntry;"
   out[#out + 1] = ""
   out[#out + 1] = "extern const char *const nl_dtypeNames[NL_NDTYPES];"
   out[#out + 1] = "extern const int nl_dtypeSizes[NL_NDTYPES];"
   out[#out + 1] = "/* [from][to], NULL where astype raises an error */"
   out[#out + 1] = "extern const nl_ConvKernel "
      .. "nl_convTable[NL_NDTYPES][NL_NDTYPES];"
   out[#out + 1] = "extern const nl_KernelEntry nl_compareKernels[];"
   out[#out + 1] = "extern const nl_KernelEntry nl_binaryKernels[];"
   out[#out + 1] = ""
   for _, e in ipairs(entries) do
      if e.kind ~= "vml" then
         out[#out + 1] = head(e.kind == "convert" and "int64_t" or "void",
                              e.cname, ";")
      end
   end
   out[#out + 1] = "\n#endif"
   files["gen_kernels.h"] = table.concat(out, "\n") .. "\n"
end

-- gen_convert.c: the conversions and the tables of names and sizes
do
   local out = {HEAD .. '#include "gen_kernels.h"', ""}
   local names, sizes = {}, {}
   for _, d in ipairs(dtypes) do
      names[#names + 1] = '"' .. d.name .. '"'
      sizes[#sizes + 1] = tostring(d.size)
   end
   out[#out + 1] = "const char *const nl_dtypeNames[NL_NDTYPES] = {"
   for i = 1, #names, 6 do
      out[#out + 1] = "  " .. table.concat(names, ", ", i,
                                           math.min(i + 5, #names)) .. ","
   end
   out[#out + 1] = "};"
   out[#out + 1] = "const int nl_dtypeSizes[NL_NDTYPES] = {"
   out[#out + 1] = "  " .. table.concat(sizes, ", ")
   out[#out + 1] = "};"
   out[#out + 1] = ""
   local conv = ofKind("convert")
   for _, e in ipairs(conv) do
      convertKernel(e, out)
   end
   out[#out + 1] = "const nl_ConvKernel "
      .. "nl_convTable[NL_NDTYPES][NL_NDTYPES] = {"
   local made = {}
   for _, e in ipairs(conv) do
      made[e.from.name .. ">" .. e.to.name] = e.cname
   end
   for _, from in ipairs(dtypes) do
      out[#out + 1] = "  {"
      for _, to in ipairs(dtypes) do
         out[#out + 1] = "    " .. (made[from.name .. ">" .. to.name]
                                       or "NULL") .. ","
      end
      out[#out + 1] = "  },"
   end
   out[#out + 1] = "};"
   files["gen_convert.c"] = table.concat(out, "\n") .. "\n"
end

-- gen_compare.c and gen_arith.c
for _, f in ipairs{{"gen_compare.c", "compare", "nl_compareKernels"},
                   {"gen_arith.c", "binary", "nl_binaryKernels"}} do
   local out = {HEAD .. '#include "gen_kernels.h"', ""}
   local list = ofKind(f[2])
   for _, e in ipairs(list) do
      elementKernel(e, out)
   end
   kernelList(out, "nl_KernelEntry", f[3], list)
   files[f[1]] = table.concat(out, "\n") .. "\n"
end

-- gen_vml.h and gen_vml.c: the backend's part
do
   local list = ofKind("vml")
   local out = {HEAD .. "#ifndef GEN_VML_H\n#define GEN_VML_H\n",
                '#include "gen_kernels.h"', "",
                "extern const nl_KernelEntry be_vmlKernels[];", ""}
   for _, e in ipairs(list) do
      out[#out + 1] = head("void", e.cname, ";")
   end
   out[#out + 1] = "\n#endif"
   files["gen_vml.h"] = table.concat(out, "\n") .. "\n"
   out = {HEAD .. '#include "mkl.h"', "", '#include "gen_vml.h"', "",
          "_Static_assert(sizeof(MKL_INT) == 8, \"MKL_ILP64\");",
          "_Static_assert(sizeof(nl_Complex128) == sizeof(MKL_Complex16),",
          '               "MKL_Complex16");', "",
          "#define GEN_VML_MODE (VML_HA | VML_ERRMODE_IGNORE)",
          "#define GEN_VML_BUF 1024", ""}
   for _, e in ipairs(list) do
      vmlKernel(e, out)
   end
   kernelList(out, "nl_KernelEntry", "be_vmlKernels", list)
   files["gen_vml.c"] = table.concat(out, "\n") .. "\n"
end

local order = {"gen_kernels.h", "gen_convert.c", "gen_compare.c",
               "gen_arith.c", "gen_vml.h", "gen_vml.c"}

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
   for _, name in ipairs(order) do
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
for _, name in ipairs(order) do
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
   print(string.format("gen_kernels: %d kernels, %d files (%d written), "
                          .. "%d lines, %d bytes, %.1f ms CPU", #entries,
                       #order, written, lines, bytes, os.clock() * 1000))
end
