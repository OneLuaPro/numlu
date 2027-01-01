-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- The elementwise functions of the kernel generator (task gen-math;
-- design sections 7, 9 and 14, API catalog section 21, #270). A helper
-- module of gen_kernels.lua, which loads it with loadfile, so that it
-- shows up in the depfile. It adds the declarations unary, binary, clip,
-- where, zero and vml to the environment of kernels.lua (described there)
-- and writes
--   nlgen_unary.c   own kernels of one input, nl_kernUnary, and the
--                   result types nl_kernUnaryResult
--   nlgen_binary.c  own kernels of two inputs, nl_kernBinary, and the
--                   result types nl_kernBinaryResult
--   nlgen_select.c  nl_kernClip, nl_kernWhere, nl_kernZero, and the count
--                   nl_kernCount
--   nlgen_vml.c     the block functions that call VML, be_vmlUnary,
--                   be_vmlBinary, be_vmlPowx (src/backend/bevml.h)
--   nlgen_doc.c     the ldoc blocks of kernels.lua, no code
--
-- A kernel computes in one representation: "bool" (int, 0 or 1), "int"
-- (int64_t), "real" (double), "complex" (nl_Complex) or "same" (the C
-- type of the dtype itself, where only moves an element). The inputs are
-- converted to it element by element, so every pair of dtypes has a
-- kernel of its own and needs no temporary array. Which pairs exist
-- follows design section 7: bool and int64 count as int64 where the
-- function has an int form, otherwise as float64; storage types compute
-- nothing.

local M = {}

-- The representations in the order of the kinds, and the forms of a
-- declaration
local REPS = {[0] = "bool", "int", "real", "complex"}
local DEFAULT = {bool = "bool", int = "int64", real = "float64",
                 complex = "complex128"}

-- ------------------------------------------------------------------
-- The declarations
-- ------------------------------------------------------------------

function M.declare(env, g)
   local self = {unary = {}, binary = {}, g = g}
   local byName, seen = {}, {}
   for _, d in ipairs(g.dtypes) do
      byName[d.name] = d
   end
   self.byName = byName

   -- vml("Exp") or vml("Arg", {result = "float64"}): the VML function
   -- without its prefix. scale: a constant that both parts of the result
   -- are multiplied by; scalar: the function for a scalar second input
   local isVml = {}
   function env.vml(name, t)
      local line = debug.getinfo(2, "l").currentline
      t = t or {}
      if type(name) ~= "string" or not name:match("^%u%w*$") then
         g.entryError(line, "vml: name of a VML function expected")
      end
      g.checkKeys(t, line, {result = "string", scale = "string",
                            scalar = "string"})
      if t.result ~= nil and t.result ~= "float64"
         and t.result ~= "complex128" then
         g.entryError(line, "vml: result must be float64 or complex128")
      end
      local v = {vml = name, result = t.result, scale = t.scale,
                 scalar = t.scalar}
      isVml[v] = true
      return v
   end

   -- Checks one declaration and brings its forms into the shape
   -- {expr = ..., result = ...} or that of vml
   local function forms(t, line, extra)
      local allowed = {[1] = "string", bool = "form", int = "form",
                       real = "form", complex = "form",
                       result = "string", doc = "doc"}
      for k, v in next, extra do
         allowed[k] = v
      end
      g.checkKeys(t, line, allowed)
      if type(t[1]) ~= "string" or not t[1]:match("^%l[%w_]*$") then
         g.entryError(line, "name of the function expected")
      end
      local e = {name = t[1], line = line, doc = t.doc, storage = t.storage}
      if seen[e.name] then
         g.entryError(line, e.name .. " already declared in line "
                         .. seen[e.name])
      end
      seen[e.name] = line
      local found = false
      for _, rep in ipairs{"bool", "int", "real", "complex"} do
         local f = t[rep]
         if type(f) == "string" then
            f = {expr = f}
         elseif type(f) == "table" and not isVml[f] then
            g.checkKeys(f, line, {[1] = "string", result = "string"})
            f = {expr = f[1], result = f.result}
         end
         if f ~= nil then
            if type(f) ~= "table"
               or not (f.vml or type(f.expr) == "string") then
               g.entryError(line, "field '" .. rep
                               .. "' must be a C expression or vml(...)")
            end
            if f.vml and rep ~= "real" and rep ~= "complex" then
               g.entryError(line, "VML computes only real and complex "
                               .. "values")
            end
            if f.scale and rep ~= "complex" then
               g.entryError(line, "vml: scale is for the complex form")
            end
            f.result = f.result or t.result or DEFAULT[rep]
            if not byName[f.result] then
               g.entryError(line, "unknown dtype '" .. tostring(f.result)
                               .. "'")
            end
            e[rep] = f
            found = true
         end
      end
      if not found then
         g.entryError(line, e.name .. " has no form (bool, int, real, "
                         .. "complex)")
      end
      return e
   end

   function env.unary(t)
      local line = debug.getinfo(2, "l").currentline
      local e = forms(t, line, {storage = "boolean"})
      self.unary[#self.unary + 1] = e
   end

   function env.binary(t)
      local line = debug.getinfo(2, "l").currentline
      local e = forms(t, line, {storage = "string"})
      if e.storage ~= nil and e.storage ~= "array"
         and e.storage ~= "scalar" then
         g.entryError(line, "field 'storage' must be 'array' or 'scalar'")
      end
      self.binary[#self.binary + 1] = e
   end

   function env.clip(t)
      local line = debug.getinfo(2, "l").currentline
      g.checkKeys(t, line, {bool = "form", int = "form", real = "form",
                            doc = "doc"})
      t[1] = "clip"
      self.clip = forms(t, line, {})
      for _, rep in ipairs{"bool", "int", "real"} do
         if self.clip[rep] and self.clip[rep].vml then
            g.entryError(line, "clip has no VML form")
         end
      end
      g.addFamily("clip", line)
   end

   function env.where(t)
      local line = debug.getinfo(2, "l").currentline
      g.checkKeys(t, line, {doc = "doc"})
      self.where = {name = "where", line = line, doc = t.doc}
      g.addFamily("where", line)
   end

   function env.zero(t)
      local line = debug.getinfo(2, "l").currentline
      g.checkKeys(t, line, {})
      g.addFamily("zero", line)
   end

   self.write = M.write
   return self
end

-- ------------------------------------------------------------------
-- C text
-- ------------------------------------------------------------------

-- logical_and -> logicalAnd: the start of a C name
local function camel(name)
   return (name:gsub("_(%l)", string.upper))
end

-- 1 if the C expression names the variable v
local function uses(expr, v)
   return expr:find("%f[%w_]" .. v .. "%f[^%w_]") ~= nil
end

-- cond && cond ..., in lines of at most 80 columns
local function condition(lead, conds)
   local lines, cur = {}, lead
   for i, c in ipairs(conds) do
      local piece = (i > 1 and " && " or "") .. c
      if #cur + #piece + 3 > 80 then
         lines[#lines + 1] = cur
         cur = "     " .. piece
      else
         cur = cur .. piece
      end
   end
   lines[#lines + 1] = cur .. ") {"
   return table.concat(lines, "\n")
end

local VARS = {"x", "y", "z"}      -- the inputs in the expressions
local PTRS = {"a", "b", "c"}      -- pointers to contiguous elements
local TEMPS = {"u", "v", "w"}     -- elements before their conversion

-- One kernel. k: name (C name), line, what (comment), result (its
-- dtype), ins (per input its dtype d and representation rep), expr (a C
-- expression in x, y, z), stretch (sets of inputs that get a loop of
-- their own for stride 0: a Lua scalar or a stretched axis; the other
-- operands are contiguous there). The last loop takes any strides, as
-- byte offsets, so that no pointer beyond the last element is formed.
-- An input the expression does not name is not read.
local function mathKernel(k, api, out)
   local used = {}
   for j in ipairs(k.ins) do
      used[j] = uses(k.expr, VARS[j])
   end
   local function add(s)
      out[#out + 1] = s
   end
   -- the lines that make x, y or z from the element at src
   local function load(ind, j, src)
      local d, rep = k.ins[j].d, k.ins[j].rep
      if rep == "same" or (rep ~= "bool" and d.kind ~= "bool"
                           and api.REP_CTYPE[rep] == d.ctype) then
         add(ind .. "const " .. d.ctype .. " " .. VARS[j] .. " = " .. src
                .. ";")
         return
      end
      local first = ind .. "const " .. api.REP_CTYPE[rep] .. " " .. VARS[j]
         .. " = "
      local line = first .. api.valueAs(d, src, rep) .. ";"
      if #line > 80 or d.kind == "complex" then
         add(ind .. "const " .. d.ctype .. " " .. TEMPS[j] .. " = " .. src
                .. ";")
         line = first .. api.valueAs(d, TEMPS[j], rep) .. ";"
      end
      add(line)
   end
   local rtype = k.result.ctype
   local value = k.result.kind == "bool" and "(uint8_t)(" .. k.expr .. ")"
      or k.expr
   local function store(ind, target)
      local line = ind .. target .. " = " .. value .. ";"
      if #line > 80 then
         line = ind .. target .. " =\n" .. ind .. "  " .. value .. ";"
      end
      add(line)
   end

   add("/* kernels.lua:" .. k.line .. ": " .. k.what .. " */")
   add(api.head(k.name))
   add("  int64_t i;")
   add("  (void)ctx;")
   local sets = {{}}
   for _, set in ipairs(k.stretch) do
      sets[#sets + 1] = set
   end
   for n, set in ipairs(sets) do
      local zero = {}
      for _, j in ipairs(set) do
         zero[j] = true
      end
      local conds = {"s[0] == " .. k.result.size}
      for j, input in ipairs(k.ins) do
         if used[j] then
            conds[#conds + 1] = "s[" .. j .. "] == "
               .. (zero[j] and 0 or input.d.size)
         end
      end
      add(condition(n == 1 and "  if (" or "  } else if (", conds))
      add("    " .. rtype .. " *r = (" .. rtype .. " *)p[0];")
      for j, input in ipairs(k.ins) do
         local t = "const " .. input.d.ctype .. " *"
         if used[j] and zero[j] then
            load("    ", j, "*(" .. t .. ")p[" .. j .. "]")
         elseif used[j] then
            add("    " .. t .. PTRS[j] .. " = (" .. t .. ")p[" .. j .. "];")
         end
      end
      add("    for (i = 0; i < n; i++) {")
      for j in ipairs(k.ins) do
         if used[j] and not zero[j] then
            load("      ", j, PTRS[j] .. "[i]")
         end
      end
      store("      ", "r[i]")
      add("    }")
   end
   add("  } else {")
   add("    for (i = 0; i < n; i++) {")
   for j, input in ipairs(k.ins) do
      if used[j] then
         load("      ", j, "*(const " .. input.d.ctype .. " *)(p[" .. j
                 .. "] + i * s[" .. j .. "])")
      end
   end
   store("      ", "*(" .. rtype .. " *)(p[0] + i * s[0])")
   add("    }")
   add("  }")
   add("}")
   add("")
end

-- A table of function pointers from its entries {index text, C name} in
-- order; every place without an entry is NULL
local function sparseTable(out, ctype, name, dims, entries)
   out[#out + 1] = "const " .. ctype .. " " .. name
   out[#out + 1] = "  " .. dims .. " = {"
   for _, e in ipairs(entries) do
      local line = "  " .. e[1] .. " = " .. e[2] .. ","
      if #line > 80 then
         line = "  " .. e[1] .. " =\n    " .. e[2] .. ","
      end
      out[#out + 1] = line
   end
   out[#out + 1] = "};"
   out[#out + 1] = ""
end

-- ------------------------------------------------------------------
-- The functions
-- ------------------------------------------------------------------

-- The form of declaration e that computes values of kind rank (0 bool
-- ... 3 complex), and its representation: bool goes through the int form
-- if there is no bool form, integers through the real form if there is no
-- int form; nil if the function does not take the kind
local function formOf(e, rank)
   if rank == 3 then
      return e.complex, "complex"
   end
   for r = rank, 2 do
      if e[REPS[r]] then
         return e[REPS[r]], REPS[r]
      end
   end
   return nil
end

local function unaryKernels(self, api, out, vml)
   local g, count = self.g, 0
   local entries, rows = {}, {}     -- rows: result codes, -1 NL_NOTYPE
   for _, e in ipairs(self.unary) do
      local macro = "NL_UN_" .. e.name:upper()
      local codes = {}
      for _, d in ipairs(g.dtypes) do
         local f, rep
         if d.class ~= "storage" or e.storage then
            f, rep = formOf(e, d.rank)
         end
         codes[#codes + 1] = f and self.byName[f.result].code or -1
         local name = camel(e.name) .. d.id
         local index = "[" .. macro .. "][" .. d.macro .. "]"
         if f and f.vml then
            vml:unary(e, f, rep, d, name, index)
         elseif f then
            mathKernel({
               name = name, line = e.line, what = e.name .. " " .. d.name,
               result = self.byName[f.result], ins = {{d = d, rep = rep}},
               expr = f.expr, stretch = {}}, api, out)
            entries[#entries + 1] = {index, name}
            count = count + 1
         end
      end
      rows[#rows + 1] = "  [" .. macro .. "] ="
      rows[#rows + 1] = "    {" .. table.concat(codes, ", ") .. "},"
   end
   out[#out + 1] = "_Static_assert(NL_NUNARY == " .. #self.unary
      .. ", \"kernels.lua: all unary functions\");"
   out[#out + 1] = ""
   sparseTable(out, "nl_IterRunFn", "nl_kernUnary",
               "[NL_NUNARY][NL_NDTYPES]", entries)
   out[#out + 1] = "const signed char"
   out[#out + 1] = "  nl_kernUnaryResult[NL_NUNARY][NL_NDTYPES] = {"
   table.move(rows, 1, #rows, #out + 1, out)
   out[#out + 1] = "};"
   return count
end

-- The pairs of a comparison that only a Lua scalar b makes: an integer
-- storage type against int64 and float64; and for storage = "scalar"
-- float32 with itself (storage = "array" allows a storage type with
-- itself also between two arrays)
local function scalarPair(e, a, b)
   if not e.storage or a.class ~= "storage" then
      return false
   end
   if a.kind == "int" then
      return b.name == "int64" or b.name == "float64"
   end
   return e.storage == "scalar" and a == b and a.kind == "float"
end

local function binaryKernels(self, api, out, vml)
   local g, count = self.g, 0
   local entries, rows = {}, {}
   for _, e in ipairs(self.binary) do
      local macro = "NL_BIN_" .. e.name:upper()
      rows[#rows + 1] = "  [" .. macro .. "] = {"
      for _, a in ipairs(g.dtypes) do
         local codes = {}
         for _, b in ipairs(g.dtypes) do
            local scalar = scalarPair(e, a, b)
            local array = a.class ~= "storage" and b.class ~= "storage"
               or (a == b and e.storage == "array")
            local f, rep
            if array or scalar then
               f, rep = formOf(e, math.max(a.rank, b.rank))
            end
            codes[#codes + 1] = f and array
               and self.byName[f.result].code or -1
            local name = camel(e.name) .. a.id .. b.id
            local index = "[" .. macro .. "][" .. a.macro .. "]["
               .. b.macro .. "]"
            if f and f.vml then
               vml:binary(e, f, rep, a, b, name, index)
            elseif f then
               mathKernel({
                  name = name, line = e.line,
                  what = e.name .. " " .. a.name .. " " .. b.name
                     .. (scalar and " (scalar)" or ""),
                  result = self.byName[f.result],
                  ins = {{d = a, rep = rep}, {d = b, rep = rep}},
                  expr = f.expr,
                  stretch = scalar and {{2}} or {{2}, {1}}}, api, out)
               entries[#entries + 1] = {index, name}
               count = count + 1
            end
         end
         rows[#rows + 1] = "    {" .. table.concat(codes, ", ")
            .. "}, /* " .. a.name .. " */"
      end
      rows[#rows + 1] = "  },"
   end
   out[#out + 1] = "_Static_assert(NL_NBINARY == " .. #self.binary
      .. ", \"kernels.lua: all binary functions\");"
   out[#out + 1] = ""
   sparseTable(out, "nl_IterRunFn", "nl_kernBinary",
               "[NL_NBINARY][NL_NDTYPES][NL_NDTYPES]", entries)
   out[#out + 1] = "const signed char"
   out[#out + 1] = "  nl_kernBinaryResult[NL_NBINARY][NL_NDTYPES]"
      .. "[NL_NDTYPES] = {"
   table.move(rows, 1, #rows, #out + 1, out)
   out[#out + 1] = "};"
   return count
end

-- clip(A, lo, hi): lo and hi of one dtype
local function clipKernels(self, api, out)
   local made, count = {}, 0
   local e = self.clip
   for _, a in ipairs(self.g.dtypes) do
      for _, b in ipairs(self.g.dtypes) do
         if a.class ~= "storage" and b.class ~= "storage" then
            local f, rep = formOf(e, math.max(a.rank, b.rank))
            if f then
               local name = "clip" .. a.id .. b.id
               local bound = {d = b, rep = rep}
               mathKernel({
                  name = name, line = e.line,
                  what = "clip " .. a.name .. " " .. b.name,
                  result = self.byName[f.result],
                  ins = {{d = a, rep = rep}, bound, bound},
                  expr = f.expr, stretch = {{2, 3}}}, api, out)
               made[a.code * 100 + b.code] = name
               count = count + 1
            end
         end
      end
   end
   api.table2(out, "nl_kernClip", made)
   return count
end

-- where(M, X, Y): the pairs that promote, in the dtype they promote to
local function whereKernels(self, api, out)
   local made, count = {}, 0
   for _, a in ipairs(self.g.dtypes) do
      for _, b in ipairs(self.g.dtypes) do
         if api.comparable(a, b) then
            local rep = a == b and "same" or REPS[math.max(a.rank, b.rank)]
            local result = a == b and a or self.byName[DEFAULT[rep]]
            if a == b and a.kind == "bool" then
               rep = "bool"           -- writes 0 or 1
            end
            local name = "where" .. a.id .. b.id
            mathKernel({
               name = name, line = self.where.line,
               what = "where " .. a.name .. " " .. b.name, result = result,
               ins = {{d = self.byName.bool, rep = "bool"},
                      {d = a, rep = rep}, {d = b, rep = rep}},
               expr = "x ? y : z", stretch = {{3}, {2}, {2, 3}}}, api, out)
            made[a.code * 100 + b.code] = name
            count = count + 1
         end
      end
   end
   api.table2(out, "nl_kernWhere", made)
   return count
end

-- The search for a zero divisor: bool and int64
local function zeroKernels(self, api, out)
   local made, count = {}, 0
   for _, d in ipairs(self.g.dtypes) do
      if d.class == "helper" then
         local name = "zero" .. d.id
         api.kernel({
            name = name, line = self.g.families.zero, what = "zero " .. d.name,
            ops = {api.operand(d, true)},
            ctx = {"nl_ZeroCtx *c = (nl_ZeroCtx *)ctx;",
                   "if (c->bad != NULL)", "  return;"},
            body = function(ind, ref)
               out[#out + 1] = ind .. "if (" .. ref(0) .. " == 0) {"
               out[#out + 1] = ind .. "  c->bad = p[0] + i * s[0];"
               out[#out + 1] = ind .. "  return;"
               out[#out + 1] = ind .. "}"
            end}, out)
         made[d.code] = name
         count = count + 1
      end
   end
   api.table1(out, "nl_kernZero", made)
   return count
end

-- ------------------------------------------------------------------
-- VML
-- ------------------------------------------------------------------

local VML_PREFIX = {real = "vmd", complex = "vmz"}
local VML_CTYPE = {real = "double", complex = "MKL_Complex16"}
local VML_RESULT = {float64 = "double", complex128 = "MKL_Complex16"}

local function vmlWriter(api)
   local v = {out = {}, unaryEntries = {}, binaryEntries = {},
              powxEntries = {}, count = 0}
   local out = v.out

   local function open(e, name, what)
      out[#out + 1] = "/* kernels.lua:" .. e.line .. ": " .. what .. " */"
      out[#out + 1] = "static void " .. name
         .. "(void *ctx, int64_t n, char *const p[]) {"
      v.count = v.count + 1
   end

   -- the call; args: the arguments between n and the mode
   local function call(fn, args)
      local line = "  " .. fn .. "((MKL_INT)n"
      local ind = string.rep(" ", #fn + 3)
      args[#args + 1] = "BE_VML_MODE"
      for i, arg in ipairs(args) do
         local tail = i == #args and ");" or ","
         line = line .. ","
         -- the comma after this argument or the ");" must fit as well
         if #line + 1 + #arg + #tail > 80 then
            out[#out + 1] = line
            line = ind .. arg
         else
            line = line .. " " .. arg
         end
      end
      out[#out + 1] = line .. ");"
   end

   -- an input in representation rep: in place behind its conversion if d
   -- is another dtype
   local function input(d, rep)
      local t = VML_CTYPE[rep]
      local own = rep == "real" and "float64" or "complex128"
      if d.name == own then
         return "(const " .. t .. " *)p[1]"
      end
      out[#out + 1] = "  be_vmlWiden(" .. d.macro .. ", NL_" .. own:upper()
         .. ", n, p[1], p[0]);"
      return "(const " .. t .. " *)p[0]"
   end

   function v.unary(_, e, f, rep, d, name, index)
      local rtype = VML_RESULT[f.result]
      open(e, name, e.name .. " " .. d.name)
      if f.scale then
         out[#out + 1] = "  nl_Complex *r = (nl_Complex *)p[0];"
         out[#out + 1] = "  int64_t i;"
      end
      out[#out + 1] = "  (void)ctx;"
      call(VML_PREFIX[rep] .. f.vml,
           {input(d, rep), "(" .. rtype .. " *)p[0]"})
      if f.scale then
         out[#out + 1] = "  for (i = 0; i < n; i++) {"
         out[#out + 1] = "    r[i].re *= " .. f.scale .. ";"
         out[#out + 1] = "    r[i].im *= " .. f.scale .. ";"
         out[#out + 1] = "  }"
      end
      out[#out + 1] = "}"
      out[#out + 1] = ""
      v.unaryEntries[#v.unaryEntries + 1] = {index, name}
   end

   -- the pair of the computing dtype is written first: the mixed pairs
   -- call it
   local written = {}
   function v.binary(_, e, f, rep, a, b, name, index)
      local own = rep == "real" and "Float64" or "Complex128"
      local base, t = camel(e.name) .. own .. own, VML_CTYPE[rep]
      if not written[base] then
         written[base] = true
         open(e, base, e.name .. " " .. own:lower() .. " " .. own:lower())
         out[#out + 1] = "  (void)ctx;"
         call(VML_PREFIX[rep] .. f.vml,
              {"(const " .. t .. " *)p[1]", "(const " .. t .. " *)p[2]",
               "(" .. t .. " *)p[0]"})
         out[#out + 1] = "}"
         out[#out + 1] = ""
      end
      if name ~= base then
         open(e, name, e.name .. " " .. a.name .. " " .. b.name)
         out[#out + 1] = "  (void)ctx;"
         out[#out + 1] = "  be_vmlMixed(" .. base .. ", " .. a.macro .. ", "
            .. b.macro .. ","
         out[#out + 1] = "              NL_" .. own:upper() .. ", n, p);"
         out[#out + 1] = "}"
         out[#out + 1] = ""
      end
      v.binaryEntries[#v.binaryEntries + 1] = {index, name}
      -- the scalar second input, already of the computing dtype
      if f.scalar and b.id == own then
         local sname = camel(e.name) .. "x" .. a.id .. b.id
         open(e, sname, e.name .. " " .. a.name .. ", scalar " .. b.name)
         call(VML_PREFIX[rep] .. f.scalar,
              {input(a, rep), "*(const " .. t .. " *)ctx",
               "(" .. t .. " *)p[0]"})
         out[#out + 1] = "}"
         out[#out + 1] = ""
         v.powxEntries[#v.powxEntries + 1] =
            {"[" .. a.macro .. "][" .. b.macro .. "]", sname}
      end
   end

   function v.finish()
      sparseTable(out, "nl_IterBlockFn", "be_vmlUnary",
                  "[NL_NUNARY][NL_NDTYPES]", v.unaryEntries)
      sparseTable(out, "nl_IterBlockFn", "be_vmlBinary",
                  "[NL_NBINARY][NL_NDTYPES][NL_NDTYPES]", v.binaryEntries)
      sparseTable(out, "nl_IterBlockFn", "be_vmlPowx",
                  "[NL_NDTYPES][NL_NDTYPES]", v.powxEntries)
      out[#out + 1] = "const int be_vmlCount = " .. v.count .. ";"
      local text = {api.HEAD, '#include "bemkl.h"', '#include "bevml.h"',
                    '#include "bevmlgen.h"', ""}
      return table.move(out, 1, #out, #text + 1, text)
   end
   return v
end

-- ------------------------------------------------------------------
-- The ldoc blocks
-- ------------------------------------------------------------------

-- The text of the section: the rules that all these functions share
local SECTION = [[
Elementwise functions.
Functions that compute each element of the result from the elements at the
same place of their arguments (API catalog section 5). Except for `where`
they are methods as well: `A:add(B)` is `numlu.add(A, B)`. The operators
`+ - * / ^ % //` and `& | ~` of arrays call the functions named there, so
`A + B` is `A:add(B)` (@{array:__add|operators}). These rules hold for all
of them:

- At least one argument is an array. A function of two arguments takes a
  Lua number or an lcomplex value for one of them (`clip`: a number for two
  of its three, the logical functions: a Boolean); it has no method with the
  number in front: `10 - A` is `numlu.sub(10, A)`.
- Two arrays have the same number of axes; an axis of length 1 is
  stretched to the length of the other one
  (@{03-slicing-broadcasting.md|Slicing and broadcasting}).
- Two arrays of different dtypes are computed in the higher one of bool,
  int64, float64 and complex128. A Lua number is weak: it changes the dtype
  only if its kind is higher, so an integer or a float beside a float64
  array gives float64, a float beside an int64 array gives float64 too. The
  storage types (int8 to uint32, float32, complex64) do not compute;
  convert with `A:astype("float64")`. They are only compared (`eq` to `ge`,
  with rules of their own), tested (`isnan`) and chosen from (`where`).
- The comparisons, the logical functions and the tests `isnan`, `isinf` and
  `isfinite` give a bool array.
- The result is a new array in column order. `{out = C}` writes it into the
  array `C` instead and returns `C`: it has exactly the shape of the
  result, its dtype takes the result without losing the kind (float64 goes
  into complex128, not into int64), and it may be one of the arguments or
  share memory with them.
- An element outside of the domain of a function is no error and gives no
  warning: the result is NaN or an infinity, as in Lua's `math`.
- The exponential, logarithmic, trigonometric, hyperbolic and error
  functions, `hypot` and `pow` come from oneMKL. A real result, and each of
  the two parts of a complex one, is the exact value rounded to float64 or
  one of its two neighbours (not for a complex `log2` or `pow`, see there),
  so it can differ in the last digit from Lua's `math` and between
  processors. It does not depend on the layout: a view gives the same
  digits as its copy.
- Where a function has several values for a complex number, the result is
  the principal value, as in C and NumPy. On the line where it jumps (the
  cut) the sign of a zero decides the side: the logarithm of `-1 + 0i` is
  `pi i`, that of `-1 - 0i` is `-pi i`. A converted real array
  (`A:astype("complex128")`) lies on the side of `+0i`.]]

-- The file ldoc reads: the module numlu named again, the section and one
-- block per declaration with a field doc, in table order. Without any it
-- holds no block.
local function docFile(self, api)
   local all = {}
   for _, list in ipairs{self.unary, self.binary, {self.conj},
                         {self.clip}, {self.where}} do
      for _, e in ipairs(list) do
         if e.doc then
            all[#all + 1] = e
         end
      end
   end
   table.sort(all, function(a, b) return a.line < b.line end)
   local out = {api.LICENSE}
   if #all > 0 then
      out[#out + 1] = "/***\n@module numlu\n*/\n"
      out[#out + 1] = "/***\n" .. SECTION .. "\n@section elementwise\n*/\n"
   end
   for _, e in ipairs(all) do
      out[#out + 1] = "/* kernels.lua:" .. e.line .. ": " .. e.name .. " */"
      out[#out + 1] = "/***\n" .. e.doc:gsub("^\n+", ""):gsub("\n+$", "")
         .. "\n*/\n"
   end
   return out
end

-- ------------------------------------------------------------------

function M.write(self, files, count, api)
   local vml = vmlWriter(api)
   local function core(first)
      local out = {api.HEAD}
      if first then
         out[#out + 1] = first
         out[#out + 1] = ""
      end
      out[#out + 1] = '#include "nlcomplex.h"'
      out[#out + 1] = '#include "nlkernel.h"'
      out[#out + 1] = '#include "nlmath.h"'
      out[#out + 1] = ""
      api.factChecks(out)
      return out
   end

   local out = core("#include <math.h>")
   count = count + unaryKernels(self, api, out, vml)
   files["nlgen_unary.c"] = out

   out = core()
   count = count + binaryKernels(self, api, out, vml)
   files["nlgen_binary.c"] = out

   out = core()
   count = count + clipKernels(self, api, out)
   count = count + whereKernels(self, api, out)
   count = count + zeroKernels(self, api, out)
   out[#out + 1] = "const int nl_kernCount = " .. count .. ";"
   files["nlgen_select.c"] = out

   files["nlgen_vml.c"] = vml.finish()
   files["nlgen_doc.c"] = docFile(self, api)
   return count, vml.count
end

return M
