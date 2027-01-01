-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- The reductions and the cumulative functions of the kernel generator
-- (tasks red-sum, red-minmax, red-var, red-loc and red-cum; design sections
-- 11 and 14, API catalog section 21, #277, #278, #279, #280, #281). A helper
-- module of gen_kernels.lua, which loads it with loadfile, so that it shows
-- up in the depfile. It adds the declarations reduce and accumulate and the
-- form pairwise to the environment of kernels.lua (described there) and
-- writes
--   nlgen_reduce.c  the kernels and their tables nl_kernReduce and
--                   nl_kernCum
--
-- A kernel reduces up to NL_RED_STRIP sequences in one call. With one
-- sequence it runs along the elements; with more it goes row by row, one
-- element of every sequence after the other, which reads an array in the
-- order of its memory where the sequences lie across it. Both ways
-- compute the same operations in the same order, so they give the same
-- bits. (One sequence of a select{} of floating-point values is taken in
-- another order, but gives the same element: see selectLanes.)

local M = {}

local REPS = {[0] = "bool", "int", "real", "complex"}
local RESULT = {bool = "bool", int = "int64", real = "float64",
                complex = "complex128"}
-- the comparison of select{} and the one that is false where it holds or
-- a value is NaN
local SELECT = {["<"] = ">=", [">"] = "<="}
-- the partial results that take turns in one sequence of select{}: so
-- many that no compiler unrolls their loop instead of using vectors (icx
-- does with 16 and 32, and is then twice as slow)
local SELECT_LANES = 64

-- The pairwise sum of NumPy: up to 128 numbers go into 8 sums that take
-- turns (a complex value counts as two numbers, so 64 and 4), which are
-- added in pairs; longer sequences are halved by the walk (nlreduce.c)
local PAIRWISE = {
   real = {leaf = 128, lanes = 8, add = "a + x",
           join = {"((%s + %s) + (%s + %s))", "+ ((%s + %s) + (%s + %s))"}},
   complex = {leaf = 64, lanes = 4, add = "nl_cadd(a, x)",
              join = {"nl_cadd(nl_cadd(%s, %s),", "nl_cadd(%s, %s))"}},
}

-- ------------------------------------------------------------------
-- The declaration
-- ------------------------------------------------------------------

function M.declare(env, g)
   local self = {list = {}, cum = {}, g = g, write = M.write}
   local seen = {}
   env.pairwise = PAIRWISE

   function env.reduce(t)
      local line = debug.getinfo(2, "l").currentline
      g.checkKeys(t, line, {[1] = "string", bool = "form", int = "form",
                            real = "form", complex = "form",
                            select = "string", as = "string",
                            about = "string", place = "boolean"})
      local name = t[1]
      if type(name) ~= "string" or not name:match("^%l[%w_]*$") then
         g.entryError(line, "name of the function expected")
      end
      if seen[name] then
         g.entryError(line, "reduction " .. name .. " already declared in "
                         .. "line " .. seen[name])
      end
      seen[name] = line
      local e = {name = name, line = line, select = t.select, as = t.as,
                 about = t.about, place = t.place}
      local special = e.select and "select" or e.as and "as"
         or e.about and "about"
      if e.select and not SELECT[e.select] then
         g.entryError(line, "field 'select' must be '<' or '>'")
      elseif e.as and e.as ~= "bool" then
         g.entryError(line, "field 'as' must be 'bool'")
      elseif e.as and not t.int then
         g.entryError(line, "as = 'bool' needs the int form")
      elseif e.about and e.about ~= "mean" then
         g.entryError(line, "field 'about' must be 'mean'")
      elseif e.about and t.real ~= PAIRWISE then
         g.entryError(line, "about = 'mean' needs real = pairwise")
      elseif (e.select and 1 or 0) + (e.as and 1 or 0)
         + (e.about and 1 or 0) > 1 then
         g.entryError(line, "only one of 'select', 'as' and 'about'")
      elseif e.place and not e.select then
         g.entryError(line, "field 'place' needs 'select'")
      end
      for _, rep in ipairs{"bool", "int", "real", "complex"} do
         local f = t[rep]
         if f and (e.select or e.as and rep ~= "int"
                      or e.about and rep ~= "real") then
            g.entryError(line, "field '" .. rep .. "' does not go with '"
                            .. special .. "'")
         elseif f == PAIRWISE and (rep == "bool" or rep == "int") then
            g.entryError(line, "pairwise is for the real and the complex "
                            .. "form")
         elseif f ~= nil and f ~= PAIRWISE and type(f) ~= "string" then
            g.entryError(line, "field '" .. rep .. "' must be a C expression "
                            .. "or pairwise")
         end
         e[rep] = f
      end
      if not (e.select or e.bool or e.int or e.real or e.complex) then
         g.entryError(line, name .. " has no form (bool, int, real, complex, "
                         .. "select)")
      end
      self.list[#self.list + 1] = e
   end

   function env.accumulate(t)
      local line = debug.getinfo(2, "l").currentline
      g.checkKeys(t, line, {[1] = "string", int = "string", real = "string",
                            complex = "string", row = "string"})
      local name = t[1]
      if type(name) ~= "string" or not name:match("^cum%l+$") then
         g.entryError(line, "name of the function expected, cum and what is "
                         .. "cumulated")
      elseif seen[name] then
         g.entryError(line, "reduction " .. name .. " already declared in "
                         .. "line " .. seen[name])
      elseif not (t.int and t.real and t.complex and t.row) then
         g.entryError(line, name .. " needs the fields int, real, complex "
                         .. "and row")
      end
      seen[name] = line
      self.cum[#self.cum + 1] = {name = name, line = line, int = t.int,
                                 real = t.real, complex = t.complex,
                                 row = t.row}
   end
   return self
end

-- ------------------------------------------------------------------
-- C text
-- ------------------------------------------------------------------

-- The form of declaration e for elements of dtype d and its
-- representation: bool without a bool form counts as int, both without an
-- int form as real. select{} has one form for each dtype but the complex
-- ones and computes in the dtype itself ("same"). With about every form is
-- real, also for complex elements.
local function formOf(e, d)
   local rank = d.rank
   if e.select then
      if rank == 3 then
         return nil
      elseif d.kind == "float" then
         -- the first of the smallest elements, or the first NaN
         return ("(!(x %s a) & (a == a)) ? x : a"):format(SELECT[e.select]),
            "same"
      end
      return ("x %s a ? x : a"):format(e.select), "same"
   elseif e.as then
      return e.int, "int"
   elseif d.class == "storage" then
      return nil
   elseif e.about then
      return e.real, "real"
   elseif rank == 0 and e.bool then
      return e.bool, "bool"
   elseif rank == 3 then
      return e.complex, "complex"
   end
   for r = math.max(rank, 1), 2 do
      if e[REPS[r]] then
         return e[REPS[r]], REPS[r]
      end
   end
   return nil
end

-- One sequence of a select{} of floating-point values: SELECT_LANES partial
-- results take turns, so that the compiler can use vectors. They say which
-- value is selected, but not which of the elements that are equal: 0.0 and
-- -0.0, and the NaNs, which differ in their bits. Where such a value
-- replaces the one of the elements before, the first one is searched, so
-- the result is that of one element after the other.
local function selectLanes(name, e, d, op, load, src, add)
   local L = SELECT_LANES
   add("    i = first;")
   add("    if (n - i >= %d) {", 2 * L)
   add("      const int64_t whole = n - (n - i) %% %d;", L)
   add("      %s b[%d], c;", d.ctype, L)
   add("      int64_t k = i;")
   add("      %sSet(b, %d, p + i * sn, sn);", name, L)
   add("      for (i += %d; i < whole; i += %d)", L, L)
   add("        %sAdd(b, %d, p + i * sn, sn);", name, L)
   add("      c = b[0];")
   add("      for (i = 1; i < %d; i++) {", L)
   add("        const %s x = b[i];", d.ctype)
   add("        c = %s;", (op:gsub("%f[%w]a%f[%W]", "c")))
   add("      }")
   add("      if (!(c %s a) & (a == a)) {", SELECT[e.select])
   add("        for (a = c; c != c || c == 0; k++) {")
   load("          ", "*(" .. src .. ")(p + k * sn)")
   add("          if (x == c || ((x != x) & (c != c))) {")
   add("            a = x;")
   add("            break;")
   add("          }")
   add("        }")
   add("      }")
   add("      i = whole;")
   add("    }")
end

-- The sums of the lanes of a pairwise sum, added in pairs; ref(k) is the C
-- expression of lane k
local function addLanes(pw, ind, target, ref, add)
   local names, half = {}, pw.lanes // 2
   for k = 0, pw.lanes - 1 do
      names[k + 1] = ref(k)
   end
   add("%s%s = %s", ind, target,
       pw.join[1]:format(table.unpack(names, 1, half)))
   add("%s%s%s;", ind, (" "):rep(4),
       pw.join[2]:format(table.unpack(names, half + 1)))
end

-- The end of a function: the pairwise sums of at most most sequences, row
-- by row; the means are the last argument c of Set and Add. The sums of a
-- lane stand right behind those of the one before, so that few sequences
-- need few lines of the cache.
local function pairwiseRows(name, pw, T, most, c, add)
   local L = pw.lanes
   add("  {")
   add("    %s b[%d * %s];", T, L, most)
   add("    int64_t j;")
   add("    for (i = 0; i < %d; i++)", L)
   add("      %sSet(b + i * m, m, p + i * sn, sm%s);", name, c)
   add("    for (; i < whole; i++)")
   add("      %sAdd(b + i %% %d * m, m, p + i * sn, sm%s);", name, L, c)
   add("    for (j = 0; j < m; j++)")
   addLanes(pw, "      ", "r[j]", function(k)
      return k == 0 and "b[j]" or k == 1 and "b[m + j]"
         or ("b[%d * m + j]"):format(k)
   end, add)
   add("    for (; i < n; i++)")
   add("      %sAdd(r, m, p + i * sn, sm%s);", name, c)
   add("  }")
end

-- One kernel: name, e (the declaration), d (the dtype of the elements), f
-- (its form) and rep (the representation it computes in)
local function reduceKernel(name, e, d, f, rep, api, out)
   local T = rep == "same" and d.ctype or rep == "bool" and "uint8_t"
      or api.REP_CTYPE[rep]
   local src = "const " .. d.ctype .. " *"
   local pw = f == PAIRWISE and f[rep] or nil
   local op = pw and pw.add or f
   -- the mean that about subtracts has the representation of mean's value
   local C = e.about and api.REP_CTYPE[d.rank == 3 and "complex" or "real"]
   local function add(s, ...)
      out[#out + 1] = select("#", ...) > 0 and s:format(...) or s
   end
   -- x from the element at ref; every byte of a bool but 0 is true. With
   -- about x is the square of its distance from the mean c[index].
   local function load(ind, ref, index)
      local value
      if e.about and d.rank == 3 then
         add("%sconst nl_Complex z = %s;", ind, ref)
         add("%sconst double re = z.re - c[%s].re;", ind, index)
         add("%sconst double im = z.im - c[%s].im;", ind, index)
         value = "re * re + im * im"
      elseif e.about then
         add("%sconst double d = %s - c[%s];", ind,
             d.ctype == T and ref or api.valueAs(d, ref, rep), index)
         value = "d * d"
      elseif e.as == "bool" and d.kind == "complex" then
         add("%sconst %s z = %s;", ind, d.ctype, ref)
         value = "(z.re != 0) | (z.im != 0)"
      elseif e.as == "bool" or d.kind == "bool" and T == d.ctype then
         value = api.valueAs(d, ref, "bool")
      elseif d.ctype == T then
         value = ref
      else
         value = api.valueAs(d, ref, rep)
      end
      add("%sconst %s x = %s;", ind, T, value)
   end
   -- the loop "for (<head>)" over x, on typed pointers if the stride s is
   -- that of contiguous elements, otherwise on byte offsets, so that no
   -- pointer beyond the last element is formed; base: a char pointer
   local function loop(ind, s, base, index, head, body)
      add("%sif (%s == %d) {", ind, s, d.size)
      add("%s  %sq = (%s)%s;", ind, src, src, base)
      add("%s  for (%s) {", ind, head)
      load(ind .. "    ", "q[" .. index .. "]", index)
      body(ind .. "    ")
      add("%s  }", ind)
      add("%s} else {", ind)
      add("%s  for (%s) {", ind, head)
      if index:find(" ") then
         index = "(" .. index .. ")"
      end
      load(ind .. "    ", "*(" .. src .. ")(" .. base .. " + " .. index
              .. " * " .. s .. ")", index)
      body(ind .. "    ")
      add("%s  }", ind)
      add("%s}", ind)
   end

   -- one row: an element of each of the m sequences
   local first = "static void " .. name
   for _, part in ipairs{"Set", "Add"} do
      add("/* kernels.lua:%d: %s %s, %s */", e.line, e.name, d.name,
          part == "Set" and "the first row" or "a further row")
      add("%s%s(%s *r, int64_t m, const char *p,", first, part, T)
      add("%sint64_t s%s) {", (" "):rep(#first + #part + 1),
          C and ", const " .. C .. " *c" or "")
      add("  int64_t j;")
      loop("  ", "s", "p", "j", "j = 0; j < m; j++", function(ind)
         if part == "Set" then
            add("%sr[j] = x;", ind)
         else
            add("%sconst %s a = r[j];", ind, T)
            add("%sr[j] = %s;", ind, op)
         end
      end)
      add("}")
      add("")
   end

   -- the means as the last argument of Set and Add: those of the m
   -- sequences, or the one of a single sequence for each of its lanes
   local ofAll, ofOne = "", ""
   if C then
      ofAll, ofOne = ", c", ", of"
   end
   if pw then
      -- never inlined: a compiler that guards the stack touches every page
      -- of the large buffer in each call, and the sum of a short sequence
      -- would pay for it
      local head = first:gsub("void", "NL_NOINLINE void", 1) .. "Wide("
      local ind = (" "):rep(#head)
      add("/* kernels.lua:%d: %s %s, more than NL_RED_NEAR sequences */",
          e.line, e.name, d.name)
      add("%sint64_t n, int64_t m, %s *r,", head, T)
      add("%sconst char *p, int64_t sn,", ind)
      add("%sint64_t sm%s) {", ind, C and ", const " .. C .. " *c" or "")
      add("  const int64_t whole = n - n %% %d;", pw.lanes)
      add("  int64_t i;")
      pairwiseRows(name, pw, T, "NL_RED_STRIP", ofAll, add)
      add("}")
      add("")
   end

   add("/* kernels.lua:%d: %s %s */", e.line, e.name, d.name)
   add("%s(int first, int64_t n, int64_t m, void *acc,", first)
   add("%sconst char *p, int64_t sn, int64_t sm,", (" "):rep(#first + 1))
   add("%sconst void *mean) {", (" "):rep(#first + 1))
   add("  %s *r = (%s *)acc;", T, T)
   if C then
      add("  const %s *c = (const %s *)mean;", C, C)
   end
   if not pw then
      local lanes = e.select and d.kind == "float"
      add("  int64_t i;")
      add("  (void)mean;")
      add("  if (first)")
      add("    %sSet(r, m, p, sm);", name)
      add("  if (m == 1) {")
      add("    %s a = r[0];", T)
      if lanes then
         selectLanes(name, e, d, op, load, src, add)
      end
      local head = lanes and "; i < n; i++" or "i = first; i < n; i++"
      loop("    ", "sn", "p", "i", head, function(ind)
         add("%sa = %s;", ind, op)
      end)
      add("    r[0] = a;")
      add("    return;")
      add("  }")
      add("  for (i = first; i < n; i++)")
      add("    %sAdd(r, m, p + i * sn, sm);", name)
      add("}")
      add("")
      return
   end

   local L = pw.lanes
   add("  const int64_t whole = n - n %% %d;", L)
   add("  int64_t i;")
   add("  (void)first;                                  /* always 1 */")
   if not C then
      add("  (void)mean;")
   end
   add("  if (whole == 0) {")
   add("    %sSet(r, m, p, sm%s);", name, ofAll)
   add("    for (i = 1; i < n; i++)")
   add("      %sAdd(r, m, p + i * sn, sm%s);", name, ofAll)
   add("    return;")
   add("  }")
   add("  if (m == 1) {")
   add("    %s b[%d], a;", T, L)
   if C then
      add("    %s of[%d];", C, L)
      add("    for (i = 0; i < %d; i++)", L)
      add("      of[i] = c[0];")
   end
   add("    %sSet(b, %d, p, sn%s);", name, L, ofOne)
   add("    for (i = %d; i < whole; i += %d)", L, L)
   add("      %sAdd(b, %d, p + i * sn, sn%s);", name, L, ofOne)
   addLanes(pw, "    ", "a", function(k) return ("b[%d]"):format(k) end, add)
   add("    for (i = whole; i < n; i++) {")
   load("      ", "*(" .. src .. ")(p + i * sn)", "0")
   add("      a = %s;", op)
   add("    }")
   add("    r[0] = a;")
   add("    return;")
   add("  }")
   add("  if (m > NL_RED_NEAR) {")
   add("    %sWide(n, m, r, p, sn, sm%s);", name, ofAll)
   add("    return;")
   add("  }")
   pairwiseRows(name, pw, T, "NL_RED_NEAR", ofAll, add)
   add("}")
   add("")
end

-- One kernel of a cumulative function: e (the declaration), d (the dtype
-- of the elements), rep (the representation it computes in). There is one
-- loop on byte offsets: each value needs the one before, so contiguous
-- elements would gain nothing.
local function cumKernel(name, e, d, rep, api, out)
   local T = api.REP_CTYPE[rep]
   local first = "static void " .. name
   local function add(s, ...)
      out[#out + 1] = select("#", ...) > 0 and s:format(...) or s
   end
   local function value(ref)
      ref = "*(const " .. d.ctype .. " *)" .. ref
      return d.ctype == T and ref or api.valueAs(d, ref, rep)
   end
   add("/* kernels.lua:%d: %s %s */", e.line, e.name, d.name)
   add("%s(int first, int64_t n, void *acc, void *r,", first)
   add("%sconst char *p, int64_t s) {", (" "):rep(#first + 1))
   add("  %s *q = (%s *)r;", T, T)
   add("  %s a = first ? %s : *(%s *)acc;", T, value("p"), T)
   add("  int64_t i = 0;")
   add("  if (first)")
   add("    q[i++] = a;")
   add("  for (; i < n; i++) {")
   add("    const %s x = %s;", T, value("(p + i * s)"))
   add("    a = %s;", e[rep])
   add("    q[i] = a;")
   add("  }")
   add("  *(%s *)acc = a;", T)
   add("}")
   add("")
end

-- The cumulative functions: appends their kernels to out and returns count
-- plus their number, and the lines of nl_kernCum
local function writeCum(self, out, count, api)
   local rows = {}
   for _, e in ipairs(self.cum) do
      rows[#rows + 1] = "  [NL_CUM_" .. e.name:sub(4):upper() .. "] = {"
      for _, d in ipairs(self.g.dtypes) do
         local row = "{NULL, NL_NOTYPE, 0}"
         if d.class ~= "storage" then
            local rep = REPS[math.max(d.rank, 1)]
            local name = e.name .. d.id
            cumKernel(name, e, d, rep, api, out)
            count = count + 1
            row = ("{%s, NL_%s, NL_BIN_%s}"):format(name,
                                                    RESULT[rep]:upper(),
                                                    e.row:upper())
         end
         rows[#rows + 1] = "    " .. row .. ", /* " .. d.name .. " */"
      end
      rows[#rows + 1] = "  },"
   end
   return count, rows
end

-- Writes nlgen_reduce.c into files; returns count plus its kernels. Two
-- functions with the same form for a dtype (sum and mean, var and std, min
-- and minloc) share a kernel.
function M.write(self, files, count, api)
   local out = {api.HEAD, '#include "nlcomplex.h"', '#include "nlkernel.h"',
                '#include "nlmath.h"', ""}
   api.factChecks(out)
   local made, rows = {}, {}
   for _, e in ipairs(self.list) do
      rows[#rows + 1] = "  [NL_RED_" .. e.name:upper() .. "] = {"
      for _, d in ipairs(self.g.dtypes) do
         local f, rep
         f, rep = formOf(e, d)
         local row = "{NULL, NL_NOTYPE, 0}"
         if f then
            local key = tostring(f == PAIRWISE or f) .. " " .. rep .. " "
               .. d.name .. (d.kind ~= "bool" and e.as or "")
               .. (e.about or "")
            if not made[key] then
               made[key] = e.name:gsub("_(%l)", string.upper) .. d.id
               reduceKernel(made[key], e, d, f, rep, api, out)
               count = count + 1
            end
            row = ("{%s, NL_%s, %d}"):format(
               made[key],
               (e.place and "int64" or RESULT[rep] or d.name):upper(),
               f == PAIRWISE and f[rep].leaf or 0)
         end
         rows[#rows + 1] = "    " .. row .. ", /* " .. d.name .. " */"
      end
      rows[#rows + 1] = "  },"
   end
   local cumRows
   count, cumRows = writeCum(self, out, count, api)
   out[#out + 1] = "_Static_assert(NL_NREDUCE == " .. #self.list
      .. ", \"kernels.lua: all reductions\");"
   out[#out + 1] = ""
   out[#out + 1] = "const nl_ReduceKern"
   out[#out + 1] = "  nl_kernReduce[NL_NREDUCE][NL_NDTYPES] = {"
   table.move(rows, 1, #rows, #out + 1, out)
   out[#out + 1] = "};"
   out[#out + 1] = ""
   out[#out + 1] = "_Static_assert(NL_NCUM == " .. #self.cum
      .. ", \"kernels.lua: all cumulative functions\");"
   out[#out + 1] = ""
   out[#out + 1] = "const nl_CumKern nl_kernCum[NL_NCUM][NL_NDTYPES] = {"
   table.move(cumRows, 1, #cumRows, #out + 1, out)
   out[#out + 1] = "};"
   files["nlgen_reduce.c"] = out
   return count
end

return M
