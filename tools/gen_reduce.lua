-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- The reductions of the kernel generator (task red-sum; design sections 11
-- and 14, API catalog section 21, #277). A helper module of
-- gen_kernels.lua, which loads it with loadfile, so that it shows up in
-- the depfile. It adds the declaration reduce and the form pairwise to the
-- environment of kernels.lua (described there) and writes
--   nlgen_reduce.c  the kernels and their table nl_kernReduce
--
-- A kernel reduces up to NL_RED_STRIP sequences in one call. With one
-- sequence it runs along the elements; with more it goes row by row, one
-- element of every sequence after the other, which reads an array in the
-- order of its memory where the sequences lie across it. Both ways
-- compute the same operations in the same order, so they give the same
-- bits.

local M = {}

local REPS = {[0] = "bool", "int", "real", "complex"}
local RESULT = {int = "int64", real = "float64", complex = "complex128"}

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
   local self = {list = {}, g = g, write = M.write}
   local seen = {}
   env.pairwise = PAIRWISE

   function env.reduce(t)
      local line = debug.getinfo(2, "l").currentline
      g.checkKeys(t, line, {[1] = "string", int = "form", real = "form",
                            complex = "form"})
      local name = t[1]
      if type(name) ~= "string" or not name:match("^%l[%w_]*$") then
         g.entryError(line, "name of the function expected")
      end
      if seen[name] then
         g.entryError(line, "reduction " .. name .. " already declared in "
                         .. "line " .. seen[name])
      end
      seen[name] = line
      local e = {name = name, line = line}
      for _, rep in ipairs{"int", "real", "complex"} do
         local f = t[rep]
         if f == PAIRWISE and rep == "int" then
            g.entryError(line, "pairwise is for the real and the complex "
                            .. "form")
         elseif f ~= nil and f ~= PAIRWISE and type(f) ~= "string" then
            g.entryError(line, "field '" .. rep .. "' must be a C expression "
                            .. "or pairwise")
         end
         e[rep] = f
      end
      if not (e.int or e.real or e.complex) then
         g.entryError(line, name .. " has no form (int, real, complex)")
      end
      self.list[#self.list + 1] = e
   end
   return self
end

-- ------------------------------------------------------------------
-- C text
-- ------------------------------------------------------------------

-- The form of declaration e for values of kind rank and its
-- representation: bool counts as int, both without an int form as real
local function formOf(e, rank)
   if rank == 3 then
      return e.complex, "complex"
   end
   for r = math.max(rank, 1), 2 do
      if e[REPS[r]] then
         return e[REPS[r]], REPS[r]
      end
   end
   return nil
end

-- One kernel: name, e (the declaration), d (the dtype of the elements), f
-- (its form) and rep (the representation it computes in)
local function reduceKernel(name, e, d, f, rep, api, out)
   local T = api.REP_CTYPE[rep]
   local src = "const " .. d.ctype .. " *"
   local pw = f == PAIRWISE and f[rep] or nil
   local op = pw and pw.add or f
   local function add(s, ...)
      out[#out + 1] = select("#", ...) > 0 and s:format(...) or s
   end
   -- x from the element at ref
   local function load(ind, ref)
      local value = api.valueAs(d, ref, rep)
      if d.ctype == T then
         value = ref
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
      load(ind .. "    ", "q[" .. index .. "]")
      body(ind .. "    ")
      add("%s  }", ind)
      add("%s} else {", ind)
      add("%s  for (%s) {", ind, head)
      if index:find(" ") then
         index = "(" .. index .. ")"
      end
      load(ind .. "    ", "*(" .. src .. ")(" .. base .. " + " .. index
              .. " * " .. s .. ")")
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
      add("%sint64_t s) {", (" "):rep(#first + #part + 1))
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

   add("/* kernels.lua:%d: %s %s */", e.line, e.name, d.name)
   add("%s(int first, int64_t n, int64_t m, void *acc,", first)
   add("%sconst char *p, int64_t sn, int64_t sm) {", (" "):rep(#first + 1))
   add("  %s *r = (%s *)acc;", T, T)
   if not pw then
      add("  int64_t i;")
      add("  if (first)")
      add("    %sSet(r, m, p, sm);", name)
      add("  if (m == 1) {")
      add("    %s a = r[0];", T)
      loop("    ", "sn", "p", "i", "i = first; i < n; i++", function(ind)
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
   -- the lanes added in pairs; ref(k) is lane k
   local function join(ind, target, ref)
      local names = {}
      for k = 0, L - 1 do
         names[k + 1] = ref(k)
      end
      local half = L // 2
      add("%s%s = %s", ind, target,
          pw.join[1]:format(table.unpack(names, 1, half)))
      add("%s%s%s;", ind, (" "):rep(4),
          pw.join[2]:format(table.unpack(names, half + 1)))
   end
   add("  const int64_t whole = n - n %% %d;", L)
   add("  int64_t i, j;")
   add("  (void)first;                                  /* always 1 */")
   add("  if (whole == 0) {")
   add("    %sSet(r, m, p, sm);", name)
   add("    for (i = 1; i < n; i++)")
   add("      %sAdd(r, m, p + i * sn, sm);", name)
   add("    return;")
   add("  }")
   add("  if (m == 1) {")
   add("    %s b[%d], a;", T, L)
   add("    %sSet(b, %d, p, sn);", name, L)
   add("    for (i = %d; i < whole; i += %d)", L, L)
   add("      %sAdd(b, %d, p + i * sn, sn);", name, L)
   join("    ", "a", function(k) return ("b[%d]"):format(k) end)
   add("    for (i = whole; i < n; i++) {")
   load("      ", "*(" .. src .. ")(p + i * sn)")
   add("      a = %s;", op)
   add("    }")
   add("    r[0] = a;")
   add("  } else {")
   add("    %s b[%d][NL_RED_STRIP];", T, L)
   add("    for (i = 0; i < %d; i++)", L)
   add("      %sSet(b[i], m, p + i * sn, sm);", name)
   add("    for (; i < whole; i++)")
   add("      %sAdd(b[i %% %d], m, p + i * sn, sm);", name, L)
   add("    for (j = 0; j < m; j++)")
   join("      ", "r[j]", function(k) return ("b[%d][j]"):format(k) end)
   add("    for (; i < n; i++)")
   add("      %sAdd(r, m, p + i * sn, sm);", name)
   add("  }")
   add("}")
   add("")
end

-- Writes nlgen_reduce.c into files; returns count plus its kernels. Two
-- functions with the same form for a dtype (sum and mean) share a kernel.
function M.write(self, files, count, api)
   local out = {api.HEAD, '#include "nlcomplex.h"', '#include "nlkernel.h"',
                '#include "nlmath.h"', ""}
   api.factChecks(out)
   local made, rows = {}, {}
   for _, e in ipairs(self.list) do
      rows[#rows + 1] = "  [NL_RED_" .. e.name:upper() .. "] = {"
      for _, d in ipairs(self.g.dtypes) do
         local f, rep
         if d.class ~= "storage" then
            f, rep = formOf(e, d.rank)
         end
         local row = "{NULL, NL_NOTYPE, 0}"
         if f then
            local key = tostring(f == PAIRWISE or f) .. " " .. rep .. " "
               .. d.name
            if not made[key] then
               made[key] = e.name:gsub("_(%l)", string.upper) .. d.id
               reduceKernel(made[key], e, d, f, rep, api, out)
               count = count + 1
            end
            row = ("{%s, NL_%s, %d}"):format(
               made[key], RESULT[rep]:upper(),
               f == PAIRWISE and f[rep].leaf or 0)
         end
         rows[#rows + 1] = "    " .. row .. ", /* " .. d.name .. " */"
      end
      rows[#rows + 1] = "  },"
   end
   out[#out + 1] = "_Static_assert(NL_NREDUCE == " .. #self.list
      .. ", \"kernels.lua: all reductions\");"
   out[#out + 1] = ""
   out[#out + 1] = "const nl_ReduceKern"
   out[#out + 1] = "  nl_kernReduce[NL_NREDUCE][NL_NDTYPES] = {"
   table.move(rows, 1, #rows, #out + 1, out)
   out[#out + 1] = "};"
   files["nlgen_reduce.c"] = out
   return count
end

return M
