-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- The kernels of sorting and searching of the kernel generator (task
-- sel-sort; design sections 11 and 14, API catalog section 21, #70, #92,
-- #283). A helper module of gen_kernels.lua, which loads it with loadfile,
-- so that it shows up in the depfile. It adds the declarations sort and
-- search to the environment of kernels.lua (described there) and writes
--   nlgen_order.c  the kernels and their tables nl_kernSort and
--                  nl_kernSearch
--
-- Every dtype but the complex ones has an order. The one of a
-- floating-point dtype has the NaNs behind all numbers, equal to each
-- other. The sort puts them there first, so that its comparisons are plain
-- ones of numbers.

local M = {}

-- Up to so many elements are sorted by insertion, longer sequences by
-- merging their two halves (measured with 8, 16 and 24)
local INSERT = 16

-- So many values are searched at the same time: each step halves the range of
-- all of them, and the memory brings the elements of one step together
-- (measured with 8, 16 and 32)
local TOGETHER = 16

function M.declare(env, g)
   local self = {g = g, write = M.write}
   for _, name in ipairs{"sort", "search"} do
      env[name] = function(t)
         local line = debug.getinfo(2, "l").currentline
         g.checkKeys(t, line, {})
         g.addFamily(name, line)
      end
   end
   return self
end

-- ------------------------------------------------------------------
-- C text
-- ------------------------------------------------------------------

-- $T the C type, $N the id of the dtype, $I the limit of the insertion;
-- $W the bits of an element; the lines that begin with "@" belong to the
-- sort with places, those that begin with "!" to the one without
local PICKS = [[
/* pick<w> copies an element of w bits from a, or from b if second is 1. The
   bits are mixed, because clang and icx make a branch of a choice between
   two floating-point numbers, which takes two to three times as long for
   random elements (measured). */
]]

local PICK = [[
static inline void pick$W(void *q, const void *a, const void *b, int second) {
  uint$W_t x, y;
  memcpy(&x, a, sizeof x);
  memcpy(&y, b, sizeof y);
  x = (uint$W_t)(x ^ ((x ^ y) & (uint$W_t)-second));
  memcpy(q, &x, sizeof x);
}
]]

local MERGE = [[
/* The two sorted halves of x, n / 2 elements and the others, merged into q.
   One element is taken from the front and one from the back in each step,
   so neither half can run out, and no branch depends on the elements. Of
   equal ones those of the first half come first. */
static void merge$N(int64_t n, const $T *x,
!                   $T *q) {
@                   $T *q, const int64_t *xi, int64_t *qi) {
  const int64_t h = n / 2;
  int64_t i = 0, j = h, ir = h - 1, jr = n - 1, k;
  if (!(x[h] < x[h - 1])) {                     /* in order already */
    memcpy(q, x, (size_t)n * sizeof *q);
@    memcpy(qi, xi, (size_t)n * sizeof *qi);
    return;
  }
  for (k = 0; k < h; k++) {
    const int front = x[j] < x[i], back = x[jr] < x[ir];
    pick$W(q + k, x + i, x + j, front);
    pick$W(q + n - 1 - k, x + jr, x + ir, back);
@    pick64(qi + k, xi + i, xi + j, front);
@    pick64(qi + n - 1 - k, xi + jr, xi + ir, back);
    i += !front;
    j += front;
    ir -= back;
    jr -= !back;
  }
  if (n % 2 != 0) {                             /* the one in the middle */
    const int64_t f = i <= ir ? i : j;
    q[h] = x[f];
@    qi[h] = xi[f];
  }
}

/* Sorts the n numbers of x, into w if toWork is 1; both are written */
static void run$N(int64_t n, $T *x, $T *w,
!                 int toWork) {
@                 int64_t *xi, int64_t *wi, int toWork) {
  $T *q = toWork ? w : x;
@  int64_t *qi = toWork ? wi : xi;
  if (n <= $I) {
    int64_t i, k;
    for (i = 0; i < n; i++) {
      const $T v = x[i];
@      const int64_t at = xi[i];
      for (k = i; k > 0 && v < q[k - 1]; k--) {
        q[k] = q[k - 1];
@        qi[k] = qi[k - 1];
      }
      q[k] = v;
@      qi[k] = at;
    }
  } else {
    const int64_t h = n / 2;
!    run$N(h, x, w, !toWork);
!    run$N(n - h, x + h, w + h, !toWork);
!    merge$N(n, toWork ? x : w, q);
@    run$N(h, x, w, xi, wi, !toWork);
@    run$N(n - h, x + h, w + h, xi + h, wi + h, !toWork);
@    merge$N(n, toWork ? x : w, q, toWork ? xi : wi, qi);
  }
}
]]

-- The NaNs behind the numbers, both in their order
local NUMBERS = [[
static int64_t numbers$N(int64_t n, $T *x,
!                        $T *work) {
@                        $T *work, int64_t *xi, int64_t *wi) {
  int64_t i = 0, k, m = 0;
  while (i < n && x[i] == x[i])
    i++;
  for (k = i; i < n; i++)
    if (x[i] == x[i]) {
@      xi[k] = xi[i];
      x[k++] = x[i];
    } else {
@      wi[m] = xi[i];
      work[m++] = x[i];
    }
  if (m > 0) {
    memcpy(x + k, work, (size_t)m * sizeof *x);
@    memcpy(xi + k, wi, (size_t)m * sizeof *xi);
  }
  return k;
}
]]

local SORT = [[
static void sort$N(int64_t n, void *x, void *work) {
  $T *p = ($T *)x, *w = ($T *)work;
  run$N($M, p, w, 0);
}
]]

local ARGSORT = [[
static void argsort$N(int64_t n, void *x, int64_t *at, void *work,
                      int64_t *atWork) {
  $T *p = ($T *)x, *w = ($T *)work;
  int64_t i;
  for (i = 0; i < n; i++)
    at[i] = i + 1;
  run$N($M, p, w, at, atWork, 0);
}
]]

local DISTINCT = [[
static int64_t distinct$N(int64_t n, void *x) {
  $T *p = ($T *)x;
  int64_t i, k = 0;
  for (i = 0; i < n; i++)
    if (i == 0 || $D)
      p[k++] = p[i];
  return k;
}
]]

-- $K the C type of the values searched, $X the element at p as such a
-- value
local SEARCH = [[
/* The ranges of the values searched have the same length in each step. No
   branch depends on the elements: behind has the comparisons for itself,
   because clang and icx make a branch of an addition that depends on one. */
static void search$N(int64_t n, const char *a, int64_t s, int right,
                     int64_t m, const void *v, int64_t *at) {
  const $K *key = (const $K *)v;
  const int equal = right != 0;                 /* go behind equal ones */
@  const int64_t all = n;
  int64_t j;
@  int64_t lo = 0;
@  while (lo < n) {                              /* the numbers end where
@                                                   the NaNs begin */
@    const int64_t mid = lo + (n - lo) / 2;
@    const char *p = a + mid * s;
@    const $K x = $X;
@    if (x == x)
@      lo = mid + 1;
@    else
@      n = mid;
@  }
  if (n == 0)                                   /* no numbers */
    for (j = 0; j < m; j++)
      at[j] = 1;
  for (j = 0; j < m && n > 0; j += $B) {
    const int64_t some = m - j < $B ? m - j : $B;
    int64_t from[$B] = {0}, behind[$B], len, half, i;
    /* the place is from[i] to from[i] + len */
    for (len = n; len > 1; len -= half) {
      half = len / 2;
      for (i = 0; i < some; i++) {
        const char *p = a + (from[i] + half - 1) * s;
        const $K x = $X, k = key[j + i];
        behind[i] = (x < k) | (equal & (x == k));
      }
      for (i = 0; i < some; i++)
        from[i] += half & -behind[i];
    }
    for (i = 0; i < some; i++) {
      const char *p = a + from[i] * s;
      const $K x = $X, k = key[j + i];
      at[j + i] = from[i] + ((x < k) | (equal & (x == k))) + 1;
    }
  }
@R  for (j = 0; j < m; j++)
@R    if (key[j] != key[j])
@R      at[j] = $E;
}
]]

-- A text above with the values of sub; keep: the first characters whose
-- lines stay, which lose them
local function fill(text, sub, keep)
   local out = {}
   for line in text:gmatch("([^\n]*)\n") do
      local mark = line:match("^@R") or line:match("^[@!]")
      if not mark or keep[mark] then
         local plain = mark and line:sub(#mark + 1) or line
         out[#out + 1] = plain:gsub("%$(%a+)", function(k)
            return sub[k] or error("gen_order: $" .. k)
         end)
      end
   end
   -- a head in two parts is one line where it fits; otherwise the second
   -- part continues under the first parameter
   local lines = {}
   for _, line in ipairs(out) do
      local last = lines[#lines]
      if last and last:match("^static .*,$") and line:match("^ +") then
         local rest = line:match("^ +(.*)$")
         if #last + 1 + #rest <= 80 then
            lines[#lines] = last .. " " .. rest
         else
            lines[#lines + 1] = (" "):rep((last:find("(", 1, true))) .. rest
         end
      else
         lines[#lines + 1] = line
      end
   end
   return table.concat(lines, "\n") .. "\n"
end

-- Writes nlgen_order.c into files; returns count plus its kernels
function M.write(self, files, count, api)
   local out = {api.HEAD, "#include <string.h>", "",
                '#include "nlcomplex.h"', '#include "nlkernel.h"', ""}
   local families = self.g.families
   local sorts, searches = {}, {}
   api.factChecks(out)
   local function add(line, what, text)
      out[#out + 1] = "/* kernels.lua:" .. line .. ": " .. what .. " */"
      out[#out + 1] = text
   end
   out[#out + 1] = PICKS .. fill(PICK, {W = "8"}, {})
   for _, bits in ipairs{"16", "32", "64"} do
      out[#out + 1] = fill(PICK, {W = bits}, {})
   end
   for _, d in ipairs(self.g.dtypes) do
      local row, search = "{NULL, NULL, NULL}", "{NULL, NULL}"
      if d.kind ~= "complex" then
         local real = d.kind == "float"
         for _, mark in ipairs{"!", "@"} do
            local places = mark == "@"
            local sub = {T = d.ctype, N = (places and "At" or "") .. d.id,
                         I = tostring(INSERT), M = "n",
                         W = tostring(8 * d.size)}
            local what = (places and "argsort " or "sort ") .. d.name
            add(families.sort, what, fill(MERGE, sub, {[mark] = true}))
            if real then
               out[#out + 1] = fill(NUMBERS, sub, {[mark] = true})
               sub.M = "numbers" .. sub.N
                  .. (places and "(n, p, w, at, atWork)" or "(n, p, w)")
            end
            out[#out + 1] = fill(places and ARGSORT or SORT, sub, {})
         end
         add(families.sort, "distinct " .. d.name, fill(DISTINCT, {
            T = d.ctype, N = d.id,
            D = real and "(p[i] != p[k - 1]\n                   "
               .. "&& (p[i] == p[i] || p[k - 1] == p[k - 1]))"
               or "p[i] != p[k - 1]"}, {}))
         row = ("{sort%s, argsortAt%s, distinct%s}"):format(d.id, d.id, d.id)
         count = count + 3
         local names = {}
         for i, rep in ipairs{"int", "real"} do
            names[i] = "NULL"
            if rep == "real" or not real then
               local name = d.id .. (rep == "int" and "I" or "R")
               add(families.search, "search " .. d.name .. " " .. rep,
                   fill(SEARCH, {N = name, K = api.REP_CTYPE[rep],
                                 X = api.valueAs(
                                    d, "*(const " .. d.ctype .. " *)p",
                                    rep),
                                 B = tostring(TOGETHER),
                                 E = real and "(right ? all : n) + 1"
                                    or "n + 1"},
                        {["@"] = real, ["@R"] = rep == "real"}))
               names[i] = "search" .. name
               count = count + 1
            end
         end
         search = "{" .. table.concat(names, ", ") .. "}"
      end
      sorts[#sorts + 1] = "  " .. row .. ", /* " .. d.name .. " */"
      searches[#searches + 1] = "  " .. search .. ", /* " .. d.name .. " */"
   end
   out[#out + 1] = "const nl_SortKern nl_kernSort[NL_NDTYPES] = {"
   table.move(sorts, 1, #sorts, #out + 1, out)
   out[#out + 1] = "};"
   out[#out + 1] = ""
   out[#out + 1] = "const nl_SearchKern nl_kernSearch[NL_NDTYPES] = {"
   table.move(searches, 1, #searches, #out + 1, out)
   out[#out + 1] = "};"
   files["nlgen_order.c"] = out
   return count
end

return M
