-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- bench.lua - run times of typical operations with the installed numlu
-- (tasks bench-basic and bench-linalg, design #286, #302). No test: it
-- checks nothing and is not registered in CTest. bench.py measures the same
-- operations on the same data with NumPy, bench.md holds the results.
--
-- Usage: lua bench.lua [<text>]
-- with the interpreter of the install prefix, where numlu and lanes are
-- installed; <text> selects the operations whose name contains it, e.g.
-- "linalg." those of linear algebra. Takes about half a minute, and 350 MB
-- of memory. Prints a Markdown table:
--
--   elements      how many elements one call works on; for linear algebra
--                 those of the matrix A
--   time          of one call, the best of ROUNDS rounds
--   ns/element    the same divided by the elements
--   median        of the rounds, divided by the best one: far above 1.0
--                 means that something else kept the machine busy
--   check         a number from the result, which bench.py compares
--
-- A round repeats the call until ROUND seconds have passed, so the
-- resolution of the clock does not matter. Results are released with
-- free() after each call, so that the next one can get memory that was used
-- before; the rows "temporaries" leave that to the garbage collector, as a
-- script does.

local numlu = require "numlu"
local lanes = require("lanes").configure()
lanes.require "numlu"

local ROUNDS <const> = 5
local ROUND <const> = 0.05
local now = lanes.now_secs
local filter = arg[1]

-- ------------------------------------------------------------------
-- Measuring
-- ------------------------------------------------------------------

local function report(name, elements, rounds, check)
   table.sort(rounds)
   local best = rounds[1]
   local unit, scale = "ms", 1e3
   if best < 1e-3 then
      unit, scale = "us", 1e6
   end
   print(string.format("| %s | %d | %.3f %s | %.3f | %.2f | %.15g |", name,
                       elements, best * scale, unit, best / elements * 1e9,
                       rounds[#rounds // 2 + 1] / best, check))
   io.stdout:flush()
end

local function selected(name)
   return not filter or name:find(filter, 1, true)
end

-- Times run(), which returns an array or a number. check: a function that
-- makes a number of the result, the sum of the array if it is missing.
-- keep: the result is not released.
local function bench(name, elements, run, check, keep)
   if not selected(name) then
      return
   end
   local r = run()
   local value = check and check(r) or numlu.isarray(r) and r:sum() or r
   local free = numlu.isarray(r) and not keep
   r = nil -- luacheck: no unused
   collectgarbage()
   local count, rounds = 1, {}
   while true do                -- how many calls fill a round
      local start = now()
      for _ = 1, count do
         local x = run()
         if free then
            x:free()
         end
      end
      local time = now() - start
      if time >= ROUND / 2 then
         count = math.max(1, math.ceil(count * ROUND / time))
         break
      end
      count = count * (time < ROUND / 20 and 10 or 2)
   end
   for k = 1, ROUNDS do
      local start = now()
      for _ = 1, count do
         local x = run()
         if free then
            x:free()
         end
      end
      rounds[k] = (now() - start) / count
   end
   report(name, elements, rounds, value)
end

-- ------------------------------------------------------------------
-- Data: the fractional parts of the multiples of the golden ratio, evenly
-- distributed in [0, 1) without an order; bench.py computes the same bits
-- ------------------------------------------------------------------

local function data(n)
   local x = numlu.seq(1, n) * 0.6180339887498949
   return x - x:floor()
end

local M <const>, N <const> = 1000, 1000
local E <const> = 100000        -- elements of the loops in Lua
local x = data(M * N)
local A = x:reshape(M, N)
local B, C = A:flip(1):copy(), A:flip(2):copy()

print(string.format("numlu: %s, %s, %s, %s", numlu._VERSION, numlu._BACKEND,
                    _VERSION, os.date("!%Y-%m-%d")))
do
   local cpu = os.getenv("PROCESSOR_IDENTIFIER")
   local info = not cpu and io.open("/proc/cpuinfo")
   if info then
      cpu = info:read("a"):match("model name%s*:%s*([^\n]+)")
      info:close()
   end
   print("CPU: " .. (cpu or "unknown") .. "\n")
end
print("| operation | elements | time | ns/element | median | check |")
print("|---|---|---|---|---|---|")

-- ------------------------------------------------------------------
-- Single elements in a loop
-- ------------------------------------------------------------------

local e = data(E)
local P = e:reshape(E // 100, 100)

bench("read A[k]", E, function()
   local s = 0.0
   for k = 1, E do
      s = s + e[k]
   end
   return s
end)

bench("read A(i, j)", E, function()
   local s = 0.0
   for j = 1, 100 do
      for i = 1, E // 100 do
         s = s + P(i, j)
      end
   end
   return s
end)

do
   local w = numlu.zeros(E)
   bench("write A[k] = v", E, function()
      for k = 1, E do
         w[k] = 0.5
      end
      return w
   end, nil, true)
end

-- The same loop in one lane and in two at the same time, which read one
-- array. The time is that from the start of the lanes to the end of the
-- last one, so with two processors both rows show the same time.
local function inLanes(name, count)
   if not selected(name) then
      return
   end
   local read = lanes.gen("*", {required = {"numlu"}}, function(a, passes)
      local s
      for _ = 1, passes do
         s = 0.0
         for k = 1, #a do
            s = s + a[k]
         end
      end
      return s
   end)
   local passes <const> = 20
   local rounds, s = {}, nil
   for r = 1, ROUNDS do
      local start, running = now(), {}
      for k = 1, count do
         running[k] = read(e, passes)
      end
      for k = 1, count do
         s = running[k][1]
      end
      rounds[r] = (now() - start) / passes
   end
   report(name, E, rounds, s)
end

inLanes("read A[k] in one lane", 1)
inLanes("read A[k] in each of two lanes", 2)

-- ------------------------------------------------------------------
-- Whole arrays
-- ------------------------------------------------------------------

do
   local a, b = data(10), data(10)
   bench("a + b, 10 elements", 10, function()
      return a + b
   end)
end

bench("A + B", M * N, function()
   return A + B
end)

do
   local a = data(10000)
   local b, c = a:flip():copy(), a:sqrt()
   bench("temporaries: (a + b) * c - a / 2, 10000 elements", 10000, function()
      return (a + b) * c - a / 2
   end, nil, true)
   local r, t = numlu.zeros(10000), numlu.zeros(10000)
   bench("the same with {out = r}, 10000 elements", 10000, function()
      a:add(b, {out = r})
      r:mul(c, {out = r})
      a:div(2, {out = t})
      return r:sub(t, {out = r})
   end, nil, true)
end

local function expression()
   return (A + B) * C - A / 2
end

bench("temporaries: (A + B) * C - A / 2", M * N, expression, nil, true)

-- luacheck: push ignore many
do
   -- What numlu's garbage collections cost beside many Lua values
   local name = "temporaries: the same beside 200000 Lua tables"
   local many = {}
   for k = 1, selected(name) and 200000 or 0 do
      many[k] = {k}
   end
   bench(name, M * N, expression, nil, true)
   many = nil
   collectgarbage()
end
-- luacheck: pop

do
   local r, t = numlu.zeros(M, N), numlu.zeros(M, N)
   bench("the same with {out = R}", M * N, function()
      A:add(B, {out = r})
      r:mul(C, {out = r})
      A:div(2, {out = t})
      return r:sub(t, {out = r})
   end, nil, true)
end

bench("exp(A)", M * N, function()
   return A:exp()
end)

bench("std(A)", M * N, function()
   return A:std()
end)

bench("x:pack(x:gt(0.5))", M * N, function()
   local mask = x:gt(0.5)
   local r = x:pack(mask)
   mask:free()
   return r
end)

local function third(r)
   return r[#r // 3]
end

bench("sort(x)", M * N, function()
   return x:sort()
end, third)

do
   local k = (x * 60000 - 30000):floor():astype("int16")
   bench("sort(k), int16", M * N, function()
      return k:sort()
   end, third)
end

-- ------------------------------------------------------------------
-- Slices
-- ------------------------------------------------------------------

bench("slice A(\":\", j)", 1, function()
   return A(":", 7)
end)

bench("sum of each A(\":\", j) in a loop", M * N, function()
   local s = 0.0
   for j = 1, N do
      local column = A(":", j)
      s = s + column:sum()
      column:free()
   end
   return s
end)

bench("copy of every second element", M * N // 2, function()
   local v = x({1, M * N, 2})
   local r = v:copy()
   v:free()
   return r
end)

do
   local r = numlu.zeros(M, N)
   bench("block assigned to a block", M * N // 4, function()
      r({1, M // 2}, {1, N // 2}):assign(A({M // 2 + 1, M}, {1, N // 2}))
      return r
   end, nil, true)
end

-- ------------------------------------------------------------------
-- Sums of matrices of several shapes, in column order as all arrays. The
-- pairs of shapes show what the sum along the rows, sum(2), depends on:
-- the size of the array against that of the caches, and the length of a
-- column against the strips of rows that numlu takes at once: up to 1024,
-- up to 128 in an array of at most 1 MB (#277, #289).
-- ------------------------------------------------------------------

for _, shape in ipairs{{1000, 100}, {1000, 1000}, {1000, 2500},
                       {1000, 10000}, {128, 78125}, {256, 39062},
                       {10000, 1000}} do
   local m, n = shape[1], shape[2]
   local text = string.format(", %d x %d", m, n)
   if selected("sum(A)" .. text) or selected("sum(A, 1)" .. text)
      or selected("sum(A, 2)" .. text)
   then
      local y = data(m * n)
      local S = y:reshape(m, n)
      bench("sum(A)" .. text, m * n, function()
         return S:sum()
      end)
      bench("sum(A, 1)" .. text, m * n, function()
         return S:sum(1)
      end)
      bench("sum(A, 2)" .. text, m * n, function()
         return S:sum(2)
      end)
      y:free()
   end
end

-- ------------------------------------------------------------------
-- Linear algebra with n x n matrices. The matrices of data() would not do:
-- their columns are shifted copies of each other, so they are singular.
-- The fractional parts of the multiples of the golden ratio by the square
-- numbers give matrices with condition numbers of 600 (n = 10) to 1.3e5
-- (n = 1000); most of their eigenvalues are complex from n = 100 on. The
-- numbers in the column "check" do not depend on the signs and the order
-- that LAPACK gives to vectors and eigenvalues.
-- ------------------------------------------------------------------

local linalg = numlu.linalg

local function squares(first, last)
   local k = numlu.seq(first, last)
   local y = k * k * 0.6180339887498949
   return y - y:floor()
end

local function magnitudes(r)
   return r:abs():sum()
end

for _, n in ipairs{10, 100, 1000} do
   local text = string.format(", %d x %d", n, n)
   local T = squares(1, n * n):reshape(n, n)
   local S = squares(n * n + 1, 2 * n * n):reshape(n, n)
   local b = squares(2 * n * n + 1, 2 * n * n + n)
   bench("linalg.matmul(A, B)" .. text, n * n, function()
      return linalg.matmul(T, S)
   end)
   bench("linalg.solve(A, b)" .. text, n * n, function()
      return linalg.solve(T, b)
   end, magnitudes)
   bench("linalg.svd(A)" .. text, n * n, function()
      local U, s, V = linalg.svd(T)
      U:free()
      V:free()
      return s
   end)
   bench("linalg.eig(A)" .. text, n * n, function()
      local w, V = linalg.eig(T)
      V:free()
      return w
   end, magnitudes)
end
