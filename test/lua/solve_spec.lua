-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- solve_spec.lua - numlu.linalg: solve, lstsq, inv, pinv, det and
-- matrix_power (task linalg-solve; API catalog section 10, design sections
-- 10 and 13, #22, #29, #68, #104, #110, #123, #141, #234, #297, #298):
-- systems with known solutions for every dtype and every layout of the
-- arguments, the definition of the pseudoinverse, determinants against the
-- sum over the permutations, powers against repeated products; singular
-- matrices, {overwrite = true}, NaN and infinity in every argument with and
-- without {check_finite = false}, every message; against reference data
-- (test/data/linalg). References and failed allocations are in
-- process/elem_spec.lua, received arrays in process/received_spec.lua.

require "nlspec"
local npy = require "npy"
local numlu = require "numlu"
require "numlu.testing"

local linalg = require "numlu.linalg"
local matmul = linalg.matmul
local cmplx = numlu.complex.cmplx
local nan, inf = numlu.nan, math.huge
local dataDir = debug.getinfo(1, "S").source:sub(2)
   :gsub("[^/\\]+$", "") .. "../data/linalg/"
local COMPUTING = {"bool", "int64", "float64", "complex128"}
local BOTH = {"float64", "complex128"}
local STORAGE = {"int8", "uint8", "int16", "uint16", "int32", "uint32",
                 "float32", "complex64"}

-- f(...) must raise an error with the position of this file and exactly
-- this text ('?' stands for the name in Lua's own errors)
local function usage(text, f, ...)
   local args = table.pack(...)
   local ok, msg = pcall(function()
      local r = f(table.unpack(args, 1, args.n))
      return r
   end)
   assert.is_false(ok, "expected an error")
   local p = msg:match("^[^\n]-solve_spec%.lua:%d+: ")
   assert.is_not_nil(p, msg)
   msg = msg:sub(#p + 1):gsub("^(bad argument #%d to )'[^']*'", "%1'?'")
   assert.equals(text, msg)
end

local function near(want, got, tol)
   assert.allclose(want, got, {rtol = 0, atol = tol or 1e-12})
end

-- The values that a function returns, and nothing else
local function returns(want, ...)
   local got = table.pack(...)
   assert.equals(#want, got.n)
   for k = 1, got.n do
      assert.equals(want[k] or nil, got[k])
      assert.equals(math.type(want[k]), math.type(got[k]))
   end
end

-- f(...) leaves its arguments as they are; returns what it returns
local function keeps(f, ...)
   local args, before = table.pack(...), {}
   for k = 1, args.n do
      before[k] = numlu.isarray(args[k]) and args[k]:copy()
   end
   local r = table.pack(f(...))
   for k = 1, args.n do
      if before[k] then
         assert.array_equal(before[k], args[k])
      end
   end
   return table.unpack(r, 1, r.n)
end

-- The elements f(i, j) as an m x n matrix (or f(i) as a vector, with n nil)
-- in an array W of every kind; the other elements of W are 99 or true
local function put(A, f, n)
   for j = 1, n or 1 do
      for i = 1, A.shape[1] do
         if n then A:set(i, j, f(i, j)) else A[i] = f(i, 1) end
      end
   end
   return A
end
local function filler(shape, dtype)
   return numlu.full(shape, dtype == "bool" and true or 99, {dtype = dtype})
end
local MATRICES = {
   whole = function(m, n, dtype)
      local W = filler({m, n}, dtype)
      return W, W
   end,
   block = function(m, n, dtype)
      local W = filler({m + 3, n + 2}, dtype)
      return W({2, m + 1}, {2, n + 1}), W
   end,
   transposed = function(m, n, dtype)
      local W = filler({n, m}, dtype)
      return W:transpose(), W
   end,
   rowStep = function(m, n, dtype)
      local W = filler({2 * m, n}, dtype)
      return W({1, 2 * m, 2}, ":"), W
   end,
   reversed = function(m, n, dtype)
      local W = filler({m, n}, dtype)
      return W:flip(2), W
   end,
}
local VECTORS = {
   whole = function(n, dtype)
      local W = filler({n}, dtype)
      return W, W
   end,
   row = function(n, dtype)
      local W = filler({3, n}, dtype)
      return W(2, ":"), W
   end,
   reversed = function(n, dtype)
      local W = filler({n}, dtype)
      return W:flip(), W
   end,
}
local MATRIX_KINDS = {"whole", "block", "transposed", "rowStep", "reversed"}
local VECTOR_KINDS = {"whole", "row", "reversed"}

local function matrix(kind, m, n, dtype, f)
   local A, W = MATRICES[kind](m, n, dtype)
   return put(A, f, n), W
end
local function vector(kind, n, dtype, f)
   return put((VECTORS[kind](n, dtype)), f)
end

-- A matrix that is not singular: the largest elements beside the diagonal,
-- so that rows are exchanged; for bool a triangle of ones
local function regular(dtype, n)
   return function(i, j)
      if dtype == "bool" then
         return i <= j
      end
      local v = (i * i + 3 * j) % 5 - 2 + (j == i % n + 1 and 9 or 0)
      return dtype == "complex128" and cmplx(v, (i + 2 * j) % 4 - 1) or v
   end
end

-- A solution and right-hand sides A x
local function solution(dtype)
   return function(i, j)
      local v = (i * i - 3 * j) % 7 - 3
      return dtype == "complex128" and cmplx(v, j - i) or v
   end
end

local function resultType(...)
   for _, A in ipairs{...} do
      if A.dtype == "complex128" then
         return "complex128"
      end
   end
   return "float64"
end

-- R is a new array of this dtype and shape in column order
local function isNew(R, dtype, shape)
   assert.is_true(numlu.isarray(R))
   assert.equals(dtype, R.dtype)
   assert.same(shape, R.shape)
   assert.is_true(R:isfortran())
end

-- Fills the memory that the next arrays may get with NaN, so that a result
-- with elements that were not written shows
local function leaveNan(...)
   for _, n in ipairs{...} do
      local A, B, C = numlu.full(n, nan), numlu.full(n, nan),
         numlu.full(n, nan)
      A:free()
      B:free()
      C:free()
   end
end

describe("solve", function()
   it("solves for every dtype", function()
      for _, da in ipairs(COMPUTING) do
         for _, db in ipairs(COMPUTING) do
            local A = matrix("whole", 4, 4, da, regular(da, 4))
            local b = vector("whole", 4, db, function(i)
               if db == "bool" then return i % 2 == 0 end
               return solution(db)(i, 1)
            end)
            local x = keeps(linalg.solve, A, b)
            isNew(x, resultType(A, b), {4})
            near(matmul(b:expand(1), numlu.eye(4)):squeeze(), matmul(A, x))
            local B = b:expand(2)
            local X = keeps(linalg.solve, A, B)
            isNew(X, resultType(A, b), {4, 1})
            assert.array_equal(x, X(":", 1))
         end
      end
   end)

   it("takes every layout", function()
      for _, dtype in ipairs{"int64", "float64", "complex128"} do
         for _, ka in ipairs(MATRIX_KINDS) do
            local A = matrix(ka, 5, 5, dtype, regular(dtype, 5))
            local X = matrix("whole", 5, 3, dtype, solution(dtype))
            local R = matmul(A, X)
            local function rhs(i, j)
               return dtype == "int64" and math.tointeger(R(i, j)) or R(i, j)
            end
            for _, kb in ipairs(MATRIX_KINDS) do
               local B = matrix(kb, 5, 3, dtype, rhs)
               local S = keeps(linalg.solve, A, B)
               isNew(S, resultType(A), {5, 3})
               near(X, S)
            end
            for _, kb in ipairs(VECTOR_KINDS) do
               local s = keeps(linalg.solve, A, vector(kb, 5, dtype, rhs))
               isNew(s, resultType(A), {5})
               near(X(":", 1), s)
            end
         end
      end
   end)

   it("solves for one unknown and for the matrix itself", function()
      local A = numlu.array{{4}}
      assert.array_equal(numlu.array{2.5},
                         linalg.solve(A, numlu.array{10}))
      assert.array_equal(numlu.array{{1}}, linalg.solve(A, A))
      A = matrix("whole", 6, 6, "float64", regular("float64", 6))
      near(numlu.eye(6), linalg.solve(A, A))
      -- a read-only matrix and large systems
      near(numlu.eye(6), linalg.solve(A:readonly(), A:readonly()))
      A = matrix("whole", 150, 150, "float64", regular("float64", 150))
      local x = vector("whole", 150, "float64", solution("float64"))
      near(x, linalg.solve(A, matmul(A, x)), 1e-9)
   end)

   it("returns the place of a zero in U for a singular matrix", function()
      for _, dtype in ipairs(COMPUTING) do
         local o = {dtype = dtype}
         local b, B = numlu.ones(4), numlu.ones(4, 2)
         for n = 1, 4 do
            local A = numlu.eye(4, o)
            A:set(n, n, A(n, n % 4 + 1))        -- 0 or false
            local text = ("singular matrix: U(%d,%d) = 0"):format(n, n)
            returns({false, text, n}, keeps(linalg.solve, A, b))
            returns({false, text, n}, keeps(linalg.solve, A, B))
            returns({false, text, n}, keeps(linalg.inv, A))
         end
      end
   end)
end)

describe("lstsq", function()
   -- the columns 1, t, t^2 ... and the squares of the deviations
   local function powers(m, n, dtype)
      return matrix("whole", m, n, dtype, function(i, j)
         local v = (i - 3) ^ (j - 1)
         if dtype == "complex128" then
            return cmplx(v, (i * j) % 3)
         end
         return dtype == "int64" and math.tointeger(v) or v
      end)
   end

   local function check(A, B)
      local m, n = table.unpack(A.shape)
      local k, sides = math.min(m, n), B.shape[2]
      leaveNan(n, m, k, n * (sides or 1), m * (sides or 1))
      local r = table.pack(keeps(linalg.lstsq, A, B))
      local x, res, rank, s = table.unpack(r, 1, 4)
      assert.equals(4, r.n)
      isNew(x, resultType(A, B), {n, sides})
      isNew(s, "float64", {k})
      assert.equals("integer", math.type(rank))
      -- |A|^2 is the sum of the squares of the singular values
      local size = matmul(A, numlu.eye(n)):abs():pow(2):sum()
      assert.allclose(numlu.array{size}, numlu.array{s:pow(2):sum()},
                      {rtol = 1e-13})
      assert.is_true(k == 1 or s:diff():le(0):all())
      -- the deviation is at right angles to the columns of A
      local D = matmul(A, x) - B
      near(numlu.zeros(x.shape), matmul(A:adjoint(), D), 1e-12 * (size + 1))
      -- x is a combination of the rows of A, so there is no shorter one
      if m < n then
         local G = matmul(A, A:adjoint())
         near(x, matmul(A:adjoint(), linalg.solve(G, B)), 1e-10)
      end
      local squares = D:abs():pow(2)
      if m <= n or rank < n then
         assert.is_nil(res)
      elseif sides then
         isNew(res, "float64", {sides})
         near(squares:sum(1), res, 1e-10)
      else
         assert.equals("float", math.type(res))
         near(numlu.array{squares:sum()}, numlu.array{res}, 1e-10)
      end
      return x, res, rank, s
   end

   it("finds the best solution for every shape and dtype", function()
      for _, da in ipairs{"int64", "float64", "complex128"} do
         for _, db in ipairs{"int64", "float64", "complex128"} do
            for _, n in ipairs{{6, 3}, {3, 3}, {2, 3}, {5, 1}, {1, 4},
                               {1, 1}, {40, 3}} do
               local A = powers(n[1], n[2], da)
               local B = matrix("whole", n[1], 2, db, solution(db))
               local _, _, rank = check(A, B)
               assert.equals(math.min(n[1], n[2]), rank)
               check(A, B(":", 2))
               check(A, B(":", {1, 1}))
            end
         end
      end
      -- a bool matrix is one of 0 and 1
      local M = numlu.array{{true, false}, {true, true}, {false, true}}
      check(M, numlu.array{1, 2, 4})
      check(numlu.ones(3, 1), numlu.array{true, false, true})
   end)

   it("takes every layout", function()
      for _, dtype in ipairs{"int64", "float64", "complex128"} do
         for _, n in ipairs{{5, 3}, {3, 5}} do
            local P = powers(n[1], n[2], dtype)
            local Q = matrix("whole", n[1], 2, dtype, solution(dtype))
            local want, res, _, s = linalg.lstsq(P, Q)
            local first = linalg.lstsq(P, Q(":", 1))
            near(want(":", 1), first)
            for _, ka in ipairs(MATRIX_KINDS) do
               local A = matrix(ka, n[1], n[2], dtype,
                                function(i, j) return P(i, j) end)
               for _, kb in ipairs(MATRIX_KINDS) do
                  local x, r, rank, t = check(A, matrix(
                     kb, n[1], 2, dtype, function(i, j) return Q(i, j) end))
                  near(want, x)
                  near(s, t)
                  assert.equals(3, rank)
                  if res then near(res, r) else assert.is_nil(r) end
               end
               for _, kb in ipairs(VECTOR_KINDS) do
                  near(first, (check(A, vector(
                     kb, n[1], dtype, function(i) return Q(i, 1) end))))
               end
            end
         end
      end
   end)

   it("has no residual if the rank is too small", function()
      -- the second column is twice the first one
      local A = numlu.array{{1, 2}, {2, 4}, {2, 4}}
      local b = numlu.array{1, 2, 5}
      local x, res, rank, s = check(A, b)
      assert.same({nil, 1}, {res, rank})
      near(numlu.array{math.sqrt(45), 0}, s)
      near(numlu.array{1 / 3, 2 / 3}, x)
      x, res, rank = linalg.lstsq(A, numlu.stack({b, -b}, 2))
      assert.same({nil, 1}, {res, rank})
      near(numlu.array{{1 / 3, -1 / 3}, {2 / 3, -2 / 3}}, x)
      x, res, rank, s = linalg.lstsq(numlu.zeros(3, 2), b)
      assert.array_equal(numlu.zeros(2), x)
      assert.same({nil, 0}, {res, rank})
      assert.array_equal(numlu.zeros(2), s)
   end)

   it("leaves small singular values out", function()
      local eps = 2.0 ^ -52
      local function rankOf(d, opts, m)
         local D = numlu.diag(numlu.array(d))
         if m then
            D = numlu.concat({D, numlu.zeros(m - #d, #d)})
         end
         local b = D:sum(2)
         local x, _, rank = linalg.lstsq(D, b, opts)
         -- what counts gives 1, the rest 0
         for k = 1, #d do
            assert.is_true(math.abs(x[k] - (k <= rank and 1 or 0)) < 1e-12)
         end
         local P = linalg.pinv(D, opts)
         for k = 1, #d do
            local want = k <= rank and 1 / d[k] or 0
            assert.is_true(math.abs(P(k, k) - want) <= 1e-12 * want)
         end
         return rank
      end
      -- max(m, n) times the machine precision
      assert.equals(2, rankOf({1, 3.5 * eps, 2.5 * eps}))
      assert.equals(3, rankOf({1, 3.5 * eps, 3.2 * eps}))
      assert.equals(1, rankOf({1, 3.5 * eps, 2.5 * eps}, {}, 4))
      assert.equals(2, rankOf({1, 12 * eps, 8 * eps}, nil, 10))
      assert.equals(2, rankOf({4, 1e-3, 1e-5}, {rcond = 1e-4}))
      assert.equals(1, rankOf({4, 1e-3, 1e-5}, {rcond = 1e-3}))
      assert.equals(1, rankOf({4, 1e-3, 1e-5}, {rcond = 0.999}))
      assert.equals(3, rankOf({4, 1e-20, 1e-200}, {rcond = 0}))
      assert.equals(2, rankOf({4, 1e-20, 0}, {rcond = 0}))
      assert.equals(2, rankOf({4, 1e-20, 0}, {rcond = -0.0}))
   end)
end)

describe("inv", function()
   it("gives the inverse for every dtype and layout", function()
      for _, dtype in ipairs(COMPUTING) do
         for _, kind in ipairs(MATRIX_KINDS) do
            for _, n in ipairs{1, 2, 5} do
               local A = matrix(kind, n, n, dtype, regular(dtype, n))
               local R = keeps(linalg.inv, A)
               isNew(R, resultType(A), {n, n})
               near(numlu.eye(n), matmul(A, R))
               near(numlu.eye(n), matmul(R, A))
            end
         end
      end
      local A = matrix("whole", 150, 150, "float64", regular("float64", 150))
      near(numlu.eye(150), matmul(A, linalg.inv(A)), 1e-9)
      assert.array_equal(numlu.array{{1, -1}, {0, 1}},
                         linalg.inv(numlu.array{{true, true},
                                                {false, true}}))
   end)
end)

describe("pinv", function()
   it("fulfils the definition for every shape, dtype and layout", function()
      for _, dtype in ipairs{"bool", "int64", "float64", "complex128"} do
         for _, n in ipairs{{4, 4}, {5, 3}, {3, 5}, {1, 3}, {3, 1}, {1, 1}} do
            for _, kind in ipairs(MATRIX_KINDS) do
               for _, rank in ipairs{9, 1} do
                  -- rank 1: every row is the first one or twice it
                  local f = regular(dtype, 4)
                  local A = matrix(kind, n[1], n[2], dtype, function(i, j)
                     if rank == 9 or dtype == "bool" then
                        return f(i, j)
                     end
                     return f(1, j) * (i % 2 + 1)
                  end)
                  leaveNan(n[1] * n[2])
                  local P = keeps(linalg.pinv, A)
                  isNew(P, resultType(A), {n[2], n[1]})
                  local AP, PA = matmul(A, P), matmul(P, A)
                  near(matmul(A, numlu.eye(n[2])), matmul(AP, A))
                  near(P, matmul(PA, P))
                  near(AP, AP:adjoint())
                  near(PA, PA:adjoint())
               end
            end
         end
      end
      assert.array_equal(numlu.zeros(3, 2), linalg.pinv(numlu.zeros(2, 3)))
   end)
end)

describe("det", function()
   -- the sum over all permutations
   local function expansion(A, n)
      if n == 0 then
         return 1
      end
      local sum = 0
      local function add(i, used, sign, product)
         if i > n then
            sum = sum + sign * product
            return
         end
         for j = 1, n do
            if not used[j] then
               local s = sign                   -- a swap with each used one
               for k = j + 1, n do              -- behind it
                  s = used[k] and -s or s
               end
               used[j] = true
               local v = A(i, j)
               if v == true then v = 1 elseif v == false then v = 0 end
               add(i + 1, used, s, product * v)
               used[j] = nil
            end
         end
      end
      add(1, {}, 1, 1)
      return sum
   end

   it("is the sum over the permutations", function()
      for _, dtype in ipairs(COMPUTING) do
         for _, kind in ipairs(MATRIX_KINDS) do
            for n = 1, 5 do
               local A = matrix(kind, n, n, dtype, regular(dtype, n))
               local d, want = keeps(linalg.det, A), expansion(A, n)
               if dtype == "complex128" then
                  assert.is_true(numlu.complex.abs(d - want) < 1e-9)
               else
                  assert.equals("float", math.type(d))
                  assert.is_true(math.abs(d - want) < 1e-9)
               end
            end
         end
      end
   end)

   it("has the sign of the permutation", function()
      for _, c in ipairs{{{1, 2, 3}, 1}, {{2, 1, 3}, -1}, {{2, 3, 1}, 1},
                         {{3, 2, 1}, -1}} do
         local P = numlu.zeros(3, 3)
         for i, j in ipairs(c[1]) do P:set(i, j, 1) end
         assert.equals(c[2] + 0.0, linalg.det(P))
         assert.equals(cmplx(c[2], 0), linalg.det(P:astype("complex128")))
      end
   end)

   it("is 0 for a singular matrix, never -0", function()
      for _, dtype in ipairs(COMPUTING) do
         local A = numlu.zeros(3, 3, {dtype = dtype})
         A:set(1, 2, dtype == "bool" and true or 1)
         A:set(2, 1, dtype == "bool" and true or 1)     -- -1 times 0
         returns({dtype == "complex128" and cmplx(0, 0) or 0.0},
                 linalg.det(A))
         if dtype ~= "complex128" then
            assert.equals(inf, 1 / linalg.det(A))
         end
      end
      returns({0.0}, linalg.det(numlu.ones(2, 2)))
      assert.equals(inf, 1 / linalg.det(numlu.array{{-1, 0}, {0, 0}}))
      -- nor is the imaginary part
      local P = numlu.array({{0, 1}, {1, 0}}, {dtype = "complex128"})
      assert.equals(inf, 1 / linalg.det(P):imag())
   end)

   it("does not overflow on the way", function()
      local function diag(t, dtype)
         return linalg.det(numlu.diag(numlu.array(t, {dtype = dtype})))
      end
      for _, c in ipairs{{{1e200, 1e200, 1e-300, 3}, 3e100},
                         {{1e-200, -1e-200, 1e300}, -1e-100},
                         {{1e200, 1e200}, inf}, {{-1e200, 1e200}, -inf},
                         {{1e-200, 1e-200}, 0.0}, {{2.0^-1000, 2.0^-500,
                                                    2.0^1000, 2.0^500}, 1.0},
                         {{0.7 * 2.0^1000, 5 * 2.0^-1074}, 3.5 * 2.0^-74},
                         {{1e-160, 1e-160}, 1e-320}, {{0.1, 0.7, 3}, 0.21}} do
         local d, z = diag(c[1]), diag(c[1], "complex128")
         assert.is_true(d == c[2] or math.abs(d / c[2] - 1)
                           < (c[2] < 1e-300 and 1e-3 or 1e-15), d)
         assert.equals(d, z:real())
         assert.equals(0.0, z:imag())
      end
      assert.equals(0.1 * 0.7 * 3, diag{0.1, 0.7, 3})   -- the same digits
      local many = numlu.diag(numlu.full(3000, 1e-300))
      assert.equals(0.0, linalg.det(many, {overwrite = true}))
      many = numlu.diag(numlu.full(3000, 1e300))
      assert.equals(inf, linalg.det(many, {overwrite = true}))
      local d = diag({cmplx(2e300, 2e300), cmplx(1e-100, 1e-100)},
                     "complex128")
      assert.is_true(numlu.complex.abs(d / 4e200 - cmplx(0, 1)) < 1e-15)
      d = diag({cmplx(0, 1e200), cmplx(0, 1e200), 1e-300}, "complex128")
      assert.is_true(numlu.complex.abs(d / 1e100 + 1) < 1e-15)
      -- 2^-1200 without the powers of two
      many = numlu.full(1200, 0.5)
      many({1, 1200, 2}):fill(2)
      assert.equals(1.0, linalg.det(numlu.diag(many), {overwrite = true}))
   end)
end)

describe("matrix_power", function()
   it("is the repeated product", function()
      for _, dtype in ipairs(COMPUTING) do
         for _, kind in ipairs(MATRIX_KINDS) do
            local A = matrix(kind, 3, 3, dtype, function(i, j)
               if dtype == "bool" then return i <= j end
               return dtype == "complex128" and cmplx(i - j, 1) or i - j
            end)
            local type = resultType(A)
            local want = numlu.eye(3, {dtype = type})
            for n = 0, 17 do                    -- whole numbers: exact
               leaveNan(9, 18)
               local P = keeps(linalg.matrix_power, A, n)
               isNew(P, type, {3, 3})
               assert.array_equal(want, P)
               want = matmul(want, A)
            end
         end
      end
   end)

   it("takes the inverse for a negative exponent", function()
      for _, dtype in ipairs(COMPUTING) do
         for _, kind in ipairs(MATRIX_KINDS) do
            local A = matrix(kind, 3, 3, dtype, regular(dtype, 3))
            for n = -6, -1 do
               local P = keeps(linalg.matrix_power, A, n)
               isNew(P, resultType(A), {3, 3})
               near(numlu.eye(3), matmul(P, linalg.matrix_power(A, -n)))
            end
         end
      end
      returns({false, "singular matrix: U(2,2) = 0", 2},
              linalg.matrix_power(numlu.ones(2, 2), -1))
      returns({false, "singular matrix: U(2,2) = 0", 2},
              keeps(linalg.matrix_power, numlu.ones(2, 2), -2))
   end)

   it("takes every integer", function()
      local turn = numlu.array{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}
      for _, n in ipairs{math.maxinteger, math.mininteger, 2^53, -7, 1000,
                         math.mininteger + 1, 1 << 62} do
         assert.array_equal(linalg.matrix_power(turn, math.tointeger(n) % 3),
                            linalg.matrix_power(turn, n))
      end
   end)

   it("passes NaN and infinity on for n >= 0", function()
      local A = numlu.array{{1, nan}, {0, 2}}
      assert.array_equal(numlu.eye(2), linalg.matrix_power(A, 0))
      assert.array_equal(A, linalg.matrix_power(A, 1))
      for _, v in ipairs{nan, inf} do
         A:set(1, 2, v)
         for _, o in ipairs{{}, {check_finite = true}} do
            assert.array_equal(matmul(A, A), linalg.matrix_power(A, 2, o))
         end
      end
      returns({false, "input contains Inf at (1, 2)"},
              linalg.matrix_power(A, -1))
      returns({false, "input contains Inf at (1, 2)"},
              linalg.matrix_power(A, -3))
   end)

   it("needs an integer", function()
      local f, A = linalg.matrix_power, numlu.eye(2)
      assert.array_equal(A, f(A, 2.0))
      usage("bad argument #2 to '?' (number has no integer representation)",
            f, A, 0.5)
      usage("bad argument #2 to '?' (number expected, got no value)", f, A)
      usage("bad argument #2 to '?' (number expected, got string)", f, A,
            "2")
      usage("numlu.linalg.matrix_power: unknown option 'overwrite' (allowed: "
               .. "check_finite)", f, A, 2, {overwrite = true})
   end)
end)

-- Every function on matrices that differ: a call with A and the options
local CALLS = {
   solve = function(A, o) return linalg.solve(A, numlu.ones(A.shape[1]), o) end,
   lstsq = function(A, o) return linalg.lstsq(A, numlu.ones(A.shape[1]), o) end,
   inv = linalg.inv,
   pinv = linalg.pinv,
   det = linalg.det,
   matrix_power = function(A, o) return linalg.matrix_power(A, -2, o) end,
}
local NAMES = {"solve", "lstsq", "inv", "pinv", "det", "matrix_power"}
local OVERWRITE = {"solve", "lstsq", "inv", "pinv", "det"}
local WITH_B = {solve = true, lstsq = true}

-- The results agree; MKL may round in other places where a matrix begins at
-- another address
local function same(want, got)
   assert.equals(want.n, got.n)
   for k = 1, want.n do
      if want[k] == nil then
         assert.is_nil(got[k])
      elseif numlu.isarray(want[k]) then
         near(want[k], got[k])
      else
         near(numlu.array{want[k]}, numlu.array{got[k]})
      end
   end
end

describe("{overwrite = true}", function()
   it("gives the same results and keeps to the matrix", function()
      for _, name in ipairs(OVERWRITE) do
         local f = CALLS[name]
         for _, dtype in ipairs{"int64", "float64", "complex128"} do
            for _, kind in ipairs(MATRIX_KINDS) do
               local g = regular(dtype, 4)
               local A, W = matrix(kind, 4, 4, dtype, g)
               local want = table.pack(f(A))
               same(want, table.pack(f(A, {overwrite = false})))
               assert.array_equal(matrix("whole", 4, 4, dtype, g), A)
               same(want, table.pack(f(A, {overwrite = true})))
               if dtype == "int64" or kind ~= "whole" and kind ~= "block" then
                  -- it was copied
                  assert.array_equal(matrix("whole", 4, 4, dtype, g), A)
               elseif name ~= "inv" then
                  assert.is_false(numlu.equal(
                     matrix("whole", 4, 4, dtype, g), A))
               end
               A:fill(99)                       -- nothing around it changed
               assert.array_equal(numlu.full(W.shape, 99, {dtype = dtype}),
                                  W)
            end
         end
      end
   end)

   it("copies a read-only matrix", function()
      for _, name in ipairs(OVERWRITE) do
         local A = matrix("whole", 4, 4, "float64", regular("float64", 4))
         local before = A:copy()
         same(table.pack(CALLS[name](A)),
              table.pack(CALLS[name](A:readonly(), {overwrite = true})))
         assert.array_equal(before, A)
      end
   end)

   it("leaves b alone, also as a part of A", function()
      for _, name in ipairs{"solve", "lstsq"} do
         local f = linalg[name]
         local A = matrix("whole", 4, 4, "float64", regular("float64", 4))
         local b = numlu.array{1, 2, 3, 4}
         f(A:copy(), b, {overwrite = true})
         assert.array_equal(numlu.array{1, 2, 3, 4}, b)
         near(numlu.array{0, 1, 0, 0},
              (f(A, A(":", 2), {overwrite = true})))
         -- more rows than columns: b goes through a copy of its own
         b = numlu.ones(6)
         linalg.lstsq(numlu.ones(6, 2), b, {overwrite = true})
         assert.array_equal(numlu.ones(6), b)
      end
   end)
end)

describe("NaN and infinity", function()
   it("are found in every argument", function()
      for _, name in ipairs(NAMES) do
         local f = CALLS[name]
         for _, dtype in ipairs(BOTH) do
            for text, v in pairs{NaN = nan, Inf = inf, ["-Inf"] = -inf} do
               for _, overwrite in ipairs{false, true} do
                  local o = name ~= "matrix_power"
                     and {overwrite = overwrite} or nil
                  for _, kind in ipairs(MATRIX_KINDS) do
                     local A = matrix(kind, 3, 3, dtype, regular(dtype, 3))
                     A:set(2, 3, v)
                     A:set(3, 3, nan)
                     local where = WITH_B[name] and "input A" or "input"
                     returns({false, ("%s contains %s at (2, 3)")
                                 :format(where, text)}, keeps(f, A, o))
                     returns({false, ("%s contains %s at (2, 3)")
                                 :format(where, text)},
                             f(A, {check_finite = true}))
                     if dtype == "complex128" then
                        A:set(2, 3, cmplx(1, v))
                        returns({false, ("%s contains %s at (2, 3)")
                                    :format(where, text)}, f(A, o))
                     end
                  end
               end
            end
         end
      end
   end)

   it("are found in b, after A", function()
      for _, f in ipairs{linalg.solve, linalg.lstsq} do
         for _, dtype in ipairs(BOTH) do
            for text, v in pairs{NaN = nan, Inf = inf, ["-Inf"] = -inf} do
               for _, n in ipairs{{3, 3}, {5, 3}, {3, 5}} do
                  if f == linalg.lstsq or n[1] == n[2] then
                     local A = matrix("whole", n[1], n[2], dtype,
                                      regular(dtype, 5))
                     local b = numlu.ones(n[1], {dtype = dtype})
                     b[3] = v
                     returns({false, ("input b contains %s at (3)")
                                 :format(text)}, keeps(f, A, b))
                     local B = numlu.ones(n[1], 2, {dtype = dtype})
                     B:set(3, 2, v)
                     returns({false, ("input b contains %s at (3, 2)")
                                 :format(text)}, keeps(f, A, B))
                     A:set(1, 1, v)
                     returns({false, ("input A contains %s at (1, 1)")
                                 :format(text)}, keeps(f, A, B))
                  end
               end
            end
         end
      end
   end)

   -- What LAPACK makes of them: NaN in the matrix gives NaN or an error, an
   -- infinity may also give numbers; nothing crashes
   it("are not looked for with {check_finite = false}", function()
      for _, name in ipairs(NAMES) do
         local f = CALLS[name]
         for _, dtype in ipairs(BOTH) do
            local letter = dtype == "float64" and "d" or "z"
            for _, n in ipairs{2, 6, 50} do
               for _, v in ipairs{nan, inf, -inf} do
                  for _, overwrite in ipairs{false, true} do
                     local A = numlu.eye(n, {dtype = dtype}) + 1
                     A:set(2, 1, v)
                     local o = {check_finite = false}
                     if name ~= "matrix_power" then
                        o.overwrite = overwrite
                     end
                     local r, msg, info = f(A, o)
                     if r == nil then
                        assert.equals("integer", math.type(info))
                        assert.is_nil(msg:find "^input")
                     elseif v == v then         -- an infinity
                        assert.is_false(name == "pinv" and r:eq(0):all())
                     elseif name == "det" then
                        assert.is_true(numlu.isnan(r))
                     else
                        assert.is_false(r:isfinite():all())
                     end
                     local routine = ({pinv = "gesdd",
                                       lstsq = "gelsd"})[name]
                     if routine and v ~= v then
                        returns({false, letter .. routine
                                    .. ": illegal value in argument 4 (input "
                                    .. "may contain NaN or Inf)", -4},
                                r, msg, info)
                     end
                  end
               end
            end
         end
      end
      local A, b = numlu.eye(3), numlu.array{1, nan, 2}
      assert.is_true(numlu.isnan(
         linalg.solve(A, b, {check_finite = false})[2]))
      returns({false, "dgelsd: illegal value in argument 6 (input may contain "
                  .. "NaN or Inf)", -6},
              linalg.lstsq(A, b, {check_finite = false}))
      -- singular values that do not converge
      for _, name in ipairs{"pinv", "lstsq"} do
         A = numlu.eye(50)
         A:set(2, 1, inf)
         local r, msg, info = CALLS[name](A, {check_finite = false})
         if r == nil and info > 0 then          -- on Linux it does
            assert.equals(("the singular values did not converge (info = "
                              .. "%d)"):format(info), msg)
         end
      end
   end)

   it("do not matter otherwise", function()
      for _, name in ipairs(NAMES) do
         local A = matrix("whole", 4, 4, "float64", regular("float64", 4))
         for _, check in ipairs{true, false} do
            same(table.pack(CALLS[name](A)),
                 table.pack(CALLS[name](A, {check_finite = check})))
         end
      end
   end)
end)

describe("the functions on LAPACK", function()
   -- as CALLS, with a plain power
   local function call(name, A)
      if name == "matrix_power" then
         return linalg.matrix_power(A, 2)
      elseif WITH_B[name] then
         return linalg[name](A, numlu.ones(2))
      end
      return linalg[name](A)
   end

   it("take a matrix with elements", function()
      for _, name in ipairs(NAMES) do
         local p = "numlu.linalg." .. name .. ": "
         local free = name == "lstsq" or name == "pinv"
         usage(p .. "a 2-D array is needed, got shape 3"
                  .. (free and "; A:expand(2) is a matrix with one column"
                         or ""), call, name, numlu.ones(3))
         usage(p .. "a 2-D array is needed, got shape 2x2x2; there are no "
                  .. "stacked matrices", call, name, numlu.ones(2, 2, 2))
         for _, n in ipairs{{0, 0}, {0, 3}, {3, 0}} do
            usage(p .. ("A has no elements (shape %dx%d)"):format(n[1], n[2]),
                  call, name, numlu.ones(n))
         end
         if free then
            assert.is_not_nil(call(name, numlu.ones(2, 3)))
         else
            local hint = {solve = "; numlu.linalg.lstsq takes any shape",
                          inv = "; numlu.linalg.pinv takes any shape"}
            for _, n in ipairs{{2, 3}, {3, 2}} do
               usage(p .. ("A must be square, got shape %dx%d"):format(
                        n[1], n[2]) .. (hint[name] or ""), call, name,
                     numlu.ones(n))
            end
         end
      end
   end)

   it("take right-hand sides that fit", function()
      for _, name in ipairs{"solve", "lstsq"} do
         local f, A = linalg[name], numlu.eye(3)
         local p = "numlu.linalg." .. name .. ": "
         usage(p .. "A has 3 rows, but b has 2 elements (shapes 3x3 and 2)",
               f, A, numlu.ones(2))
         usage(p .. "A has 3 rows, but b has 4 elements (shapes 3x3 and 4)",
               f, A, numlu.ones(4))
         usage(p .. "A has 3 rows, but b has 1 rows (shapes 3x3 and 1x3)",
               f, A, numlu.ones(1, 3))
         usage(p .. "b has no elements (shape 0)", f, A, numlu.ones(0))
         usage(p .. "b has no elements (shape 3x0)", f, A, numlu.ones(3, 0))
         usage(p .. "b has shape 3x1x1; it is a vector or a matrix whose "
                  .. "columns are right-hand sides", f, A,
               numlu.ones(3, 1, 1))
         usage("bad argument #2 to '?' (numlu.array expected, got a plain "
                  .. "table; use numlu.array{...})", f, A, {1, 2, 3})
         usage("bad argument #2 to '?' (numlu.array expected, got no value)",
               f, A)
         for _, dtype in ipairs(STORAGE) do
            usage(p .. ("%s is a storage type and does not compute; convert "
                           .. "with A:astype(\"%s\")")
                     :format(dtype, dtype == "complex64" and "complex128"
                                or "float64"),
                  f, A, numlu.ones(3, {dtype = dtype}))
         end
      end
   end)

   it("refuse the storage types", function()
      for _, name in ipairs(NAMES) do
         for _, dtype in ipairs(STORAGE) do
            usage(("numlu.linalg.%s: %s is a storage type and does not "
                      .. "compute; convert with A:astype(\"%s\")")
                     :format(name, dtype, dtype == "complex64"
                                and "complex128" or "float64"),
                  call, name, numlu.eye(2, {dtype = dtype}))
         end
      end
   end)

   it("take only arrays, not released ones", function()
      for _, name in ipairs(NAMES) do
         local f, gone = linalg[name], numlu.eye(2)
         gone:free()
         usage(("numlu.linalg.%s: argument #1 is an array that has been "
                   .. "released (A:free(), <close> or its finalizer)")
                  :format(name), f, gone, WITH_B[name] and gone)
         usage("bad argument #1 to '?' (numlu.array expected, got number)",
               f, 1)
      end
   end)

   it("check their options", function()
      local A, b = numlu.eye(2), numlu.ones(2)
      for _, name in ipairs(OVERWRITE) do
         local p = "numlu.linalg." .. name .. ": "
         local rcond = name == "lstsq" or name == "pinv"
         local function f(o)
            if WITH_B[name] then return linalg[name](A, b, o) end
            return linalg[name](A, o)
         end
         local other = rcond and "tol" or "rcond"
         usage(p .. ("unknown option '%s' (allowed: check_finite, "
                        .. "overwrite%s)")
                  :format(other, rcond and ", rcond" or ""), f,
               {[other] = 1})
         usage(p .. "option 'check_finite' must be a boolean, got number",
               f, {check_finite = 0})
         usage(p .. "option 'overwrite' must be a boolean, got string", f,
               {overwrite = "yes"})
         usage(("bad argument #%d to '?' (options table expected, got "
                   .. "boolean)"):format(WITH_B[name] and 3 or 2), f, true)
         if rcond then
            for got, v in pairs{["1"] = 1, ["5.5"] = 5.5, ["-1"] = -1,
                                ["-0.5"] = -0.5, inf = inf, nan = nan} do
               usage(p .. "option 'rcond' must be at least 0 and less than 1, "
                        .. "got " .. got, f, {rcond = v})
            end
            usage(p .. "option 'rcond' must be a number, got string", f,
                  {rcond = "0"})
         end
      end
   end)

   it("have the values of the reference data", function()
      for _, kind in ipairs{"float", "complex"} do
         local function data(name)
            local t, err = npy.read(dataDir .. kind .. "_" .. name .. ".npy")
            assert(t, err)
            local A = numlu.zeros(t.shape, {dtype = t.dtype})
            for k = 1, #A do
               A[k] = t[k]
            end
            return A
         end
         local o = {rtol = 1e-10, atol = 1e-12}
         local A, B, d = data "square", data "sides", data "square_det"
         assert.allclose(data "square_x", linalg.solve(A, B), o)
         assert.allclose(data "square_inv", linalg.inv(A), o)
         assert.allclose(data "square_inv", linalg.pinv(A), o)
         assert.allclose(d, numlu.array{linalg.det(A)}, {rtol = 1e-11})
         assert.allclose(data "square_cube", linalg.matrix_power(A, 3), o)
         A, B = data "tall", data "tall_sides"
         local x, res, rank = linalg.lstsq(A, B)
         assert.allclose(data "tall_x", x, o)
         assert.allclose(data "tall_res", res, o)
         assert.equals(A.shape[2], rank)
         assert.allclose(data "tall_pinv", linalg.pinv(A), o)
         assert.allclose(data "tall_pinv", linalg.pinv(A:adjoint()):adjoint(),
                         o)
      end
   end)
end)
