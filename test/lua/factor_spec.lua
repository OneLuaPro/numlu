-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- factor_spec.lua - numlu.linalg: lu, qr and cholesky (task linalg-factor;
-- API catalog section 10, design sections 10 and 13, #30, #94, #104, #141,
-- #157, #297, #299): the factors have their form and multiply to the matrix,
-- for every dtype, shape and layout; matrices without full rank and those
-- that are not positive definite, the triangle that is not read,
-- {overwrite = true}, NaN and infinity with and without
-- {check_finite = false}, every message; against reference data
-- (test/data/linalg). References and failed allocations are in
-- process/elem_spec.lua, arrays whose elements share memory in
-- process/capi_foreign_spec.lua.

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

local NAMES = {"lu", "qr", "cholesky"}

-- f(...) must raise an error with the position of this file and exactly
-- this text ('?' stands for the name in Lua's own errors)
local function usage(text, f, ...)
   local args = table.pack(...)
   local ok, msg = pcall(function()
      local r = f(table.unpack(args, 1, args.n))
      return r
   end)
   assert.is_false(ok, "expected an error")
   local p = msg:match("^[^\n]-factor_spec%.lua:%d+: ")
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

-- The elements f(i, j) as an m x n matrix in an array W of every kind; the
-- other elements of W are 99 or true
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
local MATRIX_KINDS = {"whole", "block", "transposed", "rowStep", "reversed"}

local function matrix(kind, m, n, dtype, f)
   local A, W = MATRICES[kind](m, n, dtype)
   for j = 1, n do
      for i = 1, m do
         A:set(i, j, f(i, j))
      end
   end
   return A, W
end

-- The elements of matrices of any shape whose largest elements stand beside
-- the diagonal, so that rows are exchanged; true in a triangle for bool
local function some(dtype, m)
   return function(i, j)
      if dtype == "bool" then
         return i <= j
      end
      local v = (i * i + 3 * j) % 5 - 2 + (j == i % m + 1 and 9 or 0)
      return dtype == "complex128" and cmplx(v, (i + 2 * j) % 4 - 1) or v
   end
end

-- A symmetric or Hermitian matrix that is positive definite, since its
-- diagonal is larger than the sum of the others in the row
local function definite(dtype, n)
   return function(i, j)
      if dtype == "bool" then
         return i == j
      elseif i == j then
         return 4 * n + i
      end
      local v = (i + j + i * j) % 7 - 3
      return dtype == "complex128" and cmplx(v, (i - j) % 2 * (i < j and 1
                                                                  or -1)) or v
   end
end

local function resultType(A)
   return A.dtype == "complex128" and "complex128" or "float64"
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

local function adjoint(A)
   return A:adjoint()
end

-- The elements of R above (upper) or below the diagonal are 0
local function isTriangle(R, upper)
   assert.array_equal(upper and R:triu() or R:tril(), R)
end

local SHAPES = {{1, 1}, {4, 4}, {5, 5}, {6, 3}, {3, 6}, {4, 1}, {1, 4},
                {5, 4}, {4, 5}}

-- Calls check(A, tol) with matrices of every shape, dtype and layout, and
-- with some large ones, for which LAPACK works in blocks
local function everyMatrix(check)
   for _, dtype in ipairs(COMPUTING) do
      for _, n in ipairs(SHAPES) do
         for _, kind in ipairs(MATRIX_KINDS) do
            check((matrix(kind, n[1], n[2], dtype, some(dtype, n[1]))))
         end
      end
   end
   for _, n in ipairs{{150, 150}, {170, 70}, {70, 170}} do
      for _, dtype in ipairs(BOTH) do
         check(matrix("whole", n[1], n[2], dtype, some(dtype, n[1])), 1e-10)
      end
   end
end

describe("lu", function()
   local function check(A, tol, o)
      local m, n = table.unpack(A.shape)
      local k = math.min(m, n)
      leaveNan(m * m, m * k, k * n, 2 * m * k, 2 * k * n)
      local r = table.pack(keeps(linalg.lu, A, o))
      local P, L, U = table.unpack(r, 1, 3)
      assert.equals(3, r.n)
      isNew(P, "float64", {m, m})
      isNew(L, resultType(A), {m, k})
      isNew(U, resultType(A), {k, n})
      -- one 1 in every row and column, otherwise 0
      assert.equals(m, P:eq(1):count())
      assert.equals(m * m - m, P:eq(0):count())
      assert.array_equal(numlu.eye(m), matmul(P, P:transpose()))
      isTriangle(L, false)
      assert.array_equal(numlu.ones(k), L:diagonal())
      local most = A.dtype == "complex128" and math.sqrt(2) or 1
      assert.is_true(L:abs():max() <= most + 1e-15)
      isTriangle(U, true)
      near(matmul(A, numlu.eye(n)), matmul(P, matmul(L, U)), tol)
      return P, L, U
   end

   it("gives factors for every shape, dtype and layout", function()
      everyMatrix(check)
   end)

   it("gives P, not its inverse", function()
      -- a matrix that only exchanges rows is its own P
      for _, c in ipairs{{2, 3, 1}, {3, 1, 2}, {2, 3, 4, 1}, {4, 1, 2, 3},
                         {3, 5, 2, 1, 4}, {1, 2}, {2, 1}} do
         local n = #c
         local A = numlu.zeros(n, n)
         for i, j in ipairs(c) do A:set(i, j, 1) end
         local P, L, U = check(A)
         assert.array_equal(A, P)
         assert.array_equal(numlu.eye(n), L)
         assert.array_equal(numlu.eye(n), U)
      end
      local P, L, U = check(numlu.array{{1, 3}, {2, 4}})
      assert.array_equal(numlu.array{{0, 1}, {1, 0}}, P)
      assert.array_equal(numlu.array{{1, 0}, {0.5, 1}}, L)
      assert.array_equal(numlu.array{{2, 4}, {0, 1}}, U)
   end)

   it("has no error for a matrix without full rank", function()
      for _, dtype in ipairs(COMPUTING) do
         local o = {dtype = dtype}
         for _, n in ipairs(SHAPES) do
            local _, L, U = check(numlu.zeros(n, o))
            assert.array_equal(numlu.eye(L.shape[1], L.shape[2]), L)
            assert.array_equal(numlu.zeros(U.shape), U)
            _, _, U = check(numlu.ones(n, o))
            assert.equals(n[2], U:ne(0):count())       -- the first row
         end
      end
      local _, _, U = check(numlu.array{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}})
      assert.is_true(math.abs(U(3, 3)) < 1e-15)
   end)
end)

describe("qr", function()
   local function check(A, tol, full)
      local m, n = table.unpack(A.shape)
      local k = full and m or math.min(m, n)
      leaveNan(m * k, k * n, 2 * m * k, 2 * k * n)
      local r = table.pack(keeps(linalg.qr, A, full ~= nil and {full = full}
                                                  or nil))
      local Q, R = table.unpack(r, 1, 2)
      assert.equals(2, r.n)
      isNew(Q, resultType(A), {m, k})
      isNew(R, resultType(A), {k, n})
      near(numlu.eye(k), matmul(adjoint(Q), Q), tol)
      isTriangle(R, true)
      near(matmul(A, numlu.eye(n)), matmul(Q, R), tol)
      return Q, R
   end

   it("gives factors for every shape, dtype and layout", function()
      everyMatrix(check)
   end)

   it("gives all of Q with {full = true}", function()
      everyMatrix(function(A, tol)
         local Q, R = check(A, tol)
         local Q1, R1 = check(A, tol, false)
         assert.array_equal(Q, Q1)
         assert.array_equal(R, R1)
         local m, n = table.unpack(A.shape)
         Q1, R1 = check(A, tol, true)
         local k = math.min(m, n)
         near(Q, Q1(":", {1, k}), tol)
         near(R, R1({1, k}, ":"), tol)
      end)
   end)

   it("has no error for a matrix without full rank", function()
      for _, dtype in ipairs(COMPUTING) do
         local o = {dtype = dtype}
         for _, n in ipairs(SHAPES) do
            for _, full in ipairs{false, true} do
               local _, R = check(numlu.zeros(n, o), nil, full)
               assert.array_equal(numlu.zeros(R.shape), R)
               check(numlu.ones(n, o), nil, full)
            end
         end
      end
   end)
end)

describe("cholesky", function()
   -- with both triangles; returns the lower factor
   local function check(A, tol)
      local n = A.shape[1]
      local type, want = resultType(A), matmul(A, numlu.eye(n))
      leaveNan(n * n, 2 * n * n)
      local L = keeps(linalg.cholesky, A)
      isNew(L, type, {n, n})
      isTriangle(L, false)
      near(want, matmul(L, adjoint(L)), tol)
      leaveNan(n * n, 2 * n * n)
      local U = keeps(linalg.cholesky, A, {upper = true})
      isNew(U, type, {n, n})
      isTriangle(U, true)
      near(want, matmul(adjoint(U), U), tol)
      near(adjoint(L), U, tol)
      assert.array_equal(L, linalg.cholesky(A, {upper = false}))
      local d = L:diagonal()
      if type == "complex128" then
         assert.array_equal(numlu.zeros(n), d:imag())
         d = d:real()
      end
      assert.is_true(d:gt(0):all())
      return L
   end

   it("gives the factor for every dtype and layout", function()
      for _, dtype in ipairs(COMPUTING) do
         for _, n in ipairs{1, 2, 3, 6} do
            for _, kind in ipairs(MATRIX_KINDS) do
               check((matrix(kind, n, n, dtype, definite(dtype, n))))
            end
         end
      end
      for _, dtype in ipairs(BOTH) do
         check(matrix("whole", 150, 150, dtype, definite(dtype, 150)), 1e-10)
      end
      assert.array_equal(numlu.array{{2, 0}, {1, 3}},
                         linalg.cholesky(numlu.array{{4, 2}, {2, 10}}))
   end)

   it("reads one triangle", function()
      for _, dtype in ipairs{"int64", "float64", "complex128"} do
         for _, kind in ipairs(MATRIX_KINDS) do
            for _, upper in ipairs{false, true} do
               local f, o = definite(dtype, 4), {upper = upper}
               local want = linalg.cholesky(matrix("whole", 4, 4, dtype, f),
                                            o)
               local A = matrix(kind, 4, 4, dtype, function(i, j)
                  if i == j and dtype == "complex128" then
                     return cmplx(f(i, j), 7)   -- counts as real
                  end
                  return (i == j or (i < j) == upper) and f(i, j) or 1000
               end)
               near(want, keeps(linalg.cholesky, A, o))
            end
         end
      end
   end)

   it("returns the order of the block that is not definite", function()
      for _, dtype in ipairs(COMPUTING) do
         for _, upper in ipairs{false, true} do
            for n = 1, 4 do
               local A = numlu.eye(4, {dtype = dtype})
               A:set(n, n, dtype ~= "bool" and (n % 2 - 1))     -- 0 or -1
               returns({false, ("not positive definite: the leading minor of "
                                   .. "order %d is not positive"):format(n),
                        n}, keeps(linalg.cholesky, A, {upper = upper}))
            end
         end
      end
      returns({false, "not positive definite: the leading minor of order 2 "
                  .. "is not positive", 2},
              linalg.cholesky(numlu.array{{1, 2}, {2, 1}}))
   end)
end)

-- A matrix that every function takes
local function good(kind, dtype)
   return matrix(kind, 4, 4, dtype, definite(dtype, 4))
end

-- The same results; MKL may round in other places where a matrix begins at
-- another address
local function same(want, got)
   assert.equals(want.n, got.n)
   for k = 1, want.n do
      near(want[k], got[k])
   end
end

describe("{overwrite = true}", function()
   it("changes nothing", function()
      for _, name in ipairs(NAMES) do
         local f = linalg[name]
         for _, dtype in ipairs(COMPUTING) do
            for _, kind in ipairs(MATRIX_KINDS) do
               local A = good(kind, dtype)
               local want = table.pack(f(A))
               for _, overwrite in ipairs{false, true} do
                  same(want, table.pack(keeps(f, A,
                                              {overwrite = overwrite})))
                  same(want, table.pack(f(A:readonly(),
                                          {overwrite = overwrite})))
               end
            end
         end
      end
   end)
end)

describe("NaN and infinity", function()
   it("are found in the whole matrix", function()
      for _, name in ipairs(NAMES) do
         local f = linalg[name]
         for _, dtype in ipairs(BOTH) do
            for text, v in pairs{NaN = nan, Inf = inf, ["-Inf"] = -inf} do
               for _, kind in ipairs(MATRIX_KINDS) do
                  for _, at in ipairs{{2, 3}, {3, 2}, {1, 1}} do
                     local A = good(kind, dtype)
                     A:set(at[1], at[2], v)
                     A:set(4, 4, nan)
                     local want = {false, ("input contains %s at (%d, %d)")
                                      :format(text, at[1], at[2])}
                     returns(want, keeps(f, A))
                     returns(want, f(A, {check_finite = true,
                                         overwrite = true}))
                     if name == "cholesky" then         -- also unread ones
                        returns(want, f(A, {upper = true}))
                     elseif name == "qr" then
                        returns(want, f(A, {full = true}))
                     end
                     if dtype == "complex128" then
                        A:set(at[1], at[2], cmplx(1, v))
                        returns(want, f(A))
                     end
                  end
               end
            end
         end
      end
      -- and where the matrix is not square
      for _, name in ipairs{"lu", "qr"} do
         for _, n in ipairs{{5, 2}, {2, 5}} do
            local A = numlu.ones(n)
            A:set(2, 2, inf)
            returns({false, "input contains Inf at (2, 2)"},
                    linalg[name](A))
         end
      end
   end)

   -- Nothing crashes, and a NaN stays visible
   it("are not looked for with {check_finite = false}", function()
      local o = {check_finite = false}
      local function lost(...)                  -- all of it is finite
         for _, R in ipairs{...} do
            if not R:isfinite():all() then
               return false
            end
         end
         return true
      end
      for _, dtype in ipairs(BOTH) do
         for _, v in ipairs{nan, inf, -inf} do
            for _, n in ipairs{{2, 2}, {6, 6}, {50, 50}, {60, 20},
                               {20, 60}} do
               local A = numlu.eye(n[1], n[2], {dtype = dtype}) * 9 + 1
               A:set(2, 1, v)
               local P, L, U = linalg.lu(A, o)
               assert.array_equal(numlu.eye(n[1]),
                                  matmul(P, P:transpose()))
               isTriangle(U, true)
               isTriangle(L, false)
               assert.is_true(v == v or not lost(L, U))
               local Q, R = linalg.qr(A, o)
               assert.is_false(lost(Q, R))
               if n[1] == n[2] then
                  local r, msg, info = linalg.cholesky(A, o)
                  assert.is_nil(r)
                  assert.equals(("not positive definite: the leading minor "
                                    .. "of order %d is not positive")
                                   :format(info), msg)
                  -- it is not in the triangle that is read
                  assert.is_true(lost(linalg.cholesky(
                     A, {check_finite = false, upper = true})))
               end
            end
         end
      end
      for _, name in ipairs(NAMES) do
         local A = good("whole", "float64")
         same(table.pack(linalg[name](A)), table.pack(linalg[name](A, o)))
      end
   end)
end)

describe("the decompositions", function()
   it("take a matrix with elements", function()
      for _, name in ipairs(NAMES) do
         local f, p = linalg[name], "numlu.linalg." .. name .. ": "
         local free = name ~= "cholesky"
         usage(p .. "a 2-D array is needed, got shape 3"
                  .. (free and "; A:expand(2) is a matrix with one column"
                         or ""), f, numlu.ones(3))
         usage(p .. "a 2-D array is needed, got shape 2x2x2; there are no "
                  .. "stacked matrices", f, numlu.ones(2, 2, 2))
         for _, n in ipairs{{0, 0}, {0, 3}, {3, 0}} do
            usage(p .. ("A has no elements (shape %dx%d)"):format(n[1], n[2]),
                  f, numlu.ones(n))
         end
         if not free then
            for _, n in ipairs{{2, 3}, {3, 2}} do
               usage(p .. ("A must be square, got shape %dx%d"):format(
                        n[1], n[2]), f, numlu.ones(n))
            end
         end
         for _, dtype in ipairs(STORAGE) do
            usage(p .. ("%s is a storage type and does not compute; convert "
                           .. "with A:astype(\"%s\")")
                     :format(dtype, dtype == "complex64" and "complex128"
                                or "float64"),
                  f, numlu.eye(2, {dtype = dtype}))
         end
         local gone = numlu.eye(2)
         gone:free()
         usage(p .. "argument #1 is an array that has been released "
                  .. "(A:free(), <close> or its finalizer)", f, gone)
         usage("bad argument #1 to '?' (numlu.array expected, got number)",
               f, 1)
      end
   end)

   it("check their options", function()
      local A = numlu.eye(2)
      for name, c in pairs{lu = {"full", "check_finite, overwrite"},
                           qr = {"upper", "check_finite, full, overwrite"},
                           cholesky = {"full",
                                       "check_finite, overwrite, upper"}} do
         local f, p = linalg[name], "numlu.linalg." .. name .. ": "
         usage(p .. ("unknown option '%s' (allowed: %s)"):format(c[1], c[2]),
               f, A, {[c[1]] = true})
         for option in c[2]:gmatch "[%w_]+" do
            usage(p .. ("option '%s' must be a boolean, got number")
                     :format(option), f, A, {[option] = 1})
         end
         usage("bad argument #2 to '?' (options table expected, got boolean)",
               f, A, true)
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
         local A, G = data "tall", data "gram"
         local P, L, U = linalg.lu(A)
         assert.array_equal(data "tall_p", P)
         assert.allclose(data "tall_l", L, o)
         assert.allclose(data "tall_u", U, o)
         local want = data "gram_chol"
         assert.allclose(want, linalg.cholesky(G), o)
         assert.allclose(adjoint(want), linalg.cholesky(G, {upper = true}), o)
         -- the R of A, with the signs that make its diagonal positive
         local Q, R = linalg.qr(A)
         local d = R:diagonal()
         d = d / d:abs()
         assert.allclose(adjoint(want), R * d:conj():expand(2), o)
         assert.allclose(A, matmul(Q * d:expand(1), adjoint(want)), o)
      end
   end)
end)
