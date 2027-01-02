-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- eigen_spec.lua - numlu.linalg: svd, eig and eigh (task linalg-eig-svd; API
-- catalog section 10, design sections 10 and 13, #30, #60, #94, #104, #141,
-- #157, #234, #297, #300): the results have their form and fulfil the
-- equation that defines them, for every dtype, shape and layout; a few
-- values only, the triangle that is not read, {overwrite = true}, NaN and
-- infinity with and without {check_finite = false}, no convergence, every
-- message; against reference data (test/data/linalg). References and failed
-- allocations are in process/elem_spec.lua, arrays whose elements share
-- memory in process/capi_foreign_spec.lua.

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

local NAMES = {"svd", "eig", "eigh"}

-- f(...) must raise an error with the position of this file and exactly
-- this text ('?' stands for the name in Lua's own errors)
local function usage(text, f, ...)
   local args = table.pack(...)
   local ok, msg = pcall(function()
      local r = f(table.unpack(args, 1, args.n))
      return r
   end)
   assert.is_false(ok, "expected an error")
   local p = msg:match("^[^\n]-eigen_spec%.lua:%d+: ")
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
-- the diagonal, without any
-- symmetry; true in a triangle for bool
local function some(dtype, m)
   return function(i, j)
      if dtype == "bool" then
         return i <= j
      end
      local v = (i * i + 3 * j) % 5 - 2 + (j == i % m + 1 and 9 or 0)
      return dtype == "complex128" and cmplx(v, (i + 2 * j) % 4 - 1) or v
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

local SHAPES = {{1, 1}, {4, 4}, {5, 5}, {6, 3}, {3, 6}, {4, 1}, {1, 4},
                {5, 4}, {4, 5}}

-- A symmetric or Hermitian matrix with eigenvalues of both signs
local function hermitian(dtype)
   return function(i, j)
      if dtype == "bool" then
         return i * j % 3 == 1
      end
      local v = (i * j + 2 * (i + j)) % 7 - 3
      return dtype == "complex128" and i ~= j
         and cmplx(v, ((i + j) % 3 + 1) * (i < j and 1 or -1)) or v
   end
end

-- Calls check(A, tol) with square matrices of every dtype and layout whose
-- elements f(dtype, n) gives, and with large ones
local function everySquare(f, check)
   for _, dtype in ipairs(COMPUTING) do
      for _, n in ipairs{1, 2, 3, 6} do
         for _, kind in ipairs(MATRIX_KINDS) do
            check((matrix(kind, n, n, dtype, f(dtype, n))))
         end
      end
   end
   for _, dtype in ipairs(BOTH) do
      check(matrix("whole", 130, 130, dtype, f(dtype, 130)), 1e-9)
   end
end

-- A as an array of its result type in column order
local function computed(A)
   return A:astype(resultType(A))
end

-- The columns of Q are orthonormal
local function isOrthonormal(Q, tol)
   near(numlu.eye(Q.shape[2]), matmul(adjoint(Q), Q), tol)
end

-- v is the only result
local function alone(...)
   assert.equals(1, select("#", ...))
   return (...)
end

describe("svd", function()
   local function check(A, tol, full)
      local m, n = table.unpack(A.shape)
      local least = math.min(m, n)
      local p, q = full and m or least, full and n or least
      leaveNan(m * p, least, n * q, 2 * m * p, 2 * n * q)
      local r = table.pack(keeps(linalg.svd, A, full ~= nil and {full = full}
                                                   or nil))
      local U, s, V = table.unpack(r, 1, 3)
      assert.equals(3, r.n)
      isNew(U, resultType(A), {m, p})
      isNew(s, "float64", {least})
      isNew(V, resultType(A), {n, q})
      isOrthonormal(U, tol)
      isOrthonormal(V, tol)
      assert.is_true(s:ge(0):all())
      assert.is_true(numlu.diff(s):le(0):all())
      near(computed(A), matmul(U(":", {1, least}) * s:expand(1),
                               adjoint(V(":", {1, least}))), tol)
      leaveNan(least)
      local s1 = alone(keeps(linalg.svd, A, {vectors = false, full = full}))
      isNew(s1, "float64", {least})
      near(s, s1, tol)
      return U, s, V
   end

   it("gives the factors for every shape, dtype and layout", function()
      for _, dtype in ipairs(COMPUTING) do
         for _, n in ipairs(SHAPES) do
            for _, kind in ipairs(MATRIX_KINDS) do
               local A = matrix(kind, n[1], n[2], dtype, some(dtype, n[1]))
               local _, s = check(A)
               for _, full in ipairs{false, true} do
                  local _, s1 = check(A, nil, full)
                  near(s, s1)
               end
            end
         end
      end
      for _, n in ipairs{{150, 150}, {170, 70}, {70, 170}} do
         for _, dtype in ipairs(BOTH) do
            local A = matrix("whole", n[1], n[2], dtype, some(dtype, n[1]))
            check(A, 1e-10)
            check(A, 1e-10, true)
         end
      end
   end)

   it("gives V, not its adjoint", function()
      local A = numlu.array{{0, 2, 0}, {0, 0, 3}}
      local U, s, V = check(A)
      assert.array_equal(numlu.array{3, 2}, s)
      near(numlu.array{{0, 0}, {0, 1}, {1, 0}}, V:abs())
      near(numlu.array{{0, 1}, {1, 0}}, U:abs())
      -- A v = s u, also for complex elements
      A = matrix("whole", 4, 3, "complex128", some("complex128", 4))
      U, s, V = check(A)
      near(matmul(A, V), U * s:expand(1))
   end)

   it("takes matrices without full rank", function()
      for _, dtype in ipairs(COMPUTING) do
         local o = {dtype = dtype}
         for _, n in ipairs(SHAPES) do
            for _, full in ipairs{false, true} do
               local _, s = check(numlu.zeros(n, o), nil, full)
               assert.array_equal(numlu.zeros(#s), s)
               _, s = check(numlu.ones(n, o), nil, full)
               near(numlu.array{math.sqrt(n[1] * n[2])}, s({1, 1}))
               assert.is_true(#s == 1 or s({2, #s}):lt(1e-14):all())
            end
         end
      end
   end)
end)

-- The greatest distance from an element of w to the one of v that belongs to
-- it, and the places of these: eigenvalues have no order
local function matched(w, v)
   assert.equals(#w, #v)
   local left, most, place = {}, 0, {}
   for k = 1, #v do
      left[k] = v[k]
   end
   for k = 1, #w do
      local best, at = inf, nil
      for l, z in pairs(left) do
         local d = (w[k] - z):abs()
         if d < best then
            best, at = d, l
         end
      end
      left[at], place[k] = nil, at
      most = math.max(most, best)
   end
   return most, place
end

describe("eig", function()
   local function check(A, tol)
      local n = A.shape[1]
      tol = tol or 1e-12
      leaveNan(2 * n, 2 * n * n)
      local r = table.pack(keeps(linalg.eig, A))
      local w, V = table.unpack(r, 1, 2)
      assert.equals(2, r.n)
      isNew(w, "complex128", {n})
      isNew(V, "complex128", {n, n})
      near(matmul(computed(A), V), V * w:expand(1), tol)
      near(numlu.ones(n), (V:abs() ^ 2):sum(1), tol)
      -- the largest element of a column is real
      local size, k = V:abs(), 1
      for j = 1, n do
         local most = size(":", j):max()
         local found = false
         for i = 1, n do
            found = found or size(i, j) >= most - 1e-12
               and math.abs(V(i, j):imag()) < 1e-12
         end
         assert.is_true(found)
      end
      assert.is_true((linalg.trace(A) - w:sum()):abs() < tol * n)
      while resultType(A) == "float64" and k <= n do
         if w[k]:imag() == 0 then
            assert.is_true(V(":", k):imag():eq(0):all())
            k = k + 1
         else                                   -- a pair
            assert.is_true(w[k]:imag() > 0)
            assert.equals(w[k]:conj(), w[k + 1])
            assert.array_equal(V(":", k):conj(), V(":", k + 1))
            k = k + 2
         end
      end
      leaveNan(2 * n)
      local w1 = alone(keeps(linalg.eig, A, {vectors = false}))
      isNew(w1, "complex128", {n})
      -- an eigenvalue that occurs several times has fewer digits
      assert.is_true(matched(w, w1) < 1e-7)
      assert.array_equal(w, (linalg.eig(A, {vectors = true})))
      return w, V
   end

   it("gives eigenvalues and eigenvectors for every dtype and layout",
      function()
         everySquare(some, check)
         everySquare(hermitian, check)
      end)

   it("gives complex128, whatever the values are", function()
      local w, V = check(numlu.array{{1, 2}, {0, 3}})
      assert.equals(0.0, (matched(w, numlu.array{cmplx(1, 0),
                                                 cmplx(3, 0)})))
      near(numlu.array{{1, math.sqrt(0.5)}, {0, math.sqrt(0.5)}}, V:abs())
      w = check(numlu.array{{0, 1}, {-4, 0}})
      near(numlu.array{cmplx(0, 2), cmplx(0, -2)}, w)
      w = check(numlu.array{{cmplx(0, 1), 0}, {0, 5}})
      assert.equals(0.0, (matched(w, numlu.array{cmplx(0, 1),
                                                 cmplx(5, 0)})))
   end)

   it("keeps the pairs apart", function()
      -- pairs and real eigenvalues in every order
      for _, blocks in ipairs{{2, 1, 2}, {1, 2, 2}, {2, 2, 1}, {1, 1, 2},
                              {2, 1, 1}, {1, 2, 1}, {2, 2}, {1, 1}} do
         local n, at, want = 0, 1, {}
         for _, b in ipairs(blocks) do n = n + b end
         local A = numlu.zeros(n, n)
         for k, b in ipairs(blocks) do
            A:set(at, at, 10.0 * k)
            if b == 2 then
               A:set(at + 1, at + 1, 10.0 * k)
               A:set(at, at + 1, k)
               A:set(at + 1, at, -k)
               want[at], want[at + 1] = cmplx(10 * k, k), cmplx(10 * k, -k)
            else
               want[at] = cmplx(10 * k, 0)
            end
            at = at + b
         end
         -- another basis, so that the matrix has no zeros
         local M = matrix("whole", n, n, "float64", some("float64", n))
         local Q = linalg.qr(M)
         local w = check(matmul(matmul(Q, A), Q:transpose()), 1e-11)
         assert.is_true(matched(w, numlu.array(want)) < 1e-11)
      end
   end)

   it("takes matrices with too few eigenvectors", function()
      local w = check(numlu.array{{2, 1, 0}, {0, 2, 1}, {0, 0, 2}})
      assert.array_equal(numlu.full(3, cmplx(2, 0)), w)
      for _, dtype in ipairs(COMPUTING) do
         local o = {dtype = dtype}
         assert.array_equal(numlu.zeros(3, {dtype = "complex128"}),
                            (check(numlu.zeros(3, 3, o))))
         assert.array_equal(numlu.ones(3, {dtype = "complex128"}),
                            (check(numlu.eye(3, o))))
      end
   end)

   it("returns nil if the algorithm does not converge", function()
      -- one huge element, with which MKL 2026.1 gives up
      local A = matrix("whole", 50, 50, "float64", function(i, j)
         return (((j - 1) * 50 + i - 1) * 7919 + 13) % 11 - 5.0
      end)
      A:set(3, 2, 1e300)
      for _, vectors in ipairs{true, false} do
         local w, msg, info = keeps(linalg.eig, A, {vectors = vectors})
         if w == nil then
            assert.equals(("the eigenvalues did not converge (info = %d)")
                             :format(info), msg)
            assert.equals("integer", math.type(info))
            assert.is_true(info >= 1 and info <= 50)
         else
            assert.is_true(w:abs():max() > 1e149)
         end
      end
   end)
end)

describe("eigh", function()
   -- with both triangles
   local function check(A, tol)
      local n = A.shape[1]
      local first
      for _, o in ipairs{false, {upper = false}, {upper = true}} do
         leaveNan(n, n * n, 2 * n * n)
         local r = table.pack(keeps(linalg.eigh, A, o or nil))
         local w, V = table.unpack(r, 1, 2)
         assert.equals(2, r.n)
         isNew(w, "float64", {n})
         isNew(V, resultType(A), {n, n})
         assert.is_true(numlu.diff(w):ge(0):all())
         isOrthonormal(V, tol)
         near(computed(A), matmul(V * w:expand(1), adjoint(V)), tol)
         first = first or w
         near(first, w, tol)
         leaveNan(n)
         o = o or {}
         o.vectors = false
         w = alone(keeps(linalg.eigh, A, o))
         isNew(w, "float64", {n})
         near(first, w, tol)
      end
      return first
   end

   it("gives eigenvalues and eigenvectors for every dtype and layout",
      function()
         everySquare(hermitian, check)
         near(numlu.array{1, 3}, check(numlu.array{{2, 1}, {1, 2}}))
         near(numlu.array{-5, 5}, check(numlu.array{{3, cmplx(0, 4)},
                                                    {cmplx(0, -4), -3}}))
         for _, dtype in ipairs(COMPUTING) do
            local o = {dtype = dtype}
            assert.array_equal(numlu.zeros(3), check(numlu.zeros(3, 3, o)))
            assert.array_equal(numlu.ones(3), check(numlu.eye(3, o)))
         end
      end)

   it("reads one triangle", function()
      for _, dtype in ipairs{"int64", "float64", "complex128"} do
         for _, kind in ipairs(MATRIX_KINDS) do
            for _, upper in ipairs{false, true} do
               local f = hermitian(dtype)
               local H = matrix("whole", 4, 4, dtype, f)
               local A = matrix(kind, 4, 4, dtype, function(i, j)
                  if i == j and dtype == "complex128" then
                     return cmplx(f(i, j), 7)   -- counts as real
                  end
                  return (i == j or (i < j) == upper) and f(i, j) or 1000
               end)
               local w, V = keeps(linalg.eigh, A, {upper = upper})
               near(computed(H), matmul(V * w:expand(1), adjoint(V)))
               near(w, keeps(linalg.eigh, A, {upper = upper,
                                              vectors = false}))
            end
         end
      end
   end)
end)

-- A matrix that every function takes, with simple eigenvalues
local function good(kind, dtype)
   return matrix(kind, 4, 4, dtype, hermitian(dtype))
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
   it("gives the same results", function()
      for _, name in ipairs(NAMES) do
         local f = linalg[name]
         for _, dtype in ipairs(COMPUTING) do
            for _, kind in ipairs(MATRIX_KINDS) do
               for _, vectors in ipairs{true, false} do
                  local o = {vectors = vectors}
                  local want = table.pack(f(good(kind, dtype), o))
                  o.overwrite = false
                  same(want, table.pack(keeps(f, good(kind, dtype), o)))
                  o.overwrite = true
                  same(want, table.pack(keeps(
                     f, good(kind, dtype):readonly(), o)))
                  local A, W = good(kind, dtype)
                  local before = W:copy()
                  same(want, table.pack(f(A, o)))
                  if resultType(A) ~= dtype or kind == "transposed"
                     or kind == "rowStep" or kind == "reversed"
                     or name == "eigh" and vectors then  -- computed in V
                     assert.array_equal(before, W)
                  else                          -- nothing beside A
                     A:fill(0)
                     if kind == "block" then
                        before({2, 5}, {2, 5}):fill(0)
                     else
                        before:fill(0)
                     end
                     assert.array_equal(before, W)
                  end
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
                     for _, vectors in ipairs{true, false} do
                        returns(want, keeps(f, A, {vectors = vectors}))
                        returns(want, keeps(f, A, {vectors = vectors,
                                                   overwrite = true}))
                     end
                     if name == "eigh" then     -- also unread ones
                        returns(want, f(A, {upper = true,
                                            check_finite = true}))
                     elseif name == "svd" then
                        returns(want, f(A, {full = true,
                                            check_finite = true}))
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
      for _, n in ipairs{{5, 2}, {2, 5}} do
         local A = numlu.ones(n)
         A:set(2, 2, inf)
         returns({false, "input contains Inf at (2, 2)"}, linalg.svd(A))
      end
   end)

   -- Nothing crashes, and a NaN does not go unnoticed
   it("are not looked for with {check_finite = false}", function()
      local told = 0
      local function failedOrLost(text, r, msg, info)
         if r == nil then
            assert.equals("integer", math.type(info))
            if info > 0 then
               assert.equals(text:format(info), msg)
            else                                -- svd with a NaN
               assert.equals(-4, info)
               assert.is_truthy(msg:find("^[dz]gesdd: illegal value in "
                                            .. "argument 4 %(input may "
                                            .. "contain NaN or Inf%)$"))
            end
            told = told + 1
         else
            assert.is_false(r:isfinite():all())
         end
      end
      for _, dtype in ipairs(BOTH) do
         for _, v in ipairs{nan, inf, -inf} do
            for _, n in ipairs{2, 6, 50} do
               for _, vectors in ipairs{true, false} do
                  local A = numlu.eye(n, {dtype = dtype}) * 9 + 1
                  A:set(2, 1, v)
                  local o = {check_finite = false, vectors = vectors}
                  failedOrLost("the singular values did not converge "
                                  .. "(info = %d)", linalg.svd(A, o))
                  failedOrLost("the eigenvalues did not converge "
                                  .. "(info = %d)", linalg.eigh(A, o))
                  -- it is not in the triangle that is read
                  o.upper = true
                  assert.is_true(linalg.eigh(A, o):isfinite():all())
               end
            end
         end
      end
      assert.is_true(told > 0)
      local A = good("whole", "float64")
      for _, name in ipairs{"svd", "eigh"} do
         same(table.pack(linalg[name](A)),
              table.pack(linalg[name](A, {check_finite = false})))
      end
   end)
end)

describe("svd, eig and eigh", function()
   it("take a matrix with elements", function()
      for _, name in ipairs(NAMES) do
         local f, p = linalg[name], "numlu.linalg." .. name .. ": "
         local free = name == "svd"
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
      for name, c in pairs{svd = {"upper",
                                  "check_finite, full, overwrite, vectors"},
                           eig = {"check_finite", "overwrite, vectors"},
                           eigh = {"full", "check_finite, overwrite, upper, "
                                      .. "vectors"}} do
         local f, p = linalg[name], "numlu.linalg." .. name .. ": "
         usage(p .. ("unknown option '%s' (allowed: %s)"):format(c[1], c[2]),
               f, A, {[c[1]] = false})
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
         -- the factors that turn the columns of V to those of W, where the
         -- largest element is positive
         local function turns(W, V)
            local c = (V:conj() * W):sum(1)
            near(numlu.ones(#c), c:abs(), 1e-10)
            return c:expand(1)
         end
         local A, s = data "tall", data "tall_s"
         local left, right = data "tall_left", data "tall_right"
         local U, s1, V = linalg.svd(A)
         assert.allclose(s, s1, o)
         local c = turns(right, V)
         assert.allclose(right, V * c, o)
         assert.allclose(left, U * c, o)
         assert.allclose(s, linalg.svd(A, {vectors = false}), o)
         -- the eigenvalues of A^H A are the squares, in ascending order
         local w, E = linalg.eigh(data "gram")
         assert.allclose((s * s):flip(), w, o)
         E = E:flip(2)
         assert.allclose(right, E * turns(right, E), o)
         -- eigenvalues in the order of eig
         local want, vectors = data "square_w", data "square_v"
         w, E = linalg.eig(data "square")
         local d, place = matched(w, want)
         assert.is_true(d < 1e-11)
         local P = numlu.take(vectors, numlu.array(place,
                                                   {dtype = "int64"}), 2)
         assert.allclose(P, E * turns(P, E), o)
      end
   end)
end)
