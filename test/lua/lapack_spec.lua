-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- lapack_spec.lua - numlu.lapack (tasks lapack-solve and lapack-eig; API
-- catalog section 11, design sections 5, 10 and 13, #31, #59, #93, #104,
-- #113, #157, #167, #234, #291, #293, #294): gesv, getrf, getrs, getri,
-- potrf, potrs, trtrs and lange on matrices made from factors with small
-- integers and powers of two, whose solutions are known, geev, syevd and
-- heevd on matrices with known eigenvalues, as blocks of larger matrices,
-- with every option, info of singular matrices, NaN and infinity, and every
-- message. The routines themselves are
-- tested at length in test/c/test_backend_lapack.c (lengths, leading
-- dimensions, elements that must not be read); references and failed
-- allocations in process/elem_spec.lua, received arrays in
-- process/received_spec.lua.

require "nlspec"
local numlu = require "numlu"
require "numlu.testing"

local lapack = require "numlu.lapack"
local cmplx = numlu.complex.cmplx
local nan, inf = numlu.nan, math.huge
local ALL = {"bool", "int8", "uint8", "int16", "uint16", "int32", "uint32",
             "int64", "float32", "float64", "complex64", "complex128"}
local BOTH = {"float64", "complex128"}

-- f(...) must raise an error with the position of this file and exactly
-- this text ('?' stands for the name in Lua's own errors, as in
-- blas_spec.lua)
local function usage(text, f, ...)
   local args = table.pack(...)
   local ok, msg = pcall(function()
      local r = f(table.unpack(args, 1, args.n))
      return r
   end)
   assert.is_false(ok, "expected an error")
   local p = msg:match("^[^\n]-lapack_spec%.lua:%d+: ")
   assert.is_not_nil(p, msg)
   msg = msg:sub(#p + 1):gsub("^(bad argument #%d to )'[^']*'", "%1'?'")
   assert.equals(text, msg)
end

local function conj(v)
   return math.type(v) and v or cmplx(v:real(), -v:imag())
end

-- The matrix f(i, j) as an m x n block of a larger matrix W, whose other
-- elements are 99
local function block(m, n, dtype, f)
   local W = numlu.full(m + 3, n + 2, 99, {dtype = dtype})
   local A = W({2, m + 1}, {2, n + 1})
   for j = 1, n do
      for i = 1, m do
         A:set(i, j, f(i, j))
      end
   end
   return A, W
end

-- Nothing of W but the block A has changed
local function bordered(W, A)
   A:fill(99)
   assert.array_equal(numlu.full(W.shape, 99, {dtype = W.dtype}), W)
end

-- NaN counts as equal to NaN
local function near(want, got)
   assert.allclose(want, got, {rtol = 0, atol = 1e-12})
end

-- A matrix with known factors: L has the entries 0 and +-1/4 below the ones,
-- U the powers of two 2, -1, 4 on the diagonal; row 1 is exchanged with row
-- 3, then row 2 with row 3
local PIV = numlu.array({3, 3, 3}, {dtype = "int64"})
local function known(dtype)
   local i = dtype == "complex128" and cmplx(0, 1) or 1
   local L = {{1, 0, 0}, {0.25 * i, 1, 0}, {-0.25, 0.25 * i, 1}}
   local U = {{2, 3 * i, -1}, {0, -1, 5}, {0, 0, 4 * i}}
   local PLU = {}
   for r = 1, 3 do
      PLU[r] = {}
      for c = 1, 3 do
         PLU[r][c] = L[r][1] * U[1][c] + L[r][2] * U[2][c]
            + L[r][3] * U[3][c]
      end
   end
   PLU[2], PLU[3] = PLU[3], PLU[2]
   PLU[1], PLU[3] = PLU[3], PLU[1]
   return function(r, c) return PLU[r][c] end,
      function(r, c) return r > c and L[r][c] or U[r][c] end
end

-- The solution, and op(A) X for A given by a function
local function solution(k, c)
   return (k * k - 3 * c) % 7 - 3
end

local function times(a, trans, n)
   return function(i, c)
      local sum = 0
      for k = 1, n do
         local e = trans == "N" and a(i, k) or a(k, i)
         sum = sum + (trans == "C" and conj(e) or e) * solution(k, c)
      end
      return sum
   end
end

-- Right-hand sides op(A) X: as a block, and the same for one column as a
-- 1-D view; calls solve(B), which must give X, and checks the surroundings
local function solves(dtype, n, rhs, solve)
   local B, W = block(n, 2, dtype, rhs)
   solve(B)
   local X = block(n, 2, dtype, solution)
   near(X, B)
   bordered(W, B)
   B, W = block(n, 2, dtype, rhs)
   solve(B(":", 2))
   near(X(":", 2), B(":", 2))
   B(":", 1):fill(0)
   bordered(W, B)
end

describe("getrf", function()
   it("gives the factors and the pivots", function()
      for _, dtype in ipairs(BOTH) do
         local a, lu = known(dtype)
         local A, W = block(3, 3, dtype, a)
         local ipiv, info = lapack.getrf(A)
         assert.equals(0, info)
         assert.equals("integer", math.type(info))
         assert.array_equal(PIV, ipiv)
         near(block(3, 3, dtype, lu), A)
         bordered(W, A)
      end
   end)

   it("takes rectangular matrices", function()
      local A = numlu.array{{2, 4, 6}, {8, 8, 8}}
      local ipiv, info = lapack.getrf(A)
      assert.array_equal(numlu.array({2, 2}, {dtype = "int64"}), ipiv)
      assert.equals(0, info)
      assert.array_equal(numlu.array{{8, 8, 8}, {0.25, 2, 4}}, A)
      A = numlu.array{{2, 4}, {8, 8}, {0, 1}}
      ipiv, info = lapack.getrf(A)
      assert.array_equal(numlu.array({2, 2}, {dtype = "int64"}), ipiv)
      assert.equals(0, info)
      assert.array_equal(numlu.array{{8, 8}, {0.25, 2}, {0, 0.5}}, A)
   end)

   it("reports the first zero on the diagonal of U", function()
      local A = numlu.array{{1, 2, 3}, {0, 0, 1}, {0, 0, 2}}
      local ipiv, info = lapack.getrf(A)
      assert.equals(2, info)
      assert.equals(3, #ipiv)
      local _, two = lapack.getrf(numlu.zeros(2, 2))
      assert.equals(1, two)
   end)

   it("does not look for NaN", function()
      local _, info = lapack.getrf(numlu.array{{1, nan}, {3, 4}})
      assert.equals(0, info)
   end)
end)

describe("gesv", function()
   it("solves, and leaves the factors for getrs", function()
      for _, dtype in ipairs(BOTH) do
         local a, lu = known(dtype)
         solves(dtype, 3, times(a, "N", 3), function(B)
            local A, W = block(3, 3, dtype, a)
            local again = B:copy()
            local ipiv, info = lapack.gesv(A, B)
            assert.equals(0, info)
            assert.array_equal(PIV, ipiv)
            near(block(3, 3, dtype, lu), A)
            assert.equals(0, lapack.getrs(A, ipiv, again))
            near(B, again)
            bordered(W, A)
         end)
      end
   end)

   it("leaves B alone if the matrix is singular", function()
      local A, b = numlu.array{{1, 2}, {2, 4}}, numlu.array{5, 6}
      local ipiv, info = lapack.gesv(A, b)
      assert.equals(2, info)
      assert.equals(2, ipiv[1])
      assert.array_equal(numlu.array{5, 6}, b)
   end)

   it("solves in two blocks of one matrix", function()
      -- [A | B], as on paper
      local M = numlu.array{{0, 2, 4, 2}, {4, 4, 8, 12}}
      local ipiv, info = lapack.gesv(M(":", {1, 2}), M(":", {3, 4}))
      assert.equals(0, info)
      assert.equals(2, ipiv[1])
      near(numlu.array{{0, 2}, {2, 1}}, M(":", {3, 4}))
   end)
end)

describe("getrs", function()
   it("solves with op(A) again and again", function()
      for _, dtype in ipairs(BOTH) do
         local a = known(dtype)
         local A, W = block(3, 3, dtype, a)
         local ipiv = lapack.getrf(A)
         local factors = W:copy()
         for _, trans in ipairs{"N", "T", "C"} do
            solves(dtype, 3, times(a, trans, 3), function(B)
               local opts = trans ~= "N" and {trans = trans} or nil
               assert.equals(0, lapack.getrs(A, ipiv, B, opts))
            end)
         end
         solves(dtype, 3, times(a, "N", 3), function(B)
            assert.equals(0, lapack.getrs(A, ipiv, B, {trans = "N"}))
         end)
         assert.array_equal(factors, W)
         assert.array_equal(PIV, ipiv)
      end
   end)

   it("divides by the zero that getrf has reported", function()
      local A = numlu.zeros(2, 2)
      local ipiv = lapack.getrf(A)
      local b = numlu.ones(2)
      assert.equals(0, lapack.getrs(A, ipiv, b))
      assert.is_false(b:isfinite():all())
   end)
end)

describe("getri", function()
   it("gives the inverse", function()
      for _, dtype in ipairs(BOTH) do
         local a = known(dtype)
         local A, W = block(3, 3, dtype, a)
         local ipiv = lapack.getrf(A)
         assert.equals(0, lapack.getri(A, ipiv))
         local P = numlu.zeros(3, 3, {dtype = dtype})
         numlu.blas.gemm(block(3, 3, dtype, a), A, P)
         near(numlu.eye(3, {dtype = dtype}), P)
         assert.array_equal(PIV, ipiv)
         bordered(W, A)
      end
   end)

   it("leaves the factors if there is no inverse", function()
      local A = numlu.array{{1, 2}, {2, 4}}
      local ipiv = lapack.getrf(A)
      local factors = A:copy()
      assert.equals(2, lapack.getri(A, ipiv))
      assert.array_equal(factors, A)
   end)
end)

-- Pivots from elsewhere would be addresses outside of the matrix
it("getrs and getri check every pivot", function()
   for _, c in ipairs{{{0, 2}, 1, 0}, {{2, 3}, 2, 3}, {{-1, 9}, 1, -1},
                      {{1, math.mininteger}, 2, math.mininteger}} do
      local A, b = numlu.eye(2), numlu.array{5, 6}
      local ipiv = numlu.array(c[1], {dtype = "int64"})
      local text = ("ipiv[%d] is %d; the pivots of a matrix with 2 rows lie "
                       .. "in 1..2, as numlu.lapack.getrf returns them")
         :format(c[2], c[3])
      usage("numlu.lapack.getrs: " .. text, lapack.getrs, A, ipiv, b)
      usage("numlu.lapack.getri: " .. text, lapack.getri, A, ipiv)
      assert.array_equal(numlu.eye(2), A)
      assert.array_equal(numlu.array{5, 6}, b)
   end
   usage("numlu.lapack.getri: ipiv[1] is 2; the pivots of a matrix with 1 row "
            .. "lie in 1..1, as numlu.lapack.getrf returns them",
         lapack.getri, numlu.eye(1), numlu.array({2}, {dtype = "int64"}))
end)

describe("potrf and potrs", function()
   -- A = U^H U with a positive diagonal, and L = U^H
   local function definite(dtype)
      local i = dtype == "complex128" and cmplx(0, 1) or 1
      local U = {{2, 3 * i, -1}, {0, 1, 5 * i}, {0, 0, 4}}
      return function(r, c)
         local sum = 0
         for k = 1, 3 do
            sum = sum + conj(U[k][r]) * U[k][c]
         end
         return sum
      end, function(r, c) return U[r][c] end
   end

   it("use one triangle and leave the other", function()
      for _, dtype in ipairs(BOTH) do
         local a, u = definite(dtype)
         for _, opts in ipairs{{uplo = "U"}, {uplo = "L"}, {}} do
            local lower = opts.uplo == "L"
            local function inside(r, c)
               return lower and r >= c or not lower and r <= c
            end
            local A, W = block(3, 3, dtype, function(r, c)
               return inside(r, c) and a(r, c) or nan
            end)
            assert.equals(0, lapack.potrf(A, next(opts) and opts or nil))
            near(block(3, 3, dtype, function(r, c)
               return inside(r, c)
                  and (lower and conj(u(c, r)) or u(r, c)) or nan
            end), A)
            local factor = A:copy()
            solves(dtype, 3, times(a, "N", 3), function(B)
               assert.equals(0, lapack.potrs(A, B, next(opts) and opts
                                                or nil))
            end)
            assert.is_true(numlu.equal(factor, A, {equal_nan = true}))
            bordered(W, A)
         end
      end
   end)

   it("report a matrix that is not positive definite", function()
      assert.equals(2, lapack.potrf(numlu.array{{1, 2}, {2, 1}}))
      assert.equals(1, lapack.potrf(numlu.zeros(2, 2), {uplo = "L"}))
      assert.equals(2, lapack.potrf(numlu.array{{1, 0}, {0, nan}}))
   end)
end)

describe("trtrs", function()
   it("solves with one triangle in every way", function()
      for _, dtype in ipairs(BOTH) do
         local i = dtype == "complex128" and cmplx(0, 1) or 1
         local T = {{2, 3 * i, -1}, {5, -1, 2 * i}, {i, 3, 4}}
         for _, uplo in ipairs{"U", "L"} do
            for _, diag in ipairs{"N", "U"} do
               local function inside(r, c)
                  return uplo == "U" and r < c or uplo == "L" and r > c
                     or r == c and diag == "N"
               end
               -- what is not read is NaN
               local A, W = block(3, 3, dtype, function(r, c)
                  return inside(r, c) and T[r][c] or nan
               end)
               local function a(r, c)
                  return inside(r, c) and T[r][c] or r == c and 1 or 0
               end
               for _, trans in ipairs{"N", "T", "C"} do
                  solves(dtype, 3, times(a, trans, 3), function(B)
                     -- without the options that have their default
                     local opts = {uplo = uplo ~= "U" and uplo or nil,
                                   trans = trans ~= "N" and trans or nil,
                                   diag = diag ~= "N" and diag or nil}
                     assert.equals(0, lapack.trtrs(A, B, opts))
                  end)
                  solves(dtype, 3, times(a, trans, 3), function(B)
                     assert.equals(0, lapack.trtrs(
                        A, B, {uplo = uplo, trans = trans, diag = diag}))
                  end)
               end
               bordered(W, A)
            end
         end
      end
   end)

   it("leaves B alone if the matrix is singular", function()
      local b = numlu.array{5, 6}
      assert.equals(2, lapack.trtrs(numlu.array{{1, 2}, {3, 0}}, b))
      assert.array_equal(numlu.array{5, 6}, b)
   end)
end)

-- V with the columns w(k) v(k): what A V must be if they are eigenvectors
local function scaled(V, w)
   local R = V:copy()
   for k = 1, #w do
      R(":", k):assign(V(":", k) * w[k])
   end
   return R
end

local function product(A, B, transa)
   local C = numlu.zeros(A.shape[2], B.shape[2], {dtype = A.dtype})
   numlu.blas.gemm(A, B, C, {transa = transa})
   return C
end

-- A permuted triangular matrix with the eigenvalues E on the diagonal, one
-- of them, for float64, a block {{1, -2}, {2, 1}} with 1 +- 2i
local function spectrum(dtype)
   local T, E
   if dtype == "float64" then
      T = {{-3, 1, 2, 4}, {0, 1, -2, 1}, {0, 2, 1, -1}, {0, 0, 0, 5}}
      E = {cmplx(-3, 0), cmplx(1, 2), cmplx(1, -2), cmplx(5, 0)}
   else
      E = {cmplx(-3, 1), cmplx(0, 2), cmplx(1, 0), cmplx(4, -1)}
      T = {{E[1], 1, cmplx(0, 2), 4}, {0, E[2], -2, 1}, {0, 0, E[3], -1},
           {0, 0, 0, E[4]}}
   end
   local P = {3, 1, 4, 2}
   return function(i, j) return T[P[i]][P[j]] end, E
end

describe("geev", function()
   -- w and the eigenvectors V as complex128 arrays, as the reference
   -- describes the results for float64
   local function complexOf(wr, wi, V)
      local w, C = numlu.zeros(#wr, {dtype = "complex128"}),
         V:astype("complex128")
      for k = 1, #wr do
         w[k] = cmplx(wr[k], wi[k])
         if wi[k] > 0 then
            C(":", k):imag():assign(V(":", k + 1))
            C(":", k + 1):assign(C(":", k):conj())
         elseif wi[k] < 0 then
            assert.equals(-wi[k], wi[k - 1])
            assert.equals(wr[k], wr[k - 1])
         end
      end
      return w, C
   end

   local function checkValues(E, w)
      assert.equals(#E, #w)
      for _, e in ipairs(E) do
         assert.equals(1, (w - e):abs():lt(1e-12):count())
      end
   end

   it("gives the eigenvalues and both kinds of eigenvectors", function()
      for _, dtype in ipairs(BOTH) do
         local a, E = spectrum(dtype)
         local full = block(4, 4, dtype, a):astype("complex128")
         local A, W = block(4, 4, dtype, a)
         local w, VL, VR, info
         if dtype == "float64" then
            local wr, wi
            wr, wi, VL, VR, info = lapack.geev(A, {jobvl = "V", jobvr = "V"})
            for _, B in ipairs{wr, wi, VL, VR} do
               assert.equals("float64", B.dtype)
            end
            w, VR = complexOf(wr, wi, VR)
            VL = select(2, complexOf(wr, wi, VL))
         else
            w, VL, VR, info = lapack.geev(A, {jobvl = "V", jobvr = "V"})
         end
         assert.equals(0, info)
         assert.equals("integer", math.type(info))
         checkValues(E, w)
         near(scaled(VR, w), product(full, VR))
         near(scaled(VL, w:conj()), product(full, VL, "C"))
         near(numlu.ones(4), (VR:abs() ^ 2):sum(1))
         near(numlu.ones(4), (VL:abs() ^ 2):sum(1))
         bordered(W, A)
      end
   end)

   it("keeps the places of what is not asked for", function()
      for _, dtype in ipairs(BOTH) do
         local a, E = spectrum(dtype)
         local first = dtype == "float64" and 2 or 1
         for _, opts in ipairs{{}, {jobvl = "V"}, {jobvr = "V"},
                               {jobvl = "N", jobvr = "N"},
                               {jobvl = "V", jobvr = "N"}} do
            local A = block(4, 4, dtype, a)
            local r = table.pack(lapack.geev(A, next(opts) and opts or nil))
            assert.equals(first + 3, r.n)
            assert.equals(0, r[r.n])
            checkValues(E, first == 1 and r[1]
                           or complexOf(r[1], r[2], numlu.eye(4)))
            for k, job in ipairs{"jobvl", "jobvr"} do
               if opts[job] == "V" then
                  assert.same({4, 4}, r[first + k].shape)
               else
                  assert.is_nil(r[first + k])
               end
            end
         end
      end
   end)

   it("returns nil and a message for NaN and infinity", function()
      for _, c in ipairs{{nan, "NaN"}, {inf, "Inf"}, {-inf, "-Inf"}} do
         for _, dtype in ipairs(BOTH) do
            local A = numlu.ones(3, 3, {dtype = dtype})
            A:set(2, 3, c[1])
            A:set(3, 3, nan)
            local before = A:copy()
            for _, opts in ipairs{{}, {jobvl = "V", jobvr = "V"}} do
               local r = table.pack(lapack.geev(A, opts))
               assert.same({nil, "input contains " .. c[2] .. " at (2, 3)",
                            n = 2}, r)
            end
            assert.is_true(numlu.equal(before, A, {equal_nan = true}))
         end
         -- in the imaginary part alone
         local Z = numlu.ones(2, 2, {dtype = "complex128"})
         Z:set(2, 1, cmplx(0, c[1]))
         local w, msg = lapack.geev(Z)
         assert.is_nil(w)
         assert.equals("input contains " .. c[2] .. " at (2, 1)", msg)
      end
   end)

   it("looks at the elements of the matrix only", function()
      local W = numlu.full(4, 4, nan)
      W({2, 3}, {2, 3}):assign(numlu.array{{2, 0}, {0, 3}})
      local wr, _, _, _, info = lapack.geev(W({2, 3}, {2, 3}))
      assert.equals(0, info)
      assert.array_equal(numlu.array{2, 3}, wr)
      assert.equals(12, W:isnan():count())
   end)
end)

describe("syevd and heevd", function()
   -- Q diag(-1, 2, 5) Q^H with columns of Q of length 3
   local EIG = numlu.array{-9, 18, 45}
   local function symmetric(dtype)
      local i = dtype == "complex128" and cmplx(0, 1) or 1
      local Q = {{1, 2, 2}, {2 * i, 1 * i, -2 * i}, {2, -2, 1}}
      return function(r, c)
         local sum = 0
         for k, e in ipairs{-1, 2, 5} do
            sum = sum + e * Q[r][k] * conj(Q[c][k])
         end
         return sum
      end
   end

   it("use one triangle", function()
      for name, dtype in pairs{syevd = "float64", heevd = "complex128"} do
         local a = symmetric(dtype)
         for _, opts in ipairs{{uplo = "U"}, {uplo = "L"}, {}, {jobz = "N"},
                               {jobz = "V"}, {uplo = "L", jobz = "V"}} do
            local lower = opts.uplo == "L"
            local function inside(r, c)
               return lower and r >= c or not lower and r <= c
            end
            local A, W = block(3, 3, dtype, function(r, c)
               return inside(r, c) and a(r, c) or nan
            end)
            local r = table.pack(lapack[name](A, next(opts) and opts or nil))
            assert.equals(2, r.n)
            assert.equals("float64", r[1].dtype)
            near(EIG, r[1])
            assert.equals(0, r[2])
            assert.equals("integer", math.type(r[2]))
            if opts.jobz == "V" then
               local full = block(3, 3, dtype, a)
               near(scaled(A, r[1]), product(full, A))
               near(numlu.eye(3, {dtype = dtype}), product(A, A, "C"))
            else
               assert.equals(3, A:isnan():count())
            end
            bordered(W, A)
         end
      end
   end)

   it("do not look for NaN", function()
      for name, dtype in pairs{syevd = "float64", heevd = "complex128"} do
         for _, n in ipairs{2, 50} do
            local A = numlu.ones(n, n, {dtype = dtype})
            A:set(1, 2, nan)
            local w, info = lapack[name](A)
            assert.is_true(info > 0 or w:isnan():any())
         end
      end
   end)
end)

describe("lange", function()
   it("gives the four norms", function()
      local A = numlu.full(4, 5, 99)
      A({2, 3}, {2, 4}):assign(numlu.array{{1, -8, 2}, {-2, 4, 0}})
      local want = {M = 8.0, ["1"] = 12.0, I = 11.0, F = math.sqrt(89)}
      for norm, v in pairs(want) do
         local r = lapack.lange(A({2, 3}, {2, 4}), norm)
         assert.equals("float", math.type(r))
         assert.is_true(math.abs(r - v) < 1e-14)
      end
      -- the magnitudes of complex elements, not |re| + |im|
      local Z = numlu.array{{cmplx(3, 4), cmplx(0, -1)}}
      for norm, v in pairs{M = 5.0, ["1"] = 5.0, I = 6.0,
                           F = math.sqrt(26)} do
         assert.is_true(math.abs(lapack.lange(Z, norm) - v) < 1e-14)
      end
   end)

   it("follows NaN and infinity", function()
      for _, norm in ipairs{"M", "1", "I", "F"} do
         local r = lapack.lange(numlu.array{{1, 2}, {nan, 4}}, norm)
         assert.is_true(r ~= r)
         assert.equals(inf, lapack.lange(numlu.array{{1, -inf}}, norm))
      end
   end)

   it("names a wrong norm", function()
      local A = numlu.ones(2, 2)
      for got, norm in pairs{["'O'"] = "O", ["'m'"] = "m", ["''"] = "",
                             ["'1I'"] = "1I", ["'M\\0'"] = "M\0",
                             ["a number"] = 1, ["a Boolean"] = true} do
         usage("numlu.lapack.lange: argument 2 (norm) must be 'M', '1', 'I' "
                  .. "or 'F', got " .. got, lapack.lange, A, norm)
      end
      usage("numlu.lapack.lange: argument 2 (norm) must be 'M', '1', 'I' or "
               .. "'F', got no value", lapack.lange, A)
      usage("numlu.lapack.lange: takes only the matrix and the norm",
            lapack.lange, A, "M", {})
   end)
end)

it("empty matrices and no right-hand sides", function()
   for _, dtype in ipairs(BOTH) do
      local o = {dtype = dtype}
      local E, none = numlu.zeros(0, 0, o), numlu.zeros(0, 2, o)
      local ipiv, info = lapack.getrf(E)
      assert.equals(0, info)
      assert.same({0}, ipiv.shape)
      assert.equals("int64", ipiv.dtype)
      assert.equals(0, lapack.getrs(E, ipiv, none))
      assert.equals(0, lapack.getri(E, ipiv))
      assert.equals(0, select(2, lapack.gesv(E, numlu.zeros(0, o))))
      assert.equals(0, lapack.potrf(E))
      assert.equals(0, lapack.potrs(E, none))
      assert.equals(0, lapack.trtrs(E, none))
      local eigh = dtype == "float64" and lapack.syevd or lapack.heevd
      local r = table.pack(lapack.geev(E, {jobvl = "V", jobvr = "V"}))
      assert.equals(0, r[r.n])
      assert.same({0}, r[1].shape)
      assert.same({0, 0}, r[r.n - 1].shape)
      r = table.pack(eigh(E, {jobz = "V"}))
      assert.same({0}, r[1].shape)
      assert.equals(0, r[2])
      for _, shape in ipairs{{0, 3}, {3, 0}} do
         ipiv, info = lapack.getrf(numlu.zeros(shape, o))
         assert.equals(0, #ipiv)
         assert.equals(0, info)
         for _, norm in ipairs{"M", "1", "I", "F"} do
            assert.equals(0.0, lapack.lange(numlu.zeros(shape, o), norm))
         end
      end
      -- without a right-hand side gesv is getrf
      local A = numlu.array({{1, 2}, {4, 4}}, o)
      ipiv, info = lapack.gesv(A, numlu.zeros(2, 0, o))
      assert.equals(0, info)
      assert.equals(2, ipiv[1])
      near(numlu.array({{4, 4}, {0.25, 1}}, o), A)
   end
end)

-- Every routine with arguments that fit, for the rules they share: {name,
-- form, written}; the forms are A a matrix, B right-hand sides, p pivots;
-- dtype if there is only one, and the routine for the other
local ROUTINES = {
   {"gesv", {"A", "A", true}, {"B", "B", true}},
   {"getrf", {"A", "A", true}},
   {"getrs", {"A", "A"}, {"ipiv", "p"}, {"B", "B", true}},
   {"getri", {"A", "A", true}, {"ipiv", "p"}},
   {"potrf", {"A", "A", true}},
   {"potrs", {"A", "A"}, {"B", "B", true}},
   {"trtrs", {"A", "A"}, {"B", "B", true}},
   {"lange", {"A", "A"}},
   {"geev", {"A", "A", true}},
   {"syevd", {"A", "A", true}, dtype = "float64", other = "heevd"},
   {"heevd", {"A", "A", true}, dtype = "complex128", other = "syevd"},
}

local function arguments(R, dtype)
   local args = {}
   dtype = R.dtype or dtype
   for k = 2, #R do
      local form = R[k][2]
      args[k - 1] = form == "A" and numlu.eye(2, {dtype = dtype})
         or form == "B" and numlu.ones(2, 2, {dtype = dtype})
         or numlu.array({1, 2}, {dtype = "int64"})
   end
   if R[1] == "lange" then
      args[2] = "1"
   end
   return args
end

describe("every routine", function()
   it("is a function of numlu.lapack, and there is no other", function()
      local names, want = {}, {}
      for name, f in pairs(lapack) do
         assert.is_function(f)
         names[#names + 1] = name
      end
      for _, R in ipairs(ROUTINES) do
         want[#want + 1] = R[1]
      end
      table.sort(names)
      table.sort(want)
      assert.same(want, names)
      assert.equals(numlu.lapack, lapack)
   end)

   it("takes float64 and complex128", function()
      for _, R in ipairs(ROUTINES) do
         local f, fname = lapack[R[1]], "numlu.lapack." .. R[1]
         for _, dtype in ipairs(ALL) do
            for k = 1, #R - 1 do
               local args = arguments(R, "float64")
               local name, form, written = table.unpack(R[k + 1], 1, 3)
               local good = args[k]
               args[k] = numlu.ones(good.shape, {dtype = dtype})
               if form == "p" then
                  if dtype == "int64" then
                     f(table.unpack(args))
                  else
                     usage(("%s: argument %d (ipiv) has dtype %s; pivots are "
                               .. "an int64 array, as numlu.lapack.getrf "
                               .. "returns it"):format(fname, k, dtype),
                           f, table.unpack(args))
                  end
               elseif dtype ~= "float64" and dtype ~= "complex128" then
                  usage(("%s: argument %d (%s) has dtype %s; the routine "
                            .. "computes in float64 and complex128, and "
                            .. "nothing is converted: %s%s:astype(\"%s\")%s")
                           :format(fname, k, name, dtype,
                                   written and "pass T = " or "use ", name,
                                   dtype == "complex64" and "complex128"
                                      or "float64",
                                   written and ", which then takes the "
                                      .. "result" or ""),
                        f, table.unpack(args))
               elseif R.dtype and dtype ~= R.dtype then
                  usage(("%s: argument 1 (A) is %s; this routine is for %s, "
                            .. "use numlu.lapack.%s"):format(fname, dtype,
                                                            R.dtype, R.other),
                        f, table.unpack(args))
               elseif k > 1 and dtype == "complex128" then
                  usage(("%s: argument %d (%s) must be float64 like argument "
                            .. "1 (A), got complex128"):format(fname, k, name),
                        f, table.unpack(args))
               end
            end
         end
         f(table.unpack(arguments(R, "complex128")))
      end
   end)

   it("names an argument with another number of axes", function()
      for _, R in ipairs(ROUTINES) do
         for k = 1, #R - 1 do
            local name, form = R[k + 1][1], R[k + 1][2]
            local args = arguments(R, "float64")
            local text = ("numlu.lapack.%s: argument %d (%s): it must have "
                             .. "%s, got shape "):format(
                                R[1], k, name, form == "A" and "2 axes"
                                   or form == "B" and "1 or 2 axes"
                                   or "1 axis")
            local good = args[k]
            args[k] = good:reshape(1, 1, #good)
            usage(text .. "1x1x" .. #good, lapack[R[1]], table.unpack(args))
            if form == "A" then
               args[k] = numlu.ones(4, {dtype = args[k].dtype})
               usage(text .. "4; A:expand(2) is a matrix with one column, "
                        .. "A:expand(1) one with one row", lapack[R[1]],
                     table.unpack(args))
            elseif form == "p" then
               args[k] = good:reshape(2, 1)
               usage(text .. "2x1", lapack[R[1]], table.unpack(args))
            end
         end
      end
   end)

   it("names lengths that do not fit", function()
      local b3 = numlu.ones(3)
      for _, R in ipairs(ROUTINES) do
         local f, fname = lapack[R[1]], "numlu.lapack." .. R[1]
         local args = arguments(R, "float64")
         args[1] = numlu.ones(2, 3, {dtype = args[1].dtype})
         if R[1] == "getrf" or R[1] == "lange" then
            f(table.unpack(args))
         else
            usage(fname .. ": argument 1 (A) must be square, got shape 2x3",
                  f, table.unpack(args))
         end
         for k = 2, #R - 1 do
            args = arguments(R, "float64")
            local text = ("%s: A (2x2) needs 2 %%s in argument %d (%s), got 3")
               :format(fname, k, R[k + 1][1])
            if R[k + 1][2] == "p" then
               args[k] = numlu.array({1, 2, 3}, {dtype = "int64"})
               usage(text:format("pivots"), f, table.unpack(args))
            else
               args[k] = b3
               usage(text:format("elements"), f, table.unpack(args))
               args[k] = b3:expand(2)
               usage(text:format("rows"), f, table.unpack(args))
            end
         end
      end
   end)

   it("names an array that does not lie in memory as LAPACK needs it",
      function()
         local apart = "the elements of a column are not next to each other "
            .. "in memory"
         for _, R in ipairs(ROUTINES) do
            for k = 1, #R - 1 do
               local name, form, written = table.unpack(R[k + 1], 1, 3)
               local args = arguments(R, "float64")
               local good, o = args[k], {dtype = args[1].dtype}
               local views = form == "p"
                  and {{numlu.array({2, 1}, {dtype = "int64"}):flip(), apart}}
                  or {{numlu.ones(4, 2, o)({1, 4, 2}, ":"), apart},
                      {numlu.ones(2, 2, o):flip(2),
                       "its columns are in reverse order in memory"},
                      {numlu.eye(2, o):transpose(), apart, true}}
               if form == "B" then
                  views[#views + 1] = {numlu.ones(3, 2)(2, ":"), apart}
               end
               for _, v in ipairs(views) do
                  local hint = "use " .. name .. ":copy()"
                  if written then
                     hint = ("compute into a copy, T = %s:copy(), and write "
                                .. "it back with %s:assign(T)"):format(name,
                                                                      name)
                  elseif v[3] and R[1] == "trtrs" then
                     hint = "for a transposed view pass the matrix itself "
                        .. "with the other uplo and {trans = \"T\"}, or use "
                        .. "A:copy()"
                  end
                  args[k] = v[1]
                  usage(("numlu.lapack.%s: argument %d (%s): %s; %s"):format(
                           R[1], k, name, v[2], hint), lapack[R[1]],
                        table.unpack(args))
                  -- and the hint helps
                  args[k] = v[1]:copy()
                  lapack[R[1]](table.unpack(args))
               end
               args[k] = good
            end
         end
      end)

   it("writes only arrays that are writable and their own", function()
      for _, R in ipairs(ROUTINES) do
         local f, fname = lapack[R[1]], "numlu.lapack." .. R[1]
         for k = 1, #R - 1 do
            local args = arguments(R, "float64")
            local name, _, written = table.unpack(R[k + 1], 1, 3)
            args[k] = args[k]:readonly()
            if written then
               usage(("%s: argument %d (%s) is read-only; %s:copy() gives an "
                         .. "array that can be written"):format(fname, k,
                                                                name, name),
                     f, table.unpack(args))
            else
               f(table.unpack(args))            -- may be read
            end
         end
         local last = #R - 1
         if R[last + 1][2] == "B" then
            -- blocks of one matrix: they share the column 2, then none
            local M = numlu.zeros(2, 4)
            M({1, 2}, {1, 2}):assign(numlu.eye(2))
            local args = arguments(R, "float64")
            args[1] = M(":", {1, 2})
            args[last] = M(":", {2, 3})
            usage(R[1] == "gesv"
                     and fname .. ": arguments 1 (A) and 2 (B) are both "
                     .. "written and share memory; pass T = B:copy(), which "
                     .. "then takes the result"
                     or ("%s: argument %d (B) is written and shares memory "
                            .. "with argument 1 (A); use A:copy()")
                        :format(fname, last),
                  f, table.unpack(args))
            args[last] = M(":", {3, 4})
            f(table.unpack(args))
            args[last] = M(":", 3)
            f(table.unpack(args))
         end
      end
   end)

   it("takes only arrays, not released ones", function()
      for _, R in ipairs(ROUTINES) do
         for k = 1, #R - 1 do
            local args = arguments(R, "float64")
            args[k]:free()
            usage(("numlu.lapack.%s: argument #%d is an array that has been "
                      .. "released (A:free(), <close> or its finalizer)")
                     :format(R[1], k), lapack[R[1]], table.unpack(args))
            args[k] = 2                         -- n, as in Fortran 77
            usage(("bad argument #%d to '?' (numlu.array expected, got "
                      .. "number)"):format(k), lapack[R[1]],
                  table.unpack(args))
         end
      end
   end)

   it("refuses a further argument or an unknown option", function()
      local only = {gesv = "the matrix and the right-hand sides",
                    getrf = "the matrix",
                    getri = "the factors and the pivots"}
      local allowed = {getrs = "trans", potrf = "uplo", potrs = "uplo",
                       trtrs = "uplo, trans, diag", geev = "jobvl, jobvr",
                       syevd = "jobz, uplo", heevd = "jobz, uplo"}
      for _, R in ipairs(ROUTINES) do
         local args = arguments(R, "float64")
         args[#R] = {lower = true}
         if only[R[1]] then
            usage(("numlu.lapack.%s: takes only %s"):format(R[1], only[R[1]]),
                  lapack[R[1]], table.unpack(args))
         elseif allowed[R[1]] then
            usage(("numlu.lapack.%s: unknown option 'lower' (allowed: %s)")
                     :format(R[1], allowed[R[1]]), lapack[R[1]],
                  table.unpack(args))
         end
      end
   end)
end)

it("the letters of the options are capitals", function()
   local A, b, p = numlu.eye(2), numlu.ones(2), numlu.array({1, 2},
                                                           {dtype = "int64"})
   usage("numlu.lapack.getrs: option 'trans' must be 'N', 'T' or 'C', got 't'",
         lapack.getrs, A, p, b, {trans = "t"})
   usage("numlu.lapack.potrf: option 'uplo' must be 'U' or 'L', got 'l'",
         lapack.potrf, A, {uplo = "l"})
   usage("numlu.lapack.potrs: option 'uplo' must be 'U' or 'L', got 'N'",
         lapack.potrs, A, b, {uplo = "N"})
   usage("numlu.lapack.trtrs: option 'diag' must be 'N' or 'U', got 'L'",
         lapack.trtrs, A, b, {diag = "L"})
   usage("numlu.lapack.syevd: option 'jobz' must be 'N' or 'V', got 'v'",
         lapack.syevd, A, {jobz = "v"})
   usage("numlu.lapack.geev: option 'jobvl' must be 'N' or 'V', got 'L'",
         lapack.geev, A, {jobvl = "L"})
   usage("numlu.lapack.geev: unknown option 'check_finite' (allowed: jobvl, "
            .. "jobvr)", lapack.geev, A, {check_finite = false})
end)

it("names of Fortran lead to the routine", function()
   for _, c in ipairs{{"dgesv", "gesv"}, {"zpotrf", "potrf"},
                      {"dlange", "lange"}, {"dtrtrs", "trtrs"},
                      {"dgeev", "geev"}, {"dsyevd", "syevd"},
                      {"zheevd", "heevd"}} do
      usage(("numlu.lapack.%s does not exist; did you mean numlu.lapack.%s?")
               :format(c[1], c[2]),
            function() return lapack[c[1]] end)
   end
end)
