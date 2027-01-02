-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- norm_spec.lua - numlu.linalg: norm, cond and rank, and the functions of
-- numlu.linalg that are methods of the arrays (task linalg-norms; API
-- catalog section 10, design sections 10 and 13, #94, #104, #116, #141,
-- #149, #151, #301): every norm against its definition for every dtype,
-- shape and layout; matrices whose condition number and rank are known; the
-- limit of rank; empty arrays; {overwrite = true}, NaN and infinity with and
-- without {check_finite = false}; every message; against reference data
-- (test/data/linalg). References and failed allocations are in
-- process/elem_spec.lua, arrays whose elements share memory in
-- process/capi_foreign_spec.lua.

require "nlspec"
local npy = require "npy"
local numlu = require "numlu"
require "numlu.testing"

local linalg = require "numlu.linalg"
local matmul, norm, cond, rank = linalg.matmul, linalg.norm, linalg.cond,
   linalg.rank
local cmplx = numlu.complex.cmplx
local nan, inf = numlu.nan, math.huge
local eps = 2.0 ^ -52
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
   local p = msg:match("^[^\n]-norm_spec%.lua:%d+: ")
   assert.is_not_nil(p, msg)
   msg = msg:sub(#p + 1):gsub("^(bad argument #%d to )'[^']*'", "%1'?'")
   assert.equals(text, msg)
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

-- f(A, ...) leaves A as it is and returns one number, which is the result
local function number(f, A, ...)
   local before = A:copy()
   local r = table.pack(f(A, ...))
   assert.equals(1, r.n)
   assert.array_equal(before, A)
   assert.equals(f == rank and "integer" or "float", math.type(r[1]))
   return r[1]
end

-- got is want up to a few digits; exactly if want is 0 or infinite
local function close(want, got, tol)
   if want == 0 or want == inf then
      assert.equals(want, got)
   else
      assert.is_true(math.abs(got - want) <= (tol or 1e-13) * want,
                     ("%.17g instead of %.17g"):format(got, want))
   end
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

-- n elements with the values f(k) as a vector of every kind
local VECTORS = {
   whole = function(n, dtype) return filler({n}, dtype) end,
   part = function(n, dtype) return filler({n + 2}, dtype)({2, n + 1}) end,
   row = function(n, dtype) return filler({3, n}, dtype)(2, ":") end,
   reversed = function(n, dtype) return filler({n}, dtype):flip() end,
   step = function(n, dtype)
      return filler({3 * n}, dtype)({1, 3 * n, 3}):flip()
   end,
}
local VECTOR_KINDS = {"whole", "part", "row", "reversed", "step"}

local function vector(kind, n, dtype, f)
   local x = VECTORS[kind](n, dtype)
   for k = 1, n do
      x[k] = f(k)
   end
   return x
end

-- Elements without any symmetry; the largest one of a matrix is negative
local function some(dtype, m)
   return function(i, j)
      j = j or 1
      if dtype == "bool" then
         return (i * i + j) % 3 ~= 1
      end
      local v = (i * i + 3 * j) % 5 - 2 - (j == i % m + 1 and 9 or 0)
      return dtype == "complex128" and cmplx(v, (i + 2 * j) % 4 - 1) or v
   end
end

local SHAPES = {{1, 1}, {4, 4}, {5, 5}, {6, 3}, {3, 6}, {4, 1}, {1, 4},
                {5, 4}, {4, 5}}

-- The magnitude of an element as a float
local function size(v)
   if type(v) == "boolean" then
      return v and 1.0 or 0.0
   end
   return type(v) == "number" and math.abs(v) + 0.0
      or math.sqrt(v:real() ^ 2 + v:imag() ^ 2)
end

-- By definition: the largest sum of a column and of a row, the root of the
-- sum of squares, the sum and the largest of all elements
local function defined(A)
   local m, n = A.shape[1], A.shape[2] or 1
   local rows, columns, squares, sum, most = {}, {}, 0.0, 0.0, 0.0
   for k = 1, #A do
      local i, j, a = (k - 1) % m + 1, (k - 1) // m + 1, size(A[k])
      rows[i], columns[j] = (rows[i] or 0.0) + a, (columns[j] or 0.0) + a
      squares, sum, most = squares + a * a, sum + a, math.max(most, a)
   end
   assert.equals(n, #columns)
   return math.max(table.unpack(columns)), math.max(table.unpack(rows)),
      math.sqrt(squares), sum, most
end

describe("norm", function()
   it("of a vector is the 1-, 2- or maximum norm", function()
      for _, dtype in ipairs(COMPUTING) do
         -- real numbers are exact, but for the root
         local tol = dtype ~= "complex128" and 0 or nil
         for _, kind in ipairs(VECTOR_KINDS) do
            for _, n in ipairs{1, 2, 3, 7, 40} do
               local x = vector(kind, n, dtype, some(dtype, 5))
               local _, _, two, one, most = defined(x)
               close(one, number(norm, x, 1), tol)
               close(one, number(norm, x, 1.0), tol)
               close(two, number(norm, x))
               close(two, number(norm, x, 2))
               close(two, number(norm, x, 2.0))
               close(most, number(norm, x, inf), tol)
            end
         end
      end
      -- the magnitudes, not |re| + |im| as in BLAS (#151)
      local z = numlu.array{cmplx(3, 4), cmplx(-5, 12)}
      assert.equals(18.0, norm(z, 1))
      assert.equals(13.0, norm(z, inf))
      close(math.sqrt(194), norm(z))
   end)

   it("of a matrix is the largest sum of a column or row, or Frobenius's",
      function()
         local function check(A, tol)
            local one, all, fro = defined(A)
            close(one, number(norm, A, 1), tol)
            close(all, number(norm, A, inf), tol)
            close(fro, number(norm, A))
            -- the same bits for every layout (#301)
            assert.equals(norm(A:ravel()), number(norm, A, "fro"))
         end
         for _, dtype in ipairs(COMPUTING) do
            local tol = dtype ~= "complex128" and 0 or nil
            for _, n in ipairs(SHAPES) do
               for _, kind in ipairs(MATRIX_KINDS) do
                  check(matrix(kind, n[1], n[2], dtype, some(dtype, n[1])),
                        tol)
               end
            end
            check(matrix("whole", 90, 70, dtype, some(dtype, 90)), tol)
         end
         local A = numlu.array{{1, -2}, {3, 4}}
         assert.equals(6.0, norm(A, 1))
         assert.equals(7.0, norm(A, inf))
         close(math.sqrt(30), norm(A))
         for n = 1, 20 do                       -- not rounded in every column
            assert.equals(n + 0.0, norm(numlu.ones(n, n)))
         end
      end)

   it("with ord = 2 is the largest singular value of a matrix", function()
      for _, dtype in ipairs(COMPUTING) do
         for _, n in ipairs(SHAPES) do
            for _, kind in ipairs(MATRIX_KINDS) do
               local A = matrix(kind, n[1], n[2], dtype, some(dtype, n[1]))
               -- the root of the largest eigenvalue of A^H A
               local F = A:astype(dtype == "complex128" and dtype
                                     or "float64")
               local w = linalg.eigh(matmul(F:adjoint(), F))
               close(math.sqrt(w[#w]), number(norm, A, 2), 1e-12)
               assert.equals(norm(A, 2), norm(A, 2.0))
            end
         end
         for _, n in ipairs{{150, 150}, {170, 70}, {70, 170}} do
            local A = matrix("whole", n[1], n[2], dtype, some(dtype, n[1]))
            close(linalg.svd(A, {vectors = false})[1], number(norm, A, 2))
         end
      end
      -- x y^H stretches y by |x| |y|
      local x = numlu.array{cmplx(1, 2), cmplx(0, -3), 4}
      local y = numlu.array{cmplx(2, 1), cmplx(-1, 1)}
      close(norm(x) * norm(y), norm(linalg.outer(x, y:conj()), 2))
      -- a vector as a matrix with one column or row
      close(norm(x), norm(x:expand(2), 2))
      close(norm(x), norm(x:expand(1), 2))
   end)

   it("does not overflow or underflow on the way", function()
      for _, v in ipairs{1e200, 1e-200} do
         close(5 * v, norm(numlu.array{3 * v, 4 * v}))
         close(5 * v, norm(numlu.array{{3 * v, 0}, {0, 4 * v}}))
         close(5 * v, norm(numlu.array{cmplx(3 * v, 4 * v)}, 1))
         close(4 * v, norm(numlu.array{{3 * v, 0}, {0, 4 * v}}, 2))
      end
   end)

   it("is 0 for an empty array and for zeros (#149)", function()
      for _, dtype in ipairs(COMPUTING) do
         local o = {dtype = dtype}
         for _, n in ipairs{0, 3} do
            for _, ord in ipairs{1, 2, inf} do
               returns({0.0}, norm(numlu.zeros(n, o), ord))
            end
            returns({0.0}, norm(numlu.zeros(n, o)))
         end
         for _, n in ipairs{{0, 0}, {0, 3}, {3, 0}, {2, 3}} do
            for _, ord in ipairs{1, 2, inf, "fro"} do
               returns({0.0}, norm(numlu.zeros(n, o), ord))
               returns({0.0}, norm(numlu.zeros(n, o), ord,
                                   {overwrite = true, check_finite = false}))
            end
            returns({0.0}, norm(numlu.zeros(n, o)))
         end
      end
   end)

   it("passes NaN and infinity on, but for ord = 2 of a matrix (#116)",
      function()
         local function check(f, n, ords)
            for _, ord in ipairs(ords) do
               for _, dtype in ipairs(BOTH) do
                  local A = f(n, dtype)
                  for k = 1, #A do
                     for _, v in ipairs{inf, -inf, nan} do
                        A[k] = v
                        local r = norm(A, ord)
                        assert.equals(v == v and inf or nil, r == r and r
                                                                or nil)
                        assert.equals("float", math.type(r))
                        if dtype == "complex128" then
                           A[k] = cmplx(1, v)
                           r = norm(A, ord)
                           assert.equals(v == v and inf or nil, r == r and r
                                                                   or nil)
                        end
                        if #A > 1 then          -- NaN wins
                           A[k], A[k % #A + 1] = inf, nan
                           r = norm(A, ord)
                           assert.is_true(r ~= r)
                           A[k % #A + 1] = 1
                        end
                     end
                     A[k] = 1
                  end
               end
            end
         end
         for _, n in ipairs{1, 2, 9, 40} do
            check(function(_, dtype)
               return numlu.ones(n, {dtype = dtype})
            end, n, {1, 2, inf})
         end
         for _, n in ipairs{{1, 1}, {1, 5}, {5, 1}, {3, 4}, {17, 9}} do
            check(function(shape, dtype)
               return numlu.ones(shape, {dtype = dtype})
            end, n, {1, inf, "fro"})
         end
      end)

   it("knows its orders", function()
      local p = "numlu.linalg.norm: "
      local x, A = numlu.ones(3), numlu.ones(2, 3)
      for text, ord in pairs{["3"] = 3, ["0"] = 0, ["-1"] = -1, ["1.5"] = 1.5,
                             ["-inf"] = -inf, ["nan"] = nan,
                             ["\"inf\""] = "inf", ["\"nuc\""] = "nuc",
                             ["\"2\""] = "2", ["\"\""] = "",
                             ["\"fro\\0\""] = "fro\0"} do
         usage(p .. "ord must be 1, 2 or math.huge for a vector, got " .. text,
               norm, x, ord)
         usage(p .. "ord must be 1, 2, math.huge or \"fro\" for a matrix, got "
                  .. text, norm, A, ord)
      end
      usage(p .. "ord must be 1, 2 or math.huge for a vector, got \"fro\"",
            norm, x, "fro")
      for _, v in ipairs{true, A} do
         usage(("bad argument #2 to '?' (ord or options table expected, got "
                   .. "%s)"):format(v == true and "boolean" or "numlu.array"),
               norm, x, v)
      end
   end)

   it("takes a vector or a matrix", function()
      usage("numlu.linalg.norm: A has shape 2x1x3; a norm is that of a vector "
               .. "or a matrix, and A:ravel():norm() that of all elements",
            norm, numlu.ones(2, 1, 3))
      close(math.sqrt(6), numlu.ones(2, 1, 3):ravel():norm())
   end)

   it("takes its options with and without ord", function()
      local A = numlu.ones(2, 2)
      for _, o in ipairs{{}, {check_finite = true}, {check_finite = false},
                         {overwrite = true}} do
         returns({2.0}, norm(A, o))
         returns({2.0}, norm(A, nil, o))
         returns({2.0}, norm(A, "fro", o))
         returns({2.0}, norm(A, 1, o))
         close(2.0, norm(A:copy(), 2, o))
      end
      returns({2.0}, norm(A, nil, nil))
      returns({2.0}, norm(A, {}, nil))
      usage("bad argument #3 to '?' (nothing follows the options table)",
            norm, A, {}, 1)
      usage("bad argument #3 to '?' (options table expected, got number)",
            norm, A, 1, 1)
      for _, args in ipairs{{A, {axis = 1}}, {A, 1, {axis = 1}},
                            {numlu.ones(2), {axis = 1}}} do
         usage("numlu.linalg.norm: unknown option 'axis' (allowed: "
                  .. "check_finite, overwrite)", norm, table.unpack(args))
      end
   end)
end)

-- An m x n matrix with the diagonal d
local function diagonal(m, n, d, dtype)
   local A = numlu.zeros(m, n, {dtype = dtype})
   for k, v in ipairs(d) do
      A:set(k, k, v)
   end
   return A
end

describe("cond", function()
   it("is the largest singular value divided by the smallest", function()
      for _, dtype in ipairs{"int64", "float64", "complex128"} do
         for _, n in ipairs{{3, 3}, {5, 3}, {3, 5}} do
            close(4.0, number(cond, diagonal(n[1], n[2], {-2, 8, 4}, dtype)))
         end
      end
      for _, dtype in ipairs(COMPUTING) do
         for _, n in ipairs(SHAPES) do
            for _, kind in ipairs(MATRIX_KINDS) do
               local A = matrix(kind, n[1], n[2], dtype, some(dtype, n[1]))
               local s = linalg.svd(A, {vectors = false})
               local c = number(cond, A)
               if s[#s] > 1e-10 then
                  close(s[1] / s[#s], c, 1e-11)
               else
                  assert.is_true(c > 1e13)
               end
            end
         end
         close(1.0, number(cond, numlu.eye(4, {dtype = dtype})))
         close(1.0, number(cond, numlu.ones(1, 5, {dtype = dtype})))
      end
      local A = matrix("whole", 90, 90, "float64", some("float64", 90))
      close(norm(A, 2) * norm(linalg.inv(A), 2), number(cond, A), 1e-9)
   end)

   it("is infinite for a matrix of zeros and large for a singular one",
      function()
         for _, dtype in ipairs(COMPUTING) do
            for _, n in ipairs{{1, 1}, {3, 3}, {4, 2}, {2, 4}} do
               returns({inf}, cond(numlu.zeros(n, {dtype = dtype})))
            end
            assert.is_true(cond(numlu.ones(3, 3, {dtype = dtype})) > 1e15)
         end
         returns({inf}, cond(numlu.array{{1, 0}, {0, 0}}))
      end)
end)

describe("rank", function()
   it("counts the singular values that are not close to 0", function()
      for _, dtype in ipairs{"int64", "float64", "complex128"} do
         for _, kind in ipairs(MATRIX_KINDS) do
            for _, n in ipairs{{4, 4}, {7, 5}, {5, 7}, {1, 3}, {60, 40}} do
               local least = math.min(n[1], n[2])
               for _, r in ipairs{0, 1, 2, least - 1, least} do
                  if r >= 0 and r <= least then
                     -- the sum of r products of columns and rows that do not
                     -- depend on each other
                     local P = matrix("whole", n[1], n[2], dtype,
                                      function(i, j)
                        local v = 0
                        for k = 1, r do
                           v = v + (i == k and 2 or i > k and (i + k) % 3 or 0)
                              * (j == k and 1 or j > k and (j * k) % 4 - 1
                                    or 0)
                        end
                        return dtype == "complex128" and cmplx(v, -v) or v
                     end)
                     local A = matrix(kind, n[1], n[2], dtype,
                                      function(i, j) return P(i, j) end)
                     assert.equals(r, number(rank, A))
                  end
               end
            end
         end
      end
      assert.equals(1, number(rank, numlu.full({3, 4}, true)))
      assert.equals(3, number(rank, numlu.eye(3, {dtype = "bool"})))
      assert.equals(2, number(rank, numlu.array{{1, 2, 3}, {4, 5, 6},
                                                {7, 8, 9}}))
   end)

   it("takes max(m, n) eps times the largest one as the limit", function()
      for _, v in ipairs{1, 1000, 1e-200} do
         for _, c in ipairs{{5, 2, 5}, {2, 5, 5}, {3, 3, 3}} do
            local m, n, most = table.unpack(c)
            assert.equals(1, rank(diagonal(m, n, {v, v * (most - 0.5) * eps})))
            assert.equals(2, rank(diagonal(m, n, {v, v * (most + 0.5) * eps})))
         end
      end
   end)

   it("counts those greater than tol", function()
      local A = diagonal(3, 4, {3, 1, 2})
      for tol, r in pairs{[0] = 3, [0.5] = 3, [1] = 2, [1.5] = 2, [2] = 1,
                          [3] = 0, [inf] = 0} do
         returns({r}, rank(A, {tol = tol}))
      end
      -- not a part of the largest one, as rcond is
      assert.equals(3, rank(A * 1e-30, {tol = 1e-31}))
      assert.equals(1, rank(diagonal(2, 2, {1, 0}), {tol = 0}))
      assert.equals(2, rank(diagonal(2, 2, {1, 1e-300}), {tol = 0}))
      assert.equals(0, rank(numlu.zeros(2, 2), {tol = 0}))
      for text, tol in pairs{["-1"] = -1, ["-inf"] = -inf, ["nan"] = nan} do
         usage("numlu.linalg.rank: option 'tol' must be at least 0, got "
                  .. text, rank, A, {tol = tol})
      end
   end)
end)

-- The three ways to the singular values
local function norm2(A, o)
   return norm(A, 2, o)
end
local SVD = {norm = norm2, cond = cond, rank = rank}

describe("{overwrite = true}", function()
   it("gives the same results", function()
      for _, f in pairs(SVD) do
         for _, dtype in ipairs(COMPUTING) do
            for _, kind in ipairs(MATRIX_KINDS) do
               local function good()
                  return matrix(kind, 4, 3, dtype, some(dtype, 4))
               end
               local want = f((good()))
               close(want, number(f, good():copy(), {overwrite = false}))
               close(want, number(f, good():readonly(), {overwrite = true}))
               local A, W = good()
               local before = W:copy()
               close(want, f(A, {overwrite = true}))
               if (dtype == "float64" or dtype == "complex128")
                  and (kind == "whole" or kind == "block") then
                  assert.is_false(numlu.equal(before, W))
                  A:fill(0)                     -- nothing beside A
                  if kind == "block" then
                     before({2, 5}, {2, 4}):fill(0)
                  else
                     before:fill(0)
                  end
               end
               assert.array_equal(before, W)
            end
         end
      end
   end)

   it("has no effect on the norms that need no singular values", function()
      for _, dtype in ipairs(BOTH) do
         local o = {overwrite = true}
         local A = matrix("whole", 4, 3, dtype, some(dtype, 4))
         for _, ord in ipairs{1, inf, "fro"} do
            assert.equals(norm(A, ord), number(norm, A, ord, o))
         end
         local x = A(":", 2)
         for _, ord in ipairs{1, 2, inf} do
            assert.equals(norm(x, ord), number(norm, x, ord, o))
         end
      end
   end)
end)

describe("NaN and infinity", function()
   it("are found before the singular values are computed", function()
      for _, f in pairs(SVD) do
         for _, dtype in ipairs(BOTH) do
            for text, v in pairs{NaN = nan, Inf = inf, ["-Inf"] = -inf} do
               for _, kind in ipairs(MATRIX_KINDS) do
                  local A = matrix(kind, 4, 3, dtype, some(dtype, 4))
                  A:set(3, 2, v)
                  A:set(4, 3, nan)
                  local want = {false, ("input contains %s at (3, 2)")
                                   :format(text)}
                  returns(want, f(A))
                  returns(want, f(A, {check_finite = true}))
                  returns(want, f(A, {overwrite = true}))
                  if dtype == "complex128" then
                     A:set(3, 2, cmplx(1, v))
                     returns(want, f(A))
                  end
               end
            end
         end
      end
   end)

   -- Nothing crashes, and norm and cond do not give a number
   it("are not looked for with {check_finite = false}", function()
      local o = {check_finite = false}
      for _, dtype in ipairs(BOTH) do
         for _, n in ipairs{2, 6, 50} do
            for _, v in ipairs{nan, inf, -inf} do
               local A = numlu.eye(n, {dtype = dtype}) * 9 + 1
               A:set(2, 1, v)
               for name, f in pairs(SVD) do
                  local r, msg, info = f(A, o)
                  if r == nil and info > 0 then
                     assert.equals(("the singular values did not converge "
                                       .. "(info = %d)"):format(info), msg)
                  elseif r == nil then
                     assert.equals(("%sgesdd: illegal value in argument 4 "
                                       .. "(input may contain NaN or Inf)")
                                      :format(dtype == "float64" and "d"
                                                 or "z"), msg)
                     returns({-4}, info)
                  elseif name == "rank" then
                     assert.equals("integer", math.type(r))
                  else
                     assert.is_true(r ~= r or r == inf)
                  end
               end
            end
         end
         local A = matrix("whole", 4, 3, dtype, some(dtype, 4))
         for _, f in pairs(SVD) do
            close(f(A), number(f, A, o))
         end
      end
   end)
end)

describe("norm, cond and rank", function()
   it("take a matrix with elements", function()
      for _, name in ipairs{"cond", "rank"} do
         local f, p = linalg[name], "numlu.linalg." .. name .. ": "
         usage(p .. "a 2-D array is needed, got shape 3; A:expand(2) is a "
                  .. "matrix with one column", f, numlu.ones(3))
         usage(p .. "a 2-D array is needed, got shape 2x2x2; there are no "
                  .. "stacked matrices", f, numlu.ones(2, 2, 2))
         for _, n in ipairs{{0, 0}, {0, 3}, {3, 0}} do
            usage(p .. ("A has no elements (shape %dx%d)"):format(n[1], n[2]),
                  f, numlu.ones(n))
         end
      end
   end)

   it("take an array that computes and is there", function()
      for _, name in ipairs{"norm", "cond", "rank"} do
         local f, p = linalg[name], "numlu.linalg." .. name .. ": "
         for _, dtype in ipairs(STORAGE) do
            for _, ord in ipairs(name == "norm" and {1, 2} or {false}) do
               usage(p .. ("%s is a storage type and does not compute; "
                              .. "convert with A:astype(\"%s\")")
                        :format(dtype, dtype == "complex64" and "complex128"
                                   or "float64"),
                     f, numlu.eye(2, {dtype = dtype}), ord or nil)
            end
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
      for name, list in pairs{norm = "check_finite, overwrite",
                              cond = "check_finite, overwrite",
                              rank = "check_finite, overwrite, tol"} do
         local f, p = linalg[name], "numlu.linalg." .. name .. ": "
         usage(p .. ("unknown option 'rcond' (allowed: %s)"):format(list),
               f, A, {rcond = 0})
         for option in list:gmatch "[%w_]+" do
            usage(p .. ("option '%s' must be a %s, got string")
                     :format(option, option == "tol" and "number"
                                or "boolean"), f, A, {[option] = "a"})
         end
         if name ~= "norm" then
            usage("bad argument #2 to '?' (options table expected, got "
                     .. "number)", f, A, 1)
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
         local A, s, want = data "tall", data "tall_s", data "tall_norms"
         close(want[1], norm(A, 1))
         close(want[2], norm(A, inf))
         close(want[3], norm(A, "fro"))
         close(want[3], norm(A:ravel()))
         close(want[4], norm(A:ravel(), 1))
         close(want[5], norm(A:ravel(), inf))
         close(s[1], norm(A, 2), 1e-12)
         close(s[1] / s[#s], cond(A), 1e-11)
         assert.equals(#s, rank(A))
         assert.equals(#s - 1, rank(A, {tol = s[#s] * 1.000001}))
         assert.equals(#s, rank(A, {tol = s[#s] * 0.999999}))
      end
   end)
end)

describe("the methods", function()
   local METHODS = {det = true, inv = true, matmul = true, norm = true,
                    solve = true, trace = true}

   it("are these functions of numlu.linalg and no others (#94)", function()
      local A = numlu.eye(2)
      for name, f in pairs(linalg) do
         if METHODS[name] then
            assert.equals(f, A[name])
         elseif name ~= "dot" then
            usage(("A.%s does not exist; use numlu.linalg.%s"):format(name,
                                                                      name),
                  function() return A[name] end)
         end
      end
      -- NumPy's a.dot(b) is also the product of matrices
      usage("A.dot does not exist; use A:matmul(B), for two vectors "
               .. "numlu.linalg.dot(x, y)", function() return A.dot end)
      usage("A.norn does not exist; did you mean A:norm?",
            function() return A.norn end)
   end)

   it("compute as the functions", function()
      local A, b = numlu.array{{2, 1}, {4, 4}}, numlu.array{4, 12}
      assert.array_equal(numlu.array{1, 2}, A:solve(b))
      assert.array_equal(b, A:matmul(A:solve(b)))
      assert.allclose(numlu.eye(2), A:inv():matmul(A))
      assert.equals(4.0, A:det())
      assert.equals(6.0, A:trace())
      assert.equals(8.0, A:norm(inf))
      assert.equals(16.0, b:norm(1))
      returns({false, "singular matrix: U(2,2) = 0", 2},
              numlu.ones(2, 2):solve(b))
      returns({false, "input contains NaN at (1, 1)"},
              numlu.full({2, 2}, nan):inv())
      usage("numlu.linalg.solve: A must be square, got shape 1x2; "
               .. "numlu.linalg.lstsq takes any shape",
            function() return A({1, 1}, ":"):solve(b) end)
      -- through a view and with options
      local C = A:copy()
      assert.array_equal(numlu.array{1, 2}, C:solve(b, {overwrite = true}))
      assert.equals(-4.0, A:flip(1):det())
   end)
end)
