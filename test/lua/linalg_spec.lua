-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- linalg_spec.lua - numlu.linalg: matmul, dot, vdot, outer, cross and trace
-- (task linalg-products; API catalog sections 10 and 21, design section 10,
-- #28, #93, #94, #115, #141, #149, #164, #296): against their formulas on
-- small integers, whose results are exact, for every layout of the
-- arguments; against NumPy (test/data/linalg); NaN and infinity; every
-- message. solve, lstsq and the other functions on LAPACK are in
-- solve_spec.lua, factor_spec.lua, eigen_spec.lua and norm_spec.lua, which
-- has the methods too; references and failed allocations in
-- process/elem_spec.lua, received arrays in process/received_spec.lua,
-- stride 0 in process/capi_foreign_spec.lua.

require "nlspec"
local npy = require "npy"
local numlu = require "numlu"
require "numlu.testing"

local linalg = require "numlu.linalg"
local cmplx = numlu.complex.cmplx
local nan, inf = numlu.nan, math.huge
local dataDir = debug.getinfo(1, "S").source:sub(2)
   :gsub("[^/\\]+$", "") .. "../data/linalg/"
local COMPUTING = {"bool", "int64", "float64", "complex128"}
local STORAGE = {"int8", "uint8", "int16", "uint16", "int32", "uint32",
                 "float32", "complex64"}
local NAMES = {"cross", "dot", "matmul", "outer", "trace", "vdot"}
-- the functions of solve_spec.lua, factor_spec.lua, eigen_spec.lua and
-- norm_spec.lua
local OTHERS = {"cholesky", "cond", "det", "eig", "eigh", "inv", "lstsq",
                "lu", "matrix_power", "norm", "pinv", "qr", "rank", "solve",
                "svd"}

-- f(...) must raise an error with the position of this file and exactly
-- this text; the name in Lua's own "bad argument #1 to '...'" is that of
-- the local variable f, for which '?' stands in the texts here
local function usage(text, f, ...)
   local args = table.pack(...)
   local ok, msg = pcall(function()
      local r = f(table.unpack(args, 1, args.n))
      return r
   end)
   assert.is_false(ok, "expected an error")
   local p = msg:match("^[^\n]-linalg_spec%.lua:%d+: ")
   assert.is_not_nil(p, msg)
   msg = msg:sub(#p + 1):gsub("^(bad argument #%d to )'[^']*'", "%1'?'")
   assert.equals(text, msg)
end

-- Repeatable small integers -4 ... 4, for complex128 in both parts
local state = 1
local function small()
   state = (state * 48271) % 2147483647
   return state % 9 - 4
end

local function fill(A)
   for k = 1, #A do
      if A.dtype == "bool" then
         A[k] = small() > 0
      else
         A[k] = A.dtype == "complex128" and cmplx(small(), small()) or small()
      end
   end
   return A
end

-- An m x n matrix and a vector of n elements as views of each kind
local MATRICES = {
   whole = function(m, n, opts)
      return fill(numlu.zeros(m, n, opts))
   end,
   block = function(m, n, opts)
      return fill(numlu.zeros(m + 3, n + 2, opts))({2, m + 1}, {2, n + 1})
   end,
   transposed = function(m, n, opts)
      return fill(numlu.zeros(n, m, opts)):transpose()
   end,
   rowStep = function(m, n, opts)
      return fill(numlu.zeros(2 * m, n, opts))({1, 2 * m, 2}, ":")
   end,
   reversed = function(m, n, opts)
      return fill(numlu.zeros(m, n, opts)):flip(2)
   end,
}
local VECTORS = {
   whole = function(n, opts)
      return fill(numlu.zeros(n, opts))
   end,
   row = function(n, opts)
      return fill(numlu.zeros(3, n, opts))(2, ":")
   end,
   step = function(n, opts)
      return fill(numlu.zeros(2 * n, opts))({1, 2 * n, 2})
   end,
   reversed = function(n, opts)
      return fill(numlu.zeros(n, opts)):flip()
   end,
}
local MATRIX_KINDS = {"whole", "block", "transposed", "rowStep", "reversed"}
local VECTOR_KINDS = {"whole", "row", "step", "reversed"}

-- An element as the computation sees it
local function number(v)
   if type(v) == "boolean" then
      return v and 1 or 0
   end
   return v
end

local function conj(v)
   return math.type(v) and v or cmplx(v:real(), -v:imag())
end

local function resultType(...)
   for _, A in ipairs{...} do
      if A.dtype == "complex128" then
         return "complex128"
      end
   end
   return "float64"
end

-- R has the shape and the elements want(i, j), and is a new array that lies
-- in column order
local function check(R, dtype, shape, want)
   assert.equals(dtype, R.dtype)
   assert.same(shape, R.shape)
   assert.is_true(R:isfortran())
   local E = numlu.zeros(shape, {dtype = dtype})
   for j = 1, shape[2] or 1 do
      for i = 1, shape[1] do
         E[i + (j - 1) * shape[1]] = want(i, j)
      end
   end
   assert.array_equal(E, R)
end

-- f(...) leaves its arguments as they are
local function keeps(f, ...)
   local before = {}
   for k, A in ipairs{...} do
      before[k] = A:copy()
   end
   local r = f(...)
   for k, A in ipairs{...} do
      assert.array_equal(before[k], A)
   end
   return r
end

local function sum(n, f)
   local s = 0
   for k = 1, n do
      s = s + f(k)
   end
   return s
end

describe("matmul", function()
   it("multiplies matrices of every dtype", function()
      for _, da in ipairs(COMPUTING) do
         for _, db in ipairs(COMPUTING) do
            local A = MATRICES.whole(3, 2, {dtype = da})
            local B = MATRICES.whole(2, 4, {dtype = db})
            check(keeps(linalg.matmul, A, B), resultType(A, B), {3, 4},
                  function(i, j)
                     return sum(2, function(k)
                        return number(A(i, k)) * number(B(k, j))
                     end)
                  end)
         end
      end
   end)

   it("takes every layout of the matrices", function()
      for _, dtype in ipairs{"int64", "float64", "complex128"} do
         local opts = {dtype = dtype}
         for _, ka in ipairs(MATRIX_KINDS) do
            for _, kb in ipairs(MATRIX_KINDS) do
               local A, B = MATRICES[ka](4, 3, opts), MATRICES[kb](3, 5, opts)
               check(keeps(linalg.matmul, A, B), resultType(A, B), {4, 5},
                     function(i, j)
                        return sum(3, function(k)
                           return A(i, k) * B(k, j)
                        end)
                     end)
            end
         end
      end
   end)

   it("takes a vector as a row on the left, a column on the right", function()
      for _, pair in ipairs{{"float64", "float64"}, {"int64", "bool"},
                            {"complex128", "complex128"},
                            {"float64", "complex128"},
                            {"complex128", "int64"}} do
         for _, ka in ipairs(MATRIX_KINDS) do
            for _, kv in ipairs(VECTOR_KINDS) do
               local A = MATRICES[ka](4, 3, {dtype = pair[1]})
               local x = VECTORS[kv](3, {dtype = pair[2]})
               check(keeps(linalg.matmul, A, x), resultType(A, x), {4},
                     function(i)
                        return sum(3, function(k)
                           return number(A(i, k)) * number(x[k])
                        end)
                     end)
               local y = VECTORS[kv](4, {dtype = pair[2]})
               check(keeps(linalg.matmul, y, A), resultType(A, y), {3},
                     function(j)
                        return sum(4, function(k)
                           return number(y[k]) * number(A(k, j))
                        end)
                     end)
            end
         end
      end
   end)

   it("takes matrices with one row or column and the same one twice",
      function()
         local x = numlu.array{1, 2, 3}
         local row, column = x:expand(1), x:expand(2)
         check(linalg.matmul(row, column), "float64", {1, 1},
               function() return 14 end)
         check(linalg.matmul(column, row), "float64", {3, 3},
               function(i, j) return i * j end)
         local A = numlu.array{{1, 2}, {3, 4}}
         local P = numlu.array{{7, 10}, {15, 22}}
         assert.array_equal(P, linalg.matmul(A, A))
         assert.array_equal(numlu.array{{5, 11}, {11, 25}},
                            linalg.matmul(A, A:transpose()))
         assert.array_equal(P, linalg.matmul(A:readonly(), A:readonly()))
      end)

   it("gives zeros where there is nothing to add (#141)", function()
      for _, da in ipairs(COMPUTING) do
         local opts = {dtype = da}
         local dtype = da == "complex128" and da or "float64"
         local function zero() return 0 end
         -- memory with other content, which the result must not show
         numlu.full(2, 3, nan, {dtype = dtype}):free()
         check(linalg.matmul(numlu.zeros(2, 0, opts), numlu.zeros(0, 3, opts)),
               dtype, {2, 3}, zero)
         numlu.full(5, nan, {dtype = dtype}):free()
         check(linalg.matmul(numlu.zeros(5, 0, opts), numlu.zeros(0, opts)),
               dtype, {5}, zero)
         numlu.full(5, nan, {dtype = dtype}):free()
         check(linalg.matmul(numlu.zeros(0, opts), numlu.zeros(0, 5, opts)),
               dtype, {5}, zero)
         check(linalg.matmul(numlu.zeros(0, 2, opts), numlu.zeros(2, 3, opts)),
               dtype, {0, 3}, zero)
         check(linalg.matmul(numlu.zeros(3, 2, opts), numlu.zeros(2, 0, opts)),
               dtype, {3, 0}, zero)
         check(linalg.matmul(numlu.zeros(0, 2, opts), numlu.zeros(2, opts)),
               dtype, {0}, zero)
         check(linalg.matmul(numlu.zeros(2, opts), numlu.zeros(2, 0, opts)),
               dtype, {0}, zero)
      end
   end)

   it("passes NaN and infinity on, also where they meet a 0", function()
      for _, dtype in ipairs{"float64", "complex128"} do
         local opts = {dtype = dtype}
         for _, bad in ipairs{nan, inf, -inf} do
            for _, n in ipairs{1, 2, 3, 7, 20} do
               local A, O = numlu.ones(n, n, opts), numlu.zeros(n, n, opts)
               local r, c = (n + 1) // 2, n
               A:set(r, c, bad)
               local function spoilt(R, at)
                  local N = R:isnan()
                  for k = 1, #N do
                     assert.equals(at(k), N[k])
                  end
               end
               spoilt(linalg.matmul(A, O),
                      function(k) return (k - 1) % n + 1 == r end)
               spoilt(linalg.matmul(O, A),
                      function(k) return (k - 1) // n + 1 == c end)
               spoilt(linalg.matmul(A, O(":", 1)),
                      function(k) return k == r end)
               spoilt(linalg.matmul(O(":", 1), A),
                      function(k) return k == c end)
            end
         end
      end
   end)

   it("names what does not fit", function()
      local A, B = numlu.ones(2, 3), numlu.ones(4, 5)
      local f = linalg.matmul
      usage("numlu.linalg.matmul: A has 3 columns, but B has 4 rows (shapes "
               .. "2x3 and 4x5)", f, A, B)
      usage("numlu.linalg.matmul: A has 3 columns, but B has 2 elements "
               .. "(shapes 2x3 and 2)", f, A, numlu.ones(2))
      usage("numlu.linalg.matmul: A has 3 elements, but B has 2 rows (shapes "
               .. "3 and 2x3)", f, numlu.ones(3), A)
      usage("numlu.linalg.matmul: both arguments are 1-D; "
               .. "numlu.linalg.dot(x, y) is the sum of the products, "
               .. "numlu.linalg.outer(x, y) the matrix x(i) y(j)", f,
            numlu.ones(3), numlu.ones(3))
      usage("numlu.linalg.matmul: argument 1 (A) has shape 2x3x4; the "
               .. "product takes matrices and vectors, not stacks of "
               .. "matrices", f, numlu.ones(2, 3, 4), A)
      usage("numlu.linalg.matmul: argument 2 (B) has shape 2x3x4; the "
               .. "product takes matrices and vectors, not stacks of "
               .. "matrices", f, numlu.ones(3), numlu.ones(2, 3, 4))
      usage("numlu.linalg.matmul: takes only the two arrays", f, A, A, {})
      assert.array_equal(numlu.ones(2, 2) * 3,
                         f(A, numlu.ones(3, 2), nil))
   end)
end)

describe("dot and vdot", function()
   it("add the products, vdot with the conjugate of x", function()
      for _, dx in ipairs(COMPUTING) do
         for _, dy in ipairs(COMPUTING) do
            for _, kx in ipairs(VECTOR_KINDS) do
               for _, ky in ipairs(VECTOR_KINDS) do
                  local x = VECTORS[kx](5, {dtype = dx})
                  local y = VECTORS[ky](5, {dtype = dy})
                  local function want(op)
                     local s = sum(5, function(k)
                        return op(number(x[k])) * number(y[k])
                     end)
                     if resultType(x, y) == "complex128" then
                        return s
                     end
                     return s + 0.0
                  end
                  local r = keeps(linalg.dot, x, y)
                  assert.equals(want(function(v) return v end), r)
                  assert.equals(math.type(want(conj)), math.type(r))
                  assert.equals(want(conj), keeps(linalg.vdot, x, y))
               end
            end
         end
      end
   end)

   it("are 0 for empty vectors (#149)", function()
      local O = numlu.zeros(0, {dtype = "complex128"})
      for _, f in ipairs{linalg.dot, linalg.vdot} do
         local r = f(numlu.zeros(0), numlu.zeros(0, {dtype = "int64"}))
         assert.equals(0.0, r)
         assert.equals("float", math.type(r))
         assert.equals(cmplx(0, 0), f(O, numlu.zeros(0)))
      end
   end)

   it("pass NaN and infinity on, also where they meet a 0", function()
      for _, bad in ipairs{nan, inf} do
         local x = numlu.array{1, bad, 1}
         local y = numlu.array{1, 0, 1}
         for _, f in ipairs{linalg.dot, linalg.vdot} do
            assert.is_true(numlu.isnan(f(x, y)))
            assert.is_true(numlu.isnan(f(y, x)))
            assert.is_true(numlu.isnan(f(x:astype("complex128"), y)))
         end
      end
   end)

   it("compute int64 in float64 (#93)", function()
      local x = numlu.array({2^53 + 2, 2^62}, {dtype = "int64"})
      local y = numlu.array({1, 4}, {dtype = "int64"})
      assert.equals(2.0^64 + 2^53 + 2, linalg.dot(x, y))     -- no wrap
   end)

   it("name lengths that differ", function()
      usage("numlu.linalg.dot: x has 2 elements, y has 3", linalg.dot,
            numlu.ones(2), numlu.ones(3))
      usage("numlu.linalg.vdot: x has 1 elements, y has 0", linalg.vdot,
            numlu.ones(1), numlu.ones(0))
   end)
end)

describe("outer", function()
   it("is the matrix of all products, without conjugation", function()
      for _, dx in ipairs(COMPUTING) do
         for _, dy in ipairs(COMPUTING) do
            for _, kx in ipairs(VECTOR_KINDS) do
               for _, ky in ipairs(VECTOR_KINDS) do
                  local x = VECTORS[kx](4, {dtype = dx})
                  local y = VECTORS[ky](3, {dtype = dy})
                  check(keeps(linalg.outer, x, y), resultType(x, y), {4, 3},
                        function(i, j)
                           return number(x[i]) * number(y[j])
                        end)
               end
            end
         end
      end
      local x = numlu.array{1, 2}
      assert.array_equal(numlu.array{{1, 2}, {2, 4}}, linalg.outer(x, x))
   end)

   it("takes vectors of one element and empty ones", function()
      local x, one, none = numlu.seq(1, 3), numlu.array{2}, numlu.zeros(0)
      assert.same({3, 1}, linalg.outer(x, one).shape)
      assert.same({1, 3}, linalg.outer(one, x).shape)
      assert.equals(6.0, linalg.outer(one, x)(1, 3))
      assert.same({3, 0}, linalg.outer(x, none).shape)
      assert.same({0, 3}, linalg.outer(none, x).shape)
      assert.same({0, 0}, linalg.outer(none, none).shape)
   end)

   it("is the elementwise product, also for NaN, infinity and -0.0 (#296)",
      function()
         local x = numlu.array{nan, inf, -inf, -1, 0, 2}
         local y = numlu.array{0, 1, -0.0, nan, inf}
         for _, dtype in ipairs{"float64", "complex128"} do
            local a, b = x:astype(dtype), y:astype(dtype)
            local R, E = linalg.outer(a, b), a:expand(2) * b:expand(1)
            assert.array_equal(E, R)
            if dtype == "float64" then          -- the signs of zeros too
               assert.array_equal(1 / E, 1 / R)
               assert.equals(-inf, 1 / R(4, 1))
               assert.is_true(numlu.isnan(R(2, 1)))
            end
         end
      end)
end)

describe("cross", function()
   it("is the vector product, without conjugation", function()
      for _, dx in ipairs(COMPUTING) do
         for _, dy in ipairs(COMPUTING) do
            for _, kx in ipairs(VECTOR_KINDS) do
               for _, ky in ipairs(VECTOR_KINDS) do
                  local x = VECTORS[kx](3, {dtype = dx})
                  local y = VECTORS[ky](3, {dtype = dy})
                  check(keeps(linalg.cross, x, y), resultType(x, y), {3},
                        function(i)
                           local j, k = i % 3 + 1, (i + 1) % 3 + 1
                           return number(x[j]) * number(y[k])
                              - number(x[k]) * number(y[j])
                        end)
               end
            end
         end
      end
      local e1, e2 = numlu.array{1, 0, 0}, numlu.array{0, 1, 0}
      assert.array_equal(numlu.array{0, 0, 1}, linalg.cross(e1, e2))
      assert.array_equal(numlu.array{0, 0, -1}, linalg.cross(e2, e1))
   end)

   it("passes NaN on and needs 3 elements", function()
      assert.array_equal(numlu.array{0, nan, nan},
                         linalg.cross(numlu.array{nan, 0, 0},
                                      numlu.array{0, 0, 0}))
      for _, n in ipairs{{2, 3}, {3, 4}, {0, 0}} do
         usage(("numlu.linalg.cross: x and y need 3 elements each, got %d and "
                   .. "%d"):format(n[1], n[2]), linalg.cross,
               numlu.ones(n[1]), numlu.ones(n[2]))
      end
   end)
end)

describe("trace", function()
   it("adds the main diagonal", function()
      for _, dtype in ipairs(COMPUTING) do
         for _, kind in ipairs(MATRIX_KINDS) do
            for _, n in ipairs{{3, 3}, {2, 4}, {5, 2}, {1, 1}, {1, 4},
                               {4, 1}} do
               local A = MATRICES[kind](n[1], n[2], {dtype = dtype})
               local want = sum(math.min(n[1], n[2]), function(k)
                  return number(A(k, k))
               end)
               local r = keeps(linalg.trace, A)
               assert.equals(want, r)
               if dtype ~= "complex128" then
                  assert.equals("float", math.type(r))
               end
            end
         end
      end
   end)

   it("is 0 for empty matrices", function()
      for _, n in ipairs{{0, 0}, {0, 3}, {3, 0}} do
         assert.equals(0.0, linalg.trace(numlu.zeros(n)))
         assert.equals(cmplx(0, 0),
                       linalg.trace(numlu.zeros(n, {dtype = "complex128"})))
      end
   end)

   it("reads only the diagonal", function()
      local A = numlu.full(3, 3, nan)
      A:diagonal():assign(numlu.seq(1, 3))
      assert.equals(6.0, linalg.trace(A))
      A:set(2, 2, nan)
      assert.is_true(numlu.isnan(linalg.trace(A)))
   end)

   it("names what does not fit", function()
      usage("numlu.linalg.trace: a 2-D array is needed, got shape 3; x:sum() "
               .. "is the sum of a vector", linalg.trace, numlu.ones(3))
      usage("numlu.linalg.trace: a 2-D array is needed, got shape 2x2x2",
            linalg.trace, numlu.ones(2, 2, 2))
      usage("numlu.linalg.trace: takes no argument besides the array; "
               .. "A:diagonal(k):sum() is the sum of another diagonal",
            linalg.trace, numlu.ones(2, 2), 1)
   end)
end)

describe("the products", function()
   it("are functions of numlu.linalg, and there is no other", function()
      assert.equals(linalg, numlu.linalg)
      local names = {}
      for name, f in pairs(linalg) do
         assert.equals("function", type(f))
         names[#names + 1] = name
      end
      table.sort(names)
      local all = table.move(OTHERS, 1, #OTHERS, #NAMES + 1,
                             table.move(NAMES, 1, #NAMES, 1, {}))
      table.sort(all)
      assert.same(all, names)
      usage("numlu.matmul does not exist; did you mean numlu.linalg.matmul?",
            function() return numlu.matmul end)
   end)

   it("refuse the storage types", function()
      for _, dtype in ipairs(STORAGE) do
         local M, v = numlu.zeros(3, 3, {dtype = dtype}),
            numlu.zeros(3, {dtype = dtype})
         local text = ("numlu.linalg.%%s: %s is a storage type and does not "
                          .. "compute; convert with A:astype(\"%s\")")
            :format(dtype, dtype == "complex64" and "complex128" or "float64")
         for _, c in ipairs{{"matmul", M, M}, {"matmul", numlu.eye(3), v},
                            {"matmul", v, numlu.eye(3)}, {"trace", M},
                            {"dot", v, v}, {"vdot", numlu.ones(3), v},
                            {"outer", v, numlu.ones(3)}, {"cross", v, v}} do
            usage(text:format(c[1]), linalg[c[1]], c[2], c[3])
         end
      end
   end)

   it("take vectors with one axis", function()
      local x = numlu.ones(3)
      for _, name in ipairs{"dot", "vdot", "outer", "cross"} do
         local f = linalg[name]
         local more = name == "dot"
            and "; numlu.linalg.matmul(x, y) multiplies matrices" or ""
         usage(("numlu.linalg.%s: argument 1 (x) must be 1-D, got shape 3x1; "
                   .. "x(\":\", k) is a column, x(k, \":\") a row%s")
                  :format(name, more), f, x:expand(2), x)
         usage(("numlu.linalg.%s: argument 2 (y) must be 1-D, got shape 1x3; "
                   .. "y(\":\", k) is a column, y(k, \":\") a row%s")
                  :format(name, more), f, x, x:expand(1))
         usage(("numlu.linalg.%s: argument 2 (y) must be 1-D, got shape "
                   .. "1x1x3"):format(name), f, x, numlu.ones(1, 1, 3))
         usage(("numlu.linalg.%s: takes only the two vectors"):format(name),
               f, x, x, 1)
      end
   end)

   it("take only arrays, not released ones", function()
      for _, name in ipairs(NAMES) do
         local f, n = linalg[name], name == "trace" and 1 or 2
         for k = 1, n do
            local function args(v)
               local t = {numlu.ones(3), numlu.ones(3)}
               t[k] = v
               return table.unpack(t, 1, n)
            end
            local gone = numlu.ones(3)
            gone:free()
            usage(("numlu.linalg.%s: argument #%d is an array that has been "
                      .. "released (A:free(), <close> or its finalizer)")
                     :format(name, k), f, args(gone))
            usage(("bad argument #%d to '?' (numlu.array expected, got "
                      .. "number)"):format(k), f, args(2))
            usage(("bad argument #%d to '?' (numlu.array expected, got a "
                      .. "plain table; use numlu.array{...})"):format(k), f,
                  args({1, 2, 3}))
         end
      end
   end)

   it("have NumPy's values", function()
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
         local a, b, x, y = data "a", data "b", data "x", data "y"
         local near = {rtol = 1e-12, atol = 1e-12}
         assert.allclose(data "a_b", linalg.matmul(a, b), near)
         assert.allclose(data "a_b", linalg.matmul(a:copy{order = "C"}, b),
                         near)
         assert.allclose(data "a_y", linalg.matmul(a, y), near)
         assert.allclose(data "x_a", linalg.matmul(x, a), near)
         -- no BLAS in these: the same bits
         assert.array_equal(data "x_y", linalg.outer(x, y))
         assert.array_equal(data "u_v", linalg.cross(data "u", data "v"))
         local values, b1 = data "values", b(":", 1)
         assert.allclose(values, numlu.array{linalg.dot(y, b1),
                                             linalg.vdot(y, b1),
                                             linalg.trace(a)}, near)
         assert.equals(values[3], linalg.trace(a))
      end
   end)
end)
