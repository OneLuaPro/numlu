-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- blas_spec.lua - numlu.blas (task blas-routines; API catalog section 11,
-- design sections 5 and 10, #31, #59, #115, #158, #167, #197, #225, #291,
-- #292): every routine against its formula on small integers, whose results
-- are exact, with vectors and matrices that are parts of larger arrays,
-- and every message. The routines themselves are tested at length in
-- test/c/test_backend_blas.c (lengths, strides, leading dimensions);
-- references in process/elem_spec.lua, received arrays in
-- process/received_spec.lua, stride 0 in process/capi_foreign_spec.lua.

require "nlspec"
local numlu = require "numlu"
require "numlu.testing"

local blas = require "numlu.blas"
local cmplx = numlu.complex.cmplx
local nan, inf = numlu.nan, math.huge
local F, Z = {dtype = "float64"}, {dtype = "complex128"}
local ALL = {"bool", "int8", "uint8", "int16", "uint16", "int32", "uint32",
             "int64", "float32", "float64", "complex64", "complex128"}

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
   local p = msg:match("^[^\n]-blas_spec%.lua:%d+: ")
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
      A[k] = A.dtype == "complex128" and cmplx(small(), small()) or small()
   end
   return A
end

-- An m x n block inside a larger matrix, and that matrix
local function block(m, n, opts)
   local W = fill(numlu.zeros(m + 3, n + 2, opts))
   return W({2, m + 1}, {2, n + 1}), W
end

-- n elements as a view of the given kind, and the array around it
local KINDS = {"whole", "column", "row", "step", "reversed"}
local function vector(kind, n, opts)
   local W
   if kind == "whole" then
      W = fill(numlu.zeros(n, opts))
      return W({1, n}), W
   elseif kind == "column" then
      W = fill(numlu.zeros(n + 2, 3, opts))
      return W({2, n + 1}, 2), W
   elseif kind == "row" then
      W = fill(numlu.zeros(3, n + 2, opts))
      return W(2, {2, n + 1}), W
   elseif kind == "step" then
      W = fill(numlu.zeros(2 * n + 1, opts))
      return W({2, 2 * n, 2}), W
   end
   W = fill(numlu.zeros(n + 2, opts))
   return W({2, n + 1}):flip(), W
end

local function conj(v)
   return math.type(v) and v or cmplx(v:real(), -v:imag())
end

-- The element (i, j) of op(A)
local function op(A, trans)
   return function(i, j)
      if trans == "N" then
         return A(i, j)
      end
      return trans == "C" and conj(A(j, i)) or A(j, i)
   end
end

-- Computes with f, which writes want(k) into the element k of the view V of
-- W, and compares W as a whole, so that nothing else has changed
local function writes(f, V, W, want)
   local E = W:copy()
   -- the same view of E, through the places of V in W
   local place = {}
   local P = numlu.seq(1, #W):reshape(W.shape)
   local values = {}
   for k = 1, #V do
      values[k] = want(k)
   end
   local saved = W:copy()
   W:assign(P:astype(W.dtype))
   for k = 1, #V do
      local p = V[k]
      place[k] = math.tointeger(math.type(p) and p or p:real())
   end
   W:assign(saved)
   for k, p in ipairs(place) do
      E[p] = values[k]
   end
   assert.equals(0, select("#", f()), "returns nothing")
   assert.array_equal(E, W)
end

-- The dtypes with a scalar for each
local SCALARS = {
   {F, -3, 2},
   {Z, cmplx(2, -1), cmplx(-1, 3)},
   {Z, -3, 2},                                  -- Lua numbers
}

describe("gemm", function()
   it("computes alpha op(A) op(B) + beta C", function()
      for _, s in ipairs(SCALARS) do
         local opts, alpha, beta = table.unpack(s, 1, 3)
         for _, ta in ipairs{"N", "T", "C"} do
            for _, tb in ipairs{"N", "T", "C"} do
               local m, n, k = 3, 4, 2
               local A = ta == "N" and block(m, k, opts) or block(k, m, opts)
               local B = tb == "N" and block(k, n, opts) or block(n, k, opts)
               local C, W = block(m, n, opts)
               local a, b, c = op(A, ta), op(B, tb), C:copy()
               local function want(beta0)
                  return function(e)
                     local i, j = (e - 1) % m + 1, (e - 1) // m + 1
                     local sum = a(i, 1) * b(1, j) + a(i, 2) * b(2, j)
                     if beta0 then
                        return sum
                     end
                     return alpha * sum + beta * c(i, j)
                  end
               end
               writes(function()
                  return blas.gemm(A, B, C, {alpha = alpha, beta = beta,
                                             transa = ta, transb = tb})
               end, C, W, want(false))
               -- without alpha and beta the old elements are not read
               C:fill(nan)
               blas.gemm(A, B, C, {transa = ta, transb = tb})
               for e = 1, #C do
                  assert.is_true(C[e] == want(true)(e))
               end
            end
         end
      end
   end)

   it("takes one matrix twice as an input", function()
      local A = numlu.array{{1, 2}, {3, 4}}
      local C = numlu.zeros(2, 2)
      blas.gemm(A, A, C)
      assert.array_equal(numlu.array{{7, 10}, {15, 22}}, C)
   end)

   it("updates a block with two other blocks of the same matrix", function()
      -- the step of a block LU decomposition
      local M = fill(numlu.zeros(7, 7))
      local E = M:copy()
      for i = 4, 7 do
         for j = 4, 7 do
            local sum = E(i, j)
            for k = 1, 3 do
               sum = sum - E(i, k) * E(k, j)
            end
            E:set(i, j, sum)
         end
      end
      blas.gemm(M({4, 7}, {1, 3}), M({1, 3}, {4, 7}), M({4, 7}, {4, 7}),
                {alpha = -1, beta = 1})
      assert.array_equal(E, M)
   end)

   it("takes empty matrices", function()
      local C = numlu.full(2, 3, nan)
      blas.gemm(numlu.zeros(2, 0), numlu.zeros(0, 3), C)
      assert.array_equal(numlu.zeros(2, 3), C)
      blas.gemm(numlu.zeros(0, 2), numlu.zeros(2, 3), numlu.zeros(0, 3))
   end)

   it("names the shapes that do not fit", function()
      local gemm = blas.gemm
      local A, C = numlu.ones(2, 3), numlu.ones(2, 2)
      usage("numlu.blas.gemm: A (2x3) has 3 columns, but B (2x3) has 2 rows",
            gemm, A, A, C)
      usage("numlu.blas.gemm: the transpose of A (3x2) has 2 columns, but the "
               .. "transpose of B (3x2) has 3 rows",
            gemm, A, A, C, {transa = "T", transb = "C"})
      usage("numlu.blas.gemm: the product has shape 3x3, argument 3 (C) has "
               .. "shape 2x2", gemm, A, A, C, {transa = "T"})
      usage("numlu.blas.gemm: the product has shape 2x2, argument 3 (C) has "
               .. "shape 2x3", gemm, A, A, numlu.ones(2, 3), {transb = "T"})
      usage("numlu.blas.gemm: the product has shape 2x2, argument 3 (C) has "
               .. "shape 3x2", gemm, A, A, numlu.ones(3, 2), {transb = "T"})
   end)
end)

describe("gemv", function()
   it("computes alpha op(A) x + beta y", function()
      for _, s in ipairs(SCALARS) do
         local opts, alpha, beta = table.unpack(s, 1, 3)
         for _, trans in ipairs{"N", "T", "C"} do
            for i, kx in ipairs(KINDS) do
               local A = trans == "N" and block(4, 3, opts)
                  or block(3, 4, opts)
               local x = vector(kx, 3, opts)
               local y, W = vector(KINDS[i % #KINDS + 1], 4, opts)
               local a, old = op(A, trans), y:copy()
               local function product(k)
                  return a(k, 1) * x[1] + a(k, 2) * x[2] + a(k, 3) * x[3]
               end
               writes(function()
                  return blas.gemv(A, x, y, {alpha = alpha, beta = beta,
                                             trans = trans})
               end, y, W, function(k)
                  return alpha * product(k) + beta * old[k]
               end)
               y:fill(nan)
               blas.gemv(A, x, y, {trans = trans})
               for k = 1, 4 do
                  assert.is_true(y[k] == product(k))
               end
            end
         end
      end
   end)

   it("computes beta y if A has no elements (#291)", function()
      local y = numlu.array{1, 2}
      blas.gemv(numlu.zeros(2, 0), numlu.zeros(0), y, {beta = 3})
      assert.array_equal(numlu.array{3, 6}, y)
      y:fill(nan)
      blas.gemv(numlu.zeros(0, 2), numlu.zeros(0), y, {trans = "T"})
      assert.array_equal(numlu.zeros(2), y)
   end)

   it("names the lengths that do not fit", function()
      local A = numlu.ones(2, 3)
      usage("numlu.blas.gemv: A (2x3) needs 3 elements in argument 2 (x), "
               .. "got 2", blas.gemv, A, numlu.ones(2), numlu.ones(2))
      usage("numlu.blas.gemv: the transpose of A (3x2) needs 3 elements in "
               .. "argument 3 (y), got 2", blas.gemv, A, numlu.ones(2),
            numlu.ones(2), {trans = "T"})
   end)
end)

describe("ger, geru and gerc", function()
   it("add alpha x y^T, gerc with the conjugate of y", function()
      for _, c in ipairs{{"ger", F, -2}, {"geru", Z, cmplx(1, 2)},
                         {"gerc", Z, cmplx(1, 2)}, {"gerc", Z, 3}} do
         local name, opts, alpha = table.unpack(c, 1, 3)
         for i, kx in ipairs(KINDS) do
            local A, W = block(3, 4, opts)
            local x = vector(kx, 3, opts)
            local y = vector(KINDS[i % #KINDS + 1], 4, opts)
            for _, given in ipairs{true, false} do
               local old = A:copy()
               writes(function()
                  return blas[name](A, x, y, given and {alpha = alpha} or nil)
               end, A, W, function(e)
                  local j = (e - 1) // 3 + 1
                  local xy = x[(e - 1) % 3 + 1]
                     * (name == "gerc" and conj(y[j]) or y[j])
                  return old[e] + (given and alpha or 1) * xy
               end)
            end
         end
      end
   end)

   -- the test of PLAN.md: column, row and block of one matrix
   it("decompose a matrix in place without a copy (#167, #197)", function()
      local L = numlu.array{{1, 0, 0, 0}, {2, 1, 0, 0}, {-1, 3, 1, 0},
                            {4, 0, -2, 1}, {1, 1, 1, 1}}
      local U = numlu.array{{2, 1, -1, 3}, {0, 1, 4, 1}, {0, 0, -2, 5},
                            {0, 0, 0, 4}}
      for _, name in ipairs{"ger", "geru", "gerc"} do
         local A = numlu.zeros(5, 4, name ~= "ger" and Z or F)
         local l, u = L:astype(A.dtype), U:astype(A.dtype)
         blas.gemm(l, u, A)
         local m, n = 5, 4
         for k = 1, n do
            blas.scal(A({k + 1, m}, k), 1 / A(k, k))
            blas[name](A({k + 1, m}, {k + 1, n}), A({k + 1, m}, k),
                       A(k, {k + 1, n}), {alpha = -1})
         end
         for i = 1, m do
            for j = 1, n do
               assert.is_true(A(i, j) == (i > j and l(i, j) or u(i, j)))
            end
         end
      end
   end)

   it("name the lengths that do not fit", function()
      local A, x = numlu.ones(2, 3), numlu.ones(2)
      usage("numlu.blas.ger: A (2x3) needs 3 elements in argument 3 (y), got "
               .. "2", blas.ger, A, x, x)
      usage("numlu.blas.ger: A (2x3) needs 2 elements in argument 2 (x), got "
               .. "3", blas.ger, A, numlu.ones(3), x)
   end)
end)

describe("dot, dotu and dotc", function()
   it("add the products, dotc with the conjugate of x", function()
      for _, kx in ipairs(KINDS) do
         for _, ky in ipairs(KINDS) do
            for _, n in ipairs{1, 5} do
               local x, y = vector(kx, n, F), vector(ky, n, F)
               local sum = 0.0
               for k = 1, n do
                  sum = sum + x[k] * y[k]
               end
               local r = blas.dot(x, y)
               assert.equals("float", math.type(r))
               assert.equals(sum, r)
               x, y = vector(kx, n, Z), vector(ky, n, Z)
               local u, c = cmplx(0, 0), cmplx(0, 0)
               for k = 1, n do
                  u = u + x[k] * y[k]
                  c = c + conj(x[k]) * y[k]
               end
               local ru, rc = blas.dotu(x, y), blas.dotc(x, y)
               assert.equals(numlu.complex, getmetatable(ru))
               assert.is_true(ru == u and rc == c)
            end
         end
      end
   end)

   it("take a vector with itself and empty vectors", function()
      local x = numlu.array{1, 2, 3}
      assert.equals(14.0, blas.dot(x, x))
      assert.equals(8.0, blas.dot(x({1, 2}), x({2, 3})))
      assert.equals(0.0, blas.dot(numlu.zeros(0), numlu.zeros(0)))
      local z = blas.dotc(numlu.zeros(0, Z), numlu.zeros(0, Z))
      assert.same({0.0, 0.0}, {z:real(), z:imag()})
   end)
end)

describe("axpy and copy", function()
   it("write y := a x + y and y := x", function()
      for _, s in ipairs(SCALARS) do
         local opts, a = s[1], s[2]
         for _, kx in ipairs(KINDS) do
            for _, ky in ipairs(KINDS) do
               local x = vector(kx, 4, opts)
               local y, W = vector(ky, 4, opts)
               local old = y:copy()
               writes(function() return blas.axpy(x, y, {a = a}) end, y, W,
                  function(k) return a * x[k] + old[k] end)
               old = y:copy()
               writes(function() return blas.axpy(x, y) end, y, W,
                  function(k) return x[k] + old[k] end)
               writes(function() return blas.copy(x, y) end, y, W,
                  function(k) return x[k] end)
            end
         end
      end
   end)

   it("work between rows, columns and halves of one matrix", function()
      local A = numlu.array{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}
      blas.axpy(A(1, ":"), A(2, ":"), {a = -4})
      blas.copy(A(":", 1), A(":", 3))
      assert.array_equal(numlu.array{{1, 2, 1}, {0, -3, 0}, {7, 8, 7}}, A)
      local x = numlu.seq(1, 6)
      blas.copy(x({1, 6, 2}), x({2, 6, 2}))     -- odd over even places
      assert.array_equal(numlu.array{1, 1, 3, 3, 5, 5}, x)
   end)
end)

describe("scal", function()
   it("multiplies in place", function()
      for _, s in ipairs(SCALARS) do
         for _, kind in ipairs(KINDS) do
            local x, W = vector(kind, 4, s[1])
            local old, a = x:copy(), s[2]
            writes(function() return blas.scal(x, a) end, x, W,
               function(k) return a * old[k] end)
         end
      end
   end)

   it("multiplies the parts of complex values by a real factor on their own",
      function()
         local x = numlu.array{cmplx(inf, 2)}
         blas.scal(x, 2)
         assert.same({inf, 4.0}, {x[1]:real(), x[1]:imag()})
         blas.scal(x, cmplx(2, 0))
         assert.is_true(x[1]:imag() ~= x[1]:imag())
      end)

   it("needs a factor", function()
      local scal, x = blas.scal, numlu.ones(2)
      local text = "bad argument #2 to '?' (number or complex value expected, "
         .. "got %s)"
      usage(text:format("no value"), scal, x)
      usage(text:format("nil"), scal, x, nil)
      usage(text:format("string"), scal, x, "2")
      usage(text:format("table"), scal, x, {a = 2})
      usage(text:format("numlu.array"), scal, x, x)
      usage("numlu.blas.scal: the factor is a complex value, but the array is "
               .. "float64", scal, x, cmplx(1, 1))
      usage("numlu.blas.scal: takes only the vector and the factor", scal, x,
            2, 1)
      assert.array_equal(numlu.ones(2), x)
   end)
end)

describe("nrm2, asum and iamax", function()
   it("give a Lua number", function()
      for _, kind in ipairs(KINDS) do
         local x = vector(kind, 4, F)
         x:assign(numlu.array{1, -1, 3, -5})
         assert.equals(6.0, blas.nrm2(x))
         assert.equals(10.0, blas.asum(x))
         assert.equals(4, blas.iamax(x))
         assert.equals("integer", math.type(blas.iamax(x)))
         local z = vector(kind, 2, Z)
         z:assign(numlu.array{cmplx(-4, 0), cmplx(3, -2)})
         -- |re| + |im|, not the magnitude
         assert.equals(9.0, blas.asum(z))
         assert.equals(2, blas.iamax(z))
         z[1] = cmplx(4, 2)
         z[2] = cmplx(1, 2)
         assert.equals(5.0, blas.nrm2(z))
         assert.equals(1, blas.iamax(z))
      end
      assert.is_true(math.abs(blas.nrm2(numlu.array{3e200, 4e200}) / 5e200 - 1)
                        < 1e-15)
   end)

   it("take empty vectors", function()
      for _, opts in ipairs{{}, Z} do
         local x = numlu.zeros(0, opts)
         assert.equals(0.0, blas.nrm2(x))
         assert.equals(0.0, blas.asum(x))
         assert.equals(0, blas.iamax(x))
      end
   end)

   it("iamax gives the last of equal magnitudes in a reversed view (#225)",
      function()
         local x = numlu.array{1, -7, 7, 2, 7}
         assert.equals(2, blas.iamax(x))
         assert.equals(4, blas.iamax(x:flip()))
         assert.equals(-7.0, x:flip()[4])
      end)

   it("take nothing else", function()
      local x = numlu.ones(2)
      for _, name in ipairs{"nrm2", "asum", "iamax"} do
         usage(("numlu.blas.%s: takes only the vector"):format(name),
               blas[name], x, {nan = "omit"})
         assert.is_number(blas[name](x, nil))
      end
      usage("numlu.blas.dot: takes only the two vectors", blas.dot, x, x, 1)
      usage("numlu.blas.copy: takes only the two vectors", blas.copy, x,
            numlu.ones(2), {})
   end)
end)

-- Every routine with arguments that fit, for the rules they share:
-- the dtypes, then the arguments: {name, axes}, the written one marked
local ROUTINES = {
   {"gemm", "FZ", {"A", 2}, {"B", 2}, {"C", 2, true}},
   {"gemv", "FZ", {"A", 2}, {"x", 1}, {"y", 1, true}},
   {"ger", "F", {"A", 2, true}, {"x", 1}, {"y", 1}},
   {"geru", "Z", {"A", 2, true}, {"x", 1}, {"y", 1}},
   {"gerc", "Z", {"A", 2, true}, {"x", 1}, {"y", 1}},
   {"dot", "F", {"x", 1}, {"y", 1}},
   {"dotu", "Z", {"x", 1}, {"y", 1}},
   {"dotc", "Z", {"x", 1}, {"y", 1}},
   {"axpy", "FZ", {"x", 1}, {"y", 1, true}},
   {"copy", "FZ", {"x", 1}, {"y", 1, true}},
   {"scal", "FZ", {"x", 1, true}},
   {"nrm2", "FZ", {"x", 1}},
   {"asum", "FZ", {"x", 1}},
   {"iamax", "FZ", {"x", 1}},
}
local OTHER = {
   ger = "numlu.blas.geru or numlu.blas.gerc", geru = "numlu.blas.ger",
   gerc = "numlu.blas.ger", dot = "numlu.blas.dotu or numlu.blas.dotc",
   dotu = "numlu.blas.dot", dotc = "numlu.blas.dot",
}

-- The arrays of a call of R: 2x2 matrices, vectors of 2 elements
local function arguments(R, dtype)
   local args = {}
   for k = 3, #R do
      args[k - 2] = R[k][2] == 2 and numlu.ones(2, 2, {dtype = dtype})
         or numlu.ones(2, {dtype = dtype})
   end
   if R[1] == "scal" then
      args[2] = 1
   end
   return args
end

-- The message for the argument k, {name, axes, written}, with a dtype that
-- no routine computes in; the result must not go into a lost copy (#293)
local function unconverted(fname, k, arg, dtype)
   return ("%s: argument %d (%s) has dtype %s; the routine computes in "
              .. "float64 and complex128, and nothing is converted: %s"
              .. "%s:astype(\"%s\")%s"):format(
                 fname, k, arg[1], dtype, arg[3] and "pass T = " or "use ",
                 arg[1], dtype == "complex64" and "complex128" or "float64",
                 arg[3] and ", which then takes the result" or "")
end

describe("every routine", function()
   it("is a function of numlu.blas, and there is no other", function()
      local names, want = {}, {}
      for name, f in pairs(blas) do
         assert.is_function(f)
         names[#names + 1] = name
      end
      for _, R in ipairs(ROUTINES) do
         want[#want + 1] = R[1]
      end
      table.sort(names)
      table.sort(want)
      assert.same(want, names)
      assert.equals(numlu.blas, blas)
   end)

   it("takes the dtypes of API catalog section 21", function()
      for _, R in ipairs(ROUTINES) do
         local f, fname = blas[R[1]], "numlu.blas." .. R[1]
         for _, dtype in ipairs(ALL) do
            local args = arguments(R, dtype)
            local letter = dtype == "float64" and "F"
               or dtype == "complex128" and "Z"
            if letter and R[2]:find(letter) then
               f(table.unpack(args))
            elseif letter then
               usage(("%s: argument 1 (%s) is %s; this routine is for %s, use "
                         .. "%s"):format(fname, R[3][1], dtype,
                                         letter == "F" and "complex128"
                                            or "float64", OTHER[R[1]]),
                     f, table.unpack(args))
            else
               usage(unconverted(fname, 1, R[3], dtype), f,
                     table.unpack(args))
            end
         end
      end
   end)

   it("needs one dtype in all arrays", function()
      for _, R in ipairs(ROUTINES) do
         local f, fname = blas[R[1]], "numlu.blas." .. R[1]
         for k = 2, #R - 2 do
            local arg, first = R[k + 2], R[3][1]
            for dtype, other in pairs{float64 = "complex128",
                                      complex128 = "float64"} do
               local args = arguments(R, dtype)
               args[k] = numlu.ones(args[k].shape, {dtype = other})
               if R[2]:find(dtype == "float64" and "F" or "Z") then
                  usage(("%s: argument %d (%s) must be %s like argument 1 "
                            .. "(%s), got %s%s"):format(
                               fname, k, arg[1], dtype, first, other,
                               dtype == "complex128" and not arg[3]
                               and "; use " .. arg[1]
                                  .. ":astype(\"complex128\")" or ""),
                        f, table.unpack(args))
                  args[k] = numlu.ones(args[k].shape, {dtype = "int64"})
                  usage(unconverted(fname, k, arg, "int64"), f,
                        table.unpack(args))
               end
            end
         end
      end
   end)

   it("names an argument with another number of axes", function()
      for _, R in ipairs(ROUTINES) do
         local f = blas[R[1]]
         for k = 1, #R - 2 do
            local name, ndim = R[k + 2][1], R[k + 2][2]
            local args = arguments(R, R[2]:find("F") and "float64"
                                         or "complex128")
            local text = ("numlu.blas.%s: argument %d (%s): it must have %s, "
                             .. "got shape "):format(R[1], k, name, ndim == 1
                                                     and "1 axis" or "2 axes")
            local good = args[k]
            args[k] = good:reshape(1, 1, #good)
            usage(text .. "1x1x" .. #good, f, table.unpack(args))
            args[k] = good:reshape(ndim == 1 and {2, 1} or {4})
            usage(text .. (ndim == 1 and ("2x1; %s(\":\", k) is a column, "
                                             .. "%s(k, \":\") a row")
                              or ("4; %s:expand(2) is a matrix with one "
                                     .. "column, %s:expand(1) one with one "
                                     .. "row")):format(name, name),
                  f, table.unpack(args))
         end
      end
   end)

   it("names a matrix that does not lie in memory as BLAS needs it",
      function()
         local rows = "the elements of a column are not next to each other in "
            .. "memory"
         local TRANS = {gemmA = "transa", gemmB = "transb", gemvA = "trans"}
         for _, R in ipairs(ROUTINES) do
            for k = 1, #R - 2 do
               local name, ndim, written = table.unpack(R[k + 2], 1, 3)
               local args = arguments(R, R[2]:find("F") and "float64"
                                            or "complex128")
               local dtype = args[1].dtype
               local views = {
                  {numlu.ones(4, 2, {dtype = dtype})({1, 4, 2}, ":"), rows},
                  {numlu.ones(2, 2, {dtype = dtype}):flip(1), rows},
                  {numlu.ones(2, 2, {dtype = dtype}):flip(2),
                   "its columns are in reverse order in memory"},
                  {numlu.ones(2, 2, {dtype = dtype}):transpose(), rows, true},
               }
               for _, v in ipairs(ndim == 2 and views or {}) do
                  local text = ("numlu.blas.%s: argument %d (%s): %s; "):format(
                     R[1], k, name, v[2])
                  if written then
                     text = text .. ("compute into a copy, T = %s:copy(), and "
                                        .. "write it back with %s:assign(T)")
                        :format(name, name)
                  elseif v[3] then
                     text = text .. ("for a transposed view pass the matrix "
                                        .. "itself with {%s = \"T\"}, or use "
                                        .. "%s:copy()")
                        :format(TRANS[R[1] .. name], name)
                  else
                     text = text .. ("use %s:copy()"):format(name)
                  end
                  args[k] = v[1]
                  usage(text, blas[R[1]], table.unpack(args))
                  -- and the hint helps
                  args[k] = v[1]:copy()
                  blas[R[1]](table.unpack(args))
               end
            end
         end
      end)

   it("writes only an array that is writable and its own", function()
      for _, R in ipairs(ROUTINES) do
         local f, fname = blas[R[1]], "numlu.blas." .. R[1]
         local w
         for k = 1, #R - 2 do
            w = R[k + 2][3] and k or w
         end
         for k = 1, #R - 2 do
            local args = arguments(R, R[2]:find("F") and "float64"
                                         or "complex128")
            args[k] = args[k]:readonly()
            local name = R[k + 2][1]
            if k == w then
               usage(("%s: argument %d (%s) is read-only; %s:copy() gives an "
                         .. "array that can be written"):format(fname, k,
                                                                name, name),
                     f, table.unpack(args))
            else
               f(table.unpack(args))            -- may be read
            end
            if w and k ~= w then
               -- parts of one matrix: the written one and the argument k
               -- share its element (1, 2), then none
               local M = numlu.ones(2, 5, {dtype = args[1].dtype})
               local isMatrix = args[k].ndim == 2
               args[w] = args[w].ndim == 2 and M(":", {1, 2}) or M(1, {2, 3})
               args[k] = isMatrix and M(":", {2, 3}) or M(":", 2)
               usage(("%s: argument %d (%s) is written and shares memory with "
                         .. "argument %d (%s); use %s:copy()"):format(
                            fname, w, R[w + 2][1], k, name, name),
                     f, table.unpack(args))
               args[k] = isMatrix and M(":", {4, 5}) or M(2, {3, 4})
               f(table.unpack(args))
            end
         end
      end
   end)

   it("takes only arrays, not released ones", function()
      for _, R in ipairs(ROUTINES) do
         for k = 1, #R - 2 do
            local args = arguments(R, R[2]:find("F") and "float64"
                                         or "complex128")
            args[k]:free()
            usage(("numlu.blas.%s: argument #%d is an array that has been "
                      .. "released (A:free(), <close> or its finalizer)")
                     :format(R[1], k), blas[R[1]], table.unpack(args))
            args[k] = 2                         -- as in Fortran 77
            usage(("bad argument #%d to '?' (numlu.array expected, got "
                      .. "number)"):format(k), blas[R[1]], table.unpack(args))
         end
      end
   end)
end)

it("vectors of equal length", function()
   for _, name in ipairs{"dot", "axpy", "copy"} do
      usage(("numlu.blas.%s: x has 2 elements, y has 3"):format(name),
            blas[name], numlu.ones(2), numlu.ones(3))
   end
end)

it("options", function()
   local A, x, y = numlu.ones(2, 2), numlu.ones(2), numlu.ones(2)
   usage("numlu.blas.gemm: unknown option 'trans' (allowed: alpha, beta, "
            .. "transa, transb)", blas.gemm, A, A, numlu.ones(2, 2),
         {trans = "T"})
   usage("numlu.blas.gemv: unknown option 'incx' (allowed: alpha, beta, "
            .. "trans)", blas.gemv, A, x, y, {incx = 1})
   usage("numlu.blas.ger: unknown option 'a' (allowed: alpha)", blas.ger, A,
         x, y, {a = 1})
   usage("numlu.blas.axpy: unknown option 'alpha' (allowed: a)", blas.axpy,
         x, y, {alpha = 1})
   usage("numlu.blas.gemv: option 'trans' must be 'N', 'T' or 'C', got 't'",
         blas.gemv, A, x, y, {trans = "t"})
   usage("numlu.blas.ger: option 'alpha' must be a number or a complex "
            .. "number, got string", blas.ger, A, x, y, {alpha = "1"})
   usage("bad argument #3 to '?' (options table expected, got number)",
         blas.axpy, x, y, 2)
   local z = cmplx(1, 0)
   local text = "numlu.blas.%s: option '%s' is a complex value, but the "
      .. "arrays are float64"
   usage(text:format("gemm", "alpha"), blas.gemm, A, A, numlu.ones(2, 2),
         {alpha = z})
   usage(text:format("gemv", "beta"), blas.gemv, A, x, y, {beta = z})
   usage(text:format("ger", "alpha"), blas.ger, A, x, y, {alpha = z})
   usage(text:format("axpy", "a"), blas.axpy, x, y, {a = z})
   assert.array_equal(numlu.ones(2), y)
   assert.array_equal(numlu.ones(2, 2), A)
end)

it("names of Fortran lead to the routine", function()
   for _, c in ipairs{{"dgemm", "gemm"}, {"idamax", "iamax"},
                      {"zdotc", "dotc"}, {"dnrm2", "nrm2"}} do
      usage(("numlu.blas.%s does not exist; did you mean numlu.blas.%s?")
               :format(c[1], c[2]),
            function() return blas[c[1]] end)
   end
end)
