-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- elem_spec.lua - operands, dtypes of the results and {out = A} of the
-- elementwise functions (task math-promote, design sections 7 and 9,
-- #20, #61, #151, #271): the rules that they share; what is particular to a
-- function is in arith_spec.lua, own_spec.lua, vml_spec.lua, vmlz_spec.lua
-- and mask_spec.lua. The last blocks hold memory errors and references of
-- the reductions (reduce_spec.lua, task red-sum), of sorting and searching
-- (sort_spec.lua, task sel-sort) and of take, put, pack, nonzero and the
-- masks of assign and fill (select_spec.lua, write_spec.lua, task
-- sel-index), references of numlu.blas (blas_spec.lua, task
-- blas-routines), both of numlu.lapack (lapack_spec.lua, tasks
-- lapack-solve, lapack-eig and lapack-svd-qr) and of numlu.linalg
-- (linalg_spec.lua, solve_spec.lua, factor_spec.lua, eigen_spec.lua and
-- norm_spec.lua, tasks linalg-products, linalg-solve, linalg-factor,
-- linalg-eig-svd and linalg-norms).
-- Runs against the test copy of the module, which counts references and
-- makes allocations fail, in a process of its own. The expected dtypes are
-- the rows of the API catalog, section 21, the expected values what Lua and
-- lcomplex compute.

require "nlspec"
local numlu = require "numlu"
require "numlu.testing"

local cmplx = numlu.complex.cmplx
local failAlloc = numlu.__testfailalloc
local free = rawget(numlu, "__array_mt").free

local add, sub, mul = numlu.add, numlu.sub, numlu.mul
local pow, lt = numlu.pow, numlu.lt
local neg, sqrt, exp = numlu.neg, numlu.sqrt, numlu.exp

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
   msg = msg:gsub("^[^\n]-elem_spec%.lua:%d+: ", "")
      :gsub("^(bad argument #%d to )'[^']*'", "%1'?'")
   assert.equals(text, msg)
end

local ALL = {"bool", "int8", "uint8", "int16", "uint16", "int32", "uint32",
             "int64", "float32", "float64", "complex64", "complex128"}
local COMPUTE = {"bool", "int64", "float64", "complex128"}
local isStorage = {}
for _, t in ipairs(ALL) do isStorage[t] = true end
for _, t in ipairs(COMPUTE) do isStorage[t] = nil end

-- three elements of a dtype, none of them 0 except in bool with zero
local function sample(dtype, second)
   local t
   if dtype == "bool" then
      t = second and {true, true, true} or {true, false, true}
   elseif dtype:find("^complex") then
      t = second and {cmplx(1.5, -2), cmplx(0.25, 1), cmplx(-3, 0.5)}
         or {cmplx(2, 1), cmplx(-1.5, 0.125), cmplx(0, 3)}
   elseif dtype:find("^float") then
      t = second and {0.5, 3.25, 7.0} or {2.5, 1.75, 9.0}
   else
      t = second and {2, 5, 3} or {7, 1, 9}
   end
   return numlu.array(t, {dtype = dtype})
end

-- an element as the number that numlu computes with
local function number(x)
   if x == true then return 1 elseif x == false then return 0 end
   return x
end

local OPS = {
   add = function(a, b) return a + b end,
   sub = function(a, b) return a - b end,
   mul = function(a, b) return a * b end,
   div = function(a, b) return a / b end,
   floordiv = function(a, b) return a // b end,
   mod = function(a, b) return a % b end,
   pow = function(a, b) return a ^ b end,
   minimum = function(a, b)               -- in the dtype of both
      local m = a < b and a or b
      return math.type(a) == math.type(b) and m or m + 0.0
   end,
   lt = function(a, b) return a < b end,
}

-- catalog section 21: the result for the dtype that two operands promote
-- to (bool, int64, float64, complex128), nil where it is an error
local I, F, Z, B = "int64", "float64", "complex128", "bool"
local ROWS = {
   add = {I, I, F, Z}, sub = {I, I, F, Z}, mul = {I, I, F, Z},
   div = {F, F, F, Z}, pow = {F, F, F, Z},
   floordiv = {I, I, F, nil}, mod = {I, I, F, nil},
   minimum = {I, I, F, nil}, lt = {B, B, B, nil},
}
local RANK = {bool = 1, int64 = 2, float64 = 3, complex128 = 4}

local function checkValues(name, R, want)
   for k = 1, #R do
      local w, r = want(k), R[k]
      if name == "pow" then               -- VML, not correctly rounded
         if type(w) == "number" then
            assert.is_true(math.abs(r - w) <= 1e-14 * math.abs(w), name)
         else
            assert.is_true(numlu.complex.abs(r - w)
                              <= 1e-13 * numlu.complex.abs(w), name)
         end
      else
         assert.is_true(r == w, ("%s: %s, expected %s"):format(
                           name, tostring(r), tostring(w)))
         assert.equals(math.type(w), math.type(r))
      end
   end
end

local NOCOMPLEX = ": is not defined for complex values; A:real() and "
   .. "A:abs() give real ones"

-- What a refused call says
local function refused(name, da, db, scalar)
   local row = ROWS[name]
   local anyComplex = da:find("^complex") or db:find("^complex")
   if not row[4] and anyComplex then
      return "numlu." .. name .. NOCOMPLEX
   end
   if da ~= db and not scalar then
      return nil                          -- the text of lnl_checkPromote
   end
   if name == "lt" then
      return ("numlu.lt: %s is a storage type and is ordered only against a "
                 .. "Lua number; convert both arrays with "
                 .. "A:astype(\"%s\")"):format(
                 da, da == "float32" and F or I)
   end
   local bad = isStorage[da] and da or db
   return ("numlu.%s: %s is a storage type and does not compute; convert "
              .. "with A:astype(\"%s\")"):format(
              name, bad, bad == "complex64" and Z or F)
end

local function expectError(name, want, f)
   local ok, msg = pcall(f)
   assert.is_false(ok, name)
   if want then
      assert.is_not_nil(msg:find(want, 1, true), msg)
   else
      assert.matches("numlu%." .. name .. ": dtypes %w+ and %w+ cannot be "
                        .. "combined: a storage type meets only its own",
                     msg)
   end
end

describe("two arrays", function()
   for name, op in pairs(OPS) do
      it("give the dtype of the catalog and Lua's values: " .. name,
         function()
            local f = numlu[name]
            local computed = 0
            for _, da in ipairs(ALL) do
               for _, db in ipairs(ALL) do
                  local X, Y = sample(da), sample(db, true)
                  local want
                  if RANK[da] and RANK[db] then
                     want = ROWS[name][math.max(RANK[da], RANK[db])]
                  end
                  if want then
                     local R = f(X, Y)
                     assert.equals(want, R.dtype, da .. " " .. db)
                     assert.same({3}, R.shape)
                     checkValues(name, R, function(k)
                        return op(number(X[k]), number(Y[k]))
                     end)
                     computed = computed + 1
                  else
                     expectError(name, refused(name, da, db),
                                 function() return f(X, Y) end)
                  end
               end
            end
            assert.equals(ROWS[name][4] and 16 or 9, computed)
         end)
   end

   it("of bool compute in int64, except in the logical functions",
      function()
         local M = numlu.array{true, true, false}
         assert.array_equal(numlu.array({2, 2, 0}, {dtype = I}), add(M, M))
         assert.array_equal(numlu.array({0, 0, 0}, {dtype = I}), sub(M, M))
         assert.array_equal(numlu.array({-1, -1, 0}, {dtype = I}), neg(M))
         local N = numlu.logical_and(M, numlu.array{true, false, true})
         assert.array_equal(numlu.array{true, false, false}, N)
         local text = "numlu.logical_and: needs bool operands, got %s; "
            .. "A:ne(0) gives a bool array"
         usage(text:format(F), numlu.logical_and, M, numlu.ones(3))
         usage(text:format("int8"), numlu.logical_and,
               sample "int8", sample "int8")
         usage(text:format(I), numlu.logical_and, M, 1)
         usage("numlu.logical_not: needs bool operands, got complex128; "
                  .. "A:ne(0) gives a bool array", numlu.logical_not,
               sample(Z))
      end)

   it("of int64 wrap around like Lua's integers", function()
      local A = numlu.array({math.maxinteger, math.mininteger},
                            {dtype = I})
      local R = add(A, A)
      assert.equals(I, R.dtype)
      assert.equals(-2, R[1])
      assert.equals(0, R[2])
      assert.equals(math.mininteger, add(A, 1)[1])
      assert.equals(math.maxinteger, sub(A, 1)[2])
   end)

   it("are broadcast by the strict rule", function()
      local col = numlu.array{{1}, {2}, {3}}
      local row = numlu.array{{10, 20}}
      assert.array_equal(numlu.array{{11, 21}, {12, 22}, {13, 23}},
                         add(col, row))
      usage("numlu.add: shapes 3x1 and 2x4 not broadcastable", add, col,
            numlu.ones(2, 4))
      usage("numlu.sub: ndim 2 and 1 differ; use v:expand(1) for a row or "
               .. "v:expand(2) for a column", sub, col, numlu.ones(3))
      local E = add(numlu.zeros(0, 3), numlu.ones(1, 3))
      assert.same({0, 3}, E.shape)
   end)
end)

describe("a Lua scalar", function()
   local scalars = {
      {2, 2, "integer"}, {2.5, 3, "float"}, {4.0, 3, "float"},
      {cmplx(0.5, -1), 4, "complex"},
   }
   for name, op in pairs(OPS) do
      it("is weakly typed on either side: " .. name, function()
         local f = numlu[name]
         for _, dtype in ipairs(ALL) do
            for _, sc in ipairs(scalars) do
               local s, rank, kind = table.unpack(sc)
               local X = sample(dtype, true)
               local want = RANK[dtype]
                  and ROWS[name][math.max(RANK[dtype], rank)]
               if name == "lt" and isStorage[dtype]
                  and dtype ~= "complex64" and kind ~= "complex" then
                  want = B                -- the one storage types take
               end
               if want then
                  local R = f(X, s)
                  assert.equals(want, R.dtype, dtype .. " " .. kind)
                  checkValues(name, R, function(k)
                     return op(number(X[k]), s) end)
                  R = f(s, X)
                  assert.equals(want, R.dtype, kind .. " " .. dtype)
                  checkValues(name, R, function(k)
                     return op(s, number(X[k])) end)
               else
                  local err = refused(name, dtype,
                                      kind == "complex" and Z or dtype,
                                      true)
                  expectError(name, err, function() return f(X, s) end)
                  expectError(name, err, function() return f(s, X) end)
               end
            end
         end
      end)
   end

   it("keeps every digit of an int64 beside int64", function()
      local A = numlu.array({0}, {dtype = I})
      assert.equals(2^53 | 0, sub(add(A, (2^53 | 0) + 1), 1)[1])
      assert.equals((2^53 | 0) + 1, add(A, (2^53 | 0) + 1)[1])
      -- a float makes it float64, as in Lua
      assert.equals(2.0^53, add(A, 2.0^53)[1])
      assert.equals("float", math.type(add(A, 0.0)[1]))
   end)

   it("of a real kind acts on a complex array as s + 0i, like lcomplex",
      function()
         local A = numlu.array{cmplx(1, 0)}
         local r = mul(A, math.huge)[1]
         assert.equals(math.huge, numlu.complex.real(r))
         local im = numlu.complex.imag(r)
         assert.is_true(im ~= im)
      end)

   it("goes through VML in every form", function()
      local V = numlu.linspace(0.5, 3, 2000)
      local two = numlu.full(2000, 2.0)
      -- the base as a scalar is the array filled with it
      assert.array_equal(pow(two, V), pow(2, V))
      assert.array_equal(numlu.hypot(two, V), numlu.hypot(2, V))
      assert.array_equal(numlu.hypot(V, two), numlu.hypot(V, 2))
      assert.array_equal(numlu.atan2(two, V), numlu.atan2(2.0, V))
      assert.array_equal(numlu.atan2(V, two), numlu.atan2(V, 2.0))
      -- a scalar exponent: exact for whole numbers
      local K = numlu.seq(-5, 5, {dtype = I})
      local C = pow(K, 3)
      assert.equals(F, C.dtype)
      for k = 1, #K do assert.equals(K[k]^3, C[k]) end
      assert.equals(Z, pow(K, cmplx(2, 1)).dtype)
      assert.equals(Z, pow(numlu.array{cmplx(1, 1)}, 3).dtype)
      -- a real base with a complex exponent and the other way round
      assert.allclose(numlu.array{cmplx(0, 2)},
                      pow(numlu.array{cmplx(1, 1)}, 2), {atol = 1e-15})
   end)

   it("alone, a Boolean, a string or nil is no operand", function()
      usage("numlu.add: A and B are both Lua values; at least one must be "
               .. "an array", add, 1, cmplx(1, 2))
      for _, v in ipairs{true, "2", print} do
         usage("bad argument #2 to '?' (numlu.array, number or complex "
                  .. "value expected, got " .. type(v) .. ")", add,
               numlu.ones(2), v)
         usage("bad argument #1 to '?' (numlu.array, number or complex "
                  .. "value expected, got " .. type(v) .. ")", add, v,
               numlu.ones(2))
      end
      usage("bad argument #2 to '?' (numlu.array, number or complex value "
               .. "expected, got nil)", add, numlu.ones(2), nil)
      usage("bad argument #2 to '?' (numlu.array expected, got a plain "
               .. "table; use numlu.array{...})", add, numlu.ones(2), {1, 2})
   end)
end)

describe("one operand", function()
   it("gives the dtype of the catalog", function()
      local rows = {
         neg = {I, I, F, Z}, abs = {I, I, F, F}, sqrt = {F, F, F, Z},
         exp = {F, F, F, Z}, erf = {F, F, F, nil}, floor = {I, I, F, nil},
         angle = {F, F, F, F},
      }
      for name, row in pairs(rows) do
         local f = numlu[name]
         for _, dtype in ipairs(ALL) do
            local X = sample(dtype)
            local want = RANK[dtype] and row[RANK[dtype]]
            if want then
               assert.equals(want, f(X).dtype, name .. " " .. dtype)
            elseif not row[4] and dtype:find("^complex") then
               usage("numlu." .. name .. NOCOMPLEX, f, X)
            else
               usage(("numlu.%s: %s is a storage type and does not "
                         .. "compute; convert with A:astype(\"%s\")"):format(
                         name, dtype, dtype == "complex64" and Z or F), f, X)
            end
         end
      end
      for _, dtype in ipairs(ALL) do
         assert.equals(B, numlu.isnan(sample(dtype)).dtype)
      end
   end)

   it("computes through own kernels and through VML", function()
      local A = numlu.linspace(0, 2, 5)
      local R, E = sqrt(A), exp(A)
      for k = 1, #A do
         assert.equals(math.sqrt(A[k]), R[k])
         assert.is_true(math.abs(E[k] / math.exp(A[k]) - 1) < 1e-15)
      end
   end)

   it("is an array; a Lua number gets the hint", function()
      usage("numlu.sqrt: the argument is a Lua number; use math.sqrt(x)",
            sqrt, 2)
      usage("bad argument #1 to '?' (numlu.array expected, got number)",
            numlu.erf, 2)
      usage("bad argument #1 to '?' (numlu.array expected, got a plain "
               .. "table; use numlu.array{...})", sqrt, {1, 2})
   end)
end)

describe("{out = A}", function()
   it("is written and returned, without a new buffer", function()
      local A, C = numlu.seq(1, 6), numlu.zeros(6)
      collectgarbage()     -- no array of an earlier test is freed meanwhile
      local live = numlu.memstats().live_buffers
      local R = add(A, 1, {out = C})
      assert.is_true(rawequal(R, C))
      assert.equals(live, numlu.memstats().live_buffers)
      assert.array_equal(numlu.seq(2, 7), C)
      assert.is_true(rawequal(A, neg(A, {out = A})))
      assert.array_equal(numlu.seq(-1, -6, -1), A)
      -- an empty table and nil give a new array
      assert.is_false(rawequal(A, neg(A, {})))
      assert.is_false(rawequal(A, neg(A, nil)))
      -- the reference of the call is gone again
      assert.equals(1, numlu.__testrefs(A))
      assert.equals(1, numlu.__testrefs(C))
   end)

   it("takes the result by same_kind", function()
      for _, name in ipairs{"add", "div", "lt", "mul"} do
         local f = numlu[name]
         for _, da in ipairs(COMPUTE) do
            local want = ROWS[name][RANK[da]]
            for _, dout in ipairs(want and ALL or {}) do
               local X, Y = sample(da), sample(da, true)
               local O = numlu.zeros(3, {dtype = dout})
               if RANK[dout] and RANK[want] <= RANK[dout] then
                  assert.is_true(rawequal(O, f(X, Y, {out = O})))
                  assert.equals(dout, O.dtype)
                  assert.array_equal(f(X, Y):astype(dout), O)
               else
                  usage(("numlu.%s: option 'out' is an array of dtype %s, "
                            .. "which does not take the %s result%s"):format(
                            name, dout, want, isStorage[dout]
                            and ": a storage type meets only its own dtype"
                            or ""),
                        f, X, Y, {out = O})
                  assert.array_equal(numlu.zeros(3, {dtype = dout}), O)
               end
            end
         end
      end
   end)

   it("computes in the dtype of the result, not in that of out", function()
      local A = numlu.array({math.maxinteger}, {dtype = I})
      -- wraps in int64, then converted
      assert.equals(-2.0^63, add(A, 1, {out = numlu.zeros(1)})[1])
      assert.equals(2.0^63, add(A, 1.0, {out = numlu.zeros(1)})[1])
   end)

   it("converts long and strided results, own kernels and VML", function()
      local n = 2 * 1024 + 37                    -- more than two pieces
      local X = numlu.seq(1, 2 * n):reshape(2, n)
      local K = numlu.seq(1, n, {dtype = I})
      for _, name in ipairs{"add", "pow", "hypot"} do
         local f = numlu[name]
         local want = f(X, 2):astype(Z)
         local O = numlu.zeros(2, n, {dtype = Z})
         f(X, 2, {out = O})
         assert.array_equal(want, O)
         -- a row of a larger array, backwards, from a row
         local P = numlu.zeros(3, 2 * n, {dtype = Z})
         f(X(2, ":"), 2, {out = P(2, {2 * n, 2, -2})})
         assert.array_equal(want(2, ":"), P(2, {2 * n, 2, -2}))
         assert.is_true(P(1, ":"):equal(numlu.zeros(2 * n, {dtype = Z})))
         assert.is_true(P(2, {1, 2 * n, 2})
                           :equal(numlu.zeros(n, {dtype = Z})))
         -- a contiguous column of int64 with a converted operand
         local Q = numlu.zeros(n, {dtype = Z})
         f(K, X(1, ":"), {out = Q})
         assert.array_equal(f(K:astype(F), X(1, ":"):copy()):astype(Z), Q)
      end
      -- operands of different element sizes
      local L = numlu.concat({numlu.ones(n, {dtype = B}),
                              numlu.zeros(n, {dtype = B})})
      local V = numlu.linspace(1, 2, 2 * n)
      for _, name in ipairs{"add", "hypot"} do
         local f = numlu[name]
         local Q = numlu.zeros(2 * n, {dtype = Z})
         assert.array_equal(f(L, V):astype(Z), f(L, V, {out = Q}))
         assert.array_equal(f(V, L):astype(Z), f(V, L, {out = Q}))
      end
      local O = numlu.zeros(n, {dtype = Z})
      exp(numlu.linspace(0, 1, n), {out = O})
      assert.array_equal(exp(numlu.linspace(0, 1, n)):astype(Z), O)
      add(K, 1, {out = O})
      for k = 1, n, 97 do assert.is_true(O[k] == cmplx(k + 1, 0)) end
   end)

   it("may share memory with the operands", function()
      for _, f in ipairs{add, numlu.hypot} do
         local A = numlu.linspace(1, 9, 3000)
         local n = #A
         local C = A:copy()
         f(A({1, n - 1}), A({2, n}), {out = A({2, n})})
         assert.array_equal(f(C({1, n - 1}), C({2, n})), A({2, n}))
         assert.equals(C[1], A[1])
         A = C:copy()
         f(A, A({n, 1, -1}), {out = A})
         assert.array_equal(f(C, C({n, 1, -1})), A)
         A = C:copy()
         f(1.5, A, {out = A})
         assert.array_equal(f(1.5, C), A)
         assert.equals(1, numlu.__testrefs(A))
      end
      -- a stretched operand that is a column of out
      local M = numlu.array{{1, 2}, {3, 4}}
      sub(M, M(":", {1, 1}), {out = M})
      assert.array_equal(numlu.array{{0, 1}, {0, 1}}, M)
      -- a bool result into the int64 operand itself
      local J = numlu.array({3, 1, 2}, {dtype = I})
      lt(J, 3, {out = J})
      assert.array_equal(numlu.array({0, 1, 1}, {dtype = I}), J)
   end)

   it("has exactly the shape of the result", function()
      local A = numlu.ones(2, 3)
      local text = "numlu.add: option 'out' has shape %s, the result has "
         .. "shape 2x3"
      for _, s in ipairs{{{3, 2}, "3x2"}, {{1, 3}, "1x3"}, {{6}, "6"},
                         {{2, 3, 1}, "2x3x1"}, {{0, 3}, "0x3"},
                         {{2, 1}, "2x1"}, {{2, 4}, "2x4"}} do
         usage(text:format(s[2]), add, A, 1, {out = numlu.zeros(s[1])})
      end
      -- out is no operand of the broadcast, as it would be in NumPy
      usage("numlu.add: option 'out' has shape 2x3, the result has shape "
               .. "1x3", add, numlu.ones(1, 3), 1, {out = A})
      usage("numlu.neg: option 'out' has shape 2x3, the result has shape 3",
            neg, numlu.ones(3), {out = A})
      add(numlu.ones(2, 1), numlu.ones(1, 3), {out = A})
      assert.array_equal(numlu.full(2, 3, 2.0), A)
      local E = numlu.zeros(0)
      assert.is_true(rawequal(E, add(E, 1, {out = E})))
   end)

   it("is an array that can be written", function()
      local A = numlu.ones(3)
      usage("numlu.add: option 'out' is a read-only array; A:copy() gives "
               .. "one that can be written", add, A, 1,
            {out = A:readonly()})
      local C = numlu.zeros(3)
      C:free()
      usage("numlu.add: option 'out' is an array that has been released "
               .. "(A:free(), <close> or its finalizer)", add, A, 1,
            {out = C})
      usage("numlu.neg: option 'out' must be an array, got number",
            neg, A, {out = 1})
      usage("numlu.add: unknown option 'dtype' (allowed: out)", add, A, 1,
            {dtype = F})
      usage("bad argument #3 to '?' (options table expected, got "
               .. "numlu.array)", add, A, 1, A)
      usage("bad argument #2 to '?' (options table expected, got "
               .. "numlu.array)", neg, A, A)
      assert.array_equal(numlu.ones(3), A)
   end)
end)

describe("memory", function()
   local function garbage(fn) setmetatable({}, {__gc = fn}) end
   after_each(function()
      failAlloc(0)
      collectgarbage()
   end)

   it("missing for the result or a copy of an operand is an error",
      function()
         local A = numlu.linspace(1, 9, 3000)
         local C = A:copy()
         collectgarbage()
         local base = numlu.memstats()
         garbage(function() failAlloc(1) end)
         failAlloc(1)
         usage("numlu.add: not enough memory for an array of shape 3000 of "
                  .. "float64", add, A, 1)
         for _, f in ipairs{add, numlu.hypot} do
            local V, W = A({1, 2999}), A({2, 3000})
            garbage(function() failAlloc(1) end)
            failAlloc(1)
            local ok, msg = pcall(f, V, 1, {out = W})
            assert.is_false(ok)
            assert.matches("not enough memory for the temporary memory of "
                              .. "the call (buffers, or a copy of an operand "
                              .. "that shares memory with option 'out')",
                           msg, 1, true)
         end
         assert.array_equal(C, A)
         assert.equals(1, numlu.__testrefs(C))
         collectgarbage()
         local after = numlu.memstats()
         assert.equals(base.live_bytes, after.live_bytes)
         assert.equals(base.live_buffers, after.live_buffers)
      end)

   it("stays valid when a finalizer releases the arrays of the call",
      function()
         -- the emergency collection for the copy of an operand
         local A = numlu.seq(1, 3000)
         local W = A({2, 3000})
         garbage(function() free(W) free(A) end)
         failAlloc(1)
         local R = add(A({1, 2999}), 1, {out = W})
         assert.is_true(rawequal(R, W))
         assert.is_false(free(W))
         assert.is_false(free(A))
         -- for the result: the operand is checked again
         local B1 = numlu.ones(3)
         garbage(function() free(B1) end)
         failAlloc(1)
         usage("numlu.add: argument #2 is an array that has been released "
                  .. "(A:free(), <close> or its finalizer)", add, 1, B1)
      end)

   it("of a loop with {out} does not grow", function()
      local A = numlu.ones(1000)
      collectgarbage()
      local since = numlu.memstats().since_gc
      for _ = 1, 100 do mul(A, 1.0, {out = A}) end
      assert.equals(since, numlu.memstats().since_gc)
   end)
end)

describe("the memory of a reduction", function()
   local sum = numlu.sum
   local function garbage(fn) setmetatable({}, {__gc = fn}) end
   after_each(function()
      failAlloc(0)
      collectgarbage()
   end)

   it("missing is an error, and nothing is written", function()
      local A = numlu.linspace(1, 9, 3000):reshape(30, 100)
      local C = A:copy()
      collectgarbage()
      local base = numlu.memstats()
      garbage(function() failAlloc(1) end)
      failAlloc(1)
      usage("numlu.sum: not enough memory for an array of shape 100 of "
               .. "float64", sum, A, 1)
      garbage(function() failAlloc(1) end)
      failAlloc(1)
      usage("numlu.sum: not enough memory for an array of shape 1x1 of "
               .. "float64", sum, A, {keepdims = true})
      garbage(function() failAlloc(1) end)
      failAlloc(1)
      usage("numlu.sum: not enough memory for a temporary array of the size "
               .. "of option 'out', which shares memory with the array",
            sum, A, 2, {out = A(":", 7)})
      -- the second of the two arrays
      garbage(function() failAlloc(1) end)
      failAlloc(2)
      usage("numlu.minloc: not enough memory for an array of shape 1x1 of "
               .. "int64", numlu.minloc, A, {keepdims = true})
      -- {out} in the mask
      failAlloc(0)
      local M, none = A:gt(0), A:gt(5)
      garbage(function() failAlloc(1) end)
      failAlloc(1)
      usage("numlu.all: not enough memory for a temporary array of the size "
               .. "of option 'out', which shares memory with the array or "
               .. "the mask", numlu.all, none, 2,
            {out = M(":", 7), mask = M})
      failAlloc(0)
      assert.is_true(M:all())
      collectgarbage()                          -- the view of option out
      assert.equals(1, numlu.__testrefs(M))
      M:free()
      none:free()
      assert.array_equal(C, A)
      assert.equals(1, numlu.__testrefs(C))
      collectgarbage()
      local after = numlu.memstats()
      assert.equals(base.live_bytes, after.live_bytes)
      assert.equals(base.live_buffers, after.live_buffers)
   end)

   it("missing is an error of a cumulative function", function()
      local A = numlu.linspace(1, 9, 3000):reshape(30, 100)
      local C = A:copy()
      local cumsum = numlu.cumsum
      collectgarbage()
      local base = numlu.memstats()
      garbage(function() failAlloc(1) end)
      failAlloc(1)
      usage("numlu.cumsum: not enough memory for an array of shape 30x100 "
               .. "of float64", cumsum, A, 1)
      garbage(function() failAlloc(1) end)
      failAlloc(1)
      usage("numlu.cumsum: not enough memory for a temporary array of the "
               .. "size of option 'out', which shares memory with the array",
            cumsum, A, 2, {out = A({30, 1, -1}, ":")})
      failAlloc(0)
      assert.array_equal(C, A)
      collectgarbage()
      assert.equals(base.live_bytes, numlu.memstats().live_bytes)
      -- in the array itself nothing is allocated
      failAlloc(1)
      assert.is_true(rawequal(A, cumsum(A, 1, {out = A})))
      failAlloc(0)
      assert.array_equal(cumsum(C, 1), A)
      -- the emergency collection makes room for the temporary array
      local V = C:copy()
      failAlloc(1)
      cumsum(V, 2, {out = V({30, 1, -1}, ":")})
      failAlloc(0)
      assert.array_equal(cumsum(C, 2), V({30, 1, -1}, ":"))
      assert.equals(1, numlu.__testrefs(A))
      assert.equals(1, numlu.__testrefs(C))
      assert.equals(1, numlu.__testrefs(cumsum(C, 2)))
   end)

   it("is not needed for a Lua value and for {out}", function()
      local A, S = numlu.ones(30, 100), numlu.zeros(100)
      failAlloc(1)
      assert.equals(3000.0, sum(A))
      assert.equals(1, numlu.minloc(A))
      assert.is_true(rawequal(S, sum(A, 1, {out = S})))
      failAlloc(0)
      assert.array_equal(numlu.full(100, 30), S)
      assert.equals(1, numlu.__testrefs(A))
      assert.equals(1, numlu.__testrefs(S))
      assert.equals(1, numlu.__testrefs(sum(A, 1)))
      assert.equals(1, numlu.__testrefs(A))
   end)

   it("stays valid when a finalizer releases the arrays of the call",
      function()
         -- the emergency collection for the temporary array
         local A = numlu.ones(30, 100)
         local W = A(":", 7)
         garbage(function() free(W) free(A) end)
         failAlloc(1)
         assert.is_true(rawequal(W, sum(A, 2, {out = W})))
         assert.is_false(free(W))
         assert.is_false(free(A))
         -- for the result: the array is checked again
         local C = numlu.ones(3, 4)
         garbage(function() free(C) end)
         failAlloc(1)
         usage("numlu.sum: argument #1 is an array that has been released "
                  .. "(A:free(), <close> or its finalizer)", sum, C, 1)
      end)
end)

describe("the memory of sorting and searching", function()
   local sort, argsort, unique = numlu.sort, numlu.argsort, numlu.unique
   local function garbage(fn) setmetatable({}, {__gc = fn}) end
   after_each(function()
      failAlloc(0)
      collectgarbage()
   end)

   -- allocation number n of the call and the one after the emergency
   -- collection fail
   local function without(n, text, f, ...)
      collectgarbage()
      garbage(function() failAlloc(1) end)
      failAlloc(n)
      usage(text, f, ...)
      failAlloc(0)
   end

   it("missing is an error, and nothing stays behind", function()
      local A = numlu.linspace(9, 1, 3000):reshape(30, 100)
      local C = A:copy()
      collectgarbage()
      local base = numlu.memstats()
      without(1, "numlu.sort: not enough memory for an array of shape 30x100 "
                 .. "of float64", sort, A, 1)
      without(2, "numlu.sort: not enough memory to sort an axis of length 30",
              sort, A, 1)
      without(1, "numlu.argsort: not enough memory for an array of shape "
                 .. "30x100 of int64", argsort, A, 2)
      without(2, "numlu.argsort: not enough memory to sort an axis of length "
                 .. "100", argsort, A, 2)
      without(1, "numlu.unique: not enough memory for an array of shape 3000 "
                 .. "of float64", unique, A)
      without(2, "numlu.unique: not enough memory to sort 3000 elements",
              unique, A)
      without(1, "numlu.searchsorted: not enough memory for an array of "
                 .. "shape 30x100 of int64", numlu.searchsorted,
              numlu.ones(3), A)
      without(1, "numlu.diff: not enough memory for an array of shape 29x100 "
                 .. "of float64", numlu.diff, A, 1)
      -- unique: the smaller result
      without(3, "numlu.unique: not enough memory for an array of shape 1 of "
                 .. "float64", unique, numlu.ones(3000))
      assert.array_equal(C, A)
      assert.equals(1, numlu.__testrefs(A))
      collectgarbage()
      local after = numlu.memstats()
      assert.equals(base.live_bytes, after.live_bytes)
      assert.equals(base.live_buffers, after.live_buffers)
   end)

   it("is given back, and the references too", function()
      local A = numlu.linspace(9, 1, 3000):reshape(30, 100)
      local s = numlu.linspace(1, 9, 3000)
      collectgarbage()
      local base = numlu.memstats()
      for _, R in ipairs{sort(A, 1), sort(A, 2), argsort(A, 1),
                         argsort(A, 2), unique(A), unique(A:lt(5)),
                         numlu.searchsorted(s, A), numlu.diff(A, 1),
                         numlu.diff(A, 2)} do
         assert.equals(1, numlu.__testrefs(R))
         R:free()
      end
      assert.equals(1500, s:searchsorted(s[1500]))
      collectgarbage()
      assert.equals(1, numlu.__testrefs(A))
      assert.equals(1, numlu.__testrefs(s))
      local after = numlu.memstats()
      assert.equals(base.live_bytes, after.live_bytes)
      assert.equals(base.live_buffers, after.live_buffers)
   end)

   it("is not needed to look for a number", function()
      local s = numlu.linspace(1, 9, 3000)
      failAlloc(1)
      assert.equals(3000, s:searchsorted(9.0))
      failAlloc(0)
   end)

   it("stays valid when a finalizer releases the arrays of the call",
      function()
         -- the emergency collection for the memory to sort in
         for _, f in ipairs{sort, argsort} do
            local A = numlu.linspace(9, 1, 3000)
            local want = f(A, 1)
            collectgarbage()
            garbage(function() free(A) end)
            failAlloc(2)
            assert.array_equal(want, f(A, 1))
            assert.is_false(free(A))
         end
         local A = numlu.linspace(9, 1, 3000)
         collectgarbage()
         garbage(function() free(A) end)
         failAlloc(2)
         assert.equals(3000, #unique(A))
         assert.is_false(free(A))
         -- for the result: the array is checked again
         for name, f in pairs{sort = sort, argsort = argsort,
                              unique = unique, diff = numlu.diff,
                              searchsorted = function(X)
                                 return numlu.searchsorted(X, X)
                              end} do
            local X = numlu.ones(4)
            garbage(function() free(X) end)
            failAlloc(1)
            usage(("numlu.%s: argument #1 is an array that has been released "
                      .. "(A:free(), <close> or its finalizer)"):format(name),
                  f, X)
         end
      end)
end)

describe("the memory of take, put, pack, nonzero and masks", function()
   local take, put, pack = numlu.take, numlu.put, numlu.pack
   local nonzero = numlu.nonzero
   local refs = numlu.__testrefs
   local INT, BOOL = {dtype = "int64"}, {dtype = "bool"}
   local function garbage(fn) setmetatable({}, {__gc = fn}) end
   after_each(function()
      failAlloc(0)
      collectgarbage()
   end)

   -- allocation number n of the call and the one after the emergency
   -- collection fail
   local function without(n, text, f, ...)
      collectgarbage()
      garbage(function() failAlloc(1) end)
      failAlloc(n)
      usage(text, f, ...)
      failAlloc(0)
   end

   it("missing is an error, and nothing is written", function()
      local A = numlu.linspace(1, 9, 3000):reshape(30, 100)
      local x = numlu.array({3, 1, 2, 4}, INT)
      local m = numlu.array{true, false, true, true}
      local C, c, d = A:copy(), x:copy(), m:copy()
      local M = A:gt(3)
      local x1, x2 = x({1, 3}), x({2, 4})
      local m1, m2 = m({1, 3}), m({2, 4})
      collectgarbage()
      local base = numlu.memstats()
      without(1, "numlu.take: not enough memory for an array of shape 2 of "
                 .. "int64", take, A, {1, 2})            -- the indices
      without(2, "numlu.take: not enough memory for an array of shape 30x2 "
                 .. "of float64", take, A, {1, 2}, 2)
      without(1, "numlu.take: not enough memory for an array of shape 4x100 "
                 .. "of float64", take, A, x, 1)
      without(1, "numlu.pack: not enough memory for an array of shape "
                 .. M:count() .. " of float64", pack, A, M)
      for n = 1, 2 do
         without(n, "numlu.nonzero: not enough memory for an array of shape "
                    .. M:count() .. " of int64", nonzero, M)
      end
      without(1, "numlu.put: not enough memory for an array of shape 2 of "
                 .. "int64", put, A, {1, 2}, 5)
      local copies = "numlu.put: not enough memory for a copy of the indices "
         .. "or the values, which share memory with the array"
      without(1, copies, put, x, x1, 1)
      without(2, copies, put, x, {1, 2, 3, 4}, x)
      without(1, copies, put, x, x1, x2)
      without(2, copies, put, x, x1, x2)
      local shares = ", which shares memory with the "
      without(1, "A:fill: not enough memory for a copy of the mask" .. shares
                 .. "array", m1.fill, m1, false, {mask = m2})
      without(1, "A:assign: not enough memory for a copy of the source or "
                 .. "the mask" .. shares .. "target (shape 3 of bool)",
              m1.assign, m1, numlu.zeros(3, BOOL), {mask = m2})
      without(1, "A:assign: not enough memory for a copy of the source or "
                 .. "the mask" .. shares .. "target (shape 3 of int64)",
              x1.assign, x1, x2, {mask = numlu.array{true, true, true}})
      assert.array_equal(C, A)
      assert.array_equal(c, x)
      assert.array_equal(d, m)
      collectgarbage()
      assert.same({1, 3, 3}, {refs(A), refs(x), refs(m)})
      local after = numlu.memstats()
      assert.equals(base.live_bytes, after.live_bytes)
      assert.equals(base.live_buffers, after.live_buffers)
   end)

   it("is given back, and the references too", function()
      local A = numlu.linspace(1, 9, 3000):reshape(30, 100)
      local idx = numlu.array({3, 1, 2, 30}, INT)
      local M = A:gt(3)
      collectgarbage()
      local base = numlu.memstats()
      for _, R in ipairs{take(A, {1, 2}), take(A, idx), take(A, idx, 1),
                         take(A, {1, 2}, 2), pack(A, M), nonzero(M),
                         select(2, nonzero(A))} do
         assert.equals(1, refs(R))
         R:free()
      end
      put(A, idx, 3)
      put(A, {4, 5, 6, 7}, idx)
      put(A, {4, 5}, A({1, 2}, 1))
      put(idx, idx({1, 2}), 4)
      A:fill(1, {mask = M})
      A:assign(A, {mask = M})
      A(":", {1, 99}):assign(A(":", {2, 100}), {mask = M(":", {2, 100})})
      M:fill(false, {mask = M})
      -- errors after the arrays were held
      usage("numlu.take: idx[2] is 0: indices count from 1", take, A, {1, 0})
      usage("numlu.put: idx[2] is 0: indices count from 1", put, A, {1, 0},
            1)
      collectgarbage()
      assert.same({1, 1, 1}, {refs(A), refs(idx), refs(M)})
      local after = numlu.memstats()
      assert.equals(base.live_bytes, after.live_bytes)
      assert.equals(base.live_buffers, after.live_buffers)
   end)

   it("is not needed without a copy", function()
      local A, C = numlu.ones(30, 100), numlu.zeros(30, 100)
      local idx, M = numlu.array({3, 1}, INT), A:eq(1)
      local two = numlu.array{5, 6}
      collectgarbage()
      failAlloc(1)
      put(A, idx, 4)
      put(A, idx, two)
      C:fill(7, {mask = M})
      C:assign(A, {mask = M})
      failAlloc(0)
      assert.equals(6.0, C[1])
      assert.equals(5.0, C[3])
   end)

   it("stays valid when a finalizer releases the arrays of the call",
      function()
         -- for the copy of the indices
         local x = numlu.array({3, 1, 2, 4}, INT)
         local V, idx = x({1, 4}), x({1, 2})
         garbage(function() free(V) free(idx) end)
         failAlloc(1)
         put(V, idx, 9)
         assert.is_false(free(V))
         assert.same({9, 1, 9, 4}, x:totable())
         assert.equals(1, refs(x))
         -- for the copy of the mask
         local m = numlu.array{true, false, true, true}
         local m1, m2 = m({1, 3}), m({2, 4})
         garbage(function() free(m1) free(m2) end)
         failAlloc(1)
         m1:fill(false, {mask = m2})
         assert.same({true, false, false, true}, m:totable())
         assert.equals(1, refs(m))
         -- for the result: the arrays are checked again
         for name, f in pairs{take = take, pack = pack, nonzero = nonzero} do
            local X = numlu.ones(4, BOOL)
            local other = name == "take" and numlu.ones(2, INT)
               or name == "pack" and X or nil
            garbage(function() free(X) end)
            failAlloc(1)
            usage(("numlu.%s: argument #1 is an array that has been released "
                      .. "(A:free(), <close> or its finalizer)"):format(name),
                  f, X, other)
         end
      end)

   it("holds as many elements as were counted when a finalizer changes the "
         .. "mask", function()
      for _, later in ipairs{0, 1, 5, 6} do      -- 3 are true when counted
         local A = numlu.linspace(1, 6, 6)
         local m = numlu.array{true, false, false, true, false, true}
         local function change()
            for k = 1, 6 do
               m[k] = k <= later
            end
         end
         local want = {0.0, 0.0, 0.0}
         for k = 1, math.min(3, later) do
            want[k] = k + 0.0
         end
         garbage(change)
         failAlloc(1)
         assert.same(want, A:pack(m):totable())
         m:assign(numlu.array{true, false, false, true, false, true})
         garbage(change)
         failAlloc(1)
         for k = 1, 3 do
            want[k] = math.tointeger(want[k])
         end
         assert.same(want, m:nonzero():totable())
      end
   end)

   it("keeps the indices checked when a finalizer changes them", function()
      -- while take makes its result
      local A = numlu.linspace(1, 6, 6)
      local idx = numlu.array({1, 2, 3}, INT)
      garbage(function() idx[3] = 7 end)
      failAlloc(1)
      usage("numlu.take: idx[3] is 7: the array has 6 elements", take, A,
            idx)
      -- while put copies the values
      idx[3] = 3
      garbage(function() idx[2] = 0 end)
      failAlloc(1)
      usage("numlu.put: idx[2] is 0: indices count from 1", put, A, idx,
            A({2, 4}))
      assert.array_equal(numlu.linspace(1, 6, 6), A)
   end)
end)

describe("numlu.blas", function()
   local refs = numlu.__testrefs

   it("allocates nothing and gives its references back", function()
      local A, D, C = numlu.eye(3), numlu.ones(3, 3), numlu.zeros(3, 3)
      local x, y = numlu.ones(3), numlu.seq(1, 3)
      local calls = {
         {"gemm", A, D, C}, {"gemv", A, x, y}, {"ger", A, x, y},
         {"dot", x, y}, {"axpy", x, y}, {"copy", x, y}, {"scal", x, 2},
         {"nrm2", x}, {"asum", x}, {"iamax", x},
         -- the lengths do not fit, a wrong option, a complex scalar
         {"gemm", A, D, numlu.ones(2, 3), fails = true},
         {"axpy", x, y, {alpha = 1}, fails = true},
         {"scal", x, cmplx(1, 1), fails = true},
      }
      for _, c in ipairs(calls) do
         local before = numlu.memstats()
         failAlloc(1)
         local ok, msg = pcall(numlu.blas[c[1]], table.unpack(c, 2))
         failAlloc(0)
         local after = numlu.memstats()
         assert.equals(not c.fails, ok, msg)
         assert.equals(before.live_bytes, after.live_bytes)
         assert.equals(before.since_gc, after.since_gc)
         for k = 2, #c do
            if numlu.isarray(c[k]) then
               assert.equals(1, refs(c[k]))
            end
         end
      end
   end)
end)

describe("numlu.lapack", function()
   local lapack, refs = numlu.lapack, numlu.__testrefs
   local INT = {dtype = "int64"}
   local function garbage(fn) setmetatable({}, {__gc = fn}) end
   after_each(function()
      failAlloc(0)
      collectgarbage("restart")
      collectgarbage()
   end)

   -- The name, what the call allocates in this order, the arguments
   local function calls()
      local CPLX = {dtype = "complex128"}
      local A, C = numlu.eye(3), numlu.eye(3, CPLX)
      local b, p = numlu.ones(3), numlu.array({1, 2, 3}, INT)
      local work = "the workspace of the routine"
      local i, d, z = "an array of shape 3 of int64",
         "an array of shape 3 of float64", "an array of shape 3 of complex128"
      local zz = "an array of shape 3x3 of complex128"
      return {{"gesv", {i}, A, b}, {"getrf", {i}, A},
              {"getrs", {work}, A, p, b}, {"getri", {work}, A, p},
              {"potrf", {}, A}, {"potrs", {}, A, b}, {"trtrs", {}, A, b},
              {"lange", {work}, A, "I"}, {"lange", {}, A, "1"},
              {"geev", {d, d, "an array of shape 3x3 of float64", work}, A,
               {jobvr = "V"}},
              {"geev", {z, work}, C}, {"syevd", {d, work}, A, {jobz = "V"}},
              {"heevd", {d, work}, C},
              -- these change A, so each has its own
              {"gesdd", {d, work}, numlu.eye(3)},
              {"gesdd", {d, zz, zz, work}, numlu.eye(3, CPLX),
               {jobz = "S"}},
              {"gelsd", {d, work}, numlu.eye(3), b},
              {"geqrf", {z, work}, numlu.eye(3, CPLX)},
              {"orgqr", {work}, numlu.eye(3), numlu.zeros(3)},
              {"ungqr", {work}, numlu.eye(3, CPLX), numlu.zeros(3, CPLX)}}
   end

   local function released(c)
      for k = 3, #c do
         if numlu.isarray(c[k]) then
            assert.equals(1, refs(c[k]))
         end
      end
   end

   it("gives its references and its workspace back", function()
      collectgarbage()
      collectgarbage("stop")
      for _, c in ipairs(calls()) do
         local before = numlu.memstats().live_bytes
         local r = table.pack(lapack[c[1]](table.unpack(c, 3)))
         local got = numlu.memstats().live_bytes - before
         released(c)
         -- what it returns takes as much as arrays made elsewhere
         before = before + got
         for k = 1, r.n do
            if numlu.isarray(r[k]) then
               assert.equals(1, refs(r[k]))
               r[k]:copy()
            end
         end
         assert.equals(numlu.memstats().live_bytes - before, got)
      end
      -- a wrong pivot is found while the arrays are held
      local c = {"getrs", true, numlu.eye(2), numlu.array({1, 3}, INT),
                 numlu.ones(2)}
      local before = numlu.memstats().live_bytes
      assert.is_false(pcall(lapack.getrs, table.unpack(c, 3)))
      assert.is_false(pcall(lapack.getri, c[3], c[4]))
      assert.equals(before, numlu.memstats().live_bytes)
      released(c)
   end)

   it("says so if there is no memory, and has written nothing", function()
      for _, c in ipairs(calls()) do
         local f, name = lapack[c[1]], c[1]
         for n = 1, #c[2] + 1 do
            garbage(function() failAlloc(1) end)
            failAlloc(n)
            local ok, msg = pcall(f, table.unpack(c, 3))
            collectgarbage()                    -- runs what has not run yet
            failAlloc(0)
            assert.equals(n > #c[2], ok, msg)
            if not ok then
               assert.equals(("numlu.lapack.%s: not enough memory for %s")
                                :format(name, c[2][n]), msg)
               assert.array_equal(numlu.eye(3, {dtype = c[3].dtype}), c[3])
            end
            released(c)
         end
         -- one failed attempt alone is made up for by a collection
         for n = 1, #c[2] + 1 do
            failAlloc(n)
            f(table.unpack(c, 3))
            failAlloc(0)
         end
      end
   end)

   it("geev looks for NaN after the last finalizer", function()
      -- while it allocates wr, wi and its workspace
      for n = 1, 3 do
         local A = numlu.eye(3)
         garbage(function() A:set(3, 2, numlu.nan) end)
         failAlloc(n)
         local wr, msg = lapack.geev(A)
         assert.is_nil(wr)
         assert.equals("input contains NaN at (3, 2)", msg)
         assert.equals(1, refs(A))
      end
      -- and the matrix stays while the routine runs
      local A = numlu.eye(3)
      garbage(function() free(A) end)
      failAlloc(3)
      local wr = lapack.geev(A)
      assert.array_equal(numlu.ones(3), wr)
   end)

   it("checks the pivots after the last finalizer", function()
      -- which runs while getrs and getri allocate their workspace
      for _, name in ipairs{"getrs", "getri"} do
         local A, p, b = numlu.eye(3), numlu.array({1, 2, 3}, INT),
            numlu.ones(3)
         garbage(function() p[2] = 1 << 40 end)
         failAlloc(1)
         usage(("numlu.lapack.%s: ipiv[2] is 1099511627776; the pivots of a "
                   .. "matrix with 3 rows lie in 1..3, as "
                   .. "numlu.lapack.getrf returns them"):format(name),
               lapack[name], A, p, name == "getrs" and b or nil)
         assert.array_equal(numlu.eye(3), A)
         assert.array_equal(numlu.ones(3), b)
         -- and the arrays stay while the routine runs
         p[2] = 2
         garbage(function() free(A) free(p) end)
         failAlloc(1)
         assert.equals(0, lapack[name](A, p, name == "getrs" and b or nil))
      end
   end)
end)

describe("numlu.linalg", function()
   local linalg, refs = numlu.linalg, numlu.__testrefs
   local INT, CPLX = {dtype = "int64"}, {dtype = "complex128"}
   after_each(function()
      failAlloc(0)
      collectgarbage("restart")
      collectgarbage()
   end)

   local copy, work = "a copy of an argument", "the workspace"
   local function new(shape, dtype)
      return ("an array of shape %s of %s"):format(shape, dtype)
   end

   -- The name, what the call allocates in this order, the arguments: an
   -- array that lies well and has the dtype is not copied
   local function calls()
      local A, E, C = numlu.eye(3), numlu.eye(3, INT), numlu.eye(3, CPLX)
      local x, i, c = numlu.seq(1, 3), numlu.ones(3, INT),
         numlu.ones(3, CPLX)
      local O, N, OVER = numlu.zeros(3, 3), numlu.full({3, 3}, numlu.nan),
         {overwrite = true}
      local f33, z33 = new("3x3", "float64"), new("3x3", "complex128")
      local f3, z3 = new("3", "float64"), new("3", "complex128")
      return {{"matmul", {f33}, A, A}, {"matmul", {f33, copy}, A, E},
              {"matmul", {f33, copy, copy}, E, A:transpose()},
              {"matmul", {z33, copy}, A, C},
              {"matmul", {f3}, A, x:flip()},
              {"matmul", {z3, copy, copy}, i, C:transpose()},
              {"dot", {}, x, x:flip()}, {"dot", {copy, copy}, i, i},
              {"vdot", {copy}, c, x},
              {"outer", {f33}, x, A(2, ":")}, {"outer", {z33, copy}, c, i},
              {"cross", {f3}, x, x}, {"cross", {z3, copy}, x, c},
              {"trace", {}, A:transpose()}, {"trace", {}, C},
              {"trace", {copy}, E},
              -- on LAPACK: the results, then the pivots, the copy of the
              -- matrix, LAPACK's workspace
              {"solve", {f3, work, work}, A, x},
              {"solve", {f3, work, work}, E, i:flip()},
              {"solve", {z33, work, work}, A, C},
              {"solve", {f3, work}, A, x, OVER},
              {"solve", {f3, work, work}, A:transpose(), x, OVER},
              {"solve", {f3, work, work}, E, x, OVER},
              {"lstsq", {f3, f3, work, work}, A, x},
              {"lstsq", {f33, f3, work}, A, E, OVER},
              {"lstsq", {new("2x3", "float64"), new("2", "float64"), f3,
                         work, work, work}, A(":", {1, 2}), E},
              {"lstsq", {z3, new("2", "float64"), work, work},
               C({1, 2}, ":"), c({1, 2})},
              {"lstsq", {new("1", "float64"), new("1", "float64"), work,
                         work, work}, A(":", {1, 1}), x},
              {"inv", {f33, work, work}, A}, {"inv", {z33, work, work}, C},
              {"inv", {f33, work, work}, A, OVER},
              {"pinv", {f33, work, work, work, work, work}, E},
              {"pinv", {z33, work, work, work, work}, C, OVER},
              {"det", {work, work}, A}, {"det", {work}, C, OVER},
              {"matrix_power", {f33}, A, 0}, {"matrix_power", {f33}, E, 1},
              {"matrix_power", {f33}, A, 2},
              {"matrix_power", {f33, work}, A:transpose(), 2},
              {"matrix_power", {z33, work}, C, 3},
              {"matrix_power", {f33, work, work}, E, 5},
              {"matrix_power", {f33, work, work}, E, -1},
              {"matrix_power", {f33, work, work, work}, A, -2},
              {"matrix_power", {z33, work, work, work, work}, C, -5},
              -- the matrix is computed in one of the results: no copy; lu
              -- needs the pivots and the order of the rows, qr tau and two
              -- workspaces of LAPACK
              {"lu", {f33, f33, f33, work, work}, E:transpose()},
              {"lu", {f33, new("3x2", "complex128"),
                      new("2x2", "complex128"), work, work},
               C(":", {1, 2}), OVER},
              {"lu", {new("2x2", "float64"), new("2x2", "float64"),
                      new("2x3", "float64"), work, work}, A({1, 2}, ":")},
              {"qr", {f33, f33, work, work, work}, A, OVER},
              {"qr", {new("3x2", "float64"), new("2x2", "float64"), work,
                      work, work}, E(":", {1, 2})},
              {"qr", {z33, new("3x2", "complex128"), work, work, work},
               C(":", {1, 2}), {full = true}},
              {"cholesky", {f33}, E}, {"cholesky", {z33}, C, {upper = true}},
              -- svd: the copy, VT and the workspace; eig: the copy, for
              -- float64 what geev returns, and the workspace; eigh computes
              -- in V, without vectors in a copy
              {"svd", {f33, f3, f33, work, work, work}, E},
              {"svd", {z33, f3, z33, work, work}, C, OVER},
              {"svd", {f3, work}, A, {vectors = false, overwrite = true}},
              {"svd", {f3, work, work}, A:transpose(),
               {vectors = false, full = true, overwrite = true}},
              {"svd", {new("3x2", "float64"), new("2", "float64"),
                       new("2x2", "float64"), work, work, work},
               A(":", {1, 2})},
              {"svd", {new("2x2", "float64"), new("2", "float64"), f33,
                       work, work, work}, A({1, 2}, ":"), {full = true}},
              {"eig", {z3, z33, work, work, work}, A},
              {"eig", {z3, z33, work, work}, A, OVER},
              {"eig", {z3, z33, work, work}, C},
              {"eig", {z3, work}, C, {vectors = false, overwrite = true}},
              {"eig", {z3, work, work, work}, E,
               {vectors = false, overwrite = true}},
              {"eigh", {f3, f33, work}, E},
              {"eigh", {f3, z33, work}, C, OVER},
              {"eigh", {f3, work, work}, A, {vectors = false}},
              {"eigh", {f3, work}, C, {vectors = false, overwrite = true}},
              -- norm: a copy of what LAPACK cannot read, and the workspace
              -- of the largest sum of a row; on the singular values these,
              -- the copy and the workspace
              {"norm", {}, x}, {"norm", {}, A, 1}, {"norm", {}, c, 1},
              {"norm", {work}, x:flip()}, {"norm", {work}, i, math.huge},
              {"norm", {work}, A:transpose()},
              {"norm", {}, A({1, 2}, ":"), 1}, {"norm", {work}, A({1, 2}, ":")},
              {"norm", {work}, C, math.huge, OVER},
              {"norm", {work, work}, E, math.huge},
              {"norm", {}, numlu.zeros(0, 3), 2},
              {"norm", {work, work, work}, A, 2},
              {"norm", {work, work}, C, 2, OVER},
              {"cond", {work, work, work}, E}, {"cond", {work, work}, A, OVER},
              {"rank", {work, work, work}, C(":", {1, 2})},
              {"rank", {work, work}, A, {overwrite = true, tol = 2}},
              -- with errors in the data, before the last workspace
              {"solve", {f33, work, work}, O, A},
              {"solve", {f3, work, work}, N, x},
              {"lstsq", {f3, f3, work}, A, x * numlu.nan},
              {"inv", {f33, work}, O}, {"inv", {f33, work}, N},
              {"pinv", {f33, work, work, work, work}, N},
              {"det", {work, work}, O}, {"det", {work, work}, N},
              {"matrix_power", {f33, work, work}, O, -5},
              {"lu", {f33, f33, f33, work, work}, O},
              {"lu", {f33, f33, f33, work, work}, N},
              {"qr", {f33, f33, work}, N}, {"cholesky", {f33}, O},
              {"cholesky", {f33}, N},
              {"svd", {f33, f3, f33, work}, N},
              {"svd", {f33, f3, f33, work, work, work}, N,
               {check_finite = false}},
              {"eig", {z3, z33, work, work, work}, N},
              {"eigh", {f3, f33}, N},
              {"eigh", {f3, work}, N, {vectors = false}},
              {"norm", {}, N}, {"norm", {work, work}, N, 2},
              {"cond", {work, work}, N}, {"rank", {work, work}, N},
              {"cond", {work, work, work}, N, {check_finite = false}}}
   end

   it("gives its references and its copies back", function()
      collectgarbage()
      collectgarbage("stop")
      for _, c in ipairs(calls()) do
         local before, held = numlu.memstats(), {}
         for k = 3, #c do
            held[k] = numlu.isarray(c[k]) and refs(c[k]) or nil
         end
         -- x, res and s of lstsq; what an error left is released at once
         for _, r in pairs{linalg[c[1]](table.unpack(c, 3))} do
            if numlu.isarray(r) then
               assert.equals(1, refs(r))
               r:free()
            end
         end
         assert.equals(before.live_bytes, numlu.memstats().live_bytes)
         assert.equals(before.live_buffers, numlu.memstats().live_buffers)
         for k = 3, #c do
            assert.equals(held[k], held[k] and refs(c[k]))
         end
      end
   end)

   it("says so if there is no memory", function()
      for _, c in ipairs(calls()) do
         local f = linalg[c[1]]
         for n = 1, #c[2] + 1 do
            setmetatable({}, {__gc = function() failAlloc(1) end})
            failAlloc(n)
            local ok, msg = pcall(f, table.unpack(c, 3))
            collectgarbage()                    -- runs what has not run yet
            failAlloc(0)
            assert.equals(n > #c[2], ok, msg)   -- no allocation more
            if not ok then
               assert.equals(("numlu.linalg.%s: not enough memory for %s")
                                :format(c[1], c[2][n]), msg)
            end
         end
         -- one failed attempt alone is made up for by a collection
         for n = 1, #c[2] + 1 do
            failAlloc(n)
            f(table.unpack(c, 3))
            failAlloc(0)
         end
      end
      collectgarbage()
      local before = numlu.memstats().live_bytes
      collectgarbage()
      assert.equals(before, numlu.memstats().live_bytes)
   end)

   it("refuses an argument that a finalizer releases", function()
      local A = numlu.eye(3)
      setmetatable({}, {__gc = function() A:free() end})
      failAlloc(1)                              -- for the new array
      usage("numlu.linalg.matmul: argument #1 is an array that has been "
               .. "released (A:free(), <close> or its finalizer)",
            linalg.matmul, A, numlu.eye(3))
   end)
end)
