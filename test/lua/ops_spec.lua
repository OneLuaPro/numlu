-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- ops_spec.lua - the operators of the arrays (task ops-map; the mapping
-- table of design section 9, #13, #43, #92, #151, #285): + - * / ^ % // and
-- the unary - are the arithmetic functions, & | ~ and the unary ~ the
-- logical ones, with the operands in their order and with the forms that
-- Lua compiles a constant into; ==, <, <= and .. raise an error that names
-- the function to take. What the functions compute is checked in
-- arith_spec.lua, also through the operators, and in mask_spec.lua; z * A
-- with an lcomplex value bit by bit in validation/lcomplex_ops.lua.

require "nlspec"
local numlu = require "numlu"
require "numlu.testing"

local mt = rawget(numlu, "__array_mt")
local cmplx = numlu.complex.cmplx
local I = {dtype = "int64"}

-- f() must raise exactly "<position><text>", the position being the line
-- of this file with the operator
local function usage(text, f)
   local ok, msg = pcall(f)
   assert.is_false(ok, "expected an error")
   local p = msg:match("^[^\n]-ops_spec%.lua:%d+: ")
   assert.is_not_nil(p, msg)
   assert.equals(text, msg:sub(#p + 1))
end

-- the same dtype, shape and elements; NaN equals NaN
local function same(want, R, what)
   assert.is_true(numlu.isarray(R), what)
   assert.equals(want.dtype, R.dtype, what)
   assert.is_true(R:equal(want, {equal_nan = true}), what)
end

local ARITH = {
   {"+", "add", function(a, b) return a + b end},
   {"-", "sub", function(a, b) return a - b end},
   {"*", "mul", function(a, b) return a * b end},
   {"/", "div", function(a, b) return a / b end},
   {"^", "pow", function(a, b) return a ^ b end},
   {"%", "mod", function(a, b) return a % b end},
   {"//", "floordiv", function(a, b) return a // b end},
}
local LOGIC = {
   {"&", "logical_and", function(a, b) return a & b end},
   {"|", "logical_or", function(a, b) return a | b end},
   {"~", "logical_xor", function(a, b) return a ~ b end},
}

describe("the arithmetic operators", function()
   it("are the functions, with the operands in their order", function()
      local n = numlu.array({{7, -5, 3}, {2, 9, -4}}, I)
      local x = numlu.array{{0.5, -2.25, 3}, {1.5, 4, -0.75}}
      local m = numlu.array{{true, true, true}, {true, true, true}}
      for _, o in ipairs(ARITH) do
         local sym, name, op = table.unpack(o)
         for _, A in ipairs{n, x, m} do
            for _, B in ipairs{n, x, m} do
               same(numlu[name](A, B), op(A, B), sym)
            end
            for _, s in ipairs{3, -2, 2.5, 2, 0.5} do
               same(numlu[name](A, s), op(A, s), sym .. " with a number")
               same(numlu[name](s, A), op(s, A), sym .. " of a number")
            end
         end
      end
   end)

   it("take complex arrays and lcomplex values on both sides", function()
      local Z = numlu.array{cmplx(1, -2), cmplx(0.25, 3)}
      local x = numlu.array{2, -0.5}
      local z = cmplx(0.5, 1.5)
      for k = 1, 5 do
         local sym, name, op = table.unpack(ARITH[k])
         same(numlu[name](Z, Z), op(Z, Z), sym)
         same(numlu[name](Z, x), op(Z, x), sym)
         for _, A in ipairs{Z, x} do
            same(numlu[name](A, z), op(A, z), sym .. " with a complex value")
            -- lcomplex gives the call to the array
            same(numlu[name](z, A), op(z, A), sym .. " of a complex value")
         end
      end
   end)

   it("take the constants that Lua compiles into the operation", function()
      local A = numlu.array({7, -5, 3}, I)
      same(numlu.array({8, -4, 4}, I), A + 1)
      same(numlu.array({8, -4, 4}, I), 1 + A)
      same(numlu.array({6, -6, 2}, I), A - 1)
      same(numlu.array({-6, 6, -2}, I), 1 - A)
      same(numlu.array({14, -10, 6}, I), A * 2)
      same(numlu.array({14, -10, 6}, I), 2 * A)
      same(numlu.array{3.5, -2.5, 1.5}, A / 2)
      same(numlu.array({3, -3, 1}, I), A // 2)
      same(numlu.array({1, 1, 1}, I), A % 2)
      same(numlu.array{49, 25, 9}, A ^ 2)
      same(numlu.array{128, 0.03125, 8}, 2 ^ A)
      same(numlu.array{7.5, -4.5, 3.5}, A + 0.5)
      same(numlu.array{-6.5, 5.5, -2.5}, 0.5 - A)
      same(numlu.array{1000007, 999995, 1000003}, 1e6 + A)
   end)

   it("keep the rules for ^ 2 and ^ 0.5 (#165)", function()
      local X = numlu.linspace(0.01, 50, 2000)
      same(X:mul(X), X ^ 2)
      same(X:mul(X), X ^ 2.0)
      same(X:sqrt(), X ^ 0.5)
      for k = 1, #X, 97 do
         assert.equals(math.sqrt(X[k]), (X ^ 0.5)[k])
      end
   end)

   it("have the unary -, whose operand Lua passes twice (#271)", function()
      local A = numlu.array{{1, -2.5}, {0, 4}}
      same(A:neg(), -A)
      same(numlu.array({-3, 4}, I), -numlu.array({3, -4}, I))
      assert.equals(-1 / 0, 1 / (-A)(2, 1))     -- -0.0
      same(numlu.array{cmplx(-1, 2)}, -numlu.array{cmplx(1, -2)})
      -- Lua's precedence: ^ binds closer than the unary -
      same(A:mul(A):neg(), -A ^ 2)
   end)

   it("give new arrays and leave their operands alone", function()
      local A, B = numlu.array{1, 2, 3}, numlu.array{10, 20, 30}
      local C = A
      local R = (A + B) * 2 - B / A
      same(numlu.array{12, 34, 56}, R)
      same(numlu.array{1, 2, 3}, A)
      same(numlu.array{10, 20, 30}, B)
      A = A + 1
      same(numlu.array{2, 3, 4}, A)
      same(numlu.array{1, 2, 3}, C)
   end)

   it("stretch by the strict rule", function()
      local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
      local v = numlu.array{1, 2, 3}
      same(numlu.array{{0, 0, 0}, {3, 3, 3}}, A - v:expand(1))
      usage("numlu.sub: ndim 2 and 1 differ; use v:expand(1) for a row or "
               .. "v:expand(2) for a column", function() return A - v end)
      usage("numlu.add: shapes 2x3 and 3x2 not broadcastable",
            function() return A + A:transpose() end)
   end)

   it("raise the errors of the functions, at the line of the operator",
      function()
         local A = numlu.array({1, 2}, I)
         usage("numlu.floordiv: integer division by 0: B is 0",
               function() return A // 0 end)
         usage("numlu.mod: integer division by 0: B(2) is 0",
               function() return A % numlu.array({3, 0}, I) end)
         local S = numlu.ones(2, {dtype = "float32"})
         usage("numlu.mul: float32 is a storage type and does not compute; "
                  .. "convert with A:astype(\"float64\")",
               function() return 2 * S end)
         usage("numlu.neg: float32 is a storage type and does not compute; "
                  .. "convert with A:astype(\"float64\")",
               function() return -S end)
         local noOrder = ": is not defined for complex values; A:real() and "
            .. "A:abs() give real ones"
         usage("numlu.mod" .. noOrder,
               function() return cmplx(1, 2) % A end)
         usage("numlu.floordiv" .. noOrder,
               function() return A // cmplx(1, 2) end)
         A:free()
         for _, f in ipairs{function() return A + 1 end,
                            function() return -A end} do
            local ok, msg = pcall(f)
            assert.is_false(ok)
            assert.matches("has been released", msg, 1, true)
         end
      end)

   it("name a wrong operand by its side", function()
      local A = numlu.ones(2)
      local takes = "; it takes arrays, numbers and complex values"
      local none = nil
      usage("numlu.add: the right operand of + is nil" .. takes,
            function() return A + none end)
      usage("numlu.sub: the left operand of - is nil" .. takes,
            function() return none - A end)
      usage("numlu.mul: the right operand of * is a Boolean" .. takes,
            function() return A * true end)
      usage("numlu.div: the right operand of / is a string" .. takes,
            function() return A / "2" end)
      usage("numlu.pow: the right operand of ^ is a function" .. takes,
            function() return A ^ print end)
      usage("numlu.mod: the right operand of % is a plain table; use "
               .. "numlu.array{...}", function() return A % {1, 2} end)
      usage("numlu.floordiv: the left operand of // is a plain table; use "
               .. "numlu.array{...}", function() return {1, 2} // A end)
      usage("numlu.sub: the left operand of - is a FILE*" .. takes,
            function() return io.stdout - A end)
      -- the metamethods of strings pass on what is no number
      local ok, msg = pcall(function() return "2" * A end)
      assert.is_false(ok)
      assert.matches("numlu.mul: the left operand of * is a string" .. takes,
                     msg, 1, true)
   end)
end)

describe("the operators of bool arrays", function()
   local M = numlu.array{{true, true}, {false, false}}
   local N = numlu.array{{true, false}, {true, false}}

   it("are the logical functions", function()
      for _, o in ipairs(LOGIC) do
         local sym, name, op = table.unpack(o)
         same(numlu[name](M, N), op(M, N), sym)
         for _, b in ipairs{true, false} do
            same(numlu[name](M, b), op(M, b), sym .. " with a Boolean")
            same(numlu[name](b, M), op(b, M), sym .. " of a Boolean")
         end
         same(numlu[name](M, N({1, 1}, ":")), op(M, N({1, 1}, ":")), sym)
      end
      same(numlu.array{{true, false}, {false, false}}, M & N)
      same(numlu.array{{true, true}, {true, false}}, M | N)
      same(numlu.array{{false, true}, {true, false}}, M ~ N)
      same(numlu.array{{false, false}, {true, true}}, ~M)
      same(M & ~N, M:logical_and(N:logical_not()))
   end)

   it("combine comparisons", function()
      local x = numlu.array{-3, 0.5, 2, 7}
      same(numlu.array{false, true, true, false}, x:gt(0) & x:lt(5))
      same(numlu.array{true, false, false, true}, ~(x:gt(0) & x:lt(5)))
   end)

   it("take nothing but bool", function()
      local A = numlu.array({1, 2}, I)
      local B = numlu.array{true, false}
      local hint = ": needs bool operands, got int64; A:ne(0) gives a bool "
         .. "array"
      usage("numlu.logical_and" .. hint, function() return A & A end)
      usage("numlu.logical_or" .. hint, function() return B | A end)
      usage("numlu.logical_xor" .. hint, function() return A ~ B end)
      usage("numlu.logical_not" .. hint, function() return ~A end)
      local takes = "; it takes bool arrays and Booleans"
      usage("numlu.logical_and: the right operand of & is a number" .. takes,
            function() return B & 1 end)
      usage("numlu.logical_or: the left operand of | is a number" .. takes,
            function() return 1 | B end)
      usage("numlu.logical_xor: the right operand of ~ is a complex value"
               .. takes, function() return B ~ cmplx(1, 0) end)
      usage("numlu.logical_and: the left operand of & is nil" .. takes,
            function() return nil & B end)
      usage("numlu.logical_and: the right operand of & is a plain table; "
               .. "use numlu.array{...}", function() return B & {true} end)
   end)
end)

describe("the comparison operators", function()
   local A, B = numlu.array{1, 2, 3}, numlu.array{1, 2, 3}
   local EQ = "arrays are not compared with == and ~=; A:eq(B) compares "
      .. "the elements, A:equal(B) the whole arrays"
   local LT = "arrays are not compared with < and >; A:lt(B) and A:gt(B) "
      .. "compare the elements"
   local LE = "arrays are not compared with <= and >=; A:le(B) and A:ge(B) "
      .. "compare the elements"

   it("are reserved", function()
      usage(EQ, function() return A == B end)
      usage(EQ, function() return A ~= B end)
      usage(LT, function() return A < B end)
      usage(LT, function() return A > B end)
      usage(LE, function() return A <= B end)
      usage(LE, function() return A >= B end)
   end)

   it("are reserved for an array and a number too, except ==", function()
      usage(LT, function() return A < 2 end)
      usage(LT, function() return 2 < A end)
      usage(LT, function() return A > 2.5 end)
      usage(LE, function() return A <= 2 end)
      usage(LE, function() return 2 <= A end)
      usage(LE, function() return A >= 2.5 end)
      usage(LT, function() return A < cmplx(1, 2) end)
      usage(LE, function() return cmplx(1, 2) <= A end)
   end)

   it("refuse every other userdata, also in the code of others", function()
      usage(EQ, function() return A == io.stdout end)
      usage(EQ, function() return io.stdout ~= A end)
      usage(EQ, function() return A == cmplx(1, 2) end)
      -- lcomplex asks the array
      local ok, msg = pcall(function() return cmplx(1, 2) == A end)
      assert.is_false(ok)
      assert.matches(EQ, msg, 1, true)
      ok, msg = pcall(table.sort, {A, B})
      assert.is_false(ok)
      assert.matches(LT, msg, 1, true)
   end)

   it("have the traps that Lua leaves (#43)", function()
      local C, two = A, 2
      assert.is_true(A == C)
      assert.is_false(A ~= C)
      assert.is_false(A == two)
      assert.is_false(A == nil)
      assert.is_false(rawequal(A, B))
   end)
end)

describe("the operators without a meaning", function()
   local A = numlu.array{1, 2}

   it("name what to take instead of ..", function()
      local text = "arrays are not joined with ..; tostring(A) gives the "
         .. "text of an array, numlu.concat{A, B} joins two arrays"
      usage(text, function() return "A = " .. A end)
      usage(text, function() return A .. "\n" end)
      usage(text, function() return "a" .. "b" .. A .. "c" end)
      usage(text, function() return A .. A end)
      usage(text, function() return 1 .. A end)
      usage(text, function() return cmplx(1, 2) .. A end)
      same(numlu.array{1, 2, 1, 2}, numlu.concat{A, A})
   end)

   it("keep Lua's error for << and >>", function()
      for _, f in ipairs{function() return A << 1 end,
                         function() return 1 >> A end} do
         local ok, msg = pcall(f)
         assert.is_false(ok)
         assert.matches("attempt to perform bitwise operation on a "
                           .. "numlu.array value", msg, 1, true)
      end
   end)
end)

describe("the metamethods called by hand", function()
   it("take no options and raise errors, never more", function()
      local A = numlu.array{1, 2}
      -- the third argument is not {out = A}
      same(numlu.array{2, 3}, mt.__add(A, 1, {out = A}))
      same(numlu.array{-1, -2}, mt.__unm(A, {out = A}))
      same(numlu.array{1, 2}, A)
      for _, name in ipairs{"__add", "__sub", "__mul", "__div", "__pow",
                            "__mod", "__idiv", "__unm", "__band", "__bor",
                            "__bxor", "__bnot", "__eq", "__lt", "__le",
                            "__concat"} do
         assert.is_function(rawget(mt, name), name)
         assert.is_false(pcall(mt[name]), name)
         assert.is_false(pcall(mt[name], 1), name)
         assert.is_false(pcall(mt[name], nil, A), name)
      end
      assert.is_false(pcall(mt.__add, 1, 2))
      assert.is_false(pcall(mt.__band, true, false))
      assert.is_nil(rawget(mt, "__shl"))
      assert.is_nil(rawget(mt, "__shr"))
   end)
end)
