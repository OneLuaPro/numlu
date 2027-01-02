-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- capi_foreign_spec.lua - arrays on the memory of another C module (task
-- capi-foreign, design sections 4 and 6, #56, #108, #192, #205, #227,
-- #267; catalog section 18): the entries fromForeign and lowMemory through
-- the module ownmod (test/lua/ownmod.c), whose release callback counts
-- every call and checks its arguments. Runs against the test copy of the
-- module for numlu.__testfailalloc.

require "nlspec"

local suffix = package.config:sub(1, 1) == "\\" and "\\?.dll" or "/?.so"
package.cpath = os.getenv "NUMLU_TEST_CAPI" .. suffix .. ";"
   .. package.cpath

local numlu = require "numlu"
local own = require "ownmod"
local capi = require "capimod"

local OK, READONLY = 0, 1
local FLOAT64, COMPLEX128 = 9, 11
-- name, element size and alignment of the base type, in the order of the
-- codes of numlu.h
local dtypes = {
   {"bool", 1, 1}, {"int8", 1, 1}, {"uint8", 1, 1}, {"int16", 2, 2},
   {"uint16", 2, 2}, {"int32", 4, 4}, {"uint32", 4, 4}, {"int64", 8, 8},
   {"float32", 4, 4}, {"float64", 8, 8}, {"complex64", 8, 4},
   {"complex128", 16, 8}
}

local function collect()
   collectgarbage()
   collectgarbage()
end

-- Garbage whose finalizer calls fn, made in a coroutine that ends, so
-- that no register keeps it alive
local function garbage(fn)
   coroutine.wrap(function() setmetatable({}, {__gc = fn}) end)()
end

-- Calls f(...), which has to raise, and returns the message; the memory
-- of the one block that f made is released once, before the error
local function refused(f, ...)
   local before = own.stats()
   local ok, msg = pcall(f, ...)
   local after = own.stats()
   assert.is_false(ok, "expected an error")
   assert.equals(before.created + 1, after.created)
   assert.equals(before.released + 1, after.released)
   assert.same({0, 0, 0}, {after.twice, after.wrongdata,
                           after.otherthread})
   return msg
end

local base, old, mode
before_each(function()
   mode = collectgarbage("incremental")
   collect()
   base = numlu.memstats()
   old = numlu.gcoptions()
end)
after_each(function()
   numlu.__testfailalloc(0)
   numlu.gcoptions(old)
   collectgarbage(mode)
   collect()
   -- every block came back, once, with its own pointer
   assert.same({0, 0, 0, 0}, {own.stats().live, own.stats().twice,
                              own.stats().wrongdata,
                              own.stats().otherthread})
   local now = numlu.memstats()
   for _, name in ipairs{"live_buffers", "live_bytes", "foreign_buffers",
                         "foreign_bytes"} do
      assert.equals(base[name], now[name], name)
   end
end)

describe("the elements of a foreign array", function()
   it("lie in column order without strides", function()
      local A = own.make{shape = {3, 4}}
      assert.is_true(numlu.isarray(A))
      assert.equals("float64", A.dtype)
      assert.same({3, 4}, A.shape)
      assert.is_true(A:isfortran())
      assert.equals(8.0, A(2, 3))
      assert.equals(12.0, A[12])
      assert.equals(8.0, capi.get(A, 2, 3))
      local code, t = capi.info(A)
      assert.same({OK, 0, {8, 24}}, {code, t.flags, t.strides})
      assert.equals(24.0, own.make{shape = {2, 3, 4}}(2, 3, 4))
   end)

   -- for every layout: the elements by the definition, read by numlu
   -- (elementwise and with a copy) and by the other module
   it("lie where any strides say", function()
      for _, c in ipairs{
         {{3, 4}, {32, 8}, 0},                  -- by rows
         {{12}, {-8}, 11},                      -- backwards
         {{12}, {-24}, 40},
         {{3, 4}, {8, -24}, 9},                 -- columns backwards
         {{3, 4}, {-8, 24}, 2},                 -- rows backwards
         {{3, 4}, {-8, -24}, 11},               -- both
         {{2, 3, 4}, {-32, 80, -8}, 7},
         {{3, 4}, {8, 40}, 5},                  -- with gaps
         {{3, 3}, {8, 8}, 0},                   -- the same elements in
                                                -- several places
         {{1, 4}, {0, 8}, 0},                   -- stride 0, length 1
         {{4, 1}, {8, 0}, 0},
         {{1, 1}, {-800, 800}, 3},              -- strides never used
      } do
         local shape, strides, offset = c[1], c[2], c[3]
         local A = own.make{shape = shape, strides = strides,
                            offset = offset}
         local B = A:copy()
         assert.same(strides, select(2, capi.info(A)).strides)
         for k = 1, #A do
            local rest, e, idx = k - 1, offset + 1, {}
            for d, len in ipairs(shape) do
               idx[d] = rest % len + 1
               e = e + rest % len * strides[d] // 8
               rest = rest // len
            end
            assert.equals(e, A[k])
            assert.equals(e, B[k])
            assert.equals(e, A(table.unpack(idx)))
            assert.equals(e, capi.get(A, table.unpack(idx)))
         end
      end
   end)

   -- only foreign memory has such strides (#291, #292)
   it("are refused by numlu.blas if several share memory", function()
      local blas = numlu.blas
      local x = own.make{shape = {3}, strides = {0}, offset = 1,
                         flags = READONLY}
      local y, one = numlu.seq(1, 3), numlu.ones(3)
      local text = "numlu.blas.%s: argument %d (%s): its elements share "
         .. "memory (stride 0); use x:copy()"
      for _, c in ipairs{{"dot", 1, "x", x, y}, {"axpy", 1, "x", x, y},
                         {"gemv", 2, "x", numlu.eye(3), x, y},
                         {"nrm2", 1, "x", x}, {"iamax", 1, "x", x}} do
         local ok, msg = pcall(blas[c[1]], table.unpack(c, 4))
         assert.is_false(ok)
         assert.equals(text:format(c[1], c[2], c[3]), msg)
      end
      -- such an array is always read-only (#267)
      local ok, msg = pcall(blas.copy, y, x)
      assert.is_false(ok)
      assert.equals("numlu.blas.copy: argument 2 (y) is read-only; y:copy() "
                       .. "gives an array that can be written", msg)
      assert.same({1.0, 2.0, 3.0}, y:totable())
      assert.equals(12.0, blas.dot(x:copy(), y))
      local A = own.make{shape = {3, 3}, strides = {8, 8}}
      ok, msg = pcall(blas.gemv, A, one, y)
      assert.is_false(ok)
      assert.equals("numlu.blas.gemv: argument 1 (A): its columns share "
                       .. "memory; use A:copy()", msg)
      -- an axis of length 1 has no step
      assert.equals(2.0, blas.nrm2(own.make{shape = {1}, strides = {0},
                                            offset = 1}))
   end)

   it("are copied by numlu.linalg if several share memory", function()
      local linalg = numlu.linalg
      local function same(name, a, b)           -- as with own memory
         local want, r = linalg[name](a:copy(), b:copy()), linalg[name](a, b)
         if numlu.isarray(want) then
            want, r = want:totable(), r:totable()
         end
         assert.same(want, r)
      end
      local x = own.make{shape = {3}, strides = {0}, offset = 1,
                         flags = READONLY}
      local A = own.make{shape = {3, 3}, strides = {8, 8}, flags = READONLY}
      local y = numlu.seq(1, 3)
      for _, name in ipairs{"dot", "vdot", "outer", "cross"} do
         same(name, x, y)
         same(name, y, x)
      end
      same("matmul", x, A)
      same("matmul", A, y)
      same("matmul", A, A)
      assert.equals(linalg.trace(A:copy()), linalg.trace(A))
      -- and by the functions on LAPACK, also with {overwrite = true}
      local over, R = {overwrite = true}, numlu.array{{2, 1, 0}, {0, 1, 0},
                                                      {1, 0, 1}}
      same("solve", R, x)
      same("lstsq", R, x)
      same("lstsq", A, y)
      assert.same(linalg.pinv(A:copy()):totable(),
                  linalg.pinv(A, over):totable())
      assert.equals(linalg.det(A:copy()), linalg.det(A, over))
      assert.same(linalg.matrix_power(A:copy(), 3):totable(),
                  linalg.matrix_power(A, 3):totable())
      for _, name in ipairs{"lu", "qr", "svd", "eig", "eigh"} do
         local want, got = {linalg[name](A:copy())}, {linalg[name](A, over)}
         assert.equals(#want, #got)
         for k = 1, #want do
            assert.same(want[k]:totable(), got[k]:totable())
         end
      end
      assert.same({linalg.cholesky(A:copy())}, {linalg.cholesky(A)})
      for _, ord in ipairs{1, 2, math.huge} do
         assert.equals(x:copy():norm(ord), x:norm(ord))
         assert.equals(A:copy():norm(ord), A:norm(ord, over))
      end
      assert.equals(A:copy():norm(), A:norm())
      assert.equals(linalg.cond(A:copy()), linalg.cond(A, over))
      assert.equals(linalg.rank(A:copy()), linalg.rank(A, over))
      -- trace converts only the diagonal: a copy of 2^58 elements would fail
      local opts = {dtype = 7, shape = {1}, strides = {8}}      -- int64
      local one = own.make(opts)[1]
      opts.shape, opts.strides = {1 << 10, 1 << 48}, {0, 0}
      opts.flags = READONLY
      assert.equals(1024.0 * one, linalg.trace(own.make(opts)))
   end)

   it("have every dtype, bool from any byte", function()
      for code, d in ipairs(dtypes) do
         local A = own.make{dtype = code - 1, shape = {2, 3},
                            strides = {-d[2], 2 * d[2]}, offset = 1}
         assert.equals(d[1], A.dtype)
         for k, e in ipairs{2, 1, 4, 3, 6, 5} do
            local v = A[k]
            if d[1] == "bool" then
               assert.equals(e % 3 ~= 0, v)     -- also from the byte 2
            elseif d[1]:match "complex" then
               assert.same({e, -e}, {v:real(), v:imag()})
            else
               assert.equals(e, v)
            end
         end
      end
      -- the byte 2 is true for every function
      local B = own.make{dtype = 0, shape = {3}}
      assert.same({true, true, false}, B:totable())
      assert.same({true, true, false}, B:copy():totable())
      assert.is_true(numlu.equal(B, numlu.array{true, true, false}))
      assert.equals(1.0, B:astype("float64")[2])
   end)

   it("may be none", function()
      for _, t in ipairs{{shape = {0}}, {shape = {3, 0, 2}},
                         {shape = {0, 3}, strides = {8, 0}},
                         {shape = {0}, strides = {-1 << 62}}} do
         local A = own.make(t)
         assert.same(t.shape, A.shape)
         assert.equals(0, #A)
         assert.equals(0, #A:copy())
         assert.equals(base.foreign_bytes, numlu.memstats().foreign_bytes)
      end
   end)

   it("have up to 32 axes", function()
      local shape = {}
      for k = 1, 32 do shape[k] = 1 end
      shape[32] = 2
      local A = own.make{shape = shape}
      assert.equals(32, A.ndim)
      assert.equals(2.0, A[2])
   end)

   it("are written in place", function()
      local A = own.make{static = true, shape = {16}}
      local B = own.make{static = true, shape = {16}, strides = {-8},
                         offset = 15}
      A[2] = 20
      assert.equals(20.0, own.peek(2))
      B:assign(numlu.seq(16, 1, -1))            -- element k is k again
      assert.equals(2.0, own.peek(2))
      -- source and target overlap: numlu copies first
      A:assign(B)
      assert.equals(16.0, own.peek(1))
      A:assign(numlu.seq(1, 16))
      assert.equals(16.0, own.peek(16))
   end)
end)

describe("the alignment of data", function()
   it("is that of the base type, for every dtype", function()
      for code, d in ipairs(dtypes) do
         local name, size, align = table.unpack(d)
         for off = 0, size do
            local t = {dtype = code - 1, shape = {4}, misalign = off}
            if off % align == 0 then
               local A = own.make(t)
               assert.equals(name, A.dtype)
               A:copy()
            else
               assert.matches("numlu_CAPI.fromForeign: the first element "
                                 .. "is not aligned for its dtype",
                              refused(own.make, t), 1, true)
            end
         end
      end
   end)
end)

describe("fromForeign refuses", function()
   -- the message begins with the position of the Lua code that called the
   -- foreign module; the block is released exactly once
   local pos = "^[^\n]-capi_foreign_spec%.lua:%d+: "
   local function refuses(text, t)
      local msg = refused(function()
         local A = own.make(t)
         return A
      end)
      local p = assert(msg:match(pos), msg)
      assert.equals("numlu_CAPI.fromForeign: " .. text, msg:sub(#p + 1))
   end

   it("an invalid dtype, ndim or shape", function()
      refuses("12 is no dtype code", {dtype = 12, shape = {3}})
      refuses("-1 is no dtype code", {dtype = -1, shape = {3}})
      refuses("ndim is 0, an array has 1 to 32 axes", {shape = {}})
      refuses("ndim is -1, an array has 1 to 32 axes", {ndim = -1})
      refuses("ndim is 33, an array has 1 to 32 axes",
              {ndim = 33, shape = {1}})
      refuses("shape is NULL", {shape = {3}, noshape = true})
      refuses("the length of axis 2 is -3", {shape = {1, -3}})
      refuses("shape 4611686018427387904x4 of float64 needs more than "
                 .. "2^63 - 1 bytes", {shape = {1 << 62, 4}})
   end)

   it("data that is NULL, also without elements", function()
      refuses("data is NULL", {shape = {3}, null = true})
      refuses("data is NULL", {shape = {0}, null = true})
   end)

   it("strides that do not fit the elements", function()
      local text = "a stride is not a multiple of the element size"
      refuses(text, {shape = {4}, strides = {12}})
      refuses(text, {shape = {2, 2}, strides = {8, -20}})
      refuses(text, {dtype = COMPLEX128, shape = {4}, strides = {8}})
      text = "an element lies outside the address space"
      refuses(text, {shape = {3}, strides = {1 << 62}})
      refuses(text, {shape = {2}, strides = {math.mininteger}})
      -- fits in int64, but below address 0
      refuses(text, {shape = {2}, strides = {-(1 << 62)}})
   end)

   it("stride 0 without NUMLU_READONLY", function()
      local text = "stride 0 on an axis longer than 1 is allowed only for "
         .. "a read-only array"
      refuses(text, {shape = {4}, strides = {0}})
      refuses(text, {shape = {3, 4}, strides = {8, 0}})
      local A = own.make{shape = {3, 4}, strides = {8, 0},
                         flags = READONLY}
      assert.same({{1.0, 1.0, 1.0, 1.0}, {2.0, 2.0, 2.0, 2.0},
                   {3.0, 3.0, 3.0, 3.0}}, A:totable())
      -- the span is one column
      assert.equals(base.foreign_bytes + 24, numlu.memstats().foreign_bytes)
   end)

   it("an unknown flag", function()
      refuses("an unknown flag", {shape = {3}, flags = 2})
      refuses("an unknown flag", {shape = {3}, flags = 1 | 1 << 31})
   end)

   it("to go on without memory for the record of the buffer", function()
      garbage(function() numlu.__testfailalloc(1) end)
      numlu.__testfailalloc(1)
      refuses("not enough memory", {shape = {3}})
      -- an emergency collection that frees something: the second try
      numlu.__testfailalloc(1)
      local ran = false
      garbage(function() ran = true end)
      assert.equals(3.0, own.make{shape = {3}}[3])
      assert.is_true(ran)
   end)

   it("to go on without memory for the array object", function()
      local many = {}
      for k = 1, 32 do many[k] = 1 end
      -- the table is read without memory of Lua; the userdata fails. The
      -- second time there is memory for less, so for a position too, but
      -- the message of Lua's own error stays as it is
      for size, shape in pairs{[0] = {3}, [500] = many} do
         local before = own.stats()
         local function f(t)
            local A = own.make(t)
            return A
         end
         assert.same({false, "not enough memory"},
                     {own.withoutmemory(size, f, {shape = shape})})
         local after = own.stats()
         assert.equals(before.created + 1, after.created)
         assert.equals(before.released + 1, after.released)
      end
   end)

   it("to go on without room on the stack of Lua", function()
      local height = coroutine.wrap(own.fullstack)()
      assert.matches("stack overflow (numlu_CAPI.fromForeign)",
                     refused(coroutine.wrap(own.fullstack), height),
                     1, true)
   end)
end)

-- The threshold GC of fromForeign finalizes the array of the info, the
-- emergency GC for the record of the buffer frees it: the shape and the
-- strides must have been copied before
it("fromForeign copies shape and strides first", function()
   numlu.gcoptions{threshold = 0, factor = 0}
   local n = own.stats().released
   numlu.__testfailalloc(2)
   local ok, A = own.withoutmemory(1 << 40, own.like,
                                   {shape = {3, 4}, strides = {32, 8}})
   assert.is_true(ok, A)
   assert.equals(n + 1, own.stats().released)
   assert.same({3, 4}, A.shape)
   assert.same({32, 8}, select(2, capi.info(A)).strides)
end)

describe("a read-only foreign array", function()
   it("refuses every write, also through its views", function()
      local A = own.make{shape = {2, 3}, flags = READONLY}
      for _, V in ipairs{A, A:transpose(), A(1, ":"), A:flip(1),
                         A:reshape(6), A:readonly()} do
         assert.has_error(function() V[1] = 5 end, "the array is read-only; "
            .. "A:copy() gives one that can be written")
         assert.is_false((pcall(V.fill, V, 0)))
         assert.is_false((pcall(V.assign, V, V)))
         assert.equals(READONLY, select(2, capi.info(V)).flags)
      end
      assert.equals(1.0, A[1])
      local B = A:copy()
      B[1] = 5
      assert.equals(5.0, B[1])
   end)
end)

describe("release", function()
   it("runs once, at the last reference", function()
      local n = own.stats().released
      -- backwards: data is not the start of the memory (#240)
      local A = own.make{shape = {3, 4}, strides = {-8, -24}, offset = 11}
      local V, W = A:transpose(), A(2, ":")
      assert.is_false(A:free())
      assert.is_false(V:free())
      assert.equals(n, own.stats().released)
      assert.equals(11.0, W[1])
      assert.is_true(W:free())
      assert.equals(n + 1, own.stats().released)
      do
         local B <close> = own.make{shape = {5}}
         assert.equals(5.0, B[5])
      end
      assert.equals(n + 2, own.stats().released)
      own.make{shape = {5}}
      collect()
      assert.equals(n + 3, own.stats().released)
      assert.equals(0, own.stats().wrongdata)
   end)

   it("may be NULL for static memory", function()
      local n = own.stats()
      local A = own.make{static = true, shape = {4, 4}}
      assert.equals(16.0, A(4, 4))
      assert.equals(base.foreign_bytes + 128,
                    numlu.memstats().foreign_bytes)
      assert.is_true(A:free())
      assert.same(n, own.stats())
      assert.equals(16.0, own.peek(16))
      -- refused without a callback: nothing to call
      assert.is_false((pcall(own.make, {static = true, shape = {-1}})))
      assert.same(n, own.stats())
   end)
end)

describe("the bytes of foreign memory", function()
   it("stand apart in memstats and count for the threshold", function()
      local s0 = numlu.memstats()
      local A = own.make{shape = {1000}, n = 1000}
      local s1 = numlu.memstats()
      assert.equals(s0.foreign_bytes + 8000, s1.foreign_bytes)
      assert.equals(s0.foreign_buffers + 1, s1.foreign_buffers)
      -- numlu's own block is the record of the buffer
      assert.equals(s0.live_buffers + 1, s1.live_buffers)
      assert.equals(s0.live_bytes + 64, s1.live_bytes)
      assert.equals(8000 + 128, s1.since_gc - s0.since_gc)
      -- the span, not the number of elements
      own.make{shape = {12}, strides = {-16}, offset = 22}
      local s2 = numlu.memstats()
      assert.equals(8 * 23 + 128, s2.since_gc - s1.since_gc)
      -- a refused array counts nothing
      pcall(own.make, {shape = {1000}, strides = {4}})
      assert.equals(s2.since_gc, numlu.memstats().since_gc)
      A:free()
   end)

   it("keep the memory of many large dropped blocks bounded", function()
      -- 200 blocks of 8 MB, never touched; the trigger is 64 MB
      numlu.gcoptions{threshold = 64 << 20, factor = 0}
      local n = own.stats().created
      local most = own.many(200, 1 << 20)
      assert.equals(n + 200, own.stats().created)
      assert.is_true(most <= 10, most .. " blocks were alive")
      assert.is_true(most >= 8, most .. " blocks were alive")
   end)

   it("are collected by the threshold GC of any function", function()
      numlu.gcoptions{threshold = 64 << 20, factor = 0}
      collectgarbage("stop")            -- no step of Lua's collector
      assert.equals(8, own.many(8, 1 << 20))
      numlu.zeros(1)
      assert.equals(8, own.live())      -- numlu respects the stop
      collectgarbage("restart")
      numlu.zeros(1)
      assert.equals(0, own.live())
   end)

   it("run the threshold GC before the array exists", function()
      numlu.gcoptions{threshold = 0, factor = 0}
      local ran = false
      garbage(function() ran = true end)
      local A = own.make{shape = {3}}
      assert.is_true(ran)
      assert.equals(3.0, A[3])
   end)
end)

describe("lowMemory", function()
   it("frees dropped arrays, also with a stopped collector", function()
      numlu.gcoptions{threshold = 1 << 40, cap = 1 << 40}
      collectgarbage("stop")
      own.many(100, 1000)
      assert.equals(100, own.live())
      assert.is_true(numlu.memstats().since_gc >= 100 * 8128)
      assert.equals(1, own.lowmem())
      assert.equals(0, own.live())
      assert.equals(0, numlu.memstats().since_gc)
      assert.is_false(collectgarbage("isrunning"))
      collectgarbage("restart")
   end)

   it("gives the kept blocks back to the system (#288)", function()
      local before = numlu.config{keep_bytes = 1 << 20}
      numlu.ones(10000):free()
      assert.is_true(numlu.memstats().kept_buffers >= 1)
      assert.equals(1, own.lowmem())
      assert.equals(0, numlu.memstats().kept_buffers)
      assert.same({keep_bytes = 1 << 20}, numlu.config(before))
   end)

   it("keeps a module below its own limit", function()
      numlu.gcoptions{threshold = 1 << 40, cap = 1 << 40}
      collectgarbage("stop")
      assert.equals(32, own.many(200, 1000, 32))
      collectgarbage("restart")
   end)

   it("returns 0 inside a finalizer", function()
      local r
      garbage(function() r = own.lowmem() end)
      collect()
      assert.equals(0, r)
   end)
end)

describe("inside a finalizer", function()
   it("fromForeign works, and the array is released", function()
      local sum
      garbage(function()
         local A <close> = own.make{shape = {4}, strides = {-8}, offset = 3}
         sum = A[1] + A[4]
      end)
      collect()
      assert.equals(5.0, sum)
   end)

   -- the threshold GC of fromForeign runs a finalizer that calls it again
   it("fromForeign calls itself", function()
      numlu.gcoptions{threshold = 0, factor = 0}
      local B
      garbage(function() B = own.make{shape = {2}, offset = 7} end)
      local A = own.make{shape = {3}}
      assert.same({1.0, 2.0, 3.0}, A:totable())
      assert.same({8.0, 9.0}, B:totable())
   end)
end)

it("the codes of numlu.h", function()
   assert.equals(FLOAT64, select(2, capi.info(own.make{shape = {1}})).dtype)
end)
