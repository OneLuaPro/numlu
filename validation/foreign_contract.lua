-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-foreign: the contract of fromForeign in one Lua state (design
-- section 4, #56, #108, #164, #192, #195; catalog section 18). fowner
-- hands its own memory to numlu; its release callback counts every call.
--   elements   data points to element 1, strides NULL = column-major,
--              negative, row-major and mixed strides, stride 0
--   rejects    alignment by base type for every dtype, strides that are
--              no multiple of the element size, stride 0 without
--              read-only, invalid dtype or ndim, no shape: every reject
--              calls release exactly once
--   readonly   the flag on the buffer holds for every view
--   refcount   release at the last reference (views, free, <close>),
--              once, with the data pointer and the context
--   static     release == NULL: no callback
--   memstats   own and foreign memory apart, foreign bytes for the
--              trigger, lowMemory (also inside a finalizer)
--   timing     time per fromForeign with its release
--
-- Usage: lua foreign_contract.lua

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local numlu = require("numlu")
local fowner = require("fowner")
local sum, collect = val.sum, val.collect

-- Arrays are set to nil before collectgarbage so that their release can
-- be counted
-- luacheck: ignore 311

local function check(ok, msg)
   val.check(ok, "contract: " .. msg)
end


-- Runs f and returns whether it raised, its message and how many times
-- fowner's release callback ran meanwhile
local function rejects(f, ...)
   collect()    -- so that no older array is released meanwhile
   local before = fowner.stats().released
   local ok, msg = pcall(f, ...)
   return not ok, tostring(msg), fowner.stats().released - before
end

-- Elements: the block holds 1, 2, 3, ... in element order
local A = fowner.make{shape = {3, 4}}
check(A(2, 3) == 8 and A[12] == 12 and sum(A) == 78
         and fowner.sum(A) == 78,
      "strides NULL: column-major contiguous, A(2, 3) = 8, sum 78 (also "
         .. "through info in fowner)")
local R = fowner.make{shape = {3, 4}, strides = {32, 8}}
check(R(2, 3) == 7 and R[2] == 5 and R[4] == 2 and sum(R) == 78,
      "row-major strides {32, 8}: A(2, 3) = 7, column order A[2] = 5")
local N = fowner.make{shape = {12}, strides = {-8}, offset = 11}
check(N[1] == 12 and N[12] == 1 and fowner.sum(N) == 78,
      "negative stride: data at element 1 (the highest address)")
local M = fowner.make{shape = {3, 4}, strides = {8, -24}, offset = 9}
check(M(1, 1) == 10 and M(3, 1) == 12 and M(1, 4) == 1
         and M(3, 4) == 3 and sum(M) == 78,
      "mixed strides {8, -24}: columns in reverse order")
local C3 = fowner.make{shape = {2, 3, 4}}
check(C3(2, 3, 4) == 24 and C3(1, 2, 3) == 15 and #C3 == 24,
      "3-D column-major: A(1, 2, 3) = 15")
local B = fowner.make{dtype = "bool", shape = {6}}
check(B[1] == true and B[2] == true and B[3] == false and B[4] == true,
      "bool memory with bytes 1, 2, 0: read as \"not equal to 0\"")
local Z = fowner.make{dtype = "complex128", shape = {3}}
check(Z(2):real() == 2 and Z(2):imag() == -2, "complex128 element 2 = 2 - 2i")
A, R, N, M, C3, B, Z = nil, nil, nil, nil, nil, nil, nil
collect()

-- Alignment by base type, for every dtype: data at every byte offset
-- from 0 to the element size
local dtypes = {
   {"bool", 1, 1}, {"int8", 1, 1}, {"uint8", 1, 1}, {"int16", 2, 2},
   {"uint16", 2, 2}, {"int32", 4, 4}, {"uint32", 4, 4},
   {"int64", 8, 8}, {"float32", 4, 4}, {"float64", 8, 8},
   {"complex64", 8, 4}, {"complex128", 16, 8}
}
for _, d in ipairs(dtypes) do
   local name, size, align = d[1], d[2], d[3]
   local good, accepted, rejected, once = true, {}, {}, true
   for off = 0, size do
      local raised, msg, released = rejects(fowner.make,
                                            {dtype = name, shape = {4},
                                             misalign = off})
      if raised then
         rejected[#rejected + 1] = off
         once = once and released == 1
         good = good and msg:find("aligned", 1, true) ~= nil
      else
         accepted[#accepted + 1] = off
      end
      good = good and raised == (off % align ~= 0)
   end
   collect()
   check(good and once,
         string.format("%-10s alignment %d: accepted at byte offset %s, "
                          .. "rejected at %s, release once per reject",
                       name, align, table.concat(accepted, " "),
                       #rejected > 0 and table.concat(rejected, " ")
                          or "none"))
end

-- Strides and other rejects; every one calls release exactly once
local cases = {
   {"float64 stride 12 bytes", {shape = {4}, strides = {12}}, "multiple"},
   {"complex128 stride 8 bytes (half an element)",
    {dtype = "complex128", shape = {4}, strides = {8}}, "multiple"},
   {"stride 0 without read-only", {shape = {4}, strides = {0}},
    "read-only"},
   {"stride 0 on axis 2 without read-only",
    {shape = {3, 4}, strides = {8, 0}}, "read-only"},
}
for _, c in ipairs(cases) do
   local raised, msg, released = rejects(fowner.make, c[2])
   check(raised and msg:find(c[3], 1, true) and released == 1,
         "rejected: " .. c[1] .. ", release once (" .. msg .. ")")
end
for _, what in ipairs{"dtype", "ndim", "nullshape"} do
   local raised, msg, released = rejects(fowner.raw, what)
   check(raised and released == 1,
         "rejected: invalid " .. what .. ", release once (" .. msg .. ")")
end
local S0 = fowner.make{shape = {3, 4}, strides = {8, 0}, ro = true}
check(S0(2, 1) == 2 and S0(2, 4) == 2 and sum(S0) == 24,
      "stride 0 with read-only: every column the same")
local S1 = fowner.make{dtype = "complex128", shape = {4},
                       strides = {-16}, offset = 3}
check(S1[1]:real() == 4 and S1[4]:imag() == -1,
      "complex128 stride -16 accepted")
S0, S1 = nil, nil
collect()

-- Read-only on the buffer
local W = fowner.make{shape = {4}}
W[2] = 20
check(W[2] == 20 and fowner.sum(W) == 28,
      "a writable foreign array: A[2] = 20 reaches the foreign memory")
local RO = fowner.make{shape = {4}, ro = true}
local function write(X)
   return pcall(function() X[1] = 5 end)
end
check(not write(RO) and not pcall(RO.fill, RO, 0) and not write(RO:flip())
         and not write(RO:flip():flip()) and not write(RO({1, 2}))
         and RO[1] == 1,
      "read-only: A[1] = v, fill, flipped views and a slice all refuse "
         .. "(flag on the buffer)")
W, RO = nil, nil
collect()

-- Reference count: release at the last reference, exactly once
do
   local st0 = fowner.stats()
   local X = fowner.make{shape = {3, 4}}
   local V, T = X:flip(1), X:transpose()
   X = nil
   collect()
   local st1 = fowner.stats()
   local f1 = V:free()
   local st2 = fowner.stats()
   local f2 = T:free()
   local st3 = fowner.stats()
   check(st1.released == st0.released and f1 == false
            and st2.released == st0.released and f2 == true
            and st3.released == st0.released + 1,
         "views keep the buffer; free() of the last view releases at once")
   do
      local Y <close> = fowner.make{shape = {4}} -- luacheck: ignore 211
   end
   check(fowner.stats().released == st0.released + 2,
         "<close> of the only reference releases at once")
   local st = fowner.stats()
   check(st.twice == 0 and st.wrongdata == 0 and st.otherthread == 0
            and st.live == 0,
         string.format("callback: %d calls, never twice, always with its "
                          .. "data pointer and context, nothing live",
                       st.released))
end

-- Static memory: release == NULL
do
   local st0 = fowner.stats()
   local S = fowner.make{static = true, shape = {16}}
   check(sum(S) == 136 and S:free() and fowner.peek() == 1
            and fowner.stats().created == st0.created
            and fowner.stats().released == st0.released,
         "static memory: free() calls no callback and leaves it alone")
end

-- Memory accounting
collect()
do
   local m0 = numlu.memstats()
   local own = numlu.zeros(1000)
   local m1 = numlu.memstats()
   local F = fowner.make{shape = {1000}}
   local m2 = numlu.memstats()
   check(m1.live_buffers == m0.live_buffers + 1
            and m1.live_bytes == m0.live_bytes + 8000 + 64
            and m2.live_buffers == m1.live_buffers + 1
            and m2.live_bytes == m1.live_bytes + 64
            and m2.foreign_buffers == m1.foreign_buffers + 1
            and m2.foreign_bytes == m1.foreign_bytes + 8000,
         "memstats: foreign memory counted apart, its record (64 bytes) "
            .. "as numlu's own")
   check(m2.since_gc - m1.since_gc == 8000 + 128,
         "foreign bytes count for the trigger: +8000 + 128 per object")
   local back = fowner.make{shape = {12}, strides = {-8}, offset = 11}
   local zero = fowner.make{shape = {5}, strides = {0}, ro = true}
   local m3 = numlu.memstats()
   check(m3.foreign_bytes == m2.foreign_bytes + 96 + 8
            and #own + #F + #back + #zero == 2017,
         "accounted span: 96 bytes for 12 elements backwards, 8 for "
            .. "stride 0")
   own, F, back, zero = nil, nil, nil, nil
   collect()
end

-- lowMemory: the emergency GC for a foreign module
do
   collectgarbage("stop")
   for _ = 1, 100 do
      fowner.make{shape = {1000}}
   end
   local before = numlu.memstats().foreign_buffers
   local r = fowner.lowmem()
   local after = numlu.memstats().foreign_buffers
   collectgarbage("restart")
   check(before == 100 and r == 1 and after == 0,
         string.format("lowMemory with the collector stopped: %d -> %d "
                          .. "live foreign buffers", before, after))
   local inside
   setmetatable({}, {__gc = function() inside = fowner.lowmem() end})
   collect()
   check(inside == 0, "lowMemory inside a finalizer returns 0")
end

-- Timing: fromForeign with the release at once
do
   local n = val.count(20000, 200000)
   local clock = require("valmod").clock
   local t = clock()
   fowner.bench(n)
   t = clock() - t
   val.info(string.format("contract: fromForeign + release: %.2f us per "
                             .. "array (%d arrays of 64 bytes)",
                          1e6 * t / n, n))
end
collect()
local st = fowner.stats()
local m = numlu.memstats()
check(st.live == 0 and m.foreign_buffers == 0 and st.twice == 0,
      string.format("end: %d blocks created, all released once, 0 live",
                    st.created))
