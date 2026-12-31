-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-mkl-link: load time and first MKL call of one process (run by
-- val_mkl_link.lua many times). Loads valmod for its clock
-- (QueryPerformanceCounter or clock_gettime; luasystem's monotime ticks
-- in 16 ms steps on Windows), then times require "lcomplex" (a small
-- module without MKL, from the install prefix) and require "mklval", then
-- the first and the second mklval.call(op), the first being the first MKL
-- call of the process (it includes MKL's own set-up). Prints
--   LOAD <seconds lcomplex or -1> <seconds mklval>
--   CALL <op> <seconds first call> <seconds second call>
--
-- Usage: lua mkl_load.lua <op>    (valmod and mklval on the C path)

local clock = require("valmod").clock
local op = assert(arg[1], "usage: lua mkl_load.lua <op>")
local t0 = clock()
local hasLcomplex = pcall(require, "lcomplex")
local t1 = clock()
local mklval = require("mklval")
local t2 = clock()
local a = mklval.clock()
mklval.call(op)
local b = mklval.clock()
mklval.call(op)
local c = mklval.clock()
print(string.format("LOAD %.9f %.9f", hasLcomplex and t1 - t0 or -1,
                    t2 - t1))
print(string.format("CALL %s %.9f %.9f", op, b - a, c - b))
