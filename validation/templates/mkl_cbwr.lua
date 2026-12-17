-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-mkl-link: one case of "which MKL calls block mkl_cbwr_set" (run by
-- val_mkl_link.lua, one process per case, design sections 2 and 6).
-- require "mklval" (mkl_set_xerbla, as luaopen_numlu), then the MKL call
-- <op>, then mkl_cbwr_set(MKL_CBWR_COMPATIBLE). Prints one line
--   CBWR <op> <status of mkl_cbwr_set> <mkl_cbwr_get before> <after>
-- and for a status 0 whether dgemm still computes right.
--
-- Usage: lua mkl_cbwr.lua <op>    (mklval on the C path; the variable
-- MKL_CBWR of the environment is passed on to MKL)

local mklval = require("mklval")
local op = assert(arg[1], "usage: lua mkl_cbwr.lua <op>")
local before = mklval.cbwrget()
local status = mklval.cbwrafter(op)
print(string.format("CBWR %s %d %d %d", op, status, before,
                    mklval.cbwrget()))
if status == 0 then
   local ok, msg = mklval.check("gemm")
   print(string.format("GEMM %s %s", ok and "ok" or "wrong", msg))
end
