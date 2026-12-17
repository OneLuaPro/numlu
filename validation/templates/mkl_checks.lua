-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-mkl-link: checks of the module mklval in one process (run by
-- val_mkl_link.lua): one call each of dgemm, dgesv, vmdExp, DFTI and VSL
-- with a known result, ILP64 and the own xerbla, the sequential layer,
-- the version, the libraries the module imports and the symbols it
-- exports. One line per check (OK/FAIL) or measurement (INFO).
--
-- Usage: lua mkl_checks.lua    (mklval on the C path)

local mklval = require("mklval")
local windows = package.config:sub(1, 1) == "\\"

-- First four 64-bit words of Philox4x32-10 with seed 20261217 and
-- stream 1 (mklval_backend.c), measured on the Linux test stand
local VSL_WORDS = "195732f15113e639 3d1d3601f34e5bf2 92c22f30965ef78e "
   .. "0f012480f2343459"

local function report(ok, text)
   print((ok and "OK " or "FAIL ") .. text)
end

local function info(text)
   print("INFO " .. text)
end

-- Version and integer size
local i = mklval.info()
info("MKL " .. i.versionstring)
report(i.intsize == 8, "MKL_INT has " .. i.intsize .. " bytes (ILP64)")
report(i.versionstring:find(i.headerversion, 1, true) ~= nil,
       "header version " .. i.headerversion
          .. " (for numlu._BACKEND) matches mkl_get_version_string")

-- One call each
for _, name in ipairs{"gemm", "gesv", "ilp64", "vmdExp", "dfti"} do
   local ok, msg = mklval.check(name)
   report(ok, msg)
end
local ok, msg, words = mklval.check("vsl")
report(ok, msg)
report(words == VSL_WORDS, "Philox words " .. words
          .. (words == VSL_WORDS and " (as on Linux)"
                 or " (Linux: " .. VSL_WORDS .. ")"))

-- Sequential layer
local threads = mklval.maxthreads()
report(threads == 1, "mkl_get_max_threads() = " .. threads
          .. " (sequential)")

-- Imports (delay-loaded ones too): no C runtime, Intel runtime, OpenMP,
-- TBB or MKL library
local bad = {"^vcruntime", "^msvc", "^ucrtbase", "^api%-ms%-win%-crt",
             "^libmmd", "^svml", "^libirc", "^libdecimal", "^libifcore",
             "^libimf", "^libsvml", "^libirng", "^libintlc", "^libiomp",
             "^libgomp", "^tbb", "^libtbb", "^mkl", "^libmkl",
             "^libstdc%+%+", "^libgcc_s", "^sycl", "^libsycl"}
local imports = mklval.imports()
local found, lua = {}, false
for _, name in ipairs(imports) do
   local low = name:lower():gsub("^delay:", "")
   for _, p in ipairs(bad) do
      if low:find(p) then
         found[#found + 1] = name
         break
      end
   end
   if low:find("^lua.*%.dll$") then
      lua = true
   end
end
info("imports " .. table.concat(imports, " "))
report(#found == 0, "no runtime, OpenMP, TBB or MKL library imported"
          .. (#found == 0 and "" or ": " .. table.concat(found, " ")))
if windows then
   report(lua, "the Lua DLL is imported")
end

-- Exports: only luaopen_mklval
local exports = mklval.exports()
report(#exports == 1 and exports[1] == "luaopen_mklval",
       #exports .. " symbol(s) exported: "
          .. table.concat(exports, " ", 1, math.min(#exports, 8))
          .. (#exports > 8 and " ..." or ""))

-- Speed of one larger dgemm and MKL's own memory after the calls
for _, n in ipairs{500, 1000, 2000} do
   mklval.gemm(n)
   local t = mklval.gemm(n)
   info(string.format("dgemm n = %d: %.3f s, %.1f GFLOP/s", n, t,
                      2 * n ^ 3 / t / 1e9))
end
local bytes, buffers = mklval.memstat()
info(string.format("mkl_mem_stat: %d bytes in %d buffer(s)", bytes,
                   buffers))
