-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- The kernel table of numlu (design section 14, "Generation of the
-- kernels"). gen_kernels.lua reads it at build time and writes the
-- kernels into the build directory; the generated files never enter the
-- repository. The file runs in an environment of its own that holds only
-- the declarations below; each records the line it is called from, so
-- that errors and the generated C name the line of the entry.
--
-- Every kernel is a run function of nl_iterRuns (src/core/nliter.h); its
-- table, its operands and its context are described in
-- src/core/nlkernel.h. Which dtype pairs get a kernel follows design
-- section 7 and is decided by the generator from gen_dtypes.lua:
--
--   convert{}             nl_kernConvert: astype, copy, concat, assign;
--                         every pair of dtypes but complex to real
--                         (bool included)
--   convert{mask = true}  nl_kernConvertMask: assign with a mask; the
--                         pairs of same_kind (the same dtype, or no
--                         storage type and the kind not lower)
--   conj{}                nl_kernConj: adjoint (later conj), the complex
--                         conjugate; the complex dtypes
--   fill{}                nl_kernFill: fill, one value into every
--                         element; every dtype
--   fill{mask = true}     nl_kernFillMask: fill with a mask
--   equal{}               nl_kernEqual: equal; every dtype with itself,
--                         and the pairs of the computing and helper types
--                         in their promoted dtype
--   isclose{}             nl_kernIsclose: isclose (and allclose); the
--                         same pairs, real values in float64, complex
--                         values in complex128
--
-- gen-base (phase 1) makes the kernels without computation; gen-math
-- (phase 2) adds the elementwise mathematics.

-- luacheck: read globals convert conj fill equal isclose

convert{}
convert{mask = true}
conj{}
fill{}
fill{mask = true}
equal{}
isclose{}
