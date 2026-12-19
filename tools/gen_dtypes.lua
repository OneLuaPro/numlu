-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- The dtypes of numlu for the kernel generator (gen_kernels.lua), in the
-- order of their codes (src/core/nldtype.h, design section 7). A helper
-- module of the generator: gen_kernels.lua loads it with loadfile, so
-- that it shows up in the depfile, and a change here regenerates the
-- kernels without being named in DEPENDS. The generated files check the
-- codes and the element sizes against the core with _Static_assert, and
-- test_core_kernels checks the pairs the tables fill against
-- nl_dtypePromote and nl_dtypeSameKind.
--
-- Fields: name (numlu's name), id (part of C names), ctype (C type of
-- one element), size (bytes per element), kind (bool, int, float,
-- complex), class (computing, helper, storage), for integers bits and
-- signed, for complex part (the C type of one part).

return {
   {name = "bool", id = "Bool", ctype = "uint8_t", size = 1,
    kind = "bool", class = "helper"},
   {name = "int8", id = "Int8", ctype = "int8_t", size = 1,
    kind = "int", class = "storage", bits = 8, signed = true},
   {name = "uint8", id = "Uint8", ctype = "uint8_t", size = 1,
    kind = "int", class = "storage", bits = 8, signed = false},
   {name = "int16", id = "Int16", ctype = "int16_t", size = 2,
    kind = "int", class = "storage", bits = 16, signed = true},
   {name = "uint16", id = "Uint16", ctype = "uint16_t", size = 2,
    kind = "int", class = "storage", bits = 16, signed = false},
   {name = "int32", id = "Int32", ctype = "int32_t", size = 4,
    kind = "int", class = "storage", bits = 32, signed = true},
   {name = "uint32", id = "Uint32", ctype = "uint32_t", size = 4,
    kind = "int", class = "storage", bits = 32, signed = false},
   {name = "int64", id = "Int64", ctype = "int64_t", size = 8,
    kind = "int", class = "helper", bits = 64, signed = true},
   -- float32 and complex64 are storage types until after 1.0 (#220)
   {name = "float32", id = "Float32", ctype = "float", size = 4,
    kind = "float", class = "storage"},
   {name = "float64", id = "Float64", ctype = "double", size = 8,
    kind = "float", class = "computing"},
   {name = "complex64", id = "Complex64", ctype = "nl_Complex64", size = 8,
    kind = "complex", class = "storage", part = "float"},
   {name = "complex128", id = "Complex128", ctype = "nl_Complex",
    size = 16, kind = "complex", class = "computing", part = "double"},
}
