-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-gen (PLAN.md, phase 0): the dtypes of numlu for the prototype of
-- the kernel generator (gen_kernels.lua), in the order of their codes
-- (design section 7). A helper module of the generator: gen_kernels.lua
-- loads it with loadfile, so that it shows up in the depfile, and a
-- change here regenerates the kernels without being named in DEPENDS.
--
-- Fields: name (numlu's name), id (part of C names), ctype (C type of
-- one element), kind (bool, int, float, complex), for integers bits and
-- signed, for complex part (the C type of one part).

return {
   {name = "bool", id = "Bool", ctype = "uint8_t", kind = "bool"},
   {name = "int8", id = "Int8", ctype = "int8_t", kind = "int",
    bits = 8, signed = true},
   {name = "uint8", id = "Uint8", ctype = "uint8_t", kind = "int",
    bits = 8, signed = false},
   {name = "int16", id = "Int16", ctype = "int16_t", kind = "int",
    bits = 16, signed = true},
   {name = "uint16", id = "Uint16", ctype = "uint16_t", kind = "int",
    bits = 16, signed = false},
   {name = "int32", id = "Int32", ctype = "int32_t", kind = "int",
    bits = 32, signed = true},
   {name = "uint32", id = "Uint32", ctype = "uint32_t", kind = "int",
    bits = 32, signed = false},
   {name = "int64", id = "Int64", ctype = "int64_t", kind = "int",
    bits = 64, signed = true},
   {name = "float32", id = "Float32", ctype = "float", kind = "float"},
   {name = "float64", id = "Float64", ctype = "double", kind = "float"},
   {name = "complex64", id = "Complex64", ctype = "nl_Complex64",
    kind = "complex", part = "float"},
   {name = "complex128", id = "Complex128", ctype = "nl_Complex128",
    kind = "complex", part = "double"},
}
