-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-gen (PLAN.md, phase 0): the kernel table of the prototype of the
-- kernel generator (gen_kernels.lua). A sample of what gen-base and
-- gen-math will put into kernels.lua: the conversion loops of astype over
-- all dtypes, comparisons, the int64, float64 and complex128 basic
-- operations as C expressions and a few functions through VML. The file
-- runs in an environment of its own that holds only the four
-- declarations below; each records the line it is called from, so that
-- errors and the generated C name the line of the entry.
--
--   convert{}                      astype between all dtypes; complex to
--                                  real gets no kernel (an error)
--   compare{name, dtypes, expr}    a, b -> bool
--   binary{name, dtype, expr}      a, b -> same dtype; expr a string, or
--                                  two strings (real, imaginary part)
--   vml{name, dtype, routine}      one VML routine, backend
--
-- dtypes: a dtype name or a group: "bool", "int" (all integer dtypes),
-- "float" (float32, float64), "complex", "all". In expr, a and b are
-- the elements of the two inputs.

-- luacheck: read globals convert compare binary vml

convert{}

compare{"eq", "bool", expr = "(a != 0) == (b != 0)"}
compare{"eq", "int", expr = "a == b"}
compare{"eq", "float", expr = "a == b"}
compare{"eq", "complex", expr = "a.re == b.re && a.im == b.im"}
compare{"lt", "bool", expr = "(a != 0) < (b != 0)"}
compare{"lt", "int", expr = "a < b"}
compare{"lt", "float", expr = "a < b"}

-- int64 through uint64_t: wraps around like Lua's integers (design
-- section 7)
binary{"add", "int64", expr = "(int64_t)((uint64_t)a + (uint64_t)b)"}
binary{"sub", "int64", expr = "(int64_t)((uint64_t)a - (uint64_t)b)"}
binary{"mul", "int64", expr = "(int64_t)((uint64_t)a * (uint64_t)b)"}
binary{"add", "float64", expr = "a + b"}
binary{"sub", "float64", expr = "a - b"}
binary{"mul", "float64", expr = "a * b"}
binary{"div", "float64", expr = "a / b"}
binary{"add", "complex128", expr = {"a.re + b.re", "a.im + b.im"}}
binary{"sub", "complex128", expr = {"a.re - b.re", "a.im - b.im"}}
binary{"mul", "complex128",
       expr = {"a.re * b.re - a.im * b.im", "a.re * b.im + a.im * b.re"}}

vml{"exp", "float64", "vmdExp"}
vml{"ln", "float64", "vmdLn"}
vml{"sin", "float64", "vmdSin"}
vml{"exp", "complex128", "vmzExp"}
