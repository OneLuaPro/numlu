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
-- The elementwise functions (design section 9; result types: API catalog
-- section 21) are declared by name, in the order of their codes in
-- nlkernel.h:
--
--   unary{"name", ...}    nl_kernUnary, or be_vmlUnary of bevml.h
--   binary{"name", ...}   nl_kernBinary, or be_vmlBinary and be_vmlPowx
--   clip{...}             nl_kernClip
--   where{}               nl_kernWhere
--   zero{}                nl_kernZero: the search for a zero divisor
--
-- Their fields bool, int, real and complex say how values of that kind
-- are computed: a C expression in x (and y, z), the inputs as int (0 or
-- 1), int64_t, double or nl_Complex, or vml("Exp"), the VML function
-- vmdExp or vmzExp. bool without a field of its own computes as int64,
-- both without int as float64; a kind without a field is refused. The
-- operations that need more than one C operator are functions of
-- nlmath.h and nlcomplex.h. The result has the dtype int64, float64 or
-- complex128 of the field; result = "bool" (or another dtype) changes it
-- for the whole entry, {"nl_cabs(x)", result = "float64"} for one field.
-- Further fields:
--   storage = true        unary: takes every storage type too
--   storage = "array"     binary: a storage type with itself, and an
--                         integer one against an int64 or float64 scalar
--   storage = "scalar"    the same, but between arrays the storage types
--                         stay refused; float32 against a float32 scalar
--   doc = [[...]]         the ldoc block of the public function without
--                         its comment marks, written to nlgen_doc.c;
--                         added by the task that binds the function, so
--                         that the reference names only what exists

-- luacheck: read globals convert conj fill equal isclose
-- luacheck: read globals unary binary clip where zero vml

convert{}
convert{mask = true}
conj{}
fill{}
fill{mask = true}
equal{}
isclose{}

-- ---- One input ------------------------------------------------------

unary{"neg", int = "nl_ineg(x)", real = "-x", complex = "nl_cneg(x)"}
unary{"abs", int = "nl_iabs(x)", real = "fabs(x)",
      complex = {"nl_cabs(x)", result = "float64"}}
unary{"square", real = "x * x", complex = "nl_cmul(x, x)"}
unary{"sqrt", real = "sqrt(x)", complex = vml("Sqrt")}

unary{"exp", real = vml("Exp"), complex = vml("Exp")}
unary{"log", real = vml("Ln"), complex = vml("Ln")}
unary{"log10", real = vml("Log10"), complex = vml("Log10")}
-- VML has no complex log2; as NumPy: both parts of ln times log2(e)
unary{"log2", real = vml("Log2"),
      complex = vml("Ln", {scale = "NL_LOG2E"})}

unary{"sin", real = vml("Sin"), complex = vml("Sin")}
unary{"cos", real = vml("Cos"), complex = vml("Cos")}
unary{"tan", real = vml("Tan"), complex = vml("Tan")}
unary{"asin", real = vml("Asin"), complex = vml("Asin")}
unary{"acos", real = vml("Acos"), complex = vml("Acos")}
unary{"atan", real = vml("Atan"), complex = vml("Atan")}
unary{"sinh", real = vml("Sinh"), complex = vml("Sinh")}
unary{"cosh", real = vml("Cosh"), complex = vml("Cosh")}
unary{"tanh", real = vml("Tanh"), complex = vml("Tanh")}
unary{"asinh", real = vml("Asinh"), complex = vml("Asinh")}
unary{"acosh", real = vml("Acosh"), complex = vml("Acosh")}
unary{"atanh", real = vml("Atanh"), complex = vml("Atanh")}
unary{"erf", real = vml("Erf")}
unary{"erfc", real = vml("Erfc")}

unary{"floor", int = "x", real = "floor(x)"}
unary{"ceil", int = "x", real = "ceil(x)"}
unary{"round", int = "x", real = "round(x)"}
unary{"rint", int = "x", real = "rint(x)"}
unary{"trunc", int = "x", real = "trunc(x)"}
unary{"sign", int = "nl_isign(x)", real = "nl_fsign(x)",
      complex = "nl_csign(x)"}
unary{"angle", real = "nl_fangle(x)",
      complex = vml("Arg", {result = "float64"})}

unary{"logical_not", bool = "!x", result = "bool"}
unary{"isnan", result = "bool", storage = true, int = "0",
      real = "nl_isnan(x)", complex = "nl_cisnan(x)"}
unary{"isinf", result = "bool", storage = true, int = "0",
      real = "nl_isinf(x)", complex = "nl_cisinf(x)"}
unary{"isfinite", result = "bool", storage = true, int = "1",
      real = "nl_isfinite(x)", complex = "nl_cisfinite(x)"}

-- ---- Two inputs -----------------------------------------------------

binary{"add", int = "nl_iadd(x, y)", real = "x + y",
       complex = "nl_cadd(x, y)"}
binary{"sub", int = "nl_isub(x, y)", real = "x - y",
       complex = "nl_csub(x, y)"}
binary{"mul", int = "nl_imul(x, y)", real = "x * y",
       complex = "nl_cmul(x, y)"}
binary{"div", real = "x / y", complex = "nl_cdiv(x, y)"}
binary{"floordiv", int = "nl_ifloordiv(x, y)", real = "nl_ffloordiv(x, y)"}
binary{"mod", int = "nl_imod(x, y)", real = "nl_ffmod(x, y)"}
binary{"pow", real = vml("Pow", {scalar = "Powx"}),
       complex = vml("Pow", {scalar = "Powx"})}
binary{"hypot", real = vml("Hypot")}
binary{"atan2", real = vml("Atan2")}
binary{"minimum", int = "nl_imin(x, y)", real = "nl_ffmin(x, y)"}
binary{"maximum", int = "nl_imax(x, y)", real = "nl_ffmax(x, y)"}

binary{"logical_and", bool = "x & y", result = "bool"}
binary{"logical_or", bool = "x | y", result = "bool"}
binary{"logical_xor", bool = "x ^ y", result = "bool"}

binary{"eq", result = "bool", storage = "array", int = "x == y",
       real = "x == y", complex = "x.re == y.re && x.im == y.im"}
binary{"ne", result = "bool", storage = "array", int = "x != y",
       real = "x != y", complex = "x.re != y.re || x.im != y.im"}
binary{"lt", result = "bool", storage = "scalar", int = "x < y",
       real = "x < y"}
binary{"le", result = "bool", storage = "scalar", int = "x <= y",
       real = "x <= y"}
binary{"gt", result = "bool", storage = "scalar", int = "x > y",
       real = "x > y"}
binary{"ge", result = "bool", storage = "scalar", int = "x >= y",
       real = "x >= y"}

-- ---- Three inputs, and the check of a divisor -----------------------

clip{int = "nl_imin(nl_imax(x, y), z)", real = "nl_ffmin(nl_ffmax(x, y), z)"}
where{}
zero{}
