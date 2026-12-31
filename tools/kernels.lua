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
--   conj{}                nl_kernConj: conj and adjoint, the complex
--                         conjugate; the complex dtypes (it stands among
--                         the elementwise functions, for its doc)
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
--                         its comment marks, written to nlgen_doc.c,
--                         which the target numlu_doc gives to ldoc; added
--                         by the task that binds the function, so that the
--                         reference names only what exists

-- luacheck: read globals convert conj fill equal isclose
-- luacheck: read globals unary binary clip where zero vml

convert{}
convert{mask = true}
fill{}
fill{mask = true}
equal{}
isclose{}

-- ---- One input ------------------------------------------------------

unary{"neg", int = "nl_ineg(x)", real = "-x", complex = "nl_cneg(x)",
      doc = [[
Changes the sign of every element.
A bool array gives int64, 0 and -1. In int64 the smallest integer stays
itself, as `-math.mininteger` in Lua.
Also available as method `A:neg()`.
NumPy: `np.negative(a)`, `-a` (an error for bool) · Fortran: `-A`
@function neg
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number and a storage type
@usage local A = numlu.array{1.5, -2, 0}
print(A:neg()[1], A:neg()[2]) --> -1.5  2.0
A:neg({out = A})              -- in place
]]}
unary{"abs", int = "nl_iabs(x)", real = "fabs(x)",
      complex = {"nl_cabs(x)", result = "float64"},
      doc = [[
The absolute value of every element.
A complex array gives float64, `hypot(re, im)` of each element as lcomplex
computes it, without overflow in between. A bool array gives int64. In
int64 the smallest integer stays itself, as `math.abs(math.mininteger)` in
Lua.
Also available as method `A:abs()`.
NumPy: `np.abs(a)` (bool stays bool) · Fortran: `abs(A)`
@function abs
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.abs(x)`) and a storage type
@usage print(numlu.array{-1.5, 2}:abs()[1]) --> 1.5
local Z = numlu.array{numlu.complex.cmplx(3, -4)}
print(Z:abs()[1], Z:abs().dtype)     --> 5.0  float64
]]}
unary{"square", real = "x * x", complex = "nl_cmul(x, x)"}
unary{"sqrt", real = "sqrt(x)", complex = vml("Sqrt"),
      doc = [[
The square root of every element.
Bool and int64 are computed in float64. Every real element is exactly
`math.sqrt(A[k])`; a negative one gives NaN, no error and no complex
number. A complex array gives the root with a real part that is not
negative; its last digit can depend on the processor. For complex roots of
a real array convert it first: `A:astype("complex128"):sqrt()`.
Also available as method `A:sqrt()`.
NumPy: `np.sqrt(a)` (a warning for negative elements) · Fortran:
`sqrt(A)`
@function sqrt
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.sqrt(x)`) and a storage type
@usage print(numlu.array{4, 2}:sqrt()[2] == math.sqrt(2)) --> true
local A = numlu.array{-4}
print(A:astype("complex128"):sqrt()[1])            --> 2.0i
]]}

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

unary{"floor", int = "x", real = "floor(x)",
      doc = [[
The largest whole number that is not above the element.
Int64 arrays are copied, bool arrays give int64; the result of a float64
array is float64, also where every element is a whole number.
NaN, infinities and the sign of a zero stay.
Also available as method `A:floor()`.
NumPy: `np.floor(a)` · Fortran: `floor(A)` (which gives integers)
@function floor
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.floor(x)`), a storage type and a
complex array
@usage local A = numlu.array{2.7, -2.7}
print(A:floor()[1], A:floor()[2])      --> 2.0  -3.0
print(A:floor():astype("int64")[2])    --> -3
]]}
unary{"ceil", int = "x", real = "ceil(x)",
      doc = [[
The smallest whole number that is not below the element.
Int64 arrays are copied, bool arrays give int64; the result of a float64
array is float64, also where every element is a whole number.
Between -1 and 0 the result is `-0.0`, as in C and NumPy.
Also available as method `A:ceil()`.
NumPy: `np.ceil(a)` · Fortran: `ceiling(A)` (which gives integers)
@function ceil
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.ceil(x)`), a storage type and a
complex array
@usage local A = numlu.array{2.1, -2.1}
print(A:ceil()[1], A:ceil()[2]) --> 3.0  -2.0
]]}
unary{"round", int = "x", real = "round(x)",
      doc = [[
Rounds to the nearest whole number, halves away from zero.
So `0.5`, `1.5` and `2.5` give 1, 2 and 3, as in C, MATLAB and Fortran;
`rint` rounds halves to the even neighbour. There is no number of digits:
for two digits after the point take `A:mul(100):round():div(100)`.
Int64 arrays are copied, bool arrays give int64; the result of a float64
array is float64, also where every element is a whole number.
Also available as method `A:round()`.
NumPy: – (`np.round(a)` is `rint`) · Fortran: `anint(A)`
@function round
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number, a storage type and a complex array
@usage local A = numlu.array{0.5, 2.5, -2.5}
print(A:round()[1], A:round()[2], A:round()[3]) --> 1.0  3.0  -3.0
print(A:rint()[1], A:rint()[2], A:rint()[3])    --> 0.0  2.0  -2.0
]]}
unary{"rint", int = "x", real = "rint(x)",
      doc = [[
Rounds to the nearest whole number, halves to the even neighbour.
So `0.5`, `1.5` and `2.5` give 0, 2 and 2, and the errors of many halves
cancel out; `round` rounds halves away from zero.
Int64 arrays are copied, bool arrays give int64; the result of a float64
array is float64, also where every element is a whole number.
Also available as method `A:rint()`.
NumPy: `np.rint(a)`, `np.round(a)` · Fortran: `ieee_rint(A)`
@function rint
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number, a storage type and a complex array
@usage local A = numlu.array{1.5, 2.5, 2.6}
print(A:rint()[1], A:rint()[2], A:rint()[3]) --> 2.0  2.0  3.0
]]}
unary{"trunc", int = "x", real = "trunc(x)",
      doc = [[
Cuts off the fraction: rounds towards zero.
Int64 arrays are copied, bool arrays give int64; the result of a float64
array is float64, also where every element is a whole number.
`A:astype("int64")` cuts off as well and changes the dtype.
Also available as method `A:trunc()`.
NumPy: `np.trunc(a)`, `np.fix(a)` · Fortran: `aint(A)`
@function trunc
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number, a storage type and a complex array
@usage local A = numlu.array{2.7, -2.7}
print(A:trunc()[1], A:trunc()[2]) --> 2.0  -2.0
]]}
unary{"sign", int = "nl_isign(x)", real = "nl_fsign(x)",
      complex = "nl_csign(x)",
      doc = [[
The sign of every element: -1, 0 or 1.
NaN stays NaN, and `-0.0` gives `0.0`. Int64 and bool arrays give int64. A
complex array gives every element divided by its absolute value, the
direction in the complex plane, and 0 for 0.
Also available as method `A:sign()`.
NumPy: `np.sign(a)` (complex as here since NumPy 2; an error for bool) ·
Fortran: – (`sign(1.0, A)` gives 1 or -1 for a zero; MATLAB `sign(A)`)
@function sign
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number and a storage type
@usage local A = numlu.array{-2.5, 0, 7}
print(A:sign()[1], A:sign()[2], A:sign()[3])      --> -1.0  0.0  1.0
local Z = numlu.array{numlu.complex.cmplx(3, -4)}
print(Z:sign()[1] == numlu.complex.cmplx(0.6, -0.8)) --> true
]]}
-- The kernels are the family of its own above the elementwise functions;
-- a real element is its own conjugate, so there is no entry of unary
conj{doc = [[
The complex conjugate of every element.
The imaginary part changes its sign, also that of a zero. The dtype stays:
an array that is not complex is copied, so the result does not depend on
the dtype. The conjugate transpose of a matrix is `A:adjoint()`.
Also available as method `A:conj()`.
NumPy: `np.conj(a)` (int8 for bool) · Fortran: `conjg(A)`
@function conj
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number and a storage type
@usage local cmplx = numlu.complex.cmplx
local Z = numlu.array{cmplx(1, 2)}
print(Z:conj()[1] == cmplx(1, -2))     --> true
print(Z:mul(Z:conj())[1])              --> 5.0
]]}
unary{"angle", real = "nl_fangle(x)",
      complex = vml("Arg", {result = "float64"}),
      doc = [[
The angle of every element in the complex plane, in radians.
A complex array gives the angle from the positive real axis, from -pi to
pi; its last digit can depend on the processor. A real array gives 0, and
pi for a negative element and for `-0.0`; NaN stays NaN. The result is
float64.
Also available as method `A:angle()`.
NumPy: `np.angle(a)` (`deg=True`: `A:angle():mul(180 / math.pi)`) ·
Fortran: `atan2(A%im, A%re)` (MATLAB `angle(A)`)
@function angle
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number and a storage type
@usage local Z = numlu.array{numlu.complex.cmplx(0, 2)}
print(Z:angle()[1] == math.pi / 2)              --> true
print(numlu.array{-1.5, 2}:angle()[1] == math.pi) --> true
]]}

unary{"logical_not", bool = "!x", result = "bool"}
unary{"isnan", result = "bool", storage = true, int = "0",
      real = "nl_isnan(x)", complex = "nl_cisnan(x)"}
unary{"isinf", result = "bool", storage = true, int = "0",
      real = "nl_isinf(x)", complex = "nl_cisinf(x)"}
unary{"isfinite", result = "bool", storage = true, int = "1",
      real = "nl_isfinite(x)", complex = "nl_cisfinite(x)"}

-- ---- Two inputs -----------------------------------------------------

binary{"add", int = "nl_iadd(x, y)", real = "x + y",
       complex = "nl_cadd(x, y)",
       doc = [[
Adds two arrays, or an array and a number, element by element.
Every element is exactly `A[k] + B[k]`. In int64 a sum beyond the range
wraps around, as in Lua. Two bool arrays give int64, so `M:add(M)` counts.
Also available as method `A:add(B)`.
NumPy: `np.add(a, b)`, `a + b` (two bool arrays: logical or) · Fortran:
`A + B`
@function add
@param A an array (`numlu.array`), a Lua number or an lcomplex value
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast and for a storage type
@usage local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
print(A:add(10)[2])         --> 14.0
local row = numlu.array{{100, 200, 300}}
print(A:add(row)(2, 3))     --> 306.0
numlu.add(A, 1, {out = A})  -- in place, without a new array
]]}
binary{"sub", int = "nl_isub(x, y)", real = "x - y",
       complex = "nl_csub(x, y)",
       doc = [[
Subtracts element by element.
Every element is exactly `A[k] - B[k]`. In int64 a difference beyond the
range wraps around, as in Lua. Two bool arrays give int64.
Also available as method `A:sub(B)`.
NumPy: `np.subtract(a, b)`, `a - b` (an error for two bool arrays) ·
Fortran: `A - B`
@function sub
@param A an array (`numlu.array`), a Lua number or an lcomplex value
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast and for a storage type
@usage local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
local col = numlu.array{{1}, {4}}
print(A:sub(col)(2, 3))     --> 2.0
print(numlu.sub(10, A)[1])  --> 9.0
]]}
binary{"mul", int = "nl_imul(x, y)", real = "x * y",
       complex = "nl_cmul(x, y)",
       doc = [[
Multiplies element by element; the matrix product is another function.
Every element is exactly `A[k] * B[k]`, for complex arrays as lcomplex
computes it: by the written-out formula, in which a real factor `s` is
`s + 0i`. So infinite factors can give NaN: `1 + 0i` times `math.huge` is
`inf + nan i`. In int64 a product beyond the range wraps around, as in Lua.
Two bool arrays give int64.
Also available as method `A:mul(B)`.
NumPy: `np.multiply(a, b)`, `a * b` (not `a @ b`) · Fortran: `A * B`
(not `matmul(A, B)`)
@function mul
@param A an array (`numlu.array`), a Lua number or an lcomplex value
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast and for a storage type
@usage local A = numlu.array{{1, 2}, {3, 4}}
print(A:mul(A)(2, 1))    --> 9.0
print(A:mul(0.5)(2, 2))  --> 2.0
]]}
binary{"div", real = "x / y", complex = "nl_cdiv(x, y)",
       doc = [[
Divides element by element.
Every element is exactly `A[k] / B[k]`, for complex arrays as lcomplex
computes it. As Lua's `/` it gives float64 for int64 and bool arrays, and a
division by 0 is no error: it gives an infinity or NaN. A complex number
divided by `0 + 0i` is `nan + nan i`.
Also available as method `A:div(B)`.
NumPy: `np.divide(a, b)`, `a / b` (a warning for a division by 0; the
complex `1 / 0` is `inf + nan i`) · Fortran: `A / B` (which cuts off the
fraction for integers)
@function div
@param A an array (`numlu.array`), a Lua number or an lcomplex value
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast and for a storage type
@usage local I = numlu.array({7, -7, 1}, {dtype = "int64"})
print(I:div(2)[1], I:div(2).dtype) --> 3.5  float64
print(I:div(0)[2])                 --> -inf
]]}
binary{"floordiv", int = "nl_ifloordiv(x, y)", real = "nl_ffloordiv(x, y)",
       doc = [[
Divides and rounds towards minus infinity, as Lua's `//`.
Every element is exactly `A[k] // B[k]`. Int64 and bool arrays give int64;
with a float operand the result is float64 and `floor(A[k] / B[k])`. In
int64 a divisor 0 is an error that names the first one, and nothing is
written to `out` then; in float64 it gives an infinity or NaN.
Also available as method `A:floordiv(B)`.
NumPy: `np.floor_divide(a, b)`, `a // b` (0 and a warning for an integer
divided by 0; on floats it can be 1 less where `a / b` rounds up to an
integer: `1.0 // 0.1` is 9.0 there and 10.0 here) · Fortran:
`floor(A / B)`, for integers `(A - modulo(A, B)) / B`
@function floordiv
@param A an array (`numlu.array`), a Lua number or an lcomplex value
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast, a storage type, a
complex array or value, and a divisor 0 in int64
@usage local I = numlu.array({7, -7}, {dtype = "int64"})
print(I:floordiv(2)[1], I:floordiv(2)[2]) --> 3  -4
print(pcall(numlu.floordiv, 1, numlu.array({5, 0}, {dtype = "int64"})))
--> false  numlu.floordiv: integer division by 0: B(2) is 0
]]}
binary{"mod", int = "nl_imod(x, y)", real = "nl_ffmod(x, y)",
       doc = [[
The remainder of `floordiv`, as Lua's `%`: it has the sign of the divisor.
Every element is exactly `A[k] % B[k]`, also the sign of a zero: `-2.0 % 1.0`
is `-0.0`. Int64 and bool arrays give int64; with a float operand the
result is float64. In int64 a divisor 0 is an error that names the first
one, and nothing is written to `out` then; in float64 it gives NaN.
Also available as method `A:mod(B)`.
NumPy: `np.mod(a, b)`, `a % b` (a zero has the sign of the divisor; 0 and
a warning for an integer divisor 0) · Fortran: `modulo(A, B)`, not
`mod(A, B)`, which has the sign of `A` (as MATLAB's `rem` and C's `fmod`)
@function mod
@param A an array (`numlu.array`), a Lua number or an lcomplex value
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast, a storage type, a
complex array or value, and a divisor 0 in int64
@usage local I = numlu.array({7, -7}, {dtype = "int64"})
print(I:mod(3)[1], I:mod(3)[2]) --> 1  2
local phase = numlu.array{370, -10}
print(phase:mod(360)[2])        --> 350.0
]]}
binary{"pow", real = vml("Pow", {scalar = "Powx"}),
       complex = vml("Pow", {scalar = "Powx"}),
       doc = [[
Raises to a power element by element.
As Lua's `^` it computes in float64 for int64 and bool arrays. The
exponents 2 and 0.5, given as a Lua number, are computed as `A:mul(A)` and
`A:sqrt()`, so both are as exact as these. All others go through oneMKL: a
power of real numbers can differ from Lua's `A[k] ^ B[k]` in the last
digit, results that are whole numbers are exact. A complex power can
differ from repeated multiplication in the last digits.

- A negative base with a fractional exponent gives NaN; convert to
  complex128 for the complex power.
- The exponent 0.5 follows the square root for two special values:
  `-math.huge` gives NaN and `-0.0` gives `-0.0` (Lua: `inf` and `0.0`).
- `(0 + 0i) ^ 0` is `nan + nan i` (NumPy: 1).

Also available as method `A:pow(B)`.
NumPy: `np.power(a, b)`, `a ** b` (int64 stays int64, and a negative
integer exponent is an error there) · Fortran: `A ** B`
@function pow
@param A an array (`numlu.array`), a Lua number or an lcomplex value
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast and for a storage type
@usage local A = numlu.array{1, 2, 3}
print(A:pow(2)[3])                       --> 9.0
print(A:pow(0.5)[2] == math.sqrt(2))     --> true
print(numlu.pow(2, A)[3])                --> 8.0
]]}
binary{"hypot", real = vml("Hypot")}
binary{"atan2", real = vml("Atan2")}
binary{"minimum", int = "nl_imin(x, y)", real = "nl_ffmin(x, y)",
       doc = [[
The smaller of two elements.
NaN wins: where one of the two is NaN, the result is NaN. Two int64 or bool
arrays give int64. The smallest element of one array is another function.
Also available as method `A:minimum(B)`; `A:minimum(5)` cuts off at 5.
NumPy: `np.minimum(a, b)` (bool stays bool) · Fortran: `min(A, B)`
@function minimum
@param A an array (`numlu.array`) or a Lua number
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast, a storage type and a
complex array or value
@usage local A = numlu.array{1, 5, 3}
local B = numlu.array{4, 2, numlu.nan}
print(A:minimum(B)[1], A:minimum(B)[2]) --> 1.0  2.0
print(A:minimum(B)[3])                  --> nan
print(A:minimum(4)[2])                  --> 4.0
]]}
binary{"maximum", int = "nl_imax(x, y)", real = "nl_ffmax(x, y)",
       doc = [[
The larger of two elements.
NaN wins: where one of the two is NaN, the result is NaN. Two int64 or bool
arrays give int64. The largest element of one array is another function.
Also available as method `A:maximum(B)`; `A:maximum(0)` replaces negative
elements by 0.
NumPy: `np.maximum(a, b)` (bool stays bool) · Fortran: `max(A, B)`
@function maximum
@param A an array (`numlu.array`) or a Lua number
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast, a storage type and a
complex array or value
@usage local A = numlu.array{-1, 5}
print(A:maximum(0)[1], A:maximum(0)[2])  --> 0.0  5.0
numlu.maximum(A, 0, {out = A})           -- in place
]]}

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

clip{int = "nl_imin(nl_imax(x, y), z)", real = "nl_ffmin(nl_ffmax(x, y), z)",
     doc = [[
Limits every element to the range from `lo` to `hi`.
An element below `lo` becomes `lo`, one above `hi` becomes `hi`. The bounds
are numbers or arrays, which are stretched like the operands of `minimum`;
for one bound alone take `A:maximum(lo)` or `A:minimum(hi)`. NaN stays NaN,
and a bound that is NaN gives NaN.

Two numbers `lo > hi` are an error. Between arrays `hi` wins at the places
where `lo` is above it. Int64 and bool arrays with integer bounds give
int64; a float among the bounds gives float64, as `math.huge` does.
Also available as method `A:clip(lo, hi)`.
NumPy: `np.clip(a, lo, hi)` (`None` for no bound; `hi` for `lo > hi`) ·
Fortran: `min(max(A, lo), hi)`
@function clip
@param A an array (`numlu.array`) or a Lua number
@param lo the lower bound, likewise
@param hi the upper bound, likewise; at least one of the three is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a missing bound, two numbers `lo > hi`, shapes that
cannot be broadcast, a storage type and a complex array or value
@usage local A = numlu.array{-3, 0.5, 9}
local B = A:clip(-1, 1)
print(B[1], B[2], B[3])                       --> -1.0  0.5  1.0
print(A:clip(0, numlu.array{5, 5, 6})[3])     --> 6.0
]]}
where{}
zero{}
