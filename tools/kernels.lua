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
-- Every kernel is a run function of nl_iterRuns (src/core/nliter.h), those
-- of the reductions aside (src/core/nlreduce.h); its table, its operands
-- and its context are described in src/core/nlkernel.h. Which dtype pairs
-- get a kernel follows design section 7 and is decided by the generator
-- from gen_dtypes.lua:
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

-- The reductions (design section 11) are declared in the order of their
-- codes in nlkernel.h:
--
--   reduce{"name", ...}   nl_kernReduce
--
-- Their fields bool, int, real and complex hold a C expression in a, the
-- value of the elements so far, and x, the next element, which is computed
-- for one element after the other and begins with the first one itself; or
-- pairwise, the sum of NumPy. The value has the dtype bool, int64, float64
-- or complex128 of the field. bool without a field of its own counts as
-- int64, both without int as float64; storage types are refused. In place
-- of the fields:
--   select = "<"          the first of the smallest elements (">": of the
--                         largest), or the first NaN if there is one;
--                         every dtype but the complex ones, in the dtype
--                         of the elements
--   place = true          beside select: the value is the place of this
--                         element, int64, which the walk finds; the kernel
--                         is that of select alone
--   as = "bool"           beside int: every dtype; x is 1 for an element
--                         that is not 0 (NaN is not), 0 otherwise
--   about = "mean"        beside real = pairwise: x is the square of the
--                         distance between the element and the mean of its
--                         sequence, which the walk computes first; complex
--                         elements too, whose distance is real
--
-- The cumulative functions, which keep every value on the way, follow in
-- the same way, in the order of their codes:
--
--   accumulate{"name", ...}   nl_kernCum
--
-- Their fields int, real and complex are those of reduce, without
-- pairwise: the sequence of the values fixes the order. Further field:
--   row = "add"           the elementwise function that is the same
--                         operation, with which the walk goes from one row
--                         of an array to the next
-- The ldoc blocks stand in src/binding/lnlreduce.c.
--
-- Sorting and searching need no expression, only an order, which every
-- dtype but the complex ones has:
--
--   sort{}                nl_kernSort: the stable sort, the one that gives
--                         the places, and the distinct elements of a
--                         sorted sequence
--   search{}              nl_kernSearch: the search in a sorted sequence
-- The ldoc blocks stand in src/binding/lnlsort.c.

-- luacheck: read globals convert conj fill equal isclose
-- luacheck: read globals unary binary clip where zero vml
-- luacheck: read globals reduce pairwise accumulate
-- luacheck: read globals sort search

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
Also available as method `A:neg()` and as operator `-A`.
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
negative; the cut is the negative real axis, and the last digit can depend
on the processor. For complex roots of a real array convert it first:
`A:astype("complex128"):sqrt()`.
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

unary{"exp", real = vml("Exp"), complex = vml("Exp"),
      doc = [[
The exponential function, e to the power of every element.
From about 709.78 on the result is `inf`, below about -745.13 it is 0. For
powers of another base take `numlu.pow(2, A)`. A complex array gives the
complex exponential.
Also available as method `A:exp()`.
NumPy: `np.exp(a)` (a warning for a result beyond the range) · Fortran:
`exp(A)`
@function exp
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.exp(x)`) and a storage type
@usage local A = numlu.array{0, 1, 710}
print(A:exp()[1], A:exp()[3])          --> 1.0  inf
local t = numlu.linspace(0, 1, 5)
local decay = (t / -0.2):exp()        -- exp(-t / 0.2)
]]}
unary{"log", real = vml("Ln"), complex = vml("Ln"),
      doc = [[
The natural logarithm of every element.
0 gives `-inf` and a negative element NaN, no error and no complex number;
for the complex logarithm of a real array convert it first:
`A:astype("complex128"):log()`. A complex array gives the principal value,
with an imaginary part from -pi to pi; the cut is the negative real axis.
`log2` and `log10` have the bases 2 and 10; for another base `b` take
`A:log():div(math.log(b))`.
Also available as method `A:log()`.
NumPy: `np.log(a)` (a warning for 0 and negative elements) · Fortran:
`log(A)`
@function log
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.log(x)`), a storage type and a
base as second argument
@usage local A = numlu.array{1, 0, -1}
print(A:log()[1], A:log()[2])          --> 0.0  -inf
print(A:log()[3] == A:log()[3])        --> false (NaN)
print(A:astype("complex128"):log()[3]:imag() == math.pi) --> true
]]}
unary{"log10", real = vml("Log10"), complex = vml("Log10"),
      doc = [[
The logarithm to the base 10 of every element.
Whole powers of 10 give whole numbers: 1000 gives 3. 0 gives `-inf` and a
negative element NaN, as in `log`. A complex array gives the principal
value, with the cut of `log`.
Also available as method `A:log10()`.
NumPy: `np.log10(a)` (a warning for 0 and negative elements) · Fortran:
`log10(A)`
@function log10
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.log(x, 10)`) and a storage type
@usage local A = numlu.array{1000, 0.5}
print(A:log10()[1])                    --> 3.0
local dB = 20 * A:log10()              -- a ratio of amplitudes in decibels
]]}
-- VML has no complex log2; as NumPy: both parts of ln times log2(e)
unary{"log2", real = vml("Log2"),
      complex = vml("Ln", {scale = "NL_LOG2E"}),
      doc = [[
The logarithm to the base 2 of every element.
Whole powers of 2 give whole numbers: 8 gives 3. 0 gives `-inf` and a
negative element NaN, as in `log`. A complex array gives the principal
value, with the cut of `log`; it is computed from `log`, so the last
digits can be off, also for whole powers of 2.
Also available as method `A:log2()`.
NumPy: `np.log2(a)` (a warning for 0 and negative elements) · Fortran: –
(`log(A) / log(2.0)`; MATLAB `log2(A)`)
@function log2
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.log(x, 2)`) and a storage type
@usage local A = numlu.array{8, 0.25}
print(A:log2()[1], A:log2()[2])        --> 3.0  -2.0
]]}

unary{"sin", real = vml("Sin"), complex = vml("Sin"),
      doc = [[
The sine of every element, an angle in radians.
For degrees take `(A * (math.pi / 180)):sin()`. An infinite element gives NaN.
The result for `math.pi` is `1.2246467991473532e-16`, not 0, as in Lua:
`math.pi` is not exactly pi.
A complex array gives the complex sine.
Also available as method `A:sin()`.
NumPy: `np.sin(a)` · Fortran: `sin(A)` (degrees: `sind(A)`)
@function sin
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.sin(x)`) and a storage type
@usage local t = numlu.linspace(0, 1, 1001)
local s = (2 * math.pi * 50 * t):sin()     -- 50 Hz, one second
print(numlu.array{math.pi / 2}:sin()[1])   --> 1.0
]]}
unary{"cos", real = vml("Cos"), complex = vml("Cos"),
      doc = [[
The cosine of every element, an angle in radians.
For degrees take `(A * (math.pi / 180)):cos()`. An infinite element gives NaN.
A complex array gives the complex cosine.
Also available as method `A:cos()`.
NumPy: `np.cos(a)` · Fortran: `cos(A)` (degrees: `cosd(A)`)
@function cos
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.cos(x)`) and a storage type
@usage local deg = numlu.array{0, 180}
local C = (deg * (math.pi / 180)):cos()
print(C[1], C[2])                      --> 1.0  -1.0
]]}
unary{"tan", real = vml("Tan"), complex = vml("Tan"),
      doc = [[
The tangent of every element, an angle in radians.
For degrees take `(A * (math.pi / 180)):tan()`. An infinite element gives NaN.
A complex array gives the complex tangent.
Also available as method `A:tan()`.
NumPy: `np.tan(a)` · Fortran: `tan(A)` (degrees: `tand(A)`)
@function tan
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.tan(x)`) and a storage type
@usage local A = numlu.array{0, 0.5}
print(A:tan()[1])                      --> 0.0
print(A:tan():atan()[2])               --> 0.5
]]}
unary{"asin", real = vml("Asin"), complex = vml("Asin"),
      doc = [[
The arcsine of every element: the angle in radians, from -pi/2 to pi/2.
An element outside of -1 to 1 gives NaN, no error and no complex number.
Where only rounding errors lead beyond the range, take
`A:clip(-1, 1):asin()`. A complex array gives the principal value; the
cuts are the real axis below -1 and above 1.
Also available as method `A:asin()`.
NumPy: `np.arcsin(a)`, `np.asin(a)` (a warning outside of -1 to 1) ·
Fortran: `asin(A)`
@function asin
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.asin(x)`) and a storage type
@usage local A = numlu.array{1, 2}
print(A:asin()[1] == math.pi / 2)      --> true
print(A:asin()[2] == A:asin()[2])      --> false (NaN)
]]}
unary{"acos", real = vml("Acos"), complex = vml("Acos"),
      doc = [[
The arccosine of every element: the angle in radians, from 0 to pi.
An element outside of -1 to 1 gives NaN, no error and no complex number.
Where only rounding errors lead beyond the range, as in the angle between
two unit vectors, take `A:clip(-1, 1):acos()`. A complex array gives the
principal value, with the cuts of `asin`.
Also available as method `A:acos()`.
NumPy: `np.arccos(a)`, `np.acos(a)` (a warning outside of -1 to 1) ·
Fortran: `acos(A)`
@function acos
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.acos(x)`) and a storage type
@usage local A = numlu.array{-1, 1}
print(A:acos()[1] == math.pi, A:acos()[2]) --> true  0.0
]]}
unary{"atan", real = vml("Atan"), complex = vml("Atan"),
      doc = [[
The arctangent of every element: the angle in radians, from -pi/2 to pi/2.
It takes one array: what Lua writes as `math.atan(y, x)` is
`numlu.atan2(Y, X)`. A complex array gives the principal value; the cuts
are the imaginary axis below -i and above i.
Also available as method `A:atan()`.
NumPy: `np.arctan(a)`, `np.atan(a)` · Fortran: `atan(A)`
@function atan
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number (use `math.atan(x)`), a storage type and a
second array or number
@usage local A = numlu.array{1, math.huge}
print(A:atan()[1] == math.pi / 4)      --> true
print(A:atan()[2] == math.pi / 2)      --> true
]]}
unary{"sinh", real = vml("Sinh"), complex = vml("Sinh"),
      doc = [[
The hyperbolic sine of every element, `(exp(x) - exp(-x)) / 2`.
It keeps its digits near 0, where this formula loses them. Beyond about
710.48 the result is infinite. A complex array gives the complex function.
Also available as method `A:sinh()`.
NumPy: `np.sinh(a)` · Fortran: `sinh(A)`
@function sinh
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number and a storage type
@usage local A = numlu.array{0, 1e-9}
print(A:sinh()[1], A:sinh()[2])        --> 0.0  1e-09
]]}
unary{"cosh", real = vml("Cosh"), complex = vml("Cosh"),
      doc = [[
The hyperbolic cosine of every element, `(exp(x) + exp(-x)) / 2`.
Beyond about 710.48 on either side the result is `inf`. A complex array
gives the complex function.
Also available as method `A:cosh()`.
NumPy: `np.cosh(a)` · Fortran: `cosh(A)`
@function cosh
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number and a storage type
@usage local A = numlu.array{0, -1000}
print(A:cosh()[1], A:cosh()[2])        --> 1.0  inf
]]}
unary{"tanh", real = vml("Tanh"), complex = vml("Tanh"),
      doc = [[
The hyperbolic tangent of every element, from -1 to 1.
Beyond about 19 on either side it is -1 or 1 in float64. A complex array
gives the complex function.
Also available as method `A:tanh()`.
NumPy: `np.tanh(a)` · Fortran: `tanh(A)`
@function tanh
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number and a storage type
@usage local A = numlu.array{0, 1000}
print(A:tanh()[1], A:tanh()[2])        --> 0.0  1.0
]]}
unary{"asinh", real = vml("Asinh"), complex = vml("Asinh"),
      doc = [[
The inverse hyperbolic sine of every element.
It is defined for every number. A complex array gives the principal value,
with the cuts of `atan`.
Also available as method `A:asinh()`.
NumPy: `np.arcsinh(a)`, `np.asinh(a)` · Fortran: `asinh(A)`
@function asinh
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number and a storage type
@usage local A = numlu.array{0, 1e-9}
print(A:asinh()[1], A:asinh()[2])      --> 0.0  1e-09
]]}
unary{"acosh", real = vml("Acosh"), complex = vml("Acosh"),
      doc = [[
The inverse hyperbolic cosine of every element, a number from 0 on.
An element below 1 gives NaN, no error and no complex number. A complex
array gives the principal value, with a real part that is not negative; the
cut is the real axis below 1.
Also available as method `A:acosh()`.
NumPy: `np.arccosh(a)`, `np.acosh(a)` (a warning below 1) · Fortran:
`acosh(A)`
@function acosh
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number and a storage type
@usage local A = numlu.array{1, 0.5}
print(A:acosh()[1])                    --> 0.0
print(A:acosh()[2] == A:acosh()[2])    --> false (NaN)
]]}
unary{"atanh", real = vml("Atanh"), complex = vml("Atanh"),
      doc = [[
The inverse hyperbolic tangent of every element.
-1 and 1 give `-inf` and `inf`; an element outside gives NaN, no error and
no complex number. A complex array gives the principal value, with the cuts
of `asin`.
Also available as method `A:atanh()`.
NumPy: `np.arctanh(a)`, `np.atanh(a)` (a warning from -1 and 1 on) ·
Fortran: `atanh(A)`
@function atanh
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number and a storage type
@usage local A = numlu.array{0, 1, -1}
print(A:atanh()[1], A:atanh()[2], A:atanh()[3]) --> 0.0  inf  -inf
]]}
unary{"erf", real = vml("Erf"),
      doc = [[
The error function of every element, from -1 to 1.
It is `2 / sqrt(pi)` times the integral of `exp(-t * t)` from 0 to the
element. A normally distributed value lies within `z` standard deviations
of its mean with the probability `erf(z / sqrt(2))`. For the small rest
beside 1 take `erfc`.
Also available as method `A:erf()`.
NumPy: – (SciPy: `scipy.special.erf(a)`) · Fortran: `erf(A)`
@function erf
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number, a storage type and a complex array
@usage local z = numlu.array{1, 2, 3}
local p = z:div(math.sqrt(2)):erf()
print(("%.4f %.4f %.4f"):format(p[1], p[2], p[3])) --> 0.6827 0.9545 0.9973
]]}
unary{"erfc", real = vml("Erfc"),
      doc = [[
The complementary error function of every element, `1 - erf(x)`.
For large elements it keeps the digits that the subtraction from 1 loses:
from about 6 on `erf` is 1 in float64, while `erfc` gives values down to an
element of about 27.2.
Also available as method `A:erfc()`.
NumPy: – (SciPy: `scipy.special.erfc(a)`) · Fortran: `erfc(A)`
@function erfc
@param A an array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a Lua number, a storage type and a complex array
@usage local A = numlu.array{0, 10}
print(A:erfc()[1])                          --> 1.0
print(("%.4e"):format(A:erfc()[2]))         --> 2.0885e-45
print(1 - A:erf()[2])                       --> 0.0
]]}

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
for two digits after the point take `(A * 100):round() / 100`.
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
print((Z * Z:conj())[1])               --> 5.0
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

unary{"logical_not", bool = "!x", result = "bool",
      doc = [[
Turns every element of a bool array round: true where it is false.
Only bool arrays; `A:eq(0)` tests the elements of other arrays for 0.
`not M` is Lua's own operator, which gives `false` for every array.
Also available as method `A:logical_not()` and as operator `~A`.
NumPy: `np.logical_not(a)` (any dtype), `~a` · Fortran: `.not. A`
@function logical_not
@param A a bool array (`numlu.array`)
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for an array that is not bool and for a Lua value
@usage local A = numlu.array{3, numlu.nan, 5}
local valid = A:isnan():logical_not()
print(valid[1], valid[2])              --> true  false
]]}
unary{"isnan", result = "bool", storage = true, int = "0",
      real = "nl_isnan(x)", complex = "nl_cisnan(x)",
      doc = [[
Tests every element for NaN.
The result is a bool array. A complex element counts as NaN if one of its
parts is NaN; an integer or bool array has none. Storage types are taken as
they are.
For a Lua number or an lcomplex value the result is a Lua Boolean.
Also available as method `A:isnan()`.
NumPy: `np.isnan(a)` · Fortran: `ieee_is_nan(A)`
@function isnan
@param A an array (`numlu.array`) of any dtype, a Lua number or an lcomplex
value
@tparam[opt] table opts only with an array; `out`: an array of the shape of
the result that takes it and is returned
@return a new bool array (`numlu.array`), or the array of `out`; a Boolean
for a Lua value
@raise an `error()` for any other value, a Boolean too
@usage local A = numlu.array{1, numlu.nan, 3}
print(A:isnan()[1], A:isnan()[2])      --> false  true
print(numlu.isnan(0 / 0))              --> true
]]}
unary{"isinf", result = "bool", storage = true, int = "0",
      real = "nl_isinf(x)", complex = "nl_cisinf(x)",
      doc = [[
Tests every element for an infinity of either sign.
The result is a bool array. A complex element counts as infinite if one of
its parts is; an integer or bool array has none. Storage types are taken as
they are.
For a Lua number or an lcomplex value the result is a Lua Boolean.
Also available as method `A:isinf()`.
NumPy: `np.isinf(a)` · Fortran: `abs(A) > huge(A)`
@function isinf
@param A an array (`numlu.array`) of any dtype, a Lua number or an lcomplex
value
@tparam[opt] table opts only with an array; `out`: an array of the shape of
the result that takes it and is returned
@return a new bool array (`numlu.array`), or the array of `out`; a Boolean
for a Lua value
@raise an `error()` for any other value, a Boolean too
@usage local A = numlu.array{1, -2, 0}
print(numlu.div(1, A):isinf()[3])      --> true
print(numlu.isinf(-math.huge))         --> true
]]}
unary{"isfinite", result = "bool", storage = true, int = "1",
      real = "nl_isfinite(x)", complex = "nl_cisfinite(x)",
      doc = [[
Tests every element for a finite value, neither NaN nor an infinity.
The result is a bool array. Both parts of a complex element must be finite;
every element of an integer or bool array is. Storage types are taken as
they are.
For a Lua number or an lcomplex value the result is a Lua Boolean.
Also available as method `A:isfinite()`.
NumPy: `np.isfinite(a)` · Fortran: `ieee_is_finite(A)`
@function isfinite
@param A an array (`numlu.array`) of any dtype, a Lua number or an lcomplex
value
@tparam[opt] table opts only with an array; `out`: an array of the shape of
the result that takes it and is returned
@return a new bool array (`numlu.array`), or the array of `out`; a Boolean
for a Lua value
@raise an `error()` for any other value, a Boolean too
@usage local A = numlu.array{1, numlu.nan, math.huge}
local M = A:isfinite()
print(M[1], M[2], M[3])                --> true  false  false
]]}

-- ---- Two inputs -----------------------------------------------------

binary{"add", int = "nl_iadd(x, y)", real = "x + y",
       complex = "nl_cadd(x, y)",
       doc = [[
Adds two arrays, or an array and a number, element by element.
Every element is exactly `A[k] + B[k]`. In int64 a sum beyond the range
wraps around, as in Lua. Two bool arrays give int64, so `M:add(M)` counts.
Also available as method `A:add(B)` and as operator `A + B`.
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
Also available as method `A:sub(B)` and as operator `A - B`.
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
Also available as method `A:mul(B)` and as operator `A * B`.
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
Also available as method `A:div(B)` and as operator `A / B`.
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
Also available as method `A:floordiv(B)` and as operator `A // B`.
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
Also available as method `A:mod(B)` and as operator `A % B`.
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
digit, results that are whole numbers are exact. A complex power is
computed as `exp(B * log(A))`, with the cut of `log`: it can differ from
repeated multiplication in the last digits, and it loses more digits the
larger `B * log(A)` is, as in NumPy.

- A negative base with a fractional exponent gives NaN; convert to
  complex128 for the complex power.
- The exponent 0.5 follows the square root for two special values:
  `-math.huge` gives NaN and `-0.0` gives `-0.0` (Lua: `inf` and `0.0`).
- `(0 + 0i) ^ 0` is `nan + nan i`, and so is the power 0 of a complex
  number with an infinite or NaN part (NumPy: 1).

Also available as method `A:pow(B)` and as operator `A ^ B`.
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
binary{"hypot", real = vml("Hypot"),
       doc = [[
The length of the hypotenuse, `sqrt(a * a + b * b)`, element by element.
The squares cannot overflow or vanish in between: `1e200` and `1e200` give
a finite result. Where one of the two is infinite, the result is `inf`, also
beside NaN, as in C.
Also available as method `A:hypot(B)`.
NumPy: `np.hypot(a, b)` · Fortran: `hypot(A, B)`
@function hypot
@param A an array (`numlu.array`) or a Lua number
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast, a storage type and a
complex array or value
@usage local A = numlu.array{3, 5}
print(A:hypot(numlu.array{4, 12})[2])  --> 13.0
print(A:hypot(4)[1])                   --> 5.0
]]}
binary{"atan2", real = vml("Atan2"),
       doc = [[
The angle of the point `(x, y)` in the plane, in radians from -pi to pi.
`Y` stands first, as in Lua's `math.atan(y, x)`. The signs of both decide on
the quadrant, also the sign of a zero: `y = 0.0` with a negative `x` gives
pi, `y = -0.0` gives -pi. Two zeros are no error. The angle of complex
elements is `angle`.
Also available as method `Y:atan2(X)`.
NumPy: `np.arctan2(y, x)`, `np.atan2(y, x)` · Fortran: `atan2(Y, X)`
@function atan2
@param Y an array (`numlu.array`) or a Lua number
@param X likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast, a storage type and a
complex array or value
@usage local Y = numlu.array{1, -1}
local X = numlu.array{-1, 0}
local phi = numlu.atan2(Y, X) * (180 / math.pi)
print(phi[1], phi[2])                  --> 135.0  -90.0
]]}
binary{"minimum", int = "nl_imin(x, y)", real = "nl_ffmin(x, y)",
       doc = [[
The smaller of two elements.
NaN wins: where one of the two is NaN, the result is NaN. Two int64 or bool
arrays give int64. The smallest element of one array is `min`.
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
arrays give int64. The largest element of one array is `max`.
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

binary{"logical_and", bool = "x & y", result = "bool",
       doc = [[
True where both elements are true.
Only bool arrays and Lua Booleans; `A:ne(0)` makes a bool array of any
other one. Lua's `M1 and M2` is not the same: it gives `M2`.
Also available as method `A:logical_and(B)` and as operator `A & B`.
NumPy: `np.logical_and(a, b)` (any dtype), `a & b` · Fortran: `A .and. B`
@function logical_and
@param A a bool array (`numlu.array`) or a Lua Boolean
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast and for an operand that
is not bool, a Lua number too
@usage local A = numlu.array{1, 5, 9}
local M = A:gt(2) & A:lt(8)            -- or A:gt(2):logical_and(A:lt(8))
print(M[1], M[2], M[3])                --> false  true  false
]]}
binary{"logical_or", bool = "x | y", result = "bool",
       doc = [[
True where at least one of the two elements is true.
Only bool arrays and Lua Booleans; `A:ne(0)` makes a bool array of any
other one. Lua's `M1 or M2` is not the same: it gives `M1`.
Also available as method `A:logical_or(B)` and as operator `A | B`.
NumPy: `np.logical_or(a, b)` (any dtype), `a | b` · Fortran: `A .or. B`
@function logical_or
@param A a bool array (`numlu.array`) or a Lua Boolean
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast and for an operand that
is not bool, a Lua number too
@usage local A = numlu.array{1, 5, 9}
local M = A:lt(2) | A:gt(8)            -- or A:lt(2):logical_or(A:gt(8))
print(M[1], M[2], M[3])                --> true  false  true
]]}
binary{"logical_xor", bool = "x ^ y", result = "bool",
       doc = [[
True where exactly one of the two elements is true.
Only bool arrays and Lua Booleans; `A:ne(0)` makes a bool array of any
other one. With a Lua Boolean a script turns a mask round on demand:
`M:logical_xor(true)` is `M:logical_not()`.
Also available as method `A:logical_xor(B)` and as operator `A ~ B`.
NumPy: `np.logical_xor(a, b)` (any dtype), `a ^ b` · Fortran: `A .neqv. B`
@function logical_xor
@param A a bool array (`numlu.array`) or a Lua Boolean
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast and for an operand that
is not bool, a Lua number too
@usage local M = numlu.array{true, true, false}
local N = numlu.array{true, false, false}
print(M:logical_xor(N)[1], M:logical_xor(N)[2]) --> false  true
]]}

binary{"eq", result = "bool", storage = "array", int = "x == y",
       real = "x == y", complex = "x.re == y.re && x.im == y.im",
       doc = [[
Tests element by element whether two values are equal.
The result is a bool array. NaN equals nothing, not even NaN; find it with
`isnan`. `0.0` and `-0.0` are equal. Results of a computation are better
compared with a tolerance, by `isclose`; `equal` compares whole arrays.

Int64 arrays are compared exactly with each other and with Lua integers;
beside a float both become float64, which loses digits above 2^53. Arrays
of a storage type are compared too: with an array of the same dtype, and
with a number, for the integer ones by its exact value, so a uint8 array
equals 300 or 2.5 nowhere. For float32 and complex64 the number is rounded
to float32 first: `F:eq(0.1)` is true where `F` holds the float32 of 0.1.
Also available as method `A:eq(B)`; `A == B` compares no elements.
NumPy: `np.equal(a, b)`, `a == b` · Fortran: `A == B`
@function eq
@param A an array (`numlu.array`), a Lua number or an lcomplex value
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast and for a storage type
beside an array of another dtype
@usage local A = numlu.array{1, 2, numlu.nan}
print(A:eq(2)[1], A:eq(2)[2])          --> false  true
print(A:eq(A)[3])                      --> false
]]}
binary{"ne", result = "bool", storage = "array", int = "x != y",
       real = "x != y", complex = "x.re != y.re || x.im != y.im",
       doc = [[
Tests element by element whether two values differ.
The opposite of `eq`, with the same rules for dtypes and Lua numbers: NaN
differs from everything, also from NaN. `A:ne(0)` makes a bool array of any
array.
Also available as method `A:ne(B)`.
NumPy: `np.not_equal(a, b)`, `a != b` · Fortran: `A /= B`
@function ne
@param A an array (`numlu.array`), a Lua number or an lcomplex value
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast and for a storage type
beside an array of another dtype
@usage local A = numlu.array{0, 2, 0}
print(A:ne(0)[1], A:ne(0)[2])          --> false  true
]]}
binary{"lt", result = "bool", storage = "scalar", int = "x < y",
       real = "x < y",
       doc = [[
Tests element by element whether `A` is less than `B`.
The result is a bool array, false where one of the two is NaN. An array of a
storage type is compared with a number only, by the rules of `eq`:
`U:lt(300)` is true everywhere for a uint8 array. Two arrays of a storage
type are converted first, with `A:astype("int64")` or `"float64"`.
Also available as method `A:lt(B)`.
NumPy: `np.less(a, b)`, `a < b` (which orders complex values too) ·
Fortran: `A < B`
@function lt
@param A an array (`numlu.array`) or a Lua number
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast, a complex array or
value, two arrays of a storage type and one beside an array of another dtype
@usage local A = numlu.array{1, 2, 3}
local M = A:lt(2)
print(M[1], M[2], M[3])                --> true  false  false
]]}
binary{"le", result = "bool", storage = "scalar", int = "x <= y",
       real = "x <= y",
       doc = [[
Tests element by element whether `A` is less than or equal to `B`.
The result is a bool array, false where one of the two is NaN. Storage types
as for `lt`.
Also available as method `A:le(B)`.
NumPy: `np.less_equal(a, b)`, `a <= b` (which orders complex values too) ·
Fortran: `A <= B`
@function le
@param A an array (`numlu.array`) or a Lua number
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast, a complex array or
value, two arrays of a storage type and one beside an array of another dtype
@usage local A = numlu.array{1, 2, 3}
local M = A:le(2)
print(M[1], M[2], M[3])                --> true  true  false
]]}
binary{"gt", result = "bool", storage = "scalar", int = "x > y",
       real = "x > y",
       doc = [[
Tests element by element whether `A` is greater than `B`.
The result is a bool array, false where one of the two is NaN. Storage types
as for `lt`: for raw data `U:gt(250)` finds the values near the upper limit
without a conversion.
Also available as method `A:gt(B)`.
NumPy: `np.greater(a, b)`, `a > b` (which orders complex values too) ·
Fortran: `A > B`
@function gt
@param A an array (`numlu.array`) or a Lua number
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast, a complex array or
value, two arrays of a storage type and one beside an array of another dtype
@usage local U = numlu.array({10, 255, 90}, {dtype = "uint8"})
local M = U:gt(250)
print(M[1], M[2], M[3])                --> false  true  false
]]}
binary{"ge", result = "bool", storage = "scalar", int = "x >= y",
       real = "x >= y",
       doc = [[
Tests element by element whether `A` is greater than or equal to `B`.
The result is a bool array, false where one of the two is NaN. Storage types
as for `lt`.
Also available as method `A:ge(B)`.
NumPy: `np.greater_equal(a, b)`, `a >= b` (which orders complex values too) ·
Fortran: `A >= B`
@function ge
@param A an array (`numlu.array`) or a Lua number
@param B likewise; at least one of the two is an array
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for shapes that cannot be broadcast, a complex array or
value, two arrays of a storage type and one beside an array of another dtype
@usage local A = numlu.array{1, 2, 3}
local M = A:ge(2)
print(M[1], M[2], M[3])                --> false  true  true
]]}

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
where{doc = [[
Takes each element from `X` where the mask is true and from `Y` elsewhere.
`X` and `Y` are arrays, which are stretched like the operands of `add`, or
Lua values; the mask `M`, always a bool array, is stretched too. Both exist
before the choice: `numlu.where(A:gt(0), A:log(), 0)` computes every
logarithm.

The dtype is the one that `X` and `Y` have in common, as for `concat`: two
bool arrays stay bool, a storage type goes only with its own dtype. A Lua
number beside an array is weak; beside an integer storage type it is an
integer in its range. Two Lua integers give int64, otherwise two numbers
give float64 or complex128; two Booleans give bool.
There is no method: the mask stands first.
NumPy: `np.where(m, x, y)` (any dtype as the mask) · Fortran:
`merge(X, Y, M)`
@function where
@param M the mask, a bool array (`numlu.array`)
@param X an array (`numlu.array`), a Lua number, an lcomplex value or a
Boolean
@param Y likewise
@tparam[opt] table opts `out`: an array of the shape of the result that
takes it and is returned
@return a new array (`numlu.array`), or that of `out`
@raise an `error()` for a mask that is not bool, shapes that cannot be
broadcast, dtypes that cannot be combined, a Boolean beside a number and a
number outside the range of the storage type
@usage local A = numlu.array{1, numlu.nan, 3}
local B = numlu.where(A:isnan(), 0, A)
print(B[1], B[2], B[3])                --> 1.0  0.0  3.0
print(numlu.where(A:gt(2), 1, 0).dtype) --> int64
]]}
zero{}

-- ---- Reductions ------------------------------------------------------

reduce{"sum", int = "nl_iadd(a, x)", real = pairwise, complex = pairwise}
reduce{"prod", int = "nl_imul(a, x)", real = "a * x",
       complex = "nl_cmul(a, x)"}
reduce{"mean", real = pairwise, complex = pairwise}
reduce{"min", select = "<"}
reduce{"max", select = ">"}
reduce{"all", bool = "a & x"}
reduce{"any", bool = "a | x"}
reduce{"count", as = "bool", int = "nl_iadd(a, x)"}
reduce{"var", about = "mean", real = pairwise}
reduce{"std", about = "mean", real = pairwise}
reduce{"minloc", select = "<", place = true}
reduce{"maxloc", select = ">", place = true}

accumulate{"cumsum", row = "add", int = "nl_iadd(a, x)", real = "a + x",
           complex = "nl_cadd(a, x)"}
accumulate{"cumprod", row = "mul", int = "nl_imul(a, x)", real = "a * x",
           complex = "nl_cmul(a, x)"}

-- ---- Sorting and searching -------------------------------------------

sort{}
search{}
