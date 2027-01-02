# Introduction

numlu is a package of N-D arrays for Lua 5.5 on Windows and Linux. It is
familiar to NumPy users, but it counts like Fortran and MATLAB: indices and
axes start at 1, and arrays are stored in column order. Linear algebra, FFT,
random numbers and the elementwise functions run on Intel oneMKL, which is
linked into the module. numlu is developed at
[github.com/OneLuaPro/numlu](https://github.com/OneLuaPro/numlu) and
released under the MIT license; the `README.md` there shows how to build it
with the standard Lua 5.5.

**Status:** numlu is under development; version 0.1 is not released yet, and
names may still change. Working today: creating, indexing, writing, joining
and printing arrays, views and slices, the operators and elementwise
functions, comparisons and `where`, the reductions `sum`, `prod`, `mean`,
`var`, `std`, `min`, `max`, `minloc`, `maxloc`, `all`, `any` and `count`,
which can leave out NaN or masked elements, the cumulative functions
`cumsum` and `cumprod`, sorting and searching (`sort`, `argsort`, `unique`,
`searchsorted`), `diff`, selecting by indices and masks (`take`, `put`,
`pack`, `nonzero`, `{mask = M}` of `assign` and `fill`), arrays shared
between lanes, the routines of BLAS (`numlu.blas`), the LAPACK routines for
linear systems, least squares, eigenvalues, singular values and QR
(`numlu.lapack`), the products of `numlu.linalg` (`matmul`, `dot`, `vdot`,
`outer`, `cross`, `trace`, `matrix_power`), its solvers (`solve`, `lstsq`,
`inv`, `pinv`, `det`) and decompositions (`lu`, `qr`, `cholesky`, `svd`,
`eig`, `eigh`), `norm`, `cond` and `rank`, and the C API. Still to come:
random numbers, statistics, file formats and FFT.
The manual describes numlu as it is designed, so some examples use functions
that do not exist yet; the reference (the modules in the index) lists only
what exists today. The file
[PLAN.md](https://github.com/OneLuaPro/numlu/blob/main/PLAN.md) shows the
state task by task.

## Loading

```lua
local numlu = require "numlu"
```

`require "numlu"` loads the core and every C submodule at once:

<table>
<tr><th>Module</th><th>Content</th></tr>
<tr><td><code>numlu</code></td>
<td>the core: creating arrays, shape, indexing and selection, elementwise
mathematics, comparisons, reductions, sorting and searching, joining and
splitting</td></tr>
<tr><td><code>numlu.linalg</code></td>
<td>convenient linear algebra: <code>solve</code>, <code>eig</code>,
<code>svd</code>, <code>lstsq</code>, <code>inv</code>, <code>det</code>,
<code>norm</code>, <code>matmul</code></td></tr>
<tr><td><code>numlu.blas</code>, <code>numlu.lapack</code></td>
<td>thin, almost one-to-one access to the BLAS and LAPACK routines, which
write into the arrays they get</td></tr>
<tr><td><code>numlu.fft</code></td><td>fast Fourier transforms</td></tr>
<tr><td><code>numlu.random</code></td><td>random numbers</td></tr>
<tr><td><code>numlu.stats</code></td>
<td>statistics of measurement data: quantiles, histograms, moments</td></tr>
<tr><td><code>numlu.io</code></td>
<td><code>.npy</code>, CSV, raw binary data and MATLAB <code>.mat</code>
files</td></tr>
<tr><td><code>numlu.signal</code></td>
<td>window functions and <code>convolve</code></td></tr>
<tr><td><code>numlu.testing</code></td>
<td>assertions for busted tests; a Lua file, loaded only with
<code>require "numlu.testing"</code></td></tr>
</table>

`require "numlu.linalg"` and the other submodule names give the same tables
as the fields `numlu.linalg` and so on, also without `require "numlu"`
first. `require "numlu"` also loads
[lcomplex](https://github.com/OneLuaPro/lcomplex), whose values are numlu's
complex scalars (`numlu.complex`).

The module tables are strict: a field that does not exist is an error, not
`nil`, with a hint where numlu knows one:

```lua
numlu.zeross(3)
-- error: numlu.zeross does not exist; did you mean numlu.zeros?
numlu.arange(1, 5)
-- error: numlu.arange does not exist; use numlu.seq (stop is inclusive)
```

`rawget(numlu, name)` tests for a field without an error. Only
`numlu.features` is a plain table.

## A first look

```lua
local numlu = require "numlu"

-- Three channels (rows) with four samples each; -1 marks a failed reading
local U = numlu.array{{1.0, 1.2,  -1, 1.1},
                      {2.0, 2.1, 2.3, 2.2},
                      {0.5,  -1, 0.4, 0.6}}
local valid = U:ge(0)                 -- elementwise, a bool array
print(valid:count(2))                 -- the valid samples of each channel
-- numlu.array<int64>(3)
--   3  4  3
print(U:max(), valid:all())           -- 2.3  false
local gain = numlu.array{{10}, {20}, {100}}  -- one factor per channel
print(numlu.where(valid, U * gain, 0/0))     -- * is elementwise
-- numlu.array<float64>(3, 4)
--   10.0  12.0   nan  11.0
--   40.0  42.0  46.0  44.0
--   50.0   nan  40.0  60.0
local second = U(2, ":")              -- a view of row 2, no copy
second:fill(0)                        -- so this writes into U
print(U:max(2))                       -- the largest sample of each channel
-- numlu.array<float64>(3)
--   1.2  0.0  0.6
```

With `numlu.linalg`, of which `matmul`, `solve`, `inv`, `det`, `norm` and
`trace` are methods too:

```lua
local linalg = numlu.linalg

local A = numlu.array{{4, 1}, {2, 3}} -- the inner tables are rows: 2 x 2
local b = numlu.array{1, 2}           -- a 1-D array of length 2
local x = assert(linalg.solve(A, b))  -- A x = b
print(x)
print(A:matmul(x))                    -- the same as linalg.matmul(A, x)
print(A * A)                          -- the elementwise one is *
print(A(1, ":"))                      -- the first row, a view
print(A[2])                           -- 2.0, the second element in column order
```

`print(A)` shows dtype and shape, then the rows:

```lua
print(numlu.array{{1, 2.5}, {-3, 100}})
-- numlu.array<float64>(2, 2)
--    1.0    2.5
--   -3.0  100.0
```

Arrays of 1000 elements or more are shortened to the ends of their axes, and
floats show at most 4 digits after the point; `numlu.printoptions` changes
both. `A[k]` and `A(i, j)` give the exact value.

## Conventions

- **1-based and in column order.** `A(i, j)` is row `i`, column `j`; axis
  1 is the first axis; `A[k]` is the k-th element in column order, for every
  shape, and `#A` is the number of elements. Nothing counts from the end: a
  negative index is an error, the last element is `A[#A]`. See
  @{03-slicing-broadcasting.md|Slicing and broadcasting}.
- **Operators are elementwise.** `+ - * / ^ % //` work element by element,
  with broadcasting and with Lua numbers and lcomplex values as scalars,
  and `& | ~` combine bool arrays: `A:gt(0) & A:lt(5)`. Each operator is a
  function too (`A + B` is `A:add(B)`), which takes `{out = C}` as well.
  Matrix operations are methods and functions: `A:matmul(B)`, `A:solve(b)`.
  `==`, `<` and `<=` between arrays are an error; compare with `A:eq(B)`,
  `A:lt(B)`, `A:equal(B)`. `A == 0` is silently `false`, see
  @{05-traps.md|Traps}.
- **Optional arguments in one table.** Required arguments come first and
  positionally; everything optional goes into one options table at the end:
  `numlu.zeros(3, 4, {dtype = "int64"})`, `A:sum(1, {keepdims = true})`. An
  unknown option is an error that lists the allowed ones
  (`numlu.zeros: unknown option 'dtyp' (allowed: dtype)`), and so is a
  value of the wrong type.
- **Every function is also a method** where it takes an array first:
  `numlu.add(A, B)` and `A:add(B)` are the same function.
- **Views and copies follow a fixed rule.** Slicing, `transpose`,
  `reshape`, `real`, `imag` and the other functions of the reference that say
  so return a view on the same memory; everything else returns a new array.
- **There are no 0-D arrays.** A reduction over the whole array returns a
  Lua value: `A:sum()` is a number.

## dtypes

Arrays compute in `float64` and `complex128`; `int64` and `bool` serve as
indices, counters and masks; `int8`, `uint8`, `int16`, `uint16`, `int32`,
`uint32`, `float32` and `complex64` store data compactly (raw data of
instruments, MATLAB `single`) and are converted with `A:astype("float64")`
for computing. dtypes are strings: `{dtype = "int16"}`. A constructor makes
`float64` by default, also from Lua integers. The dtype of a result and the
rules for NaN are in @{04-dtypes-nan.md|dtypes and NaN}.

## Memory

The data of an array live outside Lua, in memory of numlu's own; Lua's
collector sees only the small array object. numlu therefore counts the
bytes of the arrays each Lua state creates and runs a full collection
itself when they pass a threshold (`numlu.gcoptions`; by default 64 MB, or
twice the Lua heap after numlu's last collection, at most 1 GB), and once
more before it reports `not enough memory`. A loop over large temporary
arrays needs nothing more. To free an array at once, use `<close>` or
`A:free()`:

```lua
do
   local T <close> = numlu.zeros(1000, 1000)   -- 8 MB
   -- ... work with T
end                                         -- freed here
```

Afterwards the array is unusable: every use raises an error. A view or
another lane that shares the memory keeps it alive; `A:free()` returns
whether this call freed it. `numlu.memstats()` shows the memory numlu
holds, e.g. for a leak test. Inside a finalizer numlu cannot collect, and
a finalizer may find an array it holds already released; see
@{21-lanes.md|numlu and lanes} for both and for arrays shared between
lanes.

The memory of released arrays stays with numlu for the next arrays of about
the same size, up to 64 MB in the whole process, because memory that comes
fresh from the system is slow, above all on Windows. So a program may show
up to 64 MB more than its arrays need; `numlu.memstats().kept_bytes` tells
how much it is. `numlu.config{keep_bytes = 0}` gives it back and keeps
nothing from then on. An array of 64 MB or more is not kept by default: a
loop over such arrays becomes faster with a higher limit, for example
`numlu.config{keep_bytes = 2^29}` for 512 MB, or without new arrays at all,
with `{out = A}`. What that saves is in
@{06-fast-loops.md|Fast loops with large arrays}.

## Errors

Wrong usage raises an error with a message that names the function, the
shapes and the dtypes. A result that depends on the data, such as a
singular matrix or a damaged file, is returned as `nil, errmsg` (in
`numlu.linalg` also LAPACK's `info`), as `io.open` does. Wrap the call in
`assert` to stop there:

```lua
local x = assert(linalg.solve(A, b))
```

Without `assert`, a chained call such as `linalg.solve(A, b):sum()` on a
singular matrix reports only "attempt to index a nil value". How to react to
such a result, and what happens to NaN in the input, is in
@{08-errors-in-data.md|Errors in the data}.

## License

numlu is under the MIT license. The module also contains Intel oneMKL, which
is not open source: the Intel Simplified Software License allows using it and
passing it on unchanged, but not reverse engineering it. Whoever passes the
module on must include the license texts. They are installed in the folder
`share/doc/numlu/licenses`: `numlu.txt` for numlu, and in `oneMKL` Intel's
license and the notices of the third-party code in oneMKL.

## Further pages

- @{02-numpy-users.md|numlu for NumPy users}: every difference from NumPy,
  above all those that carried-over code does not notice.
- @{03-slicing-broadcasting.md|Slicing and broadcasting}: indices, slices,
  views, writing, and how arrays of different shapes combine.
- @{04-dtypes-nan.md|dtypes and NaN}: the dtype of a result, raw data, and
  missing values.
- @{05-traps.md|Traps}: lines that do something else than they seem to, such
  as `A == 0`, and the most common errors.
- @{06-fast-loops.md|Fast loops with large arrays}: `{out = A}`, and what
  temporary arrays cost.
- @{07-linear-algebra.md|Linear algebra}: products, systems of equations, fits
  to measured values, eigenvalues and singular values, and how good a result
  is.
- @{08-errors-in-data.md|Errors in the data}: `nil` and a message, `assert`,
  and NaN in the input of `numlu.linalg`.
- @{21-lanes.md|numlu and lanes}: arrays shared between threads.
- @{22-c-api.md|The C API}: numlu arrays in other C modules.
