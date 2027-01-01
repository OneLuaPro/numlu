# Slicing and broadcasting

This page describes how to read and write parts of an array, which
operations share memory with their input, and how arrays of different
shapes combine in elementwise operations.

**Status:** numlu is under development. This page describes numlu as it is
designed; the reference lists the functions that exist today. `A(...)` with
indices and slices, `A[k]`, `A[k] = v`, `pairs(A)`, `A:size(k)`, `set`,
`assign` and `fill` work, and so do all views, `copy`, `astype`, `ravel`,
`totable`, `triu`, `tril`, `adjoint`, `concat` and `stack`, `equal`,
`allclose`, `isclose` and `print(A)`; `assign`, `allclose` and `isclose` with
broadcasting, `assign` and `fill` with `{mask = M}`, and `take`, `put`,
`pack` and `nonzero`.

## Memory order

numlu stores arrays in column order, as Fortran, MATLAB and LAPACK do: in
a matrix the elements of a column follow each other in memory. The logical
order of an array is always column order, whatever its memory layout:
`A[k]`, `ravel`, `reshape`, `totable` and `pairs(A)` count down the first
axis first. `print(A)` shows the rows as they are read mathematically, an
array with more axes as one matrix after the other, `(:, :, k)` above each.

Nested tables are rows, as written on paper:
`numlu.array{{1, 2, 3}, {4, 5, 6}}` is a 2 × 3 array; with more levels,
level k is axis k. A 1-D array, such as `numlu.array{1, 2, 3}`, is neither
row nor column.

## Reading elements

<table>
<tr><th>Expression</th><th>Result</th></tr>
<tr><td><code>A(i, j)</code></td>
<td>the element in row <code>i</code>, column <code>j</code> as a Lua value
(number, Boolean or lcomplex value); one index per axis, no fewer and no
more</td></tr>
<tr><td><code>A[k]</code></td>
<td>the k-th element in column order, for every shape (like linear indexing
in MATLAB)</td></tr>
<tr><td><code>#A</code>, <code>A:size()</code></td>
<td>the number of elements</td></tr>
<tr><td><code>A:size(k)</code></td>
<td>the length of axis k, like Fortran's <code>SIZE(A, k)</code></td></tr>
<tr><td><code>A.shape</code>, <code>A.ndim</code>, <code>A.dtype</code></td>
<td>the shape as a new table, the number of axes, the dtype as a
string</td></tr>
</table>

```lua
for k = 1, #A do s = s + A[k] end        -- every element, any shape
for k, v in pairs(A) do print(k, v) end  -- linear index and value
for j = 1, A:size(2) do print(A(1, j)) end
```

`A[2.0]` is the same as `A[2]`, as for Lua tables. `ipairs(A)` is not
supported: it ends with the error of `A[#A + 1]`, which stays an error so
that off-by-one mistakes are loud. `A.shape` builds a table on every access;
in a loop use `A:size(k)`.

## Slices

As soon as one argument of `A(...)` is a slice, the result is a view: a new
array object on the same memory, without a copy.

<table>
<tr><th>Slice</th><th>Meaning</th><th>Fortran</th></tr>
<tr><td><code>{a, b}</code></td><td><code>a</code> to <code>b</code>
inclusive</td><td><code>a:b</code></td></tr>
<tr><td><code>{a, b, s}</code></td><td>with step <code>s</code></td>
<td><code>a:b:s</code></td></tr>
<tr><td><code>{5, 1, -1}</code></td><td>backwards</td>
<td><code>5:1:-1</code></td></tr>
<tr><td><code>{a, n}</code></td><td>from <code>a</code> to the end, with
<code>n</code> the length of the axis: <code>#x</code> for 1-D,
<code>A:size(k)</code> for axis k</td><td><code>a:</code></td></tr>
<tr><td><code>i</code></td><td>one index; the axis is dropped</td>
<td><code>i</code></td></tr>
<tr><td><code>{i, i}</code></td><td>one index; the axis stays, with
length 1</td><td><code>i:i</code></td></tr>
<tr><td><code>":"</code></td><td>the whole axis</td><td><code>:</code></td></tr>
</table>

```lua
local row = A(2, ":")            -- 1-D view of row 2
local col = A(":", 3)            -- 1-D view of column 3
local blk = A({2, 5}, {1, n, 2}) -- rows 2 to 5, every second column
local last = x({#x - 9, #x})     -- the last ten elements of a 1-D array
```

A column is contiguous in memory, a row is not; numlu handles both, but a
loop over columns is the faster one.

### The rules

- **Bounds are inclusive and must lie in `0 … n + 1`**, where `n` is the
  length of the axis; the length of a range is `max(0, (b − a + s) // s)`,
  as in Fortran. A range of length 0 is empty; every element of a
  non-empty range must lie in `1 … n`. Step 0 is an error. With `n = 5`:
  `{5, 1}`, `{2, 0}`, `{1, 0}`, `{6, 5}` and `{4, 2}` are empty;
  `{7, 3}`, `{0, 3}`, `{2, 100}`, `{0, 0}`, `{1, 5, 0}`, `{1, -1}` and
  `{-2, 8}` are errors. On an empty axis `":"` and `{1, 0}` are empty, so
  `{1, n}` works there too.
- So empty ranges need no special case: `A({k + 1, n}, ":")` with `k = n`
  is simply empty. Bounds that do not fit the axis at all (a wrong variable,
  a mixed-up axis, a file shorter than expected) are an error at once.
  What numlu cannot catch is a swapped pair inside the axis: `{4, 2}` looks
  like a deliberately empty range.
- **Nothing counts from the end.** A negative index or bound is an error,
  in `A(...)`, `A[k]`, `set`, `take` and `put`. From the end one writes the
  length, as in Fortran: `A[#A]`, `x({n - k + 1, n})` with `local n = #x`,
  `A(A:size(1), j)`. Negative steps are fine; a step is not a position.
- **A slice table has two or three fields.** `{a}` alone is an error with a
  hint that names the length (`use {3, A:size(2)} (here 800)`), because a
  `nil` in `{i, j}` turns it into `{i}` and must not silently mean "to the
  end". `{}`, extra keys and strings other than `":"` are errors as well.
  A table is always a slice, never a list of indices: `x({1, 3, 5})` is 1
  to 3 with step 5, so only element 1.
- **0 is not an index.** It appears only as a bound of an empty range.

## Views and copies

The rule is fixed and does not depend on the layout:

- **Always a view:** slicing with `A(...)`, `transpose`, `permute`,
  `squeeze`, `expand`, `diagonal`, `flip`, `real`, `imag` (complex arrays
  only), `reshape`, `readonly` and `split`.
- **Always a copy:** everything else: arithmetic and the mathematical
  functions, `copy`, `astype`, `ravel`, `concat`, `triu`, `adjoint` and so
  on.

A view shares the memory: writing through it changes the original, and the
memory stays alive as long as any view of it does. `reshape` is a view only
when `A:isfortran()` holds (contiguous in column order) and an error
otherwise, with the hint `A:copy():reshape(...)`; it never copies silently.
`A:copy()` always returns a new array in column order, ready for
`numlu.lapack`; results of computations are in column order too, also for
transposed inputs.

```lua
local A = numlu.seq(1, 6):reshape(2, 3) -- rows 1 3 5 and 2 4 6
local T = A:transpose()                 -- 3 x 2, T(j, i) is A(i, j)
A:diagonal():fill(0)                    -- the main diagonal
local up = A:flip(1)                    -- the rows upside down
local l, m, r = A:split(3, 2)           -- the three columns, each 2 x 1
local B = numlu.zeros(2, 3, 4):permute(3, 1, 2)  -- 4 x 2 x 3
local Z = numlu.zeros(4, {dtype = "complex128"})
Z:imag():fill(1)                        -- writes the imaginary parts
```

`transpose` of a 1-D array is an error. A row is `v:expand(1)` (1 × n), a
column `v:expand(2)` (n × 1); `expand` is always a view. `squeeze` leaves at
least one axis, because there are no 0-D arrays. `flip` needs the axis for
two or more axes. `diagonal(k)` counts from the main diagonal, `k > 0` lies
above it; a `k` beyond the corners of the matrix is an error. `split` needs
a number of parts that divides the length; parts of other lengths are
slices. Nothing can be written through `A:readonly()` or a view of it.

```lua
local B = A(1, ":"):copy()              -- row 1 in memory of its own
local r = A:transpose():ravel()         -- the rows one after the other
local I = A:astype("int16")             -- cut off towards zero, checked
local t = A:totable()                   -- nested Lua tables, t[i][j]
```

`A:isfortran()` tells whether the elements lie in column order without gaps,
`A:iscontiguous()` whether they do in column or in row order. For a C
library that wants its matrices by rows, `A:copy{order = "C"}` lays the
copy out in row order; it stays the same array for every function of numlu,
`A[k]` counts down the columns as before.

`astype` brings the elements into another dtype and checks them: a value
that an integer dtype cannot hold is an error that names the element
(`A(3, 1) is 300, outside the range of uint8`). A complex array becomes a
real one through `A:real()`, `A:imag()` or `A:abs()`.

```lua
local U = A:triu()                      -- 0 below the main diagonal
local L = A:tril(-1)                    -- only what lies below it
local H = A:adjoint()                   -- conjugate transpose, a copy
```

`triu(k)` and `tril(k)` count the diagonals as `diagonal(k)` does, but every
`k` is allowed: beyond the corners nothing or everything is left. `adjoint`
copies real arrays too, so that its result never shares memory; for real
arrays `A:transpose()` is the same matrix as a view.

## Joining

`concat` joins the arrays of a list along an axis they have, `stack` along a
new one:

```lua
local A = numlu.array{{1, 2}, {3, 4}}
local v = numlu.array{5, 6}
numlu.concat({A, v:expand(1)})          -- 3 x 2: v is the last row
numlu.concat({A, v:expand(2)}, 2)       -- 2 x 3: v is the last column
numlu.stack({v, v})                     -- 2 x 2: every column is v
numlu.stack({A, A})                     -- 2 x 2 x 2: S(":", ":", k)
```

- Without an axis `concat` joins along axis 1, `stack` appends the new axis
  at the end; `numlu.stack(t, k)` puts it at position k.
- Nothing is broadcast: `concat` needs the same number of axes and the same
  lengths except along the axis, `stack` the same shape. Errors name the
  array: `numlu.concat: t[1] has shape 2x3, t[3] 3x3; ...`.
- The result has the dtype all arrays fit into (`bool`, `int64`, `float64`,
  `complex128`, in this order). A storage type joins only its own dtype.
- Both copy all elements. A loop that appends to an array in every step
  copies it every time; collect the parts in a Lua table and join them once
  after the loop.

## Writing

- One element: `A:set(i, j, v)` or `A[k] = v`; the last argument of `set`
  is the value.
- A part: through its view, which shares the memory:
  `A({2, 5}, ":"):assign(B)` copies `B` in (with broadcasting),
  `A({2, 5}, ":"):fill(0)` sets every element. `assign` stretches axes of
  length 1 of `B`, never the target; an array goes into `assign`, a single
  value into `fill`.
- Every assignment with a string key is an error: `A.shape = {2, 3}` with a
  hint to `reshape`, `A.dtype = "int64"` with a hint to `astype`.
- An array does not grow: `A[#A + 1] = v` is an error.
- A read-only array cannot be written; `A:copy()` gives one that can.

A value that the array cannot hold is an error, and the array stays as it
was.

The same rule holds for every way of writing: a Lua number is converted as
Lua converts it (a float with an integer value goes into an integer dtype,
otherwise an error) and checked against the range of the target, also for
the storage types (`B:fill(300)` on uint8 is an error); Booleans go only
into bool arrays, and bool arrays take only Booleans. `assign` between
arrays goes from a kind to the same or a higher one (bool, integer, float,
complex): int64 into float64 is fine, float64 into int64 is an error. If
source or target has a storage type, both need the same dtype; convert with
`astype` first.

If source and target of an operation share memory, as in
`A({2, n}):assign(A({1, n - 1}))`, numlu notices it and works through a
temporary copy, so the result is the same as with separate arrays.

## Selecting by indices and masks

`A(...)` takes integers and slices only, so that it is always clear whether
an element, a view or an error comes out. Elements in any order and
elements that fulfil a condition are selected by methods, which copy:

<table>
<tr><th>Expression</th><th>Result</th></tr>
<tr><td><code>A:take({7, 2, 2})</code></td>
<td>the elements 7, 2 and 2 in column order, as <code>A[k]</code> counts
them</td></tr>
<tr><td><code>A:take({3, 1}, 1)</code></td>
<td>the rows 3 and 1; with the axis 2 the columns 3 and 1</td></tr>
<tr><td><code>A:pack(A:gt(0))</code></td>
<td>the positive elements, 1-D, in column order</td></tr>
<tr><td><code>A:take(A(":", 1):gt(0):nonzero(), 1)</code></td>
<td>the rows whose first element is positive</td></tr>
<tr><td><code>A:put({7, 2}, 0)</code></td>
<td>writes 0 into the elements 7 and 2; an array as the second argument has
one value for each index</td></tr>
<tr><td><code>A:fill(0, {mask = A:lt(0)})</code></td>
<td>writes 0 into every negative element</td></tr>
<tr><td><code>A:assign(B, {mask = A:isnan()})</code></td>
<td>writes the elements of <code>B</code> where <code>A</code> has a
NaN</td></tr>
</table>

Indices are a Lua table of integers or an int64 array, as `argsort`,
`searchsorted` and `nonzero` return it; they count from 1, and one that does
not exist is an error before anything is written. A mask is a bool array, as
the comparisons return it, of exactly the shape of the array: it is not
stretched. A reduction of the chosen elements needs no copy:
`A:mean({mask = M})`.

## Broadcasting

Elementwise operations (`+`, `-`, `*`, `/`, the mathematical functions,
the comparisons, `isclose`, `assign`, `where`) combine arrays element by
element. Their shapes must match by a strict rule:

- **The arrays must have the same number of axes.**
- **An axis of length 1 is stretched** to the length of the other operand,
  without a copy.
- **A Lua number or lcomplex value fits every array.**

A different number of axes is an error with a hint:

```lua
local A = numlu.zeros(3, 4)
local v = numlu.ones(4)
local B = A - v
-- error: numlu.sub: ndim 2 and 1 differ; use v:expand(1) for a row or
-- v:expand(2) for a column
B = A - v:expand(1)   -- subtracts v from every row (1 x 4)
```

Every reduction with an axis takes `{keepdims = true}`, which keeps the
reduced axis with length 1. So the usual step "subtract the mean of every
channel", with one channel per column, reads

```lua
local centered = A - A:mean(1, {keepdims = true})   -- 1 x p, stretched
```

Without `keepdims` the mean is a 1-D array, and the subtraction an error.
For the mean of every row it is `A - A:mean(2, {keepdims = true})`, with an
m × 1 array.

The dtype of the result follows from the operands, not from their shapes; see
@{04-dtypes-nan.md|dtypes and NaN}.

### Examples

```lua
local A = numlu.array{{1, 2, 3}, {4, 5, 6}}
-- one factor for each column: a 1 x 3 array; for each row: 2 x 1
print(A * numlu.array{{1, 10, 100}})
-- numlu.array<float64>(2, 3)
--     1.0   20.0  300.0
--     4.0   50.0  600.0
print(A * numlu.array{{1}, {10}})
-- numlu.array<float64>(2, 3)
--    1.0   2.0   3.0
--   40.0  50.0  60.0

-- every column to mean 0 and standard deviation 1
local keep = {keepdims = true}
local z = (A - A:mean(1, keep)) / A:std(1, keep)
print(z(1, ":"))
-- numlu.array<float64>(3)
--   -0.7071  -0.7071  -0.7071

-- a column and a row stretch each other: all products, all differences
local u, v = numlu.seq(1, 3), numlu.seq(1, 4)
print(u:expand(2) * v:expand(1))
-- numlu.array<float64>(3, 4)
--   1.0  2.0  3.0   4.0
--   2.0  4.0  6.0   8.0
--   3.0  6.0  9.0  12.0
local distance = (u:expand(2) - v:expand(1)):abs()      -- 3 x 4

-- three operands: the mask has one value for each row
local good = numlu.array{{true}, {false}}
print(numlu.where(good, A, 0))
-- numlu.array<float64>(2, 3)
--   1.0  2.0  3.0
--   0.0  0.0  0.0
```

Two long vectors make a large matrix: `u:expand(2) - v:expand(1)` with
10,000 elements each has 100 million elements, 800 MB. If a result is
unexpectedly large, a row has met a column.

### Where nothing is stretched

- **The array that is written**: `{out = C}` has exactly the shape of the
  result, and `V:assign(B)` stretches only `B`.
- **Masks of `pack`, `assign`, `fill` and the reductions** have exactly the
  shape of the array. The mask of `where` is an operand and is stretched.
- **`A:equal(B)`** gives `false` for two shapes, where `A:allclose(B)`
  stretches.
- **`concat` and `stack`** join the arrays as they are.

### Why so strict

For arrays with different numbers of axes there are two
common rules, and they compute different things on a square matrix. NumPy
aligns at the right (a 1-D array fits the last axis and is subtracted from
every row), Julia at the left (a 1-D array is a column). The strict rule
means the same under both readings. It may be relaxed later without
breaking a script.

A view whose axis numlu stretched internally is read-only, because one
element would appear several times; `expand` itself stays writable. `matmul`
with a 1-D operand is not broadcasting: a 1-D array is a row on the left and
a column on the right.
