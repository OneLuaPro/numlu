# Traps

Where a line does not do what it says, numlu raises an error if it can. Some
decisions Lua takes without asking numlu, though. This page lists them: first
the lines that run and do something else, then the errors that you will meet
most often, with the line to write instead.

**Status:** numlu is under development. Everything on this page works today.

The examples use these arrays:

```lua
local numlu = require "numlu"
local A = numlu.array{{1, 0, 3},
                      {4, 5, 0}}
local B = A:copy()
```

## Lines that run but do something else

### `A == 0` is false

Lua compares an array with a number, a string or `nil` without asking numlu,
and the answer is always "not equal". So `A == 0` is `false` and `A ~= 0` is
`true`, whatever the array holds. Compare the elements with `eq`, `ne`, `lt`,
`le`, `gt` and `ge`:

```lua
print(A == 0)                   -- false
print(A:eq(0))
-- numlu.array<bool>(2, 3)
--   false   true  false
--   false  false   true
print(A:eq(0):any())            -- true
```

With a single element `==` works as usual, because `A(1, 2)` and `A[k]` are
Lua numbers: `A(1, 2) == 0` is `true`.

### An array is true in every condition

Lua counts everything but `nil` and `false` as true, also an array full of
`false`. `if A:gt(10) then` always runs its body. Say which elements you
mean:

```lua
if A:gt(10) then print("always") end    -- always
if A:gt(10):any() then print("never printed") end
if A:ge(0):all() then print("no negative element") end
-- no negative element
```

The common line `local W = weights or numlu.ones(3)` is fine: it asks only
whether `weights` is `nil`.

### `and`, `or` and `not` do not combine masks

They follow the same rule and return one of their operands: `M1 and M2` is
simply `M2`, `M1 or M2` is `M1`, `not M` is `false`. Masks are combined with
`&`, `|`, `~` (exclusive or) and `~M` (not):

```lua
print(A:gt(0) and A:lt(4))      -- only A:lt(4): the 0 count as well
-- numlu.array<bool>(2, 3)
--    true   true   true
--   false  false   true
print(A:gt(0) & A:lt(4))        -- between 0 and 4
-- numlu.array<bool>(2, 3)
--    true  false   true
--   false  false  false
```

For the same reason `M and 1 or 0` is always 1. The choice for each element
is `numlu.where(M, 1, 0)`.

### `ipairs` runs through and then fails

`ipairs` stops at the first `nil`, but an array has no `nil` after its last
element: `A[#A + 1]` is an error, so that a loop that goes one too far is
noticed. `ipairs(A)` therefore visits every element and ends with this error.
Take `pairs` or count:

```lua
for k, v in pairs(A) do io.write(k, ":", v, " ") end
print()
for k = 1, #A do A[k] = A[k] + 1 end
for _, v in ipairs(A) do B[1] = v end
-- error: index 7: the array has 6 elements
```

`pairs(A)`, `A[k]` and `#A` go over all elements of a matrix in column order,
not over its rows: `A[2]` is the element below `A[1]`.

### A second name is not a copy

`local C = A` gives the same array a second name, as with Lua tables. A
slice, `transpose`, `reshape` and the other views are new arrays on the same
memory. Writing into one of them changes `A`:

```lua
A = numlu.zeros(2, 3)
local first = A(1, ":")
first:fill(7)
print(A)
-- numlu.array<float64>(2, 3)
--   7.0  7.0  7.0
--   0.0  0.0  0.0
```

Write `A(1, ":"):copy()` for a row of its own, and `A:readonly()` to hand out
an array that nobody can change through it. The list of all views is in
@{03-slicing-broadcasting.md|Slicing and broadcasting}.

### Only the last call in a list gives all its results

`maxloc`, `minloc` and `nonzero` return one index for each axis, `split` one
array for each part. Lua keeps only the first result of a call that is not
the last one in a list:

```lua
A = numlu.array{{1, 0, 3}, {4, 5, 0}}
print(A:maxloc())               -- 2  2
print(A:maxloc(), "max")        -- 2  max
local i, j = A:maxloc()
print(A(i, j), A(A:maxloc()))   -- 5.0  5.0
```

### `A * B` is not the matrix product

`*`, `/`, `^` and `1 / A` work on each element, for matrices too. With two
square matrices nothing looks wrong but the numbers. The matrix product is
`A:matmul(B)`, the inverse `A:inv()`, and a power of the matrix
`numlu.linalg.matrix_power(A, 2)`:

```lua
local R = numlu.array{{0, 1}, {1, 1}}
print(R * R)
-- numlu.array<float64>(2, 2)
--   0.0  1.0
--   1.0  1.0
print(R:matmul(R))
-- numlu.array<float64>(2, 2)
--   1.0  1.0
--   1.0  2.0
```

### `assert` does not check `numlu.lapack`

The functions of `numlu.linalg` return `nil` and a message if the data have no
result, so `assert(A:solve(b))` stops there. The routines of `numlu.lapack`
return a number, `info`, as their last result, and `assert` lets every number
pass: write `assert(info == 0, "singular matrix")`. See
@{08-errors-in-data.md|Errors in the data}.

### `math` works on numbers

`math.sqrt(A)` is an error, but `math.max(A)` and `math.min(A)` with a single
argument return the array unchanged. The functions of arrays are methods:
`A:max()`, `A:sqrt()`, `A:abs()`.

### A table in `A(...)` is a range

`x({1, 3, 5})` means from 1 to 3 with step 5, which is only element 1. The
elements 1, 3 and 5 are `x:take({1, 3, 5})`:

```lua
local x = numlu.seq(10, 90, 10)
print(x({1, 3, 5}))
-- numlu.array<float64>(1)
--   10.0
print(x:take({1, 3, 5}))
-- numlu.array<float64>(3)
--   10.0  30.0  50.0
```

### As a key of a table, an array stands for itself

`seen[A]` finds the same Lua object again, not an array with the same
elements. Every `A(1, ":")` is a new object, so it is never found. In the
same way `rawequal(A, B)` tells whether both are the same object, and
`A:equal(B)` whether they have the same elements.

### NaN and whole numbers

Two more differences arise without a message: every comparison with NaN is
false, so `~x:gt(5)` is not `x:le(5)`, and an int64 array becomes float64
beside a Lua float such as `2.0`. Both are explained in
@{04-dtypes-nan.md|dtypes and NaN}.

## Errors you will meet

<table>
<tr><th>You write</th><th>What is wrong</th><th>Write</th></tr>
<tr><td><code>A == B</code>, <code>A ~= B</code></td>
<td>Lua could return only one Boolean; it is not clear which one you
want</td>
<td><code>A:equal(B)</code> for the whole arrays, <code>A:eq(B)</code> for
each element</td></tr>
<tr><td><code>A &lt; B</code>, <code>A &gt;= 0</code></td>
<td>the same</td>
<td><code>A:lt(B)</code>, <code>A:ge(0)</code></td></tr>
<tr><td><code>"A = " .. A</code></td>
<td>text and array are not joined</td>
<td><code>"A = " .. tostring(A)</code></td></tr>
<tr><td><code>A.sum(1)</code></td>
<td>the point instead of the colon: the array is missing</td>
<td><code>A:sum(1)</code></td></tr>
<tr><td><code>A + {1, 2, 3}</code></td>
<td>a Lua table is not an array</td>
<td><code>A + numlu.array{{1, 2, 3}}</code></td></tr>
<tr><td><code>A - A:mean(1)</code></td>
<td>a matrix and a 1-D array: row or column?</td>
<td><code>A - A:mean(1, {keepdims = true})</code></td></tr>
<tr><td><code>A(2)</code></td>
<td>a matrix needs one index or slice for each axis</td>
<td><code>A(2, ":")</code> for the row, <code>A[2]</code> for the second
element</td></tr>
<tr><td><code>A[0]</code>, <code>A[-1]</code></td>
<td>indices count from 1, nothing counts from the end</td>
<td><code>A[1]</code>, <code>A[#A]</code></td></tr>
<tr><td><code>A(1, 2) = 5</code></td>
<td>a syntax error of Lua: nothing can be assigned to a call</td>
<td><code>A:set(1, 2, 5)</code></td></tr>
<tr><td><code>x[#x + 1] = v</code></td>
<td>an array does not grow</td>
<td>collect the values in a Lua table, then
<code>numlu.array(t)</code></td></tr>
<tr><td><code>A:any()</code> on numbers</td>
<td>a condition is missing</td>
<td><code>A:ne(0):any()</code></td></tr>
<tr><td><code>numlu.sqrt(2)</code></td>
<td>there is no array among the arguments</td>
<td><code>math.sqrt(2)</code></td></tr>
<tr><td><code>A:solve(b):sum()</code></td>
<td>"attempt to index a nil value": the matrix is singular or has a NaN, and
<code>solve</code> returned <code>nil</code> and a message</td>
<td><code>assert(A:solve(b)):sum()</code></td></tr>
<tr><td><code>A:sum{axis = 1}</code></td>
<td>the axis is no option</td>
<td><code>A:sum(1)</code></td></tr>
</table>

The error of `==` also hits other people's code that compares any two values,
such as `assert.are.same` of busted or a search in a list of arrays. In tests
take the assertions `assert.array_equal` and `assert.allclose` of
`numlu.testing`, in a search `rawequal`.
