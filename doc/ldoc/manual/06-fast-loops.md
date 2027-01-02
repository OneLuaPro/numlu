# Fast loops with large arrays

numlu computes whole arrays in compiled code. This page shows what that means
for loops: why a loop over elements is slow, what an expression with large
arrays costs beside its arithmetic, and how `{out = A}` and `<close>` save
most of it.

**Status:** numlu is under development. Everything on this page works today.
The times are examples from two machines, not promises; they show what is
worth a change in a script.

## Whole arrays instead of elements

Every `A[k]` and every `A(i, j)` is a call from Lua into numlu and back. One
call for the whole array does the same work without that way:

<table>
<tr><th>Time for each element</th><th>Linux</th><th>Windows</th></tr>
<tr><td>read <code>A[k]</code> in a loop</td>
<td>40 to 80 ns</td><td>110 to 120 ns</td></tr>
<tr><td><code>A + B</code> with a million elements</td>
<td>1 ns</td><td>1 ns</td></tr>
<tr><td><code>A:sum()</code> with 100,000 elements</td>
<td>0.2 to 0.3 ns</td><td>0.3 ns</td></tr>
</table>

So write a loop over elements as operations on whole arrays wherever it is
possible. A condition becomes a mask:

```lua
local numlu = require "numlu"
local x = numlu.array{0.5, -2, 3, 0.1}

-- slow for large arrays: the loop
local s = 0
for k = 1, #x do
   if x[k] > 0 then s = s + x[k] ^ 2 end
end

-- fast: whole arrays
local positive = x:gt(0)
print((x ^ 2):sum({mask = positive}))   -- 9.26
print(numlu.where(positive, x ^ 2, 0))
-- numlu.array<float64>(4)
--   0.25  0.00  9.00  0.01
```

A call itself takes about 1 µs, however small the array is. For a handful
of numbers plain Lua is as fast; from some thousand elements on the time of
the call no longer matters.

Some loops cannot be written this way, because each step needs the result of
the one before, as in a recursive filter. Let such a loop work on a Lua
table, whose elements Lua reads without a call. With 100,000 elements the
filter below takes 76 ns for each on Linux and 155 ns on Windows, with both
conversions. With `x[k]` and an array for the result it is 100 and 250 ns.

```lua
local t = x:totable()
local y = 0
for k = 1, #t do
   y = y + 0.5 * (t[k] - y)
   t[k] = y
end
local smooth = numlu.array(t)
```

## What an expression costs

Each operator returns a new array. `(a + b) * c - a / 2` makes four of them:
three for the values in between, which nobody needs afterwards, and the
result. Their arithmetic is cheap. What takes time is their memory:

- **numlu sees too late that an array is no longer needed.** Lua frees it
  only with its next garbage collection. numlu starts one when 64 MB of new
  arrays have come together. Until then every new array lies in other memory,
  which is no longer in the cache of the processor.
- **Memory fresh from the system is slow**, above all on Windows, because the
  system has to clear it page by page. numlu therefore keeps up to 64 MB of
  the memory of released arrays for the next ones. Only what does not fit in
  there is fresh.

Three ways to write the same expression, of which the next two sections show
the second and the third:

<table>
<tr><th><code>(a + b) * c - a / 2</code></th><th>10,000 elements</th>
<th>100,000 elements</th><th>1,000,000 elements</th></tr>
<tr><td>Linux, in one line</td>
<td>19 to 50 µs</td><td>0.4 ms</td><td>5.1 ms</td></tr>
<tr><td>Linux, with <code>&lt;close&gt;</code></td>
<td>14 µs</td><td>0.3 ms</td><td>3.3 ms</td></tr>
<tr><td>Linux, with <code>{out = r}</code></td>
<td>14 µs</td><td>0.2 ms</td><td>2.6 ms</td></tr>
<tr><td>Windows, in one line</td>
<td>42 µs</td><td>0.4 ms</td><td>6.5 ms</td></tr>
<tr><td>Windows, with <code>&lt;close&gt;</code></td>
<td>22 µs</td><td>0.2 ms</td><td>5.3 ms</td></tr>
<tr><td>Windows, with <code>{out = r}</code></td>
<td>23 µs</td><td>0.2 ms</td><td>4.4 ms</td></tr>
</table>

On Linux the time of the one line with 10,000 elements depends on what the
script did before.

The line as it stands is the right choice for most of a script: it is the
easiest to read, and it took at most four times as long here. The other
two are for the inner loop that runs a thousand times.

## Writing into an array you have

With `{out = r}` a function writes its result into the array `r` instead of a
new one, and returns `r`. Make the arrays once, before the loop:

```lua
local n = 10000
local a, b, c = numlu.ones(n), numlu.ones(n), numlu.full(n, 3)
local r, h = numlu.zeros(n), numlu.zeros(n)

for step = 1, 1000 do
   a:add(b, {out = r})          -- r = a + b
   r:mul(c, {out = r})          -- r = r * c
   a:div(2, {out = h})          -- h = a / 2
   r:sub(h, {out = r})          -- r = r - h
   -- ... use r
end
print(r[1])                     -- 5.5
```

After the first two lines no array is made any more, so there is nothing to
collect either.

- **`r` may be one of the arguments**, as in the second call. numlu takes care
  that no element is overwritten before it has been read, also where only a
  part of the memory is shared. After `a:add(b, {out = a})` the old values of
  `a` are gone, of course.
- **`r` has exactly the shape of the result** and a dtype that can hold it:
  float64 for a float64 result, `bool` for a comparison. It is not stretched.
- **These functions take it**: all elementwise functions (`add`, `exp`, `gt`,
  `where` ...), the reductions along an axis (`A:sum(1, {out = s})`),
  `cumsum` and `cumprod`. Operators cannot take it, so write `a:add(b)` for
  `a + b`.
- **`assign` and `fill` write in place** as well: `r:assign(a)` copies `a`
  into `r`, where `r = a:copy()` makes a new array.
- **Sums of multiples of vectors** need no array for the product:
  `numlu.blas.axpy(x, y, {a = 2})` computes `y = 2 * x + y` in `y`, for rows
  and columns of a matrix too, and `numlu.blas.scal(y, 2)` is `y = 2 * y`.
  The functions of `numlu.blas` always write into an array you have.

`{out = r}` has one trap: `r` is the same array in every step. Whoever
collects the results in a table has to store `r:copy()`, or the table holds
the last result many times.

## Releasing an array at once

A local variable marked `<close>` releases its array at the end of the block,
without waiting for a collection. The next array of about the same size then
gets the same memory, while it is still in the cache:

```lua
for step = 1, 1000 do
   local sum <close> = a + b
   local product <close> = sum * c
   local half <close> = a / 2
   local result <close> = product - half
   -- ... use result
end
```

With 10,000 elements it is as fast as `{out = r}`, on Windows also with
100,000; in the other cases of the table it brings half of the gain or more.
It needs no arrays prepared before the loop and works for every function, also for those
without `out`, such as `sort`, `take`, `pack` and `copy`. Each value in
between needs a name, though: in `(a + b) * c` nothing refers to `a + b`, so
nothing can release it.

`A:free()` does the same at a place of your choice. An array that is released
raises an error when it is used again. If a view or another lane still holds
the same memory, it stays until they have gone too.

## Very large arrays

numlu keeps 64 MB of released memory, so an array of 64 MB (8.4
million float64 elements) or more comes fresh from the system every time,
and neither `<close>` nor `free` changes that. With `{out = r}` it does not
matter. Otherwise raise the limit, if the machine has the memory:

```lua
numlu.config{keep_bytes = 2^29}         -- 512 MB, for the whole process
```

`a + a` with 12 million elements (96 MB) takes 26 ms on Linux and 35 ms on
Windows, with the higher limit 15 and 14 ms, and with `{out = r}` the same.

`numlu.memstats()` shows where the memory is: `live_bytes` for the arrays that
exist, garbage included, `kept_bytes` for the released memory that numlu
keeps, `peak_bytes` for the largest amount so far.

## Beside many Lua tables

A garbage collection looks at every table and every string of the script. With
some hundred thousand of them it takes longer than the arithmetic on a large
array, and a loop with temporary arrays needs one again and again. numlu
waits longer between two collections if the script holds much Lua data, which
bounds the cost but does not remove it. `{out = r}` does, because it leaves
no garbage. It also helps to keep long lists of numbers in arrays and not in
Lua tables: to Lua an array is one object, however large it is.

## The order of the loops

A column lies in one piece in memory, the elements of a row lie apart. If a
loop takes a matrix apart, go over the columns:

```lua
local A = numlu.ones(1000, 1000)
for j = 1, A:size(2) do
   local column <close> = A(":", j)     -- a view, no copy
   -- ... work with column
end
```

The sum of every column in such a loop takes 0.8 ms on Linux and 1.5 ms on
Windows, the sum of every row 1.4 and 5 ms. Without a loop it is faster
still, and the direction hardly matters: `A:sum(1)` and `A:sum(2)` take 0.3
to 0.4 ms on both. So store the samples
of a channel in a column, and look for a function with an axis before you
write a loop.

## Solving with one matrix many times

Most of the work of solving `A x = y` is the decomposition of `A`, which does
not depend on `y`. If a loop solves with the same matrix again and again,
decompose it once before the loop:

```lua
local lapack = numlu.lapack
local A = numlu.array{{2, 1}, {4, 4}}
local ipiv, info = lapack.getrf(A)      -- A has its factors now
assert(info == 0, "the matrix is singular")
local y = numlu.zeros(2)
for k = 1, 3 do
   y[1], y[2] = 3 * k, 8 * k
   lapack.getrs(A, ipiv, y)             -- y has the solution now
end
print(y[1], y[2])               -- 3.0  3.0
```

For a matrix of 500 × 500 the decomposition took 1.7 ms on Linux and each
solution 0.03 ms. If all right-hand sides are known before, put them into the
columns of one matrix and call `A:solve(B)` once; see
@{07-linear-algebra.md|Linear algebra}.

## Collecting results

An array does not grow. `concat` in a loop copies everything again in every
step; with 200 parts of 1000 elements that took 23 ms on Linux and 70 ms on
Windows, and one `concat` after the loop 0.1 ms:

```lua
local parts = {}
for k = 1, 200 do
   parts[k] = numlu.full(1000, k)       -- ... the next block of data
end
local all = numlu.concat(parts)
print(#all)                     -- 200000
```

If the size is known before, make the array first and write each part into its
column:

```lua
local M = numlu.zeros(1000, 200)
for k = 1, 200 do
   M(":", k):assign(parts[k])
end
```

## Several processors

numlu computes each operation in one thread. Work that can be split runs in
several lanes, which share the arrays without a copy; see
@{21-lanes.md|numlu and lanes}. There the memory that numlu keeps serves all
lanes together, so a higher `keep_bytes` can pay earlier.

## Measuring

Change a script only where the time goes. `os.clock` counts in steps of 1 ms
on Windows, so repeat what you measure often enough:

```lua
local function time(f, count)
   local start = os.clock()
   for _ = 1, count do f() end
   return (os.clock() - start) / count * 1e6    -- µs for one call
end
print(time(function() return (a + b) * c - a / 2 end, 1000))
-- for example 48.2
```

The times on this page come from
[validation/bench](https://github.com/OneLuaPro/numlu/tree/main/validation/bench)
in the repository of numlu, which measures 54 operations also against NumPy,
and from the lines shown here.
