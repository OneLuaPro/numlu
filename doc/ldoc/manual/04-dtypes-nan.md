# dtypes and NaN

This page tells which dtype a result has, what the dtypes for raw data can
do, and how NaN, the mark for a missing or undefined value, passes through a
computation.

**Status:** numlu is under development. Everything on this page works today.

## The dtypes

<table>
<tr><th>dtype</th><th>Use</th><th>An element in Lua</th></tr>
<tr><td><code>float64</code>, <code>complex128</code></td>
<td>computing</td><td>a float, an lcomplex value</td></tr>
<tr><td><code>int64</code></td>
<td>counters, indices, time stamps; whole-number arithmetic</td>
<td>an integer</td></tr>
<tr><td><code>bool</code></td><td>masks</td><td>a Boolean</td></tr>
<tr><td><code>int8</code>, <code>uint8</code>, <code>int16</code>,
<code>uint16</code>, <code>int32</code>, <code>uint32</code>,
<code>float32</code>, <code>complex64</code></td>
<td>storing raw data</td><td>an integer, a float, an lcomplex value</td></tr>
</table>

A constructor makes `float64` unless `{dtype = ...}` says otherwise, also
from Lua integers: `numlu.array{1, 2, 3}` is float64. Only a table of
Booleans makes a bool array, and one with lcomplex values a complex128
array.

## The dtype of a result

Three rules decide:

1. **Two arrays meet in the higher dtype** of `bool`, `int64`, `float64`,
   `complex128`, in this order.
2. **A Lua number adapts to the array.** It changes the dtype only if its
   kind is higher: a float beside an int64 array gives float64, an lcomplex
   value beside a float64 array gives complex128.
3. **The operation can lead further.** `/`, `^` and functions such as `sqrt`
   and `exp` leave the whole numbers, so int64 and bool give float64. `//`
   and `%` stay in int64. Arithmetic with two bool arrays counts in int64.
   A comparison gives bool.

<table>
<tr><th>Expression</th><th>I: int64</th><th>M: bool</th><th>A:
float64</th></tr>
<tr><td><code>X + 1</code>, <code>X * 2</code></td>
<td>int64</td><td>int64</td><td>float64</td></tr>
<tr><td><code>X + 1.0</code>, <code>X * 0.5</code></td>
<td>float64</td><td>float64</td><td>float64</td></tr>
<tr><td><code>X + X</code>, <code>-X</code></td>
<td>int64</td><td>int64</td><td>float64</td></tr>
<tr><td><code>X + A</code></td>
<td>float64</td><td>float64</td><td>float64</td></tr>
<tr><td><code>X / 2</code>, <code>X ^ 2</code>, <code>X:sqrt()</code></td>
<td>float64</td><td>float64</td><td>float64</td></tr>
<tr><td><code>X // 2</code>, <code>X % 2</code></td>
<td>int64</td><td>int64</td><td>float64</td></tr>
<tr><td><code>X:gt(0)</code>, <code>X:eq(1)</code></td>
<td>bool</td><td>bool</td><td>bool</td></tr>
<tr><td><code>X:sum(1)</code>, <code>X:prod(1)</code>,
<code>X:cumsum(1)</code></td>
<td>int64</td><td>int64</td><td>float64</td></tr>
<tr><td><code>X:mean(1)</code>, <code>X:var(1)</code>,
<code>X:std(1)</code></td>
<td>float64</td><td>float64</td><td>float64</td></tr>
<tr><td><code>X:min(1)</code>, <code>X:max(1)</code>,
<code>X:sort(1)</code></td>
<td>int64</td><td>bool</td><td>float64</td></tr>
<tr><td><code>X:count(1)</code>, <code>X:argsort(1)</code></td>
<td>int64</td><td>int64</td><td>int64</td></tr>
</table>

Lua tells `2` from `2.0`, and `/` always gives a float. So a factor that
looks like a whole number can turn an int64 array into float64:

```lua
local numlu = require "numlu"
local I = numlu.seq(1, 4, {dtype = "int64"})
print((I * 2).dtype, (I * 2.0).dtype, (I * (4 / 2)).dtype)
-- int64  float64  float64
print((I * (4 // 2)).dtype)     -- int64
```

`concat`, `stack`, `where` and `{out = C}` follow the same order of the
dtypes. `C` may have a higher kind than the result, never a lower one: a
float64 result goes into complex128, but not into int64.

### int64

- **Overflow wraps around** without an error, as with Lua's integers:
  `math.maxinteger + 1` is `math.mininteger`.
- **`I // 0` and `I % 0` are an error**, as in Lua. `I / 0` is a float
  division and gives `inf` or NaN.
- **float64 holds whole numbers exactly only up to 2^53**, about 9 · 10^15.
  Time stamps in nanoseconds are larger: subtract them in int64 first and
  convert the differences.

```lua
local t = numlu.array({1767225600000000001, 1767225600000000101},
                      {dtype = "int64"})
print(t:diff()[1])              -- 100
print(t:astype("float64"):diff()[1])    -- 0.0
```

### The storage types

The small integers, `float32` and `complex64` keep raw data compactly: a
million samples of an instrument with 16 bits take 2 MB instead of 8. They do
not compute. Convert them first:

```lua
local raw = numlu.array({-16384, 0, 8192}, {dtype = "int16"})
print(raw:astype("float64") * (10 / 32768))     -- volts, +-10 V range
-- numlu.array<float64>(3)
--   -5.0   0.0   2.5
print(raw * 2)
-- error: numlu.mul: int16 is a storage type and does not compute; convert
-- with A:astype("float64")
```

So a product never overflows unnoticed in 16 bits. Without a conversion you
can index, slice, copy, sort and select them, compare them with a number,
and call `min`, `max`, `minloc`, `maxloc` and `count`:

```lua
print(raw:max(), raw:lt(0):count())     -- 8192  1
```

- **A storage type meets only its own dtype.** `concat`, `assign`, `where`
  and the other functions of two arrays want the same dtype on both sides;
  convert one of them.
- **A comparison of integers with a number is exact**: `U:gt(300)` on uint8
  is false everywhere. Beside a float32 array the number is rounded to
  float32, so `F:eq(0.1)` finds an element that was written as 0.1.

### Converting and writing

`astype` converts and checks. A float loses its digits after the point
(`2.7` becomes `2`, `-2.7` becomes `-2`); call `round` first if you want the
nearest whole number. A value that the integer dtype cannot hold is an error
that names the element, and so are NaN and infinity:

```lua
local A = numlu.array{{1.5, 2.5}, {300, -4}}
print(A:round():astype("int16"))
-- numlu.array<int16>(2, 2)
--     2   3
--   300  -4
A:astype("uint8")
-- error: numlu.astype: A(2, 1) is 300, outside the range of uint8
```

Writing into an array never changes its dtype and never rounds: `I[1] = 2.0`
is fine, `I[1] = 2.5` is an error. Booleans and numbers do not mix:
`A:ne(0)` makes a bool array of numbers, `M:astype("float64")` makes 1 and 0
of a bool array.

## NaN

NaN ("not a number") is a special value of the floating-point dtypes. It
stands for a result that is not defined, and is the usual mark for a missing
measurement. In Lua it is written `0/0`. It also comes out of a computation,
without an error and without a warning:

```lua
print(numlu.array{-1, 0, 1}:sqrt())
-- numlu.array<float64>(3)
--   nan  0.0  1.0
print(numlu.array{-1, 0, 1} / 0)
-- numlu.array<float64>(3)
--   -inf   nan   inf
```

A complex value counts as NaN if one of its parts is. `int64`, `bool` and the
small integers have no NaN; mark missing values there with a bool array
beside the data. Lua itself prints a NaN as `nan`, `-nan` or `-nan(ind)`,
depending on the system. The sign means nothing, so never compare the text.

### Finding NaN

NaN is unequal to everything, also to itself, so `A:eq(0/0)` is false
everywhere. Take `isnan`, or `isfinite` if infinities are unwanted as well:

```lua
local x = numlu.array{3, 0/0, 1, 7}
print(x:isnan():any(), x:isnan():count())       -- true  1
print(numlu.isnan(x[2]), x[2] ~= x[2])          -- true  true
```

Every order comparison with NaN is false. That makes a condition and its
opposite differ:

```lua
print(x:le(5))
-- numlu.array<bool>(4)
--    true  false   true  false
print(~x:gt(5))                 -- "not above 5" lets the NaN pass
-- numlu.array<bool>(4)
--    true   true   true  false
```

`A:equal(B)`, `A:allclose(B)` and `A:isclose(B)` count two NaN as different;
with `{equal_nan = true}` they are equal.

### NaN in a computation

<table>
<tr><th>Functions</th><th>What a NaN does</th></tr>
<tr><td><code>+ - * / ^</code>, <code>sqrt</code>, <code>exp</code>,
<code>round</code>, <code>sign</code> and the like</td>
<td>the element of the result is NaN; the others are not touched. Two
exceptions follow the C standard: <code>x ^ 0</code> and
<code>1 ^ x</code> are 1, and <code>hypot</code> with an infinity is
infinite</td></tr>
<tr><td><code>minimum</code>, <code>maximum</code>, <code>clip</code></td>
<td>the element is NaN</td></tr>
<tr><td><code>sum</code>, <code>prod</code>, <code>mean</code>,
<code>var</code>, <code>std</code>, <code>min</code>, <code>max</code></td>
<td>the result is NaN; with an axis, only in the columns or rows that hold
one</td></tr>
<tr><td><code>minloc</code>, <code>maxloc</code></td>
<td>the place of the first NaN</td></tr>
<tr><td><code>cumsum</code>, <code>cumprod</code></td>
<td>NaN from this element on</td></tr>
<tr><td><code>count</code>, <code>nonzero</code></td>
<td>counts as not 0</td></tr>
<tr><td><code>sort</code>, <code>argsort</code></td>
<td>stands at the end</td></tr>
<tr><td><code>unique</code></td><td>one NaN at the end, however many there
are</td></tr>
<tr><td><code>searchsorted</code></td><td>larger than every number</td></tr>
<tr><td><code>A:matmul(B)</code>, <code>norm</code></td>
<td>NaN in every element that it contributes to</td></tr>
<tr><td><code>A:solve(b)</code> and the other functions of
<code>numlu.linalg</code> that solve or decompose</td>
<td>no result, but <code>nil</code> and a message with its place</td></tr>
</table>

@{08-errors-in-data.md|Errors in the data} has more about the last line.

### Leaving NaN out

Every reduction takes `{nan = "omit"}` and computes as if the NaN were not
there; `mean`, `var` and `std` divide by the number of elements that are
left:

```lua
-- Two channels (columns) with three samples each
local U = numlu.array{{1.0, 4.0},
                      {0/0, 5.0},
                      {3.0, 9.0}}
print(U:mean(1))
-- numlu.array<float64>(2)
--   nan  6.0
print(U:mean(1, {nan = "omit"}))
-- numlu.array<float64>(2)
--   2.0  6.0
print((~U:isnan()):count(1))    -- the valid samples of each channel
-- numlu.array<int64>(2)
--   2  3
```

For a column that holds only NaN, `mean`, `var`, `std`, `min` and `max` give
NaN, `sum` and `count` of nothing give 0, and `minloc` and `maxloc` give 0,
which is no index. So check the number of valid samples before you trust a
sum.

Infinities are not NaN and stay. To leave out anything else, pass a mask:
`U:mean(1, {mask = U:isfinite()})`, or `{mask = U:ge(0)}` where negative
values mark failed readings. True means that the element takes part.

To replace or remove NaN:

```lua
print(numlu.where(x:isnan(), 0, x))     -- a new array
-- numlu.array<float64>(4)
--   3.0  0.0  1.0  7.0
print(x:pack(~x:isnan()))               -- only the others, 1-D
-- numlu.array<float64>(3)
--   3.0  1.0  7.0
x:fill(0, {mask = x:isnan()})           -- in place
print(x:cumsum())
-- numlu.array<float64>(4)
--    3.0   3.0   4.0  11.0
```

`cumsum` and `cumprod` have no option for NaN, because the value at its place
would be a guess: replace it first, as above.
