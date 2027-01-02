# Errors in the data

Some calls are right and still have no result, because of the values in the
arrays: the matrix is singular, or a measured value is missing. numlu does not
raise an error then, it returns `nil` and a message. This page shows how to
deal with it, and how `numlu.linalg` treats NaN and infinity.

**Status:** numlu is under development. Everything on this page works today.
Reading files and fitting polynomials will return their errors the same way.

```lua
local numlu = require "numlu"
local linalg = numlu.linalg
```

## Two kinds of errors

- **A wrong call raises an error**: shapes that do not fit, a misspelled
  option, a dtype that does not compute. The script is wrong, and it stops at
  this line.
- **Data without a result give `nil` and a message**, as `io.open` does for a
  file that is missing. The same script works with other data, so it gets the
  chance to react.

```lua
local A = numlu.array{{1, 2},
                      {2, 4}}
A:solve(numlu.array{1, 2, 3})
-- error: numlu.linalg.solve: A has 2 rows, but b has 3 elements (shapes 2x2
-- and 3)
print(A:solve(numlu.array{1, 2}))
-- nil  singular matrix: U(2,2) = 0  2
```

The third value, `info`, is the number that LAPACK gives for the error.

## Stop with assert

In most scripts nothing sensible can follow if a system has no solution. Wrap
the call in `assert`:

```lua
local b = numlu.array{1, 2}
local x = assert(numlu.array{{2, 1}, {1, 3}}:solve(b))
print(#x)                       -- 2
x = assert(A:solve(b))
-- error: singular matrix: U(2,2) = 0
```

If there is a result, `assert` returns everything it got, so it also fits
functions with several results: `local U, s, V = assert(linalg.svd(A))`. If
there is none, the script stops with the message, the file and the line.

**Make it a habit**, also where you are sure of the data. Without `assert` the
`nil` travels on, and the script fails later, at a place that has nothing to do
with the cause:

```lua
print(pcall(function() return A:solve(b):sum() end))
-- for example: false  script.lua:25: attempt to index a nil value
```

## React to it

To go on with other data, look at the first result:

```lua
local solution, message, info = A:solve(b)
if solution then
   print(solution)
elseif info then
   print("no single solution: " .. message)
else
   print("bad input: " .. message)
end
-- no single solution: singular matrix: U(2,2) = 0
```

`info` is missing if the input has a NaN or an infinity, because LAPACK did not
run then. That tells the two cases apart without looking at the text.

- **The message stands in the place of the second result.** After
  `local U, s, V = linalg.svd(A)` without a result, `U` is `nil`, `s` is the
  message and `V` is `info`.
- **`assert(x, "channel 3: " .. message)` fails when all is well**: Lua joins
  the text before it calls `assert`, and `message` is `nil` then. Write
  `if not x then error("channel 3: " .. message) end`.
- **0 is a result.** `linalg.det` gives 0 for a singular matrix. Lua counts 0
  as true, so `assert(A:det())` passes.
- **`pcall` is for the other kind**, errors that are raised. With
  `pcall(linalg.solve, A, b)` the first value is `true` also for a singular
  matrix, and the `nil` comes after it.

In a loop over many data sets, keep the failures and go on:

```lua
local sets = {numlu.array{{2, 0}, {0, 4}},
              numlu.array{{1, 1}, {1, 1}},
              numlu.array{{1, 0}, {0, 0/0}}}
local failed = {}
for k, M in ipairs(sets) do
   local y, err = M:solve(b)
   if y then
      -- ... use y
   else
      failed[#failed + 1] = ("set %d: %s"):format(k, err)
   end
end
print(table.concat(failed, "\n"))
-- set 2: singular matrix: U(2,2) = 0
-- set 3: input A contains NaN at (2, 2)
```

## The messages

<table>
<tr><th>Message</th><th>info</th><th>What it means</th></tr>
<tr><td><code>singular matrix: U(3,3) = 0</code></td><td>3</td>
<td><code>solve</code>, <code>inv</code>, <code>matrix_power</code>: the
elimination met a 0 in column 3, which depends on the columns before it. Is a
row or a column 0 or there twice? If the system has many solutions and any of
them will do, take <code>lstsq</code></td></tr>
<tr><td><code>not positive definite: the leading minor of order 2 is not
positive</code></td><td>2</td>
<td><code>cholesky</code>: the first 2 rows and columns already show it</td></tr>
<tr><td><code>the singular values did not converge (info = 23)</code>,
<code>the eigenvalues did not converge (info = 50)</code></td>
<td>23, 50</td>
<td>rare with finite numbers; mostly the check for NaN was switched
off</td></tr>
<tr><td><code>input contains NaN at (2, 3)</code>,
<code>input b contains -Inf at (7)</code></td><td>missing</td>
<td>the first NaN or infinity in column order; the argument is named if the
function looks at several</td></tr>
<tr><td><code>dgesdd: illegal value in argument 4 (input may contain NaN or
Inf)</code></td><td>-4</td>
<td>only without the check for NaN</td></tr>
</table>

Nothing is reported for a matrix that is nearly singular: `solve` computes a
solution whose digits may all be wrong. Ask `linalg.cond(A)` if the data can
be like that; @{07-linear-algebra.md|Linear algebra} shows how to read it.

`lu`, `qr` and `svd` know no singular matrix, because every matrix has these
decompositions. They return `nil` only for NaN, infinity and, in `svd`,
without convergence.

### numlu.lapack

The routines of `numlu.lapack` return `info` as their last result and no
message; 0 means that all went well. `assert(lapack.gesv(A, B))` therefore
checks nothing. Look at `info`:

```lua
local lapack = numlu.lapack
local F = A:copy()
local ipiv, code = lapack.getrf(F)
print(code)                     -- 2
if code ~= 0 then print("singular, column " .. code) end
-- singular, column 2
```

## NaN and infinity

A single NaN in a matrix spoils every element of the solution. Therefore the
functions of `numlu.linalg` that solve or decompose look for NaN and infinity
before they compute, and say where the first one is:

```lua
local N = numlu.array{{2, 1}, {0/0, 3}}
print(N:solve(b))
-- nil  input A contains NaN at (2, 1)
```

<table>
<tr><th>Functions</th><th>NaN or infinity in the input</th></tr>
<tr><td><code>solve</code>, <code>lstsq</code>, <code>inv</code>,
<code>pinv</code>, <code>det</code>, <code>lu</code>, <code>qr</code>,
<code>cholesky</code>, <code>svd</code>, <code>eigh</code>,
<code>cond</code>, <code>rank</code>, <code>norm(A, 2)</code> of a matrix,
<code>matrix_power</code> with a negative exponent</td>
<td><code>nil</code> and a message, unless
<code>{check_finite = false}</code></td></tr>
<tr><td><code>eig</code></td>
<td><code>nil</code> and a message, always</td></tr>
<tr><td><code>matmul</code>, <code>dot</code>, <code>vdot</code>,
<code>outer</code>, <code>cross</code>, <code>trace</code>, the other norms,
<code>matrix_power</code> with other exponents</td>
<td>compute on, as <code>+</code> and <code>*</code> do; the result has NaN or
infinity where they take part</td></tr>
<tr><td><code>numlu.blas</code>, <code>numlu.lapack</code></td>
<td>compute on; only <code>lapack.geev</code> looks and returns
<code>nil</code> and a message</td></tr>
</table>

### Leaving out missing values

There is no option to skip NaN in `numlu.linalg`. For a fit, leave out the
rows with a missing value:

```lua
local t = numlu.array{0, 1, 2, 3, 4}
local y = numlu.array{1, 3, 0/0, 7, 9}          -- one reading is missing
local M = numlu.stack({numlu.ones(#t), t}, 2)
print(linalg.lstsq(M, y))
-- nil  input b contains NaN at (3)

local rows = y:isfinite():nonzero()             -- 1, 2, 4, 5
local c = assert(linalg.lstsq(M:take(rows, 1), y:take(rows)))
print(("%.3f  %.3f"):format(c[1], c[2]))        -- 1.000  2.000
```

If the matrix itself has gaps, take the rows without any:
`M:isfinite():all(2):nonzero()`. To see all places and not only the first, print
`M:isnan():nonzero()`, which returns the row and the column indices.

### Without the check

`{check_finite = false}` switches the check off. It is meant for data that were
checked before, and gains little: for 2000 × 2000 elements the check takes
0.4 ms on Linux and the solution 130 ms, and for 10 × 10 elements no difference
can be measured.

What it costs is the message. LAPACK does not look for such values, and what
comes out depends on the routine and on the processor:

```lua
local inf = math.huge
local G = numlu.array{{2,   1, 0},
                      {1, inf, 1},
                      {0,   1, 2}}
local z = numlu.array{1, 2, 3}
print(G:solve(z))
-- nil  input A contains Inf at (2, 2)
print(G:solve(z, {check_finite = false}))
-- for example
-- numlu.array<float64>(3)
--   0.5  0.0  1.5
```

The last result shows the danger: three ordinary numbers, and nothing that says
that an input was infinite. A NaN usually gives NaN, but `cholesky` takes it for
a matrix that is not positive definite, and `eigh` can return finite
eigenvalues for it.

`eig` has no such option and always checks, as `lapack.geev` does, because
oneMKL can crash there or destroy memory:

```lua
linalg.eig(N, {check_finite = false})
-- error: numlu.linalg.eig: unknown option 'check_finite' (allowed: overwrite,
-- vectors)
```
