# Linear algebra

This page shows how to compute with matrices: products, systems of equations,
fits to measured values, eigenvalues and singular values. Each section says
which function to take and what its result is worth. What the functions do
when the data have no solution is on the page
@{08-errors-in-data.md|Errors in the data}.

**Status:** numlu is under development. Everything on this page works today.
The times are examples from two machines, not promises.

The examples use these names:

```lua
local numlu = require "numlu"
local linalg = numlu.linalg
```

`matmul`, `solve`, `inv`, `det`, `norm` and `trace` are methods of the arrays
too, so `A:solve(b)` is `linalg.solve(A, b)`. The others are only in
`numlu.linalg`.

## Matrices and vectors

A matrix is an array with two axes. In `numlu.array` the inner tables are its
rows. A vector is an array with one axis; it is neither a row nor a column,
and takes the role that the product needs:

```lua
local A = numlu.array{{1, 2},
                      {3, 4},
                      {5, 6}}
print(A:matmul(numlu.array{1, 10}))     -- a column on the right
-- numlu.array<float64>(3)
--   21.0  43.0  65.0
print(linalg.matmul(numlu.array{1, 0, 1}, A))   -- a row on the left
-- numlu.array<float64>(2)
--   6.0  8.0
```

**`*`, `/` and `^` work element by element, for matrices too.** `A * B` of two
square matrices runs without an error and is not the matrix product. The
matrix operations have names:

<table>
<tr><th>Written</th><th>numlu</th></tr>
<tr><td>A B, A x</td><td><code>A:matmul(B)</code>,
<code>A:matmul(x)</code></td></tr>
<tr><td>Aᵀ, Aᴴ</td><td><code>A:transpose()</code>,
<code>A:adjoint()</code></td></tr>
<tr><td>xᵀ y, xᴴ y (a number)</td><td><code>linalg.dot(x, y)</code>,
<code>linalg.vdot(x, y)</code></td></tr>
<tr><td>x yᵀ (a matrix)</td><td><code>linalg.outer(x, y)</code></td></tr>
<tr><td>xᵀ A y</td><td><code>linalg.dot(x, A:matmul(y))</code></td></tr>
<tr><td>A⁻¹ b</td><td><code>A:solve(b)</code></td></tr>
<tr><td>A⁻¹, A⁺</td><td><code>A:inv()</code>,
<code>linalg.pinv(A)</code></td></tr>
<tr><td>A³</td><td><code>linalg.matrix_power(A, 3)</code></td></tr>
<tr><td>|x|, the Frobenius norm of A</td><td><code>x:norm()</code>,
<code>A:norm()</code></td></tr>
<tr><td>I, diag(d)</td><td><code>numlu.eye(n)</code>,
<code>numlu.diag(d)</code></td></tr>
<tr><td>A diag(d), diag(d) A</td><td><code>A * d:expand(1)</code>,
<code>A * d:expand(2)</code></td></tr>
<tr><td>x as a column or a row with two axes</td>
<td><code>x:expand(2)</code>, <code>x:expand(1)</code></td></tr>
</table>

The place of the brackets does not change a product of several matrices, but
its cost. `A:matmul(B:matmul(x))` multiplies a matrix with a vector twice;
`A:matmul(B):matmul(x)` multiplies two matrices first, which for 1000 × 1000
elements is 500 times the arithmetic.

## Systems of equations

`A:solve(b)` gives the `x` with `A x = b` for a square matrix:

```lua
-- Currents of a network with two meshes: R i = u
local R = numlu.array{{30, -10},
                      {-10, 40}}
local u = numlu.array{5, 2}
local i = assert(R:solve(u))
print(("%.3f A  %.3f A"):format(i[1], i[2]))    -- 0.200 A  0.100 A
```

`assert` stops the script if there is no solution;
@{08-errors-in-data.md|Errors in the data} tells more about it.

Several right-hand sides are the columns of a matrix. One call then decomposes
`A` only once. With 500 unknowns and 100 right-hand sides that took 3 to 4 ms
on Linux, and 100 calls took 240 to 310 ms:

```lua
local currents = assert(R:solve(numlu.array{{5, 10},
                                            {2,  0}}))
print(currents.shape[1], currents.shape[2])     -- 2  2
```

If the right-hand sides are not known together, decompose the matrix once and
solve in the loop, as
@{06-fast-loops.md|Fast loops with large arrays} shows.

**Do not invert a matrix to solve a system.** `A:inv():matmul(b)` takes two to
three times as long as `A:solve(b)` and is less accurate. The inverse is for
the cases where its elements themselves are what you want. Also
`1 / A` and `A ^ -1` are not the inverse, but the reciprocal of every element.

### How good the solution is

`solve` always computes with about 16 digits, but the problem itself can
magnify every error of the input. The condition number tells how much:

```lua
local B = numlu.array{{1, 1},
                      {1, 1.0001}}
for _, last in ipairs{2.0001, 2.0002} do
   local x = assert(B:solve(numlu.array{2, last}))
   print(("%.3f  %.3f"):format(x[1], x[2]))
end
-- 1.000  1.000
-- 0.000  2.000
print(("%.0e"):format(assert(linalg.cond(B))))  -- 4e+04
```

A change in the fifth digit of `b` gives another solution altogether. With a
condition number of 10^k a relative error of the input can become 10^k times as
large:

- Measured values with three good digits and a condition number of 1000 can
  leave none in the solution.
- From about 1e16 on rounding alone is enough, and no digit of the result
  means anything. `solve` does not notice that: it returns
  `nil` only if it meets an exact 0.

A small residual `A:matmul(x) - b` is no proof of a good solution: in the
example, two quite different `x` have almost the same product with the matrix.
Nor does the determinant help, because it depends on the units: that of
`numlu.eye(100) * 0.1` is 1e-100, and no matrix is easier to solve with.

A large condition number often comes from the units alone, for instance
pascals beside metres. Divide every column by its norm then, solve, and divide
the solution by the same norms:

```lua
local C = numlu.array{{1, 2e6},
                      {3, 4e6}}
local size = (C ^ 2):sum(1):sqrt()      -- the norm of each column
local C1 = C / size:expand(1)
print(("%.0e  %.0f"):format(assert(linalg.cond(C)), assert(linalg.cond(C1))))
-- 1e+07  14
local y = assert(C1:solve(numlu.array{5, 11})) / size
print(C:matmul(y):allclose(numlu.array{5, 11}))         -- true
```

## Fitting a model to measured values

With more equations than unknowns there is usually no exact solution.
`lstsq` finds the `x` for which the sum of the squares of `A x - b` is
smallest. Each row of `A` is one measurement, each column one term of the
model:

```lua
-- Voltage of a sensor in mV at six temperatures in °C
local T = numlu.array{0, 20, 40, 60, 80, 100}
local U = numlu.array{0.1, 0.9, 1.7, 2.6, 3.3, 4.2}

-- The model U = c1 + c2 T: its terms are 1 and T
local M = numlu.stack({numlu.ones(#T), T}, 2)
local c, res, rank = assert(linalg.lstsq(M, U))
print(("U = %.3f + %.4f T"):format(c[1], c[2]))  -- U = 0.090 + 0.0409 T
print(rank)                                     -- 2
```

- **The model has to be linear in its parameters**, not in `T`. A parabola has
  the terms `{numlu.ones(#T), T, T ^ 2}`, and a sine of a known frequency
  `{numlu.ones(#t), (w * t):sin(), (w * t):cos()}`.
- **`rank` is the number of parameters that the data determine.** If it is
  smaller than the number of columns, some columns depend on each other. The
  result then is one of many solutions, the shortest one.
- **`res` is the sum of the squared deviations**, and `nil` if `rank` is too
  small or there are no more measurements than parameters.

`res` also gives the uncertainty of the parameters, if the deviations are
random and of the same size everywhere:

```lua
local variance = res / (#U - #c)        -- of a single measured value
local P = assert(linalg.pinv(M))
local sigma = ((P ^ 2):sum(2) * variance):sqrt()
print(("c1 +- %.3f, c2 +- %.4f"):format(sigma[1], sigma[2]))
-- c1 +- 0.033, c2 +- 0.0005
```

If the measured values have different uncertainties `s`, divide each row by
its own: `linalg.lstsq(M / s:expand(2), U / s)`.

Look at the deviations `U - M:matmul(c)` too. A pattern in them, such as an
arc, says that a term is missing.

## Decompositions

A decomposition writes a matrix as a product of simpler ones. Each returns its
factors as separate results:

<table>
<tr><th>Call</th><th>Meaning</th><th>Take it for</th></tr>
<tr><td><code>P, L, U = linalg.lu(A)</code></td>
<td>A = P L U, triangular factors</td>
<td>looking at the elimination; to solve, take <code>solve</code></td></tr>
<tr><td><code>Q, R = linalg.qr(A)</code></td>
<td>A = Q R, orthonormal columns in Q</td>
<td>an orthonormal basis of the columns of A</td></tr>
<tr><td><code>L = linalg.cholesky(A)</code></td>
<td>A = L Lᴴ for a positive definite A</td>
<td>covariance matrices, and the test whether A is positive
definite</td></tr>
<tr><td><code>w, V = linalg.eigh(A)</code></td>
<td>A = V diag(w) Vᴴ for a symmetric or Hermitian A</td>
<td>vibrations, principal axes</td></tr>
<tr><td><code>w, V = linalg.eig(A)</code></td>
<td>A V = V diag(w) for any square A</td>
<td>poles, stability</td></tr>
<tr><td><code>U, s, V = linalg.svd(A)</code></td>
<td>A = U diag(s) Vᴴ for any A</td>
<td>rank, noise, how many independent parts the data have</td></tr>
</table>

### Symmetric matrices

`eigh` returns real eigenvalues in ascending order, and the eigenvector of
`w[j]` in the column `V(":", j)`:

```lua
-- Two masses between three springs, all of size 1: K x = w x, where w is
-- the square of the angular frequency
local K = numlu.array{{ 2, -1},
                      {-1,  2}}
local w, V = assert(linalg.eigh(K))
print(("%.4f  %.4f"):format(w[1], w[2]))        -- 1.0000  3.0000
print(numlu.allclose(K:matmul(V), V * w:expand(1)))     -- true
```

It reads only the lower triangle of the matrix and does not check whether the
upper one matches. A matrix that is symmetric on paper but was computed can
be made so with `(A + A:transpose()) / 2`.

### Any square matrix

`eig` always returns complex128, also if all eigenvalues are real, so that a
script does not depend on the values it meets:

```lua
-- x'' + 2 x' + 5 x = 0 as a system of first order: poles -1 +- 2i
local S = numlu.array{{ 0,  1},
                      {-5, -2}}
local poles = assert(linalg.eig(S, {vectors = false}))
for k = 1, #poles do
   print(("%.3f  %+.3f"):format(poles[k]:real(), poles[k]:imag()))
end
-- -1.000  +2.000
-- -1.000  -2.000
print(poles:real():lt(0):all())                 -- true
```

`true` means here that the system is stable. The eigenvalues have no order.
`poles:take(poles:abs():argsort())` sorts them by magnitude; take the columns
of `V` with the same indices, `V:take(order, 2)`.

An eigenvector is determined only up to a factor: another computer may return
it with the opposite sign. So do not compare eigenvectors, or the columns of
`U`, `V` and `Q`, with stored ones. Compare the product, as in the example with
`allclose` above.

### Singular values

`svd` works for every matrix. The singular values `s` descend, and a part of
the data that is only noise shows as small values at the end:

```lua
-- Three channels (columns), the third one is the sum of the others
local D = numlu.array{{1, 0, 1},
                      {0, 2, 2},
                      {3, 1, 4},
                      {1, 1, 2}}
local U, s, V = assert(linalg.svd(D))
print(s:gt(1e-12 * s[1]):count(), linalg.rank(D))       -- 2  2

-- the same matrix from the first two parts alone
local first = {1, 2}
local D2 = (U(":", first) * s(first):expand(1))
           :matmul(V(":", first):adjoint())
print(D2:allclose(D))                           -- true
```

**The third result is `V`, not `Vᴴ`**, unlike in NumPy and LAPACK: its columns
are the singular vectors. Hence `V:adjoint()` in the product.

`rank` counts the singular values above a limit that fits rounding errors.
For measured data it is too small, and the rank comes out as the full number
of columns. Look at `s` itself, or pass a limit above the noise:
`linalg.rank(D, {tol = 0.1})`.

## dtypes and memory

- **The result is float64 or complex128.** bool and int64 arrays are converted
  for the computation. The storage types, such as the float32 and int16 of raw
  data, are an error; write `A:astype("float64")`.
- **The arguments stay as they are.** The functions work on a copy.
  `{overwrite = true}` allows them to use the memory of `A` instead. Its
  elements are undefined afterwards, `b` is never touched. For one large
  matrix that saves its size in memory, but hardly any time.
- **Views are fine**: slices, transposed arrays and rows with a step can be
  passed as they are. numlu copies what LAPACK cannot read in place.
- **Three and more axes are an error.** For many small matrices loop over the
  last axis: `A(":", ":", k):solve(b)`.
- **`numlu.blas` and `numlu.lapack`** are the routines themselves for those who
  know them from Fortran. They write into the arrays they get and never copy.
  Take them where a loop should not make new arrays, or where you need the
  factors again.

## What it costs

The work grows with the third power of the size: twice the unknowns, eight
times the time. Times for n × n matrices of float64:

<table>
<tr><th></th><th>n = 10</th><th>n = 100</th><th>n = 1000</th></tr>
<tr><td><code>A:matmul(B)</code>, Linux</td>
<td>0.7 µs</td><td>26 µs</td><td>23 ms</td></tr>
<tr><td><code>A:matmul(B)</code>, Windows</td>
<td>1.4 µs</td><td>43 µs</td><td>33 ms</td></tr>
<tr><td><code>A:solve(b)</code>, Linux</td>
<td>1.6 µs</td><td>40 µs</td><td>14 ms</td></tr>
<tr><td><code>A:solve(b)</code>, Windows</td>
<td>2.3 µs</td><td>47 µs</td><td>16 ms</td></tr>
<tr><td><code>linalg.svd(A)</code>, Linux</td>
<td>14 µs</td><td>1.0 ms</td><td>370 ms</td></tr>
<tr><td><code>linalg.svd(A)</code>, Windows</td>
<td>19 µs</td><td>1.0 ms</td><td>370 ms</td></tr>
<tr><td><code>linalg.eig(A)</code>, Linux</td>
<td>11 µs</td><td>2.9 ms</td><td>590 ms</td></tr>
<tr><td><code>linalg.eig(A)</code>, Windows</td>
<td>12 µs</td><td>3.1 ms</td><td>650 ms</td></tr>
</table>

Ask only for what you need: `{vectors = false}` of `svd`, `eig` and `eigh`
leaves out the vectors. That halves the time of `svd` and `eigh` and saves
about a third in `eig`. For a symmetric matrix `eigh` is several times faster
than `eig`.

numlu computes in one thread. Independent problems run side by side in
@{21-lanes.md|lanes}.
