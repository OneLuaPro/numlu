# numlu for NumPy users

numlu is familiar to NumPy users, but it is not NumPy-compatible: it counts
from 1, stores arrays in column order and is stricter than NumPy. NumPy
code therefore does not carry over line by line. Where numlu deviates, it
raises an error wherever it can, with a hint to the numlu way, instead of
silently computing something else. This page lists every deviation: first
those that carried-over code does not notice, then those that end in an
error.

**Status:** numlu is under development. This page describes numlu as it is
designed; the reference lists the functions that exist today. Every function
that deviates from NumPy gets its line here when it is added.

## Silent differences

Carried-over code runs, but computes something else. Check every line of
carried-over code against this list.

### Indexing and order

- **`A[k]` is the k-th element in column order**, for every shape, not the
  k-th row. `A[1]` of a matrix is its top left element; a row is
  `A(1, ":")`. `#A` is the number of elements; NumPy's `len(a)` is the
  length of the first axis, `A:size(1)` in numlu.
- **Axis numbers are shifted by one.** `a.sum(0)` in NumPy is `A:sum(1)` in
  numlu. `a.sum(1)` carried over unchanged silently sums along the first
  axis; `0` and negative axis numbers are an error (below). The last axis is
  `A.ndim`.
- **`reshape` and `ravel` count in column order.**
  `numlu.seq(1, 6):reshape(2, 3)` has the rows `1 3 5` and `2 4 6`; in
  NumPy `np.arange(1, 7).reshape(2, 3)` has the rows `1 2 3` and `4 5 6`.
  `A:totable()` and `print(A)` show the rows as they are read
  mathematically, whatever the memory order. `ravel` always copies, like
  NumPy's `flatten`, and takes no `order`: `A:transpose():ravel()` gives a
  matrix row by row.
- **`copy` gives column order**, whatever the layout of the array is; row
  order in memory, NumPy's default, is `A:copy{order = "C"}`.
- **A pair of slice bounds can be swapped unnoticed.** `A({4, 2})` is an
  empty range (Fortran's `4:2`), as `a[3:1]` is in NumPy; numlu cannot tell
  it from a deliberately empty range.
- **A table in `A(...)` is a slice, not a list of indices.** `A({1, 3, 5})`
  is 1 to 3 with step 5, one element; NumPy's `a[[0, 2, 4]]` is
  `A:take({1, 3, 5})`, and for a matrix, whose rows NumPy selects with it,
  `A:take({1, 3, 5}, 1)`.
- **Index arrays and masks have methods of their own**: `A(...)` takes
  neither.

  <table>
  <tr><th>NumPy</th><th>numlu</th></tr>
  <tr><td><code>x[i]</code>, <code>a[i]</code> (rows),
  <code>a[:, j]</code></td>
  <td><code>x:take(i)</code>, <code>A:take(i, 1)</code>,
  <code>A:take(j, 2)</code></td></tr>
  <tr><td><code>a[m]</code></td><td><code>A:pack(M)</code></td></tr>
  <tr><td><code>a[a[:, 0] &gt; 0]</code></td>
  <td><code>A:take(A(":", 1):gt(0):nonzero(), 1)</code></td></tr>
  <tr><td><code>x[i] = v</code></td><td><code>x:put(i, v)</code></td></tr>
  <tr><td><code>a[m] = 0</code></td>
  <td><code>A:fill(0, {mask = M})</code></td></tr>
  <tr><td><code>a[m] = b[m]</code></td>
  <td><code>A:assign(B, {mask = M})</code></td></tr>
  <tr><td><code>a[m] = values</code></td>
  <td><code>A:put(M:ravel():nonzero(), values)</code></td></tr>
  <tr><td><code>np.flatnonzero(m)</code></td>
  <td><code>M:ravel():nonzero()</code></td></tr>
  </table>

- **`take` without an axis, `put`, `pack` and `nonzero` count in column
  order**, NumPy in row order: for a matrix `A:pack(M)` has the elements of
  `a[m]` in another order.
- **The indices of `take` and `put` are int64**: `numlu.array{3, 1}` is
  float64 and an error, `numlu.array({3, 1}, {dtype = "int64"})` or the Lua
  table `{3, 1}` is right. There is no `mode`: an index that does not exist
  is an error, a negative one too.
- **`put` wants one value or as many as indices**; `np.put` repeats the values
  or drops the rest.

### Arithmetic and dtypes

The complete rules for the dtype of a result and for NaN are in
@{04-dtypes-nan.md|dtypes and NaN}.

- **`floordiv` (`//`) on floats is `floor(a / b)`**, like Lua's `//`.
  NumPy's `floor_divide` differs when `a / b` rounds to an integer while the
  exact quotient lies just below it, typically with decimal step sizes:
  `1.0 // 0.1` is 10 in numlu and 9 in NumPy. How often it happens depends
  entirely on the data.
- **`mod` (`%`) computes exactly like Lua's `%`.** It has the sign of the
  divisor like NumPy's `mod`; the two differ only in the sign of a zero
  result: `-2.0 % 1.0` is `-0.0` in Lua and numlu, `0.0` in NumPy. Fortran's
  `MOD`, MATLAB's `rem` and C's `fmod` take the sign of the dividend.
- **`round` rounds halves away from zero** (as C, MATLAB and Fortran's
  `ANINT`); NumPy's `round` rounds halves to even, which numlu's `rint`
  does. It takes no number of digits: `np.round(a, 2)` is
  `(A * 100):rint() / 100`.
- **`clip` needs both bounds**: `np.clip(a, 0, None)` is `A:maximum(0)`,
  `np.clip(a, None, 5)` is `A:minimum(5)`. Two numbers `lo > hi` are an
  error, where NumPy sets every element to `hi`; between arrays `hi` wins as
  in NumPy.
- **Outside of the domain there is no warning**: `log` of a negative number
  and `asin(2)` give NaN, `log(0)` gives `-inf`, as in NumPy, but silently.
- **The last digit of `exp`, `sin` and the like can differ** from NumPy,
  which has its own code for some of these functions. Compare with
  `allclose`.
- **`^` on int64 gives float64**, as Lua's `^` does; NumPy keeps int64.
- **`bool + bool` gives int64** (NumPy: logical or). `diff` on a bool array
  gives int64 (NumPy: XOR, bool), and so do `minimum`, `maximum` and `clip`
  (NumPy: bool). `conj` on bool stays bool (NumPy: int8).
- **`matmul` on int64 gives float64**, as do `dot`, `vdot`, `outer`, `cross`
  and `trace`: numlu's linear algebra computes in float64 (NumPy keeps
  int64).
- **A complex power differs from repeated multiplication** in the last
  digits, also for whole-number exponents, and `(0 + 0i) ^ 0` is NaN, as is
  the power 0 of a base with an infinite or NaN part (NumPy: 1).
- **Complex special values follow the written-out formulas** of the basic
  operations, as lcomplex computes them: `(1 + 0i) / (0 + 0i)` gives
  `nan + nan·i` (NumPy: `inf + nan·i`), and a real scalar acts as `s + 0i`
  (`A * math.huge` gives `inf + nan·i` for an element `1 + 0i`).

### Linear algebra and statistics

@{07-linear-algebra.md|Linear algebra} and
@{08-errors-in-data.md|Errors in the data} show the functions with examples.

- **`svd` returns `V`, not NumPy's `Vh`**: `A = U·diag(s)·Vᴴ`. Carried-over
  `U * s @ Vh` silently computes a wrong result; write
  `linalg.matmul(U * s:expand(1), V:adjoint())`.
- **`svd` gives the economy form**; NumPy's default is the full one, here
  `{full = true}`. `{vectors = false}` is `compute_uv=False`.
- **`eig` of a real matrix always returns complex128 eigenvalues** and
  eigenvectors, also when all are real; NumPy's result type depends on the
  values.
- **`eig` and `eigh` return `w, V`**, as NumPy does. There is no `eigvals`
  and no `eigvalsh`, but the option `{vectors = false}`. `eigh` reads the
  lower triangle, with `{upper = true}` the upper (`UPLO="U"`).
- **`norm` has the defaults of NumPy**, the 2-norm of a vector and the
  Frobenius norm of a matrix, and `math.huge` for `np.inf`. There is no
  `axis` and no other `ord`: the norms of the columns are
  `(A:abs() ^ 2):sum(1):sqrt()`. Three and more axes are an error; NumPy
  takes the norm of all elements there, `A:ravel():norm()`.
- **`rank` has the option `tol`** of `matrix_rank`, an absolute limit, and no
  `rtol`; `cond` knows only the 2-norm.
- **`a.dot(b)` of matrices is `A:matmul(B)`**; `linalg.dot` takes two vectors.
- **`numlu.blas` never copies and never converts**: `scipy.linalg.blas`
  copies an array that does not fit, and then writes into the copy;
  `numlu.blas` raises an error that says what to do. Its functions have no
  prefix for the dtype and take the arrays first: `dgemm(2.0, a, b)` is
  `blas.gemm(A, B, C, {alpha = 2})`, where `C` exists already. `iamax`
  counts from 1.
- **`numlu.lapack` writes into its arguments** in the same way, where
  `scipy.linalg.lapack` returns copies: `lu, piv, x, info = dgesv(a, b)` is
  `ipiv, info = lapack.gesv(A, B)`, with the factors in `A` and the solution
  in `B`. Pivots count from 1. `uplo = "U"`, the upper triangle, is the
  default, as in `dpotrf`; `np.linalg.cholesky` takes the lower one, which
  is `lapack.potrf(A, {uplo = "L"})`.
- **`lapack.geev`, `syevd` and `heevd` compute eigenvectors only when
  asked**: `{jobvr = "V"}`, `{jobz = "V"}`. SciPy's `dgeev` and `dsyevd`
  compute them by default. `syevd` and `heevd` take the upper triangle, as
  SciPy's do; `np.linalg.eigh` takes the lower one. The eigenvectors replace
  the matrix.
- **`lapack.gesdd` computes singular vectors only when asked**, with
  `{jobz = "S"}` or `{jobz = "A"}`; SciPy's `dgesdd` computes all of them by
  default. It returns `s, U, VT, info`, where SciPy has `u, s, vt, info`, and
  `VT` is NumPy's `Vh`, not the `V` of `linalg.svd`.
- **`lapack.gelsd` needs a `B` with as many rows as the longer side of `A`**
  and writes the solution into its first rows. Its `rcond` is 2.2e-14 by
  default; `np.linalg.lstsq` takes max(m, n) times 2.2e-16.
- **`pinv` cuts singular values below eps · max(m, n) times the largest**
  (NumPy: 1e-15 times the largest).
- **The functions of `numlu.linalg` that solve or decompose look for NaN and
  infinity** first and return `nil` and a message such as
  `input A contains NaN at (2, 3)`; NumPy raises an error in `eig` and
  otherwise computes on and returns NaN or nonsense. `{check_finite = false}`
  switches the check off, as in SciPy (not in `eig`), and
  `{overwrite = true}` is its `overwrite_a`.
- **`lstsq` returns a number as the sum of squares** if `b` is a vector, and
  `nil` where NumPy returns an empty array (rank below n, or no more rows
  than columns). The order is the same: `x, res, rank, s`.
- **`solve` takes one matrix and one vector or matrix `b`**, nothing stacked,
  and a matrix without elements is an error, also in `inv` and `det`.
- **`cholesky` of a matrix that is not positive definite returns `nil`**, a
  message and the order of the block that is not; NumPy raises
  `LinAlgError`. `{upper = true}` is NumPy's `upper=True`.
- **`lu` returns `P, L, U` with `A = P·L·U`**, as `scipy.linalg.lu` does, and
  has no `permute_l` and no `p_indices`; `numlu.lapack.getrf` gives the row
  exchanges as a list of numbers. `qr(A, {full = true})` is
  `np.linalg.qr(a, mode="complete")`.
- **Sums are pairwise along every axis**, and the elements are taken in the
  order of their index, whatever the layout is. For 1-D and contiguous
  arrays `sum`, `prod` and `mean` have NumPy's bits. Along an axis that is
  not contiguous NumPy adds one element after the other, and the mean of a
  long int64 array or of a complex array is rounded in other places: there
  the last digits can differ. Compare with `allclose`.
- **`min` and `max` give the first of equal elements**: `-0.0` and `0.0` are
  equal, and the one with the smaller index is the result. NumPy may give
  either.
- **`minloc` and `maxloc` return one index for each axis**, from 1 on:
  `local i, j = A:maxloc()` for a matrix, so that `A(A:maxloc())` is the
  largest element. `np.argmax(a)` is a position in the flattened array,
  which `np.unravel_index` turns into indices. Of equal elements `A:maxloc()`
  takes the first one in column order, NumPy the first one in row order.
  With an axis both take the first one along it: `A:maxloc(1)` is
  `np.argmax(a, axis=0) + 1`.
- **`var` and `std` divide by N − 1** (`{ddof = 1}`); NumPy divides by N,
  which is `{ddof = 0}`. With N − `ddof` at 0 or below the result is always
  NaN; NumPy gives `inf` for most of these cases.
- **`cov` and `corrcoef` expect the variables in columns**, as MATLAB does:
  100 measurements of 3 channels are a 100 × 3 array and give a 3 × 3
  result. NumPy expects variables in rows and returns 100 × 100 without an
  error.

### Creating, joining, random numbers, files

- **`seq` instead of `arange`, with the stop included**:
  `numlu.seq(1, 5)` is `1 2 3 4 5`, like MATLAB's `1:5`, and float64 also
  for integer arguments; `{dtype = "int64"}` gives int64.
- **`numlu.array{1, 2, 3}` is float64**, also from Lua integers (NumPy:
  int64); write `numlu.array({1, 2, 3}, {dtype = "int64"})` for int64.
- **`rng:integers(lo, hi)` includes `hi`**, as `math.random` and MATLAB's
  `randi` do (a die is `rng:integers(1, 6, 100)`); NumPy excludes it.
- **`stack` without an axis appends the new axis at the end**: two 1-D
  arrays of length n give n × 2 (NumPy: 2 × n; `np.column_stack` gives
  n × 2 as well).
- **`io.loadtxt` of one column gives an n × 1 array** (NumPy: 1-D).
- **`fft2` and `ifft2` transform axes 1 and 2** (NumPy: the last two). For
  an array with more than two axes carried over from NumPy write
  `{axes = {A.ndim - 1, A.ndim}}`.

### Comparisons and conditions

@{05-traps.md|Traps} shows these cases with examples.

- **`isclose` and `allclose` compute float32 in float64**, and complex64 in
  complex128; NumPy stays in float32. Close to the tolerance the results can
  differ.
- **`A == 0` is silently `false`**, and `A == A` is `true`: Lua compares a
  userdata with a number without asking numlu. Compare with `A:eq(0)`.
  Between two arrays `==` and `~=` are an error, also in the code of others
  that compares arbitrary values (`assert.are.same` of busted, a search in
  a table). `rawequal(A, B)` asks whether both are the same Lua object.
- **A float beside an int64 array is compared in float64**, as in NumPy, so
  above 2^53 neighbouring integers can count as equal; Lua compares such a
  pair exactly. Integers beside int64 are exact.
- **`and`, `or` and `not` have no metamethods**: `M1 and M2` silently gives
  `M2`. Use `M1 & M2`, `M1 | M2`, `~M` on bool arrays.
- **Every array is true in `if`**: `if A:gt(0) then` always runs. Write
  `if A:gt(0):all() then` or `:any()`.

## Differences that raise an error

Carried-over code stops with a message, which names the numlu way.

### Indices, slices, axes

<table>
<tr><th>NumPy</th><th>numlu</th><th>Note</th></tr>
<tr><td><code>a[i, j]</code></td><td><code>A(i + 1, j + 1)</code></td>
<td>1-based; with numbers only it returns a Lua value</td></tr>
<tr><td><code>a[1:3, :]</code></td><td><code>A({2, 3}, ":")</code></td>
<td>slices are tables <code>{start, stop}</code> or
<code>{start, stop, step}</code>, the stop included; the whole axis is the
string <code>":"</code></td></tr>
<tr><td><code>a[i, j] = v</code>, <code>a[1:3, :] = 0</code>,
<code>a[1:3, :] = b</code></td>
<td><code>A:set(i + 1, j + 1, v)</code>, <code>A({2, 3}, ":"):fill(0)</code>,
<code>A({2, 3}, ":"):assign(B)</code></td>
<td>Lua has no assignment to a call; a slice is written through its
view</td></tr>
<tr><td><code>a[2:]</code></td><td><code>x({3, #x})</code></td>
<td><code>{3}</code> alone is an error with a hint that names the length</td></tr>
<tr><td><code>a[-1]</code>, <code>a[-k:]</code></td>
<td><code>A[#A]</code>, <code>A({#A - k + 1, #A})</code></td>
<td>nothing counts from the end: a negative index or bound is an error</td></tr>
<tr><td><code>a[1]</code> (a row)</td><td><code>A(2, ":")</code></td>
<td><code>A(...)</code> needs one index or slice per axis</td></tr>
<tr><td><code>a[0:1000]</code> on 800 values</td><td>an error</td>
<td>bounds outside the axis are an error; NumPy cuts them silently</td></tr>
<tr><td><code>axis=-1</code></td><td><code>A.ndim</code></td>
<td>axes are <code>1 … ndim</code>; 0 and negative numbers are an
error</td></tr>
<tr><td><code>a.sort()</code>, <code>np.cumsum(a)</code>,
<code>np.flip(a)</code>, <code>np.fft.fft(a)</code> on 2-D</td>
<td><code>A:sort(1)</code>, <code>A:cumsum(1)</code>, <code>A:flip(1)</code>,
<code>fft.fft(A, {axis = 1})</code></td>
<td>with two or more axes the functions along one axis need the axis
(<code>fft</code>, <code>ifft</code>, <code>rfft</code>, <code>irfft</code>,
<code>sort</code>, <code>argsort</code>, <code>diff</code>,
<code>cumsum</code>, <code>cumprod</code>, <code>trapz</code>,
<code>cumtrapz</code>, <code>flip</code>, <code>fftshift</code>); NumPy
takes the last axis, flattens or works on all axes. For data with one
signal per column it is axis 1</td></tr>
<tr><td><code>np.fft.fftshift(F)</code> after <code>fft2</code></td>
<td><code>fft.fftshift(F, {axes = {1, 2}})</code></td>
<td>the axes of <code>fft</code> and <code>fftshift</code> go into the
options table</td></tr>
<tr><td><code>for v in a.flat:</code></td>
<td><code>for k = 1, #A do … A[k] … end</code> or
<code>for k, v in pairs(A) do … end</code></td>
<td>linear index and value in column order (NumPy's <code>flat</code> goes
row by row, <code>a.T.flat</code> as numlu); <code>ipairs(A)</code> is not
supported and ends with the error of <code>A[#A + 1]</code></td></tr>
</table>

### Shapes and broadcasting

- **Broadcasting is strict**: the arrays of an elementwise operation must
  have the same number of axes; only axes of length 1 are stretched. NumPy
  aligns a 1-D array with the last axis. Make the axis explicit:
  `A - v:expand(1)` subtracts `v` from every row, `A - v:expand(2)` from
  every column, and `A - A:mean(1, {keepdims = true})` subtracts the mean of
  every column.
- **`reshape` returns a view or raises an error**: a view when
  `A:isfortran()` holds, otherwise an error with the hint
  `A:copy():reshape(...)`. NumPy silently copies when it must. There is no
  open axis (`-1`); the error names the length to write.
- **`transpose` of a 1-D array is an error**: a 1-D array is neither row nor
  column. `v:expand(1)` is a 1 × n row, `v:expand(2)` an n × 1 column.
  `transpose` is only for two axes and takes no order; `np.transpose(a, p)`
  is `A:permute(p...)` with axes from 1.
- **`imag` of a real array is an error**, where NumPy gives read-only zeros.
- **`squeeze` takes no axis** and leaves at least one; **`flip` reverses one
  axis**, not all; **`split` takes a number of parts**, not a list of
  indices, and returns the parts as single results (`{A:split(n)}` is a
  table); **`diagonal(k)` must exist** (`-m … n` for an m × n matrix, empty
  at both ends), and the matrix can be written through it.
- **`triu`, `tril` and `adjoint` need a matrix**: NumPy's `triu` takes the
  last two axes of any array.
- **`matmul` of two 1-D arrays is an error** with a hint to `dot`. One 1-D
  operand is a row on the left and a column on the right.
- **`dot`, `vdot`, `outer` and `cross` take only 1-D arrays**: `np.dot` of two
  matrices is `matmul`. `np.vdot` and `np.outer` make a matrix 1-D first, row
  by row, which is `A:transpose():ravel()`. `cross` needs length 3.
- **There are no stacked matrices**: an array with three or more axes is an
  error in `numlu.linalg`. Loop over the last axis with `A(":", ":", k)`.
- **`trace` takes no offset**: `np.trace(a, 1)` is `A:diagonal(1):sum()`.
- **There are no 0-D arrays**: a reduction over all elements returns a Lua
  value (`A:sum()` is a number, `M:any()` a Boolean).
- **A reduction takes one axis**, not a tuple, and by position:
  `np.sum(a, axis=(0, 1))` is `A:sum(1):sum(1)`, and `{axis = 1}` is an
  unknown option. There is no `dtype` and no `initial`; `{out}` is an error
  where the result is a Lua value.
- **`nansum`, `nanmean` and so on are an option**:
  `np.nanmean(a, axis=0)` is `A:mean(1, {nan = "omit"})`, for every
  reduction. Where a column holds only NaN, `min` and `max` are NaN without
  a warning and `minloc` and `maxloc` are 0 (`np.nanargmax` raises an
  error).
- **`where=m` of a reduction is `{mask = M}`**: `np.sum(a, axis=0, where=m)`
  is `A:sum(1, {mask = M})`. `M` has exactly the shape of `A`; it is not
  broadcast. As in NumPy, and other than in `numpy.ma`, true means that the
  element takes part. `min` and `max` need no `initial`; where no element is
  left they are NaN for float64 and an error for the other dtypes.
- **`cumsum` and `cumprod` never flatten**: an array with two or more axes
  needs the axis, and `np.cumsum(a)` of a matrix is
  `A:transpose():ravel():cumsum()` (NumPy goes along the rows). There is no
  `dtype`; `{out = A}` works in place.
- **`sort` gives a new array**: NumPy's `a.sort()` in place is
  `A:assign(A:sort(1))`. The sort is always stable; there is no `kind`, and
  the descending order is `A:sort(1):flip(1)`.
- **`argsort` and `searchsorted` count from 1**, as every index does:
  `a:searchsorted(v)` is `np.searchsorted(a, v) + 1`, and the number of
  elements smaller than `v` is `a:searchsorted(v) - 1`. There is no `sorter`.
- **The second argument of `diff` is the axis**, where `np.diff(a, 2)` takes
  the differences twice: that is `A:diff(1):diff(1)`.
- **`unique` gives only the values**, without counts or indices.
- **A Lua table is not an array**: where NumPy takes a list, numlu wants
  `numlu.array{...}`. A table of numbers where an array or the options
  table may stand is an error that ends with `use numlu.array{...}`. Lua
  tables are taken only as indices of `take` and
  `put`, as the list of `concat` and `stack`, as a shape and as the
  quantiles of `stats.quantile`.
- **`diag` only builds a matrix**: `numlu.diag(A)` of a 2-D array is an
  error with a hint to `A:diagonal(k)`. `eye` has no diagonal offset:
  NumPy's `np.eye(n, k=1)` is `numlu.diag(numlu.ones(n - 1), 1)`.
- **Elements are numbers, Booleans or complex values**:
  `numlu.array{1, "2"}` is an error (NumPy makes strings), and so is
  `numlu.array{1, true}` (NumPy: int64).
- **`dtype` is a name**: `{dtype = "float64"}`, not `np.float64` or
  `float`; `"double"`, `"float"`, `"single"`, `"int"` and `"complex"` are
  an error that names the dtype of numlu (`float64`, `float32`, `int64`,
  `complex128`).

### Names and attributes

<table>
<tr><th>NumPy</th><th>numlu</th></tr>
<tr><td><code>np.arange(a, b)</code></td>
<td><code>numlu.seq(a, b - 1)</code> (the stop is included)</td></tr>
<tr><td><code>np.argmax</code>, <code>np.argmin</code></td>
<td><code>A:maxloc()</code>, <code>A:minloc()</code> (1-based, Fortran's
<code>MAXLOC</code>)</td></tr>
<tr><td><code>np.concatenate((a, b), axis=1)</code></td>
<td><code>numlu.concat({A, B}, 2)</code></td></tr>
<tr><td><code>np.vstack((a, b))</code>, <code>np.hstack((a, b))</code> of
matrices</td>
<td><code>numlu.concat({A, B})</code>, <code>numlu.concat({A, B},
2)</code></td></tr>
<tr><td><code>a.conj().T</code></td><td><code>A:adjoint()</code></td></tr>
<tr><td><code>np.frombuffer</code></td><td><code>numlu.io.frombytes</code></td></tr>
<tr><td><code>np.linalg.matrix_rank</code></td><td><code>numlu.linalg.rank</code></td></tr>
<tr><td><code>np.linalg.norm(a)</code>,
<code>np.linalg.norm(a, np.inf)</code></td>
<td><code>A:norm()</code>, <code>A:norm(math.huge)</code></td></tr>
<tr><td><code>np.linalg.solve(a, b)</code>, <code>np.linalg.inv(a)</code>,
<code>np.linalg.det(a)</code></td>
<td><code>A:solve(b)</code>, <code>A:inv()</code>, <code>A:det()</code>, also
as functions of <code>numlu.linalg</code></td></tr>
<tr><td><code>np.trapezoid</code></td>
<td><code>numlu.trapz</code> (MATLAB's name)</td></tr>
<tr><td><code>np.arcsin</code>, <code>np.arccos</code>,
<code>np.arctan</code>, <code>np.arctan2(y, x)</code></td>
<td><code>numlu.asin</code>, <code>numlu.acos</code>,
<code>numlu.atan</code>, <code>numlu.atan2(Y, X)</code> (as in Fortran)</td></tr>
<tr><td><code>np.arcsinh</code>, <code>np.arccosh</code>,
<code>np.arctanh</code></td>
<td><code>numlu.asinh</code>, <code>numlu.acosh</code>,
<code>numlu.atanh</code></td></tr>
<tr><td><code>np.power</code></td><td><code>numlu.pow</code></td></tr>
<tr><td><code>np.deg2rad(a)</code>, <code>np.rad2deg(a)</code></td>
<td><code>A * (math.pi / 180)</code>,
<code>A * (180 / math.pi)</code></td></tr>
<tr><td><code>scipy.special.erf</code>, <code>erfc</code></td>
<td><code>numlu.erf</code>, <code>numlu.erfc</code></td></tr>
<tr><td><code>scipy.linalg.blas.dgemm</code>, <code>zgemm</code></td>
<td><code>numlu.blas.gemm</code>, for both dtypes</td></tr>
<tr><td><code>scipy.linalg.lu(a)</code></td>
<td><code>numlu.linalg.lu(A)</code></td></tr>
<tr><td><code>np.linalg.qr(a, mode="complete")</code></td>
<td><code>numlu.linalg.qr(A, {full = true})</code></td></tr>
<tr><td><code>np.linalg.svd(a, full_matrices=False)</code>,
<code>np.linalg.svd(a)</code></td>
<td><code>numlu.linalg.svd(A)</code>,
<code>numlu.linalg.svd(A, {full = true})</code>, with <code>V</code> in place
of <code>Vh</code></td></tr>
<tr><td><code>np.linalg.svdvals(a)</code></td>
<td><code>numlu.linalg.svd(A, {vectors = false})</code></td></tr>
<tr><td><code>np.linalg.eigvals(a)</code>,
<code>np.linalg.eigvalsh(a)</code></td>
<td><code>numlu.linalg.eig(A, {vectors = false})</code>,
<code>numlu.linalg.eigh(A, {vectors = false})</code></td></tr>
<tr><td><code>scipy.linalg.lu_factor(a)</code>,
<code>lu_solve((lu, piv), b)</code></td>
<td><code>numlu.lapack.getrf(A)</code>,
<code>numlu.lapack.getrs(A, ipiv, B)</code></td></tr>
<tr><td><code>scipy.linalg.cho_solve((c, False), b)</code></td>
<td><code>numlu.lapack.potrs(A, B)</code></td></tr>
<tr><td><code>scipy.linalg.lapack.dgeev(a, compute_vl=0)</code></td>
<td><code>numlu.lapack.geev(A, {jobvr = "V"})</code></td></tr>
<tr><td><code>scipy.linalg.lapack.dsyevd(a)</code>,
<code>zheevd(a)</code></td>
<td><code>numlu.lapack.syevd(A, {jobz = "V"})</code>,
<code>numlu.lapack.heevd(A, {jobz = "V"})</code></td></tr>
<tr><td><code>scipy.linalg.lapack.dgesdd(a, full_matrices=0)</code></td>
<td><code>numlu.lapack.gesdd(A, {jobz = "S"})</code></td></tr>
<tr><td><code>scipy.linalg.lapack.dgeqrf(a)</code>,
<code>dorgqr(qr, tau)</code>, <code>zungqr(qr, tau)</code></td>
<td><code>numlu.lapack.geqrf(A)</code>,
<code>numlu.lapack.orgqr(A, tau)</code>,
<code>numlu.lapack.ungqr(A, tau)</code></td></tr>
<tr><td><code>a @ b</code>, <code>a.dot(b)</code></td>
<td><code>A:matmul(B)</code> or <code>numlu.linalg.matmul(A, B)</code></td></tr>
<tr><td><code>np.dot</code>, <code>np.vdot</code>, <code>np.outer</code>,
<code>np.cross</code>, <code>np.trace</code></td>
<td><code>numlu.linalg.dot</code>, <code>vdot</code>, <code>outer</code>,
<code>cross</code>, <code>trace</code></td></tr>
<tr><td><code>a.T</code></td><td><code>A:transpose()</code></td></tr>
<tr><td><code>np.transpose(a, (2, 0, 1))</code></td>
<td><code>A:permute(3, 1, 2)</code></td></tr>
<tr><td><code>np.expand_dims(a, 0)</code>, <code>a[None]</code></td>
<td><code>A:expand(1)</code></td></tr>
<tr><td><code>a.flags.writeable = False</code></td>
<td><code>A:readonly()</code> (a view, <code>A</code> stays
writable)</td></tr>
<tr><td><code>a.real</code>, <code>a.imag</code></td>
<td><code>A:real()</code>, <code>A:imag()</code> (views)</td></tr>
<tr><td><code>a.size</code></td><td><code>#A</code> or <code>A:size()</code></td></tr>
<tr><td><code>a.shape = (2, 3)</code></td><td><code>A:reshape(2, 3)</code></td></tr>
<tr><td><code>a.dtype = …</code>, <code>a.astype(…)</code></td>
<td><code>A:astype("…")</code></td></tr>
<tr><td><code>a.flatten()</code>, <code>a.tolist()</code></td>
<td><code>A:ravel()</code> (column order), <code>A:totable()</code></td></tr>
<tr><td><code>np.set_printoptions(precision=3)</code></td>
<td><code>numlu.printoptions{precision = 3}</code></td></tr>
<tr><td><code>a.flags.f_contiguous</code>, <code>a.flags.forc</code></td>
<td><code>A:isfortran()</code>, <code>A:iscontiguous()</code></td></tr>
<tr><td><code>np.zeros((3, 4), dtype=np.int16)</code></td>
<td><code>numlu.zeros(3, 4, {dtype = "int16"})</code></td></tr>
</table>

The strict module table names the replacement when one of the NumPy names
`arange`, `argmax`, `concatenate`, `frombuffer`, `matrix_rank`,
`set_printoptions` or `trapezoid` is used:
`numlu.arange does not exist; use numlu.seq (stop is inclusive)`.
An unknown field of an array, such as `A.T`, is an error too,
and so is assigning `A.shape` or `A.dtype`, with a hint to `reshape` or
`astype`. `A.real` and `A.size`, however, are the methods themselves: the
error comes later, from Lua, about a function value. Every name exists
once: numlu has no aliases.

### Comparisons, dtypes, values

- **`==`, `<` and `<=` between two arrays are an error** with a hint to
  `A:eq(B)`, `A:lt(B)`, `A:le(B)` (elementwise, a bool array) or
  `A:equal(B)` (one Boolean). numlu reserves them, in case Lua gets rich
  comparisons.
- **The storage types do not compute**: int8, uint8, int16, uint16, int32,
  uint32, float32 and complex64 store, copy, slice, read and compare, and an
  arithmetic function on them is an error with a hint to `astype`. `min`,
  `max`, `minloc`, `maxloc`, `count`, `sort`, `argsort`, `unique` and
  `searchsorted` take them as they are. A
  comparison (`eq`, `ne`, `equal`, `allclose`, `isclose`) of two arrays needs
  the same dtype if one of them is a storage type, and so does `where`; `lt`,
  `le`, `gt` and `ge` compare a storage type only with a number. There is no
  uint64.
- **`lt`, `le`, `gt`, `ge`, `min`, `max`, `minloc`, `maxloc`, `sort`,
  `argsort`, `unique` and `searchsorted` do not order complex values**, where
  NumPy compares the real parts first and then the imaginary parts.
- **`all` and `any` take only bool**, where NumPy counts every number but 0
  as true: `np.any(a)` is `A:ne(0):any()`. `np.count_nonzero(a)` is
  `A:count()`, for every dtype.
- **`logical_and`, `logical_or`, `logical_xor`, `logical_not` and the mask of
  `where` take only bool**, where NumPy counts every number but 0 as true;
  `A:ne(0)` makes the bool array. `where` with the mask alone is an error.
- **Writing never drops a part of a value**: `assign` of a float64 array
  into an int64 array and `fill(2.5)` on int64 are errors, where NumPy's
  `a[:] = b` truncates; a value outside the range of an integer dtype is an
  error, and Booleans go only into bool arrays, which take nothing else.
  A bool array may still be assigned to int64, float64 and complex128.
- **`astype` checks the values**: NaN, Inf and values outside the range of
  an integer target are an error (NumPy wraps or gives undefined values),
  and complex to real is an error with a hint to `real()` or `abs()` (NumPy
  drops the imaginary part with a warning). It takes only the dtype and
  always copies; there is no `casting` and no `copy=False`.
- **Integer division by 0** (`//` and `%` on int64) is an error, as in Lua;
  NumPy warns and returns 0.
- **An elementwise function needs an array**: `numlu.sqrt(2)` is an error
  with a hint to `math.sqrt`. `isnan`, `isinf` and `isfinite` also take a
  Lua number and return a Boolean for it.
- **`{out = A}` takes the place of `out=a`**, always in the options table
  (`np.add(a, b, c)` becomes `numlu.add(A, B, {out = C})`). The array has
  exactly the shape of the result; it does not take part in the
  broadcasting, as it does in NumPy. Its dtype takes the result by
  `same_kind`, as in NumPy, but no storage type does: a float64 result does
  not go into a float32 array.
- **`print("A = " .. A)` is an error** with a hint to `tostring(A)`.
- **`print(A)` shows dtype and shape in its first line** and 4 digits after
  the point, not 8. Arrays from 1000 elements on are shortened (NumPy: from
  1001 on), and the slices of an N-D array fix the last axes, `(:, :, k)`,
  where NumPy fixes the first ones.

### Errors and files

- **Numerical failure is a return value, not an exception**:
  `linalg.solve` on a singular matrix returns `nil, errmsg, info`, where
  NumPy raises `LinAlgError`. `assert(linalg.solve(A, b))` stops there.
  Reading a file that is missing or damaged returns `nil, errmsg`, as
  `io.open` does.
- **`io.fromfile` with NumPy's `count = -1`** is written without `count`;
  NumPy's `usecols = -1` in `loadtxt` is the number of the last column.

## Still the same

numlu follows NumPy where nothing speaks against it: the names of most
functions, the promotion of dtypes (except `bool + bool`), Lua numbers as
weak scalars that do not widen an array of their own kind (as Python
scalars in NumPy 2), NaN at the end of `sort`, `{keepdims = true}`, the
defaults of `allclose` (`rtol = 1e-5`, `atol = 1e-8`) and the conventions of
`cholesky`, `lu`, `eigh` and `qr` in `numlu.linalg`, which follow NumPy and
SciPy (the lower triangle, `A = P·L·U`, the economy form).
