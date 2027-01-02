# numlu – API catalog

| | |
|---|---|
| Status | Decided: open points O1–O14 settled (#122–#136), checked against `PLAN.md` and the design, reviewed in rounds 4 to 7 with their checks (#137–#184); translated from the German working draft (#185); review 8 worked in (#186–#188); language polish (#190); leftovers of the check of review 8 (#191); review 9 worked in (#192–#194) with the leftovers of its check (#195); review 10 worked in (#196–#198) with the leftovers of its check (#199); review 11 worked in (#200, #201) with the leftovers of its check (#202); review 12 worked in (#203) with the leftovers of its check (#204); review 13 worked in (#205) with the leftovers of its check (#206). The review phase is closed (stop rule met with reviews 12 and 13, design section 17); from `repo-skeleton` on the catalog lives in the repository; explicit axis for two or more axes (#216), no counting from the end (#217), luaSGF as first user of the C API (#218), `_BACKEND` (#219); review of these decisions (#222); `numlu.complex` (#224); `blas.iamax` on a view with a negative stride (#225); `lstsq` accepts `check_finite` (#234); dtype codes of the C API (#238); counters of `memstats` and the numbers of the return codes (#239); `isfortran` and `iscontiguous` on axes of length 1 and empty arrays (#240); a source of `assign` that shares memory with the target (#241); `isclose` computes every real dtype in float64 (#242); a number in place of the options of the 1-D transforms (#244); the form of `_VERSION` and the strict module tables (#246); the check of lcomplex at load time (#247); what `require "numlu.testing"` returns and its usage errors (#249); the manual page of the C API (#250); the form of option, dtype and axis errors (#251); the creating functions and element access as built (#252); `free`, `gcoptions` and `memstats` as built (#253); received arrays in `since_gc` (#254); the long tests through lanes check that `live_*` return to 0 (#255); the smoke tests load the installed module with the default paths of the interpreter (#256); `A(...)` as built (#258); `A[k] = v`, `pairs(A)` and `A:size(k)` as built (#259); `equal`, `allclose`, `isclose` and the assertions of `numlu.testing` as built (#260); `set`, `assign` and `fill` as built (#261); the views as built (#262); copies and conversions as built (#263); `concat`, `stack`, `triu`, `tril` and `adjoint` as built (#264); the first entries of the C API as built (#266); `fromForeign` and `lowMemory` as built (#267); `retain`, `bufferInfo` and `release` as built (#268); section 21 as the tables of the elementwise kernels (#270); operands and `{out}` of the elementwise functions as built (#271); the arithmetic functions and `sqrt` as built (#272); rounding, `clip`, `conj` and `angle` as built (#273); the real transcendental functions as built (#274), and those of complex arrays (#275); comparisons, logical functions, `isnan`, `isinf`, `isfinite` and `where` as built (#276); `sum`, `prod` and `mean` as built (#277); `min`, `max`, `all`, `any` and `count` as built (#278); `var` and `std` as built (#279); `minloc` and `maxloc` as built (#280); `cumsum` and `cumprod` as built (#281); the options `nan` and `mask` of the reductions as built (#282); `sort`, `argsort`, `unique`, `searchsorted` and `diff` as built (#283); `take`, `put`, `pack`, `nonzero` and the masks of `assign` and `fill` as built (#284); the operators as built (#285); `config` and the kept blocks in `memstats` (#288); `numlu.blas` as built (#292); the first eight routines of `numlu.lapack` as built (#293); `geev`, `syevd` and `heevd` as built (#294); `gesdd`, `gelsd`, `geqrf`, `orgqr` and `ungqr` as built (#295); the products of `numlu.linalg` as built (#296) |
| Related | [DESIGN.md](DESIGN.md) (annex B, #114, #119, #147), [PLAN.md](../PLAN.md) |
| Location | `doc/API.md` in the repository OneLuaPro/numlu, taken over unchanged by the task `repo-skeleton` and maintained there in the same patch as every signature change (G33, #147, #185) |
| Purpose | All public functions in one place: signature, method, view or copy, default axis, return, phase, log number. `PLAN.md` is checked against it; the table "function × dtype class" is in section 21 (#170). The catalog covers the Lua API and, in section 18, the entries of the C API (`numlu.h`); its rules are in the design, section 4. |

**How to read:**
- Signatures in Lua notation. `shape…` means: single numbers or a table (`zeros(3, 4)` or `zeros({3, 4})`); a negative length or a float without integer value is an `error()` (like Lua's "number has no integer representation"), and the product of the lengths is checked for overflow (#200). `[x]` is an optional argument at a fixed position (only the one central argument of a function, design section 8); `{…}` is the options table as the last argument.
- **M** = also as method (`A:f(...)` is the same function as `numlu.f(A, ...)` or `numlu.linalg.f(A, ...)`; no alias, #52). "M only" means: only as method. The submodules `stats`, `random`, `io`, `fft`, `signal` have no array methods; the only exceptions are `A:tofile` and `A:tobytes` (#122, #180). **V** = the result is a view, **C** = copy, **N** = new array, **L** = Lua value.
- Column default axis: "1" means default axis 1; "1-D only" means that the axis can be left out only for a 1-D array and must be given for two or more axes, otherwise an `error()` with a hint (design section 11, #216); "all" means without axis over all elements (the result is then a Lua value, there are no 0-D arrays); "linear" means indices in column order like `A[k]`; "–" means no axis. Axes are 1-based, `1 … ndim` (for `expand` and `stack` the positions `1 … ndim+1`); 0 and negative axis numbers are an `error()`, the last axis is `A.ndim` (design section 8, #217).
- Array arguments are numlu arrays. numlu takes Lua tables only as indices for `take`/`put`, as a list for `concat`/`stack`, as shape and as `q` for `stats.quantile`; a table with integer keys in place of the options table is an error with a hint to `numlu.array{...}` (design section 8, #151): `bad argument #2 to 'sum' (expected an array or an options table, got a plain table; use numlu.array{...})` (#251). An unknown option lists the allowed ones (`numlu.zeros: unknown option 'dtyp' (allowed: dtype)`), a value of the wrong type names the option (`option 'dtype' must be a dtype name, got number`).
- Returns "`nil, errmsg[, info]`" only for results that depend on the data (design section 13); usage errors are always `error()`.
- **[O n]** referred to an open point at the end in the draft; all are decided (section 20).
- "Design section n" means a section of `doc/DESIGN.md`, "section n" a section of this file.
- "(proposal)" in a row means: not yet stated explicitly in the design, but it follows NumPy or an existing rule. The review rounds check these rows too; the patch of the task in question settles them for good.

---

## 1. Core `numlu`: creation

| Name | Signature | M | Result | Return | Phase | Log |
|---|---|---|---|---|---|---|
| `array` | `array(t, {dtype})` – nested tables, level k = axis k (inner tables are rows); `array{}` is 1-D of length 0; rows of unequal length, `array{{}}` and arrays as elements are an `error()` with a hint to `stack`/`concat`, `array(A)` with a hint to `copy`; Booleans mixed with numbers or lcomplex values (`array{1, true}`) are an `error()` (#196); a hole, a key besides `1..n` and a string are an `error()` naming the place (`t[2] is a string; elements are numbers, Booleans or complex values`), a string key of `t` with a hint that the options go into the second argument (#252) | – | N | array; without `dtype` float64, also for Lua integers (design section 7); Booleans → bool, lcomplex (also mixed with numbers) → complex128 | 1 | #23, #33, #64, #196, #252 |
| `zeros`, `ones` | `zeros(shape…, {dtype})` – an empty table in last position after at least one shape value is the options table, alone it is an error; a shape table followed by further lengths is an `error()` (#252) | – | N | array | 1 | #33, #252 |
| `full` | `full(shape…, value, {dtype})` – `full(3, 4, 7)`; a forgotten value is not caught: `full(3, 4)` is a 1-D array of three fours (named in the reference of `full`, #194) | – | N | array; without `dtype` like `array`: float64 also for Lua integers, Boolean → bool, lcomplex → complex128 | 1 | #33, #96, #196 |
| `eye` | `eye(m [, n], {dtype})` or `eye({m [, n]}, …)` – rows first, without diagonal offset; three lengths are an `error()` | – | N | array m×m or m×n | 1 | #33, #126, #252 |
| `diag` | `diag(v [, k])` – only 1-D → 2-D, `v` of any dtype on the k-th diagonal (`k > 0` above, `k < 0` below the main diagonal, an integer); 2-D is an `error()` with a hint to `A:diagonal(k)` | – | N | 2-D array (n + \|k\|) × (n + \|k\|) of the dtype of `v` | 1 | #33, #252 |
| `seq` | `seq(start, stop [, step], {dtype})` – end inclusive, tolerance as in MATLAB; with `{dtype = "int64"}` integer arithmetic without tolerance; NaN or Inf as an argument and a count above the allocation limit (`seq(0, 1e300)`) are an `error()` (#200) (design section 9); step 0 is an `error()`, a step against the direction (`seq(5, 1)`) gives an empty array as in MATLAB and NumPy's `arange`; `seq(a, b, {dtype})` has step 1; another dtype than float64 or int64 is an `error()` with a hint to `astype` (#252) | – | N | 1-D float64, int64 with `{dtype = "int64"}` | 1 | #33, #99, #164, #252 |
| `linspace` | `linspace(a, b, n, {dtype})` – the values of NumPy bit for bit, the last one exactly `b`; `n = 1` gives `a` as in NumPy (MATLAB: `b`), `n = 0` an empty array, negative `n` is an `error()`, and so are NaN or Inf as `a`, `b` or `b − a` (NumPy returns NaN or Inf) and a `dtype` other than float64 (#252) | – | N | 1-D float64 | 1 | #33, #164, #252 |

## 2. Core `numlu`: properties, access, writing

| Name | Signature | M | Result | Return | Phase | Log |
|---|---|---|---|---|---|---|
| `A.shape` | field | – | L | new Lua table `{n1, n2, …}` | 1 | #98 |
| `A.dtype` | field | – | L | string, e.g. `"float64"` | 1 | #64 |
| `A.ndim` | field | – | L | number | 1 | design section 8 |
| `#A` | `__len` | – | L | number of elements | 1 | #17 |
| `size` | `A:size([k])` – `k` in `1..A.ndim`, otherwise an `error()`; a `nil` written out is an `error()` too, not "no axis" (#259) | M only | L | length of axis k or number of elements | 1 | #98, #259 |
| `A(...)` | `A(i, j, …)` with exactly ndim indices, slices `{a, b [, s]}` or `":"`; indices and bounds are 1-based, negative ones an `error()` (nothing counts from the end; "to the end" is `{a, A:size(k)}`); a range has the length `max(0, (b − a + s) // s)`, its bounds lie in `0..n + 1` and its elements in `1..n` (design section 8); a table is always a slice, never a list of indices (that is `take`); errors name the axis: `index 4 on axis 2: the axis has length 3` (#258) | – | L or V | Lua value (number, Boolean, lcomplex) when all are integers, otherwise view | 1 | #17, #89, #90, #102, #146, #217, #258 |
| `A[k]`, `A[k] = v` | linear in column order, `k` in `1..#A` (0, negative and larger values are an `error()`; the last element is `A[#A]`), a float with an integer value is the same index (`A[2.0]`); writing by the same rule as `set`, a value the dtype cannot hold and a read-only array are an `error()` that leaves the array unchanged, and so is an assignment with any other key (`A.shape = …` with a hint to `reshape`, `A.dtype = …` to `astype`; #259); reading any other string than a field or method (`A.shpe`) is an `error()` with a hint (`did you mean A.shape?`, `A.T` → `A:transpose()`) | – | L | element | 1 | #17, #61, #92, #192, #217, #252, #259 |
| `pairs(A)` | `__pairs`; the loop may write `A[k]`; `ipairs(A)` is not supported (it ends with the error of `A[#A + 1]`) | – | L | `k, v` in column order | 1 | #92, #259 |
| `set` | `A:set(i, j, …, v)` – Booleans only into bool arrays, bool arrays take only Booleans (applies to all ways of writing); exactly one integer per axis and the value, a slice is an `error()` with a hint to `fill` and `assign`; everything is checked before the write, errors begin with `A:set: ` (#261) | M only | – | nothing | 1 | #16, #61, #151, #217, #261 |
| `assign` | `V:assign(B, {mask})` – broadcasting, same_kind, with a storage type on one side only the same dtype (#179); mask bool in exactly the shape of `V`; `B` may share memory with `V` (`A({2, n}):assign(A({1, n − 1}))`), the result is that of reading `B` before writing (a temporary copy, design section 5, #241); `B` is an array, a Lua value is an `error()` with a hint to `fill` (#261); as built (#284): the mask may share memory with `V` too, elements where it is false stay as they are | M only | – | nothing | 1 (`mask` 2) | #16, #61, #73, #241, #261, #284 |
| `fill` | `V:fill(x, {mask})` – `x` a Lua value, converted once by the rule of `set`, an array is an `error()` with a hint to `assign`; mask as for `assign` (#261, #284) | M only | – | nothing | 1 (`mask` 2) | #16, #61, #73, #261, #284 |
| `free` | `A:free()`; also `local A <close> = …` | M only | L | Boolean: whether this call freed the memory; A is unusable afterwards (`A:free()` again is an `error()` like every use, `<close>` leaves a released array alone, #253) | 1 | #55, #138, #253 |

## 3. Core `numlu`: views and copies

| Name | Signature | M | Result | Default axis | Return | Phase | Log |
|---|---|---|---|---|---|---|---|
| `transpose` | `A:transpose()` – only 2-D; 1-D is an `error()` with a hint to `expand`, more axes to `permute`, and so is a further argument (NumPy's order of the axes) (#262) | yes | V | – | array | 1 | #34, #91, #262 |
| `permute` | `A:permute(p…)` – `p` a permutation of 1..ndim, as single numbers or a table like `shape…`; axis `k` of the result is axis `p[k]` of `A` (#262) | yes | V | – | array | 1 | #34, #262 |
| `adjoint` | `A:adjoint()` – only 2-D (1-D with a hint to `expand`); conjugate transpose, for real arrays the transpose, always a copy in column order; a further argument is an `error()` (#264) | yes | C | – | array | 1 | #91, #100, #264 |
| `reshape` | `A:reshape(shape…)` – a view only with `isfortran`, otherwise an error; an open axis (NumPy `-1`, MATLAB `[]`) does not exist in V1, a negative value is an `error()` that names the length that fits (migration page; #262) | yes | V | – | array | 1 | #78, #91, #164, #262 |
| `ravel` | `A:ravel()` – column order, always a copy; a further argument (NumPy's `order`) is an `error()` (#263) | yes | C | – | 1-D | 1 | #34, #263 |
| `squeeze` | `A:squeeze()` – at least one axis remains; a further argument (NumPy's `axis`) is an `error()` (#262) | yes | V | – | array | 1 | #115, #262 |
| `expand` | `A:expand(axis)` – new axis of length 1 at position `axis` (1 to ndim+1); an `error()` for an array with 32 axes (#262) | yes | V | – | array | 1 | #34, #262 |
| `diagonal` | `A:diagonal([k])` – only 2-D; `k > 0` above, `k < 0` below the main diagonal, `k` in `−m..n` for an m×n matrix (empty at both ends), beyond it an `error()` (#262) | yes | V | – | 1-D | 1 | #34, #262 |
| `flip` | `A:flip([axis])` | yes | V | 1-D only | array | 1 | #34, #95, #216, #262 |
| `real`, `imag` | `A:real()`, `A:imag()` – on real arrays: `real` a view on itself, `imag` an error | yes | V | – | array; from complex128 float64, from complex64 float32 | 1 | #34, #64, #92, #262 |
| `readonly` | `A:readonly()` – every view of it is read-only too | yes | V | – | read-only view | 1 | #85, #262 |
| `split` | `split(A, n [, axis])` – n parts of equal length; if n does not divide the length, an error as with NumPy's `split`; a table (NumPy's list of indices) is an `error()` with a hint to slices (#262) | yes | V | 1 | n views as multiple returns (`local a, b = A:split(2)`; a table through `{A:split(n)}`) | 1 | #91, #95, #124, #262 |
| `copy` | `A:copy({order})` – `order = "F"` (default) for column order, `"C"` for row order in memory; the same array for every function, `A[k]` counts in column order either way; the copy of a read-only array can be written (#263) | yes | C | – | array | 1 | #78, #263 |
| `astype` | `A:astype(dtype)` – checked; complex → real is an error with a hint to `real()`/`abs()` (complex → bool with a hint to `ne(0)`); finite values beyond the float32 range become ±Inf for the target float32 as in NumPy (design section 7); an element that an integer dtype cannot hold is an `error()` that names the first one in column order; always a copy in column order, also into the same dtype; a further argument is an `error()` (#263) | yes | C | – | array | 1 | #61, #151, #164, #263 |
| `concat` | `concat({A, B, …} [, axis])` – same ndim, same lengths except along `axis`; dtype by promotion over all inputs, storage types only with the same dtype (design section 7); no broadcasting; an array without elements must fit too, and its dtype counts; the list is read raw, a hole, another value or key and an empty list are an `error()` that names the place (`t[2]`), and so is an argument after the axis (#264) | – | C | 1 | array | 1 | #34, #95, #100, #264 |
| `stack` | `stack({A, B, …} [, axis])` – same shape, dtype as for `concat`, new axis; without axis as the last one (two 1-D of length n → n×2, two m×n → m×n×2), with `axis` = k at position k (1 to ndim+1); an `error()` for arrays with 32 axes; the list as for `concat` (#264) | – | C | last (new) | array | 1 | #34, #95, #132, #264 |
| `triu`, `tril` | `A:triu([k])`, `A:tril([k])` – only 2-D; the elements on diagonal `k` (default 0) and above it, or below it, the others 0; every integer `k` is allowed, beyond the corners everything or nothing is left (#264) | yes | C | – | array | 1 | #34, #264 |
| `totable` | `A:totable()` – nested like `array{…}`, elements as `A[k]` gives them; an axis of length 0 gives an empty table (#263) | yes | L | – | Lua table | 1 | #33, #263 |
| `isfortran`, `iscontiguous` | `A:isfortran()`, `A:iscontiguous()` – contiguous in column order, or in column or row order; axes of length 1 do not count and an array without elements is contiguous, as in NumPy (#240) | yes | L | – | Boolean | 1 | #78, #240, #263 |

## 4. Core `numlu`: output, memory, module

The tables `numlu` and `numlu.<sub>` are strict: reading a field that does not exist and adding a new field are an `error()` with a hint where one is known (design section 8, #25, #159, #246); `rawget(numlu, name)` tests for a field. Only `numlu.features` is a plain table.

| Name | Signature | Return | Phase | Log |
|---|---|---|---|---|
| `tostring(A)`, `print(A)` | `__tostring` – a header line `numlu.array<float64>(3, 4)`, then the rows as they are read; all floats in one format; long arrays shortened, long rows in blocks of columns, further axes as one matrix after the other under `(:, :, k)` (design section 8); an array without elements gives the header only, a released one `numlu.array (released)`, not an error (#265) | string without a newline at the end | 1 | #39, #265 |
| `printoptions` | `numlu.printoptions{precision = 4, threshold = 1000, linewidth = 100}` (defaults) – `precision` 0 to 17, the most digits after the point; `threshold` ≥ 0, the number of elements from which on an array is shortened (`math.maxinteger`: never); `linewidth` ≥ 1, in characters; integers, all checked before any is set; options not given keep their values; without argument or with `{}`: query only (#265) | table `{precision, threshold, linewidth}` of the values before the call | 1 | #39, #265 |
| `gcoptions` | `numlu.gcoptions{threshold, factor, cap}` – trigger `min(max(threshold, factor × Lua heap after numlu's last full collection), cap)` from design section 6 (defaults 64 MB = 67108864, 2, 1 GB = 1073741824, #212); `threshold` and `cap` integers ≥ 0, `factor` a finite number ≥ 0, all checked before any is set; options not given keep their values; without argument or with `{}`: query only; the threshold GC runs only while Lua's collector runs (not after `collectgarbage("stop")`); `printoptions` and `gcoptions` apply per Lua state, a new lane starts with the defaults | table `{threshold, factor, cap}` of the values before the call (#253) | 1 | #54, #115, #151, #212, #253 |
| `config` | `numlu.config{keep_bytes = 2^26}` (default) – settings of the whole process, all lanes included, unlike `printoptions` and `gcoptions`; `keep_bytes`, an integer ≥ 0, is the most memory of released arrays that numlu keeps for the next ones (section 6 of the design, #288), 0 gives it back at once and keeps nothing; options not given keep their values; without argument or with `{}`: query only | table `{keep_bytes}` of the values before the call | 2 | #287, #288 |
| `memstats` | `numlu.memstats({reset})` – `{reset = true}` resets the peak values after the table is filled (the table holds the peaks of the phase that ended, #253) | table `{live_bytes, live_buffers, peak_bytes, peak_buffers, kept_bytes, kept_buffers, foreign_bytes, foreign_buffers, since_gc, gc_trigger}`, all integers; `live_*` and `peak_*` count numlu's own blocks (own buffers with their 64-byte record, the record of each foreign buffer, work buffers of a running call, the handles of the C API, #268), `kept_*` the blocks of released arrays that wait for the next ones, with their true size (#288), `foreign_*` the foreign memory (#239), all process-wide; `since_gc` (bytes charged since numlu's last full collection) and `gc_trigger` (the trigger of `gcoptions`) belong to the calling state (#253); `live_*` are 0 once every array of the process is gone, which the long tests through lanes check after every loop (#255); an array received from another lane counts in `since_gc` of the receiving state from its first use there (an element, `#A`, a field or a function that takes it; not `free()`, `<close>` or `isarray`), with its buffer plus 128 bytes (#201, #254) | 1 | #54, #108, #239, #253, #254, #288 |
| `isarray` | `numlu.isarray(x)` – function only, never raises an error | Boolean (`true` for arrays and views, released ones too; `false` for a userdata that only carries numlu's metatable) | 1 | #143, #252 |
| `nan` | `numlu.nan` – positive quiet NaN as Lua number (Inf: `math.huge`) | Lua number | 1 | #159 |
| `features` | `numlu.features` | plain table with Booleans (`hdf5`) | 1 | #99, #103 |
| `complex` | `numlu.complex` – the module of lcomplex, the value `require "lcomplex"` returned (its metatable "complex number" with `cmplx`, `real`, `imag`, `abs`, …); through it `lanes.require "numlu"` also registers lcomplex's functions, so lcomplex values pass between lanes (design section 6); `numlu.complex.cmplx(re, im)` makes a value (so does `new(re, im)` from lcomplex `v1.2.1` on; up to `v1.2.0` it computed `re + im·I` and gave a NaN real part for an infinite imaginary part); `require "numlu"` fails with `numlu: require "lcomplex" failed: …` if lcomplex cannot be loaded and with `numlu: lcomplex check failed: …` if its values do not have the layout numlu expects (#247) | table | 1 | #47, #224, #247 |
| `_VERSION`, `_BACKEND` | fields; `_VERSION` is `"numlu "` and the version, e.g. `"numlu 0.1.0"` (#246); `_BACKEND` is name and version of the linked backend: `"MKL "` and "major.update" of the linked MKL from the compile-time macros of `mkl_version.h`, e.g. `"MKL 2026.2"` (no MKL call at load time, design section 14) | strings | 1 | #96, #103, #173, #186, #219, #246 |

## 5. Core `numlu`: elementwise (phase 2)

All: `f(A [, B], {out})`, also as method (except `where`), broadcasting per design section 9, one operand may be a Lua scalar, at least one must be an array (`numlu.sqrt(2)` is an error with a hint to `math.sqrt`; exception: `isnan`, `isinf`, `isfinite` return a Boolean for a Lua number or an lcomplex value, #151, #276), result N (or `out`), dtype by promotion or the basic rule (design section 7). `out` is an array with exactly the shape of the result (it is not broadcast) whose dtype takes the result by same_kind, so never a storage type; it may be one of the operands or share memory with them, and the function returns it; a Boolean is no operand (#271), except of `logical_and`, `logical_or`, `logical_xor` and `where` (#276). `real`/`imag` are listed with the views (section 3). NaN in `minimum`, `maximum`, `clip`: propagates (design section 11).

| Group | Functions | Log |
|---|---|---|
| Arithmetic | `add`, `sub`, `mul`, `div`, `pow`, `neg`, `mod`, `floordiv`, `abs`; `pow` with the Lua scalar 2 or 0.5 as exponent computes as `mul` or `sqrt`, the same as operator and as function (design section 9); otherwise through VML (`Powx` for a scalar exponent, `Pow` for an exponent array, which goes through VML even when it holds 2 or 0.5); `A ^ B` can differ from Lua's `A[k] ^ B[k]` in the last digit, whole-number results are exact for real arrays; a complex array goes through VML for every exponent except the Lua scalars 2 and 0.5, differs from repeated multiplication in the last digits, and `(0 + 0i) ^ 0` is NaN + NaN·i (NumPy: 1) (#202), as is the power 0 of a base with an infinite or NaN part (#275). As built: `//` and `%` of int64 by 0 are an error that names the first zero divisor (`numlu.mod: integer division by 0: B(2, 3) is 0`), before anything is written (#272); the real scalar exponents −0.5 and 1.5 use `Pow`, because `Powx` gives wrong special values for them (#274) | #32, #61, #92, #165, #272, #274, #275 |
| Exponential, logarithm | `exp`, `log`, `log10`, `log2`, `sqrt`, `hypot(A, B)`; as built: outside of the domain NaN or an infinity, no error and no warning; the exact value rounded or a neighbour, so the last digit can differ from Lua's `math` and between processors, never between layouts (#274); complex arrays: principal values with the cuts of C and NumPy, the sign of a zero decides on a cut, the same accuracy for each part (`log2` up to two numbers away) (#275) | #32, #274, #275 |
| Trigonometry | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2(Y, X)` (ordinate first); radians; the rules of the row above (#274, #275) | #32, #274, #275 |
| Hyperbolic | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`; the same rules (#274, #275) | #32, #274, #275 |
| Rounding | `floor`, `ceil`, `round` (halves away from zero), `rint` (halves to even), `trunc`; int64 stays int64, bool gives int64, float64 stays float64 (#273) | #32, #273 |
| Complex | `conj` (keeps the dtype, a copy for real arrays), `angle` (float64; real arrays: 0, or π for negative elements and −0.0) (#273) | #32, #273 |
| Other | `sign`, `clip(A, lo, hi)` – `lo`, `hi` scalars or arrays, both required (one-sided through `minimum`/`maximum`); scalars with `lo > hi` are an error, with arrays `hi` wins as in NumPy (#151); as built `A` may be a scalar too if a bound is an array, and the three promote to one dtype (int64 with integer bounds stays int64) (#273); `minimum(A, B)`, `maximum(A, B)` | #32, #92, #273 |
| Special functions | `erf`, `erfc`; the same rules, real arrays only (#274) | #32, #274 |
| Logic (bool only) | `logical_and`, `logical_or`, `logical_xor`, `logical_not`; one of the two operands may be a Lua Boolean (`M:logical_and(true)`), a number is an error (#276) | #43, #276 |
| Tests | `isnan`, `isinf`, `isfinite` → bool, for every dtype; a complex element is NaN or infinite if one of its parts is, and finite if both are; for a Lua number or an lcomplex value a Boolean, then without an options table (#276) | #26, #32, #182, #276 |
| Comparisons | `eq`, `ne`, `lt`, `le`, `gt`, `ge` → bool; storage types against Lua scalars mathematically exact (`U:gt(300)` on uint8 false everywhere), float32/complex64 compare against the scalar rounded to float32 (`F:eq(0.1)` true for float32(0.1); design section 11); two arrays of the same storage type only with `eq` and `ne`; `lt`, `le`, `gt`, `ge` refuse complex values; a real storage type equals a complex number only if its imaginary part is 0 (#276) | #43, #118, #152, #276 |
| Selection | `where(M, X, Y)` – function only, no method; `M` a bool array, broadcast with `X` and `Y`; dtype by promotion of `X` and `Y`; a Lua number beside an array is weak, beside an integer storage type an integer in its range (`where(M, U, 300)` on uint8 is an error); two Lua scalars by the kind rule (two integers → int64, otherwise float64 or complex128, two Booleans → bool); a Boolean only beside a Boolean or a bool array; `{out}` as above, for a storage type of the same dtype (#276) | #43, #151, #276 |

Operators: mapping table in design section 9 (`+ - * / ^ % //`, unary `-`, `& | ~` on bool). `..` is an error with a hint to `tostring(A)` and `concat`. As built (#285): each operator is its function without the options, so the rules of the tables above hold; `==`, `~=`, `<`, `<=`, `>` and `>=` between arrays are errors that name `eq`, `equal`, `lt` and so on; `<<` and `>>` raise Lua's own error.

## 6. Core `numlu`: whole-array comparisons (phase 1)

| Name | Signature | M | Return | Log |
|---|---|---|---|---|
| `equal` | `equal(A, B, {equal_nan = false})` – same shape and values; a different shape gives `false`; NaN is unequal, with `{equal_nan = true}` equal (like NumPy's `array_equal`); both must be arrays; dtypes that cannot be combined (a storage type with another dtype) are an `error()`, whatever the shapes are (#260) | yes | Boolean | #43, #115, #138, #179, #260 |
| `allclose` | `allclose(A, B, {rtol = 1e-5, atol = 1e-8, equal_nan = false})` – equal to `isclose(A, B, …):all()`, so broadcasting, scalar allowed (`A:allclose(0)`), a non-matching shape is an error (defaults as in NumPy); no array is made for the comparison, and it ends at the first element that is not close (#260) | yes | Boolean | #43, #115, #138, #260 |
| `isclose` | `isclose(A, B, {rtol, atol, equal_nan})` – condition `abs(a − b) ≤ atol + rtol · abs(b)` per element, broadcasting; NaN gives `false`, with `{equal_nan = true}` NaN against NaN `true` (formula as in NumPy, for finite values only: infinities are close exactly when they are equal, so `isclose(inf, inf)` is `true` and `isclose(1e308, inf)` `false`); complex values with an infinite part are compared as a whole for equality, as in NumPy; int64 and bool are compared in float64, and so are float32 and the integer storage types (NumPy computes float32 in float32), complex64 in complex128 (`equal` compares exactly); `A` or `B` may be a Lua number or an lcomplex value, not both and no Boolean, rounded to float32 first against float32 and complex64 (#152); `rtol` and `atol` are finite numbers ≥ 0 (#260) | yes | bool array | #115, #138, #152, #242, #260 |

With different dtypes the comparison follows the promotion table, which is built in phase 1 already, with `core-dtype` (#118, #151); if one array is a storage type, both must have the same dtype (#179).

## 7. Core `numlu`: reductions (phase 2)

All also as method. Axis optional by position; options of the reductions `{keepdims, out, nan = "omit", mask = M}`, for `cumsum`/`cumprod` only `{out}` (#281). `cumsum` and `cumprod` need the axis for two or more axes (#216); the reductions without axis go over all elements → Lua value (#222). `{keepdims = true}` without axis gives an array with all axes of length 1, `{out}` without axis is an error, the mask has exactly the shape of `A`. Result types, the NaN rule and empty arrays (`min`/`max`/`minloc`/`maxloc` on empty arrays are an error) per design section 11. `{nan = "omit"}` leaves out every NaN (a complex value with NaN in one part too; dtypes without NaN have nothing to leave out), `{mask = M}` takes only the elements where `M`, a bool array, is true; both together take what passes both. As built (#282): `mean`, `var` and `std` count only the elements that are left; a floating-point sum has 0 in the place of the others, so 1-D arrays have the bits of `np.nansum`. If nothing is left in a column after `{nan = "omit"}` or `{mask}`: `min`/`max` give NaN for float64, `error()` for every other dtype (float32 as a storage type too), `minloc`/`maxloc` 0, without axis for N-D a 0 per axis, the other functions their value for no elements (#139, #149, #282).

| Name | Signature | Default axis | Return | Log |
|---|---|---|---|---|
| `sum`, `prod`, `mean` | `A:sum([axis], {…})` – as built (#277): the options table may stand in place of the axis; the sum is pairwise along every axis, in the order of the index | all | array or Lua value; for a 1-D array a Lua value with the axis too, an array of length 1 with `{keepdims = true}`; `{out}` where the result is a Lua value is an error | #26, #35, #277 |
| `min`, `max` | `A:min([axis], {…})` – as built (#278): one of the elements, in the dtype of the array; the first of equal ones (`-0.0` equals `0.0`), the first NaN if there is one; no elements and an axis of length 0 are an error | all | array or Lua value, as for `sum` | #35, #92, #196, #278 |
| `all`, `any` | `M:all([axis], {…})` – only on bool, otherwise an error with a hint to `ne(0)`; no elements: `true` and `false` | all | bool array or Boolean | #43, #140, #278 |
| `count` | `A:count([axis], {…})` – for bool the true elements, for numbers (storage types too) the elements not equal to 0; NaN counts as not equal to 0 | all | int64 array or Lua integer | #35, #140, #278 |
| `var`, `std` | `A:var([axis], {ddof = 1, …})` – as built (#279): divided by N − `ddof`, so by N−1 by default; `ddof` is an integer ≥ 0, another value an error; NaN for N ≤ `ddof`; for a complex array the variance of the distances, real | all | float64 array or Lua value, also for complex arrays, as for `sum` | #35, #94, #196, #279 |
| `minloc`, `maxloc` | `A:maxloc([axis], {…})` – without `{nan = "omit"}` the index of the first NaN; as built (#280): of equal elements the first along the axis, without axis the first in column order, whatever the layout; no elements and an axis of length 0 are an error, as for `min` | all | 1-D: one index; N-D without axis: indices as multiple returns, with `{keepdims = true}` one int64 array per axis, each with all axes of length 1; with axis: int64 array | #35, #92, #196, #280 |
| `cumsum`, `cumprod` | `A:cumsum([axis], {out})` – as built (#281): one element after the other, with the bits of NumPy; for a 1-D array the options table may stand in place of the axis; `out` may be the array itself, without further memory | 1-D only | array of the same shape, also for 1-D; bool and int64 → int64 | #35, #95, #216, #281 |

## 8. Core `numlu`: sorting, searching, selection (phase 2)

| Name | Signature | M | Result | Default axis | Return | Log |
|---|---|---|---|---|---|---|
| `sort` | `A:sort([axis])` – stable, NaN at the end; as built (#283): no options, a further argument is an error; descending with `A:sort(k):flip(k)`; not for complex arrays | yes | C | 1-D only | array of the same dtype | #70, #92, #216, #283 |
| `argsort` | `A:argsort([axis])` – stable, NaN at the end; as built (#283): like `sort` | yes | N | 1-D only | int64, 1-based | #70, #92, #216, #283 |
| `unique` | `A:unique()` – N-D is traversed in column order; as built (#283): of equal elements (`-0.0` and `0.0`) the first one in this order stays | yes | N | – | 1-D sorted, NaN once at the end | #70, #92, #283 |
| `searchsorted` | `a:searchsorted(v, {side = "left"})` – `a` 1-D sorted, NaN as the largest value; `side` as in NumPy; as built (#283): that `a` is sorted is not checked; bool and int64 meet in int64, every pair with float64 in float64; a storage type only with its own dtype or a Lua number | yes | N or L | – | insertion positions 1-based; array for an array `v`, Lua integer for a number `v` | #70, #92, #283 |
| `diff` | `A:diff([axis])` – first differences; an axis of length 0 or 1 gives length 0, as in NumPy; as built (#283): bool and int64 → int64; a further argument is an error | yes | N | 1-D only | array, shorter by 1 along the axis | #70, #95, #216, #283 |
| `take` | `A:take(idx [, axis])` – int64 array or Lua table; indices like `A[k]`: 1-based, 0, negative values and values outside are an `error()` with the position of the first wrong index (#217); result shape without `axis` the shape of `idx` (a Lua table counts as 1-D), with `axis` that axis replaced by the shape of `idx`, as in NumPy; as built (#284): an index array of another dtype than int64 is an `error()`, a further argument too | yes | C | linear | array of the same dtype | #73, #99, #217, #284 |
| `put` | `A:put(idx, values)` – writes into `A`; indices as for `take`, all checked before the first write; `values` one scalar for all positions or exactly as many as indices, otherwise `error()`; as built (#284): `values` of any shape, dtypes as for `assign`; of an index that comes twice the later value stays; `idx` and `values` may share memory with `A` | yes | – | linear | nothing | #73, #99, #151, #284 |
| `pack` | `A:pack(M)` – elements with a true mask, column order (Fortran `PACK`); `M` bool with exactly the shape of `A`; as built (#284): of every dtype, without options | yes | C | – | 1-D, same dtype | #73, #149, #284 |
| `nonzero` | `M:nonzero()` – for numbers and storage types the elements not equal to 0, as for `count`; as built (#284): in column order; linear indices are `M:ravel():nonzero()` | yes | N | – | 1-D: int64 array; N-D: one per axis (multiple returns) | #73, #151, #284 |

## 9. Core `numlu`: measurement data (phase 4)

| Name | Signature | M | Default axis | Return | Log |
|---|---|---|---|---|---|
| `trapz` | `trapz(y [, x], {dx = 1, axis})` – `x` 1-D with the axis length (proposal); `x` and `{dx}` together are an `error()` (applies to `cumtrapz` too) | yes | 1-D only | array or Lua value | #70, #97, #133, #151, #216 |
| `cumtrapz` | `cumtrapz(y [, x], {dx = 1, axis})` – length n with a leading 0 as in MATLAB | yes | 1-D only | array, shape as `y` | #70, #97, #133, #134, #216 |
| `interp` | `interp(x, xp, fp)` – linear, `xp` 1-D strictly increasing (otherwise `error()`, NumPy silently computes nonsense there), `fp` of the same length; outside the range: the boundary value as in NumPy (proposal) | – | – | array in the shape of `x` or Lua value for a number `x` | #70 |
| `polyfit` | `polyfit(x, y, n, {nan = "omit", sigma = s})` – `x`, `y` 1-D; `s` measurement uncertainty per point as in SciPy's `curve_fit`, 1-D with the length of `x`, all > 0 (otherwise `error()`); columns of the Vandermonde matrix scaled to norm 1 before `lstsq` as in NumPy | – | – | 1-D, highest power first; for data problems `nil, errmsg`, also with fewer points than coefficients and with rank deficiency (`rcond` = number of points · eps) | #95, #120, #121, #130, #131, #138 |
| `polyval` | `polyval(p, x)` – `p` 1-D, highest power first (as `polyfit`); Horner, no `fma()` | – | – | array in the shape of `x` or Lua value for a number `x` | #95, #117 |

## 10. `numlu.linalg` (phase 3)

Options of all checking functions: `{check_finite = false}` (not for `eig`, #234), `{overwrite = true}` for solvers and factorizations; `{…}` in a row stands for those of the two that apply. Errors from the data: `nil, errmsg, info`, a NaN/Inf found gives `nil, errmsg` (#104, #116, #118). bool and int64 are computed in float64 (#93). Column "Checks" = check for NaN/Inf (design section 10). Matrices with an axis of length 0 are an `error()`, except for `matmul`, `dot`, `vdot`, `outer`, `trace`, `norm` (they compute like the reductions; every norm of something empty is 0, #141, #149). Arrays with more than two axes are an `error()` in all functions, not only in `norm`: no stacked matrices as in NumPy (#296).

| Name | Signature | M | Checks | Return | Log |
|---|---|---|---|---|---|
| `matmul` | `matmul(A, B)` – 1-D on the left a row, on the right a column; two 1-D are an error with a hint to `dot` and `outer` | yes | no | array | #28, #94, #296 |
| `dot`, `vdot` | `dot(x, y)` – only 1-D, of equal length; `vdot` conjugates `x` | – | no | Lua value | #28, #296 |
| `outer` | `outer(x, y)` – only 1-D; no conjugation | – | no | 2-D | #28, #115, #296 |
| `cross` | `cross(x, y)` – only 1-D of length 3; no conjugation | – | no | 1-D | #70, #296 |
| `trace` | `trace(A)` – also m×n: the min(m, n) elements `A(i, i)` | yes | no | Lua value | #94, #296 |
| `matrix_power` | `matrix_power(A, n, {check_finite})` – the option takes effect only with `n < 0` | – | with `n < 0` | array | #110 |
| `solve` | `solve(A, b, {overwrite, check_finite})` – `b` 1-D or 2-D (proposal as in NumPy) | yes | yes | array in the shape of `b` | #22, #29 |
| `lstsq` | `lstsq(A, b, {rcond, …})` – `rcond` default eps · max(m, n) as in NumPy (proposal) | – | yes | `x, res, rank, s`; `res` (residual sums of squares per right-hand side; Lua number for 1-D `b`, 1-D array for 2-D `b`) is `nil` for rank < n or m ≤ n | #29, #123, #234 |
| `inv` | `inv(A, {…})` | yes | yes | array | #29 |
| `pinv` | `pinv(A, {rcond, …})` – `rcond` default eps · max(m, n) as for `lstsq` (proposal; NumPy 1e-15, a line on the migration page, `gen_reference.py` passes the cutoff explicitly) | – | yes | array | #29 |
| `det` | `det(A, {…})` – singular → 0 | yes | yes | Lua value | #29, #68 |
| `lu` | `lu(A, {…})` – also m×n | – | yes | `P, L, U` with `A = P·L·U`, `P` m×m as a matrix, `L` m×k, `U` k×n, k = min(m, n) | #30, #94 |
| `qr` | `qr(A, {full, …})` | – | yes | `Q, R` (economy) | #30, #94 |
| `cholesky` | `cholesky(A, {upper, …})` – reads the lower triangle, with `{upper = true}` the upper | – | yes | `L` (lower, A = L·Lᴴ); with `{upper = true}` `U` | #30, #94 |
| `svd` | `svd(A, {full, vectors, …})` – economy by default | – | yes | `U, s, V` with `A = U·diag(s)·Vᴴ`; with `{vectors = false}` only `s` | #30, #60 |
| `eig` | `eig(A, {vectors, overwrite})` | – | always | `w, V`, always complex128; with `{vectors = false}` only `w` | #30, #94 |
| `eigh` | `eigh(A, {upper, vectors, …})` – reads the lower triangle, with `{upper = true}` the upper (#157) | – | yes | `w` (float64, ascending as in LAPACK), `V` | #30, #94, #157 |
| `norm` | `norm(A [, ord], {…})` – ndim > 2 is an error; 1-D: vector norm, `ord` 1, 2, `math.huge`, default 2; 2-D: matrix norm, `ord` 1, 2, `math.huge`, `"fro"`, default `"fro"` (defaults as in NumPy, proposal) | yes | only 2-D with `ord = 2` (SVD) | Lua value | #94, #116 |
| `cond` | `cond(A, {…})` – only the 2-norm through the SVD (other norms when needed, proposal) | – | yes | Lua value | #94 |
| `rank` | `rank(A, {tol, …})` – `tol` default `max(s) · max(m, n) · eps` as in NumPy (proposal) | – | yes | Lua integer | #94 |

The products as built (#296; `matmul`, `dot`, `vdot`, `outer`, `cross`, `trace`): the result is float64, or complex128 if one argument is; storage types are an `error()`. Arrays of every layout are allowed; one that BLAS cannot read where it lies (a transposed view, a step inside the columns) or that has another dtype is copied for the call, which the error `not enough memory for a copy of an argument` names if it fails. There are no options and no `{out}`, and a further argument is an `error()`: `numlu.blas.gemm` and `gemv` write into an array of the caller. The functions of this section exist as functions first; the methods (column M) come with the task `linalg-norms`.

## 11. `numlu.blas` and `numlu.lapack` (phase 3)

In place, generic names as in BLAS95/LAPACK95, no check for NaN/Inf except `lapack.geev` (#31, #59, #93, #113). LAPACK: `info` as the last return value. BLAS has no `info`: routines that overwrite an argument return nothing; `dot`/`dotu`/`dotc`, `nrm2` and `asum` return a Lua value, `iamax` a 1-based index (as in Fortran BLAS, not 0-based as in CBLAS; 0 for an empty vector; for a view with a negative stride the last of equal magnitudes, NumPy's `argmax` takes the first, #59, #225). A vector with stride 0 is an error; if A has no elements, `gemv` computes `y := beta y` as `gemm` does, where BLAS leaves y unchanged (#291).

`numlu.blas` as built (#292): all arrays of a call have the same dtype, float64 or complex128; the real routines `dot` and `ger` refuse complex128 and name `dotu`/`dotc` and `geru`/`gerc`, and the other way round. A scalar is a Lua number, for complex128 arrays also an lcomplex value. `trans`, `transa` and `transb` are `"N"`, `"T"` or `"C"` (for float64 the same as `"T"`), in capitals. The written array must be writable and share no memory with another argument, also not as the same view: `axpy(x, x)` is an error, `scal(x, 2)` does it; arrays that are only read may overlap. A matrix has to be LAPACK-ready (design section 10); for a transposed view the error names the option `trans`. A function without options refuses a further argument. The functions are no methods of the arrays.

`numlu.lapack` as built (#293; `gesv`, `getrf`, `getrs`, `getri`, `potrf`, `potrs`, `trtrs`, `lange`): dtypes, layouts, overlap and letters as in `numlu.blas`. `B` is a matrix or a 1-D array with step 1, `getrf` takes m×n. `ipiv` is a new int64 array with min(m, n) elements; `getrs` and `getri` want exactly n pivots in 1..n, anything else is an error that names the place. `uplo` is `"U"` by default, while `linalg.cholesky` and `linalg.eigh` take the lower triangle. `norm` of `lange` is required and a string (`"1"`, not 1); `lange` has no `info`. `info` is a Lua integer as LAPACK gives it, 0 or positive; wrong arguments raise `error()`. Empty matrices are allowed.

Eigenvalues as built (#294; `geev`, `syevd`, `heevd`): no eigenvectors by default (`jobvl`, `jobvr`, `jobz` are `"N"`), as in the Fortran 95 interface. `geev` returns `wr, wi, VL, VR, info` for float64 (all float64; a conjugate pair stands together, the eigenvalue with the positive imaginary part first, its eigenvector as real and imaginary part in two columns) and `w, VL, VR, info` for complex128; a `VL` or `VR` that was not asked for is `nil` at its place. With a NaN or an infinity in `A` it returns `nil, "input contains NaN at (2, 1)"` (or `Inf`, `-Inf`; the first one in column order) without `info`, and `A` is unchanged. `syevd` is for float64, `heevd` for complex128, and the error for the other dtype names the other one; `w` is float64, ascending; with `jobz = "V"` `A` takes the eigenvectors, otherwise only the triangle of `uplo` is overwritten. They do not look for NaN.

Singular values, least squares and QR as built (#295; `gesdd`, `gelsd`, `geqrf`, `orgqr`, `ungqr`), for an m×n matrix with k = min(m, n). `gesdd` returns `s, U, VT, info`; `s` is float64, descending. With `jobz = "N"` (the default, as in the Fortran 95 interface) `U` and `VT` are `nil`, with `"S"` they are m×k and k×n, with `"A"` m×m and n×n; LAPACK's `"O"` is not there. `VT` is the (conjugate) transposed matrix V, unlike in `linalg.svd`. `gelsd` takes `B` with max(m, n) rows, the right-hand sides in the first m, and writes the solution into the first n; `rcond` must be less than 1 (default 100 · eps = 2.2e-14, as in the Fortran 95 interface; 0 or less: the machine precision). With a NaN in `A` (`gesdd`, `gelsd`) `info` is −4, in `B` −6: nothing is computed, the new arrays are NaN and `rank` is 0. `geqrf` returns `tau` with the dtype of `A`. `orgqr` (float64) and `ungqr` (complex128) need m ≥ n and take a `tau` with at most n elements. Empty matrices are allowed; their singular vectors for `"A"` are identities, and the solution with m = 0 is 0.

| Module | Routines (calling form) |
|---|---|
| `blas` | `gemm(A, B, C, {alpha = 1, beta = 0, transa = "N", transb = "N"})`, `gemv(A, x, y, {alpha = 1, beta = 0, trans = "N"})`, `dot(x, y)` (real), `dotu(x, y)`/`dotc(x, y)` (complex, `dotc` conjugates x), `ger(A, x, y, {alpha = 1})` (real), `geru`/`gerc` (complex, same form; `gerc` conjugates y), `axpy(x, y, {a})` (`a` = 1 by default), `copy(x, y)`, `scal(x, a)`, `nrm2(x)`, `asum(x)`, `iamax(x)`; argument order as in BLAS95: arrays first, optional scalars in the options table, the required scalar of `scal` in second position (#158) |
| `lapack` | `gesv(A, B)` → `ipiv, info`; `getrf(A)` → `ipiv, info`; `getrs(A, ipiv, B, {trans = "N"})` → `info`; `getri(A, ipiv)` → `info`; `potrf(A, {uplo = "U"})` → `info`; `potrs(A, B, {uplo = "U"})` → `info`; `trtrs(A, B, {uplo = "U", trans = "N", diag = "N"})` → `info`; `lange(A, norm)` → value, `norm` as LAPACK character `"M"`, `"1"`, `"I"`, `"F"`; `geev(A, {jobvl = "N", jobvr = "N"})` → float64 `wr, wi, VL, VR, info`, complex128 `w, VL, VR, info`, for NaN/Inf `nil, errmsg`; `syevd(A, {jobz = "N", uplo = "U"})` (float64) and `heevd` (complex128, same form) → `w, info`; `gesdd(A, {jobz = "N"})` → `s, U, VT, info`; `gelsd(A, B, {rcond})` → `s, rank, info` (`B` needs max(m, n) rows, LAPACK writes the solution into it); `geqrf(A)` → `tau, info`; `orgqr(A, tau)` (float64) and `ungqr` (complex128) → `info` |

The returns of the `lapack` routines follow the LAPACK documentation: output arrays that LAPACK writes into arguments of their own (`ipiv`, `w`, `s`, `tau` …) are created by numlu and returned; inputs are overwritten. The forms are settled (#293, #294, #295). Mixed precision (`{refine = true}` for `gesv`) only when needed (design section 10).

## 12. `numlu.stats` (phase 4)

| Name | Signature | Default axis | Return | Log |
|---|---|---|---|---|
| `median` | `stats.median(A [, axis], {nan = "omit", keepdims})` – without values (empty, all NaN with `omit`) NaN as for `mean` (applies to `quantile` too) | all | array or Lua value | #35, #151 |
| `quantile` | `stats.quantile(A, q [, axis], {nan, keepdims})` – `q` a number, 1-D array or Lua table (`{0.25, 0.75}`) with values in [0, 1], type 7 (linear interpolation); for a 1-D `q` the `q` axis takes the place of the reduced axis (100×3, two quantiles along axis 1 → 2×3; NumPy puts it in front); `{method}` only after 1.0 | all | array or Lua value | #95, #151 |
| `histogram` | `stats.histogram(A, {bins = 10, range = {lo, hi}})` – `bins` a number or an array of edges (proposal as in NumPy); NaN are not counted (NumPy raises without `range` and ignores them with `range`, MATLAB ignores them); edges `linspace(lo, hi, n + 1)`, x in bin i exactly when `edges[i] ≤ x < edges[i+1]`, the last bin closed on the right, computed like NumPy so that counts and edges agree (design section 11); Inf without `range` and `lo ≥ hi` are an `error()`, an empty array without `range` takes `[0, 1]` as in NumPy | all | `counts` (int64), `edges` (float64, n+1 edges) | #95, #151, #205 |
| `cov` | `stats.cov(A, {ddof = 1})` – `A` 2-D (n measurements × p variables), variables in columns | – | p×p | #95 |
| `corrcoef` | `stats.corrcoef(A)` – `A` 2-D, variables in columns | – | p×p | #95 |
| `skewness` | `stats.skewness(A [, axis], {nan = "omit", keepdims})` (options as for the reductions, proposal); estimator not corrected (divided by N) as in SciPy and MATLAB, unlike `var` | all | array or Lua value | #35 |
| `kurtosis` | `stats.kurtosis(A [, axis], {excess = true, nan = "omit", keepdims})` | all | array or Lua value | #95 |
| `average` | `stats.average(A, w [, axis])` – weighted mean; `w` 1-D with the axis length or the same shape as `A` (a 1-D `w` on N-D without axis is an `error()` with a hint); `w` < 0 → `error()`; weight sum 0 → NaN (with axis in each affected column, the others stay valid; without axis NaN as Lua value; as in MATLAB and `mean` without values, #156) | all | array or Lua value | #35, #125, #156 |

## 13. `numlu.random` (phase 4)

| Name | Signature | Return | Log |
|---|---|---|---|
| `new` | `random.new([seed], {stream = k})` – `seed` a Lua integer; `local rng <close> = random.new(…)` releases the stream at the end of the block (`__close`, same as `__gc`; later use is an `error()`); without `seed` from the entropy of the operating system; `stream` default 0, allowed 0 to 2³²−1 (one counter word), otherwise `error()` | generator | #38, #96, #129, #144 |
| `spawn` | `rng:spawn(n)` – child i (counted from 1, running per parent) gets the Philox key `sm64(sm64(sm64(seed) ^ stream) ^ i)` and stream 0 (`sm64` = SplitMix64 finalizer, formula in design section 11), the parent keeps counting its children; child j of a child with key `k` gets `sm64(sm64(sm64(k) ^ 0) ^ j)` | n generators (multiple returns) | #96, #128, #144, #153 |
| `uniform` | `rng:uniform(lo, hi, shape…)` – interval `[lo, hi)` as in NumPy (proposal), `hi − lo` not finite (`uniform(-1e308, 1e308)`) is an `error()` as in NumPy, 53 bits per value (design section 11) | float64 array | #38, #166 |
| `normal` | `rng:normal(mu, sigma, shape…)` – from 64 raw bits through the inverse normal distribution on the open interval (formula in design section 11); single draws give the same sequence as an array draw | float64 array | #38, #153, #166 |
| `integers` | `rng:integers(lo, hi, shape…)` – `hi` included as in `math.random` and MATLAB `randi` (dice: `integers(1, 6, 100)`); no short form with one argument; Lemire's method from 64 raw bits (design section 11) | int64 array | #38, #96, #135, #166 |
| `exponential` | `rng:exponential(scale, shape…)` – `−scale · log(u)` with an open `u` from 64 raw bits (design section 11) | float64 array | #38, #153, #166 |
| `choice` | `rng:choice(A [, n], {replace = true})` – `A` 1-D or a number m for `1..m`; `n` a number, result 1-D; without `n` a Lua value; `replace = false` with `n` larger than the selection is an `error()` (proposal); method (Fisher-Yates) in design section 11 | array or Lua value | #38, #166 |
| `permutation` | `rng:permutation(n)` → `1..n` shuffled (int64); `rng:permutation(A)` → shuffled copy of a 1-D array (proposal); method (Fisher-Yates) in design section 11 | array | #38, #166 |
| `seed` | `rng:seed()` – the seed, also a randomly drawn one, to repeat a run; for children from `spawn` seed and stream of the root ancestor (to repeat a child: create the root anew, `spawn` in the same order) | `seed, stream` (two Lua integers) | #129, #145 |
| default generator | the same names as `random.uniform(...)` and so on, including `random.spawn(n)`, per Lua state, created only on first use (so that `mkl_cbwr_set` can still take effect, #151); `random.new()` without `seed` and the default generator draw the seed from the entropy of the operating system (`BCryptGenRandom` or `getrandom`); `random.seed()` returns like `rng:seed()` the `seed, stream` of the default generator (stream always 0), `random.seed(n)` reseeds it (stream 0, child counter reset; only this Lua state), like MATLAB `rng(n)` and Lua's `math.randomseed(n)` | as above; `random.seed(n)` without return (proposal) | #38, #129, #144, #149 |

Without `shape…`, `uniform`, `normal`, `integers`, `exponential` and `choice` (without `n`) return a single Lua value, as NumPy does with `size=None` (proposal); there are no 0-D arrays. The same seed and the same stream give the same random bits everywhere within a major version of numlu (#153; Philox key = `seed`, top counter word = `stream`); numlu computes the distributions itself from one 64-bit word per value with the formulas in design section 11 (#166); `uniform(lo, hi)` can return `hi` through rounding, rarely, also for ordinary intervals such as `[1, 3)` (documented, as in NumPy; code that computes a bin index from it clamps the index, #205); `uniform`, `integers`, `choice` and `permutation` are bit-identical, `normal` and `exponential` can differ in the last digit between instruction sets and MKL versions (design section 11, #173). Edge cases (proposal): `uniform` and `integers` with `lo > hi`, `normal` with `sigma < 0`, `exponential` with `scale ≤ 0` and `choice` from an empty array are an `error()`; `sigma = 0` and `lo = hi` give the one value.

## 14. `numlu.io` (phase 4)

| Format | Reading | Writing | Log |
|---|---|---|---|
| `.npy` | `io.load(name)` → array (column-major contiguous); a 0-D file (`np.save` of a scalar, `'shape': ()`) gives a Lua value, because there are no 0-D arrays (proposal) | `io.save(name, A)` – writes column-major with `fortran_order: True`, views too (proposal); appends no extension (NumPy appends `.npy`) | #36, #67, #94 (uint64), #122, #164 |
| CSV/text | `io.loadtxt(name, {sep = ",", header = 0, decimal = ".", comments = "#", usecols, dtype})` → `array, names`; `array` float64, or int64 with `{dtype = "int64"}` (all selected columns through an exact integer parser; other `dtype` values are an `error()`; blanks and tabs around a field are skipped by both readers, inside a number they are an error; a hexadecimal field → `nil, errmsg`; a field that is not an integer, is empty or lies outside int64 → `nil, errmsg`; time stamps and values in two calls with `usecols`, #198), always 2-D (n × number of columns, also with one column; NumPy then gives 1-D); `header` = number of header lines, the names come from the last one, with `header = 0` `names` is `nil` (defaults and `header` proposal); empty fields → NaN; `nan`, `inf`, `infinity` with sign in any case are read; `sep = " "` means any amount of white space (as NumPy without `delimiter`); a UTF-8 BOM at the start is skipped; comment and empty lines are skipped; `decimal` equal to `sep` is an `error()` (#151); fields and header names in double quotes are unpacked (`""` inside is a quote character, as in RFC 4180); `usecols` takes 1-based column numbers or names from the header line, a number of 0 or below is an `error()` (wrong argument, not file content; NumPy's `usecols = -1` is the last column, #217, #222); a separator at the end of every line gives no extra column (proposal) | `io.savetxt(name, A, {sep = ",", names, decimal = ".", fmt})` – `A` 1-D or 2-D, real (complex is an `error()`); 1-D is written as one column as with `savemat`, read back as n×1 (#149); `names` a table of the column names; floating-point numbers by default in the shortest form that reads back exactly (`%.15g`, else `%.16g`, else `%.17g`; `0.1` stays `0.1`), `{fmt = "%.6g"}` selectable for them (proposal), `{fmt}` on an int64 or integer storage array is an `error()`; int64 and integer storage types as integers (#198); NaN and Inf as `nan`, `inf`, `-inf` | #36, #67, #122, #151, #164, #198, #222 |
| Raw binary | `io.fromfile(name, dtype, {offset, count, byteorder})` → 1-D; if the file size from `offset` on is not a multiple of the element size or `count` reaches beyond the end of the file, `nil, errmsg` (proposal); a negative `offset` or `count` is an `error()` (wrong argument; NumPy's `count = -1` is written without `count`, #222); bool bytes not equal to 0 count as true (design section 7) | `A:tofile(name, {byteorder})` (method only) | #36, #122, #164, #222 |
| Lua string (raw bytes) | `io.frombytes(s, dtype, {offset, count, byteorder})` → 1-D copy; a length from `offset` on that is not a multiple of the element size or `count` beyond the end → `nil, errmsg` as with `io.fromfile` (proposal); a negative `offset` or `count` is an `error()` (#222) | `A:tobytes({byteorder})` → Lua string, elements in column order (method only) | #180, #222 |
| MAT v6/v7 | `io.loadmat(name, {squeeze, names})` → `t, skipped`: table `{name = array}` and table `{name = "struct"}` of the skipped variables (struct, cell, sparse, `string`, objects, function handles; `nil` if none); `{names = {"t", "u"}}` reads only these, a missing name → `nil, errmsg`; both byte orders (marker `IM`/`MI`); multi-row `char` arrays are skipped (class `"char"`), complex integer arrays up to 32 bits become complex128, complex int64/uint64 is skipped (proposal); the version is decided by bytes, not by the header text: a zero among the first four bytes (MAT v4) → `nil, "not a MAT-file version 5 (MAT version 4 is not supported)"`, version field 0x0200 (v7.3) → `nil, errmsg` with a hint, no `IM`/`MI` mark or another version field → `nil, "not a MAT-file"` | `io.savemat(name, t, {version = 7})` – default v7 (zlib), `6` without compression; Lua numbers (integer and float) as `double` 1×1, Lua integers with \|n\| > 2⁵³ → `nil, errmsg` with a hint to an int64 array; Lua Booleans as `logical` 1×1, lcomplex as complex `double` 1×1, strings as `char`; keys that are not a valid MATLAB name (spaces, over 63 characters, digit at the start) `error()`; a variable over 2³¹ bytes `nil, errmsg`; writes the variables sorted bytewise by name (`memcmp`, independent of the locale) and a fixed header text without date (`MATLAB 5.0 MAT-file, written by numlu`), so the same data give the same file | #36, #67, #95, #127, #155, #164, #186, #191 |

All readers: errors from the file content → `nil, errmsg` (#115). Writers: `nil, errmsg` if the file cannot be written, like Lua's `io.open` (design section 13); `true` on success (proposal). File names always UTF-8, numbers in text independent of the locale (design section 13). Documentation convention: examples write `numlu.io.load(…)` or `local nio = numlu.io`, never `local io = numlu.io` (it hides Lua's `io`); in this catalog `io.` is short for `numlu.io.`.

## 15. `numlu.fft` (phase 5)

Options of the 1-D transforms `{n, axis, norm = "backward" | "ortho" | "forward"}`, no additional positional argument (design section 8): a number in place of the table (`fft.fft(A, 1)`) is an error whose message proposes `{axis = 1}` (#244); `axis` can be left out only for a 1-D array and must be given for two or more axes (design section 11, #216). `fft2`/`fftn` have no padding in V1 (no `s` as in NumPy). Several axes are called `axes` (number or table) in `fft2`, `fftn`, `fftshift` and `ifftshift`, as in NumPy (#142). Internally numlu always computes with 1-D descriptors per column and `fft2`/`fftn` as 1-D passes per axis; the descriptors are created on first use and kept in a cache per Lua state (at most 16, key length/type; #154).

| Name | Signature | Return | Log |
|---|---|---|---|
| `fft`, `ifft` | `fft.fft(A, {n, axis, norm})` – `n` truncates or pads with zeros | complex128 | #37, #216 |
| `rfft`, `irfft` | `fft.rfft(A, {…})` – real input, length n//2+1; `irfft` without `{n}` gives the even length 2(m−1) as in NumPy, for odd lengths give `{n}` | complex128 or float64 | #37, #96, #216 |
| `fft2`, `ifft2`, `fftn`, `ifftn` | `fft.fft2(A, {axes, norm})` – `axes` default `{1, 2}` for `fft2`, all axes for `fftn`; NumPy's `fft2` takes the last two axes, so for more than two axes carried over from NumPy `{axes = {A.ndim - 1, A.ndim}}` (migration page, #222) | complex128 | #37, #142, #154, #222 |
| `fftfreq`, `rfftfreq` | `fft.fftfreq(n, {d = 1})` – order as the FFT output (0, positive, negative) | float64 1-D | #37 |
| `fftshift`, `ifftshift` | `fft.fftshift(A, {axes})` – without `axes` only for a 1-D array, two or more axes need `axes` (NumPy: all axes; after `fft2` therefore `{axes = {1, 2}}`) | array | #37, #142, #216 |

## 16. `numlu.signal` (phase 5)

| Name | Signature | Return | Log |
|---|---|---|---|
| `hann`, `hamming`, `blackman`, `flattop` | `signal.hann(n, {sym = true})` – symmetric by default, `{sym = false}` periodic | float64 1-D | #70, #136 |
| `kaiser` | `signal.kaiser(n, beta, {sym = true})` | float64 1-D | #70, #136 |
| `convolve` | `signal.convolve(a, v, {mode = "full"})` – `mode` `"full"`, `"same"` or `"valid"`, both 1-D (proposal as in NumPy) | 1-D | #70 |

## 17. `numlu.testing` (phase 1)

| Name | Signature | Log |
|---|---|---|
| `assert.array_equal` | `assert.array_equal(expected, actual)` – luassert extension, loaded with `require "numlu.testing"`; the same shape is required (otherwise the assertion fails); NaN counts as equal, as in `numpy.testing` (through `equal_nan`); compares with `numlu.equal`, so two dtypes that the promotion table combines may differ | #87, #118, #138, #249, #260 |
| `assert.allclose` | `assert.allclose(expected, actual, {rtol = 1e-7, atol = 0})` – the same shape is required; tolerance relative to `expected`; defaults and NaN as in `numpy.testing.assert_allclose`; compares with `numlu.allclose(actual, expected, …)` | #87, #118, #138, #249, #260 |

`require "numlu.testing"` registers both assertions with luassert (busted's `assert`, so `assert.is_not.array_equal` works too) and returns luassert. A wrong use is an `error()` at the position of the calling test, `numlu.testing: assert.allclose: <what>`: an argument 1 or 2 that is not a numlu array, an argument 3 that is not a table, an unknown option (only `rtol` and `atol`), or `rtol`/`atol` not a finite number ≥ 0 (#249). Two dtypes that numlu does not combine (int16 with float64) and a released array are a wrong use too, also with `is_not`. The message of a failed assertion begins with what differs, `the shapes differ: expected 2x3, got 6` or `2 of 6 elements differ, first (2, 2): expected 5.0, got 5.5`, followed by luassert's usual text with both arrays (#260).

`numlu.testing` is not a field of the module table `numlu`: accessing `numlu.testing` without a prior `require` reports `use require "numlu.testing"` through the fixed hint table (#159).

## 18. C API (`numlu.h`)

The function table from design section 4: a struct with major, minor and size in front, then function pointers in a fixed order; new entries only at the end (#49, #65). The entries `checkArray`, `testArray` and `retain` treat a received array like an exempt element access: charge it and run the threshold test once (design section 6, #202); `info` only charges it and never runs the collector. So a module checks all its arguments with `checkArray`/`testArray` first, as Lua C modules do with `luaL_check…` (#203). A pointer from `info` (data, shape, strides) is valid only until the module's next call that can allocate Lua memory or run the collector, because a collector step runs pending finalizers and a finalizer can call `free()` on an argument: every `lua_push…`/`lua_new…` that creates an object, `luaL_Buffer`, the entries `create`, `fromForeign`, `lowMemory` and `retain`, and `checkArray`/`testArray` on a received array. Safe orders are: check the arguments, create all outputs and Lua objects, then call `info` and work with the pointers without allocating; or hold an input with `retain` and read it through the handle (`bufferInfo`) while allocating (#205). Entries 1 to 4 and `numlu_import` are built since `capi-base` (version 0.1 of the table, #266), entries 5 and 6 since `capi-foreign` (version 0.2, #267), entries 7 to 9 since `capi-retain` (version 0.3, #268). The column "Error path" states per entry whether it raises a Lua error or returns 0 or a status code; functions without `lua_State` never raise (design section 4). Returns and own parameters have a fixed width (`int32_t`, `int64_t`); the only exception is the stack index `int idx`, because the Lua C API itself has it as `int` (`lua_absindex`, `luaL_checkudata`). Before `rel-1.0` luaSGF is ported to these entries as their first real user (task `capi-luasgf`); what proves awkward there is corrected before 1.0 (design section 4, #218). The manual page "The C API" (`doc/ldoc/manual/22-c-api.md`) explains the entries and the safe orders with an example module (#250, #266, #267, #268).

| No. | Entry | Signature | `lua_State` | Error path | Task |
|---|---|---|---|---|---|
| – | `numlu_import` | `static inline const numlu_CAPI *numlu_import(lua_State *L)` in `numlu.h`: `require "numlu"` if the registry has no table yet, table under `"numlu.capi.0"` from the registry (`"numlu.capi.1"` from `capi-luasgf` on, design section 4, #222), major equal, minor sufficient (equal while the major version is 0) and size sufficient; the message names both versions; never returns `NULL`, leaves the stack as it was, may run the collector (#266) | yes | `luaL_error` | `capi-base` |
| 1 | `testArray` | `int32_t (*testArray)(lua_State *L, int idx)` – 1 if a numlu array is at `idx`, otherwise 0; like `PyArray_Check`; a view and an array given up with `free()` count; may run the collector on a received array (#203) | yes | 0 | `capi-base` |
| 2 | `checkArray` | `void (*checkArray)(lua_State *L, int idx)` – like `testArray`, but raises for anything else; may run the collector on a received array (#203); all further entries work with `idx`, a pointer to the opaque header would be useless; it accepts an array given up with `free()`, it is an array; the message is that of `luaL_checkudata`, for a plain table with the hint `use numlu.array{...}` | yes | Lua error | `capi-base` |
| 3 | `info` | `int32_t (*info)(lua_State *L, int idx, numlu_Info *out)` – never runs the collector (a received array is only charged; check all arguments with `checkArray`/`testArray` before fetching pointers, #203); fills the info structure (first field `size`, then data pointer, `int32_t dtype`, `int32_t ndim`, `const int64_t *shape`, `const int64_t *strides`, flags); valid as long as the array is on the stack and only until the module's next call that can allocate Lua memory or run the collector (see above, #205); the caller sets `out->size = sizeof(numlu_Info)` beforehand, numlu fills at most that many bytes (so old modules stay compatible); on an array given up with `free()` and on a value that is no array `NUMLU_EINVAL`, the pointers are then `NULL` and `ndim` 0; `NUMLU_EINVAL` without touching `*out` if `size` is smaller than `numlu_Info` of version 0.1 (44 bytes up to its last field, 48 with the padding); of numlu's flags only `NUMLU_READONLY` appears (#266) | yes | status code | `capi-base` |
| 4 | `create` | `void *(*create)(lua_State *L, int32_t dtype, int32_t ndim, const int64_t *shape)` – creates a column-major array, pushes it on the stack and returns the data pointer; the content is undefined (not zeroed), the caller fills it; may run the collector (threshold test and Lua's own step), so pointers fetched with `info` before it may be invalid afterwards (#205); `shape` is copied first, so the `shape` of an `info` may be passed directly; the pointer is never `NULL` and stays valid while the array lies on the stack and Lua has not got it; 1 to 32 axes; the messages begin with `numlu_CAPI.create: ` (#266) | yes | Lua error | `capi-base` |
| 5 | `fromForeign` | `void (*fromForeign)(lua_State *L, void *data, int32_t dtype, int32_t ndim, const int64_t *shape, const int64_t *strides, uint32_t flags, void (*release)(void *data, void *ctx), void *ctx)` – array from foreign memory, released at the last reference, the DLL of the callback is pinned, without a callback the module that contains `data`, if any (design section 4). numlu takes ownership on entry: if `fromForeign` raises (invalid dtype, no memory for the header), it calls `release` exactly once before. `data` points to the element with index 1 in all axes; `strides == NULL` means column-major contiguous; negative strides are allowed, stride 0 on an axis longer than 1 only together with `NUMLU_READONLY`; `release == NULL` is allowed (static memory); allocates a header and may run the collector (#205); `data` is never `NULL`, also without elements; `shape` and `strides` are copied first and may lie in memory that `release` frees; `release` gets exactly the `data` and `ctx` of the call; the flag holds for the memory, so for every view; the bytes from the lowest to the highest element count for the threshold GC and in `foreign_bytes` of `memstats`; the messages begin with `numlu_CAPI.fromForeign: ` (#267) | yes | Lua error | `capi-foreign` |
| 6 | `lowMemory` | `int32_t (*lowMemory)(lua_State *L)` – emergency GC for foreign modules (#108); runs a full collection and returns 1, also while the script has stopped the collector (#267), so pointers fetched with `info` before it may be invalid afterwards and are fetched again (#205) | yes | returns 0 if the GC was not allowed to run (inside a finalizer) | `capi-foreign` |
| 7 | `retain` | `numlu_Buffer *(*retain)(lua_State *L, int idx)` – handle with its own copy of data pointer, dtype, shape, strides, flags (#106); may run the collector: on a received array (#203) and when there is no memory for the handle; every call gives a new handle, which the caller releases exactly once; the elements are shared, not copied, and stay until `release`, whatever happens to the array; the handle counts as one block in `live_buffers` of `memstats`; pushes nothing; the messages for a released array and for missing memory begin with `numlu_CAPI.retain: ` (#268) | yes | Lua error (also for a released array) | `capi-retain` |
| 8 | `bufferInfo` | `int32_t (*bufferInfo)(const numlu_Buffer *h, numlu_Info *out)` – `out->size` as for `info`; the pointers are valid until `release(h)`; runs in any thread, also in several at once; `NUMLU_EINVAL` for `NULL` (then the pointers are `NULL` and `ndim` 0) and for a `size` that is too small (#268) | no | status code | `capi-retain` |
| 9 | `release` | `void (*release)(numlu_Buffer *h)` – allowed in any thread, also after the Lua state of `retain` has been closed; frees the elements if it drops the last reference (for foreign memory the callback of `fromForeign` runs in this thread); does nothing for `NULL` (#268) | no | – | `capi-retain` |

Codes in `numlu.h` with fixed numbers, new ones only appended: dtypes `NUMLU_BOOL`, `NUMLU_INT8` … `NUMLU_UINT32`, `NUMLU_INT64`, `NUMLU_FLOAT32`, `NUMLU_FLOAT64`, `NUMLU_COMPLEX64`, `NUMLU_COMPLEX128`; returns `NUMLU_OK`, `NUMLU_EINVAL`, `NUMLU_ENOMEM`; flags `NUMLU_READONLY`. The dtype codes are the numbers of the core, fixed by `core-dtype`: 0 to 11 in the order above (`NUMLU_BOOL` = 0, `NUMLU_INT8` = 1, `NUMLU_UINT8` = 2, `NUMLU_INT16` = 3, `NUMLU_UINT16` = 4, `NUMLU_INT32` = 5, `NUMLU_UINT32` = 6, `NUMLU_INT64` = 7, `NUMLU_FLOAT32` = 8, `NUMLU_FLOAT64` = 9, `NUMLU_COMPLEX64` = 10, `NUMLU_COMPLEX128` = 11; design #238); `src/binding/lnlcapi.c` checks them at compile time against the core; the flag `NUMLU_READONLY` = 1 (#266); the return codes take the numbers of the core's status codes (`NUMLU_OK` = 0, `NUMLU_EINVAL` = 1, `NUMLU_ENOMEM` = 2, design #239).

The structs of `numlu.h` (version 0.3, #266, #267, #268), fields in this order:

| Struct | Fields |
|---|---|
| `numlu_CAPI` | `int32_t major`, `int32_t minor`, `size_t size`, then the entries 1 to 9 |
| `numlu_Buffer` | declared only; the handle of `retain`, its content is not public |
| `numlu_Info` | `size_t size` (set by the caller), `void *data` (the element with index 1 in all axes), `int32_t dtype`, `int32_t ndim`, `const int64_t *shape`, `const int64_t *strides` (bytes), `uint32_t flags` |

Constants: `NUMLU_CAPI_MAJOR` = 0, `NUMLU_CAPI_MINOR` = 3, `NUMLU_CAPI_KEY` = `"numlu.capi.0"`. A bool element is one byte (0 is false, every other value true); a complex element is two `float` or `double`, the real part first.

## 19. After 1.0 (reserved names)

These names and options are planned for later; `rel-1.0` checks against sections 1–18 and 21 and this list.

| Area | Later | Log |
|---|---|---|
| Core | `logspace`, `roll`, `tile`, `repeat_`; `expm1`, `log1p`, `cbrt`, `gamma`, `lgamma`; float32/complex64 as computing types; string slices (`"2:5"`), counting from the end (a marker for the end, negative indices, bounds and axis numbers) and a default axis of the functions along one axis for two or more axes (all reserved as errors) | #75, #216, #217, design section 8 |
| `numlu.linalg` | `slogdet`, `expm`/`logm`/`sqrtm`, Schur/Hessenberg, band and sparse matrices, `kron`, `lu_factor`/`lu_solve`, `cho_factor`/`cho_solve`, `solve_triangular` (triangle through `{upper = true}` as for `cholesky`, #157); `solve(A, b, {rcond = true})`; `matmul` with a transposed view without a copy | #94, #113, #157, design section 10 |
| `numlu.lapack` | `gesv(A, B, {refine = true})` (mixed precision), further routines when needed | design section 10 |
| `numlu.stats` | `quantile(…, {method})` | #95 |
| `numlu.random` | MT19937, `poisson`, `binomial` | #75 |
| `numlu.io` | `.npz`, `io.h5read`/`io.h5write`, MAT v7.3, structs and cell arrays | #74, design section 11 |
| `numlu.signal` | filters, further convolution variants, `welch` (periodic windows internally) | design section 12, #136 |
| Module | the option `reproducible` of `numlu.config`: `numlu.config{reproducible = true}` (`mkl_cbwr_set`) | #96 |
| Candidates, not decided | descending `sort`, `round(A, digits)`, `unique` with counts, covariance of the `polyfit` coefficients; `unwrap` (phase after `angle`), `gradient` (derivative, also on a non-uniform grid), open axis in `reshape` | – |

---

## 20. Open points

All points are decided (✓ with log number); the table stays as a record. Where the decision deviates from the proposal or extends it, the row in the catalog above applies: O4 with checks as in MATLAB, O5 as `eye(m [, n])` without diagonal offset, O8 additionally with `rng:seed()`, O9 also for rank deficiency, O10 in V1 already, as `{sigma = s}`, O12 with `x` positional (`trapz(y [, x], …)`).

| No. | Question | Proposal | NumPy / MATLAB |
|---|---|---|---|
| O1 ✓ #122 | Names in `numlu.io` for `.npy`, CSV and writing raw binary | `io.load`/`io.save` (`.npy`), `io.loadtxt`/`io.savetxt` (CSV), `A:tofile(name, {byteorder})` to go with `io.fromfile` | NumPy: `np.load`/`np.save`, `np.loadtxt`/`np.savetxt`, `fromfile`/`tofile`; MATLAB: `readmatrix`/`writematrix` |
| O2 ✓ #123 | Returns of `lstsq` | `x, residuals, rank, s` as multiple returns as in NumPy | NumPy: the same four; MATLAB `A\b`: only `x` |
| O3 ✓ #124 | `split` | multiple returns (`local a, b, c = A:split(3)`; many parts as `{A:split(n)}`), like `lu`, `nonzero` | NumPy: list |
| O4 ✓ #125 | Weighted mean | `stats.average(A, w [, axis])` | NumPy: `np.average(a, weights=w)`; MATLAB: `mean(A, Weights=W)` since R2024a |
| O5 ✓ #126 | `eye(m, n)` | yes, `eye(n [, m])` | NumPy: `eye(N, M)`; MATLAB: `eye(m, n)` |
| O6 ✓ #127 | MATLAB class for Lua numbers in `savemat` | Lua integer and Lua float → `double` 1×1; int64 arrays stay `int64` | MATLAB default is `double` |
| O7 ✓ #128 | `rng:spawn()` versus `{stream = k}` | `spawn(n)` derives n new keys from (seed, stream, child number) through a hash function like NumPy's `SeedSequence`; `{stream = k}` uses the top counter word. Overlap is excluded only statistically, as in NumPy | NumPy: `SeedSequence.spawn` |
| O8 ✓ #129 | Source of the random seed | portability header: `BCryptGenRandom` on Windows, `getrandom` on Linux | NumPy: OS entropy |
| O9 ✓ #130 | `polyfit`: fewer points than coefficients (also after `{nan = "omit"}`) | `nil, errmsg` (`not enough points: 3 < 4`), because it depends on the data | NumPy: warning `RankWarning`, computes anyway |
| O10 ✓ #131 | `polyfit`: weights | after 1.0 (`{w = …}` as in NumPy) | NumPy: `w`; MATLAB: none |
| O11 ✓ #132 | `stack`: where the new axis is created | a new last axis: `stack({a, b})` of two 1-D signals of length n gives n×2 (every column one signal, fits the axis rule "time × channel"); with `axis` at another position | NumPy: a new first axis (2×n) |
| O12 ✓ #133, #134 | `trapz`/`cumtrapz`: form; length of `cumtrapz` | `trapz(y, {x, dx, axis})`; `cumtrapz` gives length n with a leading 0 as MATLAB `cumtrapz` | NumPy `trapezoid(y, x, dx, axis)`; SciPy `cumulative_trapezoid` gives n − 1, with `initial=0` n |
| O13 ✓ #135 | `integers(lo, hi)`: upper bound | inclusive, as everywhere in numlu (`seq`, slices), as Lua's `math.random(m, n)` and MATLAB `randi` | NumPy: `hi` excluded |
| O14 ✓ #136 | Window functions: symmetric or periodic | symmetric by default (as NumPy and MATLAB), `{sym = false}` periodic for spectral analysis | NumPy: symmetric; SciPy: `sym=True`; MATLAB: `'symmetric'` |

---

## 21. Function × dtype class (draft)

Result type per function and class of the input dtype, following the basic rule in design section 7; input of the kernel generator (`gen-math`). Drafted before phase 2 so that the review rounds check the table too (#170). Entries without (P) follow from the design and the catalog and are therefore decided; entries with (P) are a proposal, because neither the design nor the catalog settles the case. The rows of the elementwise functions are built as they stand here, the entries with (P) included (`gen-math`, #270): the generator writes them into the tables `nl_kernUnaryResult` and `nl_kernBinaryResult`, and `test_core_math` compares these with the rows below. `conj`, `real`, `imag`, `equal`, `allclose` and `isclose` have no row there: they are views, copies, the kernel `nl_kernConj` or comparisons of their own (#242).

How to read: columns bool, int64, float64, complex128 and storage types (int8 … uint32, until after 1.0 also float32 and complex64). Entries: `=` the same dtype as the input; `I` int64; `F` float64; `Z` complex128 (letter as in LAPACK; `C` in sections 1–17 means copy); `B` bool; "index" 1-based indices (Lua integer or int64 array); `–` is an `error()` (for storage types with a hint to `astype`, for ordering functions on complex arrays with a hint to `abs`/`real`). Two array operands are first brought to one dtype by the promotion table (design section 7), Lua scalars weakly by kind; then the column of that dtype applies. Storage types as value operand never meet an array of another dtype, except in `astype`; index arrays and masks do not count as value operands (#179). Where the column complex128 has `–`, this applies to complex64 too (ordering functions, `savetxt` and others); the entry of the column storage types then applies only to the real ones.

**Elementwise (section 5)**

| Function | bool | int64 | float64 | complex128 | Storage types |
|---|---|---|---|---|---|
| `add`, `sub`, `mul` (`+ - *`) | I | I | F | Z | – |
| `neg` (unary `-`) | I | I | F | Z | – |
| `abs` | I | I | F | F | – |
| `div`, `pow` (`/ ^`) | F | F | F | Z | – |
| `floordiv`, `mod` (`// %`) | I | I | F | – (P, as in NumPy) | – |
| `sqrt`, `exp`, `log`, `log10`, `log2`, trigonometric, hyperbolic functions | F | F | F | Z | – |
| `erf`, `erfc` | F | F | F | – (P; VML has no complex error function) | – |
| `hypot(A, B)`, `atan2(Y, X)` | F | F | F | – | – |
| `floor`, `ceil`, `round`, `rint`, `trunc` | I | I | F | – (P) | – |
| `sign` | I | I | F | Z, z divided by its absolute value, 0 for 0 (P, as in NumPy 2 and MATLAB) | – |
| `clip`, `minimum`, `maximum` | I | I | F | – | – |
| `conj` | = (P) | = (P) | = (P) | Z | – |
| `angle` | F | F | F | F | – |
| `real` (view) | = | = | = | F | = or complex64 → float32 |
| `imag` (view) | – | – | – | F | complex64 → float32, otherwise – |
| `logical_and`, `logical_or`, `logical_xor`, `logical_not` (`& \| ~`) | B | – | – | – | – |
| `isnan`, `isinf`, `isfinite` | B | B | B | B | B (constant for integer types, #182) |
| `eq`, `ne` | B | B | B | B | B (exact against a Lua scalar, float32/complex64 against the rounded scalar; arrays only of the same dtype) |
| `lt`, `le`, `gt`, `ge` | B | B | B | – | B, only against a Lua scalar (exact or against the rounded scalar); between two arrays – |
| `where(M, X, Y)` (`M` always bool) | promotion of `X`, `Y` | promotion | promotion | promotion | only with the same dtype of `X` and `Y` |
| `equal`, `allclose`, `isclose` | Boolean or B | Boolean or B | Boolean or B | Boolean or B | `equal`, `allclose`: Boolean; `isclose` B; arrays only of the same dtype (#179) |

**Reductions (section 7), sorting and selection (section 8)**

| Function | bool | int64 | float64 | complex128 | Storage types |
|---|---|---|---|---|---|
| `sum`, `prod`, `cumsum`, `cumprod` | I | I | F | Z | – |
| `mean` | F | F | F | Z | – |
| `var`, `std` | F | F | F | F | – |
| `min`, `max` | = (P; the reduction only selects, as for the storage types, unlike the elementwise `minimum`/`maximum` with I after #93) | = | = | – | = |
| `minloc`, `maxloc` | index | index | index | – | index |
| `all`, `any` | B | – | – | – | – |
| `count` | I | I | I | I | I |
| `sort`, `unique` | = | = | = | – | = (pure reordering) |
| `argsort` | index | index | index | – | index |
| `searchsorted` | index | index | index | – | index (arrays only of the same dtype) |
| `diff` | I (as bool − bool) | I | F | Z | – |
| `take`, `put`, `pack`, `copy`, views, `concat`, `stack`, `split`, `flip`, `transpose`, `adjoint`, `triu`, `tril`, `diag` … | = | = | = | = | = |
| `nonzero` | index | index | index | index | index |
| `rng:choice(A)`, `rng:permutation(A)` | = | = | = | = | = |

**Subject modules**

| Function | bool | int64 | float64 | complex128 | Storage types |
|---|---|---|---|---|---|
| `numlu.linalg` (products, solvers, factorizations, `det`) | F | F | F | Z; real remain `s` from `svd` and `lstsq`, `res` from `lstsq`, the rank (I) | – |
| `norm`, `cond` | F | F | F | F | – |
| `rank` | I | I | I | I | – |
| `eig` | Z | Z | Z | Z | – |
| `eigh` | `w` F, `V` F | `w` F, `V` F | `w` F, `V` F | `w` F, `V` Z | – |
| `numlu.blas`, `numlu.lapack`; `dot`, `ger`, `syevd` and `orgqr` F only, `dotu`, `dotc`, `geru`, `gerc`, `heevd` and `ungqr` Z only | – | – | F | Z | – |
| `trapz`, `cumtrapz` | F | F | F | Z (P) | – |
| `interp` (`x`, `xp`; `fp`) | F; F | F; F | F; F | –; Z (P) | – |
| `polyfit` | F | F | F | – (P) | – |
| `polyval` | F | F | F | Z (P) | – |
| `stats.median`, `stats.quantile` | F (P) | F | F | – | – |
| `stats.histogram` | – (P) | `counts` I, `edges` F | `counts` I, `edges` F | – | – |
| `stats.cov`, `stats.corrcoef`, `stats.average` | F | F | F | Z | – |
| `stats.skewness`, `stats.kurtosis` | F | F | F | – (P) | – |
| `fft.fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn` | Z | Z | Z | Z | – |
| `fft.rfft` | Z | Z | Z | – | – |
| `fft.irfft` | F | F | F | F | – |
| `fft.fftshift`, `ifftshift` | = | = | = | = | = |
| `signal.convolve` | F (P) | F (P, as the products in `numlu.linalg`; NumPy stays int) | F | Z | – |
| `io.save`, `io.savemat`, `A:tofile`, `A:tobytes` | yes | yes | yes | yes | yes |
| `io.savetxt` | – (P) | numbers as text | numbers as text | – | numbers as text (P) |
