# Run times of numlu

Results of `bench.lua` (numlu) and `bench.py` (the same operations with NumPy), tasks `bench-basic` and `bench-linalg`, design #286 and #302. The times show where numlu is fast and where a closer look pays; they are no test, and no promise (design section 16).

## How to measure

With the interpreter of the install prefix, where numlu and lanes are installed:

```
lua validation/bench/bench.lua
```

prints a Markdown table in about half a minute. An argument selects the operations whose name contains it, for example `sum(A, 2)`, or `linalg.` for the linear algebra alone. On the Linux test stand NumPy is compared on the same machine:

```
. <root>/env.sh
lua validation/bench/bench.lua > numlu.txt
python validation/bench/bench.py numlu.txt
```

- The data are the same: the fractional parts of the multiples of the golden ratio, computed by the same formula on both sides, all matrices in column order. `bench.py` compares a number from every result with that of numlu and stops if one differs by more than rounding.
- Every time is that of one call, the best of five rounds; a round repeats the call for 50 ms, so the resolution of the clock does not matter.
- Results are released with `free()` after each call, so the next one can get memory that was used before (on Windows with large arrays only since `mem-keep`, see below). The rows "temporaries" leave that to the garbage collector, as most scripts do.
- Both libraries use one thread; `bench.py` sets `OPENBLAS_NUM_THREADS=1` for it unless the variable is set. The rows with lanes give the time until the last lane has read all elements; Python uses threads there, which share its global lock.
- Compare the times of one table only. On the virtual machine of the test stand they change by up to 40 % from run to run, so a ratio between 0.7 and 1.4 says nothing.

## Linux test stand

2027-01-01, virtual machine, Intel Xeon 2.10 GHz with 2 MB of second-level cache per core, gcc 13.3, MKL 2026.1, Lua 5.5, NumPy 2.5.5, Python 3.13.18. In the last column a number below 1 means that numlu is faster.

| operation | elements | numlu | NumPy | numlu, ns/element | NumPy, ns/element | numlu / NumPy |
|---|---|---|---|---|---|---|
| read A[k] | 100000 | 6.39 ms | 9.44 ms | 63.95 | 94.40 | 0.68 |
| read A(i, j) | 100000 | 8.00 ms | 11.95 ms | 79.99 | 119.53 | 0.67 |
| write A[k] = v | 100000 | 7.04 ms | 9.43 ms | 70.38 | 94.26 | 0.75 |
| read A[k] in one lane | 100000 | 6.32 ms | 10.50 ms | 63.15 | 105.03 | 0.60 |
| read A[k] in each of two lanes | 100000 | 7.33 ms | 22.95 ms | 73.31 | 229.46 | 0.32 |
| a + b, 10 elements | 10 | 1.22 µs | 0.55 µs | 121.60 | 54.87 | 2.22 |
| A + B | 1000000 | 1.04 ms | 1.09 ms | 1.04 | 1.09 | 0.95 |
| temporaries: (a + b) * c - a / 2, 10000 elements | 10000 | 59.99 µs | 28.55 µs | 6.00 | 2.85 | 2.10 |
| the same with {out = r}, 10000 elements | 10000 | 19.47 µs | 23.58 µs | 1.95 | 2.36 | 0.83 |
| temporaries: (A + B) * C - A / 2 | 1000000 | 8.28 ms | 8.01 ms | 8.28 | 8.01 | 1.03 |
| temporaries: the same beside 200000 Lua tables | 1000000 | 10.91 ms | 7.89 ms | 10.91 | 7.89 | 1.38 |
| the same with {out = R} | 1000000 | 4.89 ms | 5.05 ms | 4.89 | 5.05 | 0.97 |
| exp(A) | 1000000 | 803.33 µs | 1.17 ms | 0.80 | 1.17 | 0.69 |
| std(A) | 1000000 | 1.44 ms | 2.56 ms | 1.44 | 2.56 | 0.56 |
| x:pack(x:gt(0.5)) | 1000000 | 2.41 ms | 4.67 ms | 2.41 | 4.67 | 0.52 |
| sort(x) | 1000000 | 58.00 ms | 11.17 ms | 58.00 | 11.17 | 5.19 |
| sort(k), int16 | 1000000 | 37.52 ms | 4.27 ms | 37.52 | 4.27 | 8.79 |
| slice A(":", j) | 1 | 0.57 µs | 0.23 µs | 567.00 | 229.28 | 2.47 |
| sum of each A(":", j) in a loop | 1000000 | 1.49 ms | 1.73 ms | 1.49 | 1.73 | 0.86 |
| copy of every second element | 500000 | 543.10 µs | 583.92 µs | 1.09 | 1.17 | 0.93 |
| block assigned to a block | 250000 | 231.18 µs | 235.66 µs | 0.92 | 0.94 | 0.98 |
| sum(A), 1000 x 100 | 100000 | 31.67 µs | 37.19 µs | 0.32 | 0.37 | 0.85 |
| sum(A, 1), 1000 x 100 | 100000 | 28.06 µs | 38.02 µs | 0.28 | 0.38 | 0.74 |
| sum(A, 2), 1000 x 100 | 100000 | 33.92 µs | 32.99 µs | 0.34 | 0.33 | 1.03 |
| sum(A), 1000 x 1000 | 1000000 | 487.88 µs | 582.37 µs | 0.49 | 0.58 | 0.84 |
| sum(A, 1), 1000 x 1000 | 1000000 | 483.15 µs | 633.87 µs | 0.48 | 0.63 | 0.76 |
| sum(A, 2), 1000 x 1000 | 1000000 | 721.67 µs | 490.49 µs | 0.72 | 0.49 | 1.47 |
| sum(A), 1000 x 2500 | 2500000 | 1.41 ms | 1.30 ms | 0.57 | 0.52 | 1.09 |
| sum(A, 1), 1000 x 2500 | 2500000 | 1.14 ms | 1.67 ms | 0.46 | 0.67 | 0.68 |
| sum(A, 2), 1000 x 2500 | 2500000 | 2.00 ms | 1.23 ms | 0.80 | 0.49 | 1.62 |
| sum(A), 1000 x 10000 | 10000000 | 8.59 ms | 6.37 ms | 0.86 | 0.64 | 1.35 |
| sum(A, 1), 1000 x 10000 | 10000000 | 7.83 ms | 7.90 ms | 0.78 | 0.79 | 0.99 |
| sum(A, 2), 1000 x 10000 | 10000000 | 16.19 ms | 6.98 ms | 1.62 | 0.70 | 2.32 |
| sum(A), 128 x 78125 | 10000000 | 11.55 ms | 6.43 ms | 1.16 | 0.64 | 1.80 |
| sum(A, 1), 128 x 78125 | 10000000 | 11.98 ms | 9.63 ms | 1.20 | 0.96 | 1.24 |
| sum(A, 2), 128 x 78125 | 10000000 | 10.75 ms | 9.85 ms | 1.08 | 0.98 | 1.09 |
| sum(A), 256 x 39062 | 9999872 | 11.17 ms | 6.36 ms | 1.12 | 0.64 | 1.75 |
| sum(A, 1), 256 x 39062 | 9999872 | 12.32 ms | 9.28 ms | 1.23 | 0.93 | 1.33 |
| sum(A, 2), 256 x 39062 | 9999872 | 16.84 ms | 8.29 ms | 1.68 | 0.83 | 2.03 |
| sum(A), 10000 x 1000 | 10000000 | 9.03 ms | 6.37 ms | 0.90 | 0.64 | 1.42 |
| sum(A, 1), 10000 x 1000 | 10000000 | 9.64 ms | 7.13 ms | 0.96 | 0.71 | 1.35 |
| sum(A, 2), 10000 x 1000 | 10000000 | 11.98 ms | 5.85 ms | 1.20 | 0.58 | 2.05 |

## Windows

2027-01-01, Intel64 Family 6 Model 158 Stepping 10, icx, MKL 2026.1, Lua 5.5, numlu with kept blocks (task `mem-keep`, design #288). There is no Python on this machine, so the table has numlu's times only; they are not compared with those above. The median is that of the five rounds, divided by the best one. All 42 numbers from the results are those of Linux.

| operation | elements | time | ns/element | median |
|---|---|---|---|---|
| read A[k] | 100000 | 11.684 ms | 116.836 | 1.00 |
| read A(i, j) | 100000 | 14.789 ms | 147.893 | 1.01 |
| write A[k] = v | 100000 | 10.863 ms | 108.633 | 1.06 |
| read A[k] in one lane | 100000 | 10.560 ms | 105.596 | 1.01 |
| read A[k] in each of two lanes | 100000 | 10.466 ms | 104.656 | 1.05 |
| a + b, 10 elements | 10 | 1.548 µs | 154.783 | 1.04 |
| A + B | 1000000 | 1.095 ms | 1.095 | 1.05 |
| temporaries: (a + b) * c - a / 2, 10000 elements | 10000 | 38.658 µs | 3.866 | 1.00 |
| the same with {out = r}, 10000 elements | 10000 | 23.785 µs | 2.378 | 1.03 |
| temporaries: (A + B) * C - A / 2 | 1000000 | 6.214 ms | 6.214 | 1.06 |
| temporaries: the same beside 200000 Lua tables | 1000000 | 10.057 ms | 10.057 | 1.35 |
| the same with {out = R} | 1000000 | 4.381 ms | 4.381 | 1.01 |
| exp(A) | 1000000 | 1.220 ms | 1.220 | 1.03 |
| std(A) | 1000000 | 852.863 µs | 0.853 | 1.02 |
| x:pack(x:gt(0.5)) | 1000000 | 1.598 ms | 1.598 | 1.07 |
| sort(x) | 1000000 | 32.113 ms | 32.113 | 1.02 |
| sort(k), int16 | 1000000 | 29.103 ms | 29.103 | 1.01 |
| slice A(":", j) | 1 | 0.783 µs | 783.152 | 1.01 |
| sum of each A(":", j) in a loop | 1000000 | 1.543 ms | 1.543 | 1.05 |
| copy of every second element | 500000 | 712.852 µs | 1.426 | 1.04 |
| block assigned to a block | 250000 | 117.422 µs | 0.470 | 1.20 |
| sum(A), 1000 x 100 | 100000 | 30.828 µs | 0.308 | 1.01 |
| sum(A, 1), 1000 x 100 | 100000 | 24.341 µs | 0.243 | 1.05 |
| sum(A, 2), 1000 x 100 | 100000 | 21.985 µs | 0.220 | 1.09 |
| sum(A), 1000 x 1000 | 1000000 | 473.935 µs | 0.474 | 1.09 |
| sum(A, 1), 1000 x 1000 | 1000000 | 381.455 µs | 0.381 | 1.21 |
| sum(A, 2), 1000 x 1000 | 1000000 | 457.393 µs | 0.457 | 1.05 |
| sum(A), 1000 x 2500 | 2500000 | 1.877 ms | 0.751 | 1.01 |
| sum(A, 1), 1000 x 2500 | 2500000 | 1.575 ms | 0.630 | 1.05 |
| sum(A, 2), 1000 x 2500 | 2500000 | 2.718 ms | 1.087 | 1.02 |
| sum(A), 1000 x 10000 | 10000000 | 9.339 ms | 0.934 | 1.00 |
| sum(A, 1), 1000 x 10000 | 10000000 | 8.307 ms | 0.831 | 1.03 |
| sum(A, 2), 1000 x 10000 | 10000000 | 18.052 ms | 1.805 | 1.11 |
| sum(A), 128 x 78125 | 10000000 | 9.024 ms | 0.902 | 1.01 |
| sum(A, 1), 128 x 78125 | 10000000 | 7.275 ms | 0.728 | 1.02 |
| sum(A, 2), 128 x 78125 | 10000000 | 7.221 ms | 0.722 | 1.00 |
| sum(A), 256 x 39062 | 9999872 | 9.077 ms | 0.908 | 1.01 |
| sum(A, 1), 256 x 39062 | 9999872 | 8.411 ms | 0.841 | 1.02 |
| sum(A, 2), 256 x 39062 | 9999872 | 14.144 ms | 1.414 | 1.02 |
| sum(A), 10000 x 1000 | 10000000 | 9.207 ms | 0.921 | 1.01 |
| sum(A, 1), 10000 x 1000 | 10000000 | 8.509 ms | 0.851 | 1.01 |
| sum(A, 2), 10000 x 1000 | 10000000 | 8.856 ms | 0.886 | 1.01 |

## Linear algebra

Task `bench-linalg`, design #302. `A` and `B` are n × n matrices of float64, `b` is a vector; `svd` and `eig` compute the vectors too. numlu calls MKL 2026.1, NumPy 2.5.5 the OpenBLAS that comes with it.

The matrices are not those of the other rows: with them every column is a shifted copy of the first one, so they are singular. Here the multiples of the golden ratio are those of the square numbers. That gives condition numbers of about 600, 1600 and 130,000 for n = 10, 100 and 1000; from n = 100 on most eigenvalues are complex, as in most matrices without symmetry. The numbers that `bench.py` compares do not depend on what LAPACK leaves open: the sum of the singular values, and the sums of the magnitudes of the solution and of the eigenvalues. For `solve` and `eig` it allows a relative difference of 1e-9, because the condition of the problem enlarges the rounding errors.

### Linux test stand

2027-01-02, virtual machine, Intel Xeon 2.30 GHz with AVX-512, gcc 13.3, one thread. Each time is the best of three runs of the scripts; the last column has the smallest and the largest ratio of the three.

| operation | numlu | NumPy | numlu / NumPy | in the three runs |
|---|---|---|---|---|
| linalg.matmul(A, B), 10 x 10 | 0.67 µs | 0.73 µs | 0.92 | 0.91 to 0.92 |
| linalg.solve(A, b), 10 x 10 | 1.63 µs | 3.84 µs | 0.42 | 0.43 |
| linalg.svd(A), 10 x 10 | 13.60 µs | 16.90 µs | 0.80 | 0.78 to 1.10 |
| linalg.eig(A), 10 x 10 | 11.07 µs | 20.67 µs | 0.54 | 0.36 to 0.76 |
| linalg.matmul(A, B), 100 x 100 | 26.12 µs | 28.93 µs | 0.90 | 0.57 to 1.29 |
| linalg.solve(A, b), 100 x 100 | 40.20 µs | 51.81 µs | 0.78 | 0.53 to 0.78 |
| linalg.svd(A), 100 x 100 | 950.71 µs | 1.06 ms | 0.90 | 0.65 to 0.91 |
| linalg.eig(A), 100 x 100 | 2.94 ms | 4.01 ms | 0.73 | 0.68 to 0.74 |
| linalg.matmul(A, B), 1000 x 1000 | 23.22 ms | 26.52 ms | 0.88 | 0.86 to 1.14 |
| linalg.solve(A, b), 1000 x 1000 | 13.61 ms | 17.00 ms | 0.80 | 0.68 to 1.16 |
| linalg.svd(A), 1000 x 1000 | 366.44 ms | 415.40 ms | 0.88 | 0.88 to 1.19 |
| linalg.eig(A), 1000 x 1000 | 586.36 ms | 696.71 ms | 0.84 | 0.84 to 0.86 |

- **With one thread numlu is as fast as NumPy or faster.** `eig` and the smaller systems of `solve` are clearly faster in all three runs; the other differences are within the noise of this machine.
- **numlu adds next to nothing to MKL.** With n = 1000 `matmul` takes the time of `numlu.blas.gemm`, and `solve`, which copies its arguments and looks for NaN and infinity, takes 13.7 ms against 13.3 ms for two copies and `numlu.lapack.gesv`. With n = 10 `matmul` takes 0.65 µs, of which 0.13 µs are the new array and the checks that `gemm` with a given result does not need.
- **With several threads NumPy is faster on large matrices.** NumPy uses all processors unless it is told otherwise; numlu uses one, because MKL has no static library with threads for Windows (design section 2, #111). With four threads on the four processors of this machine NumPy needs for n = 1000: `matmul` 7.15 ms (numlu takes 3.2 times as long), `solve` 7.81 ms (1.7), `svd` 238 ms (1.5), `eig` 528 ms (1.1). In numlu several problems can be computed at the same time in lanes; a single one gets no faster.

### Windows

2027-01-02, the machine of the Windows table above (Intel64 Family 6 Model 158 Stepping 10), icx, MKL 2026.1, one thread. Each time is the best of three runs, which differ by at most 4 %. There is no NumPy on this machine, and the times are not compared with those of the test stand.

| operation | time |
|---|---|
| linalg.matmul(A, B), 10 x 10 | 1.39 µs |
| linalg.solve(A, b), 10 x 10 | 2.27 µs |
| linalg.svd(A), 10 x 10 | 19.34 µs |
| linalg.eig(A), 10 x 10 | 12.12 µs |
| linalg.matmul(A, B), 100 x 100 | 42.93 µs |
| linalg.solve(A, b), 100 x 100 | 47.13 µs |
| linalg.svd(A), 100 x 100 | 965.76 µs |
| linalg.eig(A), 100 x 100 | 3.05 ms |
| linalg.matmul(A, B), 1000 x 1000 | 33.05 ms |
| linalg.solve(A, b), 1000 x 1000 | 15.95 ms |
| linalg.svd(A), 1000 x 1000 | 368.70 ms |
| linalg.eig(A), 1000 x 1000 | 652.49 ms |

Ten of the twelve numbers from the results are those of Linux in all 15 digits. Those of `solve` with n = 100 and 1000 differ by about 1e-14, which is rounding: MKL takes other code paths on another processor.

## What the times say

**Single elements.** One `A[k]` costs 60 to 80 ns on the test stand, about two thirds of NumPy's time, and 105 to 150 ns on the Windows machine. On both, two lanes read the same array at nearly the speed of one: the access takes no reference to the buffer (design #164), so the lanes do not wait for each other.

**Whole arrays.** On the test stand, with 10⁶ elements numlu is as fast as NumPy or faster, except for sorting. A call costs about 1 µs, twice as much as in NumPy, which counts only for arrays of a few hundred elements or fewer.

**Short-lived arrays.** The expression `(a + b) * c - a / 2` with 10,000 elements takes twice NumPy's time, with `{out = r}` it takes a third of that. NumPy gives the memory of a temporary array back at once and uses it again while it is still in the cache. In numlu it waits for the next garbage collection, which comes after 64 MB, so nearly every result goes to memory that is no longer in the cache. Measured once with other settings of `numlu.gcoptions` and a small Lua heap: 8.3 ns per element with the default threshold of 64 MB, 4.1 ns with 4 MB. A lower threshold costs more collections, which are expensive beside many Lua values (the row with 200,000 tables), so the default is a compromise (design #212).

On Windows the difference was far larger before numlu kept released blocks: 227 µs with temporary arrays and 26 µs with `{out = r}`, nine times as long. The cause is memory that goes back to the system when it is released and has to be mapped and cleared again page by page for the next array (`bench-memory`, `memory.md`, design #287). Since the task `mem-keep` numlu keeps released blocks up to 64 MB (design #288). The rows that changed by more than a quarter, on the same machine and day; all others changed by less than 20 %:

| operation | before | with kept blocks | factor |
|---|---|---|---|
| A + B, 10⁶ elements | 3.40 ms | 1.10 ms | 3.1 |
| temporaries: (a + b) * c - a / 2, 10000 elements | 227 µs | 38.7 µs | 5.9 |
| temporaries: (A + B) * C - A / 2, 10⁶ elements | 13.8 ms | 6.2 ms | 2.2 |
| temporaries: the same beside 200000 Lua tables | 19.1 ms | 10.1 ms | 1.9 |
| exp(A), 10⁶ elements | 2.47 ms | 1.22 ms | 2.0 |
| x:pack(x:gt(0.5)), 10⁶ elements | 2.91 ms | 1.60 ms | 1.8 |
| copy of every second element, 500000 elements | 1.76 ms | 0.71 ms | 2.5 |

The expression with temporary arrays now takes 1.6 times as long as with `{out = r}` with 10,000 elements and 1.4 times with 10⁶. On the test stand kept blocks change little, because glibc keeps them as well: the expression with 10,000 elements still takes about 50 µs, with 10⁶ elements 8.6 to 11.8 ms in the place of 11.9 (six runs in turn with both versions on the same day). The table of the test stand above is from before `mem-keep`.

**Sorting.** NumPy's default sort is not stable and uses AVX-512 instructions here, and it has a radix sort for int16. numlu's merge sort is stable and takes 5 to 9 times as long (design #283). A counting or radix sort for the dtypes of 8 and 16 bits remains a possible gain.

**Sum along the rows, `A:sum(2)`.** Until the task `red-strip` it took for a matrix with many columns about twice the time of `A:sum(1)` once the matrix no longer fits into the cache: on Windows between 8 and 20 MB, on the test stand from the second-level cache on. numlu read at most 128 rows at once (design #277): the first 128 rows of all columns, then the next 128. So it jumped from column to column and passed over the matrix several times. What was measured then:

- With exactly 128 rows, one pass in the order of the memory, both sums take the same time, also with 80 MB. With 256 rows, two passes, the sum along the rows takes 1.7 times as long on Windows and 1.4 times on the test stand.
- A matrix of 1000 × 100, which fits into the cache, shows nothing of it on Windows and little on the test stand. Neither does 10000 × 1000 with its 80 MB: one pass over only 1000 columns touches 1 MB, which stays in the cache until the next pass goes on beside it.
- Larger memory pages (2 MB in the place of 4 KB, `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`) do not remove the difference on the test stand. So the size of the pages is not the main cause there; the repeated passes with their jumps are. Whether the pages add something on Windows cannot be told from these times; a pass over 1000 × 10000 touches 10,000 of them. A wider strip would help against both.
- A trial build on the test stand with 512 rows at once took 1.9 ns per element in the place of 2.8 for 1000 × 10000 and 1.1 in the place of 2.6 for 512 × 19531; the other sums kept their times. With 2048 rows at once the sum of a whole small array took four times as long, so the number cannot simply be raised.

Since `red-strip` numlu reads up to 1024 rows at once in a matrix of more than 1 MB, and still 128 in a smaller one (design #289). The same rows on the test stand before and after, both measured in turn on the same machine and day (Intel Xeon 2.10 GHz, another and faster virtual machine than that of the table above; best of three runs, ns per element):

| operation | 128 rows | up to 1024 rows | factor | `A:sum(1)` after |
|---|---|---|---|---|
| sum(A, 2), 1000 x 100 | 0.221 | 0.175 | 1.3 | 0.164 |
| sum(A, 2), 1000 x 1000 | 0.356 | 0.270 | 1.3 | 0.250 |
| sum(A, 2), 1000 x 2500 | 0.406 | 0.286 | 1.4 | 0.251 |
| sum(A, 2), 1000 x 10000 | 0.423 | 0.286 | 1.5 | 0.245 |
| sum(A, 2), 128 x 78125 | 0.249 | 0.247 | 1.0 | 0.230 |
| sum(A, 2), 256 x 39062 | 0.349 | 0.249 | 1.4 | 0.247 |
| sum(A, 2), 10000 x 1000 | 0.362 | 0.312 | 1.2 | 0.290 |

On the test stand the times of `sum(A)` and `sum(A, 1)` stayed within the noise. So does, in a C program that calls only the walk, the one of 1000 x 100, which keeps its strips of 128 rows; its gain above is not explained.

On the Windows machine (the values before are those of the table above, ns per element; the 21 numbers from the results are those of Linux):

| operation | 128 rows | up to 1024 rows | factor | `A:sum(1)` after |
|---|---|---|---|---|
| sum(A, 2), 1000 x 100 | 0.220 | 0.218 | 1.0 | 0.259 |
| sum(A, 2), 1000 x 1000 | 0.457 | 0.336 | 1.4 | 0.393 |
| sum(A, 2), 1000 x 2500 | 1.087 | 0.572 | 1.9 | 0.678 |
| sum(A, 2), 1000 x 10000 | 1.805 | 0.782 | 2.3 | 0.872 |
| sum(A, 2), 128 x 78125 | 0.722 | 0.728 | 1.0 | 0.711 |
| sum(A, 2), 256 x 39062 | 1.414 | 0.738 | 1.9 | 0.890 |
| sum(A, 2), 10000 x 1000 | 0.886 | 0.921 | 1.0 | 0.884 |

There the sum along the rows now takes about as long as the one down the columns for every shape, or less. The two large tables above are from before `red-strip`.
