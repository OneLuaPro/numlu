# Run times of numlu

Results of `bench.lua` (numlu) and `bench.py` (the same operations with NumPy), task `bench-basic`, design #286. The times show where numlu is fast and where a closer look pays; they are no test, and no promise (design section 16).

## How to measure

With the interpreter of the install prefix, where numlu and lanes are installed:

```
lua validation/bench/bench.lua
```

prints a Markdown table in about 15 seconds. An argument selects the operations whose name contains it, for example `sum(A, 2)`. On the Linux test stand NumPy is compared on the same machine:

```
. <root>/env.sh
lua validation/bench/bench.lua > numlu.txt
python validation/bench/bench.py numlu.txt
```

- The data are the same: the fractional parts of the multiples of the golden ratio, computed by the same formula on both sides, all matrices in column order. `bench.py` compares a number from every result with that of numlu and stops if one differs by more than rounding.
- Every time is that of one call, the best of five rounds; a round repeats the call for 50 ms, so the resolution of the clock does not matter.
- Results are released with `free()` after each call, so the next one can get memory that was used before (on Windows that seems not to hold for large arrays, see below). The rows "temporaries" leave that to the garbage collector, as most scripts do.
- Both libraries use one thread. The rows with lanes give the time until the last lane has read all elements; Python uses threads there, which share its global lock.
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

2027-01-01, Intel64 Family 6 Model 158 Stepping 10, icx, MKL 2026.1, Lua 5.5. There is no Python on this machine, so the table has numlu's times only; they are not compared with those above. The median is that of the five rounds, divided by the best one. All 42 numbers from the results are those of Linux.

| operation | elements | time | ns/element | median |
|---|---|---|---|---|
| read A[k] | 100000 | 12.333 ms | 123.326 | 1.02 |
| read A(i, j) | 100000 | 14.283 ms | 142.831 | 1.02 |
| write A[k] = v | 100000 | 11.031 ms | 110.306 | 1.02 |
| read A[k] in one lane | 100000 | 11.075 ms | 110.749 | 1.02 |
| read A[k] in each of two lanes | 100000 | 11.343 ms | 113.432 | 1.11 |
| a + b, 10 elements | 10 | 1.680 µs | 167.999 | 1.04 |
| A + B | 1000000 | 3.396 ms | 3.396 | 1.04 |
| temporaries: (a + b) * c - a / 2, 10000 elements | 10000 | 227.349 µs | 22.735 | 1.07 |
| the same with {out = r}, 10000 elements | 10000 | 25.734 µs | 2.573 | 1.09 |
| temporaries: (A + B) * C - A / 2 | 1000000 | 13.810 ms | 13.810 | 1.11 |
| temporaries: the same beside 200000 Lua tables | 1000000 | 19.140 ms | 19.140 | 1.06 |
| the same with {out = R} | 1000000 | 4.322 ms | 4.322 | 1.02 |
| exp(A) | 1000000 | 2.465 ms | 2.465 | 1.07 |
| std(A) | 1000000 | 885.891 µs | 0.886 | 1.11 |
| x:pack(x:gt(0.5)) | 1000000 | 2.912 ms | 2.912 | 1.05 |
| sort(x) | 1000000 | 35.840 ms | 35.840 | 1.01 |
| sort(k), int16 | 1000000 | 30.353 ms | 30.353 | 1.03 |
| slice A(":", j) | 1 | 0.820 µs | 819.775 | 1.04 |
| sum of each A(":", j) in a loop | 1000000 | 1.673 ms | 1.673 | 1.02 |
| copy of every second element | 500000 | 1.759 ms | 3.519 | 1.05 |
| block assigned to a block | 250000 | 115.847 µs | 0.463 | 1.03 |
| sum(A), 1000 x 100 | 100000 | 30.451 µs | 0.305 | 1.01 |
| sum(A, 1), 1000 x 100 | 100000 | 23.994 µs | 0.240 | 1.01 |
| sum(A, 2), 1000 x 100 | 100000 | 22.025 µs | 0.220 | 1.04 |
| sum(A), 1000 x 1000 | 1000000 | 398.134 µs | 0.398 | 1.05 |
| sum(A, 1), 1000 x 1000 | 1000000 | 366.101 µs | 0.366 | 1.05 |
| sum(A, 2), 1000 x 1000 | 1000000 | 402.588 µs | 0.403 | 1.03 |
| sum(A), 1000 x 2500 | 2500000 | 1.878 ms | 0.751 | 1.01 |
| sum(A, 1), 1000 x 2500 | 2500000 | 1.583 ms | 0.633 | 1.01 |
| sum(A, 2), 1000 x 2500 | 2500000 | 2.794 ms | 1.118 | 1.01 |
| sum(A), 1000 x 10000 | 10000000 | 9.010 ms | 0.901 | 1.01 |
| sum(A, 1), 1000 x 10000 | 10000000 | 8.289 ms | 0.829 | 1.02 |
| sum(A, 2), 1000 x 10000 | 10000000 | 18.463 ms | 1.846 | 1.07 |
| sum(A), 128 x 78125 | 10000000 | 9.134 ms | 0.913 | 1.01 |
| sum(A, 1), 128 x 78125 | 10000000 | 7.028 ms | 0.703 | 1.01 |
| sum(A, 2), 128 x 78125 | 10000000 | 6.786 ms | 0.679 | 1.03 |
| sum(A), 256 x 39062 | 9999872 | 9.102 ms | 0.910 | 1.02 |
| sum(A, 1), 256 x 39062 | 9999872 | 8.008 ms | 0.801 | 1.03 |
| sum(A, 2), 256 x 39062 | 9999872 | 13.455 ms | 1.346 | 1.01 |
| sum(A), 10000 x 1000 | 10000000 | 9.095 ms | 0.909 | 1.00 |
| sum(A, 1), 10000 x 1000 | 10000000 | 8.442 ms | 0.844 | 1.02 |
| sum(A, 2), 10000 x 1000 | 10000000 | 8.290 ms | 0.829 | 1.01 |

## What the times say

**Single elements.** One `A[k]` costs 60 to 80 ns on the test stand, about two thirds of NumPy's time, and 110 to 140 ns on the Windows machine. On both, two lanes read the same array at nearly the speed of one: the access takes no reference to the buffer (design #164), so the lanes do not wait for each other.

**Whole arrays.** On the test stand, with 10⁶ elements numlu is as fast as NumPy or faster, except for sorting. A call costs about 1 µs, twice as much as in NumPy, which counts only for arrays of a few hundred elements or fewer.

**Short-lived arrays.** The expression `(a + b) * c - a / 2` with 10,000 elements takes twice NumPy's time, with `{out = r}` it takes a third of that. NumPy gives the memory of a temporary array back at once and uses it again while it is still in the cache. In numlu it waits for the next garbage collection, which comes after 64 MB, so nearly every result goes to memory that is no longer in the cache. Measured once with other settings of `numlu.gcoptions` and a small Lua heap: 8.3 ns per element with the default threshold of 64 MB, 4.1 ns with 4 MB. A lower threshold costs more collections, which are expensive beside many Lua values (the row with 200,000 tables), so the default is a compromise (design #212).

On Windows the difference is far larger: 227 µs with temporary arrays and 26 µs with `{out = r}`, nine times as long. With 10⁶ elements `A + B` alone takes 3.4 ms, although its result is released with `free()`, while four such operations with `{out = R}` take 4.3 ms. This fits memory that goes back to the system when it is released and has to be mapped and cleared again page by page for the next array. That is a conclusion from these times; what fresh memory costs by itself, and what keeping released blocks for the next array would gain, was measured by `bench-memory` (`memory.md`): with kept blocks the expression would take about 50 µs.

**Sorting.** NumPy's default sort is not stable and uses AVX-512 instructions here, and it has a radix sort for int16. numlu's merge sort is stable and takes 5 to 9 times as long (design #283). A counting or radix sort for the dtypes of 8 and 16 bits remains a possible gain.

**Sum along the rows, `A:sum(2)`.** For a matrix with many columns it takes about twice the time of `A:sum(1)` once the matrix no longer fits into the cache: on Windows between 8 and 20 MB, on the test stand from the second-level cache on. numlu reads at most 128 rows at once (design #277): the first 128 rows of all columns, then the next 128. So it jumps from column to column and passes over the matrix several times. What was measured:

- With exactly 128 rows, one pass in the order of the memory, both sums take the same time, also with 80 MB. With 256 rows, two passes, the sum along the rows takes 1.7 times as long on Windows and 1.4 times on the test stand.
- A matrix of 1000 × 100, which fits into the cache, shows nothing of it on Windows and little on the test stand. Neither does 10000 × 1000 with its 80 MB: one pass over only 1000 columns touches 1 MB, which stays in the cache until the next pass goes on beside it.
- Larger memory pages (2 MB in the place of 4 KB, `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`) do not remove the difference on the test stand. So the size of the pages is not the main cause there; the repeated passes with their jumps are. Whether the pages add something on Windows cannot be told from these times; a pass over 1000 × 10000 touches 10,000 of them. A wider strip would help against both.
- A trial build on the test stand with 512 rows at once took 1.9 ns per element in the place of 2.8 for 1000 × 10000 and 1.1 in the place of 2.6 for 512 × 19531; the other sums kept their times. With 2048 rows at once the sum of a whole small array took four times as long, so the number cannot simply be raised.

numlu is unchanged here; a wider strip for this walk is a possible gain.
