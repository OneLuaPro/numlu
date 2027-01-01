# The cost of fresh memory

Results of `memory.c` (run target `bench-memory`), tasks `mem-reuse` and `mem-keep`, design #287 and #288. The question behind it: should numlu keep the memory of released arrays for the next array instead of giving it back to the C library? `bench.md` had shown that on Windows an expression with temporary arrays takes nine times as long as with `{out}`. The answer was yes, and since `mem-keep` numlu does. The tables up to "What the times say" were measured before that, with a prototype of the store inside the program; what numlu's own store reaches is in the last section.

## How to measure

Configure with `-DNUMLU_BUILD_VALIDATION=ON`, then

```
cmake --build <build> --target bench-memory
```

It takes about half a minute and 300 MB of memory, calls neither Lua nor MKL, and prints four tables. Every time is the best of five rounds of 50 ms. Page faults are counted by the system for the whole process (`PageFaultCount` on Windows, `ru_minflt` on Linux): one page fault means that the system had to put a page of 4 KB, filled with zeros, behind an address at its first use.

The columns and rows compare these sources of memory:

- **fresh**: `nl_alloc` and `nl_free` without kept blocks, what numlu did before `mem-keep` (`_aligned_malloc` on Windows, `aligned_alloc` on Linux).
- **kept**: released blocks wait in lists by size for the next request and go back to the C library only above a limit. The program now measures numlu's own store; in the tables from before `mem-keep` it was a prototype inside the program.
- **patient heap** (Windows only): a heap of its own that keeps up to 256 MB of free memory before it gives any back; its two thresholds are named below.
- **{out}**: no new memory at all, the lower limit.

Table 3 imitates the expression `(a + b) * c - a / 2` of `bench.lua`. In numlu its four results wait for the garbage collector, which comes after 64 MB (design #212); in the program a list takes its place.

## What is known about Windows

Found in documentation and reports before the measurement; what of it applies here is at the end of this page.

- Up to about 16 KB the heap serves requests from its [low-fragmentation heap](https://learn.microsoft.com/en-us/windows/win32/memory/low-fragmentation-heap), which keeps released blocks.
- Above that a released block goes back to the system by two thresholds: the block with its free neighbours is larger than one page, and the heap has more than 64 KB of free memory. These are the defaults in the documentation of [`RTL_HEAP_PARAMETERS`](https://learn.microsoft.com/windows-hardware/drivers/ddi/ntifs/ns-ntifs-rtl_heap_parameters). That the memory is then given back ("de-committed") is described in an [older text about Exchange Server](https://learn.microsoft.com/en-us/previous-versions/tn-archive/bb123610(v=exchg.65)), which raised the first threshold for better performance. An array of 10,000 numbers takes 80 KB, so each one exceeds both. (Released one by one, such blocks stayed in the heap all the same, see below.)
- From about 1 MB on, each block comes from the system by itself (`VirtualAlloc`, documentation of [`HeapCreate`](https://learn.microsoft.com/windows/win32/api/heapapi/nf-heapapi-heapcreate)) and goes back when it is released.
- Memory that comes back from the system is mapped and cleared page by page at its first use. Bruce Dawson [measured](https://randomascii.wordpress.com/2014/12/10/hidden-costs-of-memory-allocation/) on Windows 7, per MB, at least 175 µs for the page faults, 75 µs for the release and 150 µs for the clearing in a thread of the system: about 1 µs per page in the program itself.
- With several threads the page faults of a process [waited for each other](https://zeux.io/2014/12/21/page-fault-queue/) (Windows 7, 2014). For numlu that would concern lanes.
- Others met the same: PyTorch [replaced](https://pytorch.org/blog/performance-boost-windows/) the allocator of Windows by mimalloc, and Julia users [saw](https://discourse.julialang.org/t/julia-slower-in-windows/21027) the jump at 1 MB, which Linux did not show.

## Linux test stand

2027-01-01, virtual machine, Intel Xeon 2.60 GHz, gcc 13.3, glibc 2.39.

**1. One block from nl_alloc, step by step** (µs; the block before it was released)

| block | allocate | write | write again | release | page faults | µs per page |
|---|---|---|---|---|---|---|
| 1 KB | 0.04 | 0.03 | 0.03 | 0.04 | 0.0 | 0.07 |
| 4 KB | 0.06 | 0.06 | 0.09 | 0.04 | 0.0 | 0.08 |
| 16 KB | 0.06 | 0.20 | 0.33 | 0.04 | 0.0 | -0.01 |
| 32 KB | 0.06 | 0.37 | 0.66 | 0.04 | 0.0 | -0.02 |
| 80 KB | 0.06 | 1.36 | 1.63 | 0.06 | 0.0 | -0.01 |
| 256 KB | 0.06 | 4.12 | 5.02 | 0.07 | 0.0 | -0.01 |
| 512 KB | 0.07 | 8.63 | 10.27 | 0.07 | 0.0 | -0.01 |
| 1 MB | 0.08 | 17.85 | 21.33 | 0.08 | 0.0 | -0.01 |
| 8 MB | 0.50 | 400.20 | 393.41 | 0.51 | 0.0 | 0.00 |
| 64 MB | 20.43 | 17982.40 | 11321.06 | 1016.25 | 4196.0 | 0.47 |

**2. A + B, the result released at once** (µs, in brackets the page faults)

| block | fresh | kept | {out} |
|---|---|---|---|
| 1 KB | 0.06 (0.0) | 0.05 (0.0) | 0.04 |
| 4 KB | 0.42 (0.0) | 0.15 (0.0) | 0.17 |
| 16 KB | 0.56 (0.0) | 0.46 (0.0) | 0.68 |
| 32 KB | 1.49 (0.0) | 1.44 (0.0) | 1.41 |
| 80 KB | 3.54 (0.0) | 3.60 (0.0) | 3.57 |
| 256 KB | 11.51 (0.0) | 11.89 (0.0) | 11.74 |
| 512 KB | 42.45 (0.0) | 44.69 (0.0) | 37.95 |
| 1 MB | 106.68 (0.0) | 102.27 (0.0) | 102.25 |
| 8 MB | 1772.43 (0.0) | 1716.74 (0.0) | 1873.00 |
| 64 MB | 28692.74 (4196.0) | 17764.77 (0.0) | 18072.98 |

**3. (a + b) * c - a / 2** (µs, in brackets the page faults)

| memory | 1000 elements | 10000 elements | 100000 elements | 1000000 elements |
|---|---|---|---|---|
| fresh, garbage of 64 MB (numlu today) | 13.28 (2.9) | 100.07 (31.7) | 1081.32 (211.4) | 13411.58 (2008.0) |
| fresh, garbage of 4 MB | 1.87 (0.0) | 16.96 (0.0) | 322.65 (0.0) | 11386.03 (1501.0) |
| fresh, released at once | 1.41 (0.0) | 13.50 (0.0) | 305.40 (0.0) | 12069.46 (1501.0) |
| all kept, garbage of 64 MB | 4.63 (0.0) | 43.58 (0.0) | 631.06 (0.0) | 7807.36 (0.0) |
| kept up to 16 MB, garbage of 64 MB | 5.48 (0.0) | 44.22 (0.0) | 628.93 (0.5) | 8101.48 (116.0) |
| all kept, garbage of 4 MB | 1.55 (0.0) | 18.99 (0.0) | 380.44 (0.0) | 7755.83 (0.0) |
| all kept, released at once | 1.41 (0.0) | 14.82 (0.0) | 312.80 (0.0) | 7685.73 (0.0) |
| {out} | 1.14 (0.0) | 12.78 (0.0) | 243.44 (0.0) | 6122.15 (0.0) |

**4. A + B in several threads at once, the results released at once** (µs per call of a thread)

| elements | memory | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 10000 | fresh | 3.68 | 4.35 | 4.20 |
| 10000 | kept | 3.63 | 4.48 | 4.56 |
| 1000000 | fresh | 1741.39 | 1606.23 | 1601.64 |
| 1000000 | kept | 1674.80 | 1724.34 | 1571.09 |

## Windows

2027-01-01, Intel64 Family 6 Model 158 Stepping 10, icx 2026.1.1. The third of three runs; the other two give the same picture (ranges in the text below).

**1. One block from nl_alloc, step by step** (µs; the block before it was released)

| block | allocate | write | write again | release | page faults | µs per page |
|---|---|---|---|---|---|---|
| 1 KB | 0.10 | 0.04 | 0.04 | 0.08 | 0.0 | 0.18 |
| 4 KB | 0.10 | 0.09 | 0.08 | 0.08 | 0.0 | 0.19 |
| 16 KB | 0.14 | 0.21 | 0.21 | 0.12 | 0.0 | 0.07 |
| 32 KB | 0.14 | 0.63 | 0.59 | 0.16 | 0.0 | 0.04 |
| 80 KB | 0.15 | 1.57 | 1.57 | 0.17 | 0.0 | 0.02 |
| 256 KB | 0.16 | 6.73 | 6.65 | 0.30 | 0.0 | 0.01 |
| 512 KB | 0.21 | 16.28 | 16.40 | 0.35 | 0.0 | 0.00 |
| 1 MB | 12.33 | 252.77 | 49.69 | 83.26 | 258.0 | 1.17 |
| 8 MB | 16.61 | 1955.79 | 700.12 | 785.50 | 2054.0 | 1.00 |
| 64 MB | 22.13 | 14584.93 | 5695.97 | 5934.13 | 16418.0 | 0.91 |

**2. A + B, the result released at once** (µs, in brackets the page faults)

| block | fresh | kept | patient heap | {out} |
|---|---|---|---|---|
| 1 KB | 0.10 (0.0) | 0.06 (0.0) | 0.08 (0.0) | 0.02 |
| 4 KB | 0.15 (0.0) | 0.10 (0.0) | 0.13 (0.0) | 0.07 |
| 16 KB | 0.62 (0.0) | 0.44 (0.0) | 0.61 (0.0) | 0.41 |
| 32 KB | 0.99 (0.0) | 0.86 (0.0) | 1.07 (0.0) | 0.81 |
| 80 KB | 2.63 (0.0) | 2.45 (0.0) | 3.13 (0.0) | 2.41 |
| 256 KB | 12.72 (0.0) | 13.01 (0.0) | 12.70 (0.0) | 12.52 |
| 512 KB | 25.33 (0.0) | 25.75 (0.0) | 25.13 (0.0) | 25.34 |
| 1 MB | 387.75 (258.0) | 49.25 (0.0) | 317.33 (258.0) | 51.95 |
| 8 MB | 3276.55 (2053.0) | 1188.92 (0.0) | 3103.70 (2053.0) | 1161.35 |
| 64 MB | 27054.10 (16417.0) | 13162.15 (0.0) | 28234.70 (16417.0) | 13186.23 |

**3. (a + b) * c - a / 2** (µs, in brackets the page faults)

| memory | 1000 elements | 10000 elements | 100000 elements | 1000000 elements |
|---|---|---|---|---|
| fresh, garbage of 64 MB (numlu today) | 20.16 (8.1) | 176.89 (78.1) | 1914.59 (750.6) | 12690.23 (7832.0) |
| fresh, garbage of 4 MB | 3.51 (1.0) | 19.18 (10.4) | 184.08 (1.0) | 12501.45 (7832.0) |
| fresh, released at once | 0.99 (0.0) | 13.86 (0.0) | 150.88 (0.0) | 12611.47 (7832.0) |
| all kept, garbage of 64 MB | 2.93 (0.0) | 33.09 (0.0) | 359.65 (0.0) | 5406.97 (0.0) |
| kept up to 16 MB, garbage of 64 MB | 10.92 (3.5) | 91.34 (30.8) | 1295.02 (432.1) | 11516.10 (6547.7) |
| all kept, garbage of 4 MB | 1.07 (0.0) | 13.61 (0.0) | 170.29 (0.0) | 5169.49 (0.0) |
| all kept, released at once | 0.79 (0.0) | 13.57 (0.0) | 138.69 (0.0) | 5273.16 (0.0) |
| {out} | 0.43 (0.0) | 8.95 (0.0) | 127.45 (0.0) | 4143.68 (0.0) |

**4. A + B in several threads at once, the results released at once** (µs per call of a thread)

| elements | memory | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 10000 | fresh | 2.90 | 3.23 | 3.80 |
| 10000 | kept | 2.59 | 2.62 | 3.03 |
| 1000000 | fresh | 3176.60 | 4281.76 | 5926.59 |
| 1000000 | kept | 1114.36 | 1506.52 | 2529.18 |

## What the times say

**Windows, blocks from 1 MB on.** Every block comes from the system and goes back to it: one page fault per page, 0.9 to 1.3 µs per page together with the release. `A + B` takes 6 to 8 times as long with fresh memory as with a kept block at 1 MB, 2.5 to 2.8 times at 8 MB. The patient heap does not help, because it passes these blocks on as well.

**Windows, blocks below 1 MB.** Released one by one they stay in the heap and cost no page faults, against what the thresholds of the documentation suggest. But when the garbage collector releases 64 MB at once, nearly all of it goes back to the system: 75 to 78 page faults for the 80 pages of the expression with 10,000 elements, and 161 to 181 µs in the place of 33 with kept blocks. With garbage of 4 MB most of the memory stays. What exactly triggers the return was not measured; the patient heap was tried only with blocks released one by one.

**The program imitates numlu well.** numlu itself took 183 to 204 µs for that expression on the same day and 26 µs with `{out}`. The program gives 161 to 181 and 9 µs; the 17 µs between the two values with `{out}` are four calls from Lua with numlu's own kernels, and added to the first value they give numlu's time. So with kept blocks numlu should take about 50 µs, a quarter of today. With 10⁶ elements the expression takes 2.3 to 2.6 times as long as with kept blocks.

**The store has to hold the whole garbage.** With a limit of 16 MB for 64 MB of garbage only a quarter of it can be kept; 31 to 36 page faults are left with 10,000 elements. The gain shrinks to a factor of 1.6 to 1.9 there and of 1.1 to 1.3 with 10⁶ elements.

**Several threads.** With fresh blocks of 8 MB a call takes 3.2 ms in one thread and 5.9 ms in each of four, with kept ones 1.1 and 2.5 ms. The factor between the two stays above 2, and one lock for all threads does not show.

**Linux.** glibc keeps released blocks by itself, so blocks that are released one by one cost no page faults below 32 MB. In table 3 many blocks become free at the same time, and with 10⁶ elements four of 8 MB each time; glibc then gives the end of its heap back, and the expression takes twice as long as with kept blocks. This is the worst case: in a Lua process small blocks lie between the arrays and hold the heap in place. numlu itself takes 55 µs for 10,000 elements on this machine, with 4 page faults in the place of 32, near the 44 µs of kept blocks. So numlu would gain little on Linux.

**Waiting in the garbage costs too.** With all blocks kept and no page fault, the expression with 10,000 elements still takes three times the time of `{out}`, because 64 MB of garbage no longer fit into the cache. With 4 MB of garbage it is 1.5 times. Keeping blocks cannot remove this part; `numlu.gcoptions`, `free()` and `{out}` can. On Windows it is 3.3 to 3.7 times with garbage of 64 MB and 1.5 times with 4 MB.

**Another allocator.** mimalloc 3.7.3 (MIT license) was compared on the same Windows machine in a copy of the program. It keeps released memory for about a second and then gives it back to the system. In µs, in brackets the page faults:

| | fresh | kept | mimalloc |
|---|---|---|---|
| A + B, 1 MB | 293.67 (257.0) | 50.00 (0.0) | 50.68 (0.0) |
| A + B, 8 MB | 3263.78 (2053.0) | 1149.13 (0.0) | 1178.76 (0.0) |
| A + B, 64 MB | 27193.55 (16417.0) | 12730.25 (0.0) | 44373.00 (16418.0) |
| expression, 10,000 elements, garbage of 64 MB | 192.37 (78.1) | 32.41 (0.0) | 33.94 (0.0) |
| expression, 10⁶ elements, garbage of 64 MB | 14100.78 (7832.3) | 5229.68 (0.0) | 5722.44 (0.0) |
| A + B, 10⁶ elements, in each of 4 threads | 5959.20 | 2532.35 | 2574.42 |

So it gains as much as kept blocks, except with blocks of 64 MB. Built with icx it crashed at the start of the program with its default initialization, with and without `/Qax`; it ran with `MI_WIN_INIT_USE_FLS`, which its source marks as deprecated.

**Decision.** numlu keeps released blocks up to 64 MB itself (task `mem-keep`, design #287). In loops with large arrays `{out}` remains the fastest way.

## With numlu's own store

Since `mem-keep` (design #288) `nl_free` keeps released blocks, up to 64 MB in the process (`numlu.config{keep_bytes = …}`). Table 1 measures `nl_alloc` without the store and is left out here.

### Linux test stand

2027-01-01, virtual machine, Intel Xeon 2.80 GHz, gcc 13.3; the times change by up to 50 % from run to run, the page faults do not.

**3. (a + b) * c - a / 2** (µs, in brackets the page faults)

| memory | 1000 elements | 10000 elements | 100000 elements | 1000000 elements |
|---|---|---|---|---|
| fresh, garbage of 64 MB | 13.28 (2.9) | 143.79 (31.4) | 1487.31 (216.2) | 15719.42 (2015.7) |
| fresh, garbage of 4 MB | 2.12 (0.0) | 20.33 (0.0) | 369.58 (0.0) | 14046.78 (1501.0) |
| fresh, released at once | 1.69 (0.0) | 16.63 (0.0) | 309.92 (0.0) | 13778.90 (1501.0) |
| kept up to 64 MB, garbage of 64 MB (numlu) | 5.37 (0.0) | 41.22 (0.0) | 539.96 (0.0) | 10460.49 (500.3) |
| kept up to 256 MB, garbage of 64 MB | 5.53 (0.0) | 40.75 (0.0) | 601.84 (0.0) | 8161.53 (0.0) |
| kept up to 16 MB, garbage of 64 MB | 10.04 (0.0) | 172.18 (23.5) | 1959.33 (162.0) | 22446.06 (1510.7) |
| kept up to 64 MB, garbage of 4 MB | 2.33 (0.0) | 25.85 (0.0) | 606.26 (0.0) | 11931.89 (0.0) |
| kept up to 64 MB, released at once | 1.55 (0.0) | 16.60 (0.0) | 349.68 (0.0) | 11503.76 (0.0) |
| {out} | 1.11 (0.0) | 22.07 (0.0) | 276.03 (0.0) | 9455.26 (0.0) |

**4. A + B in several threads at once, the results released at once** (µs per call of a thread)

| elements | memory | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 1000 | fresh | 0.37 | 0.52 | 0.71 |
| 1000 | kept | 0.32 | 0.59 | 1.21 |
| 10000 | fresh | 3.93 | 4.88 | 7.16 |
| 10000 | kept | 3.81 | 5.31 | 5.86 |
| 1000000 | fresh | 2159.35 | 2039.29 | 2267.41 |
| 1000000 | kept | 2165.74 | 2072.92 | 2451.69 |

- Without the store 31 of the 80 pages of the expression with 10,000 elements were fresh, with it none, as with the prototype.
- With 10⁶ elements a quarter of the page faults is left with the limit of 64 MB: a round of garbage is 12 arrays of 8 MB here, of which 8 fit into the store. In numlu, where the collector can come after every array, it is about one array in eight. With 256 MB none is left.
- Blocks of 64 MB with the 64 bytes that `nl_alloc` adds for an array no longer fit into the limit; a loop over such arrays gains only with a higher one.
- Four threads that do nothing but allocate blocks of 8 KB, add and release take longer with the store than without it, because glibc has a store for each thread. A thread does not wait for another one there, but takes a fresh block.

### Windows

2027-01-01, the same machine as above, icx 2026.1.1, one run.

**2. A + B, the result released at once** (µs, in brackets the page faults)

| block | fresh | kept | patient heap | {out} |
|---|---|---|---|---|
| 1 KB | 0.10 (0.0) | 0.10 (0.0) | 0.08 (0.0) | 0.01 |
| 4 KB | 0.16 (0.0) | 0.11 (0.0) | 0.13 (0.0) | 0.05 |
| 16 KB | 0.60 (0.0) | 0.49 (0.0) | 0.57 (0.0) | 0.41 |
| 32 KB | 1.10 (0.0) | 0.90 (0.0) | 1.08 (0.0) | 0.86 |
| 80 KB | 2.72 (0.0) | 2.48 (0.0) | 2.98 (0.0) | 2.44 |
| 256 KB | 12.29 (0.0) | 12.31 (0.0) | 13.54 (0.0) | 12.29 |
| 512 KB | 26.16 (0.0) | 24.88 (0.0) | 25.94 (0.0) | 24.30 |
| 1 MB | 333.79 (257.0) | 50.09 (0.0) | 321.76 (257.0) | 49.12 |
| 8 MB | 3203.73 (2053.0) | 1118.54 (0.0) | 3227.67 (2053.0) | 1164.13 |
| 64 MB | 26889.35 (16417.0) | 31989.55 (16417.0) | 29299.55 (16417.0) | 13169.20 |

**3. (a + b) * c - a / 2** (µs, in brackets the page faults)

| memory | 1000 elements | 10000 elements | 100000 elements | 1000000 elements |
|---|---|---|---|---|
| fresh, garbage of 64 MB | 19.88 (8.1) | 180.32 (80.0) | 1796.38 (762.0) | 12538.43 (7860.4) |
| fresh, garbage of 4 MB | 3.18 (1.2) | 20.48 (13.4) | 171.72 (2.1) | 12502.88 (7862.1) |
| fresh, released at once | 1.08 (0.0) | 14.45 (0.1) | 151.19 (0.2) | 12704.53 (7860.4) |
| kept up to 64 MB, garbage of 64 MB (numlu) | 2.70 (0.0) | 32.28 (0.0) | 402.18 (18.7) | 8445.60 (2620.5) |
| kept up to 256 MB, garbage of 64 MB | 2.90 (0.0) | 31.89 (0.0) | 359.44 (0.0) | 5326.70 (0.0) |
| kept up to 16 MB, garbage of 64 MB | 11.76 (4.3) | 137.90 (50.7) | 1423.38 (541.9) | 13131.48 (6549.3) |
| kept up to 64 MB, garbage of 4 MB | 1.13 (0.0) | 13.57 (0.0) | 165.77 (0.0) | 4894.69 (0.0) |
| kept up to 64 MB, released at once | 0.96 (0.0) | 12.69 (0.0) | 147.28 (0.0) | 5258.17 (0.0) |
| {out} | 0.58 (0.0) | 9.34 (0.0) | 126.63 (0.0) | 3904.54 (0.0) |

**4. A + B in several threads at once, the results released at once** (µs per call of a thread)

| elements | memory | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 1000 | fresh | 0.25 | 0.35 | 0.58 |
| 1000 | kept | 0.17 | 0.49 | 1.05 |
| 10000 | fresh | 3.45 | 3.79 | 4.38 |
| 10000 | kept | 2.79 | 3.01 | 3.32 |
| 1000000 | fresh | 3096.33 | 4239.69 | 5795.40 |
| 1000000 | kept | 1101.34 | 1482.09 | 2540.89 |

- The store reaches what the prototype had promised: the expression with 10,000 elements takes 32 µs in the place of 180, without a page fault. numlu itself needs 39 µs for it (`bench.md`), even less than the 50 µs expected above.
- With 10⁶ elements a third of the page faults is left with the limit of 64 MB, and the time falls from 12.5 to 8.4 ms; with 256 MB none is left and it takes 5.3 ms. Programs with many arrays of this size gain with a higher limit.
- With the limit of 16 MB most of the gain is lost, as with the prototype.
- Blocks of 64 MB do not fit into the limit here either, see above; the row shows that the store gains nothing for them by default.
- With 1000 elements (8 KB) the store helps one thread and costs several: four threads that do nothing but allocate, add and release take 1.05 µs per call in the place of 0.58. From 10,000 elements on the store is faster with every number of threads. When such small arrays become garbage, as in most scripts, fresh ones are far slower (20 µs against 2.7 for the expression in one thread), so they stay in the store; with several threads this was not measured.
