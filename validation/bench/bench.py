# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

"""The operations of bench.lua with NumPy (tasks bench-basic and
bench-linalg, design #286, #302).

    lua bench.lua > numlu.txt
    python bench.py numlu.txt

Runs on the Linux test stand (Python venv of tools/linux-deps.sh), on the
same machine as bench.lua, and prints a Markdown table with both times for
bench.md. Every operation has the name it has in bench.lua, the same data
in the same memory layout (order="F") and the same way of measuring. The
numbers in the column "check" of bench.lua are compared with NumPy's: the
program ends with an error if one differs by more than rounding.

NumPy counts from 0 and returns results in new arrays, whose memory it
releases at once; there is no garbage collector that runs later.

NumPy's linear algebra comes from OpenBLAS, which would use all processors;
it gets one thread here, as numlu has (design #59). OPENBLAS_NUM_THREADS in
the environment sets another number.
"""

import os
import sys
import threading
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before NumPy is loaded

import numpy as np

ROUNDS = 5
ROUND = 0.05
M, N = 1000, 1000
E = 100000


def read_lua(path):
    """name -> (elements, seconds per call, check) of the table of
    bench.lua"""
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) != 6 or not cells[1].isdigit():
                continue
            number, unit = cells[2].split()
            seconds = float(number) * {"us": 1e-6, "ms": 1e-3}[unit]
            rows[cells[0]] = (int(cells[1]), seconds, float(cells[5]))
    return rows


def text(seconds):
    if seconds < 1e-3:
        return f"{seconds * 1e6:.2f} µs"
    return f"{seconds * 1e3:.2f} ms"


def report(name, seconds, check, rtol=1e-12):
    if name not in LUA:
        return
    elements, lua, expected = LUA[name]
    if not np.isclose(check, expected, rtol=rtol, atol=0):
        sys.exit(f"{name}: numlu has {expected!r}, NumPy {check!r}")
    print(f"| {name} | {elements} | {text(lua)} | {text(seconds)} "
          f"| {lua / elements * 1e9:.2f} | {seconds / elements * 1e9:.2f} "
          f"| {lua / seconds:.2f} |", flush=True)


def bench(name, run, check=np.sum, rtol=1e-12):
    if name not in LUA:
        return
    value = float(check(run()))
    count = 1
    while True:
        start = time.perf_counter()
        for _ in range(count):
            run()
        passed = time.perf_counter() - start
        if passed >= ROUND / 2:
            count = max(1, int(np.ceil(count * ROUND / passed)))
            break
        count *= 10 if passed < ROUND / 20 else 2
    rounds = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        for _ in range(count):
            run()
        rounds.append((time.perf_counter() - start) / count)
    report(name, min(rounds), value, rtol)


def data(n):
    x = np.arange(1.0, n + 1) * 0.6180339887498949
    return x - np.floor(x)


LUA = read_lua(sys.argv[1])
x = data(M * N)
A = x.reshape(M, N, order="F")
B, C = A[::-1].copy(order="F"), A[:, ::-1].copy(order="F")

print(f"NumPy {np.__version__}, Python {sys.version.split()[0]}\n")
print("| operation | elements | numlu | NumPy | numlu, ns/element "
      "| NumPy, ns/element | numlu / NumPy |")
print("|---|---|---|---|---|---|---|")

# ----------------------------------------------------------------------
# Single elements in a loop

e = data(E)
P = e.reshape(E // 100, 100, order="F")


def read_all():
    s = 0.0
    for k in range(E):
        s += e[k]
    return s


def read_matrix():
    s = 0.0
    for j in range(100):
        for i in range(E // 100):
            s += P[i, j]
    return s


w = np.zeros(E)


def write_all():
    for k in range(E):
        w[k] = 0.5
    return w


bench("read A[k]", read_all)
bench("read A(i, j)", read_matrix)
bench("write A[k] = v", write_all)


def in_threads(name, count):
    """Threads in the place of the lanes; they share Python's global lock"""
    passes = 20
    rounds = []
    for _ in range(ROUNDS):
        threads = [threading.Thread(
            target=lambda: [read_all() for _ in range(passes)])
            for _ in range(count)]
        start = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        rounds.append((time.perf_counter() - start) / passes)
    report(name, min(rounds), read_all())


in_threads("read A[k] in one lane", 1)
in_threads("read A[k] in each of two lanes", 2)

# ----------------------------------------------------------------------
# Whole arrays


def with_out(a, b, c):
    r, t = np.zeros_like(a), np.zeros_like(a)

    def run():
        np.add(a, b, out=r)
        np.multiply(r, c, out=r)
        np.divide(a, 2, out=t)
        return np.subtract(r, t, out=r)
    return run


a10, b10 = data(10), data(10)
bench("a + b, 10 elements", lambda: a10 + b10)
bench("A + B", lambda: A + B)

a = data(10000)
b, c = a[::-1].copy(), np.sqrt(a)
bench("temporaries: (a + b) * c - a / 2, 10000 elements",
      lambda: (a + b) * c - a / 2)
bench("the same with {out = r}, 10000 elements", with_out(a, b, c))
bench("temporaries: (A + B) * C - A / 2", lambda: (A + B) * C - A / 2)
bench("temporaries: the same beside 200000 Lua tables",
      lambda: (A + B) * C - A / 2)
bench("the same with {out = R}", with_out(A, B, C))
bench("exp(A)", lambda: np.exp(A))
bench("std(A)", lambda: np.std(A, ddof=1))
bench("x:pack(x:gt(0.5))", lambda: x[x > 0.5])


def third(s):
    return s[len(s) // 3 - 1]


k16 = np.floor(x * 60000 - 30000).astype("int16")
bench("sort(x)", lambda: np.sort(x), third)
bench("sort(k), int16", lambda: np.sort(k16), third)

# ----------------------------------------------------------------------
# Slices


def column_sums():
    s = 0.0
    for j in range(N):
        s += A[:, j].sum()
    return s


block = np.zeros((M, N), order="F")


def assign_block():
    block[:M // 2, :N // 2] = A[M // 2:, :N // 2]
    return block


bench('slice A(":", j)', lambda: A[:, 6])
bench('sum of each A(":", j) in a loop', column_sums)
bench("copy of every second element", lambda: x[::2].copy())
bench("block assigned to a block", assign_block)

# ----------------------------------------------------------------------
# Sums of matrices of several shapes

for m, n in [(1000, 100), (1000, 1000), (1000, 2500), (1000, 10000),
             (128, 78125), (256, 39062), (10000, 1000)]:
    shape = f", {m} x {n}"
    if not any(name.endswith(shape) for name in LUA):
        continue
    S = data(m * n).reshape(m, n, order="F")
    bench("sum(A)" + shape, lambda: S.sum())
    bench("sum(A, 1)" + shape, lambda: S.sum(axis=0))
    bench("sum(A, 2)" + shape, lambda: S.sum(axis=1))

# ----------------------------------------------------------------------
# Linear algebra. The limits of the comparison allow for the condition of
# the systems (up to 1.3e5) and of the eigenvectors (up to 1200).


def squares(first, last):
    k = np.arange(float(first), last + 1)
    y = k * k * 0.6180339887498949
    return y - np.floor(y)


def magnitudes(r):
    return np.abs(r).sum()


for n in (10, 100, 1000):
    shape = f", {n} x {n}"
    if not any(name.startswith("linalg.") and name.endswith(shape)
               for name in LUA):
        continue
    S = squares(1, n * n).reshape(n, n, order="F")
    T = squares(n * n + 1, 2 * n * n).reshape(n, n, order="F")
    r = squares(2 * n * n + 1, 2 * n * n + n)
    bench("linalg.matmul(A, B)" + shape, lambda: S @ T)
    bench("linalg.solve(A, b)" + shape, lambda: np.linalg.solve(S, r),
          magnitudes, 1e-9)
    bench("linalg.svd(A)" + shape,
          lambda: np.linalg.svd(S, full_matrices=False),
          lambda result: result[1].sum())
    bench("linalg.eig(A)" + shape, lambda: np.linalg.eig(S),
          lambda result: magnitudes(result[0]), 1e-9)
