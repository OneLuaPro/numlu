# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

"""Reference data of numlu's tests (task test-lua; design section 15,
#40, #175, #249).

Writes the .npy files under test/data with NumPy and SciPy in the
versions of test/data/requirements.txt, and test/data/manifest.txt with
those versions and the SHA-256 and size of every file it wrote; the CTest
test test_reference_data compares the files with the manifest, so a file
that was changed by hand or by line-ending conversion fails there. Runs
on the Linux test stand (Python venv of tools/linux-deps.sh); Windows
needs no Python, the files are in the repository.

    python test/data/gen_reference.py           write the files
    python test/data/gen_reference.py --check   write them into a
        temporary directory and compare with the repository

Each group of files is one function below, registered in GROUPS; a
later task adds its group in the same patch as its tests. Values that
the tests also write out (in Lua) are noted in the docstrings.
"""

import argparse
import ctypes
import filecmp
import hashlib
import os
import sys
import tempfile
import warnings

import numpy as np
import scipy
import scipy.linalg
import scipy.special

HERE = os.path.dirname(os.path.abspath(__file__))
REQUIREMENTS = os.path.join(HERE, "requirements.txt")


WRITTEN = []


def save(path, a, version=None):
    """np.save, or a given format version of the .npy file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    WRITTEN.append(path)
    if version is None:
        np.save(path, a, allow_pickle=False)
    else:
        with open(path, "wb") as f:
            np.lib.format.write_array(f, a, version=version,
                                      allow_pickle=False)


# ----------------------------------------------------------------------
# npy/: the files of the reader test/lua/npy.lua (npy_spec.lua)

NAN = float("nan")
INF = float("inf")

# 1-D files with the edge values of every dtype; npy_spec.lua writes the
# same values out
EDGE_VALUES = {
    "bool": [True, False, True, True],
    "int8": [-128, -1, 0, 1, 127],
    "uint8": [0, 1, 128, 255],
    "int16": [-32768, -1, 0, 1, 32767],
    "uint16": [0, 1, 32768, 65535],
    "int32": [-2**31, -1, 0, 1, 2**31 - 1],
    "uint32": [0, 1, 2**31, 2**32 - 1],
    "int64": [-2**63, -1, 0, 1, 2**63 - 1],
    "uint64": [0, 1, 2**63 - 1],
    "float32": [0.0, -0.0, 1.5, -2.25, 0.1, INF, -INF, NAN, 2.0**-149,
                (2 - 2.0**-23) * 2.0**127],
    "float64": [0.0, -0.0, 1.5, -2.25, 0.1, INF, -INF, NAN, 2.0**-1074,
                1.7976931348623157e308],
    "complex64": [complex(1.5, -2.25), complex(-0.0, INF),
                  complex(NAN, 0.5)],
    "complex128": [complex(1.5, -2.25), complex(-0.0, INF),
                   complex(NAN, 0.1), complex(0.0, -0.0)],
}


def grid(shape):
    """a[i, j, ...] = sum of (index + 1) * 10^(ndim - 1 - axis), so
    a[1, 2, 3] (1-based) of a 2x3x4 array is 123."""
    a = np.zeros(shape)
    for idx in np.ndindex(*shape):
        a[idx] = sum((i + 1) * 10**(len(shape) - 1 - k)
                     for k, i in enumerate(idx))
    return a


def npy_files(out):
    """The reader's test files: every dtype in both byte orders, C and
    Fortran order, 0-D and empty, format versions 2.0 and 3.0, and the
    files it must refuse."""
    d = os.path.join(out, "npy")
    for name, values in EDGE_VALUES.items():
        a = np.array(values, dtype=name)
        save(os.path.join(d, name + "_le.npy"),
             a.astype(a.dtype.newbyteorder("<")))
        if a.dtype.itemsize > 1:
            save(os.path.join(d, name + "_be.npy"),
                 a.astype(a.dtype.newbyteorder(">")))
    # uint64 above the largest int64: refused at element 2
    save(os.path.join(d, "uint64_big.npy"),
         np.array([0, 2**63], dtype="<u8"))

    # orders: float64 2x3x4 in C and Fortran order, int16 2x3 in Fortran
    # order, complex128 3x2 in C order and big-endian (value
    # (i + 1) + (j + 1)i)
    g = grid((2, 3, 4))
    save(os.path.join(d, "float64_c_2x3x4.npy"), np.ascontiguousarray(g))
    save(os.path.join(d, "float64_f_2x3x4.npy"), np.asfortranarray(g))
    save(os.path.join(d, "int16_f_2x3.npy"),
         np.asfortranarray(grid((2, 3)).astype("<i2")))
    z = np.array([[complex(i + 1, j + 1) for j in range(2)]
                  for i in range(3)], dtype=">c16")
    save(os.path.join(d, "complex128_c_3x2_be.npy"), z)

    # 0-D (np.save of a scalar), empty, format versions 2.0 and 3.0
    save(os.path.join(d, "float64_0d.npy"), np.float64(2.5))
    save(os.path.join(d, "float64_0x3.npy"), np.zeros((0, 3)))
    save(os.path.join(d, "float64_v2.npy"), np.array([1.0, 2.0]),
         version=(2, 0))
    save(os.path.join(d, "float64_v3.npy"), np.array([1.0, 2.0]),
         version=(3, 0))

    # refused: float16, a structured dtype, a string dtype
    save(os.path.join(d, "float16.npy"), np.array([1.0], dtype="<f2"))
    save(os.path.join(d, "structured.npy"),
         np.zeros(2, dtype=[("x", "<f8"), ("y", "<i4")]))
    save(os.path.join(d, "unicode.npy"), np.array(["abc"], dtype="<U3"))


# ----------------------------------------------------------------------
# create/: numlu.linspace against np.linspace, bit for bit (task
# api-create, create_spec.lua)

# (a, b, n) of each file create/linspace_<k>.npy, k from 1; create_spec.lua
# has the same list: the usual case, a decreasing range, a step that is
# not a binary fraction, a range far from 0, a step that rounds to 0
# (numpy's branch for subnormal steps, gh-5437), a range of one value,
# n = 2 and n = 1
LINSPACE = [
    (0.0, 1.0, 5),
    (1.0, 0.0, 7),
    (-3.5, 7.25, 50),
    (1e6, 1e6 + 1, 10),
    (0.0, 1e-323, 11),
    (2.0, 2.0, 4),
    (-1.0, 1.0, 2),
    (3.0, 4.0, 1),
    (0.3, 1.9, 11),   # k * step + a misses b at the end
]


def create_files(out):
    """np.linspace for the cases of LINSPACE, float64, 1-D."""
    d = os.path.join(out, "create")
    for k, (a, b, n) in enumerate(LINSPACE, 1):
        save(os.path.join(d, "linspace_%d.npy" % k), np.linspace(a, b, n))


# ----------------------------------------------------------------------
# compare/: isclose of numlu (compare_spec.lua)

# (rtol, atol, equal_nan) of each file compare/<real|complex>_<k>.npy, k
# from 1; compare_spec.lua has the same list
CLOSE_OPTIONS = [
    (1e-5, 1e-8, False),
    (1e-5, 1e-8, True),
    (0.0, 0.0, False),
    (0.5, 0.0, False),
    (0.0, 0.5, True),
]

CLOSE_REAL = [0.0, -0.0, 1.0, 1.0 + 1e-5, 1.0 + 1.1e-5, 1.0 - 0.9e-5,
              1e-8, 1.1e-8, 0.5, 1.5, 2.0, -1.0, 5e-324, 1e308, -1e308,
              INF, -INF, NAN]

CLOSE_COMPLEX = [0j, 1 + 0j, 1 + 1e-5j, 1 + 2e-5j, 1 + 1j, 3 - 4j,
                 3.000001 - 4j, -3 + 4j, 1e-9j, complex(INF, 0),
                 complex(INF, 1), complex(0, INF), complex(-INF, INF),
                 complex(NAN, 0), complex(0, NAN), complex(INF, NAN)]


def compare_files(out):
    """The values real.npy and complex.npy (1-D), and per entry of
    CLOSE_OPTIONS np.isclose of every value a (row) with every value b
    (column), bool, n x n."""
    d = os.path.join(out, "compare")
    for name, values in (("real", CLOSE_REAL), ("complex", CLOSE_COMPLEX)):
        v = np.array(values)
        save(os.path.join(d, name + ".npy"), v)
        for k, (rtol, atol, equal_nan) in enumerate(CLOSE_OPTIONS, 1):
            with np.errstate(all="ignore"):
                r = np.isclose(v[:, None], v[None, :], rtol=rtol,
                               atol=atol, equal_nan=equal_nan)
            save(os.path.join(d, "%s_%d.npy" % (name, k)), r)


# ----------------------------------------------------------------------
# arith/: the arithmetic functions (task math-arith, arith_spec.lua)

# Only operations that IEEE rounds exactly (or that are exact in int64),
# so that the files do not depend on the processor NumPy ran on: no power
# and no complex product. floordiv on floats is np.floor(a / b), as in
# Lua, not np.floor_divide (design section 9).
ARITH_INT = [0, 1, -1, 2, 3, 7, -7, 10, -10, 2**53 + 1, -2**62,
             2**63 - 1, -2**63]
ARITH_INT_B = [1, -1, 2, -2, 3, -3, 7, 2**53 + 1, 2**63 - 1, -2**63]
ARITH_FLOAT = [0.0, -0.0, 1.0, -1.0, 2.0, 0.1, -0.3, 0.7, -5.5, 7.25,
               1 / 3, 5e-324, 1e-310, 1e308, -1e308, INF, -INF, NAN]


def arith_files(out):
    """The values int.npy, int_b.npy (no 0) and float.npy (1-D), and per
    operation the result for every a (row) with every b (column): int64
    with int.npy and int_b.npy, float64 with float.npy twice."""
    d = os.path.join(out, "arith")
    ops = [("add", np.add), ("sub", np.subtract), ("mul", np.multiply),
           ("div", np.divide), ("mod", np.mod)]
    i = np.array(ARITH_INT, dtype=np.int64)
    ib = np.array(ARITH_INT_B, dtype=np.int64)
    f = np.array(ARITH_FLOAT)
    save(os.path.join(d, "int.npy"), i)
    save(os.path.join(d, "int_b.npy"), ib)
    save(os.path.join(d, "float.npy"), f)
    with np.errstate(all="ignore"):
        for name, a, b, floordiv in (
                ("int", i, ib, np.floor_divide),
                ("float", f, f, lambda a, b: np.floor(a / b))):
            for op, fn in ops + [("floordiv", floordiv)]:
                save(os.path.join(d, "%s_%s.npy" % (name, op)),
                     fn(a[:, None], b[None, :]))
        save(os.path.join(d, "float_sqrt.npy"), np.sqrt(f))


# ----------------------------------------------------------------------
# own/: rounding, sign, conj, angle, minimum, maximum, clip (task
# math-own, own_spec.lua)

# All exact but the angle of complex values. Their absolute values are
# whole numbers, so that np.sign does not depend on hypot either.
OWN_FLOAT = [0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.3, -0.3, 2.7,
             -2.7, 0.49999999999999994, -0.49999999999999994, 1.0, -7.0,
             2.0**51 + 0.5, -2.0**52 + 0.5, 2.0**52 + 1, 2.0**53 - 1,
             5e-324, -5e-324, 1e300, -1e300, INF, -INF, NAN]
OWN_COMPLEX = [0j, 1 + 0j, -2 + 0j, 5j, -5j, 3 - 4j, -3 + 4j, -5 - 12j,
               complex(-0.0, -0.0), complex(INF, 1), complex(2, -INF),
               complex(INF, INF), complex(NAN, 1), complex(1, NAN)]
OWN_BOUNDS = [-1.5, 0.0, 2.0, INF, -INF, NAN]
OWN_BOUNDS_INT = [-7, 0, 3, 2**53 + 1, -2**63, 2**63 - 1]


def round_away(a):
    """Halves away from zero, which NumPy has not; a - trunc(a) is
    exact."""
    t = np.trunc(a)
    return np.where(np.abs(a - t) >= 0.5, t + np.copysign(1.0, a), t)


def own_files(out):
    """The values float.npy, int.npy, complex.npy (1-D), float_bounds.npy
    and int_bounds.npy; per function of one argument its result; minimum and
    maximum of every value a (row) with every value b (column); clip of
    every value (row) by every pair of bounds (column): lo runs fastest,
    lo > hi included."""
    d = os.path.join(out, "own")
    f = np.array(OWN_FLOAT)
    i = np.array(ARITH_INT, dtype=np.int64)
    z = np.array(OWN_COMPLEX)
    with np.errstate(all="ignore"):
        for name, a, ops in (
                ("float", f, [("floor", np.floor), ("ceil", np.ceil),
                              ("round", round_away), ("rint", np.rint),
                              ("trunc", np.trunc), ("sign", np.sign),
                              ("angle", np.angle)]),
                ("int", i, [("sign", np.sign)]),
                ("complex", z, [("sign", np.sign), ("conj", np.conj),
                                ("angle", np.angle)])):
            save(os.path.join(d, name + ".npy"), a)
            for op, fn in ops:
                save(os.path.join(d, "%s_%s.npy" % (name, op)), fn(a))
        for name, a, bounds in (
                ("float", f, np.array(OWN_BOUNDS)),
                ("int", i, np.array(OWN_BOUNDS_INT, dtype=np.int64))):
            for op, fn in (("minimum", np.minimum),
                           ("maximum", np.maximum)):
                save(os.path.join(d, "%s_%s.npy" % (name, op)),
                     fn(a[:, None], a[None, :]))
            n = len(bounds)
            lo, hi = np.tile(bounds, n), np.repeat(bounds, n)
            save(os.path.join(d, name + "_bounds.npy"), bounds)
            save(os.path.join(d, name + "_clip.npy"),
                 np.clip(a[:, None], lo[None, :], hi[None, :]))


# ----------------------------------------------------------------------
# vml/: the functions computed by oneMKL (task math-vml, vml_spec.lua)

# NumPy's float64 results of these functions depend on the processor in
# the last digit, so the files hold the exact values rounded to float64:
# computed in the 80-bit long double of x86 and rounded, which can be wrong
# only where the exact value lies within about 2**-11 of a unit in the
# last place of the middle between two float64 values. The test then allows
# one unit in the last place. check_near() compares every file with
# NumPy's or SciPy's own float64 result.
VML_VALUES = [
    0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1.5, -1.5, 3.0, 8.0, 10.0,
    -10.0, 100.0, 1000.0, 1024.0, 0.1, -0.3, 0.7, 1 / 3, 7.25, -5.5,
    np.pi, np.pi / 2, -np.pi / 2, np.pi / 4,
    1 - 2.0**-53, 1 + 2.0**-52, -1 + 2.0**-53,       # the ends of domains
    5e-324, -5e-324, 1e-310, 2.0**-1022, 1e-200, 1e-20, -1e-20, 1e-8,
    1e5, 1e22, -1e22, 1e300, 1.7976931348623157e308,
    -1.7976931348623157e308,
    709.78, 709.79, -708.5, -740.0, -745.1, -745.2, 710.4, 710.5,
    5.9, -5.9, 6.1, 19.0, 22.0, 26.5, 26.6, 27.3,    # tanh, erf, erfc
    INF, -INF, NAN]
VML_PAIR = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0, 4.0,
            10.0, 0.1, -0.3, 1 / 3, 2.5, 100.0, -7.25, 1 + 2.0**-52,
            1023.0, -1074.0, 5e-324, 1e-310, 1e-200, 1e200, -1e200,
            1.7976931348623157e308, INF, -INF, NAN]


def rounded(fn):
    """fn in long double, rounded to float64."""
    def f(*args):
        return fn(*[np.asarray(a, dtype=np.longdouble)
                    for a in args]).astype(np.float64)
    return f


def libm(name):
    """A long double function of the C library that NumPy does not have,
    rounded to float64."""
    f = getattr(ctypes.CDLL("libm.so.6"), name)
    f.argtypes = [ctypes.c_longdouble]
    f.restype = ctypes.c_longdouble
    return lambda a: np.array([f(float(x)) for x in a])


def check_near(name, r, other):
    """r is another result but for its last digits; zeros and infinities
    with the same sign (SciPy's erfc is off by up to 1e-13)."""
    np.testing.assert_allclose(r, other, rtol=2e-13, atol=0,
                               err_msg=name)
    ok = ~np.isnan(r)
    if np.any(np.signbit(r[ok]) != np.signbit(other[ok])):
        sys.exit("gen_reference.py: %s: a sign differs" % name)


def vml_files(out):
    """The values x.npy (1-D) and per function of one argument its result;
    pair.npy (1-D), and pow, hypot and atan2 of every value a (row) with
    every value b (column)."""
    if np.finfo(np.longdouble).nmant != 63:
        sys.exit("gen_reference.py: needs the 80-bit long double of x86")
    d = os.path.join(out, "vml")
    x, p = np.array(VML_VALUES), np.array(VML_PAIR)
    save(os.path.join(d, "x.npy"), x)
    save(os.path.join(d, "pair.npy"), p)
    ops = [("exp", np.exp), ("log", np.log), ("log10", np.log10),
           ("log2", np.log2), ("sin", np.sin), ("cos", np.cos),
           ("tan", np.tan), ("asin", np.arcsin), ("acos", np.arccos),
           ("atan", np.arctan), ("sinh", np.sinh), ("cosh", np.cosh),
           ("tanh", np.tanh), ("asinh", np.arcsinh), ("acosh", np.arccosh),
           ("atanh", np.arctanh)]
    with np.errstate(all="ignore"):
        results = [(n, rounded(fn)(x), fn(x)) for n, fn in ops]
        results += [("erf", libm("erfl")(x), scipy.special.erf(x)),
                    ("erfc", libm("erfcl")(x), scipy.special.erfc(x))]
        a, b = p[:, None], p[None, :]
        results += [(n, rounded(fn)(a, b), fn(a, b))
                    for n, fn in (("pow", np.power), ("hypot", np.hypot),
                                  ("atan2", np.arctan2))]
    for name, r, other in results:
        check_near(name, r, other)
        save(os.path.join(d, name + ".npy"), r)


# ----------------------------------------------------------------------
# vmlz/: the functions computed by oneMKL for complex arrays (task
# math-vml-complex, vmlz_spec.lua)

# As in vml/ exact values from long double, each part rounded to float64.
# The real and the imaginary parts of the first values: every pair of them.
VMLZ_PARTS = [0.0, -0.0, 1.0, -1.0, 0.5, -2.0, np.pi / 2, 1e-310, -1e-200,
              1e-20, 1e5, -1e200, 1.7976931348623157e308, 709.9, -745.0,
              INF, -INF, NAN]
VMLZ_POINTS = [                         # where a formula loses digits
    0.6 + 0.8j, -0.8 + 0.6j, 1 + 1e-9j, 1 - 1e-12 - 1e-10j,
    -1 + 1e-9 + 1e-12j, 1e-9 + 1j, -1e-12 - (1 - 1e-10) * 1j,
    0.7071067811865476 + 0.7071067811865475j, 0.99 - 0.02j,
    3 - 4j, -5.5 + 7.25j, 8j, 1000 + 0j, -0.3 - 0.1j, 1e-8 + 1e-9j,
    1e-9 - 1e-8j, 1e-30 + 1e-200j, 3.14159 + 1e-7j, -1.5708 - 1e-6j,
    1e-7 - 3.14159j, 2e-5 + 1.5708j, 19.5 + 2j, 0.25 - 22.5j, 400 - 300j,
    1e150 + 1e-150j, -1e10 + 1e10j, 710.2 + 0.7j, 0.7 - 710.2j,
    -3 + 1e-17j, 7 - 1e-300j]
VMLZ_BASES = [1 + 0j, -1 + 0j, 2 + 0j, 1j, -6 - 6j, 3 + 4j, 0.5 - 0.25j,
              -1.5 + 2j, 0.6 + 0.8j, -8 + 0j, 1e-5 + 1e-3j, 1e20 - 1e18j,
              1.0000001 + 1e-8j]
VMLZ_EXPS = [0j, 1 + 0j, 2 + 0j, -1 + 0j, 3 + 0j, 0.5 + 0j, 1j, -2.5 + 0j,
             1 / 3 + 0j, 0.5 - 2j, -1.25 + 0.75j, 10 + 0j, 7 - 7j]


def check_near_complex(name, r, other):
    """check_near for complex results: the distance counts relative to the
    absolute value; the sign of a zero or an infinity is not compared."""
    fin = np.isfinite(r) & np.isfinite(other)
    np.testing.assert_allclose(r[fin], other[fin], rtol=2e-13,
                               atol=5e-324, err_msg=name)
    for a, b in (r.real, other.real), (r.imag, other.imag):
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), name)
        np.testing.assert_array_equal(np.isinf(a), np.isinf(b), name)


def vmlz_files(out):
    """The values z.npy (1-D: every pair of VMLZ_PARTS, the real part runs
    fastest, then VMLZ_POINTS) and per function its result; base.npy,
    exponent.npy (1-D) and power.npy of every base (row) with every exponent
    (column)."""
    d = os.path.join(out, "vmlz")
    n = len(VMLZ_PARTS)
    grid = np.empty(n * n, dtype=np.complex128)
    grid.real = np.tile(VMLZ_PARTS, n)
    grid.imag = np.repeat(VMLZ_PARTS, n)
    z = np.concatenate([grid, np.array(VMLZ_POINTS)])
    a, b = np.array(VMLZ_BASES), np.array(VMLZ_EXPS)
    save(os.path.join(d, "z.npy"), z)
    save(os.path.join(d, "base.npy"), a)
    save(os.path.join(d, "exponent.npy"), b)
    wide = z.astype(np.clongdouble)
    ops = [("sqrt", np.sqrt), ("exp", np.exp), ("log", np.log),
           ("log10", np.log10), ("log2", np.log2), ("sin", np.sin),
           ("cos", np.cos), ("tan", np.tan), ("asin", np.arcsin),
           ("acos", np.arccos), ("atan", np.arctan), ("sinh", np.sinh),
           ("cosh", np.cosh), ("tanh", np.tanh), ("asinh", np.arcsinh),
           ("acosh", np.arccosh), ("atanh", np.arctanh)]
    with np.errstate(all="ignore"):
        for name, fn in ops:
            r = fn(wide).astype(np.complex128)
            check_near_complex(name, r, fn(z))
            save(os.path.join(d, "z_%s.npy" % name), r)
        r = np.angle(wide).astype(np.float64)
        check_near("angle", r, np.angle(z))
        save(os.path.join(d, "z_angle.npy"), r)
        r = np.power(a.astype(np.clongdouble)[:, None],
                     b.astype(np.clongdouble)[None, :]).astype(np.complex128)
        check_near_complex("power", r, np.power(a[:, None], b[None, :]))
        save(os.path.join(d, "power.npy"), r)


# ----------------------------------------------------------------------
# mask/: comparisons, tests and where (task math-compare, mask_spec.lua)

MASK_FLOAT = [0.0, -0.0, 1.0, -1.0, 2.5, 0.1, 5e-324, 1e300, 2.0**53,
              2.0**63, -2.0**63, INF, -INF, NAN]
MASK_INT = [0, 1, -1, 2, 2**53, 2**53 + 1, 2**63 - 1, -2**63]
MASK_COMPLEX = [0j, 1 + 0j, 1j, 1 + 1j, complex(-0.0, -0.0),
                complex(INF, 1), complex(1, -INF), complex(INF, NAN),
                complex(NAN, 0), complex(1, NAN)]
# float32 against Python floats, which NumPy rounds to float32 first
MASK_SINGLE = [0.0, 0.1, 1 / 3, 1.0, 16777216.0, 3.4e38, 1e-45, INF, -INF,
               NAN]
MASK_SCALARS = [0.0, 0.1, 1 / 3, 1.0, 16777217.0, 3.4e38, 1e300, -1e300,
                1e-60, INF, NAN]


def mask_files(out):
    """The values float.npy, int.npy, complex.npy, single.npy and
    scalars.npy (1-D); per comparison the result for every a (row) with
    every b (column): float64, int64, int64 with float64 (mixed), complex
    (eq, ne) and float32 with every scalar; isnan, isinf and isfinite of the
    float and complex values; where of every float (row) and every int
    (column), which is true where the float is above 0."""
    d = os.path.join(out, "mask")
    ops = [("eq", np.equal), ("ne", np.not_equal), ("lt", np.less),
           ("le", np.less_equal), ("gt", np.greater),
           ("ge", np.greater_equal)]
    f = np.array(MASK_FLOAT)
    i = np.array(MASK_INT, dtype=np.int64)
    z = np.array(MASK_COMPLEX)
    with np.errstate(all="ignore"):
        s = np.array(MASK_SINGLE, dtype=np.float32)
        for name, a in (("float", f), ("int", i), ("complex", z),
                        ("single", s), ("scalars", np.array(MASK_SCALARS))):
            save(os.path.join(d, name + ".npy"), a)
        for op, fn in ops:
            for name, a, b in (("float", f, f), ("int", i, i),
                               ("mixed", i, f), ("complex", z, z)):
                if name != "complex" or op in ("eq", "ne"):
                    save(os.path.join(d, "%s_%s.npy" % (name, op)),
                         fn(a[:, None], b[None, :]))
            save(os.path.join(d, "single_%s.npy" % op),
                 np.stack([fn(s, x) for x in MASK_SCALARS], axis=1))
        for name, a in (("float", f), ("complex", z)):
            for op, fn in (("isnan", np.isnan), ("isinf", np.isinf),
                           ("isfinite", np.isfinite)):
                save(os.path.join(d, "%s_%s.npy" % (name, op)), fn(a))
        save(os.path.join(d, "where.npy"),
             np.where(f[:, None] > 0, f[:, None], i[None, :]))


# ----------------------------------------------------------------------
# reduce/: sum, prod and mean (task red-sum), var and std (task red-var),
# cumsum and cumprod (task red-cum; reduce_spec.lua)

# around the blocks and splits of the pairwise sum
REDUCE_LENGTHS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 71,
                  127, 128, 129, 136, 255, 256, 257, 511, 1000, 1001, 2047,
                  3000]
# more than two pieces of the walk of cumsum
CUM_LENGTH = 1100


def reduce_files(out):
    """Random values of magnitudes 2^-11 ... 2^11, whose sums depend on
    the order: float.npy, complex.npy, int.npy (int64, all bits) and
    bool.npy, 3000 each; lengths.npy; per function and dtype the values
    for the first n elements, n from lengths.npy. NumPy computes them from
    1-D arrays, so every one is pairwise. The mean of complex values is
    np.sum with each part divided by n: np.mean multiplies by 1 / n there,
    which rounds twice; var and std of complex values start from this mean.
    Both have ddof = 1, var0 has NumPy's default 0. cumsum and cumprod are
    those of the first 1100 elements."""
    d = os.path.join(out, "reduce")
    rng = np.random.Generator(np.random.PCG64(277))

    def part():
        x = (0.5 + rng.random(3000)) * 2.0**rng.integers(-10, 11, 3000)
        return np.where(rng.random(3000) < 0.5, -x, x)

    data = {"float": part(), "complex": (part() + 1j * part()) / 12,
            "int": rng.integers(-2**63, 2**63, 3000, dtype=np.int64),
            "bool": rng.random(3000) < 0.5}

    def mean(a):
        if a.dtype != np.complex128:
            return np.mean(a)
        s = np.sum(a)
        return complex(s.real / np.float64(len(a)),
                       s.imag / np.float64(len(a)))

    def var(a, ddof=1):
        if a.dtype != np.complex128:
            return np.var(a, ddof=ddof)
        x = a - mean(a)
        return np.sum(x.real**2 + x.imag**2) / np.float64(
            max(len(a) - ddof, 0))

    # the product of all ones, so that the one of bool is not always 0
    data["bool"][:9] = True
    save(os.path.join(d, "lengths.npy"), np.array(REDUCE_LENGTHS))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")         # too few elements
        for name, a in data.items():
            save(os.path.join(d, name + ".npy"), a)
            for op, fn in (("sum", np.sum), ("prod", np.prod),
                           ("mean", mean), ("var", var),
                           ("var0", lambda x: var(x, 0)),
                           ("std", lambda x: np.sqrt(var(x)))):
                save(os.path.join(d, "%s_%s.npy" % (name, op)),
                     np.array([fn(a[:n]) for n in REDUCE_LENGTHS]))
            for op, fn in (("cumsum", np.cumsum), ("cumprod", np.cumprod)):
                save(os.path.join(d, "%s_%s.npy" % (name, op)),
                     fn(a[:CUM_LENGTH]))


# ----------------------------------------------------------------------
# minmax/: min, max, all, any and count (task red-minmax), minloc and
# maxloc (task red-loc; reduce_spec.lua)

# around the 64 partial results of min and max of floats
MINMAX_LENGTHS = [1, 2, 3, 16, 63, 64, 65, 127, 128, 129, 130, 191, 192, 193,
                  194, 299, 301, 400, 900, 901, 1001]


def minmax_files(out):
    """<dtype>.npy, 1001 elements of each dtype: random values whose range
    grows with the index, so that the extremes change; zeros among them from
    index 300 on, one NaN at index 900 of the floats, and for bool true up
    to index 299. lengths.npy; <dtype>_count.npy, _min.npy, _max.npy,
    _minloc.npy and _maxloc.npy (np.argmin and np.argmax counted from 1; the
    last four not for the complex dtypes), and bool_all.npy and bool_any.npy
    (any of the elements inverted): the values for the first n elements, n
    from lengths.npy. No zero is negative, because NumPy may give either of
    two equal elements in min and max."""
    d = os.path.join(out, "minmax")
    rng = np.random.Generator(np.random.PCG64(278))
    n = 1001
    grow = np.arange(1, n + 1) / n

    def write(name, a):
        save(os.path.join(d, name + ".npy"), a)
        ops = [("count", np.count_nonzero)]
        if a.dtype.kind != "c":
            ops += [("min", np.min), ("max", np.max),
                    ("minloc", lambda x: np.argmin(x) + 1),
                    ("maxloc", lambda x: np.argmax(x) + 1)]
        if name == "bool":
            ops += [("all", np.all), ("any", lambda x: np.any(~x))]
        for op, fn in ops:
            save(os.path.join(d, "%s_%s.npy" % (name, op)),
                 np.array([fn(a[:k]) for k in MINMAX_LENGTHS]))

    save(os.path.join(d, "lengths.npy"), np.array(MINMAX_LENGTHS))
    zeros = (np.arange(n) >= 300) & (rng.random(n) < 0.2)
    write("bool", (np.arange(n) < 300) | (rng.random(n) < 0.5))
    for name in ("int8", "uint8", "int16", "uint16", "int32", "uint32",
                 "int64"):
        info = np.iinfo(name)
        x = rng.uniform(0.01 if info.min == 0 else -1, 1, n) * grow
        a = np.array([int(v * info.max) for v in x], dtype=name)
        a[zeros] = 0
        write(name, a)
    for name in ("float32", "float64", "complex64", "complex128"):
        x = rng.uniform(-1, 1, n) * grow * 1e6
        x[zeros] = 0.0
        x[900] = np.nan
        if name.startswith("complex"):
            x = x + 1j * np.where(rng.random(n) < 0.5, 0.0, x)
        write(name, x.astype(name))


# ----------------------------------------------------------------------
# omit/: the reductions with {nan = "omit"} (task red-options;
# reduce_spec.lua)

def omit_files(out):
    """float.npy and complex.npy, 3000 random values as in reduce/, of which
    the first three and a quarter of the others are NaN (a complex one in
    one of its parts or in both); lengths.npy, those of reduce/ without 0;
    <kind>_<function>.npy, the values for the first n elements, n from
    lengths.npy: np.nansum and so on, var and std with ddof = 1, count of
    the elements that are not NaN. minloc and maxloc count from 1 and are 0
    where every element is NaN (np.nanargmin raises an error there). The
    mean and var of complex values are computed as in reduce_files."""
    d = os.path.join(out, "omit")
    rng = np.random.Generator(np.random.PCG64(282))
    lengths = REDUCE_LENGTHS[1:]

    def part():
        x = (0.5 + rng.random(3000)) * 2.0**rng.integers(-10, 11, 3000)
        return np.where(rng.random(3000) < 0.5, -x, x)

    gone = (rng.random(3000) < 0.25) | (np.arange(3000) < 3)
    where = rng.integers(0, 3, 3000)
    f, z = part(), (part() + 1j * part()) / 12
    f[gone] = NAN
    z.real[gone & (where != 1)] = NAN
    z.imag[gone & (where != 0)] = NAN

    def zmean(a):
        s, n = np.nansum(a), np.float64(np.count_nonzero(~np.isnan(a)))
        return complex(s.real / n, s.imag / n)

    def zvar(a):
        x = np.where(np.isnan(a), 0, a - zmean(a))
        n = np.count_nonzero(~np.isnan(a))
        return np.sum(x.real**2 + x.imag**2) / np.float64(max(n - 1, 0))

    def loc(fn):
        return lambda a: 0 if np.isnan(a).all() else fn(a) + 1

    def count(a):
        return np.count_nonzero(a[~np.isnan(a)])

    both = [("sum", np.nansum), ("prod", np.nanprod), ("count", count)]
    real = [("mean", np.nanmean), ("var", lambda a: np.nanvar(a, ddof=1)),
            ("std", lambda a: np.nanstd(a, ddof=1)), ("min", np.nanmin),
            ("max", np.nanmax), ("minloc", loc(np.nanargmin)),
            ("maxloc", loc(np.nanargmax))]
    spread = [("mean", zmean), ("var", zvar),
              ("std", lambda a: np.sqrt(zvar(a)))]
    save(os.path.join(d, "lengths.npy"), np.array(lengths))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")         # nothing left
        for name, a, ops in (("float", f, both + real),
                             ("complex", z, both + spread)):
            save(os.path.join(d, name + ".npy"), a)
            for op, fn in ops:
                save(os.path.join(d, "%s_%s.npy" % (name, op)),
                     np.array([fn(a[:n]) for n in lengths]))


# ----------------------------------------------------------------------
# sort/: sort, argsort, unique, searchsorted and diff (task sel-sort;
# sort_spec.lua)

def sort_files(out):
    """<dtype>.npy, 500 elements of each real dtype, every value about three
    times, and four NaN among the floats; no zero is negative here, because
    np.unique may give either of two equal elements. <dtype>_sort.npy and
    _argsort.npy (kind="stable"; from 1), _unique.npy, _values.npy: 200
    values to look for in the sorted array, and _search.npy: their places,
    side "left" in the first column, "right" in the second.

    matrix.npy, 40 x 25 values of float64 with equal ones, zeros of both
    signs, infinities and NaN; matrix_sort1.npy, _argsort1.npy, _diff1.npy
    and the same with 2: along its first and its second axis. int64_diff.npy
    and bool_diff.npy, the differences in int64."""
    d = os.path.join(out, "sort")
    rng = np.random.Generator(np.random.PCG64(283))
    for name in ("bool", "int8", "uint8", "int16", "uint16", "int32",
                 "uint32", "int64", "float32", "float64"):
        if name == "bool":
            pool = np.array([False, True])
        elif name.startswith("float"):
            pool = (rng.uniform(-1, 1, 170)
                    * 10.0**rng.integers(-5, 6, 170)).astype(name)
            pool[:3] = 0.0, np.inf, -np.inf
        else:
            info = np.iinfo(name)
            pool = rng.integers(info.min, info.max, 170, name, True)
            pool[:3] = 0, info.min, info.max
        x = rng.choice(pool, 500)
        # half of them elements, the others mostly between two elements
        v = np.concatenate([rng.choice(pool, 100),
                            (rng.choice(pool, 100) * 0.5).astype(name)])
        if name.startswith("float"):
            x[[7, 100, 101, 499]] = NAN
            v[:2] = NAN
            v[v == 0] = 0.0
        a = np.sort(x, kind="stable")
        for part, r in (("", x), ("_sort", a),
                        ("_argsort", np.argsort(x, kind="stable") + 1),
                        ("_unique", np.unique(x)), ("_values", v),
                        ("_search", np.stack(
                            [np.searchsorted(a, v, side) + 1
                             for side in ("left", "right")], axis=1))):
            save(os.path.join(d, name + part + ".npy"), r)
        if name == "bool":
            save(os.path.join(d, "bool_diff.npy"), np.diff(x.astype("int64")))
        elif name == "int64":
            save(os.path.join(d, "int64_diff.npy"), np.diff(x))
    m = np.round(rng.normal(0, 3, (40, 25)), 1)
    m[rng.random((40, 25)) < 0.1] = 0.0
    m[rng.random((40, 25)) < 0.1] = -0.0
    m[rng.random((40, 25)) < 0.05] = NAN
    m[3, 4], m[20, 4], m[3, 20] = np.inf, -np.inf, -np.inf
    save(os.path.join(d, "matrix.npy"), m)
    with np.errstate(invalid="ignore"):
        for axis in (0, 1):
            for part, r in (("sort", np.sort(m, axis, "stable")),
                            ("argsort", np.argsort(m, axis, "stable") + 1),
                            ("diff", np.diff(m, axis=axis))):
                save(os.path.join(d, "matrix_%s%d.npy" % (part, axis + 1)), r)


def select_files(out):
    """Everything in column order, as numlu counts: <dtype>.npy, 8 x 13
    values of every dtype; idx.npy, 30 x 4 indices from 1 into all elements,
    some of them twice; rows.npy and cols.npy, 20 indices along each axis.
    <dtype>_take.npy, _rows.npy and _cols.npy: the elements, rows and columns
    there; _put.npy: the array after the elements of _take in reverse went to
    idx.npy (the last one stays).

    mask.npy, 8 x 13, about a third true; <dtype>_pack.npy: the elements where
    it is true; <dtype>_fill.npy: the array with its first element written
    there, <dtype>_assign.npy: with its columns in reverse order.
    nonzero.npy: the two indices of the true elements as columns, linear.npy:
    their places among all elements."""
    d = os.path.join(out, "select")
    rng = np.random.Generator(np.random.PCG64(284))
    shape = (8, 13)
    idx = rng.integers(0, 104, (30, 4))
    rows, cols = rng.integers(0, 8, 20), rng.integers(0, 13, 20)
    mask = rng.random(shape) < 0.35
    for name, x in (("idx", idx + 1), ("rows", rows + 1), ("cols", cols + 1),
                    ("mask", mask)):
        save(os.path.join(d, name + ".npy"), x)
    j, i = np.nonzero(mask.T)
    save(os.path.join(d, "nonzero.npy"), np.stack([i + 1, j + 1], axis=1))
    save(os.path.join(d, "linear.npy"),
         np.flatnonzero(mask.ravel(order="F")) + 1)
    for name in ("bool", "int8", "uint8", "int16", "uint16", "int32",
                 "uint32", "int64", "float32", "float64", "complex64",
                 "complex128"):
        if name == "bool":
            x = rng.random(shape) < 0.5
        elif name.startswith("complex"):
            x = (rng.normal(size=shape)
                 + 1j * rng.normal(size=shape)).astype(name)
        elif name.startswith("float"):
            x = rng.normal(size=shape).astype(name)
            x[1, 2], x[5, 7], x[0, 0] = -0.0, np.inf, NAN
        else:
            info = np.iinfo(name)
            x = rng.integers(info.min, info.max, shape, name, True)
        flat = x.ravel(order="F")
        some = flat[idx]
        put = flat.copy()
        for to, v in zip(idx.ravel(order="F"), some.ravel(order="F")[::-1]):
            put[to] = v
        fill, assign = x.copy(), x.copy()
        fill[mask] = x[0, 0]
        np.copyto(assign, x[:, ::-1], where=mask)
        for part, r in (("", x), ("_take", some), ("_rows", x[rows]),
                        ("_cols", x[:, cols]),
                        ("_put", put.reshape(shape, order="F")),
                        ("_pack", x.T[mask.T]), ("_fill", fill),
                        ("_assign", assign)):
            save(os.path.join(d, name + part + ".npy"), r)


# ----------------------------------------------------------------------
# linalg/: the products (task linalg-products, linalg_spec.lua)

def linalg_files(out):
    """Random values of magnitudes 2^-6 ... 2^6, per kind (float, complex)
    the matrices a (23 x 17) and b (17 x 19) and the vectors x (23),
    y (17), u and v (3), with the results: a_b, a_y and x_a of matmul, x_y
    of outer, u_v of cross, and the values.npy of dot(y, b[:, 0]),
    vdot(y, b[:, 0]) and trace(a). matmul, dot and vdot are computed in
    long double and then rounded, without BLAS, and the complex products of
    outer and cross are written out, because NumPy computes them with FMA
    where the processor has it: the files do not depend on the
    processor."""
    d = os.path.join(out, "linalg")
    rng = np.random.Generator(np.random.PCG64(296))

    def real(*shape):
        x = (0.5 + rng.random(shape)) * 2.0**rng.integers(-6, 7, shape)
        return np.where(rng.random(shape) < 0.5, -x, x)

    for name, dtype, wide in (("float", np.float64, np.longdouble),
                              ("complex", np.complex128, np.clongdouble)):
        def some(*shape):
            x = real(*shape)
            return x + 1j * real(*shape) if dtype == np.complex128 else x

        def exact(fn, p, q):
            return np.asarray(fn(p.astype(wide), q.astype(wide)),
                              dtype=dtype)

        def times(p, q):
            if dtype != np.complex128:
                return p * q
            return (p.real * q.real - p.imag * q.imag
                    + 1j * (p.real * q.imag + p.imag * q.real))

        a, b = some(23, 17), some(17, 19)
        x, y, u, v = some(23), some(17), some(3), some(3)
        u_v = (times(np.roll(u, -1), np.roll(v, -2))
               - times(np.roll(u, -2), np.roll(v, -1)))
        assert np.allclose(np.outer(x, y), times(x[:, None], y), 1e-15)
        assert np.allclose(np.cross(u, v), u_v, 1e-13)
        values = [exact(np.dot, y, b[:, 0]), exact(np.vdot, y, b[:, 0]),
                  np.trace(a)]
        for part, r in (("a", a), ("b", b), ("x", x), ("y", y), ("u", u),
                        ("v", v), ("a_b", exact(np.matmul, a, b)),
                        ("a_y", exact(np.matmul, a, y)),
                        ("x_a", exact(np.matmul, x, a)),
                        ("x_y", times(x[:, None], y)), ("u_v", u_v),
                        ("values", np.array(values))):
            save(os.path.join(d, "%s_%s.npy" % (name, part)),
                 np.asfortranarray(r))


def eliminate(a, b):
    """The solution of a x = b and the determinant of a."""
    a, b, n, det = a.copy(), b.copy(), len(a), 1
    for k in range(n):
        p = k + np.argmax(np.abs(a[k:, k]))
        if p != k:
            a[[k, p]], b[[k, p]], det = a[[p, k]], b[[p, k]], -det
        det = det * a[k, k]
        b[k], a[k] = b[k] / a[k, k], a[k] / a[k, k]
        for i in range(n):
            if i != k:
                b[i], a[i] = b[i] - a[i, k] * b[k], a[i] - a[i, k] * a[k]
    return b, det


def solve_files(out):
    """Linear systems (task linalg-solve, solve_spec.lua), per kind (float,
    complex): square (12 x 12) and sides (12 x 3) with the solution square_x,
    the inverse square_inv, the determinant square_det and the third power
    square_cube; tall (20 x 6) and tall_sides (20 x 2) with the least-squares
    solution tall_x, the sums of the squared deviations tall_res and the
    pseudoinverse tall_pinv. Computed by elimination in long double and then
    rounded, without LAPACK, whose last digits depend on the processor, and
    compared with NumPy's results here."""
    d = os.path.join(out, "linalg")
    rng = np.random.Generator(np.random.PCG64(298))

    for name, dtype, wide in (("float", np.float64, np.longdouble),
                              ("complex", np.complex128, np.clongdouble)):
        def some(*shape):
            x = rng.integers(-999, 1000, shape) / 128
            if dtype == np.complex128:
                x = x + 1j * rng.integers(-999, 1000, shape) / 128
            return x.astype(wide)

        a, b = some(12, 12), some(12, 3)
        t, u = some(20, 6), some(20, 2)
        x, det = eliminate(a, b)
        inv = eliminate(a, np.eye(12, dtype=wide))[0]
        th = t.conj().T
        gram = np.matmul(th, t)
        fit = eliminate(gram, np.matmul(th, u))[0]
        off = np.matmul(t, fit) - u
        parts = {
            "square": a, "sides": b, "square_x": x, "square_inv": inv,
            "square_det": np.array([det]),
            "square_cube": np.matmul(np.matmul(a, a), a), "tall": t,
            "tall_sides": u, "tall_x": fit,
            "tall_res": np.sum(off.real**2 + off.imag**2, axis=0),
            "tall_pinv": eliminate(gram, th)[0]}
        parts = {k: v.astype(np.float64 if k == "tall_res" else dtype)
                 for k, v in parts.items()}
        a, t = parts["square"], parts["tall"]
        theirs = np.linalg.lstsq(t, parts["tall_sides"], rcond=None)
        for part, r in (
                ("square_x", np.linalg.solve(a, parts["sides"])),
                ("square_inv", np.linalg.inv(a)),
                ("square_det", [np.linalg.det(a)]),
                ("square_cube", np.linalg.matrix_power(a, 3)),
                ("tall_x", theirs[0]), ("tall_res", theirs[1]),
                ("tall_pinv", np.linalg.pinv(t))):
            assert np.allclose(parts[part], r, 1e-10, 1e-12), part
        for part, r in parts.items():
            save(os.path.join(d, "%s_%s.npy" % (name, part)),
                 np.asfortranarray(r))


def factor_files(out):
    """Decompositions (task linalg-factor, factor_spec.lua) of the matrices
    tall of solve_files, per kind: tall_p, tall_l and tall_u with
    tall = P L U; gram = tall^H tall, exact in float64, and gram_chol, its
    lower Cholesky factor, whose conjugate transpose is the R of tall with a
    positive diagonal. Computed in long double like solve_files and compared
    with the results of SciPy and NumPy here."""
    d = os.path.join(out, "linalg")
    for name, dtype, wide in (("float", np.float64, np.longdouble),
                              ("complex", np.complex128, np.clongdouble)):
        t = np.load(os.path.join(d, name + "_tall.npy"))
        m, n = t.shape
        a, p = t.astype(wide), np.arange(m)
        for k in range(n):
            # LAPACK takes the largest |re| + |im|
            size = np.abs(a[k:, k].real) + np.abs(a[k:, k].imag)
            i = k + np.argmax(size)
            assert np.sum(size == size[i - k]) == 1
            a[[k, i]], p[[k, i]] = a[[i, k]], p[[i, k]]
            a[k + 1:, k] = a[k + 1:, k] / a[k, k]
            a[k + 1:, k + 1:] -= np.multiply.outer(a[k + 1:, k], a[k, k + 1:])
        lower = np.tril(a, -1) + np.eye(m, n, dtype=wide)
        upper = np.triu(a[:n])
        g = np.matmul(t.conj().T.astype(wide), t.astype(wide))
        chol = np.zeros((n, n), wide)
        for j in range(n):
            rest = g[j:, j] - np.matmul(chol[j:, :j], chol[j, :j].conj())
            chol[j:, j] = rest / np.sqrt(rest[0].real)
        parts = {"tall_p": np.eye(m)[:, p],
                 "tall_l": lower.astype(dtype), "tall_u": upper.astype(dtype),
                 "gram": g.astype(dtype), "gram_chol": chol.astype(dtype)}
        assert np.array_equal(parts["gram"].astype(wide), g)
        for part, r in zip(("tall_p", "tall_l", "tall_u"),
                           scipy.linalg.lu(t)):
            assert np.allclose(parts[part], r, 1e-10, 1e-12), part
        r = np.linalg.cholesky(parts["gram"])
        assert np.allclose(parts["gram_chol"], r, 1e-10, 1e-12)
        r = np.linalg.qr(t)[1]
        r = r * (np.abs(np.diag(r)) / np.diag(r))[:, None]
        assert np.allclose(parts["gram_chol"].conj().T, r, 1e-10, 1e-12)
        for part, r in parts.items():
            save(os.path.join(d, "%s_%s.npy" % (name, part)),
                 np.asfortranarray(r))


def eigenpairs(a, near):
    """The eigenvalues of the long double matrix a next to those in near and
    the eigenvectors, columns of length 1 whose largest element is real and
    positive. By inverse iteration in long double. Only three decimals of
    near are used, so the result does not depend on the library it is from,
    and always the same number of steps is taken."""
    n, values, vectors = len(a), [], []
    size = np.max(np.abs(a))
    for start in near:
        w, v = np.round(start, 3).astype(a.dtype), np.ones((n, 1), a.dtype)
        for _ in range(12):
            if np.max(np.abs(np.matmul(a, v) - w * v)) < 1e-17 * size:
                break
            y = eliminate(a - w * np.eye(n, dtype=a.dtype), v)[0]
            length = np.sum(y.real**2 + y.imag**2)
            w = w + np.sum(y.conj() * v) / length
            v = y / np.sqrt(length)
        assert np.max(np.abs(np.matmul(a, v) - w * v)) < 1e-16 * size
        size_v = np.sort(np.abs(v[:, 0]))
        assert size_v[-1] > 1.0001 * size_v[-2]
        big = v[np.argmax(np.abs(v[:, 0])), 0]
        values.append(w)
        vectors.append(v[:, 0] * (np.abs(big) / big))
    return np.array(values), np.array(vectors).T


def eigen_files(out):
    """Eigenvalues and singular values (task linalg-eig-svd, eigen_spec.lua)
    of the matrices square and tall of solve_files, per kind: square_w and
    square_v with square v = v diag(w), complex128, by the real part and then
    the imaginary part; tall_s, tall_left and tall_right with tall = left
    diag(s) right^H, from the eigenvalues of tall^H tall, and the largest
    element of every column of right is positive. Computed in long double and
    compared with NumPy's results here."""
    d = os.path.join(out, "linalg")
    for name, dtype, wide in (("float", np.float64, np.longdouble),
                              ("complex", np.complex128, np.clongdouble)):
        a, t = (np.load(os.path.join(d, "%s_%s.npy" % (name, part)))
                for part in ("square", "tall"))
        theirs = np.linalg.eigvals(a)
        theirs = theirs[np.lexsort((theirs.imag, np.round(theirs.real, 6)))]
        w, v = eigenpairs(a.astype(np.clongdouble), theirs)
        assert np.allclose(w, theirs, 1e-10, 1e-12)
        tw = t.astype(wide)
        u, s, vh = np.linalg.svd(t, full_matrices=False)
        squares, right = eigenpairs(np.matmul(tw.conj().T, tw), s * s)
        root = np.sqrt(squares.real)
        left = np.matmul(tw, right) / root
        assert np.allclose(root, s, 1e-10, 1e-12)
        assert np.allclose(left * root @ right.conj().T, t, 1e-10, 1e-12)
        turn = np.sum(u.conj() * left, axis=0)
        assert np.allclose(u * turn, left, 1e-10, 1e-12)
        assert np.allclose(vh.conj().T * turn, right, 1e-10, 1e-12)
        parts = {"square_w": w.astype(np.complex128),
                 "square_v": v.astype(np.complex128),
                 "tall_s": root.astype(np.float64),
                 "tall_left": left.astype(dtype),
                 "tall_right": right.astype(dtype)}
        for part, r in parts.items():
            save(os.path.join(d, "%s_%s.npy" % (name, part)),
                 np.asfortranarray(r))


def norm_files(out):
    """Norms (task linalg-norms, norm_spec.lua) of the matrix tall of
    solve_files, per kind: tall_norms with the largest column sum, the
    largest row sum, the Frobenius norm, the sum and the largest of the
    magnitudes. Computed in long double and compared with NumPy's results
    here. The 2-norm and the condition number are in tall_s."""
    d = os.path.join(out, "linalg")
    for name, wide in (("float", np.longdouble), ("complex", np.clongdouble)):
        t = np.load(os.path.join(d, name + "_tall.npy"))
        w = t.astype(wide)
        size = np.sqrt(w.real**2 + w.imag**2)
        norms = np.array([np.max(np.sum(size, axis=0)),
                          np.max(np.sum(size, axis=1)),
                          np.sqrt(np.sum(size**2)), np.sum(size),
                          np.max(size)]).astype(np.float64)
        flat = t.ravel()
        theirs = [np.linalg.norm(t, 1), np.linalg.norm(t, np.inf),
                  np.linalg.norm(t), np.linalg.norm(flat, 1),
                  np.linalg.norm(flat, np.inf)]
        assert np.allclose(norms, theirs, 1e-13, 0)
        save(os.path.join(d, name + "_tall_norms.npy"), norms)


GROUPS = [npy_files, create_files, compare_files, arith_files, own_files,
          vml_files, vmlz_files, mask_files, reduce_files, minmax_files,
          omit_files, sort_files, select_files, linalg_files,
          solve_files, factor_files, eigen_files, norm_files]


# ----------------------------------------------------------------------

def pinned_versions():
    """The versions of requirements.txt as {name: version}."""
    pins = {}
    with open(REQUIREMENTS) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line:
                name, version = line.split("==")
                pins[name.strip().lower()] = version.strip()
    return pins


def generate(out):
    """Write every group and the manifest into out; returns the list of
    files relative to out."""
    del WRITTEN[:]
    for group in GROUPS:
        group(out)
    files = sorted(os.path.relpath(f, out).replace(os.sep, "/")
                   for f in WRITTEN)
    if len(set(files)) != len(files):
        sys.exit("gen_reference.py: a file is written twice")
    lines = [
        "# Written by test/data/gen_reference.py - do not edit.",
        "# The versions the reference data were generated with:",
        "numpy " + np.__version__,
        "scipy " + scipy.__version__,
        "# SHA-256, size in bytes and path (relative to test/data) of",
        "# every generated file:",
    ]
    for rel in files:
        with open(os.path.join(out, rel), "rb") as f:
            data = f.read()
        lines.append("%s %d %s" % (hashlib.sha256(data).hexdigest(),
                                   len(data), rel))
    with open(os.path.join(out, "manifest.txt"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return files + ["manifest.txt"]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--check", action="store_true",
                   help="compare with the files in the repository")
    args = p.parse_args()

    pins = pinned_versions()
    used = {"numpy": np.__version__, "scipy": scipy.__version__}
    for name, version in used.items():
        if pins.get(name) != version:
            sys.exit("gen_reference.py: %s %s, but requirements.txt pins "
                     "%s; use the venv of tools/linux-deps.sh"
                     % (name, version, pins.get(name)))

    if not args.check:
        files = generate(HERE)
        print("gen_reference.py: %d files written" % len(files))
        return
    with tempfile.TemporaryDirectory() as tmp:
        files = generate(tmp)
        bad = [f for f in files
               if not os.path.exists(os.path.join(HERE, f))
               or not filecmp.cmp(os.path.join(tmp, f),
                                  os.path.join(HERE, f), shallow=False)]
    if bad:
        sys.exit("gen_reference.py: differs from the repository:\n  "
                 + "\n  ".join(bad))
    print("gen_reference.py: %d files as in the repository" % len(files))


if __name__ == "__main__":
    main()
