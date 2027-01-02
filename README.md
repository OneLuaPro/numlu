# numlu

N-D arrays for Lua 5.5 on Windows and Linux: a lean, NumPy-like array package built on Intel oneMKL (BLAS, LAPACK, VML, VSL, DFTI).

```lua
local numlu = require "numlu"

-- Three channels (rows) with four samples each; -1 marks a failed reading
local U = numlu.array{{1.0, 1.2,  -1, 1.1},
                      {2.0, 2.1, 2.3, 2.2},
                      {0.5,  -1, 0.4, 0.6}}
local gain = numlu.array{{10}, {20}, {100}}  -- one factor per channel

local valid = U:ge(0)                        -- elementwise, a bool array
local y = numlu.where(valid, U * gain, 0/0)
print(y)
--> numlu.array<float64>(3, 4)
-->   10.0  12.0   nan  11.0
-->   40.0  42.0  46.0  44.0
-->   50.0   nan  40.0  60.0

local second = y(2, ":")                     -- a view of row 2, no copy
second:fill(0)                               -- so this writes into y
print(y(":", {1, 4, 2}))                     -- every second column
--> numlu.array<float64>(3, 2)
-->   10.0   nan
-->    0.0   0.0
-->   50.0  40.0
```

> **Status:** under development, version 0.1 is not released yet, and names may still change. Working today: creating, indexing, writing, joining and printing arrays, views and slices, the operators `+ - * / ^ % //` and `& | ~` on arrays, the elementwise functions (arithmetic, rounding, `exp`, `log`, trigonometric and more, real and complex), comparisons and `where`, the reductions `sum`, `prod`, `mean`, `var`, `std`, `min`, `max`, `minloc`, `maxloc`, `all`, `any` and `count`, which can leave out NaN or masked elements, the cumulative functions `cumsum` and `cumprod`, sorting and searching (`sort`, `argsort`, `unique`, `searchsorted`), `diff`, selecting by indices and masks (`take`, `put`, `pack`, `nonzero`, `{mask = M}` of `assign` and `fill`), arrays shared between lanes, the routines of BLAS (`numlu.blas`), the LAPACK routines for linear systems, least squares, eigenvalues, singular values and QR (`numlu.lapack`), the products of `numlu.linalg` (`matmul`, `dot`, `vdot`, `outer`, `cross`, `trace`, `matrix_power`), its solvers (`solve`, `lstsq`, `inv`, `pinv`, `det`) and decompositions (`lu`, `qr`, `cholesky`, `svd`, `eig`, `eigh`), `norm`, `cond` and `rank`, and the C API. Still to come: random numbers, statistics, file formats and FFT. [PLAN.md](PLAN.md) shows the state task by task.

## Goals

- Arrays of any dimension: computing in `float64` and `complex128`, `int64` and `bool` as helper types, the smaller integer and float types for storage; 1-based indexing and column-major order (Fortran, MATLAB, LAPACK), views with strides, slicing and strict broadcasting.
- Linear algebra first (`numlu.blas`, `numlu.lapack`, `numlu.linalg`), then measurement-data analysis (`numlu.stats`, `numlu.random`, `numlu.io` with npy, CSV and MAT files), then signal processing (`numlu.fft`, `numlu.signal`).
- Familiar to NumPy users, but not NumPy-compatible: every deviation is listed on the documentation page "numlu for NumPy users".
- Arrays can be passed between [lanes](https://github.com/OneLuaPro/lanes) without copying the data (the lanes share the memory); complex scalars are [lcomplex](https://github.com/OneLuaPro/lcomplex) values.
- A public C API for other C modules.

## Documents

| File | Content |
|---|---|
| [doc/DESIGN.md](doc/DESIGN.md) | Architecture and design with the full decision log (`#n`) |
| [doc/API.md](doc/API.md) | API catalog: every public function with signature, phase and log number |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Coding guidelines (`G<n>`), file layout, commit messages, workflow, build options and tests |
| [PLAN.md](PLAN.md) | Implementation plan from the first task to version 1.0; replaces a changelog |

The user documentation is built with ldoc from `doc/ldoc/` (configuration, style and the manual pages "Introduction", "numlu for NumPy users", "Slicing and broadcasting", "dtypes and NaN", "Traps", "Fast loops with large arrays", "Linear algebra", "Errors in the data", "numlu and lanes" and "The C API") and from the ldoc blocks of the sources; it grows with the code.

## Building

There are no binary packages yet; numlu is built from source with CMake. It needs:

- a C compiler: Intel oneAPI (`icx`) on Windows x64; gcc, clang or `icx` on Linux x86_64,
- CMake 3.31 or newer,
- Intel oneMKL, which is linked statically into the module,
- Lua 5.5 from [OneLuaPro/lua](https://github.com/OneLuaPro/lua): the standard Lua with a CMake build, whose CMake package numlu looks for (a Lua from another source does not have it),
- [lcomplex](https://github.com/OneLuaPro/lcomplex) 1.2 or newer, which numlu loads for its complex scalars.

The commands below build Lua, lcomplex and numlu into one new directory and leave any other Lua on the computer alone.

### Windows

Install the Build Tools for Visual Studio 2022, Intel oneAPI with the C++ compiler and oneMKL, Git, CMake, Ninja and [pandoc](https://pandoc.org) (for the documentation of lcomplex). Then, in the oneAPI command prompt:

```bat
set PREFIX=C:/Apps/lua55
set CC=icx
set CMAKE_GENERATOR=Ninja

git clone https://github.com/OneLuaPro/lua.git
cmake -S lua -B lua/build -DCMAKE_INSTALL_PREFIX=%PREFIX%
cmake --build lua/build --target install

git clone https://github.com/OneLuaPro/lcomplex.git
cmake -S lcomplex -B lcomplex/build -DLUA_HINTS=%PREFIX% -DCMAKE_INSTALL_PREFIX=%PREFIX%
cmake --build lcomplex/build --target install

git clone https://github.com/OneLuaPro/numlu.git
cmake -S numlu -B numlu/build -DLUA_HINTS=%PREFIX%
cmake --build numlu/build --target install
```

### Linux

Install Git, make, gcc or clang, and Python 3 with its `venv` module. oneMKL and a new enough CMake come from pip here:

```sh
PREFIX=$HOME/lua55
python3 -m venv numlu-venv
. numlu-venv/bin/activate
pip install cmake mkl-static==2026.1.0 mkl-devel==2026.1.0

git clone https://github.com/OneLuaPro/lua.git
cmake -S lua -B lua/build -DCMAKE_INSTALL_PREFIX=$PREFIX
cmake --build lua/build --target install

git clone https://github.com/OneLuaPro/lcomplex.git
cmake -S lcomplex -B lcomplex/build -DLUA_HINTS=$PREFIX -DCMAKE_INSTALL_PREFIX=$PREFIX
cmake --build lcomplex/build --target install

git clone https://github.com/OneLuaPro/numlu.git
cmake -S numlu -B numlu/build -DLUA_HINTS=$PREFIX -DMKL_DIR=$VIRTUAL_ENV/lib/cmake/mkl
cmake --build numlu/build --target install
```

With an installed oneAPI, run `. /opt/intel/oneapi/setvars.sh` instead and leave out the two `mkl` packages and `-DMKL_DIR`. The virtual environment is needed only for building.

### Trying it

`bin/lua` in the new directory finds numlu without any settings:

```
> numlu = require "numlu"
> print(numlu.linspace(0, 1, 5) * 2)
numlu.array<float64>(5)
  0.0  0.5  1.0  1.5  2.0
```

The build options, the tests and the documentation build are described in [CONTRIBUTING.md](CONTRIBUTING.md), section 9.

## Related projects

numlu is developed within [OneLuaPro](https://github.com/OneLuaPro), a portable Lua distribution for Windows, and is planned to be part of it from version 0.1 on.

## History

An earlier attempt (March 2026) stopped before the arithmetic operations. Its state is kept as tag `v0.0-prototype` and branch `legacy`; `main` starts anew.

## License

numlu is released under the MIT license, see [LICENSE](LICENSE). The built module (`numlu.dll`, `numlu.so`) contains oneMKL, linked statically, which is under the Intel Simplified Software License; whoever passes the module on must include Intel's license text. The installation puts it, with the notices of the third-party code in oneMKL and the license of numlu, into `share/doc/numlu/licenses` (see [doc/DESIGN.md](doc/DESIGN.md), section 14).
