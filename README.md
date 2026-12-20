# numlu

N-D arrays for Lua 5.5: a lean, NumPy-like array package for the [OneLuaPro](https://github.com/OneLuaPro) distribution, built on Intel oneMKL (BLAS, LAPACK, VML, VSL, DFTI).

> **Status:** under development, not usable yet. The design is complete and reviewed, and phase 0 (validation) is done, with its results in [doc/DESIGN.md](doc/DESIGN.md), section 16; the code of numlu itself starts with phase 1 (core). [PLAN.md](PLAN.md) shows the current state task by task.

## Goals

- Arrays of any dimension: computing in `float64` and `complex128`, `int64` and `bool` as helper types, the smaller integer and float types for storage; 1-based indexing and column-major order (Fortran, MATLAB, LAPACK), views with strides, slicing and strict broadcasting.
- Linear algebra first (`numlu.blas`, `numlu.lapack`, `numlu.linalg`), then measurement-data analysis (`numlu.stats`, `numlu.random`, `numlu.io` with npy, CSV and MAT files), then signal processing (`numlu.fft`, `numlu.signal`).
- Familiar to NumPy users, but not NumPy-compatible: every deviation is listed on the documentation page "numlu for NumPy users".
- Arrays can be passed between lanes without copying the data (the lanes share the memory); complex scalars are [lcomplex](https://github.com/OneLuaPro/lcomplex) values.
- A public C API for other C modules.

## Documents

| File | Content |
|---|---|
| [doc/DESIGN.md](doc/DESIGN.md) | Architecture and design with the full decision log (`#n`) |
| [doc/API.md](doc/API.md) | API catalog: every public function with signature, phase and log number |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Coding guidelines (`G<n>`), file layout, commit messages, workflow |
| [PLAN.md](PLAN.md) | Implementation plan from the first task to version 1.0; replaces a changelog |

The user documentation is built with ldoc from `doc/ldoc/` (configuration, style and the manual pages "Introduction", "numlu for NumPy users", "Slicing and broadcasting", "numlu and lanes" and "The C API") and from the ldoc blocks of the sources; it grows with the code.

## Building

numlu is built with CMake (3.31 or newer) and Intel oneAPI on Windows x64, as part of the OneLuaPro superbuild or on its own; the C sources are portable C11 and also build on Linux with gcc and clang for sanitizer runs. Prerequisites: Lua 5.5 from [OneLuaPro/lua](https://github.com/OneLuaPro/lua) (found through `find_package(liblua CONFIG)` and `-DLUA_HINTS=<prefix>`, default `c:/Apps` on Windows; its interpreter runs the kernel generator), Intel oneMKL (linked statically; found through the oneAPI environment `setvars` or `-DMKL_DIR=<prefix>/lib/cmake/mkl`) and, at run time, lcomplex. ldoc, busted (whose interpreter runs the Lua-side tests, next to lcomplex and lanes), luacheck and the Lua interpreter of the validation programs are taken only from `<CMAKE_INSTALL_PREFIX>/bin` and only when an option needs them, never from `PATH`; without `-DCMAKE_INSTALL_PREFIX` numlu installs into the Lua prefix. The build options are described in [doc/DESIGN.md](doc/DESIGN.md), section 14; they are added step by step in phase 0. `-DNUMLU_BUILD_VALIDATION=ON` builds the phase-0 validation programs in `validation/`; `cmake --build <build> --target val-lanes` runs the lanes measurements with the Lua of the install prefix, `--target val-gc` those of the threshold GC, `--target val-mkl-link` those of static MKL in a module, `--target val-submodule` those of the submodules, `--target val-lcomplex` those of lcomplex with numlu's complex formulas, `--target val-strides` those of BLAS and VML with negative and large increments, `--target val-foreign` those of foreign buffers whose owner module is unloaded before the last reference, `--target val-iter` those of elementwise functions on strided views, `--target val-gen` those of the kernel generator and its build chain, `--target val-mkl-threads` those of MKL in many lanes started one after another, `--target val-nan` those of the floating-point model (NaN, contraction to FMA, subnormal numbers), `--target val-vml-mode` those of VML's modes per thread and per call, `--target val-require` those of simultaneous `require` and the once function, `--target val-lapack-nan` those of the LAPACK drivers with NaN and Inf. The module itself, `numlu.dll` (`numlu.so` on Linux), lands in `src/binding/` of the build directory. `-DNUMLU_BUILD_TESTS=ON` builds the C tests in `test/c/` and registers the Lua-side tests in `test/lua/` (busted specs, luacheck, the check of the NumPy reference data in `test/data/`, which `test/data/gen_reference.py` writes on the Linux test stand), which `ctest --test-dir <build> --output-on-failure` runs. `-DNUMLU_BUILD_DOC=ON` builds the documentation into `doc/` of the build directory (start page `index.html`). `cmake --install <build>` installs the module into `lib/lua/5.5`, `numlu/testing.lua` into `share/lua/5.5` and, with the documentation on, the documentation into `share/doc/numlu` of the install prefix; with the tests on, the test `test_install` checks the installation in the build tree. `-DNUMLU_SMOKE_TEST=ON` (switched on by the superbuild) registers the smoke tests in `test/smoke/`, which check the installed module with the interpreter, busted, lcomplex and lanes of the install prefix: after `cmake --install <build>`, `ctest --test-dir <build> -L smoke --output-on-failure` runs them.

On Linux, `sh tools/linux-deps.sh <root>` sets up the test stand: Lua 5.5, lcomplex, lanes, busted, luacheck and ldoc from the OneLuaPro forks, and oneMKL, CMake, NumPy and SciPy from pip, all in fixed versions. Then `. <root>/env.sh` and `cmake -C <root>/numlu-linux.cmake -S . -B <build>` configure numlu against it, and `sh tools/linux-test.sh <root> <work>` builds numlu there with gcc and clang, plain and under the sanitizers (ASan, UBSan, TSan), installs each build into a copy of the test stand's prefix and runs all tests, the smoke tests included.

## History

An earlier attempt (March 2026) stopped before the arithmetic operations. Its state is kept as tag `v0.0-prototype` and branch `legacy`; `main` starts anew.

## License

numlu is released under the MIT license, see [LICENSE](LICENSE). The binary `numlu.dll` will contain oneMKL, linked statically, which is under the Intel Simplified Software License; the license texts are shipped with the binary (see [doc/DESIGN.md](doc/DESIGN.md), section 14).
