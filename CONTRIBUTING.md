# numlu – Contributing and coding guidelines

| | |
|---|---|
| Status | Interview, reviews 1 to 7 and their checks worked in (G1–G41); translated from the German working draft (G42); review 8 (G43); language polish (G44); review 9 (G45, G46); review 10 (G47, G48); review 11 (G49, G50); review 12 (G51); review 13 (G52). The review phase is closed (design section 17); from `repo-skeleton` on these guidelines live in the repository; build base (G53); Linux test stand (G54); validation programs (G55); backend as a static library (G56); API promise and example scripts (G57); data of the example scripts (G58); exported functions as thin wrappers (G59); defects in dependencies (G60); the kernel generator (G61); MKL buffers of ended threads (G62); the floating-point switches and MXCSR (G63); the VML mode constant (G64); the once function (G65); the C test framework (G66); the portability layer (G67); numbers and text (G68); dtypes and complex arithmetic (G69); buffers and status codes (G70) |
| Date | 2026-12-19 |
| Related | [doc/DESIGN.md](doc/DESIGN.md) (architecture and decision log), [doc/API.md](doc/API.md) (API catalog), [PLAN.md](PLAN.md) (implementation plan) |

**Legend:** Everything without a marker is decided; `[open]` means still to be settled. A reference "(design #n)" points to entry n of the decision log in `doc/DESIGN.md`, "(G n)" to the log at the end of this file.

Every rule states its rationale and, where useful, the rejected alternative.

---

## 1. Language

- **English** in the repository: identifiers, comments, error messages, commit messages, README, reference documentation (ldoc), implementation plan, design document with decision log (`doc/DESIGN.md`), API catalog (`doc/API.md`) and these guidelines.
  - Rationale: OneLuaPro is English throughout; numlu is meant for all OneLuaPro users and should allow outside contributions; error messages then match Lua's own.
- Discussions between the maintainer and Claude may be held in German; documents, reviews and changes are written in English only (G42).

## 2. Formatting

- **Emacs is authoritative:** indentation and braces as Emacs (cc-mode, lua-mode or sh-mode) sets them while typing; details below.
  - Rationale: Emacs is the maintainer's main editor; a rule the editor fights on every line will not be kept.
- **Line length at most 80 columns** in C, Lua, CMake and shell code. Markdown files (`README.md`, `PLAN.md`, `CONTRIBUTING.md`, `DESIGN.md`, `API.md`, manual pages) have no fixed wrap: one paragraph or list item per line, so that they wrap cleanly in Typora and on GitHub (G24).
- **Style in detail:** Emacs defaults without own settings (maintainer: GNU Emacs 27.2), that is cc-mode style `gnu` with 2 columns of indentation. Braces as the maintainer has typed them so far: `{` on the same line as `if`/`for`/function head (Emacs does not move it), blocks always with braces.
- **No tabs:** the `.dir-locals.el` in the repository sets `indent-tabs-mode nil` (otherwise Emacs mixes in tabs from 8 columns on, which only look right at tab width 8). Typing habits do not change.
- **`.dir-locals.el`** in the repository root, valid for all Emacs users: `((c-mode . ((c-file-style . "gnu") (c-basic-offset . 2) (indent-tabs-mode . nil) (fill-column . 80))) (lua-mode . ((lua-indent-level . 3) (indent-tabs-mode . nil) (fill-column . 80))) (sh-mode . ((sh-basic-offset . 4) (indent-tabs-mode . nil) (fill-column . 80))))`; `lua-indent-level` and `sh-basic-offset` are set so that Emacs users with their own setting also get 3 or 4 columns. In addition an `.editorconfig` for other editors (C and CMake 2 spaces, Lua 3 spaces, shell scripts 4 spaces, `max_line_length = 80` only for C, Lua, CMake and shell scripts, no limit for Markdown, no tabs, LF, UTF-8, no trailing whitespace).
- **No `.clang-format` as a rule**, because it would conflict with cc-mode in the details. The kernel generator writes directly in the same style. Rejected: automatic formatting with clang-format.

## 3. Naming

**C code: lowerCamelCase with a layer prefix.**

| What | Rule | Example |
|---|---|---|
| Functions and variables | `lowerCamelCase` | `broadcastShapes`, `nDim` |
| Public C API (`numlu.h`) | prefix `numlu_` + lowerCamelCase | `numlu_import` (the only function with a name; everything else is a table entry without prefix, `api->checkArray`) |
| Internal functions across files | prefix per layer (`nl_` core, `be_` backend, `lnl_` binding) + lowerCamelCase | `nl_iterInit`, `be_gemm` |
| Functions used in one file only | `static`, no prefix | `checkAxis` |
| Types | prefix plus capital initial, like `lua_State` | `numlu_Info`, `numlu_Buffer`, `nl_Buffer`, `nl_DType` |
| Macros, constants, enum values | `UPPER_WITH_UNDERSCORE` with prefix | `NL_MAXDIM`, `NL_FLOAT64` |
| Public macros in `numlu.h` (dtype codes, return codes) | prefix `NUMLU_`, fixed numbers as in the design | `NUMLU_FLOAT64`, `NUMLU_OK` |
| Lua functions in the binding | `static int l_<luaname>`, Lua name unchanged | `l_zeros`, `l_matmul`, `l_equal` |

- No suffix `_t` (reserved by POSIX), no names with a leading underscore (reserved in C).
- The Lua-side names keep following the design (NumPy names, Fortran where more precise); lowerCamelCase applies only to C code.
- Rationale: the underscore after the prefix separates module and name clearly, and names get shorter. Rejected: `snake_case` as in the Lua C API (a matter of taste, decided by the maintainer).

## 4. C rules (core, backend, binding)

**Compiler warnings:**
- High warning level everywhere: icx on Windows `/W4`; Linux (gcc/clang, sanitizer runs) `-std=c11 -Wall -Wextra -Wpedantic`. This also catches compiler extensions that the design excludes.
- Warnings as errors only in the development build through the CMake option `NUMLU_WERROR` (on for the maintainer and in the Linux runs, off in the superbuild). Rationale: a new oneAPI version with a new warning should not break the whole OneLuaPro build.
- Suppress warnings only at the affected spot, with a comment, never globally.
- **Floating-point model** is set by numlu itself: `/fp:precise` with icx, never `-ffast-math`; code relies on `isnan` and `x != x` working (design #88). Contraction to FMA is switched off for good; no `fma()` in own kernels (on the base path `/arch:AVX` it is a library call per element); `#pragma STDC FP_CONTRACT ON` is not allowed (design #109, #117). The portability header first sets `#if defined(__clang__)` with `#pragma STDC FP_CONTRACT OFF` (also for icx, which additionally defines `_MSC_VER` on Windows), then `#elif defined(_MSC_VER)` with `#pragma fp_contract(off)` (clang ignores that pragma); gcc gets neither (it warns and does not contract under `-std=c11` anyway). It stops with `#error` when `__FAST_MATH__` is defined or `__FINITE_MATH_ONLY__` is 1. The pragma complements the CMake switch, it does not replace it: under `-ffp-contract=fast` and icx's `/Qfma` it does not hold (design #177, #184, #231; G40, G41). On Windows icx switches contraction off only with `/Qfma-`; it ignores `-ffp-contract=off` there with only a warning (design #231; G63). No code touches the control register MXCSR (FTZ/DAZ); kernels compute with the bits of the calling thread (design #231; G63).

**Error path from bottom to top:**
- Core and backend do not know Lua. Their functions return a status code (`NL_OK`, `NL_ENOMEM`, `NL_ESHAPE`, …, defined only in `src/core/nlstatus.h`, fixed numbers, new ones appended; design #239) and write a message into an error buffer of the caller if needed. No abort, no `exit()`, no console output. (G70)
- Only the binding raises Lua errors. It checks all arguments before it allocates memory; whatever can still fail afterwards is already owned by a Lua object (userdata with `__gc`), so the `longjmp` of `luaL_error` loses nothing. Rationale: in the old numlu this caused silent leaks.
- **Operand references during the core call** (design #107) belong to no Lua object. Between taking and releasing them there is therefore only the core call, and no Lua API call that can raise an error (not even `lua_newuserdatauv` or `lua_pushstring`). The result userdata is created before, and errors are raised only after the release. Together with the reference the helper copies each operand's header (pointer, shape, strides) for the core; after the reference is taken nothing reads the Lua header of an operand again (design #200). The order is: check the arguments; create the result userdata and every buffer of the call; read each operand header again (released: the clear error), because creating them can run a finalizer that calls `free()` on an operand; take the reference and the header copy; core call; release. A view function reads the operand header after the view's userdata exists (design #205). The order is implemented once in a shared helper from `bind-gc`, not again in every binding function. The same helper creates every Lua object and buffer a call needs before the binding fetches an internal object (DFTI cache entry, default generator) or reads the stream of a generator, and nothing is allocated after that (design section 6, rule 3; #196, #199). Exempt are element access and fields (`A[k]`, `A(i, j)` with numbers, `A[k] = v`, `set`, `#A`, `size`, `shape`, `dtype`, `ndim`): they allocate nothing while they hold the data pointer, read the value into a C variable first and push it afterwards (design, section 6; G37). They test the flag "received, not yet charged" too: if it is set, they charge the array and run the threshold test once, before they fetch the data pointer; `bind-lanes` adds this to the helper of `bind-gc` (design #201, #202, #203).
- **Form of error messages:** wrong argument types through `luaL_argerror`/`luaL_check*` (Lua's standard `bad argument #1 to 'add' (...)`; for methods Lua counts `self` correctly itself), all other usage errors with the prefix `numlu.<name>: ` and the shapes/dtypes involved (`numlu.add: shapes (3,4) and (5,4) not broadcastable`). A wrong dtype or shape of an array belongs to the second form (`numlu.lapack.gesv: argument 1 (A) must be float64, got complex128`). In `numlu/testing.lua` assertions work the luassert way (return the result, luassert builds the message); `error(msg, 2)` only for usage errors of the helper functions.
- **int64 arithmetic:** every addition, subtraction, multiplication and negation on int64 elements (e.g. `add`, `sub`, `mul`, `neg`, `abs`, `diff`, `sum`, `prod`, `cumsum`, `cumprod`; `numlu.linalg` computes int64 in float64, design #93) computes through `uint64_t` and converts back like Lua (`l_castS2U`); signed overflow is undefined in C, UBSan would fire otherwise. Applies to the kernel generator too (design #92).
- **Lua stack in the binding** (the most error-prone layer): `luaL_checkstack` before returning a variable number of values (`nonzero`, `maxloc`, `split`); `lua_absindex` for arguments needed across stack changes; foreign userdata only checked through `luaL_testudata`/`luaL_checkudata`; no `lua_tolstring` on table keys during `lua_next`.
- `assert()` only for internal assumptions that correct code never violates (off in the release build); user input is always checked by real code.
- **Non-reentrant functions of the C runtime** are forbidden, because several lanes run through the same DLL at the same time: `strerror`, `strtok`, `localeconv`, `setlocale`, `rand`, `gmtime`/`localtime`, `tmpnam`. Error texts for `numlu.io` through a function of the portability header (`nl_errorText`: `strerror_s` on Windows, `strerror_r` elsewhere); numbers ↔ text only through the portability header (`nl_doubleToText`, `nl_textToDouble`; section 7; G40). (G34, G68)
- **No `restrict`** on pointers of kernel loops: the same view as input and output counts as in-place and reaches the loop without a copy (design, section 5). Applies to the kernel generator too. (G34)
- **Variadic MKL calls** (`DftiCreateDescriptor`, `DftiSetValue`): cast every argument after the parameter name explicitly (`(MKL_LONG)n`, `(double)scale`); an `int` or a literal would be passed as a 32-bit value and read as a 64-bit value. (G34)
- **dtypes and complex values in one place:** sizes, kinds, classes, names, promotion and same_kind come only from `nldtype.h` (`nl_dtype`, `nl_dtypeFromName`, `nl_dtypePromote`, `nl_dtypeSameKind`, `nl_dtypeOfKind`), never from an own `switch` over the codes; the kernel generator takes the same facts from its own table. Complex elements are `nl_Complex` (complex128) and `nl_Complex64` from `nlcomplex.h`, and every complex basic operation in a kernel or on a scalar goes through its inline functions (`nl_cadd`, `nl_csub`, `nl_cmul`, `nl_cdiv`, `nl_cabs` …), never written out again and never through `complex.h` or `_Complex`, so that every place computes the formulas of design section 2 and `(A / B)[k] == A[k] / B[k]` holds (design #45, #177, #238). (G69)
- **Check sizes at compile time:** `_Static_assert(sizeof(MKL_INT) == 8, …)` and `_Static_assert(sizeof(nl_Complex) == sizeof(MKL_Complex16), …)` in the backend; if `MKL_ILP64` is missing in a target, this shows at compile time instead of at the first `gesv`. (G34)
- **Error exit with cleanup:** core and backend functions with several allocations have a single exit (`goto cleanup`) that frees everything and returns the status code. (G34)

**Integer types and overflow:**
- `int64_t` for everything that counts or addresses elements: shape, indices, strides (signed), element counts. This matches Lua's integer, ILP64 (`MKL_INT` = 64 bit) and dtype int64.
- `size_t` only for byte sizes of allocations; `int` only internally for small values (`ndim`, axis numbers, Lua stack indices); `int32_t` at the public C API (design #91), the only exception being the stack index `int idx` as in the Lua C API (design #162).
- Never `long` (32 bit on Windows); no silent conversions between `size_t` and `int64_t`, only through checked helper functions.
- Check overflow wherever user input is multiplied or added (element count from the shape, byte size, offset from index times stride), with the helpers of the portability header (`nl_addOverflow`, `nl_subOverflow`, `nl_mulOverflow`, `nl_sizeAddOverflow`, `nl_sizeMulOverflow`, and `nl_toSize`/`nl_toI64` between `int64_t` and `size_t`; each returns 1 if the result does not fit, like the builtins of gcc and clang, design #236). `numlu.zeros(2^40, 2^40)` gives a clear error instead of an allocation that is too small.
- Rationale: in the old numlu `size_t`, `long long` and `int` were mixed for sizes, and strides were unsigned.

**Memory and global state** (several lanes run through the same DLL at the same time):
- All buffers through `nl_alloc`/`nl_free` from the portability header (`_aligned_malloc`/`_aligned_free` on Windows, `aligned_alloc`/`free` elsewhere; 64-byte alignment; `nl_alloc` rounds the size up to a multiple of 64, as C11 requires for `aligned_alloc`, and returns a valid, freeable pointer also for size 0 (64 bytes internally); accounting for `numlu.memstats()`; `nl_free(p, size)` takes the size that was passed to `nl_alloc`, design #236); no direct `malloc`, `_aligned_malloc`, `mkl_malloc` or `free` anywhere else. No `mkl_malloc`, because the core does not know MKL (design #86). On failure `nl_alloc` calls the "low memory" callback from the calling context once (set by the binding, starts the Lua GC) and tries again; core functions retry nothing themselves (design #101). The threshold GC never runs inside `nl_alloc`, but at the start of the binding function, before data pointers are taken; during the core call the binding holds its own reference to the buffers of all operands (design #107). Small helper storage of fixed bounded size (e.g. `NL_MAXDIM`) may live on the stack.
- The data of arrays live only in buffers of `nlbuffer.h`: `nl_bufferNew` for own memory, `nl_bufferFromForeign` for foreign memory (it calls the release callback exactly once, also when it fails, so its caller never releases foreign memory itself); every holder of a buffer (array header, clone in another lane, operand reference of a core call, handle of the C API) owns one reference, taken with `nl_bufferRetain` and given up with `nl_bufferRelease`, never by changing the count directly; nothing writes into a buffer with `NL_BUFFER_READONLY` (design #239). (G70)
- Ownership is stated in the comment at the function head: pointers are taken over (*owns*) or only borrowed (*borrows*).
- No mutable global state: no `static` variables written at run time, except atomic process-wide counters and constants, and the one-time initialization through the once function of the portability header (idempotent, design #91; its function calls no Lua function and raises nothing, it stores its result and the caller raises, design #233; never an `atomic_flag` test in its place, which lets other threads go on before the initialization has finished). Core and bindings are reentrant: a Lua finalizer can call numlu again during a GC in the middle of a core call (design #107). Settings (`printoptions`, `gcoptions`, default random generator) live per Lua state in the registry.
- Assume no thread state in MKL: VML only through the variants with a mode per call, no `vmlSetMode` setting at load time (design #91). The mode is always the one backend constant `VML_HA | VML_ERRMODE_NOERR | VML_FTZDAZ_OFF`; every part of the mode left at 0 falls back to the thread's setting, without accuracy bits its accuracy (G37), without FTZ/DAZ bits its FTZ/DAZ, and `VML_ERRMODE_IGNORE` would leave a stale error status in the thread (G64). No code calls `vmlSetMode`, `vmlSetErrStatus`, `vmlClearErrStatus` or `vmlSetErrorCallBack`. Own kernels instead of VML for the exactly rounded basic operations, VML for transcendental functions in every layout, never the libm in a generic loop (design #165).
- Every backend function that calls MKL first arms the thread-exit hook of the portability header (one read of a thread-local slot); its callback calls `mkl_thread_free_buffers()` when the thread ends. Statically linked MKL on Windows keeps the buffers of its memory manager for every thread that ever called it (9.2 MB per lane in `val-mkl-threads`; `mkl_core.lib` has a `TlsAlloc` slot without a callback and no `DllMain`), and a lane's thread ends without numlu seeing it: lanes closes the state of a joined lane in the joining thread. Rejected: `mkl_disable_fast_mm()` (19 to 67 % slower on Windows), a function for scripts (design #230). (G62)
- `const` wherever nothing is changed, especially for input arrays, shape and strides.

## 5. Lua rules (`numlu.testing`, tests, generator)

- **Formatting:** Emacs `lua-mode` with default settings (indentation 3 columns), no tabs, 80 columns.
- **Names:** lowerCamelCase for local variables and internal functions, as in the C code. numlu's public Lua names (functions, options such as `keepdims`) keep following the design (NumPy names).
- **Always `local`**, no global variables; modules return a table and set nothing globally.
- **luacheck** with `.luacheckrc` in the repository checks `numlu/testing.lua`, tests and generator (there is no Lua layer, design #87). numlu finds luacheck under `${CMAKE_INSTALL_PREFIX}/bin` (not through `LUA_HINTS`, which in the superbuild holds only Lua; design #88) and runs it as a CTest test only with `NUMLU_BUILD_TESTS`, not in the smoke test of the superbuild (design #112). A clean run is mandatory before every tag.
- **Kernel generator** (G61, design #229): the output depends only on the table, so that it has the same bytes on every system and in every run: no `pairs()` where order reaches the output (Lua seeds its hash order per process), numbers only as decimal integers (`%a` prints differently in the C runtimes), files opened with `"wb"`, no paths, dates or versions in the text. Every file is computed in memory first and written only when its content changed, the stamp last; helper modules are loaded by path with `loadfile` and named in the depfile; errors in `kernels.lua` are reported as `<path>:<line>: <message>` with the whole path (Emacs' compilation mode jumps there; Lua cuts chunk names to 60 characters, so the generator loads the table under the chunk name `kernels.lua` and puts the path back in front of Lua's messages), and every generated kernel carries a comment `/* kernels.lua:<line>: … */`. `kernels.lua` runs in an environment that holds only its declarations; it names them for luacheck with `-- luacheck: read globals …`.
- **luacheck and Lua 5.5:** luacheck 1.2.0 from luarocks crashes at start under Lua 5.5; the fork OneLuaPro/luacheck is used (on Linux through `tools/linux-deps.sh`). Its parser does not know the new syntax yet, so Lua sources in the repository use no `global` declarations and no named varargs (`...args`) until luacheck reads them. `.luacheckrc` sets `std = "lua55"`. (G37)

## 6. Comments and documentation

**The model is OneLuaPro/luasql** (form and structure of the ldoc documentation).

- **Public Lua API** in stand-alone ldoc blocks `/*** … */` (three stars) in C or `--- …` in Lua, text without leading `*`. Every block names the function explicitly (`@function`), parameters and returns (`@tparam`, `@treturn`), errors (`@raise` for `error()`, `@treturn[2] nil` + `@treturn[2] string` for `nil, errmsg`), a `@usage` example and a line "NumPy: … · Fortran: …" with a note on differences from NumPy.
- **Limits of ldoc that shape the form:** ldoc does not parse C code and attaches comments to no C function (hence stand-alone blocks with names); methods only through `@type` sections (`/*** @type array */`, then `@function add`); one `@module` per file (one C or doc file per submodule); multi-line Markdown needs an ldoc newer than 1.5.0 (fix #405, contained in the OneLuaPro fork `v1.5.0-30`).
- **Function/method pairs** (`numlu.add(A, B)` / `A:add(B)`): documented once as a function with "also available as method `A:add(B)`" and only linked in the `@type array` section.
- **Structure:** `doc/ldoc/config.ld` and CSS, manual pages under `doc/ldoc/manual/*.md` (README as start page, "numlu for NumPy users", slicing and broadcasting, lanes, C API), examples under `doc/ldoc/examples/` (the example scripts of design section 15, their data files in `doc/ldoc/examples/data/`, G58; a busted test runs each of them, G57). The CMake option `NUMLU_BUILD_DOC` builds the documentation (ldoc from `${CMAKE_INSTALL_PREFIX}/bin`, design #88; all options in the overview in the design, section 14).
- **Internal C functions:** every non-`static` function with a short comment in the header (purpose, *owns*/*borrows*, status codes). `/*** */` is reserved for ldoc, otherwise `/* */` and `//`.
- **Comments explain the why.** References to design decisions by log number (`// see design #72: strict broadcasting`). `doc/DESIGN.md` holds the full design with its decision log under the same numbers, so that outsiders can resolve the references; it comes into the repository with the patch `repo-skeleton`, and every new decision adds its log entry in the same patch. Model: NumPy's numbered NEPs in `doc/neps/`.
- **Deprecated and provisional:** a function or option that is to be replaced is marked "deprecated" in its ldoc block, with the replacement, and emits the warning of design section 16 (`lua_warning`, once per function and Lua state); what the API promise does not cover yet is marked "provisional". numlu emits no other warnings. (G57)
- No Doxygen (a second tool); the C API gets its own ldoc manual page.
- **Several files per module:** first file `@module numlu`, all further files `@submodule numlu`. The doc blocks of the generated kernels are in `kernels.lua`; the generator writes them out as well, and ldoc also reads the build directory for them.
- **Every new function comes with:** an entry in `kernels.lua` or a binding function, an ldoc block with the NumPy/Fortran line, a busted test with normal, edge and error cases, reference data from NumPy where possible, a line on the migration page if it differs from NumPy, and a line in `doc/API.md` for a new or changed signature in the same patch, including the table "function × dtype class" (`doc/API.md` section 21, design #170; G33).

## 7. Files, license header, build

**File header** in every source file, short form with SPDX; the full MIT text is in `LICENSE` once.

```c
/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/
```

- In Lua files the same text as `--` lines.
- Generated kernel files get the same header plus "Generated by gen_kernels.lua from kernels.lua - do not edit" (no path, no date: the generated files have the same bytes everywhere, G61). The generator writes separate files for core (own loops) and backend (VML calls), so that the separate include paths stay intact.
- `numlu.dll` exports only the `luaopen_*` functions; the C API goes exclusively through the function table. For this every `luaopen_*` function carries the own macro `NL_EXPORT` from the portability header (`__declspec(dllexport)` on Windows, `__attribute__((visibility("default")))` with gcc/clang); `LUAMOD_API` from `luaconf.h` is not suitable, because it is only `extern` on Linux and never an export on Windows. On Linux additionally `-fvisibility=hidden` for the own code and `-Wl,--exclude-libs,ALL`, because the objects from the MKL archives keep their visibility; without the linker switch `numlu.so` exports more than 950 MKL symbols, and with `-fvisibility=hidden` plus `LUAMOD_API` the module does not load at all (measured). A CTest test checks on Linux with `nm -D` that only `luaopen_*` is exported. (G34)
- Every `luaopen_*` function only calls a static function marked `NL_NOINLINE` (portability header: `__attribute__((noinline))`, with MSVC `__declspec(noinline)`) and returns its result. icx with `/Qax` builds processor-specific copies of a function whose loops it vectorizes and exports them together with it (`luaopen_numlu.A`, `.V`, `.a`); the wrapper has no loop and gets no copies. Measured in `val-submodule` on Windows and with `-ax` on Linux; the `nm` test sees such names only in a build with `-ax`. (G59)
- One C file per submodule in the binding: `static` functions of the same name (`l_dot` for `linalg.dot` and `blas.dot`, `l_copy` for `A:copy` and `blas.copy`) are possible only that way, and it fits "one `@module` per file" in ldoc.
- Rejected: the full MIT text in every file (as in lcomplex; unwieldy with many small files).

**Directory layout** following the layers of the design:

```
numlu/
  CMakeLists.txt  LICENSE  README.md  PLAN.md  CONTRIBUTING.md
  .dir-locals.el  .editorconfig  .gitattributes  .gitignore  .luacheckrc
  include/numlu.h          public C API (the only installed header)
  src/port/                portability header (atomics, _wfopen, nl_alloc, overflow checks,
                           numbers ↔ text, error texts)
  src/core/                core, knows neither Lua nor MKL    (nl_*)
  src/backend/             MKL calls                          (be_*)
  src/binding/             Lua binding, luaopen_*             (lnl_*)
  lua/numlu/testing.lua    the only shipped Lua file (luassert)
  tools/gen_kernels.lua    generator + kernels.lua (table)
  tools/linux-deps.sh      dependencies of the Linux build (task build-linux)
  test/lua/*_spec.lua      busted
  test/c/                  CTest for the core (framework nltest.h)
  test/data/               NumPy reference data (.npy) + gen_reference.py,
                           requirements.txt, manifest of the versions
  test/data/mat/           MAT test files from SciPy + LICENSE-scipy.txt
  validation/              phase-0 test programs (regression tests from val-port on),
                           built with NUMLU_BUILD_VALIDATION, run targets val-*
  validation/templates/    templates, added with the task that uses them (G33)
  validation/matlab/       portable cross-check with a real MATLAB (design #169)
  validation/bench/        timing scripts against NumPy (bench-basic, bench-linalg)
  doc/ldoc/                config.ld, CSS, manual/, examples/
  doc/ldoc/examples/data/  data files of the example scripts (byte-exact, G58)
  doc/DESIGN.md            architecture and decision log (G28, G42)
  doc/API.md               API catalog (annex B of the design, G33)
```

- **Portability header and strict C11:** on Linux with `-std=c11` glibc knows neither `fseeko`/`off_t` nor `M_PI`. On Linux CMake sets `_POSIX_C_SOURCE=200809L` for all targets through `target_compile_definitions` (a `#define` in the header has no effect if the `.c` file has already included a system header; measured with gcc and clang); the portability header provides `NL_PI`; `M_PI` is not used. Numbers ↔ text (CSV, output) only through the two functions of the portability header (`nl_doubleToText`, `nl_textToDouble` in `nltext.c`, task `port-text`, which needs no `_GNU_SOURCE`): they call `strtod` or `snprintf` of the C runtime, on Linux wrapped in `uselocale` calls that switch to a "C" locale created once with `newlocale` and back. Forbidden: own decimal conversion of floating-point numbers (turning digits into numbers by hand; the exact integer parser of `loadtxt` with `{dtype = "int64"}` reads only sign and digits and is allowed, design #198), `strtod_l` (glibc declares it only with `_GNU_SOURCE`), `strtod`/`snprintf` for floating-point numbers anywhere else; integers in error messages may be written with `snprintf` (design #115, #174; G40, G41). `numlu.so` pins itself through `-Wl,-z,nodelete`. For `dladdr` (finding the module of a foreign callback or of foreign static data) glibc needs `_GNU_SOURCE`: it is set for exactly one `.c` file under `src/port/` (`nlpin.c`), as a property of that source file (`set_source_files_properties(… COMPILE_DEFINITIONS _GNU_SOURCE)`), never in the header (careful: there `strerror_r` returns `char *` instead of `int`). (G34, G37)
- **CMake:** `cmake_minimum_required(VERSION 3.31)` like the superbuild, only target-based commands (`target_*`). The compiler settings live on interface targets in the top-level `CMakeLists.txt` (task `build-base`): `numlu::options` (C11, warnings, `NUMLU_WERROR`, floating-point model, `_POSIX_C_SOURCE` and `-fvisibility=hidden` on Linux), `numlu::layer_port`, `numlu::layer_core`, `numlu::layer_backend` and `numlu::layer_binding` (the include paths of one layer, each with `numlu::options`), and `numlu::module` (link switches of the Lua module on Linux). Every target links exactly one layer target, or `numlu::options` if it belongs to no layer (validation programs); the module also links `numlu::module`, and so does `rbuf`, the stand-in module of the validation programs, which is built like numlu with `numlu::layer_binding` (G55). `build-mkl` adds MKL only to the backend layer, `build-tools` adds Lua only to the binding layer. The backend reaches the module as a library of its own (in `val-mkl-link` the static library `mklval_backend`) that links `numlu::layer_backend` privately: `MKL::MKL` then comes along as a link-only dependency (with a static or an object library, measured), while the binding sources see neither `mkl.h` nor `MKL_ILP64`; a static library needs `POSITION_INDEPENDENT_CODE` for the Linux module (G56). Configuring stops on fast-math switches in the flags passed in. (G53)
- **C tests:** a small own header `test/c/nltest.h`, no third-party test library. Test functions run through `NL_RUN`; the checks are `NL_CHECK`, `NL_CHECK_MSG` (with a printf-style text), `NL_CHECK_I64`, `NL_CHECK_U64`, `NL_CHECK_F64` (exact comparison) and `NL_CHECK_STR`, each operand evaluated once. A failed check prints `<file>:<line>: check failed: …` with the values of both sides (Emacs' compilation mode jumps there) and the program goes on; `nlt_finish()` returns a non-zero exit code if a check failed or no check ran. The counters are atomic, so threads of a test may check too. One test program per core file, built and registered as a CTest test with the label `c` through `numlu_c_test()` in `test/c/CMakeLists.txt`, only with `NUMLU_BUILD_TESTS`; `ctest --test-dir <build> --output-on-failure` runs them. The framework checks itself in `test_nltest`, also with a failing check and with no check. For tests of thread-safe code it has `nlt_threadStart`, `nlt_threadJoin` and `nlt_sleepMs` (native threads; such a test links `Threads::Threads`). A test that cannot run on the machine (e.g. the locale `de_DE.UTF-8` is missing) prints why and returns 77, and is registered with the CTest property `SKIP_RETURN_CODE 77`, so CTest shows it as "Skipped" instead of letting it pass. (G32, G66, G67, G68)
- **Line endings:** `.gitattributes` with `* text=auto eol=lf` in the repository (fits `.editorconfig`; LF patches also apply with `core.autocrlf=true`, the file prevents mixed line endings). Plus `test/data/** -text` and `doc/ldoc/examples/data/** -text`: test data and the data files of the example scripts stay byte-exact, otherwise a CSV file with Windows line endings would silently become LF on check-in (measured; G58).
- **Include guards** `NUMLU_<DIRECTORY>_<FILE>_H` (e.g. `NUMLU_CORE_ITER_H`).
- **Include order:** own header first, then the C standard, then MKL (backend only) or Lua (binding only). CMake gives each layer its own include paths, so a layer cannot include what the design says it must not know: the port layer sees `src/port/`, the core also `src/core/`, the backend also `src/backend/`, the binding also `src/binding/` and `include/`. Headers are therefore included by their bare name (`#include "iter.h"`, not `"core/iter.h"`), and a header name is unique across `src/` and `include/` and differs from the headers of Lua and MKL. The portability header `nlport.h` comes before everything else: every header of numlu includes it first, and a `.c` file without a header of its own (`nlport.c`, a test) includes it first itself, so that the pragma of the floating-point model and the `#error`s on fast-math cover the whole translation unit. (G53, G67)

## 8. Git, versions, workflow

**Commit messages** as in OneLuaPro/luasql (Conventional Commits):
- Subject line `<type>(<scope>): <short, English>`, at most 50 characters. Types `feat`, `fix`, `test`, `docs`, `build`, `refactor`, `perf`; scopes by layer or module (`core`, `backend`, `binding`, `linalg`, `io`, `gen`, …).
- Then a blank line and a bullet-point description, at most 72 columns.

**Working without branches** (as long as the maintainer and Claude work as a pair):
- Everyone works on `main`. Claude provides patches named `<task>-v<n>.patch`.
- The maintainer applies the patches, tests them, and rolls them back if something still changes after the tests.
- Every revision `<task>-v<n+1>.patch` is a complete patch against the last commit, not a delta on `-v<n>`; a large task is split into several tasks in the plan instead (design #160). (G35)
- When a task is finished, Claude provides the commit message. Before that, Claude asks for the output of `git diff --cached --stat` to check that everything is staged correctly. The maintainer commits and reports when the commit is pushed.
- Rejected: a branch and pull request per topic (tried by the maintainer, too cumbersome in practice).

**Defects in dependencies:** a defect found in oneMKL, lanes or lcomplex gets a row in the table of design section 15 and a check that expects it, in the same patch. After a oneMKL update (CMake warns when `MKL_VERSION` is not `NUMLU_MKL_CHECKED`) `val-strides` and `val-lapack-nan` run on Windows and Linux, and the table and `NUMLU_MKL_CHECKED` follow in one commit. (G60)

**Versions follow SemVer:** tags `vMAJOR.MINOR.PATCH`, `0.x` until the API promise with 1.0 (phase plan in the design). The version of the C API (major/minor in the function table) counts separately. What the promise covers, how a name is deprecated and when it may be removed is written in the design, section 16 (design #215). (G57)

**No `CHANGELOG.md`** for now. Instead an implementation plan to tick off: `PLAN.md` in the repository, English (G1), structured by the phases of the design. One task = one patch: every task has a checkbox and a short ID that is also the patch name (`core-iter-v1.patch`, `<n>` = revision number, starting at 1). A task is ticked in the patch that completes it; so the plan always shows the real state and replaces the changelog. Every task refers to the design decisions (`#n`). Tasks of the maintainer outside the repository (tags, fork, lcomplex) are in the same plan with a marker.

## Annex: decision log

| No. | Date | Topic | Decision |
|---|---|---|---|
| G1 | 2026-12-11 | Language | English in the repository, German only in the working documents (changed in G42) |
| G2 | 2026-12-11 | Formatting | Emacs indentation and braces authoritative, 80 columns |
| G3 | 2026-12-11 | Formatting | cc-mode `gnu`, 2 columns, `{` on the same line, no tabs, `.dir-locals.el` + `.editorconfig`, no clang-format |
| G4 | 2026-12-11 | Naming in C | lowerCamelCase with layer prefix (`numlu_`, `nl_`, `be_`, `lnl_`), types `prefix_Name`, macros upper case, binding `l_<luaname>` |
| G5 | 2026-12-11 | Warnings | `/W4` or `-Wall -Wextra -Wpedantic`, `NUMLU_WERROR` only in the development build, exceptions only locally |
| G6 | 2026-12-11 | Error path in C | Status codes in core/backend, Lua errors only in the binding after checking, `assert` only for invariants |
| G7 | 2026-12-11 | Integer types | `int64_t` for sizes/indices/strides, `size_t` only for bytes, `int` only small, never `long`, checked overflows |
| G8 | 2026-12-11 | Memory/state | `nl_alloc`/`nl_free` as the only place, owns/borrows in the comment, no mutable global state, `const` |
| G9 | 2026-12-11 | Lua code | lua-mode defaults (3 columns), no tabs, 80 columns, lowerCamelCase internally, public names per design, always `local`, luacheck as CTest test (changed in G29: only with `NUMLU_BUILD_TESTS`, not in the smoke test) |
| G10 | 2026-12-11 | Comments/docs | ldoc like luasql (stand-alone `/***` blocks, `@type array`, `@treturn[n]`, `@raise`), manual under `doc/ldoc/`, `NUMLU_BUILD_DOC`, header comments internally, no Doxygen |
| G11 | 2026-12-11 | File header | SPDX short form, "The OneLuaPro project authors", full text only in `LICENSE` |
| G12 | 2026-12-11 | Repository layout | Directories per layer, `validation/` for phase 0, include guards, include order, separate include paths |
| G13 | 2026-12-11 | Git | Conventional Commits (50/72), no branches: patches `<task>-<version>.patch`, maintainer tests and commits after checking `git diff --cached --stat`; SemVer; no changelog, an implementation plan instead (patch name made precise in G25, complete versions G35) |
| G14 | 2026-12-11 | Review pass | Changelog remnant removed, duplicate in section 2 removed, `lua-indent-level` 3 in `.dir-locals.el`, `.editorconfig` with 3 columns for Lua, luacheck dependency as in the design (editorial) |
| G15 | 2026-12-11 | Memory | `nl_alloc` in the portability header instead of `mkl_malloc` (Review 2, B1) |
| G16 | 2026-12-11 | Repository layout | No Lua layer; `lua/numlu/testing.lua` is the only shipped Lua file (design #87, Review 2, C1) |
| G17 | 2026-12-11 | Build | luacheck and ldoc from `CMAKE_INSTALL_PREFIX/bin`; floating-point model `/fp:precise`, no fast-math (Review 2, A1, C6) |
| G18 | 2026-12-11 | C rules | `NL_MAXDIM` internally, `int32_t` at the C API, example `l_equal`, once initialization as exception from global state, no MKL thread state (Review 2, B9, C8, A2) (exception `int idx` at the C API in design #162) |
| G19 | 2026-12-11 | Rules for contributions | Form of error messages, int64 through `uint64_t`, `@submodule`, doc blocks of the kernels in `kernels.lua`, checklist per new function, generator split by core/backend, only `luaopen_*` exported (Review 2, C7, C14) |
| G20 | 2026-12-11 | Comments | References `see design #n`, `doc/DESIGN.md` with the same numbers from day one (Review 2, D5); log G9 made precise (B5) |
| G21 | 2026-12-11 | Check of review 2 | Error form for dtype/shape, assertions in `testing.lua` the luassert way (Q4); `nl_alloc` rounds to 64 and handles size 0 (Q6) |
| G22 | 2026-12-11 | Memory | Emergency GC through a callback in the calling context, retry only in `nl_alloc` (design #101) |
| G23 | 2026-12-11 | Plan | `PLAN.md` in the repository, English, by phases, one task = one patch with ID, ticked in the completing patch, references to design numbers |
| G24 | 2026-12-11 | Line length | 80 columns only for C, Lua and CMake; Markdown without fixed wrap (one paragraph per line) |
| G25 | 2026-12-11 | Patch names | `<task>-v<n>.patch`, e.g. `core-buffer-v1.patch` (like `fix-keeper-clone-gc-v2.patch`) |
| G26 | 2026-12-12 | Memory | Threshold GC at the start of the binding function, operand references during the core call, reentrancy (design #107, Review 3, A3) |
| G27 | 2026-12-12 | Floating point | FMA contraction off, no `fma()` in own kernels (changed by design #117), no `FP_CONTRACT` pragma (design #109, Review 3, C6) (`FP_CONTRACT OFF` added in G40) |
| G28 | 2026-12-12 | `DESIGN.md` | From `repo-skeleton` on as an English short log, full translation later in `doc-design` (Review 3, B3) (changed in G42: full translation now) |
| G29 | 2026-12-12 | luacheck | Only with `NUMLU_BUILD_TESTS`, not in the smoke test (design #112, Review 3, B7) |
| G30 | 2026-12-12 | C, CMake, repository | `NUMLU_` macros in `numlu.h`, rules on the Lua stack, `_POSIX_C_SOURCE`/`NL_PI` in the portability header, CMake 3.31, `.gitattributes`, tree with `PLAN.md`/`CONTRIBUTING.md` (Review 3, B8, C12) |
| G31 | 2026-12-12 | Error path | Operand references: no raising Lua API call between taking and releasing, one shared helper (design #118, check of review 3, Q7) |
| G32 | 2026-12-12 | Review 4 | `test/data/** -text` in `.gitattributes` (33), note on G9 pointing to G29 (34), general int64 rule (35), C test framework `nltest.h` (36), `-fvisibility=hidden` on Linux (37), one C file per submodule (38) |
| G33 | 2026-12-12 | Catalog in the repository | `doc/API.md` as English API catalog, maintained in the same patch as every signature change (checklist G19); `validation/templates/` in the tree (design #147, Review 4, 42) |
| G34 | 2026-12-12 | Review 5 | Export on Linux and Windows through own `NL_EXPORT`, `-Wl,--exclude-libs,ALL`, `nm` test (21); do not use `strtod_l`, `-Wl,-z,nodelete`, `_GNU_SOURCE` only in one `.c` file (22); forbidden CRT functions (23); no `restrict` in kernels, casts in variadic MKL calls, `_Static_assert` for sizes, `goto cleanup` (24) |
| G35 | 2026-12-12 | Patches | Every version of a patch complete against the last commit, no delta patches; large tasks are split (design #160, Review 5, 29) |
| G36 | 2026-12-12 | Review pass | `int idx` added as exception from `int32_t` at the C API (design #162), notes in G13 and G18 on later changes, parentheses in section 4 merged (editorial) |
| G37 | 2026-12-12 | Review 6 | luacheck from the fork, no `global` declarations and named varargs, `std = "lua55"` (5); element access without operand reference (6); VML mode as one constant with `VML_HA` (9); C API example without `numlu_arrayData`, only `numlu_import` has a name (13); `_POSIX_C_SOURCE` as compiler definition, `_GNU_SOURCE` as property of one source file (14) (design #164) |
| G38 | 2026-12-12 | Review pass after review 6 | Computation path own kernels/VML in the MKL rules (design #165); tree with `tools/linux-deps.sh` and `validation/matlab/`; checklist per function with the dtype table (catalog section 21); G37 notes on the changed rules (editorial) |
| G39 | 2026-12-12 | Check of review 6 | Type examples in section 3 without `numlu_Array`, which the C API no longer has (design #172, R5) |
| G40 | 2026-12-13 | Review 7 | Numbers ↔ text only through `strtod`/`snprintf` in the portability header with `uselocale` on Linux, no own decimal conversion (design #174, Review 7, 8); `FP_CONTRACT OFF` pragma and `#error` on `__FAST_MATH__` in the portability header (design #177, Review 7, 1) |
| G41 | 2026-12-13 | Check of review 7 | Order `__clang__` before `_MSC_VER` for the FMA pragma, `#error` also on `__FINITE_MATH_ONLY__`, the pragma complements the CMake switch (R1); only `snprintf` with floating-point numbers forbidden (R10); directory tree `test/data/` (R9) (design #184) |
| G42 | 2026-12-13 | Language of the documents | Guidelines, design and API catalog translated into English as `CONTRIBUTING.md`, `DESIGN.md`, `API.md`, in the running text without review provenance (as design #183); they go into the repository unchanged; from now on documents, reviews and changes in English only, discussions with the maintainer may stay German; German drafts archived (design #185) |
| G43 | 2026-12-13 | Review 8 | "(G n)" references restored where the German draft had them; patches are named `<task>-v<n>.patch` without naming a place outside the repository (design #187); the log heading uses "annex" like the design (design #186) |
| G44 | 2026-12-13 | Language polish | Guidelines read through in English with the design, catalog and plan (design #190): wording only, rules unchanged |
| G45 | 2026-12-13 | Review 9 | `validation/bench/` in the directory tree for the timing scripts of `bench-basic` and `bench-linalg` (design #192) |
| G46 | 2026-12-13 | Check of review 9 | `dladdr` also finds the module of foreign static data (design #192, #195) |
| G47 | 2026-12-13 | Review 10 | `dtype` and `ndim` in the list of exempt element accesses (design #196); the exact integer parser of `loadtxt` is allowed besides `strtod` (design #198) |
| G48 | 2026-12-13 | Check of review 10 | The shared helper of `bind-gc` also creates every Lua object and buffer before an internal object or the stream of a generator is fetched (design #199) |
| G49 | 2026-12-13 | Review 11 | The helper of `bind-gc` copies each operand header for the core and reads no Lua header of an operand after the first allocation (design #200) |
| G50 | 2026-12-14 | Check of review 11 | Exempt accesses test the flag "received, not yet charged" and then run the threshold test once (design #202) |
| G51 | 2026-12-15 | Review 12 | The charging of received arrays is implemented in `bind-lanes`, in the helper of `bind-gc` (design #203) |
| G52 | 2026-12-15 | Review 13 | The helper of `bind-gc` reads each operand header again after the result userdata and all buffers of the call exist, and takes the reference and the header copy only then; nothing reads the Lua header after the reference is taken; a view function reads the operand header after the view's userdata exists (design #205) |
| G53 | 2026-12-17 | Build base | Interface targets `numlu::options`, `numlu::layer_*` and `numlu::module`, one layer target per target; headers included by bare name and unique across `src/` and `include/`; `.gitignore` (added by the maintainer with `repo-skeleton`) in the directory tree (task `build-base`) |
| G54 | 2026-12-17 | Linux test stand | Shell scripts (so far only `tools/linux-deps.sh`) are POSIX `sh` (they run under dash), indented as Emacs `sh-mode` does by default (4 columns), no tabs, at most 80 columns, and shellcheck finds nothing; `.dir-locals.el` and `.editorconfig` got their `sh` entries (task `build-linux`, design #209) |
| G55 | 2026-12-17 | Validation programs | Built only with `NUMLU_BUILD_VALIDATION` from `validation/CMakeLists.txt`; the stand-in module `rbuf` links `numlu::layer_binding` and `numlu::module` like numlu; every `val-*` task adds a run target that runs its programs with the interpreter of the install prefix (`LUA_INSTALLED_EXECUTABLE`), each measurement in its own process, and its Lua scripts print one line per check starting with `OK` or `FAIL`, or `INFO` for a measurement without an expectation (task `val-lanes`, design #210) |
| G56 | 2026-12-17 | Backend library | The backend is a library of its own that links `numlu::layer_backend` privately and is linked into the module, so `MKL::MKL` reaches the module as a link-only dependency (static or object library, measured) and the binding sources do not see MKL; a static library with `POSITION_INDEPENDENT_CODE` (task `val-mkl-link`, design #213) |
| G57 | 2026-12-17 | API promise | Scope of the promise, deprecation and removal are in design section 16; the reference marks "deprecated" (with the replacement) and "provisional"; deprecation warnings through `lua_warning` are the only warnings; the example scripts in `doc/ldoc/examples/` are run by busted tests (design #215) |
| G58 | 2026-12-17 | Example data | The data files of the example scripts live in `doc/ldoc/examples/data/` and stay byte-exact through `doc/ldoc/examples/data/** -text` in `.gitattributes`, like `test/data/` (design #222) |
| G59 | 2026-12-17 | Exported functions | Every `luaopen_*` only calls a static `NL_NOINLINE` function, because icx with `/Qax` exports its processor-specific copies of a function with vectorized loops (`luaopen_subval.A`, `.V`, `.a`); prototypes `rbuf.c` and `subval.c` changed accordingly (task `val-submodule`, design #223) |
| G60 | 2026-12-18 | Defects in dependencies | Table of known defects in design section 15, one check per defect that expects it; `NUMLU_MKL_CHECKED` in `CMakeLists.txt` and a CMake warning for another oneMKL version (design #226) |
| G61 | 2026-12-18 | Kernel generator | Output only from the table (no `pairs()` order, decimal numbers, `"wb"`, no paths or dates), written only when changed, stamp last, depfile of the loaded Lua files, errors as `<path>:<line>: <message>`, a comment with the table line per kernel, header note without path (task `val-gen`, design #229) |
| G62 | 2026-12-18 | MKL buffers of threads | Every backend function that calls MKL first arms the thread-exit hook (portability header), whose callback calls `mkl_thread_free_buffers()`; statically linked MKL on Windows keeps 9.2 MB per ended thread otherwise (task `val-mkl-threads`, design #230) |
| G63 | 2026-12-19 | Floating-point switches and MXCSR | Contraction off on Windows only with `/Qfma-` (icx in MSVC mode ignores `-ffp-contract=off`); the pragma is no safeguard under `/Qfma`; no code touches MXCSR (task `val-nan`, design #231) |
| G64 | 2026-12-19 | VML mode constant | `VML_HA \| VML_ERRMODE_NOERR \| VML_FTZDAZ_OFF` instead of `VML_HA \| VML_ERRMODE_IGNORE`: accuracy and FTZ/DAZ bits left at 0 fall back to the thread's mode, `IGNORE` leaves a sticky error status; no code sets VML's thread state (task `val-vml-mode`, design #232) |
| G65 | 2026-12-19 | Once function | The function run by the once function calls no Lua function and raises nothing (a `longjmp` out of it leaves the flag unfinished); it stores its result, the caller raises; no `atomic_flag` test in place of the once function; on POSIX `pthread_once`, not `call_once` (TSan, task `val-require`, design #233) |
| G66 | 2026-12-19 | C test framework | `test/c/nltest.h` as built in task `test-c`: `NL_RUN`, checks that print the values of both sides in the form `<file>:<line>: check failed: …`, atomic counters, a non-zero exit code also when no check ran; `numlu_c_test()` registers each program with CTest under the label `c` |
| G67 | 2026-12-19 | Portability layer | `nlport.h` first in every translation unit; port functions return 1 on success and 0 on failure, the overflow checks 1 if the result does not fit; `nl_free` takes the size; thread helpers in `nltest.h` (task `port-header`, design #236) |
| G68 | 2026-12-19 | Numbers and text | `nl_doubleToText`, `nl_textToDouble` and `nl_errorText` as the only ways from numbers and error codes to text and back; a C test that cannot run returns 77 and is registered with `SKIP_RETURN_CODE 77` (task `port-text`, design #237) |
| G69 | 2026-12-19 | dtypes and complex arithmetic | dtype facts only from `nldtype.h`, no own `switch` over the codes; complex elements as `nl_Complex`/`nl_Complex64` and every complex basic operation through the inline functions of `nlcomplex.h`, never `complex.h` (task `core-dtype`, design #238) |
| G70 | 2026-12-19 | Buffers and status codes | Status codes of core and backend only from `nlstatus.h`; array data only in buffers of `nlbuffer.h`, one reference per holder through `nl_bufferRetain`/`nl_bufferRelease`; `nl_bufferFromForeign` releases foreign memory itself on failure (task `core-buffer`, design #239) |
