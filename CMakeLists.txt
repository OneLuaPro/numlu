# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# CMake for numlu
# ------------------------------------------------------------------------------
# Base from the task build-base: platform and compiler checks, options,
# C runtime, C standard, floating-point model, warnings, and the interface
# targets that carry them to every target of numlu; oneMKL from the task
# build-mkl; Lua and the tools from build-tools; the validation in
# validation/ from val-lanes on, its regression tests part of CTest from
# val-port on; the C tests in test/c/ from
# test-c on; the portability layer in src/port/ from port-header on; the
# kernel generator in tools/ from gen-base on; the sanitizers of the Linux
# test stand from test-linux-core on; the backend in src/backend/ from
# be-base on; the install rules from build-install on; the busted tests
# and luacheck from test-lua on; the smoke tests from test-smoke on (see
# PLAN.md and doc/DESIGN.md, sections 4, 14 and 15).
#
# Out-of-source build (oneMKL through the oneAPI environment or MKL_DIR,
# Lua and the tools as in the section "Lua and tools" below):
#   cmake -S . -B build -G Ninja -DLUA_HINTS=<prefix of Lua 5.5>
#   cmake --build build
#   cmake --install build
#
# Every numlu target links numlu::options (directly or through one of the
# numlu::layer_* targets); the Lua module also links numlu::module.

cmake_minimum_required(VERSION 3.31)

project(numlu
  VERSION 0.0.0
  DESCRIPTION "N-D arrays for Lua"
  HOMEPAGE_URL "https://github.com/OneLuaPro/numlu"
  LANGUAGES C)

# ------------------------------------------------------------------------------
# Platform and compiler
# ------------------------------------------------------------------------------
# Windows with Intel oneAPI (icx) is the official build; Linux with icx, gcc
# or clang is the test stand (sanitizers, design section 15).
if(NOT (WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
  message(FATAL_ERROR "numlu builds only on Windows and Linux.")
endif()
if(CMAKE_C_COMPILER_ID STREQUAL "IntelLLVM")
  set(NUMLU_ICX ON)
elseif(CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$"
    AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(NUMLU_ICX OFF)
else()
  message(FATAL_ERROR "numlu needs Intel oneAPI (icx); gcc and clang only "
    "on Linux. Found: ${CMAKE_C_COMPILER_ID} on ${CMAKE_SYSTEM_NAME}.")
endif()
# icx on Windows takes MSVC-style switches, everything else GNU-style ones
if(CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  set(NUMLU_MSVC_SYNTAX ON)
else()
  set(NUMLU_MSVC_SYNTAX OFF)
endif()

get_property(NUMLU_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT NUMLU_MULTI_CONFIG AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ------------------------------------------------------------------------------
# Options (design section 14, overview table)
# ------------------------------------------------------------------------------
# All options are declared here; the tasks named in the comments give them
# their effect. In the development build the maintainer switches on tests,
# NUMLU_WERROR and documentation; the superbuild switches on NUMLU_BUILD_DOC
# and NUMLU_SMOKE_TEST.
option(NUMLU_BUILD_TESTS
  "Full test suite: busted, CTest core, luacheck (test-c, test-lua)" OFF)
option(NUMLU_WERROR "Treat compiler warnings as errors" OFF)
option(NUMLU_BUILD_DOC "Build the ldoc documentation (doc-base)" OFF)
option(NUMLU_SMOKE_TEST "Smoke test after installation (test-smoke)" OFF)
option(NUMLU_WITH_HDF5 "HDF5, io.h5read/h5write, MAT v7.3 (phase 6)" OFF)
option(NUMLU_BUILD_VALIDATION
  "Validation programs of the tools, run targets val-*" OFF)
set(NUMLU_SANITIZE "" CACHE STRING
  "Sanitizers on Linux (gcc, clang): list of address, undefined, thread")
set(NUMLU_MKL_THREADING "sequential" CACHE STRING
  "MKL threading layer: sequential | intel_thread (after 1.0)")
set_property(CACHE NUMLU_MKL_THREADING
  PROPERTY STRINGS sequential intel_thread)

if(NUMLU_WITH_HDF5)
  message(FATAL_ERROR "NUMLU_WITH_HDF5 comes with phase 6 (design #74); "
    "switch it off.")
endif()
if(NOT NUMLU_MKL_THREADING STREQUAL "sequential")
  message(FATAL_ERROR "NUMLU_MKL_THREADING: only \"sequential\" is "
    "implemented; \"intel_thread\" is reserved for after 1.0 (design #111).")
endif()

# ------------------------------------------------------------------------------
# C runtime and C standard
# ------------------------------------------------------------------------------
# Static C runtime (/MT) as everywhere in OneLuaPro (design section 2): every
# module DLL has its own CRT heap. Used by icx on Windows, ignored elsewhere.
if(CMAKE_MSVC_RUNTIME_LIBRARY MATCHES "DLL$")
  message(FATAL_ERROR "numlu links the C runtime statically (/MT); "
    "CMAKE_MSVC_RUNTIME_LIBRARY=${CMAKE_MSVC_RUNTIME_LIBRARY} is not allowed.")
endif()
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# Strict C11 without compiler extensions (design section 2): -std=c11 with
# gcc, clang and icx on Linux, -Qstd:c11 with icx on Windows. These variables
# set the default of the C_STANDARD properties of every target created below.
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# ------------------------------------------------------------------------------
# Floating-point model (design section 14, #88, #109, #177, #184)
# ------------------------------------------------------------------------------
# numlu sets the model itself and does not trust the flags passed in: the
# default of icx is fp:fast, and under fast-math NaN checks may be optimized
# away. Contraction of a*b+c into an FMA is off for good, so that own kernels
# give the same bits on every processor. These switches come after
# CMAKE_C_FLAGS on the command line and therefore win.

# 1. Refuse fast-math in the flags passed in (CMAKE_C_FLAGS also holds the
#    environment variable CFLAGS and the flags of a toolchain file).
set(NUMLU_FAST_MATH_PATTERNS
  "[-/]fp:fast"                 # icx on Windows, also /fp:fast=2
  "-fp-model[ =]fast"           # icx on Linux, old spelling
  "-ffp-model=(fast|aggressive)"
  "-ffast-math"
  "-Ofast"
  "-ffinite-math-only"
  "-funsafe-math-optimizations"
  "-fassociative-math"
  "-freciprocal-math"
  "-fno-honor-(nans|infinities)")
set(NUMLU_CHECKED_FLAG_VARS CMAKE_C_FLAGS)
foreach(cfg IN LISTS CMAKE_CONFIGURATION_TYPES CMAKE_BUILD_TYPE
    ITEMS Debug Release RelWithDebInfo MinSizeRel)
  string(TOUPPER "${cfg}" cfg)
  list(APPEND NUMLU_CHECKED_FLAG_VARS CMAKE_C_FLAGS_${cfg})
endforeach()
list(REMOVE_DUPLICATES NUMLU_CHECKED_FLAG_VARS)
foreach(var IN LISTS NUMLU_CHECKED_FLAG_VARS)
  foreach(pattern IN LISTS NUMLU_FAST_MATH_PATTERNS)
    if("${${var}}" MATCHES "${pattern}")
      message(FATAL_ERROR "${var} contains \"${CMAKE_MATCH_0}\". numlu sets "
        "its own floating-point model and refuses fast-math (design "
        "section 14); remove the switch.")
    endif()
  endforeach()
endforeach()

# 2. The own switches: precise model, no contraction. icx warns that the
#    contraction switch overrides the one implied by the model; that is
#    intended, so this one warning is switched off.
if(NUMLU_ICX AND NUMLU_MSVC_SYNTAX)
  set(NUMLU_FP_FLAGS /fp:precise /Qfma- -Wno-overriding-option)
elseif(NUMLU_ICX)
  set(NUMLU_FP_FLAGS -ffp-model=precise -ffp-contract=off
    -Wno-overriding-option)
else()
  # gcc and clang: the default model is precise; gcc does not contract
  # under -std=c11 anyway, clang would (-ffp-contract=on)
  set(NUMLU_FP_FLAGS -ffp-contract=off)
endif()

# 3. Check the result: with the flags passed in plus the own switches the
#    compiler must not define the fast-math macros (catches switches that
#    the list above does not know). Runs on every configure, no cache.
string(TOUPPER "${CMAKE_BUILD_TYPE}" NUMLU_BUILD_TYPE_UC)
if(CMAKE_BUILD_TYPE)
  set(CMAKE_TRY_COMPILE_CONFIGURATION ${CMAKE_BUILD_TYPE})
endif()
try_compile(NUMLU_FP_MODEL_OK
  SOURCE_FROM_CONTENT numlu_fp_check.c [=[
#if defined(__FAST_MATH__)
#error "__FAST_MATH__ is defined"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "__FINITE_MATH_ONLY__ is 1"
#endif
int main(void) { return 0; }
]=]
  COMPILE_DEFINITIONS ${NUMLU_FP_FLAGS}
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
  NO_CACHE
  OUTPUT_VARIABLE NUMLU_FP_CHECK_OUTPUT)
if(NOT NUMLU_FP_MODEL_OK)
  message(FATAL_ERROR "The compiler runs in a fast-math mode with the flags "
    "passed in (CMAKE_C_FLAGS: \"${CMAKE_C_FLAGS}\"); numlu refuses it "
    "(design section 14). Compiler output:\n${NUMLU_FP_CHECK_OUTPUT}")
endif()

# ------------------------------------------------------------------------------
# numlu::options - compile settings for every target
# ------------------------------------------------------------------------------
add_library(numlu_options INTERFACE)
add_library(numlu::options ALIAS numlu_options)

# Warnings (CONTRIBUTING.md, section 4; G5)
if(NUMLU_MSVC_SYNTAX)
  target_compile_options(numlu_options INTERFACE /W4)
  if(NUMLU_WERROR)
    target_compile_options(numlu_options INTERFACE /WX)
  endif()
else()
  target_compile_options(numlu_options INTERFACE -Wall -Wextra -Wpedantic)
  if(NUMLU_WERROR)
    target_compile_options(numlu_options INTERFACE -Werror)
  endif()
endif()

target_compile_options(numlu_options INTERFACE ${NUMLU_FP_FLAGS})

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # glibc declares fseeko, off_t and the like under strict C11 only with
  # this; a #define in a header would come too late (CONTRIBUTING.md,
  # section 7; G37)
  target_compile_definitions(numlu_options INTERFACE
    _POSIX_C_SOURCE=200809L)
  # Export only what NL_EXPORT marks (the luaopen_* functions); on Windows
  # nothing is exported without __declspec(dllexport) anyway (G34)
  target_compile_options(numlu_options INTERFACE -fvisibility=hidden)
endif()

# ------------------------------------------------------------------------------
# Sanitizers (design section 15, #69, #243)
# ------------------------------------------------------------------------------
# NUMLU_SANITIZE is a list of address, undefined and thread; the Linux test
# stand runs the C tests with "address;undefined" and with "thread"
# (tools/linux-test.sh). The switches go to numlu::options for compiling
# and linking, so every target of numlu gets them, the test modules
# included. -fno-sanitize-recover=all makes every finding of UBSan end the
# program, so that its test fails (otherwise UBSan only prints and the
# test passes); gcc's -fsanitize=undefined leaves out float-cast-overflow
# (a float64 beyond the range of an integer type), so it is named.
set(NUMLU_SANITIZE_FLAGS "")
if(NUMLU_SANITIZE)
  if(NUMLU_ICX OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "NUMLU_SANITIZE works only on Linux with gcc or "
      "clang (design section 15); switch it off.")
  endif()
  set(NUMLU_SANITIZE_KNOWN address undefined thread)
  foreach(san IN LISTS NUMLU_SANITIZE)
    if(NOT san IN_LIST NUMLU_SANITIZE_KNOWN)
      message(FATAL_ERROR "NUMLU_SANITIZE: unknown sanitizer \"${san}\"; "
        "allowed is a list of address, undefined and thread.")
    endif()
  endforeach()
  if("address" IN_LIST NUMLU_SANITIZE AND "thread" IN_LIST NUMLU_SANITIZE)
    message(FATAL_ERROR "NUMLU_SANITIZE: address and thread cannot be "
      "combined; build twice.")
  endif()
  set(NUMLU_SANITIZE_LIST ${NUMLU_SANITIZE})
  list(REMOVE_DUPLICATES NUMLU_SANITIZE_LIST)
  if("undefined" IN_LIST NUMLU_SANITIZE_LIST)
    list(APPEND NUMLU_SANITIZE_LIST float-cast-overflow)
  endif()
  list(JOIN NUMLU_SANITIZE_LIST "," NUMLU_SANITIZE_JOINED)
  set(NUMLU_SANITIZE_FLAGS -fsanitize=${NUMLU_SANITIZE_JOINED}
    -fno-sanitize-recover=all -fno-omit-frame-pointer)
  # The runtime of the sanitizers is a separate package of the
  # distribution (Ubuntu: libasan8, libubsan1, libtsan2 for gcc,
  # libclang-rt-18-dev for clang); without it only linking fails
  try_compile(NUMLU_SANITIZE_OK
    SOURCE_FROM_CONTENT numlu_sanitize_check.c
      "int main(void) { return 0; }\n"
    COMPILE_DEFINITIONS ${NUMLU_SANITIZE_FLAGS}
    LINK_OPTIONS ${NUMLU_SANITIZE_FLAGS}
    NO_CACHE
    OUTPUT_VARIABLE NUMLU_SANITIZE_CHECK_OUTPUT)
  if(NOT NUMLU_SANITIZE_OK)
    list(JOIN NUMLU_SANITIZE_FLAGS " " flags)
    message(FATAL_ERROR "The compiler cannot build a program with "
      "${flags}; the runtime of the sanitizers is probably "
      "missing (Ubuntu: libasan8, libubsan1 and libtsan2 for gcc, "
      "libclang-rt-<version>-dev for clang). Compiler output:\n"
      "${NUMLU_SANITIZE_CHECK_OUTPUT}")
  endif()
  target_compile_options(numlu_options INTERFACE ${NUMLU_SANITIZE_FLAGS})
  target_link_options(numlu_options INTERFACE ${NUMLU_SANITIZE_FLAGS})
endif()

# ------------------------------------------------------------------------------
# oneMKL (design sections 2, 14 and 15, #82, #111, #173, #226)
# ------------------------------------------------------------------------------
# Static, ILP64, sequential, through MKLConfig.cmake of oneMKL (target
# MKL::MKL). It is found through CMAKE_PREFIX_PATH, which the oneAPI
# environment (setvars) sets, or explicitly through
# -DMKL_DIR=<prefix>/lib/cmake/mkl; the environment variable MKLROOT alone
# is not enough. Without oneMKL numlu does not build; the superbuild checks
# for oneMKL itself and skips numlu.

# The one place that selects the MKL libraries. The threading layer follows
# NUMLU_MKL_THREADING (only "sequential" so far, checked above); every
# threaded layer would need libiomp5md.dll or tbb12.dll (design #111).
# Normal variables, so MKLConfig.cmake creates no cache entries for them; a
# different value passed in with -D is refused rather than ignored.
set(MKL_LINK static)
set(MKL_INTERFACE ilp64)
set(MKL_THREADING ${NUMLU_MKL_THREADING})
foreach(var IN ITEMS MKL_LINK MKL_INTERFACE MKL_THREADING)
  if(DEFINED CACHE{${var}} AND NOT "$CACHE{${var}}" STREQUAL "${${var}}")
    message(FATAL_ERROR "${var}=$CACHE{${var}} was passed in; numlu "
      "selects the MKL libraries itself (${var}=${${var}}, design section "
      "14). Remove -D${var}.")
  endif()
endforeach()
# No cluster, Fortran 95 or offload libraries (offload would also bring the
# DLL runtime -MD)
foreach(var IN ITEMS ENABLE_BLAS95 ENABLE_LAPACK95 ENABLE_BLACS ENABLE_CDFT
    ENABLE_SCALAPACK ENABLE_OMP_OFFLOAD)
  set(${var} OFF)
endforeach()

find_package(MKL CONFIG QUIET)
if(NOT MKL_FOUND)
  if(MKL_NOT_FOUND_MESSAGE)
    set(NUMLU_MKL_REASON "\nMKLConfig.cmake: ${MKL_NOT_FOUND_MESSAGE}")
  else()
    set(NUMLU_MKL_REASON "\nMKLConfig.cmake was not found.")
  endif()
  message(FATAL_ERROR "numlu needs oneMKL (static, ILP64, "
    "${MKL_THREADING}). Configure in the oneAPI environment (setvars, it "
    "sets CMAKE_PREFIX_PATH) or pass "
    "-DMKL_DIR=<oneAPI>/mkl/latest/lib/cmake/mkl; the environment variable "
    "MKLROOT alone is not enough.${NUMLU_MKL_REASON}")
endif()

# The oneMKL version the table of known defects (design section 15, #226)
# was last checked with. oneMKL is not pinned, it comes from the oneAPI
# installation; another version may have fixed a defect or brought a new
# one, so configuring with it warns until val-strides and val-lapack-nan
# have run with it and the table and this value are updated.
set(NUMLU_MKL_CHECKED "2026.1.0")
if(NOT MKL_VERSION VERSION_EQUAL NUMLU_MKL_CHECKED)
  message(WARNING "oneMKL ${MKL_VERSION} is not ${NUMLU_MKL_CHECKED}, the "
    "version the known MKL defects were last checked with (design section "
    "15). Configure with -DNUMLU_BUILD_VALIDATION=ON, run the target "
    "val-strides and val-lapack-nan, then update the table and "
    "NUMLU_MKL_CHECKED.")
endif()

# The license text of oneMKL and the notices of the third-party code in it
# (design section 14, #84, #304). The module contains oneMKL, and its
# license asks for both wherever the module goes, so they are installed
# with it (section "Installation"), unchanged and from the oneMKL that is
# linked. The notices are third-party-programs.txt and the files it refers
# to, third-party-programs-<part>.txt beside it. An oneAPI installation has
# the license in the same directory, on Windows as license.rtf; with oneMKL
# from pip it is in the metadata of the package onemkl-license. Searched
# anew on every configure, so the texts change with oneMKL; for any other
# layout both paths can be given with -D.
set(NUMLU_MKL_DOC "${MKL_ROOT}/share/doc/mkl/licensing")
file(GLOB NUMLU_MKL_PIP LIST_DIRECTORIES true
  "${MKL_ROOT}/lib/python3*/site-packages/onemkl_license-*.dist-info"
  "${MKL_ROOT}/Lib/site-packages/onemkl_license-*.dist-info")
find_file(NUMLU_MKL_LICENSE NAMES license.txt LICENSE.txt license.rtf
  PATHS "${NUMLU_MKL_DOC}" ${NUMLU_MKL_PIP} NO_DEFAULT_PATH NO_CACHE)
find_file(NUMLU_MKL_NOTICES NAMES third-party-programs.txt
  PATHS "${NUMLU_MKL_DOC}" NO_DEFAULT_PATH NO_CACHE)
foreach(var IN ITEMS NUMLU_MKL_LICENSE NUMLU_MKL_NOTICES)
  if(NOT EXISTS "${${var}}")
    message(FATAL_ERROR "A license text of oneMKL was not found "
      "(${var}=${${var}}). It must accompany the module (design section "
      "14) and normally is in ${NUMLU_MKL_DOC}. Pass the paths of Intel's "
      "license (license.txt or license.rtf) and third-party-programs.txt with "
      "-DNUMLU_MKL_LICENSE=<file> and -DNUMLU_MKL_NOTICES=<file>.")
  endif()
endforeach()
cmake_path(GET NUMLU_MKL_LICENSE EXTENSION LAST_ONLY NUMLU_MKL_LICENSE_EXT)
cmake_path(GET NUMLU_MKL_NOTICES PARENT_PATH NUMLU_MKL_NOTICES_DIR)
file(GLOB NUMLU_MKL_NOTICES_FILES
  "${NUMLU_MKL_NOTICES_DIR}/third-party-programs*.txt")
# What the design, the README and the manual say about the license holds
# for this version of it
file(STRINGS "${NUMLU_MKL_LICENSE}" NUMLU_MKL_ISSL LIMIT_COUNT 1 REGEX
  "Intel Simplified Software License \\(Version October 2022\\)")
if(NOT NUMLU_MKL_ISSL)
  message(WARNING "${NUMLU_MKL_LICENSE} is not the Intel Simplified "
    "Software License (Version October 2022), which design section 14 "
    "describes. Read it before passing the module on.")
endif()

# ------------------------------------------------------------------------------
# Lua and tools (design section 14, #79, #88, #112, #208)
# ------------------------------------------------------------------------------
# Never programs from PATH. Lua 5.5 (headers, on Windows the import library
# liblua.lib, and the interpreter for the kernel generator) comes from
# LUA_HINTS; in the superbuild that is ONELUAPRO_BUILDROOT, where only Lua
# lies. ldoc, luacheck, busted and the interpreter of the smoke test and
# of the validation programs come from CMAKE_INSTALL_PREFIX/bin; in the
# superbuild that is ONELUAPRO_PREFIX, where those packages are
# installed, lcomplex and lanes among them.
# Every search looks only in that one directory and runs anew on each
# configure, so a changed LUA_HINTS or CMAKE_INSTALL_PREFIX takes effect in
# an existing build directory.
if(WIN32)
  set(NUMLU_LUA_HINTS_DEFAULT "c:/Apps")
else()
  set(NUMLU_LUA_HINTS_DEFAULT "")
endif()
set(LUA_HINTS "${NUMLU_LUA_HINTS_DEFAULT}" CACHE PATH
  "Prefix of Lua 5.5 from OneLuaPro/lua (superbuild: ONELUAPRO_BUILDROOT)")
if(NOT LUA_HINTS)
  message(FATAL_ERROR "Pass -DLUA_HINTS=<prefix>, the prefix of Lua 5.5 "
    "built with OneLuaPro/lua (it holds bin/lua and "
    "share/cmake/liblua/libluaConfig.cmake).")
endif()
file(TO_CMAKE_PATH "${LUA_HINTS}" NUMLU_LUA_PREFIX)

# numlu_find_tool(<var> <name> <dir>): <var> is the full path of program
# <name> in <dir>, or <var>-NOTFOUND. No cache entry: numlu chooses its
# tools only through LUA_HINTS and CMAKE_INSTALL_PREFIX, so a -D<var>
# passed in is refused rather than silently used or ignored.
function(numlu_find_tool var name dir)
  if(DEFINED CACHE{${var}})
    message(FATAL_ERROR "${var} was passed in; numlu finds ${name} itself "
      "in ${dir} (design section 14). Remove -D${var}.")
  endif()
  find_program(${var} NAMES ${name} PATHS "${dir}"
    NO_DEFAULT_PATH NO_CACHE)
  set(${var} "${${var}}" PARENT_SCOPE)
endfunction()

# numlu_check_lua(<exe> <what>): <exe> must run and be Lua 5.5. -E ignores
# LUA_INIT, LUA_PATH and LUA_CPATH of the environment.
function(numlu_check_lua exe what)
  execute_process(COMMAND "${exe}" -E -e "io.write(_VERSION)"
    RESULT_VARIABLE res OUTPUT_VARIABLE out ERROR_VARIABLE err
    TIMEOUT 60)
  if(NOT res STREQUAL "0" OR NOT out STREQUAL "Lua 5.5")
    message(FATAL_ERROR "${what} ${exe} does not run as Lua 5.5 "
      "(exit: ${res}, _VERSION: \"${out}\").\n${err}")
  endif()
endfunction()

# liblua: headers and, on Windows, liblua.lib with LUA_BUILD_AS_DLL (the
# imported target liblua carries both); on Linux only the headers, the Lua
# API comes from the interpreter. liblua_DIR is cleared first: find_package
# reuses a cached liblua_DIR without searching.
unset(liblua_DIR CACHE)
find_package(liblua 5.5 CONFIG QUIET
  PATHS "${NUMLU_LUA_PREFIX}" NO_DEFAULT_PATH)
if(NOT liblua_FOUND)
  set(NUMLU_LUA_REASON "")
  foreach(cfg ver IN ZIP_LISTS liblua_CONSIDERED_CONFIGS
      liblua_CONSIDERED_VERSIONS)
    string(APPEND NUMLU_LUA_REASON "\nFound version ${ver} in ${cfg}.")
  endforeach()
  message(FATAL_ERROR "numlu needs Lua 5.5 from OneLuaPro/lua under "
    "LUA_HINTS=${LUA_HINTS} (share/cmake/liblua/libluaConfig.cmake)."
    "${NUMLU_LUA_REASON}")
endif()

# Interpreter for the kernel generator (gen-base), next to liblua
numlu_find_tool(LUA_EXECUTABLE lua "${NUMLU_LUA_PREFIX}/bin")
if(NOT LUA_EXECUTABLE)
  message(FATAL_ERROR "No Lua interpreter in ${NUMLU_LUA_PREFIX}/bin "
    "(LUA_HINTS); the kernel generator needs it.")
endif()
numlu_check_lua("${LUA_EXECUTABLE}" "The Lua interpreter of LUA_HINTS")

# Without an explicit install prefix numlu installs next to Lua, as the
# other OneLuaPro packages do (CMake's default would be a separate
# directory without lua and the tools)
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX "${LIBLUA_INSTALLDIR}" CACHE PATH
    "Install path prefix, prepended onto install directories." FORCE)
endif()
file(TO_CMAKE_PATH "${CMAKE_INSTALL_PREFIX}" NUMLU_TOOL_PREFIX)
set(NUMLU_TOOL_DIR "${NUMLU_TOOL_PREFIX}/bin")

# Tools from the install prefix, only those the options need (design #112:
# luacheck only with NUMLU_BUILD_TESTS, not in the smoke test).
# numlu_need_tool(<var> <name> <option>) records that <option> needs the
# program <name>; each program is then searched once.
set(NUMLU_TOOL_VARS "")
macro(numlu_need_tool var name opt)
  if(NOT "${var}" IN_LIST NUMLU_TOOL_VARS)
    list(APPEND NUMLU_TOOL_VARS ${var})
    set(NUMLU_TOOL_NAME_${var} ${name})
  endif()
  list(APPEND NUMLU_TOOL_OPTS_${var} ${opt})
endmacro()
if(NUMLU_BUILD_DOC)
  numlu_need_tool(LDOC_EXECUTABLE ldoc NUMLU_BUILD_DOC)
endif()
if(NUMLU_BUILD_TESTS)
  numlu_need_tool(BUSTED_EXECUTABLE busted NUMLU_BUILD_TESTS)
  # busted runs the specs with the Lua of the install prefix, where
  # lcomplex and lanes are installed (test/lua/CMakeLists.txt, design
  # #247, #249)
  numlu_need_tool(LUACHECK_EXECUTABLE luacheck NUMLU_BUILD_TESTS)
  # that Lua itself runs the regression tests of validation/ and, under
  # the sanitizers, busted's launcher
  numlu_need_tool(LUA_INSTALLED_EXECUTABLE lua NUMLU_BUILD_TESTS)
endif()
if(NUMLU_SMOKE_TEST)
  numlu_need_tool(LUA_INSTALLED_EXECUTABLE lua NUMLU_SMOKE_TEST)
  numlu_need_tool(BUSTED_EXECUTABLE busted NUMLU_SMOKE_TEST)
endif()
if(NUMLU_BUILD_VALIDATION)
  # The programs of the tools run where lanes and lcomplex are installed
  numlu_need_tool(LUA_INSTALLED_EXECUTABLE lua NUMLU_BUILD_VALIDATION)
endif()
set(NUMLU_TOOLS_FOUND "")
set(NUMLU_TOOLS_MISSING "")
foreach(var IN LISTS NUMLU_TOOL_VARS)
  numlu_find_tool(${var} ${NUMLU_TOOL_NAME_${var}} "${NUMLU_TOOL_DIR}")
  if(${var})
    list(APPEND NUMLU_TOOLS_FOUND ${var})
  else()
    list(JOIN NUMLU_TOOL_OPTS_${var} ", " opts)
    string(APPEND NUMLU_TOOLS_MISSING
      "\n  ${NUMLU_TOOL_NAME_${var}} (${opts})")
  endif()
endforeach()
if(NUMLU_TOOLS_MISSING)
  message(FATAL_ERROR "Missing in ${NUMLU_TOOL_DIR} "
    "(CMAKE_INSTALL_PREFIX/bin):${NUMLU_TOOLS_MISSING}\nInstall them "
    "there, pass the right -DCMAKE_INSTALL_PREFIX, or switch those options "
    "off.")
endif()
if(LUA_INSTALLED_EXECUTABLE)
  numlu_check_lua("${LUA_INSTALLED_EXECUTABLE}"
    "The Lua interpreter of the install prefix")
endif()

# ------------------------------------------------------------------------------
# numlu::layer_* - separate include paths per layer
# ------------------------------------------------------------------------------
# Each layer sees only the directories the design allows it (CONTRIBUTING.md,
# section 7; G12, G53): the core neither Lua nor MKL, the backend MKL
# (include path, MKL_ILP64 and the link line from MKL::MKL), the binding Lua
# (liblua, see above) but not MKL. Headers are included by their
# bare name, so header names are unique across src/ and include/. A target
# links exactly one layer.
set(NUMLU_INC_PORT    ${PROJECT_SOURCE_DIR}/src/port)
set(NUMLU_INC_CORE    ${PROJECT_SOURCE_DIR}/src/core)
set(NUMLU_INC_BACKEND ${PROJECT_SOURCE_DIR}/src/backend)
set(NUMLU_INC_BINDING ${PROJECT_SOURCE_DIR}/src/binding)
set(NUMLU_INC_PUBLIC  ${PROJECT_SOURCE_DIR}/include)

add_library(numlu_layer_port INTERFACE)
add_library(numlu::layer_port ALIAS numlu_layer_port)
target_include_directories(numlu_layer_port INTERFACE
  ${NUMLU_INC_PORT})
target_link_libraries(numlu_layer_port INTERFACE numlu::options)

add_library(numlu_layer_core INTERFACE)
add_library(numlu::layer_core ALIAS numlu_layer_core)
target_include_directories(numlu_layer_core INTERFACE
  ${NUMLU_INC_CORE} ${NUMLU_INC_PORT})
target_link_libraries(numlu_layer_core INTERFACE numlu::options)

add_library(numlu_layer_backend INTERFACE)
add_library(numlu::layer_backend ALIAS numlu_layer_backend)
target_include_directories(numlu_layer_backend INTERFACE
  ${NUMLU_INC_BACKEND} ${NUMLU_INC_CORE} ${NUMLU_INC_PORT})
target_link_libraries(numlu_layer_backend INTERFACE numlu::options MKL::MKL)

add_library(numlu_layer_binding INTERFACE)
add_library(numlu::layer_binding ALIAS numlu_layer_binding)
target_include_directories(numlu_layer_binding INTERFACE
  ${NUMLU_INC_BINDING} ${NUMLU_INC_PUBLIC} ${NUMLU_INC_BACKEND}
  ${NUMLU_INC_CORE} ${NUMLU_INC_PORT})
target_link_libraries(numlu_layer_binding INTERFACE numlu::options liblua)

# ------------------------------------------------------------------------------
# numlu::module - link settings for the Lua module (numlu.dll / numlu.so)
# ------------------------------------------------------------------------------
add_library(numlu_module INTERFACE)
add_library(numlu::module ALIAS numlu_module)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # The objects from the static MKL archives keep their visibility; without
  # --exclude-libs numlu.so would export more than 950 MKL symbols. nodelete
  # pins numlu.so, as GetModuleHandleExW pins numlu.dll (G34, design #151)
  target_link_options(numlu_module INTERFACE
    LINKER:--exclude-libs,ALL
    LINKER:-z,nodelete)
  # icx links its own libraries (libimf, libsvml, libirng, libintlc)
  # dynamically by default, so the module would need them on the library
  # path. -static-intel links them statically, except libimf: icx turns
  # the -lm of MKL's link line into a dynamic -limf, so libimf is left
  # out and the C math functions come from the C library (val-mkl-link,
  # design #213). On Windows /MT selects Intel's static libraries.
  if(NUMLU_ICX)
    target_link_options(numlu_module INTERFACE
      -static-intel -no-intel-lib=libimf)
  endif()
endif()

# ------------------------------------------------------------------------------
# Sources of numlu
# ------------------------------------------------------------------------------
# The portability layer (port-header), the core (from core-dtype on), the
# backend (from be-base on) and the binding with the module numlu (from
# bind-module on). The kernel generator
# (gen-base, gen-math) writes the kernels from tools/kernels.lua into gen/
# of the build directory; the target numlu_gen runs it, the core compiles
# numlu_gen_CORE and the backend numlu_gen_BACKEND.
include(tools/gen_kernels.cmake)
numlu_gen_kernels(numlu_gen "${PROJECT_BINARY_DIR}/gen"
  "${PROJECT_SOURCE_DIR}/tools/kernels.lua")
add_subdirectory(src/port)
add_subdirectory(src/core)
add_subdirectory(src/backend)
add_subdirectory(src/binding)

# ------------------------------------------------------------------------------
# Documentation (design #250; CONTRIBUTING.md, section 6)
# ------------------------------------------------------------------------------
# NUMLU_BUILD_DOC builds the ldoc documentation into <build>/doc: the
# reference from the ldoc blocks of the files that doc/ldoc/config.ld
# names (src/binding, lua/numlu/testing.lua) and of the elementwise
# functions, which the kernel generator writes from tools/kernels.lua to
# gen/nlgen_doc.c (numlu_gen_DOC, design #272), the manual pages of
# doc/ldoc/manual and the style numlu.css. tools/run_ldoc.cmake runs ldoc
# in the source directory, because config.ld names its files relative to
# itself, and fails on every warning of ldoc, also on a reference that
# does not resolve; it leaves out the time stamp, so that the same sources
# give the same pages.
#   cmake --build <build> --target numlu_doc
if(NUMLU_BUILD_DOC)
  set(NUMLU_DOC_DIR "${PROJECT_BINARY_DIR}/doc")
  file(GLOB NUMLU_DOC_SOURCES CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/doc/ldoc/*.ld"
    "${PROJECT_SOURCE_DIR}/doc/ldoc/*.css"
    "${PROJECT_SOURCE_DIR}/doc/ldoc/manual/*.md"
    "${PROJECT_SOURCE_DIR}/doc/ldoc/examples/*.lua"
    "${PROJECT_SOURCE_DIR}/src/binding/*.c"
    "${PROJECT_SOURCE_DIR}/lua/numlu/*.lua")
  add_custom_command(OUTPUT "${NUMLU_DOC_DIR}/index.html"
    COMMAND "${CMAKE_COMMAND}" "-DLDOC=${LDOC_EXECUTABLE}"
      "-DOUT=${NUMLU_DOC_DIR}" "-DGEN_DOC=${numlu_gen_DOC}" -P "${PROJECT_SOURCE_DIR}/tools/run_ldoc.cmake"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    DEPENDS ${NUMLU_DOC_SOURCES} "${PROJECT_SOURCE_DIR}/tools/run_ldoc.cmake"
      ${numlu_gen_DOC}
    COMMENT "Building the documentation with ldoc"
    VERBATIM)
  add_custom_target(numlu_doc ALL DEPENDS "${NUMLU_DOC_DIR}/index.html")
  add_dependencies(numlu_doc numlu_gen)
endif()

# ------------------------------------------------------------------------------
# Installation (design section 4, #87, #248)
# ------------------------------------------------------------------------------
# The layout of the OneLuaPro prefix, relative to CMAKE_INSTALL_PREFIX
# (by default the Lua prefix, see "Lua and tools"): the module goes where
# the interpreter's default package.cpath looks, <prefix>/lib/lua/5.5,
# and numlu/testing.lua, the only Lua file, where its package.path looks,
# <prefix>/share/lua/5.5 (test-lua, #249). Only these are installed; the
# static libraries of the layers, the test copy of the module and the
# validation programs are not. With NUMLU_BUILD_DOC the documentation
# goes to <prefix>/share/doc/numlu (doc-base, #250). The header of the C
# API goes to <prefix>/include, next to the headers of Lua (capi-base,
# #266). The license texts of numlu and of the oneMKL in the module go to
# <prefix>/share/doc/numlu/licenses, with or without the documentation
# (pkg-licenses, #304). Every file has its path in the list of the test
# test_install (test/lua/CMakeLists.txt, G78).
#   cmake --install <build> [--prefix <prefix>]
set(NUMLU_INSTALL_CMOD "lib/lua/5.5")
set(NUMLU_INSTALL_LMOD "share/lua/5.5")
set(NUMLU_INSTALL_INC "include")
set(NUMLU_INSTALL_DOC "share/doc/numlu")
set(NUMLU_INSTALL_LICENSES "share/doc/numlu/licenses")
# A MODULE library is installed as LIBRARY on every platform, numlu.dll
# included; it has no import library
install(TARGETS numlu LIBRARY DESTINATION ${NUMLU_INSTALL_CMOD})
install(FILES lua/numlu/testing.lua
  DESTINATION ${NUMLU_INSTALL_LMOD}/numlu)
install(FILES include/numlu.h DESTINATION ${NUMLU_INSTALL_INC})
if(NUMLU_BUILD_DOC)
  install(DIRECTORY "${NUMLU_DOC_DIR}/" DESTINATION ${NUMLU_INSTALL_DOC})
endif()
install(FILES LICENSE DESTINATION ${NUMLU_INSTALL_LICENSES}
  RENAME numlu.txt)
install(FILES "${NUMLU_MKL_LICENSE}"
  DESTINATION ${NUMLU_INSTALL_LICENSES}/oneMKL
  RENAME "license${NUMLU_MKL_LICENSE_EXT}")
install(FILES ${NUMLU_MKL_NOTICES_FILES}
  DESTINATION ${NUMLU_INSTALL_LICENSES}/oneMKL)

# ------------------------------------------------------------------------------
# Tests (design section 15, #40)
# ------------------------------------------------------------------------------
# NUMLU_BUILD_TESTS builds the C tests in test/c/ and registers them with
# CTest (task test-c), and the Lua-side tests in test/lua/: the busted
# specs, luacheck and the check of the reference data (test-lua), the
# check of the installation (build-install).
#   ctest --test-dir <build> --output-on-failure
# NUMLU_SMOKE_TEST registers the smoke tests in test/smoke/ (label
# smoke, test-smoke, design #83, #112): they check numlu where it was
# installed, with the interpreter and the packages of the install
# prefix, so they run after the installation; the superbuild switches
# them on (pkg-superbuild).
#   cmake --install <build>
#   ctest --test-dir <build> -L smoke --output-on-failure
if(NUMLU_BUILD_TESTS OR NUMLU_SMOKE_TEST)
  enable_testing()
  include(test/busted.cmake)
endif()
if(NUMLU_BUILD_TESTS)
  add_subdirectory(test/c)
  add_subdirectory(test/lua)
endif()
if(NUMLU_SMOKE_TEST)
  add_subdirectory(test/smoke)
endif()

# ------------------------------------------------------------------------------
# Validation (design section 16): regression tests of numlu's properties
# with NUMLU_BUILD_TESTS (label validation), programs that test the tools
# with NUMLU_BUILD_VALIDATION (run targets val-*)
# ------------------------------------------------------------------------------
if(NUMLU_BUILD_TESTS OR NUMLU_BUILD_VALIDATION)
  add_subdirectory(validation)
endif()

# ------------------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------------------
get_target_property(NUMLU_SUMMARY_OPTS numlu_options
  INTERFACE_COMPILE_OPTIONS)
list(JOIN NUMLU_SUMMARY_OPTS " " NUMLU_SUMMARY_OPTS)
message(STATUS "numlu ${PROJECT_VERSION}")
message(STATUS "  compiler       ${CMAKE_C_COMPILER_ID} "
  "${CMAKE_C_COMPILER_VERSION} on ${CMAKE_SYSTEM_NAME}")
if(NUMLU_MULTI_CONFIG)
  message(STATUS "  configurations ${CMAKE_CONFIGURATION_TYPES}")
else()
  message(STATUS "  build type     ${CMAKE_BUILD_TYPE}")
endif()
string(STRIP "${CMAKE_C_FLAGS} ${CMAKE_C_FLAGS_${NUMLU_BUILD_TYPE_UC}}"
  NUMLU_SUMMARY_PASSED)
message(STATUS "  flags passed   ${NUMLU_SUMMARY_PASSED}")
message(STATUS "  numlu flags    ${NUMLU_SUMMARY_OPTS}")
message(STATUS "  oneMKL         ${MKL_VERSION} (${MKL_LINK}, "
  "${MKL_INTERFACE}, ${MKL_THREADING}) in ${MKL_ROOT}")
message(STATUS "  MKL license    ${NUMLU_MKL_LICENSE}")
message(STATUS "  Lua            ${liblua_VERSION} in ${LIBLUA_INSTALLDIR}")
message(STATUS "  generator Lua  ${LUA_EXECUTABLE}")
message(STATUS "  install prefix ${CMAKE_INSTALL_PREFIX}")
foreach(var IN LISTS NUMLU_TOOLS_FOUND)
  message(STATUS "  ${var} = ${${var}}")
endforeach()
foreach(opt IN ITEMS NUMLU_BUILD_TESTS NUMLU_WERROR NUMLU_BUILD_DOC
    NUMLU_SMOKE_TEST NUMLU_BUILD_VALIDATION NUMLU_WITH_HDF5
    NUMLU_MKL_THREADING NUMLU_SANITIZE)
  message(STATUS "  ${opt} = ${${opt}}")
endforeach()
