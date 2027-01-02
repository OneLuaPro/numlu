# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# C tests (NUMLU_BUILD_TESTS; design section 15, #40; CONTRIBUTING.md,
# section 7)
# ------------------------------------------------------------------------------
# One test program per file of the core, written with the framework
# nltest.h of this directory, each registered as a CTest test with the
# label "c". Run them from the build directory with
#   ctest --test-dir <build> --output-on-failure
# (with a multi-config generator add -C <config>).

# numlu_c_test(<name> SOURCES <file>... [LIBS <target>...] [ARGS <arg>...])
# builds the test program <name> and registers it as the test <name>. LIBS
# names the layer target the program belongs to and the libraries it
# tests; without LIBS it links numlu::options only (CONTRIBUTING.md,
# section 7: every target links one layer target or numlu::options).
function(numlu_c_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES;LIBS;ARGS")
  if(NOT arg_LIBS)
    set(arg_LIBS numlu::options)
  endif()
  add_executable(${name} ${arg_SOURCES})
  target_link_libraries(${name} PRIVATE ${arg_LIBS})
  add_test(NAME ${name} COMMAND ${name} ${arg_ARGS})
  set_tests_properties(${name} PROPERTIES LABELS c TIMEOUT 120)
endfunction()

# The framework itself (test-c): every check passes; a failing check and a
# program without checks give a non-zero exit code and the messages
numlu_c_test(test_nltest SOURCES test_nltest.c)
add_test(NAME test_nltest_fail COMMAND test_nltest fail)
set_tests_properties(test_nltest_fail PROPERTIES LABELS c TIMEOUT 120
  WILL_FAIL TRUE)
string(CONCAT NUMLU_NLTEST_FAIL_RE
  "test_nltest\\.c:[0-9]+: check failed: 1 == 2"
  ".*: check failed: message 42"
  ".*: check failed: -1 > 1 \\(-1 > 1\\)"
  ".*: check failed: 1 == 2 \\(0x0+1 == 0x0+2\\)"
  ".*: check failed: NAN == NAN \\("
  ".*: check failed: \"a\" equals NULL \\(\"a\", \"\\(null\\)\"\\)"
  ".*nltest: 6 of 22 checks failed")
add_test(NAME test_nltest_fail_output COMMAND test_nltest fail)
set_tests_properties(test_nltest_fail_output PROPERTIES LABELS c
  TIMEOUT 120 PASS_REGULAR_EXPRESSION "${NUMLU_NLTEST_FAIL_RE}")
add_test(NAME test_nltest_none COMMAND test_nltest none)
set_tests_properties(test_nltest_none PROPERTIES LABELS c TIMEOUT 120
  WILL_FAIL TRUE)

# ------------------------------------------------------------------------------
# Portability layer (port-header)
# ------------------------------------------------------------------------------
find_package(Threads REQUIRED)

# Checked arithmetic, 128-bit product, NL_PI, atomics, nl_alloc, the test
# switch, once function, thread-exit hook, entropy. The allocation of
# 2^62 bytes must give NULL under ASan too.
numlu_c_test(test_port SOURCES test_port.c
  LIBS numlu::layer_port numlu::port Threads::Threads)
set_property(TEST test_port APPEND PROPERTY ENVIRONMENT
  "ASAN_OPTIONS=allocator_may_return_null=1"
  "TSAN_OPTIONS=allocator_may_return_null=1")

# Pinning and NL_EXPORT: two copies of the module pinmod, built like numlu
# but without numlu::module, whose -z nodelete would pin both on Linux;
# with icx on Linux they take its switch for Intel's own libraries, which
# are not on the library path (design #213)
foreach(copy IN ITEMS pinned control)
  add_library(test_pinmod_${copy} MODULE pinmod.c)
  target_link_libraries(test_pinmod_${copy} PRIVATE numlu::layer_port)
  if(NUMLU_ICX AND NOT WIN32)
    target_link_options(test_pinmod_${copy} PRIVATE
      -static-intel -no-intel-lib=libimf)
  endif()
endforeach()
numlu_c_test(test_port_pin SOURCES test_port_pin.c
  LIBS numlu::layer_port numlu::port ${CMAKE_DL_LIBS}
  ARGS $<TARGET_FILE:test_pinmod_pinned> $<TARGET_FILE:test_pinmod_control>)
add_dependencies(test_port_pin test_pinmod_pinned test_pinmod_control)

# Numbers and text, error texts (port-text): fixed texts, the texts the
# reader refuses, round trips, threads
numlu_c_test(test_port_text SOURCES test_port_text.c
  LIBS numlu::layer_port numlu::port Threads::Threads)

# The same under a German process locale, through a module built like
# numlu (on Windows with its own C runtime). A missing locale gives exit
# code 77, shown by CTest as "Skipped".
add_library(test_textmod MODULE textmod.c)
target_link_libraries(test_textmod PRIVATE numlu::layer_port numlu::port)
if(NUMLU_ICX AND NOT WIN32)
  target_link_options(test_textmod PRIVATE
    -static-intel -no-intel-lib=libimf)
endif()
if(WIN32)
  set(NUMLU_GERMAN_LOCALE de-DE)
else()
  set(NUMLU_GERMAN_LOCALE de_DE.UTF-8)
endif()
numlu_c_test(test_port_text_locale SOURCES test_port_text_locale.c
  LIBS numlu::layer_port ${CMAKE_DL_LIBS} Threads::Threads
  ARGS $<TARGET_FILE:test_textmod> ${NUMLU_GERMAN_LOCALE})
add_dependencies(test_port_text_locale test_textmod)
set_tests_properties(test_port_text_locale PROPERTIES SKIP_RETURN_CODE 77)

# The header stands alone under strict C11 with numlu's warnings, and its
# #error stops a translation unit compiled with fast-math (design #184):
# the compiler is run on port_header.c with syntax checking only
if(NUMLU_MSVC_SYNTAX)
  set(NUMLU_SYNTAX_ONLY /Zs -Qstd:c11 /W4 /WX "/I${NUMLU_INC_PORT}")
  # icx defines __FAST_MATH__ only with /fp:fast=2, not with /fp:fast
  # (build-base); __FINITE_MATH_ONLY__ stays 0 there (val-nan)
  set(NUMLU_FAST_MATH_NAMES fp_fast2)
  set(NUMLU_FAST_MATH_FLAGS /fp:fast=2)
else()
  set(NUMLU_SYNTAX_ONLY -fsyntax-only -std=c11 -Wall -Wextra -Wpedantic
    -Werror "-I${NUMLU_INC_PORT}")
  set(NUMLU_FAST_MATH_NAMES fast_math finite_math_only)
  set(NUMLU_FAST_MATH_FLAGS -ffast-math -ffinite-math-only)
endif()
add_test(NAME test_port_header_alone
  COMMAND "${CMAKE_C_COMPILER}" ${NUMLU_SYNTAX_ONLY}
    "${CMAKE_CURRENT_SOURCE_DIR}/port_header.c")
set_tests_properties(test_port_header_alone PROPERTIES LABELS c
  TIMEOUT 120)
foreach(name flag IN ZIP_LISTS NUMLU_FAST_MATH_NAMES NUMLU_FAST_MATH_FLAGS)
  add_test(NAME test_port_header_${name}
    COMMAND "${CMAKE_C_COMPILER}" ${NUMLU_SYNTAX_ONLY} ${flag}
      "${CMAKE_CURRENT_SOURCE_DIR}/port_header.c")
  set_tests_properties(test_port_header_${name} PROPERTIES LABELS c
    TIMEOUT 120 PASS_REGULAR_EXPRESSION "numlu refuses fast-math")
endforeach()

# ------------------------------------------------------------------------------
# Core (core-dtype)
# ------------------------------------------------------------------------------
# dtypes: descriptors, names, the promotion table and same_kind over all
# pairs and their laws over all triples; complex arithmetic against fixed
# bits and against the formulas one rounded operation at a time
numlu_c_test(test_core_dtype SOURCES test_core_dtype.c
  LIBS numlu::layer_core numlu::core)

# Buffers (core-buffer): own and foreign memory, references, the counters,
# failed allocations, threads that drop references at the same time, and
# the pin of the module of a release callback and of static data: three
# copies of the module bufmod, built like pinmod (the callback, the data,
# a control that is unloaded)
foreach(copy IN ITEMS callback data control)
  add_library(test_bufmod_${copy} MODULE bufmod.c)
  target_link_libraries(test_bufmod_${copy} PRIVATE numlu::layer_port)
  if(NUMLU_ICX AND NOT WIN32)
    target_link_options(test_bufmod_${copy} PRIVATE
      -static-intel -no-intel-lib=libimf)
  endif()
endforeach()
numlu_c_test(test_core_buffer SOURCES test_core_buffer.c
  LIBS numlu::layer_core numlu::core ${CMAKE_DL_LIBS} Threads::Threads
  ARGS $<TARGET_FILE:test_bufmod_callback> $<TARGET_FILE:test_bufmod_data>
    $<TARGET_FILE:test_bufmod_control>)
add_dependencies(test_core_buffer test_bufmod_callback test_bufmod_data
  test_bufmod_control)
set_property(TEST test_core_buffer APPEND PROPERTY ENVIRONMENT
  "ASAN_OPTIONS=allocator_may_return_null=1"
  "TSAN_OPTIONS=allocator_may_return_null=1")

# Array headers (core-array): new arrays, views with offset and signed
# byte strides, their checks against an enumeration of every element,
# contiguity, clones, and threads that clone one array at the same time
numlu_c_test(test_core_array SOURCES test_core_array.c
  LIBS numlu::layer_core numlu::core Threads::Threads)
set_property(TEST test_core_array APPEND PROPERTY ENVIRONMENT
  "ASAN_OPTIONS=allocator_may_return_null=1"
  "TSAN_OPTIONS=allocator_may_return_null=1")

# The iterator (core-iter): broadcasting, the overlap test against an
# enumeration of the bytes of view pairs, temporary copies, the plan with
# tiles, both walks against an enumeration of every element of random
# views, failed allocations, and threads that walk at the same time
numlu_c_test(test_core_iter SOURCES test_core_iter.c
  LIBS numlu::layer_core numlu::core Threads::Threads)
set_property(TEST test_core_iter APPEND PROPERTY ENVIRONMENT
  "ASAN_OPTIONS=allocator_may_return_null=1"
  "TSAN_OPTIONS=allocator_may_return_null=1")

# The kernels of the generator (gen-base): the tables against nldtype.h,
# every kernel against a reference on edge values of every dtype, isclose
# against NumPy, the exact results as two hashes, and walks through the
# iterator
numlu_c_test(test_core_kernel SOURCES test_core_kernel.c
  LIBS numlu::layer_core numlu::core)

# The elementwise functions numlu computes itself (gen-math): the result
# dtypes against section 21 of the API catalog, every kernel on all pairs
# of the edge values against references written another way, in every
# layout, the exact results as one hash, and scalars through the iterator
numlu_c_test(test_core_math SOURCES test_core_math.c
  LIBS numlu::layer_core numlu::core)

# The reductions (red-sum): their table against section 21 of the API
# catalog, whole arrays and every axis of random layouts bit by bit against
# references written another way, results into random layouts and other
# dtypes, results that share memory with the array, failed allocations
numlu_c_test(test_core_reduce SOURCES test_core_reduce.c
  LIBS numlu::layer_core numlu::core)

# Sorting and searching (sel-sort): every axis of random layouts against
# the properties that define the stable order, the distinct elements, the
# search against counting, unsorted arrays, failed allocations
numlu_c_test(test_core_sort SOURCES test_core_sort.c
  LIBS numlu::layer_core numlu::core)

# Selection by indices and masks (sel-index): random layouts of every array
# against the definition, wrong indices, shared memory, failed allocations
numlu_c_test(test_core_select SOURCES test_core_select.c
  LIBS numlu::layer_core numlu::core)

# The search for NaN and infinity, alone and with a copy (linalg-finite):
# random layouts against the definition, the end at the first one, wrong
# arguments, the messages
numlu_c_test(test_core_finite SOURCES test_core_finite.c
  LIBS numlu::layer_core numlu::core)

# The core as a whole in a module built like numlu.so (test-linux-core):
# its one NL_EXPORT function walks the core, nothing of the core or of the
# portability layer is visible; on Linux -z nodelete keeps it loaded, and
# nm finds no other symbol in its dynamic symbol table
add_library(test_coremod MODULE coremod.c)
target_link_libraries(test_coremod PRIVATE numlu::layer_core numlu::core
  numlu::module)
numlu_c_test(test_core_module SOURCES test_core_module.c
  LIBS numlu::layer_core numlu::core ${CMAKE_DL_LIBS}
  ARGS $<TARGET_FILE:test_coremod>)
add_dependencies(test_core_module test_coremod)
if(NOT WIN32)
  add_test(NAME test_core_module_exports
    COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}"
      "-DMODULE=$<TARGET_FILE:test_coremod>" -DEXPORTS=coremodRun
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check_exports.cmake")
  set_tests_properties(test_core_module_exports PROPERTIES LABELS c
    TIMEOUT 120)
endif()

# The headers of the core stand alone under strict C11 with numlu's
# warnings (each includes nlport.h first)
if(NUMLU_MSVC_SYNTAX)
  set(NUMLU_SYNTAX_CORE "/I${NUMLU_INC_CORE}")
else()
  set(NUMLU_SYNTAX_CORE "-I${NUMLU_INC_CORE}")
endif()
add_test(NAME test_core_header_alone
  COMMAND "${CMAKE_C_COMPILER}" ${NUMLU_SYNTAX_ONLY} ${NUMLU_SYNTAX_CORE}
    "${CMAKE_CURRENT_SOURCE_DIR}/core_header.c")
set_tests_properties(test_core_header_alone PROPERTIES LABELS c
  TIMEOUT 120)

# ------------------------------------------------------------------------------
# Backend (be-base)
# ------------------------------------------------------------------------------
# One program in six processes (MKL calls such as mkl_cbwr_set and
# mkl_get_version cannot be undone): the base checks, with numlu's xerbla,
# which prints nothing (MKL's message fails the test); threads one after
# another whose MKL buffers are freed by the thread-exit hook; the
# load-time step, after which mkl_cbwr_set still succeeds, and its
# counter-check; numlu._BACKEND against mkl_get_version and the version
# CMake found; and MKL's own xerbla without the step, which prints.
numlu_c_test(test_backend SOURCES test_backend.c
  LIBS numlu::layer_backend numlu::backend Threads::Threads)
target_compile_definitions(test_backend PRIVATE
  "NLT_MKL_VERSION=\"${MKL_VERSION}\"")
set(NUMLU_MKL_XERBLA_RE "incorrect on entry to")
set_tests_properties(test_backend PROPERTIES
  FAIL_REGULAR_EXPRESSION "${NUMLU_MKL_XERBLA_RE}")
foreach(part IN ITEMS threads cbwr cbwr-blocked version xerbla-default)
  string(REPLACE "-" "_" name "test_backend_${part}")
  add_test(NAME ${name} COMMAND test_backend ${part})
  set_tests_properties(${name} PROPERTIES LABELS c TIMEOUT 120)
endforeach()
set_tests_properties(test_backend_threads test_backend_cbwr
  test_backend_cbwr_blocked test_backend_version PROPERTIES
  FAIL_REGULAR_EXPRESSION "${NUMLU_MKL_XERBLA_RE}")
set_tests_properties(test_backend_xerbla_default PROPERTIES
  PASS_REGULAR_EXPRESSION
  "${NUMLU_MKL_XERBLA_RE} DGESV.*nltest: [0-9]+ checks passed")

# The generated VML block functions (gen-math): with the own kernels they
# answer every pair of dtypes of the API catalog exactly once, give what
# one direct VML call gives in every layout and in place, and match the C
# library and NumPy
numlu_c_test(test_backend_vml SOURCES test_backend_vml.c
  LIBS numlu::layer_backend numlu::backend Threads::Threads)

# BLAS and the helpers for LAPACK (be-mkl): views as vectors and matrices
# against the definition of increment and leading dimension, every BLAS
# routine against its formula in random lengths and strides, what is
# refused
numlu_c_test(test_backend_blas SOURCES test_backend_blas.c
  LIBS numlu::layer_backend numlu::backend Threads::Threads)

# LAPACK (be-mkl, lapack-solve): the workspace, every routine on matrices
# whose factors and solutions are known, singular matrices, wrong pivots,
# what is refused, routines with two and three workspaces
numlu_c_test(test_backend_lapack SOURCES test_backend_lapack.c
  LIBS numlu::layer_backend numlu::backend Threads::Threads)
set_tests_properties(test_backend_blas test_backend_lapack PROPERTIES
  FAIL_REGULAR_EXPRESSION "${NUMLU_MKL_XERBLA_RE}")
set_property(TEST test_backend_lapack APPEND PROPERTY ENVIRONMENT
  "ASAN_OPTIONS=allocator_may_return_null=1"
  "TSAN_OPTIONS=allocator_may_return_null=1")

# The backend in a module built like numlu.so (G56): bemod.c on the
# binding layer, which sees no MKL, the backend and the backend half
# bemodbe.c as static libraries; one NL_EXPORT function, nothing of the
# backend or of MKL visible (on Linux nm finds no other symbol)
add_library(test_bemodbe STATIC bemodbe.c bemodbe.h)
target_link_libraries(test_bemodbe PRIVATE numlu::layer_backend)
target_link_libraries(test_bemodbe PUBLIC numlu::backend)
set_target_properties(test_bemodbe PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(test_bemod MODULE bemod.c)
target_link_libraries(test_bemod PRIVATE numlu::layer_binding test_bemodbe
  numlu::module)
numlu_c_test(test_backend_module SOURCES test_backend_module.c
  LIBS numlu::layer_port ${CMAKE_DL_LIBS}
  ARGS $<TARGET_FILE:test_bemod>)
add_dependencies(test_backend_module test_bemod)
if(NOT WIN32)
  add_test(NAME test_backend_module_exports
    COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}"
      "-DMODULE=$<TARGET_FILE:test_bemod>" -DEXPORTS=bemodRun
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check_exports.cmake")
  set_tests_properties(test_backend_module_exports PROPERTIES LABELS c
    TIMEOUT 120)
endif()

# The headers of the backend, except bemkl.h, stand alone without MKL's
# include path, as the binding sees them
if(NUMLU_MSVC_SYNTAX)
  set(NUMLU_SYNTAX_BACKEND "/I${NUMLU_INC_BACKEND}")
else()
  set(NUMLU_SYNTAX_BACKEND "-I${NUMLU_INC_BACKEND}")
endif()
add_test(NAME test_backend_header_alone
  COMMAND "${CMAKE_C_COMPILER}" ${NUMLU_SYNTAX_ONLY} ${NUMLU_SYNTAX_CORE}
    ${NUMLU_SYNTAX_BACKEND}
    "${CMAKE_CURRENT_SOURCE_DIR}/backend_header.c")
set_tests_properties(test_backend_header_alone PROPERTIES LABELS c
  TIMEOUT 120)
