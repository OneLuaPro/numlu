# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# Validation (design section 16, #80, #269)
# ------------------------------------------------------------------------------
# Two kinds of programs, one per val-* task of PLAN.md:
# - Regression tests of the properties that design section 16 lists for
#   the finished numlu (NUMLU_BUILD_TESTS, task val-port): the files in this
#   directory, tests val_* of CTest with the label validation.
#     ctest --test-dir <build> -L validation --output-on-failure
#   They take short loops; with NUMLU_VAL_FULL=1 in the environment they
#   run the long measurements of phase 0 (a few minutes):
#     NUMLU_VAL_FULL=1 ctest --test-dir <build> -L validation -V
# - Tests of a tool (MKL, the compiler, CMake) and what still waits for a
#   later task (NUMLU_BUILD_VALIDATION): the files in templates/, run
#   targets that print their results to the console, to repeat after an
#   update of the tool:
#     cmake --build <build> --target val-mkl-link   (val-lcomplex,
#     val-strides, val-gen, val-mkl-threads, val-nan, val-vml-mode,
#     val-lapack-nan)
# Both use the Lua interpreter of the install prefix, where lanes and
# lcomplex are installed (LUA_INSTALLED_EXECUTABLE, top-level
# CMakeLists.txt).

# numlu_val_module(<name> <source>...): a Lua module in this directory of
# the build tree, built like numlu: binding layer (Lua) and numlu::module
# (Linux: --exclude-libs, -z nodelete). The empty generator expression
# keeps multi-config generators from adding a per-configuration
# subdirectory, so the tests and run targets know the directory.
function(numlu_val_module name)
  add_library(${name} MODULE ${ARGN})
  target_link_libraries(${name} PRIVATE numlu::layer_binding numlu::module)
  set_target_properties(${name} PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")
endfunction()

# valmod: threads with Lua states of their own, arrays from closed states,
# the modules of the process and a clock for the scripts of both kinds
find_package(Threads REQUIRED)
numlu_val_module(valmod valmod.c valimage.c)
target_link_libraries(valmod PRIVATE Threads::Threads)

# ------------------------------------------------------------------------------
# Regression tests (NUMLU_BUILD_TESTS)
# ------------------------------------------------------------------------------
if(NUMLU_BUILD_TESTS)
  # fowner: a foreign module that hands its own memory to numlu through
  # the C API. Deliberately not numlu::module: it must be unloaded when
  # the last state that loaded it closes, unless numlu pinned it. On Linux
  # the rest of numlu::module without -z nodelete: icx's own libraries
  # statically, so that the module loads without icx's library path, and
  # --exclude-libs, so that it exports none of their functions.
  add_library(fowner MODULE fowner.c)
  target_include_directories(fowner PRIVATE "${PROJECT_SOURCE_DIR}/include")
  target_link_libraries(fowner PRIVATE numlu::options liblua)
  set_target_properties(fowner PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(fowner PRIVATE LINKER:--exclude-libs,ALL)
    if(NUMLU_ICX)
      target_link_options(fowner PRIVATE -static-intel
        -no-intel-lib=libimf)
    endif()
  endif()

  # numlu_val_test(<name> <command>...): a Lua test with the label validation
  # and the settings of the Lua tests (test/busted.cmake)
  function(numlu_val_test name)
    add_test(NAME ${name} COMMAND ${ARGN}
      WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set(env "NUMLU_VAL_CMOD=$<TARGET_FILE_DIR:numlu>"
      "NUMLU_VAL_HOOKS=$<TARGET_FILE_DIR:test_numlu_hooks>"
      "NUMLU_VAL_FAILSTEP=$<TARGET_FILE_DIR:test_numlu_failstep>"
      "NUMLU_VAL_LMOD=${PROJECT_SOURCE_DIR}/lua"
      "NUMLU_VAL_DIR=${CMAKE_CURRENT_BINARY_DIR}"
      ${NUMLU_LUA_TEST_ENV})
    set_tests_properties(${name} PROPERTIES LABELS validation
      TIMEOUT 900 SKIP_RETURN_CODE 77
      ENVIRONMENT "${env}" ENVIRONMENT_MODIFICATION "${NUMLU_LUA_UNSET}")
  endfunction()

  # val_iter: VML and own kernels on strided views through the iterator of
  # the core, bit for bit against contiguous calls (sections 9 and 10), a C
  # program like those of test/c; also with MKL's code path for every CPU
  # and with the one for AVX2. val_iter time prints run times.
  add_executable(val_iter val_iter.c)
  target_include_directories(val_iter PRIVATE "${PROJECT_SOURCE_DIR}/test/c")
  target_link_libraries(val_iter PRIVATE numlu::layer_backend numlu::backend)
  add_test(NAME val_iter COMMAND val_iter)
  add_test(NAME val_iter_cbwr COMMAND val_iter)
  add_test(NAME val_iter_avx2 COMMAND val_iter)
  set_tests_properties(val_iter val_iter_cbwr val_iter_avx2 PROPERTIES
    LABELS validation)
  set_tests_properties(val_iter_cbwr PROPERTIES
    ENVIRONMENT "MKL_CBWR=COMPATIBLE")
  set_tests_properties(val_iter_avx2 PROPERTIES
    ENVIRONMENT "MKL_ENABLE_INSTRUCTIONS=AVX2")

  # The runners start every case in a process of its own through a shell,
  # which crashes with the preloaded runtime of ThreadSanitizer
  # (test/busted.cmake); there only the case runs that has threads of its
  # own and no lanes, which are not instrumented (#233).
  if("thread" IN_LIST NUMLU_SANITIZE)
    numlu_val_test(val_require "${LUA_INSTALLED_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/require_once.lua" threads)
  else()
    # val_lanes: arrays between lanes, directly and through a Linda, error
    # paths, loading orders, process exit (design section 6)
    # val_gc: the threshold GC in the main state and in lanes (section 6)
    # val_submodule: numlu and its submodules from one module file, also in
    # lanes, and files that hide them (section 4)
    # val_lcomplex: lcomplex with numlu: loading, elements, lanes (sections
    # 2, 4 and 6); the arithmetic follows with ops-map (below)
    # val_foreign: memory of a foreign module, also after the module's last
    # state has closed (sections 4 and 6)
    # val_require: simultaneous require of numlu in lanes, threads and
    # several lanes universes, and a process-wide step that fails (section 6)
    foreach(name IN ITEMS lanes gc submodule lcomplex foreign require)
      numlu_val_test(val_${name} "${LUA_INSTALLED_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/val_${name}.lua")
    endforeach()
  endif()
endif()

# ------------------------------------------------------------------------------
# Tests of tools and open prototypes (NUMLU_BUILD_VALIDATION)
# ------------------------------------------------------------------------------
if(NOT NUMLU_BUILD_VALIDATION)
  return()
endif()

# LUA_CPATH_5_5 for the run targets: the modules from this directory, then
# Lua's default path (";;"), native separators for LoadLibraryExA on
# Windows
file(TO_NATIVE_PATH "${CMAKE_CURRENT_BINARY_DIR}/" NUMLU_VAL_DIR)
set(NUMLU_VAL_CPATH
  "${NUMLU_VAL_DIR}?${CMAKE_SHARED_MODULE_SUFFIX}$<SEMICOLON>$<SEMICOLON>")

# mklval: the val-mkl-link prototype, linked as numlu.dll will be: the MKL
# calls in a static library on the backend layer (the only one that sees
# mkl.h and MKL_ILP64; MKL::MKL reaches the module as a link-only
# dependency), the Lua binding and the image reader on the binding layer
# with numlu::module. The static library needs position-independent code
# to go into the Linux module.
add_library(mklval_backend STATIC templates/mklval_backend.c)
target_link_libraries(mklval_backend PRIVATE numlu::layer_backend)
set_target_properties(mklval_backend PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
numlu_val_module(mklval templates/mklval.c valimage.c)
target_include_directories(mklval PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(mklval PRIVATE mklval_backend)

# With Ninja the runner shows the link command of mklval (ninja -t
# commands); other generators: cmake --build <build> --target mklval -v
if(CMAKE_GENERATOR STREQUAL "Ninja")
  set(NUMLU_VAL_NINJA "${CMAKE_MAKE_PROGRAM}")
else()
  set(NUMLU_VAL_NINJA "-")
endif()

# val-mkl-link: static MKL in a module DLL (PLAN.md val-mkl-link; design
# sections 2, 6 and 14, #41, #82, #186); about 20 s
add_custom_target(val-mkl-link
  COMMAND "${CMAKE_COMMAND}" -E env "LUA_CPATH_5_5=${NUMLU_VAL_CPATH}"
    "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_mkl_link.lua"
    "${NUMLU_VAL_NINJA}" "${CMAKE_BINARY_DIR}"
  DEPENDS valmod mklval
  USES_TERMINAL
  VERBATIM
  COMMENT "val-mkl-link: static MKL in a module")

# cval: the val-lcomplex prototype, a complex128 array with numlu's struct
# formulas (plain multiplication, Smith division, abs through hypot),
# built like numlu, so that its kernels get numlu's floating-point
# switches; it stands in for numlu's operators until ops-map
numlu_val_module(cval templates/cval.c)

# val-lcomplex: the arithmetic of lcomplex with numlu: delegation, special
# values, 10^6 random products, quotients and absolute values bit for bit
# (PLAN.md val-lcomplex; design sections 2 and 9, #47, #177, #184); about
# 30 s
add_custom_target(val-lcomplex
  COMMAND "${CMAKE_COMMAND}" -E env "LUA_CPATH_5_5=${NUMLU_VAL_CPATH}"
    "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_lcomplex_ops.lua"
  DEPENDS cval
  USES_TERMINAL
  VERBATIM
  COMMENT "val-lcomplex: lcomplex with numlu's formulas")

# strides: the val-strides program, MKL with negative and large
# increments through the prototype of the backend's helper for 1-D views;
# a plain program on the backend layer, no Lua module (design section 16:
# a tool test). _DEFAULT_SOURCE for MAP_ANONYMOUS and MAP_NORESERVE of
# glibc, only in this file.
add_executable(strides templates/strides.c)
target_link_libraries(strides PRIVATE numlu::layer_backend)
set_target_properties(strides PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set_source_files_properties(templates/strides.c PROPERTIES
    COMPILE_DEFINITIONS _DEFAULT_SOURCE)
endif()

# val-strides: BLAS and VML with negative and large increments (PLAN.md
# val-strides; design section 10, #59, #225); about 1 min on Linux, where
# four probes read 16 GB of zero pages (skipped on Windows)
add_custom_target(val-strides
  COMMAND "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_strides.lua"
    "$<TARGET_FILE:strides>"
  DEPENDS strides
  USES_TERMINAL
  VERBATIM
  COMMENT "val-strides: BLAS and VML with negative and large increments")

# The prototype of the kernel generator: gen_kernels.lua writes the
# kernels of kernels.lua into gen/ of this build directory through the
# rule of gen_rule.cmake (stamp, byproducts, depfile, custom target). The
# generated core files are a static library on the core layer (they must
# compile without MKL), the generated VML file one on the backend layer;
# genval checks the kernels against its own references.
include(templates/gen_rule.cmake)
numlu_gen_kernels(genval_kernels "${CMAKE_CURRENT_BINARY_DIR}/gen"
  "${CMAKE_CURRENT_SOURCE_DIR}/templates/kernels.lua")
add_library(genval_core STATIC ${genval_kernels_CORE})
target_link_libraries(genval_core PRIVATE numlu::layer_core)
target_include_directories(genval_core PUBLIC "${genval_kernels_DIR}")
add_dependencies(genval_core genval_kernels)
add_library(genval_backend STATIC ${genval_kernels_BACKEND})
target_link_libraries(genval_backend PRIVATE numlu::layer_backend)
target_include_directories(genval_backend PUBLIC "${genval_kernels_DIR}")
add_dependencies(genval_backend genval_kernels)
add_executable(genval templates/genval.c)
target_link_libraries(genval PRIVATE
  numlu::layer_backend genval_backend genval_core)
add_dependencies(genval genval_kernels)
set_target_properties(genval PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")

# What val_gen.lua needs for the scratch project of the build chain: the
# compiler, generator and interpreters of this build, and mkl.h
file(TO_CMAKE_PATH "${CMAKE_CURRENT_BINARY_DIR}/gen chain" NUMLU_GEN_WORK)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/val_gen_config.lua"
  CONTENT [==[
-- Written by validation/CMakeLists.txt for val_gen.lua
return {
   cmake = [=[@CMAKE_COMMAND@]=],
   generator = [=[@CMAKE_GENERATOR@]=],
   make = [=[@CMAKE_MAKE_PROGRAM@]=],
   cc = [=[@CMAKE_C_COMPILER@]=],
   lua = [=[@LUA_EXECUTABLE@]=],
   templates = [=[@CMAKE_CURRENT_SOURCE_DIR@/templates]=],
   gendir = [=[@genval_kernels_DIR@]=],
   work = [=[@NUMLU_GEN_WORK@]=],
   mklinc = [=[@MKL_INCLUDE@]=],
}
]==] @ONLY)

# val-gen: the generated kernels against references, the generator's
# rules (errors, determinism, same bytes on every system) and the build
# chain in a scratch project (PLAN.md val-gen; design section 14, #79,
# #88); about 1 min
add_custom_target(val-gen
  COMMAND "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_gen.lua"
    "${CMAKE_CURRENT_BINARY_DIR}/val_gen_config.lua"
    "$<TARGET_FILE:genval>"
  DEPENDS genval
  USES_TERMINAL
  VERBATIM
  COMMENT "val-gen: kernel generator and its build chain")

# mtval: the val-mkl-threads prototype, linked like mklval (the MKL calls
# in a static library on the backend layer, the binding with the
# process-memory probes, the native threads and the thread-exit hook on
# the binding layer with numlu::module)
add_library(mtval_backend STATIC templates/mtval_backend.c)
target_link_libraries(mtval_backend PRIVATE numlu::layer_backend)
set_target_properties(mtval_backend PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
numlu_val_module(mtval templates/mtval.c)
target_link_libraries(mtval PRIVATE mtval_backend)

# val-mkl-threads: many lanes started one after another compute with MKL
# and end; mkl_mem_stat and the memory of the process per lane, with the
# remedies (PLAN.md val-mkl-threads; design sections 6 and 16, #88);
# about 1 min
add_custom_target(val-mkl-threads
  COMMAND "${CMAKE_COMMAND}" -E env "LUA_CPATH_5_5=${NUMLU_VAL_CPATH}"
    "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_mkl_threads.lua"
  DEPENDS mtval
  USES_TERMINAL
  VERBATIM
  COMMENT "val-mkl-threads: MKL in lanes started one after another")

# nanmod: the Lua module of val-nan, built like numlu, so its arithmetic
# gets numlu's floating-point switches; val_nan.lua uses it in the main
# state and in lanes
numlu_val_module(nanmod templates/nanmod.c)

# What val_nan.lua needs to compile its programs itself with many sets of
# switches: the compiler of this build, its syntax and numlu's own
# floating-point switches (NUMLU_FP_FLAGS of the top-level CMakeLists.txt);
# ccargs stays empty (on the test stand: a foreign target for a check)
list(JOIN NUMLU_FP_FLAGS " " NUMLU_VAL_FP_FLAGS)
if(NUMLU_MSVC_SYNTAX)
  set(NUMLU_VAL_MSVC true)
else()
  set(NUMLU_VAL_MSVC false)
endif()
set(NUMLU_NAN_WORK "${CMAKE_CURRENT_BINARY_DIR}/val-nan")
file(MAKE_DIRECTORY "${NUMLU_NAN_WORK}")
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/val_nan_config.lua"
  CONTENT [==[
-- Written by validation/CMakeLists.txt for val_nan.lua
return {
   cc = [=[@CMAKE_C_COMPILER@]=],
   ccargs = "",
   id = [=[@CMAKE_C_COMPILER_ID@]=],
   msvc = @NUMLU_VAL_MSVC@,
   fpflags = [=[@NUMLU_VAL_FP_FLAGS@]=],
   templates = [=[@CMAKE_CURRENT_SOURCE_DIR@/templates]=],
   work = [=[@NUMLU_NAN_WORK@]=],
}
]==] @ONLY)

# val-nan: the floating-point model with the compiler of this build: NaN
# checks per model, contraction to FMA and the spelling of the switch,
# the pragma, the fast-math macros, subnormal numbers and FTZ/DAZ in the
# main thread, in native threads and in lanes (PLAN.md val-nan; design
# section 14, #88, #109, #177, #184); about 1 min
add_custom_target(val-nan
  COMMAND "${CMAKE_COMMAND}" -E env "LUA_CPATH_5_5=${NUMLU_VAL_CPATH}"
    "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_nan.lua"
    "${CMAKE_CURRENT_BINARY_DIR}/val_nan_config.lua"
  DEPENDS nanmod
  USES_TERMINAL
  VERBATIM
  COMMENT "val-nan: floating-point model, NaN, FMA and subnormal numbers")

# vmlval: the val-vml-mode prototype, linked like mklval (the VML calls in
# a static library on the backend layer, the binding with native threads
# that run a Lua state of their own on the binding layer with
# numlu::module)
add_library(vmlval_backend STATIC templates/vmlval_backend.c)
target_link_libraries(vmlval_backend PRIVATE numlu::layer_backend)
set_target_properties(vmlval_backend PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
numlu_val_module(vmlval templates/vmlval.c)
target_link_libraries(vmlval PRIVATE vmlval_backend)

# val-vml-mode: VML's mode, error status and error callback per thread in
# the main thread, a native thread and lanes; which bits of a mode per
# call fall back to the thread's mode, errors with stderr and traps as
# the thread's mode (PLAN.md val-vml-mode; design sections 10 and 16,
# #88, #91, #164); a few seconds
add_custom_target(val-vml-mode
  COMMAND "${CMAKE_COMMAND}" -E env "LUA_CPATH_5_5=${NUMLU_VAL_CPATH}"
    "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_vml_mode.lua"
  DEPENDS vmlval
  USES_TERMINAL
  VERBATIM
  COMMENT "val-vml-mode: VML modes per thread and per call")

# lapacknan: the val-lapack-nan program, the LAPACK drivers of
# numlu.linalg with NaN and Inf (mkl_nan.c) and the cause of the geev
# crash with the reach of the own xerbla (mkl_geev_xerbla.c); a plain
# program on the backend layer like strides, one case per process.
add_executable(lapacknan templates/mkl_nan.c templates/mkl_geev_xerbla.c)
target_link_libraries(lapacknan PRIVATE numlu::layer_backend)
set_target_properties(lapacknan PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")

# val-lapack-nan: does static MKL crash, hang or call xerbla on NaN and
# Inf, n = 6, 50, 500, real and complex (PLAN.md val-lapack-nan; design
# section 10, #104, #118); about a minute
add_custom_target(val-lapack-nan
  COMMAND "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_lapack_nan.lua"
    "$<TARGET_FILE:lapacknan>"
  DEPENDS lapacknan
  USES_TERMINAL
  VERBATIM
  COMMENT "val-lapack-nan: LAPACK drivers with NaN and Inf")
