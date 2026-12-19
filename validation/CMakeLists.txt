# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# Phase-0 validation programs (NUMLU_BUILD_VALIDATION)
# ------------------------------------------------------------------------------
# Prototypes, not tests (PLAN.md, phase 0; design section 16): each val-*
# task adds its programs under templates/ and a run target here; val-port
# moves them onto numlu and into CTest. The run targets use the Lua
# interpreter of the install prefix, where lanes and lcomplex are installed
# (LUA_INSTALLED_EXECUTABLE, top-level CMakeLists.txt), and print their
# results to the console:
#   cmake --build <build> --target val-lanes   (val-gc, val-mkl-link,
#   val-submodule, val-lcomplex, val-strides, val-foreign, val-iter,
#   val-gen, val-mkl-threads, val-nan, val-vml-mode, val-require,
#   val-lapack-nan)

# rbuf: the minimal array userdata that stands in for numlu (see
# templates/rbuf.c). It is built like the numlu module: binding layer
# (Lua) and numlu::module (Linux: --exclude-libs, -z nodelete). The empty
# generator expression keeps multi-config generators from adding a
# per-configuration subdirectory, so the run targets know the directory.
add_library(rbuf MODULE templates/rbuf.c)
target_link_libraries(rbuf PRIVATE numlu::layer_binding numlu::module)
set_target_properties(rbuf PROPERTIES
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")

# LUA_CPATH_5_5 for the run targets: rbuf from this directory, then Lua's
# default path (";;"), native separators for LoadLibraryExA on Windows
file(TO_NATIVE_PATH "${CMAKE_CURRENT_BINARY_DIR}/" NUMLU_VAL_DIR)
set(NUMLU_VAL_CPATH
  "${NUMLU_VAL_DIR}?${CMAKE_SHARED_MODULE_SUFFIX}$<SEMICOLON>$<SEMICOLON>")

# val-lanes: lanes with the patched fork (PLAN.md val-lanes; design
# section 6, #105, #201-#203); about 20 s
add_custom_target(val-lanes
  COMMAND "${CMAKE_COMMAND}" -E env "LUA_CPATH_5_5=${NUMLU_VAL_CPATH}"
    "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_lanes.lua"
  DEPENDS rbuf
  USES_TERMINAL
  VERBATIM
  COMMENT "val-lanes: lanes measurements with rbuf")

# val-gc: the threshold GC of the own memory accounting in the main state
# and in lanes (PLAN.md val-gc; design section 6, #54, #200); about 70 s
add_custom_target(val-gc
  COMMAND "${CMAKE_COMMAND}" -E env "LUA_CPATH_5_5=${NUMLU_VAL_CPATH}"
    "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_gc.lua"
  DEPENDS rbuf
  USES_TERMINAL
  VERBATIM
  COMMENT "val-gc: threshold GC measurements with rbuf")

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
add_library(mklval MODULE templates/mklval.c templates/mklval_image.c)
target_link_libraries(mklval PRIVATE
  numlu::layer_binding numlu::module mklval_backend)
set_target_properties(mklval PROPERTIES
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")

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
  DEPENDS rbuf mklval
  USES_TERMINAL
  VERBATIM
  COMMENT "val-mkl-link: static MKL in a module")

# subval: the val-submodule prototype, one module file with the core and
# two submodules (luaopen_subval, luaopen_subval_linalg,
# luaopen_subval_fft), built like numlu; the image reader of mklval lists
# its exports
add_library(subval MODULE templates/subval.c templates/mklval_image.c)
target_link_libraries(subval PRIVATE numlu::layer_binding numlu::module)
set_target_properties(subval PROPERTIES
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")

# val-submodule: submodules from the one module file through the
# all-in-one searcher of require, also in lanes (PLAN.md val-submodule;
# design section 4, #58, #87, #164); a few seconds
add_custom_target(val-submodule
  COMMAND "${CMAKE_COMMAND}" -E env "LUA_CPATH_5_5=${NUMLU_VAL_CPATH}"
    "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_submodule.lua"
  DEPENDS subval
  USES_TERMINAL
  VERBATIM
  COMMENT "val-submodule: submodules from one module file")

# cval: the val-lcomplex prototype, a complex128 array with numlu's struct
# formulas (plain multiplication, Smith division, abs through hypot),
# built like numlu, so that its kernels get numlu's floating-point switches
add_library(cval MODULE templates/cval.c)
target_link_libraries(cval PRIVATE numlu::layer_binding numlu::module)
set_target_properties(cval PROPERTIES
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")

# val-lcomplex: lcomplex with numlu: delegation, elements, lanes, 10^6
# random products, quotients and absolute values bit for bit (PLAN.md
# val-lcomplex; design sections 2 and 9, #47, #177, #184); about 30 s
add_custom_target(val-lcomplex
  COMMAND "${CMAKE_COMMAND}" -E env "LUA_CPATH_5_5=${NUMLU_VAL_CPATH}"
    "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_lcomplex.lua"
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

# fval: the val-foreign prototype, numlu's foreign buffers with the C API
# entries fromForeign, info and lowMemory (fval_capi.h), built like numlu
# (pinned, Linux: -z nodelete). _GNU_SOURCE for dladdr of glibc, only in
# this file; dlopen pins the owner module.
add_library(fval MODULE templates/fval.c)
target_link_libraries(fval PRIVATE
  numlu::layer_binding numlu::module ${CMAKE_DL_LIBS})
set_target_properties(fval PROPERTIES
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set_source_files_properties(templates/fval.c PROPERTIES
    COMPILE_DEFINITIONS _GNU_SOURCE)
endif()

# fowner: a foreign module that hands its own memory to fval through the
# C API. Deliberately not numlu::module: it must be unloaded when the
# last state that loaded it closes, unless fval pinned it. On Linux the
# rest of numlu::module without -z nodelete: icx's own libraries
# statically, so that the module loads without icx's library path, and
# --exclude-libs, so that it exports none of their functions.
add_library(fowner MODULE templates/fowner.c)
target_link_libraries(fowner PRIVATE numlu::layer_binding)
set_target_properties(fowner PROPERTIES
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(fowner PRIVATE LINKER:--exclude-libs,ALL)
  if(NUMLU_ICX)
    target_link_options(fowner PRIVATE -static-intel)
  endif()
endif()

# val-foreign: foreign buffers with a release callback, the owner module
# unloaded before the last reference (PLAN.md val-foreign; design
# sections 4 and 6, #56, #108, #192, #195); about 10 s
add_custom_target(val-foreign
  COMMAND "${CMAKE_COMMAND}" -E env "LUA_CPATH_5_5=${NUMLU_VAL_CPATH}"
    "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_foreign.lua"
  DEPENDS fval fowner
  USES_TERMINAL
  VERBATIM
  COMMENT "val-foreign: foreign buffers and unloaded owner modules")

# iter: the val-iter program, elementwise functions on strided N-D views
# through the prototype of the iterator (planMake, planEach, the buffered
# walk): VML directly, through a buffer or after a copy, and the own
# kernels; a plain program on the backend layer like strides (the
# iterator belongs to the core, which is tested without Lua).
add_executable(iter templates/iter.c)
target_link_libraries(iter PRIVATE numlu::layer_backend)
set_target_properties(iter PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")

# val-iter: strided views through the iterator, bits and run times of
# the three ways to VML and of the own kernels (PLAN.md val-iter; design
# sections 9 and 10, #80, #165, #225); about 2 min
add_custom_target(val-iter
  COMMAND "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_iter.lua"
    "$<TARGET_FILE:iter>"
  DEPENDS iter
  USES_TERMINAL
  VERBATIM
  COMMENT "val-iter: elementwise functions on strided views")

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
add_library(mtval MODULE templates/mtval.c)
target_link_libraries(mtval PRIVATE
  numlu::layer_binding numlu::module mtval_backend)
set_target_properties(mtval PROPERTIES
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")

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
add_library(nanmod MODULE templates/nanmod.c)
target_link_libraries(nanmod PRIVATE numlu::layer_binding numlu::module)
set_target_properties(nanmod PROPERTIES
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")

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
add_library(vmlval MODULE templates/vmlval.c)
target_link_libraries(vmlval PRIVATE
  numlu::layer_binding numlu::module vmlval_backend)
set_target_properties(vmlval PROPERTIES
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")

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

# reqval: the val-require prototype, linked like mklval (mkl_set_xerbla in
# a static library on the backend layer, the binding with the once
# function, native threads and the two modules reqval and reqval.tools
# on the binding layer with numlu::module)
add_library(reqval_backend STATIC templates/reqval_backend.c)
target_link_libraries(reqval_backend PRIVATE numlu::layer_backend)
set_target_properties(reqval_backend PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
add_library(reqval MODULE templates/reqval.c)
target_link_libraries(reqval PRIVATE
  numlu::layer_binding numlu::module reqval_backend)
set_target_properties(reqval PROPERTIES
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}$<0:>")

# val-require: simultaneous require "numlu" in many lanes and in native
# threads with their own Lua state; the process-wide step runs once and
# is complete for every caller (PLAN.md val-require; design section 6,
# #88, #91, #164); a few seconds
add_custom_target(val-require
  COMMAND "${CMAKE_COMMAND}" -E env "LUA_CPATH_5_5=${NUMLU_VAL_CPATH}"
    "${LUA_INSTALLED_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/templates/val_require.lua"
  DEPENDS reqval
  USES_TERMINAL
  VERBATIM
  COMMENT "val-require: concurrent require and the once function")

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
