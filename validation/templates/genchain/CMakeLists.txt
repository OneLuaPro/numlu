# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# val-gen: scratch project for the build chain of the kernel generator
# ------------------------------------------------------------------------------
# val_gen.lua copies this directory, gen_rule.cmake, gen_kernels.lua,
# gen_dtypes.lua and kernels.lua into "<build>/validation/gen chain/src"
# (a path with a space), configures it with the compiler and generator of
# the numlu build through an initial cache, then touches and changes the
# copies and counts generator runs and compilations. The generated core
# and backend files go into two libraries in two directories, as in
# numlu; the program main links only the core (no MKL to link).
#
# Cache variables (from val_gen.lua):
#   LUA_EXECUTABLE   the interpreter of LUA_HINTS
#   GENCHAIN_MKL_INCLUDE  include directory of oneMKL (mkl.h)
#   GENCHAIN_VARIANT ""         the rule of gen_rule.cmake
#                    nodepfile  the rule without DEPFILE
#                    outputs    the generated files as OUTPUT, no stamp
#                               (counter-checks)

cmake_minimum_required(VERSION 3.31)
project(genchain LANGUAGES C)

include("${CMAKE_CURRENT_SOURCE_DIR}/gen_rule.cmake")
set(GEN "${CMAKE_CURRENT_BINARY_DIR}/gen")
set(TABLE "${CMAKE_CURRENT_SOURCE_DIR}/kernels.lua")
set(FILES gen_kernels.h gen_convert.c gen_compare.c gen_arith.c
  gen_vml.h gen_vml.c)

if(GENCHAIN_VARIANT STREQUAL "")
  numlu_gen_kernels(genchain_kernels "${GEN}" "${TABLE}")
else()
  # Counter-checks: the rule with one of its parts left out
  list(TRANSFORM FILES PREPEND "${GEN}/" OUTPUT_VARIABLE paths)
  file(MAKE_DIRECTORY "${GEN}")
  set(cmd "${LUA_EXECUTABLE}" -E "${NUMLU_GEN_SCRIPT}" "${TABLE}" "${GEN}"
    "${GEN}/gen.d" "${GEN}/gen.stamp" ${FILES})
  if(GENCHAIN_VARIANT STREQUAL "nodepfile")
    add_custom_command(OUTPUT "${GEN}/gen.stamp" BYPRODUCTS ${paths}
      COMMAND ${cmd}
      DEPENDS "${NUMLU_GEN_SCRIPT}" "${TABLE}"
      COMMENT "Generating kernels from kernels.lua"
      VERBATIM)
    add_custom_target(genchain_kernels DEPENDS "${GEN}/gen.stamp")
  elseif(GENCHAIN_VARIANT STREQUAL "outputs")
    add_custom_command(OUTPUT ${paths}
      COMMAND ${cmd}
      DEPENDS "${NUMLU_GEN_SCRIPT}" "${TABLE}"
      DEPFILE "${GEN}/gen.d"
      COMMENT "Generating kernels from kernels.lua"
      VERBATIM)
    add_custom_target(genchain_kernels DEPENDS ${paths})
  else()
    message(FATAL_ERROR "GENCHAIN_VARIANT=${GENCHAIN_VARIANT}")
  endif()
  set(genchain_kernels_DIR "${GEN}")
  set(genchain_kernels_CORE "${GEN}/gen_convert.c" "${GEN}/gen_compare.c"
    "${GEN}/gen_arith.c")
  set(genchain_kernels_BACKEND "${GEN}/gen_vml.c")
endif()

add_subdirectory(core)
add_subdirectory(backend)
add_executable(main main.c)
target_link_libraries(main PRIVATE genchain_core)
