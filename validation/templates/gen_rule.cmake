# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# val-gen: the CMake rule of the kernel generator (prototype)
# ------------------------------------------------------------------------------
# Included by validation/CMakeLists.txt and by the scratch project
# genchain/ that val_gen.lua builds to check the build chain (PLAN.md
# val-gen; design section 14, #79, #88). gen-base moves it into the
# CMake code of numlu.
#
# numlu_gen_kernels(<target> <out dir> <kernels.lua>) runs gen_kernels.lua
# (next to this file) with LUA_EXECUTABLE, the interpreter of LUA_HINTS,
# and creates the custom target <target>. It sets in the calling scope:
#   <target>_DIR      the out dir (include path for the generated headers)
#   <target>_CORE     the generated core files (no MKL)
#   <target>_BACKEND  the generated backend files (VML)
# Every target that compiles a generated file or includes a generated
# header needs add_dependencies(<its target> <target>).
#
# Why this form (measured in val-gen, design #229):
#   * OUTPUT is a stamp, the generated files are BYPRODUCTS, and the
#     generator writes a file only when its content changed: a touched
#     kernels.lua reruns the generator and recompiles nothing, with Ninja
#     and with Makefiles. With the generated files as OUTPUT, Makefiles
#     would rerun the generator on every build from then on (the files
#     keep their old time).
#   * DEPFILE: the generator lists every Lua file it loaded, so a new
#     helper module of the generator needs no change here. DEPENDS keeps
#     the generator, the table and the interpreter.
#   * The custom target: the core and the backend are separate targets
#     (in numlu in separate directories); with Makefiles a custom command
#     reaches a target in another directory only through a target-level
#     dependency, and two targets in one directory that list the same
#     outputs could run the command twice at the same time.
#   * The generator compares its list of files with the one passed here
#     and fails if they differ.

set(NUMLU_GEN_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/gen_kernels.lua")

function(numlu_gen_kernels target dir table)
  set(core gen_kernels.h gen_convert.c gen_compare.c gen_arith.c)
  set(backend gen_vml.h gen_vml.c)
  set(files ${core} ${backend})
  list(TRANSFORM files PREPEND "${dir}/" OUTPUT_VARIABLE paths)
  file(MAKE_DIRECTORY "${dir}")
  add_custom_command(
    OUTPUT "${dir}/gen.stamp"
    BYPRODUCTS ${paths}
    COMMAND "${LUA_EXECUTABLE}" -E "${NUMLU_GEN_SCRIPT}" "${table}"
      "${dir}" "${dir}/gen.d" "${dir}/gen.stamp" ${files}
    DEPENDS "${NUMLU_GEN_SCRIPT}" "${table}" "${LUA_EXECUTABLE}"
    DEPFILE "${dir}/gen.d"
    COMMENT "Generating kernels from kernels.lua"
    VERBATIM)
  add_custom_target(${target} DEPENDS "${dir}/gen.stamp")
  list(FILTER core INCLUDE REGEX "[.]c$")
  list(FILTER backend INCLUDE REGEX "[.]c$")
  list(TRANSFORM core PREPEND "${dir}/")
  list(TRANSFORM backend PREPEND "${dir}/")
  set(${target}_DIR "${dir}" PARENT_SCOPE)
  set(${target}_CORE ${core} PARENT_SCOPE)
  set(${target}_BACKEND ${backend} PARENT_SCOPE)
endfunction()
