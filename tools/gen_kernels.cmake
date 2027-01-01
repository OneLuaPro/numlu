# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# The CMake rule of the kernel generator (tasks gen-base and gen-math;
# design section 14, "Generation of the kernels", #229, #242, #270)
# ------------------------------------------------------------------------------
# Included by the top-level CMakeLists.txt; the rule measured in val-gen
# (prototype validation/templates/gen_rule.cmake).
#
# numlu_gen_kernels(<target> <out dir> <kernels.lua>) runs gen_kernels.lua
# (next to this file) with LUA_EXECUTABLE, the interpreter of LUA_HINTS,
# and creates the custom target <target>. It sets in the calling scope:
#   <target>_CORE     the generated core files (no MKL), compiled into
#                     numlu::core
#   <target>_BACKEND  those that call VML, compiled into numlu::backend
#   <target>_DOC      the ldoc blocks of kernels.lua (no code), for ldoc
# Every target that compiles a generated file needs
# add_dependencies(<its target> <target>).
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
#   * The custom target: the generated files are compiled in another
#     directory (src/core, src/backend); with Makefiles a custom
#     command reaches a target in another directory only through a
#     target-level dependency, and two targets that list the same outputs
#     could run the command twice at the same time.
#   * The generator compares its list of files with the one passed here
#     and fails if they differ.

set(NUMLU_GEN_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/gen_kernels.lua")

function(numlu_gen_kernels target dir table)
  set(core nlgen_convert.c nlgen_fill.c nlgen_compare.c nlgen_unary.c
    nlgen_binary.c nlgen_select.c nlgen_reduce.c nlgen_order.c)
  set(backend nlgen_vml.c)
  set(doc nlgen_doc.c)
  set(files ${core} ${backend} ${doc})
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
  foreach(part IN ITEMS core backend doc)
    string(TOUPPER ${part} var)
    list(TRANSFORM ${part} PREPEND "${dir}/")
    set(${target}_${var} ${${part}} PARENT_SCOPE)
  endforeach()
endfunction()
