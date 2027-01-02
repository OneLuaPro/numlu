# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# numlu - the Lua module numlu.dll / numlu.so (design sections 4 and 14,
# #58, #223, #246, #247, #251, #252, #254, #258, #260, #261, #262,
# #263, #264, #265, #266, #271, #272, #285, #292, #293; CONTRIBUTING.md,
# section 7; G34, G56, G59)
# ------------------------------------------------------------------------------
# The binding on numlu::layer_binding (Lua, no MKL) with the backend as a
# static library, which brings the core and the portability layer, and
# MKL::MKL as a link-only dependency; numlu::module gives the link
# switches of the module on Linux. One file per submodule (lnl<sub>.c),
# each with its luaopen_numlu_<sub>. The module lands in this directory
# of the build tree under its plain name (numlu.dll, numlu.so); the empty
# generator expression keeps multi-config generators from adding a
# per-configuration subdirectory, so the tests know the directory.
set(NUMLU_BINDING_SOURCES
  lnlmodule.c lnlmodule.h lnlcapi.c lnlcapi.h lnlcomplex.c lnlcomplex.h
  lnlhint.c lnlhint.h lnloptions.c lnloptions.h lnlarray.c lnlarray.h
  lnlcall.c lnlcall.h lnllanes.c lnllanes.h lnlindex.c lnlindex.h lnlwrite.c
  lnlcreate.c lnlcompare.c lnlelem.c lnlelem.h lnlops.c lnlreduce.c
  lnlsort.c lnlselect.c lnlviews.c lnlcopy.c lnljoin.c lnlprint.c lnllinalg.c
  lnlroutine.c lnlroutine.h lnlblas.c lnllapack.c lnlfft.c lnlrandom.c
  lnlstats.c lnlio.c lnlsignal.c)

# numlu_binding_module(<target> <directory>): the module from the sources
# above, named numlu in <directory>
function(numlu_binding_module target dir)
  add_library(${target} MODULE ${NUMLU_BINDING_SOURCES})
  target_link_libraries(${target} PRIVATE numlu::layer_binding
    numlu::backend numlu::module)
  # numlu._VERSION (#246)
  target_compile_definitions(${target} PRIVATE
    "LNL_VERSION=\"${PROJECT_VERSION}\"")
  # On Windows the linker also writes numlu.lib and numlu.exp for the
  # exports; they go next to the module, because the real module and the
  # test copy below would otherwise write the same two files in this
  # directory, and two links at the same time collide (LNK1104, #251)
  set_target_properties(${target} PROPERTIES
    PREFIX ""
    OUTPUT_NAME numlu
    LIBRARY_OUTPUT_DIRECTORY "${dir}$<0:>"
    ARCHIVE_OUTPUT_DIRECTORY "${dir}$<0:>")
endfunction()

numlu_binding_module(numlu "${CMAKE_CURRENT_BINARY_DIR}")

# A test copy whose process-wide step always fails after the real steps
# (test/lua/CMakeLists.txt, design #233): built from the same sources with
# LNL_TEST_FAIL_STEP, in a directory of its own, because require finds
# luaopen_numlu only in a file named numlu
if(NUMLU_BUILD_TESTS)
  numlu_binding_module(test_numlu_failstep
    "${CMAKE_CURRENT_BINARY_DIR}/failstep")
  target_compile_definitions(test_numlu_failstep PRIVATE LNL_TEST_FAIL_STEP)
  # A test copy with the test switch of nl_alloc as the function
  # numlu.__testfailalloc(n) (lnlcall.c), for the emergency collection
  # and the paths of "not enough memory" (bind-gc, design #253), and
  # with the counters of the process-wide step (lnlmodule.c, val-port, #269)
  numlu_binding_module(test_numlu_hooks "${CMAKE_CURRENT_BINARY_DIR}/hooks")
  target_compile_definitions(test_numlu_hooks PRIVATE LNL_TEST_HOOKS)
endif()
