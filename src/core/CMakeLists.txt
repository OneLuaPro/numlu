# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# numlu_core - the core, which knows neither Lua nor MKL (design section 4;
# CONTRIBUTING.md, section 7)
# ------------------------------------------------------------------------------
# A static library on numlu::layer_core, linked into the module and into
# the C tests; position-independent for numlu.so on Linux (G56). It links
# the portability layer, whose test switch NL_TEST_HOOKS reaches it and
# its tests. On Linux the C math library comes along for hypot in
# nlcomplex.h and for floor, fmod and the like in the kernels; the C
# runtime of Windows has them built in. The buffers pin
# modules through numlu::port, whose dl library comes along with it. The
# array headers (nlarray.h) are views on the buffers, which the iterator
# (nliter.h) walks for the elementwise functions, with the kernels that the
# generator writes into the build directory (numlu_gen_CORE, tables in
# nlkernel.h). The reductions and the cumulative functions have a walk of
# their own (nlreduce.h), as have sorting and searching (nlsort.h) and the
# selection by indices and masks (nlselect.h). The copy that looks for NaN
# and infinity on the way (nlfinite.h) goes through the iterator.
add_library(numlu_core STATIC nldtype.c nldtype.h nlcomplex.h
  nlbuffer.c nlbuffer.h nlstatus.h nlarray.c nlarray.h nliter.c nliter.h
  nlkernel.c nlkernel.h nlmath.h nlreduce.c nlreduce.h nlsort.c nlsort.h
  nlselect.c nlselect.h nlfinite.c nlfinite.h
  ${numlu_gen_CORE})
add_library(numlu::core ALIAS numlu_core)
add_dependencies(numlu_core numlu_gen)
target_link_libraries(numlu_core PRIVATE numlu::layer_core)
target_link_libraries(numlu_core PUBLIC numlu::port)
if(NOT WIN32)
  target_link_libraries(numlu_core PUBLIC m)
endif()
set_target_properties(numlu_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
