# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# numlu_backend - the backend, the only layer that calls MKL (design
# sections 4 and 14, #213, #245; CONTRIBUTING.md, section 7; G56)
# ------------------------------------------------------------------------------
# A static library that links numlu::layer_backend privately, so MKL::MKL
# reaches whoever links it (the module, the C tests) as a link-only
# dependency, and the binding sources see neither mkl.h nor MKL_ILP64;
# position-independent for numlu.so on Linux. It builds on the core (the
# iterator, the status codes, the complex structs), which brings the
# portability layer (the once function and the thread-exit hook). The
# block functions that call VML come from the kernel generator
# (numlu_gen_BACKEND, tables in bevml.h; gen-math, #270). beblas and
# belapack carry BLAS and the helpers for LAPACK (be-mkl, #291).
add_library(numlu_backend STATIC bebase.c bebase.h beblas.c beblas.h
  belapack.c belapack.h bemkl.h bevml.c bevml.h bevmlgen.h
  ${numlu_gen_BACKEND})
add_library(numlu::backend ALIAS numlu_backend)
add_dependencies(numlu_backend numlu_gen)
target_link_libraries(numlu_backend PRIVATE numlu::layer_backend)
target_link_libraries(numlu_backend PUBLIC numlu::core)
set_target_properties(numlu_backend PROPERTIES POSITION_INDEPENDENT_CODE ON)
