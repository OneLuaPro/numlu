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
# portability layer (the once function and the thread-exit hook).
add_library(numlu_backend STATIC bebase.c bebase.h bemkl.h)
add_library(numlu::backend ALIAS numlu_backend)
target_link_libraries(numlu_backend PRIVATE numlu::layer_backend)
target_link_libraries(numlu_backend PUBLIC numlu::core)
set_target_properties(numlu_backend PROPERTIES POSITION_INDEPENDENT_CODE ON)
