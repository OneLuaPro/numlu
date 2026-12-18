# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# The generated backend files, in a directory of their own (as
# src/backend); compiled against mkl.h, not linked
add_library(genchain_backend STATIC ${genchain_kernels_BACKEND})
target_include_directories(genchain_backend PRIVATE
  "${genchain_kernels_DIR}" "${GENCHAIN_MKL_INCLUDE}")
target_compile_definitions(genchain_backend PRIVATE MKL_ILP64)
add_dependencies(genchain_backend genchain_kernels)
