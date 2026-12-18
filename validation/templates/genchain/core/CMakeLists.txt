# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# The generated core files, in a directory of their own (as src/core)
add_library(genchain_core STATIC ${genchain_kernels_CORE})
target_include_directories(genchain_core PUBLIC "${genchain_kernels_DIR}")
add_dependencies(genchain_core genchain_kernels)
