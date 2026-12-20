# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# check_installed.cmake - the fixture of the smoke tests (task
# test-smoke): every installed file has the bytes of its source in the
# build or source tree, so the smoke tests check what was just built
# and not an older installation.
#
#   cmake -DFILES=<source>,<installed>,<source>,<installed>,...
#         -P check_installed.cmake

cmake_minimum_required(VERSION 3.31)

if(NOT DEFINED FILES OR FILES STREQUAL "")
  message(FATAL_ERROR "check_installed: -DFILES=... is missing")
endif()
string(REPLACE "," ";" FILES "${FILES}")
list(LENGTH FILES n)
math(EXPR odd "${n} % 2")
if(odd)
  message(FATAL_ERROR "check_installed: FILES needs pairs of paths")
endif()

set(problems "")
while(FILES)
  list(POP_FRONT FILES source installed)
  if(NOT EXISTS "${source}")
    string(APPEND problems "\n  ${source} does not exist")
  elseif(NOT EXISTS "${installed}")
    string(APPEND problems "\n  ${installed} does not exist")
  else()
    file(SHA256 "${source}" a)
    file(SHA256 "${installed}" b)
    if(NOT a STREQUAL b)
      string(APPEND problems
        "\n  ${installed} differs from ${source}")
    endif()
  endif()
endwhile()
if(problems)
  message(FATAL_ERROR "check_installed: the installation is not the "
    "one just built:${problems}\nRun cmake --install <build> (with "
    "--config <config> for a multi-config generator) before the smoke "
    "tests.")
endif()
message("check_installed: the installation is the one just built")
