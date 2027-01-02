# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# Smoke tests (NUMLU_SMOKE_TEST; design section 14, #83, #112)
# ------------------------------------------------------------------------------
# Task test-smoke. The superbuild runs them after it has installed numlu
# into the OneLuaPro prefix (pkg-superbuild); they take seconds and catch
# the most frequent error, a module that builds but does not load in the
# finished distribution. Every test has the label smoke:
#
#   test_smoke_installed  the installed numlu module, numlu/testing.lua,
#                         numlu.h and the license texts have the bytes of
#                         the ones just built (a fixture: without
#                         cmake --install the other tests do not run)
#   test_smoke_lua        lua -E of the install prefix runs smoke.lua: the
#                         interpreter finds numlu and numlu/testing.lua
#                         with its default paths in the install prefix,
#                         numlu loads with lcomplex, makes arrays and
#                         computes complex products and quotients and a
#                         subnormal number
#   test_smoke_busted     busted of the install prefix runs smoke_spec.lua:
#                         the same with busted, numlu.testing, arrays and
#                         lcomplex values to a lane and back, and a
#                         subnormal number in a lane (not
#                         under ThreadSanitizer, which reports races
#                         inside Lua and lanes, as in test/lua)
#
# Unlike the tests of test/lua they leave package.path and package.cpath
# as the interpreter sets them; only LUA_PATH, LUA_CPATH and LUA_INIT of
# the environment are removed (test/busted.cmake). The later tasks add
# their checks to smokecheck.lua and smoke_spec.lua: solve (linalg-solve)
# and one FFT (fft-1d).

# The prefix as the interpreter sees it: its default paths start from
# the directory of the executable, in which symbolic links are resolved
# (/proc/self/exe on Linux). The prefix exists, the tools were found in it.
file(REAL_PATH "${NUMLU_TOOL_PREFIX}" NUMLU_SMOKE_PREFIX)
set(env "NUMLU_SMOKE_PREFIX=${NUMLU_SMOKE_PREFIX}"
  "NUMLU_TEST_VERSION=numlu ${PROJECT_VERSION}"
  "NUMLU_TEST_BACKEND=MKL ${NUMLU_MKL_MAJOR_UPDATE}"
  ${NUMLU_LUA_TEST_ENV})

# Pairs of the file built and the file installed; the destinations are
# written out, as in the list of test_install (G78)
set(files
  "$<TARGET_FILE:numlu>"
  "${NUMLU_SMOKE_PREFIX}/lib/lua/5.5/$<TARGET_FILE_NAME:numlu>"
  "${PROJECT_SOURCE_DIR}/lua/numlu/testing.lua"
  "${NUMLU_SMOKE_PREFIX}/share/lua/5.5/numlu/testing.lua"
  "${PROJECT_SOURCE_DIR}/include/numlu.h"
  "${NUMLU_SMOKE_PREFIX}/include/numlu.h"
  "${PROJECT_SOURCE_DIR}/LICENSE"
  "${NUMLU_SMOKE_PREFIX}/share/doc/numlu/licenses/numlu.txt"
  "${NUMLU_MKL_LICENSE}"
  "${NUMLU_SMOKE_PREFIX}/share/doc/numlu/licenses/oneMKL/license${NUMLU_MKL_LICENSE_EXT}")
foreach(file IN LISTS NUMLU_MKL_NOTICES_FILES)
  cmake_path(GET file FILENAME name)
  list(APPEND files "${file}"
    "${NUMLU_SMOKE_PREFIX}/share/doc/numlu/licenses/oneMKL/${name}")
endforeach()
list(JOIN files "," files)
add_test(NAME test_smoke_installed
  COMMAND "${CMAKE_COMMAND}" "-DFILES=${files}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_installed.cmake")
set_tests_properties(test_smoke_installed PROPERTIES LABELS smoke
  TIMEOUT 120 FIXTURES_SETUP numlu_smoke)

add_test(NAME test_smoke_lua
  COMMAND "${LUA_INSTALLED_EXECUTABLE}" -E
    "${CMAKE_CURRENT_SOURCE_DIR}/smoke.lua"
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(test_smoke_lua PROPERTIES LABELS smoke TIMEOUT 120
  FIXTURES_REQUIRED numlu_smoke ENVIRONMENT "${env}"
  ENVIRONMENT_MODIFICATION "${NUMLU_LUA_UNSET}")

if(NOT "thread" IN_LIST NUMLU_SANITIZE)
  add_test(NAME test_smoke_busted
    COMMAND ${NUMLU_BUSTED_COMMAND} --output=plainTerminal --no-recursive
      "--lpath=${CMAKE_CURRENT_SOURCE_DIR}/?.lua"
      "${CMAKE_CURRENT_SOURCE_DIR}/smoke_spec.lua"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(test_smoke_busted PROPERTIES LABELS smoke
    TIMEOUT 120 FIXTURES_REQUIRED numlu_smoke
    FAIL_REGULAR_EXPRESSION "${NUMLU_BUSTED_FAIL}"
    ENVIRONMENT "${env}" ENVIRONMENT_MODIFICATION "${NUMLU_LUA_UNSET}")
endif()
