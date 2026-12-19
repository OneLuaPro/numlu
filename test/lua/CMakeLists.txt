# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# Checks of the Lua module (NUMLU_BUILD_TESTS; design section 15)
# ------------------------------------------------------------------------------
# Until test-lua brings busted, the module is checked by the plain Lua
# script test_module.lua, run by the interpreter of LUA_HINTS (the one of
# the kernel generator) with -E, so that LUA_PATH, LUA_CPATH and LUA_INIT
# of the environment do not reach it. Each part runs in a fresh process
# with the label "lua" (bind-module, design #246).

set(NUMLU_TEST_MODULE "${CMAKE_CURRENT_SOURCE_DIR}/test_module.lua")

# numlu._BACKEND as be_name() writes it: "MKL " and major.update of the
# oneMKL that CMake found ("2026.1.0" -> "MKL 2026.1")
string(REGEX MATCH "^[0-9]+\\.[0-9]+" NUMLU_MKL_MAJOR_UPDATE
  "${MKL_VERSION}")

# With NUMLU_SANITIZE (Linux test stand, design #243) the interpreter is
# not instrumented, but the module is: the runtime of the sanitizer must
# be in the process before the module, so the tests preload it. gcc and
# clang name it differently; -print-file-name gives the full path, or the
# bare name if the compiler does not have it.
set(NUMLU_LUA_TEST_ENV "")
if(NUMLU_SANITIZE)
  if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
    set(rt_address libasan.so)
    set(rt_thread libtsan.so)
    set(rt_undefined libubsan.so)
  else()
    set(rt_address libclang_rt.asan-${CMAKE_SYSTEM_PROCESSOR}.so)
    set(rt_thread libclang_rt.tsan-${CMAKE_SYSTEM_PROCESSOR}.so)
    set(rt_undefined
      libclang_rt.ubsan_standalone-${CMAKE_SYSTEM_PROCESSOR}.so)
  endif()
  # the runtime of ASan holds that of UBSan
  foreach(san IN ITEMS address thread undefined)
    if(san IN_LIST NUMLU_SANITIZE)
      set(rt ${rt_${san}})
      break()
    endif()
  endforeach()
  execute_process(COMMAND "${CMAKE_C_COMPILER}" -print-file-name=${rt}
    OUTPUT_VARIABLE rt_path OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT IS_ABSOLUTE "${rt_path}" OR NOT EXISTS "${rt_path}")
    message(FATAL_ERROR "NUMLU_SANITIZE: ${CMAKE_C_COMPILER} does not "
      "find ${rt}, which the checks of the module preload.")
  endif()
  set(NUMLU_LUA_TEST_ENV "LD_PRELOAD=${rt_path}")
endif()

# numlu_lua_test(<name> <lua> <target> <part> [<arg>...]): the part
# <part> of test_module.lua, run by the interpreter <lua>, against the
# module of <target>
function(numlu_lua_test name lua target part)
  add_test(NAME ${name}
    COMMAND "${lua}" -E "${NUMLU_TEST_MODULE}"
      "$<TARGET_FILE_DIR:${target}>" ${part} ${ARGN})
  set_tests_properties(${name} PROPERTIES LABELS lua TIMEOUT 120
    PASS_REGULAR_EXPRESSION "test_module ${part}: [0-9]+ checks passed"
    SKIP_RETURN_CODE 77)
  if(NUMLU_LUA_TEST_ENV)
    set_property(TEST ${name} APPEND PROPERTY ENVIRONMENT
      "${NUMLU_LUA_TEST_ENV}")
  endif()
endfunction()

set(lua "${LUA_EXECUTABLE}")
numlu_lua_test(test_module ${lua} numlu main "numlu ${PROJECT_VERSION}"
  "MKL ${NUMLU_MKL_MAJOR_UPDATE}")
numlu_lua_test(test_module_subfirst ${lua} numlu subfirst)
numlu_lua_test(test_module_foreign ${lua} numlu foreign)
numlu_lua_test(test_module_failstep ${lua} test_numlu_failstep failstep)
# lanes is installed in the install prefix (superbuild: ONELUAPRO_PREFIX),
# while LUA_HINTS may hold only Lua (ONELUAPRO_BUILDROOT): the part runs
# with the interpreter of the install prefix where CMake looked for it
# (NUMLU_BUILD_VALIDATION, NUMLU_SMOKE_TEST), else with that of
# LUA_HINTS, and is skipped (exit code 77) where lanes is missing. Not
# under ThreadSanitizer: it reports races inside Lua and lanes, which are
# not instrumented (measured in val-require, design #233); the once
# function is checked under TSan by test_port.
if(LUA_INSTALLED_EXECUTABLE)
  set(lua "${LUA_INSTALLED_EXECUTABLE}")
endif()
if(NOT "thread" IN_LIST NUMLU_SANITIZE)
  numlu_lua_test(test_module_lanes ${lua} numlu lanes)
endif()

# numlu.so exports only the nine luaopen_* functions (G34, G59): nm on
# its dynamic symbol table, as for the test modules of test/c
if(NOT WIN32)
  set(NUMLU_MODULE_EXPORTS luaopen_numlu)
  foreach(sub IN ITEMS linalg blas lapack fft random stats io signal)
    list(APPEND NUMLU_MODULE_EXPORTS luaopen_numlu_${sub})
  endforeach()
  list(JOIN NUMLU_MODULE_EXPORTS "," NUMLU_MODULE_EXPORTS)
  add_test(NAME test_module_exports
    COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}"
      "-DMODULE=$<TARGET_FILE:numlu>" "-DEXPORTS=${NUMLU_MODULE_EXPORTS}"
      -P "${PROJECT_SOURCE_DIR}/test/c/check_exports.cmake")
  set_tests_properties(test_module_exports PROPERTIES LABELS lua
    TIMEOUT 120)
endif()
