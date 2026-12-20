# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# Settings of the Lua-side tests (design section 15)
# ------------------------------------------------------------------------------
# Shared by the busted tests of test/lua (NUMLU_BUILD_TESTS, test-lua,
# #249) and the smoke tests of test/smoke (NUMLU_SMOKE_TEST, test-smoke);
# included by CMakeLists.txt when either option is on.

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
      "find ${rt}, which the Lua tests preload.")
  endif()
  set(NUMLU_LUA_TEST_ENV "LD_PRELOAD=${rt_path}")
endif()

# busted of the Linux test stand is a launcher for sh that runs the
# interpreter (tools/linux-deps.sh); with the runtime of ThreadSanitizer
# preloaded, sh itself crashes (measured: dash, SIGSEGV). The launcher is
# Lua code as well, so under NUMLU_SANITIZE the interpreter of the install
# prefix runs it directly.
set(NUMLU_BUSTED_COMMAND "${BUSTED_EXECUTABLE}")
if(NUMLU_SANITIZE)
  set(NUMLU_BUSTED_COMMAND "${LUA_INSTALLED_EXECUTABLE}"
    "${BUSTED_EXECUTABLE}")
endif()

# LUA_PATH, LUA_CPATH and LUA_INIT of the environment would reach the
# interpreter that the launchers of busted and luacheck on Linux start
# without -E (busted.exe on Windows sets its paths itself); the Lua tests
# remove them
set(NUMLU_LUA_UNSET "")
foreach(var IN ITEMS LUA_PATH LUA_CPATH LUA_INIT)
  list(APPEND NUMLU_LUA_UNSET "${var}=unset:" "${var}_5_5=unset:")
endforeach()

# busted exits with 0 also when no test ran, so the summary line
# "0 successes" fails a busted test, and so does a pending test
set(NUMLU_BUSTED_FAIL "(^|\n)0 successes /;/ [1-9][0-9]* pending :")
