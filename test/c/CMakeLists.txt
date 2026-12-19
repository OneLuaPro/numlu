# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# C tests (NUMLU_BUILD_TESTS; design section 15, #40; CONTRIBUTING.md,
# section 7)
# ------------------------------------------------------------------------------
# One test program per file of the core, written with the framework
# nltest.h of this directory, each registered as a CTest test with the
# label "c". Run them from the build directory with
#   ctest --test-dir <build> --output-on-failure
# (with a multi-config generator add -C <config>).

# numlu_c_test(<name> SOURCES <file>... [LIBS <target>...] [ARGS <arg>...])
# builds the test program <name> and registers it as the test <name>. LIBS
# names the layer target the program belongs to and the libraries it
# tests; without LIBS it links numlu::options only (CONTRIBUTING.md,
# section 7: every target links one layer target or numlu::options).
function(numlu_c_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES;LIBS;ARGS")
  if(NOT arg_LIBS)
    set(arg_LIBS numlu::options)
  endif()
  add_executable(${name} ${arg_SOURCES})
  target_link_libraries(${name} PRIVATE ${arg_LIBS})
  add_test(NAME ${name} COMMAND ${name} ${arg_ARGS})
  set_tests_properties(${name} PROPERTIES LABELS c TIMEOUT 120)
endfunction()

# The framework itself (test-c): every check passes; a failing check and a
# program without checks give a non-zero exit code and the messages
numlu_c_test(test_nltest SOURCES test_nltest.c)
add_test(NAME test_nltest_fail COMMAND test_nltest fail)
set_tests_properties(test_nltest_fail PROPERTIES LABELS c TIMEOUT 120
  WILL_FAIL TRUE)
string(CONCAT NUMLU_NLTEST_FAIL_RE
  "test_nltest\\.c:[0-9]+: check failed: 1 == 2"
  ".*: check failed: message 42"
  ".*: check failed: -1 > 1 \\(-1 > 1\\)"
  ".*: check failed: 1 == 2 \\(0x0+1 == 0x0+2\\)"
  ".*: check failed: NAN == NAN \\("
  ".*: check failed: \"a\" equals NULL \\(\"a\", \"\\(null\\)\"\\)"
  ".*nltest: 6 of 22 checks failed")
add_test(NAME test_nltest_fail_output COMMAND test_nltest fail)
set_tests_properties(test_nltest_fail_output PROPERTIES LABELS c
  TIMEOUT 120 PASS_REGULAR_EXPRESSION "${NUMLU_NLTEST_FAIL_RE}")
add_test(NAME test_nltest_none COMMAND test_nltest none)
set_tests_properties(test_nltest_none PROPERTIES LABELS c TIMEOUT 120
  WILL_FAIL TRUE)
