# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# numlu_port - the portability layer (tasks port-header and port-text;
# design sections 2, 6 and 13; CONTRIBUTING.md, sections 4 and 7)
# ------------------------------------------------------------------------------
# A static library on numlu::layer_port, linked into the module and into
# the C tests. Its system libraries (bcrypt on Windows, the thread and
# dl libraries on Linux) reach whoever links it as link-only dependencies.
# Position-independent, so that it can go into numlu.so on Linux (G56).
add_library(numlu_port STATIC nlport.c nlpin.c nltext.c nlport.h)
add_library(numlu::port ALIAS numlu_port)
target_link_libraries(numlu_port PRIVATE numlu::layer_port)
set_target_properties(numlu_port PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(WIN32)
  # BCryptGenRandom (design #129)
  target_link_libraries(numlu_port PRIVATE bcrypt)
else()
  # pthread_once and the pthread key of the thread-exit hook; dladdr and
  # dlopen. nltext.c needs only POSIX.1-2008 (uselocale, strerror_r
  # returning int) and must not get _GNU_SOURCE. dladdr needs _GNU_SOURCE, set for nlpin.c alone and never in
  # a header (CONTRIBUTING.md, section 7; G34)
  find_package(Threads REQUIRED)
  target_link_libraries(numlu_port PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  set_source_files_properties(nlpin.c PROPERTIES
    COMPILE_DEFINITIONS _GNU_SOURCE)
endif()

# The test-only switch nl_testFailAlloc (design #199) exists only in a
# build with tests; PUBLIC, so that the tests see its declaration
if(NUMLU_BUILD_TESTS)
  target_compile_definitions(numlu_port PUBLIC NL_TEST_HOOKS)
endif()
