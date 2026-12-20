# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# Lua-side tests (NUMLU_BUILD_TESTS; design section 15)
# ------------------------------------------------------------------------------
# busted specs (test-lua, design #249). The main suite, every
# test/lua/*_spec.lua, runs in one busted process; the specs in
# test/lua/process/ need a process in which numlu was never loaded, or
# the test copy of the module or the test module optmod, and run one per
# process. Each test tells
# the specs through environment variables which module and which
# numlu/testing.lua to load and what _VERSION and _BACKEND they must
# report (test/lua/nlspec.lua); LUA_PATH, LUA_CPATH and LUA_INIT of the
# environment are removed (NUMLU_LUA_UNSET below), so that only these are
# found. busted runs with the Lua of the install prefix, where lcomplex
# and lanes are installed (bind-lcomplex, #247).
# Besides: luacheck over every Lua file of the repository, the check of
# the reference data in test/data and of the installation, and nm on
# numlu.so.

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

# numlu_busted_test(<name> <spec> <cmod> <lmod>): busted runs <spec> (a
# spec file, or the directory test/lua for the main suite) against the
# module numlu in the directory <cmod> and numlu/testing.lua under
# <lmod>. busted exits with 0 also when no test ran, so the summary line
# "0 successes" fails the test, and so does a pending test; exit code 77
# is a skipped test.
function(numlu_busted_test name spec cmod lmod)
  add_test(NAME ${name}
    COMMAND ${NUMLU_BUSTED_COMMAND} --output=plainTerminal --no-recursive
      "--pattern=_spec%.lua$" "--lpath=${CMAKE_CURRENT_SOURCE_DIR}/?.lua"
      "${spec}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  set(env "NUMLU_TEST_CMOD=${cmod}" "NUMLU_TEST_LMOD=${lmod}"
    "NUMLU_TEST_VERSION=numlu ${PROJECT_VERSION}"
    "NUMLU_TEST_BACKEND=MKL ${NUMLU_MKL_MAJOR_UPDATE}"
    ${NUMLU_LUA_TEST_ENV})
  set_tests_properties(${name} PROPERTIES LABELS lua TIMEOUT 120
    SKIP_RETURN_CODE 77
    FAIL_REGULAR_EXPRESSION "(^|\n)0 successes /;/ [1-9][0-9]* pending :"
    ENVIRONMENT "${env}" ENVIRONMENT_MODIFICATION "${NUMLU_LUA_UNSET}")
endfunction()

set(dir "$<TARGET_FILE_DIR:numlu>")
set(lmod "${PROJECT_SOURCE_DIR}/lua")
set(proc "${CMAKE_CURRENT_SOURCE_DIR}/process")
numlu_busted_test(test_busted "${CMAKE_CURRENT_SOURCE_DIR}" ${dir} ${lmod})
numlu_busted_test(test_busted_subfirst "${proc}/subfirst_spec.lua" ${dir}
  ${lmod})
numlu_busted_test(test_busted_foreign "${proc}/foreign_spec.lua" ${dir}
  ${lmod})
numlu_busted_test(test_busted_failstep "${proc}/failstep_spec.lua"
  "$<TARGET_FILE_DIR:test_numlu_failstep>" ${lmod})
numlu_busted_test(test_busted_lcomplex "${proc}/lcomplex_spec.lua" ${dir}
  ${lmod})
# The emergency collection and "not enough memory" (bind-gc, design #253)
# against the test copy with the test switch of nl_alloc
numlu_busted_test(test_busted_hooks "${proc}/hooks_spec.lua"
  "$<TARGET_FILE_DIR:test_numlu_hooks>" ${lmod})
# The helpers of options tables, dtype names and axis numbers
# (bind-options, design #251), which no function of numlu uses yet: the
# test module optmod, built from optmod.c and the binding's own
# lnloptions.c, lnlhint.c and lnlcomplex.c with the settings of numlu,
# lies next to numlu in the build tree, where nlspec.lua puts the cpath;
# it is never installed.
set(NUMLU_SRC_BINDING "${PROJECT_SOURCE_DIR}/src/binding")
add_library(test_optmod MODULE optmod.c
  "${NUMLU_SRC_BINDING}/lnloptions.c" "${NUMLU_SRC_BINDING}/lnlhint.c"
  "${NUMLU_SRC_BINDING}/lnlcomplex.c")
target_link_libraries(test_optmod PRIVATE numlu::layer_binding numlu::core
  numlu::module)
set_target_properties(test_optmod PROPERTIES
  PREFIX ""
  OUTPUT_NAME optmod
  LIBRARY_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:numlu>")
numlu_busted_test(test_busted_options "${proc}/options_spec.lua" ${dir}
  ${lmod})
# Not under ThreadSanitizer: it reports races inside Lua and lanes, which
# are not instrumented (measured in val-require, design #233); the once
# function is checked under TSan by test_port.
if(NOT "thread" IN_LIST NUMLU_SANITIZE)
  numlu_busted_test(test_busted_lanes "${proc}/lanes_spec.lua" ${dir}
    ${lmod})
  # Arrays between lanes (bind-lanes, design #254) against the test copy,
  # whose numlu.__testuse holds an operand as a reduction will
  numlu_busted_test(test_busted_received "${proc}/received_spec.lua"
    "$<TARGET_FILE_DIR:test_numlu_hooks>" ${lmod})
  # Long loops through lanes and Lindas (test-lanes, design #255) against
  # the test copy, whose numlu.__testprocess reads the memory of the
  # process; label "long" (ctest -LE long leaves it out). Under ASan the
  # spec only prints the memory of the process and leaves out the test
  # that leaks on purpose, so it gets the list of sanitizers, with commas,
  # because ENVIRONMENT is a list.
  numlu_busted_test(test_busted_lanes_long "${proc}/lanes_long_spec.lua"
    "$<TARGET_FILE_DIR:test_numlu_hooks>" ${lmod})
  list(JOIN NUMLU_SANITIZE "," sanitizers)
  set_tests_properties(test_busted_lanes_long PROPERTIES LABELS "lua;long"
    TIMEOUT 900)
  set_property(TEST test_busted_lanes_long APPEND PROPERTY ENVIRONMENT
    "NUMLU_TEST_SANITIZE=${sanitizers}")
endif()

# luacheck over the Lua files of the repository (G29, design #164,
# #249). It runs in the source directory, because with --config the
# patterns of files[...] in .luacheckrc count from the current directory;
# a build directory inside the source tree (intel/) is not checked.
add_test(NAME test_luacheck
  COMMAND "${LUACHECK_EXECUTABLE}" --config .luacheckrc --no-cache
    --no-color lua test/lua tools validation
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_tests_properties(test_luacheck PROPERTIES LABELS lua TIMEOUT 120
  ENVIRONMENT_MODIFICATION "${NUMLU_LUA_UNSET}")

# The reference data in test/data against their manifest (#249)
add_test(NAME test_reference_data
  COMMAND "${CMAKE_COMMAND}" "-DDATA=${PROJECT_SOURCE_DIR}/test/data"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_data.cmake")
set_tests_properties(test_reference_data PROPERTIES LABELS lua
  TIMEOUT 120)

# The installation (build-install, design #248): test_install runs
# cmake --install into a directory of the build tree and checks that
# exactly the files of NUMLU_INSTALLED_FILES arrive there
# (check_install.cmake); then test_busted_installed runs the main suite
# against the installed module and the installed numlu/testing.lua. Each
# task that installs a file adds its path here (G78), written out rather
# than from the NUMLU_INSTALL_* variables of the install rules, so that a
# wrong destination fails. DESTDIR of the environment would move the
# files elsewhere, so the test removes it.
set(NUMLU_INSTALL_CHECK_DIR "${CMAKE_CURRENT_BINARY_DIR}/installed")
set(NUMLU_INSTALLED_FILES
  "lib/lua/5.5/$<TARGET_FILE_NAME:numlu>"
  "share/lua/5.5/numlu/testing.lua")
# the documentation: its start page and further files (doc-base, #250)
if(NUMLU_BUILD_DOC)
  list(APPEND NUMLU_INSTALLED_FILES "share/doc/numlu/index.html"
    "share/doc/numlu/")
endif()
list(JOIN NUMLU_INSTALLED_FILES "," NUMLU_INSTALLED_FILES)
add_test(NAME test_install
  COMMAND "${CMAKE_COMMAND}" "-DBUILD=${PROJECT_BINARY_DIR}"
    "-DCONFIG=$<CONFIG>" "-DPREFIX=${NUMLU_INSTALL_CHECK_DIR}"
    "-DFILES=${NUMLU_INSTALLED_FILES}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_install.cmake")
set_tests_properties(test_install PROPERTIES LABELS install TIMEOUT 120
  FIXTURES_SETUP numlu_installed
  ENVIRONMENT_MODIFICATION "DESTDIR=unset:")
numlu_busted_test(test_busted_installed "${CMAKE_CURRENT_SOURCE_DIR}"
  "${NUMLU_INSTALL_CHECK_DIR}/lib/lua/5.5"
  "${NUMLU_INSTALL_CHECK_DIR}/share/lua/5.5")
set_tests_properties(test_busted_installed PROPERTIES LABELS "lua;install"
  FIXTURES_REQUIRED numlu_installed)

# The documentation (doc-base, design #250): test_doc checks the pages
# that ldoc wrote into <build>/doc (check_doc.lua: config.ld names every
# file with ldoc blocks and every manual page, every page is reached from
# index.html, every relative link resolves, no path of this machine in a
# page). It runs with the Lua of LUA_HINTS and needs no module.
if(NUMLU_BUILD_DOC)
  file(GLOB_RECURSE NUMLU_DOC_CHECKED CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/src/*.c" "${PROJECT_SOURCE_DIR}/src/*.h"
    "${PROJECT_SOURCE_DIR}/lua/*.lua"
    "${PROJECT_SOURCE_DIR}/doc/ldoc/manual/*.md")
  list(JOIN NUMLU_DOC_CHECKED "\n" NUMLU_DOC_CHECKED)
  file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/doc_files.txt"
    CONTENT "${NUMLU_DOC_CHECKED}\n" @ONLY)
  add_test(NAME test_doc
    COMMAND "${LUA_EXECUTABLE}" -E "${CMAKE_CURRENT_SOURCE_DIR}/check_doc.lua"
      "${NUMLU_DOC_DIR}" "${PROJECT_SOURCE_DIR}/doc/ldoc/config.ld"
      "${PROJECT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/doc_files.txt")
  set_tests_properties(test_doc PROPERTIES LABELS doc TIMEOUT 120)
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
