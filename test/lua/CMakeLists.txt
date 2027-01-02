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
# environment are removed (NUMLU_LUA_UNSET of test/busted.cmake, which
# also holds the other settings that these tests share with the smoke
# tests of test/smoke), so that only these are found. busted runs with
# the Lua of the install prefix, where lcomplex and lanes are installed
# (bind-lcomplex, #247).
# Besides: luacheck over every Lua file of the repository, the checks of
# the kernel generator, of the reference data in test/data and of the
# installation, and nm on numlu.so.

# numlu_busted_test(<name> <spec> <cmod> <lmod>): busted runs <spec> (a
# spec file, or the directory test/lua for the main suite) against the
# module numlu in the directory <cmod> and numlu/testing.lua under
# <lmod>. A run without a success or with a pending test fails
# (NUMLU_BUSTED_FAIL); exit code 77 is a skipped test.
set(NUMLU_BUSTED_TIMEOUT 120)
# The specs that depend on the sanitizers (gc_spec.lua, lanes_long_spec.lua)
# get their list with commas, because ENVIRONMENT is a list
list(JOIN NUMLU_SANITIZE "," NUMLU_SANITIZE_COMMAS)
function(numlu_busted_test name spec cmod lmod)
  add_test(NAME ${name}
    COMMAND ${NUMLU_BUSTED_COMMAND} --output=plainTerminal --no-recursive
      "--pattern=_spec%.lua$" "--lpath=${CMAKE_CURRENT_SOURCE_DIR}/?.lua"
      "${spec}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  set(env "NUMLU_TEST_CMOD=${cmod}" "NUMLU_TEST_LMOD=${lmod}"
    "NUMLU_TEST_VERSION=numlu ${PROJECT_VERSION}"
    "NUMLU_TEST_BACKEND=MKL ${NUMLU_MKL_MAJOR_UPDATE}"
    "NUMLU_TEST_SANITIZE=${NUMLU_SANITIZE_COMMAS}"
    ${NUMLU_LUA_TEST_ENV})
  set_tests_properties(${name} PROPERTIES LABELS lua
    TIMEOUT ${NUMLU_BUSTED_TIMEOUT} SKIP_RETURN_CODE 77
    FAIL_REGULAR_EXPRESSION "${NUMLU_BUSTED_FAIL}"
    ENVIRONMENT "${env}" ENVIRONMENT_MODIFICATION "${NUMLU_LUA_UNSET}")
endfunction()

# numlu_busted_main(<names> <name> <cmod> <lmod>): the main suite against
# the module in <cmod>; stores the names of its tests in <names>. It is the
# one test <name>, a process in which all specs run one after another. Under
# TSan every spec is a test of its own, <name>_arith for arith_spec.lua
# (lapack-svd-qr, design #295): there a process gets slower with every error
# numlu raised in it, because the error leaves the C functions by a jump
# that TSan does not see, their frames stay in its call stack, and it walks
# that stack at every allocation (measured with gcc 13, design #262). The
# suite raises thousands of errors; in one process it took up to 506 s, in
# one per spec the slowest takes 6 s.
function(numlu_busted_main names name cmod lmod)
  if("thread" IN_LIST NUMLU_SANITIZE)
    set(tests "")
    file(GLOB specs CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/*_spec.lua")
    foreach(spec IN LISTS specs)
      get_filename_component(topic "${spec}" NAME_WE)
      string(REGEX REPLACE "_spec$" "" topic "${topic}")
      numlu_busted_test(${name}_${topic} "${spec}" "${cmod}" "${lmod}")
      list(APPEND tests ${name}_${topic})
    endforeach()
  else()
    numlu_busted_test(${name} "${CMAKE_CURRENT_SOURCE_DIR}" "${cmod}"
      "${lmod}")
    set(tests ${name})
  endif()
  set(${names} ${tests} PARENT_SCOPE)
endfunction()

set(dir "$<TARGET_FILE_DIR:numlu>")
set(lmod "${PROJECT_SOURCE_DIR}/lua")
set(proc "${CMAKE_CURRENT_SOURCE_DIR}/process")
if("thread" IN_LIST NUMLU_SANITIZE)
  numlu_busted_main(tests test_busted_main ${dir} ${lmod})
else()
  numlu_busted_main(tests test_busted ${dir} ${lmod})
endif()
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
# Operands, dtypes of the results and {out = A} of the elementwise
# functions (math-promote, design #271), and memory errors and references
# of the reductions (red-sum, #277), against the test copy, which counts
# references and makes nl_alloc fail
numlu_busted_test(test_busted_elem "${proc}/elem_spec.lua"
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
# The C API (capi-base, design #266): foreign C modules, which know only
# include/numlu.h and the headers of Lua and do not link against numlu.
# scale is the example of the manual page "The C API", capimod calls
# every entry, holdmod uses handles in threads of its own (capi-retain,
# design #268), ownmod hands its own memory to numlu (below). They lie in
# a directory of their own, which the environment variable
# NUMLU_TEST_CAPI names, and are never installed.
# capi_spec.lua runs against the test copy of the module, whose
# numlu.__testfailalloc makes create fail; scale_spec.lua against numlu.
set(NUMLU_CAPI_DIR "${CMAKE_CURRENT_BINARY_DIR}/capi")
foreach(mod IN ITEMS scale capimod holdmod)
  add_library(test_${mod} MODULE ${mod}.c)
  target_include_directories(test_${mod} PRIVATE
    "${PROJECT_SOURCE_DIR}/include")
  target_link_libraries(test_${mod} PRIVATE numlu::options liblua
    numlu::module)
  set_target_properties(test_${mod} PROPERTIES
    PREFIX ""
    OUTPUT_NAME ${mod}
    LIBRARY_OUTPUT_DIRECTORY "${NUMLU_CAPI_DIR}$<0:>")
endforeach()
find_package(Threads REQUIRED)
target_link_libraries(test_holdmod PRIVATE Threads::Threads)
# ownmod (capi-foreign, design #267) deliberately without numlu::module,
# whose -z nodelete would pin it: it must be unloaded when the last state
# that loaded it closes, unless numlu pinned it. On Linux the rest of
# numlu::module: no exported functions of static libraries, icx's own
# libraries linked statically.
add_library(test_ownmod MODULE ownmod.c)
target_include_directories(test_ownmod PRIVATE
  "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(test_ownmod PRIVATE numlu::options liblua)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(test_ownmod PRIVATE LINKER:--exclude-libs,ALL)
  if(NUMLU_ICX)
    target_link_options(test_ownmod PRIVATE -static-intel
      -no-intel-lib=libimf)
  endif()
endif()
set_target_properties(test_ownmod PROPERTIES
  PREFIX ""
  OUTPUT_NAME ownmod
  LIBRARY_OUTPUT_DIRECTORY "${NUMLU_CAPI_DIR}$<0:>")
function(numlu_capi_test name)
  numlu_busted_test(${name} ${ARGN})
  set_property(TEST ${name} APPEND PROPERTY ENVIRONMENT
    "NUMLU_TEST_CAPI=${NUMLU_CAPI_DIR}"
    "NUMLU_TEST_CAPI_PAGE=${PROJECT_SOURCE_DIR}/doc/ldoc/manual/22-c-api.md"
    "NUMLU_TEST_CAPI_SCALE=${CMAKE_CURRENT_SOURCE_DIR}/scale.c")
endfunction()
numlu_capi_test(test_busted_capi "${proc}/capi_spec.lua"
  "$<TARGET_FILE_DIR:test_numlu_hooks>" ${lmod})
numlu_capi_test(test_busted_scale "${proc}/scale_spec.lua" ${dir} ${lmod})
# Arrays on foreign memory: the contract of fromForeign, its count for the
# threshold GC and lowMemory
numlu_capi_test(test_busted_capi_foreign "${proc}/capi_foreign_spec.lua"
  "$<TARGET_FILE_DIR:test_numlu_hooks>" ${lmod})
# Handles: retain, bufferInfo and release, also in threads without a Lua
# state (which ThreadSanitizer checks)
numlu_capi_test(test_busted_capi_retain "${proc}/capi_retain_spec.lua"
  "$<TARGET_FILE_DIR:test_numlu_hooks>" ${lmod})
# The order that numlu.h warns of (a pointer from info used after create)
# reads freed memory, which only AddressSanitizer shows: its report is
# expected there, and none for the two safe orders (#205, #268).
if("address" IN_LIST NUMLU_SANITIZE)
  foreach(order IN ITEMS safe retained warned)
    add_test(NAME test_capi_order_${order}
      COMMAND "${LUA_INSTALLED_EXECUTABLE}" "${proc}/capi_order.lua"
        ${order})
    set(env "NUMLU_TEST_CMOD=$<TARGET_FILE_DIR:numlu>"
      "NUMLU_TEST_CAPI=${NUMLU_CAPI_DIR}" ${NUMLU_LUA_TEST_ENV})
    set_tests_properties(test_capi_order_${order} PROPERTIES LABELS lua
      TIMEOUT 120 ENVIRONMENT "${env}"
      ENVIRONMENT_MODIFICATION "${NUMLU_LUA_UNSET}")
  endforeach()
  foreach(order IN ITEMS safe retained)
    set_tests_properties(test_capi_order_${order} PROPERTIES
      PASS_REGULAR_EXPRESSION "capi_order: ${order} order done"
      FAIL_REGULAR_EXPRESSION "AddressSanitizer")
  endforeach()
  set_tests_properties(test_capi_order_warned PROPERTIES
    PASS_REGULAR_EXPRESSION "AddressSanitizer: heap-use-after-free")
endif()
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
  # The C API with received arrays, the modules in several lanes
  numlu_capi_test(test_busted_capi_lanes "${proc}/capi_lanes_spec.lua"
    "$<TARGET_FILE_DIR:test_numlu_hooks>" ${lmod})
  # ownmod loaded only in lanes that end while the main state holds
  # arrays on its memory (#227)
  numlu_capi_test(test_busted_capi_unload "${proc}/capi_unload_spec.lua"
    ${dir} ${lmod})
  # Long loops through lanes and Lindas (test-lanes, design #255) against
  # the test copy, whose numlu.__testprocess reads the memory of the
  # process; label "long" (ctest -LE long leaves it out). Under ASan the
  # spec only prints the memory of the process and leaves out the test
  # that leaks on purpose.
  numlu_busted_test(test_busted_lanes_long "${proc}/lanes_long_spec.lua"
    "$<TARGET_FILE_DIR:test_numlu_hooks>" ${lmod})
  set_tests_properties(test_busted_lanes_long PROPERTIES LABELS "lua;long"
    TIMEOUT 900)
endif()

# luacheck over the Lua files of the repository (G29, design #164,
# #249). It runs in the source directory, because with --config the
# patterns of files[...] in .luacheckrc count from the current directory;
# a build directory inside the source tree (intel/) is not checked.
add_test(NAME test_luacheck
  COMMAND "${LUACHECK_EXECUTABLE}" --config .luacheckrc --no-cache
    --no-color lua test/lua test/smoke tools validation
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_tests_properties(test_luacheck PROPERTIES LABELS lua TIMEOUT 120
  ENVIRONMENT_MODIFICATION "${NUMLU_LUA_UNSET}")

# The kernel generator (gen-math, #270): the table of the repository gives
# the files the CMake rule lists, a doc text reaches nlgen_doc.c, and
# every error names its line and writes nothing. In one process of the
# Lua that runs the generator in the build; nothing is written to disk.
set(files ${numlu_gen_CORE} ${numlu_gen_BACKEND} ${numlu_gen_DOC})
list(TRANSFORM files REPLACE "^.*/" "")
add_test(NAME test_generator
  COMMAND "${LUA_EXECUTABLE}" -E
    "${CMAKE_CURRENT_SOURCE_DIR}/check_generator.lua"
    "${PROJECT_SOURCE_DIR}/tools" ${files})
set_tests_properties(test_generator PROPERTIES LABELS lua TIMEOUT 120)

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
  "share/lua/5.5/numlu/testing.lua"
  "include/numlu.h"
  "share/doc/numlu/licenses/numlu.txt"
  "share/doc/numlu/licenses/oneMKL/license${NUMLU_MKL_LICENSE_EXT}"
  "share/doc/numlu/licenses/oneMKL/third-party-programs.txt")
# (license.rtf with oneAPI on Windows, otherwise license.txt)
# the notices of parts of oneMKL, whose number and names change with its
# version (pkg-licenses, #304)
list(LENGTH NUMLU_MKL_NOTICES_FILES n)
if(n GREATER 1)
  list(APPEND NUMLU_INSTALLED_FILES "share/doc/numlu/licenses/oneMKL/")
endif()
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
numlu_busted_main(tests test_busted_installed
  "${NUMLU_INSTALL_CHECK_DIR}/lib/lua/5.5"
  "${NUMLU_INSTALL_CHECK_DIR}/share/lua/5.5")
set_tests_properties(${tests} PROPERTIES LABELS "lua;install"
  FIXTURES_REQUIRED numlu_installed)

# The documentation (doc-base, design #250): test_doc checks the pages
# that ldoc wrote into <build>/doc (check_doc.lua: config.ld names every
# file with ldoc blocks, the generated one included, and every manual
# page, every page is reached from
# index.html, every relative link resolves, no path of this machine in a
# page). It runs with the Lua of LUA_HINTS and needs no module.
if(NUMLU_BUILD_DOC)
  file(GLOB_RECURSE NUMLU_DOC_CHECKED CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/src/*.c" "${PROJECT_SOURCE_DIR}/src/*.h"
    "${PROJECT_SOURCE_DIR}/lua/*.lua"
    "${PROJECT_SOURCE_DIR}/doc/ldoc/manual/*.md")
  list(APPEND NUMLU_DOC_CHECKED "${numlu_gen_DOC}")
  list(JOIN NUMLU_DOC_CHECKED "\n" NUMLU_DOC_CHECKED)
  file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/doc_files.txt"
    CONTENT "${NUMLU_DOC_CHECKED}\n" @ONLY)
  add_test(NAME test_doc
    COMMAND "${LUA_EXECUTABLE}" -E "${CMAKE_CURRENT_SOURCE_DIR}/check_doc.lua"
      "${NUMLU_DOC_DIR}" "${PROJECT_SOURCE_DIR}/doc/ldoc/config.ld"
      "${PROJECT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/doc_files.txt"
      "${numlu_gen_DOC}")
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

  # numlu.so needs only the C library (test-linux, design #257): oneMKL
  # and icx's own libraries are linked statically (#213), Lua's functions
  # come from the interpreter, no search path is built in, and -z nodelete
  # is set (G34). With NUMLU_SANITIZE gcc adds its runtimes (clang links
  # them into the executable, which the Lua tests preload).
  string(REPLACE "_" "-" loader "ld-linux-${CMAKE_SYSTEM_PROCESSOR}")
  set(NUMLU_MODULE_NEEDED libc libm libdl libpthread librt ${loader})
  set(rt_address libasan)
  set(rt_undefined libubsan)
  set(rt_thread libtsan)
  foreach(san IN LISTS NUMLU_SANITIZE)
    list(APPEND NUMLU_MODULE_NEEDED ${rt_${san}})
  endforeach()
  list(JOIN NUMLU_MODULE_NEEDED "," NUMLU_MODULE_NEEDED)
  add_test(NAME test_module_needed
    COMMAND "${CMAKE_COMMAND}" "-DREADELF=${CMAKE_READELF}"
      "-DMODULE=$<TARGET_FILE:numlu>" "-DALLOWED=${NUMLU_MODULE_NEEDED}"
      -P "${PROJECT_SOURCE_DIR}/test/c/check_needed.cmake")
  set_tests_properties(test_module_needed PROPERTIES LABELS lua
    TIMEOUT 120)
endif()
