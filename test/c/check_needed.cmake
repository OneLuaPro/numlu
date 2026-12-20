# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# check_needed.cmake - the shared libraries a module needs (Linux)
# ------------------------------------------------------------------------------
# The CTest test test_module_needed (test-linux, design #257):
#   cmake -DREADELF=<readelf> -DMODULE=<module> -DALLOWED=<names>
#         -P check_needed.cmake
# <names> is separated by commas and holds the names of libraries without
# ".so" and version ("libc", "libm"). Reads the dynamic section of
# <module> and fails unless
#   - every NEEDED entry is one of <names> (libm.so.6 matches "libm"),
#   - there is no RPATH and no RUNPATH, and
#   - FLAGS_1 holds NODELETE (-z nodelete, G34).
# Works with GNU readelf and llvm-readelf, which write the same lines.

foreach(var IN ITEMS READELF MODULE ALLOWED)
  if(NOT DEFINED ${var})
    message(FATAL_ERROR "check_needed.cmake: -D${var}=... is missing.")
  endif()
endforeach()

execute_process(COMMAND "${READELF}" -d "${MODULE}"
  RESULT_VARIABLE res OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(NOT res STREQUAL "0")
  message(FATAL_ERROR "${READELF} -d ${MODULE} failed (${res}):\n${err}")
endif()

string(REPLACE "," ";" allowed "${ALLOWED}")
set(needed "")
set(wrong "")
set(nodelete FALSE)
set(lines 0)
string(REPLACE "\n" ";" out "${out}")
foreach(line IN LISTS out)
  if(NOT line MATCHES "^ *0x[0-9a-fA-F]+ +\\(([A-Z0-9_]+)\\) +(.*)$")
    continue()
  endif()
  math(EXPR lines "${lines} + 1")
  set(tag "${CMAKE_MATCH_1}")
  set(value "${CMAKE_MATCH_2}")
  if(tag STREQUAL "NEEDED")
    if(NOT value MATCHES "^Shared library: \\[(.*)\\]$")
      message(FATAL_ERROR "check_needed.cmake: cannot read the NEEDED "
        "entry \"${value}\" of ${READELF}.")
    endif()
    set(lib "${CMAKE_MATCH_1}")
    list(APPEND needed "${lib}")
    string(REGEX REPLACE "\\.so(\\.[0-9]+)*$" "" base "${lib}")
    # list(FIND), because a script run with -P has the policies of CMake
    # 2.x, in which IN_LIST is no operator (CMP0057)
    list(FIND allowed "${base}" i)
    if(i EQUAL -1)
      list(APPEND wrong "needs ${lib}")
    endif()
  elseif(tag STREQUAL "RPATH" OR tag STREQUAL "RUNPATH")
    # "Library rpath: [<path>]", "Library runpath: [<path>]"
    if(value MATCHES "\\[(.*)\\]$")
      set(value "${CMAKE_MATCH_1}")
    endif()
    list(APPEND wrong "has ${tag} ${value}")
  elseif(tag STREQUAL "FLAGS_1" AND value MATCHES "(^| )NODELETE( |$)")
    set(nodelete TRUE)
  endif()
endforeach()

# a module without a dynamic section, or a readelf that writes other
# lines, must not pass as "needs nothing"
if(lines EQUAL 0)
  message(FATAL_ERROR "check_needed.cmake: ${READELF} -d ${MODULE} "
    "shows no dynamic section.")
endif()
if(NOT nodelete)
  list(APPEND wrong "is not marked NODELETE (-z nodelete)")
endif()
list(JOIN needed " " needed)
if(wrong)
  list(JOIN wrong "; " wrong)
  message(FATAL_ERROR "${MODULE} ${wrong} (needs: ${needed}; allowed: "
    "${ALLOWED}).")
endif()
message(STATUS "${MODULE} needs only: ${needed}")
