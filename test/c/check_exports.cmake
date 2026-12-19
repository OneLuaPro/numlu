# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# check_exports.cmake - the dynamic symbol table of a module (Linux)
# ------------------------------------------------------------------------------
# The CTest test test_core_module_exports (test-linux-core, design #243):
#   cmake -DNM=<nm> -DMODULE=<module> -DEXPORTS=<names> -P check_exports.cmake
# Lists the symbols that <module> defines in its dynamic symbol table and
# fails unless they are exactly EXPORTS (with gcc, clang and their
# sanitizers the table holds no other defined symbol).

foreach(var IN ITEMS NM MODULE EXPORTS)
  if(NOT DEFINED ${var})
    message(FATAL_ERROR "check_exports.cmake: -D${var}=... is missing.")
  endif()
endforeach()

execute_process(COMMAND "${NM}" -D --defined-only "${MODULE}"
  RESULT_VARIABLE res OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(NOT res STREQUAL "0")
  message(FATAL_ERROR "${NM} -D --defined-only ${MODULE} failed "
    "(${res}):\n${err}")
endif()

set(found "")
string(REPLACE "\n" ";" lines "${out}")
foreach(line IN LISTS lines)
  if(line MATCHES "^[0-9a-fA-F]* *[A-Za-z] ([^ ]+)$")
    list(APPEND found "${CMAKE_MATCH_1}")
  elseif(NOT line STREQUAL "")
    message(FATAL_ERROR "check_exports.cmake: cannot read the line "
      "\"${line}\" of ${NM}.")
  endif()
endforeach()

list(SORT found)
set(want ${EXPORTS})
list(SORT want)
if(NOT found STREQUAL want)
  list(JOIN found " " found)
  list(JOIN want " " want)
  message(FATAL_ERROR "${MODULE} exports \"${found}\", expected "
    "\"${want}\".")
endif()
list(JOIN found " " found)
message(STATUS "${MODULE} exports only: ${found}")
