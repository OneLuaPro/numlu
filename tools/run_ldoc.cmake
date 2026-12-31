# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# ldoc for the target numlu_doc (task doc-base, design #250)
# ------------------------------------------------------------------------------
#   cmake -DLDOC=<ldoc> -DOUT=<dir> -DGEN_DOC=<build>/gen/nlgen_doc.c
#     -P tools/run_ldoc.cmake
# run in the root of the repository: empties <dir> (so that a renamed page
# does not stay behind) and runs
#   ldoc -q -c doc/ldoc/config.ld -d <dir> --fatalwarnings --date=
#     --unsafe_no_sandbox .
# config.ld takes the name of the generated file with the blocks of the
# elementwise functions from the environment variable NUMLU_GEN_DOC, which
# it may read only with --unsafe_no_sandbox (design #272).
# --date= leaves out the time stamp, so the same sources give the same
# pages. --fatalwarnings stops only on warnings about the ldoc blocks:
# a reference @{...} that does not resolve is printed ("function or
# section not found", "module not found") and written as "???", and ldoc
# still exits with 0 (measured with v1.5.0-30-g920c6e8). So every line of
# its output that is not one of its usual messages fails the build too.
# The Lua variables of the environment are removed, because the launcher
# of the Linux test stand runs lua without -E (design #249), and
# SOURCE_DATE_EPOCH, which would put a date back in.

foreach(var IN ITEMS LDOC OUT GEN_DOC)
  if(NOT DEFINED ${var})
    message(FATAL_ERROR "run_ldoc.cmake: pass -D${var}=...")
  endif()
endforeach()
foreach(var IN ITEMS LUA_PATH LUA_CPATH LUA_INIT)
  unset(ENV{${var}})
  unset(ENV{${var}_5_5})
endforeach()
unset(ENV{SOURCE_DATE_EPOCH})
if(NOT EXISTS "${GEN_DOC}")
  message(FATAL_ERROR "run_ldoc.cmake: ${GEN_DOC} does not exist")
endif()
set(ENV{NUMLU_GEN_DOC} "${GEN_DOC}")

file(REMOVE_RECURSE "${OUT}")
execute_process(
  COMMAND "${LDOC}" -q -c doc/ldoc/config.ld -d "${OUT}" --fatalwarnings
    --date= --unsafe_no_sandbox .
  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE out)

# the usual messages: the configuration, the directory, the markdown,
# and the two of merge = true for the files that add to the module numlu
# (#252)
set(other "")
string(REPLACE "\r" "" out "${out}")
string(REPLACE "\n" ";" lines "${out}")
foreach(line IN LISTS lines)
  if(NOT line STREQUAL ""
      AND NOT line MATCHES "^reading configuration from "
      AND NOT line MATCHES "^changing to directory"
      AND NOT line MATCHES "^format: "
      AND NOT line MATCHES "^found master module\t"
      AND NOT line STREQUAL "***closing section from master module***")
    string(APPEND other "\n  ${line}")
  endif()
endforeach()
if(NOT rc STREQUAL "0" OR other)
  file(REMOVE_RECURSE "${OUT}")
  message(FATAL_ERROR "ldoc failed (exit code ${rc}):${other}")
endif()
