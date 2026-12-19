# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# check_install.cmake - installs the build tree <BUILD> into the
# directory <PREFIX> and checks that exactly the expected files arrive
# there (task build-install, design #248, G78):
#
#   cmake -DBUILD=<build> -DCONFIG=<config> -DPREFIX=<prefix>
#         -DFILES=<file>,<file>,... -P check_install.cmake
#
# <FILES> are paths relative to <PREFIX>; an entry that ends in "/"
# stands for a directory that must hold at least one file and may hold
# any (documentation); a file may also be named below such a directory. <PREFIX> is emptied first. cmake --install writes
# install_manifest.txt into the build tree; the script keeps the
# manifest of the real installation as it was. Fails with the list of
# missing and unexpected files.

cmake_minimum_required(VERSION 3.31)

foreach(var IN ITEMS BUILD CONFIG PREFIX FILES)
  if(NOT DEFINED ${var} OR "${${var}}" STREQUAL "")
    message(FATAL_ERROR "check_install: -D${var}=... is missing")
  endif()
endforeach()
string(REPLACE "," ";" FILES "${FILES}")

file(REMOVE_RECURSE "${PREFIX}")

set(manifest "${BUILD}/install_manifest.txt")
if(EXISTS "${manifest}")
  file(READ "${manifest}" manifestBefore)
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${BUILD}"
  --config "${CONFIG}" --prefix "${PREFIX}"
  RESULT_VARIABLE res OUTPUT_VARIABLE out ERROR_VARIABLE out)
if(DEFINED manifestBefore)
  file(WRITE "${manifest}" "${manifestBefore}")
else()
  file(REMOVE "${manifest}")
endif()
message("${out}")
if(NOT res STREQUAL "0")
  message(FATAL_ERROR "check_install: cmake --install failed (${res})")
endif()

file(GLOB_RECURSE got LIST_DIRECTORIES false RELATIVE "${PREFIX}"
  "${PREFIX}/*")
list(SORT got)
set(missing "")
set(dirs "")
foreach(want IN LISTS FILES)
  if(want MATCHES "/$")
    list(APPEND dirs "${want}")
  elseif(want IN_LIST got)
    list(REMOVE_ITEM got "${want}")
  else()
    list(APPEND missing "${want}")
  endif()
endforeach()
# the directories after the single files, so that a file may also be
# named under a directory entry (a license under share/doc/numlu/)
foreach(want IN LISTS dirs)
  set(found OFF)
  foreach(f IN LISTS got)
    string(FIND "${f}" "${want}" pos)
    if(pos EQUAL 0)
      set(found ON)
      list(REMOVE_ITEM got "${f}")
    endif()
  endforeach()
  if(NOT found)
    list(APPEND missing "${want}")
  endif()
endforeach()

if(missing OR got)
  list(JOIN missing "\n  " missing)
  list(JOIN got "\n  " got)
  message(FATAL_ERROR "check_install: the installation in ${PREFIX} "
    "differs from the expected files.\nmissing:\n  ${missing}\n"
    "unexpected:\n  ${got}")
endif()
list(LENGTH FILES n)
message("check_install: ${n} expected entries installed, nothing else")
