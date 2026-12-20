# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# check_data.cmake - checks the reference data in <DATA> (test/data)
# against the manifest that test/data/gen_reference.py writes (task
# test-lua, design #249):
#
#   cmake -DDATA=<test/data> -P check_data.cmake
#
# The versions in manifest.txt must be those of requirements.txt, every
# file of the manifest must have its size and SHA-256 (a line-ending
# conversion or an edit by hand changes them), and every .npy file under
# <DATA> must be in the manifest. Needs no Python, so it runs on Windows
# too. Fails with the list of differences.

cmake_minimum_required(VERSION 3.31)

if(NOT DEFINED DATA OR "${DATA}" STREQUAL "")
  message(FATAL_ERROR "check_data: -DDATA=... is missing")
endif()

set(problems "")

# the pins of requirements.txt: "<name>==<version>"
file(STRINGS "${DATA}/requirements.txt" pins REGEX "^[A-Za-z]")
set(pinned "")
foreach(line IN LISTS pins)
  if(line MATCHES "^([A-Za-z0-9_.-]+)==([^ #]+)")
    string(TOLOWER "${CMAKE_MATCH_1}" name)
    set(pin_${name} "${CMAKE_MATCH_2}")
    list(APPEND pinned ${name})
  endif()
endforeach()

file(STRINGS "${DATA}/manifest.txt" lines)
set(listed "")
set(versions "")
foreach(line IN LISTS lines)
  if(line MATCHES "^#" OR line STREQUAL "")
    continue()
  elseif(line MATCHES "^([0-9a-f]+) ([0-9]+) (.+)$")
    set(sha "${CMAKE_MATCH_1}")
    set(size "${CMAKE_MATCH_2}")
    set(rel "${CMAKE_MATCH_3}")
    list(APPEND listed "${rel}")
    if(NOT EXISTS "${DATA}/${rel}")
      string(APPEND problems "\n  ${rel}: missing")
      continue()
    endif()
    file(SIZE "${DATA}/${rel}" got)
    file(SHA256 "${DATA}/${rel}" gotSha)
    if(NOT got EQUAL size)
      string(APPEND problems "\n  ${rel}: ${got} bytes, the manifest "
        "says ${size}")
    elseif(NOT gotSha STREQUAL sha)
      string(APPEND problems "\n  ${rel}: another SHA-256 than in the "
        "manifest")
    endif()
  elseif(line MATCHES "^([A-Za-z0-9_.-]+) ([^ ]+)$")
    string(TOLOWER "${CMAKE_MATCH_1}" name)
    list(APPEND versions ${name})
    if(NOT DEFINED pin_${name})
      string(APPEND problems "\n  manifest: ${name} is not pinned in "
        "requirements.txt")
    elseif(NOT CMAKE_MATCH_2 STREQUAL pin_${name})
      string(APPEND problems "\n  manifest: ${name} ${CMAKE_MATCH_2}, "
        "requirements.txt pins ${pin_${name}}; run gen_reference.py again")
    endif()
  else()
    string(APPEND problems "\n  manifest: a line of unknown form: ${line}")
  endif()
endforeach()
foreach(name IN LISTS pinned)
  if(NOT name IN_LIST versions)
    string(APPEND problems "\n  manifest: no version of ${name}")
  endif()
endforeach()

file(GLOB_RECURSE present LIST_DIRECTORIES false RELATIVE "${DATA}"
  "${DATA}/*.npy")
foreach(rel IN LISTS present)
  if(NOT rel IN_LIST listed)
    string(APPEND problems "\n  ${rel}: not in the manifest")
  endif()
endforeach()

if(problems)
  message(FATAL_ERROR "check_data: the reference data in ${DATA} differ "
    "from manifest.txt:${problems}")
endif()
list(LENGTH listed n)
message("check_data: ${n} files as in the manifest")
