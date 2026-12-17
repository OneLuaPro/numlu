# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.

# ------------------------------------------------------------------------------
# CMake for numlu
# ------------------------------------------------------------------------------
# Skeleton from the task repo-skeleton: only the project itself. Compiler
# flags and options follow with build-base, MKL with build-mkl, Lua and the
# tools with build-tools (see PLAN.md and doc/DESIGN.md, section 14).
#
# Out-of-source build:
#   cmake -S . -B build -G Ninja
#   cmake --build build

cmake_minimum_required(VERSION 3.31)

project(numlu
  VERSION 0.0.0
  DESCRIPTION "N-D arrays for Lua"
  HOMEPAGE_URL "https://github.com/OneLuaPro/numlu"
  LANGUAGES C)

message(STATUS "numlu ${PROJECT_VERSION}: skeleton only, nothing to build yet")
