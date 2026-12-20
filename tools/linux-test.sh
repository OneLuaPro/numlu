#!/bin/sh
# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.
#
# The whole library on the Linux test stand under the sanitizers: C tests,
# busted suite, installation and smoke tests (PLAN.md tasks
# test-linux-core and test-linux; design section 15, #69, #168, #243,
# #257).
#
# Usage: sh tools/linux-test.sh [-j <jobs>] [-r <n>] <root> <work> [<build>...]
#
# <root> is the root of tools/linux-deps.sh (Lua, oneMKL, CMake, Ninja);
# <work> receives per build a build directory, a log and a copy of
# <root>/prefix as install prefix, and must lie outside the repository.
# The builds, all with NUMLU_BUILD_TESTS, NUMLU_SMOKE_TEST, NUMLU_WERROR
# and NUMLU_BUILD_DOC (design #250, #257):
#
#   gcc, clang               Release, as on Windows
#   gcc-asan, clang-asan     Debug (assertions on),
#                            NUMLU_SANITIZE=address;undefined
#   gcc-tsan, clang-tsan     RelWithDebInfo, NUMLU_SANITIZE=thread
#
# Without <build> all six run, one after another: copy the prefix,
# configure, build, install into the copy, ctest (all tests, the smoke
# tests against the installation in the copy included). The copy is made
# afresh in every run, so <root>/prefix stays as linux-deps.sh left it;
# an existing build directory is built again incrementally; remove <work>
# for fresh builds. -j sets the number of tests that ctest runs at
# the same time (default: the number of processors), -r <n> runs every
# test up to n times until it fails (races under TSan). Prints one line
# per build and exits with 0 only if every build passed every test; a
# skipped test (e.g. the locale de_DE.UTF-8 is missing) counts as a
# failure, because the test stand has to run them all.
#
# Needs: gcc and clang with their sanitizer runtimes (Ubuntu: libasan8,
# libubsan1, libtsan2, libclang-rt-<version>-dev).

set -eu

say() {
    printf 'linux-test: %s\n' "$*"
}

die() {
    printf 'linux-test: error: %s\n' "$*" >&2
    exit 1
}

usage="usage: sh tools/linux-test.sh [-j <jobs>] [-r <n>] <root> <work>"
usage="$usage [<build>...]"
ALL="gcc clang gcc-asan clang-asan gcc-tsan clang-tsan"

# ----------------------------------------------------------------------
# Arguments

JOBS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
REPEAT=1
while getopts j:r: opt; do
    case $opt in
        j) JOBS=$OPTARG ;;
        r) REPEAT=$OPTARG ;;
        *) die "$usage" ;;
    esac
done
shift $((OPTIND - 1))
[ $# -ge 2 ] || die "$usage"
for n in "$JOBS" "$REPEAT"; do
    case $n in
        ''|*[!0-9]*|0) die "-j and -r take a number of at least 1" ;;
    esac
done

REPO=$(cd "$(dirname "$0")/.." && pwd)
[ -d "$1" ] || die "<root> $1 does not exist; run tools/linux-deps.sh"
ROOT=$(cd "$1" && pwd)
for f in env.sh numlu-linux.cmake; do
    [ -f "$ROOT/$f" ] ||
        die "$ROOT/$f is missing; run sh tools/linux-deps.sh $ROOT"
done
mkdir -p "$2"
WORK=$(cd "$2" && pwd)
case $WORK in
    "$REPO"|"$REPO"/*) die "<work> must lie outside the repository" ;;
esac
shift 2
BUILDS=${*:-$ALL}
for b in $BUILDS; do
    case " $ALL " in
        *" $b "*) ;;
        *) die "unknown build '$b' (known: $ALL)" ;;
    esac
done

# shellcheck disable=SC1091  # written by linux-deps.sh
. "$ROOT/env.sh"
for tool in cmake ctest; do
    command -v "$tool" >/dev/null 2>&1 || die "$tool not found"
done

# ----------------------------------------------------------------------
# Builds

say "source $REPO"
if command -v git >/dev/null 2>&1 &&
        rev=$(git -C "$REPO" describe --always --dirty 2>/dev/null); then
    say "commit $rev"
fi
for cc in gcc clang; do
    case " $BUILDS " in
        *" $cc"*) say "$cc: $("$cc" --version 2>&1 | head -n 1)" ;;
    esac
done

failed=0
for b in $BUILDS; do
    case $b in
        gcc*) cc=gcc ;;
        *) cc=clang ;;
    esac
    case $b in
        *-asan) type=Debug; san="address;undefined" ;;
        *-tsan) type=RelWithDebInfo; san=thread ;;
        *) type=Release; san= ;;
    esac
    dir=$WORK/$b
    log=$WORK/$b.log
    prefix=$WORK/$b.prefix
    start=$(date +%s)
    step=
    # the smoke tests need numlu installed next to the interpreter, lanes
    # and busted; the copy keeps the test stand free of numlu
    if ! { rm -rf "$prefix" && cp -R "$ROOT/prefix" "$prefix"; } \
            >"$log" 2>&1; then
        step="copy of the prefix"
    elif ! cmake -C "$ROOT/numlu-linux.cmake" -S "$REPO" -B "$dir" \
            -DCMAKE_C_COMPILER="$cc" -DCMAKE_BUILD_TYPE="$type" \
            -DCMAKE_INSTALL_PREFIX="$prefix" \
            -DNUMLU_SANITIZE="$san" -DNUMLU_BUILD_TESTS=ON \
            -DNUMLU_SMOKE_TEST=ON -DNUMLU_WERROR=ON \
            -DNUMLU_BUILD_DOC=ON >>"$log" 2>&1; then
        step=configure
    elif ! cmake --build "$dir" >>"$log" 2>&1; then
        step=build
    elif ! cmake --install "$dir" >>"$log" 2>&1; then
        step=install
    elif ! ctest --test-dir "$dir" --output-on-failure \
            --parallel "$JOBS" --repeat "until-fail:$REPEAT" \
            >>"$log" 2>&1; then
        step=ctest
    fi
    secs=$(($(date +%s) - start))
    total=$(sed -n 's/.* tests failed out of \([0-9]*\)$/\1/p' "$log" |
        tail -n 1)
    skipped=$(grep -c '\*\*\*Skipped' "$log" || true)
    if [ -z "$step" ] && [ "$skipped" -gt 0 ]; then
        step="skipped tests"
    fi
    if [ -z "$step" ]; then
        printf 'PASS %-11s %3s tests %5s s\n' "$b" "$total" "$secs"
    else
        failed=$((failed + 1))
        printf 'FAIL %-11s %s (log: %s)\n' "$b" "$step" "$log"
        case $step in
            ctest|"skipped tests")
                grep -E '\*\*\*(Failed|Skipped|Timeout|Exception)|\(Failed\)' \
                    "$log" | sed 's/^/       /' || true ;;
            *)
                { grep -i -m 10 'error' "$log" || tail -n 15 "$log"; } |
                    sed 's/^/       /' ;;
        esac
    fi
done

count=$(echo "$BUILDS" | wc -w)
if [ "$failed" -gt 0 ]; then
    say "builds: $count, failed: $failed"
    exit 1
fi
say "builds: $count, all passed"
