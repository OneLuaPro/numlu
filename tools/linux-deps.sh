#!/bin/sh
# numlu - N-D arrays for Lua
# Copyright (c) 2026 The OneLuaPro project authors
# SPDX-License-Identifier: MIT
# See LICENSE for the full text.
#
# Dependencies of the Linux test stand (PLAN.md task build-linux; design
# section 14 and 15, #168, #175).
#
# Usage: sh tools/linux-deps.sh <root>
#
# Builds at fixed commits from the OneLuaPro forks into <root>/prefix:
# Lua 5.5, lcomplex and lanes (through their CMake), busted with its
# modules, luacheck and ldoc. Installs at fixed versions into the Python
# venv <root>/venv: oneMKL (static, from pip), CMake 3.31, Ninja, and
# NumPy and SciPy from test/data/requirements.txt. Generates the locale
# de_DE.UTF-8 (test of port-text). Writes <root>/env.sh and the initial
# cache <root>/numlu-linux.cmake; numlu then configures with
#
#   . <root>/env.sh
#   cmake -C <root>/numlu-linux.cmake -S <numlu> -B <build>
#
# The script is non-interactive and idempotent: a component whose pinned
# version is already installed is skipped, so it can run again after a
# version change below, and it can serve as the setup script of a cloud
# machine. A new Lua commit rebuilds the whole prefix.
#
# Needs: Linux x86_64, network access to github.com and pypi.org, git,
# a C11 and a C++20 compiler (cc and c++, or CC and CXX), python3 with
# the venv module, localedef with the de_DE locale source, and root or
# sudo without password unless de_DE.UTF-8 exists already.

set -eu

# ----------------------------------------------------------------------
# Fixed versions. OneLuaPro forks: commit (tag or branch in the comment).

LUA_COMMIT=25d3a14a82fd7eeea6b57e4a8089f8edacdd98f9       # main, 5.5.1
LCOMPLEX_COMMIT=79d50b31c40be40394f6577679d95eac853b9799  # v1.2.0
LANES_COMMIT=c78fb7350962db50e1ec1517ac673a78fc44314b     # v4.0.0-45-gc78fb73
LFS_COMMIT=9fff3d6a1032511adc558bb5cc2885302e716b1c       # v1_9_0-17-g9fff3d6
PENLIGHT_COMMIT=2bf88a84b562ac58a211c8bea504ca2b7b24fe8e  # 1.15.0-32-g2bf88a8
CLIARGS_COMMIT=db1aaf65ed7508e8ad638520b49c82a088dbe634   # v3.0.2-14-gdb1aaf6
DKJSON_COMMIT=9273fc0a8ce4a84fdb215d2d653a87805af09eb8    # v2.11
SAY_COMMIT=ec0f5cf91c4cb1860ef45bc52550fc4833871601       # v1.4.1-8-gec0f5cf
LUASSERT_COMMIT=a67e478e03edb163a4c15d07a7a5b1ba0ad6284b  # v1.9.0-19-ga67e478
MEDIATOR_COMMIT=efa5dafc9fe0c79e28df243e3edac67bdc6dd2da  # v1.1.2-0-8-gefa5daf
TERM_COMMIT=75066e0e7df083cfd5a03d86a837d628dbd2de68      # 0.8-7-g75066e0
SYSTEM_COMMIT=6a58a4a0080466c639e236eb6df6e63af6eb47d2    # v0.7.1-13-g6a58a4a
BUSTED_COMMIT=122a82e1023236ca23afcd6825e55eac24e6b41b    # v2.3.0-14-g122a82e
ARGPARSE_COMMIT=5f03dcf35131086ffbf8b75173e7d4fdd53ce6e4  # 0.7.2-10-g5f03dcf
LUACHECK_COMMIT=7df015ec5478003afee8289565a26070f331dd45  # v1.2.0-45-g7df015e
LDOC_COMMIT=920c6e8d48cd957601a3e41c8fe4230d33dae9b9      # v1.5.0-30-g920c6e8

# Python packages besides test/data/requirements.txt. oneMKL as close as
# possible to the maintainer's Windows MKL (2026.1.0); the dependencies
# of the MKL wheels are pinned too, OpenMP and TBB stay unused
# (sequential threading layer).
PIP_PINS="
cmake==3.31.10
ninja==1.13.0
mkl-static==2026.1.0
mkl-include==2026.1.0
mkl-devel==2026.1.0
mkl==2026.1.0
onemkl-license==2026.1.0
intel-openmp==2026.1.0
intel-cmplr-lib-ur==2026.1.0
umf==1.1.0
tbb==2023.3.0
tbb-devel==2023.3.0
tcmlib==1.7.0
"

GITHUB=https://github.com/OneLuaPro

# ----------------------------------------------------------------------
# Helpers

say() {
    printf 'linux-deps: %s\n' "$*"
}

die() {
    printf 'linux-deps: error: %s\n' "$*" >&2
    exit 1
}

# run <cmd> <args>: runs a command with its output in <root>/linux-deps.log;
# on failure the end of that log is shown.
run() {
    if ! "$@" >>"$LOG" 2>&1; then
        tail -n 40 "$LOG" >&2
        die "command failed: $* (full log: $LOG)"
    fi
}

# stamp_ok <name> <value>: true if <name> was installed with <value>.
stamp_ok() {
    [ -f "$STAMPS/$1" ] && [ "$(cat "$STAMPS/$1")" = "$2" ]
}

stamp_set() {
    mkdir -p "$STAMPS"
    printf '%s\n' "$2" >"$STAMPS/$1"
}

# fetch <repo> <commit>: clone or update <root>/src/<repo> and check out
# <commit> (detached, working tree reset).
fetch() {
    dir="$SRC/$1"
    if [ ! -d "$dir/.git" ]; then
        rm -rf "$dir"
        run git clone --quiet "$GITHUB/$1.git" "$dir"
    fi
    if ! git -C "$dir" cat-file -e "$2^{commit}" 2>/dev/null; then
        run git -C "$dir" fetch --quiet --tags origin
    fi
    run git -C "$dir" -c advice.detachedHead=false checkout --quiet \
        --force --detach "$2"
}

# cmake_pkg <repo> <commit> [<cmake args>]: fetch, configure, build and
# install a package with its own CMake into the prefix.
cmake_pkg() {
    name=$1
    commit=$2
    shift 2
    if stamp_ok "$name" "$commit"; then
        say "$name: up to date"
        return
    fi
    say "$name: building $commit"
    fetch "$name" "$commit"
    rm -rf "${BUILD:?}/$name"
    run cmake -S "$SRC/$name" -B "$BUILD/$name" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
        -DLUA_HINTS="$PREFIX" "$@"
    run cmake --build "$BUILD/$name"
    run cmake --install "$BUILD/$name"
    stamp_set "$name" "$commit"
}

# cmod <output> <sources> [<libs>]: compile a Lua C module the way
# luarocks does (the CMake of these forks is Windows only).
cmod() {
    out=$1
    shift
    mkdir -p "$(dirname "$out")"
    run ${CC:-cc} -O2 -fPIC -shared -I"$PREFIX/include" -o "$out" "$@"
}

# launcher <name> <lua code>: shell script <prefix>/bin/<name> that runs
# <lua code> with the Lua of the prefix (the Windows forks have .exe
# launchers instead). The file is valid sh and Lua at the same time.
launcher() {
    cat >"$PREFIX/bin/$1" <<EOF
#!/bin/sh
_=[[
exec "\$(dirname "\$(readlink -f "\$0")")/lua" "\$0" "\$@"
]]
-- $1 launcher, written by numlu tools/linux-deps.sh
$2
EOF
    chmod 755 "$PREFIX/bin/$1"
}

# ----------------------------------------------------------------------
# Arguments and prerequisites

[ $# -eq 1 ] || die "usage: sh tools/linux-deps.sh <root>"
[ "$(uname -s)" = Linux ] || die "Linux only (Windows: OneLuaPro superbuild)"
[ "$(uname -m)" = x86_64 ] || die "x86_64 only (oneMKL)"

REPO=$(cd "$(dirname "$0")/.." && pwd)
REQUIREMENTS=$REPO/test/data/requirements.txt
[ -f "$REQUIREMENTS" ] || die "$REQUIREMENTS not found"

mkdir -p "$1"
ROOT=$(cd "$1" && pwd)
case $ROOT in
    "$REPO"|"$REPO"/*) die "<root> must lie outside the repository" ;;
esac
PREFIX=$ROOT/prefix
VENV=$ROOT/venv
SRC=$ROOT/src
BUILD=$ROOT/build
STAMPS=$PREFIX/share/numlu-deps
mkdir -p "$SRC" "$BUILD"
cd "$ROOT"
LOG=$ROOT/linux-deps.log
: >"$LOG"

missing=
for tool in git python3 localedef "${CC:-cc}" "${CXX:-c++}"; do
    command -v "$tool" >/dev/null 2>&1 || missing="$missing $tool"
done
[ -z "$missing" ] || die "missing programs:$missing"
python3 -c 'import ensurepip, venv' 2>/dev/null ||
    die "python3 lacks venv/ensurepip (Debian/Ubuntu: apt install python3-venv)"

say "root $ROOT"

# ----------------------------------------------------------------------
# Python venv: CMake, Ninja, oneMKL, NumPy, SciPy

PIP_DISABLE_PIP_VERSION_CHECK=1
PIP_NO_INPUT=1
export PIP_DISABLE_PIP_VERSION_CHECK PIP_NO_INPUT
pins=$(printf '%s\n' "$PIP_PINS" | sed '/^$/d'; sed '/^#/d;/^$/d' \
                                                    "$REQUIREMENTS")
if [ -f "$VENV/numlu-deps.stamp" ] &&
       [ "$(cat "$VENV/numlu-deps.stamp")" = "$pins" ]; then
    say "venv: up to date"
else
    say "venv: installing Python packages"
    [ -x "$VENV/bin/python" ] || run python3 -m venv "$VENV"
    printf '%s\n' "$pins" >"$BUILD/pins.txt"
    run "$VENV/bin/python" -m pip install --quiet -r "$BUILD/pins.txt"
    printf '%s\n' "$pins" >"$VENV/numlu-deps.stamp"
fi
PATH=$VENV/bin:$PATH
export PATH
MKL_DIR=$VENV/lib/cmake/mkl
[ -f "$MKL_DIR/MKLConfig.cmake" ] || die "$MKL_DIR/MKLConfig.cmake missing"

# ----------------------------------------------------------------------
# Lua; a new commit starts the prefix afresh

if ! stamp_ok lua "$LUA_COMMIT"; then
    rm -rf "$PREFIX"
fi
cmake_pkg lua "$LUA_COMMIT"

# ----------------------------------------------------------------------
# C modules with a CMake that runs on Linux

cmake_pkg lcomplex "$LCOMPLEX_COMMIT"
cmake_pkg lanes "$LANES_COMMIT"

# C modules whose CMake is Windows only: built like luarocks would
LMOD=$PREFIX/share/lua/5.5
CMOD=$PREFIX/lib/lua/5.5

if stamp_ok luafilesystem "$LFS_COMMIT"; then
    say "luafilesystem: up to date"
else
    say "luafilesystem: building $LFS_COMMIT"
    fetch luafilesystem "$LFS_COMMIT"
    cmod "$CMOD/lfs.so" "$SRC/luafilesystem/src/lfs.c"
    stamp_set luafilesystem "$LFS_COMMIT"
fi

if stamp_ok lua-term "$TERM_COMMIT"; then
    say "lua-term: up to date"
else
    say "lua-term: building $TERM_COMMIT"
    fetch lua-term "$TERM_COMMIT"
    cmod "$CMOD/term/core.so" "$SRC/lua-term/core.c"
    mkdir -p "$LMOD/term"
    cp "$SRC/lua-term/term/"*.lua "$LMOD/term/"
    stamp_set lua-term "$TERM_COMMIT"
fi

if stamp_ok luasystem "$SYSTEM_COMMIT"; then
    say "luasystem: up to date"
else
    say "luasystem: building $SYSTEM_COMMIT"
    fetch luasystem "$SYSTEM_COMMIT"
    s=$SRC/luasystem/src
    cmod "$CMOD/system/core.so" "$s/core.c" "$s/compat.c" "$s/time.c" \
         "$s/environment.c" "$s/random.c" "$s/term.c" "$s/bitflags.c" \
         "$s/wcwidth.c" -lrt
    mkdir -p "$LMOD/system"
    cp "$SRC/luasystem/system/init.lua" "$LMOD/system/"
    stamp_set luasystem "$SYSTEM_COMMIT"
fi

# ----------------------------------------------------------------------
# Pure Lua packages

cmake_pkg Penlight "$PENLIGHT_COMMIT"
cmake_pkg lua_cliargs "$CLIARGS_COMMIT"
cmake_pkg dkjson "$DKJSON_COMMIT"
cmake_pkg say "$SAY_COMMIT"
cmake_pkg luassert "$LUASSERT_COMMIT"
cmake_pkg mediator_lua "$MEDIATOR_COMMIT"
cmake_pkg busted "$BUSTED_COMMIT"
cmake_pkg ldoc "$LDOC_COMMIT"

# argparse and luacheck: their CMake insists on pandoc for the manual
if stamp_ok argparse "$ARGPARSE_COMMIT"; then
    say "argparse: up to date"
else
    say "argparse: installing $ARGPARSE_COMMIT"
    fetch argparse "$ARGPARSE_COMMIT"
    cp "$SRC/argparse/src/argparse.lua" "$LMOD/"
    stamp_set argparse "$ARGPARSE_COMMIT"
fi

if stamp_ok luacheck "$LUACHECK_COMMIT"; then
    say "luacheck: up to date"
else
    say "luacheck: installing $LUACHECK_COMMIT"
    fetch luacheck "$LUACHECK_COMMIT"
    cp -R "$SRC/luacheck/src/luacheck" "$LMOD/"
    stamp_set luacheck "$LUACHECK_COMMIT"
fi

# Launchers in <prefix>/bin, found by numlu through CMAKE_INSTALL_PREFIX
launcher busted "require 'busted.runner'({ standalone = false })"
launcher luacheck 'require "luacheck.main"'
cat >"$PREFIX/bin/ldoc" <<'EOF'
#!/bin/sh
# ldoc launcher, written by numlu tools/linux-deps.sh (ldoc finds its
# templates next to ldoc.lua through arg[0])
bin=$(dirname "$(readlink -f "$0")")
exec "$bin/lua" "$bin/../share/lua/5.5/ldoc.lua" "$@"
EOF
chmod 755 "$PREFIX/bin/ldoc"

# ----------------------------------------------------------------------
# Locale for the test of port-text

if locale -a 2>/dev/null | grep -qix 'de_DE\.utf-\{0,1\}8'; then
    say "locale de_DE.UTF-8: present"
else
    say "locale de_DE.UTF-8: generating"
    if [ "$(id -u)" -eq 0 ]; then
        run localedef -i de_DE -f UTF-8 de_DE.UTF-8
    elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
        run sudo -n localedef -i de_DE -f UTF-8 de_DE.UTF-8
    else
        die "de_DE.UTF-8 missing; run as root: localedef -i de_DE -f UTF-8" \
            "de_DE.UTF-8"
    fi
fi

# ----------------------------------------------------------------------
# env.sh and the initial cache for numlu

cat >"$ROOT/env.sh" <<EOF
# Written by numlu tools/linux-deps.sh. Source it: . $ROOT/env.sh
NUMLU_DEPS=$ROOT
PATH=$VENV/bin:$PREFIX/bin:\$PATH
CMAKE_GENERATOR=Ninja
export NUMLU_DEPS PATH CMAKE_GENERATOR
EOF

cat >"$ROOT/numlu-linux.cmake" <<EOF
# Written by numlu tools/linux-deps.sh. Initial cache for numlu:
#   cmake -C $ROOT/numlu-linux.cmake -S <numlu> -B <build>
set(LUA_HINTS "$PREFIX" CACHE PATH "Lua prefix of linux-deps.sh")
set(MKL_DIR "$MKL_DIR" CACHE PATH "oneMKL from pip, venv of linux-deps.sh")
EOF

# ----------------------------------------------------------------------
# Checks

say "checking the installation"
"$PREFIX/bin/lua" -e '
for _, m in ipairs{"lcomplex", "lanes", "lfs", "term", "system", "pl.path",
                   "cliargs", "dkjson", "say", "luassert", "mediator",
                   "busted.runner", "argparse", "luacheck"} do
    require(m)
end
assert(require "lanes".configure())' >>"$LOG" 2>&1 ||
    { tail -n 20 "$LOG" >&2; die "Lua module check failed"; }
for tool in busted luacheck ldoc; do
    "$PREFIX/bin/$tool" --version >>"$LOG" 2>&1 ||
        { tail -n 20 "$LOG" >&2; die "$tool --version failed"; }
done
"$VENV/bin/python" -c 'import numpy, scipy' >>"$LOG" 2>&1 ||
    { tail -n 20 "$LOG" >&2; die "NumPy/SciPy import failed"; }

say "done"
say "  Lua prefix (LUA_HINTS): $PREFIX"
say "  oneMKL (MKL_DIR):       $MKL_DIR"
say "  . $ROOT/env.sh"
say "  cmake -C $ROOT/numlu-linux.cmake -S <numlu> -B <build>"
