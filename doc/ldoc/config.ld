-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- ldoc configuration of the numlu documentation (CONTRIBUTING.md,
-- section 6; design #250). CMake runs it with NUMLU_BUILD_DOC=ON, from
-- the root of the repository (tools/run_ldoc.cmake):
--   NUMLU_GEN_DOC=<build>/gen/nlgen_doc.c ldoc -c doc/ldoc/config.ld
--     -d <build>/doc --fatalwarnings --unsafe_no_sandbox --testing .
-- Paths below are relative to this directory. The order of the lists is
-- the order of the index.

-- The blocks of the elementwise functions stand in tools/kernels.lua (the
-- fields doc); the generator writes them to a file of the build directory,
-- which the environment names. The function import, which gives this file
-- os.getenv, exists only with --unsafe_no_sandbox (#272).
local generated = import('os').getenv('NUMLU_GEN_DOC')

project = 'numlu'
title = 'numlu reference'
description = 'N-D arrays for Lua'
full_description = [[
numlu gives Lua 5.5 N-D arrays: 1-based, in column order, with views,
slicing and strict broadcasting, on Intel oneMKL. Start with the
@{01-introduction.md|introduction}; NumPy users read
@{02-numpy-users.md|numlu for NumPy users} first.
]]

-- The public Lua API: the module numlu and its submodules in the order of
-- design section 4, one C file each, then numlu.testing. The core module
-- numlu takes the blocks of further files, which name it again (@module
-- numlu, merged by merge = true): the creating functions, the views, the
-- copies, the joining functions, the elementwise functions, the
-- reductions, sorting and searching, selecting, the comparisons, the
-- output, the functions of memory, then the type array, each in a section of
-- its own (#252, #253, #260, #262 to #265, #272, #277, #283, #284;
-- @submodule would put them under "lnlcreate Functions").
-- A file with an ldoc block that is missing here fails the test test_doc.
file = {
   '../../src/binding/lnlmodule.c',
   '../../src/binding/lnlcreate.c',
   '../../src/binding/lnlviews.c',
   '../../src/binding/lnlcopy.c',
   '../../src/binding/lnljoin.c',
   generated,
   '../../src/binding/lnlreduce.c',
   '../../src/binding/lnlsort.c',
   '../../src/binding/lnlselect.c',
   '../../src/binding/lnlcompare.c',
   '../../src/binding/lnlprint.c',
   '../../src/binding/lnlcall.c',
   '../../src/binding/lnlarray.c',
   '../../src/binding/lnllinalg.c',
   '../../src/binding/lnlblas.c',
   '../../src/binding/lnllapack.c',
   '../../src/binding/lnlfft.c',
   '../../src/binding/lnlrandom.c',
   '../../src/binding/lnlstats.c',
   '../../src/binding/lnlio.c',
   '../../src/binding/lnlsignal.c',
   '../../lua/numlu/testing.lua',
}
topics = {
   'manual/01-introduction.md',
   'manual/02-numpy-users.md',
   'manual/03-slicing-broadcasting.md',
   'manual/04-dtypes-nan.md',
   'manual/05-traps.md',
   'manual/06-fast-loops.md',
   'manual/07-linear-algebra.md',
   'manual/08-errors-in-data.md',
   'manual/21-lanes.md',
   'manual/22-c-api.md',
}
-- The example scripts of design section 15 come with ex-linalg, ex-meas
-- and ex-signal as examples = {'examples/linalg.lua', ...}

format = 'markdown'
use_markdown_titles = true
backtick_references = false
no_space_before_args = true
sort_modules = false
merge = true
kind_names = {topic = 'Manual', module = 'Modules'}

style = '!pale'
custom_css = 'numlu.css'
