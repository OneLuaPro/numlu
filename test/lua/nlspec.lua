-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- nlspec.lua - what the busted specs of numlu need from their CTest test
-- (task test-lua, design #249): the test passes the module under test
-- and what it must report through environment variables, and busted
-- finds this file through --lpath (test/lua/CMakeLists.txt):
--
--   NUMLU_TEST_CMOD     the directory of numlu.so or numlu.dll
--   NUMLU_TEST_LMOD     the directory that holds numlu/testing.lua
--   NUMLU_TEST_VERSION  the expected numlu._VERSION ("numlu 0.0.0")
--   NUMLU_TEST_BACKEND  the expected numlu._BACKEND ("MKL 2026.1")
--
-- require "nlspec" puts both directories in front of package.cpath and
-- package.path, once per process (busted loads this file again for every
-- spec file, because it restores package.loaded after each file), and
-- returns the table below.

local function need(name)
   local v = os.getenv(name)
   if not v or v == "" then
      error("nlspec: the environment variable " .. name .. " is not set; "
               .. "run the specs through ctest", 2)
   end
   return v
end

local dirSep = package.config:sub(1, 1)

-- native separators: LoadLibraryExA on Windows needs them, and the specs
-- compare the paths that package.searchpath gives
local function native(dir)
   return (dir:gsub("[/\\]", dirSep):gsub("[/\\]$", ""))
end

local cmod = native(need("NUMLU_TEST_CMOD"))
local lmod = native(need("NUMLU_TEST_LMOD"))
local suffix = dirSep == "\\" and ".dll" or ".so"
local cpathEntry = cmod .. dirSep .. "?" .. suffix
local pathEntry = lmod .. dirSep .. "?.lua"

-- prefix: the path entry, or nil if the path does not start with it
local function prefixed(path, entry)
   if path:sub(1, #entry + 1) == entry .. ";" then
      return path:sub(#entry + 2)
   end
   return nil
end

local defaultCpath = prefixed(package.cpath, cpathEntry)
if not defaultCpath then
   defaultCpath = package.cpath
   package.cpath = cpathEntry .. ";" .. defaultCpath
end
if not prefixed(package.path, pathEntry) then
   package.path = pathEntry .. ";" .. package.path
end

return {
   -- the entry of package.cpath for the module under test and the path
   -- after it, where lcomplex and lanes are found
   cpathEntry = cpathEntry,
   defaultCpath = defaultCpath,
   -- the full names numlu and numlu.testing must be loaded from
   moduleFile = cmod .. dirSep .. "numlu" .. suffix,
   testingFile = lmod .. dirSep .. "numlu" .. dirSep .. "testing.lua",
   version = need("NUMLU_TEST_VERSION"),
   backend = need("NUMLU_TEST_BACKEND"),
}
