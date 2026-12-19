-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- test_module.lua - the module table of numlu (tasks bind-module and
-- bind-lcomplex; design sections 2, 4, 6 and 8, #223, #233, #246, #247;
-- the part main also runs against the installed module, #248).
-- A plain Lua script until
-- test-lua brings busted; CTest runs every part in a fresh process
-- (test/lua/CMakeLists.txt):
--
--   lua -E test_module.lua <dir> <part> [<version> <backend>]
--
-- <dir> holds the module file numlu.so or numlu.dll; it is the first
-- entry of package.cpath, followed by the interpreter's default path,
-- where lcomplex and lanes are installed; package.path is empty except in
-- the part lanes. Parts:
--
--   main      fields, constants, isarray, submodules, numlu.complex, the
--             strict tables and their hints; <version> and <backend> are
--             the expected numlu._VERSION and numlu._BACKEND
--   subfirst  require "numlu.linalg" before require "numlu"
--   foreign   another table in package.loaded["numlu"]
--   failstep  <dir> holds the test copy whose process-wide step fails
--   lcomplex  the check of lcomplex at load time: lcomplex missing, a
--             global require that is not a function, modules that do not
--             fit, then the real lcomplex again
--   lanes     lanes.require "numlu", lanes that load numlu at the same
--             time, numlu's functions as upvalues of a lane, lcomplex
--             values to and from lanes; exit code 77 (skipped) if lanes
--             is not installed next to the interpreter
--
-- Prints one line per failed check and "test_module <part>: <n> checks
-- passed"; the exit code is 0 only if every check passed.

local dir, part, wantVersion, wantBackend = ...
if not dir or not part then
   io.stderr:write("usage: lua -E test_module.lua <dir> <part> "
                      .. "[<version> <backend>]\n")
   os.exit(2)
end

local dirSep = package.config:sub(1, 1)
local suffix = dirSep == "\\" and ".dll" or ".so"
-- LoadLibraryExA wants native separators on Windows
local cpathEntry = dir:gsub("[/\\]", dirSep) .. dirSep .. "?" .. suffix
local defaultPath, defaultCpath = package.path, package.cpath
package.path = ""
package.cpath = cpathEntry .. ";" .. defaultCpath

local checks, failed = 0, 0

local function check(ok, what, detail)
   checks = checks + 1
   if not ok then
      failed = failed + 1
      print("FAIL " .. what .. (detail and (": " .. tostring(detail)) or ""))
   end
end

-- f() must raise an error whose message contains every plain text of
-- the list; returns the message
local function raises(what, f, ...)
   local ok, msg = pcall(f)
   check(not ok, what .. " raises", ok and "no error" or nil)
   msg = tostring(msg)
   for _, text in ipairs({...}) do
      check(msg:find(text, 1, true) ~= nil, what .. ": message has '"
               .. text .. "'", msg)
   end
   return msg
end

local function finish()
   print(("test_module %s: %d checks, %d failed"):format(part, checks,
                                                          failed))
   if failed == 0 then
      print(("test_module %s: %d checks passed"):format(part, checks))
   end
   os.exit(failed == 0 and checks > 0 and 0 or 1, true)
end

local subNames = {"linalg", "blas", "lapack", "fft", "random", "stats",
                  "io", "signal"}

-- ---------------------------------------------------------------------
-- main

local function partMain()
   local numlu = require "numlu"
   check(type(numlu) == "table", "require returns a table")
   -- the module that require found is the one in <dir> (#248)
   local want = (cpathEntry:gsub("%?", "numlu"))
   local found = package.searchpath("numlu", package.cpath)
   check(found == want, "numlu comes from <dir>", found)
   check(rawequal(package.loaded.numlu, numlu), "package.loaded.numlu")
   check(rawequal(require "numlu", numlu), "a second require")

   -- version and backend (#219)
   check(numlu._VERSION == wantVersion, "_VERSION", numlu._VERSION)
   check(numlu._VERSION:match("^numlu %d+%.%d+%.%d+$") ~= nil,
         "_VERSION form", numlu._VERSION)
   check(numlu._BACKEND == wantBackend, "_BACKEND", numlu._BACKEND)
   check(numlu._BACKEND:match("^MKL %d+%.%d+$") ~= nil, "_BACKEND form",
         numlu._BACKEND)

   -- numlu.nan: a positive quiet NaN (#159)
   local nan = numlu.nan
   check(math.type(nan) == "float" and nan ~= nan, "nan is a NaN")
   check(string.pack("<d", nan) == string.pack("<I8", 0x7FF8000000000000),
         "nan has the bits 0x7FF8000000000000",
         ("%016X"):format(string.unpack("<I8", string.pack("<d", nan))))

   -- numlu.features: plain, only Booleans (#99, #103)
   local features = numlu.features
   check(type(features) == "table" and getmetatable(features) == nil,
         "features is a plain table")
   check(features.hdf5 == false, "features.hdf5 is false")
   check(features.hdf == nil, "a misspelled feature is nil")
   local n = 0
   for k, v in pairs(features) do
      n = n + 1
      check(type(k) == "string" and type(v) == "boolean",
            "feature " .. tostring(k) .. " is a Boolean")
   end
   check(n == 1, "features has one entry", n)

   -- the metatable of the arrays through the module table (section 6)
   local mt = rawget(numlu, "__array_mt")
   check(type(mt) == "table", "__array_mt is a table")
   check(mt and mt.__name == "numlu.array", "__array_mt.__name",
         mt and mt.__name)
   check(rawequal(debug.getregistry()["numlu.array"], mt),
         "__array_mt is the registry's numlu.array")

   -- isarray (#143): false for everything but an array, never raises
   local isarray = numlu.isarray
   check(type(isarray) == "function", "isarray is a function")
   local others = {false, true, 0, 1.5, "", "numlu.array", {}, mt, numlu,
                   print, io.stdout, coroutine.create(print)}
   for i, v in ipairs(others) do
      local ok, r = pcall(isarray, v)
      check(ok and r == false, "isarray of a " .. type(v) .. " (" .. i
               .. ")", r)
   end
   check(isarray() == false and isarray(nil) == false,
         "isarray without argument and of nil")
   -- a full userdata with numlu's metatable (until api-create makes
   -- arrays): a closed file, whose own metatable is replaced
   local f = assert(io.open(arg[0], "r"))
   f:close()
   debug.setmetatable(f, mt)
   check(isarray(f) == true, "isarray of a userdata with numlu.array")
   check(select("#", isarray(f)) == 1, "isarray returns one value")

   -- submodules (#58, #223)
   for _, s in ipairs(subNames) do
      local t = rawget(numlu, s)
      check(type(t) == "table", "numlu." .. s .. " is a table")
      check(rawequal(package.loaded["numlu." .. s], t),
            "package.loaded['numlu." .. s .. "']")
      check(rawequal(require("numlu." .. s), t), "require 'numlu." .. s
               .. "' gives numlu." .. s)
   end
   local fields = {}
   for k in pairs(numlu) do
      fields[#fields + 1] = tostring(k)
   end
   table.sort(fields)
   check(table.concat(fields, " ") == "_BACKEND _VERSION __array_mt blas "
            .. "complex features fft io isarray lapack linalg nan random "
            .. "signal stats", "the fields of numlu",
         table.concat(fields, " "))

   -- numlu.complex: the module of lcomplex (#224, #247)
   local lcomplex = numlu.complex
   check(type(lcomplex) == "table", "numlu.complex is a table")
   check(rawequal(package.loaded.lcomplex, lcomplex),
         "numlu.complex is package.loaded.lcomplex")
   check(rawequal(require "lcomplex", lcomplex),
         "numlu.complex is what require 'lcomplex' returns")
   check(rawequal(debug.getregistry()["complex number"], lcomplex),
         "numlu.complex is the metatable \"complex number\"")
   check(getmetatable(lcomplex) == nil and lcomplex.zzz == nil,
         "numlu.complex is lcomplex's own table, not a strict one")
   local z = lcomplex.cmplx(1.5, -0.0)
   check(getmetatable(z) == lcomplex, "cmplx makes an lcomplex value")
   check(z:real() == 1.5 and string.pack("<d", z:imag())
            == string.pack("<d", -0.0), "the parts of cmplx(1.5, -0.0)")

   -- the strict tables (section 8, #25, #97, #159)
   local this = "test_module.lua:"
   raises("numlu.xyz", function() return numlu.xyz end,
          this, "numlu.xyz does not exist")
   local m = raises("numlu.qqqqq", function() return numlu.qqqqq end)
   check(not m:find("did you mean", 1, true), "no hint for numlu.qqqqq", m)
   raises("numlu.isaray", function() return numlu.isaray end,
          "numlu.isaray does not exist; did you mean numlu.isarray?")
   raises("numlu.featurs", function() return numlu.featurs end,
          "; did you mean numlu.features?")
   raises("numlu.linalgg", function() return numlu.linalgg end,
          "; did you mean numlu.linalg?")
   raises("numlu.ffft", function() return numlu.ffft end,
          "; did you mean numlu.fft?")
   raises("numlu.nam", function() return numlu.nam end,
          "; did you mean numlu.nan?")
   -- a swap of two neighbours counts 1 (nna -> nan)
   raises("numlu.nna", function() return numlu.nna end,
          "; did you mean numlu.nan?")
   raises("numlu.lapalg", function() return numlu.lapalg end,
          "; did you mean numlu.lapack or numlu.linalg?")
   raises("numlu._VERISON", function() return numlu._VERISON end,
          "; did you mean numlu._VERSION?")
   m = raises("numlu.__array_m", function() return numlu.__array_m end)
   check(not m:find("did you mean", 1, true), "internal names are never "
            .. "proposed", m)
   m = raises("numlu.ia", function() return numlu.ia end,
              "numlu.ia does not exist")
   check(not m:find("did you mean", 1, true), "no hint for a name of two "
            .. "bytes", m)
   raises("numlu.random.isarray", function() return numlu.random.isarray end,
          "numlu.random.isarray does not exist; did you mean "
             .. "numlu.isarray?")
   raises("numlu.linalg.fft", function() return numlu.linalg.fft end,
          "numlu.linalg.fft does not exist; did you mean numlu.fft?")
   raises("numlu.io.signl", function() return numlu.io.signl end,
          "numlu.io.signl does not exist; did you mean numlu.signal?")
   raises("numlu.linalg.zz", function() return numlu.linalg.zz end,
          "numlu.linalg.zz does not exist")
   raises("numlu.complx", function() return numlu.complx end,
          "numlu.complx does not exist; did you mean numlu.complex?")
   -- the names of lcomplex are never proposed (#247)
   m = raises("numlu.linalg.proj", function() return numlu.linalg.proj end,
              "numlu.linalg.proj does not exist")
   check(not m:find("did you mean", 1, true), "numlu.linalg.proj: no hint "
            .. "from numlu.complex", m)
   -- the fixed hints on NumPy names (#159, #180) and numlu.testing (#164)
   local hints = {
      {"arange", "use numlu.seq (stop is inclusive)"},
      {"argmax", "use numlu.maxloc"},
      {"concatenate", "use numlu.concat"},
      {"frombuffer", "use numlu.io.frombytes"},
      {"matrix_rank", "use numlu.linalg.rank"},
      {"trapezoid", "use numlu.trapz"},
      {"testing", "use require \"numlu.testing\""},
   }
   for _, h in ipairs(hints) do
      raises("numlu." .. h[1], function() return numlu[h[1]] end,
             "numlu." .. h[1] .. " does not exist; " .. h[2])
   end
   raises("numlu.linalg.matrix_rank",
          function() return numlu.linalg.matrix_rank end,
          "numlu.linalg.matrix_rank does not exist; use numlu.linalg.rank")
   m = raises("numlu.linalg.testing",
              function() return numlu.linalg.testing end,
              "numlu.linalg.testing does not exist")
   check(not m:find("require", 1, true), "numlu.linalg.testing: no hint",
         m)
   raises("numlu[1]", function() return numlu[1] end,
          "numlu has no field with a key of type number")
   raises("numlu.fft[true]", function() return numlu.fft[true] end,
          "numlu.fft has no field with a key of type boolean")
   -- no new fields; an existing one can be replaced (Lua cannot prevent
   -- it without a proxy, which lanes could not walk)
   raises("numlu.foo = 1", function() numlu.foo = 1 end, this,
          "cannot add the field numlu.foo; the module tables of numlu "
             .. "take no new fields")
   check(rawget(numlu, "foo") == nil, "numlu.foo stays absent")
   raises("numlu.stats.foo = 1", function() numlu.stats.foo = 1 end,
          "cannot add the field numlu.stats.foo")
   raises("numlu[1] = 1", function() numlu[1] = 1 end,
          "cannot add a key of type number to numlu")
   local saved = numlu.nan
   numlu.nan = 0
   check(numlu.nan == 0, "an existing field can be replaced")
   numlu.nan = saved
   -- the plain table stays plain
   features.extra = true
   check(features.extra == true, "features takes a new field")
   features.extra = nil
   -- the position in the message is that of the code that reads
   local ok, msg = pcall(function()
         return assert(load("return numlu.zzzz", "=chunk", "t",
                            {numlu = numlu}))()
   end)
   check(not ok and tostring(msg):find("^chunk:1: numlu%.zzzz does "
                                          .. "not exist"),
         "the position is that of the reading code", msg)
end

-- ---------------------------------------------------------------------
-- subfirst: a submodule before the core (#223)

local function partSubfirst()
   check(package.loaded.numlu == nil, "numlu not loaded yet")
   local linalg = require "numlu.linalg"
   check(type(linalg) == "table", "require 'numlu.linalg' gives a table")
   local numlu = package.loaded.numlu
   check(type(numlu) == "table", "the core is loaded with it")
   check(rawequal(rawget(numlu, "linalg"), linalg), "the same table as "
            .. "numlu.linalg")
   check(rawequal(require "numlu", numlu), "require 'numlu' afterwards")
   check(rawequal(require "numlu.fft", numlu.fft), "require 'numlu.fft'")
   raises("numlu.linalg.zeross", function() return linalg.zeross end,
          "numlu.linalg.zeross does not exist")
end

-- ---------------------------------------------------------------------
-- foreign: another table in package.loaded["numlu"] (#223)

local function partForeign()
   package.loaded.numlu = {}
   raises("require 'numlu.linalg' with a foreign core",
          function() return require "numlu.linalg" end,
          "numlu.linalg: package.loaded[\"numlu\"] is not the module "
             .. "table of numlu")
   package.loaded.numlu = nil
   local linalg = require "numlu.linalg"
   check(rawequal(package.loaded.numlu.linalg, linalg),
         "after the foreign table is gone")
end

-- ---------------------------------------------------------------------
-- failstep: a failed process-wide step, no retry (#233)

local function partFailstep()
   local text = "numlu: loading failed in the process-wide step (the "
      .. "test step LNL_TEST_FAIL_STEP); it is not retried in this process"
   local first = raises("require 'numlu'",
                        function() return require "numlu" end, text)
   check(package.loaded.numlu == nil, "package.loaded.numlu stays empty")
   local second = raises("require 'numlu' again",
                         function() return require "numlu" end, text)
   check(first == second, "the same error each time")
   raises("require 'numlu.fft'", function() return require "numlu.fft" end,
          text)
   check(package.loaded.numlu == nil and package.loaded["numlu.fft"] == nil,
         "nothing in package.loaded")
   -- the process-wide step comes before lcomplex (#247)
   check(package.loaded.lcomplex == nil, "lcomplex is not loaded")
end

-- ---------------------------------------------------------------------
-- lcomplex: the check of lcomplex at load time (#91, #224, #247)

local function partLcomplex()
   local registry = debug.getregistry()
   local function reset()
      package.loaded.lcomplex = nil
      package.preload.lcomplex = nil
      registry["complex number"] = nil
   end
   -- require "numlu" must fail with the message, leave numlu out of
   -- package.loaded and fail the same way a second time (nothing is
   -- stored)
   local function refused(what, text)
      local first = raises(what, function() return require "numlu" end,
                           "numlu: " .. text)
      check(first:find("^numlu: ") ~= nil, what .. ": no position",
            first)
      check(package.loaded.numlu == nil, what .. ": numlu not loaded")
      local second = raises(what .. " again",
                            function() return require "numlu" end)
      check(second == first, what .. ": the same error again", second)
   end

   -- lcomplex not on the path
   package.cpath = cpathEntry
   refused("without lcomplex", "require \"lcomplex\" failed: module "
              .. "'lcomplex' not found")
   check(package.loaded.lcomplex == nil, "without lcomplex: nothing "
            .. "loaded")
   package.cpath = cpathEntry .. ";" .. defaultCpath

   -- the global require is not a function (luaopen_numlu called
   -- directly)
   local open = package.loadlib(package.searchpath("numlu", cpathEntry),
                                "luaopen_numlu")
   check(type(open) == "function", "package.loadlib finds luaopen_numlu")
   local saved = require
   require = nil -- luacheck: ignore 121
   local ok, msg = pcall(open)
   require = saved -- luacheck: ignore 121
   check(not ok and tostring(msg):find("numlu: require \"lcomplex\" "
                                          .. "failed: the global 'require' "
                                          .. "is not a function", 1, true),
         "require not a function", msg)
   check(package.loaded.numlu == nil, "require not a function: numlu not "
            .. "loaded")

   -- an error of lcomplex that is not a string comes as it is
   local errobj = {}
   package.preload.lcomplex = function() error(errobj) end
   ok, msg = pcall(require, "numlu")
   check(not ok and rawequal(msg, errobj), "an error object of lcomplex "
            .. "comes as it is", msg)
   reset()

   -- a module "lcomplex" that registers no metatable
   package.preload.lcomplex = function() return {} end
   refused("no metatable", "lcomplex check failed: no metatable "
              .. "\"complex number\" in the registry")
   reset()

   -- a metatable without cmplx
   package.preload.lcomplex = function()
      local mt = {new = print, real = print, imag = print}
      registry["complex number"] = mt
      return mt
   end
   refused("no cmplx", "lcomplex check failed: no function 'cmplx' in "
              .. "the metatable \"complex number\"")
   reset()

   -- new() that returns a number
   package.preload.lcomplex = function()
      local mt = {real = print, imag = print, cmplx = print}
      mt.new = function(re) return re end
      registry["complex number"] = mt
      return mt
   end
   refused("new gives a number", "lcomplex check failed: new(1.5, -0.25) "
              .. "did not return a value with the metatable")
   reset()

   -- new() that returns a foreign userdata of 16 bytes (a file handle,
   -- luaL_Stream) with the metatable
   package.preload.lcomplex = function()
      local mt = {real = print, imag = print, cmplx = print}
      mt.new = function()
         local f = assert(io.open(arg[0], "r"))
         f:close()
         debug.setmetatable(f, mt)
         return f
      end
      registry["complex number"] = mt
      return mt
   end
   refused("a foreign userdata", "lcomplex check failed: the parts of "
              .. "new(1.5, -0.25) are not where numlu expects them")
   reset()

   -- the real lcomplex, but it reads another part of numlu's value
   local lcomplex = require "lcomplex"
   local real, imag = lcomplex.real, lcomplex.imag
   lcomplex.real = function(v) return real(v) + 1 end
   refused("another real part", "lcomplex check failed: lcomplex reads "
              .. "another real part")
   lcomplex.real = function() return "x" end
   refused("a real part that is not a number", "lcomplex check failed: "
              .. "lcomplex reads another real part")
   lcomplex.real = real
   lcomplex.imag = function(v) return 2 * imag(v) end
   refused("another imaginary part", "lcomplex check failed: lcomplex "
              .. "reads another imaginary part")
   lcomplex.imag = imag

   -- then require "numlu" works in the same state
   local numlu = require "numlu"
   check(type(numlu) == "table" and rawequal(numlu.complex, lcomplex),
         "require 'numlu' after the failures")
   check(rawequal(require "numlu.fft", numlu.fft), "a submodule after the "
            .. "failures")
end

-- ---------------------------------------------------------------------
-- lanes: the module in lanes (design section 6)

local function partLanes()
   package.path = defaultPath
   package.cpath = cpathEntry .. ";" .. defaultCpath
   local okLanes, lanes = pcall(require, "lanes")
   if not okLanes then
      print("test_module lanes: skipped, lanes is not installed next to "
               .. "the interpreter: " .. tostring(lanes))
      os.exit(77)
   end
   lanes = lanes.configure()
   local numlu = lanes.require "numlu"
   check(type(numlu) == "table", "lanes.require 'numlu'")
   local isarray, backend = numlu.isarray, numlu._BACKEND
   -- 16 lanes that load numlu at the same time, each with numlu's
   -- functions as upvalues and the strict table in the lane
   local gen = lanes.gen("*", {required = {"numlu"}}, function(i)
      local nl = require "numlu"
      local ok, msg = pcall(function() return nl.zeross end)
      return i, isarray(nl), nl._BACKEND, nl.nan ~= nl.nan,
         rawequal(nl.linalg, require "numlu.linalg"), ok,
         tostring(msg):match("numlu%.zeross does not exist") ~= nil
   end)
   local handles = {}
   for i = 1, 16 do
      handles[i] = gen(i)
   end
   for i = 1, 16 do
      -- lanes 4: join returns true and the results of the lane
      local r = table.pack(handles[i]:join())
      local got = {}
      for k = 1, r.n do
         got[k] = tostring(r[k])
      end
      check(r[1] == true and r[2] == i and r[3] == false
               and r[4] == backend and r[5] == true and r[6] == true
               and r[7] == false and r[8] == true, "lane " .. i,
            table.concat(got, " "))
   end
   -- a function of the core through a Linda
   local linda = lanes.linda()
   linda:send("f", isarray)
   local _, f = linda:receive(1, "f")
   check(rawequal(f, isarray), "numlu.isarray through a Linda")

   -- lcomplex values to and from a lane with only the name numlu (#224,
   -- #247): an argument, numlu.complex in the lane, a value made in the
   -- lane, and a Linda
   local cmplx = numlu.complex.cmplx
   local function bits(v)
      return string.pack("<dd", v:real(), v:imag())
   end
   local zin = cmplx(-0.0, math.huge)
   local cgen = lanes.gen("*", {required = {"numlu"}}, function(v, l)
      local nl = require "numlu"
      local c = nl.complex
      l:send("z", c.cmplx(0.5, -2.0))
      return rawequal(c, require "lcomplex"), getmetatable(v) == c,
         v:real(), v:imag(), c.cmplx(math.huge, -0.0)
   end)
   local h = cgen(zin, linda)
   local r = table.pack(h:join())
   check(r[1] == true and r[2] == true and r[3] == true,
         "a lane with an lcomplex argument", tostring(r[2]))
   check(r[4] ~= nil and string.pack("<dd", r[4], r[5]) == bits(zin),
         "the lane reads the parts of the argument")
   check(getmetatable(r[6]) == numlu.complex
            and bits(r[6]) == bits(cmplx(math.huge, -0.0)),
         "an lcomplex value returned by the lane")
   local _, zl = linda:receive(1, "z")
   check(getmetatable(zl) == numlu.complex
            and bits(zl) == bits(cmplx(0.5, -2.0)),
         "an lcomplex value from the lane through a Linda")
   linda:send("w", zin)
   local _, zw = linda:receive(1, "w")
   check(getmetatable(zw) == numlu.complex and bits(zw) == bits(zin),
         "an lcomplex value through a Linda")
end

local parts = {
   main = partMain, subfirst = partSubfirst, foreign = partForeign,
   failstep = partFailstep, lcomplex = partLcomplex, lanes = partLanes,
}
if not parts[part] then
   io.stderr:write("test_module.lua: unknown part '" .. part .. "'\n")
   os.exit(2)
end
parts[part]()
finish()
