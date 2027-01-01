-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- module_spec.lua - the module table of numlu: fields, constants,
-- isarray, submodules, numlu.complex, the strict tables and their hints
-- (tasks bind-module and bind-lcomplex; design sections 2, 4, 6 and 8,
-- #223, #246, #247; as a busted spec since test-lua, #249). Runs in the
-- main suite, against the built and against the installed module (#248).

local nlspec = require "nlspec"
local numlu = require "numlu"

-- f() must raise an error; returns its message
local function errorOf(f)
   local ok, msg = pcall(f)
   assert.is_false(ok, "expected an error")
   return tostring(msg)
end

-- f() must raise an error whose message contains every plain text given
local function raises(f, ...)
   local msg = errorOf(f)
   for _, text in ipairs({...}) do
      assert.matches(text, msg, 1, true)
   end
   return msg
end

local function noHint(msg)
   assert.is_nil(msg:find("did you mean", 1, true), msg)
end

local subNames = {"linalg", "blas", "lapack", "fft", "random", "stats",
                  "io", "signal"}

describe("require 'numlu'", function()
   it("returns the module table from the directory under test", function()
      assert.is_table(numlu)
      -- the module that require found is the one under test (#248)
      assert.equals(nlspec.moduleFile,
                    package.searchpath("numlu", package.cpath))
      assert.equals(numlu, package.loaded.numlu)
      assert.equals(numlu, require "numlu")
   end)

   it("has _VERSION and _BACKEND (#219, #246)", function()
      assert.equals(nlspec.version, numlu._VERSION)
      assert.matches("^numlu %d+%.%d+%.%d+$", numlu._VERSION)
      assert.equals(nlspec.backend, numlu._BACKEND)
      assert.matches("^MKL %d+%.%d+$", numlu._BACKEND)
   end)

   it("has numlu.nan, a positive quiet NaN (#159)", function()
      local nan = numlu.nan
      assert.equals("float", math.type(nan))
      assert.is_true(nan ~= nan)
      assert.equals(string.pack("<I8", 0x7FF8000000000000),
                    string.pack("<d", nan))
   end)

   it("has numlu.features, a plain table of Booleans (#99, #103)",
      function()
         local features = numlu.features
         assert.is_table(features)
         assert.is_nil(getmetatable(features))
         assert.is_false(features.hdf5)
         assert.is_nil(features.hdf)
         local n = 0
         for k, v in pairs(features) do
            n = n + 1
            assert.is_string(k)
            assert.is_boolean(v)
         end
         assert.equals(1, n)
         -- the plain table stays plain
         features.extra = true
         assert.is_true(features.extra)
         features.extra = nil
      end)

   it("reaches the metatable of the arrays (section 6)", function()
      local mt = rawget(numlu, "__array_mt")
      assert.is_table(mt)
      assert.equals("numlu.array", mt.__name)
      assert.equals(debug.getregistry()["numlu.array"], mt)
   end)

   it("has the fields of the design and no other", function()
      local fields = {}
      for k in pairs(numlu) do
         fields[#fields + 1] = tostring(k)
      end
      table.sort(fields)
      assert.equals("_BACKEND _VERSION __array_mt abs acos acosh add "
                       .. "adjoint all allclose angle any argsort array asin "
                       .. "asinh astype atan atan2 atanh blas ceil clip "
                       .. "complex concat config conj copy cos cosh count "
                       .. "cumprod "
                       .. "cumsum diag diagonal diff div eq equal erf erfc "
                       .. "exp expand eye features fft flip floor floordiv "
                       .. "full gcoptions ge gt hypot imag io isarray isclose "
                       .. "iscontiguous isfinite isfortran isinf isnan lapack "
                       .. "le linalg linspace log log10 log2 logical_and "
                       .. "logical_not logical_or logical_xor lt max maximum "
                       .. "maxloc mean memstats min minimum minloc mod mul "
                       .. "nan ne neg nonzero ones pack permute pow "
                       .. "printoptions prod put random ravel readonly real "
                       .. "reshape rint round "
                       .. "searchsorted seq sign signal sin sinh sort split "
                       .. "sqrt squeeze stack stats std sub sum take tan tanh "
                       .. "totable transpose tril triu trunc unique var where "
                       .. "zeros",
                    table.concat(fields, " "))
   end)
end)

describe("numlu.isarray (#143)", function()
   local isarray = numlu.isarray
   local mt = rawget(numlu, "__array_mt")

   it("is false for everything but an array and never raises", function()
      assert.is_function(isarray)
      local others = {false, true, 0, 1.5, "", "numlu.array", {}, mt,
                      numlu, print, io.stdout, coroutine.create(print)}
      for i, v in ipairs(others) do
         local ok, r = pcall(isarray, v)
         assert.is_true(ok, "value " .. i)
         assert.is_false(r, "value " .. i)
      end
      assert.is_false(isarray())
      assert.is_false(isarray(nil))
   end)

   it("is true for an array, a view and a released array", function()
      local A = numlu.zeros(2, 3)
      assert.is_true(isarray(A))
      assert.equals(1, select("#", isarray(A)))
      assert.is_true(isarray(numlu.diag(numlu.ones(2))))
      assert.is_true(isarray(numlu.array{}))
      -- released by its finalizer, called by hand
      mt.__gc(A)
      assert.is_true(isarray(A))
   end)

   it("is false for a userdata that only carries the metatable", function()
      local source = debug.getinfo(1, "S").source:sub(2)
      local f = assert(io.open(source, "r"))
      f:close()
      debug.setmetatable(f, mt)
      assert.is_false(isarray(f))
   end)
end)

describe("the submodules (#58, #223)", function()
   it("are tables in numlu and in package.loaded", function()
      for _, s in ipairs(subNames) do
         local t = rawget(numlu, s)
         assert.is_table(t, s)
         assert.equals(t, package.loaded["numlu." .. s])
         assert.equals(t, require("numlu." .. s))
      end
   end)
end)

describe("numlu.complex (#224, #247)", function()
   local lcomplex = numlu.complex

   it("is the module of lcomplex", function()
      assert.is_table(lcomplex)
      assert.equals(package.loaded.lcomplex, lcomplex)
      assert.equals(lcomplex, require "lcomplex")
      assert.equals(debug.getregistry()["complex number"], lcomplex)
      -- lcomplex's own table, not a strict one
      assert.is_nil(getmetatable(lcomplex))
      assert.is_nil(lcomplex.zzz)
   end)

   it("makes lcomplex values", function()
      local z = lcomplex.cmplx(1.5, -0.0)
      assert.equals(lcomplex, getmetatable(z))
      assert.equals(1.5, z:real())
      assert.equals(string.pack("<d", -0.0), string.pack("<d", z:imag()))
   end)
end)

describe("the strict module tables (section 8, #25, #97, #159, #246)",
         function()
   it("refuse a missing field with the position of the reader", function()
      raises(function() return numlu.xyz end,
             "module_spec.lua:", "numlu.xyz does not exist")
      -- the position is that of the code that reads
      local msg = errorOf(function()
            return assert(load("return numlu.zzzz", "=chunk", "t",
                               {numlu = numlu}))()
      end)
      assert.matches("^chunk:1: numlu%.zzzz does not exist", msg)
   end)

   it("propose close names", function()
      noHint(raises(function() return numlu.qqqqq end))
      raises(function() return numlu.isaray end,
             "numlu.isaray does not exist; did you mean numlu.isarray?")
      raises(function() return numlu.featurs end,
             "; did you mean numlu.features?")
      raises(function() return numlu.linalgg end,
             "; did you mean numlu.linalg?")
      raises(function() return numlu.ffft end,
             "; did you mean numlu.fft?")
      raises(function() return numlu.nam end,
             "; did you mean numlu.nan?")
      -- a swap of two neighbours counts 1 (nna -> nan)
      raises(function() return numlu.nna end,
             "; did you mean numlu.nan?")
      raises(function() return numlu.lapalg end,
             "; did you mean numlu.lapack or numlu.linalg?")
      raises(function() return numlu._VERISON end,
             "; did you mean numlu._VERSION?")
      raises(function() return numlu.complx end,
             "numlu.complx does not exist; did you mean numlu.complex?")
      -- NumPy's older names of the inverse functions need no fixed hint
      raises(function() return numlu.arcsin end, "; did you mean numlu.asin?")
      raises(function() return numlu.arctan2 end,
             "; did you mean numlu.atan2?")
      raises(function() return numlu.arccosh end,
             "; did you mean numlu.acosh?")
   end)

   it("never propose internal names or names of two bytes", function()
      noHint(raises(function() return numlu.__array_m end))
      noHint(raises(function() return numlu.ia end,
                    "numlu.ia does not exist"))
   end)

   it("propose names of the other tables", function()
      raises(function() return numlu.random.isarray end,
             "numlu.random.isarray does not exist; did you mean "
                .. "numlu.isarray?")
      raises(function() return numlu.linalg.fft end,
             "numlu.linalg.fft does not exist; did you mean numlu.fft?")
      raises(function() return numlu.io.signnal end,
             "numlu.io.signnal does not exist; did you mean numlu.signal?")
      raises(function() return numlu.linalg.zz end,
             "numlu.linalg.zz does not exist")
      -- the names of lcomplex are never proposed (#247): not
      -- numlu.complex.proj
      raises(function() return numlu.linalg.proj end,
             "numlu.linalg.proj does not exist; did you mean numlu.prod?")
      noHint(raises(function() return numlu.linalg.tostring end,
                    "numlu.linalg.tostring does not exist"))
   end)

   it("give the fixed hints on NumPy names and numlu.testing", function()
      local hints = {
         {"arange", "use numlu.seq (stop is inclusive)"},
         {"argmax", "use numlu.maxloc"},
         {"concatenate", "use numlu.concat"},
         {"frombuffer", "use numlu.io.frombytes"},
         {"matrix_rank", "use numlu.linalg.rank"},
         {"set_printoptions", "use numlu.printoptions"},
         {"trapezoid", "use numlu.trapz"},
         {"testing", "use require \"numlu.testing\""},
      }
      for _, h in ipairs(hints) do
         raises(function() return numlu[h[1]] end,
                "numlu." .. h[1] .. " does not exist; " .. h[2])
      end
      raises(function() return numlu.linalg.matrix_rank end,
             "numlu.linalg.matrix_rank does not exist; use "
                .. "numlu.linalg.rank")
      local msg = raises(function() return numlu.linalg.testing end,
                         "numlu.linalg.testing does not exist")
      assert.is_nil(msg:find("require", 1, true), msg)
   end)

   it("refuse keys that are not strings", function()
      raises(function() return numlu[1] end,
             "numlu has no field with a key of type number")
      raises(function() return numlu.fft[true] end,
             "numlu.fft has no field with a key of type boolean")
   end)

   it("take no new fields, but an existing one can be replaced",
      function()
         raises(function() numlu.foo = 1 end, "module_spec.lua:",
                "cannot add the field numlu.foo; the module tables of "
                   .. "numlu take no new fields")
         assert.is_nil(rawget(numlu, "foo"))
         raises(function() numlu.stats.foo = 1 end,
                "cannot add the field numlu.stats.foo")
         raises(function() numlu[1] = 1 end,
                "cannot add a key of type number to numlu")
         -- Lua cannot prevent it without a proxy, which lanes could not
         -- walk
         local saved = numlu.nan
         numlu.nan = 0
         assert.equals(0, numlu.nan)
         numlu.nan = saved
      end)
end)
