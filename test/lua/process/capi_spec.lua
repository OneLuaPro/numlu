-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- capi_spec.lua - the entries of the public C API (task capi-base, design
-- section 4, catalog section 18, #266) through the foreign C module
-- capimod (test/lua/capimod.c): the import and its version check,
-- testArray, checkArray, info and create, and finalizers that release an
-- argument while create runs; fromForeign and lowMemory only in short,
-- their contract is tested in capi_foreign_spec.lua, that of the handles in
-- capi_retain_spec.lua. Runs against the test copy of the module
-- (src/binding/hooks/) for numlu.__testfailalloc and numlu.__testrefs.

require "nlspec"

local suffix = package.config:sub(1, 1) == "\\" and "\\?.dll" or "/?.so"
package.cpath = os.getenv "NUMLU_TEST_CAPI" .. suffix .. ";"
   .. package.cpath

local numlu = require "numlu"
local capi = require "capimod"

local registry = debug.getregistry()
local key = "numlu.capi.0"
local free = rawget(numlu, "__array_mt").free

local OK, EINVAL = 0, 1
-- the codes of numlu.h in their order
local dtypes = {"bool", "int8", "uint8", "int16", "uint16", "int32",
                "uint32", "int64", "float32", "float64", "complex64",
                "complex128"}
local sizes = {1, 1, 1, 2, 2, 4, 4, 8, 4, 8, 8, 16}

local function errorOf(f, ...)
   local ok, msg = pcall(f, ...)
   assert.is_false(ok, "expected an error")
   assert.is_string(msg)
   return msg
end

local function raises(text, f, ...)
   assert.matches(text, errorOf(f, ...), 1, true)
end

-- Garbage whose finalizer calls fn, made in a coroutine that ends, so
-- that no register keeps it alive
local function garbage(fn)
   coroutine.wrap(function() setmetatable({}, {__gc = fn}) end)()
end

local base, old, mode
before_each(function()
   mode = collectgarbage("incremental")
   collectgarbage()
   collectgarbage()
   base = numlu.memstats().live_buffers
   old = numlu.gcoptions()
end)
after_each(function()
   numlu.__testfailalloc(0)
   numlu.gcoptions(old)
   collectgarbage(mode)
   collectgarbage()
   collectgarbage()
   assert.equals(base, numlu.memstats().live_buffers)
end)

describe("numlu_import", function()
   it("finds the table of version 0.3 in the registry", function()
      assert.equals("userdata", type(registry[key]))
      local major, minor, size, here = capi.version()
      assert.same({0, 3}, {major, minor})
      assert.equals(here, size)
      -- three numbers and nine entries
      assert.equals(16 + 9 * 8, size)
      capi.import()
   end)

   it("gives the same table after a second luaopen_numlu", function()
      local before, loaded = registry[key], package.loaded.numlu
      package.loaded.numlu = nil
      require "numlu"
      package.loaded.numlu = loaded
      assert.equals(before, registry[key])
      capi.import()
   end)

   it("loads numlu if the registry has no table", function()
      local real, loaded = registry[key], package.loaded.numlu
      registry[key], package.loaded.numlu = nil, nil
      capi.import()                             -- checks the stack too
      assert.equals(real, registry[key])
      assert.is_table(package.loaded.numlu)
      package.loaded.numlu = loaded
   end)

   -- numlu_import with another table under the key
   local function with(t)
      local real = registry[key]
      registry[key] = t
      local ok, msg = pcall(capi.import)
      registry[key] = real
      assert.is_false(ok)
      return msg
   end

   local function needs(have)
      return "this module needs version 0.3 of numlu's C API, the loaded "
         .. "numlu has " .. have .. "; rebuild the module with the numlu.h "
         .. "of that numlu"
   end

   it("refuses another version or a shorter table", function()
      assert.matches(needs "0.4", with(capi.fake(0, 4, 0)), 1, true)
      assert.matches(needs "0.4", with(capi.fake(0, 4, 8)), 1, true)
      assert.matches(needs "0.2", with(capi.fake(0, 2, -24)), 1, true)
      assert.matches(needs "1.3", with(capi.fake(1, 3, 0)), 1, true)
      assert.matches(needs "0.3", with(capi.fake(0, 3, -8)), 1, true)
      -- the right version is found, only the table is not the real one
      assert.matches("capimod: another table", with(capi.fake(0, 3, 0)), 1,
                     true)
      assert.matches("capimod: another table", with(capi.fake(0, 3, 8)), 1,
                     true)
   end)

   it("says so if the loaded numlu has no table", function()
      assert.matches("the loaded numlu has no C API of major version 0; "
                        .. "rebuild this module", with(nil), 1, true)
   end)

   it("passes on the error of require", function()
      local real, req = registry[key], require
      registry[key] = nil
      _G.require = function(name) error("no " .. name, 0) end
      local ok, msg = pcall(capi.import)
      _G.require = req
      registry[key] = real
      assert.same({false, "no numlu"}, {ok, msg})
   end)
end)

describe("testArray and checkArray", function()
   it("know the arrays, views and released arrays", function()
      local A = numlu.ones(2, 3)
      local V = A(1, ":")
      for _, x in ipairs{A, V} do
         assert.equals(1, capi.test(x))
         assert.equals(0, select("#", capi.check(x)))
      end
      V:free()
      A:free()
      assert.equals(1, capi.test(A))
      capi.check(A)
   end)

   it("refuse everything else", function()
      local other = setmetatable({}, rawget(numlu, "__array_mt"))
      for _, x in ipairs{1, "x", true, {}, other, print, numlu,
                         numlu.complex.cmplx(1, 2), io.stdout} do
         assert.equals(0, capi.test(x))
         raises("bad argument #1 to", capi.check, x)
         raises("numlu.array expected, got ", capi.check, x)
      end
      assert.equals(0, capi.test(nil))
      assert.equals(0, capi.test())
      raises("numlu.array expected, got no value", capi.check)
      raises("got a plain table; use numlu.array{...}", capi.check, {1})
      raises("got complex number", capi.check, numlu.complex.cmplx(1, 2))
   end)

   it("take an upvalue and work in a coroutine", function()
      local A = numlu.ones(3)
      local f, g = capi.upvalue(A), capi.upvalue(3)
      assert.same({1, OK}, {f()})
      assert.same({0, EINVAL}, {g()})
      A:free()
      assert.same({1, EINVAL}, {f()})
      assert.equals(1, coroutine.wrap(capi.test)(A))
   end)
end)

describe("info", function()
   it("describes an array of every dtype", function()
      for k, name in ipairs(dtypes) do
         local e = sizes[k]
         local A = numlu.zeros(2, 3, 4, {dtype = name})
         local code, t, changed = capi.info(A)
         assert.equals(OK, code)
         assert.same({size = 48, dtype = k - 1, ndim = 3, flags = 0,
                      align = 0, shape = {2, 3, 4},
                      strides = {e, 2 * e, 6 * e}}, t, name)
         assert.is_true(changed <= 48)
         A:free()
      end
   end)

   it("describes views: strides, the first element, read-only", function()
      local A = numlu.seq(1, 24):reshape(4, 6)
      for _, V in ipairs{A:transpose(), A({1, 4, 2}, ":"), A(2, ":"),
                         A:flip(2), A({3, 1, -1}, {2, 5, 3}),
                         A:expand(2), A({2, 1}, ":")} do
         local code, t = capi.info(V)
         assert.equals(OK, code)
         assert.same(V.shape, t.shape)
         assert.equals(0, t.flags)
         if V.ndim == 2 then
            for i = 1, V.shape[1] do
               for j = 1, V.shape[2] do
                  assert.equals(V(i, j), capi.get(V, i, j))
               end
            end
         end
      end
      assert.same({32, 8}, select(2, capi.info(A:transpose())).strides)
      assert.same({8, -32}, select(2, capi.info(A:flip(2))).strides)
      assert.equals(1, select(2, capi.info(A:readonly())).flags)
      assert.equals(24.0, capi.get(A:flip(1):flip(2), 1, 1))
   end)

   it("describes arrays without elements and with 32 axes", function()
      local code, t = capi.info(numlu.zeros(3, 0, 2))
      assert.equals(OK, code)
      assert.same({3, 0, 2}, t.shape)
      local shape = {}
      for k = 1, 32 do shape[k] = 1 end
      shape[32] = 2
      code, t = capi.info(numlu.zeros(shape))
      assert.same({OK, 32}, {code, t.ndim})
      assert.same(shape, t.shape)
   end)

   it("takes a negative index", function()
      local code, t = capi.info(numlu.ones(5), nil, true)
      assert.equals(OK, code)
      assert.same({5}, t.shape)
   end)

   it("fills at most the bytes the module asked for", function()
      local A = numlu.ones(3)
      -- a module with a longer numlu_Info gets the known fields
      local code, t, changed = capi.info(A, 96)
      assert.same({OK, 96, {3}}, {code, t.size, t.shape})
      assert.is_true(changed <= 48)
      -- without the padding at the end
      code, t, changed = capi.info(A, 44)
      assert.same({OK, 44, 0}, {code, t.size, t.flags})
      assert.is_true(changed <= 44)
      -- shorter than the first version: nothing is written
      for _, size in ipairs{0, 8, 43} do
         assert.same({EINVAL, false, 8}, {capi.info(A, size)})
      end
   end)

   it("returns NUMLU_EINVAL with cleared fields for a released array and "
         .. "for no array", function()
      local A = numlu.ones(3)
      A:free()
      for _, x in ipairs{A, 1, {}, "x", io.stdout} do
         local code, cleared = capi.info(x)
         assert.same({EINVAL, true}, {code, cleared})
      end
   end)
end)

describe("create", function()
   it("makes arrays of every dtype that Lua reads in column order",
      function()
         for k, name in ipairs(dtypes) do
            local A = capi.create(k - 1, 2, 3)
            assert.is_true(numlu.isarray(A))
            assert.equals(name, A.dtype)
            assert.same({2, 3}, A.shape)
            assert.is_true(A:isfortran())
            for i = 1, 6 do
               local v = A[i]
               if name == "bool" then
                  assert.equals(i % 3 ~= 0, v)
               elseif name:match "complex" then
                  assert.same({i, -i}, {v:real(), v:imag()})
                  assert.same({i, -i}, {capi.get(A, (i - 1) % 2 + 1,
                                                 (i + 1) // 2)})
               else
                  assert.equals(i, v)
               end
            end
            A[6] = A[1]                         -- writable
            A:free()
         end
      end)

   it("allows lengths 0 and 1 and 32 axes", function()
      assert.same({0}, capi.create(9, 0).shape)
      assert.same({2, 0, 3}, capi.create(9, 2, 0, 3).shape)
      local shape = {}
      for k = 1, 32 do shape[k] = 1 end
      assert.equals(32, capi.create(9, table.unpack(shape)).ndim)
   end)

   it("charges the array to the state like numlu's own", function()
      collectgarbage()
      local s0 = numlu.memstats().since_gc
      local A = capi.create(9, 1000)
      assert.equals(8000 + 128, numlu.memstats().since_gc - s0)
      A:free()
   end)

   it("refuses invalid arguments", function()
      local pos = "^[^\n]-capi_spec%.lua:%d+: "
      local function refuses(text, ...)
         local args = table.pack(...)
         local msg = errorOf(function()
            local r = capi.raw(table.unpack(args, 1, args.n))
            return r
         end)
         local p = assert(msg:match(pos), msg)
         assert.equals("numlu_CAPI.create: " .. text, msg:sub(#p + 1))
      end
      refuses("12 is no dtype code", 12, 1, 3)
      refuses("-1 is no dtype code", -1, 1, 3)
      refuses("ndim is 0, an array has 1 to 32 axes", 9, 0, 3)
      refuses("ndim is -1, an array has 1 to 32 axes", 9, -1, 3)
      refuses("ndim is 33, an array has 1 to 32 axes", 9, 33, 3)
      refuses("shape is NULL", 9, 1)
      refuses("the length of axis 2 is -3", 9, 2, 1, -3)
      refuses("the length of axis 1 is " .. math.mininteger, 9, 1,
              math.mininteger)
      refuses("shape 4611686018427387904x4 of float64 needs more than "
                 .. "2^63 - 1 bytes", 9, 2, 1 << 62, 4)
   end)

   it("makes any number of arrays in one call", function()
      assert.equals(5000, capi.many(5000))
   end)

   it("takes the shape of an info, also if the array is released "
         .. "meanwhile", function()
      numlu.gcoptions{threshold = 0, factor = 0}
      local A = numlu.zeros(3, 4)
      garbage(function() A:free() end)
      local B = capi.like(A)
      assert.equals("numlu.array (released)", tostring(A))
      assert.same({3, 4}, B.shape)
      assert.equals(1.0, B[12])
   end)

   it("collects and tries again when an allocation fails", function()
      local ran = false
      garbage(function() ran = true end)
      numlu.__testfailalloc(1)
      local A = capi.create(9, 10)
      assert.is_true(ran)
      assert.equals(10.0, A[10])
   end)

   it("raises 'not enough memory' if the second try fails too", function()
      garbage(function() numlu.__testfailalloc(1) end)
      numlu.__testfailalloc(1)
      raises("numlu_CAPI.create: not enough memory for an array of shape "
                .. "10 of float64", function()
                local r = capi.create(9, 10)
                return r
      end)
   end)
end)

describe("fromForeign and lowMemory", function()
   it("leave the stack as numlu.h says", function()
      local A = capi.foreign(5)
      assert.same({1.0, 2.0, 3.0, 4.0, 5.0}, A:totable())
      local B = capi.foreign(1, "another argument", {})
      assert.equals(1.0, B[1])
      assert.equals(1, capi.lowmem())
      assert.equals(1, capi.lowmem())
      assert.is_true(A:free())
   end)
end)

describe("the safe order", function()
   it("computes with the array while nothing releases it", function()
      local x = numlu.seq(1, 100)
      assert.equals(5050.0, capi.safe(x))
      assert.equals(2550.0, capi.safe(x{2, 100, 2}))
      assert.equals(5050.0, capi.warned(x))
      collectgarbage()                          -- the view above
      assert.equals(1, numlu.__testrefs(x))
   end)

   for _, m in ipairs{"incremental", "generational"} do
      it("notices an array that the collection of create released, "
            .. m, function()
         collectgarbage(m)
         numlu.gcoptions{threshold = 0, factor = 0}
         for _ = 1, 50 do
            local A = numlu.ones(100)
            garbage(function() A:free() end)
            assert.is_nil(capi.safe(A))
         end
      end)
   end

   -- Lua's own collector steps instead of numlu's threshold GC: every try
   -- leaves garbage whose finalizers release the array in use
   it("notices it also in a step of Lua's collector", function()
      local current
      local function trap()
         setmetatable({}, {__gc = function()
            if current then free(current) end
         end})
      end
      numlu.gcoptions{threshold = 1 << 40, cap = 1 << 40}
      local params = {}
      for name, v in pairs{pause = 0, stepmul = 100, stepsize = 1024} do
         params[name] = collectgarbage("param", name, v)
      end
      collectgarbage()            -- makes the parameters take effect
      finally(function()
         current = nil
         for name, v in pairs(params) do
            collectgarbage("param", name, v)
         end
      end)
      local inside, tries = 0, 0
      while inside < 20 and tries < 200000 do
         tries = tries + 1
         local A = numlu.ones(100)
         for _ = 1, 5 do trap() end
         for _ = 1, math.random(0, 30) do local _ = {} end
         current = A                    -- from here on only capi.safe
         local s = capi.safe(A)         -- allocates
         current = nil
         if s == nil then
            inside = inside + 1
         else
            assert.equals(100.0, s)
         end
         free(A)
      end
      assert.equals(20, inside)
   end)
end)
