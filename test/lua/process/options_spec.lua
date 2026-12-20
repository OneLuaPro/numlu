-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- options_spec.lua - the helpers of the binding for options tables, dtype
-- names, axis numbers and usage errors (task bind-options, design
-- sections 8, 11 and 13, #216, #217, #222, #251; G81). No function of
-- numlu takes an option yet, so the spec calls the helpers through the
-- test module optmod (test/lua/optmod.c), which is built from the same
-- sources as numlu and lies next to it in the build tree only; CTest
-- runs it on its own (test/lua/CMakeLists.txt).

require "nlspec"
local numlu = require "numlu"
local optmod = require "optmod"

-- f() must raise an error; returns its message
local function errorOf(f)
   local ok, msg = pcall(f)
   assert.is_false(ok, "expected an error")
   assert.is_string(msg)
   return msg
end

-- the position that lnl_error puts in front: this file and a line
local here = "options_spec%.lua:%d+: "

-- f() must raise exactly "<position>numlu.<name>: <text>"
local function usage(text, f)
   local msg = errorOf(f)
   local pos = msg:match("^.-" .. here)
   assert.is_not_nil(pos, msg)
   assert.equals(text, msg:sub(#pos + 1))
   return msg
end

-- f() must raise Lua's "bad argument" form with the text
local function argError(text, f)
   local msg = errorOf(f)
   assert.matches(here .. "bad argument #%d to '%w+' %(", msg)
   assert.matches("(" .. text .. ")", msg, 1, true)
   return msg
end

local plain = "expected an array or an options table, got a plain table; "
   .. "use numlu.array{...}"

local cmplx = numlu.complex.cmplx

describe("options tables", function()
   it("tells an options table from other values", function()
      assert.is_true(optmod.isOptions({}))
      assert.is_true(optmod.isOptions({dtype = "float64", out = 1}))
      assert.is_true(optmod.isOptions(setmetatable({}, {__index = {1}})))
      assert.is_false(optmod.isOptions({1}))
      assert.is_false(optmod.isOptions({3, 4}))
      assert.is_false(optmod.isOptions({dtype = "int64", 3}))
      assert.is_false(optmod.isOptions({[2.5] = true}))
      assert.is_false(optmod.isOptions({[true] = 1}))
      assert.is_false(optmod.isOptions({[{}] = 1, a = 1}))
      assert.is_false(optmod.isOptions(nil))
      assert.is_false(optmod.isOptions("dtype"))
      assert.is_false(optmod.isOptions(3))
      assert.is_false(optmod.isOptions(optmod.fakeArray()))
   end)

   it("takes an absent, nil and empty options table", function()
      local n, r = optmod.check("zeros")
      assert.equals(0, n)
      assert.same({}, r)
      n, r = optmod.check("zeros", nil)
      assert.equals(0, n)
      assert.same({}, r)
      n, r = optmod.check("all", {})
      assert.equals(0, n)
      assert.same({}, r)
      n, r = optmod.check("none", {})
      assert.equals(0, n)
      assert.same({}, r)
   end)

   it("refuses a value that is not a table", function()
      argError("options table expected, got number", function()
         optmod.check("zeros", 3)
      end)
      argError("options table expected, got string", function()
         optmod.check("zeros", "float64")
      end)
      argError("options table expected, got boolean", function()
         optmod.check("zeros", false)
      end)
      argError("options table expected, got numlu.array", function()
         optmod.check("zeros", optmod.fakeArray())
      end)
      argError("options table expected, got complex number", function()
         optmod.check("zeros", cmplx(1, 2))
      end)
   end)

   it("refuses a plain table with a hint to numlu.array", function()
      for _, t in ipairs({{1}, {1, 2, 3}, {{1, 2}, {3, 4}}, {[2.5] = 1},
                          {[-1] = 1}, {[0] = "dtype"}, {[math.huge] = 1},
                          {dtype = "float64", 3},
                          {1, dtyp = "x", [true] = 1, [{}] = 2}}) do
         local msg = argError(plain, function() optmod.check("zeros", t) end)
         assert.matches("bad argument #2 to 'check'", msg, 1, true)
      end
   end)

   it("counts self for a method", function()
      local obj = {method = optmod.method}
      local msg = argError(plain, function() obj:method({1}) end)
      assert.matches("bad argument #1 to 'method'", msg, 1, true)
      local n, r = obj:method({dtype = "int64"})
      assert.equals(1, n)
      assert.equals(7, r.dtype.value)
   end)

   it("puts a number key before every other error", function()
      -- many tables, so that lua_next meets the number key at every place
      for k = 1, 50 do
         local t = {[true] = 1, dtyp = 2}
         for j = 1, k do t["x" .. j] = j end
         t[k] = "n"
         argError(plain, function() optmod.check("zeros", t) end)
      end
   end)

   it("refuses a key that is neither a string nor a number", function()
      for _, key in ipairs({true, false, {}, print, optmod.fakeArray(),
                            cmplx(0, 1)}) do
         local t = {dtyp = 1, [key] = 1}
         local msg = argError("expected an array or an options table, got "
                                 .. "a table with a key of type "
                                 .. type(key),
                              function() optmod.check("zeros", t) end)
         assert.is_nil(msg:find("plain", 1, true))
      end
   end)

   it("lists the allowed options for an unknown name", function()
      usage("numlu.zeros: unknown option 'dtyp' (allowed: dtype)", function()
         optmod.check("zeros", {dtyp = "float32"}, "numlu.zeros")
      end)
      usage("numlu.test: unknown option 'x' (allowed: b, i, n, s, e, d, a, "
               .. "t, c, z, r, ia, in, st)", function()
         optmod.check("all", {x = 1})
      end)
      usage("numlu.test: unknown option 'dtype' (this function takes no "
               .. "options)", function()
         optmod.check("none", {dtype = "float64"})
      end)
      -- names are compared whole and with case; control bytes and long
      -- names are shown escaped and cut
      for _, c in ipairs({{"Dtype"}, {"dtype "}, {"dtypes"}, {"dtyp"}, {""},
                          {"dtype\0", "dtype\\0"}, {"\27[2J", "\\27[2J"},
                          {string.rep("x", 65),
                           string.rep("x", 64) .. "..."}}) do
         usage("numlu.test: unknown option '" .. (c[2] or c[1])
                  .. "' (allowed: dtype)", function()
            optmod.check("zeros", {[c[1]] = "float64"})
         end)
      end
   end)

   it("names the first unknown name in byte order", function()
      for k = 1, 30 do
         local t = {dtype = "float64"}
         for j = k, 1, -1 do t[string.char(64 + j) .. "x"] = j end
         t.zz = 1
         usage("numlu.test: unknown option 'Ax' (allowed: dtype)", function()
            optmod.check("zeros", t)
         end)
      end
      usage("numlu.test: unknown option 'a' (allowed: dtype)", function()
         optmod.check("zeros", {ab = 1, a = 1, b = 1})
      end)
   end)

   it("reports an unknown name before a wrong value", function()
      usage("numlu.test: unknown option 'q' (allowed: dtype)", function()
         optmod.check("zeros", {dtype = 3, q = 1})
      end)
   end)

   it("takes every type of value", function()
      local A = optmod.fakeArray()
      local tab = {lo = 1}
      local n, r = optmod.check("all", {
         b = false, i = 3, n = 2.5, s = "any text", e = "ortho",
         d = "complex64", a = A, t = tab, c = cmplx(1.5, -0.25),
         z = 4, r = true, ia = A, ["in"] = 2.5, st = "x"})
      assert.equals(14, n)
      assert.same({type = "boolean", value = false}, r.b)
      assert.same({type = "integer", value = 3}, r.i)
      assert.is_true(math.type(r.i.value) == "integer")
      assert.same({type = "number", value = 2.5}, r.n)
      assert.same({type = "string", value = "any text", index = 0}, r.s)
      assert.same({type = "string", value = "ortho", index = 1}, r.e)
      assert.same({type = "dtype", value = 10, name = "complex64"}, r.d)
      assert.equals("array", r.a.type)
      assert.is_true(rawequal(A, r.a.value))
      assert.equals("table", r.t.type)
      assert.is_true(rawequal(tab, r.t.value))
      assert.same({type = "complex", value = 1.5, im = -0.25}, r.c)
      assert.same({type = "number", value = 4.0}, r.z)
      assert.is_true(math.type(r.z.value) == "float")
      assert.same({type = "boolean", value = true}, r.r)
      assert.equals("array", r.ia.type)
      assert.same({type = "number", value = 2.5}, r["in"])
      assert.same({type = "string", value = "x", index = 0}, r.st)
   end)

   it("reads integers and numbers", function()
      local cases = {
         {3, 3}, {3.0, 3}, {-0.0, 0}, {2^53, 1 << 53},
         {math.maxinteger, math.maxinteger},
         {math.mininteger, math.mininteger}, {-2^63, math.mininteger}}
      for _, c in ipairs(cases) do
         local _, r = optmod.check("all", {i = c[1]})
         assert.equals("integer", r.i.type)
         assert.equals(c[2], r.i.value)
         assert.is_true(math.type(r.i.value) == "integer")
      end
      for _, v in ipairs({2.5, 2^63, -2^64, math.huge, -math.huge}) do
         local _, r = optmod.check("all", {n = v})
         assert.same({type = "number", value = v}, r.n)
      end
      local _, r = optmod.check("all", {n = 0/0})
      assert.equals("number", r.n.type)
      assert.is_true(r.n.value ~= r.n.value)
      -- INTEGER | NUMBER: an integer value counts as an integer
      _, r = optmod.check("all", {["in"] = 4.0})
      assert.same({type = "integer", value = 4}, r["in"])
      _, r = optmod.check("all", {["in"] = 0/0})
      assert.equals("number", r["in"].type)
   end)

   it("refuses an integer option with a fraction and names the value",
      function()
         for _, c in ipairs({{2.5, "2.5"}, {0.1, "0.1"},
                             {2^63, "9.223372036854776e+18"},
                             {-2^63 * 2, "-1.8446744073709552e+19"},
                             {math.huge, "inf"}, {-math.huge, "-inf"},
                             {0/0, "nan"}, {1e-300, "1e-300"}}) do
            usage("numlu.test: option 'i' must be an integer, got " .. c[2],
                  function() optmod.check("all", {i = c[1]}) end)
         end
         usage("numlu.test: option 'ia' must be an integer or an array, "
                  .. "got 1.5", function()
            optmod.check("all", {ia = 1.5})
         end)
   end)

   it("refuses a value of the wrong type", function()
      local A = optmod.fakeArray()
      local cases = {
         {"b", 1, "a boolean, got number"},
         {"b", "true", "a boolean, got string"},
         {"i", "3", "an integer, got string"},
         {"i", true, "an integer, got boolean"},
         {"n", "2.5", "a number, got string"},
         {"n", A, "a number, got numlu.array"},
         {"s", 3, "a string, got number"},
         {"e", 1, "a string, got number"},
         {"d", 9, "a dtype name, got number"},
         {"d", {}, "a dtype name, got table"},
         {"a", {1, 2}, "an array, got table"},
         {"a", io.stdout, "an array, got FILE*"},
         {"a", cmplx(1, 0), "an array, got complex number"},
         {"a", print, "an array, got function"},
         {"a", coroutine.create(print), "an array, got thread"},
         {"t", A, "a table, got numlu.array"},
         {"t", "x", "a table, got string"},
         {"c", 1, "a complex number, got number"},
         {"c", A, "a complex number, got numlu.array"},
         {"z", "1", "a number or a complex number, got string"},
         {"r", "yes", "a boolean or a number, got string"},
         {"ia", "1", "an integer or an array, got string"},
         {"in", true, "a number, got boolean"},
         {"st", 1, "a string or a table, got number"},
      }
      for _, c in ipairs(cases) do
         usage("numlu.test: option '" .. c[1] .. "' must be " .. c[3],
               function() optmod.check("all", {[c[1]] = c[2]}) end)
      end
   end)

   it("checks the values in the order of the allow list", function()
      for _ = 1, 20 do
         usage("numlu.test: option 'b' must be a boolean, got number",
               function()
                  optmod.check("all", {st = 1, r = "x", i = "x", b = 1})
               end)
      end
      usage("numlu.test: option 'i' must be an integer, got string",
            function() optmod.check("all", {b = true, r = "x", i = "x"}) end)
   end)

   it("refuses a string outside the allowed values", function()
      for _, c in ipairs({{"orto"}, {"Ortho"}, {"ortho "}, {""},
                          {"backwards"}, {"ortho\0", "ortho\\0"},
                          {string.rep("o", 99),
                           string.rep("o", 64) .. "..."}}) do
         usage("numlu.test: option 'e' must be 'backward', 'ortho' or "
                  .. "'forward', got '" .. (c[2] or c[1]) .. "'", function()
            optmod.check("all", {e = c[1]})
         end)
      end
      local _, r = optmod.check("all", {e = "forward"})
      assert.same({type = "string", value = "forward", index = 2}, r.e)
   end)

   it("reads the options table raw", function()
      local proxy = setmetatable({}, {
         __index = function() return "float32" end,
         __pairs = function() error("__pairs used") end})
      local n, r = optmod.check("zeros", proxy)
      assert.equals(0, n)
      assert.same({}, r)
      local withMt = setmetatable({dtype = "int64"},
                                  {__index = function() error("x") end})
      n, r = optmod.check("zeros", withMt)
      assert.equals(1, n)
      assert.equals(7, r.dtype.value)
      -- the options that are not given are not looked up through __index
      local all = setmetatable({b = true}, {__index = function() return 5 end})
      n, r = optmod.check("all", all)
      assert.equals(1, n)
      assert.same({b = {type = "boolean", value = true}}, r)
   end)

   it("pushes an option raw", function()
      local A = optmod.fakeArray()
      local t = setmetatable({a = A}, {__index = function() return 1 end})
      assert.is_true(rawequal(A, optmod.pushOption(t, "a")))
      assert.is_nil(optmod.pushOption(t, "b"))
      assert.is_nil(optmod.pushOption(nil, "a"))
      assert.is_nil(optmod.pushOption(3, "a"))
   end)

   it("puts the position of the caller in front", function()
      local msg = errorOf(function()
         optmod.check("zeros", {dtyp = 1}, "numlu.zeros")
      end)
      assert.matches("^[^\n]*options_spec%.lua:%d+: numlu%.zeros: ", msg)
      -- called from C (pcall) there is no position
      local ok, msg2 = pcall(optmod.check, "zeros", {dtyp = 1},
                             "numlu.zeros")
      assert.is_false(ok)
      assert.equals("numlu.zeros: unknown option 'dtyp' (allowed: dtype)",
                    msg2)
   end)
end)

describe("dtype names", function()
   local names = {"bool", "int8", "uint8", "int16", "uint16", "int32",
                  "uint32", "int64", "float32", "float64", "complex64",
                  "complex128"}

   it("gives the code of every dtype", function()
      for code, name in ipairs(names) do
         assert.equals(code - 1, optmod.dtype(name))
      end
   end)

   it("proposes the dtype for a name of NumPy or C", function()
      for name, dt in pairs({float = "float64", double = "float64",
                             single = "float32", int = "int64",
                             complex = "complex128"}) do
         usage("numlu.astype: unknown dtype '" .. name .. "' (did you mean '"
                  .. dt .. "'?)", function() optmod.dtype(name) end)
      end
   end)

   it("proposes the closest names", function()
      local cases = {
         {"flot32", "'float32'"},
         {"Float64", "'float64'"},
         {"float46", "'float64'"},
         {"bool_", "'bool'"},
         {"unt8", "'int8' or 'uint8'"},
         {"int6", "'int8', 'int16' or 'int64'"},
         {"complex12", "'complex128'"},
         {"complex", "'complex128'"},
         {"float64\0", "'float64'", "float64\\0"},
         {"float64\n", "'float64'", "float64\\10"},
      }
      for _, c in ipairs(cases) do
         usage("numlu.astype: unknown dtype '" .. (c[3] or c[1])
                  .. "' (did you mean " .. c[2] .. "?)",
               function() optmod.dtype(c[1]) end)
      end
   end)

   it("lists every dtype without a close name", function()
      local all = "(dtypes: " .. table.concat(names, ", ") .. ")"
      for _, c in ipairs({{"x"}, {""}, {"f8"}, {"FLOAT64"},
                          {"float64float64"}, {"unt3"}, {"comple"},
                          {"\1\31\127", "\\1\\31\\127"},
                          {string.rep("a", 64)},
                          {string.rep("a", 65), string.rep("a", 64) .. "..."},
                          {string.rep("b", 1000),
                           string.rep("b", 64) .. "..."}}) do
         local msg = usage("numlu.astype: unknown dtype '" .. (c[2] or c[1])
                              .. "' " .. all,
                           function() optmod.dtype(c[1]) end)
         assert.is_nil(msg:find("did you mean", 1, true))
      end
   end)

   it("checks a dtype option the same way", function()
      usage("numlu.zeros: unknown dtype 'flot32' (did you mean 'float32'?)",
            function()
               optmod.check("zeros", {dtype = "flot32"}, "numlu.zeros")
            end)
   end)
end)

describe("axis numbers", function()
   it("gives an axis from 0", function()
      for ndim = 1, 32 do
         for k = 1, ndim do
            assert.equals(k - 1, optmod.axis(k, ndim))
         end
      end
   end)

   it("refuses a negative axis and names A.ndim", function()
      usage("numlu.sum: axis -1: axes are 1..2; the last axis is A.ndim",
            function() optmod.axis(-1, 2) end)
      usage("numlu.sum: axis -3: axes are 1..4; the last axis is A.ndim",
            function() optmod.axis(-3, 4) end)
      usage("numlu.sum: axis -1: the only axis is 1; the last axis is "
               .. "A.ndim", function() optmod.axis(-1, 1) end)
      usage("numlu.sum: axis " .. math.mininteger .. ": axes are 1..3; the "
               .. "last axis is A.ndim",
            function() optmod.axis(math.mininteger, 3) end)
   end)

   it("refuses axis 0 and axes above ndim", function()
      usage("numlu.sum: axis 0: axes are 1..2 (axes count from 1)",
            function() optmod.axis(0, 2) end)
      usage("numlu.sum: axis 0: the only axis is 1 (axes count from 1)",
            function() optmod.axis(0, 1) end)
      usage("numlu.sum: axis 3: axes are 1..2",
            function() optmod.axis(3, 2) end)
      usage("numlu.sum: axis 2: the only axis is 1",
            function() optmod.axis(2, 1) end)
      usage("numlu.sum: axis 33: axes are 1..32",
            function() optmod.axis(33, 32) end)
      usage("numlu.sum: axis " .. math.maxinteger .. ": axes are 1..2",
            function() optmod.axis(math.maxinteger, 2) end)
      -- a float with an integer value is Lua's integer
      assert.equals(1, optmod.axis(2.0, 2))
   end)

   it("gives a new axis from 0, up to ndim + 1", function()
      for ndim = 1, 32 do
         for k = 1, ndim + 1 do
            assert.equals(k - 1, optmod.position(k, ndim))
         end
      end
   end)

   it("refuses positions outside 1 .. ndim + 1", function()
      usage("numlu.expand: position -1: positions are 1..3; the last "
               .. "position is A.ndim + 1",
            function() optmod.position(-1, 2) end)
      usage("numlu.expand: position 0: positions are 1..2 (positions count "
               .. "from 1)", function() optmod.position(0, 1) end)
      usage("numlu.expand: position 4: positions are 1..3",
            function() optmod.position(4, 2) end)
      usage("numlu.stack: position 34: positions are 1..33",
            function() optmod.position(34, 32, "numlu.stack") end)
      usage("numlu.expand: position " .. math.maxinteger .. ": positions "
               .. "are 1..33",
            function() optmod.position(math.maxinteger, 32) end)
   end)
end)

describe("the axis of a function along one axis", function()
   it("is axis 1 for a 1-D array without an axis", function()
      assert.equals(0, optmod.oneAxis(nil, {800}, "A:cumsum(", ")"))
      assert.equals(0, optmod.oneAxis(nil, {0}, "A:cumsum(", ")"))
      assert.equals(0, optmod.oneAxis(1, {800}, "A:cumsum(", ")"))
   end)

   it("checks a given axis", function()
      assert.equals(1, optmod.oneAxis(2, {1, 800}, "A:cumsum(", ")"))
      assert.equals(2, optmod.oneAxis(3, {2, 3, 4}, "A:cumsum(", ")"))
      usage("numlu.cumsum: axis 2: the only axis is 1", function()
         optmod.oneAxis(2, {800}, "A:cumsum(", ")")
      end)
      usage("numlu.cumsum: axis -1: axes are 1..2; the last axis is A.ndim",
            function() optmod.oneAxis(-1, {1, 800}, "A:cumsum(", ")") end)
   end)

   it("needs an axis for two axes and names the shape and both axes",
      function()
         usage("numlu.cumsum: shape 1x800 needs an axis: A:cumsum(1) runs "
                  .. "down each column, A:cumsum(2) along each row",
               function() optmod.oneAxis(nil, {1, 800}, "A:cumsum(", ")") end)
         usage("numlu.fft.fft: shape 800x1 needs an axis: fft.fft(A, "
                  .. "{axis = 1}) runs down each column, fft.fft(A, "
                  .. "{axis = 2}) along each row", function()
            optmod.oneAxis(nil, {800, 1}, "fft.fft(A, {axis = ", "})",
                           "numlu.fft.fft")
         end)
         usage("numlu.sort: shape 0x0 needs an axis: A:sort(1) runs down "
                  .. "each column, A:sort(2) along each row", function()
            optmod.oneAxis(nil, {0, 0}, "A:sort(", ")", "numlu.sort")
         end)
   end)

   it("needs an axis for three or more axes", function()
      usage("numlu.cumsum: shape 2x3x4 needs an axis: A:cumsum(k) runs "
               .. "along axis k, k = 1..3",
            function() optmod.oneAxis(nil, {2, 3, 4}, "A:cumsum(", ")") end)
      local shape = {}
      for k = 1, 32 do shape[k] = 1 end
      usage("numlu.cumsum: shape " .. string.rep("1", 32, "x")
               .. " needs an axis: A:cumsum(k) runs along axis k, k = 1..32",
            function() optmod.oneAxis(nil, shape, "A:cumsum(", ")") end)
   end)
end)

describe("the text of numbers and shapes in messages", function()
   it("writes numbers in the shortest exact form", function()
      local cases = {{2.5, "2.5"}, {0.1, "0.1"}, {1/3, "0.3333333333333333"},
                     {1e300, "1e+300"}, {-0.0, "-0"}, {0.0, "0"},
                     {3, "3"}, {2^63, "9.223372036854776e+18"},
                     {math.huge, "inf"}, {-math.huge, "-inf"},
                     {0/0, "nan"}, {-(0/0), "nan"},
                     {5e-324, "4.94065645841247e-324"}}
      for _, c in ipairs(cases) do
         assert.equals(c[2], optmod.number(c[1]))
      end
   end)

   it("writes numbers with a point under a German locale", function()
      local saved = os.setlocale(nil)
      if os.setlocale("de_DE.UTF-8") or os.setlocale("de-DE") then
         local text = optmod.number(2.5)
         os.setlocale(saved)
         assert.equals("2.5", text)
      end
      os.setlocale(saved)
   end)

   it("writes shapes with x between the lengths", function()
      assert.equals("800", optmod.shape({800}))
      assert.equals("1x800", optmod.shape({1, 800}))
      assert.equals("2x3x4", optmod.shape({2, 3, 4}))
      assert.equals("0x5", optmod.shape({0, 5}))
      assert.equals(math.maxinteger .. "x1",
                    optmod.shape({math.maxinteger, 1}))
   end)

   it("gives usage errors the form numlu.<name>: <text>", function()
      usage("numlu.zeros: some text", function()
         optmod.error("numlu.zeros", "some text")
      end)
      usage("numlu.zeros: 100% %d", function()
         optmod.error("numlu.zeros", "100% %d")
      end)
   end)
end)
