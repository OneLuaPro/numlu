-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- smokecheck.lua - the checks that the smoke tests test_smoke_lua
-- (smoke.lua) and test_smoke_busted (smoke_spec.lua) share (task
-- test-smoke, design #83, #112). The CTest test passes, through the
-- environment:
--
--   NUMLU_SMOKE_PREFIX  the install prefix (CMAKE_INSTALL_PREFIX)
--   NUMLU_TEST_VERSION  the expected numlu._VERSION ("numlu 0.0.0")
--   NUMLU_TEST_BACKEND  the expected numlu._BACKEND ("MKL 2026.1")
--
-- Nothing here changes package.path or package.cpath: the interpreter
-- must find numlu and numlu/testing.lua with its default paths in the
-- install prefix, as a user's script does.

local smokecheck = {}

local windows = package.config:sub(1, 1) == "\\"
local suffix = windows and ".dll" or ".so"

-- the value of an environment variable that the CTest test sets
function smokecheck.env(name)
   local v = os.getenv(name)
   if not v or v == "" then
      error("smokecheck: the environment variable " .. name .. " is not "
               .. "set; run the smoke tests through ctest", 2)
   end
   return v
end

local function fail(fmt, ...)
   error("smokecheck: " .. fmt:format(...), 0)
end

-- A path in a form for comparing: "/" as separator, without "." and
-- without a directory followed by ".." (the default paths of the
-- interpreter go through <prefix>/bin/..), in lower case on Windows
local function normal(path)
   local out = {}
   for part in (path:gsub("\\", "/") .. "/"):gmatch("(.-)/") do
      local last = out[#out]
      if part == ".." and last and last ~= ".." and last ~= ""
         and not last:match(":$") then
         out[#out] = nil
      elseif part ~= "." and (part ~= "" or not last) then
         -- "a/./b" and "a//b" are "a/b"
         out[#out + 1] = part
      end
   end
   local s = table.concat(out, "/")
   return windows and s:lower() or s
end

-- name is found through path as the file want; returns the path found
local function found(name, path, want)
   local got, err = package.searchpath(name, path)
   if not got then
      fail("%s is not found in the default path of the interpreter:%s",
           name, err)
   end
   if normal(got) ~= normal(want) then
      fail("%s is found as %s, not as the installed %s", name, got, want)
   end
   return got
end

-- The bits of a real or complex number (one NaN is like another)
local function bitsOf(v)
   if math.type(v) then
      return v ~= v and "nan" or ("%a"):format(v)
   end
   return bitsOf(v:real()) .. " " .. bitsOf(v:imag())
end

-- Fixed complex products and quotients whose last digits differ if a
-- compiler contracts a * b + c to one FMA operation (#160): the installed
-- numlu, as function and as operator, the installed lcomplex and the
-- numbers written here agree bit for bit
local function checkComplex(numlu, cmplx)
   for _, c in ipairs{
      {"mul", cmplx(-5, -4.7), cmplx(-4.4, -4.1),
       cmplx(2.7300000000000004, 41.18000000000001)},
      {"mul", cmplx(0.1, 0.7), cmplx(0.1, -0.7),
       cmplx(0.49999999999999994, 0.0)},
      {"div", cmplx(-5, -5), cmplx(-5, -4.4),
       cmplx(1.0595130748422001, 0.0676284941388638)},
      {"div", cmplx(-5, -5), cmplx(-4.4, -5),
       cmplx(1.0595130748422001, -0.0676284941388638)},
   } do
      local op, z, w, want = table.unpack(c)
      local A, B = numlu.array{z}, numlu.array{w}
      local r = A[op](A, B)[1]
      local function compute(x, y)
         if op == "mul" then return x * y end
         return x / y
      end
      local o, l = compute(A, B)[1], compute(A[1], B[1])
      if bitsOf(r) ~= bitsOf(want) then
         fail("numlu.%s of complex values gives %s, expected %s", op,
              bitsOf(r), bitsOf(want))
      end
      if bitsOf(o) ~= bitsOf(want) then
         fail("%s as operator between arrays gives %s, expected %s", op,
              bitsOf(o), bitsOf(want))
      end
      if bitsOf(l) ~= bitsOf(want) then
         fail("lcomplex (%s) gives %s, expected %s", op, bitsOf(l),
              bitsOf(want))
      end
   end
end

-- The operators between arrays and numbers
local function checkOperators(numlu)
   local A = numlu.array{{1, -2.5}, {4, 0.5}}
   local R = ((A + 1) * A - 2 * A) / 0.5 + A ^ 2 - A // 1 + A % 2 - -A
   -- the same expression with numbers
   for k = 1, #A do
      local a = A[k]
      local want = ((a + 1) * a - 2 * a) / 0.5 + a ^ 2 - a // 1 + a % 2 - -a
      if R[k] ~= want then
         fail("an expression with operators gives %s for the element %s, "
                 .. "expected %s", R[k], a, want)
      end
   end
   local M = A:gt(0) & ~A:gt(3) | (A:lt(0) ~ false)
   if not (M[1] and not M[2] and M[3] and M[4]) then
      fail("the operators & | ~ of bool arrays are wrong")
   end
   if pcall(function() return A == R end)
      or pcall(function() return "A = " .. A end) then
      fail("== or .. with an array raises no error")
   end
end

-- Subnormal numbers are computed, not set to 0: the interpreter runs
-- without FTZ and DAZ (#231)
local function checkSubnormal(numlu)
   local r = (numlu.array{1e-310} * 0.5)[1]
   if r == 0 or r ~= 5e-311 then
      fail("the array {1e-310} times 0.5 gives %a, expected %a (the processor "
              .. "sets subnormal numbers to 0?)", r, 5e-311)
   end
end

-- isnan and min find a NaN made at run time: no compiler flag has
-- optimized the test away (#26, #83, #278)
local function checkNan(numlu)
   local zero = #"" + 0.0
   local M = numlu.array{1.5, zero / zero, math.huge}:isnan()
   if M.dtype ~= "bool" or M[1] or not M[2] or M[3]
      or not numlu.isnan(zero / zero) or numlu.isnan(1.5) then
      fail("numlu.isnan does not find the NaN in {1.5, 0/0, inf}")
   end
   local least = numlu.array{1.5, zero / zero, 0.5}:min()
   if least == least then
      fail("the smallest of {1.5, 0/0, 0.5} is %s, expected nan", least)
   end
end

-- 1000 times 0.1, pairwise as NumPy adds them: no compiler flag has changed
-- the order of the additions (#277); one after the other they give
-- 0x1.8ffffffffff9dp+6
local function checkSum(numlu)
   local s = numlu.full(1000, 0.1):sum()
   if s ~= 0x1.9000000000001p+6 then
      fail("the sum of 1000 times 0.1 is %a, expected %a", s,
           0x1.9000000000001p+6)
   end
end

-- One product of MKL's BLAS, with every scalar and a transposed matrix
-- (#292)
local function checkBlas(numlu)
   local A = numlu.array{{1, 2}, {3, 4}, {5, 6}}
   local C = numlu.ones(2, 2)
   numlu.blas.gemm(A, A, C, {transa = "T", alpha = 2, beta = -1})
   -- 2 * A^T A - 1, in column order
   for k, want in ipairs{69, 87, 87, 111} do
      if C[k] ~= want then
         fail("element %d of numlu.blas.gemm is %s, expected %s", k, C[k],
              want)
      end
   end
end

-- A linear system solved by LAPACK, and a singular one (#298)
local function checkSolve(numlu)
   local A = numlu.array{{0, 2, 1}, {4, 0, 0}, {0, 2, 3}}
   local x, msg = numlu.linalg.solve(A, numlu.array{7, 4, 13})
   if not x then
      fail("numlu.linalg.solve failed: %s", tostring(msg))
   end
   for k, want in ipairs{1, 2, 3} do            -- exact in every order
      if x[k] ~= want then
         fail("element %d of numlu.linalg.solve is %s, expected %s", k, x[k],
              want)
      end
   end
   local info
   x, msg, info = numlu.linalg.solve(numlu.ones(2, 2), numlu.ones(2))
   if x ~= nil or msg ~= "singular matrix: U(2,2) = 0" or info ~= 2 then
      fail("numlu.linalg.solve with a singular matrix returns %s, %s, %s",
           tostring(x), tostring(msg), tostring(info))
   end
end

--- Checks that numlu and numlu/testing.lua are found in the install
-- prefix, loads numlu with req (require, or lanes.require) and checks
-- _VERSION, _BACKEND, numlu.complex, the function table of the C API, two
-- small arrays, complex products and quotients, a subnormal number,
-- isnan, a sum, a matrix product of numlu.blas and a linear system of
-- numlu.linalg.
-- @return numlu
-- @return the lines of a report: where numlu, numlu.testing and
-- lcomplex were found, _VERSION and _BACKEND
function smokecheck.load(req)
   local prefix = smokecheck.env "NUMLU_SMOKE_PREFIX"
   local version = smokecheck.env "NUMLU_TEST_VERSION"
   local backend = smokecheck.env "NUMLU_TEST_BACKEND"
   local cmod = found("numlu", package.cpath,
                      prefix .. "/lib/lua/5.5/numlu" .. suffix)
   local lmod = found("numlu.testing", package.path,
                      prefix .. "/share/lua/5.5/numlu/testing.lua")

   local numlu = req "numlu"
   if numlu._VERSION ~= version then
      fail("numlu._VERSION is %q, expected %q", tostring(numlu._VERSION),
           version)
   end
   if numlu._BACKEND ~= backend then
      fail("numlu._BACKEND is %q, expected %q (the oneMKL found when "
              .. "configuring)", tostring(numlu._BACKEND), backend)
   end

   -- numlu loaded lcomplex (bind-lcomplex, #247)
   local lcomplex = package.loaded.lcomplex
   if type(lcomplex) ~= "table" or numlu.complex ~= lcomplex then
      fail("numlu.complex is not the module lcomplex")
   end
   local lpath = package.searchpath("lcomplex", package.cpath)

   -- the function table for other C modules (capi-base, #266)
   if type(debug.getregistry()["numlu.capi.0"]) ~= "userdata" then
      fail("the registry holds no function table of the C API")
   end

   -- a float64 array and a complex128 array with lcomplex values
   local A = numlu.full(2, 3, 0.5)
   if A.dtype ~= "float64" or #A ~= 6 or A[6] ~= 0.5 then
      fail("numlu.full(2, 3, 0.5) is wrong")
   end
   local Z = numlu.array{lcomplex.cmplx(1.5, -2), 3}
   local z1, z2 = Z[1], Z[2]
   if Z.dtype ~= "complex128" or getmetatable(z1) ~= lcomplex
      or z1:real() ~= 1.5 or z1:imag() ~= -2 or z2:real() ~= 3
      or z2:imag() ~= 0 then
      fail("numlu.array{cmplx(1.5, -2), 3} is wrong")
   end
   A:free()
   Z:free()
   checkComplex(numlu, lcomplex.cmplx)
   checkOperators(numlu)
   checkSubnormal(numlu)
   checkNan(numlu)
   checkSum(numlu)
   checkBlas(numlu)
   checkSolve(numlu)

   return numlu, {
      "numlu          " .. cmod,
      "numlu.testing  " .. lmod,
      "lcomplex       " .. tostring(lpath),
      "_VERSION       " .. numlu._VERSION,
      "_BACKEND       " .. numlu._BACKEND,
   }
end

return smokecheck
