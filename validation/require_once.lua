-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-require: one part of the simultaneous loading of numlu, in a process
-- that has not loaded it (design section 6, #91, #213, #233).
-- luaopen_numlu runs its process-wide step (numlu's xerbla, the pin of the
-- module, the key of the thread-exit hook, on Linux the "C" locale)
-- through nl_once. The test copy of the module counts and makes the step
-- 50 ms longer (numlu.__teststep in src/binding/lnlmodule.c), so that
-- simultaneous calls meet it unfinished.
--   lanes      16 lanes at once with required = {"numlu"}, then 16 with
--              require in the lane body: the step runs once, every lane
--              sees it complete; lanes serializes require
--   loadlib    16 lanes at once that open the module with
--              package.loadlib, which nothing serializes
--   threads    32 native threads, each with its own Lua state, all
--              require at once, then 32 more after the first states were
--              closed; the only part that also runs under
--              ThreadSanitizer (lanes and Lua are not instrumented)
--   universes  4 native threads, each with its own lanes universe that
--              starts 8 lanes which require: serialized per universe only
--   fail       the test copy whose step always fails: 16 threads, two
--              requires here and one in a lane all raise the same error
--
-- Usage: lua require_once.lua <part>

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local part = arg[1] or "threads"
val.use(part == "fail" and "NUMLU_VAL_FAILSTEP" or "NUMLU_VAL_HOOKS")
local valmod = require("valmod")

local function check(ok, text)
   val.check(ok, part .. ": " .. text)
end

-- Joins the lanes; returns how many returned true, and the errors
local function joinAll(hs)
   local good, errs = 0, {}
   for _, h in ipairs(hs) do
      local ok, a = h:join()
      if ok and a == true then
         good = good + 1
      elseif not ok then
         errs[#errs + 1] = val.message(a)
      end
   end
   return good, table.concat(errs, "; ")
end

-- The counters after n simultaneous openings and one here; one says that
-- the openings were serialized
local function counters(n, one)
   local runs, opens, inflight, incomplete = require("numlu").__teststep()
   check(runs == 1 and opens == n + 1 and incomplete == 0,
         string.format("the step ran %d time(s) for %d openings, %d of "
                          .. "them went on before it was complete", runs,
                       opens, incomplete))
   check((inflight == 1) == one,
         string.format("at most %d opening(s) at the same time", inflight))
   return inflight
end

local REQUIRE = [[
local nl = require("numlu")
return tostring(nl.isarray(nl.ones(2)) and nl.complex ~= nil)
]]

local function threads(n, code, wanted)
   local r = valmod.threads(n, code)
   local good = 0
   for k = 1, n do
      if r[k] == wanted then
         good = good + 1
      end
   end
   return good, r[n + 1] or r[1]
end

local run = {}

function run.lanes()
   local lanes = require("lanes").configure()
   local first = lanes.gen("*", {required = {"numlu"}}, function()
      local nl = package.loaded.numlu
      return nl.isarray(nl.ones(2))
   end)
   local second = lanes.gen("*", function()
      local nl = require("numlu")
      return nl.isarray(nl.ones(2))
   end)
   for i, gen in ipairs{first, second} do
      local hs = {}
      for k = 1, 16 do
         hs[k] = gen()
      end
      local good, errs = joinAll(hs)
      check(good == 16, string.format("%d of 16 lanes loaded numlu %s %s",
                                      good, i == 1
                                         and "through \"required\""
                                         or "with require in the body",
                                      errs))
   end
   lanes.require("numlu")
   counters(32, true)
end

function run.loadlib()
   local lanes = require("lanes").configure()
   local path = assert(package.searchpath("numlu", package.cpath))
   local gen = lanes.gen("*", function(p)
      local nl = assert(package.loadlib(p, "luaopen_numlu"))()
      return nl.isarray(nl.ones(2))
   end)
   local hs = {}
   for k = 1, 16 do
      hs[k] = gen(path)
   end
   local good, errs = joinAll(hs)
   check(good == 16, string.format("%d of 16 lanes loaded numlu with "
                                      .. "package.loadlib %s", good, errs))
   counters(16, false)
end

function run.threads()
   for i = 1, 2 do
      local good, sample = threads(32, REQUIRE, "true")
      check(good == 32, string.format("%d of 32 threads %sloaded numlu "
                                         .. "(%s)", good,
                                      i == 2 and "more " or "", sample))
   end
   counters(64, false)
end

function run.universes()
   assert(package.searchpath("lanes", package.path)
             or package.searchpath("lanes", package.cpath))
   local good, sample = threads(4, [[
local lanes = require("lanes").configure()
local gen = lanes.gen("*", {required = {"numlu"}}, function()
   return package.loaded.numlu.isarray(package.loaded.numlu.ones(2))
end)
local hs = {}
for i = 1, 8 do
   hs[i] = gen()
end
local n = 0
for i = 1, 8 do
   local ok, loaded = hs[i]:join()
   if ok and loaded then
      n = n + 1
   end
end
return tostring(n)
]], "8")
   check(good == 4, string.format("%d of 4 universes with 8 lanes that "
                                     .. "loaded numlu (%s)", good, sample))
   local inflight = counters(32, false)
   check(inflight <= 4, "lanes serializes require within one universe")
end

function run.fail()
   local ok1, e1 = pcall(require, "numlu")
   local ok2, e2 = pcall(require, "numlu")
   check(not ok1 and not ok2 and e1 == e2
            and e1:find("failed in the process-wide step", 1, true) ~= nil
            and package.loaded.numlu == nil,
         "two requires raise the same error: " .. val.message(e1))
   local r = valmod.threads(16, [[
local ok, err = pcall(require, "numlu")
return tostring(ok) .. " " .. tostring(err)
]])
   local same = 0
   for k = 1, 16 do
      if r[k] == "false " .. e1 then
         same = same + 1
      end
   end
   check(same == 16, same .. " of 16 threads get the same error")
   local lanes = require("lanes").configure()
   local h = lanes.gen("*", function()
      local ok, err = pcall(require, "numlu")
      return ok, err
   end)()
   local done, ok, err = h:join()
   check(done and ok == false and err == e1, "so does a lane")
end

run[part]()
os.exit(val.failed() == 0 and 0 or 1, true)
