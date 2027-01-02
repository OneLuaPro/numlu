-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-submodule: numlu and its submodules in lanes (design sections 4 and
-- 6, #58, #210, #211, #223). lanes passes a C function or the metatable
-- of the arrays by a name that each state takes from the modules it
-- registered (lanes.require in the main state, the "required" list of a
-- lane), so both sides must register the same modules. lanes names a
-- function of a submodule after the module registered last:
-- "numlu/blas/nrm2" if only numlu is registered, "numlu.blas/nrm2" if
-- numlu.blas is too; so it passes only if numlu.blas is registered on both
-- sides or on neither (#292).
--
-- Usage: lua submodule_lanes.lua detail
--          lanes.require "numlu" and required = {"numlu"}: every way of
--          passing arrays and functions, one image, options per state
--        lua submodule_lanes.lua <main> <lane>
--          main: root (lanes.require "numlu"), plain (lanes.require
--          "numlu", then a plain require "numlu.blas"), sub
--          (lanes.require "numlu.blas"), both (lanes.require of the
--          two, in this order); lane: root (required = {"numlu"}), sub
--          ({"numlu.blas"}), both ({"numlu", "numlu.blas"}), none
--          (the lane body calls require itself); two lines: arrays and
--          functions of the core work or fail as expected (they work
--          where both states registered numlu itself), and so does a
--          function of the submodule
-- Prints one line per check.

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local mode, laneload = arg[1] or "detail", arg[2]
local lanes = require("lanes").configure()
local numlu
if mode == "sub" then
   lanes.require("numlu.blas")
   numlu = package.loaded.numlu
else
   numlu = lanes.require("numlu")
   if mode == "both" then
      lanes.require("numlu.blas")
   elseif mode == "plain" then
      assert(require("numlu.blas") == numlu.blas)
   end
end

local opts = {}
if mode == "detail" or laneload == "root" then
   opts.required = {"numlu"}
elseif laneload == "sub" then
   opts.required = {"numlu.blas"}
elseif laneload == "both" then
   opts.required = {"numlu", "numlu.blas"}
end

-- Seconds a Linda waits; short where the transfer is expected to fail
local wait = mode == "detail" and 10 or 1

local function msg(err)
   return val.message(err):sub(1, 90)
end

-- The transfers; each returns true or raises
local transfers = {
   {"arg", function()   -- an array as a lane argument
      local h = lanes.gen("*", opts, function(a)
         return a[1] + a[3]
      end)(numlu.seq(1, 3))
      return h[1] == 4
   end},
   {"upvalue", function()   -- C functions of the core
      local ones, isarray = numlu.ones, numlu.isarray
      local h = lanes.gen("*", opts, function()
         local a = ones(3)
         return isarray(a) and #a
      end)()
      return h[1] == 3
   end},
   {"ret", function()   -- a lane returns an array
      local h = lanes.gen("*", opts, function()
         return require("numlu").seq(1, 3)
      end)()
      return h[1][3] == 3
   end},
   {"linda", function()   -- both directions through a Linda
      local linda = lanes.linda()
      local h = lanes.gen("*", opts, function()
         local _, a = linda:receive(wait, "in")
         linda:send("out", a:flip())
         return true
      end)()
      -- the lane is joined in every case, so that none is left running
      -- when the process ends
      local sent, err = pcall(linda.send, linda, "in", numlu.seq(1, 3))
      if not sent then
         linda:send("in", false)
      end
      local _, r = linda:receive(sent and wait or 0, "out")
      local done, lerr = h:join()
      if not sent then
         error(err, 0)
      elseif not done then
         error(lerr, 0)
      end
      return numlu.isarray(r) and r[1] == 3
   end},
}

-- A function of a submodule as an upvalue of a lane. The lane makes the
-- array itself, so that only the function is passed.
local function submodule()
   local nrm2 = numlu.blas.nrm2
   local h = lanes.gen("*", opts, function()
      return nrm2(require("numlu").array{3, 4})
   end)()
   return h[1] == 5
end

if mode ~= "detail" then
   local works, none, first = true, true, nil
   for _, t in ipairs(transfers) do
      local ok, res = pcall(t[2])
      if ok and res then
         none = false
      else
         works = false
         first = first or (t[1] .. ": " .. (ok and "wrong result"
                                                or msg(res)))
      end
   end
   local expected = mode ~= "sub"
      and (laneload == "root" or laneload == "both")
   val.check(works == expected and (works or none),
             string.format("main %-5s lane %-4s %s", mode, laneload,
                           works and "all transfers work"
                              or ("fails, " .. first)))
   local subMain = mode == "sub" or mode == "both"
   local subLane = laneload == "sub" or laneload == "both"
   local ok, res = pcall(submodule)
   val.check((ok and res) == (laneload ~= "none" and subMain == subLane),
             string.format("main %-5s lane %-4s a function of numlu.blas %s",
                           mode, laneload,
                           ok and (res and "works" or "wrong result")
                              or ("fails, " .. msg(res))))
   return
end

transfers[#transfers + 1] = {"function of numlu.blas", submodule}
for _, t in ipairs(transfers) do
   local ok, res = pcall(t[2])
   val.check(ok and res, "root/root " .. t[1] .. (ok and "" or ": "
                                                     .. msg(res)))
end

-- The lane uses the same image; plain require of a submodule in the lane
-- gives the table that required = {"numlu"} loaded; options belong to one
-- state
numlu.gcoptions{threshold = 1000}
local file = val.sep .. "numlu" .. val.suffix
local h = lanes.gen("*", opts, function()
   local nl = require("numlu")
   local l = require("numlu.linalg")
   local before = nl.gcoptions().threshold
   nl.gcoptions{threshold = 2000}
   return #require("valmod").images(file),
      l == nl.linalg and package.loaded["numlu.linalg"] == l, before,
      nl.gcoptions().threshold
end)()
local images, same, before, after = h[1], h[2], h[3], h[4]
val.check(images == 1 and same, "the lane uses the same image; require "
             .. "\"numlu.linalg\" there returns numlu.linalg")
val.check(before == 64 << 20 and after == 2000
             and numlu.gcoptions().threshold == 1000,
          "each state has its own options (lane " .. after .. ", main "
             .. numlu.gcoptions().threshold .. ")")
h = nil -- luacheck: ignore 311
val.collect()
val.check(numlu.memstats().live_buffers == 0, "no live buffer at the end")
