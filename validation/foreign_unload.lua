-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-foreign: the owner module and its last Lua state gone before the
-- last reference (design section 4, #56, #192, #227). fowner is loaded
-- only in a second Lua state, which creates a foreign array, passes it on
-- and closes; closing the state would unload fowner if numlu had not
-- pinned it, and the release or the reading below would then end the
-- process. The main state holds the last reference and drops it, or it
-- ends with the array in a Linda.
--   state-heap    valmod.instate: heap block with release callback
--   state-static  valmod.instate: static block of fowner, no callback
--   lane-return   a lane returns the array
--   lane-linda    a lane sends it through a Linda, the main state
--                 receives it after the lane has ended
--   keeper-exit   as lane-linda, but nobody receives it: the keeper copy
--                 is the last reference, finalized when lanes closes its
--                 keeper states at process exit
--   none          counter-check: the state makes no array of fowner, so
--                 its end unloads the module
--
-- Usage: lua foreign_unload.lua <case>
-- For keeper-exit the runner checks the line "fowner at exit: ..." on
-- stderr.

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local case = arg[1]
local lanes, numlu
if case:find("^lane") or case == "keeper-exit" then
   lanes = require("lanes").configure()
   numlu = lanes.require("numlu")
else
   numlu = require("numlu")
end
local valmod = require("valmod")

local function check(ok, msg)
   val.check(ok, case .. ": " .. msg)
end

local function images()
   return #valmod.images("fowner" .. val.suffix)
end

local X, linda
if case == "none" then
   X = valmod.instate([[
      assert(require("fowner").live() == 0)
      assert(#require("valmod").images("fowner") == 1)
      return require("numlu").ones(2)]])
   check(#X == 2 and images() == 0, "without an array of its memory "
            .. "fowner is unloaded with its state")
   return
elseif case == "state-heap" then
   X = valmod.instate('return require("fowner").make{shape = {5}}')
elseif case == "state-static" then
   X = valmod.instate('return require("fowner").make{shape = {5}, '
                         .. 'static = true}')
else
   linda = lanes.linda()
   local body = function(l, report)
      local fowner = require("fowner")
      if report then
         fowner.exitreport()
      end
      local A = fowner.make{shape = {5}}
      if l then
         l:send("array", A)
         return true
      end
      return A
   end
   -- join returns after the lane has closed its state
   local h = lanes.gen("*", {required = {"numlu"}}, body)(
      case ~= "lane-return" and linda or nil, case == "keeper-exit")
   local ok, res = h:join()
   check(ok == true, "the lane that loaded fowner has ended")
   X = res
   h = nil -- luacheck: ignore 311
end
check(package.loaded.fowner == nil and images() == 1,
      "fowner never loaded in the main state, its module still there")

if case == "keeper-exit" then
   X = nil -- luacheck: ignore 311
   val.collect()
   check(numlu.memstats().foreign_buffers == 1,
         "the array stays in the Linda until exit")
   _G.keepLinda = linda
   return
end
if case == "lane-linda" then
   local key
   key, X = linda:receive(0, "array")
   check(key == "array" and numlu.isarray(X),
         "received from the Linda after the lane ended")
end

check(val.sum(X) == 15, "the foreign memory is still there: sum 15")
X[1] = 100 -- the static block: seen by fowner.peek below
X = nil -- luacheck: ignore 311
val.collect()
check(numlu.memstats().foreign_buffers == 0,
      "last reference dropped, no foreign buffer live")

-- fowner in the main state: the same image, its counters show the block
local st = require("fowner").stats()
if case == "state-static" then
   check(require("fowner").peek() == 100 and st.created == 0,
         "same image after require: the static block holds the write")
else
   check(st.created == 1 and st.released == 1 and st.twice == 0
            and st.wrongdata == 0,
         "same image after require: 1 block created, released once")
   check(st.otherthread == (lanes and 1 or 0),
         lanes and "the callback ran in another thread than the "
            .. "allocation" or "the callback ran in the creating thread")
end
