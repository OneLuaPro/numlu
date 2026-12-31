-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes: process exit while arrays are still in a Linda (sent, in a
-- record, in a slot set with linda:set) and optionally in a lane that
-- waits on a Linda (design section 6). The keeper copies are finalized
-- when lanes closes its keeper states, after the main state has started
-- to close; numlu is pinned, so their __gc is still there. The arrays lie
-- on memory of fowner, whose release callback counts, and fowner prints
-- the counts to stderr at exit (fowner.exitreport), after lua_close.
--   end     the script ends (lua.c calls lua_close)
--   close   os.exit(0, true)
--   exit    os.exit(0): no lua_close, the buffers stay until the OS
--           takes the memory back
--   lane    as "end", plus a lane blocked in linda:receive that holds an
--           array; lanes cancels it at shutdown
--
-- Usage: lua lanes_exit.lua <end|close|exit|lane>
-- The runner checks the exit code and the line "fowner at exit: ...".

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local how = arg[1] or "end"
local lanes = require("lanes").configure()
local numlu = lanes.require("numlu")
local fowner = require("fowner")
fowner.exitreport()

local function new()
   return fowner.make{shape = {4}}
end

local linda = lanes.linda()
linda:send("plain", new())
linda:send("record", {data = new(), t = 1})
linda:set("slot", new())
if how == "lane" then
   local h = lanes.gen("*", {required = {"numlu"}}, function(l, a)
      l:send("ready", true)
      l:receive("never")
      return a[1]
   end)(linda, new())
   assert(linda:receive(val.wait, "ready"), "the lane does not answer")
   _G.keepLane = h -- not collected before the shutdown
end
val.collect()
print(string.format("lanes_exit %s: live buffers before exit %d", how,
                    numlu.memstats().foreign_buffers))
io.stdout:flush()
if how == "close" then
   os.exit(0, true)
elseif how == "exit" then
   os.exit(0)
end
