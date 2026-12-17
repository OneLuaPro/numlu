-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes: process exit while arrays are still in a Linda (sent, in a
-- record, in a slot set with linda:set) and optionally in a lane that
-- waits on a Linda (design section 6). The keeper copies are finalized
-- when lanes closes its keeper states, after the main state has started
-- to close; rbuf is pinned, so their __gc is still there. rbuf prints the
-- live buffers to stderr at exit (rbuf.exitreport), after lua_close.
--   end     the script ends (lua.c calls lua_close)
--   close   os.exit(0, true)
--   exit    os.exit(0): no lua_close, the buffers stay until the OS
--           takes the memory back
--   lane    as "end", plus a lane blocked in linda:receive that holds an
--           array; lanes cancels it at shutdown
--
-- Usage: lua lanes_exit.lua <end|close|exit|lane>
-- The runner checks the exit code and the line "rbuf at exit: ...".

local how = arg[1] or "end"
local lanes = require("lanes").configure()
local rbuf = lanes.require("rbuf")
rbuf.exitreport()

local linda = lanes.linda()
linda:send("plain", rbuf.new(4))
linda:send("record", {data = rbuf.new(4), t = 1})
linda:set("slot", rbuf.new(4))
if how == "lane" then
   local h = lanes.gen("*", {required = {"rbuf"}}, function(l, a)
      l:send("ready", true)
      l:receive("never")
      return a:sum()
   end)(linda, rbuf.new(4))
   linda:receive("ready")
   _G.keepLane = h -- not collected before the shutdown
end
for _ = 1, 4 do
   collectgarbage()
end
print(string.format("lanes_exit %s: live buffers before exit %d", how,
                    rbuf.memstats().live_buffers))
io.stdout:flush()
if how == "close" then
   os.exit(0, true)
elseif how == "exit" then
   os.exit(0)
end
