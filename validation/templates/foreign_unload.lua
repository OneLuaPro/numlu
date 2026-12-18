-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-foreign: the owner module unloaded before the last reference
-- (design section 4, #56, #192). fowner is loaded only in a second Lua
-- state, which creates a foreign array, passes it on and closes; closing
-- the state unloads fowner unless fval pinned it. The main state holds the
-- last reference and drops it, or it ends with the array in a Linda.
--   state-heap    fval.instate: heap block with release callback
--   state-static  fval.instate: static block of fowner, no callback
--   lane-return   a lane returns the array
--   lane-linda    a lane sends it through a Linda, the main state
--                 receives it after the lane has ended
--   keeper-exit   as lane-linda, but nobody receives it: the keeper copy
--                 is the last reference, finalized when lanes closes its
--                 keeper states at process exit
-- Modes:
--   pin     as numlu: the module is pinned, the callback runs
--   nopin   pinning off, fval's guard sees the module gone and skips the
--           callback (numlu has no such guard)
--   crash   pinning and guard off: the release calls into the unloaded
--           module, or the read touches its unmapped data; the process
--           must not reach the line "survived"
--
-- Usage: lua foreign_unload.lua <case> <pin|nopin|crash>
-- The runner checks the exit code and, for keeper-exit, the line
-- "fval at exit: ..." on stderr.

local case, mode = arg[1], arg[2]
local useLanes = case:find("^lane") or case == "keeper-exit"
local lanes, fval
if useLanes then
   lanes = require("lanes").configure()
   fval = lanes.require("fval")
else
   fval = require("fval")
end
fval.config{pin = mode == "pin", guard = mode == "nopin",
            exitreport = case == "keeper-exit", nocrashbox = true}

local function check(ok, msg)
   print(string.format("%s %s %s: %s", ok and "OK  " or "FAIL", case,
                       mode, msg))
end

local function collect()
   collectgarbage()
   collectgarbage()
end

-- Waits until only the main state has fval loaded, so the other state
-- is closed (fval counts its states)
local function waitClosed()
   local t = fval.clock()
   while fval.memstats().states > 1 and fval.clock() - t < 10 do
      collect()
      if lanes then
         lanes.sleep(0.001)
      end
   end
   if lanes then
      lanes.sleep(0.1) -- the rest of lua_close after fval's record
   end
   return fval.memstats().states == 1
end

local X, linda
if case == "state-heap" then
   X = fval.instate('return require("fowner").make{shape = {5}}')
elseif case == "state-static" then
   X = fval.instate('return require("fowner").make{shape = {5}, '
                       .. 'static = true}')
else
   linda = lanes.linda()
   local body = function(l)
      local fowner = require("fowner")
      local A = fowner.make{shape = {5}}
      if l then
         l:send("array", A)
         return true
      end
      return A
   end
   local h = lanes.gen("*", {required = {"fval"}}, body)(
      case ~= "lane-return" and linda or nil)
   X = h[1]
   if h.status ~= "done" then
      check(false, "lane status " .. tostring(h.status) .. ": "
               .. tostring(h[2]))
   end
   h = nil -- luacheck: ignore 311
end

check(waitClosed(), "the state that loaded fowner is closed")
check(package.loaded.fowner == nil, "fowner never loaded in the main state")

if case == "keeper-exit" then
   X = nil -- luacheck: ignore 311
   collect()
   print(string.format("%s %s: the array stays in the Linda until exit",
                       case, mode))
   _G.keepLinda = linda
   io.stdout:flush()
   return
end
if case == "lane-linda" then
   local key
   key, X = linda:receive(0, "array")
   check(key == "array" and fval.isarray(X),
         "received from the Linda after the lane ended")
end

local where, pinned = fval.where(X)
if mode == "pin" then
   check(where == "loaded" and pinned,
         "owner module still loaded (pinned), where = " .. where)
   check(X:sum() == 15, "the foreign memory is still there: sum 15")
   X[1] = 100 -- the static block: seen by fowner.peek below
elseif mode == "nopin" then
   check(where == "gone" and not pinned,
         "owner module unloaded, where = " .. where)
end
io.stdout:flush()

local m0 = fval.memstats()
if mode == "crash" then
   if case == "state-static" then
      print("reading static memory of the unloaded module")
      io.stdout:flush()
      X:sum()
   else
      print("dropping the last reference: release into the unloaded "
               .. "module")
      io.stdout:flush()
      X = nil -- luacheck: ignore 311
      collect()
   end
   print("survived")
   return
end
X = nil -- luacheck: ignore 311
collect()
local m1 = fval.memstats()
local isStatic = case == "state-static"
if mode == "pin" then
   check(m1.releases - m0.releases == (isStatic and 0 or 1)
            and m1.live_foreign == 0,
         isStatic and "static block dropped, no callback"
            or "last reference dropped, the callback ran once")
else
   check(m1.skipped - m0.skipped == (isStatic and 0 or 1)
            and m1.releases == m0.releases,
         isStatic and "static block dropped, no callback"
            or "callback skipped: the module was gone")
end

-- Load fowner in the main state: the same image if it was pinned (its
-- counters show the block), a new one if it was unloaded
local st = require("fowner").stats()
if mode == "pin" and not isStatic then
   check(st.created == 1 and st.released == 1 and st.twice == 0
            and st.wrongdata == 0,
         "same image after require: 1 block created, released once")
   check(st.otherthread == (useLanes and 1 or 0),
         useLanes and "the callback ran in another thread than the "
            .. "allocation" or "the callback ran in the creating thread")
elseif mode == "pin" then
   check(require("fowner").peek() == 100,
         "same image after require: the static block holds the write")
elseif isStatic then
   check(require("fowner").peek() == 1,
         "a new image after require: the static block starts at 1")
else
   check(st.created == 0 and st.released == 0,
         "a new image after require: counters start at 0")
end
