-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes: how the main state has to load the module so that lanes can
-- transfer its arrays (design section 6). lanes finds the metatable and
-- its functions in every state by name; the name comes from where lanes
-- first saw them.
--   lanes       lanes.configure, then lanes.require("numlu")
--   plain       lanes.configure, then require("numlu")
--   before      require("numlu"), then lanes.configure
--   before-lr   as before, then lanes.require("numlu") as well
-- Cases: send (main to a Linda), lrecv (a lane receives it), arg (lane
-- argument), lsend (a lane sends an array to the main state), ret (a lane
-- returns an array). Since the lanes fork dbba8ef a later lanes.require
-- also renames a module loaded before lanes.configure, so "before-lr"
-- works like "lanes", and a value that the caller cannot receive from a
-- lane raises a Lua error in the caller (with c78fb73, "ret" aborted the
-- process in every order but "lanes", and "before-lr" failed like
-- "before").
--
-- Usage: lua lanes_require.lua <order> <case>
-- Prints one line: OK (the transfer works, or fails with a Lua error as
-- the order predicts) or FAIL.

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))
local order, case = arg[1] or "lanes", arg[2] or "send"
local lanes, numlu
if order == "before" or order == "before-lr" then
   numlu = require("numlu")
   lanes = require("lanes").configure()
   if order == "before-lr" then
      lanes.require("numlu")
   end
elseif order == "plain" then
   lanes = require("lanes").configure()
   numlu = require("numlu")
else
   lanes = require("lanes").configure()
   numlu = lanes.require("numlu")
end

local linda = lanes.linda()
local gen = lanes.gen("*", {required = {"numlu"}}, function(mode, l, a)
   local r = require("numlu")
   if mode == "arg" then
      return a[1] + a[3]
   elseif mode == "ret" then
      return r.ones(2)
   elseif mode == "lsend" then
      l:send("k", r.ones(2))
      return true
   else
      local _, v = l:receive(1, "k")
      return v[1] + v[#v]
   end
end)

local ok, res = pcall(function()
   if case == "send" then
      return linda:send("k", numlu.seq(1, 3)) and 4
   elseif case == "lrecv" then
      linda:send("k", numlu.seq(1, 3))
      local h = gen("lrecv", linda)
      local done, v = h:join()
      return done and v or error(v, 0)
   elseif case == "arg" then
      return gen("arg", nil, numlu.seq(1, 3))[1]
   elseif case == "ret" then
      return gen("ret")[1][2]
   else
      assert(gen("lsend", linda)[1])
      local _, v = linda:receive(1, "k")
      return v[1] + v[#v]
   end
end)

local works = ok and (res == 4 or res == 2 or res == 1)
-- Only lanes.require after lanes.configure is expected to work; "before"
-- passes a send to a Linda, which stays inside the main state's names
local expected = order == "lanes" or order == "before-lr"
   or (case == "send" and order == "before")
local detail = works and "works"
   or ("error: " .. val.message(res):sub(1, 80))
val.check(works == expected, string.format("%-9s %-5s %s", order, case,
                                           detail))
