-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes: how the main state has to load the module so that lanes can
-- transfer its arrays (design section 6). lanes finds the metatable and
-- its functions in every state by name; the name comes from where lanes
-- first saw them.
--   lanes       lanes.configure, then lanes.require("rbuf")
--   plain       lanes.configure, then require("rbuf")
--   before      require("rbuf"), then lanes.configure
--   before-lr   as before, then lanes.require("rbuf") as well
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

local order, case = arg[1] or "lanes", arg[2] or "send"
local lanes, rbuf
if order == "before" or order == "before-lr" then
   rbuf = require("rbuf")
   lanes = require("lanes").configure()
   if order == "before-lr" then
      lanes.require("rbuf")
   end
elseif order == "plain" then
   lanes = require("lanes").configure()
   rbuf = require("rbuf")
else
   lanes = require("lanes").configure()
   rbuf = lanes.require("rbuf")
end

local linda = lanes.linda()
local gen = lanes.gen("*", {required = {"rbuf"}}, function(mode, l, a)
   local r = require("rbuf")
   if mode == "arg" then
      return a:sum()
   elseif mode == "ret" then
      return r.new(2)
   elseif mode == "lsend" then
      l:send("k", r.new(2))
      return true
   else
      local _, v = l:receive(1, "k")
      return v:sum()
   end
end)

local ok, res = pcall(function()
   if case == "send" then
      return linda:send("k", rbuf.new(3)) and 6
   elseif case == "lrecv" then
      linda:send("k", rbuf.new(3))
      local h = gen("lrecv", linda)
      local done, v = h:join()
      return done and v or error(v, 0)
   elseif case == "arg" then
      return gen("arg", nil, rbuf.new(3))[1]
   elseif case == "ret" then
      return gen("ret")[1]:sum()
   else
      assert(gen("lsend", linda)[1])
      local _, v = linda:receive(1, "k")
      return v:sum()
   end
end)

local works = ok and (res == 6 or res == 3)
-- Only lanes.require after lanes.configure is expected to work; "before"
-- passes a send to a Linda, which stays inside the main state's names
local expected = order == "lanes" or order == "before-lr"
   or (case == "send" and order == "before")
local detail = works and "works"
   or ("error: " .. tostring(res):gsub("^.-:%d+: ", ""):sub(1, 80))
print(string.format("%s %-9s %-5s %s", works == expected and "OK  " or "FAIL",
                    order, case, detail))
