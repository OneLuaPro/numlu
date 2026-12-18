-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-submodule: the core and its submodules in lanes (design sections
-- 4 and 6, #58, #210, #211). lanes passes a C function or the array
-- metatable by a name that each state takes from the modules it
-- registered (lanes.require in the main state, the "required" list of a
-- lane), so both sides must register the same modules.
--
-- Usage: lua submodule_lanes.lua detail
--          lanes.require "subval" and required = {"subval"}: every way
--          of passing arrays and functions, one image, per-state records
--        lua submodule_lanes.lua <main> <lane>
--          main: root (lanes.require "subval"), plain (lanes.require
--          "subval", then a plain require "subval.linalg"), sub
--          (lanes.require "subval.linalg"), both (lanes.require of the
--          two, in this order); lane: root
--          (required = {"subval"}), sub ({"subval.linalg"}), both
--          ({"subval", "subval.linalg"}), none (the lane body calls
--          require itself); one line: the transfers work or fail as
--          expected (they work for root/root, plain/root and
--          both/both)
-- Prints one line per check (OK/FAIL) or measurement (INFO).

local mode, laneload = arg[1] or "detail", arg[2]
local lanes = require("lanes").configure()
local s, l
if mode == "sub" then
   l = lanes.require("subval.linalg")
   s = package.loaded.subval
else
   s = lanes.require("subval")
   if mode == "both" then
      lanes.require("subval.linalg")
   elseif mode == "plain" then
      assert(require("subval.linalg") == s.linalg)
   end
   l = s.linalg
end

local opts = {}
if mode == "detail" or laneload == "root" then
   opts.required = {"subval"}
elseif laneload == "sub" then
   opts.required = {"subval.linalg"}
elseif laneload == "both" then
   opts.required = {"subval", "subval.linalg"}
end

-- Seconds a Linda waits; short where the transfer is expected to fail
local wait = mode == "detail" and 5 or 1

local function msg(err)
   return (tostring(err):gsub("^.-:%d+: ", ""):sub(1, 90))
end

-- The transfers; each returns true or raises
local transfers = {
   {"arg", function()   -- an array as a lane argument
      local h = lanes.gen("*", opts, function(a)
         return require("subval.linalg").dot(a, a)
      end)(s.new(3))
      return h[1] == 14
   end},
   {"upvalue", function()   -- C functions of core and submodule
      local new, dot = s.new, l.dot
      local h = lanes.gen("*", opts, function()
         local a = new(3)
         return dot(a, a)
      end)()
      return h[1] == 14
   end},
   {"ret", function()   -- a lane returns an array made by a submodule
      local h = lanes.gen("*", opts, function()
         local L = require("subval.linalg")
         return L.scale(require("subval").new(3), 2)
      end)()
      return h[1]:sum() == 12
   end},
   {"linda", function()   -- both directions through a Linda
      local linda = lanes.linda()
      local h = lanes.gen("*", opts, function()
         local _, a = linda:receive(wait, "in")
         linda:send("out", require("subval.linalg").scale(a, 3))
         return true
      end)()
      -- the lane is joined in every case, so that none is left running
      -- when the process ends
      local sent, err = pcall(linda.send, linda, "in", s.new(3))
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
      return s.isarray(r) and r:sum() == 18
   end},
}

if mode ~= "detail" then
   local works, first = true, nil
   for _, t in ipairs(transfers) do
      local ok, res = pcall(t[2])
      if not (ok and res) then
         works = false
         first = first or (t[1] .. ": " .. (ok and "wrong result"
                                                or msg(res)))
      end
   end
   collectgarbage()
   collectgarbage()
   local expected = ((mode == "root" or mode == "plain")
                     and laneload == "root")
      or (mode == "both" and laneload == "both")
   print(string.format("%s main %-4s lane %-4s %s",
                       works == expected and "OK  " or "FAIL", mode,
                       laneload, works and "all transfers work"
                          or ("fails, " .. first)))
   return
end

local function report(ok, text)
   print((ok and "OK   " or "FAIL ") .. text)
end

for _, t in ipairs(transfers) do
   local ok, res = pcall(t[2])
   report(ok and res, "root/root " .. t[1] .. (ok and "" or ": "
                                                  .. msg(res)))
end

-- The lane sees the same image, opens the core once and has its own
-- record; plain require of a submodule in the lane gives the table that
-- required = {"subval"} loaded
local main = s.info()
s.setoption(1)
local h = lanes.gen("*", opts, function()
   local S = require("subval")
   local L = require("subval.linalg")
   S.setoption(5)
   local i = S.info()
   return i.image, #S.images("subval"), i.state_core_opens, L.option(),
      L == S.linalg and package.loaded["subval.linalg"] == L
end)()
local image, images, opens, option, same = h[1], h[2], h[3], h[4], h[5]
report(image == main.image and images == 1,
       "the lane uses the same image (" .. tostring(image) .. ", "
          .. tostring(images) .. " loaded)")
report(opens == 1 and same,
       "luaopen_subval ran once in the lane; require \"subval.linalg\" "
          .. "there returns subval.linalg")
report(option == 5 and s.option() == 1,
       "each state has its own record (lane 5, main " .. s.option() .. ")")
h = nil -- luacheck: ignore 311
local now = s.info()
print(string.format("INFO %d state record(s), luaopen_subval ran %d "
                       .. "time(s), a submodule's luaopen %d time(s)",
                    now.state_records, now.core_opens, now.sub_opens))
report(now.core_opens == now.state_records,
       "luaopen_subval ran once per state")
collectgarbage()
collectgarbage()
report(s.info().live == 0, "0 live buffers at the end ("
          .. s.info().live .. ")")
