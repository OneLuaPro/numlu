-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- val-lanes (design section 16): numlu's arrays between lanes, a runner
-- (valrun.lua) that starts every case in its own process, because each
-- needs its own lanes.configure. CTest: val_lanes. The scripts describe
-- the cases: lanes_transfer.lua, keeper_gc.lua, lanes_consumer.lua,
-- lanes_views.lua, lanes_errors.lua, lanes_require.lua, lanes_exit.lua.

local val = dofile((arg[0]:gsub("[^/\\]*$", "valrun.lua")))

val.start("val-lanes", "numlu", "fowner", "lanes_core")
local step, section = val.step, val.section

section("direct and through a Linda")
step("lanes_transfer.lua")

section("dead buffers in the keeper (ping-pong, 1 MB blocks)")
for _, threshold in ipairs{"-1", "0"} do
   for _, form in ipairs{"plain", "record", "set"} do
      step("keeper_gc.lua", threshold, form)
   end
end

section("consumers and forwarders (64 KB blocks, trigger 512 KB)")
for _, mode in ipairs{"reduce", "elements"} do
   step("lanes_consumer.lua", mode)
end
for _, variant in ipairs{"plain", "close", "record", "record-close",
                         "record-free", "touch"} do
   step("lanes_consumer.lua", "forward-" .. variant)
end

section("received views of a 32 MB array (trigger 1 MB)")
for _, how in ipairs{"views", "ranges"} do
   for _, heap in ipairs{"small", "large"} do
      step("lanes_views.lua", how, heap)
   end
end

section("error paths")
step("lanes_errors.lua", "-1")
step("lanes_errors.lua", "0")

section("loading the module")
for _, order in ipairs{"lanes", "plain", "before", "before-lr"} do
   for _, case in ipairs{"send", "lrecv", "arg", "lsend", "ret"} do
      step("lanes_require.lua", order, case)
   end
end

section("process exit with arrays in a Linda")
for _, how in ipairs{"end", "close", "lane", "exit"} do
   local out, code = step("lanes_exit.lua", how)
   local made, released, twice = out:match("fowner at exit: created (%d+)"
                                              .. ", released (%d+), "
                                              .. "twice (%d+)")
   local line = string.format("exit %-5s: exit code %s, %s of %s blocks "
                                 .. "released", how, code, released, made)
   if how == "exit" then
      val.info(line .. " (no lua_close)")
   else
      val.check(code == 0 and made == (how == "lane" and "4" or "3")
                   and released == made and twice == "0", line)
   end
end

val.finish()
