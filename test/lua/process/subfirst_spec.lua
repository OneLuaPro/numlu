-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- subfirst_spec.lua - require "numlu.linalg" before require "numlu"
-- (task bind-module, #223, #246; as a busted spec since test-lua, #249).
-- Needs a process in which numlu was never loaded, so CTest runs it on
-- its own (test/lua/CMakeLists.txt).

require "nlspec"

describe("a submodule before the core", function()
   it("loads the core with it", function()
      assert.is_nil(package.loaded.numlu)
      local linalg = require "numlu.linalg"
      assert.is_table(linalg)
      local numlu = package.loaded.numlu
      assert.is_table(numlu)
      assert.equals(linalg, rawget(numlu, "linalg"))
      assert.equals(numlu, require "numlu")
      assert.equals(numlu.fft, require "numlu.fft")
      local ok, msg = pcall(function() return linalg.zeross end)
      assert.is_false(ok)
      assert.matches("numlu.linalg.zeross does not exist", msg, 1, true)
   end)
end)
