-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- foreign_spec.lua - another table in package.loaded["numlu"] (task
-- bind-module, #223, #246; as a busted spec since test-lua, #249). Needs
-- a process in which numlu was never loaded, so CTest runs it on its own
-- (test/lua/CMakeLists.txt).

require "nlspec"

describe("a foreign table in package.loaded['numlu']", function()
   it("is refused by a submodule", function()
      assert.is_nil(package.loaded.numlu)
      package.loaded.numlu = {}
      local ok, msg = pcall(require, "numlu.linalg")
      assert.is_false(ok)
      assert.matches("numlu.linalg: package.loaded[\"numlu\"] is not the "
                        .. "module table of numlu", msg, 1, true)
      package.loaded.numlu = nil
      local linalg = require "numlu.linalg"
      assert.equals(linalg, package.loaded.numlu.linalg)
   end)
end)
