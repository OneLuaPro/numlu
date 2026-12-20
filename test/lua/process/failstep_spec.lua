-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- failstep_spec.lua - a failed process-wide step, no retry (task
-- bind-module, #233, #246; as a busted spec since test-lua, #249). Runs
-- in a process of its own against the test copy of the module, whose
-- process-wide step fails (src/binding/failstep/, test/lua/CMakeLists.txt).

require "nlspec"

local text = "numlu: loading failed in the process-wide step (the test "
   .. "step LNL_TEST_FAIL_STEP); it is not retried in this process"

local function requireError(name)
   local ok, msg = pcall(require, name)
   assert.is_false(ok, name)
   msg = tostring(msg)
   assert.matches(text, msg, 1, true)
   return msg
end

describe("a failed process-wide step", function()
   it("makes every require raise the same error", function()
      local first = requireError("numlu")
      assert.is_nil(package.loaded.numlu)
      local second = requireError("numlu")
      assert.equals(first, second)
      requireError("numlu.fft")
      assert.is_nil(package.loaded.numlu)
      assert.is_nil(package.loaded["numlu.fft"])
      -- the process-wide step comes before lcomplex (#247)
      assert.is_nil(package.loaded.lcomplex)
   end)
end)
