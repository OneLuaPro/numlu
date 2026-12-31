-- numlu - N-D arrays for Lua
-- Copyright (c) 2026 The OneLuaPro project authors
-- SPDX-License-Identifier: MIT
-- See LICENSE for the full text.

-- Check of the ldoc documentation (task doc-base, design #250), run by the
-- CTest test test_doc with the Lua of LUA_HINTS; plain Lua 5.5, no
-- modules:
--   lua -E check_doc.lua <doc> <config.ld> <source dir> <list> <gen doc>
-- <doc> is the output of ldoc, <config.ld> its configuration, <list> a
-- file with one path per line: every source file that may hold ldoc
-- blocks and every manual page (CMake globs them and writes the list, so
-- that the command line does not grow with the sources); <gen doc> is the file
-- with the blocks of the elementwise functions in the build directory,
-- which config.ld takes from the environment variable NUMLU_GEN_DOC (design
-- #272). It checks that
--   1. config.ld names exactly the files with ldoc blocks in <list>
--      (a C file with a line "/***", a Lua file with a line "---"), and
--      exactly the manual pages, and that every file it names exists;
--   2. every page of a manual page and of a module (@module) exists, and
--      every one is reached from index.html through the links;
--   3. every relative link of a page reached leads to a file that exists,
--      and its fragment, if any, to an id or a name in that page;
--   4. no page holds the source directory or the output directory (no
--      path of the build machine), an unresolved reference ("@{" or the
--      "???" that ldoc writes for one) or, outside <pre>,
--      a backtick (a code span that markdown did not close) or a pipe
--      table (which ldoc's markdown leaves as text).
-- Each failure is a line "check_doc: <what>"; the exit code is 1 if any.

local docDir, configPath, srcDir, listPath = arg[1], arg[2], arg[3], arg[4]
local genDoc = arg[5]
if not genDoc then
   io.stderr:write("usage: lua check_doc.lua <doc> <config.ld> <source dir>",
                   " <list> <gen doc>\n")
   os.exit(2)
end

local failures = 0
local function fail(fmt, ...)
   failures = failures + 1
   io.write("check_doc: ", string.format(fmt, ...), "\n")
end

local function readFile(name)
   local f = io.open(name, "rb")
   if not f then return nil end
   local s = f:read("a")
   f:close()
   return s
end

-- "a/b/../c" -> "a/c"; separators are "/" (CMake passes such paths)
local function normalize(p)
   p = p:gsub("\\", "/")
   local lead = p:match("^/") and "/" or ""
   local parts = {}
   for part in p:gmatch("[^/]+") do
      if part == ".." and #parts > 0 and parts[#parts] ~= ".." then
         parts[#parts] = nil
      elseif part ~= "." then
         parts[#parts + 1] = part
      end
   end
   return lead .. table.concat(parts, "/")
end

local function dirname(p)
   return p:match("^(.*)/[^/]*$") or "."
end

docDir = normalize(docDir)
srcDir = normalize(srcDir)
local configDir = dirname(normalize(configPath))

-- 1. config.ld against the files ------------------------------------------

local configText = readFile(configPath)
if not configText then
   fail("cannot read %s", configPath)
   os.exit(1)
end
-- what ldoc's import('os') gives config.ld
local fakeOs = {getenv = function(name)
   return name == "NUMLU_GEN_DOC" and genDoc or nil
end}
local config = {import = function(name)
   return name == "os" and fakeOs or nil
end}
local chunk, err = load(configText, "=config.ld", "t", config)
if not chunk then
   fail("%s", err)
   os.exit(1)
end
chunk()

-- the names of config.ld relative to its directory, the generated file
-- with its absolute path -> normalized paths
local function configList(key)
   local list, set = {}, {}
   for _, name in ipairs(config[key] or {}) do
      local p = name == genDoc and normalize(name)
         or normalize(configDir .. "/" .. name)
      list[#list + 1] = p
      if set[p] then fail("config.ld names %s twice in %s", name, key) end
      set[p] = true
      if not readFile(p) then
         fail("config.ld names %s in %s, which does not exist", name, key)
      end
   end
   return list, set
end
local sources, sourceSet = configList("file")
local topics, topicSet = configList("topics")

-- a line that begins an ldoc block: "---" or "/***", not a line of dashes
-- or stars
local function hasLdocBlock(path, text)
   local open = path:match("%.lua$") and "%-%-%-[^%-]" or "/%*%*%*[^%*/]"
   text = "\n" .. text
   return text:find("\n" .. open) ~= nil
end

local listText = readFile(listPath)
if not listText then
   fail("cannot read %s", listPath)
   os.exit(1)
end
local nfiles = 0
for line in listText:gmatch("[^\r\n]+") do
   nfiles = nfiles + 1
   local p = normalize(line)
   local text = readFile(p)
   if not text then
      fail("cannot read %s", p)
   elseif p:match("/doc/ldoc/manual/[^/]+%.md$") then
      if not topicSet[p] then
         fail("%s is not in topics of config.ld", p)
      end
   elseif hasLdocBlock(p, text) and not sourceSet[p] then
      fail("%s has ldoc blocks but is not in file of config.ld", p)
   end
end

-- 2. the pages that must exist --------------------------------------------

local expected = {}
for _, p in ipairs(topics) do
   expected[#expected + 1] = "manual/" .. p:match("[^/]+$") .. ".html"
end
for _, p in ipairs(sources) do
   local text = readFile(p) or ""
   local module = text:match("@module%s+([%w_.]+)")
   if module then
      expected[#expected + 1] = "modules/" .. module .. ".html"
   end
end

-- 3. links, from index.html on --------------------------------------------

local pages = {}     -- relative page name -> text, for the pages reached
local queue = {"index.html"}
local idCache = {}

local function idsOf(page)
   if not idCache[page] then
      local ids = {}
      local text = pages[page] or readFile(docDir .. "/" .. page) or ""
      for id in text:gmatch('%sid%s*=%s*"([^"]*)"') do ids[id] = true end
      for id in text:gmatch('%sname%s*=%s*"([^"]*)"') do ids[id] = true end
      idCache[page] = ids
   end
   return idCache[page]
end

local checks = {}    -- "page#fragment" -> page that links to it
while #queue > 0 do
   local page = table.remove(queue, 1)
   if pages[page] == nil then
      local text = readFile(docDir .. "/" .. page)
      if not text then
         fail("%s does not exist", page)
         pages[page] = false
      else
         pages[page] = text
         for target in text:gmatch('%shref%s*=%s*"([^"]*)"') do
            if not target:match("^%a[%w+.-]*:") then -- not http:, mailto:
               local file, frag = target:match("^([^#]*)#?(.*)$")
               local dest = page
               if file ~= "" then
                  dest = normalize(dirname(page) .. "/" .. file)
               end
               if dest:match("^%.%./") or dest:match("^/") then
                  fail("%s links outside the documentation: %s", page,
                       target)
               elseif dest:match("%.html$") then
                  queue[#queue + 1] = dest
                  if frag ~= "" then
                     checks[dest .. "#" .. frag] = page
                  end
               elseif not readFile(docDir .. "/" .. dest) then
                  fail("%s links to %s, which does not exist", page, target)
               end
            end
         end
      end
   end
end
for key, from in pairs(checks) do
   local page, frag = key:match("^(.-)#(.*)$")
   if pages[page] and not idsOf(page)[frag] then
      fail("%s links to %s#%s, which has no such id", from, page, frag)
   end
end
for _, page in ipairs(expected) do
   if not pages[page] then
      fail("%s is not reached from index.html", page)
   end
end

-- 4. contents --------------------------------------------------------------

local n = 0
for page, text in pairs(pages) do
   if text then
      n = n + 1
      for _, dir in ipairs{srcDir, docDir} do
         local win = dir:gsub("/", "\\")   -- the separators of Windows
         if text:find(dir, 1, true) or text:find(win, 1, true) then
            fail("%s holds the path %s", page, dir)
         end
      end
      -- ldoc writes "???" for a reference it cannot resolve
      if text:find("@{", 1, true) or text:find("???", 1, true) then
         fail("%s holds an unresolved reference (@{ or ???)", page)
      end
      -- ldoc's markdown ends a code span at the end of the line: a
      -- backtick left outside <pre> is a span broken across two lines
      local prose = text:gsub("<pre.-</pre>", "")
      if prose:find("`", 1, true) then
         fail("%s holds a stray backtick (a code span across a line break?)",
              page)
      end
      -- nor does it know pipe tables: they stay text
      if prose:find("|---", 1, true) then
         fail("%s holds a pipe table (use <table>)", page)
      end
   end
end

io.write(string.format("check_doc: %d files, %d pages, %d expected, "
                       .. "%d failures\n", nfiles, n, #expected, failures))
os.exit(failures == 0 and 0 or 1)
