# numlu and lanes

numlu arrays pass between threads of
[lanes](https://github.com/OneLuaPro/lanes): as arguments and results of a
lane and through a Linda. This is numlu's way to parallel work, for example
one lane that acquires measurement data and another that evaluates them.
The data are not copied: both lanes share the memory of the array, and it
is freed when the last array object that refers to it is gone, in whichever
lane.

**Status:** numlu is under development. This page describes numlu as it is
designed. Arrays pass between lanes, and are counted as described below,
since the task `bind-lanes`, and functions such as `A:copy()` and `A:sum()`
work; others in the examples arrive with later tasks.

numlu needs the lanes of OneLuaPro, the fork
[OneLuaPro/lanes](https://github.com/OneLuaPro/lanes): it frees the copy that
a Linda keeps of an array. With an unchanged lanes from elsewhere, every
array sent through a Linda leaks its memory.

## Setting up

```lua
local lanes = require "lanes".configure()
local numlu = lanes.require "numlu"

local worker = lanes.gen("*", {required = {"numlu"}}, function(A)
   return A:sum()
end)

local A = numlu.ones(1000, 1000)
print(worker(A)[1])
```

- **Call `lanes.require "numlu"` after `lanes.configure`**, also when numlu
  was loaded before, for example by another module. lanes names the
  metatable of the arrays and its functions by where it finds them first;
  numlu loaded only before `lanes.configure`, or with a plain `require`
  after it, makes every transfer to or from a lane fail with a lanes error,
  also an array that a lane returns. A send through a Linda within the main
  state still works then, which hides the mistake until the first lane.
- **Put `"numlu"` into `required`** of every lane that receives or returns
  arrays, so that lanes loads numlu there before the transfer.
- **Only the name `numlu`** goes into `lanes.require` and `required`, never
  a submodule name such as `"numlu.linalg"`: lanes names the functions it
  finds after the module name it is given, and with a submodule name the
  two states name them differently, so transfers fail. A plain
  `require "numlu.linalg"` in the main state or in a lane is fine.
- **Complex values** (elements of complex arrays, results of reductions)
  are lcomplex values; they pass with `lanes.require "numlu"` alone, because
  numlu registers lcomplex through its field `numlu.complex`. A script that
  also calls `lanes.require "lcomplex"` gives them lcomplex's own name and
  must then add it to the lane: `required = {"numlu", "lcomplex"}`.

## Sharing memory

Two lanes that hold the same array write into the same memory. Writing
from several lanes at once, or writing in one lane while another reads, is
a data race and the responsibility of the script, as with NumPy and
threads. To be safe, pass `A:copy()`, or `A:readonly()`, a view through
which nothing can be written.

An array given up with `A:free()` can still be sent; the receiver gets an
equally unusable array, whose every use raises an error.

The random generators of `numlu.random.new` cannot be sent: sending one is
an error. Inside a table that goes through a Linda, with `convert_fallback`
set to `lanes.null` or `'decay'`, lanes skips that check and sends `nil`
instead without an error, so do not put generators into such tables.

## Memory of received arrays

Each Lua state, the main state and every lane, collects its own garbage.
numlu counts the bytes of the arrays a state creates and runs a full
collection of that state when they pass a threshold (`numlu.gcoptions`).
An array that a lane receives counts for the receiving state from its first
use there on: an element (`A[k]`, `A[k] = v`, `A(i, j)`), a slice, `#A`,
`A:size(k)`, a field such as `A.shape`, or a function of numlu that takes
it. Then the lane frees what it received and no longer needs, even if it
only reduces the arrays or reads a few elements.
`A:free()`, `<close>` and `numlu.isarray` do not count as a use.

### Forwarding lanes

An array that is received and never touched is not counted. A lane that
only forwards arrays (a dispatcher, a stage of a pipeline) calls nothing
from numlu and never collects, so it holds every block it passed on.
Release each one at once with `<close>`:

```lua
while true do
   local key, blk <close> = linda:receive("in")
   linda:send("out", blk)
end
```

For records in a table, release the array after the send:

```lua
local key, rec = linda:receive("in")
linda:send("out", rec)
local d <close> = rec.data
```

`<close>` and `free()` give up only this lane's reference; the receiver of
the send keeps its own.

### Large arrays and many tasks

Hand a large array to a worker once, and then send index ranges. Every
received array counts with the size of its whole memory block, also a
small view of a large array, because a small view can be the last
reference to the block. A worker that receives one view per task of an
array larger than the threshold therefore runs a full collection per task.
Send the array once, then send `{first, last}` and let the worker make its
views; a view costs only its small header.

### Lindas and the keeper

`linda:send` and `linda:receive` free the Linda's copy of an array as soon
as it is received. An array that `linda:set` overwrites, and one that stays
in the Linda after `linda:get`, is freed only by the collector of the
Linda's keeper state; with many large arrays there use
`lanes.configure{keepers_gc_threshold = 0}`. That runs a step of the
keeper's collector after every Linda operation, so the copy that the last
`set` dropped may wait for a few more operations; `linda:collectgarbage()`
frees it at once.

MKL's work memory of a thread is freed when the thread of a lane ends; a
script has nothing to do for it.

## Settings and the collector in a lane

- **A new lane starts with the default settings**: `numlu.printoptions` and
  `numlu.gcoptions` belong to each Lua state, so set them again in the lane
  if it needs other values. `numlu.config` is different: its settings apply
  to the whole process. The memory of released arrays that numlu keeps for
  the next ones (`keep_bytes`) serves all lanes together; with several lanes
  that use large temporary arrays at the same time, a higher limit pays.
- **A Linda call restarts a stopped collector.** lanes stops the collector
  during every Linda operation and restarts it afterwards. A lane that calls
  `collectgarbage("stop")` for a time-critical loop has to stop it again
  after each Linda call; while it is stopped, numlu runs no collection
  either.
- **Lane states collect incrementally.** Only `lua.exe` switches its main
  state to generational mode. A lane that makes many small arrays or views
  should call `collectgarbage("generational")` at its start: then their
  small objects die young and cheaply. With large temporary arrays both
  modes are fine.
- **A deprecation warning never appears in a lane**, because lanes creates
  its states without a warning function. Run a script once with `lua -W`,
  with the deprecated calls in the main state, before updating numlu.

## Finalizers and the end of a lane

- **A finalizer cannot rely on younger arrays still being usable.** Lua
  runs finalizers in the reverse order of marking, so the `__gc` of an
  object can run after an array it holds was already released; that array
  then raises an error. Save data explicitly before, or release them in
  order with `<close>`.
- **What a finalizer allocates while a lane ends stays allocated until the
  process ends**: arrays, also the result of `fft`, and generators of
  `random.new`, unless the finalizer releases them itself with `free()` or
  `<close>`. Lua never finalizes objects created while its state closes. Do
  such work before the lane ends, or release its results with `<close>`.
