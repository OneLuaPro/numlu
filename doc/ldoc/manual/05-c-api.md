# The C API

Other C modules can create numlu arrays, read them and pass their data
without a copy, through the header `numlu.h`. A module does not link
against `numlu.dll`: numlu puts a table of function pointers into the Lua
registry when it is loaded, and the module fetches it with `numlu_import`.
The model is the C API capsule of NumPy.

**Status:** numlu is under development. The import and the entries
`testArray`, `checkArray`, `info`, `create`, `fromForeign` and `lowMemory`
are there; `retain`, `bufferInfo` and `release` on this page are planned and
come with the task `capi-retain`. Until luaSGF has been ported to it, the
table has the major version 0 and is provisional:
every change raises its minor version, and a module must be built against
the `numlu.h` of the numlu it runs with.

## Importing the table

`numlu.h` lies in `include/` of the OneLuaPro prefix, next to the headers of
Lua, the only ones it needs; it compiles as C99 or later and as C++. A
module includes it like this:

```c
#include <stdlib.h>

#include <lua.h>
#include <lauxlib.h>

#include "numlu.h"

#if defined(_WIN32)
#define SCALE_EXPORT __declspec(dllexport)
#else
#define SCALE_EXPORT __attribute__((visibility("default")))
#endif
```

`numlu_import(L)` runs `require "numlu"` if numlu is not loaded yet, takes
the table from the registry (key `"numlu.capi.0"`, with the major version in
the name) and checks its version and size; on a mismatch it raises a Lua
error that names both versions. Every call goes through the table:
`api->checkArray(L, 1)`. The module `scale` of this page, with the functions
`l_scaled` and `l_ramp` of the examples below, keeps the table as an upvalue
of its functions:

```c
static const luaL_Reg funcs[] = {
  {"scaled", l_scaled},
  {"ramp", l_ramp},
  {NULL, NULL}
};

SCALE_EXPORT int luaopen_scale(lua_State *L) {
  const numlu_CAPI *api = numlu_import(L);
  luaL_newlibtable(L, funcs);
  lua_pushlightuserdata(L, (void *)api);   /* the table as upvalue */
  luaL_setfuncs(L, funcs, 1);
  return 1;
}
```

Keeping the table as an upvalue, rather than in a global variable, keeps a
module that is loaded in several lanes at once free of data races. The table
is constant and the same in every Lua state, and it stays valid until the
process ends. A module that can do without numlu calls `numlu_import` only
when it first meets a userdata it does not know.

## The entries

<table>
<tr><th>Entry</th><th>Purpose</th><th>On failure</th></tr>
<tr><td><code>testArray(L, idx)</code></td>
<td>1 if a numlu array is at <code>idx</code> (a view and a released array
too), otherwise 0</td>
<td>returns 0</td></tr>
<tr><td><code>checkArray(L, idx)</code></td>
<td>like <code>testArray</code>, as <code>luaL_check…</code> does</td>
<td>Lua error</td></tr>
<tr><td><code>info(L, idx, &amp;info)</code></td>
<td>data pointer, dtype, ndim, shape, strides (in bytes) and flags of the
array at <code>idx</code></td>
<td>status code (<code>NUMLU_EINVAL</code> for an array given up with
<code>free()</code> and for no array)</td></tr>
<tr><td><code>create(L, dtype, ndim, shape)</code></td>
<td>a new array in column order, pushed on the stack; returns its data
pointer (never <code>NULL</code>), the content is undefined; copies
<code>shape</code> first</td>
<td>Lua error</td></tr>
<tr><td><code>fromForeign(L, data, dtype, ndim, shape, strides, flags,
release, ctx)</code></td>
<td>an array on memory of the module, without a copy, pushed on the stack;
numlu owns the memory from the call on and gives it back through
<code>release</code> at the last reference, in any thread</td>
<td>Lua error, after calling <code>release</code></td></tr>
<tr><td><code>lowMemory(L)</code></td>
<td>a full collection, for a module whose own allocation failed; returns
1</td>
<td>returns 0 if the collector may not run</td></tr>
<tr><td><code>retain(L, idx)</code>, <code>bufferInfo(h, &amp;info)</code>,
<code>release(h)</code></td>
<td>(planned) hold the data of an array beyond the call, read them, give
them up;
<code>bufferInfo</code> and <code>release</code> need no Lua state and run
in any thread</td>
<td>Lua error; status code; –</td></tr>
</table>

dtypes are the codes `NUMLU_BOOL` = 0, `NUMLU_INT8` … `NUMLU_UINT32`,
`NUMLU_INT64` = 7, `NUMLU_FLOAT32`, `NUMLU_FLOAT64` = 9, `NUMLU_COMPLEX64`,
`NUMLU_COMPLEX128` = 11; status codes `NUMLU_OK` = 0, `NUMLU_EINVAL` = 1,
`NUMLU_ENOMEM` = 2; the flag `NUMLU_READONLY` marks an array that must not
be written (and is the only flag so far; ignore bits you do not know, and
pass none). A
bool element is one byte, 0 is false and every other value true; a complex
element is two floats or doubles, the real part first. Signatures use only
fixed-width types (`int32_t`, `int64_t`); the layout of an array stays
hidden. The caller sets
`info.size = sizeof(numlu_Info)` before `info`, so that a module built
against an older `numlu.h` keeps working. When `info` returns
`NUMLU_EINVAL`, the pointers are `NULL` and `ndim` is 0. The memory belongs
to numlu: a module never frees a pointer it got, nor one that it gave to
`fromForeign`.

## Pointers and the collector

A pointer from `info` (data, shape, strides) stays valid only until the
module's next call that can allocate Lua memory or run the collector: a
collector step runs finalizers, and a finalizer may call `free()` on the
very array. Such calls are every `lua_push…` and `lua_new…` that creates an
object, `luaL_Buffer`, `luaL_error`, `numlu_import`, the entries `create`,
`fromForeign` and `lowMemory`, and `checkArray`, `testArray` and `retain`
on an array that was just received from another lane (numlu counts it for
this state then, see @{04-lanes.md|numlu and lanes}). `info` itself never runs the collector.

So a C function works in a safe order:

1. **Check all arguments** with `checkArray`, `testArray` and the
   `luaL_check…` functions.
2. **Create all outputs and Lua objects**: arrays with `create` or
   `fromForeign`, tables, strings. Copy the values you need for that (a length, the dtype) out of
   an `info` beforehand; do not keep its pointers.
3. **Then call `info`** and work with the pointers without allocating.

The pointer from `create` stays valid while the new array lies on the stack
and Lua has not got it, also when the function creates more objects.

With `capi-retain` there will be a second safe way: hold an input with
`retain`, read it through the handle (`bufferInfo`) while allocating, and
give it up with `release`.

## An example

`scale.scaled(x, f)` returns a new 1-D float64 array with the elements of
`x` times `f`; `x` may be any 1-D float64 array, also a view with a step.

```c
static int l_scaled(lua_State *L) {
  const numlu_CAPI *api = lua_touserdata(L, lua_upvalueindex(1));
  numlu_Info in;
  const char *x;
  double f, *y;
  int64_t n, i;

  /* 1. check all arguments */
  api->checkArray(L, 1);
  f = luaL_checknumber(L, 2);
  in.size = sizeof(numlu_Info);
  if (api->info(L, 1, &in) != NUMLU_OK)
    return luaL_argerror(L, 1, "the array was freed");
  if (in.dtype != NUMLU_FLOAT64 || in.ndim != 1)
    return luaL_argerror(L, 1, "1-D float64 array expected");
  n = in.shape[0];                    /* a value, not the pointer */

  /* 2. create the output; this may run the collector */
  y = api->create(L, NUMLU_FLOAT64, 1, &n);

  /* 3. fetch the pointers of the input again and work without
     allocating; strides are in bytes and may be negative */
  if (api->info(L, 1, &in) != NUMLU_OK)
    return luaL_argerror(L, 1, "the array was freed");
  x = in.data;
  for (i = 0; i < n; i++)
    y[i] = f * *(const double *)(x + i * in.strides[0]);
  return 1;
}
```

The first `info` only reads the dtype and the length; its pointers are not
used after `create`. If a finalizer freed `x` while `create` ran, the second
`info` reports it, and the function raises an error instead of reading freed
memory.

## Memory of the module

`fromForeign` makes an array of memory that the module owns, such as the
buffer of a measuring device, without a copy. `scale.ramp(n)` returns the
float64 vector 1, 2, …, `n` in a block that comes from the `malloc` of the
module:

```c
static void releaseBlock(void *data, void *ctx) {
  (void)ctx;                          /* the last argument of fromForeign */
  free(data);
}

static int l_ramp(lua_State *L) {
  const numlu_CAPI *api = lua_touserdata(L, lua_upvalueindex(1));
  int64_t n = luaL_checkinteger(L, 1), i;
  double *y;
  luaL_argcheck(L, n >= 1 && n <= 1 << 27, 1, "out of range");

  /* memory of this module; if there is none, dropped arrays may hold it:
     collect them and try again */
  y = malloc((size_t)n * sizeof(double));
  if (y == NULL && api->lowMemory(L))
    y = malloc((size_t)n * sizeof(double));
  if (y == NULL)
    return luaL_error(L, "not enough memory");
  for (i = 0; i < n; i++)
    y[i] = (double)(i + 1);

  /* from here on the block belongs to numlu, also if this raises */
  api->fromForeign(L, y, NUMLU_FLOAT64, 1, &n, NULL, 0, releaseBlock,
                   NULL);
  return 1;
}
```

**Ownership.** numlu owns the memory from the call on. It calls
`release(data, ctx)` exactly once, with the `data` and `ctx` of the call:
when the last reference to the memory is gone (the array, its views, its
clones in other lanes), or before `fromForeign` raises an error. So the
module never frees the block itself after the call, whatever happens; `ctx`
can hold what the callback needs to know. The callback runs in the thread
that drops the last reference, often inside Lua's collector or while a Lua
state is closed: it must not touch Lua or call an entry of the table. numlu
keeps the module that contains the callback loaded until the process ends,
also if the lane that loaded it has ended long before. For memory that is
never freed, such as a static array, `release` may be `NULL`; numlu then
keeps the module that contains `data` loaded.

**Layout.** `data` points to the element with index 1 in all axes and must be
aligned for its base type (`NUMLU_COMPLEX128` like `double`). It must not be
`NULL`, not even for an array without elements. `strides` is `NULL` for a
block in column order; otherwise it holds one stride in bytes per axis, a
multiple of the element size: `{8, 8 * m}` is a float64 matrix with `m` rows
in column order, `{8 * n, 8}` one with `n` columns stored by rows, as C code
often has it. A stride may be negative; the other elements then lie below
`data`. Stride 0 on an axis longer than 1 repeats one element and needs the
flag `NUMLU_READONLY`. `shape` and `strides` are copied before anything else
happens.

**Reading and writing.** With `NUMLU_READONLY` numlu refuses every write to
the array and to all its views; without it, `A[k] = v` writes into the memory
of the module. The module may use the memory while the array lives, but numlu
takes no lock: writing while another thread reads is a data race, as for any
memory.

**The collector.** Lua sees only the small array object. The bytes from the
lowest to the highest element therefore count for numlu's collection
threshold like the memory of numlu's own arrays (see `numlu.gcoptions`), and
`numlu.memstats` shows them as `foreign_bytes`. If an allocation of the
module fails nevertheless, or a device has only a few buffers, `lowMemory(L)`
runs a full collection, also while the script has stopped the collector, so
that arrays nobody uses any more give their memory back. It returns 0 if Lua
refuses the collection, inside a finalizer; pointers from `info` must be
fetched again afterwards.

## References beyond the call

This section describes entries that are planned.

`retain` gives a handle with its own copy of data pointer, dtype, shape,
strides and flags. The data stay valid until `release(handle)`, which an
acquisition thread may call without a Lua state, long after the Lua call
has returned.
