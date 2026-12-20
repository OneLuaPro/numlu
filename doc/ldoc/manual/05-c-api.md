# The C API

Other C modules can create numlu arrays, read them and pass their data
without a copy, through the header `numlu.h`. A module does not link
against `numlu.dll`: numlu puts a table of function pointers into the Lua
registry when it is loaded, and the module fetches it with `numlu_import`.
The model is the C API capsule of NumPy.

**Status:** numlu is under development. The C API arrives with the tasks
`capi-base`, `capi-foreign` and `capi-retain`; the names and signatures on
this page are the proposal of the design (catalog section 18), which
`capi-base` settles. Until luaSGF has been ported to it, the table has the
major version 0 and is provisional: every change raises its minor version,
and a module must be built against the `numlu.h` of the numlu it runs with.

## Importing the table

`numlu.h` is installed into `include/` of the OneLuaPro prefix; it needs
only the headers of Lua. `numlu_import(L)` runs `require "numlu"`, takes the
table from the registry (key `"numlu.capi.0"`, with the major version in
the name) and checks its version and size; on a mismatch it raises a Lua
error. Every call goes through the table: `api->checkArray(L, 1)`. The
module `scale` of this page, with the function `l_scaled` of the example
below, keeps the table as an upvalue of its functions:

```c
#include <lua.h>
#include <lauxlib.h>

#include "numlu.h"

static const luaL_Reg funcs[] = {
  {"scaled", l_scaled},
  {NULL, NULL}
};

/* exported as the build of the module does it (on Windows through
   __declspec(dllexport)) */
int luaopen_scale(lua_State *L) {
  const numlu_CAPI *api = numlu_import(L);
  luaL_newlibtable(L, funcs);
  lua_pushlightuserdata(L, (void *)api);   /* the table as upvalue */
  luaL_setfuncs(L, funcs, 1);
  return 1;
}
```

Keeping the table as an upvalue, rather than in a global variable, keeps a
module that is loaded in several lanes at once free of data races.

## The entries

<table>
<tr><th>Entry</th><th>Purpose</th><th>On failure</th></tr>
<tr><td><code>testArray(L, idx)</code></td>
<td>1 if a numlu array is at <code>idx</code>, otherwise 0</td>
<td>returns 0</td></tr>
<tr><td><code>checkArray(L, idx)</code></td>
<td>like <code>testArray</code>, as <code>luaL_check…</code> does</td>
<td>Lua error</td></tr>
<tr><td><code>info(L, idx, &amp;info)</code></td>
<td>data pointer, dtype, ndim, shape, strides (in bytes) and flags of the
array at <code>idx</code></td>
<td>status code (<code>NUMLU_EINVAL</code> for an array given up with
<code>free()</code>)</td></tr>
<tr><td><code>create(L, dtype, ndim, shape)</code></td>
<td>a new array in column order, pushed on the stack; returns its data
pointer, the content is undefined</td>
<td>Lua error</td></tr>
<tr><td><code>fromForeign(L, data, …, release, ctx)</code></td>
<td>an array on memory of the module, released through
<code>release</code> at the last reference, in any thread</td>
<td>Lua error</td></tr>
<tr><td><code>lowMemory(L)</code></td>
<td>a full collection, for a module whose own allocation failed</td>
<td>returns 0 if the collector may not run</td></tr>
<tr><td><code>retain(L, idx)</code>, <code>bufferInfo(h, &amp;info)</code>,
<code>release(h)</code></td>
<td>hold the data of an array beyond the call, read them, give them up;
<code>bufferInfo</code> and <code>release</code> need no Lua state and run
in any thread</td>
<td>Lua error; status code; –</td></tr>
</table>

dtypes are the codes `NUMLU_BOOL` = 0, `NUMLU_INT8` … `NUMLU_UINT32`,
`NUMLU_INT64` = 7, `NUMLU_FLOAT32`, `NUMLU_FLOAT64` = 9, `NUMLU_COMPLEX64`,
`NUMLU_COMPLEX128` = 11; status codes `NUMLU_OK` = 0, `NUMLU_EINVAL` = 1,
`NUMLU_ENOMEM` = 2; the flag `NUMLU_READONLY` marks an array that must not
be written. Signatures use only fixed-width types (`int32_t`, `int64_t`);
the layout of an array stays hidden. The caller sets
`info.size = sizeof(numlu_Info)` before `info`, so that a module built
against an older `numlu.h` keeps working.

## Pointers and the collector

A pointer from `info` (data, shape, strides) stays valid only until the
module's next call that can allocate Lua memory or run the collector: a
collector step runs finalizers, and a finalizer may call `free()` on the
very array. Such calls are every `lua_push…` and `lua_new…` that creates an
object, `luaL_Buffer`, `luaL_error`, the entries `create`, `fromForeign` and
`lowMemory`, and `checkArray`, `testArray` and `retain` on an array that
was just received from another lane (numlu counts it for this state then,
see @{04-lanes.md|numlu and lanes}). `info` itself never runs the collector.

So a C function works in a safe order:

1. **Check all arguments** with `checkArray`, `testArray` and the
   `luaL_check…` functions.
2. **Create all outputs and Lua objects**: arrays with `create`, tables,
   strings. Copy the values you need for that (a length, the dtype) out of
   an `info` beforehand; do not keep its pointers.
3. **Then call `info`** and work with the pointers without allocating.

Or hold an input with `retain` and read it through the handle
(`bufferInfo`) while allocating, and give it up with `release`.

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

## Foreign memory and references beyond the call

`fromForeign` makes an array from memory that the module owns, such as the
buffer of a measuring device, without a copy. numlu owns it from the call
on: it calls `release(data, ctx)` exactly once, when the last array object
that refers to it is gone, in whichever thread, also when `fromForeign`
itself raises an error. The callback must not touch Lua. numlu pins the
module that contains the callback, so that it stays loaded until then.
Foreign bytes count for numlu's collection threshold like its own.

`retain` gives a handle with its own copy of data pointer, dtype, shape,
strides and flags. The data stay valid until `release(handle)`, which an
acquisition thread may call without a Lua state, long after the Lua call
has returned.
