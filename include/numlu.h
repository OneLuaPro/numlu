/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** numlu.h - the public C API of numlu (doc/DESIGN.md, section 4;
** doc/API.md, section 18; manual page "The C API")
**
** Other C modules create and read numlu arrays through this header. They
** do not link against numlu.dll: numlu stores a table of functions in the
** Lua registry, numlu_import fetches it and checks its version, and every
** call goes through the table:
**
**   const numlu_CAPI *api = numlu_import(L);
**   api->checkArray(L, 1);
**
** The header needs only the headers of Lua 5.5 and compiles as C99 or
** later and as C++. It is the only header numlu installs.
**
** Every entry needs a few free slots on the Lua stack, which every C
** function has when Lua calls it (LUA_MINSTACK); idx is a stack index as
** in the Lua C API, also a negative one or an upvalue.
*/

#ifndef NUMLU_H
#define NUMLU_H

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
#include <lua.hpp>
extern "C" {
#else
#include <lua.h>
#include <lauxlib.h>
#endif

/* ---- Version ------------------------------------------------------------ */

/* The version of the function table, counted apart from the version of
   numlu. While the major version is 0 the table is provisional: every
   change raises the minor version, and a module runs only with the numlu
   whose numlu.h it was built with. From major version 1 on the table only
   grows at its end, and a module runs with every numlu of the same major
   version and at least its minor version. */
#define NUMLU_CAPI_MAJOR 0
#define NUMLU_CAPI_MINOR 3

/* The field of the Lua registry that holds the table, a light userdata;
   the name contains the major version */
#define NUMLU_CAPI_KEY "numlu.capi.0"

/* ---- Codes (fixed numbers, new ones are only appended) ------------------ */

/* dtypes. A bool element is one byte, 0 is false and every other value
   true; a complex element is two floats or doubles, the real part first,
   aligned like one of them. */
#define NUMLU_BOOL        0
#define NUMLU_INT8        1
#define NUMLU_UINT8       2
#define NUMLU_INT16       3
#define NUMLU_UINT16      4
#define NUMLU_INT32       5
#define NUMLU_UINT32      6
#define NUMLU_INT64       7
#define NUMLU_FLOAT32     8
#define NUMLU_FLOAT64     9
#define NUMLU_COMPLEX64  10
#define NUMLU_COMPLEX128 11

/* Return codes */
#define NUMLU_OK     0          /* success */
#define NUMLU_EINVAL 1          /* an invalid argument, an array that has
                                   been released with A:free() */
#define NUMLU_ENOMEM 2          /* not enough memory */

/* Flags of an array */
#define NUMLU_READONLY 0x1u     /* the elements must not be written */

/* ---- Description of an array -------------------------------------------- */

/* Filled by info and bufferInfo. The caller sets size = sizeof(numlu_Info)
   before the call; numlu fills at most that many bytes, so a later version
   can append fields. The pointers belong to numlu: never free them. Those
   from info are valid only as long as the comment above info says, those
   from bufferInfo until the handle is released. */
typedef struct numlu_Info {
  size_t size;                  /* set by the caller */
  void *data;                   /* the element with index 1 in all axes */
  int32_t dtype;                /* NUMLU_BOOL ... NUMLU_COMPLEX128 */
  int32_t ndim;                 /* number of axes, at least 1 */
  const int64_t *shape;         /* ndim lengths; a length may be 0 */
  const int64_t *strides;       /* ndim strides in bytes, multiples of the
                                   element size; also negative or 0 */
  uint32_t flags;               /* NUMLU_READONLY or 0; ignore other
                                   bits */
} numlu_Info;

/* ---- A held array ------------------------------------------------------- */

/* The handle that retain returns; its content is numlu's own */
typedef struct numlu_Buffer numlu_Buffer;

/* ---- The function table ------------------------------------------------- */

/* The first three fields keep their place in every version. */
typedef struct numlu_CAPI {
  int32_t major;                /* NUMLU_CAPI_MAJOR of the loaded numlu */
  int32_t minor;                /* its NUMLU_CAPI_MINOR */
  size_t size;                  /* its sizeof(numlu_CAPI) */

  /* 1 if the value at idx is a numlu array, otherwise 0; never raises an
     error. A view is an array too, and so is an array that has been
     released with A:free(). On an array that was just received from
     another lane it may run the collector. */
  int32_t (*testArray)(lua_State *L, int idx);

  /* Raises the error of luaL_checkudata ("bad argument #1 to 'f'
     (numlu.array expected, got number)") if the value at idx is no numlu
     array; otherwise like testArray. */
  void (*checkArray)(lua_State *L, int idx);

  /* THE SAFE ORDER. The pointers that info fills in (data, shape, strides)
  ** are valid only
  **   - as long as the array is on the Lua stack, and
  **   - until the next call that can allocate Lua memory or run the
  **     collector.
  ** A collector step runs the finalizers of dead objects, and a finalizer
  ** may call A:free() on the very array. Such calls are every lua_push...
  ** and lua_new... that creates an object, luaL_Buffer, luaL_error,
  ** numlu_import, create, fromForeign, lowMemory, retain, and checkArray
  ** and testArray on an array that was just received from another lane. So
  ** a C function works in this order:
  **   1. check ALL arguments (checkArray, luaL_check...);
  **   2. create ALL outputs and Lua objects (create, fromForeign,
  **      lua_newtable, ...);
  **      copy the numbers needed for that (dtype, ndim, a length) out of
  **      an earlier info, do not keep its pointers;
  **   3. then call info and compute with the pointers, without any such
  **      call in between.
  ** Or, if it has to allocate while it reads an array: hold the array with
  ** retain and use the pointers of bufferInfo, which no collection can
  ** touch, until release. An error that Lua raises in between would leave
  ** the handle behind, so keep it in a userdata whose __gc releases it.
  */

  /* Describes the array at idx in *out. Returns NUMLU_OK, or NUMLU_EINVAL
     if idx holds no array, if the array has been released, or if
     out->size is smaller than numlu_Info was in the first version. After
     NUMLU_EINVAL the pointers in *out are NULL and ndim is 0, except when
     out->size was too small: then *out is unchanged. Never raises an
     error and never runs the collector. */
  int32_t (*info)(lua_State *L, int idx, numlu_Info *out);

  /* Pushes a new array and returns the pointer to its first element. The
     elements lie contiguous in column order (Fortran order: the first
     index runs fastest) and are undefined: write all of them before Lua
     sees the array. The pointer is never NULL, also without elements, and
     stays valid while the array is on the stack and Lua has not got it.
     dtype is a code above, ndim at least 1 (numlu's limit is 32), shape
     holds ndim lengths >= 0; create copies shape first, so the shape of an
     info may be passed directly. May run the collector: pointers fetched
     with info before it may be invalid. Raises an error for an invalid
     argument and if there is not enough memory. */
  void *(*create)(lua_State *L, int32_t dtype, int32_t ndim,
                  const int64_t *shape);

  /* Pushes a new array on memory of the module, without a copy, for
  ** example the buffer of a measuring device.
  **
  ** Ownership: numlu owns the memory from the call on. It calls
  ** release(data, ctx) exactly once, with the very data and ctx of this
  ** call: when the last reference to the memory is gone (the array, every
  ** view of it, clones in other lanes), or, if fromForeign raises an
  ** error, before it raises. So the module never releases the memory
  ** itself after the call, and does not touch it after an error.
  ** release may run in any thread, inside Lua's collector and when a Lua
  ** state is closed: it must not touch Lua or call an entry of this
  ** table. numlu keeps the module that contains release loaded until the
  ** process ends. release may be NULL for memory that is never released;
  ** if data lies in a module (a static array), that module stays loaded
  ** instead.
  **
  ** The elements: data points to the element with index 1 in all axes; it
  ** must not be NULL, also without elements, and must be aligned for the
  ** base type of dtype (complex128: like double). dtype, ndim and shape
  ** are as for create. strides holds ndim strides in bytes, multiples of
  ** the element size; NULL means contiguous in column order. A negative
  ** stride is allowed: the other elements then lie below data. Stride 0
  ** on an axis longer than 1 shows one element several times and needs
  ** NUMLU_READONLY. shape and strides are copied first; they may come from
  ** an info or lie in memory that release frees.
  **
  ** flags is 0, or NUMLU_READONLY for memory that Lua must not write; that
  ** holds for every view of the array too. The module may go on reading and
  ** writing the memory while the array lives, but numlu takes no lock.
  **
  ** The bytes from the lowest to the highest element count for numlu's
  ** collection threshold like the memory of its own arrays, so that
  ** dropped arrays are collected in time. May run the collector: pointers
  ** fetched with info before it may be invalid. Raises an error for an
  ** invalid argument and if there is not enough memory. */
  void (*fromForeign)(lua_State *L, void *data, int32_t dtype,
                      int32_t ndim, const int64_t *shape,
                      const int64_t *strides, uint32_t flags,
                      void (*release)(void *data, void *ctx), void *ctx);

  /* Runs a full collection, for a module whose own allocation has failed:
     arrays that Lua no longer uses give up their memory, so the module can
     try again. Also runs while the script has stopped the collector.
     Returns 1, or 0 if the collection could not run (inside a finalizer);
     never raises an error. Pointers fetched with info before it may be
     invalid: fetch them again. */
  int32_t (*lowMemory)(lua_State *L);

  /* Holds the array at idx beyond the call: returns a handle that keeps the
  ** memory of its elements until release(handle), whatever happens to the
  ** array in Lua (collected, given up with A:free(), its Lua state
  ** closed). The handle has its own copy of the description: data pointer,
  ** dtype, shape, strides and flags as they are now. The elements are not
  ** copied: whoever writes to them, through another array on the same
  ** memory or through the handle, changes them for all, and numlu takes no
  ** lock, so while one thread writes them no other may read them.
  **
  ** The caller owns the handle and releases it exactly once. Every call
  ** gives a new handle, also for the same array. Raises the error of
  ** checkArray if idx holds no array, and an error if the array has been
  ** released or if there is not enough memory; there is no handle then.
  ** Pushes nothing. May run the collector: pointers fetched with info
  ** before it may be invalid. */
  numlu_Buffer *(*retain)(lua_State *L, int idx);

  /* Describes the held array in *out, as info does; out->size is set by
     the caller. The pointers (data, shape, strides) are valid until
     release(h). Returns NUMLU_OK, or NUMLU_EINVAL if h is NULL (then the
     pointers in *out are NULL and ndim is 0) or if out->size is too small
     (then *out is unchanged). Needs no Lua state and runs in any thread,
     also in several at once. Do not write to the elements if flags has
     NUMLU_READONLY. */
  int32_t (*bufferInfo)(const numlu_Buffer *h, numlu_Info *out);

  /* Gives up a handle of retain; h and the pointers of its bufferInfo are
     invalid afterwards. Frees the memory of the elements if nothing else
     refers to it any more; for memory of fromForeign that calls its release
     callback, in this thread. Needs no Lua state and runs in any thread,
     also after the Lua state of retain has been closed. NULL does
     nothing. */
  void (*release)(numlu_Buffer *h);
} numlu_CAPI;

/* ---- Import ------------------------------------------------------------- */

/* Returns the function table. Runs require "numlu" if numlu is not loaded
   in this Lua state, takes the table from the registry and checks that its
   major version is the one of this header, its minor version sufficient
   (while the major version is 0: the same) and the table large enough;
   raises an error otherwise. Call it in luaopen_<module>, or when the
   module first meets an array. The table is constant and stays valid until
   the process ends, in every Lua state and thread. Leaves the stack as it
   was; may run the collector. */
static inline const numlu_CAPI *numlu_import(lua_State *L) {
  const numlu_CAPI *api;
  int same;
  lua_getfield(L, LUA_REGISTRYINDEX, NUMLU_CAPI_KEY);
  if (lua_touserdata(L, -1) == NULL) {
    lua_pop(L, 1);
    lua_getglobal(L, "require");
    lua_pushliteral(L, "numlu");
    lua_call(L, 1, 0);
    lua_getfield(L, LUA_REGISTRYINDEX, NUMLU_CAPI_KEY);
  }
  api = (const numlu_CAPI *)lua_touserdata(L, -1);
  lua_pop(L, 1);
  if (api == NULL) {
    luaL_error(L, "the loaded numlu has no C API of major version %d; "
               "rebuild this module with the numlu.h of that numlu",
               NUMLU_CAPI_MAJOR);
    return NULL;                /* not reached */
  }
#if NUMLU_CAPI_MAJOR == 0
  same = api->minor == NUMLU_CAPI_MINOR;
#else
  same = api->minor >= NUMLU_CAPI_MINOR;
#endif
  if (api->major != NUMLU_CAPI_MAJOR || !same
      || api->size < sizeof(numlu_CAPI))
    luaL_error(L, "this module needs version %d.%d of numlu's C API, the "
               "loaded numlu has %d.%d; rebuild the module with the "
               "numlu.h of that numlu", NUMLU_CAPI_MAJOR, NUMLU_CAPI_MINOR,
               (int)api->major, (int)api->minor);
  return api;
}

#if defined(__cplusplus)
}
#endif

#endif /* NUMLU_H */
