/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nlport.h - the portability header of numlu (design sections 2 and 6;
** CONTRIBUTING.md, sections 4 and 7)
**
** Everything that differs between Windows (icx) and Linux (gcc, clang,
** icx) sits behind this header: the floating-point pragmas, export
** macros, atomics, the aligned allocation with its accounting, the once
** function, the thread-exit hook, entropy for random seeds, pinning of
** modules, the checked integer arithmetic, and the conversion of numbers
** to and from text and the texts of error codes (nltext.c). Every layer
** may include it; it knows neither Lua nor MKL. Every .c file of numlu
** includes it first, so that its floating-point pragma covers the whole
** file.
**
** Return values: the functions that can fail return 1 on success and 0 on
** failure; the overflow checks (nl_*Overflow, nl_toSize, nl_toI64) return
** 1 if the value does not fit, like the builtins of gcc and clang.
*/

#ifndef NLPORT_H
#define NLPORT_H

/* ---- Floating-point model (design #88, #109, #177, #184, #231) ---------
** The CMake switches set the model; the pragma below is the second
** safeguard (it does not hold under -ffp-contract=fast or icx's /Qfma).
** clang and icx (which also defines _MSC_VER on Windows) take the C
** pragma, an MSVC-style compiler its own; gcc gets neither, it warns on
** the C pragma and does not contract under -std=c11 anyway. Under
** fast-math NaN checks may be optimized away, so it stops the build. */
#if defined(__FAST_MATH__)
#error "numlu refuses fast-math: __FAST_MATH__ is defined (design #184)"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "numlu refuses fast-math: __FINITE_MATH_ONLY__ is 1 (design #184)"
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#if defined(__STDC_NO_ATOMICS__)
#error "numlu needs the C11 atomics of <stdatomic.h>"
#endif

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#if !defined(_WIN32)
#include <pthread.h>
#endif

/* numlu builds for 64-bit Windows and Linux only (design section 2); the
   checked conversions below rely on a 64-bit size_t */
_Static_assert(sizeof(size_t) == 8 && sizeof(void *) == 8,
               "numlu needs a 64-bit target");

/* ---- Export and inlining (G34, G59) -------------------------------------
** NL_EXPORT marks the luaopen_* functions, the only exported symbols
** (LUAMOD_API is not an export on Windows and only extern on Linux).
** Each of them only calls a static NL_NOINLINE function: icx with /Qax
** would otherwise export processor-specific copies of a function with
** vectorized loops. */
#if defined(_WIN32)
#define NL_EXPORT __declspec(dllexport)
#else
#define NL_EXPORT __attribute__((visibility("default")))
#endif

#if defined(_MSC_VER)
#define NL_NOINLINE __declspec(noinline)
#else
#define NL_NOINLINE __attribute__((noinline))
#endif

/* ---- Constants ------------------------------------------------------- */

/* pi, the double nearest to it (0x400921FB54442D18); glibc declares M_PI
   only outside strict C11, so numlu never uses it (G37) */
#define NL_PI 3.141592653589793238462643383279502884

/* log2(e), the double nearest to it (0x3FF71547652B82FE): the complex
   log2 multiplies both parts of the natural logarithm by it, as NumPy
   does (#184) */
#define NL_LOG2E 1.442695040888963407359924681001892137

/* ---- Atomics (design #45, #236) -----------------------------------------
** The C11 atomics of <stdatomic.h> on every platform, sequentially
** consistent; icx brings them on Windows too. Process-wide counters and
** the reference counts of buffers use these wrappers, so a compiler
** without <stdatomic.h> would change only this place. An object of static
** storage duration starts at 0 without nl_atomicInit. */
typedef _Atomic(int64_t) nl_AtomicI64;

static inline void nl_atomicInit(nl_AtomicI64 *a, int64_t v) {
  atomic_init(a, v);
}

static inline int64_t nl_atomicLoad(nl_AtomicI64 *a) {
  return atomic_load(a);
}

static inline void nl_atomicStore(nl_AtomicI64 *a, int64_t v) {
  atomic_store(a, v);
}

/* Adds v (negative to subtract) and returns the value before */
static inline int64_t nl_atomicFetchAdd(nl_AtomicI64 *a, int64_t v) {
  return atomic_fetch_add(a, v);
}

/* If *a equals *expected, stores desired and returns 1; otherwise writes
   the current value to *expected and returns 0 */
static inline int nl_atomicCompareExchange(nl_AtomicI64 *a,
                                           int64_t *expected,
                                           int64_t desired) {
  return atomic_compare_exchange_strong(a, expected, desired) ? 1 : 0;
}

/* ---- Checked integer arithmetic (CONTRIBUTING.md, section 4) -----------
** Every product or sum of user input (element count from the shape, byte
** size, offset from index times stride) goes through these, and int64_t
** and size_t meet only here. Each returns 1 if the exact result does not
** fit and then leaves *r unchanged; otherwise it stores the result and
** returns 0. */

static inline int nl_addOverflow(int64_t a, int64_t b, int64_t *r) {
  if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b))
    return 1;
  *r = a + b;
  return 0;
}

static inline int nl_subOverflow(int64_t a, int64_t b, int64_t *r) {
  if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b))
    return 1;
  *r = a - b;
  return 0;
}

static inline int nl_mulOverflow(int64_t a, int64_t b, int64_t *r) {
  if (a > 0) {
    if (b > 0 ? a > INT64_MAX / b : b < INT64_MIN / a)
      return 1;
  } else if (a < 0) {
    if (b > 0 ? a < INT64_MIN / b : b < INT64_MAX / a)
      return 1;
  }
  *r = a * b;
  return 0;
}

static inline int nl_sizeAddOverflow(size_t a, size_t b, size_t *r) {
  if (a > SIZE_MAX - b)
    return 1;
  *r = a + b;
  return 0;
}

static inline int nl_sizeMulOverflow(size_t a, size_t b, size_t *r) {
  if (b != 0 && a > SIZE_MAX / b)
    return 1;
  *r = a * b;
  return 0;
}

/* int64_t to size_t: 1 if v is negative */
static inline int nl_toSize(int64_t v, size_t *r) {
  if (v < 0)
    return 1;
  *r = (size_t)v;
  return 0;
}

/* size_t to int64_t: 1 if v is larger than INT64_MAX */
static inline int nl_toI64(size_t v, int64_t *r) {
  if (v > (size_t)INT64_MAX)
    return 1;
  *r = (int64_t)v;
  return 0;
}

/* The full 128-bit product of a and b, *hi the upper and *lo the lower
   64 bits (Lemire's method in numlu.random.integers, design section 11,
   #166). Built from four 32-bit products: unsigned __int128 is no ISO C
   and an error under gcc -Wpedantic -Werror. */
static inline void nl_umul128(uint64_t a, uint64_t b, uint64_t *hi,
                              uint64_t *lo) {
  uint64_t aLo = a & 0xFFFFFFFFu, aHi = a >> 32;
  uint64_t bLo = b & 0xFFFFFFFFu, bHi = b >> 32;
  uint64_t ll = aLo * bLo, lh = aLo * bHi, hl = aHi * bLo, hh = aHi * bHi;
  uint64_t mid = (ll >> 32) + (lh & 0xFFFFFFFFu) + (hl & 0xFFFFFFFFu);
  *lo = (mid << 32) | (ll & 0xFFFFFFFFu);
  *hi = hh + (lh >> 32) + (hl >> 32) + (mid >> 32);
}

/* ---- Aligned allocation with accounting (design section 6, #86, #101) --
** All memory of numlu's buffers comes from nl_alloc and goes back through
** nl_free; nothing else calls malloc, _aligned_malloc, aligned_alloc,
** mkl_malloc or free. Every block is aligned to NL_ALIGN bytes and its
** size is rounded up to a multiple of NL_ALIGN (as C11 requires for
** aligned_alloc); size 0 gives a valid block of NL_ALIGN bytes. The
** process-wide counters (numlu.memstats) count the rounded bytes.
**
** nl_free keeps released blocks for the next nl_alloc of their size, in
** one store for all threads of the process (#287, #288): fresh memory from
** the system costs a page fault for every 4 KB. Blocks for less than 1 KB
** of data are not kept. So that a block also serves sizes near its own, one
** of up to 64 MB is up to 1/16 larger than asked for; the live counters do
** not show this. A kept block goes back to the system
** - when the store holds more than the limit: the one released longest ago
**   goes first, whatever its size;
** - when 4 times the limit has been released after it and nobody has asked
**   for it;
** - when an allocation fails: all of them, before the low-memory callback
**   and again after it. */
#define NL_ALIGN 64

/* The limit of the store in bytes at the start of the process
   (numlu.config{keep_bytes = ...}); 0 under AddressSanitizer and
   ThreadSanitizer, so that they still find the use of a released block */
#define NL_KEEP_BYTES ((int64_t)64 * 1024 * 1024)

/* The "low memory" callback: the binding sets fn to a function that runs
   an emergency collection of its Lua state ud. nl_alloc calls it once, in
   the calling thread, when an allocation fails, and then tries once more.
   The core sees only this pointer, no Lua (design section 6). */
typedef struct nl_LowMemory {
  void (*fn)(void *ud);
  void *ud;
} nl_LowMemory;

/* The bytes nl_alloc reserves for size: rounded up to a multiple of
   NL_ALIGN, NL_ALIGN for 0, 0 if size is larger than PTRDIFF_MAX - 63
   (no block can be that large) */
size_t nl_allocSize(size_t size);

/* A block of at least size bytes, aligned to NL_ALIGN, or NULL; its
   content is undefined. On failure it calls lowMemory->fn once (if
   lowMemory and fn are not NULL) and tries again; a size that
   nl_allocSize refuses fails at once. The caller owns the block and frees
   it with nl_free(p, size). */
void *nl_alloc(size_t size, const nl_LowMemory *lowMemory);

/* Frees a block from nl_alloc; size is the size passed to nl_alloc.
   Takes over p; NULL does nothing. */
void nl_free(void *p, size_t size);

/* The limit of the store of released blocks in bytes. nl_setKeepLimit
   gives back at once what is above the new limit; 0 (also for a negative
   limit) switches the store off. Both for the whole process, from any
   thread. */
int64_t nl_keepLimit(void);
void nl_setKeepLimit(int64_t limit);

/* Gives all kept blocks back to the system; the limit stays. Returns 1 if
   there were any. nl_alloc does this before it fails; a caller needs it
   only when an allocation outside nl_alloc has failed. */
int nl_keepEmpty(void);

/* Counters of the blocks from nl_alloc in the whole process (all lanes
   and states): live bytes and blocks now, and their highest values since
   the start or the last nl_memResetPeaks. Foreign buffers are not
   counted here. The kept blocks are no longer live; keptBytes is their
   true size. */
typedef struct nl_MemStats {
  int64_t liveBytes;
  int64_t liveBuffers;
  int64_t peakBytes;
  int64_t peakBuffers;
  int64_t keptBytes;
  int64_t keptBuffers;
} nl_MemStats;

void nl_memStats(nl_MemStats *stats);

/* Sets the peak values to the live values (numlu.memstats{reset = true}) */
void nl_memResetPeaks(void);

#if defined(NL_TEST_HOOKS)
/* Test-only switch, compiled only with NUMLU_BUILD_TESTS (design #199):
   the n-th allocation attempt from now on, counted over all threads and
   also if a kept block would serve it, fails once (n = 1: the next one);
   n = 0 switches it off. The retry
   after the low-memory callback is an attempt of its own, so a callback
   that calls nl_testFailAlloc(1) makes the whole nl_alloc fail. */
void nl_testFailAlloc(int64_t n);

/* Test-only, compiled only with NUMLU_BUILD_TESTS (task test-lanes,
   design #255): the memory of the whole process in bytes, *resident the
   physical memory it uses (VmRSS of /proc/self/status, WorkingSetSize on
   Windows) and *privateBytes the memory only it can use (RssAnon,
   PrivateUsage), for the tests that check that a long loop does not
   make the process grow. Returns 1, or 0 if the system does not tell;
   then both are -1. */
int nl_testProcessMemory(int64_t *resident, int64_t *privateBytes);
#endif

/* ---- Once function (design section 6, #233; G65) ------------------------
** nl_once(&flag, fn) runs fn exactly once per flag in the process; every
** other caller waits until fn has returned and then sees everything fn
** wrote. InitOnceExecuteOnce on Windows, pthread_once elsewhere (not C11
** call_once, which ThreadSanitizer does not see in glibc). fn takes and
** returns nothing: it calls no Lua function and raises nothing (a longjmp
** out of it leaves the flag unfinished), it stores its result in static
** variables and the caller reads them afterwards. A flag is a static
** variable initialized with NL_ONCE_INIT. */
#if defined(_WIN32)
typedef union nl_OnceFlag {
  void *opaque;                 /* an INIT_ONCE, without <windows.h> */
} nl_OnceFlag;
#define NL_ONCE_INIT {NULL}
#else
typedef pthread_once_t nl_OnceFlag;
#define NL_ONCE_INIT PTHREAD_ONCE_INIT
#endif

void nl_once(nl_OnceFlag *flag, void (*fn)(void));

/* ---- Thread-exit hook (design section 6, #230; G62) ---------------------
** Statically linked MKL on Windows keeps its buffers for every thread that
** called it; the hook frees them when the thread ends. nl_threadHookInit
** registers the callback onExit (FlsAlloc on Windows, a pthread_key_create
** destructor elsewhere); it runs once, in the process-wide step of
** luaopen_numlu through nl_once, and returns 0 if no slot was free.
** nl_threadHookArm arms the hook in the calling thread (one read of a
** thread-local slot after the first call; returns 0 if nl_threadHookInit
** has not succeeded or the slot cannot be set). onExit then runs once in
** that thread when it ends, never in a thread that did not arm it. The
** module must be pinned, so that onExit stays valid until the last thread
** has ended. */
int nl_threadHookInit(void (*onExit)(void));
int nl_threadHookArm(void);

/* ---- Entropy (design section 11, #129) ----------------------------------
** Fills buf with size bytes from the random source of the operating
** system (BCryptGenRandom on Windows, getrandom on Linux), for seeds of
** generators created without a seed. Returns 0 if the source fails. */
int nl_entropy(void *buf, size_t size);

/* ---- Pinning modules (design section 6, #151, #192, #195, #227) ---------
** nl_pinModuleOf pins the module (DLL, shared object) that contains addr,
** so that it stays loaded until the process ends: GetModuleHandleExW with
** FROM_ADDRESS | PIN on Windows, dladdr and dlopen with RTLD_NOLOAD |
** RTLD_NODELETE on Linux. Returns 0 if no module contains addr (heap,
** stack) or it cannot be pinned (on Linux the main program, which is
** never unloaded anyway); that is no error (#195).
** nl_pinModuleOfFunction does the same for the module of a function
** (cast to void (*)(void)), nl_pinSelf for numlu itself; on Linux numlu
** is pinned by the linker switch -z nodelete and nl_pinSelf returns 1. */
int nl_pinModuleOf(const void *addr);
int nl_pinModuleOfFunction(void (*fn)(void));
int nl_pinSelf(void);


/* ---- Numbers and text (design section 13, #174, #196, #237; G40) --------
** The only place where numlu turns floating-point numbers into text and
** back: snprintf and strtod of the C runtime, no own decimal conversion,
** no strtod_l. On Linux every call runs between uselocale on a "C"
** locale, created once with newlocale, and back to the thread's previous
** locale, so os.setlocale in the process changes nothing; on Windows
** numlu.dll has its own C runtime (/MT), whose locale stays "C" because
** numlu never calls setlocale. All functions are thread-safe.
**
** nl_textInit creates the "C" locale once (through nl_once) and returns
** 1, or 0 if newlocale failed; on Windows it only returns 1. The
** process-wide step of luaopen_numlu calls it; the other functions call
** it themselves and fail if it fails. */
int nl_textInit(void);

/* A buffer of NL_DOUBLE_TEXT_SIZE bytes holds every text that
   nl_doubleToText writes (%.99f of -DBL_MAX has 410 characters) */
#define NL_DOUBLE_TEXT_SIZE 512
#define NL_TEXT_MAX_PRECISION 99

/* Precision for the shortest form: %.15g, else %.16g, else %.17g, the
   first that reads back to the same double (io.savetxt, design #151) */
#define NL_SHORTEST (-1)

/* Writes v into buf as snprintf(buf, size, "%.*<conv>", precision, v)
   in the "C" locale, conv one of 'g', 'e', 'f', precision 0 to
   NL_TEXT_MAX_PRECISION or NL_SHORTEST (only with 'g'). NaN is always
   written as "nan" (without a sign, as in NumPy), the infinities as
   "inf" and "-inf", whatever conv and precision are. Returns the length
   of the text (without the terminating zero), or 0 if conv or precision
   are invalid, size is too small or the "C" locale is missing; buf then
   holds an empty string (if size > 0). */
int nl_doubleToText(char *buf, size_t size, double v, char conv,
                    int precision);

/* Reads the text s[0], ..., s[len - 1] as a double. s[len] must be
   readable and '\0' (a Lua string is; a field of a file is copied first),
   else the text is refused. Blanks and tabs at both ends are skipped; the
   rest must be one number in decimal notation (optional sign, digits with
   an optional decimal point, at least one digit, an optional exponent
   e or E with optional sign and digits) or nan, inf or infinity with an
   optional sign, regardless of case. Everything else is refused before
   strtod sees it, also what strtod would read (0x1A, 0x1p3, nan(0x7)), so
   that Windows and Linux accept the same texts. A value too large for a
   double reads as an infinity, a too small one as 0 or a subnormal (as
   strtod rounds it). nan with any sign reads as the positive quiet NaN.
   Returns 1 and stores the value in *v, or 0 and leaves *v unchanged. */
int nl_textToDouble(const char *s, size_t len, double *v);

/* ---- Error texts (G34) --------------------------------------------------
** Writes the text of the C runtime for the error code errnum (errno) into
** buf, cut to size - 1 characters: strerror_s on Windows, the POSIX
** strerror_r on Linux, there in the "C" locale, so the texts are English
** on both systems (on Windows they always are). An unknown code gives the
** C runtime's text for it, or "error <errnum>" if it has none. Writes
** nothing if size is 0. NL_ERROR_TEXT_SIZE bytes are enough for every
** text of both C runtimes. */
#define NL_ERROR_TEXT_SIZE 256

void nl_errorText(int errnum, char *buf, size_t size);

#endif
