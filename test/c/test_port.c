/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_port.c - tests of the portability layer (port-header): checked
** arithmetic, the 128-bit product, NL_PI, the floating-point pragma,
** atomics, nl_alloc with accounting, low-memory callback and test switch,
** the store of released blocks (mem-keep), the once function, the
** thread-exit hook, entropy and the memory of the process (test only). Pinning and
** NL_EXPORT are tested in test_port_pin.c, the #error on fast-math by
** the compile tests in CMakeLists.txt.
*/

#include "nlport.h"

#include <math.h>

#include "nltest.h"

/* ---- A small deterministic generator for random operands ------------ */

static uint64_t rngState = 0x9E3779B97F4A7C15u;

static uint64_t rnd(void) {
  /* xorshift64* */
  rngState ^= rngState >> 12;
  rngState ^= rngState << 25;
  rngState ^= rngState >> 27;
  return rngState * 0x2545F4914F6CDD1Du;
}

/* A random int64 of random magnitude: all bit lengths equally often */
static int64_t rndI64(void) {
  uint64_t v = rnd() >> (rnd() % 64);
  return (rnd() & 1) ? (int64_t)v : (int64_t)(0 - v);
}

/* ---- Checked arithmetic ---------------------------------------------- */

static const int64_t edges[] = {
  INT64_MIN, INT64_MIN + 1, -4294967296, -3037000500, -3037000499,
  -65536, -2, -1, 0, 1, 2, 65536, 3037000499, 3037000500, 4294967296,
  INT64_MAX - 1, INT64_MAX
};
#define NEDGES ((int)(sizeof edges / sizeof edges[0]))

/* Compares one pair with the builtins of gcc and clang (icx included) */
static int64_t checkedPairs;

static void checkPair(int64_t a, int64_t b) {
  int64_t r = 12345, ref;
  int ov, refOv;
  checkedPairs++;
  refOv = __builtin_add_overflow(a, b, &ref);
  ov = nl_addOverflow(a, b, &r);
  if (ov != refOv || (!ov && r != ref) || (ov && r != 12345))
    NL_CHECK_MSG(0, "nl_addOverflow(%" PRId64 ", %" PRId64 ")", a, b);
  r = 12345;
  refOv = __builtin_sub_overflow(a, b, &ref);
  ov = nl_subOverflow(a, b, &r);
  if (ov != refOv || (!ov && r != ref) || (ov && r != 12345))
    NL_CHECK_MSG(0, "nl_subOverflow(%" PRId64 ", %" PRId64 ")", a, b);
  r = 12345;
  refOv = __builtin_mul_overflow(a, b, &ref);
  ov = nl_mulOverflow(a, b, &r);
  if (ov != refOv || (!ov && r != ref) || (ov && r != 12345))
    NL_CHECK_MSG(0, "nl_mulOverflow(%" PRId64 ", %" PRId64 ")", a, b);
}

static void testOverflow(void) {
  int64_t r = 0;
  size_t s = 0;
  int i, j;
  long k;
  NL_CHECK(nl_mulOverflow(3037000499, 3037000499, &r) == 0);
  NL_CHECK_I64(r, ==, 9223372030926249001);
  NL_CHECK(nl_mulOverflow(3037000500, 3037000500, &r) == 1);
  NL_CHECK(nl_mulOverflow(INT64_MIN, -1, &r) == 1);
  NL_CHECK(nl_mulOverflow(INT64_MIN, 1, &r) == 0);
  NL_CHECK(nl_mulOverflow(-4294967296, 2147483648, &r) == 0);
  NL_CHECK_I64(r, ==, INT64_MIN);
  NL_CHECK(nl_addOverflow(INT64_MAX, 1, &r) == 1);
  NL_CHECK(nl_subOverflow(0, INT64_MIN, &r) == 1);
  NL_CHECK(nl_subOverflow(-1, INT64_MIN, &r) == 0);
  NL_CHECK_I64(r, ==, INT64_MAX);

  /* every pair of edge values, then random pairs, against the builtins */
  checkedPairs = 0;
  for (i = 0; i < NEDGES; i++)
    for (j = 0; j < NEDGES; j++)
      checkPair(edges[i], edges[j]);
  for (k = 0; k < 2000000; k++)
    checkPair(rndI64(), rndI64());
  NL_CHECK_I64(checkedPairs, ==, NEDGES * NEDGES + 2000000);

  /* size_t */
  NL_CHECK(nl_sizeAddOverflow(SIZE_MAX, 1, &s) == 1);
  NL_CHECK(nl_sizeAddOverflow(SIZE_MAX - 1, 1, &s) == 0);
  NL_CHECK_U64(s, ==, SIZE_MAX);
  NL_CHECK(nl_sizeMulOverflow((size_t)1 << 32, (size_t)1 << 32, &s) == 1);
  NL_CHECK(nl_sizeMulOverflow((size_t)1 << 31, (size_t)1 << 32, &s) == 0);
  NL_CHECK_U64(s, ==, (uint64_t)1 << 63);
  NL_CHECK(nl_sizeMulOverflow(0, SIZE_MAX, &s) == 0);
  NL_CHECK_U64(s, ==, 0);
  NL_CHECK(nl_sizeMulOverflow(SIZE_MAX, 0, &s) == 0);

  /* conversions */
  s = 7;
  NL_CHECK(nl_toSize(-1, &s) == 1);
  NL_CHECK_U64(s, ==, 7);
  NL_CHECK(nl_toSize(INT64_MIN, &s) == 1);
  NL_CHECK(nl_toSize(0, &s) == 0);
  NL_CHECK_U64(s, ==, 0);
  NL_CHECK(nl_toSize(INT64_MAX, &s) == 0);
  NL_CHECK_U64(s, ==, (uint64_t)INT64_MAX);
  r = 7;
  NL_CHECK(nl_toI64((size_t)INT64_MAX + 1, &r) == 1);
  NL_CHECK(nl_toI64(SIZE_MAX, &r) == 1);
  NL_CHECK_I64(r, ==, 7);
  NL_CHECK(nl_toI64((size_t)INT64_MAX, &r) == 0);
  NL_CHECK_I64(r, ==, INT64_MAX);
}

/* ---- 128-bit product ------------------------------------------------- */

/* Reference with 16-bit limbs, a different algorithm from nl_umul128 */
static void refMul128(uint64_t a, uint64_t b, uint64_t *hi, uint64_t *lo) {
  uint32_t x[4], y[4], z[8] = {0};
  int i, j;
  for (i = 0; i < 4; i++) {
    x[i] = (uint32_t)((a >> (16 * i)) & 0xFFFF);
    y[i] = (uint32_t)((b >> (16 * i)) & 0xFFFF);
  }
  for (i = 0; i < 4; i++) {
    uint32_t carry = 0;
    for (j = 0; j < 4; j++) {
      uint32_t t = x[i] * y[j] + z[i + j] + carry;  /* < 2^32 */
      z[i + j] = t & 0xFFFF;
      carry = t >> 16;
    }
    z[i + 4] = carry;
  }
  *lo = 0;
  *hi = 0;
  for (i = 3; i >= 0; i--) {
    *lo = (*lo << 16) | z[i];
    *hi = (*hi << 16) | z[i + 4];
  }
}

static void testUmul128(void) {
  static const uint64_t vals[] = {
    0, 1, 2, 0xFFFFFFFFu, 0x100000000u, 0xFFFFFFFFFFFFFFFFu,
    0x8000000000000000u, 0x7FFFFFFFFFFFFFFFu, 0xFFFFFFFF00000000u,
    0x00000000FFFFFFFFu, 0x123456789ABCDEF0u
  };
  int n = (int)(sizeof vals / sizeof vals[0]), i, j;
  long k, bad = 0;
  uint64_t hi, lo, rh, rl;
  nl_umul128(UINT64_MAX, UINT64_MAX, &hi, &lo);
  NL_CHECK_U64(hi, ==, 0xFFFFFFFFFFFFFFFEu);
  NL_CHECK_U64(lo, ==, 1);
  nl_umul128(0x100000000u, 0x100000000u, &hi, &lo);
  NL_CHECK_U64(hi, ==, 1);
  NL_CHECK_U64(lo, ==, 0);
  for (i = 0; i < n; i++)
    for (j = 0; j < n; j++) {
      nl_umul128(vals[i], vals[j], &hi, &lo);
      refMul128(vals[i], vals[j], &rh, &rl);
      if (hi != rh || lo != rl)
        bad++;
    }
  for (k = 0; k < 1000000; k++) {
    uint64_t a = rnd() >> (rnd() % 64), b = rnd() >> (rnd() % 64);
    nl_umul128(a, b, &hi, &lo);
    refMul128(a, b, &rh, &rl);
    if (hi != rh || lo != rl)
      bad++;
#if defined(__SIZEOF_INT128__) && !defined(_MSC_VER)
    {
      /* a third opinion where the compiler has the type */
      __extension__ typedef unsigned __int128 U128;
      U128 p = (U128)a * b;
      if (hi != (uint64_t)(p >> 64) || lo != (uint64_t)p)
        bad++;
    }
#endif
  }
  NL_CHECK_I64(bad, ==, 0);
}

/* ---- Constants and floating-point model ------------------------------ */

static void testFloat(void) {
  double pi = NL_PI;
  uint64_t bits;
  volatile double x = 1.0 + 0x1p-27, y = 1.0 - 0x1p-27, z = 1.0;
  double r;
  memcpy(&bits, &pi, sizeof bits);
  NL_CHECK_U64(bits, ==, 0x400921FB54442D18u);
  /* x * y = 1 - 2^-54 rounds to 1.0, so the plain expression gives 0;
     contracted to an FMA it would give -2^-54. Only meaningful where the
     compiler may use FMA instructions; val-nan measured the pragma with
     all switch sets (design #231). */
  r = x * y - z;
  NL_CHECK_F64(r, ==, 0.0);
  /* NaN checks survive the floating-point model */
  r = z * 0.0;
  r = r / r;
  NL_CHECK(isnan(r));
  NL_CHECK(r != r);
}

/* ---- Atomics ---------------------------------------------------------- */

static nl_AtomicI64 counter;

static void addMany(void *arg) {
  int i;
  (void)arg;
  for (i = 0; i < 100000; i++)
    nl_atomicFetchAdd(&counter, 1);
  for (i = 0; i < 50000; i++)
    nl_atomicFetchAdd(&counter, -1);
}

static void testAtomics(void) {
  nl_AtomicI64 a;
  int64_t e;
  nlt_Thread t[8];
  int i, started = 0;
  nl_atomicInit(&a, 5);
  NL_CHECK_I64(nl_atomicFetchAdd(&a, 3), ==, 5);
  NL_CHECK_I64(nl_atomicLoad(&a), ==, 8);
  e = 7;
  NL_CHECK(nl_atomicCompareExchange(&a, &e, 1) == 0);
  NL_CHECK_I64(e, ==, 8);
  NL_CHECK(nl_atomicCompareExchange(&a, &e, 1) == 1);
  NL_CHECK_I64(nl_atomicLoad(&a), ==, 1);
  nl_atomicStore(&a, INT64_MIN);
  NL_CHECK_I64(nl_atomicLoad(&a), ==, INT64_MIN);

  nl_atomicStore(&counter, 0);
  for (i = 0; i < 8; i++)
    started += nlt_threadStart(&t[i], addMany, NULL);
  NL_CHECK_I64(started, ==, 8);
  for (i = 0; i < started; i++)
    nlt_threadJoin(t[i]);
  NL_CHECK_I64(nl_atomicLoad(&counter), ==, 8 * 50000);
}

/* ---- Allocation ------------------------------------------------------- */

static int lowCalls;
static int lowRearm;
static void *lowCache;          /* a block the callback can give back */

static void lowMemory(void *ud) {
  lowCalls++;
  NL_CHECK(ud == &lowCalls);
  if (lowCache != NULL) {
    nl_free(lowCache, 1000);
    lowCache = NULL;
  }
  if (lowRearm)
    nl_testFailAlloc(1);
}

static void testAlloc(void) {
  static const size_t sizes[] = {0, 1, 8, 63, 64, 65, 127, 128, 1000,
                                 4096, 100000, 1 << 20};
  int n = (int)(sizeof sizes / sizeof sizes[0]), i;
  nl_MemStats s0, s1, s2;
  nl_LowMemory lm;
  void *p, *q;

  NL_CHECK_U64(nl_allocSize(0), ==, 64);
  NL_CHECK_U64(nl_allocSize(1), ==, 64);
  NL_CHECK_U64(nl_allocSize(64), ==, 64);
  NL_CHECK_U64(nl_allocSize(65), ==, 128);
  NL_CHECK_U64(nl_allocSize((size_t)PTRDIFF_MAX - 63), ==,
               (size_t)PTRDIFF_MAX - 63);
  NL_CHECK_U64(nl_allocSize((size_t)PTRDIFF_MAX - 62), ==, 0);
  NL_CHECK_U64(nl_allocSize(SIZE_MAX), ==, 0);

  nl_memStats(&s0);
  for (i = 0; i < n; i++) {
    size_t bytes = nl_allocSize(sizes[i]);
    p = nl_alloc(sizes[i], NULL);
    NL_CHECK_MSG(p != NULL, "nl_alloc(%zu)", sizes[i]);
    if (p == NULL)
      continue;
    NL_CHECK_U64((uintptr_t)p % NL_ALIGN, ==, 0);
    memset(p, 0xA5, bytes);     /* the whole rounded block is usable */
    nl_memStats(&s1);
    NL_CHECK_I64(s1.liveBytes - s0.liveBytes, ==, (int64_t)bytes);
    NL_CHECK_I64(s1.liveBuffers - s0.liveBuffers, ==, 1);
    nl_free(p, sizes[i]);
    nl_memStats(&s1);
    NL_CHECK_I64(s1.liveBytes, ==, s0.liveBytes);
    NL_CHECK_I64(s1.liveBuffers, ==, s0.liveBuffers);
  }
  nl_free(NULL, 100);
  nl_memStats(&s1);
  NL_CHECK_I64(s1.liveBuffers, ==, s0.liveBuffers);

  /* sizes no allocation can have: NULL, no callback, no count */
  lm.fn = lowMemory;
  lm.ud = &lowCalls;
  lowCalls = 0;
  NL_CHECK(nl_alloc(SIZE_MAX, &lm) == NULL);
  NL_CHECK(nl_alloc((size_t)PTRDIFF_MAX, &lm) == NULL);
  NL_CHECK_I64(lowCalls, ==, 0);
  /* a valid size the system cannot give (2^62 bytes): one callback call,
     one retry; under ASan this needs allocator_may_return_null=1 */
  NL_CHECK(nl_alloc((size_t)1 << 62, &lm) == NULL);
  NL_CHECK_I64(lowCalls, ==, 1);
  NL_CHECK(nl_alloc((size_t)1 << 62, NULL) == NULL);
  nl_memStats(&s1);
  NL_CHECK_I64(s1.liveBytes, ==, s0.liveBytes);
  NL_CHECK_I64(s1.liveBuffers, ==, s0.liveBuffers);

  /* peaks */
  nl_memResetPeaks();
  nl_memStats(&s1);
  NL_CHECK_I64(s1.peakBytes, ==, s1.liveBytes);
  NL_CHECK_I64(s1.peakBuffers, ==, s1.liveBuffers);
  p = nl_alloc(1000, NULL);
  q = nl_alloc(1, NULL);
  nl_free(p, 1000);
  nl_free(q, 1);
  nl_memStats(&s2);
  NL_CHECK_I64(s2.liveBytes, ==, s1.liveBytes);
  NL_CHECK_I64(s2.peakBytes, ==, s1.liveBytes + 1024 + 64);
  NL_CHECK_I64(s2.peakBuffers, ==, s1.liveBuffers + 2);
  nl_memResetPeaks();
  nl_memStats(&s2);
  NL_CHECK_I64(s2.peakBytes, ==, s1.liveBytes);
}

static void testFailSwitch(void) {
#if defined(NL_TEST_HOOKS)
  nl_MemStats s0, s1;
  nl_LowMemory lm;
  void *p[4];
  int i;
  lm.fn = lowMemory;
  lm.ud = &lowCalls;
  nl_memStats(&s0);

  /* the next attempt fails, without a callback nl_alloc gives NULL */
  nl_testFailAlloc(1);
  NL_CHECK(nl_alloc(64, NULL) == NULL);
  p[0] = nl_alloc(64, NULL);
  NL_CHECK(p[0] != NULL);
  nl_free(p[0], 64);

  /* the third attempt from now */
  nl_testFailAlloc(3);
  for (i = 0; i < 4; i++)
    p[i] = nl_alloc(8, NULL);
  NL_CHECK(p[0] != NULL && p[1] != NULL && p[2] == NULL && p[3] != NULL);
  for (i = 0; i < 4; i++)
    nl_free(p[i], 8);

  /* with a callback: the retry succeeds; the callback may free memory */
  lowCalls = 0;
  lowRearm = 0;
  lowCache = nl_alloc(1000, NULL);
  nl_testFailAlloc(1);
  p[0] = nl_alloc(64, &lm);
  NL_CHECK(p[0] != NULL);
  NL_CHECK_I64(lowCalls, ==, 1);
  NL_CHECK(lowCache == NULL);
  nl_free(p[0], 64);

  /* a callback that arms the switch again: the retry fails too */
  lowCalls = 0;
  lowRearm = 1;
  nl_testFailAlloc(1);
  NL_CHECK(nl_alloc(64, &lm) == NULL);
  NL_CHECK_I64(lowCalls, ==, 1);
  lowRearm = 0;

  /* 0 switches it off */
  nl_testFailAlloc(2);
  nl_testFailAlloc(0);
  p[0] = nl_alloc(8, NULL);
  p[1] = nl_alloc(8, NULL);
  NL_CHECK(p[0] != NULL && p[1] != NULL);
  nl_free(p[0], 8);
  nl_free(p[1], 8);

  nl_memStats(&s1);
  NL_CHECK_I64(s1.liveBytes, ==, s0.liveBytes);
  NL_CHECK_I64(s1.liveBuffers, ==, s0.liveBuffers);
#else
  NL_CHECK_MSG(0, "NL_TEST_HOOKS is not defined in a build with tests");
#endif
}

/* Allocation from many threads: the counters stay exact */
static void allocMany(void *arg) {
  void *p[64];
  int round, i;
  (void)arg;
  for (round = 0; round < 200; round++) {
    for (i = 0; i < 64; i++)
      p[i] = nl_alloc((size_t)(i * 37), NULL);
    for (i = 0; i < 64; i++)
      nl_free(p[i], (size_t)(i * 37));
  }
}

static void testAllocThreads(void) {
  nl_MemStats s0, s1;
  nlt_Thread t[8];
  int i, started = 0;
  nl_memStats(&s0);
  for (i = 0; i < 8; i++)
    started += nlt_threadStart(&t[i], allocMany, NULL);
  for (i = 0; i < started; i++)
    nlt_threadJoin(t[i]);
  NL_CHECK_I64(started, ==, 8);
  nl_memStats(&s1);
  NL_CHECK_I64(s1.liveBytes, ==, s0.liveBytes);
  NL_CHECK_I64(s1.liveBuffers, ==, s0.liveBuffers);
  NL_CHECK_I64(s1.peakBuffers, >=, s0.liveBuffers + 64);
}

/* ---- The store of released blocks (mem-keep, #288) --------------------- */

#define MB ((int64_t)1024 * 1024)

/* Under these sanitizers numlu keeps nothing by default */
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define KEEPS_NONE
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define KEEPS_NONE
#endif
#endif

static int64_t keptBytes(void) {
  nl_MemStats s;
  nl_memStats(&s);
  return s.keptBytes;
}

static int64_t keptBuffers(void) {
  nl_MemStats s;
  nl_memStats(&s);
  return s.keptBuffers;
}

/* An empty store with this limit */
static void keepReset(int64_t limit) {
  nl_setKeepLimit(0);
  nl_setKeepLimit(limit);
}

/* Allocates and releases a block; returns its address, only to compare */
static uintptr_t passBy(size_t size) {
  void *p = nl_alloc(size, NULL);
  uintptr_t at = (uintptr_t)p;
  NL_CHECK(p != NULL);
  nl_free(p, size);
  return at;
}

static void testKeepReuse(void) {
  uintptr_t at;
  void *p, *q, *big[3];
  int64_t old = nl_keepLimit();
  int i;
#if defined(KEEPS_NONE)
  NL_CHECK_I64(old, ==, 0);
#else
  NL_CHECK_I64(old, ==, 64 * MB);
#endif
  NL_CHECK_I64(NL_KEEP_BYTES, ==, 64 * MB);
  keepReset(MB);
  NL_CHECK_I64(nl_keepLimit(), ==, MB);
  NL_CHECK_I64(keptBuffers(), ==, 0);
  NL_CHECK_I64(keptBytes(), ==, 0);

  /* 80000 bytes of data and the record in front: a block for 81920 */
  at = passBy(80064);
  NL_CHECK_I64(keptBuffers(), ==, 1);
  NL_CHECK_I64(keptBytes(), ==, 81920 + 64);
  p = nl_alloc(80064, NULL);
  NL_CHECK((uintptr_t)p == at);
  NL_CHECK_I64(keptBuffers(), ==, 0);
  NL_CHECK_I64(keptBytes(), ==, 0);
  q = nl_alloc(80064, NULL);      /* the block is in use */
  NL_CHECK((uintptr_t)q != at);
  nl_free(q, 80064);
  nl_free(p, 80064);
  NL_CHECK_I64(keptBuffers(), ==, 2);
  p = nl_alloc(80064, NULL);      /* the last one released comes first */
  NL_CHECK((uintptr_t)p == at);
  nl_free(p, 80064);

  /* other sizes of the class get it too, whole; the next class does not */
  p = nl_alloc(81920 + 64, NULL);
  NL_CHECK((uintptr_t)p == at);
  if (p != NULL)
    memset(p, 0x5A, 81920 + 64);
  nl_free(p, 81920 + 64);
  p = nl_alloc(77824 + 65, NULL);
  NL_CHECK((uintptr_t)p == at);
  nl_free(p, 77824 + 65);
  p = nl_alloc(81920 + 65, NULL);
  q = nl_alloc(77824 + 64, NULL);
  NL_CHECK_I64(keptBuffers(), ==, 2);
  nl_free(p, 81920 + 65);
  nl_free(q, 77824 + 64);
  NL_CHECK_I64(keptBuffers(), ==, 4);

  /* limits of what is kept: 1 KB of data, and the limit of the store */
  keepReset(MB);
  passBy(0);
  passBy(1);
  passBy(1024);
  NL_CHECK_I64(keptBuffers(), ==, 0);
  passBy(1024 + 1);               /* 1024 bytes after the record */
  NL_CHECK_I64(keptBytes(), ==, 1024 + 64);
  passBy((size_t)MB + 64);
  NL_CHECK_I64(keptBytes(), ==, 1024 + 64);
  keepReset(MB + 64);
  passBy((size_t)MB + 64);        /* a power of two is not rounded up */
  NL_CHECK_I64(keptBytes(), ==, MB + 64);

  /* blocks above 64 MB: exactly their size */
  keepReset(1024 * MB);
  at = passBy((size_t)(64 * MB) + 64);
  passBy((size_t)(70 * MB));
  passBy((size_t)(71 * MB));
  NL_CHECK_I64(keptBytes(), ==, 205 * MB + 64);
  p = nl_alloc((size_t)(70 * MB) - 64, NULL);
  NL_CHECK_I64(keptBuffers(), ==, 3);
  nl_free(p, (size_t)(70 * MB) - 64);
  p = nl_alloc((size_t)(70 * MB), NULL);
  NL_CHECK_I64(keptBytes(), ==, 205 * MB);
  q = nl_alloc((size_t)(64 * MB) + 64, NULL);
  NL_CHECK((uintptr_t)q == at);
  nl_free(p, (size_t)(70 * MB));
  nl_free(q, (size_t)(64 * MB) + 64);

  /* their common list stays whole when one is taken from the middle */
  keepReset(1024 * MB);
  for (i = 70; i <= 72; i++)
    passBy((size_t)(i * MB));
  big[1] = nl_alloc((size_t)(71 * MB), NULL);
  NL_CHECK_I64(keptBuffers(), ==, 2);
  big[0] = nl_alloc((size_t)(70 * MB), NULL);
  NL_CHECK_I64(keptBuffers(), ==, 1);
  big[2] = nl_alloc((size_t)(72 * MB), NULL);
  NL_CHECK_I64(keptBuffers(), ==, 0);
  for (i = 70; i <= 72; i++)
    nl_free(big[i - 70], (size_t)(i * MB));

  /* switched off: everything goes back, nothing is kept */
  nl_setKeepLimit(0);
  NL_CHECK_I64(keptBuffers(), ==, 0);
  NL_CHECK_I64(keptBytes(), ==, 0);
  passBy(80064);
  NL_CHECK_I64(keptBuffers(), ==, 0);
  nl_setKeepLimit(-5);
  NL_CHECK_I64(nl_keepLimit(), ==, 0);
  NL_CHECK(!nl_keepEmpty());
  nl_setKeepLimit(INT64_MAX);
  passBy(80064);
  NL_CHECK_I64(keptBuffers(), ==, 1);
  NL_CHECK(nl_keepEmpty());
  NL_CHECK_I64(keptBuffers(), ==, 0);
  NL_CHECK_I64(nl_keepLimit(), ==, INT64_MAX);
  keepReset(old);
}

/* What goes back to the system, and when */
static void testKeepRelease(void) {
  static const size_t A = 65536 + 64, B = 131072 + 64, C = 262144 + 64;
  int64_t all = (int64_t)(A + B + C), old = nl_keepLimit();
  nl_LowMemory lm;
  void *p;
  int i;

  /* more than the limit: the block released first goes first */
  keepReset(all);
  passBy(A);
  passBy(B);
  passBy(C);
  NL_CHECK_I64(keptBytes(), ==, all);
  passBy(1024 + 64);
  NL_CHECK_I64(keptBytes(), ==, (int64_t)(B + C) + 1024 + 64);
  passBy(B);                      /* used again: now younger than C */
  nl_setKeepLimit((int64_t)(B + C));
  NL_CHECK_I64(keptBytes(), ==, (int64_t)B + 1024 + 64);
  nl_setKeepLimit((int64_t)B);
  NL_CHECK_I64(keptBytes(), ==, (int64_t)B);

  /* unused while 4 times the limit was released after it */
  keepReset(all);
  passBy(A);
  for (i = 0; (i + 1) * (int64_t)B <= 4 * all; i++)
    passBy(B);
  NL_CHECK_I64(keptBytes(), ==, (int64_t)(A + B));
  passBy(B);
  NL_CHECK_I64(keptBytes(), ==, (int64_t)B);
  /* a block in use again and again stays */
  for (i = 0; i < 100; i++) {
    passBy(A);
    passBy(B);
  }
  NL_CHECK_I64(keptBytes(), ==, (int64_t)(A + B));
  /* blocks above the limit count as well */
  for (i = 0; i < 5; i++)
    passBy((size_t)all + 64);
  NL_CHECK_I64(keptBuffers(), ==, 0);

  /* before an allocation fails; the callback runs after that */
  passBy(A);
  NL_CHECK(nl_alloc((size_t)1 << 62, NULL) == NULL);
  NL_CHECK_I64(keptBuffers(), ==, 0);
  lm.fn = lowMemory;
  lm.ud = &lowCalls;
  lowCalls = 0;
  lowRearm = 0;
  passBy(A);
  lowCache = nl_alloc(1000, NULL);
  NL_CHECK(nl_alloc((size_t)1 << 62, &lm) == NULL);
  NL_CHECK_I64(lowCalls, ==, 1);
  NL_CHECK_I64(keptBuffers(), ==, 0);
#if defined(NL_TEST_HOOKS)
  /* the test switch fails an attempt that a kept block would serve */
  passBy(A);
  nl_testFailAlloc(1);
  NL_CHECK(nl_alloc(A, NULL) == NULL);
  NL_CHECK_I64(keptBuffers(), ==, 1);
#endif
  p = nl_alloc(A, NULL);
  NL_CHECK(p != NULL);
  nl_free(p, A);
  keepReset(old);
}

/* Random sizes, limits and orders: blocks never overlap, each has all its
   bytes, and the counters stay exact */
#define NRANDOM 64

static void testKeepRandom(void) {
  static const int64_t limits[] = {0, 5000, 100000, MB, 64 * MB};
  unsigned char *p[NRANDOM];
  size_t size[NRANDOM];
  nl_MemStats s0, s1;
  int64_t live = 0, old = nl_keepLimit(), limit = MB;
  int i, k, bad = 0, reused = 0;
  memset(p, 0, sizeof p);
  nl_memStats(&s0);
  keepReset(limit);
  for (i = 0; i < 20000; i++) {
    k = (int)(rnd() % NRANDOM);
    if (p[k] != NULL) {
      size_t n = nl_allocSize(size[k]), j;
      for (j = 0; j < n; j += j < 128 || j + 130 > n ? 1 : 61)
        bad += p[k][j] != (unsigned char)(k + 1);
      nl_free(p[k], size[k]);
      p[k] = NULL;
      live -= (int64_t)n;
    }
    else {
      int64_t before = keptBuffers();
      /* all magnitudes up to 128 KB; often around a power of two */
      size[k] = (size_t)(rnd() >> (47 + rnd() % 17));
      if (rnd() % 4 == 0)
        size[k] = ((size_t)1 << (rnd() % 18)) + (size_t)(rnd() % 131);
      p[k] = nl_alloc(size[k], NULL);
      NL_CHECK(p[k] != NULL);
      if (p[k] == NULL)
        break;
      memset(p[k], k + 1, nl_allocSize(size[k]));
      live += (int64_t)nl_allocSize(size[k]);
      reused += keptBuffers() < before;
    }
    if (rnd() % 1000 == 0) {
      limit = limits[rnd() % 5];
      nl_setKeepLimit(limit);
    }
    nl_memStats(&s1);
    bad += s1.keptBytes > limit || s1.keptBytes < 1088 * s1.keptBuffers
      || (s1.keptBuffers == 0) != (s1.keptBytes == 0)
      || s1.liveBytes - s0.liveBytes != live;
  }
  NL_CHECK_I64(bad, ==, 0);
  NL_CHECK_I64(reused, >, 300);
  for (k = 0; k < NRANDOM; k++)
    nl_free(p[k], size[k]);
  nl_memStats(&s1);
  NL_CHECK_I64(s1.liveBytes, ==, s0.liveBytes);
  NL_CHECK_I64(s1.liveBuffers, ==, s0.liveBuffers);
  keepReset(old);
}

/* Several threads share the store; thread 0 changes the limit and empties
   it meanwhile. Each thread finds its own numbers in its blocks. */
static nl_AtomicI64 keepBad;

static void keepMany(void *arg) {
  static const size_t sizes[] = {1100, 9000, 70000, 200000};
  int id = *(const int *)arg, round, i;
  for (round = 0; round < 500; round++) {
    int64_t *p[8];
    for (i = 0; i < 8; i++) {
      size_t n = sizes[(round + i) % 4] / 8;
      p[i] = (int64_t *)nl_alloc(n * 8, NULL);
      p[i][0] = p[i][n - 1] = id * 1000 + i;
    }
    for (i = 0; i < 8; i++) {
      size_t n = sizes[(round + i) % 4] / 8;
      if (p[i][0] != id * 1000 + i || p[i][n - 1] != id * 1000 + i)
        nl_atomicFetchAdd(&keepBad, 1);
      nl_free(p[i], n * 8);
    }
    if (id == 0 && round % 50 == 0)
      nl_setKeepLimit(round % 100 == 0 ? MB : 300000);
    if (id == 0 && round % 70 == 0)
      (void)nl_keepEmpty();
  }
}

static void testKeepThreads(void) {
  nl_MemStats s0, s1;
  nlt_Thread t[8];
  int ids[8], i, started = 0;
  int64_t old = nl_keepLimit();
  nl_memStats(&s0);
  keepReset(MB);
  for (i = 0; i < 8; i++) {
    ids[i] = i;
    started += nlt_threadStart(&t[i], keepMany, &ids[i]);
  }
  for (i = 0; i < started; i++)
    nlt_threadJoin(t[i]);
  NL_CHECK_I64(started, ==, 8);
  NL_CHECK_I64(nl_atomicLoad(&keepBad), ==, 0);
  nl_memStats(&s1);
  NL_CHECK_I64(s1.liveBytes, ==, s0.liveBytes);
  NL_CHECK_I64(s1.liveBuffers, ==, s0.liveBuffers);
  NL_CHECK_I64(s1.keptBytes, <=, nl_keepLimit());
  nl_setKeepLimit(0);
  nl_memStats(&s1);
  NL_CHECK_I64(s1.keptBytes, ==, 0);
  NL_CHECK_I64(s1.keptBuffers, ==, 0);
  nl_setKeepLimit(old);
}

/* ---- Once function ---------------------------------------------------- */

#define ONCE_THREADS 16

static nl_OnceFlag onceFlag = NL_ONCE_INIT;
static atomic_int onceRuns, onceGo;
static int onceValue;           /* plain: nl_once must publish it */
static int onceSeen[ONCE_THREADS];

static void onceStep(void) {
  atomic_fetch_add(&onceRuns, 1);
  nlt_sleepMs(50);              /* the others arrive while it runs */
  onceValue = 42;
}

static void onceCaller(void *arg) {
  int k = (int)(intptr_t)arg;
  while (!atomic_load(&onceGo))
    ;
  nl_once(&onceFlag, onceStep);
  onceSeen[k] = onceValue;
}

#define STRESS_FLAGS 2000
static nl_OnceFlag stressFlags[STRESS_FLAGS];
static atomic_int stressRuns, stressGo;

static void stressStep(void) {
  atomic_fetch_add(&stressRuns, 1);
}

static void stressCaller(void *arg) {
  int i;
  (void)arg;
  while (!atomic_load(&stressGo))
    ;
  for (i = 0; i < STRESS_FLAGS; i++)
    nl_once(&stressFlags[i], stressStep);
}

static void testOnce(void) {
  nlt_Thread t[ONCE_THREADS];
  int i, started = 0, seen = 0;
  for (i = 0; i < ONCE_THREADS; i++)
    started += nlt_threadStart(&t[i], onceCaller, (void *)(intptr_t)i);
  atomic_store(&onceGo, 1);
  for (i = 0; i < started; i++)
    nlt_threadJoin(t[i]);
  NL_CHECK_I64(started, ==, ONCE_THREADS);
  for (i = 0; i < started; i++)
    seen += onceSeen[i] == 42;
  NL_CHECK_I64(atomic_load(&onceRuns), ==, 1);
  NL_CHECK_I64(seen, ==, ONCE_THREADS);
  nl_once(&onceFlag, onceStep);
  NL_CHECK_I64(atomic_load(&onceRuns), ==, 1);

  /* many fresh flags under contention: each step runs exactly once */
  for (i = 0; i < STRESS_FLAGS; i++) {
    nl_OnceFlag f = NL_ONCE_INIT;
    stressFlags[i] = f;
  }
  started = 0;
  for (i = 0; i < 8; i++)
    started += nlt_threadStart(&t[i], stressCaller, NULL);
  atomic_store(&stressGo, 1);
  for (i = 0; i < started; i++)
    nlt_threadJoin(t[i]);
  NL_CHECK_I64(started, ==, 8);
  NL_CHECK_I64(atomic_load(&stressRuns), ==, STRESS_FLAGS);
}

/* ---- Thread-exit hook ------------------------------------------------- */

static atomic_int hookExits;

static void onThreadExit(void) {
  atomic_fetch_add(&hookExits, 1);
}

/* arg: 0 do not arm, 1 arm once, 2 arm twice */
static void hookThread(void *arg) {
  int k = (int)(intptr_t)arg, i;
  for (i = 0; i < k; i++)
    NL_CHECK(nl_threadHookArm() == 1);
}

static void testThreadHook(void) {
  static const int arms[] = {1, 0, 2, 1, 0, 1, 2, 0, 1};
  nlt_Thread t[9];
  int i, started = 0, armed = 0;
  /* not armed in the main thread: its hook would run at process end */
  NL_CHECK(nl_threadHookArm() == 0);      /* before nl_threadHookInit */
  NL_CHECK(nl_threadHookInit(onThreadExit) == 1);
  NL_CHECK(nl_threadHookInit(onThreadExit) == 1);  /* a no-op */
  for (i = 0; i < 9; i++) {
    started += nlt_threadStart(&t[i], hookThread, (void *)(intptr_t)arms[i]);
    armed += arms[i] > 0;
  }
  for (i = 0; i < started; i++)
    nlt_threadJoin(t[i]);
  NL_CHECK_I64(started, ==, 9);
  NL_CHECK_I64(atomic_load(&hookExits), ==, armed);
  /* threads started one after another, as lanes are */
  atomic_store(&hookExits, 0);
  for (i = 0; i < 50; i++) {
    if (nlt_threadStart(&t[0], hookThread, (void *)(intptr_t)1))
      nlt_threadJoin(t[0]);
  }
  NL_CHECK_I64(atomic_load(&hookExits), ==, 50);
}

/* ---- Entropy ---------------------------------------------------------- */

static unsigned char threadBytes[8][64];

static void entropyThread(void *arg) {
  int k = (int)(intptr_t)arg;
  NL_CHECK(nl_entropy(threadBytes[k], sizeof threadBytes[k]) == 1);
}

static void testEntropy(void) {
  static unsigned char big[65536];
  unsigned char a[32], b[32];
  long counts[256] = {0}, ones = 0, missing = 0;
  nlt_Thread t[8];
  size_t i;
  int j, k, started = 0, equal = 0;
  NL_CHECK(nl_entropy(a, 0) == 1);
  NL_CHECK(nl_entropy(a, sizeof a) == 1);
  NL_CHECK(nl_entropy(b, sizeof b) == 1);
  NL_CHECK(memcmp(a, b, sizeof a) != 0);
  /* more than one chunk; every byte value appears, half of the bits set
     (65536 bytes: the chance that one value is missing is about 1e-109;
     the bit count lies within 14 standard deviations) */
  memset(big, 0, sizeof big);
  NL_CHECK(nl_entropy(big, sizeof big) == 1);
  for (i = 0; i < sizeof big; i++) {
    counts[big[i]]++;
    for (j = 0; j < 8; j++)
      ones += (big[i] >> j) & 1;
  }
  for (j = 0; j < 256; j++)
    missing += counts[j] == 0;
  NL_CHECK_I64(missing, ==, 0);
  NL_CHECK_I64(ones, >, 262144 - 3600);
  NL_CHECK_I64(ones, <, 262144 + 3600);
  /* from several threads at once */
  for (k = 0; k < 8; k++)
    started += nlt_threadStart(&t[k], entropyThread, (void *)(intptr_t)k);
  for (k = 0; k < started; k++)
    nlt_threadJoin(t[k]);
  NL_CHECK_I64(started, ==, 8);
  for (k = 0; k < 8; k++)
    for (j = k + 1; j < 8; j++)
      equal += memcmp(threadBytes[k], threadBytes[j], 64) == 0;
  NL_CHECK_I64(equal, ==, 0);
}

/* nl_testProcessMemory (test-lanes, #255): positive values, and 64 MB
   that are written grow both by at least 48 MB */
static void testProcessMemory(void) {
#if defined(NL_TEST_HOOKS)
  enum { SIZE = 64 << 20 };
  int64_t res0, priv0, res1, priv1;
  unsigned char *p;
  NL_CHECK(nl_testProcessMemory(&res0, &priv0) == 1);
  NL_CHECK_I64(res0, >, 0);
  NL_CHECK_I64(priv0, >, 0);
  NL_CHECK_I64(priv0, <=, res0);
  p = nl_alloc(SIZE, NULL);
  NL_CHECK(p != NULL);
  if (p == NULL)
    return;
  memset(p, 1, SIZE);
  NL_CHECK(nl_testProcessMemory(&res1, &priv1) == 1);
  NL_CHECK_I64(res1 - res0, >=, 48 << 20);
  NL_CHECK_I64(priv1 - priv0, >=, 48 << 20);
  NL_CHECK_I64(p[SIZE - 1], ==, 1);
  nl_free(p, SIZE);
#else
  NL_CHECK_MSG(0, "NL_TEST_HOOKS is not defined in a build with tests");
#endif
}

int main(void) {
  NL_RUN(testOverflow);
  NL_RUN(testUmul128);
  NL_RUN(testFloat);
  NL_RUN(testAtomics);
  NL_RUN(testAlloc);
  NL_RUN(testFailSwitch);
  NL_RUN(testAllocThreads);
  NL_RUN(testKeepReuse);
  NL_RUN(testKeepRelease);
  NL_RUN(testKeepRandom);
  NL_RUN(testKeepThreads);
  NL_RUN(testOnce);
  NL_RUN(testThreadHook);
  NL_RUN(testEntropy);
  NL_RUN(testProcessMemory);
  return nlt_finish();
}
