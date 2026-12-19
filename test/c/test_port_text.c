/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_port_text.c - numbers to and from text and error texts of the
** portability layer (port-text; design section 13, #174, #196, #237):
** fixed texts that both C runtimes must write alike, the texts the reader
** takes and refuses, random doubles written with %.17g and in the
** shortest form and read back bit for bit (also from many threads at
** once), and error texts. The same under a German process locale is
** tested by test_port_text_locale.c.
*/

#include "nlport.h"

#include <errno.h>
#include <float.h>
#include <math.h>                 /* isfinite, INFINITY, NAN: no libm */

#include "nltest.h"

/* ---- A small deterministic generator ----------------------------------- */

typedef struct Rng {
  uint64_t s;
} Rng;

static uint64_t rnd(Rng *r) {
  /* splitmix64 */
  uint64_t z = (r->s += 0x9E3779B97F4A7C15u);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
  return z ^ (z >> 31);
}

static uint64_t toBits(double d) {
  uint64_t u;
  memcpy(&u, &d, sizeof u);
  return u;
}

static double fromBits(uint64_t u) {
  double d;
  memcpy(&d, &u, sizeof d);
  return d;
}

/* A random finite double: random bits (every exponent equally often,
   subnormals included) or, every other time, a number with few decimal
   digits as measured data have them */
static const double tens[] = {
  1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12,
  1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20
};

static double rndDouble(Rng *r) {
  for (;;) {
    uint64_t u = rnd(r);
    double d;
    if (u & 1) {
      d = fromBits(u >> 1 | (u & 2) << 62);
    } else {
      double m = (double)(int64_t)(rnd(r) % 2000001) - 1000000.0;
      int e = (int)(rnd(r) % 41) - 20;
      d = e >= 0 ? m * tens[e] : m / tens[-e];
    }
    if (isfinite(d))
      return d;
  }
}

/* ---- Writing ----------------------------------------------------------- */

typedef struct WriteCase {
  double v;
  char conv;
  int precision;
  const char *text;
} WriteCase;

static void checkWrite(const WriteCase *c, int line) {
  char buf[NL_DOUBLE_TEXT_SIZE];
  int n = nl_doubleToText(buf, sizeof buf, c->v, c->conv, c->precision);
  NL_CHECK_MSG(n == (int)strlen(c->text) && strcmp(buf, c->text) == 0,
               "case of line %d: %%.%d%c of %.17g gives \"%s\" (%d), "
               "expected \"%s\"", line, c->precision, c->conv, c->v, buf,
               n, c->text);
}

#define WRITE(v, conv, p, text) {v, conv, p, text}

static void testWrite(void) {
  static const WriteCase cases[] = {
    /* %.17g: 17 significant digits, exponent with at least two digits */
    WRITE(0.1, 'g', 17, "0.10000000000000001"),
    WRITE(1.0 / 3.0, 'g', 17, "0.33333333333333331"),
    WRITE(1e-5, 'g', 17, "1.0000000000000001e-05"),
    WRITE(1e300, 'g', 17, "1.0000000000000001e+300"),
    WRITE(1e23, 'g', 17, "9.9999999999999992e+22"),
    WRITE(4.9406564584124654e-324, 'g', 17, "4.9406564584124654e-324"),
    WRITE(2.2250738585072014e-308, 'g', 17, "2.2250738585072014e-308"),
    WRITE(DBL_MAX, 'g', 17, "1.7976931348623157e+308"),
    WRITE(9007199254740992.0, 'g', 17, "9007199254740992"),
    WRITE(-0.0, 'g', 17, "-0"),
    WRITE(0.0, 'g', 17, "0"),
    /* the shortest of %.15g, %.16g, %.17g that reads back */
    WRITE(0.1, 'g', NL_SHORTEST, "0.1"),
    WRITE(0.3, 'g', NL_SHORTEST, "0.3"),
    WRITE(1.0 / 3.0, 'g', NL_SHORTEST, "0.3333333333333333"),
    WRITE(2.0 / 3.0, 'g', NL_SHORTEST, "0.6666666666666666"),
    WRITE(1e-5, 'g', NL_SHORTEST, "1e-05"),
    WRITE(1e23, 'g', NL_SHORTEST, "1e+23"),
    WRITE(1e300, 'g', NL_SHORTEST, "1e+300"),
    WRITE(123456789012345678.0, 'g', NL_SHORTEST, "1.2345678901234568e+17"),
    WRITE(4.9406564584124654e-324, 'g', NL_SHORTEST,
          "4.94065645841247e-324"),
    WRITE(1.4821969375237396e-323, 'g', NL_SHORTEST,
          "1.48219693752374e-323"),
    WRITE(DBL_MAX, 'g', NL_SHORTEST, "1.7976931348623157e+308"),
    WRITE(-0.0, 'g', NL_SHORTEST, "-0"),
    WRITE(-2.5, 'g', NL_SHORTEST, "-2.5"),
    /* exact ties round to even in both C runtimes */
    WRITE(0.5, 'f', 0, "0"),
    WRITE(1.5, 'f', 0, "2"),
    WRITE(2.5, 'f', 0, "2"),
    WRITE(0.125, 'f', 2, "0.12"),
    WRITE(0.375, 'f', 2, "0.38"),
    WRITE(1234.5, 'e', 3, "1.234e+03"),
    /* exact decimal digits of the binary value */
    WRITE(0.1, 'f', 20, "0.10000000000000000555"),
    WRITE(0.0009765625, 'f', 10, "0.0009765625"),
    WRITE(1e22, 'f', 0, "10000000000000000000000"),
    WRITE(0.1, 'e', 0, "1e-01"),
    WRITE(-1.0, 'e', 4, "-1.0000e+00"),
    WRITE(1.0, 'g', 0, "1"),
    WRITE(100000.0, 'g', 4, "1e+05"),
    WRITE(0.0001, 'g', 4, "0.0001"),
    /* NaN and the infinities, whatever conv and precision */
    WRITE(INFINITY, 'g', 17, "inf"),
    WRITE(-INFINITY, 'g', 17, "-inf"),
    WRITE(INFINITY, 'f', 99, "inf"),
    WRITE(-INFINITY, 'e', 0, "-inf"),
    WRITE(-INFINITY, 'g', NL_SHORTEST, "-inf"),
  };
  char buf[NL_DOUBLE_TEXT_SIZE], small[8];
  double nans[3];
  size_t i;
  int n;

  for (i = 0; i < sizeof cases / sizeof cases[0]; i++)
    checkWrite(&cases[i], (int)i + 1);

  /* NaN of either sign and with a payload: "nan" */
  nans[0] = fromBits(UINT64_C(0x7FF8000000000000));
  nans[1] = fromBits(UINT64_C(0xFFF8000000000000));
  nans[2] = fromBits(UINT64_C(0x7FF0000000000001));
  for (i = 0; i < 3; i++) {
    NL_CHECK(nl_doubleToText(buf, sizeof buf, nans[i], 'g', 17) == 3);
    NL_CHECK_STR(buf, "nan");
    NL_CHECK(nl_doubleToText(buf, sizeof buf, nans[i], 'f', 2) == 3);
    NL_CHECK_STR(buf, "nan");
  }

  /* the longest text fits NL_DOUBLE_TEXT_SIZE */
  n = nl_doubleToText(buf, sizeof buf, -DBL_MAX, 'f', NL_TEXT_MAX_PRECISION);
  NL_CHECK_I64(n, ==, 410);
  NL_CHECK_I64(strlen(buf), ==, 410);
  NL_CHECK(strncmp(buf, "-179769313486231570814527423731704356798", 40)
           == 0);
  n = nl_doubleToText(buf, sizeof buf, -DBL_MAX, 'e', NL_TEXT_MAX_PRECISION);
  NL_CHECK_I64(n, ==, 107);

  /* invalid arguments and too small buffers: 0 and an empty string */
  NL_CHECK(nl_doubleToText(buf, sizeof buf, 1.0, 'x', 3) == 0);
  NL_CHECK_STR(buf, "");
  NL_CHECK(nl_doubleToText(buf, sizeof buf, 1.0, 'G', 3) == 0);
  NL_CHECK(nl_doubleToText(buf, sizeof buf, 1.0, 'g', -2) == 0);
  NL_CHECK(nl_doubleToText(buf, sizeof buf, 1.0, 'e', NL_SHORTEST) == 0);
  NL_CHECK(nl_doubleToText(buf, sizeof buf, 1.0, 'f', NL_SHORTEST) == 0);
  NL_CHECK(nl_doubleToText(buf, sizeof buf, 1.0, 'g',
                           NL_TEXT_MAX_PRECISION + 1) == 0);
  NL_CHECK(nl_doubleToText(buf, sizeof buf, NAN, 'x', 3) == 0);
  NL_CHECK(nl_doubleToText(NULL, 10, 1.0, 'g', 3) == 0);
  /* "0.10000000000000001" has 19 characters */
  NL_CHECK(nl_doubleToText(small, sizeof small, 0.1, 'g', 17) == 0);
  NL_CHECK_STR(small, "");
  memset(buf, 'x', sizeof buf);
  NL_CHECK(nl_doubleToText(buf, 19, 0.1, 'g', 17) == 0);
  NL_CHECK_STR(buf, "");
  NL_CHECK(nl_doubleToText(buf, 20, 0.1, 'g', 17) == 19);
  NL_CHECK_STR(buf, "0.10000000000000001");
  NL_CHECK(nl_doubleToText(buf, 4, -INFINITY, 'g', 17) == 0);
  NL_CHECK_STR(buf, "");
  NL_CHECK(nl_doubleToText(buf, 5, -INFINITY, 'g', 17) == 4);
  /* size 0: buf is not touched */
  buf[0] = 'x';
  NL_CHECK(nl_doubleToText(buf, 0, 1.0, 'g', 3) == 0);
  NL_CHECK(buf[0] == 'x');
}

/* ---- Reading ----------------------------------------------------------- */

typedef struct ReadCase {
  const char *text;
  uint64_t bits;
} ReadCase;

#define POS_INF UINT64_C(0x7FF0000000000000)
#define NEG_INF UINT64_C(0xFFF0000000000000)
#define QNAN UINT64_C(0x7FF8000000000000)

/* Reads s through nl_textToDouble; 1 if read, the value in *v */
static int readText(const char *s, double *v) {
  return nl_textToDouble(s, strlen(s), v);
}

static void testRead(void) {
  static const ReadCase taken[] = {
    {"0", UINT64_C(0)},
    {"-0", UINT64_C(0x8000000000000000)},
    {"+0.0", UINT64_C(0)},
    {"1", UINT64_C(0x3FF0000000000000)},
    {"3.5", UINT64_C(0x400C000000000000)},
    {"  3.5", UINT64_C(0x400C000000000000)},
    {"3.5\t ", UINT64_C(0x400C000000000000)},
    {"\t -3.5 \t", UINT64_C(0xC00C000000000000)},
    {"5.", UINT64_C(0x4014000000000000)},
    {".5", UINT64_C(0x3FE0000000000000)},
    {"-.5", UINT64_C(0xBFE0000000000000)},
    {"007", UINT64_C(0x401C000000000000)},
    {"1e3", UINT64_C(0x408F400000000000)},
    {"1E+3", UINT64_C(0x408F400000000000)},
    {"1000e-3", UINT64_C(0x3FF0000000000000)},
    {"0.1", UINT64_C(0x3FB999999999999A)},
    {"0.10000000000000001", UINT64_C(0x3FB999999999999A)},
    {"4.9406564584124654e-324", UINT64_C(1)},
    {"2.4703282292062328e-324", UINT64_C(1)},
    {"1.7976931348623157e308", UINT64_C(0x7FEFFFFFFFFFFFFF)},
    /* too large: infinity, too small: zero, as strtod rounds */
    {"1e999", POS_INF},
    {"-1e999", NEG_INF},
    {"1e-999", UINT64_C(0)},
    {"-1e-999", UINT64_C(0x8000000000000000)},
    /* NaN and the infinities, regardless of case */
    {"nan", QNAN},
    {"NaN", QNAN},
    {"-nan", QNAN},
    {" +NAN ", QNAN},
    {"inf", POS_INF},
    {"Inf", POS_INF},
    {"-inf", NEG_INF},
    {"+INF", POS_INF},
    {"infinity", POS_INF},
    {"-Infinity", NEG_INF},
    {"\tINFINITY\t", POS_INF},
  };
  static const char *const refused[] = {
    "", " ", "\t \t", "+", "-", ".", "-.", "e5", ".e5", "1e", "1e+", "1e-",
    "1.5.2", "1..2", "--1", "+-1", "- 1", "1 2", "1,5", "3,5", "1_000",
    /* hexadecimal and nan(...), which strtod would read */
    "0x1A", "0X1A", "0x1p3", "-0x1.8p1", "0x", "nan(0x7)", "nan()",
    "nan(ind)", "-nan(ind)", "1.#INF", "1.#QNAN",
    /* words that are almost right */
    "na", "nann", "in", "infinit", "infinityy", "infin", "+-inf", "- inf",
    /* other blanks than space and tab, and text after the number */
    "\n1", "1\n", "\r1", "1\r", "\v1", "1\f", "1x", "1e5x", "1.0f",
    "1d0", "1e5.5", "0b101", "+ 1", "\xc2\xa0\x31",
  };
  size_t i;
  double v;
  char s[8];

  for (i = 0; i < sizeof taken / sizeof taken[0]; i++) {
    int ok;
    v = 12345.0;
    ok = readText(taken[i].text, &v);
    NL_CHECK_MSG(ok && toBits(v) == taken[i].bits,
                 "\"%s\" reads as 0x%016" PRIx64 " (%d), expected "
                 "0x%016" PRIx64, taken[i].text, toBits(v), ok,
                 taken[i].bits);
  }
  for (i = 0; i < sizeof refused / sizeof refused[0]; i++) {
    v = 12345.0;
    NL_CHECK_MSG(!readText(refused[i], &v) && v == 12345.0,
                 "\"%s\" is refused", refused[i]);
  }

  /* the length counts: a text with an inner zero, a text that does not
     end at s[len], and a part of a string that ends with a zero */
  memcpy(s, "1\0" "2", 4);
  v = 12345.0;
  NL_CHECK(nl_textToDouble(s, 3, &v) == 0 && v == 12345.0);
  NL_CHECK(nl_textToDouble("12", 1, &v) == 0 && v == 12345.0);
  NL_CHECK(nl_textToDouble("12", 2, &v) == 1 && v == 12.0);
  NL_CHECK(nl_textToDouble("x", 0, &v) == 0);
  NL_CHECK(nl_textToDouble("", 0, &v) == 0);
  NL_CHECK(nl_textToDouble(NULL, 0, &v) == 0);
  NL_CHECK(nl_textToDouble("1", 1, NULL) == 0);
  NL_CHECK(nl_textInit() == 1);
}

/* ---- Round trips --------------------------------------------------------- */

/* Writes v with %.17g and in the shortest form and reads both back; the
   number of failures. The shortest form must also be no longer than
   needed: if it has more than 15 digits, one digit less does not read
   back (checked with the plain C runtime in the "C" locale of this
   program, only where the caller asks for it). */
static int roundTrip(double v, int checkShortest) {
  char buf[NL_DOUBLE_TEXT_SIZE];
  double back = 0.0;
  int fails = 0, n;
  n = nl_doubleToText(buf, sizeof buf, v, 'g', 17);
  if (n == 0 || !nl_textToDouble(buf, (size_t)n, &back)
      || toBits(back) != toBits(v))
    fails++;
  n = nl_doubleToText(buf, sizeof buf, v, 'g', NL_SHORTEST);
  back = 0.0;
  if (n == 0 || !nl_textToDouble(buf, (size_t)n, &back)
      || toBits(back) != toBits(v))
    fails++;
  if (checkShortest && n > 0) {
    char ref[64];
    int p;
    for (p = 15; p <= 17; p++) {
      snprintf(ref, sizeof ref, "%.*g", p, v);
      if (p == 17 || strtod(ref, NULL) == v)
        break;
    }
    if (strcmp(ref, buf) != 0)
      fails++;
  }
  if (fails > 0)
    NL_CHECK_MSG(0, "round trip of %.17g (0x%016" PRIx64 "): \"%s\"", v,
                 toBits(v), buf);
  return fails;
}

static void testRoundTrip(void) {
  Rng r = {42};
  int i, e, fails = 0, count = 0;
  /* every power of two, from the smallest subnormal to the largest */
  for (e = -1074; e <= 1023; e++) {
    /* 2^e and its two neighbours, built from the bits (no libm) */
    uint64_t u = e >= -1022 ? (uint64_t)(e + 1023) << 52
                            : UINT64_C(1) << (e + 1074);
    fails += roundTrip(fromBits(u), 1) + roundTrip(-fromBits(u), 1);
    fails += roundTrip(fromBits(u - 1), 1);
    fails += roundTrip(fromBits(u + 1), 1);
    count += 4;
  }
  fails += roundTrip(DBL_MAX, 1) + roundTrip(DBL_MIN, 1)
    + roundTrip(-0.0, 1) + roundTrip(0.0, 1);
  count += 4;
  for (i = 0; i < 400000; i++, count++)
    fails += roundTrip(rndDouble(&r), 1);
  NL_CHECK_MSG(fails == 0, "%d of %d round trips failed", fails, count);
  printf("info: %d doubles written with %%.17g and in the shortest form "
         "read back bit for bit\n", count);
}

/* ---- Many threads at once ---------------------------------------------- */

#define NTHREADS 8

typedef struct ThreadArg {
  uint64_t seed;
  int fails;
} ThreadArg;

static void roundTripThread(void *p) {
  ThreadArg *a = p;
  Rng r;
  int i;
  r.s = a->seed;
  for (i = 0; i < 20000; i++)
    a->fails += roundTrip(rndDouble(&r), 0);
}

/* Runs first, so that the threads also race for the "C" locale */
static void testThreads(void) {
  nlt_Thread t[NTHREADS];
  ThreadArg a[NTHREADS];
  int i, started = 0, fails = 0;
  for (i = 0; i < NTHREADS; i++) {
    a[i].seed = (uint64_t)i + 1000;
    a[i].fails = 0;
    if (nlt_threadStart(&t[i], roundTripThread, &a[i]))
      started++;
    else
      break;
  }
  NL_CHECK_I64(started, ==, NTHREADS);
  for (i = 0; i < started; i++) {
    nlt_threadJoin(t[i]);
    fails += a[i].fails;
  }
  NL_CHECK_I64(fails, ==, 0);
}

/* ---- Error texts ------------------------------------------------------- */

static void testErrorText(void) {
  char buf[NL_ERROR_TEXT_SIZE], small[8];
  /* the same English texts in both C runtimes */
  nl_errorText(ENOENT, buf, sizeof buf);
  NL_CHECK_STR(buf, "No such file or directory");
  nl_errorText(EACCES, buf, sizeof buf);
  NL_CHECK_STR(buf, "Permission denied");
  /* every code of errno.h has a text */
  nl_errorText(ERANGE, buf, sizeof buf);
  NL_CHECK(strlen(buf) > 0);
  nl_errorText(EINVAL, buf, sizeof buf);
  NL_CHECK(strlen(buf) > 0);
  /* an unknown code still gives a text */
  nl_errorText(99999, buf, sizeof buf);
  NL_CHECK(strlen(buf) > 0);
  printf("info: error 99999: \"%s\"\n", buf);
  nl_errorText(-1, buf, sizeof buf);
  NL_CHECK(strlen(buf) > 0);
  /* cut to the buffer */
  nl_errorText(ENOENT, small, sizeof small);
  NL_CHECK_I64(strlen(small), <=, 7);
  NL_CHECK(strncmp(small, "No such file or directory", strlen(small))
           == 0);
  nl_errorText(ENOENT, small, 1);
  NL_CHECK_STR(small, "");
  small[0] = 'x';
  nl_errorText(ENOENT, small, 0);
  NL_CHECK(small[0] == 'x');
  nl_errorText(ENOENT, NULL, 10);
}

int main(void) {
  NL_RUN(testThreads);
  NL_RUN(testWrite);
  NL_RUN(testRead);
  NL_RUN(testRoundTrip);
  NL_RUN(testErrorText);
  return nlt_finish();
}
