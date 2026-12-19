/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** test_nltest.c - checks the test framework nltest.h itself (test-c)
**
**   test_nltest        every check passes, exit code 0
**   test_nltest fail   one failing check of each kind: six messages,
**                      the summary "6 of 22 checks failed", exit code 1
**   test_nltest none   no check runs: exit code 1
**
** test/c/CMakeLists.txt registers all three, the last two with the
** expected exit code and messages.
*/

#include <math.h>

#include "nltest.h"

static int calls;

static int64_t next(void) {
  return ++calls;
}

static void testPass(void) {
  const char *s = "abc";
  char buf[4] = "abc";
  NL_CHECK(1);
  NL_CHECK(s != NULL);
  NL_CHECK_MSG(2 > 1, "%d > %d", 2, 1);
  NL_CHECK_I64(INT64_MIN, <, INT64_MAX);
  NL_CHECK_I64(-3, ==, -3);
  NL_CHECK_U64(UINT64_MAX, >, 0);
  NL_CHECK_F64(0.1 + 0.2, !=, 0.3);
  NL_CHECK_F64(-0.0, ==, 0.0);
  NL_CHECK_F64(NAN, !=, NAN);
  NL_CHECK_STR(s, buf);
  NL_CHECK_STR(NULL, NULL);
}

/* Each operand is evaluated exactly once, also on failure */
static void testOnce(void) {
  calls = 0;
  NL_CHECK_I64(next(), ==, 1);
  NL_CHECK_I64(calls, ==, 1);
  NL_CHECK_U64(next(), ==, 2);
  NL_CHECK_F64(next(), ==, 3.0);
  NL_CHECK_I64(calls, ==, 3);
}

/* Must fail: one check of each kind */
static void testFail(void) {
  NL_CHECK(1 == 2);
  NL_CHECK_MSG(0, "message %d", 42);
  NL_CHECK_I64(-1, >, 1);
  NL_CHECK_U64(1, ==, 2);
  NL_CHECK_F64(NAN, ==, NAN);
  NL_CHECK_STR("a", NULL);
}

int main(int argc, char **argv) {
  if (argc > 1 && strcmp(argv[1], "none") == 0)
    return nlt_finish();
  NL_RUN(testPass);
  NL_RUN(testOnce);
  if (argc > 1 && strcmp(argv[1], "fail") == 0)
    NL_RUN(testFail);
  return nlt_finish();
}
