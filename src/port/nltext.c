/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** nltext.c - numbers to and from text, and the texts of error codes (see
** nlport.h; design section 13, #174, #196, #237; G34, G40)
**
** snprintf and strtod of the C runtime do the conversion; this file only
** fixes the locale, writes and reads NaN and the infinities itself and
** refuses every text that is not in decimal notation before strtod sees
** it. On Linux (POSIX.1-2008 through _POSIX_C_SOURCE=200809L, no
** _GNU_SOURCE) each call switches the calling thread to a "C" locale with
** uselocale and back; strerror_r is then the POSIX one returning int.
*/

#include "nlport.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <locale.h>
#endif

/* ---- The "C" locale ------------------------------------------------------ */

#if defined(_WIN32)

int nl_textInit(void) {
  return 1;
}

#define TEXT_BEGIN() ((void)0)
#define TEXT_END() ((void)0)

#else

static nl_OnceFlag cLocaleOnce = NL_ONCE_INIT;
static locale_t cLocale;          /* (locale_t)0 if newlocale failed */

static void createCLocale(void) {
  /* never freed: numlu stays loaded until the process ends (-z nodelete) */
  cLocale = newlocale(LC_ALL_MASK, "C", (locale_t)0);
}

int nl_textInit(void) {
  nl_once(&cLocaleOnce, createCLocale);
  return cLocale != (locale_t)0;
}

/* Between TEXT_BEGIN and TEXT_END the calling thread uses the "C" locale;
   nothing in between may return or longjmp. nl_textInit must have
   returned 1. */
#define TEXT_BEGIN() locale_t previousLocale_ = uselocale(cLocale)
#define TEXT_END() ((void)uselocale(previousLocale_))

#endif

/* ---- Writing ----------------------------------------------------------- */

/* Copies the text t into buf; its length, or 0 if it does not fit */
static int copyText(char *buf, size_t size, const char *t) {
  size_t n = strlen(t);
  if (n >= size)
    return 0;
  memcpy(buf, t, n + 1);
  return (int)n;
}

/* One snprintf call with a literal format; the length, or 0 if the text
   does not fit or snprintf fails */
static int format(char *buf, size_t size, double v, char conv,
                  int precision) {
  int n;
  switch (conv) {
  case 'g':
    n = snprintf(buf, size, "%.*g", precision, v);
    break;
  case 'e':
    n = snprintf(buf, size, "%.*e", precision, v);
    break;
  default:
    n = snprintf(buf, size, "%.*f", precision, v);
    break;
  }
  if (n <= 0 || (size_t)n >= size)
    return 0;
  return n;
}

int nl_doubleToText(char *buf, size_t size, double v, char conv,
                    int precision) {
  int n = 0;
  if (buf == NULL || size == 0)
    return 0;
  buf[0] = '\0';
  if (conv != 'g' && conv != 'e' && conv != 'f')
    return 0;
  if (precision < 0
      && !(precision == NL_SHORTEST && conv == 'g'))
    return 0;
  if (precision > NL_TEXT_MAX_PRECISION)
    return 0;

  /* NaN and the infinities never reach the C runtime, which writes -nan,
     -nan(ind) or 1.#INF depending on system and sign */
  if (isnan(v))
    n = copyText(buf, size, "nan");
  else if (isinf(v))
    n = copyText(buf, size, v > 0 ? "inf" : "-inf");
  else if (nl_textInit()) {
    TEXT_BEGIN();
    if (precision == NL_SHORTEST) {
      int p;
      for (p = 15; p <= 17; p++) {
        n = format(buf, size, v, 'g', p);
        /* %.17g always reads back; ==, because the text keeps the sign
           of a zero */
        if (n == 0 || p == 17 || strtod(buf, NULL) == v)
          break;
      }
    } else {
      n = format(buf, size, v, conv, precision);
    }
    TEXT_END();
  }
  if (n == 0)
    buf[0] = '\0';
  return n;
}

/* ---- Reading ----------------------------------------------------------- */

static int isBlank(char c) {
  return c == ' ' || c == '\t';
}

static int isDigit(char c) {
  return c >= '0' && c <= '9';
}

/* 1 if s[0], ..., s[n - 1] is the lower-case word w, regardless of case
   (ASCII only, without the locale of tolower) */
static int isWord(const char *s, size_t n, const char *w) {
  size_t i;
  if (strlen(w) != n)
    return 0;
  for (i = 0; i < n; i++) {
    char c = s[i];
    if (c >= 'A' && c <= 'Z')
      c = (char)(c - 'A' + 'a');
    if (c != w[i])
      return 0;
  }
  return 1;
}

/* The length of the decimal number at the start of s[0], ..., s[n - 1]
   (sign, digits, point, exponent), or 0 if there is none */
static size_t decimalLength(const char *s, size_t n) {
  size_t i = 0, digits = 0;
  if (i < n && (s[i] == '+' || s[i] == '-'))
    i++;
  for (; i < n && isDigit(s[i]); i++)
    digits++;
  if (i < n && s[i] == '.') {
    i++;
    for (; i < n && isDigit(s[i]); i++)
      digits++;
  }
  if (digits == 0)
    return 0;
  if (i < n && (s[i] == 'e' || s[i] == 'E')) {
    size_t j = i + 1, expDigits = 0;
    if (j < n && (s[j] == '+' || s[j] == '-'))
      j++;
    for (; j < n && isDigit(s[j]); j++)
      expDigits++;
    if (expDigits == 0)
      return 0;                   /* "1e" or "1e+": not a number */
    i = j;
  }
  return i;
}

static double fromBits(uint64_t u) {
  double d;
  memcpy(&d, &u, sizeof d);
  return d;
}

int nl_textToDouble(const char *s, size_t len, double *v) {
  size_t a = 0, b = len, n;
  const char *t;
  int negative;
  if (s == NULL || v == NULL || s[len] != '\0')
    return 0;
  while (a < b && isBlank(s[a]))
    a++;
  while (b > a && isBlank(s[b - 1]))
    b--;
  if (a == b)
    return 0;
  t = s + a;
  n = b - a;

  /* nan, inf, infinity: not through strtod, which also takes nan(...) */
  negative = t[0] == '-';
  if (t[0] == '+' || t[0] == '-') {
    if (isWord(t + 1, n - 1, "nan")) {
      *v = fromBits(UINT64_C(0x7FF8000000000000));
      return 1;
    }
    if (isWord(t + 1, n - 1, "inf") || isWord(t + 1, n - 1, "infinity")) {
      *v = fromBits(negative ? UINT64_C(0xFFF0000000000000)
                             : UINT64_C(0x7FF0000000000000));
      return 1;
    }
  } else {
    if (isWord(t, n, "nan")) {
      *v = fromBits(UINT64_C(0x7FF8000000000000));
      return 1;
    }
    if (isWord(t, n, "inf") || isWord(t, n, "infinity")) {
      *v = fromBits(UINT64_C(0x7FF0000000000000));
      return 1;
    }
  }

  /* decimal notation only; hexadecimal and anything else stops here */
  if (decimalLength(t, n) != n)
    return 0;
  if (!nl_textInit())
    return 0;
  {
    char *end = NULL;
    double r;
    TEXT_BEGIN();
    r = strtod(t, &end);          /* ERANGE ignored: inf, 0 or subnormal */
    TEXT_END();
    if (end != t + n)             /* cannot happen after the check above */
      return 0;
    *v = r;
  }
  return 1;
}

/* ---- Error texts ------------------------------------------------------- */

void nl_errorText(int errnum, char *buf, size_t size) {
  int rc;
  if (buf == NULL || size == 0)
    return;
  buf[0] = '\0';
#if defined(_WIN32)
  rc = (int)strerror_s(buf, size, errnum);
#else
  if (nl_textInit()) {
    TEXT_BEGIN();
    rc = strerror_r(errnum, buf, size);
    TEXT_END();
  } else {
    rc = strerror_r(errnum, buf, size);
  }
#endif
  /* a text cut to the buffer (ERANGE) or one for an unknown code (glibc:
     EINVAL with "Unknown error <n>") is kept */
  if (rc != 0 && buf[0] == '\0')
    (void)snprintf(buf, size, "error %d", errnum);
}
