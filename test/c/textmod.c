/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** textmod.c - a module for test_port_text_locale.c, built like numlu
** (numlu::options, on Windows its own C runtime through /MT) with the
** portability layer linked in. Its exported functions call the number
** and error text functions of nlport.h from inside a module, as numlu.dll
** does.
*/

#include "nlport.h"

NL_EXPORT int textmodToText(char *buf, size_t size, double v, char conv,
                            int precision);
NL_EXPORT int textmodToDouble(const char *s, size_t len, double *v);
NL_EXPORT void textmodErrorText(int errnum, char *buf, size_t size);

NL_EXPORT int textmodToText(char *buf, size_t size, double v, char conv,
                            int precision) {
  return nl_doubleToText(buf, size, v, conv, precision);
}

NL_EXPORT int textmodToDouble(const char *s, size_t len, double *v) {
  return nl_textToDouble(s, len, v);
}

NL_EXPORT void textmodErrorText(int errnum, char *buf, size_t size) {
  nl_errorText(errnum, buf, size);
}
