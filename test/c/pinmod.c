/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** pinmod.c - a module for test_port_pin.c, built twice (one copy is
** pinned, the other is the control). Built like numlu: numlu::options
** (on Linux -fvisibility=hidden) and NL_EXPORT on the one exported
** function.
*/

#include "nlport.h"

static int pinmodValue = 12345;

/* Exported: the address of static data inside this module */
NL_EXPORT int *pinmodData(void);

NL_EXPORT int *pinmodData(void) {
  return &pinmodValue;
}

/* Not exported: external linkage without NL_EXPORT must stay invisible */
int pinmodHidden(void);

int pinmodHidden(void) {
  return pinmodValue;
}
