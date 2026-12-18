/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** val-gen: the program of the scratch project genchain (see its
** CMakeLists.txt). Prints the number of generated core kernels, so that
** val_gen.lua sees a change of kernels.lua arrive in the program.
*/

#include <stdio.h>

#include "gen_kernels.h"

int main(void) {
  const nl_KernelEntry *e;
  int conv = 0, cmp = 0, bin = 0, k;
  for (k = 0; k < NL_NDTYPES * NL_NDTYPES; k++)
    conv += nl_convTable[k / NL_NDTYPES][k % NL_NDTYPES] != NULL;
  for (e = nl_compareKernels; e->name; e++)
    cmp++;
  for (e = nl_binaryKernels; e->name; e++)
    bin++;
  printf("genchain: %d conversions, %d comparisons, %d basic operations\n",
         conv, cmp, bin);
  return 0;
}
