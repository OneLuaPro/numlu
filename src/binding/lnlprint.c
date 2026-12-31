/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** lnlprint.c - arrays as text: the metamethod __tostring, which print(A)
** and tostring(A) call, and numlu.printoptions (task api-print; design
** sections 8 and 13, #39, #54, #87, #107, #205, #237, #265; G68, G95)
**
** The text is the header line, then the elements row by row. What is shown
** is fixed first (Axis: every element, or both ends), then two walks over
** the shown elements settle the common number format and the common width,
** and a third writes. All walks read through a view of the array that lies
** on the Lua stack: the text buffer allocates through Lua and may run a
** finalizer that releases the array (G93). No walk keeps an element, so
** another lane that writes meanwhile can only spoil the alignment.
*/

/***
@module numlu
*/

#include "lnlmodule.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lnlarray.h"
#include "lnlcall.h"
#include "lnloptions.h"
#include "nldtype.h"

/***
Output.
`print(A)` and `tostring(A)` give an array as text (`array:__tostring`
below); `printoptions` sets how.
@section output
*/

/* ---- printoptions ------------------------------------------------------- */

typedef struct Options {
  int64_t precision;              /* decimals of a float, 0 ... 17 */
  int64_t threshold;              /* arrays with so many elements are
                                     shortened */
  int64_t linewidth;              /* characters of a line, at least 1 */
} Options;

static const Options defaults = {4, 1000, 100};

/* 17 significant digits read back as the same float64; more decimals say
   nothing of a number from 1 on */
#define MAX_PRECISION 17

/* Registry key of the userdata with the Options of the state, which the
   first numlu.printoptions{...} creates */
static const char optionsKey = 0;

static Options getOptions(lua_State *L) {
  const Options *o;
  Options r = defaults;
  lua_rawgetp(L, LUA_REGISTRYINDEX, &optionsKey);
  o = (const Options *)lua_touserdata(L, -1);
  if (o != NULL)
    r = *o;
  lua_pop(L, 1);
  return r;
}

static void setInteger(lua_State *L, const char *name, int64_t v) {
  lua_pushinteger(L, (lua_Integer)v);
  lua_setfield(L, -2, name);
}

/***
Sets or queries how arrays are printed.

- `precision`: the most digits after the decimal point, 0 to 17; zeros that
  all numbers have at the end are left out.
- `threshold`: an array with at least so many elements is shortened to both
  ends of its axes; `math.maxinteger` shows every array in full.
- `linewidth`: the most characters in a line; a matrix with longer rows is
  printed in blocks of columns.

The settings belong to the Lua state; a new lane starts with the defaults.
They change the text only, never the elements.
NumPy: `np.set_printoptions(precision=8, threshold=1000, linewidth=75)`
(its defaults) · Fortran: the format of `write` (MATLAB `format`)
@function printoptions
@tparam[opt] table opts `precision` (an integer from 0 to 17, default 4),
`threshold` (an integer ≥ 0, default 1000), `linewidth` (an integer ≥ 1,
default 100); the options not given keep their values; without the table it
only queries
@treturn table the settings before the call:
`{precision, threshold, linewidth}`
@raise an `error()` for an unknown option and a value outside its range;
nothing is set then
@usage local old = numlu.printoptions{precision = 2}
print(numlu.array{1 / 3, 2 / 3})
--> numlu.array<float64>(2)
-->   0.33  0.67
numlu.printoptions(old)
*/
static int l_printoptions(lua_State *L) {
  static const char fname[] = "numlu.printoptions";
  static const lnl_Option opts[] = {
    {"precision", LNL_OPT_INTEGER, NULL},
    {"threshold", LNL_OPT_INTEGER, NULL},
    {"linewidth", LNL_OPT_INTEGER, NULL},
    {NULL, 0, NULL}
  };
  const Options old = getOptions(L);
  Options o = old;
  lnl_OptValue v[3];
  if (lnl_checkOptions(L, 1, fname, opts, v) > 0) {
    if (v[0].type != 0) {
      o.precision = (int64_t)v[0].i;
      if (o.precision < 0 || o.precision > MAX_PRECISION)
        return lnl_error(L, fname, "option 'precision' must be 0..%d, got "
                         "%I", MAX_PRECISION, (LUAI_UACINT)v[0].i);
    }
    if (v[1].type != 0) {
      o.threshold = (int64_t)v[1].i;
      if (o.threshold < 0)
        return lnl_error(L, fname, "option 'threshold' must be >= 0, got "
                         "%I", (LUAI_UACINT)v[1].i);
    }
    if (v[2].type != 0) {
      o.linewidth = (int64_t)v[2].i;
      if (o.linewidth < 1)
        return lnl_error(L, fname, "option 'linewidth' must be >= 1, got "
                         "%I", (LUAI_UACINT)v[2].i);
    }
    *(Options *)lua_newuserdatauv(L, sizeof o, 0) = o;
    lua_rawsetp(L, LUA_REGISTRYINDEX, &optionsKey);
  }
  lua_createtable(L, 0, 3);
  setInteger(L, "precision", old.precision);
  setInteger(L, "threshold", old.threshold);
  setInteger(L, "linewidth", old.linewidth);
  return 1;
}

const luaL_Reg lnl_printFuncs[] = {
  {"printoptions", l_printoptions},
  {NULL, NULL}
};

/* ---- What is shown ------------------------------------------------------ */

/* A shortened axis shows so many places at each end */
#define EDGE 3

/* The places of one axis, or the 2-D slices of an array with more axes,
   as items: all of them, or EDGE at each end and "..." between them */
typedef struct Axis {
  int64_t n;                      /* the places */
  int64_t items;
  int cut;                        /* 1: item EDGE is "..." */
} Axis;

static Axis makeAxis(int64_t n, int shorten) {
  Axis x;
  x.n = n;
  x.cut = shorten && n > 2 * EDGE;
  x.items = x.cut ? 2 * EDGE + 1 : n;
  return x;
}

/* The place (from 0) that item t shows, -1 for "..." */
static int64_t placeOf(const Axis *x, int64_t t) {
  if (!x->cut || t < EDGE)
    return t;
  return t == EDGE ? -1 : x->n - x->items + t;
}

typedef struct Print {
  const nl_Array *v;              /* the view that is read */
  int kind;                       /* NL_KIND_* of its dtype */
  int single;                     /* the elements are float32 numbers */
  Options o;
  Axis rows, cols, slices;        /* a 1-D array is one row */
  int64_t rowStride, colStride;   /* bytes */
  /* the number format of all floats: conv 'f' or 'e' with decimals */
  char conv;
  int decimals;
  int fixedDecimals, expDecimals; /* what each of the two needs */
  /* the characters of an element: of the real and the imaginary part,
     the second with its sign and the i (0 for the other kinds) */
  int64_t reWidth, imWidth;
  /* the text */
  luaL_Buffer b;
  int64_t spaces;                 /* before the next text of the line, so
                                     that no line ends with a space */
} Print;

/* The byte offset of the first element of 2-D slice s (from 0; the slices
   count in column order) */
static int64_t sliceOffset(const nl_Array *v, int64_t s) {
  const int64_t *shape = nl_arrayShape(v), *strides = nl_arrayStrides(v);
  int64_t offset = 0;
  int32_t k;
  for (k = 2; k < v->ndim; k++) {
    offset += s % shape[k] * strides[k];
    s /= shape[k];
  }
  return offset;
}

/* ---- Numbers ------------------------------------------------------------ */

/* The digits after the point of the text t of a finite number, without
   the zeros at the end; *x is its exponent (0 if it has none) */
static int decimalsOf(const char *t, int *x) {
  int n = 0, k;
  *x = 0;
  while (*t != '\0' && *t != '.' && *t != 'e')
    t++;
  if (*t == '.')
    for (k = 1, t++; *t >= '0' && *t <= '9'; k++, t++)
      if (*t != '0')
        n = k;
  if (*t == 'e')
    *x = (int)strtol(t + 1, NULL, 10);
  return n;
}

/* The digits after the point in the shortest form d.ddde+xx that reads
   back as v (for a float32 number, as the same float32 number), and its
   exponent. The digits beyond them say nothing about the element: 0.1 in
   float32 is 0.1, not 0.10000000149011612. */
static int shortest(double v, int single, int *x) {
  char t[NL_DOUBLE_TEXT_SIZE];
  int digits = single ? 5 : 14, last = single ? 8 : 16;
  for (; ; digits++) {
    double back = 0.0;
    int len = nl_doubleToText(t, sizeof t, v, 'e', digits);
    if (digits == last || !nl_textToDouble(t, (size_t)len, &back)
        || (single ? (float)back == (float)v : back == v))
      return decimalsOf(t, x);
  }
}

/* Takes the number v into account for the common format: how many decimals
   it needs in either notation, at most precision, and whether the fixed
   notation would show it badly: 10^8 or more, or a small number, rounded
   to precision, of which not even one digit is left */
static void noteNumber(Print *p, double v) {
  char t[NL_DOUBLE_TEXT_SIZE];
  int precision = (int)p->o.precision, fixed, expo, x, unused;
  if (!isfinite(v))
    return;
  expo = shortest(v, p->single, &x);
  if (x >= 8)
    p->conv = 'e';
  fixed = expo > x ? expo - x : 0;
  if (expo > precision) {                       /* rounding may leave fewer
                                                   digits and raise x */
    nl_doubleToText(t, sizeof t, v, 'e', precision);
    expo = decimalsOf(t, &x);
  }
  if (x < -precision)
    p->conv = 'e';
  if (fixed > precision) {
    nl_doubleToText(t, sizeof t, v, 'f', precision);
    fixed = decimalsOf(t, &unused);
  }
  if (expo > p->expDecimals)
    p->expDecimals = expo;
  if (fixed > p->fixedDecimals)
    p->fixedDecimals = fixed;
}

/* Writes v in the common format into t; returns the length */
static int numberText(const Print *p, double v,
                      char t[NL_DOUBLE_TEXT_SIZE]) {
  return nl_doubleToText(t, NL_DOUBLE_TEXT_SIZE, v, p->conv, p->decimals);
}

/* ---- Elements ----------------------------------------------------------- */

/* The first walk: the format */
static void noteFormat(Print *p, const lnl_Element *e) {
  if (p->kind == NL_KIND_COMPLEX) {
    noteNumber(p, e->z.re);
    noteNumber(p, e->z.im);
  } else {
    noteNumber(p, e->d);
  }
}

/* The text of an element: re, and im with its sign and the i for a complex
   element, else empty */
static void elementText(const Print *p, const lnl_Element *e,
                        char re[NL_DOUBLE_TEXT_SIZE],
                        char im[NL_DOUBLE_TEXT_SIZE + 2]) {
  char t[NL_DOUBLE_TEXT_SIZE];
  im[0] = '\0';
  switch (p->kind) {
  case NL_KIND_BOOL:
    snprintf(re, NL_DOUBLE_TEXT_SIZE, "%s", e->b ? "true" : "false");
    break;
  case NL_KIND_INT:
    snprintf(re, NL_DOUBLE_TEXT_SIZE, "%" PRId64, e->i);
    break;
  case NL_KIND_FLOAT:
    numberText(p, e->d, re);
    break;
  default:                                      /* NL_KIND_COMPLEX */
    numberText(p, e->z.re, re);
    numberText(p, e->z.im, t);
    snprintf(im, NL_DOUBLE_TEXT_SIZE + 2, "%s%si", t[0] == '-' ? "" : "+",
             t);
    break;
  }
}

/* The second walk: the width */
static void noteWidth(Print *p, const lnl_Element *e) {
  char re[NL_DOUBLE_TEXT_SIZE], im[NL_DOUBLE_TEXT_SIZE + 2];
  elementText(p, e, re, im);
  if ((int64_t)strlen(re) > p->reWidth)
    p->reWidth = (int64_t)strlen(re);
  if ((int64_t)strlen(im) > p->imWidth)
    p->imWidth = (int64_t)strlen(im);
}

static void readAt(const Print *p, int64_t offset, lnl_Element *e) {
  lnl_readElement(p->v->dtype, nl_arrayData(p->v) + offset, e);
}

/* Calls f for every shown element */
static void eachShown(Print *p, void (*f)(Print *, const lnl_Element *)) {
  int64_t s, i, j;
  for (s = 0; s < p->slices.items; s++) {
    int64_t slice = placeOf(&p->slices, s), start;
    if (slice < 0)
      continue;
    start = sliceOffset(p->v, slice);
    for (j = 0; j < p->cols.items; j++) {
      int64_t col = placeOf(&p->cols, j);
      if (col < 0)
        continue;
      for (i = 0; i < p->rows.items; i++) {
        int64_t row = placeOf(&p->rows, i);
        lnl_Element e;
        if (row < 0)
          continue;
        readAt(p, start + row * p->rowStride + col * p->colStride, &e);
        f(p, &e);
      }
    }
  }
}

/* ---- Lines -------------------------------------------------------------- */

static void newLine(Print *p) {
  luaL_addchar(&p->b, '\n');
  p->spaces = 0;
}

static void addText(Print *p, const char *t) {
  for (; p->spaces > 0; p->spaces--)
    luaL_addchar(&p->b, ' ');
  luaL_addstring(&p->b, t);
}

static void addInteger(Print *p, const char *before, int64_t v) {
  char t[32];
  snprintf(t, sizeof t, "%" PRId64, v);
  addText(p, before);
  addText(p, t);
}

/* An element: two spaces, the real part flush right, the imaginary part
   flush left, so that the signs between them stand below each other */
static void addElement(Print *p, const lnl_Element *e) {
  char re[NL_DOUBLE_TEXT_SIZE], im[NL_DOUBLE_TEXT_SIZE + 2];
  elementText(p, e, re, im);
  p->spaces += 2 + p->reWidth - (int64_t)strlen(re);
  addText(p, re);
  addText(p, im);
  p->spaces += p->imWidth - (int64_t)strlen(im);
}

/* The item behind the last one of a line that begins with item t of the
   columns: as many as the line width allows, at least one element */
static int64_t lineEnd(const Print *p, int64_t t) {
  int64_t used = 0;
  int some = 0;
  for (; t < p->cols.items; t++) {
    int gap = placeOf(&p->cols, t) < 0;
    used += 2 + (gap ? 3 : p->reWidth + p->imWidth);
    if (used > p->o.linewidth && some)
      break;
    if (!gap)
      some = 1;
  }
  return t;
}

/* The line of the row that starts at the byte offset start, items from ...
   to - 1 of its columns */
static void addRow(Print *p, int64_t start, int64_t from, int64_t to) {
  int64_t j;
  newLine(p);
  for (j = from; j < to; j++) {
    int64_t col = placeOf(&p->cols, j);
    if (col < 0) {
      p->spaces += 2;
      addText(p, "...");
    } else {
      lnl_Element e;
      readAt(p, start + col * p->colStride, &e);
      addElement(p, &e);
    }
  }
}

/* The heading "(:, :, 2, 1)" of slice s, "(:, 1:9)" of the columns of the
   items from ... to - 1 if they are not all, or both */
static void addHeading(Print *p, int64_t s, int64_t from, int64_t to) {
  const int64_t *shape = nl_arrayShape(p->v);
  int32_t k;
  newLine(p);
  if (from == 0 && to == p->cols.items) {
    addText(p, "(:, :");
  } else {
    int64_t first = placeOf(&p->cols, from), last = placeOf(&p->cols, to - 1);
    if (first < 0)                              /* "..." stands at an end */
      first = placeOf(&p->cols, from + 1);
    if (last < 0)
      last = placeOf(&p->cols, to - 2);
    addInteger(p, "(:, ", first + 1);
    if (last > first)
      addInteger(p, ":", last + 1);
  }
  for (k = 2; k < p->v->ndim; k++) {
    addInteger(p, ", ", s % shape[k] + 1);
    s /= shape[k];
  }
  addText(p, ")");
}

/* The rows of slice s, in blocks of the columns that fit into a line */
static void addSlice(Print *p, int64_t s) {
  int64_t start = sliceOffset(p->v, s), from, to, i;
  for (from = 0; from < p->cols.items; from = to) {
    to = lineEnd(p, from);
    if (p->v->ndim > 2 || (p->v->ndim == 2 && to - from < p->cols.items))
      addHeading(p, s, from, to);
    for (i = 0; i < p->rows.items; i++) {
      int64_t row = placeOf(&p->rows, i);
      if (row < 0) {
        newLine(p);
        addText(p, "  ...");
      } else {
        addRow(p, start + row * p->rowStride, from, to);
      }
    }
  }
}

/* "numlu.array<float64>(3, 4)" */
static void addHeader(Print *p, const nl_Array *a) {
  int32_t k;
  addText(p, LNL_ARRAY_MT "<");
  addText(p, nl_dtype(a->dtype)->name);
  for (k = 0; k < a->ndim; k++)
    addInteger(p, k == 0 ? ">(" : ", ", nl_arrayShape(a)[k]);
  addText(p, ")");
}

/* Settles what is shown of the view p->v, which has elements, and how */
static void layOut(Print *p) {
  const int64_t *shape = nl_arrayShape(p->v);
  const int64_t *strides = nl_arrayStrides(p->v);
  int64_t count = nl_arrayCount(p->v);
  int shorten = count >= p->o.threshold, matrix = p->v->ndim > 1;
  int64_t m = matrix ? shape[0] : 1, n = shape[matrix ? 1 : 0];
  p->rows = makeAxis(m, shorten);
  p->cols = makeAxis(n, shorten);
  p->slices = makeAxis(count / m / n, shorten);
  p->rowStride = matrix ? strides[0] : 0;
  p->colStride = strides[matrix ? 1 : 0];
  p->conv = 'f';
  p->fixedDecimals = p->expDecimals = p->o.precision > 0 ? 1 : 0;
  p->reWidth = p->imWidth = 0;
  if (p->kind == NL_KIND_FLOAT || p->kind == NL_KIND_COMPLEX)
    eachShown(p, noteFormat);
  p->decimals = p->conv == 'f' ? p->fixedDecimals : p->expDecimals;
  eachShown(p, noteWidth);
}

int lnl_arrayToString(lua_State *L) {
  lnl_Call call;
  Print p;
  const nl_Array *a = lnl_testArray(L, 1);
  nl_Array *v = NULL;
  int64_t s;
  if (a == NULL)
    return luaL_typeerror(L, 1, LNL_ARRAY_MT);
  lnl_callBegin(L, &call, NULL);
  if (a->buffer == NULL) {                      /* no error, as for a closed
                                                   file: messages and
                                                   debuggers print values */
    lua_pushliteral(L, LNL_ARRAY_MT " (released)");
    return 1;
  }
  p.o = getOptions(L);
  p.spaces = 0;
  p.kind = nl_dtype(a->dtype)->kind;
  p.single = a->dtype == NL_FLOAT32 || a->dtype == NL_COMPLEX64;
  if (nl_arrayCount(a) > 0) {
    v = lnl_newView(&call, 1, a->offset, a->dtype, a->ndim,
                    nl_arrayShape(a), nl_arrayStrides(a), NL_ARRAY_READONLY);
    p.v = v;
    layOut(&p);
  }
  luaL_buffinit(L, &p.b);
  addHeader(&p, a);
  if (v != NULL) {
    for (s = 0; s < p.slices.items; s++) {
      int64_t slice = placeOf(&p.slices, s);
      if (slice < 0) {
        newLine(&p);
        addText(&p, "...");
      } else {
        addSlice(&p, slice);
      }
    }
  }
  luaL_pushresult(&p.b);
  if (v != NULL)
    nl_arrayRelease(v);
  return 1;
}
