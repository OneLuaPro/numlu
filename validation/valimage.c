/*
** numlu - N-D arrays for Lua
** Copyright (c) 2026 The OneLuaPro project authors
** SPDX-License-Identifier: MIT
** See LICENSE for the full text.
*/

/*
** Imports and exports of a loaded module (see valimage.h). With static
** MKL and the static C runtime numlu.dll imports only KERNEL32.dll and
** lua55.dll and exports only luaopen_* (design sections 2 and 14, G34).
*/

#if defined(__linux__)
#define _GNU_SOURCE             /* dl_iterate_phdr, ElfW */
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#else
#include <elf.h>
#include <link.h>
#include <time.h>
#endif

#include "valimage.h"

#if defined(_WIN32)

static const unsigned char *imageBase(const void *addr) {
  HMODULE h = NULL;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                          | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          (LPCWSTR)addr, &h))
    return NULL;
  return (const unsigned char *)h;
}

static const IMAGE_DATA_DIRECTORY *directory(const unsigned char *base,
                                             int which) {
  const IMAGE_DOS_HEADER *dos = (const IMAGE_DOS_HEADER *)base;
  const IMAGE_NT_HEADERS *nt =
    (const IMAGE_NT_HEADERS *)(base + dos->e_lfanew);
  if ((DWORD)which >= nt->OptionalHeader.NumberOfRvaAndSizes)
    return NULL;
  return &nt->OptionalHeader.DataDirectory[which];
}

int viImports(const void *addr, viNameFn fn, void *ud) {
  const unsigned char *base = imageBase(addr);
  const IMAGE_DATA_DIRECTORY *d;
  int count = 0;
  char name[300];
  if (base == NULL)
    return -1;
  d = directory(base, IMAGE_DIRECTORY_ENTRY_IMPORT);
  if (d != NULL && d->Size != 0) {
    const IMAGE_IMPORT_DESCRIPTOR *imp =
      (const IMAGE_IMPORT_DESCRIPTOR *)(base + d->VirtualAddress);
    for (; imp->Name != 0; imp++, count++)
      fn((const char *)(base + imp->Name), ud);
  }
  d = directory(base, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT);
  if (d != NULL && d->Size != 0) {
    const IMAGE_DELAYLOAD_DESCRIPTOR *dl =
      (const IMAGE_DELAYLOAD_DESCRIPTOR *)(base + d->VirtualAddress);
    for (; dl->DllNameRVA != 0; dl++, count++) {
      snprintf(name, sizeof name, "delay:%s",
               (const char *)(base + dl->DllNameRVA));
      fn(name, ud);
    }
  }
  return count;
}

int viExports(const void *addr, viNameFn fn, void *ud) {
  const unsigned char *base = imageBase(addr);
  const IMAGE_DATA_DIRECTORY *d;
  const IMAGE_EXPORT_DIRECTORY *ex;
  const DWORD *names;
  DWORD k;
  if (base == NULL)
    return -1;
  d = directory(base, IMAGE_DIRECTORY_ENTRY_EXPORT);
  if (d == NULL || d->Size == 0)
    return 0;
  ex = (const IMAGE_EXPORT_DIRECTORY *)(base + d->VirtualAddress);
  names = (const DWORD *)(base + ex->AddressOfNames);
  for (k = 0; k < ex->NumberOfNames; k++)
    fn((const char *)(base + names[k]), ud);
  return (int)ex->NumberOfNames;
}

int viImages(viNameFn fn, void *ud) {
  HMODULE mods[1024];
  DWORD bytes = 0, n, i;
  char path[1024];
  if (!K32EnumProcessModules(GetCurrentProcess(), mods, sizeof mods,
                             &bytes))
    return -1;
  n = bytes / (DWORD)sizeof mods[0];
  if (n > (DWORD)(sizeof mods / sizeof mods[0]))
    n = (DWORD)(sizeof mods / sizeof mods[0]);
  for (i = 0; i < n; i++)
    if (GetModuleFileNameA(mods[i], path, sizeof path) != 0)
      fn(path, ud);
  return (int)n;
}

double viClock(void) {
  LARGE_INTEGER t, f;
  QueryPerformanceCounter(&t);
  QueryPerformanceFrequency(&f);
  return (double)t.QuadPart / (double)f.QuadPart;
}

#else /* Linux */

typedef struct Found {
  uintptr_t addr;
  uintptr_t base;
  const ElfW(Dyn) *dyn;
} Found;

static int findImage(struct dl_phdr_info *info, size_t size, void *data) {
  Found *f = (Found *)data;
  const ElfW(Dyn) *dyn = NULL;
  int k, inside = 0;
  (void)size;
  for (k = 0; k < info->dlpi_phnum; k++) {
    const ElfW(Phdr) *ph = &info->dlpi_phdr[k];
    uintptr_t lo = info->dlpi_addr + ph->p_vaddr;
    if (ph->p_type == PT_LOAD && f->addr >= lo && f->addr < lo + ph->p_memsz)
      inside = 1;
    if (ph->p_type == PT_DYNAMIC)
      dyn = (const ElfW(Dyn) *)(info->dlpi_addr + ph->p_vaddr);
  }
  if (!inside)
    return 0;
  f->base = info->dlpi_addr;
  f->dyn = dyn;
  return 1;
}

typedef struct Dynamic {
  const char *strtab;
  const ElfW(Sym) *symtab;
  const uint32_t *hash;         /* DT_HASH */
  const uint32_t *gnuHash;      /* DT_GNU_HASH */
} Dynamic;

/* glibc relocates the pointers of the dynamic section in place; an entry
   below the load address is still a link-time address */
static const void *dynPtr(const Found *f, ElfW(Addr) p) {
  return (const void *)(p < f->base ? f->base + p : p);
}

static int readDynamic(const void *addr, Found *f, Dynamic *d) {
  const ElfW(Dyn) *e;
  memset(f, 0, sizeof *f);
  f->addr = (uintptr_t)addr;
  if (!dl_iterate_phdr(findImage, f) || f->dyn == NULL)
    return 0;
  memset(d, 0, sizeof *d);
  for (e = f->dyn; e->d_tag != DT_NULL; e++) {
    if (e->d_tag == DT_STRTAB)
      d->strtab = (const char *)dynPtr(f, e->d_un.d_ptr);
    else if (e->d_tag == DT_SYMTAB)
      d->symtab = (const ElfW(Sym) *)dynPtr(f, e->d_un.d_ptr);
    else if (e->d_tag == DT_HASH)
      d->hash = (const uint32_t *)dynPtr(f, e->d_un.d_ptr);
    else if (e->d_tag == DT_GNU_HASH)
      d->gnuHash = (const uint32_t *)dynPtr(f, e->d_un.d_ptr);
  }
  return d->strtab != NULL;
}

int viImports(const void *addr, viNameFn fn, void *ud) {
  Found f;
  Dynamic d;
  const ElfW(Dyn) *e;
  int count = 0;
  if (!readDynamic(addr, &f, &d))
    return -1;
  for (e = f.dyn; e->d_tag != DT_NULL; e++) {
    if (e->d_tag == DT_NEEDED) {
      fn(d.strtab + e->d_un.d_val, ud);
      count++;
    }
  }
  return count;
}

/* Number of entries of the dynamic symbol table, from the hash table */
static uint32_t symbolCount(const Dynamic *d) {
  const uint32_t *h = d->gnuHash;
  uint32_t nbuckets, symoffset, bloomSize, last = 0, k;
  const uint32_t *buckets, *chain;
  if (d->hash != NULL)
    return d->hash[1];
  if (h == NULL)
    return 0;
  nbuckets = h[0];
  symoffset = h[1];
  bloomSize = h[2];
  buckets = (const uint32_t *)((const ElfW(Addr) *)(h + 4) + bloomSize);
  chain = buckets + nbuckets;
  for (k = 0; k < nbuckets; k++)
    if (buckets[k] > last)
      last = buckets[k];
  if (last < symoffset)
    return symoffset;
  while (!(chain[last - symoffset] & 1u))
    last++;
  return last + 1;
}

int viExports(const void *addr, viNameFn fn, void *ud) {
  Found f;
  Dynamic d;
  uint32_t n, k;
  int count = 0;
  if (!readDynamic(addr, &f, &d) || d.symtab == NULL)
    return -1;
  n = symbolCount(&d);
  for (k = 1; k < n; k++) {
    const ElfW(Sym) *s = &d.symtab[k];
    int bind = ELF64_ST_BIND(s->st_info);
    if (s->st_shndx != SHN_UNDEF
        && (bind == STB_GLOBAL || bind == STB_WEAK)
        && ELF64_ST_VISIBILITY(s->st_other) == STV_DEFAULT) {
      fn(d.strtab + s->st_name, ud);
      count++;
    }
  }
  return count;
}

typedef struct Names {
  viNameFn fn;
  void *ud;
  int n;
} Names;

static int imageName(struct dl_phdr_info *info, size_t size, void *data) {
  Names *names = (Names *)data;
  (void)size;
  if (info->dlpi_name != NULL && info->dlpi_name[0] != '\0') {
    names->fn(info->dlpi_name, names->ud);
    names->n++;
  }
  return 0;
}

int viImages(viNameFn fn, void *ud) {
  Names names;
  names.fn = fn;
  names.ud = ud;
  names.n = 0;
  dl_iterate_phdr(imageName, &names);
  return names.n;
}

double viClock(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

#endif
