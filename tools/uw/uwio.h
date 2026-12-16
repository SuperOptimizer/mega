/* uwio.h: phase volumes raw or zstd-compressed (a path ending in .zst goes through the zstd tool), read or written whole */
#pragma once
#include <stdio.h>
#include <string.h>

static inline int uw_is_zst(const char *p) { const size_t n = strlen(p); return n > 4 && !strcmp(p + n - 4, ".zst"); }
static inline FILE *uw_open(const char *p, int wr)   /* close with uw_close */
{
    if (!uw_is_zst(p)) return fopen(p, wr ? "wb" : "rb");
    for (const char *c = p; *c; c++)
        if (*c == '\'') return nullptr;   /* no quoting games: the path goes into a shell command */
    char cmd[1400];
    snprintf(cmd, sizeof cmd, wr ? "zstd -q -f -3 -T8 -o '%s'" : "zstd -q -dc '%s'", p);
    return popen(cmd, wr ? "w" : "r");
}
static inline int uw_close(FILE *f, const char *p) { return uw_is_zst(p) ? pclose(f) : fclose(f); }
