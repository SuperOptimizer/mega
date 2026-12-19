/* allow.c: the 3D Ink Prize data filter (docs/prize-data.md; the user's rule, 2026-12-15: every training set is filtered to what
   the prize allows). data/allowed.tsv (or $MEGA_ALLOW) holds one source a line: ID VERDICT NOTE..., VERDICT one of
     allowed   usable in training and in a submission
     pending   usable in experiments, flagged: a run that uses one prints a warning at its start and end and records it in its
               OUTDIR/allow.txt, so nothing pending reaches a submission unnoticed
     lower     a Grand-Prize scroll: only its lower two-thirds; allowed when the item also lists "reserved-checked" (its boxes
               passed build/reserved -r when it was built, logged there), excluded otherwise
     excluded  not usable
   A training item names its sources (comma-separated IDs: the scan's scroll, its labels, ...). An ID the table lacks is allowed
   (user 2026-12-19: all data is allowed unless the 3D Ink Prize's reserved regions disqualify it; the table is a deny-list of
   rulings - the Grand-Prize scrolls' lower verdicts, the excluded sources - not an allow-list). The reserved-region geometry
   itself stays build/reserved's (data/reserved.tsv), run where items are built and mandatory there. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mega.h"

typedef struct { char id[64]; int v; } asrc;
static asrc *T;
static int nT = -1;

static int verdict_of(const char *s)
{
    return !strcmp(s, "allowed") ? ALLOW_OK : !strcmp(s, "pending") ? ALLOW_PENDING : !strcmp(s, "lower") ? ALLOW_LOWER : ALLOW_EXCLUDED;
}
static int load(void)
{
    if (nT >= 0) return 0;
    const char *p = getenv("MEGA_ALLOW");
    if (!p) p = "data/allowed.tsv";
    FILE *f = fopen(p, "r");
    if (!f) return fprintf(stderr, "mega: allow: cannot read %s (MEGA_ALLOW)\n", p), -1;
    nT = 0;
    for (char ln[1024]; fgets(ln, sizeof ln, f);) {
        char id[64], v[32];
        if (ln[0] == '#' || ln[0] == '\n' || sscanf(ln, "%63s %31s", id, v) != 2) continue;
        T = realloc(T, sizeof *T * (size_t)(nT + 1));
        snprintf(T[nT].id, sizeof T[nT].id, "%s", id), T[nT].v = verdict_of(v), nT++;
    }
    fclose(f);
    return 0;
}
int allow_check(const char *srcs, char *why, size_t wn)
{
    if (why && wn) why[0] = 0;
    if (load()) return ALLOW_EXCLUDED;
    if (!srcs || !*srcs || !strcmp(srcs, "-")) return snprintf(why, wn, "no sources listed"), ALLOW_EXCLUDED;
    char buf[1024];
    snprintf(buf, sizeof buf, "%s", srcs);
    const int checked = strstr(buf, "reserved-checked") != nullptr;
    int worst = ALLOW_OK;
    size_t wl = 0;
    for (char *sv, *s = strtok_r(buf, ",", &sv); s; s = strtok_r(nullptr, ",", &sv)) {
        if (!strcmp(s, "reserved-checked")) continue;
        int v = -1;
        for (int i = 0; i < nT; i++)
            if (!strcmp(T[i].id, s)) { v = T[i].v; break; }
        if (v < 0) v = ALLOW_OK;   /* (not listed: allowed, user 2026-12-19) */
        const char *tag = v == ALLOW_EXCLUDED ? "excluded" : v == ALLOW_PENDING ? "pending" : nullptr;
        if (v == ALLOW_LOWER) v = checked ? ALLOW_OK : ALLOW_EXCLUDED, tag = checked ? nullptr : "Grand-Prize scroll without reserved-checked";
        if (tag && why && wl < wn) wl += (size_t)snprintf(why + wl, wn - wl, "%s%s (%s)", wl ? ", " : "", s, tag);
        if (v == ALLOW_EXCLUDED) worst = ALLOW_EXCLUDED;
        else if (v == ALLOW_PENDING && worst == ALLOW_OK) worst = ALLOW_PENDING;
    }
    return worst;
}
const char *allow_name(int v) { return v == ALLOW_OK ? "allowed" : v == ALLOW_PENDING ? "PENDING" : "EXCLUDED"; }
