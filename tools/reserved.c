/* reserved: checks training boxes against the 3D Ink Detection Prize's reserved regions (data/reserved.tsv).

   usage: reserved [-t TABLE] [-r] [BOXES|-]
     BOXES: one box a line, "SCROLL SCAN Z0 Y0 X0 Z1 Y1 X1" (whitespace separated; level-0 voxels of that scan, half-open;
            '#' starts a comment). A box of a derived volume (a prediction, a downsampled or registered copy) is given in its
            source scan's coordinates.
     -t: the table (default data/reserved.tsv)
     -r: the prize's rule only (a Grand-Prize volume's top third; every other scan of those scrolls whole). Default: mega's
         policy, stricter: no box anywhere in one of the 13 Grand-Prize scrolls.
   Prints each box with ok or RESERVED and the reason; exit 0 when none is reserved, 1 when one is, 2 on bad input. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char scroll[32], scan[32];
    long long z, z0;   /* (the volume's z size; the reserved range's start, 0 = the whole scan) */
} row;

static row *rows;
static int nrows;

static int load(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) return fprintf(stderr, "reserved: cannot open %s\n", path), -1;
    char ln[1024];
    while (fgets(ln, sizeof ln, f)) {
        if (ln[0] == '#' || ln[0] == '\n') continue;
        row r = {0};
        double um;
        long long y, x;
        if (sscanf(ln, "%31s %31s %lf %lld %lld %lld %lld", r.scroll, r.scan, &um, &r.z, &y, &x, &r.z0) != 7) {
            fprintf(stderr, "reserved: %s: bad line: %s", path, ln);
            fclose(f);
            return -1;
        }
        rows = realloc(rows, sizeof *rows * (size_t)(nrows + 1));
        if (!rows) return fprintf(stderr, "reserved: out of memory\n"), -1;
        rows[nrows++] = r;
    }
    fclose(f);
    return nrows ? 0 : (fprintf(stderr, "reserved: %s: no rows\n", path), -1);
}

/* the reason a box is reserved, or nullptr */
static const char *check(const char *scroll, const char *scan, long long z0, long long z1, int rule, char *why, size_t n)
{
    int gp = 0;
    for (int i = 0; i < nrows; i++) {
        if (strcmp(rows[i].scroll, scroll)) continue;
        gp = 1;
        if (strcmp(rows[i].scan, scan)) continue;
        if (!rows[i].z0) return snprintf(why, n, "another scan of Grand-Prize scroll %s (reserved whole)", scroll), why;
        if (z1 > rows[i].z0)
            return snprintf(why, n, "z [%lld, %lld) meets the reserved top third z >= %lld of %s %s", z0, z1, rows[i].z0, scroll, scan), why;
        if (!rule) return snprintf(why, n, "Grand-Prize scroll %s (mega policy: none of it; -r for the rule alone)", scroll), why;
        return nullptr;
    }
    if (gp) return snprintf(why, n, "scan %s of Grand-Prize scroll %s is not in the table: treated as reserved", scan, scroll), why;
    return nullptr;
}

int main(int argc, char **argv)
{
    const char *table = "data/reserved.tsv", *in = "-";
    int rule = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-t") && i + 1 < argc) table = argv[++i];
        else if (!strcmp(argv[i], "-r")) rule = 1;
        else if (argv[i][0] == '-' && argv[i][1]) return fprintf(stderr, "usage: reserved [-t TABLE] [-r] [BOXES|-]\n"), 2;
        else in = argv[i];
    }
    if (load(table)) return 2;
    FILE *f = strcmp(in, "-") ? fopen(in, "r") : stdin;
    if (!f) return fprintf(stderr, "reserved: cannot open %s\n", in), 2;
    char ln[1024], why[256];
    int bad = 0, nbox = 0, lno = 0;
    while (fgets(ln, sizeof ln, f)) {
        lno++;
        char *h = strchr(ln, '#');
        if (h) *h = 0;
        char scroll[64], scan[64];
        long long b[6];
        int k = sscanf(ln, "%63s %63s %lld %lld %lld %lld %lld %lld", scroll, scan, b, b + 1, b + 2, b + 3, b + 4, b + 5);
        if (k <= 0) continue;
        if (k != 8 || b[3] <= b[0] || b[4] <= b[1] || b[5] <= b[2] || b[0] < 0 || b[1] < 0 || b[2] < 0) {
            fprintf(stderr, "reserved: %s:%d: want SCROLL SCAN Z0 Y0 X0 Z1 Y1 X1 (non-empty, non-negative)\n", in, lno);
            return 2;
        }
        nbox++;
        const char *r = check(scroll, scan, b[0], b[3], rule, why, sizeof why);
        printf("%s %s %lld %lld %lld %lld %lld %lld: %s%s%s\n", scroll, scan, b[0], b[1], b[2], b[3], b[4], b[5], r ? "RESERVED (" : "ok",
               r ? r : "", r ? ")" : "");
        bad += !!r;
    }
    if (f != stdin) fclose(f);
    fprintf(stderr, "reserved: %d box%s, %d reserved (%s)\n", nbox, nbox == 1 ? "" : "es", bad, rule ? "the prize's rule" : "mega's policy");
    return bad ? 1 : 0;
}
