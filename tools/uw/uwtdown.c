/* uw tdown IN OUT: a stage-1 tile set (mega wsm) on one CT level -> the same tiles on the next coarser level, 2^3 blocks:
     phi: the angle of the mean phasor e^{2 pi i phi} (turns), kept on the tile's own branch (+ the nearest whole turn to the
          block's mean phi), NaN where all 8 are NaN;
     band: the max of the 8 (sync's ridge lock thresholds the band: a mean would thin the sheets), fg: 4 or more of 8.
   The tsv header halves side, overlap, crop and org, the tile origins halve: sync, wraps and the rest then run on the coarser
   level's box as if stage 1 had run there with tiles of half the side. Tile origins must be multiples of 4 (on the half-res phase
   grid of the coarser box every tile then starts on a whole voxel): run stage 1 with a stride (side - overlap) divisible by 4,
   e.g. --overlap 40 for side 192, and a box org divisible by 4. A Q block (--q) is dropped.
   Every tiles*.tsv in IN is converted; tiles already in OUT are kept (a rerun resumes). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>

static int down(const char *in, const char *out, int64_t H)
{
    const int64_t N = H * H * H, h = H / 2, n = h * h * h;
    FILE *f = fopen(in, "rb");
    if (!f) return 1;
    float *p = malloc(sizeof *p * (size_t)N), *q = malloc(sizeof *q * (size_t)n);
    uint8_t *b = malloc((size_t)N), *g = malloc((size_t)N), *bo = malloc((size_t)n), *go = malloc((size_t)n);
    int rc = !p || !q || !b || !g || !bo || !go || fread(p, sizeof *p, (size_t)N, f) != (size_t)N || fread(b, 1, (size_t)N, f) != (size_t)N ||
             fread(g, 1, (size_t)N, f) != (size_t)N;
    fclose(f);
    if (!rc) {
        for (int64_t z = 0; z < h; z++)
            for (int64_t y = 0; y < h; y++)
                for (int64_t x = 0; x < h; x++) {
                    double c = 0, s = 0, m = 0;
                    int k = 0, nf = 0, bm = 0;
                    for (int dz = 0; dz < 2; dz++)
                        for (int dy = 0; dy < 2; dy++)
                            for (int dx = 0; dx < 2; dx++) {
                                const int64_t v = ((2 * z + dz) * H + 2 * y + dy) * H + 2 * x + dx;
                                if (b[v] > bm) bm = b[v];
                                nf += g[v] != 0;
                                if (p[v] != p[v]) continue;
                                c += cos(2 * M_PI * p[v]), s += sin(2 * M_PI * p[v]), m += p[v], k++;
                            }
                    const int64_t o = (z * h + y) * h + x;
                    if (k) {
                        const double a = atan2(s, c) / (2 * M_PI);
                        m /= k;
                        q[o] = (float)(a + nearbyint(m - a));
                    } else q[o] = NAN;
                    bo[o] = (uint8_t)bm, go[o] = nf >= 4;
                }
        char tmp[4200];
        snprintf(tmp, sizeof tmp, "%s.part", out);
        FILE *w = fopen(tmp, "wb");
        rc = !w || fwrite(q, sizeof *q, (size_t)n, w) != (size_t)n || fwrite(bo, 1, (size_t)n, w) != (size_t)n || fwrite(go, 1, (size_t)n, w) != (size_t)n;
        if (w) rc |= fclose(w) != 0;
        if (!rc) rc = rename(tmp, out) != 0;
    }
    free(p), free(q), free(b), free(g), free(bo), free(go);
    return rc;
}

int cmd_tdown(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: uw tdown IN OUT   (a stage-1 tile set -> the next coarser CT level, 2^3 blocks)\n"), 2;
    const char *I = argv[2], *O = argv[3];
    mkdir(O, 0775);
    DIR *dd = opendir(I);
    if (!dd) return fprintf(stderr, "uw tdown: cannot open %s\n", I), 1;
    long long done = 0, kept = 0, nt = 0;
    struct dirent *de;
    while ((de = readdir(dd))) {
        if (strncmp(de->d_name, "tiles", 5) || !strstr(de->d_name, ".tsv")) continue;
        char ip[4200];
        snprintf(ip, sizeof ip, "%s/%s", I, de->d_name), nt++;
        FILE *f = fopen(ip, "r");
        if (!f) return fprintf(stderr, "uw tdown: cannot read %s\n", ip), 1;
        char line[512], op[4200];
        long long S, ov, c[3], g[3] = {0, 0, 0};
        if (!fgets(line, sizeof line, f) ||
            sscanf(line, "# idx gz gy gx oz oy ox (side %lld, overlap %lld, crop %lld %lld %lld, org %lld %lld %lld", &S, &ov, &c[0], &c[1], &c[2], &g[0], &g[1], &g[2]) < 5)
            return fprintf(stderr, "uw tdown: %s: not a tile index\n", ip), 1;
        if (S % 4 || ov % 2 || (S - ov) % 4 || g[0] % 2 || g[1] % 2 || g[2] % 2)
            return fprintf(stderr, "uw tdown: side %lld overlap %lld org %lld %lld %lld: the stride and side must be multiples of 4, the org even\n", S, ov, g[0], g[1], g[2]), 1;
        snprintf(op, sizeof op, "%s/%s", O, de->d_name);
        FILE *w = fopen(op, "w");
        if (!w) return fprintf(stderr, "uw tdown: cannot write %s\n", op), 1;
        fprintf(w, "# idx gz gy gx oz oy ox (side %lld, overlap %lld, crop %lld %lld %lld, org %lld %lld %lld)\n", S / 2, ov / 2, (c[0] + 1) / 2,
                (c[1] + 1) / 2, (c[2] + 1) / 2, g[0] / 2, g[1] / 2, g[2] / 2);
        long long id, gz, gy, gx, oz, oy, ox;
        while (fgets(line, sizeof line, f))
            if (sscanf(line, "%lld %lld %lld %lld %lld %lld %lld", &id, &gz, &gy, &gx, &oz, &oy, &ox) == 7) {
                if (oz % 4 || oy % 4 || ox % 4) return fprintf(stderr, "uw tdown: tile %lld origin %lld %lld %lld not a multiple of 4\n", id, oz, oy, ox), 1;
                char a[4200], b[4200];
                snprintf(a, sizeof a, "%s/t%07lld.bin", I, id), snprintf(b, sizeof b, "%s/t%07lld.bin", O, id);
                FILE *e = fopen(b, "rb");
                if (e) fclose(e), kept++;
                else if (down(a, b, S / 2)) return fprintf(stderr, "uw tdown: tile %s failed\n", a), 1;
                else done++;
                fprintf(w, "%lld\t%lld\t%lld\t%lld\t%lld\t%lld\t%lld\n", id, gz, gy, gx, oz / 2, oy / 2, ox / 2);
            }
        fclose(f);
        if (fclose(w)) return fprintf(stderr, "uw tdown: cannot write %s\n", op), 1;
    }
    closedir(dd);
    if (!nt) return fprintf(stderr, "uw tdown: no tiles*.tsv in %s\n", I), 1;
    printf("uw tdown: %lld tiles down, %lld already there -> %s\n", done, kept, O);
    return 0;
}
