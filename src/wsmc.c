/* mega wsmc CKPT SRC NZ NY NX OUTDIR [--org Z,Y,X] [--ckpt F.nwc] [--seed-tile K] [--refine N] [--plant K]: WSM v3 with hints (wsmtrain.c), a box solved tile by
   tile, each told what the ones beside it already say.
   1. every tile alone (no hint): OUTDIR/p0, the plain net's answer.
   2. grown from one tile: next is always the tile whose answer alone agrees best with a solved neighbour's; its hint is every solved
      neighbour's phase where they overlap, in one common frame, and its answer joins that frame by the median over the hint: OUTDIR/p1.
      --seed-tile K starts elsewhere (another order: where two orders differ, the answer is not to be trusted).
   3. --refine N: N more rounds, even tiles then odd ones, each with all its neighbours' answers: OUTDIR/p2.
   SRC: a zarr with --org, or raw u8 z y x. Tiles of 192, 154 apart; files as mega wsm's (phase f32, band u8, fg u8 [96^3]; tiles.tsv).
   --plant K: tile K's solved answer is made a turn too high on one side of its middle (x) before it is told to anyone. Printed: for each
   neighbour, the share of a turn it took over. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mega.h"
#include "resenc.h"
enum { S = 192, H = 96, H3 = H * H * H, S3 = S * S * S };
extern const float *WSM_HINTF;   /* mega.c */
typedef struct { int64_t o[3]; int g[3], on, done, comp; float *p, *a; uint8_t *b, *f; } tl;
static tl *T;
static int N;
static const char *CK;
static uint8_t *BOX;
static int64_t NN[3];
static int run(tl *t, const float *hint, float *p)
{
    static uint8_t *u, *f;
    static float *x, *fg, *bp, *d;
    float cs[2];
    if (!u) u = malloc(S3), f = malloc(H3), x = nt_host_alloc(4 * S3), fg = nt_host_alloc(4 * S3), bp = nt_host_alloc(4 * H3), d = nt_host_alloc(4 * H3);
    for (int64_t z = 0; z < S; z++) for (int64_t y = 0; y < S; y++) memcpy(u + (z * S + y) * S, BOX + ((t->o[0] + z) * NN[1] + t->o[1] + y) * NN[2] + t->o[2], S);
    if (!wsm_tile_in(u, S, WSM_NONZERO, x, fg, f)) return 0;
    WSM_HINTF = hint;
    if (wsm_tile_run(CK, S, x, fg, bp, p, d, nullptr, cs)) return -1;
    wsm_tile_out(S, bp, p, d, cs, t->b, nullptr), memcpy(t->f, f, H3);
    return 1;
}
/* over the cells tiles a and b share: fn's loop */
#define SHARED(A, B) \
    const int e_[3] = {(int)((B)->o[0] - (A)->o[0]) / 2, (int)((B)->o[1] - (A)->o[1]) / 2, (int)((B)->o[2] - (A)->o[2]) / 2}; \
    for (int z = e_[0] > 0 ? e_[0] : 0; z < (e_[0] < 0 ? H + e_[0] : H); z++) \
        for (int y = e_[1] > 0 ? e_[1] : 0; y < (e_[1] < 0 ? H + e_[1] : H); y++) \
            for (int x = e_[2] > 0 ? e_[2] : 0, i = (z * H + y) * H + x, j = ((z - e_[0]) * H + y - e_[1]) * H + x - e_[2]; x < (e_[2] < 0 ? H + e_[2] : H); x++, i++, j++)
static int beside(const tl *a, const tl *b)
{
    int d = 0;
    for (int k = 0; k < 3; k++) { const int q = abs(a->g[k] - b->g[k]); if (q > 1) return 0; d += q; }
    return d == 1;
}
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static float median(float *r, int n) { qsort(r, (size_t)n, sizeof *r, cmpf); return r[n / 2]; }
/* the hand and offset that bring q (a new answer of a) onto the values v where w: q -> hand q + off; the share left over 1/4 turn off, or -1 */
static double fit(const float *q, const float *v, const float *w, float *hand, float *off)
{
    double n = 0, a = 0, b = 0, ab = 0;
    for (int i = 0; i < H3; i++) if (w[i] > 0) n++, a += q[i], b += v[i], ab += (double)q[i] * v[i];
    if (n < 300) return -1;
    *hand = ab - a * b / n >= 0 ? 1.f : -1.f;
    float *r = malloc(sizeof(float) * (size_t)n);
    int k = 0;
    for (int i = 0; i < H3; i++) if (w[i] > 0) r[k++] = v[i] - *hand * q[i];
    *off = median(r, k);
    int far = 0;
    for (int i = 0; i < k; i++) far += fabsf(r[i] - *off) > 0.25f;
    free(r);
    return (double)far / k;
}
/* the neighbours whose direction, read against t's own answer, goes against the others' (by shared cells): not listened to. A misread direction turns a
   whole hint over, and looks as sure as a right one (3 of 432 pairs on synthetic blocks, at correlations of .73-.96) */
static uint8_t *DEAF;
static int NDEAF, NSPLIT;
static void vote(const tl *t)
{
    double w[2] = {0};
    int8_t *sg = calloc((size_t)N, 1);
    if (!DEAF) DEAF = malloc((size_t)N);
    memset(DEAF, 0, (size_t)N);
    for (int k = 0; k < N; k++) {
        const tl *o = &T[k];
        if (!o->on || !o->done || !beside(t, o) || (o->comp != t->comp && t->comp >= 0)) continue;
        double n = 0, a = 0, b = 0, ab = 0;
        SHARED(t, o) if (o->b[j] >= 128 && t->b[i] >= 128) n++, a += t->a[i], b += o->p[j], ab += (double)t->a[i] * o->p[j];
        if (n < 300) continue;
        sg[k] = ab - a * b / n >= 0 ? 1 : -1, w[sg[k] > 0] += n;
    }
    if (w[0] > 0 && w[1] > 0) {
        NSPLIT++;
        for (int k = 0; k < N; k++) if (sg[k] && (sg[k] > 0) != (w[1] >= w[0])) DEAF[k] = 1, NDEAF++;
    }
    free(sg);
}
static void told(const tl *t, int solved, float *v, float *w)   /* what t's neighbours say in it (the surest where two do) */
{
    memset(v, 0, sizeof(float) * H3), memset(w, 0, sizeof(float) * H3);
    if (solved) vote(t);
    for (int k = 0; k < N; k++) {
        const tl *o = &T[k];
        if (solved && DEAF[k]) continue;
        if (!o->on || !beside(t, o) || (solved && !o->done) || (o->done && o->comp != t->comp && t->comp >= 0)) continue;
        SHARED(t, o) if (o->b[j] >= 128 && o->f[j] && (float)o->b[j] / 255 > w[i]) v[i] = (solved ? o->p : o->a)[j], w[i] = (float)o->b[j] / 255;
    }
}
static int hint(const float *v, const float *w, float *h)
{
    double n = 0, m = 0;
    memset(h, 0, sizeof(float) * 4 * H3);
    for (int i = 0; i < H3; i++) if (w[i] > 0) n++, m += v[i];
    if (n < 300) return 0;
    m /= n;
    for (int i = 0; i < H3; i++) if (w[i] > 0) {
        const float a = (float)(2 * M_PI) * v[i];
        h[i] = cosf(a), h[H3 + i] = sinf(a), h[2 * H3 + i] = (float)((v[i] - m) / 4), h[3 * H3 + i] = fmaxf(w[i], 0.5f);
    }
    return 1;
}
/* v in the hand t's own unhinted answer has (HAND: the turn made), as in training: the net is never asked to turn its answer over */
static float HAND;
static void turned(const tl *t, float *v, const float *w)
{
    float of;
    if (fit(t->a, v, w, &HAND, &of) < 0) HAND = 1;
    for (int i = 0; i < H3; i++) v[i] *= HAND;
}
static int I16;   /* --i16: the phase less a whole number of turns a tile, i16 x 2048, as mega wsm --i16's; tiles.tsv's eighth number is what was taken off */
static int put(const char *out, const char *sub, int alone)
{
    char d[1100], nm[64];
    snprintf(d, sizeof d, "%s/%s", out, sub);
    char *tv = malloc(128 * (size_t)N + 1);
    size_t at = 0;
    uint8_t *b = malloc(6 * H3);
    for (int k = 0; k < N; k++) {
        const tl *t = &T[k];
        if (!t->on) continue;
        const float *ph = alone ? t->a : t->p;
        const int64_t pn = (I16 ? 2 : 4) * (int64_t)H3;
        double m = 0;   /* (the turns taken off: the row's eighth number) */
        if (I16) {
            for (int i = 0; i < H3; i++) m += ph[i];
            m = rint(m / H3);
            for (int i = 0; i < H3; i++) ((int16_t *)b)[i] = (int16_t)lrintf(fminf(fmaxf(ph[i] - (float)m, -15.9f), 15.9f) * 2048);
        } else memcpy(b, ph, 4 * H3);
        memcpy(b + pn, t->b, H3), memcpy(b + pn + H3, t->f, H3);
        snprintf(nm, sizeof nm, "t%07d.bin", k);
        if (wfile(d, nm, b, (size_t)(pn + 2 * H3))) return fprintf(stderr, "mega wsmc: cannot write %s/%s\n", d, nm), 1;
        at += (size_t)snprintf(tv + at, 128, "%d\t%d\t%d\t%d\t%lld\t%lld\t%lld\t%d\n", k, t->g[0], t->g[1], t->g[2], (long long)t->o[0], (long long)t->o[1], (long long)t->o[2], (int)m);
    }
    const int rc = wfile(d, "tiles.tsv", tv, at);
    free(tv), free(b);
    return rc;
}
/* mega wsmcmp DIR1 DIR2: two nets' tiles of one box (mega wsm --i16 --q, the same grid): what the second changed. Over the first's sheet cells (band a half or
   more, papyrus): band lost, Q's middle change of direction and size; over its other papyrus: band gained. Q = n n' - 1/3 (zz yy zy zx yx):
   the angle is the one between the two normals, from Q:P over |Q| |P| = (3 cos^2 - 1) / 2. */
int cmd_wsmcmp(int argc, char **argv)
{
    if (argc != 4) return fprintf(stderr, "usage: mega wsmcmp DIR1 DIR2 (mega wsm --i16 --q)\n"), 2;
    char p[1200], l[256];
    snprintf(p, sizeof p, "%s/tiles.tsv", argv[2]);
    FILE *t = fopen(p, "r");
    if (!t) return fprintf(stderr, "mega wsmcmp: no %s\n", p), 1;
    const size_t sz = 24 * (size_t)H3;   /* i16, band, fg, 5 f32 */
    uint8_t *a[2] = {malloc(sz), malloc(sz)};
    int64_t sh = 0, lost = 0, ot = 0, gain = 0, nq = 0, n = 0, ha[1801] = {0}, hs[2001] = {0};
    while (fgets(l, sizeof l, t)) {
        int k;
        if (sscanf(l, "%d", &k) != 1) continue;
        for (int q = 0; q < 2; q++) {
            snprintf(p, sizeof p, "%s/t%07d.bin", argv[2 + q], k);
            FILE *f = fopen(p, "rb");
            const int ok = f && fread(a[q], 1, sz, f) == sz;
            if (f) fclose(f);
            if (!ok) return fprintf(stderr, "mega wsmcmp: cannot read %s (wants --i16 --q)\n", p), 1;
        }
        n++;
        const uint8_t *b0 = a[0] + 2 * H3, *b1 = a[1] + 2 * H3, *f = a[0] + 3 * H3;
        const float *q0 = (const float *)(a[0] + 4 * H3), *q1 = (const float *)(a[1] + 4 * H3);
        for (int i = 0; i < H3; i++) {
            if (!f[i]) continue;
            if (b0[i] < 128) { ot++, gain += b1[i] >= 128; continue; }
            sh++, lost += b1[i] < 128;
            double x = 0, y = 0, d = 0;
            for (int c = 0; c < 5; c++) { const double u = (double)q0[c * H3 + i], v = (double)q1[c * H3 + i], k = c < 2 ? 1 : 2; x += k * u * u, y += k * v * v, d += k * u * v; }
            { const double u = (double)q0[i] + (double)q0[H3 + i], v = (double)q1[i] + (double)q1[H3 + i]; x += u * u, y += v * v, d += u * v; }   /* (xx = - zz - yy) */
            if (x < 1e-8 || y < 1e-8) continue;
            const double an = acos(sqrt(fmin(fmax((2 * d / sqrt(x * y) + 1) / 3, 0), 1))) * 180 / M_PI, s = sqrt(y / x) - 1;
            nq++, ha[(int)fmin(an * 10, 1800)]++, hs[(int)fmin(fabs(s) * 1000, 2000)]++;
        }
    }
    fclose(t), free(a[0]), free(a[1]);
    int ia = 0, is = 0;
    for (int64_t c = 0; ia < 1800 && (c += ha[ia]) < nq / 2;) ia++;
    for (int64_t c = 0; is < 2000 && (c += hs[is]) < nq / 2;) is++;
    printf("mega wsmcmp: %lld tiles; sheet cells lost %.2f%% of %lld, other papyrus gained %.2f%% of %lld; Q's middle change: direction %.1f degrees, size %.1f%%\n", (long long)n, 100 * (double)lost / (double)(sh ? sh : 1),
           (long long)sh, 100 * (double)gain / (double)(ot ? ot : 1), (long long)ot, ia / 10.0, is / 10.0);
    return 0;
}
int cmd_wsmc(int argc, char **argv)
{
    if (argc < 8) return fprintf(stderr, "usage: mega wsmc CKPT SRC NZ NY NX OUTDIR [--org Z,Y,X] [--ckpt F.nwc] [--seed-tile K] [--refine N] [--plant K] [--i16 1]\n"), 2;
    int64_t org[3] = {0, 0, 0}, n1 = 1;
    int seed = -1, ref = 0, plant = -1, zr = 0;
    CK = argv[2];
    for (int k = 0; k < 3; k++) NN[k] = atoll(argv[4 + k]), n1 *= NN[k];
    for (int i = 8; i + 1 < argc; i += 2) {
        long long a, b, c;
        if (!strcmp(argv[i], "--org") && sscanf(argv[i + 1], "%lld,%lld,%lld", &a, &b, &c) == 3) org[0] = a, org[1] = b, org[2] = c, zr = 1;
        else if (!strcmp(argv[i], "--ckpt")) wsm_ckpt2(argv[i + 1]);
        else if (!strcmp(argv[i], "--seed-tile")) seed = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--refine")) ref = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--plant")) plant = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--i16")) I16 = atoi(argv[i + 1]);
        else return fprintf(stderr, "mega wsmc: %s?\n", argv[i]), 2;
    }
    if (NN[0] < S || NN[1] < S || NN[2] < S || NN[0] % 2 || NN[1] % 2 || NN[2] % 2) return fprintf(stderr, "mega wsmc: even sides of 192 or more\n"), 2;
    BOX = malloc((size_t)n1);
    if (zr) {
        nt_arr *a = nt_arr_open(argv[3]);
        if (!a || nt_arr_read(a, (int64_t[]){org[0], org[1], org[2], NN[0], NN[1], NN[2]}, NT_D_U8, BOX)) return fprintf(stderr, "mega wsmc: %s: %s\n", argv[3], nt_data_error()), 1;
        nt_arr_close(a);
    } else {
        FILE *f = fopen(argv[3], "rb");
        if (!f || fread(BOX, 1, (size_t)n1, f) != (size_t)n1) return fprintf(stderr, "mega wsmc: cannot read %s\n", argv[3]), 1;
        fclose(f);
    }
    if (wfile(argv[7], "box.txt", argv[3], strlen(argv[3]))) return fprintf(stderr, "mega wsmc: cannot write in %s\n", argv[7]), 1;   /* (makes it: wfile makes one level) */
    setenv("MEGA_BASE", "wsm2", 1);
    mega_set_base(CK);
    int no[3];
    for (int k = 0; k < 3; k++) no[k] = 1 + (int)((NN[k] - S + 153) / 154);
    N = no[0] * no[1] * no[2];
    T = calloc((size_t)N, sizeof *T);
    float *v = malloc(sizeof(float) * H3), *w = malloc(sizeof(float) * H3), *h = calloc(4 * H3, sizeof(float)), *q = malloc(sizeof(float) * H3);
    const double t0 = now();
    int non = 0;
    for (int k = 0; k < N; k++) {
        tl *t = &T[k];
        t->g[0] = k / (no[1] * no[2]), t->g[1] = k / no[2] % no[1], t->g[2] = k % no[2], t->comp = -1;
        for (int a = 0; a < 3; a++) t->o[a] = t->g[a] == no[a] - 1 ? NN[a] - S : 154ll * t->g[a];
        t->p = malloc(sizeof(float) * H3), t->a = malloc(sizeof(float) * H3), t->b = malloc(H3), t->f = malloc(H3);
        memset(h, 0, sizeof(float) * 4 * H3);
        if ((t->on = run(t, h, t->a)) < 0) return 1;
        non += t->on;
    }
    if (put(argv[7], "p0", 1)) return 1;
    /* how well two neighbours' own answers agree */
    double *ag = malloc(sizeof(double) * (size_t)(N * N));
    for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) {
        ag[a * N + b] = 2;
        if (a == b || !T[a].on || !T[b].on || !beside(&T[a], &T[b])) continue;
        memset(w, 0, sizeof(float) * H3);
        SHARED(&T[a], &T[b]) if (T[a].b[i] >= 128 && T[b].b[j] >= 128) v[i] = T[b].a[j], w[i] = 1;
        float hd, of;
        const double r = fit(T[a].a, v, w, &hd, &of);
        ag[a * N + b] = r < 0 ? 1.5 : r;
    }
    int comp = 0;
    double sf = 0;
    int nf = 0;
    for (int left = non; left; left--) {
        int best = -1;
        double bv = 1.4;
        for (int k = 0; k < N; k++) if (T[k].on && !T[k].done)
            for (int o = 0; o < N; o++) if (T[o].done && ag[k * N + o] < bv) bv = ag[k * N + o], best = k;
        if (best < 0) {   /* a new start: the given tile, else the one whose neighbours agree with it best */
            comp++;
            if (seed >= 0 && seed < N && T[seed].on && !T[seed].done) best = seed;
            else {
                double bs = 1e9;
                for (int k = 0; k < N; k++) if (T[k].on && !T[k].done) {
                    double s = 0, m = 0;
                    for (int o = 0; o < N; o++) if (ag[k * N + o] < 1.4) s += ag[k * N + o], m++;
                    s = m > 0 ? s / m + 0.02 * (6 - m) : 9;
                    if (s < bs) bs = s, best = k;
                }
            }
        }
        tl *t = &T[best];
        t->comp = comp;
        told(t, 1, v, w);
        float hd = 1, of = 0;
        if (turned(t, v, w), hint(v, w, h)) {
            if (run(t, h, q) < 0) return 1;
            const double r = fit(q, v, w, &hd, &of);
            sf += r, nf++;
            hd *= HAND, of *= HAND;   /* back to the common frame */
        } else memcpy(q, t->a, sizeof(float) * H3);
        for (int i = 0; i < H3; i++) t->p[i] = hd * q[i] + of;
        t->done = 1;
        if (best == plant)
            for (int i = 0; i < H3; i++) if (i % H >= H / 2) t->p[i] += 1;
        if (plant >= 0 && T[plant].done && best != plant && beside(t, &T[plant])) {   /* the jump's share this neighbour took over, over the cells they share */
            double s[2] = {0}, m[2] = {0};
            SHARED(t, &T[plant]) if (t->b[i] >= 128 && T[plant].b[j] >= 128) s[x - e_[2] >= H / 2] += (double)t->p[i] - ((double)T[plant].p[j] - (x - e_[2] >= H / 2)), m[x - e_[2] >= H / 2]++;
            if (m[0] > 200 && m[1] > 200) printf("plant: neighbour %d (%+d %+d %+d) took %.2f of the turn\n", best, t->g[0] - T[plant].g[0], t->g[1] - T[plant].g[1], t->g[2] - T[plant].g[2], s[1] / m[1] - s[0] / m[0]);
        }
    }
    if (put(argv[7], "p1", 0)) return 1;
    printf("mega wsmc: %d tiles of %d, %d parts; answers over 1/4 turn from their hint: %.1f%% of its cells; %.1f s\n", non, N, comp, 100 * sf / (nf ? nf : 1), now() - t0);
    printf("mega wsmc: neighbours split on a tile's direction at %d tiles, %d of them not listened to\n", NSPLIT, NDEAF);
    for (int r = 0; r < ref; r++)
        for (int c = 0; c < 2; c++)
            for (int k = 0; k < N; k++) {
                tl *t = &T[k];
                if (!t->on || ((t->g[0] + t->g[1] + t->g[2]) & 1) != c) continue;
                told(t, 1, v, w);
                turned(t, v, w);
                if (!hint(v, w, h)) continue;
                if (run(t, h, q) < 0) return 1;
                float hd, of;
                if (fit(q, v, w, &hd, &of) < 0) continue;
                hd *= HAND, of *= HAND;
                for (int i = 0; i < H3; i++) t->p[i] = hd * q[i] + of;
            }
    if (ref && put(argv[7], "p2", 0)) return 1;
    return 0;
}
