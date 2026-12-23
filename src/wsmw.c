/* mega wsmw CKPT SRC NZ NY NX OUTDIR [--org Z,Y,X] [--ckpt F.nwc] [--stride 96] [--umb FILE --sense +1|-1] [--order 0|1] [--passes 3] [--level .3] [--starts 24] [--tiles 1] [--field 1] [--plant K,D] [--same 1] [--told 1] [--from DIR/p0]
   WSM v3 told what is already known (wsmtrain.c's hint), a box read window by window, for unwrapping.
   THE FIELD: one value a cell (half resolution) for the whole box, S = phase, growing outwards, + sense x angle / 2 pi round the scroll's axis (--umb: z y x of the axis, lines, box
   voxels; --sense: +1 when a sheet runs outwards as the angle atan2(y, x) grows). S has one value at a point however one came to it: fronts that meet on the far side must agree, and a whole
   turn between them is an error. A window sees S less its own angle, which is the plain phase. Without --umb, or with --sense 0, S is the phase itself (blocks beside the axis; the axis then only says which way is out).
   0. every window alone: OUTDIR/p0. 1. from many starts, the surest first (a window's solo answer against its neighbours'), each told the field so far; a cell keeps the answer of the window
   it lies deepest in; two fronts that meet are put on one level by the window between them. 2, 3: every window again, told everything but its own middle half, which it writes anew.
   A window that holds the axis is read alone and tells nobody. A cell is told with a confidence, band x how well its answers agreed, and not at all under --level.
   OUTDIR/pN: tiles as mega wsm --i16's (tiles.tsv's eighth number: the turns taken off). OUTDIR/S.i16 (turns x 256, -32768: nothing), conf.u8: the field after the last pass, and doubt.u8 = 255 x min(1, |last - alone|).
   --order 1: other starts, nearest first. --plant K,D: window K's answer of pass 1 is made D turns too high on one side of its middle (x).
   --same 1 (a check of an untrained net): every told window is read again untold, and must give the same bits.
   --told 0: no window is told anything, its solo answer is joined to the field (what v3 itself, or a net not taught to listen, gives). --from: the solo answers read from an earlier run's p0. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mega.h"
#include "resenc.h"
enum { S = 192, H = 96, H3 = H * H * H, S3 = S * S * S, M0 = 24, M1 = 72 };   /* M0..M1: a window's middle half */
extern const float *WSM_HINTF;   /* mega.c */
typedef struct { int64_t o[3]; int g[3], on, axis, done, comp; int16_t *a, *p; int at, pt; uint8_t *b, *f; float sure; } tw;
static tw *T;
static int N, no[3];
static int64_t NN[3], F[3];
static const char *CK;
static uint8_t *BOX;
static float *V, SENSE = 9, LEVEL = 0.3f;   /* the field, in its part's own level */
static uint8_t *CF, *DP;
static int16_t *CP;
static int *UP;      /* parts: whom one joined, and the level then */
static float *UO;
static double (*UM)[3];
static int NU;
static int root(int c, float *off) { float o = 0; while (UP[c] != c) o += UO[c], c = UP[c]; *off = o; return c; }
static void axis(double z, double *y, double *x)
{
    int k = 0;
    while (k + 2 < NU && UM[k + 1][0] < z) k++;
    const double f = NU > 1 ? fmin(fmax((z - UM[k][0]) / (UM[k + 1][0] - UM[k][0] + 1e-9), 0), 1) : 0;
    *y = UM[k][1] + (NU > 1 ? f * (UM[k + 1][1] - UM[k][1]) : 0), *x = UM[k][2] + (NU > 1 ? f * (UM[k + 1][2] - UM[k][2]) : 0);
}
/* sense x angle / 2 pi over a window, without a jump in it (the branch lies behind the window's middle), and the outward direction at its middle */
static void angles(const tw *t, float *an)
{
    if (!NU || SENSE == 0) { memset(an, 0, sizeof(float) * H3); return; }
    for (int z = 0; z < H; z++) {
        double cy, cx;
        axis((double)t->o[0] + 2 * z + .5, &cy, &cx);
        const double m = atan2((double)t->o[1] + S / 2 - cy, (double)t->o[2] + S / 2 - cx);
        for (int y = 0; y < H; y++) for (int x = 0; x < H; x++) {
            double a = atan2((double)t->o[1] + 2 * y + .5 - cy, (double)t->o[2] + 2 * x + .5 - cx) - m;
            a -= 2 * M_PI * rint(a / (2 * M_PI));
            an[(z * H + y) * H + x] = SENSE * (float)((a + m) / (2 * M_PI));
        }
    }
}
static int run(tw *t, const float *hint, float *p)
{
    static uint8_t *u, *f, *b;
    static float *x, *fg, *bp, *d;
    float cs[2];
    if (!u) u = malloc(S3), f = malloc(H3), b = malloc(H3), x = nt_host_alloc(4 * S3), fg = nt_host_alloc(4 * S3), bp = nt_host_alloc(4 * H3), d = nt_host_alloc(4 * H3);
    for (int64_t z = 0; z < S; z++) for (int64_t y = 0; y < S; y++) memcpy(u + (z * S + y) * S, BOX + ((t->o[0] + z) * NN[1] + t->o[1] + y) * NN[2] + t->o[2], S);
    if (!wsm_tile_in(u, S, WSM_NONZERO, x, fg, f)) return 0;
    WSM_HINTF = hint;
    if (wsm_tile_run(CK, S, x, fg, bp, p, d, nullptr, cs)) return -1;
    wsm_tile_out(S, bp, p, d, cs, b, nullptr), memcpy(t->f, f, H3), memcpy(t->b, b, H3);
    return 1;
}
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static float median(float *r, int n) { qsort(r, (size_t)n, sizeof *r, cmpf); return r[n / 2]; }
static int keep16(const float *p, int16_t *q)   /* turns x 2048 less a whole number of turns, which is returned */
{
    double m = 0;
    for (int i = 0; i < H3; i++) m += p[i];
    const int k = (int)rint(m / H3);
    for (int i = 0; i < H3; i++) q[i] = (int16_t)lrintf(fminf(fmaxf(p[i] - (float)k, -15.9f), 15.9f) * 2048);
    return k;
}
/* what brings q onto v where w: q -> hand q + off; the share left over 1/4 turn off, or -1 with under 300 cells */
static double fit(const float *q, const float *v, const float *w, float *hand, float *off)
{
    double n = 0, a = 0, b = 0, ab = 0;
    for (int i = 0; i < H3; i++) if (w[i] > 0) n++, a += q[i], b += v[i], ab += (double)q[i] * v[i];
    if (n < 300) return -1;
    *hand = ab - a * b / n >= 0 ? 1.f : -1.f;
    float *r = malloc(sizeof(float) * (size_t)n);
    int k = 0, far = 0;
    for (int i = 0; i < H3; i++) if (w[i] > 0) r[k++] = v[i] - *hand * q[i];
    *off = median(r, k);
    for (int i = 0; i < k; i++) far += fabsf(r[i] - *off) > 0.25f;
    free(r);
    return (double)far / k;
}
static int depth(int z, int y, int x)
{
    int d = H;
    const int c[3] = {z, y, x};
    for (int a = 0; a < 3; a++) d = c[a] < d ? c[a] : d, d = H - 1 - c[a] < d ? H - 1 - c[a] : d;
    return d;
}
#define CELLS(t) for (int z = 0; z < H; z++) for (int y = 0; y < H; y++) for (int64_t x = 0, i = (z * H + y) * H, j = (((t)->o[0] / 2 + z) * F[1] + (t)->o[1] / 2 + y) * F[2] + (t)->o[2] / 2; x < H; x++, i++, j++)
/* the field in window t, as its phase, of the part with the most known cells; w the confidence (0: not told). inner: leave out the window's middle half. Returns the part, or -1 */
static int known(const tw *t, const float *an, int inner, float *v, float *w, int *second)
{
    static int *cnt;
    if (!cnt) cnt = calloc((size_t)N + 1, sizeof(int));
    int seen[64], ns = 0;
    float o;
    memset(w, 0, sizeof(float) * H3), memset(v, 0, sizeof(float) * H3);
    CELLS(t) if (CP[j] >= 0 && (float)CF[j] >= 255 * LEVEL) { const int r = root(CP[j], &o); if (!cnt[r] && ns < 64) seen[ns++] = r; cnt[r]++; }
    int b = -1, b2 = -1;
    for (int k = 0; k < ns; k++) if (b < 0 || cnt[seen[k]] > cnt[b]) b2 = b, b = seen[k]; else if (b2 < 0 || cnt[seen[k]] > cnt[b2]) b2 = seen[k];
    for (int k = 0; k < ns; k++) cnt[seen[k]] = 0;
    if (second) *second = b2;
    if (b < 0) return -1;
    CELLS(t) {
        if (CP[j] < 0 || (float)CF[j] < 255 * LEVEL || (inner && z >= M0 && z < M1 && y >= M0 && y < M1 && x >= M0 && x < M1)) continue;
        if (root(CP[j], &o) != b) continue;
        v[i] = V[j] + o - an[i], w[i] = (float)CF[j] / 255;
    }
    return b;
}
static int hint(const float *v, const float *w, float hand, float *h)
{
    double n = 0, m = 0;
    memset(h, 0, sizeof(float) * 4 * H3);
    for (int i = 0; i < H3; i++) if (w[i] > 0) n++, m += v[i];
    if (n < 300) return 0;
    m /= n;
    for (int i = 0; i < H3; i++) if (w[i] > 0) {
        const float a = (float)(2 * M_PI) * hand * v[i];
        h[i] = cosf(a), h[H3 + i] = sinf(a), h[2 * H3 + i] = hand * (float)((v[i] - m) / 4), h[3 * H3 + i] = w[i];
    }
    return 1;
}
static void solo(const tw *t, float *p) { for (int i = 0; i < H3; i++) p[i] = (float)t->a[i] / 2048 + (float)t->at; }
/* window t's answer q (outward phase, on part c's level) into the field. all: a cell takes it when it lies deeper in t than in the window that wrote it; else the middle half only,
   out to the box's ends. Returns the cells moved by over half a turn; *n the cells that had a value */
static int64_t write(const tw *t, const float *q, const float *an, const float *alone, int c, int all, int64_t *n)
{
    int64_t mv = 0;
    CELLS(t) {
        if (!t->f[i]) continue;
        const int d = depth(z, y, (int)x);
        if (!all) {
            const int64_t p[3] = {z, y, x};
            int in = 1;
            for (int a = 0; a < 3; a++) in &= (p[a] >= M0 || t->g[a] == 0) && (p[a] < M1 || t->g[a] == no[a] - 1);
            if (!in) continue;
        }
        float o = 0, e = 0;
        const float s = q[i] + an[i];
        if (CP[j] >= 0 && root(CP[j], &o) == c) e = fabsf(V[j] + o - s), (*n)++, mv += e > .5f;
        const float cf = (float)t->b[i] / 255 * expf(-2 * fmaxf(e, fabsf(q[i] - alone[i]) / 2));
        if (all && CP[j] >= 0 && DP[j] >= d) { if (e > .25f) CF[j] = (uint8_t)((float)CF[j] * expf(-2 * e)); continue; }
        root(c, &o), V[j] = s - o, CP[j] = (int16_t)c, DP[j] = (uint8_t)d, CF[j] = (uint8_t)lrintf(255 * cf);
    }
    return mv;
}
static int put(const char *out, const char *sub, int alone)
{
    char d[1100], nm[64];
    snprintf(d, sizeof d, "%s/%s", out, sub);
    char *tv = malloc(128 * (size_t)N + 1);
    size_t at = 0;
    uint8_t *b = malloc(4 * H3);
    for (int k = 0; k < N; k++) {
        const tw *t = &T[k];
        if (!t->on) continue;
        memcpy(b, alone ? t->a : t->p, 2 * H3), memcpy(b + 2 * H3, t->b, H3), memcpy(b + 3 * H3, t->f, H3);
        snprintf(nm, sizeof nm, "t%07d.bin", k);
        if (wfile(d, nm, b, 4 * H3)) return fprintf(stderr, "mega wsmw: cannot write %s/%s\n", d, nm), 1;
        at += (size_t)snprintf(tv + at, 128, "%d\t%d\t%d\t%d\t%lld\t%lld\t%lld\t%d\n", k, t->g[0], t->g[1], t->g[2], (long long)t->o[0], (long long)t->o[1], (long long)t->o[2], alone ? t->at : t->pt);
    }
    const int rc = wfile(d, "tiles.tsv", tv, at);
    free(tv), free(b);
    return rc;
}
/* how well two windows' own answers agree where they overlap: the share of sheet cells within 1/4 turn after one hand and one constant; -1: too few */
static float agree(const tw *a, const tw *b)
{
    int e[3], lo[3], hi[3];
    for (int k = 0; k < 3; k++) e[k] = (int)(b->o[k] - a->o[k]) / 2, lo[k] = e[k] > 0 ? e[k] : 0, hi[k] = e[k] < 0 ? H + e[k] : H;
    static float *r[2];
    if (!r[0]) r[0] = malloc(sizeof(float) * H3), r[1] = malloc(sizeof(float) * H3);
    int n = 0;
    double sa = 0, sb = 0, ab = 0;
    for (int z = lo[0]; z < hi[0]; z += 2) for (int y = lo[1]; y < hi[1]; y += 2) for (int x = lo[2]; x < hi[2]; x += 2) {
        const int i = (z * H + y) * H + x, j = ((z - e[0]) * H + y - e[1]) * H + x - e[2];
        if (a->b[i] < 128 || b->b[j] < 128) continue;
        r[0][n] = (float)a->a[i] / 2048, r[1][n] = (float)b->a[j] / 2048, sa += r[0][n], sb += r[1][n], ab += (double)r[0][n] * r[1][n], n++;
    }
    if (n < 400) return -1;
    const float hd = ab - sa * sb / n >= 0 ? 1.f : -1.f;
    for (int i = 0; i < n; i++) r[0][i] -= hd * r[1][i];
    memcpy(r[1], r[0], sizeof(float) * (size_t)n);
    const float m = median(r[1], n);
    int ok = 0;
    for (int i = 0; i < n; i++) ok += fabsf(r[0][i] - m) <= .25f;
    return (float)ok / (float)n;
}
int cmd_wsmw(int argc, char **argv)
{
    if (argc < 8) return fprintf(stderr, "usage: mega wsmw CKPT SRC NZ NY NX OUTDIR [--org Z,Y,X] [--ckpt F.nwc] [--stride 96] [--umb FILE --sense +1|-1] [--order 0|1] [--passes 3] [--level .3] [--starts 24 (windows to a start)] [--tiles 1] [--field 1] [--plant K,D] [--same 1] [--told 1] [--from DIR/p0]\n"), 2;
    int64_t org[3] = {0, 0, 0}, n1 = 1, st = 96;
    int zr = 0, order = 0, passes = 3, per = 24, tiles = 1, field = 1, plant = -1, same = 0, told = 1;
    const char *from = nullptr;
    int64_t nsame = 0;
    double pd = 1;
    CK = argv[2];
    for (int k = 0; k < 3; k++) NN[k] = atoll(argv[4 + k]), n1 *= NN[k], F[k] = NN[k] / 2;
    for (int i = 8; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        long long q[3];
        if (!strcmp(a, "--org") && sscanf(v, "%lld,%lld,%lld", q, q + 1, q + 2) == 3) org[0] = q[0], org[1] = q[1], org[2] = q[2], zr = 1;
        else if (!strcmp(a, "--ckpt")) wsm_ckpt2(v);
        else if (!strcmp(a, "--stride")) st = atoll(v);
        else if (!strcmp(a, "--sense")) SENSE = (float)atof(v);
        else if (!strcmp(a, "--order")) order = atoi(v);
        else if (!strcmp(a, "--passes")) passes = atoi(v);
        else if (!strcmp(a, "--level")) LEVEL = (float)atof(v);
        else if (!strcmp(a, "--starts")) per = atoi(v);
        else if (!strcmp(a, "--tiles")) tiles = atoi(v);
        else if (!strcmp(a, "--told")) told = atoi(v);
        else if (!strcmp(a, "--from")) from = v;
        else if (!strcmp(a, "--same")) same = atoi(v);
        else if (!strcmp(a, "--field")) field = atoi(v);
        else if (!strcmp(a, "--plant") && sscanf(v, "%d,%lf", &plant, &pd) == 2) {}
        else if (!strcmp(a, "--umb")) {
            FILE *f = fopen(v, "r");
            double u[3];
            while (f && fscanf(f, "%lf %lf %lf", u, u + 1, u + 2) == 3) UM = realloc(UM, sizeof *UM * (size_t)(NU + 1)), memcpy(UM[NU++], u, sizeof u);
            if (f) fclose(f);
            if (!NU) return fprintf(stderr, "mega wsmw: no axis in %s\n", v), 1;
        } else return fprintf(stderr, "mega wsmw: %s?\n", a), 2;
    }
    if (NN[0] < S || NN[1] < S || NN[2] < S || NN[0] % 2 || NN[1] % 2 || NN[2] % 2 || st < 2 || st > 190 || st % 2 || per < 1) return fprintf(stderr, "mega wsmw: even sides of 192 or more, an even stride\n"), 2;
    if (NU && SENSE != 1 && SENSE != -1 && SENSE != 0) return fprintf(stderr, "mega wsmw: --umb wants --sense +1 or -1 (0: S is the phase, a block beside the axis)\n"), 2;
    BOX = malloc((size_t)n1);
    if (zr) {
        nt_arr *a = nt_arr_open(argv[3]);
        if (!a || nt_arr_read(a, (int64_t[]){org[0], org[1], org[2], NN[0], NN[1], NN[2]}, NT_D_U8, BOX)) return fprintf(stderr, "mega wsmw: %s: %s\n", argv[3], nt_data_error()), 1;
        nt_arr_close(a);
    } else {
        FILE *f = fopen(argv[3], "rb");
        if (!f || fread(BOX, 1, (size_t)n1, f) != (size_t)n1) return fprintf(stderr, "mega wsmw: cannot read %s\n", argv[3]), 1;
        fclose(f);
    }
    if (wfile(argv[7], "box.txt", argv[3], strlen(argv[3]))) return fprintf(stderr, "mega wsmw: cannot write in %s\n", argv[7]), 1;
    setenv("MEGA_UPCM", "1", 0), setenv("NWC_QCAT_WIDE", "1", 0), setenv("NWC_STORE_BF16", "40", 0);   /* (as mega wsm) */
    setenv("MEGA_BASE", "wsm2", 1);
    mega_set_base(CK);
    for (int k = 0; k < 3; k++) no[k] = 1 + (int)((NN[k] - S + st - 1) / st);
    N = no[0] * no[1] * no[2];
    if (N > 32000) return fprintf(stderr, "mega wsmw: %d windows: a smaller box\n", N), 2;
    const size_t nf = (size_t)(F[0] * F[1] * F[2]);
    T = calloc((size_t)N, sizeof *T), UP = malloc(sizeof(int) * (size_t)N), UO = calloc((size_t)N, sizeof(float));
    V = malloc(4 * nf), CF = calloc(nf, 1), DP = calloc(nf, 1), CP = malloc(2 * nf);
    for (size_t j = 0; j < nf; j++) V[j] = 0, CP[j] = -1;
    for (int k = 0; k < N; k++) UP[k] = k;
    float *v = malloc(4 * H3), *w = malloc(4 * H3), *h = calloc(4 * H3, 4), *q = malloc(4 * H3), *a = malloc(4 * H3), *an = malloc(4 * H3);
    const double t0 = now();
    int non = 0, nax = 0;
    for (int k = 0; k < N; k++) {
        tw *t = &T[k];
        t->g[0] = k / (no[1] * no[2]), t->g[1] = k / no[2] % no[1], t->g[2] = k % no[2], t->comp = -1;
        for (int c = 0; c < 3; c++) t->o[c] = t->g[c] == no[c] - 1 ? NN[c] - S : st * t->g[c];
        t->b = malloc(H3), t->f = malloc(H3);
        memset(h, 0, 16 * H3);
        t->a = malloc(2 * H3), t->p = malloc(2 * H3);
        if (from) {
            char p[1200];
            snprintf(p, sizeof p, "%s/t%07d.bin", from, k);
            FILE *f = fopen(p, "rb");
            t->on = f != nullptr;
            if (f && (fread(t->a, 2, H3, f) != H3 || fread(t->b, 1, H3, f) != H3 || fread(t->f, 1, H3, f) != H3)) return fprintf(stderr, "mega wsmw: cannot read %s\n", p), 1;
            if (f) fclose(f);
            for (int i = 0; i < H3 && t->on; i++) q[i] = (float)t->a[i] / 2048;
        } else if ((t->on = run(t, h, q)) < 0) return 1;
        if (!t->on) { free(t->b), free(t->f), free(t->a), free(t->p); continue; }
        non++;
        for (int z = 0; z < 2 && NU; z++) {
            double cy, cx;
            axis((double)t->o[0] + z * S, &cy, &cx);
            t->axis |= cy > (double)t->o[1] - 24 && cy < (double)t->o[1] + S + 24 && cx > (double)t->o[2] - 24 && cx < (double)t->o[2] + S + 24;
        }
        nax += t->axis;
        t->at = keep16(q, t->a), t->pt = t->at, memcpy(t->p, t->a, 2 * H3);
    }
    if (tiles && !from && put(argv[7], "p0", 1)) return 1;
    printf("mega wsmw: %d windows of %d (stride %lld), %d hold the axis; alone: %.1f s\n", non, N, (long long)st, nax, now() - t0), fflush(stdout);
    /* 26 neighbours' agreement; a window's sureness is the mean over them */
    float *ag = malloc(sizeof(float) * 27 * (size_t)N);
    for (int k = 0; k < N; k++) for (int e = 0; e < 27; e++) {
        ag[27 * k + e] = -1;
        const int g[3] = {T[k].g[0] + e / 9 - 1, T[k].g[1] + e / 3 % 3 - 1, T[k].g[2] + e % 3 - 1}, o = (g[0] * no[1] + g[1]) * no[2] + g[2];
        if (e == 13 || !T[k].on || g[0] < 0 || g[1] < 0 || g[2] < 0 || g[0] >= no[0] || g[1] >= no[1] || g[2] >= no[2] || !T[o].on) continue;
        ag[27 * k + e] = o < k ? ag[27 * o + 26 - e] : agree(&T[k], &T[o]);
    }
    for (int k = 0; k < N; k++) { float s = 0, n = 0; for (int e = 0; e < 27; e++) if (ag[27 * k + e] >= 0) s += ag[27 * k + e], n++; T[k].sure = n > 0 ? s / (n + 1) : 0; }
    /* the starts: the surest window with no start within 2 windows, as many as asked for; order 1: at random from the surer half */
    const int want = 1 + non / per;
    int ns = 0;
    uint64_t rs = 12345;
    float *so = malloc(sizeof(float) * (size_t)N);
    int m = 0;
    for (int k = 0; k < N; k++) if (T[k].on && !T[k].axis) so[m++] = T[k].sure;
    const float half = m ? median(so, m) : 0;
    int *start = calloc((size_t)N, sizeof(int)), *seq = malloc(sizeof(int) * (size_t)N), nseq = 0;
    while (ns < want) {
        int best = -1;
        float bv = -1;
        for (int k = 0; k < N; k++) {
            if (!T[k].on || T[k].axis || start[k] || T[k].sure < (order ? half : 0)) continue;
            int near = 0;
            for (int o = 0; o < N && !near; o++) near = start[o] && abs(T[o].g[0] - T[k].g[0]) <= 2 && abs(T[o].g[1] - T[k].g[1]) <= 2 && abs(T[o].g[2] - T[k].g[2]) <= 2;
            if (near) continue;
            rs = rs * 6364136223846793005ull + 1442695040888963407ull;
            const float s = order ? (float)(rs >> 40) : T[k].sure;
            if (s > bv) bv = s, best = k;
        }
        if (best < 0) break;
        start[best] = 1, ns++;
    }
    /* pass 1 */
    int nfit = 0, nmeet = 0, nloop = 0, round_ = 0;
    double sf = 0;
    int64_t dum = 0;
    for (int left = non - nax; left; left--, round_++) {
        int best = -1;
        float bv = -1;
        for (int k = 0; k < N; k++) {
            if (!T[k].on || T[k].done || T[k].axis) continue;
            float s = start[k] ? 3 + T[k].sure : -1;
            for (int e = 0; e < 27; e++) {
                const int o = k + ((e / 9 - 1) * no[1] + e / 3 % 3 - 1) * no[2] + e % 3 - 1;
                if (ag[27 * k + e] >= 0 && T[o].done) s = fmaxf(s, order ? 1 / (float)(1 + T[o].done) : ag[27 * k + e] + .01f * T[k].sure);   /* (order 1: nearest to a start first; done: 1 + windows from the start) */
            }
            if (s > bv) bv = s, best = k;
        }
        if (best < 0) { for (int k = 0; k < N && best < 0; k++) if (T[k].on && !T[k].done && !T[k].axis) best = k; }
        tw *t = &T[best];
        seq[nseq++] = best;
        angles(t, an), solo(t, a);
        int far = 0, b2 = -1, c = start[best] ? -1 : known(t, an, 0, v, w, &b2);
        for (int e = 0; e < 27; e++) { const int o = best + ((e / 9 - 1) * no[1] + e / 3 % 3 - 1) * no[2] + e % 3 - 1; if (ag[27 * best + e] >= 0 && T[o].done && (!far || T[o].done < far)) far = T[o].done; }
        float hd = 1, of = 0;
        if (c < 0 || fit(a, v, w, &hd, &of) < 0) {   /* a new part: its solo answer, turned to grow outwards */
            c = best;
            if (NU) {
                double cy, cx, s = 0;
                for (int z = 0; z < H; z += 3) {
                    axis((double)t->o[0] + 2 * z, &cy, &cx);
                    for (int y = 0; y + 6 < H; y += 3) for (int x = 0; x + 6 < H; x += 3) {
                        const int i = (z * H + y) * H + x;
                        if (t->b[i] > 127) s += ((double)t->o[1] + 2 * y - cy) * (a[i + 6 * H] - a[i]) * (t->b[i + 6 * H] > 127) + ((double)t->o[2] + 2 * x - cx) * (a[i + 6] - a[i]) * (t->b[i + 6] > 127);
                    }
                }
                hd = s >= 0 ? 1.f : -1.f;
            }
            for (int i = 0; i < H3; i++) q[i] = a[i] = hd * a[i];
            far = 0;
        } else {
            hint(v, w, hd, h);
            if (!told) memcpy(q, a, 4 * H3);
            else if (run(t, h, q) < 0) return 1;
            if (same) {
                float *q2 = malloc(4 * H3);
                memset(h, 0, 16 * H3);
                if (run(t, h, q2) < 0 || memcmp(q, q2, 4 * H3)) return fprintf(stderr, "mega wsmw: window %d: told and untold differ\n", t->g[0]), 1;
                nsame++, free(q2);
            }
            for (int i = 0; i < H3; i++) a[i] = hd * a[i] + of;
            float h2, o2;
            const double r = fit(q, v, w, &h2, &o2);
            sf += r, nfit++, nloop += r > .1;
            for (int i = 0; i < H3; i++) q[i] = h2 * q[i] + o2;
        }
        if (best == plant) for (int i = 0; i < H3; i++) if (i % H >= H / 2) q[i] += (float)pd;
        t->comp = c, t->done = 1 + far, t->pt = keep16(q, t->p);
        /* another part here too: put on this one's level by this window's answer */
        if (b2 >= 0 && c != b2) {
            float o, *r = malloc(sizeof(float) * H3);
            int n = 0;
            double s1 = 0, s2 = 0, s12 = 0;
            CELLS(t) if (CP[j] >= 0 && (float)CF[j] >= 255 * LEVEL && root(CP[j], &o) == b2) { const double x1 = V[j] + o - an[i], x2 = q[i]; r[n++] = (float)(x2 - x1), s1 += x1, s2 += x2, s12 += x1 * x2; }
            if (n >= 300 && s12 - s1 * s2 / n > 0) UO[b2] = median(r, n), UP[b2] = c, nmeet++;   /* (parts that grow opposite ways are not joined: only without --umb) */
            free(r);
        }
        write(t, q, an, a, c, 1, &dum);
    }
    if (tiles && put(argv[7], "p1", 0)) return 1;
    char *hv = malloc(64 * (size_t)N + 1);
    size_t hn = 0;
    for (int k = 0; k < N; k++) if (T[k].on && T[k].done) hn += (size_t)snprintf(hv + hn, 64, "%d\t%lld\t%lld\t%lld\t%d\t%d\n", k, (long long)T[k].o[0], (long long)T[k].o[1], (long long)T[k].o[2], T[k].done, T[k].comp);
    if (wfile(argv[7], "hops.tsv", hv, hn)) return 1;   /* window, corner, 1 + windows from its start, the start */
    free(hv);
    int parts = 0;
    for (int k = 0; k < N; k++) parts += T[k].done && T[k].comp == k && UP[k] == k;
    printf("mega wsmw: pass 1: %d starts, %d meetings, %d parts left; told windows over 1/4 turn from what they were told: %.2f%% of its cells, over a tenth of them in %d of %d windows; %.1f s\n", ns, nmeet, parts, 100 * sf / (nfit ? nfit : 1), nloop, nfit, now() - t0), fflush(stdout);
    for (int ps = 2; ps <= passes; ps++) {
        int64_t mv = 0, nv = 0;
        int ch = 0;
        for (int s = 0; s < nseq; s++) {
            tw *t = &T[seq[s]];
            angles(t, an);
            const int c = known(t, an, 1, v, w, nullptr);
            float hd, of;
            solo(t, a);
            if (c < 0 || fit(a, v, w, &hd, &of) < 0) continue;
            hint(v, w, hd, h);
            if (!told) memcpy(q, a, 4 * H3);
            else if (run(t, h, q) < 0) return 1;
            if (same) {
                float *q2 = malloc(4 * H3);
                memset(h, 0, 16 * H3);
                if (run(t, h, q2) < 0 || memcmp(q, q2, 4 * H3)) return fprintf(stderr, "mega wsmw: window %d: told and untold differ\n", t->g[0]), 1;
                nsame++, free(q2);
            }
            for (int i = 0; i < H3; i++) a[i] = hd * a[i] + of;
            if (fit(q, v, w, &hd, &of) < 0) continue;
            for (int i = 0; i < H3; i++) q[i] = hd * q[i] + of;
            t->pt = keep16(q, t->p);
            const int64_t m0 = mv, n0 = nv;
            mv += write(t, q, an, a, c, 0, &nv), ch += (mv - m0) * 50 > nv - n0;
        }
        printf("mega wsmw: pass %d: %.2f%% of the cells moved by over half a turn, in %d windows; %.1f s\n", ps, 100 * (double)mv / (double)(nv ? nv : 1), ch, now() - t0), fflush(stdout);
        char nm[16];
        snprintf(nm, sizeof nm, "p%d", ps);
        if (tiles && put(argv[7], nm, 0)) return 1;
        if (mv * 1000 < nv) break;   /* (nothing moves any more: under a thousandth) */
    }
    if (field) {
        for (size_t j = 0; j < nf; j++) if (CP[j] >= 0) { float o; root(CP[j], &o), V[j] += o; }
        int16_t *s16 = malloc(2 * nf);
        for (size_t j = 0; j < nf; j++) s16[j] = CP[j] < 0 ? -32768 : (int16_t)lrintf(fminf(fmaxf(V[j], -127.9f), 127.9f) * 256);
        uint8_t *db = calloc(nf, 1);
        for (int s = 0; s < nseq; s++) {   /* where the last answer leaves the window's own unconditioned one, in the window's middle */
            tw *t = &T[seq[s]];
            angles(t, an), solo(t, a);
            float hd, of;
            CELLS(t) w[i] = CP[j] >= 0, v[i] = w[i] > 0 ? V[j] - an[i] : 0;
            if (fit(a, v, w, &hd, &of) < 0) continue;
            CELLS(t) if (w[i] > 0 && (z >= M0 || !t->g[0]) && (z < M1 || t->g[0] == no[0] - 1) && (y >= M0 || !t->g[1]) && (y < M1 || t->g[1] == no[1] - 1) && (x >= M0 || !t->g[2]) && (x < M1 || t->g[2] == no[2] - 1))
                db[j] = (uint8_t)lrintf(255 * fminf(1, fabsf(hd * a[i] + of - v[i])));
        }
        if (wfile(argv[7], "S.i16", s16, 2 * nf) || wfile(argv[7], "conf.u8", CF, nf) || wfile(argv[7], "doubt.u8", db, nf)) return fprintf(stderr, "mega wsmw: cannot write the field in %s\n", argv[7]), 1;
        free(db), free(s16);
    }
    if (same) printf("mega wsmw: %lld told windows read again untold: the same bits\n", (long long)nsame);
    return 0;
}
