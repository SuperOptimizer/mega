/* uw sync TILEDIR OUT [--umb none | Y,X | --umb-curve FILE] [--cut-angle RAD] [--iters 8] [--huber 0.25] [--zw 1] [--keep 1 --seed 1] [--tz Z0,Z1] [--i16]
        [--one-cut] [--circ] [--whole] [--vote R]
   Stages 2 and 3 of villa atlas_surface infer_volume.py (78180bea4) on `mega wsm`'s tiles (every TILEDIR/tiles*.tsv): per-tile
   signs (Z2 sync from the overlaps' phase-gradient agreement), the umbilicus (villa's Helmholtz estimate from the sign-synced
   gradients; OUT.umb), per-tile offsets (robust Huber graph sync of the overlaps' phase differences, ridge-locked tiles snapped to
   whole turns, edges across the radial branch cut at --cut-angle kept with the turn a sheet's label takes there, its sense voted from
   two solves without them, cut half a turn apart; --one-cut: those edges dropped, one solve), the global constant, then the taper-weighted blend of
   sigma phi_96 + offset (each tile only on its own side of the cut) into one half-resolution phase volume of the box (box / 2
   voxels, C order): f32 (NaN without CT), or --i16 int16 round(128 phase) (-32768 without CT; +-256 turns). OUT.tsv: idx sign
   offset per tile. Streams in tile rows: two z rows of tiles in memory for the edges, then one output z band at a time.
   --whole: ridge-locked tiles get whole-turn offsets (an overlap votes for its turn; the solve is rounded, then improved by moves of one tile
   or one group). --circ: overlaps blended modulo a turn, on the turn of the tile that weighs most: right for a user that wraps the steps of
   the phase (phisolve), wrong for one that reads it as it is: whole-turn jumps stay. --vote R (with --circ): see stage 3.
   --umb none: no branch cut; --umb Y,X a fixed umbilicus; --umb-curve FILE lines z y x (box voxels, z ascending).
   --zw W: offset edges between tiles stacked in z weighted W times. Perturbations for `uw judge --cmp`: --keep P --seed S (a hash
   subsample of the offset edges), --tz Z0,Z1 (only the tiles whose origin z is in [Z0, Z1)). OUT ending in .zst: written through
   zstd. Also writes OUT.tsv (per tile: idx sign offset) and OUT.edges (per offset edge: both tile origins, weight, residual). */
#include "uwgraph.h"
#include "uwpar.h"
#include "uwio.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>

typedef struct { long long id; int64_t g[3], o[3]; float *phi; uint8_t *b, *fg; float *grad; double re, im, sw; } uwtile;   /* phi .. grad: loaded only while its row is in use */

static float *taper3(int64_t s, int m)   /* _raised_cosine_taper_3d */
{
    double *t = malloc(sizeof *t * (size_t)s);
    for (int64_t i = 0; i < s; i++) {
        const double d = fmin((double)i, (double)(s - 1 - i)), fr = fmin(fmax((d + 0.5) / m, 0), 1), v = sin(0.5 * M_PI * fr);
        t[i] = v * v;
    }
    float *o = malloc(sizeof *o * (size_t)(s * s * s));
    for (int64_t a = 0; a < s; a++)
        for (int64_t b = 0; b < s; b++)
            for (int64_t c = 0; c < s; c++) o[(a * s + b) * s + c] = (float)(t[a] * t[b] * t[c]);
    free(t);
    return o;
}

static void gradient3(const float *p, int64_t s, float *g)   /* np.gradient per axis into g[3][s^3] */
{
    const int64_t st[3] = {s * s, s, 1}, N = s * s * s;
    for (int a = 0; a < 3; a++)
        for (int64_t i = 0; i < N; i++) {
            const int64_t k = i / st[a] % s;
            g[a * N + i] = k == 0 ? p[i + st[a]] - p[i] : k == s - 1 ? p[i] - p[i - st[a]] : 0.5f * (p[i + st[a]] - p[i - st[a]]);
        }
}

static double huber_offset(const double *d, const double *w, int64_t n)   /* _weighted_huber_offset (beta 0.15, 24 bisections) */
{
    double lo = INFINITY, hi = -INFINITY;
    int any = 0;
    for (int64_t i = 0; i < n; i++)
        if (w[i] > 0) any = 1, lo = fmin(lo, d[i]), hi = fmax(hi, d[i]);
    if (!any) return 0;
    for (int it = 0; it < 24; it++) {
        const double mid = 0.5 * (lo + hi);
        double s = 0;
        for (int64_t i = 0; i < n; i++)
            if (w[i] > 0) s += w[i] * fmin(fmax((d[i] - mid) / 0.15, -1), 1);
        if (s > 0) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

static int locked(const uwtile *t) { return t->sw > 4 && hypot(t->re, t->im) / fmax(t->sw, 1e-8) >= 0.30; }
/* the whole turn most of the overlap's weight sits on, and *m: its share less the runner-up's */
static double turn_vote(const double *d, const double *w, int64_t n, double *m)
{
    double h[65] = {0}, s = 0;
    const double c = round(huber_offset(d, w, n));
    int a = 32, b = -1;
    for (int64_t i = 0; i < n; i++)
        if (w[i] > 0) h[(int)fmin(fmax(round(d[i] - c) + 32, 0), 64)] += w[i], s += w[i];
    for (int i = 0; i < 65; i++)
        if (h[i] > h[a]) a = i;
    for (int i = 0; i < 65; i++)
        if (i != a && (b < 0 || h[i] > h[b])) b = i;
    *m = s > 0 ? (h[a] - h[b]) / s : 0;
    return c + a - 32;
}
/* whole-turn offsets for the locked tiles, from the real-valued solve k: rounded, then moves that lower sum w min(|k_v - k_u - d|, 2):
   one tile, or one whole group of tiles whose edges agree, by a turn or two. Free (unlocked) tiles: their edges' weighted median. */
static double turn_cost(double r) { return fmin(fabs(r), 2); }
static int uf_root(int *u, int i) { while (u[i] != i) i = u[i] = u[u[i]]; return i; }
static void whole_turns(int n, int m, const int *u, const int *v, const double *d, const double *w, const uint8_t *lk, double *k)
{
    int *at = calloc((size_t)n + 2, sizeof *at), *in = malloc(sizeof *in * (size_t)(2 * m + 1)), *uf = malloc(sizeof *uf * (size_t)n);
    double (*g)[4] = malloc(sizeof *g * (size_t)n), c0 = 0, c1 = 0, a0 = 0, a1 = 0, sw = 0;
    static const double mv[4] = {-2, -1, 1, 2};
    for (int e = 0; e < m; e++) at[u[e] + 2]++, at[v[e] + 2]++, c0 += w[e] * turn_cost(k[v[e]] - k[u[e]] - d[e]), a0 += w[e] * (fabs(k[v[e]] - k[u[e]] - d[e]) < 0.25), sw += w[e];
    for (int i = 0; i < n; i++) at[i + 2] += at[i + 1];
    for (int e = 0; e < m; e++) in[at[u[e] + 1]++] = e, in[at[v[e] + 1]++] = e;
    for (int i = 0; i < n; i++)
        if (lk[i]) k[i] = round(k[i]);
    int moved = 1, it = 0, groups = 0;
    for (; it < 200 && moved; it++) {
        moved = 0;
        for (int sweep = 0, ch = 1; sweep < 50 && ch; sweep++) {
            ch = 0;
            for (int i = 0; i < n; i++) {
                double best = 0, bk = k[i];
                for (int q = at[i]; q < at[i + 1]; q++) best += w[in[q]] * turn_cost(k[v[in[q]]] - k[u[in[q]]] - d[in[q]]);
                const double old = best;
                for (int q = at[i]; q < at[i + 1]; q++) {   /* the best offset puts one of its edges right */
                    const int e = in[q];
                    double t = u[e] == i ? k[v[e]] - d[e] : k[u[e]] + d[e], c = 0;
                    if (lk[i]) t = round(t);
                    if (t == k[i]) continue;
                    for (int r = at[i]; r < at[i + 1]; r++) c += w[in[r]] * turn_cost(u[in[r]] == i ? k[v[in[r]]] - t - d[in[r]] : t - k[u[in[r]]] - d[in[r]]);
                    if (c < best - 1e-6 * (1 + old)) best = c, bk = t;
                }
                if (bk != k[i]) k[i] = bk, ch++, moved++;
            }
        }
        for (int i = 0; i < n; i++) uf[i] = i, g[i][0] = g[i][1] = g[i][2] = g[i][3] = 0;
        for (int e = 0; e < m; e++)
            if (w[e] > 0 && fabs(k[v[e]] - k[u[e]] - d[e]) < 0.25) uf[uf_root(uf, u[e])] = uf_root(uf, v[e]);
        for (int e = 0; e < m; e++) {
            const int a = uf_root(uf, u[e]), b = uf_root(uf, v[e]);
            const double r = k[v[e]] - k[u[e]] - d[e];
            if (a != b)
                for (int q = 0; q < 4; q++) g[a][q] += w[e] * (turn_cost(r - mv[q]) - turn_cost(r)), g[b][q] += w[e] * (turn_cost(r + mv[q]) - turn_cost(r));
        }
        int bi = -1, bq = 0;   /* (the best group move only: the others' gains change with it) */
        for (int i = 0; i < n; i++)
            for (int q = 0; q < 4; q++)
                if (g[i][q] < -1e-3 && (bi < 0 || g[i][q] < g[bi][bq])) bi = i, bq = q;
        if (bi >= 0) {
            for (int i = 0; i < n; i++)
                if (uf_root(uf, i) == bi) k[i] += mv[bq];
            groups++, moved++;
        }
    }
    for (int e = 0; e < m; e++) c1 += w[e] * turn_cost(k[v[e]] - k[u[e]] - d[e]), a1 += w[e] * (fabs(k[v[e]] - k[u[e]] - d[e]) < 0.25);
    printf("uw sync: whole turns: %d rounds, %d group moves; cost %.4g -> %.4g, edge weight in agreement %.1f%% -> %.1f%%\n", it, groups, c0, c1, 100 * a0 / fmax(sw, 1e-9),
           100 * a1 / fmax(sw, 1e-9));
    free(at), free(in), free(uf), free(g);
}
/* how well a tile's phase sits on its own ridges near each voxel: the mean of cos(2 pi phi) (1 on a ridge of a locked tile) weighted by
   the ridge probability squared, over a box of +-R half-res voxels, 0..1; 0.5 where there is little ridge. Where a tile counts one sheet
   too many or too few its phase runs off the ridges. */
static void ridge_fit(const uwtile *t, int64_t H, int R, float *q)
{
    const int64_t n = H * H * H, st[3] = {H * H, H, 1};
    float *a = malloc(sizeof *a * (size_t)n), *c = malloc(sizeof *c * (size_t)n), *pre = malloc(sizeof *pre * (size_t)(H + 1));
    for (int64_t v = 0; v < n; v++) {
        const float b = t->fg[v] ? t->b[v] / 255.f : 0;
        c[v] = b * b, a[v] = c[v] * cosf((float)(2 * M_PI) * (t->phi[v] - floorf(t->phi[v])));
    }
    for (int f = 0; f < 2; f++)
        for (int ax = 0; ax < 3; ax++) {
            float *g = f ? c : a;
            for (int64_t v = 0; v < n; v++) {
                if ((v / st[ax]) % H) continue;
                pre[0] = 0;
                for (int64_t i = 0; i < H; i++) pre[i + 1] = pre[i] + g[v + i * st[ax]];
                for (int64_t i = 0; i < H; i++) {
                    const int64_t l = i - R < 0 ? 0 : i - R, h = i + R + 1 > H ? H : i + R + 1;
                    g[v + i * st[ax]] = (pre[h] - pre[l]) / (float)(h - l);
                }
            }
        }
    for (int64_t v = 0; v < n; v++) q[v] = fmaxf(0, (a[v] + 0.005f) / (c[v] + 0.01f));
    free(a), free(c), free(pre);
}
static double wrap_pi(double a) { a = fmod(a + M_PI, 2 * M_PI); return (a < 0 ? a + 2 * M_PI : a) - M_PI; }
static int g_nc;
static double (*g_curve)[3];
static void umb_at(double z, double *uy, double *ux)   /* the curve at crop z (or the fixed point) */
{
    if (!g_nc) return;
    if (z <= g_curve[0][0]) { *uy = g_curve[0][1], *ux = g_curve[0][2]; return; }
    for (int i = 1; i < g_nc; i++)
        if (z <= g_curve[i][0]) {
            const double t = (z - g_curve[i - 1][0]) / fmax(g_curve[i][0] - g_curve[i - 1][0], 1e-9);
            *uy = g_curve[i - 1][1] + t * (g_curve[i][1] - g_curve[i - 1][1]), *ux = g_curve[i - 1][2] + t * (g_curve[i][2] - g_curve[i - 1][2]);
            return;
        }
    *uy = g_curve[g_nc - 1][1], *ux = g_curve[g_nc - 1][2];
}
static int crosses_cut(double ciy, double cix, double cjy, double cjx, double uy, double ux, double cut)
{
    const double ai = wrap_pi(atan2(ciy - uy, cix - ux) - cut), aj = wrap_pi(atan2(cjy - uy, cjx - ux) - cut);
    if ((ai > 0 && aj < 0) || (ai < 0 && aj > 0)) return fabs(ai - aj) < M_PI;
    return 0;
}

#include "umb.inc"

static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
/* the turn a sheet's label takes across the cut, +-1: ka (solved without edges across the cut) minus kb (without those half a turn on) in
   the quadrant above the cut, less the same below it, per z row of tiles; the rows' vote *hv of *hr rows with 4+ tiles on both sides */
static double turn_across_cut(int n, const uwtile *T, const double *ka, const double *kb, double cut, int64_t S, int *hv, int *hr)
{
    double *d[2], *w[2];
    for (int q = 0; q < 2; q++) d[q] = malloc(sizeof *d[q] * (size_t)n), w[q] = malloc(sizeof *w[q] * (size_t)n);
    *hv = *hr = 0;
    for (int a = 0, b; a < n; a = b) {   /* (tiles are in z order, a row together) */
        int m[2] = {0, 0};
        double uy = 0, ux = 0;
        umb_at(T[a].o[0] + 0.5 * S, &uy, &ux);
        for (b = a; b < n && T[b].o[0] == T[a].o[0]; b++) {
            const double an = wrap_pi(atan2(T[b].o[1] + 0.5 * S - uy, T[b].o[2] + 0.5 * S - ux) - cut), aa = fabs(an);
            if (aa > M_PI / 4 && aa < 3 * M_PI / 4) { const int q = an > 0; d[q][m[q]] = ka[b] - kb[b], w[q][m[q]++] = T[b].sw + 1e-3; }
        }
        if (m[0] >= 4 && m[1] >= 4) *hv += huber_offset(d[1], w[1], m[1]) - huber_offset(d[0], w[0], m[0]) >= 0 ? 1 : -1, ++*hr;
    }
    for (int q = 0; q < 2; q++) free(d[q]), free(w[q]);
    return *hv >= 0 ? 1 : -1;
}

static const char *g_dir;
static int64_t g_H;
static int tile_load(uwtile *t, int grad)
{
    const int64_t H3 = g_H * g_H * g_H;
    char tp[1300];
    snprintf(tp, sizeof tp, "%s/t%07lld.bin", g_dir, t->id);
    t->phi = malloc(sizeof *t->phi * (size_t)H3), t->b = malloc((size_t)H3), t->fg = malloc((size_t)H3);
    FILE *tf = fopen(tp, "rb");
    if (!t->phi || !t->b || !t->fg || !tf || fread(t->phi, sizeof *t->phi, (size_t)H3, tf) != (size_t)H3 || fread(t->b, 1, (size_t)H3, tf) != (size_t)H3 ||
        fread(t->fg, 1, (size_t)H3, tf) != (size_t)H3)
        return fprintf(stderr, "uw sync: cannot read %s\n", tp), -1;
    fclose(tf);
    if (grad) t->grad = malloc(sizeof *t->grad * 3 * (size_t)H3), gradient3(t->phi, g_H, t->grad);
    return 0;
}
static void tile_free(uwtile *t)
{
    free(t->phi), free(t->b), free(t->fg), free(t->grad);
    t->phi = nullptr, t->b = t->fg = nullptr, t->grad = nullptr;
}
static int by_row(const void *a, const void *b)
{
    const uwtile *x = a, *y = b;
    for (int k = 0; k < 3; k++)
        if (x->g[k] != y->g[k]) return x->g[k] < y->g[k] ? -1 : 1;
    return 0;
}

typedef struct { uwtile *T; int base, auto_umb; const float *tap; float **gb; } loadjob;
static void load_one(int64_t q, void *p)
{
    const loadjob *J = p;
    const int i = J->base + (int)q, auto_umb = J->auto_umb;
    const int64_t H = g_H, H3 = H * H * H;
    const float *tap = J->tap;
    float **gb = J->gb;

            uwtile *t = &J->T[i];
            if (tile_load(t, 1)) exit(1);
            for (int64_t v = 0; v < H3; v++)
                if (t->fg[v] && t->b[v] / 255.0 > 0.45) {
                    const double w = t->b[v] / 255.0 * tap[v], a = 2 * M_PI * t->phi[v];
                    t->re += w * cos(a), t->im += w * sin(a), t->sw += w;
                }
            if (auto_umb) {   /* the binned in-plane gradient for the umbilicus estimate */
                const int gs = (int)fmax(1, H / 12), nb = (int)(H / gs);
                float *g = gb[i] = calloc(3 * (size_t)nb * (size_t)nb, sizeof *g);
                for (int64_t a = 0; a < H; a++)
                    for (int64_t b = 0; b < nb * gs; b++)
                        for (int64_t c = 0; c < nb * gs; c++) {
                            const int64_t v = (a * H + b) * H + c;
                            const double gy = t->grad[H3 + v], gx = t->grad[2 * H3 + v], gm = hypot(gy, gx);
                            if (!(t->fg[v] && t->b[v] / 255.0 > 0.35 && gm > 0.02)) continue;
                            const double w = t->b[v] / 255.0 * tap[v], iv = w / fmax(gm, 1e-6);
                            const int64_t o = b / gs * nb + c / gs;
                            g[o] += (float)(gy * iv), g[nb * nb + o] += (float)(gx * iv), g[2 * nb * nb + o] += (float)w;
                        }
            }
        }

int cmd_sync(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: uw sync TILEDIR OUT [--umb none | Y,X | --umb-curve FILE] [--cut-angle RAD] [--iters 8] [--huber 0.25] [--zw 1] [--keep 1 --seed 1] [--tz Z0,Z1] [--i16] [--one-cut] [--circ] [--whole] [--vote R]\n"), 2;
    const char *dir = g_dir = argv[2];
    double uy = NAN, ux = NAN, cut = 0, huber = 0.25, zew = 1;
    int iters = 8, noauto = 0, i16 = 0, onecut = 0, mean = 1, whole = 0, vote = 0;
    double keep = 1;   /* --keep P --seed S: a hash-subsampled offset edge set (perturbation runs for uw judge --cmp) */
    unsigned long long seed = 1;
    long long tz0 = LLONG_MIN, tz1 = LLONG_MAX;   /* --tz Z0,Z1: only tiles whose origin z (box voxels) is in [Z0, Z1) */
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--i16")) i16 = 1;
        else if (!strcmp(argv[i], "--one-cut")) onecut = 1;
        else if (!strcmp(argv[i], "--circ")) mean = 0;
        else if (!strcmp(argv[i], "--whole")) whole = 1;
        else if (!strcmp(argv[i], "--vote") && i + 1 < argc) vote = atoi(argv[++i]);
        else if (i + 1 >= argc) break;
        else if (!strcmp(argv[i], "--umb") && !strcmp(argv[i + 1], "none")) noauto = 1, i++;
        else if (!strcmp(argv[i], "--umb")) sscanf(argv[++i], "%lf,%lf", &uy, &ux);
        else if (!strcmp(argv[i], "--umb-curve")) {
            FILE *cf = fopen(argv[++i], "r");
            double z, y, x;
            if (!cf) return fprintf(stderr, "uw sync: no %s\n", argv[i]), 1;
            while (fscanf(cf, "%lf %lf %lf", &z, &y, &x) == 3) g_curve = realloc(g_curve, sizeof *g_curve * (size_t)(g_nc + 1)), g_curve[g_nc][0] = z, g_curve[g_nc][1] = y, g_curve[g_nc++][2] = x;
            fclose(cf);
            if (g_nc) uy = g_curve[0][1], ux = g_curve[0][2];
        } else if (!strcmp(argv[i], "--cut-angle")) cut = atof(argv[++i]);
        else if (!strcmp(argv[i], "--zw")) zew = atof(argv[++i]);
        else if (!strcmp(argv[i], "--keep")) keep = atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed")) seed = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--tz")) sscanf(argv[++i], "%lld,%lld", &tz0, &tz1);
        else if (!strcmp(argv[i], "--iters")) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--huber")) huber = atof(argv[++i]);
    }
    int umb = uy == uy;
    char p[1200];
    long long S = 0, ov = 0, cn[3] = {0, 0, 0};
    int n = 0, cap = 256, nf = 0;
    uwtile *T = calloc((size_t)cap, sizeof *T);
    DIR *dd = opendir(dir);
    struct dirent *de;
    if (!dd) return fprintf(stderr, "uw sync: no %s\n", dir), 1;
    while ((de = readdir(dd))) {   /* every tiles*.tsv (mega wsm writes one per job) */
        if (strncmp(de->d_name, "tiles", 5) || !strstr(de->d_name, ".tsv")) continue;
        snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        FILE *f = fopen(p, "r");
        char line[512];
        long long s1, o1_, c0, c1, c2;
        if (!f || !fgets(line, sizeof line, f) || sscanf(line, "# idx gz gy gx oz oy ox (side %lld, overlap %lld, crop %lld %lld %lld", &s1, &o1_, &c0, &c1, &c2) != 5)
            return fprintf(stderr, "uw sync: %s: bad header\n", p), 1;
        if (nf++ && (s1 != S || o1_ != ov || c0 != cn[0] || c1 != cn[1] || c2 != cn[2])) return fprintf(stderr, "uw sync: %s: another tile grid\n", p), 1;
        S = s1, ov = o1_, cn[0] = c0, cn[1] = c1, cn[2] = c2;
        long long id, g0, g1, g2, o0, o1, o2;
        while (fscanf(f, "%lld %lld %lld %lld %lld %lld %lld", &id, &g0, &g1, &g2, &o0, &o1, &o2) == 7) {
            if (n == cap) cap *= 2, T = realloc(T, sizeof *T * (size_t)cap), memset(T + n, 0, sizeof *T * (size_t)(cap - n));
            T[n].id = id, T[n].g[0] = g0, T[n].g[1] = g1, T[n].g[2] = g2, T[n].o[0] = o0, T[n].o[1] = o1, T[n].o[2] = o2, n++;
        }
        fclose(f);
    }
    closedir(dd);
    if (!n) return fprintf(stderr, "uw sync: no tiles\n"), 1;
    qsort(T, (size_t)n, sizeof *T, by_row);
    {   /* a tile listed twice (two jobs' tsv): keep one */
        int k = 0;
        for (int i = 0; i < n; i++)
            if (!k || T[i].id != T[k - 1].id) T[k++] = T[i];
        n = k;
        k = 0;
        for (int i = 0; i < n; i++)
            if (T[i].o[0] >= tz0 && T[i].o[0] < tz1) T[k++] = T[i];
        if (k != n) printf("uw sync: --tz %lld,%lld: %d of %d tiles\n", tz0, tz1, k, n);
        n = k;
    }
    const int64_t H = g_H = S / 2, H3 = H * H * H;
    float *tap = taper3(H, (int)fmax(2, ov / 2));
    float **gb = calloc((size_t)n, sizeof(float *));
    const int auto_umb = !umb && !noauto;
    /* pass 1, by z rows of tiles: ridge statistics, the binned gradients, and the edges of every pair whose later row is this one */
    int mz = 0, mr = 0, capz = 64, capr = 64;
    int *zu = malloc(sizeof *zu * (size_t)capz), *zv = malloc(sizeof *zv * (size_t)capz);
    int8_t *zs = malloc((size_t)capz);
    double *zw = malloc(sizeof *zw * (size_t)capz);
    int *ru = malloc(sizeof *ru * (size_t)capr), *rv = malloc(sizeof *rv * (size_t)capr);
    int8_t *rs = malloc((size_t)capr);
    double *rd = malloc(sizeof *rd * (size_t)capr), *rw = malloc(sizeof *rw * (size_t)capr);
    double *dbuf = malloc(sizeof *dbuf * (size_t)H3), *wbuf = malloc(sizeof *wbuf * (size_t)H3);
    int prev0 = 0, cur0 = 0;   /* [prev0, cur0): the previous row's tiles (loaded); [cur0, cur1): this row's */
    while (cur0 < n) {
        int cur1 = cur0;
        while (cur1 < n && T[cur1].g[0] == T[cur0].g[0]) cur1++;
        if (prev0 < cur0 && T[cur0 - 1].g[0] != T[cur0].g[0] - 1) {   /* a gap in z: the previous row has no neighbours here */
            for (int i = prev0; i < cur0; i++) tile_free(&T[i]);
            prev0 = cur0;
        }
        loadjob lj = {T, cur0, auto_umb, tap, gb};
        uw_par_for(cur1 - cur0, load_one, &lj);
        for (int j = cur0; j < cur1; j++)
            for (int i = prev0; i < j; i++) {
                if (llabs(T[i].g[0] - T[j].g[0]) > 1 || llabs(T[i].g[1] - T[j].g[1]) > 1 || llabs(T[i].g[2] - T[j].g[2]) > 1) continue;
                int64_t lo[3], hi[3];
                int ok = 1;
                for (int a = 0; a < 3; a++) {
                    const int64_t oi = T[i].o[a] / 2, oj = T[j].o[a] / 2;
                    lo[a] = oi > oj ? oi : oj, hi[a] = (oi < oj ? oi : oj) + H;
                    ok &= hi[a] - lo[a] >= 4;
                }
                if (!ok) continue;
                double wfs = 0, wzs = 0, sd = 0, sn = 0, sdf = 0, snf = 0;
                int64_t k = 0;
                const int sub = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]) >= 16384;
                for (int64_t z = lo[0]; z < hi[0]; z++)
                    for (int64_t y = lo[1]; y < hi[1]; y++)
                        for (int64_t x = lo[2]; x < hi[2]; x++) {
                            const int64_t vi = ((z - T[i].o[0] / 2) * H + y - T[i].o[1] / 2) * H + x - T[i].o[2] / 2;
                            const int64_t vj = ((z - T[j].o[0] / 2) * H + y - T[j].o[1] / 2) * H + x - T[j].o[2] / 2;
                            const double tw = (double)tap[vi] * tap[vj], wf = (T[i].fg[vi] && T[j].fg[vj]) ? tw : 0;
                            const double wz = wf > 0 && T[i].b[vi] / 255.0 > 0.35 && T[j].b[vj] / 255.0 > 0.35 ? tw : 0;
                            double dot = 0, ni = 0, nj = 0;
                            for (int a = 0; a < 3; a++) {
                                const double gi = T[i].grad[a * H3 + vi], gj = T[j].grad[a * H3 + vj];
                                dot += gi * gj, ni += gi * gi, nj += gj * gj;
                            }
                            const double np_ = sqrt(ni * nj) + 1e-8;
                            wfs += wf, wzs += wz, sd += wz * dot, sn += wz * np_, sdf += wf * dot, snf += wf * np_;
                            if (!sub || (((z - lo[0]) | (y - lo[1]) | (x - lo[2])) & 1) == 0) dbuf[k] = T[i].phi[vi], wbuf[k] = wf, k++;
                        }
                if (wfs < 4) continue;
                if (wzs < 4) sd = sdf, sn = snf;   /* the fg weights instead */
                const double conf = fabs(sd) / fmax(sn, 1e-8);
                const int s = sd >= 0 ? 1 : -1;
                if (conf >= 0.25) {
                    if (mz == capz)
                        capz *= 2, zu = realloc(zu, sizeof *zu * (size_t)capz), zv = realloc(zv, sizeof *zv * (size_t)capz), zs = realloc(zs, (size_t)capz),
                        zw = realloc(zw, sizeof *zw * (size_t)capz);
                    zu[mz] = i, zv[mz] = j, zs[mz] = (int8_t)s, zw[mz++] = fabs(sd);
                }
                k = 0;   /* pi - s pj over the (subsampled) overlap */
                for (int64_t z = lo[0]; z < hi[0]; z++)
                    for (int64_t y = lo[1]; y < hi[1]; y++)
                        for (int64_t x = lo[2]; x < hi[2]; x++) {
                            if (sub && (((z - lo[0]) | (y - lo[1]) | (x - lo[2])) & 1)) continue;
                            const int64_t vj = ((z - T[j].o[0] / 2) * H + y - T[j].o[1] / 2) * H + x - T[j].o[2] / 2;
                            dbuf[k] -= s * (double)T[j].phi[vj], k++;
                        }
                if (mr == capr)
                    capr *= 2, ru = realloc(ru, sizeof *ru * (size_t)capr), rv = realloc(rv, sizeof *rv * (size_t)capr), rs = realloc(rs, (size_t)capr),
                    rd = realloc(rd, sizeof *rd * (size_t)capr), rw = realloc(rw, sizeof *rw * (size_t)capr);
                ru[mr] = i, rv[mr] = j, rs[mr] = (int8_t)s, rw[mr] = wfs;
                double mg = 1;
                rd[mr] = whole && locked(&T[i]) && locked(&T[j]) ? turn_vote(dbuf, wbuf, k, &mg) : huber_offset(dbuf, wbuf, k);
                rw[mr++] *= fmax(mg, 1e-3);
            }
        for (int i = prev0; i < cur0; i++) tile_free(&T[i]);
        prev0 = cur0, cur0 = cur1;
        fprintf(stderr, "uw sync: row %lld: %d tiles, edges %d / %d so far\n", (long long)T[prev0].g[0], cur1 - prev0, mz, mr);
    }
    for (int i = prev0; i < n; i++) tile_free(&T[i]);
    int8_t *sg = malloc((size_t)n);
    const int fr = uw_z2_signs(n, mz, zu, zv, zs, zw, sg);
    if (auto_umb) {
        g_nc = umbilicus_helmholtz(n, T, sg, gb, S, (int)fmax(1, H / 12), &g_curve);
        if (g_nc) {
            umb = 1, uy = g_curve[0][1], ux = g_curve[0][2];
            snprintf(p, sizeof p, "%s.umb", argv[3]);
            FILE *f = fopen(p, "w");
            if (f) {
                for (int c = 0; c < g_nc; c++) fprintf(f, "%.2f %.2f %.2f\n", g_curve[c][0], g_curve[c][1], g_curve[c][2]);
                fclose(f);
            }
            printf("uw sync: umbilicus (Helmholtz) over %d slabs: z %.0f y %.1f x %.1f .. z %.0f y %.1f x %.1f -> %s\n", g_nc, g_curve[0][0], g_curve[0][1], g_curve[0][2],
                   g_curve[g_nc - 1][0], g_curve[g_nc - 1][1], g_curve[g_nc - 1][2], p);
        } else printf("uw sync: no umbilicus (flat slab or too few slabs): no branch cut\n");
    }
    /* ridge lock and the fractional alignment */
    uint8_t *lk = malloc((size_t)n);
    double *fa = malloc(sizeof *fa * (size_t)n);
    int nlk = 0;
    for (int i = 0; i < n; i++) {
        lk[i] = locked(&T[i]), nlk += lk[i];
        fa[i] = lk[i] ? -atan2(sg[i] * T[i].im, T[i].re) / (2 * M_PI) : 0;
    }
    int *eu = malloc(sizeof *eu * (size_t)(mr + 1)), *ev = malloc(sizeof *ev * (size_t)(mr + 1)), me = 0, nfr = 0, ncut = 0, nsnap = 0;
    double *ed = malloc(sizeof *ed * (size_t)(mr + 1)), *ew = malloc(sizeof *ew * (size_t)(mr + 1));
    double *k = calloc((size_t)n, sizeof *k), *kb = calloc((size_t)n, sizeof *kb), *prior = calloc((size_t)n, sizeof *prior);
    int64_t *deg = malloc(sizeof *deg * (size_t)n);
    const uw_graph_cfg gc = {.iterations = iters, .huber = huber, .prior_weight = 1e-7, .prior_huber = 10, .max_correction = 1e4, .maxiter = 2000, .rtol = 1e-6,
                             .init_from_mst = 1};
    /* the offsets, solved with the edges across the radial cut dropped. A tile graph cut open along one ray closes the turn only the
       long way round, so every error of the solve gathers at the cut: the two sides' offsets there disagree at random (PHerc0332:
       fractional mismatch across the cut p50 0.29 turns, the turn index of a sheet across it anything in -3..2). So the edges
       across the cut are kept, with the turn h = +-1 a sheet's label takes there: one solve, closed, its error spread over the
       circle. h comes from two solves without them, cut at A and half a turn on (B): k_A - k_B differs by h between the quadrants
       either side of A, voted per z row of tiles. (Joining B's offsets near the cut to A's, whole scan or per row, lands on wrong
       turns: the two solves drift apart by fractions of a turn that no whole shift takes up.) --one-cut: only the first. */
    const int two = umb && !onecut;
    double *ta = calloc((size_t)n, sizeof *ta);   /* the angle of a tile's centre about the umbilicus at its own z: its side of the cut, here and in the blend */
    for (int i = 0; umb && i < n; i++) umb_at(T[i].o[0] + 0.5 * S, &uy, &ux), ta[i] = atan2(T[i].o[1] + 0.5 * S - uy, T[i].o[2] + 0.5 * S - ux);
    double *kc = two ? calloc((size_t)n, sizeof *kc) : nullptr, h = 0;
    int hv = 0, hr = 0, nx = 0, *xe = malloc(sizeof *xe * (size_t)(mr + 1));   /* xe: the final solve's edges across the cut */
    for (int pass = two ? 0 : 1; pass < (two ? 3 : 2); pass++) {   /* pass 0: no edges across B, 1: none across A, 2: A's with the turn h */
        double *kk = pass == 2 ? kc : pass ? k : kb;
        const double cutp = pass ? cut : cut + M_PI;
        const int last = pass == (two ? 2 : 1);
        if (pass == 2) h = turn_across_cut(n, T, k, kb, cut, S, &hv, &hr);
        me = 0;
        for (int e = 0; e < mr; e++) {
            const int i = ru[e], j = rv[e];
            if (sg[i] * sg[j] != rs[e]) { nfr += last; continue; }
            const double ai = umb ? wrap_pi(ta[i] - cutp) : 0, aj = umb ? wrap_pi(ta[j] - cutp) : 0;
            const int xc = umb && (ai > 0) != (aj > 0) && fabs(ai - aj) < M_PI;
            if (xc) ncut += last;
            if (xc && pass < 2) continue;
            const double c = sg[i] * rd[e] + (fa[i] - fa[j]);
            double cu = c, wu = rw[e];
            if (lk[i] && lk[j]) {
                const double kn = round(c), fe = fabs(c - kn);
                if (fe < 0.22) cu = kn, wu = rw[e] * fmax(0.25, 1 - 2 * fe), nsnap += last;
                else wu = 0.2 * rw[e];
            }
            if (zew != 1 && T[i].o[1] == T[j].o[1] && T[i].o[2] == T[j].o[2]) wu *= zew;   /* --zw: edges along z only */
            if (keep < 1) {
                uint64_t h = ((uint64_t)T[i].id * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)T[j].id * 0xC2B2AE3D27D4EB4Full) ^ (seed * 0x165667B19E3779F9ull);
                h ^= h >> 29, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 32;
                if ((double)(h >> 11) / 9007199254740992.0 >= keep) continue;
            }
            if (xc) cu += aj > 0 ? h : -h, xe[nx++] = me;   /* (k_j - k_i) */
            eu[me] = i, ev[me] = j, ed[me] = cu, ew[me++] = wu;
        }
        if (me) {
            uw_graph_offsets(n, me, eu, ev, ed, ew, prior, &gc, kk, nullptr, deg);
            if (nlk) {
                double s = 0, c = 0;
                for (int i = 0; i < n; i++)
                    if (lk[i]) s += T[i].sw * sin(2 * M_PI * kk[i]), c += T[i].sw * cos(2 * M_PI * kk[i]);
                const double ci = -atan2(s, c) / (2 * M_PI);
                for (int i = 0; i < n; i++) {
                    kk[i] += ci;
                    if (lk[i] && fabs(kk[i] - round(kk[i])) < 0.25) kk[i] = round(kk[i]);
                }
                if (whole && last) whole_turns(n, me, eu, ev, ed, ew, lk, kk);
            } else
                for (int i = n - 1; i >= 0; i--) kk[i] -= kk[0];
        }
    }
    double cs[2] = {0, 0};
    const int twocut = two && me;
    if (twocut) {
        memcpy(k, kc, sizeof *k * (size_t)n), cs[1] = h;   /* (the straddling tiles add only the difference: the turn across the cut) */
        int xb = 0, ab = 0;
        for (int e = 0; e < nx; e++) xb += fabs(k[ev[xe[e]]] - k[eu[xe[e]]] - ed[xe[e]]) > 0.25;
        for (int e = 0; e < me; e++) ab += fabs(k[ev[e]] - k[eu[e]] - ed[e]) > 0.25;
        printf("uw sync: two cuts, one closed solve: the turn across the cut %+.0f (%d z rows' vote %+d); edges off by > 0.25 turn: across the cut %d of %d, "
               "elsewhere %d of %d\n", h, hr, hv, xb, nx, ab - xb, me - nx);
    }
    free(kc), free(xe);
    double sc = 0, ss = 0, sw = 0;
    for (int i = 0; i < n; i++) {
        const double off = k[i] + fa[i], co = cos(2 * M_PI * off), so = sin(2 * M_PI * off);
        sc += T[i].re * co - sg[i] * T[i].im * so, ss += sg[i] * T[i].im * co + T[i].re * so, sw += T[i].sw;
    }
    const double cg = sw > 1e-8 ? -atan2(ss, sc) / (2 * M_PI) : 0, cr = sw > 1e-8 ? hypot(sc, ss) / sw : 0;
    double *ar = malloc(sizeof *ar * (size_t)(me + 1));
    for (int e = 0; e < me; e++) ar[e] = fabs(k[ev[e]] - k[eu[e]] - ed[e]);
    qsort(ar, (size_t)me, sizeof *ar, cmpd);
    printf("uw sync: %d tiles, z2 edges %d (frustrated %d), offset edges %d (frustrated %d, cut %d, snapped %d), ridge-locked %d, residual median %.4f p95 %.4f, "
           "c_global %+.4f circ_R %.4f\n",
           n, mz, fr, me, nfr, ncut, nsnap, nlk, me ? ar[me / 2] : 0, me ? ar[(int)(0.95 * (me - 1))] : 0, cg, cr);
    snprintf(p, sizeof p, "%s.edges", argv[3]);   /* for uw judge: per offset edge both tile origins (box voxels), weight, residual (turns) */
    FILE *ef = fopen(p, "w");
    if (ef) {
        fprintf(ef, "# zi yi xi zj yj xj w residual (side %lld)\n", S);
        for (int e = 0; e < me; e++)
            fprintf(ef, "%lld %lld %lld %lld %lld %lld %.4g %.4f\n", (long long)T[eu[e]].o[0], (long long)T[eu[e]].o[1], (long long)T[eu[e]].o[2], (long long)T[ev[e]].o[0],
                    (long long)T[ev[e]].o[1], (long long)T[ev[e]].o[2], ew[e], k[ev[e]] - k[eu[e]] - ed[e]);
        fclose(ef);
    }
    snprintf(p, sizeof p, "%s.tsv", argv[3]);   /* idx sign offset (with c_global) per tile */
    FILE *f = fopen(p, "w");
    if (f) {
        for (int i = 0; i < n; i++) fprintf(f, "%lld\t%d\t%.6f\n", T[i].id, sg[i], k[i] + fa[i] + cg);
        fclose(f);
    }
    /* stage 3: blend sigma phi + offset + c_global on the half-resolution grid, one output z band at a time */
    const int64_t on[3] = {(cn[0] + 1) / 2, (cn[1] + 1) / 2, (cn[2] + 1) / 2}, PL = on[1] * on[2];
    const int64_t BZ = 64;
    float *num = malloc(sizeof *num * (size_t)(BZ * PL)), *den = malloc(sizeof *den * (size_t)(BZ * PL));
    /* --circ: the overlaps are averaged modulo a turn: two tiles that agree on the sheets often count the turns between them differently over part
       of the overlap, and a plain mean spreads that whole turn over the taper: a ramp, where neither tile has one */
    float *nsi = mean ? nullptr : malloc(sizeof *nsi * (size_t)(BZ * PL)), *bw = mean ? nullptr : malloc(sizeof *bw * (size_t)(BZ * PL)), *bq = mean ? nullptr : malloc(sizeof *bq * (size_t)(BZ * PL));
    uint8_t *fgm = malloc((size_t)(BZ * PL));
    int16_t *q16 = i16 ? malloc(sizeof *q16 * (size_t)(BZ * PL)) : nullptr;
    float *tp3 = taper3(H, (int)fmax(1, ov / 2));
    FILE *of = uw_open(argv[3], 1);
    if (!of) return fprintf(stderr, "uw sync: cannot write %s\n", argv[3]), 1;
    size_t nv = 0;
    /* --vote R: each tile weighs by its ridge fit to the 4th as well, and OUT.w.zst (int16 x128) says how far the result can be trusted:
       the fit of what was blended x how well the tiles agree, squared */
    float *fq = vote ? malloc(sizeof *fq * (size_t)H3) : nullptr, *nq = vote ? malloc(sizeof *nq * (size_t)(BZ * PL)) : nullptr;
    int16_t *w16 = vote ? malloc(sizeof *w16 * (size_t)(BZ * PL)) : nullptr;
    char wp[1300];
    snprintf(wp, sizeof wp, "%s.w.zst", argv[3]);
    FILE *wf = vote ? uw_open(wp, 1) : nullptr;
    if (vote && !wf) return fprintf(stderr, "uw sync: cannot write %s\n", wp), 1;
    if (vote && mean) return fprintf(stderr, "uw sync: --vote needs --circ\n"), 2;
    for (int64_t z0 = 0; z0 < on[0]; z0 += BZ) {
        const int64_t z1 = z0 + BZ < on[0] ? z0 + BZ : on[0];
        memset(num, 0, sizeof *num * (size_t)(BZ * PL)), memset(den, 0, sizeof *den * (size_t)(BZ * PL)), memset(fgm, 0, (size_t)(BZ * PL));
        if (!mean) memset(nsi, 0, sizeof *nsi * (size_t)(BZ * PL)), memset(bw, 0, sizeof *bw * (size_t)(BZ * PL));
        if (vote) memset(nq, 0, sizeof *nq * (size_t)(BZ * PL));
        for (int i = 0; i < n; i++) {
            const int64_t po[3] = {T[i].o[0] / 2, T[i].o[1] / 2, T[i].o[2] / 2};
            if (po[0] >= z1 || po[0] + H <= z0) continue;
            if (tile_load(&T[i], 0)) return 1;
            if (vote) ridge_fit(&T[i], H, vote, fq);
            const double off = k[i] + fa[i] + cg;
            int bm = 0;   /* the tile straddles the cut: voxels on the other side than its centre get no weight */
            const double cy = po[1] + 0.5 * H, cx = po[2] + 0.5 * H;
            double uy2 = 0, ux2 = 0;
            if (umb) {
                for (int e = 0; e < 3; e++) {   /* (the umbilicus moves over a tile's height: its first, middle and last slice) */
                    umb_at(T[i].o[0] + 0.5 * e * S, &uy, &ux), uy2 = uy / 2, ux2 = ux / 2;
                    for (int c = 0; c < 4 && !bm; c++) bm = crosses_cut(cy, cx, po[1] + (c & 1 ? H : 0), po[2] + (c & 2 ? H : 0), uy2, ux2, cut);
                }
            }
            const double ac = umb ? wrap_pi(ta[i] - cut) : 0;
            for (int64_t a = (z0 > po[0] ? z0 - po[0] : 0); a < H && po[0] + a < z1; a++) {
                if (bm) umb_at(2.0 * (double)(po[0] + a), &uy, &ux), uy2 = uy / 2, ux2 = ux / 2;
                for (int64_t b = 0; b < H; b++)
                    for (int64_t c = 0; c < H; c++) {
                        const int64_t y = po[1] + b, x = po[2] + c;
                        if (y >= on[1] || x >= on[2]) continue;
                        double offv = off;
                        if (bm) {   /* across the cut from the tile's centre: two cuts, the turn across it added (the tile
                                       still covers the cut: no gap there); one cut, no weight */
                            const double av = wrap_pi(atan2(y - uy2, x - ux2) - cut);
                            if (((ac > 0 && av < 0) || (ac < 0 && av > 0)) && fabs(ac - av) < M_PI) {
                                if (!twocut) continue;
                                offv = off + cs[av > 0] - cs[ac > 0];
                            }
                        }
                        const int64_t v = (a * H + b) * H + c, o = (po[0] + a - z0) * PL + y * on[2] + x;
                        const float f2 = vote ? fq[v] * fq[v] : 1, w = (tp3[v] + 1e-4f) * (vote ? f2 * f2 + 1e-3f : 1);
                        if (vote) nq[o] += w * fq[v];
                        const float q = (float)(sg[i] * T[i].phi[v] + offv);
                        den[o] += w, fgm[o] |= T[i].fg[v];
                        if (mean) num[o] += w * q;
                        else {
                            const float an = (float)(2 * M_PI) * (q - floorf(q));
                            num[o] += w * cosf(an), nsi[o] += w * sinf(an);
                            if (w > bw[o]) bw[o] = w, bq[o] = q;
                        }
                    }
            }
            tile_free(&T[i]);
        }
        const int64_t NB = (z1 - z0) * PL;
        for (int64_t o = 0; o < NB; o++) {
            const int ok = fgm[o] && den[o] > 0;
            if (ok && !mean) {   /* the circular mean, on the turn of the tile that weighs most here */
                if (vote) {
                    const float R2 = (num[o] * num[o] + nsi[o] * nsi[o]) / (den[o] * den[o]);
                    w16[o] = (int16_t)lrintf(128 * fminf(1, nq[o] / den[o] * R2));
                }
                const float fr = atan2f(nsi[o], num[o]) / (float)(2 * M_PI) - bq[o];
                num[o] = bq[o] + fr - roundf(fr);
            } else {
                num[o] = ok ? num[o] / den[o] : NAN;
                if (vote) w16[o] = 0;
            }
            nv += ok;
            if (i16) q16[o] = ok ? (int16_t)lrintf(fminf(fmaxf(num[o] * 128, -32767), 32767)) : INT16_MIN;
        }
        if (vote && fwrite(w16, sizeof *w16, (size_t)NB, wf) != (size_t)NB) return fprintf(stderr, "uw sync: cannot write %s\n", wp), 1;
        if (i16 ? fwrite(q16, sizeof *q16, (size_t)NB, of) != (size_t)NB : fwrite(num, sizeof *num, (size_t)NB, of) != (size_t)NB)
            return fprintf(stderr, "uw sync: cannot write %s\n", argv[3]), 1;
    }
    if (vote && uw_close(wf, wp)) return fprintf(stderr, "uw sync: cannot write %s\n", wp), 1;
    if (uw_close(of, argv[3])) return fprintf(stderr, "uw sync: cannot write %s\n", argv[3]), 1;
    printf("uw sync: phase %lld x %lld x %lld (half resolution of the box, %s), %.4f with CT -> %s\n", (long long)on[0], (long long)on[1], (long long)on[2],
           i16 ? "int16 x128" : "f32", (double)nv / (double)(on[0] * PL), argv[3]);
    return 0;
}
