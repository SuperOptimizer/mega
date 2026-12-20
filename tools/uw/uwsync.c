/* uw sync TILEDIR OUT [--umb none | Y,X | --umb-curve FILE] [--cut-angle RAD] [--iters 8] [--huber 0.25] [--zw 1] [--keep 1 --seed 1] [--tz Z0,Z1] [--i16]
        [--one-cut]
   Stages 2 and 3 of villa atlas_surface infer_volume.py (78180bea4) on `mega wsm`'s tiles (every TILEDIR/tiles*.tsv): per-tile
   signs (Z2 sync from the overlaps' phase-gradient agreement), the umbilicus (villa's Helmholtz estimate from the sign-synced
   gradients; OUT.umb), per-tile offsets (robust Huber graph sync of the overlaps' phase differences, ridge-locked tiles snapped to
   whole turns, edges across the radial branch cut at --cut-angle dropped; solved
   twice, with cuts half a turn apart, near the cut the other solve's offsets: --one-cut only the one), the global constant, then the taper-weighted blend of
   sigma phi_96 + offset (each tile only on its own side of the cut) into one half-resolution phase volume of the box (box / 2
   voxels, C order): f32 (NaN without CT), or --i16 int16 round(128 phase) (-32768 without CT; +-256 turns). OUT.tsv: idx sign
   offset per tile. Streams in tile rows: two z rows of tiles in memory for the edges, then one output z band at a time.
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
    if (argc < 4) return fprintf(stderr, "usage: uw sync TILEDIR OUT [--umb none | Y,X | --umb-curve FILE] [--cut-angle RAD] [--iters 8] [--huber 0.25] [--zw 1] [--keep 1 --seed 1] [--tz Z0,Z1] [--i16] [--one-cut]\n"), 2;
    const char *dir = g_dir = argv[2];
    double uy = NAN, ux = NAN, cut = 0, huber = 0.25, zew = 1;
    int iters = 8, noauto = 0, i16 = 0, onecut = 0;
    double keep = 1;   /* --keep P --seed S: a hash-subsampled offset edge set (perturbation runs for uw judge --cmp) */
    unsigned long long seed = 1;
    long long tz0 = LLONG_MIN, tz1 = LLONG_MAX;   /* --tz Z0,Z1: only tiles whose origin z (box voxels) is in [Z0, Z1) */
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--i16")) i16 = 1;
        else if (!strcmp(argv[i], "--one-cut")) onecut = 1;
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
                ru[mr] = i, rv[mr] = j, rs[mr] = (int8_t)s, rd[mr] = huber_offset(dbuf, wbuf, k), rw[mr++] = wfs;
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
        const double r = hypot(T[i].re, T[i].im) / fmax(T[i].sw, 1e-8);
        lk[i] = T[i].sw > 4 && r >= 0.30, nlk += lk[i];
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
       fractional mismatch across the cut p50 0.29 turns, the turn index of a sheet across it anything in -3..2). Two cuts half a
       turn apart (--one-cut: only the first, as before): near cut A the offsets of solve B (cut there is far away), each side moved
       by the whole number of turns that fits A in the overlap quadrants; the seam stays at A, now a clean +-1 turn. */
    for (int pass = umb && !onecut ? 0 : 1; pass < 2; pass++) {   /* pass 0: the cut half a turn on (B), pass 1: the cut (A; its edges kept) */
        double *kk = pass ? k : kb;
        const double cutp = pass ? cut : cut + M_PI;
        me = 0;
        for (int e = 0; e < mr; e++) {
            const int i = ru[e], j = rv[e];
            if (sg[i] * sg[j] != rs[e]) { nfr += pass; continue; }
            if (umb) umb_at(0.5 * (T[i].o[0] + T[j].o[0]) + 0.5 * S, &uy, &ux);
            if (umb && crosses_cut(T[i].o[1] + 0.5 * S, T[i].o[2] + 0.5 * S, T[j].o[1] + 0.5 * S, T[j].o[2] + 0.5 * S, uy, ux, cutp)) { ncut += pass; continue; }
            const double c = sg[i] * rd[e] + (fa[i] - fa[j]);
            double cu = c, wu = rw[e];
            if (lk[i] && lk[j]) {
                const double kn = round(c), fe = fabs(c - kn);
                if (fe < 0.22) cu = kn, wu = rw[e] * fmax(0.25, 1 - 2 * fe), nsnap += pass;
                else wu = 0.2 * rw[e];
            }
            if (zew != 1 && T[i].o[1] == T[j].o[1] && T[i].o[2] == T[j].o[2]) wu *= zew;   /* --zw: edges along z only */
            if (keep < 1) {
                uint64_t h = ((uint64_t)T[i].id * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)T[j].id * 0xC2B2AE3D27D4EB4Full) ^ (seed * 0x165667B19E3779F9ull);
                h ^= h >> 29, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 32;
                if ((double)(h >> 11) / 9007199254740992.0 >= keep) continue;
            }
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
            } else
                for (int i = n - 1; i >= 0; i--) kk[i] -= kk[0];
        }
    }
    double cs[2] = {0, 0};
    int twocut = 0;
    if (umb && !onecut && me) {
        twocut = 1;
        double *ang = malloc(sizeof *ang * (size_t)n), *dv[2], *wv[2];
        int nd[2] = {0, 0};
        for (int q = 0; q < 2; q++) dv[q] = malloc(sizeof *dv[q] * (size_t)n), wv[q] = malloc(sizeof *wv[q] * (size_t)n);
        for (int i = 0; i < n; i++) {
            umb_at(T[i].o[0] + 0.5 * S, &uy, &ux);
            ang[i] = wrap_pi(atan2(T[i].o[1] + 0.5 * S - uy, T[i].o[2] + 0.5 * S - ux) - cut);
            const double aa = fabs(ang[i]);
            if (aa > M_PI / 4 && aa < 3 * M_PI / 4) { const int q = ang[i] > 0; dv[q][nd[q]] = k[i] - kb[i], wv[q][nd[q]++] = T[i].sw + 1e-3; }
        }
        /* the join, per z row of tiles: the two solves' errors differ along z, so one whole-scan shift (the median over every overlap
           tile) can land on the wrong turn for most rows (PHerc0332 whole scan: 74% of overlap tiles off, the turn across the cut 0).
           Per row r: d_q(r) = the Huber offset of k - kb over the row's overlap tiles in quadrant q; the turn across the cut is
           h = +-1 for the whole scan (the rows' majority); c_0(r) = round((d_0 + d_1 - h) / 2), c_1 = c_0 + h. Rows with < 4
           overlap tiles on a side take the nearest row's c_0. */
        int bad[2] = {0, 0};
        int64_t *zr = malloc(sizeof *zr * (size_t)n); int nz = 0;
        for (int i = 0; i < n; i++) {
            int f = 0;
            for (int t = 0; t < nz; t++) if (zr[t] == T[i].o[0]) { f = 1; break; }
            if (!f) zr[nz++] = T[i].o[0];
        }
        for (int x = 1; x < nz; x++) for (int y = x; y > 0 && zr[y - 1] > zr[y]; y--) { const int64_t t = zr[y]; zr[y] = zr[y - 1]; zr[y - 1] = t; }
        double *d0 = malloc(sizeof *d0 * (size_t)nz), *d1 = malloc(sizeof *d1 * (size_t)nz), *rb = malloc(sizeof *rb * (size_t)n), *rwt = malloc(sizeof *rwt * (size_t)n);
        int *ok = calloc((size_t)nz, sizeof *ok), *c0 = calloc((size_t)nz, sizeof *c0), hv = 0;
        for (int r = 0; r < nz; r++) {
            int m[2] = {0, 0};
            for (int q = 0; q < 2; q++) {
                for (int i = 0; i < n; i++) {
                    const double aa = fabs(ang[i]);
                    if (T[i].o[0] == zr[r] && aa > M_PI / 4 && aa < 3 * M_PI / 4 && (ang[i] > 0) == q) rb[m[q]] = k[i] - kb[i], rwt[m[q]++] = T[i].sw + 1e-3;
                }
                (q ? d1 : d0)[r] = m[q] ? huber_offset(rb, rwt, m[q]) : 0;
            }
            ok[r] = m[0] >= 4 && m[1] >= 4;
            if (ok[r]) hv += (d1[r] - d0[r] >= 0) ? 1 : -1;
        }
        const double h = hv >= 0 ? 1 : -1;
        int nok = 0;
        for (int r = 0; r < nz; r++) if (ok[r]) c0[r] = (int)round((d0[r] + d1[r] - h) / 2), nok++;
        for (int r = 0; r < nz; r++)
            if (!ok[r]) {
                int best = -1;
                for (int t = 0; t < nz; t++) if (ok[t] && (best < 0 || llabs(zr[t] - zr[r]) < llabs(zr[best] - zr[r]))) best = t;
                c0[r] = best >= 0 ? c0[best] : (int)round(huber_offset(dv[0], wv[0], nd[0]));
            }
        int nsw = 0, shmin = 1 << 30, shmax = -(1 << 30);
        for (int i = 0; i < n; i++) {
            int r = 0;
            while (zr[r] != T[i].o[0]) r++;
            const double cq[2] = {c0[r], c0[r] + h};
            const double aa = fabs(ang[i]);
            if (aa > M_PI / 4 && aa < 3 * M_PI / 4) bad[ang[i] > 0] += fabs(k[i] - kb[i] - cq[ang[i] > 0]) > 0.25;
            if (fabs(ang[i]) < M_PI / 2) k[i] = kb[i] + cq[ang[i] > 0], nsw++;
            if (c0[r] < shmin) shmin = c0[r];
            if (c0[r] > shmax) shmax = c0[r];
        }
        cs[0] = 0, cs[1] = h;   /* (the straddling tiles add only the difference: the turn across the cut) */
        printf("uw sync: two cuts, joined per z row (%d rows, %d with overlap on both sides): %d tiles near the cut take the half-turn solve; "
               "the turn across the cut %+.0f (rows' vote %+d); row shifts %+d..%+d; overlap tiles off by > 0.25 turn %d of %d / %d of %d\n",
               nz, nok, nsw, h, hv, shmin, shmax, bad[0], nd[0], bad[1], nd[1]);
        free(zr), free(d0), free(d1), free(rb), free(rwt), free(ok), free(c0);
        free(ang), free(dv[0]), free(dv[1]), free(wv[0]), free(wv[1]);
    }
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
    uint8_t *fgm = malloc((size_t)(BZ * PL));
    int16_t *q16 = i16 ? malloc(sizeof *q16 * (size_t)(BZ * PL)) : nullptr;
    float *tp3 = taper3(H, (int)fmax(1, ov / 2));
    FILE *of = uw_open(argv[3], 1);
    if (!of) return fprintf(stderr, "uw sync: cannot write %s\n", argv[3]), 1;
    size_t nv = 0;
    for (int64_t z0 = 0; z0 < on[0]; z0 += BZ) {
        const int64_t z1 = z0 + BZ < on[0] ? z0 + BZ : on[0];
        memset(num, 0, sizeof *num * (size_t)(BZ * PL)), memset(den, 0, sizeof *den * (size_t)(BZ * PL)), memset(fgm, 0, (size_t)(BZ * PL));
        for (int i = 0; i < n; i++) {
            const int64_t po[3] = {T[i].o[0] / 2, T[i].o[1] / 2, T[i].o[2] / 2};
            if (po[0] >= z1 || po[0] + H <= z0) continue;
            if (tile_load(&T[i], 0)) return 1;
            const double off = k[i] + fa[i] + cg;
            int bm = 0;   /* the tile straddles the cut: voxels on the other side than its centre get no weight */
            const double cy = po[1] + 0.5 * H, cx = po[2] + 0.5 * H;
            double uy2 = 0, ux2 = 0;
            if (umb) {
                umb_at(T[i].o[0] + 0.5 * S, &uy, &ux), uy2 = uy / 2, ux2 = ux / 2;
                for (int c = 0; c < 4 && !bm; c++) bm = crosses_cut(cy, cx, po[1] + (c & 1 ? H : 0), po[2] + (c & 2 ? H : 0), uy2, ux2, cut);
            }
            const double ac = umb ? wrap_pi(atan2(cy - uy2, cx - ux2) - cut) : 0;
            for (int64_t a = (z0 > po[0] ? z0 - po[0] : 0); a < H && po[0] + a < z1; a++)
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
                        const float w = tp3[v] + 1e-4f;
                        num[o] += w * (float)(sg[i] * T[i].phi[v] + offv), den[o] += w, fgm[o] |= T[i].fg[v];
                    }
            tile_free(&T[i]);
        }
        const int64_t NB = (z1 - z0) * PL;
        for (int64_t o = 0; o < NB; o++) {
            const int ok = fgm[o] && den[o] > 0;
            num[o] = ok ? num[o] / den[o] : NAN, nv += ok;
            if (i16) q16[o] = ok ? (int16_t)lrintf(fminf(fmaxf(num[o] * 128, -32767), 32767)) : INT16_MIN;
        }
        if (i16 ? fwrite(q16, sizeof *q16, (size_t)NB, of) != (size_t)NB : fwrite(num, sizeof *num, (size_t)NB, of) != (size_t)NB)
            return fprintf(stderr, "uw sync: cannot write %s\n", argv[3]), 1;
    }
    if (uw_close(of, argv[3])) return fprintf(stderr, "uw sync: cannot write %s\n", argv[3]), 1;
    printf("uw sync: phase %lld x %lld x %lld (half resolution of the box, %s), %.4f with CT -> %s\n", (long long)on[0], (long long)on[1], (long long)on[2],
           i16 ? "int16 x128" : "f32", (double)nv / (double)(on[0] * PL), argv[3]);
    return 0;
}
