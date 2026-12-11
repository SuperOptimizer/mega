/* Registered pairs: a ~9 um crop of the fixed scan, and from the registered high-resolution (moving) scan its CT and the teacher's
   ink resampled onto the fixed grid (published ufsm-reg transforms, forrest/volcomp/SCROLL/transforms/MOVING_to_FIXED).

   mega pair TDIR FIXED_ZARR MOVING_ZARR CZ CY CX S OUTDIR [--teacher CKPT] [--sub FS] [--fine F] [--no-ink9]
     TDIR: a transform directory (transform.json, field.json, field.f32); FIXED_ZARR / MOVING_ZARR: level-0 u8 arrays of its fixed
     and moving scans (local copies holding at least the chunks the crop needs). The fixed crop is S^3 centred at (CZ, CY, CX)
     (fixed level-0 voxels). Writes to OUTDIR (volumes zstd-compressed u8, C order z y x):
       ct9.u8.zst  [S]^3 the fixed scan's crop (the net's input)
       ct2.u8.zst  [FS F]^3 the moving scan's CT on the fixed grid refined F times (default 4: ~2.3 um), over the central FS^3
                   (default 64) of the crop: the super-resolution target
       ink2.u8.zst [FS F]^3 the teacher's ink probability x 255 on the same fine grid (with --teacher)
       ink9.u8.zst [S]^3 the teacher's ink probability x 255 averaged over 2^3 points of each fixed voxel (with --teacher; not with
                   --no-ink9, which runs the teacher on the sub-window's moving region only)
       boxes.txt   the fixed and moving boxes read, for build/reserved (SCROLL SCAN Z0 Y0 X0 Z1 Y1 X1)
       pair.json   the parameters and timings */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
#include "mega.h"

typedef struct {
    double A[3][4], Ai[3][4];   /* moving -> fixed (x, y, z), and its inverse */
    float *D;                   /* [nz][ny][nx][3] (dx, dy, dz) on the fixed grid */
    int64_t nz, ny, nx;
    double org[3], sp;          /* node (k, j, i) at fixed (x, y, z) = org + sp (i, j, k) */
} xform;

static char *slurp(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1);
    b[fread(b, 1, (size_t)n, f)] = 0;
    fclose(f);
    return b;
}
/* the numbers of the JSON value after "key": (nested arrays flattened), at most n; returns the count */
static int jnums(const char *s, const char *key, double *v, int n)
{
    char k[64];
    snprintf(k, sizeof k, "\"%s\"", key);
    const char *p = strstr(s, k);
    if (!p) return 0;
    p = strchr(p + strlen(k), ':') + 1;
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
    if (*p != '[') return (v[0] = strtod(p, nullptr)), 1;
    int depth = 0, c = 0;
    for (; *p; p++) {
        if (*p == '[') depth++;
        else if (*p == ']') { if (!--depth) break; }
        else if ((*p == '-' || (*p >= '0' && *p <= '9')) && c < n) {
            char *e;
            v[c++] = strtod(p, &e);
            p = e - 1;
        }
    }
    return c;
}
static void inv34(const double A[3][4], double B[3][4])
{
    const double a = A[0][0], b = A[0][1], c = A[0][2], d = A[1][0], e = A[1][1], f = A[1][2], g = A[2][0], h = A[2][1], i = A[2][2];
    const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    const double M[3][3] = {{(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det},
                            {(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det},
                            {(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det}};
    for (int r = 0; r < 3; r++) {
        for (int k = 0; k < 3; k++) B[r][k] = M[r][k];
        B[r][3] = -(M[r][0] * A[0][3] + M[r][1] * A[1][3] + M[r][2] * A[2][3]);
    }
}
static int xform_load(xform *t, const char *dir)
{
    char p[1024];
    snprintf(p, sizeof p, "%s/transform.json", dir);
    char *s = slurp(p);
    double v[16];
    if (!s || jnums(s, "transformation_matrix", v, 16) != 12) return fprintf(stderr, "mega: %s: no transformation_matrix\n", p), -1;
    for (int r = 0; r < 3; r++)
        for (int k = 0; k < 4; k++) t->A[r][k] = v[4 * r + k];
    inv34(t->A, t->Ai);
    free(s);
    snprintf(p, sizeof p, "%s/field.json", dir);
    if (!(s = slurp(p)) || jnums(s, "shape", v, 4) != 4 || jnums(s, "origin_xyz", t->org, 3) != 3 || jnums(s, "spacing", &t->sp, 1) != 1)
        return fprintf(stderr, "mega: %s: no shape / origin_xyz / spacing\n", p), -1;
    t->nz = (int64_t)v[0], t->ny = (int64_t)v[1], t->nx = (int64_t)v[2];
    free(s);
    snprintf(p, sizeof p, "%s/field.f32", dir);
    const int64_t n = t->nz * t->ny * t->nx * 3;
    FILE *f = fopen(p, "rb");
    t->D = malloc(sizeof *t->D * (size_t)n);
    if (!f || (int64_t)fread(t->D, sizeof *t->D, (size_t)n, f) != n) return fprintf(stderr, "mega: %s: short\n", p), -1;
    fclose(f);
    return 0;
}
/* fixed level-0 (x, y, z) -> moving level-0 (x, y, z): m = T^-1 (p + D(p)), D trilinear between nodes, clamped at the edges */
static void f2m(const xform *t, const double p[3], double m[3])
{
    double g[3], d[3] = {0, 0, 0};
    const int64_t n[3] = {t->nx, t->ny, t->nz};
    int64_t i0[3];
    double fr[3];
    for (int k = 0; k < 3; k++) {
        g[k] = (p[k] - t->org[k]) / t->sp;
        g[k] = g[k] < 0 ? 0 : g[k] > (double)(n[k] - 1) ? (double)(n[k] - 1) : g[k];
        i0[k] = (int64_t)floor(g[k]);
        if (i0[k] >= n[k] - 1) i0[k] = n[k] > 1 ? n[k] - 2 : 0;
        fr[k] = n[k] > 1 ? g[k] - (double)i0[k] : 0;
    }
    for (int c = 0; c < 8; c++) {
        const int64_t ix = i0[0] + (c & 1), iy = i0[1] + (c >> 1 & 1), iz = i0[2] + (c >> 2 & 1);
        const double w = (c & 1 ? fr[0] : 1 - fr[0]) * (c >> 1 & 1 ? fr[1] : 1 - fr[1]) * (c >> 2 & 1 ? fr[2] : 1 - fr[2]);
        const float *q = t->D + ((iz * t->ny + iy) * t->nx + ix) * 3;
        for (int k = 0; k < 3; k++) d[k] += w * q[k];
    }
    const double q[3] = {p[0] + d[0], p[1] + d[1], p[2] + d[2]};
    for (int r = 0; r < 3; r++) m[r] = t->Ai[r][0] * q[0] + t->Ai[r][1] * q[1] + t->Ai[r][2] * q[2] + t->Ai[r][3];
}

/* trilinear sample of a [n0][n1][n2] float volume whose voxel (0, 0, 0) is at level-0 (z, y, x) = o, at level-0 (x, y, z) m */
static double tri(const float *v, const int64_t o[3], const int64_t n[3], const double m[3])
{
    const double z = m[2] - (double)o[0], y = m[1] - (double)o[1], x = m[0] - (double)o[2];
    const int64_t z0 = (int64_t)floor(z), y0 = (int64_t)floor(y), x0 = (int64_t)floor(x);
    const double fz = z - (double)z0, fy = y - (double)y0, fx = x - (double)x0;
    double s = 0;
    for (int c = 0; c < 8; c++) {
        int64_t zz = z0 + (c >> 2 & 1), yy = y0 + (c >> 1 & 1), xx = x0 + (c & 1);
        zz = zz < 0 ? 0 : zz >= n[0] ? n[0] - 1 : zz, yy = yy < 0 ? 0 : yy >= n[1] ? n[1] - 1 : yy, xx = xx < 0 ? 0 : xx >= n[2] ? n[2] - 1 : xx;
        const double w = (c >> 2 & 1 ? fz : 1 - fz) * (c >> 1 & 1 ? fy : 1 - fy) * (c & 1 ? fx : 1 - fx);
        s += w * v[(zz * n[1] + yy) * n[2] + xx];
    }
    return s;
}

/* the moving box (z y x origin, sizes) holding the images of the fixed box o + [0, s)^3, grown by `pad` moving voxels */
static void mbox(const xform *t, const double o[3], double s, int64_t pad, int64_t mo[3], int64_t mn[3])
{
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    for (int c = 0; c < 8; c++)
        for (int e = 0; e < 3; e++) {   /* corners and edge midpoints (the field bends the box) */
            const double p[3] = {o[2] + (c & 1 ? s : e * s / 2), o[1] + (c >> 1 & 1 ? s : e * s / 2), o[0] + (c >> 2 & 1 ? s : e * s / 2)};
            double m[3];
            f2m(t, p, m);
            for (int k = 0; k < 3; k++) lo[k] = m[k] < lo[k] ? m[k] : lo[k], hi[k] = m[k] > hi[k] ? m[k] : hi[k];
        }
    for (int k = 0; k < 3; k++) {   /* (x y z -> z y x) */
        mo[2 - k] = (int64_t)floor(lo[k]) - pad;
        mn[2 - k] = (int64_t)ceil(hi[k]) + pad + 1 - mo[2 - k];
    }
}

/* writes DIR/NAME; a NAME ending .zst is zstd-compressed (level 19: pairs are written once and fetched by every instance) */
static int wfile(const char *dir, const char *name, const void *b, size_t n)
{
    char p[1024];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    const size_t L = strlen(name);
    void *z = nullptr;
    if (L > 4 && !strcmp(name + L - 4, ".zst")) {
        const size_t cap = ZSTD_compressBound(n);
        z = malloc(cap);
        ZSTD_CCtx *c = ZSTD_createCCtx();
        ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, 19);
        ZSTD_CCtx_setParameter(c, ZSTD_c_nbWorkers, 8);
        const size_t r = ZSTD_compress2(c, z, cap, b, n);
        ZSTD_freeCCtx(c);
        if (ZSTD_isError(r)) return fprintf(stderr, "mega: zstd %s: %s\n", p, ZSTD_getErrorName(r)), free(z), -1;
        b = z, n = r;
    }
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(b, 1, n, f) != n) return fprintf(stderr, "mega: cannot write %s\n", p), free(z), -1;
    free(z);
    return fclose(f);
}
static uint8_t q8(double p) { return (uint8_t)(p <= 0 ? 0 : p >= 1 ? 255 : lround(255 * p)); }
static double sig(double x) { return 1 / (1 + exp(-x)); }

int cmd_pair(int argc, char **argv)
{
    if (argc < 10) return fprintf(stderr, "usage: mega pair TDIR FIXED_ZARR MOVING_ZARR CZ CY CX S OUTDIR [--teacher CKPT] [--sub FS] [--fine F] [--no-ink9]\n"), 2;
    const char *tdir = argv[2], *out = argv[9], *ckpt = nullptr;
    const int64_t c[3] = {atoll(argv[5]), atoll(argv[6]), atoll(argv[7])}, S = atoll(argv[8]);
    int64_t FS = 64, F = 4, T = 256;
    int ink9 = 1;
    for (int i = 10; i < argc; i++) {
        if (!strcmp(argv[i], "--teacher") && i + 1 < argc) ckpt = argv[++i];
        else if (!strcmp(argv[i], "--sub") && i + 1 < argc) FS = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--fine") && i + 1 < argc) F = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--no-ink9")) ink9 = 0;
        else return fprintf(stderr, "mega pair: unknown %s\n", argv[i]), 2;
    }
    xform t;
    if (xform_load(&t, tdir)) return 1;
    nt_arr *fa = nt_arr_open(argv[3]), *ma = nt_arr_open(argv[4]);
    if (!fa || !ma) return fprintf(stderr, "mega: %s\n", nt_data_error()), 1;
    char scroll[128] = "?", fscan[64] = "?", mscan[64] = "?";
    {   /* .../SCROLL/transforms/MOVING_to_FIXED */
        char d[1024];
        snprintf(d, sizeof d, "%s", tdir);
        size_t L = strlen(d);
        while (L && d[L - 1] == '/') d[--L] = 0;
        char *b = strrchr(d, '/');
        if (b && sscanf(b + 1, "%63[0-9]_to_%63[0-9]", mscan, fscan) == 2) {
            *b = 0;
            char *tr = strrchr(d, '/');
            if (tr) { *tr = 0; char *sc = strrchr(d, '/'); snprintf(scroll, sizeof scroll, "%s", sc ? sc + 1 : d); }
        }
    }
    const double t0 = now();
    /* the fixed crop */
    const int64_t fo[3] = {c[0] - S / 2, c[1] - S / 2, c[2] - S / 2}, S3 = S * S * S;
    uint8_t *ct9 = malloc((size_t)S3);
    if (nt_arr_read(fa, (int64_t[]){fo[0], fo[1], fo[2], S, S, S}, NT_D_U8, ct9)) return fprintf(stderr, "mega: %s\n", nt_data_error()), 1;
    if (wfile(out, "ct9.u8.zst", ct9, (size_t)S3)) return 1;
    /* the sub-window's fine grid: fixed voxel centres at integers, fine point (a) of voxel v at v - 1/2 + (a + 1/2) / F */
    const int64_t so[3] = {c[0] - FS / 2, c[1] - FS / 2, c[2] - FS / 2}, NF = FS * F, NF3 = NF * NF * NF;
    const double scale = sqrt(fabs(t.Ai[0][0] * t.Ai[1][1] - t.Ai[0][1] * t.Ai[1][0]));   /* moving voxels per fixed voxel, ~ */
    int64_t mo[3], mn[3];
    mbox(&t, (double[]){(double)so[0] - 1, (double)so[1] - 1, (double)so[2] - 1}, (double)FS + 2, 4, mo, mn);
    int64_t m3 = mn[0] * mn[1] * mn[2];
    float *mct = malloc(sizeof *mct * (size_t)m3);
    if (nt_arr_read(ma, (int64_t[]){mo[0], mo[1], mo[2], mn[0], mn[1], mn[2]}, NT_D_F32, mct)) return fprintf(stderr, "mega: %s\n", nt_data_error()), 1;
    uint8_t *ct2 = malloc((size_t)NF3), *ink2 = malloc((size_t)NF3);
    /* the teacher over a moving region: the sub-window's, or (ink9) the whole crop's */
    int64_t to[3], tn[3], nw = 0;
    float *tp = nullptr;
    double tt = 0;
    if (ckpt) {
        if (ink9) mbox(&t, (double[]){(double)fo[0] - 1, (double)fo[1] - 1, (double)fo[2] - 1}, (double)S + 2, 4, to, tn);
        else memcpy(to, mo, sizeof to), memcpy(tn, mn, sizeof tn);
        for (int k = 0; k < 3; k++)   /* at least a window, grown symmetrically */
            if (tn[k] < T) to[k] -= (T - tn[k]) / 2, tn[k] = T;
        tp = malloc(sizeof *tp * (size_t)(tn[0] * tn[1] * tn[2]));
        const double t1 = now();
        if ((nw = teacher_region(ckpt, ma, to, tn, T, 0.5, tp)) < 0) return 1;
        tt = now() - t1;
    }
    for (int64_t z = 0; z < NF; z++)
        for (int64_t y = 0; y < NF; y++)
            for (int64_t x = 0; x < NF; x++) {
                const double p[3] = {(double)so[2] - 0.5 + ((double)x + 0.5) / (double)F, (double)so[1] - 0.5 + ((double)y + 0.5) / (double)F,
                                     (double)so[0] - 0.5 + ((double)z + 0.5) / (double)F};
                double m[3];
                f2m(&t, p, m);
                const double v = tri(mct, mo, mn, m);
                ct2[(z * NF + y) * NF + x] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : lround(v));
                if (tp) ink2[(z * NF + y) * NF + x] = q8(sig(tri(tp, to, tn, m)));
            }
    if (wfile(out, "ct2.u8.zst", ct2, (size_t)NF3) || (tp && wfile(out, "ink2.u8.zst", ink2, (size_t)NF3))) return 1;
    if (tp && ink9) {
        uint8_t *i9 = malloc((size_t)S3);
        for (int64_t z = 0; z < S; z++)
            for (int64_t y = 0; y < S; y++)
                for (int64_t x = 0; x < S; x++) {
                    double s = 0;
                    for (int q = 0; q < 8; q++) {
                        const double p[3] = {(double)(fo[2] + x) + (q & 1 ? 0.25 : -0.25), (double)(fo[1] + y) + (q >> 1 & 1 ? 0.25 : -0.25),
                                             (double)(fo[0] + z) + (q >> 2 & 1 ? 0.25 : -0.25)};
                        double m[3];
                        f2m(&t, p, m);
                        s += sig(tri(tp, to, tn, m));
                    }
                    i9[(z * S + y) * S + x] = q8(s / 8);
                }
        if (wfile(out, "ink9.u8.zst", i9, (size_t)S3)) return 1;
        free(i9);
    }
    char b[2048];
    int n = snprintf(b, sizeof b, "%s %s %lld %lld %lld %lld %lld %lld\n%s %s %lld %lld %lld %lld %lld %lld\n", scroll, fscan, (long long)fo[0],
                     (long long)fo[1], (long long)fo[2], (long long)(fo[0] + S), (long long)(fo[1] + S), (long long)(fo[2] + S), scroll, mscan,
                     (long long)(tp ? to[0] : mo[0]), (long long)(tp ? to[1] : mo[1]), (long long)(tp ? to[2] : mo[2]),
                     (long long)((tp ? to[0] : mo[0]) + (tp ? tn[0] : mn[0])), (long long)((tp ? to[1] : mo[1]) + (tp ? tn[1] : mn[1])),
                     (long long)((tp ? to[2] : mo[2]) + (tp ? tn[2] : mn[2])));
    if (wfile(out, "boxes.txt", b, (size_t)n)) return 1;
    n = snprintf(b, sizeof b,
                 "{\"scroll\": \"%s\", \"fixed\": \"%s\", \"moving\": \"%s\", \"centre_zyx\": [%lld, %lld, %lld], \"S\": %lld, \"sub\": %lld, \"fine\": %lld,\n"
                 " \"moving_per_fixed\": %.4f, \"teacher\": \"%s\", \"teacher_windows\": %lld, \"teacher_s\": %.1f, \"total_s\": %.1f}\n",
                 scroll, fscan, mscan, (long long)c[0], (long long)c[1], (long long)c[2], (long long)S, (long long)FS, (long long)F, 1 / scale,
                 ckpt ? ckpt : "", (long long)nw, tt, now() - t0);
    if (wfile(out, "pair.json", b, (size_t)n)) return 1;
    printf("mega pair: %s %s -> %s at (%lld, %lld, %lld): %lld^3 + fine %lld^3, teacher %lld windows %.1f s, %.1f s in all\n", scroll, mscan, fscan,
           (long long)c[0], (long long)c[1], (long long)c[2], (long long)S, (long long)NF, (long long)nw, tt, now() - t0);
    return 0;
}
