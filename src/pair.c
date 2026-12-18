/* Registered pairs: a ~9 um region of the fixed scan, and from the registered high-resolution (moving) scan the teacher's ink over the
   whole region (one teacher pass, shared by every crop of it) and the CT and ink on a fine grid over K sub-windows (published ufsm-reg
   transforms, forrest/volcomp/SCROLL/transforms/MOVING_to_FIXED).

   mega pair TDIR FIXED_ZARR MOVING_ZARR CZ CY CX R OUTDIR --teacher CKPT [--sub FS] [--fine F] [--nsub K]
     (--teacher none: CT only, on the CPU: no ink9 / subNN_ink2, sub-windows the K most papyrus; sr4's real pairs, tools/sr4pairs.py)
     TDIR: a transform directory (transform.json, field.json, field.f32); FIXED_ZARR / MOVING_ZARR: level-0 u8 arrays of its fixed
     and moving scans (local copies holding at least the chunks the region needs). The region is R^3 centred at (CZ, CY, CX) (fixed
     level-0 voxels). Writes to OUTDIR (volumes zstd-compressed u8, C order z y x):
       ct9.u8.zst        [R]^3 the fixed scan's region (the net's input; public, so instances fetch it from S3 instead)
       ink9.u8.zst       [R]^3 the teacher's ink probability x 255, averaged over 2^3 points of each fixed voxel
       subNN_ct2.u8.zst  [FS F]^3 the moving scan's CT on the fixed grid refined F times (default 4: ~2.3 um) over sub-window NN
                         (FS^3 fixed voxels, default 64): the super-resolution target
       subNN_ink2.u8.zst [FS F]^3 the teacher's ink probability x 255 on the same fine grid
       boxes.txt         the fixed and moving boxes read, for build/reserved (SCROLL SCAN Z0 Y0 X0 Z1 Y1 X1)
       pair.json         the parameters, the sub-windows' fixed origins (z y x, region-relative) and timings
     Sub-windows (default K 8, on an FS grid, not overlapping): half the most inked, half the most papyrus of the rest. */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/stat.h>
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
int wfile(const char *dir, const char *name, const void *b, size_t n)
{
    char p[1024];
    mkdir(dir, 0777);   /* (the directory made if missing: mega infer OUTDIR without a mkdir first; one level) */
    snprintf(p, sizeof p, "%s/%s", dir, name);
    const size_t L = strlen(name);
    void *z = nullptr;
    if (L > 4 && !strcmp(name + L - 4, ".zst")) {
        const size_t cap = ZSTD_compressBound(n);
        z = malloc(cap);
        ZSTD_CCtx *c = ZSTD_createCCtx();
        /* (level 19 only for small arrays; anything over 16 MB at level 3 on 16 threads: level 19 kept the CPU busy for 20+ min on a
           fragment's ~4.7 GB prediction, and 12-21 s on a 35 MB p4h box's, while the GPU waited) */
        ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, n > (size_t)16 << 20 ? 3 : 19);
        ZSTD_CCtx_setParameter(c, ZSTD_c_nbWorkers, 16);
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

/* a parallel for over [0, n): fn(ctx, i) on every core */
typedef struct { void (*fn)(void *, int64_t); void *ctx; int64_t n, *next; pthread_mutex_t *mu; } pjob;
static void *pwork(void *a)
{
    pjob *j = a;
    for (;;) {
        pthread_mutex_lock(j->mu);
        const int64_t i = (*j->next)++;
        pthread_mutex_unlock(j->mu);
        if (i >= j->n) return nullptr;
        j->fn(j->ctx, i);
    }
}
static void pfor(int64_t n, void (*fn)(void *, int64_t), void *ctx)
{
    enum { NT = 32 };
    pthread_t th[NT];
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    int64_t next = 0;
    pjob j = {fn, ctx, n, &next, &mu};
    for (int i = 0; i < NT; i++) pthread_create(&th[i], nullptr, pwork, &j);
    for (int i = 0; i < NT; i++) pthread_join(th[i], nullptr);
}

typedef struct {
    const xform *t;
    const float *tp, *mct;
    int64_t to[3], tn[3], mo[3], mn[3];
    int64_t o[3], S, F;          /* fixed origin (z y x) and size of the grid sampled, its refinement */
    uint8_t *ink, *ct;
} samp;
/* ink9: z slice i of the region, 2^3 points a fixed voxel */
static void s_ink9(void *c, int64_t z)
{
    const samp *q = c;
    for (int64_t y = 0; y < q->S; y++)
        for (int64_t x = 0; x < q->S; x++) {
            double s = 0;
            for (int k = 0; k < 8; k++) {
                const double p[3] = {(double)(q->o[2] + x) + (k & 1 ? 0.25 : -0.25), (double)(q->o[1] + y) + (k >> 1 & 1 ? 0.25 : -0.25),
                                     (double)(q->o[0] + z) + (k >> 2 & 1 ? 0.25 : -0.25)};
                double m[3];
                f2m(q->t, p, m);
                s += sig(tri(q->tp, q->to, q->tn, m));
            }
            q->ink[(z * q->S + y) * q->S + x] = q8(s / 8);
        }
}
/* the fine grid: fixed voxel centres at integers, fine point a of voxel v at v - 1/2 + (a + 1/2) / F */
static void s_fine(void *c, int64_t z)
{
    const samp *q = c;
    const int64_t N = q->S * q->F;
    const double F = (double)q->F;
    for (int64_t y = 0; y < N; y++)
        for (int64_t x = 0; x < N; x++) {
            const double p[3] = {(double)q->o[2] - 0.5 + ((double)x + 0.5) / F, (double)q->o[1] - 0.5 + ((double)y + 0.5) / F,
                                 (double)q->o[0] - 0.5 + ((double)z + 0.5) / F};
            double m[3];
            f2m(q->t, p, m);
            const double v = tri(q->mct, q->mo, q->mn, m);
            q->ct[(z * N + y) * N + x] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : lround(v));
            if (q->tp) q->ink[(z * N + y) * N + x] = q8(sig(tri(q->tp, q->to, q->tn, m)));
        }
}

int cmd_pair(int argc, char **argv)
{
    if (argc < 10) return fprintf(stderr, "usage: mega pair TDIR FIXED_ZARR MOVING_ZARR CZ CY CX R OUTDIR --teacher CKPT [--sub FS] [--fine F] [--nsub K]\n"), 2;
    const char *tdir = argv[2], *out = argv[9], *ckpt = nullptr;
    const int64_t c[3] = {atoll(argv[5]), atoll(argv[6]), atoll(argv[7])}, S = atoll(argv[8]);
    int64_t FS = 64, F = 4, T = 256, K = 8;
    for (int i = 10; i < argc; i++) {
        if (!strcmp(argv[i], "--teacher") && i + 1 < argc) ckpt = argv[++i];
        else if (!strcmp(argv[i], "--sub") && i + 1 < argc) FS = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--fine") && i + 1 < argc) F = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--nsub") && i + 1 < argc) K = atoll(argv[++i]);
        else return fprintf(stderr, "mega pair: unknown %s\n", argv[i]), 2;
    }
    if (!ckpt) return fprintf(stderr, "mega pair: --teacher CKPT is required (none: CT only)\n"), 2;
    const int noteach = !strcmp(ckpt, "none");   /* (sr4's pairs: no teacher pass, no GPU; ink9 / ink2 not written, sub-windows the most papyrus) */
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
    status_open("pair", nullptr);
    status_line("start", "\"cfg\": {\"scroll\": \"%s\", \"centre_zyx\": [%lld, %lld, %lld], \"R\": %lld}", scroll, (long long)c[0], (long long)c[1],
                (long long)c[2], (long long)S);
    const double t0 = now();
    const int64_t fo[3] = {c[0] - S / 2, c[1] - S / 2, c[2] - S / 2}, S3 = S * S * S;
    uint8_t *ct9 = malloc((size_t)S3), *i9 = malloc((size_t)S3);
    if (nt_arr_read(fa, (int64_t[]){fo[0], fo[1], fo[2], S, S, S}, NT_D_U8, ct9)) return fprintf(stderr, "mega: %s\n", nt_data_error()), 1;
    if (wfile(out, "ct9.u8.zst", ct9, (size_t)S3)) return 1;
    /* the teacher, once, over the moving image of the whole region */
    samp q = {.t = &t, .F = F};
    mbox(&t, (double[]){(double)fo[0] - 1, (double)fo[1] - 1, (double)fo[2] - 1}, (double)S + 2, 4, q.to, q.tn);
    for (int k = 0; k < 3; k++)
        if (q.tn[k] < T) q.to[k] -= (T - q.tn[k]) / 2, q.tn[k] = T;
    float *tp = noteach ? nullptr : malloc(sizeof *tp * (size_t)(q.tn[0] * q.tn[1] * q.tn[2]));
    const double t1 = now();
    const int64_t nw = noteach ? 0 : teacher_region(ckpt, ma, q.to, q.tn, T, 0.5, tp);
    if (nw < 0) return 1;
    const double tt = now() - t1;
    q.tp = tp;
    memcpy(q.o, fo, sizeof q.o), q.S = S, q.ink = i9;
    if (noteach) memset(i9, 0, (size_t)S3);
    else {
        pfor(S, s_ink9, &q);
        if (wfile(out, "ink9.u8.zst", i9, (size_t)S3)) return 1;
    }
    /* sub-windows on an FS grid: score ink (voxels > 0.5) and papyrus (CT over the region's median) */
    const int64_t G = S / FS, G3 = G * G * G;
    int64_t *ink = calloc((size_t)G3, sizeof *ink), *pap = calloc((size_t)G3, sizeof *pap), hist[256] = {0}, med = 0, acc = 0;
    for (int64_t i = 0; i < S3; i++) hist[ct9[i]]++;
    for (int64_t nz = S3 - hist[0]; med < 255 && (acc += med ? hist[med] : 0) < nz / 2; med++) {}
    for (int64_t z = 0; z < G * FS; z++)
        for (int64_t y = 0; y < G * FS; y++)
            for (int64_t x = 0; x < G * FS; x++) {
                const int64_t g = ((z / FS) * G + y / FS) * G + x / FS, v = (z * S + y) * S + x;
                ink[g] += i9[v] > 127, pap[g] += ct9[v] > med;
            }
    int64_t *pick = malloc(sizeof *pick * (size_t)K), np = 0;
    char *used = calloc((size_t)G3, 1);
    for (int pass = 0; pass < 2; pass++)
        for (; np < (pass ? K : K / 2) && np < G3; np++) {
            int64_t b = -1;
            for (int64_t g = 0; g < G3; g++)
                if (!used[g] && (b < 0 || (pass ? pap[g] > pap[b] : ink[g] > ink[b]))) b = g;
            if (b < 0 || (!pass && !ink[b])) break;
            used[b] = 1, pick[np] = b;
        }
    const int64_t NF = FS * F, NF3 = NF * NF * NF;
    uint8_t *ct2 = malloc((size_t)NF3), *ink2 = malloc((size_t)NF3);
    char js[8192];
    int jn = 0;
    for (int64_t k = 0; k < np; k++) {
        const int64_t g = pick[k], so[3] = {fo[0] + g / (G * G) * FS, fo[1] + g / G % G * FS, fo[2] + g % G * FS};
        mbox(&t, (double[]){(double)so[0] - 1, (double)so[1] - 1, (double)so[2] - 1}, (double)FS + 2, 4, q.mo, q.mn);
        float *mct = malloc(sizeof *mct * (size_t)(q.mn[0] * q.mn[1] * q.mn[2]));
        if (nt_arr_read(ma, (int64_t[]){q.mo[0], q.mo[1], q.mo[2], q.mn[0], q.mn[1], q.mn[2]}, NT_D_F32, mct))
            return fprintf(stderr, "mega: %s\n", nt_data_error()), 1;
        q.mct = mct, memcpy(q.o, so, sizeof q.o), q.S = FS, q.ink = ink2, q.ct = ct2;
        pfor(NF, s_fine, &q);
        char n1[64], n2[64];
        snprintf(n1, sizeof n1, "sub%02lld_ct2.u8.zst", (long long)k), snprintf(n2, sizeof n2, "sub%02lld_ink2.u8.zst", (long long)k);
        if (wfile(out, n1, ct2, (size_t)NF3) || (!noteach && wfile(out, n2, ink2, (size_t)NF3))) return 1;
        jn += snprintf(js + jn, sizeof js - (size_t)jn, "%s[%lld, %lld, %lld]", k ? ", " : "", (long long)(so[0] - fo[0]), (long long)(so[1] - fo[1]),
                       (long long)(so[2] - fo[2]));
        free(mct);
    }
    int64_t ni = 0;
    for (int64_t i = 0; i < S3; i++) ni += i9[i] > 127;
    char b[16384];
    int n = snprintf(b, sizeof b, "%s %s %lld %lld %lld %lld %lld %lld\n%s %s %lld %lld %lld %lld %lld %lld\n", scroll, fscan, (long long)fo[0],
                     (long long)fo[1], (long long)fo[2], (long long)(fo[0] + S), (long long)(fo[1] + S), (long long)(fo[2] + S), scroll, mscan,
                     (long long)q.to[0], (long long)q.to[1], (long long)q.to[2], (long long)(q.to[0] + q.tn[0]), (long long)(q.to[1] + q.tn[1]),
                     (long long)(q.to[2] + q.tn[2]));
    if (wfile(out, "boxes.txt", b, (size_t)n)) return 1;
    n = snprintf(b, sizeof b,
                 "{\"scroll\": \"%s\", \"fixed\": \"%s\", \"moving\": \"%s\", \"centre_zyx\": [%lld, %lld, %lld], \"R\": %lld, \"sub\": %lld, \"fine\": %lld,\n"
                 " \"subs_zyx\": [%s],\n \"ink9_fraction\": %.4f, \"teacher\": \"%s\", \"teacher_windows\": %lld, \"teacher_s\": %.1f, \"total_s\": %.1f}\n",
                 scroll, fscan, mscan, (long long)c[0], (long long)c[1], (long long)c[2], (long long)S, (long long)FS, (long long)F, js,
                 (double)ni / (double)S3, ckpt, (long long)nw, tt, now() - t0);
    if (wfile(out, "pair.json", b, (size_t)n)) return 1;
    status_line("end", "\"gpu_s\": %.1f, \"msg\": \"ink %.2f%%, %lld sub-windows, %lld teacher windows, %.1f s\"", tt, 100.0 * (double)ni / (double)S3, (long long)np,
                (long long)nw, now() - t0);
    printf("mega pair: %s %s -> %s at (%lld, %lld, %lld): %lld^3, ink %.2f%%, %lld sub-windows; teacher %lld windows %.1f s, %.1f s in all\n", scroll, mscan,
           fscan, (long long)c[0], (long long)c[1], (long long)c[2], (long long)S, 100.0 * (double)ni / (double)S3, (long long)np, (long long)nw, tt, now() - t0);
    free(tp), free(ct9), free(i9), free(ct2), free(ink2), free(ink), free(pap), free(pick), free(used), free(t.D);
    nt_arr_close(fa), nt_arr_close(ma);
    return 0;
}
