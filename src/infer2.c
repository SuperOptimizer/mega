/* mega infer2: the prize-legal G4 pipeline - 9.362 um CT -> sr4 (nwc scrollsr's 4x net, ported here) -> mega2 -> ink at 2.4 um ->
   4^3 mean back to the 9.362 um grid, written as `mega infer` writes (OUTDIR/ink.u8.zst + infer.json: tools/fragscore.py reads it).

   mega infer2 CKPT SR4 ZARR OUTDIR [--box Z Y X DZ DY DX] [--cube C] [--margin M] [--p P] [--step F] [--sr-tile T] [--sr-ov O]
                                     [--cubes FILE] [--um U]

   The window rule (3D Ink Prize, user 12-18): every prediction sees only the 9 um voxels of one cube at most 2.5 mm a side. The box is
   cut into cores of C - 2M voxels (default 256 - 2 x 16 = 224); a core's cube is the core and M voxels around it, clipped to the
   array (no data past its faces: sr4's tiles stay inside the cube, reflect-padded only where the cube is under a tile, as scrollsr's
   upscale pads; the convs see zeros past a tile). One read of the cube is all the data its prediction uses; only the core is kept, so
   every output voxel comes from exactly one cube. Asserted: each cube's extent <= floor(2500 / U) voxels (U the input's voxel um,
   9.362: 267).
   Normalisation (MEGA_SCANNORM=0; the default is the whole scan's since 12-18, see the prepass below): per window, never the array's: sr4's input z-scored by the cube's foreground (voxels > 0; all if 1000 or fewer),
   its output given the cube's scale and made u8 exactly as `scrollsr upscale --u8` does (the sr bank's, mega2's training input); each
   mega2 window (P^3 of the 4x cube, steps of F P apart, edge-replicated where the cube is under P) z-scored by unet2_norm (its own
   foreground). The ink head's sigmoid, weighted by a gaussian over the window (sigma P / 8, villa's), summed into the 9.362 um voxel
   it lies in (4^3 fine voxels): a voxel's ink is the weighted mean over its fine voxels and the windows covering them.
   --cubes FILE: only the cores listed ("cz cy cx" core indices, one a line: tools/val.sh's INFER=infer2 lists those holding labelled
   surface points); the rest stay 0. A cube whose core is under 0.1% nonzero is skipped (0).
   Resume (12-19): each finished core is written at once to OUTDIR/parts/KZ.KY.KX.u8.zst (a core with no data: KZ.KY.KX.skip, empty);
   a rerun with the same OUTDIR loads those cores and runs only the rest, so a timeout or a lost host costs one core. OUTDIR/parts/cfg
   stamps the run's settings (checkpoints, array, box, cube, margin, P, step, sr tiles, normalisation, MEGA2 env): a rerun under other
   settings is refused (remove the parts dir by hand to start over). MEGA_I2_PARTS=0: no parts (the old behaviour).
   Precision: whatever the environment sets (one process: sr4 and mega2 alike). MEGA2_SLAB (unet2's default 64) must be the checkpoint's
   training slab (m2.meta.slab; refused otherwise, unet2_meta_post). */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>
#include "nt.h"
#include "nt_data.h"
#include "mega.h"
#include "unet2.h"

/* ---- sr4: scrollsr's net (nwc examples/nets/scrollsr.c, after JasonW25/Scroll-Super-Resolution, MIT) at the configuration sr4 r1
   trains in: base 48, the DoG input (2 channels), trilinear up (no shuffle head), no residual blocks, one up2 block, scale 4 ---- */
static struct { nt *p; int n, cap, k; } SP;
static nt spar(const char *pre, const char *what, int rank, const int64_t *sh)
{
    if (SP.k < SP.n) return SP.p[SP.k++];
    char nm[128];
    snprintf(nm, sizeof nm, "%s.%s", pre, what);
    nt p = nt_param(nm, rank, sh);
    nt_init_uniform(p, 0, 0, 0);
    if (SP.n == SP.cap) SP.p = realloc(SP.p, sizeof *SP.p * (size_t)(SP.cap = SP.cap ? 2 * SP.cap : 128));
    SP.p[SP.n++] = p, SP.k++;
    return p;
}
static nt schan(nt v, nt x) { return nt_reshape(v, 5, (int64_t[]){1, nt_dim(x, 1), 1, 1, 1}); }
static nt sconv(nt x, const char *pre, int64_t co, int k)
{
    const int64_t ci = nt_dim(x, 1);
    nt w = spar(pre, "weight", 5, (int64_t[]){co, ci, k, k, k});
    const int p = k / 2, s[3] = {1, 1, 1}, pp[3] = {p, p, p};
    nt y = nt_conv(x, w, s, pp, nullptr, 1);
    return nt_add(y, schan(spar(pre, "bias", 1, (int64_t[]){co}), y));
}
static nt sgn(nt x, const char *pre)
{
    const int64_t c = nt_dim(x, 1);
    int g = 8 < c ? 8 : (int)c;
    while (c % g) g--;
    nt w = spar(pre, "weight", 1, (int64_t[]){c}), b = spar(pre, "bias", 1, (int64_t[]){c});
    return nt_group_norm(x, g, w, b, 1e-5);
}
static nt sblock(nt x, const char *pre, int64_t co)
{
    char n[64];
    snprintf(n, sizeof n, "%s.block.0", pre);
    nt y = sconv(x, n, co, 3);
    snprintf(n, sizeof n, "%s.block.1", pre);
    y = nt_silu(sgn(y, n));
    snprintf(n, sizeof n, "%s.block.3", pre);
    y = sconv(y, n, co, 3);
    snprintf(n, sizeof n, "%s.block.4", pre);
    return nt_silu(sgn(y, n));
}
static const double DOG_S[4] = {0.6, 1.2, 2.5, 5.0}, DOG_C[5] = {2.981, -3.092, 0.928, 0.153, 0.174};
static nt sblur(nt v, double sigma)
{
    const int r = (int)ceil(3.5 * sigma), K = 2 * r + 1;
    float k[64], sum = 0;
    for (int i = 0; i < K; i++) {
        const float t = (float)(i - r) / (float)sigma;
        sum += k[i] = expf(-0.5f * t * t);
    }
    for (int ax = 2; ax < 5; ax++) {
        int64_t lo[5] = {0}, hi[5] = {0}, st[5] = {0}, sp[5];
        lo[ax] = hi[ax] = r;
        nt p = nt_pad_mode(v, lo, hi, NT_PAD_BORDER), acc = nullptr;
        for (int d = 0; d < 5; d++) sp[d] = nt_dim(v, d);
        for (int i = 0; i < K; i++) {
            st[ax] = i, sp[ax] = i + nt_dim(v, ax);
            nt term = nt_mul(nt_slice(p, st, sp), nt_const((double)(k[i] / sum)));
            acc = acc ? nt_add(acc, term) : term;
        }
        v = acc;
    }
    return v;
}
static nt sup(nt x, int f) { return nt_upsample_linear(x, (int64_t[]){f * nt_dim(x, 2), f * nt_dim(x, 3), f * nt_dim(x, 4)}, 0); }
static nt scat(nt a, nt b) { return nt_concat(2, (nt[]){a, b}, 1); }
static nt sr4_forward(nt x)
{
    SP.k = 0;
    const int64_t c = 48;
    const int two[3] = {2, 2, 2};
    nt d = nt_mul(x, nt_const(DOG_C[0]));
    for (int i = 0; i < 4; i++) d = nt_add(d, nt_mul(sblur(x, DOG_S[i]), nt_const(DOG_C[1 + i])));
    nt in = scat(x, d);
    nt s1 = sblock(in, "e1", c);
    nt s2 = sblock(nt_avg_pool(s1, two, nullptr, nullptr), "e2", 2 * c);
    nt b = sblock(nt_avg_pool(s2, two, nullptr, nullptr), "e3", 4 * c);
    nt u2 = sblock(scat(sup(b, 2), s2), "d2", 2 * c);
    nt u1 = sblock(scat(sup(u2, 2), s1), "d1", c);
    nt u = sblock(sup(u1, 2), "up2", c);
    u = sblock(sup(u, 2), "up4", c);
    return nt_add(sup(x, 4), sconv(u, "out", 1, 1));
}

/* ---- the CPU side ---- */
/* fn over [0, n) on up to 16 cores, by contiguous ranges (no small-n cut-off: n is planes here) */
typedef struct { void (*fn)(int64_t, int64_t, void *); void *arg; int64_t lo, hi; } pzjob;
static void *pz_main(void *p) { const pzjob *j = p; j->fn(j->lo, j->hi, j->arg); return nullptr; }
static void par_for_z(int64_t n, void (*fn)(int64_t, int64_t, void *), void *arg)
{
    enum { MAXT = 16 };
    const long nc = sysconf(_SC_NPROCESSORS_ONLN);
    int nt = (int)(nc < 1 ? 1 : nc > MAXT ? MAXT : nc);
    if (n < nt) nt = n < 1 ? 1 : (int)n;
    pzjob j[MAXT];
    pthread_t th[MAXT];
    for (int t = 0; t < nt; t++) j[t] = (pzjob){fn, arg, n * t / nt, n * (t + 1) / nt};
    for (int t = 1; t < nt; t++)
        if (pthread_create(&th[t], nullptr, pz_main, &j[t])) pz_main(&j[t]), th[t] = 0;
    pz_main(&j[0]);
    for (int t = 1; t < nt; t++)
        if (th[t]) pthread_join(th[t], nullptr);
}
/* a window's norm on 16 cores (compiler #15's read 12-19: the nonzero count, unet2_norm and the float pass were 3 serial passes over
   P^3 per window, most of the 12 s host time a cube): per-plane u8 histograms (integer sums: exact, so mu / sd are unet2_norm's to the
   bit), then a 256-entry table. Returns the window's nonzero count. */
typedef struct { const uint8_t *u; float *d; int64_t pl; int64_t (*h)[256]; const float *lut; } wn_j;
static void whist_range(int64_t lo, int64_t hi, void *p)
{
    const wn_j *j = p;
    for (int64_t z = lo; z < hi; z++) {
        int64_t *h = j->h[z];
        memset(h, 0, sizeof *j->h);
        const uint8_t *u = j->u + z * j->pl;
        for (int64_t i = 0; i < j->pl; i++) h[u[i]]++;
    }
}
static void wlut_range(int64_t lo, int64_t hi, void *p)
{
    const wn_j *j = p;
    for (int64_t i = lo * j->pl; i < hi * j->pl; i++) j->d[i] = j->lut[j->u[i]];
}
static int64_t wnorm(const uint8_t *u, int64_t P, float *d, int scn, double mu2, double sd2)
{
    const int64_t pl = P * P, n = P * pl;
    int64_t (*h)[256] = malloc(sizeof *h * (size_t)P);
    wn_j j = {u, d, pl, h, nullptr};
    par_for_z(P, whist_range, &j);
    int64_t c[256] = {0};
    for (int64_t z = 0; z < P; z++)
        for (int v = 0; v < 256; v++) c[v] += h[z][v];
    free(h);
    const int64_t nz = n - c[0];
    if (!nz) return 0;
    double mu = mu2, sd = sd2;
    if (!scn) {   /* (unet2_norm's statistics: foreground if over 1000 voxels, else all) */
        double s = 0, q = 0;
        for (int v = 1; v < 256; v++) s += (double)c[v] * v, q += (double)c[v] * v * v;
        const int fg = nz > 1000;
        const double nn = fg ? (double)nz : (double)n;
        mu = s / nn, sd = fmax(sqrt(fmax(q / nn - mu * mu, 0)), 1e-6);
    }
    float lut[256];
    for (int v = 0; v < 256; v++) lut[v] = (float)((v - mu) / sd);
    j.lut = lut;
    par_for_z(P, wlut_range, &j);
    return nz;
}
/* MEGA2_UMB: the umbilicus channels on a window (zeros: none, or the compile windows) */
static umb_line UMB;
static nt i2x(nt x, int64_t P, const float *v)
{
    if (!unet2_umb()) return x;
    static const float z[3] = {0, 0, 0};
    return umb_input(v ? v : z, P, x);
}
static int64_t *starts(int64_t len, int64_t tile, int64_t stride, int *n)   /* (scrollsr's tile starts) */
{
    int64_t *s = malloc(sizeof *s * (size_t)(len / stride + 3));
    *n = 0;
    if (len <= tile) return s[(*n)++] = 0, s;
    for (int64_t p = 0; p <= len - tile; p += stride) s[(*n)++] = p;
    if (s[*n - 1] != len - tile) s[(*n)++] = len - tile;
    return s;
}
/* (numpy's reflect, repeated: a cube under half a tile - 0814's 2-voxel edge core, an 18-voxel cube under 64 - reads i up to 2n and past;
   the single reflection went negative there: job 1229/1237's segfault. For i < 2n - 1 the same values as before) */
static int64_t reflect(int64_t i, int64_t n)
{
    if (n == 1) return 0;
    const int64_t p = 2 * (n - 1);
    i %= p;
    if (i < 0) i += p;
    return i < n ? i : p - i;
}
static int64_t clampi(int64_t i, int64_t n) { return i < 0 ? 0 : i >= n ? n - 1 : i; }

typedef struct { float *F; const float *W[3]; int64_t s[3]; double *m1, *m2; } srnorm_j;   /* (F / weight sums; sums per z plane) */
static void srnorm_range(int64_t lo, int64_t hi, void *p)
{
    const srnorm_j *j = p;
    for (int64_t z = lo; z < hi; z++) {
        double a = 0, q = 0;
        for (int64_t y = 0; y < j->s[1]; y++) {
            float *f = j->F + (z * j->s[1] + y) * j->s[2];
            const float wzy = j->W[0][z] * j->W[1][y];
            for (int64_t x = 0; x < j->s[2]; x++) {
                const float r = f[x] / fmaxf(wzy * j->W[2][x], 1e-6f);
                f[x] = r, a += r, q += (double)r * r;
            }
        }
        j->m1[z] = a, j->m2[z] = q;
    }
}
typedef struct { const float *F; uint8_t *U; int64_t n; double om, osd, sd, mu; } sru8_j;
static void sru8_range(int64_t lo, int64_t hi, void *p)
{
    const sru8_j *j = p;
    for (int64_t i = lo; i < hi; i++) {
        const float v = (float)((j->F[i] - j->om) / j->osd * j->sd + j->mu);
        j->U[i] = (uint8_t)nearbyintf(fminf(fmaxf(v, 0), 255));
    }
}
/* SR4 "-": the 9 um cube to 4x by trilinear (sample centres, (j + 0.5) / 4 - 0.5, edge-clamped), rounded to u8 */
typedef struct { const float *r; uint8_t *U; int64_t c[3]; } tri_j;
static void tri_range(int64_t lo, int64_t hi, void *p)
{
    const tri_j *j = p;
    const int64_t o1 = 4 * j->c[1], o2 = 4 * j->c[2];
    for (int64_t z = lo; z < hi; z++) {
        double fz = fmin(fmax((z + 0.5) / 4 - 0.5, 0), (double)(j->c[0] - 1));
        int64_t z0 = (int64_t)fz, z1 = z0 + 1 < j->c[0] ? z0 + 1 : z0;
        const double wz = fz - (double)z0;
        for (int64_t y = 0; y < o1; y++) {
            double fy = fmin(fmax((y + 0.5) / 4 - 0.5, 0), (double)(j->c[1] - 1));
            int64_t y0 = (int64_t)fy, y1 = y0 + 1 < j->c[1] ? y0 + 1 : y0;
            const double wy = fy - (double)y0;
            const float *a = j->r + (z0 * j->c[1] + y0) * j->c[2], *b = j->r + (z0 * j->c[1] + y1) * j->c[2],
                        *c = j->r + (z1 * j->c[1] + y0) * j->c[2], *d = j->r + (z1 * j->c[1] + y1) * j->c[2];
            uint8_t *u = j->U + (z * o1 + y) * o2;
            for (int64_t x = 0; x < o2; x++) {
                double fx = fmin(fmax((x + 0.5) / 4 - 0.5, 0), (double)(j->c[2] - 1));
                int64_t x0 = (int64_t)fx, x1 = x0 + 1 < j->c[2] ? x0 + 1 : x0;
                const double wx = fx - (double)x0;
                const double v0 = (a[x0] * (1 - wx) + a[x1] * wx) * (1 - wy) + (b[x0] * (1 - wx) + b[x1] * wx) * wy,
                             v1 = (c[x0] * (1 - wx) + c[x1] * wx) * (1 - wy) + (d[x0] * (1 - wx) + d[x1] * wx) * wy;
                u[x] = (uint8_t)nearbyint(fmin(fmax(v0 * (1 - wz) + v1 * wz, 0), 255));
            }
        }
    }
}
/* the 4x cube's blend: one tile's output added with its Hann weights (by z planes, on the cores) */
typedef struct { float *F; const float *t, *hn; int64_t S2, s[3], o[3]; } tadd_j;
static void tadd_range(int64_t lo, int64_t hi, void *p)
{
    const tadd_j *j = p;
    for (int64_t z = lo; z < hi; z++)
        for (int64_t y = 0; y < j->S2; y++) {
            const float hzy = j->hn[z] * j->hn[y];
            float *o = j->F + ((j->o[0] + z) * j->s[1] + j->o[1] + y) * j->s[2] + j->o[2];
            const float *q = j->t + (z * j->S2 + y) * j->S2;
            for (int64_t x = 0; x < j->S2; x++) o[x] += q[x] * hzy * j->hn[x];
        }
}
/* a mega2 window's gather (edge-replicated past the 4x cube) */
typedef struct { const uint8_t *U; uint8_t *w; int64_t P, s[3], o[3]; } wget_j;
static void wget_range(int64_t lo, int64_t hi, void *p)
{
    const wget_j *j = p;
    for (int64_t z = lo; z < hi; z++)
        for (int64_t y = 0; y < j->P; y++) {
            const uint8_t *r = j->U + (clampi(j->o[0] + z, j->s[0]) * j->s[1] + clampi(j->o[1] + y, j->s[1])) * j->s[2];
            uint8_t *o = j->w + (z * j->P + y) * j->P;
            for (int64_t x = 0; x < j->P; x++) o[x] = r[clampi(j->o[2] + x, j->s[2])];
        }
}
/* a window's ink (sigmoid) into the cube's 9 um sums: fine voxel (o + v) / 4, inside the 4x cube only; by coarse z planes */
typedef struct { double *num, *den; const float *y, *g; int64_t P, s[3], c[3], o[3]; } wacc_j;
static void wacc_range(int64_t lo, int64_t hi, void *p)
{
    const wacc_j *j = p;
    for (int64_t cz = lo; cz < hi; cz++)
        for (int64_t fz = 4 * cz; fz < 4 * cz + 4; fz++) {
            const int64_t z = fz - j->o[0];
            if (z < 0 || z >= j->P || fz >= j->s[0]) continue;
            for (int64_t y = 0; y < j->P; y++) {
                const int64_t fy = j->o[1] + y;
                if (fy >= j->s[1]) break;
                const float *py = j->y + (z * j->P + y) * j->P, *gy = j->g + (z * j->P + y) * j->P;
                double *nr = j->num + (cz * j->c[1] + fy / 4) * j->c[2], *dr = j->den + (cz * j->c[1] + fy / 4) * j->c[2];
                for (int64_t x = 0; x < j->P; x++) {
                    const int64_t fx = j->o[2] + x;
                    if (fx >= j->s[2]) break;
                    nr[fx / 4] += (double)gy[x] * py[x], dr[fx / 4] += gy[x];
                }
            }
        }
}
/* (MEGA_I2_FINE: the ink at the 4x grid, the core's fine voxels f (from off, cube 4x coordinates) accumulated as wacc does) */
typedef struct { float *num, *den; const float *y, *g; int64_t P, k[3], off[3], o[3]; } facc_j;
static void facc_range(int64_t lo, int64_t hi, void *p)
{
    const facc_j *j = p;
    for (int64_t zf = lo; zf < hi; zf++) {
        const int64_t z = j->off[0] + zf - j->o[0];
        if (z < 0 || z >= j->P) continue;
        for (int64_t yf = 0; yf < j->k[1]; yf++) {
            const int64_t y = j->off[1] + yf - j->o[1];
            if (y < 0 || y >= j->P) continue;
            const float *py = j->y + (z * j->P + y) * j->P, *gy = j->g + (z * j->P + y) * j->P;
            float *nr = j->num + (zf * j->k[1] + yf) * j->k[2], *dr = j->den + (zf * j->k[1] + yf) * j->k[2];
            for (int64_t xf = 0; xf < j->k[2]; xf++) {
                const int64_t x = j->off[2] + xf - j->o[2];
                if (x < 0 || x >= j->P) continue;
                nr[xf] += gy[x] * py[x], dr[xf] += gy[x];
            }
        }
    }
}

int cmd_infer2(int argc, char **argv)
{
    if (argc < 6)
        return fprintf(stderr, "usage: mega infer2 CKPT SR4.nwc ZARR OUTDIR [--box Z Y X DZ DY DX] [--cube 256] [--margin 16] [--p 256] [--step 0.75] "
                               "[--sr-tile 64] [--sr-ov 16] [--cubes FILE] [--um 9.362]\n"), 2;
    for (int i = 6; i < argc; i++)
        if (!strcmp(argv[i], "--heads")) return infer2_heads(argc, argv);   /* (src/infer2h.c: the sheet heads on a 2.4 um array as it is) */
    const char *ck = argv[2], *srck = argv[3], *zp = argv[4], *od = argv[5], *cf = nullptr;
    const int SDIR = !strncmp(srck, "dir:", 4);   /* (SR4 "dir:D": each cube's 4x from D/c<kz>_<ky>_<kx>.zarr, made elsewhere - SR 2.0's gate) */
    const int TRI = !strcmp(srck, "-") || SDIR;   /* (SR4 "-": trilinear 4x instead of sr4; SDIR: no sr4 net either) */
    const int IDENT = getenv("MEGA_I2_IDENT") && atoi(getenv("MEGA_I2_IDENT"));   /* (SR4 "-": trilinear 4x instead of sr4) */
    int64_t box[6] = {0}, C = 256, M = 16, P = 256, T = 64, OV = 16;
    int hasbox = 0;
    double step = 0.75, um = 9.362;
    for (int i = 6; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--box") && i + 6 < argc) {
            for (int k = 0; k < 6; k++) box[k] = atoll(argv[i + 1 + k]);
            hasbox = 1, i += 6;
            continue;
        }
        if (i + 1 >= argc) return fprintf(stderr, "mega infer2: %s needs a value\n", a), 2;
        const char *v = argv[++i];
        if (!strcmp(a, "--cube")) C = atoll(v);
        else if (!strcmp(a, "--margin")) M = atoll(v);
        else if (!strcmp(a, "--p")) P = atoll(v);
        else if (!strcmp(a, "--step")) step = atof(v);
        else if (!strcmp(a, "--sr-tile")) T = atoll(v);
        else if (!strcmp(a, "--sr-ov")) OV = atoll(v);
        else if (!strcmp(a, "--cubes")) cf = v;
        else if (!strcmp(a, "--um")) um = atof(v);
        else return fprintf(stderr, "mega infer2: unknown %s\n", a), 2;
    }
    const int64_t CMAX = (int64_t)floor(2500.0 / um), K = C - 2 * M;
    if (C > CMAX || K < 8 || M < 0 || P % 32 || T % 4 || OV < 0 || OV >= T || step <= 0 || step > 1)
        return fprintf(stderr, "mega infer2: --cube %lld (<= %lld: 2.5 mm at %.3f um) less 2 x --margin %lld must leave a core; --p a multiple of 32; "
                               "--sr-tile a multiple of 4 over --sr-ov; 0 < --step <= 1\n", (long long)C, (long long)CMAX, um, (long long)M), 2;
    nt_arr *a = nt_arr_open(zp);
    if (!a) return fprintf(stderr, "mega infer2: %s: %s\n", zp, nt_data_error()), 1;
    int64_t sh[3];
    nt_arr_shape(a, sh);
    if (!hasbox) box[3] = sh[0], box[4] = sh[1], box[5] = sh[2];
    for (int k = 0; k < 3; k++)
        if (box[k] < 0 || box[3 + k] < 1 || box[k] + box[3 + k] > sh[k]) return fprintf(stderr, "mega infer2: --box outside the array\n"), 2;
    const int64_t *n = box + 3, N = n[0] * n[1] * n[2];
    int64_t nk[3];
    for (int k = 0; k < 3; k++) nk[k] = (n[k] + K - 1) / K;
    /* the cores to run */
    const int64_t NK = nk[0] * nk[1] * nk[2];
    uint8_t *want = calloc((size_t)NK, 1);
    if (cf) {
        FILE *f = fopen(cf, "r");
        if (!f) return fprintf(stderr, "mega infer2: --cubes %s: cannot read\n", cf), 1;
        long long z, y, x;
        while (fscanf(f, "%lld %lld %lld", &z, &y, &x) == 3)
            if (z >= 0 && y >= 0 && x >= 0 && z < nk[0] && y < nk[1] && x < nk[2]) want[(z * nk[1] + y) * nk[2] + x] = 1;
        fclose(f);
    } else memset(want, 1, (size_t)NK);
    int64_t nwant = 0;
    for (int64_t i = 0; i < NK; i++) nwant += want[i];
    uint8_t *out = calloc((size_t)N, 1);
    const int64_t S2 = 4 * T, T3 = T * T * T, P3 = P * P * P;
    float *tin = nt_host_alloc(sizeof(float) * (size_t)T3), *tout = nt_host_alloc(sizeof(float) * (size_t)(S2 * S2 * S2));
    float *xw = nt_host_alloc(sizeof(float) * (size_t)P3), *yw = nt_host_alloc(sizeof(float) * (size_t)P3), *gw = malloc(sizeof(float) * (size_t)P3);
    uint8_t *uw = malloc((size_t)P3);
    float *hn = malloc(sizeof *hn * (size_t)S2);
    for (int64_t i = 0; i < S2; i++) hn[i] = fmaxf((float)(0.5 - 0.5 * cos(2 * M_PI * (double)i / (double)(S2 - 1))), 1e-3f);
    {
        const double sg = (double)P / 8, c = (double)(P - 1) / 2;
        for (int64_t z = 0; z < P; z++)
            for (int64_t y = 0; y < P; y++)
                for (int64_t x = 0; x < P; x++)
                    gw[(z * P + y) * P + x] = (float)fmax(exp(-((z - c) * (z - c) + (y - c) * (y - c) + (x - c) * (x - c)) / (2 * sg * sg)), 1e-6);
    }
    printf("mega infer2: %s, %lld x %lld x %lld at %.3f um; cubes <= %lld (rule %lld = 2.5 mm), cores %lld, %lld of %lld cores to run; sr4 %s tiles %lld "
           "(overlap %lld); mega2 %s P %lld step %.2f\n", zp, (long long)n[0], (long long)n[1], (long long)n[2], um, (long long)C, (long long)CMAX,
           (long long)K, (long long)nwant, (long long)NK, srck, (long long)T, (long long)OV, ck, (long long)P, step);
    fflush(stdout);
    const double t0 = now();
    double tsr = 0, tm2 = 0, tcpu = 0;
    int64_t ntile = 0, nwin = 0, ncube = 0, nskip = 0, cmax[3] = {0};
    int loaded = 0;
    float *rd = nullptr;
    /* parts: the resume store (see the header) */
    const char *pe = getenv("MEGA_I2_PARTS");
    /* MEGA_I2_FINE=1 (12-19: mega2's 3D ink judged at its own resolution, tools/ink3d.py): also OUTDIR/fine/ink.u8.zst, the ink at the
       4x grid (2.4 um; fine voxel k centred at item voxel (k + 0.5) / 4 - 0.5) and fine/infer.json ("scale": 4); the box's 64 N bytes
       on the host (<= 4 GB: small boxes such as p4h's), parts off (a resumed core has no fine ink) */
    const int FINE = getenv("MEGA_I2_FINE") && atoi(getenv("MEGA_I2_FINE"));
    if (FINE && 64 * N > ((int64_t)4 << 30)) return fprintf(stderr, "mega infer2: MEGA_I2_FINE: the box is %lld fine voxels (> 4 G): use --box\n", (long long)(64 * N)), 2;
    uint8_t *fout = FINE ? calloc((size_t)(64 * N), 1) : nullptr;
    const int PARTS = !FINE && (!pe || strcmp(pe, "0"));
    char pd[1024];
    snprintf(pd, sizeof pd, "%s/parts", od);
    int64_t nres = 0;
    if (PARTS) {
        mkdir(od, 0777), mkdir(pd, 0777);
        char cfg[2048], cp[1100];
        const char *e1 = getenv("MEGA_SCANNORM"), *e2 = getenv("MEGA_NORM_FIELD"), *e3 = getenv("MEGA2_PREC"), *e4 = getenv("MEGA2_SLAB");
        const int cl = snprintf(cfg, sizeof cfg, "ckpt %s\nsr4 %s\nzarr %s\nbox %lld %lld %lld %lld %lld %lld\ncube %lld margin %lld p %lld step %g sr %lld %lld\n"
                                "MEGA_SCANNORM %s MEGA_NORM_FIELD %s MEGA2_PREC %s MEGA2_SLAB %s MEGA2_UMB %d\n", ck, srck, zp, (long long)box[0], (long long)box[1],
                                (long long)box[2], (long long)n[0], (long long)n[1], (long long)n[2], (long long)C, (long long)M, (long long)P, step,
                                (long long)T, (long long)OV, e1 ? e1 : "-", e2 ? e2 : "-", e3 ? e3 : "-", e4 ? e4 : "-", unet2_umb());
        snprintf(cp, sizeof cp, "%s/cfg", pd);
        FILE *f = fopen(cp, "rb");
        if (f) {
            char old[2048];
            const size_t r = fread(old, 1, sizeof old - 1, f);
            fclose(f);
            old[r] = 0;
            if (strcmp(old, cfg))
                return fprintf(stderr, "mega infer2: %s holds parts of a run under other settings:\n%s--- this run:\n%sremove it to start over\n", pd, old, cfg), 2;
        } else if (wfile(pd, "cfg", cfg, (size_t)cl)) return 1;
    }
    /* whole-scan normalisation (user 12-18; the default, MEGA_SCANNORM=0 the per-cube / per-window one): sr4's input z-scored by the
       scan's voxels > 0 (scrollsr upscale's, as the sr bank was made), its output by constants from a prepass of 27 sr4 tiles over
       the array (OM / OSD, all voxels, as scrollsr's whole-output statistics), mega2's windows by the papyrus statistics (voxels > the
       scan's threshold) of those tiles' u8 (MU2 / SD2: ft2 normalises its crops by the item's papyrus statistics alike).
       MEGA_NORM_FIELD=1: every read divided by the scan's low-frequency field first (scanstat.c). */
    scanstat ss;
    const int SCN = scanstat_on(), FLD = scanstat_field_on();
    const int SERN = getenv("MEGA_I2_SERNORM") && atoi(getenv("MEGA_I2_SERNORM"));
    if (unet2_umb()) {
        umb_load(zp, &UMB);
        printf("mega infer2: umbilicus channels (MEGA2_UMB): %s\n", UMB.n ? "from ZARR.umb.txt" : "none for this array (zeros)");
    }
    double OM = 0, OSD = 1, MU2 = 0, SD2 = 1;
    int WS = 0;   /* (the checkpoint's m2.meta.norm is 1: mega2's windows by ZARR.wscan.txt; needs the whole-scan path, MEGA_SCANNORM on) */
    if ((SCN || FLD) && scanstat_get(a, zp, &ss)) return 1;
    if (SCN) {
        /* (the nets first: a zero tile and window compile them, then the weights) */
        if (!TRI) {
            memset(tin, 0, sizeof(float) * (size_t)T3);
            nt_step_begin();
            nt_out(sr4_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, tin)), tout);
            nt_step_end();
        }
        nt_step_begin();
        uint8_t *z8 = calloc((size_t)P3, 1);
        float *zf = nt_host_alloc(sizeof(float) * (size_t)P3);
        unet2_norm(z8, P3, zf);
        nt_mega2_out mo;
        nt_out(nt_sum_all(unet2_forward(i2x(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, zf), P, nullptr), &mo)), yw);
        nt_step_end();
        free(z8);
        if (!TRI && nt_load(srck)) return fprintf(stderr, "mega infer2: %s: cannot load\n", srck), 1;
        unet2_meta_pre();
        if (nt_load(ck)) return fprintf(stderr, "mega infer2: %s: cannot load\n", ck), 1;
        if (unet2_meta_post("mega infer2", 0)) return 3;
        loaded = 1;
        if (unet2_meta_norm() == 1) WS = 1;
        float *pt = malloc(sizeof(float) * (size_t)T3);
        double m1 = 0, m2 = 0, nn = 0, p1 = 0, p2 = 0, pn = 0;
        for (int pass = 0; pass < 2 * !TRI; pass++)
            for (int i3 = 0; i3 < 27; i3++) {
                const int64_t ii[3] = {i3 / 9, i3 / 3 % 3, i3 % 3};
                int64_t o[3], e[3];
                for (int k = 0; k < 3; k++) e[k] = sh[k] < T ? sh[k] : T, o[k] = (int64_t)llround((double)ii[k] * (double)(sh[k] - e[k]) / 2);
                if (nt_arr_read(a, (int64_t[]){o[0], o[1], o[2], e[0], e[1], e[2]}, NT_D_F32, pt)) return fprintf(stderr, "mega infer2: read: %s\n", nt_data_error()), 1;
                if (FLD) scanstat_unfield_f32(&ss, sh[0], o, e, pt);
                for (int64_t z = 0; z < T; z++)
                    for (int64_t y = 0; y < T; y++)
                        for (int64_t x = 0; x < T; x++)
                            tin[(z * T + y) * T + x] = (float)((pt[(reflect(z, e[0]) * e[1] + reflect(y, e[1])) * e[2] + reflect(x, e[2])] - ss.mu0) / ss.sd0);
                nt_step_begin();
                nt_out(sr4_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, tin)), tout);
                nt_step_end();
                for (int64_t i = 0; i < S2 * S2 * S2; i++) {
                    const double v = tout[i];
                    if (!pass) { m1 += v, m2 += v * v, nn++; continue; }
                    const double u = fmin(fmax(nearbyint((v - OM) / OSD * ss.sd0 + ss.mu0), 0), 255);
                    if (u > ss.t) p1 += u, p2 += u * u, pn++;
                }
                if (pass == 0 && i3 == 26) OM = m1 / nn, OSD = fmax(sqrt(fmax(m2 / nn - OM * OM, 0)), 1e-6);
            }
        free(pt);
        if (pn > 1000) MU2 = p1 / pn, SD2 = fmax(sqrt(fmax(p2 / pn - MU2 * MU2, 0)), 1e-6);
        else MU2 = ss.mu, SD2 = ss.sd;
        if (WS) {   /* (m2.meta.norm 1: the checkpoint was trained on bankstat's whole-scan mapping; the prepass's MU2 / SD2 printed for reference) */
            printf("mega infer2: prepass papyrus mu %.2f sd %.2f; the checkpoint is m2.meta.norm 1: ", MU2, SD2);
            if (wscan_get(zp, &MU2, &SD2)) return 1;
            printf("ZARR.wscan.txt mu %.2f sd %.2f\n", MU2, SD2);
        }
        if (unet2_meta_norm() == 3) normmap(&MU2, &SD2), printf("mega infer2: the checkpoint is m2.meta.norm 3 (the papyrus z-score mapped to S1's range)\n");
        printf("mega infer2: whole-scan normalisation%s: sr4 in mu %.2f sd %.2f, out %.4g / %.4g; mega2 papyrus (> %d) mu %.2f sd %.2f; nets loaded + prepass %.1f s\n",
               FLD ? " + field" : "", ss.mu0, ss.sd0, OM, OSD, ss.t, MU2, SD2, now() - t0);
        fflush(stdout);
    }
    if (TRI && !loaded) {   /* (no sr4: mega2 compiled on a zero window, then its weights) */
        nt_step_begin();
        uint8_t *z8 = calloc((size_t)P3, 1);
        float *zf = nt_host_alloc(sizeof(float) * (size_t)P3);
        unet2_norm(z8, P3, zf);
        nt_mega2_out mo;
        nt_out(nt_sum_all(unet2_forward(i2x(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, zf), P, nullptr), &mo)), yw);
        nt_step_end();
        free(z8);
        unet2_meta_pre();
        if (nt_load(ck)) return fprintf(stderr, "mega infer2: %s: cannot load\n", ck), 1;
        if (unet2_meta_post("mega infer2", 0)) return 3;
        if (unet2_meta_norm() == 3 && !SCN) return fprintf(stderr, "mega infer2: the checkpoint is m2.meta.norm 3 (whole-scan): MEGA_SCANNORM=0 does not apply\n"), 3;
        if (unet2_meta_norm() == 1 && !WS) {
            if (!SCN) return fprintf(stderr, "mega infer2: the checkpoint is m2.meta.norm 1 (whole-scan): MEGA_SCANNORM=0 does not apply\n"), 3;
            WS = 1;
            if (wscan_get(zp, &MU2, &SD2)) return 1;
            printf("mega infer2: trilinear input; ZARR.wscan.txt mu %.2f sd %.2f\n", MU2, SD2);
        }
        loaded = 1;
    }
    for (int64_t kz = 0; kz < nk[0]; kz++)
        for (int64_t ky = 0; ky < nk[1]; ky++)
            for (int64_t kx = 0; kx < nk[2]; kx++) {
                if (!want[(kz * nk[1] + ky) * nk[2] + kx]) continue;
                const double tc0 = now();
                /* the core (box coordinates) and its cube (array coordinates, clipped) */
                const int64_t k0[3] = {kz * K, ky * K, kx * K};
                int64_t kn[3], c0[3], cn[3];
                for (int k = 0; k < 3; k++) {
                    kn[k] = n[k] - k0[k] < K ? n[k] - k0[k] : K;
                    const int64_t lo = box[k] + k0[k] - M, hi = box[k] + k0[k] + kn[k] + M;
                    c0[k] = lo < 0 ? 0 : lo, cn[k] = (hi > sh[k] ? sh[k] : hi) - c0[k];
                    if (cn[k] > CMAX) return fprintf(stderr, "mega infer2: WINDOW RULE: cube axis %d of %lld voxels > %lld\n", k, (long long)cn[k], (long long)CMAX), 3;
                    cmax[k] = cn[k] > cmax[k] ? cn[k] : cmax[k];
                }
                if (PARTS) {
                    /* a core done by an earlier run: its part into the output, or its skip mark */
                    char pn[64], pp[1200];
                    snprintf(pn, sizeof pn, "%lld.%lld.%lld", (long long)kz, (long long)ky, (long long)kx);
                    snprintf(pp, sizeof pp, "%s/%s.skip", pd, pn);
                    struct stat st;
                    if (!stat(pp, &st)) { nskip++, nres++; continue; }
                    snprintf(pp, sizeof pp, "%s/%s.u8.zst", pd, pn);
                    FILE *f = stat(pp, &st) ? nullptr : fopen(pp, "rb");
                    if (f) {
                        const size_t kN = (size_t)(kn[0] * kn[1] * kn[2]), zn = (size_t)st.st_size;
                        void *zb = malloc(zn ? zn : 1);
                        uint8_t *kb = malloc(kN);
                        const size_t got = fread(zb, 1, zn, f);
                        fclose(f);
                        const size_t r = got == zn ? ZSTD_decompress(kb, kN, zb, zn) : 0;
                        free(zb);
                        if (got == zn && !ZSTD_isError(r) && r == kN) {
                            for (int64_t z = 0; z < kn[0]; z++)
                                for (int64_t y = 0; y < kn[1]; y++)
                                    memcpy(out + ((k0[0] + z) * n[1] + k0[1] + y) * n[2] + k0[2], kb + (z * kn[1] + y) * kn[2], (size_t)kn[2]);
                            free(kb), ncube++, nres++;
                            continue;
                        }
                        free(kb);
                        fprintf(stderr, "mega infer2: part %s unreadable: rerunning that core\n", pp);
                    }
                }
                const int64_t cN = cn[0] * cn[1] * cn[2];
                rd = realloc(rd, sizeof *rd * (size_t)cN);
                /* the one read: everything this cube's prediction sees */
                if (nt_arr_read(a, (int64_t[]){c0[0], c0[1], c0[2], cn[0], cn[1], cn[2]}, NT_D_F32, rd))
                    return fprintf(stderr, "mega infer2: read: %s\n", nt_data_error()), 1;
                if (FLD) scanstat_unfield_f32(&ss, sh[0], c0, cn, rd);
                double sf = 0, qf = 0, sa = 0, qa = 0;
                int64_t nfg = 0, nfgk = 0;
                for (int64_t z = 0; z < cn[0]; z++)
                    for (int64_t y = 0; y < cn[1]; y++)
                        for (int64_t x = 0; x < cn[2]; x++) {
                            const double v = rd[(z * cn[1] + y) * cn[2] + x];
                            sa += v, qa += v * v;
                            if (v > 0) {
                                sf += v, qf += v * v, nfg++;
                                const int64_t az = c0[0] + z - box[0] - k0[0], ay = c0[1] + y - box[1] - k0[1], ax = c0[2] + x - box[2] - k0[2];
                                nfgk += az >= 0 && az < kn[0] && ay >= 0 && ay < kn[1] && ax >= 0 && ax < kn[2];
                            }
                        }
                if ((double)nfgk < 1e-3 * (double)(kn[0] * kn[1] * kn[2])) {
                    nskip++;
                    if (PARTS) {
                        char pn[64];
                        snprintf(pn, sizeof pn, "%lld.%lld.%lld.skip", (long long)kz, (long long)ky, (long long)kx);
                        if (wfile(pd, pn, "", 0)) return 1;
                    }
                    continue;
                }
                const int fg = nfg > 1000;
                const double nn = fg ? (double)nfg : (double)cN, mu = SCN ? ss.mu0 : (fg ? sf : sa) / nn,
                             sd = SCN ? ss.sd0 : fmax(sqrt(fmax((fg ? qf : qa) / nn - mu * mu, 0)), 1e-6);
                const int64_t os[3] = {4 * cn[0], 4 * cn[1], 4 * cn[2]}, oN = os[0] * os[1] * os[2];
                uint8_t *U;
                double tg = 0;
                int nt3[3] = {0, 0, 0};
                if (TRI) {
                    U = malloc((size_t)oN);
                    if (!U) return fprintf(stderr, "mega infer2: out of host memory (4x cube)\n"), 1;
                    if (SDIR) {
                        char cp[1400];
                        snprintf(cp, sizeof cp, "%s/c%lld_%lld_%lld.zarr", srck + 4, (long long)kz, (long long)ky, (long long)kx);
                        nt_arr *ca = nt_arr_open(cp);
                        int64_t csh[3] = {0, 0, 0};
                        if (ca) nt_arr_shape(ca, csh);
                        if (!ca || csh[0] != os[0] || csh[1] != os[1] || csh[2] != os[2])
                            return fprintf(stderr, "mega infer2: %s: missing or not %lld x %lld x %lld\n", cp, (long long)os[0], (long long)os[1], (long long)os[2]), 1;
                        if (nt_arr_read(ca, (int64_t[]){0, 0, 0, os[0], os[1], os[2]}, NT_D_U8, U)) return fprintf(stderr, "mega infer2: read %s: %s\n", cp, nt_data_error()), 1;
                        nt_arr_close(ca);
                    } else par_for_z(os[0], tri_range, &(tri_j){rd, U, {cn[0], cn[1], cn[2]}});
                    if (!ncube && getenv("MEGA_I2_DUMP")) wfile(getenv("MEGA_I2_DUMP"), "sr0.u8", U, (size_t)oN);
                } else {
                /* sr4 over the cube: scrollsr upscale's tiles, Hann blend, then its u8 pass */
                const int64_t dp[3] = {cn[0] > T ? cn[0] : T, cn[1] > T ? cn[1] : T, cn[2] > T ? cn[2] : T};
                const int64_t fs[3] = {4 * dp[0], 4 * dp[1], 4 * dp[2]};
                int64_t *st3[3];
                float *W[3];
                for (int k = 0; k < 3; k++) {
                    st3[k] = starts(dp[k], T, T - OV, &nt3[k]);
                    W[k] = calloc((size_t)fs[k], sizeof *W[k]);
                    for (int i = 0; i < nt3[k]; i++)
                        for (int64_t o = 0; o < S2; o++) W[k][4 * st3[k][i] + o] += hn[o];
                }
                float *F = calloc((size_t)(fs[0] * fs[1] * fs[2]), sizeof *F);
                if (!F) return fprintf(stderr, "mega infer2: out of host memory (4x cube)\n"), 1;
                for (int iz = 0; iz < nt3[0]; iz++)
                    for (int iy = 0; iy < nt3[1]; iy++)
                        for (int ix = 0; ix < nt3[2]; ix++) {
                            const int64_t z0 = st3[0][iz], y0 = st3[1][iy], x0 = st3[2][ix];
                            for (int64_t z = 0; z < T; z++)
                                for (int64_t y = 0; y < T; y++)
                                    for (int64_t x = 0; x < T; x++)
                                        tin[(z * T + y) * T + x] =
                                            (float)((rd[(reflect(z0 + z, cn[0]) * cn[1] + reflect(y0 + y, cn[1])) * cn[2] + reflect(x0 + x, cn[2])] - mu) / sd);
                            for (int rep = 0; rep < 1 + !loaded; rep++) {
                                const double ts = now();
                                nt_step_begin();
                                nt_out(sr4_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, tin)), tout);
                                nt_step_end();
                                tg += now() - ts;
                                if (!loaded) {   /* the parameters exist now: both nets' weights, then the tile again */
                                    nt_step_begin();
                                    uint8_t *z8 = calloc((size_t)P3, 1);
                                    float *zf = nt_host_alloc(sizeof(float) * (size_t)P3);
                                    unet2_norm(z8, P3, zf);
                                    nt_mega2_out mo;
                                    nt_out(nt_sum_all(unet2_forward(i2x(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, zf), P, nullptr), &mo)), yw);
                                    nt_step_end();
                                    free(z8);
                                    if (!TRI && nt_load(srck)) return fprintf(stderr, "mega infer2: %s: cannot load\n", srck), 1;
                                    unet2_meta_pre();
                                    if (nt_load(ck)) return fprintf(stderr, "mega infer2: %s: cannot load\n", ck), 1;
                                    if (unet2_meta_post("mega infer2", 0)) return 3;
                                    if (unet2_meta_norm() == 3 || unet2_meta_norm() == 1) return fprintf(stderr, "mega infer2: the checkpoint is m2.meta.norm 1 / 3 (whole-scan): MEGA_SCANNORM=0 does not apply\n"), 3;
                                    loaded = 1;
                                    printf("mega infer2: %d sr4 parameters, %.2fM mega2 parameters; first tile + window %.1f s (load + compile)\n", SP.n,
                                           (double)unet2_count() / 1e6, now() - t0);
                                    fflush(stdout);
                                    rep = -1;   /* (run the tile again with the loaded weights; loaded now: once) */
                                    tg = 0;
                                    continue;
                                }
                            }
                            ntile++;
                            par_for_z(S2, tadd_range, &(tadd_j){F, tout, hn, S2, {fs[0], fs[1], fs[2]}, {4 * z0, 4 * y0, 4 * x0}});
                        }
                tsr += tg;
                double *m1 = calloc((size_t)fs[0], sizeof *m1), *m2 = calloc((size_t)fs[0], sizeof *m2);
                /* (F holds fs^3; the cube's 4x output is its [0, os) corner: compact it to os^3 as it is normalised) */
                if (os[1] != fs[1] || os[2] != fs[2])
                    for (int64_t z = 0; z < os[0]; z++)
                        for (int64_t y = 0; y < os[1]; y++) memmove(F + (z * os[1] + y) * os[2], F + (z * fs[1] + y) * fs[2], sizeof *F * (size_t)os[2]);
                par_for_z(os[0], srnorm_range, &(srnorm_j){F, {W[0], W[1], W[2]}, {os[0], os[1], os[2]}, m1, m2});
                double s1 = 0, s2 = 0;
                for (int64_t z = 0; z < os[0]; z++) s1 += m1[z], s2 += m2[z];
                const double om = SCN ? OM : s1 / (double)oN, osd = SCN ? OSD : fmax(sqrt(fmax(s2 / (double)oN - om * om, 0)), 1e-6);
                U = malloc((size_t)oN);
                par_for(oN, sru8_range, &(sru8_j){F, U, oN, om, osd, sd, mu});
                free(F), free(m1), free(m2);
                if (!ncube && getenv("MEGA_I2_DUMP")) wfile(getenv("MEGA_I2_DUMP"), "sr0.u8", U, (size_t)oN);   /* (the first cube's sr4: the check) */
                for (int k = 0; k < 3; k++) free(st3[k]), free(W[k]);
                }
                /* mega2's windows over the 4x cube, their ink summed into the cube's 9 um voxels */
                double *num = calloc((size_t)cN, sizeof *num), *den = calloc((size_t)cN, sizeof *den);
                int64_t wn[3], wp[3][64];
                for (int k = 0; k < 3; k++) {
                    wn[k] = os[k] <= P ? 1 : (int64_t)ceil((double)(os[k] - P) / ((double)P * step)) + 1;
                    if (wn[k] > 64) return fprintf(stderr, "mega infer2: too many windows\n"), 1;
                    for (int64_t i = 0; i < wn[k]; i++) wp[k][i] = wn[k] > 1 ? (int64_t)llround((double)i * (double)(os[k] - P) / (double)(wn[k] - 1)) : 0;
                }
                double tw = 0;
                const int64_t fk[3] = {4 * kn[0], 4 * kn[1], 4 * kn[2]},
                              foff[3] = {4 * (box[0] + k0[0] - c0[0]), 4 * (box[1] + k0[1] - c0[1]), 4 * (box[2] + k0[2] - c0[2])};
                float *fnum = FINE ? calloc((size_t)(fk[0] * fk[1] * fk[2]), sizeof(float)) : nullptr, *fden = FINE ? calloc((size_t)(fk[0] * fk[1] * fk[2]), sizeof(float)) : nullptr;
                if (FINE && (!fnum || !fden)) return fprintf(stderr, "mega infer2: MEGA_I2_FINE: out of host memory\n"), 1;
                for (int64_t iz = 0; iz < wn[0]; iz++)
                    for (int64_t iy = 0; iy < wn[1]; iy++)
                        for (int64_t ix = 0; ix < wn[2]; ix++) {
                            const int64_t o[3] = {wp[0][iz], wp[1][iy], wp[2][ix]};
                            par_for_z(P, wget_range, &(wget_j){U, uw, P, {os[0], os[1], os[2]}, {o[0], o[1], o[2]}});
                            if (SERN) {   /* (MEGA_I2_SERNORM=1: the old serial passes, for the bit-identity check of wnorm) */
                                int64_t nz = 0;
                                for (int64_t i = 0; i < P3; i++) nz += uw[i] != 0;
                                if (!nz) continue;
                                if (SCN)
                                    for (int64_t i = 0; i < P3; i++) xw[i] = (float)((uw[i] - MU2) / SD2);
                                else unet2_norm(uw, P3, xw);
                            } else if (!wnorm(uw, P, xw, SCN, MU2, SD2)) continue;
                            const double ts = now();
                            if (IDENT) {   /* (MEGA_I2_IDENT=1: no net, the window's u8 / 255 as its ink: the resample and accumulate paths' check) */
                                for (int64_t i = 0; i < P3; i++) yw[i] = (float)uw[i] / 255.f;
                                nwin++;
                                par_for_z(cn[0], wacc_range, &(wacc_j){num, den, yw, gw, P, {os[0], os[1], os[2]}, {cn[0], cn[1], cn[2]}, {o[0], o[1], o[2]}});
                                continue;
                            }
                            nt_step_begin();
                            nt_mega2_out mo;
                            float uv[3] = {0, 0, 0};   /* (MEGA2_UMB: the umbilicus at the window's centre, in the array's 9 um voxels) */
                            if (UMB.n) umb_vec(&UMB, (double)c0[0] + ((double)o[0] + 0.5 * (double)P) / 4, (double)c0[1] + ((double)o[1] + 0.5 * (double)P) / 4,
                                               (double)c0[2] + ((double)o[2] + 0.5 * (double)P) / 4, uv);
                            nt h = unet2_forward(i2x(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, xw), P, uv), &mo);
                            nt_out(nt_sigmoid(nt_slice(h, (int64_t[]){0, U2_INK, 0, 0, 0}, (int64_t[]){1, U2_INK + 1, P, P, P})), yw);
                            nt_step_end();
                            if (!nwin && getenv("MEGA_I2_WDUMP")) {   /* (the first window's input and ink: ft2's MEGA_FT2_VDUMP check) */
                                wfile(getenv("MEGA_I2_WDUMP"), "x.f32", xw, sizeof(float) * (size_t)P3), wfile(getenv("MEGA_I2_WDUMP"), "y.f32", yw, sizeof(float) * (size_t)P3);
                                printf("mega infer2: window 0 dumped: cube origin %lld %lld %lld (9 um), window %lld %lld %lld (2.4 um, in the cube), mu %g sd %g\n",
                                       (long long)c0[0], (long long)c0[1], (long long)c0[2], (long long)o[0], (long long)o[1], (long long)o[2], MU2, SD2);
                            }
                            tw += now() - ts, nwin++;
                            par_for_z(cn[0], wacc_range, &(wacc_j){num, den, yw, gw, P, {os[0], os[1], os[2]}, {cn[0], cn[1], cn[2]}, {o[0], o[1], o[2]}});
                            if (FINE) par_for_z(fk[0], facc_range, &(facc_j){fnum, fden, yw, gw, P, {fk[0], fk[1], fk[2]}, {foff[0], foff[1], foff[2]}, {o[0], o[1], o[2]}});
                        }
                if (FINE) {
                    const int64_t F1 = 4 * n[1], F2 = 4 * n[2];
                    for (int64_t zf = 0; zf < fk[0]; zf++)
                        for (int64_t yf = 0; yf < fk[1]; yf++)
                            for (int64_t xf = 0; xf < fk[2]; xf++) {
                                const int64_t i = (zf * fk[1] + yf) * fk[2] + xf;
                                const double v = fden[i] > 0 ? fnum[i] / fden[i] : 0;
                                fout[((4 * k0[0] + zf) * F1 + 4 * k0[1] + yf) * F2 + 4 * k0[2] + xf] = (uint8_t)lround(fmin(fmax(v, 0), 1) * 255);
                            }
                    free(fnum), free(fden);
                }
                tm2 += tw;
                /* the core into the output */
                for (int64_t z = 0; z < kn[0]; z++)
                    for (int64_t y = 0; y < kn[1]; y++)
                        for (int64_t x = 0; x < kn[2]; x++) {
                            const int64_t cz = box[0] + k0[0] + z - c0[0], cy = box[1] + k0[1] + y - c0[1], cx = box[2] + k0[2] + x - c0[2];
                            const int64_t ci = (cz * cn[1] + cy) * cn[2] + cx;
                            const double v = den[ci] > 0 ? num[ci] / den[ci] : 0;
                            out[((k0[0] + z) * n[1] + k0[1] + y) * n[2] + k0[2] + x] = (uint8_t)lround(fmin(fmax(v, 0), 1) * 255);
                        }
                free(num), free(den), free(U);
                if (PARTS) {
                    /* the core as a part (written to .tmp, then renamed: a part is whole or absent) */
                    const size_t kN = (size_t)(kn[0] * kn[1] * kn[2]);
                    uint8_t *kb = malloc(kN);
                    for (int64_t z = 0; z < kn[0]; z++)
                        for (int64_t y = 0; y < kn[1]; y++)
                            memcpy(kb + (z * kn[1] + y) * kn[2], out + ((k0[0] + z) * n[1] + k0[1] + y) * n[2] + k0[2], (size_t)kn[2]);
                    char pn[64], a1[1200], a2[1200];
                    snprintf(pn, sizeof pn, "%lld.%lld.%lld.tmp.zst", (long long)kz, (long long)ky, (long long)kx);
                    const int w = wfile(pd, pn, kb, kN);
                    free(kb);
                    if (w) return 1;
                    snprintf(a1, sizeof a1, "%s/%s", pd, pn);
                    snprintf(a2, sizeof a2, "%s/%lld.%lld.%lld.u8.zst", pd, (long long)kz, (long long)ky, (long long)kx);
                    if (rename(a1, a2)) return fprintf(stderr, "mega infer2: cannot rename %s\n", a1), 1;
                }
                ncube++;
                tcpu += now() - tc0 - tg - tw;
                printf("mega infer2: cube %lld %lld %lld (%lld x %lld x %lld at %lld %lld %lld): sr4 %d tiles %.1f s, mega2 %lld^3 -> windows %.1f s, "
                       "cpu %.1f s; %lld of %lld cubes, %.0f s\n", (long long)kz, (long long)ky, (long long)kx, (long long)cn[0], (long long)cn[1],
                       (long long)cn[2], (long long)c0[0], (long long)c0[1], (long long)c0[2], nt3[0] * nt3[1] * nt3[2], tg, (long long)os[0], tw,
                       now() - tc0 - tg - tw, (long long)(ncube + nskip), (long long)nwant, now() - t0);
                fflush(stdout);
            }
    nt_arr_close(a);
    if (nres) printf("mega infer2: %lld cores resumed from %s\n", (long long)nres, pd);
    if (wfile(od, "ink.u8.zst", out, (size_t)N)) return 1;
    char b[1024];
    const int m = snprintf(b, sizeof b,
                           "{\"ckpt\": \"%s\", \"sr4\": \"%s\", \"zarr\": \"%s\", \"origin\": [%lld, %lld, %lld], \"shape\": [%lld, %lld, %lld], \"cube\": %lld, "
                           "\"margin\": %lld, \"cube_max\": [%lld, %lld, %lld], \"rule_max\": %lld, \"p\": %lld, \"step\": %g, \"sr_tile\": %lld, \"sr_ov\": %lld, "
                           "\"slab\": %d, \"cubes\": %lld, \"skipped\": %lld, \"windows\": %lld, \"s\": %.1f}\n",
                           ck, srck, zp, (long long)box[0], (long long)box[1], (long long)box[2], (long long)n[0], (long long)n[1], (long long)n[2], (long long)C,
                           (long long)M, (long long)cmax[0], (long long)cmax[1], (long long)cmax[2], (long long)CMAX, (long long)P, step, (long long)T,
                           (long long)OV, unet2_cfg()->slab, (long long)ncube, (long long)nskip, (long long)nwin, now() - t0);
    if (wfile(od, "infer.json", b, (size_t)m)) return 1;
    if (FINE) {
        char fd[1100], fb[512];
        snprintf(fd, sizeof fd, "%s/fine", od);
        if (wfile(fd, "ink.u8.zst", fout, (size_t)(64 * N))) return 1;
        const int fm = snprintf(fb, sizeof fb, "{\"origin\": [%lld, %lld, %lld], \"shape\": [%lld, %lld, %lld], \"scale\": 4, \"ckpt\": \"%s\"}\n", (long long)box[0],
                                (long long)box[1], (long long)box[2], (long long)(4 * n[0]), (long long)(4 * n[1]), (long long)(4 * n[2]), ck);
        if (wfile(fd, "infer.json", fb, (size_t)fm)) return 1;
        free(fout);
        printf("mega infer2: the 4x ink in %s (%lld x %lld x %lld)\n", fd, (long long)(4 * n[0]), (long long)(4 * n[1]), (long long)(4 * n[2]));
    }
    printf("mega infer2: %lld cubes (%lld skipped: no data), %lld sr4 tiles %.1f s, %lld mega2 windows %.1f s, cpu %.1f s; %.1f s in all; largest cube "
           "%lld x %lld x %lld <= %lld: window rule held\n", (long long)ncube, (long long)nskip, (long long)ntile, tsr, (long long)nwin, tm2, tcpu, now() - t0,
           (long long)cmax[0], (long long)cmax[1], (long long)cmax[2], (long long)CMAX);
    free(out), free(want), free(rd), free(hn), free(gw), free(uw);
    return 0;
}
