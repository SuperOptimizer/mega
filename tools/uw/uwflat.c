/* uw flat WRDIR OUTDIR --ct ZARR [--native 4] [--wraps K0:K1] [--decim 2] [--chunk 1024] [--ramp 256] [--fibre 20] [--fibre-v 0]
           [--fibres ZARR [--fibre-scale 4]] [--iters 20] [--cg 40] [--tol 1e-4] [--ostep 4] [--depth 8] [--crop K0:K1[,K0:K1..]]
           [--max-edge 3] [--no-render]
   The whole scroll as one continuous surface, flattened with low distortion and straight fibres, rendered from the CT.

   1. Surface: the wraps of `uw wraps` (WRDIR/wNNN: tifxyz in level-0 voxels, --native per CT-level voxel; NNN = U + 500) joined end
      to end at their cut (theta 0) into one strip: rows z, columns the spiral's columns. Which wrap edge meets which is measured, not
      assumed: the median 3D gap of (last column of k, first of k+1) against (first of k, last of k+1); the smaller order is walked, every
      seam's gap reported. u0(c) = the cumulative median (over rows) 3D distance between consecutive strip columns (arc length, continuous
      across the seams), v0(r) = z: the frame T every chunk starts from and is placed by.
   2. Fibres: per wrap the render WRDIR/wNNN.pgm (`uw wraps --ct`, --up px per vertex) gives the papyrus fibre direction by its structure
      tensor (Scharr gradients, tensor smoothed over +-2 px, at 2 px per vertex): the near-horizontal ones (|phi| < 35 deg in the grid
      parameterisation) and the near-vertical ones (|phi| > 55 deg) separately, as double-angle window means over +-8 px; per lattice vertex
      an angle and a confidence (the resultant's length, 0..1). A triangle's fibre is that direction pushed through the grid's affine map
      to 3D (a tangent of the surface) and expressed in the triangle's frame.
   3. Flattening: SLIM (Rabinovich et al. 2017; ported from ufsm's src/flatten.c: symmetric Dirichlet, closed-form 2x2 SVD, Jacobi-CG
      global step, flip-free line search, multilevel lattices every D, 2D, 4D, .. grid vertices) plus a fibre term
      lam_h sum_t A_t c_t ((J_t f_t)_v)^2 (+ lam_v for the vertical fibres' u): quadratic in the map, so it joins SLIM's linear system
      exactly. Chunks of S + 2 R lattice columns every S (full height) are flattened independently (all connected components), each
      component translated (rotated too without a fibre term) onto T, and blended over ramps of 2 R columns (a partition of unity).
   4. Render: the flattened mesh rasterised on a uv grid of pitch --ostep CT voxels; per pixel its strip-grid position -> 3D point
      (bilinear in the strip grid), the CT along the surface normal: the brightest mean of 3 within +-depth voxels (as `uw wraps --depth`),
      read in z bands. OUTDIR/flat.png (and flat.pgm when it fits), OUTDIR/crop.png and OUTDIR/before_crop.png (--crop wraps: the same
      wraps flattened and as `uw wraps` rendered them, at the same pitch).
   5. Metrics: distortion of the before map B (column pitch 4 CT voxels per column, as the renders), of T and of the result: angle
      distortion s1 / s2 and area distortion s1 s2 (area-weighted median, p95); the fibres' angle to u in each map (model, area x
      confidence weighted median / p95 / rms of |angle|); the same measured on the images (structure tensor, before vs after); wall time
      and peak RSS. */
#include "uwzarr.h"
#include "uwpar.h"
#include <dirent.h>
#include <math.h>
#include <pthread.h>
#include <limits.h>
#include <unistd.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <zlib.h>
#include <zstd.h>

static double fl_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static double fl_rss_gb(void)
{
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return (double)u.ru_maxrss / 1048576.0;
}
static int NTH = 16;

/* ---- a static parallel for: f(ctx, lo, hi, tid) over [0, n) in nt contiguous parts (>= grain items each) ---- */
enum { PF_MAX = 64 };
typedef void (*pf_fn)(void *ctx, long lo, long hi, int tid);
typedef struct { pf_fn f; void *ctx; long n; int nt, tid; } pf_arg;
static void *pf_run(void *a)
{
    pf_arg *p = a;
    p->f(p->ctx, p->n * p->tid / p->nt, p->n * (p->tid + 1) / p->nt, p->tid);
    return nullptr;
}
static void parfor_g(long n, int nt, long grain, pf_fn f, void *ctx)
{
    if (nt > PF_MAX) nt = PF_MAX;
    if (grain > 0 && nt > n / grain) nt = (int)(n / grain);
    if (nt <= 1) { f(ctx, 0, n, 0); return; }
    pthread_t th[PF_MAX];
    pf_arg a[PF_MAX];
    for (int t = 0; t < nt; t++) a[t] = (pf_arg){f, ctx, n, nt, t};
    for (int t = 1; t < nt; t++) pthread_create(&th[t], nullptr, pf_run, &a[t]);
    pf_run(&a[0]);
    for (int t = 1; t < nt; t++) pthread_join(th[t], nullptr);
}
static void parfor(long n, int nt, pf_fn f, void *ctx) { parfor_g(n, nt, 16384, f, ctx); }

/* ---- files ---- */
static float *tiff_read_f32(const char *path, int *w, int *h)   /* a baseline little-endian TIFF, uncompressed float32, in strips */
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long L = ftell(f);
    rewind(f);
    uint8_t *b = malloc((size_t)L);
    if (!b || fread(b, 1, (size_t)L, f) != (size_t)L) return fclose(f), free(b), nullptr;
    fclose(f);
    uint32_t ifd, W = 0, H = 0, off = 0, bps = 0, comp = 1, nstrip = 1, cnto = 0;
    if (L < 16 || b[0] != 'I' || b[1] != 'I') return free(b), nullptr;
    memcpy(&ifd, b + 4, 4);
    if ((long)ifd + 2 > L) return free(b), nullptr;
    uint16_t n;
    memcpy(&n, b + ifd, 2);
    for (int i = 0; i < n && (long)ifd + 2 + 12 * (i + 1) <= L; i++) {
        const uint8_t *e = b + ifd + 2 + 12 * i;
        uint16_t tag, type;
        uint32_t cnt, val;
        memcpy(&tag, e, 2), memcpy(&type, e + 2, 2), memcpy(&cnt, e + 4, 4), memcpy(&val, e + 8, 4);
        if (type == 3) val &= 0xffff;
        if (tag == 256) W = val;
        else if (tag == 257) H = val;
        else if (tag == 258) bps = val;
        else if (tag == 259) comp = val;
        else if (tag == 273) off = val, nstrip = cnt;
        else if (tag == 279) cnto = val;
    }
    if (!W || !H || bps != 32 || comp != 1) return free(b), nullptr;
    const size_t tot = (size_t)W * H * 4;
    float *v = malloc(tot);
    if (!v) return free(b), nullptr;
    if (nstrip == 1) {
        if ((long)off + (long)tot > L) return free(b), free(v), nullptr;
        memcpy(v, b + off, tot);
    } else {   /* off and cnto point at the strips' offsets and byte counts (LONG each) */
        size_t at = 0;
        for (uint32_t k = 0; k < nstrip; k++) {
            uint32_t so, sc;
            if ((long)off + 4 * (long)(k + 1) > L || (long)cnto + 4 * (long)(k + 1) > L) return free(b), free(v), nullptr;
            memcpy(&so, b + off + 4 * k, 4), memcpy(&sc, b + cnto + 4 * k, 4);
            if ((long)so + (long)sc > L || at + sc > tot) return free(b), free(v), nullptr;
            memcpy((uint8_t *)v + at, b + so, sc), at += sc;
        }
        if (at != tot) return free(b), free(v), nullptr;
    }
    free(b);
    *w = (int)W, *h = (int)H;
    return v;
}
static uint8_t *pgm_read(const char *path, int *w, int *h)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    int mx;
    if (fscanf(f, "P5 %d %d %d", w, h, &mx) != 3 || mx != 255) return fclose(f), nullptr;
    fgetc(f);
    const size_t n = (size_t)*w * (size_t)*h;
    uint8_t *v = malloc(n);
    if (!v || fread(v, 1, n, f) != n) return fclose(f), free(v), nullptr;
    fclose(f);
    return v;
}
static int png_write(const char *path, const uint8_t *v, long w, long h, long stride)   /* 8-bit grey, zlib level 6 */
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    static const uint8_t sig[8] = {137, 'P', 'N', 'G', 13, 10, 26, 10};
    fwrite(sig, 1, 8, f);
#define PUT32(p, x) ((p)[0] = (uint8_t)((x) >> 24), (p)[1] = (uint8_t)((x) >> 16), (p)[2] = (uint8_t)((x) >> 8), (p)[3] = (uint8_t)(x))
    uint8_t hd[25];
    PUT32(hd, 13u);
    memcpy(hd + 4, "IHDR", 4);
    PUT32(hd + 8, (uint32_t)w);
    PUT32(hd + 12, (uint32_t)h);
    hd[16] = 8, hd[17] = 0, hd[18] = 0, hd[19] = 0, hd[20] = 0;
    uint32_t crc = (uint32_t)crc32(0, hd + 4, 17);
    PUT32(hd + 21, crc);
    fwrite(hd, 1, 25, f);
    z_stream zs;
    memset(&zs, 0, sizeof zs);
    deflateInit(&zs, 6);
    const size_t CH = 1 << 20;
    uint8_t *ob = malloc(CH + 12), *row = malloc((size_t)w + 1);
    for (long r = 0; r <= h; r++) {
        if (r < h) row[0] = 0, memcpy(row + 1, v + (size_t)r * (size_t)stride, (size_t)w), zs.next_in = row, zs.avail_in = (uInt)(w + 1);
        else zs.next_in = nullptr, zs.avail_in = 0;
        int rc;
        do {
            zs.next_out = ob + 8, zs.avail_out = (uInt)CH;
            rc = deflate(&zs, r < h ? Z_NO_FLUSH : Z_FINISH);
            const uint32_t got = (uint32_t)(CH - zs.avail_out);
            if (got) {
                PUT32(ob, got);
                memcpy(ob + 4, "IDAT", 4);
                crc = (uint32_t)crc32(0, ob + 4, got + 4);
                PUT32(ob + 8 + got, crc);
                fwrite(ob, 1, got + 12, f);
            }
        } while (zs.avail_out == 0 || (r == h && rc != Z_STREAM_END));
    }
    deflateEnd(&zs);
    uint8_t ie[12] = {0, 0, 0, 0, 'I', 'E', 'N', 'D'};
    crc = (uint32_t)crc32(0, ie + 4, 4);
    PUT32(ie + 8, crc);
    fwrite(ie, 1, 12, f);
#undef PUT32
    free(ob), free(row);
    return fclose(f);
}

/* ---- fibre orientation fields of an image (structure tensor) ---- */
typedef struct { int w, h; float *p[6]; } ofield;   /* window means of (c cos 2a, c sin 2a, c): H (a = phi), V (a = phi -+ 90 deg) */
typedef struct { float *p; int w, h, r; float *tmp; } boxjob;
static void k_boxrow(void *c, long lo, long hi, int tid)
{
    (void)tid;
    boxjob *J = c;
    const int w = J->w, r = J->r;
    float *line = malloc(sizeof *line * (size_t)w);
    for (long y = lo; y < hi; y++) {
        float *p = J->p + (size_t)y * (size_t)w;
        double s = 0;
        for (int x = 0; x < r && x < w; x++) s += p[x];
        for (int x = 0; x < w; x++) {
            if (x + r < w) s += p[x + r];
            if (x - r - 1 >= 0) s -= p[x - r - 1];
            line[x] = (float)s;
        }
        memcpy(p, line, sizeof *line * (size_t)w);
    }
    free(line);
}
static void k_boxcol(void *c, long lo, long hi, int tid)   /* columns [lo, hi): a running row-vector sum, rows written to tmp */
{
    (void)tid;
    boxjob *J = c;
    const int w = J->w, h = J->h, r = J->r;
    const long n = hi - lo;
    double *acc = calloc((size_t)n, sizeof *acc);
    for (int y = 0; y < r && y < h; y++)
        for (long x = 0; x < n; x++) acc[x] += J->p[(size_t)y * (size_t)w + (size_t)(lo + x)];
    for (int y = 0; y < h; y++) {
        if (y + r < h)
            for (long x = 0; x < n; x++) acc[x] += J->p[(size_t)(y + r) * (size_t)w + (size_t)(lo + x)];
        if (y - r - 1 >= 0)
            for (long x = 0; x < n; x++) acc[x] -= J->p[(size_t)(y - r - 1) * (size_t)w + (size_t)(lo + x)];
        for (long x = 0; x < n; x++) J->tmp[(size_t)y * (size_t)w + (size_t)(lo + x)] = (float)acc[x];
    }
    free(acc);
}
static void box_mean(float *p, int w, int h, int r, float *tmp)   /* (2r+1)^2 box mean in place (outside: 0) */
{
    boxjob J = {p, w, h, r, tmp};
    parfor_g(h, NTH, 64, k_boxrow, &J);
    parfor_g(w, NTH, 64, k_boxcol, &J);
    const float s = 1.0f / (float)((2 * r + 1) * (2 * r + 1));
    for (size_t i = 0; i < (size_t)w * (size_t)h; i++) p[i] = tmp[i] * s;
}
typedef struct { const uint8_t *img; int W, H, ds, w, h; float *D, *t[3], *o[6]; } ofjob;
static void k_down(void *c, long lo, long hi, int tid)
{
    (void)tid;
    ofjob *J = c;
    for (long y = lo; y < hi; y++)
        for (int x = 0; x < J->w; x++) {
            int s = 0, ok = 1;
            for (int a = 0; a < J->ds; a++)
                for (int b = 0; b < J->ds; b++) {
                    const uint8_t v = J->img[(size_t)(y * J->ds + a) * (size_t)J->W + (size_t)(x * J->ds + b)];
                    ok &= v != 0, s += v;
                }
            J->D[(size_t)y * (size_t)J->w + (size_t)x] = ok ? (float)s / (float)(J->ds * J->ds) : -1.0f;
        }
}
static void k_grad(void *c, long lo, long hi, int tid)
{
    (void)tid;
    ofjob *J = c;
    const int w = J->w, h = J->h;
    for (long y = lo; y < hi; y++)
        for (int x = 0; x < w; x++) {
            const size_t i = (size_t)y * (size_t)w + (size_t)x;
            J->t[0][i] = J->t[1][i] = J->t[2][i] = 0;
            if (y < 1 || x < 1 || y >= h - 1 || x >= w - 1) continue;
            float q[3][3];
            int ok = 1;
            for (int a = -1; a <= 1; a++)
                for (int b = -1; b <= 1; b++) ok &= (q[a + 1][b + 1] = J->D[i + (size_t)((long)a * w + b)]) >= 0;
            if (!ok) continue;
            const float gx = (3 * (q[0][2] - q[0][0]) + 10 * (q[1][2] - q[1][0]) + 3 * (q[2][2] - q[2][0])) / 32;
            const float gy = (3 * (q[2][0] - q[0][0]) + 10 * (q[2][1] - q[0][1]) + 3 * (q[2][2] - q[0][2])) / 32;
            J->t[0][i] = gx * gx, J->t[1][i] = gx * gy, J->t[2][i] = gy * gy;
        }
}
static void k_orient(void *c, long lo, long hi, int tid)
{
    (void)tid;
    ofjob *J = c;
    for (long i = lo; i < hi; i++) {
        const double a = J->t[0][i], b = J->t[1][i], d = J->t[2][i], tr = a + d;
        for (int k = 0; k < 6; k++) J->o[k][i] = 0;
        if (!(tr > 1e-6)) continue;
        const double dl = sqrt((a - d) * (a - d) + 4 * b * b), coh = (dl / tr) * (dl / tr);
        double phi = 0.5 * atan2(2 * b, a - d) + M_PI / 2;   /* the gradient's direction + 90 deg: the fibre, in (-pi/2, pi/2] */
        if (phi > M_PI / 2) phi -= M_PI;
        const double ap = fabs(phi);
        if (ap < 35 * M_PI / 180) J->o[0][i] = (float)(coh * cos(2 * phi)), J->o[1][i] = (float)(coh * sin(2 * phi)), J->o[2][i] = (float)coh;
        else if (ap > 55 * M_PI / 180) {
            const double ps = phi > 0 ? phi - M_PI / 2 : phi + M_PI / 2;
            J->o[3][i] = (float)(coh * cos(2 * ps)), J->o[4][i] = (float)(coh * sin(2 * ps)), J->o[5][i] = (float)coh;
        }
    }
}
/* the orientation field of a u8 image (0: no data), downsampled ds x (box), tensor smoothed over +-r1, window +-r2 (downsampled px) */
static int ofield_build(const uint8_t *img, int W, int H, int ds, int r1, int r2, ofield *o)
{
    memset(o, 0, sizeof *o);
    ofjob J = {img, W, H, ds, W / ds, H / ds, nullptr, {nullptr}, {nullptr}};
    const size_t n = (size_t)J.w * (size_t)J.h;
    if (J.w < 4 || J.h < 4) return -1;
    J.D = malloc(n * 4);
    float *tmp = malloc(n * 4);
    for (int k = 0; k < 3; k++) J.t[k] = malloc(n * 4);
    for (int k = 0; k < 6; k++) J.o[k] = malloc(n * 4);
    parfor_g(J.h, NTH, 16, k_down, &J);
    parfor_g(J.h, NTH, 16, k_grad, &J);
    for (int k = 0; k < 3; k++) box_mean(J.t[k], J.w, J.h, r1, tmp);
    parfor((long)n, NTH, k_orient, &J);
    for (int k = 0; k < 6; k++) box_mean(J.o[k], J.w, J.h, r2, tmp);
    free(J.D), free(tmp);
    for (int k = 0; k < 3; k++) free(J.t[k]);
    o->w = J.w, o->h = J.h;
    for (int k = 0; k < 6; k++) o->p[k] = J.o[k];
    return 0;
}
static void ofield_free(ofield *o)
{
    for (int k = 0; k < 6; k++) free(o->p[k]);
    memset(o, 0, sizeof *o);
}
/* the H (v = 0) or V (v = 1) fibre angle at a downsampled pixel: phi (H: from +x; V: from +y, so the direction is (-sin, cos)... see
   use) and its confidence = the resultant's length (0..1) */
static void ofield_at(const ofield *o, int x, int y, int v, double *ang, double *conf)
{
    *ang = 0, *conf = 0;
    if (x < 0 || y < 0 || x >= o->w || y >= o->h) return;
    const size_t i = (size_t)y * (size_t)o->w + (size_t)x;
    const double cc = o->p[3 * v][i], ss = o->p[3 * v + 1][i];
    *conf = hypot(cc, ss), *ang = 0.5 * atan2(ss, cc);
}

/* ---- the strip: every wrap's vertex grid joined at the cut ---- */
typedef struct {
    int nw, R, SW;
    int *num, *wd, *c0;   /* per walked wrap: its dir number (U + 500), width, first strip column */
    float *X, *Y, *Z;     /* R x SW, [r SW + c], CT-level voxel coordinates (voxel centres at integers), NaN: none */
    double *U;            /* per strip column: arc length (CT voxels) */
    int *wof;             /* per strip column: walked wrap index */
} strip;
typedef struct { int num, w, h; float *x, *y, *z; } wload;
static int cmpint(const void *a, const void *b) { return (*(const int *)a > *(const int *)b) - (*(const int *)a < *(const int *)b); }
static int cmpdbl(const void *a, const void *b) { return (*(const double *)a > *(const double *)b) - (*(const double *)a < *(const double *)b); }
static double col_gap(const wload *a, int ca, const wload *b, int cb)   /* median over rows of the 3D distance of two columns */
{
    const int R = a->h < b->h ? a->h : b->h;
    double *d = malloc(sizeof *d * (size_t)R);
    int n = 0;
    for (int r = 0; r < R; r++) {
        const size_t i = (size_t)r * (size_t)a->w + (size_t)ca, j = (size_t)r * (size_t)b->w + (size_t)cb;
        if (isfinite(a->z[i]) && isfinite(b->z[j])) d[n++] = sqrt((double)(a->x[i] - b->x[j]) * (a->x[i] - b->x[j]) + (double)(a->y[i] - b->y[j]) * (a->y[i] - b->y[j]) + (double)(a->z[i] - b->z[j]) * (a->z[i] - b->z[j]));
    }
    double m = NAN;
    if (n >= 16) qsort(d, (size_t)n, sizeof *d, cmpdbl), m = d[n / 2];
    free(d);
    return m;
}
static int strip_load(const char *dir, double nat, int k0, int k1, strip *S)
{
    memset(S, 0, sizeof *S);
    DIR *dp = opendir(dir);
    if (!dp) return -1;
    int *nums = nullptr, nn = 0;
    for (struct dirent *e; (e = readdir(dp));) {
        int k;
        char tail;
        if (e->d_name[0] == 'w' && strlen(e->d_name) == 4 && sscanf(e->d_name, "w%3d%c", &k, &tail) == 1 && k >= k0 && k <= k1) nums = realloc(nums, sizeof *nums * (size_t)(nn + 1)), nums[nn++] = k;
    }
    closedir(dp);
    qsort(nums, (size_t)nn, sizeof *nums, cmpint);
    wload *L = calloc((size_t)nn, sizeof *L);
    int nl = 0, R = 0;
    for (int i = 0; i < nn; i++) {
        char p[1200];
        wload *w = &L[nl];
        int ww[3], hh[3];
        snprintf(p, sizeof p, "%s/w%03d/x.tif", dir, nums[i]), w->x = tiff_read_f32(p, &ww[0], &hh[0]);
        snprintf(p, sizeof p, "%s/w%03d/y.tif", dir, nums[i]), w->y = tiff_read_f32(p, &ww[1], &hh[1]);
        snprintf(p, sizeof p, "%s/w%03d/z.tif", dir, nums[i]), w->z = tiff_read_f32(p, &ww[2], &hh[2]);
        if (!w->x || !w->y || !w->z || ww[0] != ww[1] || ww[0] != ww[2] || hh[0] != hh[1] || hh[0] != hh[2]) {
            fprintf(stderr, "uw flat: skipping w%03d (unreadable tifxyz)\n", nums[i]);
            free(w->x), free(w->y), free(w->z);
            continue;
        }
        if (R && hh[0] != R) return fprintf(stderr, "uw flat: w%03d has %d rows, not %d\n", nums[i], hh[0], R), -1;
        R = hh[0], w->w = ww[0], w->h = hh[0], w->num = nums[i];
        long nv = 0;
        for (size_t q = 0; q < (size_t)w->w * (size_t)R; q++) {
            if (!(w->z[q] >= 0) || !isfinite(w->x[q]) || !isfinite(w->y[q])) w->x[q] = w->y[q] = w->z[q] = NAN;
            else w->x[q] = (float)(w->x[q] / nat - 0.5), w->y[q] = (float)(w->y[q] / nat - 0.5), w->z[q] = (float)(w->z[q] / nat - 0.5), nv++;
        }
        if (nv < 100) {
            free(w->x), free(w->y), free(w->z);
            continue;
        }
        nl++;
    }
    free(nums);
    if (nl < 1) return fprintf(stderr, "uw flat: no wraps in %s\n", dir), -1;
    /* the seam order: forward (last column of wrap i meets the first of i + 1) or backward (first of i meets last of i + 1) */
    double sf = 0, sb = 0;
    int nf = 0, nb = 0;
    double *gf = malloc(sizeof *gf * (size_t)nl), *gb = malloc(sizeof *gb * (size_t)nl), *pitch = malloc(sizeof *pitch * (size_t)nl);
    for (int i = 0; i < nl; i++) {
        pitch[i] = L[i].w > 2 ? col_gap(&L[i], L[i].w / 2, &L[i], L[i].w / 2 + 1) : NAN;
        if (i + 1 >= nl) { gf[i] = gb[i] = NAN; continue; }
        gf[i] = col_gap(&L[i], L[i].w - 1, &L[i + 1], 0), gb[i] = col_gap(&L[i], 0, &L[i + 1], L[i + 1].w - 1);
        if (isfinite(gf[i]) && isfinite(gb[i])) sf += log(gf[i] + 0.1), sb += log(gb[i] + 0.1), nf++, nb++;
    }
    const int fwd = nf == 0 || sf <= sb;
    printf("uw flat: %d wraps w%03d .. w%03d, %d rows; seam order %s (geometric mean gap %.2f vs %.2f CT voxels over %d seams)\n", nl, L[0].num, L[nl - 1].num, R,
           fwd ? "forward: last column of wrap k meets the first of k+1" : "backward: first column of wrap k meets the last of k+1", nf ? exp(sf / nf) - 0.1 : NAN,
           nb ? exp(sb / nb) - 0.1 : NAN, nf);
    S->nw = nl, S->R = R;
    S->num = malloc(sizeof(int) * (size_t)nl), S->wd = malloc(sizeof(int) * (size_t)nl), S->c0 = malloc(sizeof(int) * (size_t)nl);
    int SW = 0;
    for (int i = 0; i < nl; i++) SW += L[i].w;
    S->SW = SW;
    const size_t N = (size_t)SW * (size_t)R;
    S->X = malloc(N * 4), S->Y = malloc(N * 4), S->Z = malloc(N * 4), S->U = malloc(sizeof(double) * (size_t)SW), S->wof = malloc(sizeof(int) * (size_t)SW);
    if (!S->X || !S->Y || !S->Z) return fprintf(stderr, "uw flat: no memory for the strip\n"), -1;
    printf("uw flat: seams (walk order; gap = median 3D distance across the cut, CT voxels; pitch = the wrap's median column pitch):\n");
    int c = 0;
    long long nvalid = 0;
    for (int s = 0; s < nl; s++) {
        const int i = fwd ? s : nl - 1 - s;
        const wload *w = &L[i];
        S->num[s] = w->num, S->wd[s] = w->w, S->c0[s] = c;
        long long nv = 0;
        for (int r = 0; r < R; r++)
            for (int j = 0; j < w->w; j++) {
                const size_t o = (size_t)r * (size_t)SW + (size_t)(c + j), q = (size_t)r * (size_t)w->w + (size_t)j;
                S->X[o] = w->x[q], S->Y[o] = w->y[q], S->Z[o] = w->z[q], nv += isfinite(w->z[q]);
            }
        for (int j = 0; j < w->w; j++) S->wof[c + j] = s;
        nvalid += nv;
        const double gap = s + 1 < nl ? (fwd ? gf[i] : gb[i - 1]) : NAN;
        printf("  w%03d: %5d columns, coverage %.3f, pitch %.2f, seam gap to the next %.2f\n", w->num, w->w, (double)nv / ((double)w->w * R), pitch[i], gap);
        c += w->w;
    }
    printf("uw flat: strip %d columns x %d rows, coverage %.3f (%lld vertices)\n", SW, R, (double)nvalid / ((double)N), nvalid);
    for (int i = 0; i < nl; i++) free(L[i].x), free(L[i].y), free(L[i].z);
    free(L), free(gf), free(gb), free(pitch);
    /* u0: cumulative median column-to-column distance (a column pair with < 16 common rows: the previous pitch) */
    S->U[0] = 0;
    double last = 4;
    double *d = malloc(sizeof *d * (size_t)R);
    for (int j = 1; j < SW; j++) {
        int n = 0;
        for (int r = 0; r < R; r++) {
            const size_t a = (size_t)r * (size_t)SW + (size_t)j, b = a - 1;
            if (isfinite(S->Z[a]) && isfinite(S->Z[b]))
                d[n++] = sqrt((double)(S->X[a] - S->X[b]) * (S->X[a] - S->X[b]) + (double)(S->Y[a] - S->Y[b]) * (S->Y[a] - S->Y[b]) + (double)(S->Z[a] - S->Z[b]) * (S->Z[a] - S->Z[b]));
        }
        if (n >= 16) qsort(d, (size_t)n, sizeof *d, cmpdbl), last = d[n / 2];
        S->U[j] = S->U[j - 1] + last;
    }
    free(d);
    printf("uw flat: arc length %.0f CT voxels (%.1f mm at 9.6 um), mean column pitch %.3f\n", S->U[SW - 1], S->U[SW - 1] * 9.596e-3, S->U[SW - 1] / (SW - 1));
    return 0;
}

/* ---- per-lattice fibre field from the wrap renders ---- */
typedef struct { int LW, LH, D0; float *fh, *ch, *fv, *cv; } fibres;   /* angle in the grid parameterisation (column, row), confidence */
static int fibres_from_renders(const strip *S, const char *dir, int D0, fibres *F)
{
    F->D0 = D0, F->LW = (S->SW - 1) / D0 + 1, F->LH = (S->R - 1) / D0 + 1;
    const size_t n = (size_t)F->LW * (size_t)F->LH;
    F->fh = calloc(n, 4), F->ch = calloc(n, 4), F->fv = calloc(n, 4), F->cv = calloc(n, 4);
    int got = 0;
    for (int s = 0; s < S->nw; s++) {
        char p[1200];
        snprintf(p, sizeof p, "%s/w%03d.pgm", dir, S->num[s]);
        int W, H;
        uint8_t *img = pgm_read(p, &W, &H);
        if (!img) continue;
        const int up = W / S->wd[s];
        if (up < 1 || W != up * S->wd[s] || H != up * S->R) {
            fprintf(stderr, "uw flat: %s is %d x %d, not a multiple of %d x %d\n", p, W, H, S->wd[s], S->R);
            free(img);
            continue;
        }
        const int ds = up >= 2 ? up / 2 : 1;   /* 2 px per vertex */
        ofield o;
        if (ofield_build(img, W, H, ds, 2, 8, &o)) { free(img); continue; }
        free(img);
        got++;
        for (int J = (S->c0[s] + D0 - 1) / D0; J * D0 < S->c0[s] + S->wd[s] && J < F->LW; J++) {
            const int cl = J * D0 - S->c0[s];
            for (int I = 0; I < F->LH; I++) {
                const int r = I * D0;
                const int x = (int)lround(((cl + 0.5) * up) / ds - 0.5), y = (int)lround(((r + 0.5) * up) / ds - 0.5);
                double a, c;
                const size_t li = (size_t)I * (size_t)F->LW + (size_t)J;
                ofield_at(&o, x, y, 0, &a, &c), F->fh[li] = (float)a, F->ch[li] = (float)c;
                ofield_at(&o, x, y, 1, &a, &c), F->fv[li] = (float)a, F->cv[li] = (float)c;
            }
        }
        ofield_free(&o);
    }
    double sh = 0, sv = 0;
    for (size_t i = 0; i < n; i++) sh += F->ch[i], sv += F->cv[i];
    printf("uw flat: fibre field from %d renders: mean confidence H %.3f V %.3f (lattice %d x %d, every %d vertices)\n", got, sh / (double)n, sv / (double)n, F->LW, F->LH, D0);
    return got ? 0 : -1;
}

/* The fibre field from a fibre prediction zarr (the lasagna fibres: v2 [6, z, y, x] u8, channels presence, nx, ny, ...; nx, ny
   = (b - 128) / 127 and nz = sqrt(1 - nx^2 - ny^2), axial). fsc: its voxel in CT voxels (4: level 4 against CT level 2). At each
   lattice point the nearest fibre voxel's direction is solved into the grid's (column, row) tangents (least squares); the angle
   sorts it H (|a| < 35 deg) or V (|a| > 55 deg); its weight is presence x the in-plane fraction of the direction. Double-angle
   means over 3 x 3 lattice points give angle and confidence, as from the renders. Read in blocks of 64 lattice columns, in parallel. */
/* nwc main since f163ca3b; weak, so uw still links against an older nwc pin (then --fibres says it cannot) */
extern nt_arr *nt_arr_open_channel(const char *path, int ch) __attribute__((weak));
typedef struct { const strip *S; fibres *F; const char *path; double fsc; int D0, BL, nr; float *o[6]; _Atomic long nin, nh, nv; } fzjob;
static void fz_block(fzjob *X, nt_arr *const *A, int64_t k)   /* lattice columns [k BL, (k + 1) BL) */
{
    const int J0 = (int)k * X->BL;
    const int J1 = J0 + X->BL > X->F->LW ? X->F->LW : J0 + X->BL;
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    for (int I = 0; I < X->F->LH; I++)
        for (int J = J0; J < J1; J++) {
            const size_t i = (size_t)I * X->D0 * (size_t)X->S->SW + (size_t)J * X->D0;
            if (!isfinite(X->S->Z[i])) continue;
            const double q[3] = {X->S->X[i], X->S->Y[i], X->S->Z[i]};
            for (int d = 0; d < 3; d++) lo[d] = fmin(lo[d], q[d]), hi[d] = fmax(hi[d], q[d]);
        }
    if (lo[0] > hi[0]) return;
    int64_t b0[3], bn[3];   /* the block in fibre voxels, [z, y, x] */
    for (int d = 0; d < 3; d++) {
        const int64_t a = (int64_t)floor((lo[d] + 0.5) / X->fsc - 0.5) - 1, b = (int64_t)ceil((hi[d] + 0.5) / X->fsc - 0.5) + 1;
        b0[2 - d] = a, bn[2 - d] = b - a + 1;
    }
    const size_t nb = (size_t)(bn[0] * bn[1] * bn[2]);
    uint8_t *V[3];
    for (int c = 0; c < 3; c++) {
        V[c] = malloc(nb);
        const int64_t cr[6] = {b0[0], b0[1], b0[2], bn[0], bn[1], bn[2]};
        if (!A[c] || nt_arr_read(A[c], cr, NT_D_U8, V[c])) memset(V[c], 0, nb);
    }
    for (int I = 0; I < X->F->LH; I++)
        for (int J = J0; J < J1; J++) {
            const int r = I * X->D0, cl = J * X->D0;
            const size_t i = (size_t)r * (size_t)X->S->SW + (size_t)cl;
            if (!isfinite(X->S->Z[i])) continue;
            const int ca = cl > 0 && isfinite(X->S->Z[i - 1]) ? cl - 1 : cl, cb = cl + 1 < X->S->SW && isfinite(X->S->Z[i + 1]) ? cl + 1 : cl;
            const int ra = r > 0 && isfinite(X->S->Z[i - (size_t)X->S->SW]) ? r - 1 : r, rb = r + 1 < X->S->R && isfinite(X->S->Z[i + (size_t)X->S->SW]) ? r + 1 : r;
            if (ca == cb || ra == rb) continue;
            const size_t ia = (size_t)r * (size_t)X->S->SW + (size_t)ca, ib = (size_t)r * (size_t)X->S->SW + (size_t)cb;
            const size_t ja = (size_t)ra * (size_t)X->S->SW + (size_t)cl, jb = (size_t)rb * (size_t)X->S->SW + (size_t)cl;
            const double Pc[3] = {(X->S->X[ib] - X->S->X[ia]) / (cb - ca), (X->S->Y[ib] - X->S->Y[ia]) / (cb - ca), (X->S->Z[ib] - X->S->Z[ia]) / (cb - ca)};
            const double Pr[3] = {(X->S->X[jb] - X->S->X[ja]) / (rb - ra), (X->S->Y[jb] - X->S->Y[ja]) / (rb - ra), (X->S->Z[jb] - X->S->Z[ja]) / (rb - ra)};
            const double q[3] = {X->S->X[i], X->S->Y[i], X->S->Z[i]};
            int64_t v[3];
            for (int d = 0; d < 3; d++) v[2 - d] = (int64_t)lround((q[d] + 0.5) / X->fsc - 0.5) - b0[2 - d];
            if (v[0] < 0 || v[1] < 0 || v[2] < 0 || v[0] >= bn[0] || v[1] >= bn[1] || v[2] >= bn[2]) continue;
            const size_t vi = (size_t)((v[0] * bn[1] + v[1]) * bn[2] + v[2]);
            const double pr = V[0][vi] / 255.0;
            if (!(pr > 0)) continue;
            const double dx = (V[1][vi] - 128) / 127.0, dy = (V[2][vi] - 128) / 127.0, dz2 = 1 - dx * dx - dy * dy, dv[3] = {dx, dy, dz2 > 0 ? sqrt(dz2) : 0};
            /* least squares: [Pc Pr] (qc, qr) = dv */
            const double a11 = Pc[0] * Pc[0] + Pc[1] * Pc[1] + Pc[2] * Pc[2], a12 = Pc[0] * Pr[0] + Pc[1] * Pr[1] + Pc[2] * Pr[2], a22 = Pr[0] * Pr[0] + Pr[1] * Pr[1] + Pr[2] * Pr[2];
            const double b1 = Pc[0] * dv[0] + Pc[1] * dv[1] + Pc[2] * dv[2], b2 = Pr[0] * dv[0] + Pr[1] * dv[1] + Pr[2] * dv[2], det = a11 * a22 - a12 * a12;
            if (!(fabs(det) > 1e-9)) continue;
            const double qc = (a22 * b1 - a12 * b2) / det, qr = (a11 * b2 - a12 * b1) / det;
            double pj[3], pl = 0, dl = 0;
            for (int d = 0; d < 3; d++) pj[d] = Pc[d] * qc + Pr[d] * qr, pl += pj[d] * pj[d], dl += dv[d] * dv[d];
            const double w = pr * (dl > 0 ? sqrt(pl / dl) : 0);
            double a = atan2(qr, qc);   /* in (column, row); axial: fold to (-90, 90] */
            if (a > M_PI / 2) a -= M_PI;
            if (a <= -M_PI / 2) a += M_PI;
            const size_t li = (size_t)I * (size_t)X->F->LW + (size_t)J;
            X->nin++;
            if (fabs(a) < 35 * M_PI / 180) X->o[0][li] = (float)(w * cos(2 * a)), X->o[1][li] = (float)(w * sin(2 * a)), X->o[2][li] = (float)w, X->nh++;
            else if (fabs(a) > 55 * M_PI / 180) {
                const double b = a > 0 ? a - M_PI / 2 : a + M_PI / 2;   /* V: measured from +row, as the renders' */
                X->o[3][li] = (float)(w * cos(2 * b)), X->o[4][li] = (float)(w * sin(2 * b)), X->o[5][li] = (float)w, X->nv++;
            }
        }
    for (int c = 0; c < 3; c++) free(V[c]);
}
static void fz_range(int64_t r, void *arg)   /* one thread: a run of adjacent blocks on its own arrays, whose chunk caches they share */
{
    fzjob *X = arg;
    const int64_t nb = (X->F->LW + X->BL - 1) / X->BL, k0 = r * nb / X->nr, k1 = (r + 1) * nb / X->nr;
    nt_arr *A[3];
    for (int c = 0; c < 3; c++)
        if ((A[c] = nt_arr_open_channel(X->path, c))) nt_arr_cache(A[c], (int64_t)128 << 20);
    for (int64_t k = k0; k < k1; k++) fz_block(X, A, k);
    for (int c = 0; c < 3; c++)
        if (A[c]) nt_arr_close(A[c]);
}
static int fibres_from_zarr(const strip *S, const char *path, double fsc, int D0, fibres *F)
{
    if (!nt_arr_open_channel) {
        fprintf(stderr, "uw flat: this nwc has no nt_arr_open_channel (nwc main f163ca3b on): no --fibres\n");
        return -1;
    }
    F->D0 = D0, F->LW = (S->SW - 1) / D0 + 1, F->LH = (S->R - 1) / D0 + 1;
    const size_t n = (size_t)F->LW * (size_t)F->LH;
    nt_arr *A0 = nt_arr_open_channel(path, 0);
    if (!A0) {
        fprintf(stderr, "uw flat: cannot open %s\n", path);
        return -1;
    }
    nt_arr_close(A0);
    double t0 = fl_now();
    fzjob X = {S, F, path, fsc, D0, 64, 1, {}, 0, 0, 0};   /* one run: 16 were no faster (171 s against 70 on w505..w507) and took 13 GB */
    for (int k = 0; k < 6; k++) X.o[k] = calloc(n, 4);
    uw_par_for(X.nr, fz_range, &X);
    float **o = X.o;
    const long nin = X.nin, nh = X.nh, nv = X.nv;
    float *tmp = malloc(n * 4);
    for (int k = 0; k < 6; k++) box_mean(o[k], F->LW, F->LH, 1, tmp);
    free(tmp);
    F->fh = malloc(n * 4), F->ch = malloc(n * 4), F->fv = malloc(n * 4), F->cv = malloc(n * 4);
    double sh2 = 0, sv = 0;
    for (size_t i = 0; i < n; i++) {
        F->ch[i] = (float)hypot(o[0][i], o[1][i]), F->fh[i] = (float)(0.5 * atan2(o[1][i], o[0][i]));
        F->cv[i] = (float)hypot(o[3][i], o[4][i]), F->fv[i] = (float)(0.5 * atan2(o[4][i], o[3][i]));
        sh2 += F->ch[i], sv += F->cv[i];
    }
    for (int k = 0; k < 6; k++) free(o[k]);
    printf("uw flat: fibre field from %s: %ld lattice points with a fibre (%ld H, %ld V), mean confidence H %.3f V %.3f, %.1f s\n", path, nin, nh, nv,
           sh2 / (double)n, sv / (double)n, fl_now() - t0);
    return nin ? 0 : -1;
}

/* ---- triangle geometry ---- */
static int tri_frame(const double *p0, const double *p1, const double *p2, double g[6], double *area)
{
    double e1[3], e2[3];
    for (int d = 0; d < 3; d++) e1[d] = p1[d] - p0[d], e2[d] = p2[d] - p0[d];
    const double l1 = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    const double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    const double nl = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (!(l1 > 0) || !(nl > 0)) return -1;
    const double qx = (e2[0] * e1[0] + e2[1] * e1[1] + e2[2] * e1[2]) / l1, qy = nl / l1;
    g[2] = 1 / l1, g[3] = -qx / (l1 * qy), g[4] = 0, g[5] = 1 / qy, g[0] = -(g[2] + g[4]), g[1] = -(g[3] + g[5]);
    *area = 0.5 * nl;
    return 0;
}
static inline void tri_jac(const double *g, const double *x, const int *v, double J[4])
{
    J[0] = J[1] = J[2] = J[3] = 0;
    for (int k = 0; k < 3; k++) {
        const double u = x[2 * v[k]], w = x[2 * v[k] + 1];
        J[0] += u * g[2 * k], J[1] += u * g[2 * k + 1], J[2] += w * g[2 * k], J[3] += w * g[2 * k + 1];
    }
}
static inline double sd_energy(const double J[4])
{
    const double det = J[0] * J[3] - J[1] * J[2], f = J[0] * J[0] + J[1] * J[1] + J[2] * J[2] + J[3] * J[3];
    return det > 0 ? f * (1 + 1 / (det * det)) : INFINITY;
}
static inline void svd2(const double J[4], double *s1, double *s2, double *phi, double *rot)
{
    const double E = (J[0] + J[3]) / 2, F = (J[0] - J[3]) / 2, G = (J[2] + J[1]) / 2, H = (J[2] - J[1]) / 2;
    const double Q = hypot(E, H), R = hypot(F, G), a1 = atan2(G, F), a2 = atan2(H, E);
    *s1 = Q + R, *s2 = Q - R, *phi = (a2 + a1) / 2, *rot = a2;
}

/* ---- meshes on lattices of the strip grid ---- */
typedef struct {
    const float *X, *Y, *Z;
    long rs;           /* row stride of the grid arrays */
    int w, h, gc0;     /* grid columns / rows; the strip column of grid column 0 */
    const double *U;   /* per strip column */
    double zstep;      /* CT voxels per row */
    const fibres *F;
} gridsrc;
typedef struct {
    int nv, nt;
    int *gr, *gc;      /* per vertex: grid row / column (gc: of the gridsrc, not the strip) */
    double *P, *uv, *uv0;
    int *tri;
    double *fa, *fw, *fb, *fbw;   /* per triangle: H fibre coefficients a_k (3) and weight lam A c; V: b_k (3), weight */
    double *fc, *fcv;             /* per triangle: H / V confidence (for the metrics) */
} mesh;
static void mesh_free(mesh *m)
{
    free(m->gr), free(m->gc), free(m->P), free(m->uv), free(m->uv0), free(m->tri), free(m->fa), free(m->fw), free(m->fb), free(m->fbw), free(m->fc), free(m->fcv);
    memset(m, 0, sizeof *m);
}
typedef struct { int D, lw, lh; int *lv; mesh m; } level;
static int uf_find(int *p, int a)
{
    while (p[a] != a) p[a] = p[p[a]], a = p[a];
    return a;
}
static inline int gvalid(const gridsrc *G, size_t i) { return isfinite(G->Z[i]); }
/* the lattice every D-th grid vertex: quads split (a b d), (a d c) (3 valid corners: the one triangle); triangles with a 3D edge over
   max_edge x the lattice spacing (x sqrt 2) or a tiny area dropped; all connected components kept */
static int build_level(const gridsrc *G, int D, double max_edge, double sp3, level *L)
{
    memset(L, 0, sizeof *L);
    L->D = D, L->lw = (G->w - 1) / D + 1, L->lh = (G->h - 1) / D + 1;
    const int lw = L->lw, lh = L->lh;
    const size_t ln = (size_t)lw * (size_t)lh;
    if (lw < 2 || lh < 2) return -1;
    L->lv = malloc(ln * 4);
    int *tr = malloc(ln * 2 * 3 * 4);
    if (!L->lv || !tr) return free(tr), -1;
    const double sp = D * sp3, lmax2 = (max_edge * sp * 1.4143) * (max_edge * sp * 1.4143), amin = 1e-4 * sp * sp;
    long nt = 0;
#define LIDX(i, j) ((size_t)(i) * (size_t)lw + (size_t)(j))
#define GIDX(i, j) ((size_t)(i) * (size_t)D * (size_t)G->rs + (size_t)(j) * (size_t)D)
    for (int i = 0; i + 1 < lh; i++)
        for (int j = 0; j + 1 < lw; j++) {
            const size_t c[4] = {LIDX(i, j), LIDX(i, j + 1), LIDX(i + 1, j), LIDX(i + 1, j + 1)}, gc[4] = {GIDX(i, j), GIDX(i, j + 1), GIDX(i + 1, j), GIDX(i + 1, j + 1)};
            int ok[4], nok = 0;
            for (int k = 0; k < 4; k++) nok += ok[k] = gvalid(G, gc[k]);
            int cand[2][3], nc = 0;
            if (nok == 4) cand[0][0] = 0, cand[0][1] = 1, cand[0][2] = 3, cand[1][0] = 0, cand[1][1] = 3, cand[1][2] = 2, nc = 2;
            else if (nok == 3) {
                static const int one[4][3] = {{1, 3, 2}, {0, 3, 2}, {0, 1, 3}, {0, 1, 2}};
                for (int k = 0; k < 4; k++)
                    if (!ok[k]) memcpy(cand[0], one[k], sizeof cand[0]), nc = 1;
            }
            for (int q = 0; q < nc; q++) {
                double p[3][3];
                for (int k = 0; k < 3; k++) {
                    const size_t g = gc[cand[q][k]];
                    p[k][0] = G->X[g], p[k][1] = G->Y[g], p[k][2] = G->Z[g];
                }
                int bad = 0;
                for (int k = 0; k < 3 && !bad; k++) {
                    const double *a = p[k], *b = p[(k + 1) % 3];
                    bad = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]) > lmax2;
                }
                double g6[6], ar;
                if (bad || tri_frame(p[0], p[1], p[2], g6, &ar) || ar < amin) continue;
                for (int k = 0; k < 3; k++) tr[3 * nt + k] = (int)c[cand[q][k]];
                nt++;
            }
        }
    for (size_t i = 0; i < ln; i++) L->lv[i] = -1;
    mesh *m = &L->m;
    m->tri = malloc((size_t)(nt ? nt : 1) * 3 * 4);
    int nv = 0;
    for (long t = 0; t < nt; t++)
        for (int k = 0; k < 3; k++) {
            const int l = tr[3 * t + k];
            if (L->lv[l] < 0) L->lv[l] = nv++;
            m->tri[3 * t + k] = L->lv[l];
        }
    free(tr);
    m->nv = nv, m->nt = (int)nt;
    const size_t vn = (size_t)(nv ? nv : 1);
    m->gr = malloc(vn * 4), m->gc = malloc(vn * 4), m->P = malloc(vn * 3 * 8), m->uv = malloc(vn * 2 * 8), m->uv0 = malloc(vn * 2 * 8);
    for (int i = 0; i < lh; i++)
        for (int j = 0; j < lw; j++) {
            const int v = L->lv[LIDX(i, j)];
            if (v < 0) continue;
            const size_t g = GIDX(i, j);
            m->gr[v] = i * D, m->gc[v] = j * D;
            m->P[3 * v] = G->X[g], m->P[3 * v + 1] = G->Y[g], m->P[3 * v + 2] = G->Z[g];
            m->uv0[2 * v] = m->uv[2 * v] = G->U[G->gc0 + j * D], m->uv0[2 * v + 1] = m->uv[2 * v + 1] = i * D * G->zstep;
        }
#undef LIDX
#undef GIDX
    return nv >= 3 && nt >= 1 ? 0 : -1;
}
/* per triangle: the fibre directions (H, V) of its lattice vertices (a confidence-weighted double-angle mean), pushed through the grid's
   affine map to a 3D tangent, in the triangle's frame: a_k = g_k . f, so (J f) = sum_k x_k a_k */
static void mesh_fibres(mesh *m, const gridsrc *G, double lam_h, double lam_v)
{
    const fibres *F = G->F;
    const size_t nt = (size_t)(m->nt ? m->nt : 1);
    m->fa = calloc(nt * 3, 8), m->fw = calloc(nt, 8), m->fb = calloc(nt * 3, 8), m->fbw = calloc(nt, 8), m->fc = calloc(nt, 8), m->fcv = calloc(nt, 8);
    if (!F) return;
    for (int t = 0; t < m->nt; t++) {
        const int *v = m->tri + 3 * t;
        double g[6], A;
        if (tri_frame(m->P + 3 * v[0], m->P + 3 * v[1], m->P + 3 * v[2], g, &A)) continue;
        const double *p0 = m->P + 3 * v[0], *p1 = m->P + 3 * v[1], *p2 = m->P + 3 * v[2];
        const double E1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]}, E2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        const double m00 = m->gc[v[1]] - m->gc[v[0]], m01 = m->gc[v[2]] - m->gc[v[0]], m10 = m->gr[v[1]] - m->gr[v[0]], m11 = m->gr[v[2]] - m->gr[v[0]];
        const double det = m00 * m11 - m01 * m10;
        if (fabs(det) < 1e-12) continue;
        const double i00 = m11 / det, i01 = -m01 / det, i10 = -m10 / det, i11 = m00 / det;
        double Pc[3], Pr[3];
        for (int d = 0; d < 3; d++) Pc[d] = E1[d] * i00 + E2[d] * i10, Pr[d] = E1[d] * i01 + E2[d] * i11;
        const double l1 = sqrt(E1[0] * E1[0] + E1[1] * E1[1] + E1[2] * E1[2]);
        const double n[3] = {E1[1] * E2[2] - E1[2] * E2[1], E1[2] * E2[0] - E1[0] * E2[2], E1[0] * E2[1] - E1[1] * E2[0]};
        double e2[3] = {n[1] * E1[2] - n[2] * E1[1], n[2] * E1[0] - n[0] * E1[2], n[0] * E1[1] - n[1] * E1[0]};
        const double l2 = sqrt(e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]);
        for (int d = 0; d < 3; d++) e2[d] /= l2;
        for (int which = 0; which < 2; which++) {
            double sc = 0, ss = 0, cs = 0;
            for (int k = 0; k < 3; k++) {
                const size_t li = (size_t)(m->gr[v[k]] / F->D0) * (size_t)F->LW + (size_t)((G->gc0 + m->gc[v[k]]) / F->D0);
                const double a = which ? F->fv[li] : F->fh[li], c = which ? F->cv[li] : F->ch[li];
                sc += c * cos(2 * a), ss += c * sin(2 * a), cs += c;
            }
            const double c = cs / 3;
            if (!(c > 1e-4)) continue;
            const double a = 0.5 * atan2(ss, sc);
            /* H: the direction (cos a, sin a) in (column, row); V: a is measured from +row: (-sin a, cos a) */
            const double dc = which ? -sin(a) : cos(a), dr = which ? cos(a) : sin(a);
            double f3[3], f2[2];
            for (int d = 0; d < 3; d++) f3[d] = Pc[d] * dc + Pr[d] * dr;
            f2[0] = (f3[0] * E1[0] + f3[1] * E1[1] + f3[2] * E1[2]) / l1, f2[1] = f3[0] * e2[0] + f3[1] * e2[1] + f3[2] * e2[2];
            const double fl = hypot(f2[0], f2[1]);
            if (!(fl > 0)) continue;
            f2[0] /= fl, f2[1] /= fl;
            double *dst = which ? m->fb + 3 * t : m->fa + 3 * t;
            for (int k = 0; k < 3; k++) dst[k] = g[2 * k] * f2[0] + g[2 * k + 1] * f2[1];
            if (which) m->fbw[t] = lam_v * A * c, m->fcv[t] = c;
            else m->fw[t] = lam_h * A * c, m->fc[t] = c;
        }
    }
}

/* ---- SLIM with the fibre terms ---- */
typedef struct {
    int nv, nt, nth;
    const int *tri;
    double *g, *A;
    int *vo, *vl;
    double *M, *MR, *Q, *fs, *gs;
    const double *fa, *fw, *fb, *fbw;
    double lam;
    double *x, *d, *rhs, *diag, *r, *z, *p, *q, *xt;
    double part[PF_MAX][2];
    const double *src;
    double *dst;
    double alpha, beta;
} slim;
static void k_energy(void *c, long lo, long hi, int tid)
{
    slim *S = c;
    double e = 0, a = 0;
    for (long t = lo; t < hi; t++) {
        if (!(S->A[t] > 0)) continue;
        double J[4];
        const int *v = S->tri + 3 * t;
        tri_jac(S->g + 6 * t, S->src, v, J);
        e += S->A[t] * sd_energy(J), a += S->A[t];
        if (S->fw[t] > 0) {
            const double *f = S->fa + 3 * t, s = f[0] * S->src[2 * v[0] + 1] + f[1] * S->src[2 * v[1] + 1] + f[2] * S->src[2 * v[2] + 1];
            e += S->fw[t] * s * s;
        }
        if (S->fbw[t] > 0) {
            const double *f = S->fb + 3 * t, s = f[0] * S->src[2 * v[0]] + f[1] * S->src[2 * v[1]] + f[2] * S->src[2 * v[2]];
            e += S->fbw[t] * s * s;
        }
    }
    S->part[tid][0] = e, S->part[tid][1] = a;
}
static double energy_at(slim *S, const double *x)
{
    for (int t = 0; t < PF_MAX; t++) S->part[t][0] = S->part[t][1] = 0;
    S->src = x;
    parfor(S->nt, S->nth, k_energy, S);
    double e = 0, a = 0;
    for (int t = 0; t < PF_MAX; t++) e += S->part[t][0], a += S->part[t][1];
    return a > 0 ? e / a : 0;
}
static void k_local(void *c, long lo, long hi, int tid)
{
    (void)tid;
    slim *S = c;
    for (long t = lo; t < hi; t++) {
        double J[4];
        tri_jac(S->g + 6 * t, S->x, S->tri + 3 * t, J);
        double s1, s2, ph, ro;
        svd2(J, &s1, &s2, &ph, &ro);
        if (!(s2 > 1e-12)) s2 = 1e-12;
        const double w1 = (s1 + 1) * (s1 * s1 + 1) / (s1 * s1 * s1), w2 = (s2 + 1) * (s2 * s2 + 1) / (s2 * s2 * s2);
        const double cp = cos(ph), sp = sin(ph);
        double *M = S->M + 3 * t;
        M[0] = cp * cp * w1 + sp * sp * w2, M[1] = cp * sp * (w1 - w2), M[2] = sp * sp * w1 + cp * cp * w2;
        const double cr = cos(ro), sr = sin(ro), A = S->A[t];
        double *B = S->MR + 4 * t;
        B[0] = A * (M[0] * cr + M[1] * sr), B[1] = A * (-M[0] * sr + M[1] * cr), B[2] = A * (M[1] * cr + M[2] * sr), B[3] = A * (-M[1] * sr + M[2] * cr);
    }
}
static void k_triq(void *c, long lo, long hi, int tid)
{
    (void)tid;
    slim *S = c;
    for (long t = lo; t < hi; t++) {
        double J[4];
        const int *v = S->tri + 3 * t;
        tri_jac(S->g + 6 * t, S->src, v, J);
        const double *M = S->M + 3 * t, A = S->A[t];
        double *Q = S->Q + 4 * t;
        Q[0] = A * (M[0] * J[0] + M[1] * J[2]), Q[1] = A * (M[0] * J[1] + M[1] * J[3]), Q[2] = A * (M[1] * J[0] + M[2] * J[2]), Q[3] = A * (M[1] * J[1] + M[2] * J[3]);
        const double *f = S->fa + 3 * t, *b = S->fb + 3 * t;
        S->fs[t] = S->fw[t] > 0 ? S->fw[t] * (f[0] * S->src[2 * v[0] + 1] + f[1] * S->src[2 * v[1] + 1] + f[2] * S->src[2 * v[2] + 1]) : 0;
        S->gs[t] = S->fbw[t] > 0 ? S->fbw[t] * (b[0] * S->src[2 * v[0]] + b[1] * S->src[2 * v[1]] + b[2] * S->src[2 * v[2]]) : 0;
    }
}
static void k_gather(void *c, long lo, long hi, int tid)
{
    slim *S = c;
    double pq = 0;
    for (long v = lo; v < hi; v++) {
        double a = S->lam * S->src[2 * v], b = S->lam * S->src[2 * v + 1];
        for (int i = S->vo[v]; i < S->vo[v + 1]; i++) {
            const int t = S->vl[i] / 3, k = S->vl[i] % 3;
            const double *Q = S->Q + 4 * t, *g = S->g + 6 * t + 2 * k;
            a += Q[0] * g[0] + Q[1] * g[1] + S->gs[t] * S->fb[3 * t + k], b += Q[2] * g[0] + Q[3] * g[1] + S->fs[t] * S->fa[3 * t + k];
        }
        S->dst[2 * v] = a, S->dst[2 * v + 1] = b, pq += S->src[2 * v] * a + S->src[2 * v + 1] * b;
    }
    S->part[tid][0] = pq;
}
static double matvec(slim *S, const double *x, double *y)
{
    S->src = x, S->dst = y;
    parfor(S->nt, S->nth, k_triq, S);
    for (int t = 0; t < PF_MAX; t++) S->part[t][0] = 0;
    parfor(S->nv, S->nth, k_gather, S);
    double s = 0;
    for (int t = 0; t < PF_MAX; t++) s += S->part[t][0];
    return s;
}
static void k_rhs(void *c, long lo, long hi, int tid)
{
    (void)tid;
    slim *S = c;
    for (long v = lo; v < hi; v++) {
        double a = S->lam * S->x[2 * v], b = S->lam * S->x[2 * v + 1], da = S->lam, db = S->lam;
        for (int i = S->vo[v]; i < S->vo[v + 1]; i++) {
            const int t = S->vl[i] / 3, k = S->vl[i] % 3;
            const double *B = S->MR + 4 * t, *g = S->g + 6 * t + 2 * k, *M = S->M + 3 * t, gg = g[0] * g[0] + g[1] * g[1];
            a += B[0] * g[0] + B[1] * g[1], b += B[2] * g[0] + B[3] * g[1];
            da += S->A[t] * M[0] * gg + S->fbw[t] * S->fb[3 * t + k] * S->fb[3 * t + k], db += S->A[t] * M[2] * gg + S->fw[t] * S->fa[3 * t + k] * S->fa[3 * t + k];
        }
        S->rhs[2 * v] = a, S->rhs[2 * v + 1] = b, S->diag[2 * v] = da, S->diag[2 * v + 1] = db;
    }
}
static void k_update(void *c, long lo, long hi, int tid)
{
    slim *S = c;
    double rz = 0, rr = 0;
    for (long i = 2 * lo; i < 2 * hi; i++) {
        S->d[i] += S->alpha * S->p[i], S->r[i] -= S->alpha * S->q[i], S->z[i] = S->r[i] / S->diag[i];
        rz += S->r[i] * S->z[i], rr += S->r[i] * S->r[i];
    }
    S->part[tid][0] = rz, S->part[tid][1] = rr;
}
static void k_pdir(void *c, long lo, long hi, int tid)
{
    (void)tid;
    slim *S = c;
    for (long i = 2 * lo; i < 2 * hi; i++) S->p[i] = S->z[i] + S->beta * S->p[i];
}
typedef struct { const slim *S; const double *x, *d; double tmax[PF_MAX]; } stepjob;
static void k_maxstep(void *c, long lo, long hi, int tid)
{
    stepjob *J = c;
    const slim *S = J->S;
    double tm = INFINITY;
    for (long t = lo; t < hi; t++) {
        const int *v = S->tri + 3 * t;
        const double *x = J->x, *d = J->d;
        const double e1u = x[2 * v[1]] - x[2 * v[0]], e1v = x[2 * v[1] + 1] - x[2 * v[0] + 1], e2u = x[2 * v[2]] - x[2 * v[0]], e2v = x[2 * v[2] + 1] - x[2 * v[0] + 1];
        const double f1u = d[2 * v[1]] - d[2 * v[0]], f1v = d[2 * v[1] + 1] - d[2 * v[0] + 1], f2u = d[2 * v[2]] - d[2 * v[0]], f2v = d[2 * v[2] + 1] - d[2 * v[0] + 1];
        const double cc = e1u * e2v - e1v * e2u, bb = e1u * f2v - e1v * f2u + f1u * e2v - f1v * e2u, aa = f1u * f2v - f1v * f2u;
        double r = INFINITY;
        if (fabs(aa) < 1e-14 * (fabs(bb) + fabs(cc) + 1e-300)) {
            if (bb < 0) r = -cc / bb;
        } else {
            const double D = bb * bb - 4 * aa * cc;
            if (D >= 0) {
                const double sq = sqrt(D), q = -0.5 * (bb + (bb >= 0 ? sq : -sq)), r1 = q / aa, r2 = q != 0 ? cc / q : INFINITY;
                r = fmin(r, r1 > 0 ? r1 : INFINITY), r = fmin(r, r2 > 0 ? r2 : INFINITY);
            }
        }
        if (r < tm) tm = r;
    }
    J->tmax[tid] = tm;
}
static double max_step(const slim *S, const double *x, const double *d)
{
    stepjob J = {S, x, d, {0}};
    for (int t = 0; t < PF_MAX; t++) J.tmax[t] = INFINITY;
    parfor(S->nt, S->nth, k_maxstep, &J);
    double m = INFINITY;
    for (int t = 0; t < PF_MAX; t++)
        if (J.tmax[t] < m) m = J.tmax[t];
    return m;
}
static void k_axpy(void *c, long lo, long hi, int tid)
{
    (void)tid;
    slim *S = c;
    for (long i = 2 * lo; i < 2 * hi; i++) S->xt[i] = S->x[i] + S->alpha * S->d[i];
}
static double line_search(slim *S, double E0, double *step)
{
    const double tm = max_step(S, S->x, S->d);
    double a = fmin(1.0, 0.8 * tm), E = E0;
    for (int k = 0; k < 40 && a > 1e-12; k++, a *= 0.5) {
        S->alpha = a;
        parfor(S->nv, S->nth, k_axpy, S);
        E = energy_at(S, S->xt);
        if (isfinite(E) && E < E0) {
            memcpy(S->x, S->xt, (size_t)S->nv * 2 * sizeof(double));
            *step = a;
            return E;
        }
    }
    *step = 0;
    return E0;
}
static int slim_init(slim *S, const mesh *m, int nth)
{
    memset(S, 0, sizeof *S);
    const int nv = m->nv, nt = m->nt;
    S->nv = nv, S->nt = nt, S->tri = m->tri, S->nth = nth < 1 ? 1 : nth;
    S->fa = m->fa, S->fw = m->fw, S->fb = m->fb, S->fbw = m->fbw;
    S->g = malloc((size_t)nt * 6 * 8), S->A = malloc((size_t)nt * 8), S->M = malloc((size_t)nt * 3 * 8), S->MR = malloc((size_t)nt * 4 * 8), S->Q = malloc((size_t)nt * 4 * 8);
    S->fs = malloc((size_t)nt * 8), S->gs = malloc((size_t)nt * 8);
    S->vo = calloc((size_t)nv + 1, 4), S->vl = malloc((size_t)nt * 3 * 4);
    const size_t n2 = (size_t)nv * 2 * 8;
    S->d = malloc(n2), S->rhs = malloc(n2), S->diag = malloc(n2), S->r = malloc(n2), S->z = malloc(n2), S->p = malloc(n2), S->q = malloc(n2), S->xt = malloc(n2);
    if (!S->g || !S->A || !S->M || !S->MR || !S->Q || !S->fs || !S->gs || !S->vo || !S->vl || !S->d || !S->rhs || !S->diag || !S->r || !S->z || !S->p || !S->q || !S->xt) return -1;
    for (int t = 0; t < nt; t++) {
        const int *v = m->tri + 3 * t;
        if (tri_frame(m->P + 3 * v[0], m->P + 3 * v[1], m->P + 3 * v[2], S->g + 6 * t, S->A + t)) memset(S->g + 6 * t, 0, 48), S->A[t] = 0;
        for (int k = 0; k < 3; k++) S->vo[v[k] + 1]++;
    }
    for (int v = 0; v < nv; v++) S->vo[v + 1] += S->vo[v];
    int *fill = malloc((size_t)nv * 4 + 4);
    memcpy(fill, S->vo, (size_t)nv * 4);
    for (int t = 0; t < nt; t++)
        for (int k = 0; k < 3; k++) S->vl[fill[m->tri[3 * t + k]]++] = 3 * t + k;
    free(fill);
    return 0;
}
static void slim_free(slim *S)
{
    free(S->g), free(S->A), free(S->M), free(S->MR), free(S->Q), free(S->fs), free(S->gs), free(S->vo), free(S->vl);
    free(S->d), free(S->rhs), free(S->diag), free(S->r), free(S->z), free(S->p), free(S->q), free(S->xt);
}
typedef struct { int iters, cg, nth, min_verts, decim, verbose; double max_edge, tol, lam_h, lam_v; } flopts;
static double slim_run(slim *S, const flopts *o, int iters, const char *tag)
{
    double E = energy_at(S, S->x);
    const size_t n2 = (size_t)S->nv * 2;
    if (!isfinite(E)) return E;
    for (int it = 0; it < iters; it++) {
        const double t0 = fl_now();
        parfor(S->nt, S->nth, k_local, S);
        double md = 0;
        S->lam = 0;
        parfor(S->nv, S->nth, k_rhs, S);
        for (size_t i = 0; i < n2; i++) md += S->diag[i];
        S->lam = 1e-6 * md / (double)n2;
        parfor(S->nv, S->nth, k_rhs, S);
        memcpy(S->d, S->x, n2 * 8);
        matvec(S, S->d, S->q);
        double rz = 0, rr0 = 0, bb = 0;
        for (size_t i = 0; i < n2; i++) {
            S->r[i] = S->rhs[i] - S->q[i], S->z[i] = S->r[i] / S->diag[i], S->p[i] = S->z[i];
            rz += S->r[i] * S->z[i], rr0 += S->r[i] * S->r[i], bb += S->rhs[i] * S->rhs[i];
        }
        int k = 0;
        double rr = rr0;
        for (; k < o->cg && rr > 1e-14 * bb; k++) {
            const double pq = matvec(S, S->p, S->q);
            if (!(pq > 0)) break;
            S->alpha = rz / pq;
            for (int t = 0; t < PF_MAX; t++) S->part[t][0] = S->part[t][1] = 0;
            parfor(S->nv, S->nth, k_update, S);
            double rz2 = 0;
            rr = 0;
            for (int t = 0; t < PF_MAX; t++) rz2 += S->part[t][0], rr += S->part[t][1];
            S->beta = rz2 / rz, rz = rz2;
            parfor(S->nv, S->nth, k_pdir, S);
        }
        for (size_t i = 0; i < n2; i++) S->d[i] -= S->x[i];
        double step;
        const double E2 = line_search(S, E, &step);
        if (o->verbose > 1) fprintf(stderr, "uw flat: %s it %d energy %.5f -> %.5f (step %.3g, cg %d, %.2f s)\n", tag, it, E, E2, step, k, fl_now() - t0);
        const double dE = E - E2;
        E = E2;
        if (step == 0 || dE < o->tol * E) break;
    }
    return E;
}
static long count_flips(const mesh *m, const double *uv, uint8_t *bad)
{
    long nb = 0;
    for (int t = 0; t < m->nt; t++) {
        const int *v = m->tri + 3 * t;
        const double *a = uv + 2 * v[0], *b = uv + 2 * v[1], *c = uv + 2 * v[2], *a0 = m->uv0 + 2 * v[0], *b0 = m->uv0 + 2 * v[1], *c0 = m->uv0 + 2 * v[2];
        const double d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]), d0 = (b0[0] - a0[0]) * (c0[1] - a0[1]) - (b0[1] - a0[1]) * (c0[0] - a0[0]);
        if (!(d > 1e-3 * d0)) {
            nb++;
            if (bad)
                for (int k = 0; k < 3; k++) bad[v[k]] = 1;
        }
    }
    return nb;
}
/* the fine level's uv from the coarse solution (ufsm's prolongate): the displacement uv - uv0 piecewise linear over the coarse
   triangles, unknowns from neighbours, flipped triangles' vertices relaxed; stuck ones (< 5 %) faded to uv0 over K rings
   (K doubled until flip-free; dropping them left them inverted in the blend), the level reset to T if that fails (UW_ML_DROP=1:
   the old drop); else a capped step from uv0 */
static int RX_reset_iters = 4;   /* UW_RESET_ITERS: the iteration factor of a level faded as a whole or reset to T */
static int prolongate(const level *C, level *F, int nth)   /* 1: stuck flips faded over rings; 2: the chunk faded as a whole or reset to T (both need more iterations) */
{
    int reset = 0;
    mesh *m = &F->m;
    const int r = C->D / F->D;
    const size_t n2 = (size_t)m->nv * 2;
    double *dl = malloc(n2 * 8 + 8), *acc = malloc(n2 * 8 + 8);
    uint8_t *known = calloc((size_t)m->nv + 1, 1), *bad = calloc((size_t)m->nv + 1, 1);
    int *nn = malloc((size_t)m->nv * 4 + 4);
    for (int i = 0; i < F->lh; i++)
        for (int j = 0; j < F->lw; j++) {
            const int v = F->lv[(size_t)i * (size_t)F->lw + (size_t)j];
            if (v < 0) continue;
            const int ci = i / r, cj = j / r;
            const double fi = (double)(i % r) / r, fj = (double)(j % r) / r;
            const int L4[4][2] = {{ci, cj}, {ci, cj + 1}, {ci + 1, cj}, {ci + 1, cj + 1}};
            int cv4[4];
            for (int q = 0; q < 4; q++) cv4[q] = L4[q][0] < C->lh && L4[q][1] < C->lw ? C->lv[(size_t)L4[q][0] * (size_t)C->lw + (size_t)L4[q][1]] : -1;
            int tv[3];
            double tw[3];
            if (fj >= fi) tv[0] = cv4[0], tv[1] = cv4[1], tv[2] = cv4[3], tw[0] = 1 - fj, tw[1] = fj - fi, tw[2] = fi;
            else tv[0] = cv4[0], tv[1] = cv4[3], tv[2] = cv4[2], tw[0] = 1 - fi, tw[1] = fj, tw[2] = fi - fj;
            double s[2] = {0, 0}, ws = 0;
            int have = 1;
            for (int k = 0; k < 3; k++)
                if (tw[k] > 1e-12 && tv[k] < 0) have = 0;
            if (have) {
                int pos = 1;
                if (tv[0] >= 0 && tv[1] >= 0 && tv[2] >= 0) {
                    const double *A = C->m.uv + 2 * tv[0], *B = C->m.uv + 2 * tv[1], *Cc = C->m.uv + 2 * tv[2];
                    pos = (B[0] - A[0]) * (Cc[1] - A[1]) - (B[1] - A[1]) * (Cc[0] - A[0]) > 0;
                }
                for (int k = 0; k < 3; k++)
                    if (tw[k] <= 1e-12) tw[k] = 0, tv[k] = tv[k] < 0 ? 0 : tv[k];
                if (pos) {
                    for (int k = 0; k < 3; k++) s[0] += tw[k] * (C->m.uv[2 * tv[k]] - C->m.uv0[2 * tv[k]]), s[1] += tw[k] * (C->m.uv[2 * tv[k] + 1] - C->m.uv0[2 * tv[k] + 1]);
                    ws = 1;
                }
            }
            if (ws > 1e-9) dl[2 * v] = s[0] / ws, dl[2 * v + 1] = s[1] / ws, known[v] = 1;
            else dl[2 * v] = dl[2 * v + 1] = 0;
        }
    for (int pass = 0, prev = -1; pass < 4096; pass++) {
        memset(acc, 0, n2 * 8), memset(nn, 0, (size_t)m->nv * 4);
        int left = 0;
        for (int t = 0; t < m->nt; t++) {
            const int *v = m->tri + 3 * t;
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    if (a != b && known[v[b]] == 1) acc[2 * v[a]] += dl[2 * v[b]], acc[2 * v[a] + 1] += dl[2 * v[b] + 1], nn[v[a]]++;
        }
        for (int v = 0; v < m->nv; v++)
            if (!known[v]) {
                if (nn[v]) dl[2 * v] = acc[2 * v] / nn[v], dl[2 * v + 1] = acc[2 * v + 1] / nn[v], known[v] = 2;
                else left++;
            }
        for (int v = 0; v < m->nv; v++)
            if (known[v] == 2) known[v] = 1;
        if (!left || left == prev) break;
        prev = left;
    }
    for (size_t i = 0; i < n2; i++) m->uv[i] = m->uv0[i] + dl[i];
    long nb = count_flips(m, m->uv, bad);
    for (int rounds = 0; nb && rounds < 200; rounds++) {
        memset(acc, 0, n2 * 8), memset(nn, 0, (size_t)m->nv * 4);
        for (int t = 0; t < m->nt; t++) {
            const int *v = m->tri + 3 * t;
            for (int a = 0; a < 3; a++)
                if (bad[v[a]])
                    for (int b = 0; b < 3; b++)
                        if (a != b) acc[2 * v[a]] += dl[2 * v[b]], acc[2 * v[a] + 1] += dl[2 * v[b] + 1], nn[v[a]]++;
        }
        for (int v = 0; v < m->nv; v++)
            if (bad[v] && nn[v]) dl[2 * v] = acc[2 * v] / nn[v], dl[2 * v + 1] = acc[2 * v + 1] / nn[v];
        for (size_t i = 0; i < n2; i++) m->uv[i] = m->uv0[i] + dl[i];
        nb = count_flips(m, m->uv, bad);
        if (nb && rounds % 10 == 9) {
            uint8_t *g = calloc((size_t)m->nv + 1, 1);
            for (int t = 0; t < m->nt; t++) {
                const int *v = m->tri + 3 * t;
                if (bad[v[0]] || bad[v[1]] || bad[v[2]]) g[v[0]] = g[v[1]] = g[v[2]] = 1;
            }
            memcpy(bad, g, (size_t)m->nv), free(g);
        }
    }
    if (nb && !getenv("UW_ML_DROP")) {   /* stuck: the coarse displacement faded out over k rings around them (uv0 there: flip-free), k grown until no flip */
        int *rd = malloc((size_t)m->nv * 4 + 4), *q = malloc((size_t)m->nv * 4 + 4), *deg = calloc((size_t)m->nv + 1, 4), *adj;
        for (int t = 0; t < m->nt; t++)
            for (int a2 = 0; a2 < 3; a2++) deg[m->tri[3 * t + a2]] += 2;
        int *off = malloc(((size_t)m->nv + 1) * 4);
        off[0] = 0;
        for (int v = 0; v < m->nv; v++) off[v + 1] = off[v] + deg[v], deg[v] = 0;
        adj = malloc((size_t)off[m->nv] * 4 + 4);
        for (int t = 0; t < m->nt; t++)
            for (int a2 = 0; a2 < 3; a2++) {
                const int v = m->tri[3 * t + a2];
                adj[off[v] + deg[v]++] = m->tri[3 * t + (a2 + 1) % 3], adj[off[v] + deg[v]++] = m->tri[3 * t + (a2 + 2) % 3];
            }
        int qh = 0, qt = 0;
        for (int v = 0; v < m->nv; v++) {
            rd[v] = bad[v] ? 0 : INT_MAX;
            if (bad[v]) q[qt++] = v;
        }
        while (qh < qt) {   /* rings from the stuck vertices (BFS) */
            const int v = q[qh++];
            for (int k = off[v]; k < off[v + 1]; k++)
                if (rd[adj[k]] == INT_MAX) rd[adj[k]] = rd[v] + 1, q[qt++] = adj[k];
        }
        int K = 4;
        for (; K <= 128; K *= 2) {
            for (int v = 0; v < m->nv; v++) {
                const double w = rd[v] >= K ? 1.0 : (double)rd[v] / K;
                m->uv[2 * v] = m->uv0[2 * v] + w * dl[2 * v], m->uv[2 * v + 1] = m->uv0[2 * v + 1] + w * dl[2 * v + 1];
            }
            if (!(nb = count_flips(m, m->uv, bad))) break;
        }
        if (K > 128) K = 128;
        if (getenv("UW_FOLDDIAG")) fprintf(stderr, "uw flat: prolongate D%d: stuck flips faded over %d rings: %ld left\n", F->D, K, nb);
        reset = 1;
        if (nb && !getenv("UW_ML_RESET")) {   /* the whole chunk faded: the ring-faded displacement scaled by s, the largest flip-free s
                                                 (bisection; s = 0 is T, flip-free) */
            double lo = 0, hi = 1;
            for (int it = 0; it < 10; it++) {
                const double s = 0.5 * (lo + hi);
                for (int v = 0; v < m->nv; v++) {
                    const double w = s * (rd[v] >= K ? 1.0 : (double)rd[v] / K);
                    m->uv[2 * v] = m->uv0[2 * v] + w * dl[2 * v], m->uv[2 * v + 1] = m->uv0[2 * v + 1] + w * dl[2 * v + 1];
                }
                if (count_flips(m, m->uv, bad)) hi = s; else lo = s;
            }
            for (int v = 0; v < m->nv; v++) {
                const double w = lo * (rd[v] >= K ? 1.0 : (double)rd[v] / K);
                m->uv[2 * v] = m->uv0[2 * v] + w * dl[2 * v], m->uv[2 * v + 1] = m->uv0[2 * v + 1] + w * dl[2 * v + 1];
            }
            nb = count_flips(m, m->uv, bad), reset = 2;
            if (getenv("UW_FOLDDIAG")) fprintf(stderr, "uw flat: prolongate D%d: the chunk faded to %.3f of the coarse displacement: %ld flips\n", F->D, lo, nb);
        }
        if (nb) {   /* the level from T (flip-free) */
            reset = 2;
            for (size_t i = 0; i < n2; i++) m->uv[i] = m->uv0[i], dl[i] = 0;
            nb = count_flips(m, m->uv, bad);
            if (getenv("UW_FOLDDIAG")) fprintf(stderr, "uw flat: prolongate D%d: from T: %ld flips\n", F->D, nb);
        } else
            for (int v = 0; v < m->nv; v++) {   /* dl as the init now is */
                dl[2 * v] = m->uv[2 * v] - m->uv0[2 * v], dl[2 * v + 1] = m->uv[2 * v + 1] - m->uv0[2 * v + 1];
            }
        if (nb) nb = count_flips(m, m->uv, bad);
        free(rd), free(q), free(deg), free(off), free(adj);
    }
    if (nb && nb * 20 < m->nt) {   /* stuck triangles dropped (their fibre data with them) */
        int k = 0;
        for (int t = 0; t < m->nt; t++) {
            const int *v = m->tri + 3 * t;
            const double *a = m->uv + 2 * v[0], *b = m->uv + 2 * v[1], *c = m->uv + 2 * v[2], *a0 = m->uv0 + 2 * v[0], *b0 = m->uv0 + 2 * v[1], *c0 = m->uv0 + 2 * v[2];
            const double d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]), d0 = (b0[0] - a0[0]) * (c0[1] - a0[1]) - (b0[1] - a0[1]) * (c0[0] - a0[0]);
            if (!(d > 1e-3 * d0)) continue;
            if (k != t) {
                memmove(m->tri + 3 * k, m->tri + 3 * t, 3 * sizeof(int));
                if (m->fa) {
                    memmove(m->fa + 3 * k, m->fa + 3 * t, 3 * 8), memmove(m->fb + 3 * k, m->fb + 3 * t, 3 * 8);
                    m->fw[k] = m->fw[t], m->fbw[k] = m->fbw[t], m->fc[k] = m->fc[t], m->fcv[k] = m->fcv[t];
                }
            }
            k++;
        }
        m->nt = k, nb = 0;
    }
    if (nb) {
        slim S;
        memset(&S, 0, sizeof S);
        S.nv = m->nv, S.nt = m->nt, S.tri = m->tri, S.nth = nth;
        const double alpha = fmin(1.0, 0.8 * max_step(&S, m->uv0, dl));
        for (size_t i = 0; i < n2; i++) m->uv[i] = m->uv0[i] + alpha * dl[i];
    }
    free(dl), free(known), free(bad), free(acc), free(nn);
    return reset;
}
static void fill_orphans(level *L)   /* vertices in no triangle: their displacement from their 4 lattice neighbours', ring by ring */
{
    mesh *m = &L->m;
    uint8_t *ok = calloc((size_t)m->nv + 1, 1), *nw = calloc((size_t)m->nv + 1, 1);
    int *li = malloc((size_t)m->nv * 4 + 4);
    double *nd = malloc((size_t)m->nv * 16 + 16);
    for (int t = 0; t < 3 * m->nt; t++) ok[m->tri[t]] = 1;
    long left = 0;
    for (int v = 0; v < m->nv; v++) left += !ok[v];
    for (size_t q = 0; q < (size_t)L->lw * (size_t)L->lh; q++)
        if (L->lv[q] >= 0) li[L->lv[q]] = (int)q;
    for (int pass = 0; left && pass < 100000; pass++) {
        long got = 0;
        for (int v = 0; v < m->nv; v++) {
            if (ok[v]) continue;
            const int i = li[v] / L->lw, j = li[v] % L->lw, N[4][2] = {{i - 1, j}, {i + 1, j}, {i, j - 1}, {i, j + 1}};
            double a = 0, b = 0;
            int n = 0;
            for (int k = 0; k < 4; k++) {
                if (N[k][0] < 0 || N[k][0] >= L->lh || N[k][1] < 0 || N[k][1] >= L->lw) continue;
                const int u = L->lv[(size_t)N[k][0] * (size_t)L->lw + (size_t)N[k][1]];
                if (u < 0 || ok[u] != 1) continue;
                a += m->uv[2 * u] - m->uv0[2 * u], b += m->uv[2 * u + 1] - m->uv0[2 * u + 1], n++;
            }
            if (n) nd[2 * v] = a / n, nd[2 * v + 1] = b / n, nw[v] = 1, got++;
        }
        for (int v = 0; v < m->nv; v++)
            if (nw[v]) m->uv[2 * v] = m->uv0[2 * v] + nd[2 * v], m->uv[2 * v + 1] = m->uv0[2 * v + 1] + nd[2 * v + 1], ok[v] = 1, nw[v] = 0;
        if (!got) break;
        left -= got;
    }
    free(ok), free(nw), free(li), free(nd);
}
/* multilevel SLIM of one grid (a chunk): returns the finest level (D = decim), uv solved */
static int flatten_grid(const gridsrc *G, const flopts *o, level *out, double sp3, double *E0, double *E1)
{
    enum { MAXL = 12 };
    level L[MAXL];
    int nl = 0, D = o->decim < 1 ? 1 : o->decim;
    if (build_level(G, D, o->max_edge, sp3, &L[0])) return free(L[0].lv), mesh_free(&L[0].m), -1;
    nl = 1;
    while (nl < MAXL && L[nl - 1].m.nv > o->min_verts) {
        D *= 2;
        if ((G->w - 1) / D + 1 < 4 || (G->h - 1) / D + 1 < 4) break;
        if (build_level(G, D, o->max_edge, sp3, &L[nl])) {
            free(L[nl].lv), mesh_free(&L[nl].m);
            break;
        }
        nl++;
    }
    int rc = 0;
    for (int l = nl - 1; l >= 0 && !rc; l--) {
        mesh *m = &L[l].m;
        mesh_fibres(m, G, o->lam_h, o->lam_v);
        if (getenv("UW_RESET_ITERS")) RX_reset_iters = atoi(getenv("UW_RESET_ITERS"));
        const int reset = l < nl - 1 ? prolongate(&L[l + 1], &L[l], o->nth) : 0;
        slim S;
        if (slim_init(&S, m, o->nth)) {
            slim_free(&S);
            rc = -1;
            break;
        }
        S.x = m->uv;
        if (l == 0 && E0) *E0 = energy_at(&S, m->uv);
        char tag[64];
        snprintf(tag, sizeof tag, "level D%d", L[l].D);
        flopts ot = *o;   /* a chunk faded as a whole: a tighter stop (UW_RESET_TOL, x o->tol) to use its extra iterations */
        if (reset == 2 && getenv("UW_RESET_TOL")) ot.tol *= atof(getenv("UW_RESET_TOL"));
        const double E = slim_run(&S, &ot, (l ? 2 * o->iters : o->iters) * (reset == 2 ? RX_reset_iters : reset ? 4 : 1), tag);
        if (l == 0 && E1) *E1 = E;
        slim_free(&S);
        if (!isfinite(E)) rc = -1;
        else fill_orphans(&L[l]);
    }
    for (int l = 1; l < nl; l++) free(L[l].lv), mesh_free(&L[l].m);
    if (rc) return free(L[0].lv), mesh_free(&L[0].m), rc;
    *out = L[0];
    return 0;
}

/* ---- the chunks and their blend ---- */
typedef struct {
    const strip *S;
    const fibres *F;
    const flopts *o;
    int S_l, R_l, nchunk, LW, LH, D0;
    double *bu, *bw;   /* per lattice vertex: sum h uv (2), sum h */
    pthread_mutex_t mu;
    _Atomic int done;
    double t0;
} chunkjob;
static void chunk_one(int64_t k, void *arg)
{
    chunkjob *C = arg;
    const strip *S = C->S;
    /* chunk k: its core [k S, (k + 1) S) plus R either side; weights ramp over [k S - R, k S + R] (a partition of unity) */
    const int D0 = C->D0, Jc = (int)k * C->S_l, Ja = Jc - C->R_l < 0 ? 0 : Jc - C->R_l,
              Jb = Jc + C->S_l + C->R_l > C->LW - 1 ? C->LW - 1 : Jc + C->S_l + C->R_l;
    if (Jb <= Ja) return;
    gridsrc G = {S->X + (size_t)Ja * D0, S->Y + (size_t)Ja * D0, S->Z + (size_t)Ja * D0, S->SW, (Jb - Ja) * D0 + 1, S->R, Ja * D0, S->U, 4.0, C->F};
    if (G.gc0 + G.w > S->SW) G.w = S->SW - G.gc0;
    level L;
    double E0 = NAN, E1 = NAN;
    const double t0 = fl_now();
    if (flatten_grid(&G, C->o, &L, 4.0, &E0, &E1)) {
        fprintf(stderr, "uw flat: chunk %d (lattice columns %d .. %d): no mesh\n", (int)k, Ja, Jb);
        return;
    }
    mesh *m = &L.m;
    /* components: each placed onto T by a translation (and a rotation without a fibre term), least squares over its vertices */
    int *par = malloc(sizeof *par * (size_t)m->nv), *cnt = calloc((size_t)m->nv, sizeof *cnt);
    for (int v = 0; v < m->nv; v++) par[v] = v;
    for (int t = 0; t < m->nt; t++) {
        const int *v = m->tri + 3 * t, r0 = uf_find(par, v[0]);
        for (int q = 1; q < 3; q++) {
            const int rq = uf_find(par, v[q]);
            if (rq != r0) par[rq] = r0;
        }
    }
    for (int v = 0; v < m->nv; v++) cnt[uf_find(par, v)]++;
    double *cs = calloc((size_t)m->nv * 8, sizeof *cs);   /* per root: sum uv (2), sum uv0 (2), sxx-terms (2) */
    for (int v = 0; v < m->nv; v++) {
        double *c = cs + 8 * (size_t)uf_find(par, v);
        c[0] += m->uv[2 * v], c[1] += m->uv[2 * v + 1], c[2] += m->uv0[2 * v], c[3] += m->uv0[2 * v + 1];
    }
    const int rot = !(C->o->lam_h > 0 || C->o->lam_v > 0);
    for (int v = 0; v < m->nv; v++) {
        const int r = uf_find(par, v);
        double *c = cs + 8 * (size_t)r;
        const double n = cnt[r], ax = m->uv[2 * v] - c[0] / n, ay = m->uv[2 * v + 1] - c[1] / n, bx = m->uv0[2 * v] - c[2] / n, by = m->uv0[2 * v + 1] - c[3] / n;
        c[4] += ax * bx + ay * by, c[5] += ax * by - ay * bx;
    }
    int ncomp = 0, nsmall = 0;
    for (int v = 0; v < m->nv; v++) {
        const int r = uf_find(par, v);
        const double *c = cs + 8 * (size_t)r, n = cnt[r];
        if (r == v) ncomp++, nsmall += n < 64;
        if (n < 64) {   /* tiny pieces: T itself */
            m->uv[2 * v] = m->uv0[2 * v], m->uv[2 * v + 1] = m->uv0[2 * v + 1];
            continue;
        }
        const double th = rot ? atan2(c[5], c[4]) : 0, ct = cos(th), st = sin(th), ax = m->uv[2 * v] - c[0] / n, ay = m->uv[2 * v + 1] - c[1] / n;
        m->uv[2 * v] = ct * ax - st * ay + c[2] / n, m->uv[2 * v + 1] = st * ax + ct * ay + c[3] / n;
    }
    free(par), free(cnt), free(cs);
    pthread_mutex_lock(&C->mu);
    for (int v = 0; v < m->nv; v++) {
        const int I = m->gr[v] / D0, J = Ja + m->gc[v] / D0;
        const double R2 = 2.0 * (C->R_l > 0 ? C->R_l : 1), hl = k == 0 ? 1 : fmin(1, fmax(0, (J - (Jc - C->R_l)) / R2)),
                     hr = k == C->nchunk - 1 ? 1 : fmin(1, fmax(0, (Jc + C->S_l + C->R_l - J) / R2)), h = hl * hr;
        if (h <= 0) continue;
        const size_t li = (size_t)I * (size_t)C->LW + (size_t)J;
        C->bu[2 * li] += h * m->uv[2 * v], C->bu[2 * li + 1] += h * m->uv[2 * v + 1], C->bw[li] += h;
    }
    const int dn = ++C->done;
    pthread_mutex_unlock(&C->mu);
    if (C->o->verbose)
        printf("uw flat: chunk %3d/%d lattice columns %5d .. %5d: %7d vertices %8d triangles, %d components (%d tiny), energy %.4f -> %.4f, %.1f s (%.0f s elapsed)\n", (int)k,
               C->nchunk, Ja, Jb, m->nv, m->nt, ncomp, nsmall, E0, E1, fl_now() - t0, fl_now() - C->t0), (void)dn;
    fflush(stdout);
    free(L.lv), mesh_free(m);
}

/* ---- metrics ---- */
typedef struct { double w, a; } wa;
static int cmpwa(const void *a, const void *b) { const double x = ((const wa *)a)->a, y = ((const wa *)b)->a; return (x > y) - (x < y); }
static double wq(wa *v, size_t n, double q)   /* v sorted by a */
{
    double tot = 0, c = 0;
    for (size_t i = 0; i < n; i++) tot += v[i].w;
    for (size_t i = 0; i < n; i++)
        if ((c += v[i].w) >= q * tot) return v[i].a;
    return n ? v[n - 1].a : NAN;
}
static double wrms(const wa *v, size_t n)
{
    double s = 0, w = 0;
    for (size_t i = 0; i < n; i++) s += v[i].w * v[i].a * v[i].a, w += v[i].w;
    return w > 0 ? sqrt(s / w) : NAN;
}
/* a map's distortion (s1 / s2, s1 s2) and its fibres' angles to u (H) / v (V), over the triangles of mesh m (fibres computed) */
static void map_metrics(FILE *lg, const char *tag, const mesh *m, const double *uv)
{
    const size_t nt = (size_t)(m->nt ? m->nt : 1);
    wa *an = malloc(nt * sizeof *an), *ar = malloc(nt * sizeof *ar), *fh = malloc(nt * sizeof *fh), *fv = malloc(nt * sizeof *fv);
    size_t n = 0, nh = 0, nvv = 0;
    long flips = 0;
    for (int t = 0; t < m->nt; t++) {
        const int *v = m->tri + 3 * t;
        double g[6], A, J[4];
        if (tri_frame(m->P + 3 * v[0], m->P + 3 * v[1], m->P + 3 * v[2], g, &A)) continue;
        tri_jac(g, uv, v, J);
        const double det = J[0] * J[3] - J[1] * J[2];
        if (!(det > 0)) { flips++; continue; }
        double s1, s2, ph, ro;
        svd2(J, &s1, &s2, &ph, &ro);
        an[n] = (wa){A, s1 / s2}, ar[n] = (wa){A, fabs(log(s1 * s2))}, n++;
        if (m->fc[t] > 0) {
            const double *f = m->fa + 3 * t;
            double ju = 0, jv = 0;
            for (int k = 0; k < 3; k++) ju += uv[2 * v[k]] * f[k], jv += uv[2 * v[k] + 1] * f[k];
            fh[nh++] = (wa){A * m->fc[t], fabs(atan(jv / ju)) * 180 / M_PI};
        }
        if (m->fcv[t] > 0) {
            const double *f = m->fb + 3 * t;
            double ju = 0, jv = 0;
            for (int k = 0; k < 3; k++) ju += uv[2 * v[k]] * f[k], jv += uv[2 * v[k] + 1] * f[k];
            fv[nvv++] = (wa){A * m->fcv[t], fabs(atan(ju / jv)) * 180 / M_PI};
        }
    }
    qsort(an, n, sizeof *an, cmpwa), qsort(ar, n, sizeof *ar, cmpwa), qsort(fh, nh, sizeof *fh, cmpwa), qsort(fv, nvv, sizeof *fv, cmpwa);
    fprintf(lg, "%-8s angle s1/s2 p50 %.4f p95 %.4f | area |ln s1s2| p50 %.4f p95 %.4f | H fibre |angle| p50 %.2f p95 %.2f rms %.2f deg | V fibre p50 %.2f p95 %.2f rms %.2f deg | flips %ld of %d\n",
            tag, wq(an, n, 0.5), wq(an, n, 0.95), wq(ar, n, 0.5), wq(ar, n, 0.95), wq(fh, nh, 0.5), wq(fh, nh, 0.95), wrms(fh, nh), wq(fv, nvv, 0.5), wq(fv, nvv, 0.95),
            wrms(fv, nvv), flips, m->nt);
    free(an), free(ar), free(fh), free(fv);
}
/* fibre angles measured on an image (structure tensor at +-1 px, windows of +-8 px sampled every 8 px, confidence > 0.1) */
/* Follow a fibre through the orientation field from (x0, y0) along +primary (H: +x, V: +y), 1 px a step, for at most len px; the
   secondary coordinate is stored per step (NaN past the end). Over a gap (confidence < 0.03) the last slope carries on, 64 px at most. */
static int track(const ofield *o, int which, double x0, double y0, int len, float *sec)
{
    double p = which ? y0 : x0, q = which ? x0 : y0, sl = 0;
    int gap = 0, k = 0;
    for (; k < len; k++) {
        const int x = (int)lround(which ? q : p), y = (int)lround(which ? p : q);
        if (x < 0 || y < 0 || x >= o->w || y >= o->h) break;
        double a, c;
        ofield_at(o, x, y, which, &a, &c);
        if (c > 0.03) sl = which ? -tan(a) : tan(a), gap = 0;
        else if (++gap > 64) break;
        sec[k] = (float)q;
        p += 1, q += sl;
    }
    for (int i = k; i < len; i++) sec[i] = NAN;
    return k;
}
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static double fq(float *v, int n, double q) { if (n <= 0) return NAN; qsort(v, (size_t)n, sizeof *v, cmpf); return v[(int)(q * (n - 1) + 0.5)]; }
/* The long-run checks of a rendered strip (px of the image at ds; 1 px = 38.4 um at --ostep 4):
   lines: a horizontal fibre followed from seeds (every 64 rows x 512 columns, where H is confident) should stay at one height:
     |dy| after 500 and 1500 px (19 and 58 mm: a text column is about 50-70 mm), p50 / p95, and the share of seeds that get that far;
   kollemata: columns where the vertical fibre is confident over much of the height (peaks of the per-column mean V confidence,
     above median + 4 MAD, 500 px apart at least: a sheet is ~4000 px): their count, spacing (median, and its coefficient of variation: regularity),
     and straightness (each followed up and down from mid-height: |dx| between its ends, px). */
static void line_metrics(FILE *lg, const char *tag, const uint8_t *img, int W, int H, int ds, const ofield *o)
{
    (void)img, (void)W, (void)H, (void)ds;
    const int L1 = 500, L2 = 1500;
    const int nsx = o->w / 512 + 1, nsy = o->h / 64 + 1;
    float *d1 = malloc(sizeof(float) * (size_t)(nsx * nsy + 1)), *d2 = malloc(sizeof(float) * (size_t)(nsx * nsy + 1)), *tr = malloc(sizeof(float) * (size_t)(L2 + 1));
    int n1 = 0, n2 = 0, ns = 0;
    for (int y = 32; y < o->h; y += 64)
        for (int x = 256; x < o->w; x += 512) {
            double a, c;
            ofield_at(o, x, y, 0, &a, &c);
            if (!(c > 0.1)) continue;
            ns++;
            const int k = track(o, 0, x, y, L2 + 1, tr);
            if (k > L1) d1[n1++] = fabsf(tr[L1] - tr[0]);
            if (k > L2) d2[n2++] = fabsf(tr[L2] - tr[0]);
        }
    fprintf(lg, "%-14s lines: |dy| after %d px p50 %.1f p95 %.1f px (%d of %d seeds) | after %d px p50 %.1f p95 %.1f px (%d)\n", tag, L1, fq(d1, n1, 0.5), fq(d1, n1, 0.95),
            n1, ns, L2, fq(d2, n2, 0.5), fq(d2, n2, 0.95), n2);
    free(d1), free(d2), free(tr);
    /* kollemata */
    float *col = calloc((size_t)o->w, sizeof(float)), *sm = calloc((size_t)o->w, sizeof(float));
    for (int x = 0; x < o->w; x++) {
        double sc = 0;
        int nn = 0;
        for (int y = 0; y < o->h; y += 2) {
            double a, c;
            ofield_at(o, x, y, 1, &a, &c);
            const double tot = o->p[2][(size_t)y * (size_t)o->w + (size_t)x] + o->p[5][(size_t)y * (size_t)o->w + (size_t)x];
            if (tot > 0.02) sc += c, nn++;   /* where there is texture at all */
        }
        col[x] = nn > o->h / 8 ? (float)(sc / nn) : 0;
    }
    for (int x = 0; x < o->w; x++) {
        double a = 0;
        int nn = 0;
        for (int d = -3; d <= 3; d++)
            if (x + d >= 0 && x + d < o->w) a += col[x + d], nn++;
        sm[x] = (float)(a / nn);
    }
    float *tmp = malloc(sizeof(float) * (size_t)o->w);
    int nt = 0;
    for (int x = 0; x < o->w; x++)
        if (sm[x] > 0) tmp[nt++] = sm[x];
    const double med = fq(tmp, nt, 0.5);
    for (int i = 0; i < nt; i++) tmp[i] = fabsf(tmp[i] - (float)med);
    const double mad = fq(tmp, nt, 0.5), th = med + 4 * mad;
    int *pk = malloc(sizeof(int) * (size_t)(o->w / 500 + 2)), np = 0;
    for (int x = 0; x < o->w; x++) {
        if (!(sm[x] > th)) continue;
        int best = 1;
        for (int d = -500; d <= 500 && best; d++)
            if (d && x + d >= 0 && x + d < o->w && (sm[x + d] > sm[x] || (sm[x + d] == sm[x] && d < 0))) best = 0;
        if (best) pk[np++] = x;
    }
    if (getenv("UW_KOLL_X")) {   /* given columns instead of the detected peaks (the same kollemata across flats) */
        free(pk), pk = malloc(sizeof(int) * 4096), np = 0;
        for (const char *c = getenv("UW_KOLL_X"); *c && np < 4096;) {
            char *e;
            const long v = strtol(c, &e, 10);
            if (e == c) break;
            if (v >= 0 && v < o->w) pk[np++] = (int)v;
            c = *e ? e + 1 : e;
        }
    }
    float *sp = malloc(sizeof(float) * (size_t)(np + 1)), *dx = malloc(sizeof(float) * (size_t)(np + 1)), *up = malloc(sizeof(float) * (size_t)(o->h + 1)),
          *dn = malloc(sizeof(float) * (size_t)(o->h + 1));
    int nsp = 0, ndx = 0;
    double ssum = 0, ssq = 0;
    for (int i = 1; i < np; i++) {
        const double d = pk[i] - pk[i - 1];
        if (d < 12000) sp[nsp++] = (float)d, ssum += d, ssq += d * d;   /* a gap past 12000 px: no data between */
    }
    for (int i = 0; i < np; i++) {
        const int y0 = o->h / 2, ku = track(o, 1, pk[i], y0, o->h - y0, dn);
        /* up (-y): dx per -1 y is -(-tan a) */
        double q = pk[i], sl = 0;
        int k = 0, gap = 0;
        for (int y = y0; y >= 0; y--, k++) {
            const int x = (int)lround(q);
            if (x < 0 || x >= o->w) break;
            double a, c;
            ofield_at(o, x, y, 1, &a, &c);
            if (c > 0.03) sl = tan(a), gap = 0;
            else if (++gap > 64) break;
            up[k] = (float)q;
            q += sl;
        }
        if (ku > o->h / 4 && k > o->h / 4) dx[ndx++] = fabsf(dn[ku - 1] - up[k - 1]);
        if (getenv("UW_KOLL_LIST"))
            fprintf(lg, "%-14s   kollema x %d: followed down %d up %d px, ends x %.0f (bottom) %.0f (top), |dx| %.1f\n", tag, pk[i], ku, k, ku ? dn[ku - 1] : NAN,
                    k ? up[k - 1] : NAN, ku && k ? fabsf(dn[ku - 1] - up[k - 1]) : NAN);
    }
    const double mean = nsp ? ssum / nsp : NAN, cv = nsp > 1 ? sqrt(fmax(0, ssq / nsp - mean * mean)) / mean : NAN;
    fprintf(lg, "%-14s kollemata: %d columns, spacing p50 %.0f px, CV %.2f | |dx| end to end p50 %.1f p95 %.1f px (%d followed over half the height)\n", tag, np,
            fq(sp, nsp, 0.5), cv, fq(dx, ndx, 0.5), fq(dx, ndx, 0.95), ndx);
    free(col), free(sm), free(tmp), free(pk), free(sp), free(dx), free(up), free(dn);
}

/* Page height from wrap to wrap: each wrap's flattened v fitted as a + b row + c u (least squares over its vertices). In an ideal
   page b (the page height's scale) is the same in every wrap; c is the rows' tilt in the page (a helical roll: real, if fibres are
   straight), the same everywhere too; what the plane leaves is bending. Reported over the wraps of 1000 vertices or more: b p50 and
   its spread p5..p95 (% of p50), the tilt atan(c) p50 and p5..p95 (deg), the rms residual (CT voxels) p50 / p95. */
static void height_metrics(FILE *lg, const char *tag, const mesh *m, const double *uv, const strip *S)
{
    const int nw = S->nw;
    double *M = calloc((size_t)nw * 10, 8);   /* n, sr, su, sv, srr, sru, suu, srv, suv, svv */
    for (int v = 0; v < m->nv; v++) {
        const int w = S->wof[m->gc[v]];
        const double r = m->gr[v], u = uv[2 * v], y = uv[2 * v + 1];
        double *a = M + 10 * w;
        a[0]++, a[1] += r, a[2] += u, a[3] += y, a[4] += r * r, a[5] += r * u, a[6] += u * u, a[7] += r * y, a[8] += u * y, a[9] += y * y;
    }
    float *bs = malloc(sizeof(float) * (size_t)nw), *cs = malloc(sizeof(float) * (size_t)nw), *rs = malloc(sizeof(float) * (size_t)nw);
    int n = 0;
    for (int w = 0; w < nw; w++) {
        const double *a = M + 10 * w, N = a[0];
        if (N < 1000) continue;
        const double mr = a[1] / N, mu = a[2] / N, my = a[3] / N;
        const double rr = a[4] / N - mr * mr, ru = a[5] / N - mr * mu, uu = a[6] / N - mu * mu, ry = a[7] / N - mr * my, uy = a[8] / N - mu * my, yy = a[9] / N - my * my;
        const double det = rr * uu - ru * ru;
        if (!(det > 0)) continue;
        const double b = (ry * uu - uy * ru) / det, c = (uy * rr - ry * ru) / det, res = yy - b * ry - c * uy;
        bs[n] = (float)b, cs[n] = (float)(atan(c) * 180 / M_PI), rs[n] = (float)sqrt(fmax(0, res)), n++;
    }
    const double b50 = fq(bs, n, 0.5), b5 = fq(bs, n, 0.05), b95 = fq(bs, n, 0.95);
    fprintf(lg, "%-8s page height: per wrap v = a + b row + c u: b p50 %.4f p5..p95 %.4f..%.4f (%.2f%% of p50) | tilt p50 %.2f p5..p95 %.2f..%.2f deg | bending rms p50 %.1f p95 %.1f CT voxels (%d wraps)\n",
            tag, b50, b5, b95, 100 * (b95 - b5) / b50, fq(cs, n, 0.5), fq(cs, n, 0.05), fq(cs, n, 0.95), fq(rs, n, 0.5), fq(rs, n, 0.95), n);
    free(M), free(bs), free(cs), free(rs);
}

/* Where the angle distortion is: s1/s2 p50 (area weighted) per wrap and per band of 280 strip rows */
static void dist_where(FILE *lg, const char *tag, const mesh *m, const double *uv, const strip *S)
{
    const int nb = (S->R + 279) / 280;
    wa *an = malloc(sizeof *an * (size_t)(m->nt + 1));
    int *wt = malloc(sizeof(int) * (size_t)(m->nt + 1));
    size_t n = 0;
    for (int t = 0; t < m->nt; t++) {
        const int *v = m->tri + 3 * t;
        double g[6], A, J[4];
        if (tri_frame(m->P + 3 * v[0], m->P + 3 * v[1], m->P + 3 * v[2], g, &A)) continue;
        tri_jac(g, uv, v, J);
        if (!(J[0] * J[3] - J[1] * J[2] > 0)) continue;
        double s1, s2, ph, ro;
        svd2(J, &s1, &s2, &ph, &ro);
        an[n] = (wa){A, s1 / s2}, wt[n] = t, n++;
    }
    wa *sub = malloc(sizeof *sub * (n + 1));
    fprintf(lg, "%-8s angle s1/s2 p50 by wrap:", tag);
    for (int w = 0; w < S->nw; w++) {
        size_t k = 0;
        for (size_t i = 0; i < n; i++)
            if (S->wof[m->gc[m->tri[3 * wt[i]]]] == w) sub[k++] = an[i];
        if (k < 1000) continue;
        qsort(sub, k, sizeof *sub, cmpwa);
        fprintf(lg, " w%03d %.3f", S->num[w], wq(sub, k, 0.5));
    }
    fprintf(lg, "\n%-8s angle s1/s2 p50 by row band of 280 (z up the strip):", tag);
    for (int b = 0; b < nb; b++) {
        size_t k = 0;
        for (size_t i = 0; i < n; i++)
            if (m->gr[m->tri[3 * wt[i]]] / 280 == b) sub[k++] = an[i];
        if (k < 1000) continue;
        qsort(sub, k, sizeof *sub, cmpwa);
        fprintf(lg, " r%d %.3f", b * 280, wq(sub, k, 0.5));
    }
    fprintf(lg, "\n");
    free(an), free(wt), free(sub);
}

static void image_metrics(FILE *lg, const char *tag, const uint8_t *img, int W, int H, int ds)
{
    ofield o;
    if (ofield_build(img, W, H, ds, 1, 8, &o)) return;
    const size_t cap = (size_t)(o.w / 8 + 1) * (size_t)(o.h / 8 + 1);
    wa *h = malloc(cap * sizeof *h), *v = malloc(cap * sizeof *v);
    size_t nh = 0, nv = 0;
    for (int y = 4; y < o.h; y += 8)
        for (int x = 4; x < o.w; x += 8) {
            double a, c;
            ofield_at(&o, x, y, 0, &a, &c);
            if (c > 0.1) h[nh++] = (wa){c, fabs(a) * 180 / M_PI};
            ofield_at(&o, x, y, 1, &a, &c);
            if (c > 0.1) v[nv++] = (wa){c, fabs(a) * 180 / M_PI};
        }
    qsort(h, nh, sizeof *h, cmpwa), qsort(v, nv, sizeof *v, cmpwa);
    fprintf(lg, "%-14s image fibres: H |angle| p50 %.2f p95 %.2f rms %.2f deg (%zu windows) | V p50 %.2f p95 %.2f rms %.2f deg (%zu windows)\n", tag, wq(h, nh, 0.5),
            wq(h, nh, 0.95), wrms(h, nh), nh, wq(v, nv, 0.5), wq(v, nv, 0.95), wrms(v, nv), nv);
    free(h), free(v);
    line_metrics(lg, tag, img, W, H, ds, &o);
    ofield_free(&o);
}

/* ---- raster and render ---- */
typedef struct {
    const mesh *m;
    const double *uv;
    double u0, v0, os;
    long ow, oh, sw;   /* sw: stripe width (px) */
    const int *so, *sl;   /* per stripe its triangles (CSR) */
    float *gc, *gr;    /* per pixel: strip grid column / row (NaN: none) */
    const uint8_t *bad;   /* per triangle: folded (not drawn) */
} rastjob;
static void k_rast(void *c, long lo, long hi, int tid)
{
    (void)tid;
    rastjob *R = c;
    const mesh *m = R->m;
    for (long s = lo; s < hi; s++) {
        const long x0 = s * R->sw, x1 = x0 + R->sw < R->ow ? x0 + R->sw : R->ow;
        for (int q = R->so[s]; q < R->so[s + 1]; q++) {
            const int t = R->sl[q], *v = m->tri + 3 * t;
            if (R->bad && R->bad[t]) continue;
            double px[3], py[3];
            for (int k = 0; k < 3; k++) px[k] = (R->uv[2 * v[k]] - R->u0) / R->os, py[k] = (R->uv[2 * v[k] + 1] - R->v0) / R->os;
            const double den = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2]);
            if (fabs(den) < 1e-12) continue;
            long xa = (long)ceil(fmin(px[0], fmin(px[1], px[2]))), xb = (long)floor(fmax(px[0], fmax(px[1], px[2])));
            long ya = (long)ceil(fmin(py[0], fmin(py[1], py[2]))), yb = (long)floor(fmax(py[0], fmax(py[1], py[2])));
            if (xa < x0) xa = x0;
            if (xb >= x1) xb = x1 - 1;
            if (ya < 0) ya = 0;
            if (yb >= R->oh) yb = R->oh - 1;
            for (long y = ya; y <= yb; y++)
                for (long x = xa; x <= xb; x++) {
                    const double l0 = ((py[1] - py[2]) * (x - px[2]) + (px[2] - px[1]) * (y - py[2])) / den, l1 = ((py[2] - py[0]) * (x - px[2]) + (px[0] - px[2]) * (y - py[2])) / den,
                                 l2 = 1 - l0 - l1;
                    if (l0 < -1e-9 || l1 < -1e-9 || l2 < -1e-9) continue;
                    const size_t o = (size_t)y * (size_t)R->ow + (size_t)x;
                    R->gc[o] = (float)(l0 * m->gc[v[0]] + l1 * m->gc[v[1]] + l2 * m->gc[v[2]]), R->gr[o] = (float)(l0 * m->gr[v[0]] + l1 * m->gr[v[1]] + l2 * m->gr[v[2]]);
                }
        }
    }
}
/* the 3D point and unit normal of a fractional strip-grid position (bilinear where the 4 corners are valid, else the valid corners' mean;
   the normal from the grid's column / row differences at the nearest vertex) */
static int grid_point(const strip *S, double gc, double gr, double p[3], double n[3])
{
    int c0 = (int)floor(gc), r0 = (int)floor(gr);
    if (c0 < 0) c0 = 0;
    if (r0 < 0) r0 = 0;
    if (c0 > S->SW - 2) c0 = S->SW - 2;
    if (r0 > S->R - 2) r0 = S->R - 2;
    const double fc = fmin(fmax(gc - c0, 0), 1), fr = fmin(fmax(gr - r0, 0), 1);
    double ws = 0;
    p[0] = p[1] = p[2] = 0;
    for (int k = 0; k < 4; k++) {
        const size_t i = (size_t)(r0 + (k >> 1)) * (size_t)S->SW + (size_t)(c0 + (k & 1));
        if (!isfinite(S->Z[i])) continue;
        const double w = ((k & 1) ? fc : 1 - fc) * ((k >> 1) ? fr : 1 - fr) + 1e-6;
        p[0] += w * S->X[i], p[1] += w * S->Y[i], p[2] += w * S->Z[i], ws += w;
    }
    if (!(ws > 0)) return -1;
    for (int d = 0; d < 3; d++) p[d] /= ws;
    const int c = (int)lround(gc), r = (int)lround(gr);
    double dc[3] = {0, 0, 0}, dr[3] = {0, 0, 0};
#define GP(rr, cc, d) ((d) == 0 ? S->X : (d) == 1 ? S->Y : S->Z)[(size_t)(rr) * (size_t)S->SW + (size_t)(cc)]
#define GOK(rr, cc) ((rr) >= 0 && (cc) >= 0 && (rr) < S->R && (cc) < S->SW && isfinite(GP(rr, cc, 2)))
    const int ca = GOK(r, c - 1) ? c - 1 : c, cb = GOK(r, c + 1) ? c + 1 : c, ra = GOK(r - 1, c) ? r - 1 : r, rb = GOK(r + 1, c) ? r + 1 : r;
    n[0] = n[1] = n[2] = 0;
    if (!GOK(r, c) || ca == cb || ra == rb) return 0;
    for (int d = 0; d < 3; d++) dc[d] = GP(r, cb, d) - GP(r, ca, d), dr[d] = GP(rb, c, d) - GP(ra, c, d);
#undef GP
#undef GOK
    n[0] = dc[1] * dr[2] - dc[2] * dr[1], n[1] = dc[2] * dr[0] - dc[0] * dr[2], n[2] = dc[0] * dr[1] - dc[1] * dr[0];
    const double l = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (!(l > 0)) return n[0] = n[1] = n[2] = 0, 0;
    for (int d = 0; d < 3; d++) n[d] /= l;
    return 0;
}
/* The volume a render samples may be another frame than the strip's (CT level-2 voxels): v = (p + 0.5) f - 0.5 - org (x, y, z).
   Mode 0 (the CT): the brightest mean of 3 along the normal. Mode 1 (ink): the max (out) and the mean (out2) of the samples. */
static double RX_f = 1, RX_org[3];
static int RX_mode, RX_off;   /* mode 2: one sample at RX_off along the normal */
static uint8_t *RX_out2;
static double (*RX_umb)[3];   /* uw ink --umb: lines z y x; the normal turned outward (away from the curve) */
static int RX_numb;
static _Atomic long RX_flip, RX_nflip;
static void umb_orient(const double p[3], double n[3]);
static int gpx(const strip *S, double gc, double gr, double p[3], double n[3])
{
    const int r = grid_point(S, gc, gr, p, n);
    if (!r) umb_orient(p, n);
    for (int d = 0; d < 3; d++) p[d] = (p[d] + 0.5) * RX_f - 0.5 - RX_org[d];
    return r;
}
static void umb_orient(const double p[3], double n[3])   /* (level-2 p) n turned away from the umbilicus curve */
{
    if (RX_numb) {
        int k = 0;
        while (k + 1 < RX_numb && RX_umb[k + 1][0] < p[2]) k++;
        double uy = RX_umb[k][1], ux = RX_umb[k][2];
        if (k + 1 < RX_numb && p[2] > RX_umb[k][0]) {
            const double t = fmin(1, (p[2] - RX_umb[k][0]) / fmax(1e-9, RX_umb[k + 1][0] - RX_umb[k][0]));
            uy += t * (RX_umb[k + 1][1] - uy), ux += t * (RX_umb[k + 1][2] - ux);
        }
        if (n[0] * (p[0] - ux) + n[1] * (p[1] - uy) < 0) n[0] = -n[0], n[1] = -n[1], n[2] = -n[2], RX_flip++;
        RX_nflip++;
    }
}
typedef struct { const strip *S; const float *gc, *gr; const uint32_t *idx; long a, b; int depth; const uint8_t *slab; int64_t za, zb, ylo, ny, xlo, nx; uint8_t *out; } rendjob;
/* mega infer --wins output: 128^3 u8 chunks of the CT level-2 grid, sorted keys; a voxel outside them reads -1 (no prediction) */
static int64_t *RX_spk, RX_spn;
static uint8_t *read_zst(const char *path, size_t *n);
static uint8_t *_Atomic *RX_spv;   /* loaded on first touch (uw ink --ink DIR[,DIR...]: the chunks of several runs, disjoint) */
static uint16_t *RX_spd;
static const char **RX_dirs;
static pthread_mutex_t RX_lk[64] = {[0 ... 63] = PTHREAD_MUTEX_INITIALIZER};
static _Atomic int RX_bad;
static const uint8_t RX_zero[128 * 128 * 128];
static const uint8_t *sp_chunk(int64_t i)
{
    uint8_t *c = RX_spv[i];
    if (c) return c;
    pthread_mutex_t *m = &RX_lk[i & 63];
    pthread_mutex_lock(m);
    if (!(c = RX_spv[i])) {
        const int64_t k = RX_spk[i];
        char cp[1400];
        snprintf(cp, sizeof cp, "%s/ink/%lld.%lld.%lld.u8.zst", RX_dirs[RX_spd[i]], (long long)(k >> 40), (long long)((k >> 20) & 0xfffff), (long long)(k & 0xfffff));
        size_t cn = 0;
        c = read_zst(cp, &cn);
        if (!c || cn != 128 * 128 * 128) {
            if (!RX_bad++) fprintf(stderr, "uw ink: cannot read %s\n", cp);
            free(c), c = (uint8_t *)RX_zero;
        }
        RX_spv[i] = c;
    }
    pthread_mutex_unlock(m);
    return c;
}
static inline int64_t spk3(int64_t z, int64_t y, int64_t x) { return (z << 40) | (y << 20) | x; }
static int sp_vox(int64_t z, int64_t y, int64_t x)
{
    if (z < 0 || y < 0 || x < 0) return -1;
    const int64_t k = spk3(z >> 7, y >> 7, x >> 7);
    int64_t lo = 0, hi = RX_spn;
    while (lo < hi) {
        const int64_t m = (lo + hi) / 2;
        if (RX_spk[m] < k) lo = m + 1;
        else hi = m;
    }
    if (lo >= RX_spn || RX_spk[lo] != k) return -1;
    const uint8_t v = sp_chunk(lo)[(((z & 127) << 7) | (y & 127)) << 7 | (x & 127)];
    return v ? v : -1;   /* (0: no window reached it) */
}
static double sp_lin(double z, double y, double x)
{
    const int64_t z0 = (int64_t)floor(z), y0 = (int64_t)floor(y), x0 = (int64_t)floor(x);
    const double fz = z - (double)z0, fy = y - (double)y0, fx = x - (double)x0;
    double v = 0, ws = 0;
    for (int k = 0; k < 8; k++) {
        const int s = sp_vox(z0 + (k >> 2), y0 + ((k >> 1) & 1), x0 + (k & 1));
        if (s < 0) continue;
        const double w = ((k >> 2) ? fz : 1 - fz) * (((k >> 1) & 1) ? fy : 1 - fy) * ((k & 1) ? fx : 1 - fx);
        v += w * s, ws += w;
    }
    return ws > 0.5 ? v / ws : -1;
}
static double slab_lin(const rendjob *J, double z, double y, double x)
{
    z -= (double)J->za, y -= (double)J->ylo, x -= (double)J->xlo;
    const int64_t z0 = (int64_t)floor(z), y0 = (int64_t)floor(y), x0 = (int64_t)floor(x);
    if (z0 < 0 || y0 < 0 || x0 < 0 || z0 + 1 >= J->zb - J->za || y0 + 1 >= J->ny || x0 + 1 >= J->nx) return -1;
    const double fz = z - (double)z0, fy = y - (double)y0, fx = x - (double)x0;
    double v = 0;
    for (int c = 0; c < 8; c++)
        v += (c & 4 ? fz : 1 - fz) * (c & 2 ? fy : 1 - fy) * (c & 1 ? fx : 1 - fx) *
             J->slab[((size_t)(z0 + (c >> 2 & 1)) * (size_t)J->ny + (size_t)(y0 + (c >> 1 & 1))) * (size_t)J->nx + (size_t)(x0 + (c & 1))];
    return v;
}
static void k_render(void *c, long lo, long hi, int tid)
{
    (void)tid;
    rendjob *J = c;
    for (long q = J->a + lo; q < J->a + hi; q++) {
        const uint32_t o = J->idx[q];
        double p[3], n[3];
        if (gpx(J->S, J->gc[o], J->gr[o], p, n)) continue;
        double best = -1;
        const int dp = (n[0] == 0 && n[1] == 0 && n[2] == 0) ? 0 : J->depth;
        if (RX_mode == 2) {
            if (!dp) continue;
            const double z = p[2] + RX_off * n[2], y = p[1] + RX_off * n[1], x = p[0] + RX_off * n[0];
            const double s = RX_spk ? sp_lin(z, y, x) : slab_lin(J, z, y, x);
            if (s >= 0) J->out[o] = (uint8_t)lround(fmax(1, s));   /* (0 stays "no sample") */
            continue;
        }
        if (RX_mode == 1) {
            double mx = -1, sm = 0;
            int ns = 0;
            for (int d = -dp; d <= dp; d++) {
                const double s = RX_spk ? sp_lin(p[2] + d * n[2], p[1] + d * n[1], p[0] + d * n[0]) : slab_lin(J, p[2] + d * n[2], p[1] + d * n[1], p[0] + d * n[0]);
                if (s >= 0) mx = fmax(mx, s), sm += s, ns++;
            }
            if (ns) J->out[o] = (uint8_t)lround(mx), RX_out2[o] = (uint8_t)lround(sm / ns);
            continue;
        }
        for (int d = -dp; d <= dp; d++) {
            double v = 0;
            int nv = 0;
            for (int t = d - 1; t <= d + 1; t++) {
                const double s = slab_lin(J, p[2] + t * n[2], p[1] + t * n[1], p[0] + t * n[0]);
                if (s >= 0) v += s, nv++;
            }
            if (nv && v / nv > best) best = v / nv;
        }
        if (best >= 0) J->out[o] = (uint8_t)lround(best);
    }
}
static int render(const strip *S, zarr *ct, const float *gc, const float *gr, long ow, long oh, int depth, uint8_t *out)
{
    const size_t N = (size_t)ow * (size_t)oh;
    const int BZ = 32;
    const int64_t *cs = zarr_shape(ct);
    const int nb = (int)(cs[0] / BZ) + 2;
    uint32_t *cnt = calloc((size_t)nb + 1, 4), *idx;
    uint8_t *band = malloc(N);   /* 1: no point (skipped); the band itself is recomputed in the fill pass */
    for (size_t o = 0; o < N; o++) {
        band[o] = 1;
        if (!isfinite(gc[o])) continue;
        double p[3], n[3];
        if (gpx(S, gc[o], gr[o], p, n)) continue;
        int b = (int)floor(p[2] / BZ);
        b = b < 0 ? 0 : b >= nb ? nb - 1 : b;
        cnt[b + 1]++, band[o] = 0;
    }
    for (int b = 0; b < nb; b++) cnt[b + 1] += cnt[b];
    const size_t tot = cnt[nb];
    idx = malloc(sizeof *idx * (tot ? tot : 1));
    uint32_t *fillp = malloc(sizeof *fillp * (size_t)nb);
    memcpy(fillp, cnt, sizeof *fillp * (size_t)nb);
    for (size_t o = 0; o < N; o++) {
        if (band[o]) continue;
        double p[3], n[3];
        gpx(S, gc[o], gr[o], p, n);
        int b = (int)floor(p[2] / BZ);
        b = b < 0 ? 0 : b >= nb ? nb - 1 : b;
        idx[fillp[b]++] = (uint32_t)o;
    }
    free(fillp), free(band);
    uint8_t *slab = nullptr;
    size_t slabcap = 0;
    for (int b = 0; b < nb; b++) {
        if (cnt[b + 1] == cnt[b]) continue;
        int64_t za = (int64_t)b * BZ - depth - 3, zb = (int64_t)(b + 1) * BZ + depth + 4;
        double ylo = INFINITY, yhi = -INFINITY, xlo = INFINITY, xhi = -INFINITY;
        for (uint32_t q = cnt[b]; q < cnt[b + 1]; q++) {
            double p[3], n[3];
            gpx(S, gc[idx[q]], gr[idx[q]], p, n);
            ylo = fmin(ylo, p[1]), yhi = fmax(yhi, p[1]), xlo = fmin(xlo, p[0]), xhi = fmax(xhi, p[0]);
        }
        za = za < 0 ? 0 : za, zb = zb > cs[0] ? cs[0] : zb;
        int64_t y0 = (int64_t)floor(ylo) - depth - 3, y1 = (int64_t)ceil(yhi) + depth + 4, x0 = (int64_t)floor(xlo) - depth - 3, x1 = (int64_t)ceil(xhi) + depth + 4;
        y0 = y0 < 0 ? 0 : y0, x0 = x0 < 0 ? 0 : x0, y1 = y1 > cs[1] ? cs[1] : y1, x1 = x1 > cs[2] ? cs[2] : x1;
        if (zb <= za || y1 <= y0 || x1 <= x0) continue;
        const size_t need = (size_t)(zb - za) * (size_t)(y1 - y0) * (size_t)(x1 - x0);
        if (need > slabcap) free(slab), slab = malloc(need), slabcap = need;
        if (!slab || zarr_read(ct, (int64_t[]){za, y0, x0}, (int64_t[]){zb - za, y1 - y0, x1 - x0}, slab)) return fprintf(stderr, "uw flat: CT read failed\n"), -1;
        rendjob J = {S, gc, gr, idx, cnt[b], cnt[b + 1], depth, slab, za, zb, y0, y1 - y0, x0, x1 - x0, out};
        parfor_g((long)(cnt[b + 1] - cnt[b]), NTH, 1024, k_render, &J);
    }
    free(slab), free(idx), free(cnt);
    return 0;
}

/* ---- folds of the blended map ----
   A triangle is folded when its signed uv area is below 1e-3 of T's (T is flip-free). Where they are: per wrap, and how many lie
   in a blend ramp (within R lattice columns of a chunk boundary). Their vertices' displacements from T are relaxed to their
   neighbours' mean (the set grown by a ring every 10 rounds, at most 100 rounds); triangles still folded are returned (1 each)
   and not drawn. */
static uint8_t *untangle(FILE *lg, mesh *m, const strip *S, int D0, int S_l, int R_l)
{
    const size_t n2 = (size_t)m->nv * 2;
    uint8_t *vb = calloc((size_t)m->nv + 1, 1), *tb = calloc((size_t)m->nt + 1, 1);
    long nb = count_flips(m, m->uv, vb);
    long *pw = calloc((size_t)S->nw, sizeof *pw), ramp = 0;
    for (int t = 0; t < m->nt; t++) {
        const int *v = m->tri + 3 * t;
        const double *a = m->uv + 2 * v[0], *b = m->uv + 2 * v[1], *c = m->uv + 2 * v[2], *a0 = m->uv0 + 2 * v[0], *b0 = m->uv0 + 2 * v[1], *c0 = m->uv0 + 2 * v[2];
        const double d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]), d0 = (b0[0] - a0[0]) * (c0[1] - a0[1]) - (b0[1] - a0[1]) * (c0[0] - a0[0]);
        if (d > 1e-3 * d0) continue;
        const int J = m->gc[v[0]] / D0, jm = J % S_l;
        pw[S->wof[m->gc[v[0]]]]++, ramp += jm < R_l || jm >= S_l - R_l;
    }
    if (getenv("UW_FOLDDIAG")) {   /* what the folds sit on: per wrap, the folds and the base rates of the 3D defects */
        const int K = 16;
        long *wt = calloc((size_t)S->nw * 8, sizeof *wt);   /* per wrap: tris, backtrack tris, folds, folds inverted, folds on backtrack, folds within 8 cols of the cut, folds in a ramp, folds 3D-tiny (a3 < 0.1 a0) */
        double *wa = calloc((size_t)S->nw * 2, 8);
#define SP(r, c, d) ((d) == 0 ? S->X : (d) == 1 ? S->Y : S->Z)[(size_t)(r) * (size_t)S->SW + (size_t)(c)]
        for (int t = 0; t < m->nt; t++) {
            const int *v = m->tri + 3 * t;
            const int r = m->gr[v[0]], c = m->gc[v[0]], w = S->wof[c];
            const double *a = m->uv + 2 * v[0], *b = m->uv + 2 * v[1], *cc = m->uv + 2 * v[2], *a0 = m->uv0 + 2 * v[0], *b0 = m->uv0 + 2 * v[1], *c0 = m->uv0 + 2 * v[2];
            const double d = (b[0] - a[0]) * (cc[1] - a[1]) - (b[1] - a[1]) * (cc[0] - a[0]), d0 = (b0[0] - a0[0]) * (c0[1] - a0[1]) - (b0[1] - a0[1]) * (c0[0] - a0[0]);
            const double *P0 = m->P + 3 * v[0], *P1 = m->P + 3 * v[1], *P2 = m->P + 3 * v[2];
            const double e1[3] = {P1[0] - P0[0], P1[1] - P0[1], P1[2] - P0[2]}, e2[3] = {P2[0] - P0[0], P2[1] - P0[1], P2[2] - P0[2]};
            const double cr[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
            const double a3 = sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]), ar = a3 / fmax(1e-9, fabs(d0));
            int bt = 0;
            if (c - K >= 0 && c + K < S->SW && c + D0 < S->SW && isfinite(SP(r, c - K, 2)) && isfinite(SP(r, c + K, 2)) && isfinite(SP(r, c + D0, 2)) && isfinite(SP(r, c, 2))
                && S->wof[c - K] == w && S->wof[c + K] == w) {
                double dot = 0;
                for (int k = 0; k < 3; k++) dot += (SP(r, c + D0, k) - SP(r, c, k)) * (SP(r, c + K, k) - SP(r, c - K, k));
                bt = dot < 0;
            }
            long *q = wt + (size_t)w * 8;
            q[0]++, q[1] += bt;
            if (d > 1e-3 * d0) continue;
            const int J = c / D0, jm = J % S_l, sd = c - S->c0[w] < S->c0[w] + S->wd[w] - 1 - c ? c - S->c0[w] : S->c0[w] + S->wd[w] - 1 - c;
            q[2]++, q[3] += d < 0, q[4] += bt, q[5] += sd < 8, q[6] += jm < R_l || jm >= S_l - R_l, q[7] += ar < 0.1;
            wa[2 * w] += ar, wa[2 * w + 1]++;
        }
#undef SP
        fprintf(lg, "fold diag: per wrap: triangles, backtrack%% (the column step against the wrap's +-%d direction), folds, of them: inverted, on backtrack, within 8 cols of the cut, in a ramp, 3D area < 0.1 of T's; mean 3D/T area of folds\n", K);
        long T8[8] = {0};
        for (int w = 0; w < S->nw; w++) {
            const long *q = wt + (size_t)w * 8;
            for (int k = 0; k < 8; k++) T8[k] += q[k];
            if (!q[2] && (double)q[1] / fmax(1, q[0]) < 0.002) continue;
            fprintf(lg, "  w%03d tris %8ld backtrack %6.3f%% | folds %5ld: inverted %5ld, on backtrack %5ld, near cut %4ld, ramp %4ld, 3D-tiny %4ld; 3D/T %.3f\n", S->num[w], q[0], 100.0 * q[1] / fmax(1, q[0]), q[2], q[3], q[4],
                    q[5], q[6], q[7], wa[2 * w] / fmax(1, wa[2 * w + 1]));
        }
        fprintf(lg, "  all  tris %8ld backtrack %6.3f%% | folds %5ld: inverted %5ld, on backtrack %5ld (%.1f%%; base %.3f%%), near cut %4ld, ramp %4ld, 3D-tiny %4ld\n", T8[0], 100.0 * T8[1] / fmax(1, T8[0]), T8[2], T8[3], T8[4],
                100.0 * T8[4] / fmax(1, T8[2]), 100.0 * T8[1] / fmax(1, T8[0]), T8[5], T8[6], T8[7]);
        free(wt), free(wa);
    }
    fprintf(lg, "folds after the blend: %ld triangles, %ld in a blend ramp; by wrap:", nb, ramp);
    for (int s = 0; s < S->nw; s++)
        if (pw[s]) fprintf(lg, " w%03d %ld", S->num[s], pw[s]);
    fprintf(lg, "\n");
    free(pw);
    double *dl = malloc(n2 * 8 + 8), *acc = malloc(n2 * 8 + 8);
    int *nn = malloc((size_t)m->nv * 4 + 4), rounds = 0;
    for (size_t i = 0; i < n2; i++) dl[i] = m->uv[i] - m->uv0[i];
    const int maxr = getenv("UW_RELAX") ? atoi(getenv("UW_RELAX")) : 0;   /* relaxing made folds worse (19 -> 149 on w505..w507): off */
    for (; nb && rounds < maxr; rounds++) {
        memset(acc, 0, n2 * 8), memset(nn, 0, (size_t)m->nv * 4);
        for (int t = 0; t < m->nt; t++) {
            const int *v = m->tri + 3 * t;
            if (!vb[v[0]] && !vb[v[1]] && !vb[v[2]]) continue;
            for (int a = 0; a < 3; a++)
                if (vb[v[a]])
                    for (int b = 0; b < 3; b++)
                        if (a != b) acc[2 * v[a]] += dl[2 * v[b]], acc[2 * v[a] + 1] += dl[2 * v[b] + 1], nn[v[a]]++;
        }
        for (int v = 0; v < m->nv; v++)
            if (vb[v] && nn[v]) dl[2 * v] = acc[2 * v] / nn[v], dl[2 * v + 1] = acc[2 * v + 1] / nn[v], m->uv[2 * v] = m->uv0[2 * v] + dl[2 * v], m->uv[2 * v + 1] = m->uv0[2 * v + 1] + dl[2 * v + 1];
        nb = count_flips(m, m->uv, vb);
        if (nb && rounds % 10 == 9) {
            uint8_t *g = calloc((size_t)m->nv + 1, 1);
            for (int t = 0; t < m->nt; t++) {
                const int *v = m->tri + 3 * t;
                if (vb[v[0]] || vb[v[1]] || vb[v[2]]) g[v[0]] = g[v[1]] = g[v[2]] = 1;
            }
            memcpy(vb, g, (size_t)m->nv), free(g);
        }
    }
    long left = 0;
    for (int t = 0; t < m->nt; t++) {
        const int *v = m->tri + 3 * t;
        const double *a = m->uv + 2 * v[0], *b = m->uv + 2 * v[1], *c = m->uv + 2 * v[2], *a0 = m->uv0 + 2 * v[0], *b0 = m->uv0 + 2 * v[1], *c0 = m->uv0 + 2 * v[2];
        const double d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]), d0 = (b0[0] - a0[0]) * (c0[1] - a0[1]) - (b0[1] - a0[1]) * (c0[0] - a0[0]);
        if (!(d > 1e-3 * d0)) tb[t] = 1, left++;
    }
    fprintf(lg, "folds after %d relax rounds: %ld triangles (masked: not drawn)\n", rounds, left);
    free(dl), free(acc), free(nn), free(vb);
    return tb;
}

/* ---- the command ---- */
static const char *fopt(int argc, char **argv, const char *k, const char *d)
{
    for (int i = 4; i + 1 < argc; i++)
        if (!strcmp(argv[i], k)) return argv[i + 1];
    return d;
}
static int fhas(int argc, char **argv, const char *k)
{
    for (int i = 4; i < argc; i++)
        if (!strcmp(argv[i], k)) return 1;
    return 0;
}
static void before_image(const strip *S, const char *dir, int s0, int s1, int ds, uint8_t **img, int *W, int *H)   /* wraps s0..s1 (walk order) side by side as `uw wraps` rendered them, ds x down */
{
    int tw = 0, h = 0;
    uint8_t *im[1024] = {nullptr};
    int iw[1024] = {0};
    for (int s = s0; s <= s1 && s - s0 < 1024; s++) {
        char p[1200];
        snprintf(p, sizeof p, "%s/w%03d.pgm", dir, S->num[s]);
        int w, hh;
        im[s - s0] = pgm_read(p, &w, &hh);
        if (!im[s - s0]) continue;
        iw[s - s0] = w, tw += w / ds, h = hh / ds;
    }
    *W = tw, *H = h;
    *img = calloc((size_t)tw * (size_t)(h ? h : 1), 1);
    int x0 = 0;
    for (int s = s0; s <= s1 && s - s0 < 1024; s++) {
        uint8_t *a = im[s - s0];
        if (!a) continue;
        const int w = iw[s - s0], ow = w / ds;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < ow; x++) {
                unsigned sum = 0, z = 0;
                for (int i = 0; i < ds; i++)
                    for (int j = 0; j < ds; j++) {
                        const uint8_t v = a[(size_t)(y * ds + i) * (size_t)w + (size_t)(x * ds + j)];
                        sum += v, z += v == 0;
                    }
                (*img)[(size_t)y * (size_t)tw + (size_t)(x0 + x)] = z * 2 > (unsigned)(ds * ds) ? 0 : (uint8_t)(sum / (unsigned)(ds * ds - z));
            }
        x0 += ow, free(a);
    }
}
int cmd_flat(int argc, char **argv)
{
    if (getenv("UW_IMGMETRICS")) {   /* the image checks alone, on a rendered flat (PGM), to stdout */
        int W, H;
        uint8_t *img = pgm_read(getenv("UW_IMGMETRICS"), &W, &H);
        if (!img) return fprintf(stderr, "uw flat: cannot read %s\n", getenv("UW_IMGMETRICS")), 1;
        image_metrics(stdout, "image", img, W, H, 1);
        return free(img), 0;
    }
    if (argc < 4) {
        fprintf(stderr, "usage: uw flat WRDIR OUTDIR --ct ZARR [--native 4] [--wraps K0:K1] [--decim 2] [--chunk 1024] [--ramp 256] [--fibre 20] [--fibre-v 0]\n"
                        "               [--fibres ZARR [--fibre-scale 4]] [--iters 20] [--cg 40] [--tol 1e-4] [--ostep 4] [--depth 8] [--crop K0:K1[,..]]\n"
                        "               [--max-edge 3] [--no-render] [-v]\n");
        return 2;
    }
    const double T0 = fl_now();
    const char *e = getenv("UW_THREADS");
    NTH = e && atoi(e) > 0 ? atoi(e) : 16;
    const char *wr = argv[2], *out = argv[3], *ctp = fopt(argc, argv, "--ct", nullptr);
    const double nat = atof(fopt(argc, argv, "--native", "4")), os = atof(fopt(argc, argv, "--ostep", "4"));
    int k0 = 0, k1 = 999;
    sscanf(fopt(argc, argv, "--wraps", "0:999"), "%d:%d", &k0, &k1);
    const char *crops = fopt(argc, argv, "--crop", "");   /* K0:K1[,K0:K1...] */
    flopts o = {atoi(fopt(argc, argv, "--iters", "20")), atoi(fopt(argc, argv, "--cg", "40")), NTH, 20000, atoi(fopt(argc, argv, "--decim", "2")),
                fhas(argc, argv, "-v") ? 1 : fhas(argc, argv, "-vv") ? 2 : 1, atof(fopt(argc, argv, "--max-edge", "3")), atof(fopt(argc, argv, "--tol", "1e-4")), atof(fopt(argc, argv, "--fibre", "20")),
                atof(fopt(argc, argv, "--fibre-v", "0"))};
    if (fhas(argc, argv, "-vv")) o.verbose = 2;
    const int S_l = atoi(fopt(argc, argv, "--chunk", "1024")), R_l = atoi(fopt(argc, argv, "--ramp", "256")), depth = atoi(fopt(argc, argv, "--depth", "8")), D0 = o.decim < 1 ? 1 : o.decim;
    mkdir(out, 0755);
    char lp[1200];
    snprintf(lp, sizeof lp, "%s/metrics.txt", out);
    FILE *log = fopen(lp, "w");
    if (!log) return fprintf(stderr, "uw flat: cannot write %s\n", lp), 1;
    fprintf(log, "uw flat");
    for (int i = 2; i < argc; i++) fprintf(log, " %s", argv[i]);
    fprintf(log, "\n");
    strip S;
    if (strip_load(wr, nat, k0, k1, &S)) return 1;
    /* --smooth K: the flatten (and its metrics) on the surface box-smoothed over (2K+1)^2 vertices within each wrap; the render
       samples the vertices as loaded. Re-rooted vertices carry per-vertex noise of a few voxels, which is strain no map removes. */
    const int smooth = atoi(fopt(argc, argv, "--smooth", "0"));
    float *Xo = nullptr, *Yo = nullptr, *Zo = nullptr;
    if (smooth > 0) {
        const size_t N = (size_t)S.R * (size_t)S.SW;
        Xo = S.X, Yo = S.Y, Zo = S.Z, S.X = malloc(N * 4), S.Y = malloc(N * 4), S.Z = malloc(N * 4);
        for (int r = 0; r < S.R; r++)
            for (int c = 0; c < S.SW; c++) {
                const size_t i = (size_t)r * (size_t)S.SW + (size_t)c;
                S.X[i] = S.Y[i] = S.Z[i] = NAN;
                if (!isfinite(Zo[i])) continue;
                const int w = S.wof[c];
                double sx = 0, sy = 0, sz = 0;
                int n = 0;
                for (int dr = -smooth; dr <= smooth; dr++)
                    for (int dc = -smooth; dc <= smooth; dc++) {
                        const int rr = r + dr, cc = c + dc;
                        if (rr < 0 || cc < 0 || rr >= S.R || cc >= S.SW || S.wof[cc] != w) continue;
                        const size_t j = (size_t)rr * (size_t)S.SW + (size_t)cc;
                        if (isfinite(Zo[j])) sx += Xo[j], sy += Yo[j], sz += Zo[j], n++;
                    }
                S.X[i] = (float)(sx / n), S.Y[i] = (float)(sy / n), S.Z[i] = (float)(sz / n);
            }
        double d = 0;
        long nd = 0;
        for (size_t i = 0; i < N; i++)
            if (isfinite(Zo[i])) d += hypot(hypot(S.X[i] - Xo[i], S.Y[i] - Yo[i]), S.Z[i] - Zo[i]), nd++;
        printf("uw flat: flattening the surface smoothed over %d x %d vertices: mean shift %.2f CT voxels (the render samples the loaded vertices)\n", 2 * smooth + 1, 2 * smooth + 1, d / (double)(nd ? nd : 1));
    }
    const double T1 = fl_now();
    fibres F;
    const char *fz = fopt(argc, argv, "--fibres", "");   /* a fibre prediction zarr (else the renders' structure tensor) */
    const int have_f = *fz ? !fibres_from_zarr(&S, fz, atof(fopt(argc, argv, "--fibre-scale", "4")), D0, &F) : !fibres_from_renders(&S, wr, D0, &F);
    if (!have_f) o.lam_h = o.lam_v = 0, printf("uw flat: no fibre field: no fibre term\n");
    const double T2 = fl_now();
    printf("uw flat: strip %.1f s, fibre field %.1f s, RSS %.1f GB\n", T1 - T0, T2 - T1, fl_rss_gb());
    /* chunks */
    const int LW = (S.SW - 1) / D0 + 1, LH = (S.R - 1) / D0 + 1, nch = (LW + S_l - 1) / S_l;
    chunkjob C = {&S, have_f ? &F : nullptr, &o, S_l, R_l, nch, LW, LH, D0, calloc((size_t)LW * (size_t)LH * 2, 8), calloc((size_t)LW * (size_t)LH, 8), PTHREAD_MUTEX_INITIALIZER, 0, fl_now()};
    const int pc = NTH >= 8 ? 8 : NTH >= 4 ? 4 : 1;   /* chunks at once; threads per chunk */
    o.nth = NTH / pc;
    printf("uw flat: %d chunks of %d + 2 x %d lattice columns (every %d vertices: %.1f mm), %d at once x %d threads, fibre lam H %g V %g\n", nch, S_l, R_l, D0, (S_l + 2.0 * R_l) * D0 * 4 * 9.596e-3, pc, o.nth, o.lam_h, o.lam_v);
    const int only = atoi(fopt(argc, argv, "--only", "-1"));
    if (only >= 0) {   /* profiling: one chunk on every thread, nothing after */
        o.nth = NTH;
        chunk_one(only, &C);
        printf("uw flat: chunk %d alone in %.1f s\n", only, fl_now() - T2);
        return 0;
    }
    {
        char tn[8];
        snprintf(tn, sizeof tn, "%d", pc);
        setenv("UW_THREADS", tn, 1);
        uw_par_for(nch, chunk_one, &C);
        snprintf(tn, sizeof tn, "%d", NTH);
        setenv("UW_THREADS", tn, 1);
    }
    o.nth = NTH;
    const double T3 = fl_now();
    printf("uw flat: flattened in %.1f s, RSS %.1f GB\n", T3 - T2, fl_rss_gb());
    /* the global lattice mesh with the blended uv; before maps B (4 c, 4 r) and T (u0, 4 r) */
    gridsrc G = {S.X, S.Y, S.Z, S.SW, S.SW, S.R, 0, S.U, 4.0, have_f ? &F : nullptr};
    level L;
    if (build_level(&G, D0, o.max_edge, 4.0, &L)) return fprintf(stderr, "uw flat: no global mesh\n"), 1;
    mesh *m = &L.m;
    mesh_fibres(m, &G, 1, 1);
    double *uvB = malloc(sizeof(double) * 2 * (size_t)m->nv);
    long unplaced = 0;
    for (int v = 0; v < m->nv; v++) {
        const size_t li = (size_t)(m->gr[v] / D0) * (size_t)LW + (size_t)(m->gc[v] / D0);
        if (C.bw[li] > 0) m->uv[2 * v] = C.bu[2 * li] / C.bw[li], m->uv[2 * v + 1] = C.bu[2 * li + 1] / C.bw[li];
        else unplaced++;
        uvB[2 * v] = 4.0 * m->gc[v], uvB[2 * v + 1] = 4.0 * m->gr[v];
    }
    free(C.bu), free(C.bw);
    printf("uw flat: global mesh %d vertices %d triangles (%ld unplaced: at T)\n", m->nv, m->nt, unplaced);
    fprintf(log, "seams/coverage: see the run log; strip %d columns x %d rows, %d wraps w%03d..w%03d, arc %.0f CT voxels\n", S.SW, S.R, S.nw, S.num[0], S.num[S.nw - 1], S.U[S.SW - 1]);
    map_metrics(log, "before", m, uvB);
    map_metrics(log, "T", m, m->uv0);
    uint8_t *tbad = untangle(log, m, &S, D0, S_l, R_l);
    map_metrics(log, "flat", m, m->uv);
    height_metrics(log, "T", m, m->uv0, &S);
    height_metrics(log, "flat", m, m->uv, &S);
    dist_where(log, "before", m, uvB, &S);
    dist_where(log, "flat", m, m->uv, &S);
    free(uvB);
    if (fhas(argc, argv, "--no-render") || !ctp) {
        fprintf(log, "time: strip %.1f s, fibres %.1f s, flatten %.1f s; peak RSS %.2f GB\n", T1 - T0, T2 - T1, T3 - T2, fl_rss_gb());
        fclose(log);
        return 0;
    }
    /* raster */
    double u0 = INFINITY, u1 = -INFINITY, v0 = INFINITY, v1 = -INFINITY;
    for (int v = 0; v < m->nv; v++) u0 = fmin(u0, m->uv[2 * v]), u1 = fmax(u1, m->uv[2 * v]), v0 = fmin(v0, m->uv[2 * v + 1]), v1 = fmax(v1, m->uv[2 * v + 1]);
    const long ow = (long)ceil((u1 - u0) / os) + 1, oh = (long)ceil((v1 - v0) / os) + 1, sw = 256, ns = (ow + sw - 1) / sw;
    const size_t N = (size_t)ow * (size_t)oh;
    if (N >= UINT32_MAX) return fprintf(stderr, "uw flat: %ld x %ld px is too large\n", ow, oh), 1;
    printf("uw flat: raster %ld x %ld px at %.2f CT voxels (%.1f um)\n", ow, oh, os, os * 9.596);
    int *so = calloc((size_t)ns + 1, sizeof *so), *sl;
    for (int t = 0; t < m->nt; t++) {
        const int *v = m->tri + 3 * t;
        const double a = fmin(m->uv[2 * v[0]], fmin(m->uv[2 * v[1]], m->uv[2 * v[2]])), b = fmax(m->uv[2 * v[0]], fmax(m->uv[2 * v[1]], m->uv[2 * v[2]]));
        const long s0 = (long)fmax(0, floor((a - u0) / os) / sw), s1 = (long)fmin(ns - 1, ceil((b - u0) / os) / sw);
        for (long s = s0; s <= s1; s++) so[s + 1]++;
    }
    for (long s = 0; s < ns; s++) so[s + 1] += so[s];
    sl = malloc(sizeof *sl * (size_t)(so[ns] ? so[ns] : 1));
    {
        int *fp = malloc(sizeof *fp * (size_t)ns);
        memcpy(fp, so, sizeof *fp * (size_t)ns);
        for (int t = 0; t < m->nt; t++) {
            const int *v = m->tri + 3 * t;
            const double a = fmin(m->uv[2 * v[0]], fmin(m->uv[2 * v[1]], m->uv[2 * v[2]])), b = fmax(m->uv[2 * v[0]], fmax(m->uv[2 * v[1]], m->uv[2 * v[2]]));
            const long s0 = (long)fmax(0, floor((a - u0) / os) / sw), s1 = (long)fmin(ns - 1, ceil((b - u0) / os) / sw);
            for (long s = s0; s <= s1; s++) sl[fp[s]++] = t;
        }
        free(fp);
    }
    float *gcp = malloc(N * 4), *grp = malloc(N * 4);
    for (size_t i = 0; i < N; i++) gcp[i] = grp[i] = NAN;
    rastjob RJ = {m, m->uv, u0, v0, os, ow, oh, sw, so, sl, gcp, grp, tbad};
    parfor_g(ns, NTH, 1, k_rast, &RJ);
    {   /* out/map.zst: the flat map (per pixel strip column, row; float32, NaN: none) for uw ink and other renders on it */
        char hd[1400];
        const int hl = snprintf(hd, sizeof hd, "UWMAP1 %ld %ld %.17g %d %d %s\n", ow, oh, nat, k0, k1, wr);
        const size_t raw = (size_t)hl + N * 8, cap = ZSTD_compressBound(raw);
        char *buf = malloc(raw), *z = malloc(cap);
        memcpy(buf, hd, (size_t)hl), memcpy(buf + hl, gcp, N * 4), memcpy(buf + hl + N * 4, grp, N * 4);
        const size_t zn = ZSTD_compress(z, cap, buf, raw, 3);
        char mp[1300];
        snprintf(mp, sizeof mp, "%s/map.zst", out);
        FILE *f = ZSTD_isError(zn) ? nullptr : fopen(mp, "wb");
        if (!f || fwrite(z, 1, zn, f) != zn) fprintf(stderr, "uw flat: cannot write %s\n", mp);
        if (f) fclose(f);
        free(buf), free(z);
    }
    free(so), free(sl);
    const double T4 = fl_now();
    zarr *ct = zarr_open(ctp);
    if (!ct) return fprintf(stderr, "uw flat: cannot open %s\n", ctp), 1;
    uint8_t *img = calloc(N, 1);
    if (Xo) free(S.X), free(S.Y), free(S.Z), S.X = Xo, S.Y = Yo, S.Z = Zo, Xo = nullptr;
    if (render(&S, ct, gcp, grp, ow, oh, depth, img)) return 1;
    zarr_close(ct);
    const double T5 = fl_now();
    printf("uw flat: rendered in %.1f s (raster %.1f s), RSS %.1f GB\n", T5 - T4, T4 - T3, fl_rss_gb());
    char p[1300];
    snprintf(p, sizeof p, "%s/flat.png", out);
    png_write(p, img, ow, oh, ow);
    image_metrics(log, "flat", img, (int)ow, (int)oh, 1);
    {   /* the before strip at the same pitch: `uw wraps`' renders (--up px per vertex = 4 CT voxels) down to os CT voxels per px */
        char q[1200];
        snprintf(q, sizeof q, "%s/w%03d.pgm", wr, S.num[0]);
        int w, h;
        uint8_t *a = pgm_read(q, &w, &h);
        const int up = a ? w / S.wd[0] : 4;
        free(a);
        const int ds = (int)lround(up * os / 4);
        uint8_t *bi;
        int BW, BH;
        before_image(&S, wr, 0, S.nw - 1, ds < 1 ? 1 : ds, &bi, &BW, &BH);
        image_metrics(log, "before", bi, BW, BH, 1);
        snprintf(p, sizeof p, "%s/before.png", out);
        png_write(p, bi, BW, BH, BW);
        free(bi);
        {   /* previews 4 x down (154 um at --ostep 4): the flattened strip, and the strip of the wraps as rendered */
            const long pw = ow / 4, ph = oh / 4;
            uint8_t *pv = malloc((size_t)pw * (size_t)ph);
            for (long y = 0; y < ph; y++)
                for (long x = 0; x < pw; x++) {
                    unsigned sum = 0;
                    for (int a = 0; a < 4; a++)
                        for (int b = 0; b < 4; b++) sum += img[(size_t)(y * 4 + a) * (size_t)ow + (size_t)(x * 4 + b)];
                    pv[(size_t)y * (size_t)pw + (size_t)x] = (uint8_t)(sum / 16);
                }
            snprintf(p, sizeof p, "%s/flat_preview.png", out);
            png_write(p, pv, pw, ph, pw);
            free(pv);
        }
        for (const char *cp = crops; *cp;) {   /* each crop: the same wraps before and after */
            int ck0 = -1, ck1 = -1;
            if (sscanf(cp, "%d:%d", &ck0, &ck1) != 2) break;
            cp = strchr(cp, ',') ? strchr(cp, ',') + 1 : cp + strlen(cp);
            char tg[64];
            snprintf(tg, sizeof tg, "w%03d-w%03d", ck0, ck1);
            int s0 = -1, s1 = -1;
            for (int s = 0; s < S.nw; s++)
                if (S.num[s] >= ck0 && S.num[s] <= ck1) s0 = s0 < 0 ? s : s0, s1 = s;
            if (s0 >= 0) {
                if (s0 > s1) { const int t = s0; s0 = s1, s1 = t; }
                before_image(&S, wr, s0, s1, ds < 1 ? 1 : ds, &bi, &BW, &BH);
                snprintf(p, sizeof p, "%s/before_%s.png", out, tg);
                png_write(p, bi, BW, BH, BW);
                snprintf(q, sizeof q, "before_%s", tg);
                image_metrics(log, q, bi, BW, BH, 1);
                free(bi);
                /* the crop's u range: the 1st .. 99th percentile of the flattened u of those wraps' vertices */
                double *us = malloc(sizeof *us * (size_t)m->nv);
                int nu = 0;
                for (int v = 0; v < m->nv; v++) {
                    const int s = S.wof[m->gc[v]];
                    if (s >= s0 && s <= s1) us[nu++] = m->uv[2 * v];
                }
                if (nu > 10) {
                    qsort(us, (size_t)nu, sizeof *us, cmpdbl);
                    long xa = (long)((us[nu / 100] - u0) / os), xb = (long)((us[nu - 1 - nu / 100] - u0) / os);
                    xa = xa < 0 ? 0 : xa, xb = xb >= ow ? ow - 1 : xb;
                    snprintf(p, sizeof p, "%s/flat_%s.png", out, tg);
                    png_write(p, img + xa, xb - xa + 1, oh, ow);
                    uint8_t *cb = malloc((size_t)(xb - xa + 1) * (size_t)oh);
                    for (long y = 0; y < oh; y++) memcpy(cb + (size_t)y * (size_t)(xb - xa + 1), img + (size_t)y * (size_t)ow + (size_t)xa, (size_t)(xb - xa + 1));
                    snprintf(q, sizeof q, "flat_%s", tg);
                    image_metrics(log, q, cb, (int)(xb - xa + 1), (int)oh, 1);
                    free(cb);
                    fprintf(log, "crop w%03d..w%03d: flat px %ld .. %ld\n", ck0, ck1, xa, xb);
                }
                free(us);
            }
        }
    }
    /* the strip position of every output column's middle row, for locating crops: out/cols.tsv every 100 px */
    snprintf(p, sizeof p, "%s/cols.tsv", out);
    FILE *cf = fopen(p, "w");
    if (cf) {
        fprintf(cf, "# px wrap strip_col\n");
        for (long x = 0; x < ow; x += 100) {
            for (long y = oh / 2, d = 0; d < oh / 2; d++) {
                const long yy = d & 1 ? y + d / 2 : y - d / 2;
                const float g = gcp[(size_t)yy * (size_t)ow + (size_t)x];
                if (isfinite(g)) {
                    fprintf(cf, "%ld w%03d %.0f\n", x, S.num[S.wof[(int)lround(g)]], g);
                    break;
                }
            }
        }
        fclose(cf);
    }
    fprintf(log, "time: strip %.1f s, fibres %.1f s, flatten %.1f s, raster %.1f s, render %.1f s, total %.1f s; peak RSS %.2f GB\n", T1 - T0, T2 - T1, T3 - T2, T4 - T3, T5 - T4,
            fl_now() - T0, fl_rss_gb());
    fclose(log);
    free(img), free(gcp), free(grp), free(tbad), free(L.lv), mesh_free(m);
    printf("uw flat: done in %.1f s, peak RSS %.2f GB -> %s\n", fl_now() - T0, fl_rss_gb(), out);
    return 0;
}

/* ---- uw ink FLATDIR OUTDIR [--px X0:X1[:Y0:Y1]] [--where] [--plan] [--ink DIR [--depth 2]] [--ct ZARR [--ct-depth 8]]
   Renders on the flat map uw flat wrote (FLATDIR/map.zst), so its images overlay flat.png pixel for pixel (crop: --px, flat.png
   px). --where: the level-2 voxel box the surface in the crop passes through (for choosing a mega infer --box), then stop.
   --ink DIR: mega infer's output (ink.u8.zst, infer.json: u8 probability, on the CT level-2 grid from its origin); per pixel
   the max (ink_max.png) and the mean (ink_mean.png) of the ink along the surface normal within +-depth voxels.
   --ct ZARR: the CT crop as uw flat renders it (ct.png), and ct_ink.png: the CT above the ink max.
   --plan: OUTDIR/wins.txt and keep.txt for mega infer --wins / --keep: the 32^3 blocks (level 2) within depth + 1 voxels of the
   surface in the crop along its normal, and the windows (256^3, origins 192 k - 32: each covers its 192^3 cell with 32 voxels of
   margin) of the cells holding them; --stride C: cells of C (multiple of 32, origins C k - (256 - C) / 2; 128: 50% overlap).
   --ink DIR[,DIR...] also reads that sparse output (DIR/ink/index.txt; several runs: z bands with disjoint chunks), loaded lazily.
   --label DIR: a labelled segment (segitems CASE-src: mesh/{x,y,z}.tif on the 2.4 um scan, CASE_inklabels.zarr and
   CASE_supervision_mask.zarr, channel 10) projected onto the map: each px takes the label of the nearest mesh node within 4 voxels
   (label.png: 255 ink, 110 supervised no ink, 50 unsupervised, 30 validation mask, 0 no node); with --ink and --ct, ct_ink_label.png.
   --umb FILE: the umbilicus (lines z y x, level 2): normals turned outward, the share turned printed.
   --layers A:B: one ink and one CT sample at each offset A..B along the normal (layers_ink.png, layers_ct.png, stacked), with the
   mean ink on labelled ink and no-ink px per offset. */
static int cmp64u(const void *a, const void *b) { const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x > y) - (x < y); }
static uint8_t *read_zst(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *z = malloc((size_t)sz + 1);
    if (fread(z, 1, (size_t)sz, f) != (size_t)sz) { fclose(f), free(z); return nullptr; }
    fclose(f);
    const unsigned long long raw = ZSTD_getFrameContentSize(z, (size_t)sz);
    if (raw == ZSTD_CONTENTSIZE_ERROR) { free(z); return nullptr; }
    if (raw == ZSTD_CONTENTSIZE_UNKNOWN) {   /* (the zstd CLI from a pipe): stream it */
        ZSTD_DCtx *dc = ZSTD_createDCtx();
        size_t cap = (size_t)sz * 2 + 65536, got = 0, r = 1;
        uint8_t *b = malloc(cap);
        ZSTD_inBuffer in = {z, (size_t)sz, 0};
        while (b && r && !ZSTD_isError(r) && (in.pos < in.size || r)) {
            if (got == cap) cap *= 2, b = realloc(b, cap);
            ZSTD_outBuffer ob = {b, cap, got};
            r = ZSTD_decompressStream(dc, &ob, &in);
            got = ob.pos;
            if (!r && in.pos >= in.size) break;
            if (in.pos >= in.size && ob.pos < ob.size) break;   /* (truncated) */
        }
        ZSTD_freeDCtx(dc), free(z);
        if (!b || ZSTD_isError(r) || r) { free(b); return nullptr; }
        *n = got;
        return b;
    }
    uint8_t *b = malloc((size_t)raw + 1);
    const size_t got = ZSTD_decompress(b, (size_t)raw, z, (size_t)sz);
    free(z);
    if (ZSTD_isError(got) || got != raw) { free(b); return nullptr; }
    *n = (size_t)raw;
    return b;
}
static int json_ints(const char *js, const char *key, int64_t v[3])   /* "key": [a, b, c] */
{
    char k[64];
    snprintf(k, sizeof k, "\"%s\"", key);
    const char *p = strstr(js, k);
    if (!p || !(p = strchr(p, '['))) return -1;
    long long a, b, c;
    if (sscanf(p, "[%lld , %lld , %lld", &a, &b, &c) != 3) return -1;
    v[0] = a, v[1] = b, v[2] = c;
    return 0;
}
/* a labelled segment (segitems CASE-src) projected onto map pixels gc/gr (W wide, N px; x0: the crop origin, for the print) */
static uint8_t *label_proj(const strip *S, const float *gc, const float *gr, long W, size_t N, long x0, const char *labd)
{
    int MW, MH, w2, h2, w3, h3;
    char q[1400];
    snprintf(q, sizeof q, "%s/mesh/x.tif", labd);
    float *MX = tiff_read_f32(q, &MW, &MH);
    snprintf(q, sizeof q, "%s/mesh/y.tif", labd);
    float *MY = tiff_read_f32(q, &w2, &h2);
    snprintf(q, sizeof q, "%s/mesh/z.tif", labd);
    float *MZ = tiff_read_f32(q, &w3, &h3);
    if (!MX || !MY || !MZ || w2 != MW || w3 != MW || h2 != MH || h3 != MH) return fprintf(stderr, "uw ink: %s/mesh: cannot read\n", labd), nullptr;
    DIR *dd = opendir(labd);
    char ln[1400] = "", sm[1400] = "", vm[1400] = "";
    for (struct dirent *de; dd && (de = readdir(dd));) {
        const size_t L = strlen(de->d_name);
        if (L > 15 && !strcmp(de->d_name + L - 15, "_inklabels.zarr")) snprintf(ln, sizeof ln, "%s/%s/0", labd, de->d_name);
        if (L > 23 && !strcmp(de->d_name + L - 23, "_supervision_mask.zarr")) snprintf(sm, sizeof sm, "%s/%s/0", labd, de->d_name);
        if (L > 22 && !strcmp(de->d_name + L - 22, "_validation_mask.zarr")) snprintf(vm, sizeof vm, "%s/%s/0", labd, de->d_name);
    }
    if (dd) closedir(dd);
    char vz[1500];
    snprintf(vz, sizeof vz, "%s/.zarray", vm);
    nt_arr *la = *ln ? nt_arr_open(ln) : nullptr, *sa = *sm ? nt_arr_open(sm) : nullptr, *va = *vm && access(vz, R_OK) == 0 ? nt_arr_open(vm) : nullptr;
    if (!la) return fprintf(stderr, "uw ink: %s: no _inklabels.zarr\n", labd), nullptr;
    int64_t ls[3];
    nt_arr_shape(la, ls);
    uint8_t *L10 = malloc((size_t)(ls[1] * ls[2])), *S10 = sa ? malloc((size_t)(ls[1] * ls[2])) : nullptr, *V10 = va ? malloc((size_t)(ls[1] * ls[2])) : nullptr;
    const int64_t cr[6] = {10, 0, 0, 1, ls[1], ls[2]};   /* channel 10: the surface */
    if (nt_arr_read(la, cr, NT_D_U8, L10) || (sa && nt_arr_read(sa, cr, NT_D_U8, S10)) || (va && nt_arr_read(va, cr, NT_D_U8, V10)))
        return fprintf(stderr, "uw ink: label read failed\n"), nullptr;
    if (va) nt_arr_close(va), printf("uw ink: label: a validation mask: its px marked 30 (keep them out)\n");
    nt_arr_close(la);
    if (sa) nt_arr_close(sa);
    /* the mesh's nodes in level-2 voxels, hashed in cells of 8 */
    const double CS = 8;
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    const size_t NM = (size_t)MW * (size_t)MH;
    for (size_t i = 0; i < NM; i++) {
        if (!(MZ[i] > 0) || !isfinite(MX[i])) { MZ[i] = NAN; continue; }
        MX[i] = (float)((MX[i] + 0.5) / 4 - 0.5), MY[i] = (float)((MY[i] + 0.5) / 4 - 0.5), MZ[i] = (float)((MZ[i] + 0.5) / 4 - 0.5);
        const double v3[3] = {MX[i], MY[i], MZ[i]};
        for (int d = 0; d < 3; d++) lo[d] = fmin(lo[d], v3[d]), hi[d] = fmax(hi[d], v3[d]);
    }
    const int64_t gx = (int64_t)((hi[0] - lo[0]) / CS) + 1, gy = (int64_t)((hi[1] - lo[1]) / CS) + 1, gz = (int64_t)((hi[2] - lo[2]) / CS) + 1, G = gx * gy * gz;
    int64_t *hs = calloc((size_t)G + 1, 8);
    for (size_t i = 0; i < NM; i++)
        if (isfinite(MZ[i])) hs[1 + ((int64_t)((MZ[i] - lo[2]) / CS) * gy + (int64_t)((MY[i] - lo[1]) / CS)) * gx + (int64_t)((MX[i] - lo[0]) / CS)]++;
    for (int64_t c = 0; c < G; c++) hs[c + 1] += hs[c];
    uint32_t *hn = malloc(sizeof *hn * (size_t)(hs[G] + 1));
    int64_t *fp = malloc(8 * (size_t)G);
    memcpy(fp, hs, 8 * (size_t)G);
    for (size_t i = 0; i < NM; i++)
        if (isfinite(MZ[i])) hn[fp[((int64_t)((MZ[i] - lo[2]) / CS) * gy + (int64_t)((MY[i] - lo[1]) / CS)) * gx + (int64_t)((MX[i] - lo[0]) / CS)]++] = (uint32_t)i;
    free(fp);
    printf("uw ink: label %s: mesh %d x %d (%lld nodes), level-2 box z %.0f..%.0f y %.0f..%.0f x %.0f..%.0f\n", labd, MW, MH, (long long)hs[G], lo[2], hi[2], lo[1], hi[1], lo[0], hi[0]);
    /* each crop px: the nearest node within 4 voxels; its label pixel (5 r, 5 c) */
    uint8_t *labimg = calloc(N, 1);
    long nm = 0, x0m = 1L << 40, x1m = -1, y0m = 1L << 40, y1m = -1;
    double dsum = 0;
    for (size_t i = 0; i < N; i++) {
        double pp[3], nn[3];
        if (!isfinite(gc[i]) || grid_point(S, gc[i], gr[i], pp, nn)) continue;
        const int64_t cx = (int64_t)floor((pp[0] - lo[0]) / CS), cy = (int64_t)floor((pp[1] - lo[1]) / CS), cz = (int64_t)floor((pp[2] - lo[2]) / CS);
        double best = 16;
        int64_t bi = -1;
        for (int64_t dz = -1; dz <= 1; dz++)
            for (int64_t dy = -1; dy <= 1; dy++)
                for (int64_t dx = -1; dx <= 1; dx++) {
                    const int64_t X = cx + dx, Y = cy + dy, Z = cz + dz;
                    if (X < 0 || Y < 0 || Z < 0 || X >= gx || Y >= gy || Z >= gz) continue;
                    const int64_t c = (Z * gy + Y) * gx + X;
                    for (int64_t k = hs[c]; k < hs[c + 1]; k++) {
                        const uint32_t j = hn[k];
                        const double d2 = (MX[j] - pp[0]) * (MX[j] - pp[0]) + (MY[j] - pp[1]) * (MY[j] - pp[1]) + (MZ[j] - pp[2]) * (MZ[j] - pp[2]);
                        if (d2 < best) best = d2, bi = j;
                    }
                }
        if (bi < 0) continue;
        const int64_t r = bi / MW, c = bi % MW, lr = 5 * r, lc = 5 * c;
        if (lr >= ls[1] || lc >= ls[2]) continue;
        const uint8_t lv = L10[lr * ls[2] + lc], sv = S10 ? S10[lr * ls[2] + lc] : 255;
        labimg[i] = V10 && V10[lr * ls[2] + lc] ? 30 : lv ? 255 : sv ? 110 : 50;   /* validation / ink / supervised no ink / matched, unsupervised */
        nm++, dsum += sqrt(best);
        const long x = (long)(i % (size_t)W), y = (long)(i / (size_t)W);
        x0m = x < x0m ? x : x0m, x1m = x > x1m ? x : x1m, y0m = y < y0m ? y : y0m, y1m = y > y1m ? y : y1m;
    }
    printf("uw ink: label: %ld px within 4 voxels of the segment (mean distance %.2f), crop px x %ld..%ld y %ld..%ld (map x %ld..%ld)\n", nm,
           nm ? dsum / nm : 0.0, x0m, x1m, y0m, y1m, x0m + x0, x1m + x0);
    if (getenv("UW_LABEL_OFFSETS")) {   /* where the segment lies along our normal: the nearest node within 12 voxels, its signed offset */
        long hb[25] = {0}, nh = 0;
        double lat = 0;
        for (size_t i = 0; i < N; i += 7) {
            double pp[3], nn[3];
            if (!isfinite(gc[i]) || grid_point(S, gc[i], gr[i], pp, nn)) continue;
            umb_orient(pp, nn);
            const int64_t cx = (int64_t)floor((pp[0] - lo[0]) / CS), cy = (int64_t)floor((pp[1] - lo[1]) / CS), cz = (int64_t)floor((pp[2] - lo[2]) / CS);
            double best = 144, bo = 0, bl = 0;
            for (int64_t dz = -2; dz <= 2; dz++)
                for (int64_t dy = -2; dy <= 2; dy++)
                    for (int64_t dx = -2; dx <= 2; dx++) {
                        const int64_t X = cx + dx, Y = cy + dy, Z = cz + dz;
                        if (X < 0 || Y < 0 || Z < 0 || X >= gx || Y >= gy || Z >= gz) continue;
                        const int64_t c = (Z * gy + Y) * gx + X;
                        for (int64_t k = hs[c]; k < hs[c + 1]; k++) {
                            const uint32_t j = hn[k];
                            const double v[3] = {MX[j] - pp[0], MY[j] - pp[1], MZ[j] - pp[2]}, d2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                            if (d2 < best) best = d2, bo = v[0] * nn[0] + v[1] * nn[1] + v[2] * nn[2], bl = sqrt(fmax(0, d2 - bo * bo));
                        }
                    }
            if (best >= 144) continue;
            const int b = (int)lround(bo) + 12;
            hb[b < 0 ? 0 : b > 24 ? 24 : b]++, nh++, lat += bl;
        }
        printf("uw ink: label: the segment's nearest node within 12 voxels at %ld px (1 in 7): signed offset along our normal%s (level-2 voxels), mean in-plane %.2f\n", nh,
               RX_numb ? " (+ outward)" : "", nh ? lat / nh : 0.0);
        for (int b = 0; b < 25; b++)
            if (hb[b]) printf("   %+3d: %5.1f%%\n", b - 12, 100.0 * hb[b] / nh);
    }
    free(MX), free(MY), free(MZ), free(hs), free(hn), free(L10), free(S10), free(V10);
    return labimg;
}
/* ---- uw layers FLATDIR OUTDIR --px X0:X1:Y0:Y1 (--plan | --ct0 DIR) [--umb FILE] [--label DIR] [--sub 16] [--n 62] [--c 31]
   A surface volume for 2.5D ink models from the level-0 CT (4x the strip's level-2 frame): the crop's map resampled at 1/sub map px
   (sub 16: a pixel of ~1 level-0 voxel, 2.4 um on PHerc1667), and at each pixel n layers along the normal at 1 level-0 voxel steps,
   layer l at offset l - c (with --umb: + outward, away from the umbilicus; layer 0 the innermost).
   --plan: OUTDIR/chunks.txt (the level-0 128^3 chunks the samples need: cz cy cx) and l0box.txt (z0 y0 x0 z1 y1 x1, level 0), for
   fetching and the reserved check. --ct0 DIR: those chunks, fetched (DIR/ink/index.txt, DIR/ink/CZ.CY.CX.u8.zst; the sparse layout
   of mega infer --wins). Writes layers.npy.zst (u8 [n][H][W]; 0: no surface or no CT), layers.json, mid.png (layer c), and with
   --label the segment's label on the same grid (label.png: 255 ink, 110 supervised no ink, 50 unsupervised, 30 validation mask, 0 no node). */
typedef struct { const strip *S; const float *fc, *fr; size_t FN; int nl, c; uint8_t *out; _Atomic long nin, nmiss; } layjob;
static void k_layers(void *cx, long lo, long hi, int tid)
{
    (void)tid;
    layjob *J = cx;
    long nin = 0, nmiss = 0;
    for (long i = lo; i < hi; i++) {
        double pp[3], n[3];
        if (!isfinite(J->fc[i]) || gpx(J->S, J->fc[i], J->fr[i], pp, n) || (n[0] == 0 && n[1] == 0 && n[2] == 0)) continue;
        nin++;
        for (int l = 0; l < J->nl; l++) {
            const double d = l - J->c, v = sp_lin(pp[2] + d * n[2], pp[1] + d * n[1], pp[0] + d * n[0]);
            if (v >= 0) J->out[(size_t)l * J->FN + (size_t)i] = (uint8_t)lround(fmax(1, v));
            else nmiss++;
        }
    }
    J->nin += nin, J->nmiss += nmiss;
}
static int ink_layers(int argc, char **argv, const strip *S, const float *gc, const float *gr, long W, long H, long x0, long y0, const char *out)
{
    const int F = atoi(fopt(argc, argv, "--sub", "16")), NL = atoi(fopt(argc, argv, "--n", "62")), C = atoi(fopt(argc, argv, "--c", "31"));
    const double t0 = fl_now();
    char p[1400];
    RX_f = 4, RX_org[0] = RX_org[1] = RX_org[2] = 0;   /* level-2 strip -> level-0 voxels */
    if (fhas(argc, argv, "--plan")) {
        size_t cap = 1 << 16, nk = 0;
        int64_t *ks = malloc(cap * 8), lo[3] = {INT64_MAX, INT64_MAX, INT64_MAX}, hi[3] = {-1, -1, -1};
        for (size_t i = 0; i < (size_t)W * (size_t)H; i++) {
            double pp[3], n[3];
            if (!isfinite(gc[i]) || gpx(S, gc[i], gr[i], pp, n)) continue;
            for (int d = -C - 1; d <= NL - C; d += (NL + 1) / 4)
                for (int k = 0; k < 8; k++) {   /* the corners of the px's footprint, with margin */
                    const double M = F * 0.75 + 2;
                    int64_t v[3];
                    for (int a = 0; a < 3; a++) v[a] = (int64_t)floor(pp[a] + d * n[a] + ((k >> a) & 1 ? M : -M));
                    if (v[0] < 0 || v[1] < 0 || v[2] < 0) continue;
                    if (nk == cap) cap *= 2, ks = realloc(ks, cap * 8);
                    ks[nk++] = spk3(v[2] >> 7, v[1] >> 7, v[0] >> 7);
                    for (int a = 0; a < 3; a++) lo[a] = v[a] < lo[a] ? v[a] : lo[a], hi[a] = v[a] > hi[a] ? v[a] : hi[a];
                }
        }
        qsort(ks, nk, 8, cmp64u);
        size_t u = 0;
        for (size_t i = 0; i < nk; i++)
            if (!u || ks[i] != ks[u - 1]) ks[u++] = ks[i];
        snprintf(p, sizeof p, "%s/chunks.txt", out);
        FILE *f = fopen(p, "w");
        for (size_t i = 0; f && i < u; i++) fprintf(f, "%lld %lld %lld\n", (long long)(ks[i] >> 40), (long long)((ks[i] >> 20) & 0xfffff), (long long)(ks[i] & 0xfffff));
        if (f) fclose(f);
        int64_t b[6] = {INT64_MAX, INT64_MAX, INT64_MAX, 0, 0, 0};
        for (size_t i = 0; i < u; i++) {
            const int64_t c3[3] = {ks[i] >> 40, (ks[i] >> 20) & 0xfffff, ks[i] & 0xfffff};
            for (int a = 0; a < 3; a++) b[a] = c3[a] * 128 < b[a] ? c3[a] * 128 : b[a], b[3 + a] = (c3[a] + 1) * 128 > b[3 + a] ? (c3[a] + 1) * 128 : b[3 + a];
        }
        snprintf(p, sizeof p, "%s/l0box.txt", out);
        if ((f = fopen(p, "w"))) fprintf(f, "%lld %lld %lld %lld %lld %lld\n", (long long)b[0], (long long)b[1], (long long)b[2], (long long)b[3], (long long)b[4], (long long)b[5]), fclose(f);
        printf("uw layers: plan: %zu level-0 chunks of 128^3 (%.1f GB raw), box z %lld..%lld y %lld..%lld x %lld..%lld -> %s/chunks.txt, l0box.txt\n", u, (double)u * 2097152 / 1e9,
               (long long)b[0], (long long)b[3], (long long)b[1], (long long)b[4], (long long)b[2], (long long)b[5], out);
        free(ks);
        return 0;
    }
    const char *cd = fopt(argc, argv, "--ct0", nullptr);
    if (!cd) return fprintf(stderr, "uw layers: --plan or --ct0 DIR\n"), 2;
    snprintf(p, sizeof p, "%s/ink/index.txt", cd);
    FILE *xf = fopen(p, "r");
    if (!xf) return fprintf(stderr, "uw layers: cannot read %s\n", p), 1;
    size_t cap = 1024;
    RX_spk = malloc(cap * 8), RX_spn = 0;
    long long a, b2, c2;
    while (fscanf(xf, "%lld %lld %lld", &a, &b2, &c2) == 3) {
        if ((size_t)RX_spn == cap) cap *= 2, RX_spk = realloc(RX_spk, cap * 8);
        RX_spk[RX_spn++] = spk3(a, b2, c2);
    }
    fclose(xf);
    qsort(RX_spk, (size_t)RX_spn, 8, cmp64u);
    static const char *dl[1];
    dl[0] = cd, RX_dirs = dl;
    RX_spd = calloc((size_t)RX_spn + 1, 2), RX_spv = calloc((size_t)RX_spn + 1, sizeof *RX_spv);
    /* the map at 1/F px: bilinear within a wrap (the 4 neighbours finite and close in strip coordinates), else the nearest px */
    const long FW = W * F, FH = H * F;
    const size_t FN = (size_t)FW * (size_t)FH;
    float *fc = malloc(FN * 4), *fr = malloc(FN * 4);
    for (long fy = 0; fy < FH; fy++)
        for (long fx = 0; fx < FW; fx++) {
            const double my = (fy + 0.5) / F - 0.5, mx = (fx + 0.5) / F - 0.5;
            long ya = (long)floor(my), xa = (long)floor(mx);
            ya = ya < 0 ? 0 : ya > H - 2 ? (H > 1 ? H - 2 : 0) : ya, xa = xa < 0 ? 0 : xa > W - 2 ? (W > 1 ? W - 2 : 0) : xa;
            const long yb = H > 1 ? ya + 1 : ya, xb = W > 1 ? xa + 1 : xa;
            const double ty = fmin(1, fmax(0, my - ya)), tx = fmin(1, fmax(0, mx - xa));
            const size_t i00 = (size_t)ya * W + xa, i01 = (size_t)ya * W + xb, i10 = (size_t)yb * W + xa, i11 = (size_t)yb * W + xb, o = (size_t)fy * FW + fx;
            const float c4[4] = {gc[i00], gc[i01], gc[i10], gc[i11]}, r4[4] = {gr[i00], gr[i01], gr[i10], gr[i11]};
            int ok = 1;
            float cmn = INFINITY, cmx = -INFINITY, rmn = INFINITY, rmx = -INFINITY;
            for (int k = 0; k < 4; k++) {
                if (!isfinite(c4[k])) { ok = 0; break; }
                cmn = fminf(cmn, c4[k]), cmx = fmaxf(cmx, c4[k]), rmn = fminf(rmn, r4[k]), rmx = fmaxf(rmx, r4[k]);
            }
            if (ok && cmx - cmn < 4 && rmx - rmn < 4) {
                fc[o] = (float)((1 - ty) * ((1 - tx) * c4[0] + tx * c4[1]) + ty * ((1 - tx) * c4[2] + tx * c4[3]));
                fr[o] = (float)((1 - ty) * ((1 - tx) * r4[0] + tx * r4[1]) + ty * ((1 - tx) * r4[2] + tx * r4[3]));
            } else {
                long ny = lround(my), nx = lround(mx);
                ny = ny < 0 ? 0 : ny >= H ? H - 1 : ny, nx = nx < 0 ? 0 : nx >= W ? W - 1 : nx;
                fc[o] = gc[(size_t)ny * W + nx], fr[o] = gr[(size_t)ny * W + nx];
            }
        }
    {   /* geo.npy.zst: f32 [6][ceil(FH/g)][ceil(FW/g)] at px (g i, g j): level-0 z, y, x of offset 0 (layer c), the unit normal (z, y, x) */
        const int G = atoi(fopt(argc, argv, "--geo-step", "4"));
        const long GH = (FH + G - 1) / G, GW = (FW + G - 1) / G;
        const size_t GN = (size_t)GH * (size_t)GW;
        char hd[256];
        int hn = snprintf(hd, sizeof hd, "{'descr': '<f4', 'fortran_order': False, 'shape': (6, %ld, %ld), }", GH, GW);
        while ((10 + hn + 1) % 64) hd[hn++] = ' ';
        hd[hn++] = '\n';
        const size_t rn = 10 + (size_t)hn + 6 * GN * 4;
        uint8_t *raw = malloc(rn);
        memcpy(raw, "\x93NUMPY\x01\x00", 8), raw[8] = (uint8_t)(hn & 255), raw[9] = (uint8_t)(hn >> 8), memcpy(raw + 10, hd, (size_t)hn);
        float *g = (float *)(raw + 10 + hn);
        long ng = 0;
        for (long i = 0; i < GH; i++)
            for (long j = 0; j < GW; j++) {
                const size_t o = (size_t)(i * G) * (size_t)FW + (size_t)(j * G), q = (size_t)i * (size_t)GW + (size_t)j;
                double pp[3], n[3];
                const int ok = isfinite(fc[o]) && !gpx(S, fc[o], fr[o], pp, n) && (n[0] != 0 || n[1] != 0 || n[2] != 0);
                const double v[6] = {pp[2], pp[1], pp[0], n[2], n[1], n[0]};
                for (int k = 0; k < 6; k++) g[(size_t)k * GN + q] = ok ? (float)v[k] : NAN;
                ng += ok;
            }
        const size_t zc = ZSTD_compressBound(rn);
        void *z = malloc(zc);
        const size_t zn = ZSTD_compress(z, zc, raw, rn, 3);
        free(raw);
        snprintf(p, sizeof p, "%s/geo.npy.zst", out);
        FILE *f = ZSTD_isError(zn) ? nullptr : fopen(p, "wb");
        if (!f || fwrite(z, 1, zn, f) != zn) return fprintf(stderr, "uw layers: cannot write %s\n", p), 1;
        fclose(f), free(z);
        printf("uw layers: geo.npy.zst: (6, %ld, %ld) every %d px, %ld with a surface\n", GH, GW, G, ng);
        if (fhas(argc, argv, "--geo-only")) return free(fc), free(fr), 0;
    }
    const size_t tot = FN * (size_t)NL;
    uint8_t *L = calloc(tot, 1);
    if (!L) return fprintf(stderr, "uw layers: %.1f GB: out of memory\n", (double)tot / 1e9), 1;
    layjob J = {S, fc, fr, FN, NL, C, L, 0, 0};
    parfor_g((long)FN, NTH, 4096, k_layers, &J);
    long nl = 0;
    for (int64_t i = 0; i < RX_spn; i++)
        if (RX_spv[i] && RX_spv[i] != RX_zero) free(RX_spv[i]), nl++;
    printf("uw layers: %ld x %ld px (1/%d map px), %d layers (offsets %d..%+d%s); %ld px on the surface, %.3f%% of their samples without CT; %ld of %lld chunks read%s\n",
           FW, FH, F, NL, -C, NL - 1 - C, RX_numb ? ", + outward" : " along the strip normal", (long)J.nin, 100.0 * (double)J.nmiss / fmax(1, (double)J.nin * NL), nl, (long long)RX_spn,
           RX_bad ? " (some unreadable: zero)" : "");
    if (RX_numb) printf("uw layers: normal sign: %.2f%% pointed inward and were turned\n", 100.0 * (double)RX_flip / fmax(1, (double)RX_nflip));
    free(RX_spk), free(RX_spv), free(RX_spd), RX_spk = nullptr, RX_spn = 0;
    snprintf(p, sizeof p, "%s/mid.png", out), png_write(p, L + (size_t)C * FN, FW, FH, FW);
    /* layers.npy.zst: npy v1 (u8, C order), zstd */
    char hd[256];
    int hn = snprintf(hd, sizeof hd, "{'descr': '|u1', 'fortran_order': False, 'shape': (%d, %ld, %ld), }", NL, FH, FW);
    while ((10 + hn + 1) % 64) hd[hn++] = ' ';
    hd[hn++] = '\n';
    const size_t rn = 10 + (size_t)hn + tot;
    uint8_t *raw = malloc(rn);
    memcpy(raw, "\x93NUMPY\x01\x00", 8), raw[8] = (uint8_t)(hn & 255), raw[9] = (uint8_t)(hn >> 8), memcpy(raw + 10, hd, (size_t)hn), memcpy(raw + 10 + hn, L, tot);
    free(L);
    const size_t zc = ZSTD_compressBound(rn);
    void *z = malloc(zc);
    const size_t zn = ZSTD_compress(z, zc, raw, rn, 3);
    free(raw);
    snprintf(p, sizeof p, "%s/layers.npy.zst", out);
    FILE *f = ZSTD_isError(zn) ? nullptr : fopen(p, "wb");
    if (!f || fwrite(z, 1, zn, f) != zn) return fprintf(stderr, "uw layers: cannot write %s\n", p), 1;
    fclose(f), free(z);
    snprintf(p, sizeof p, "%s/layers.json", out);
    if ((f = fopen(p, "w"))) {
        fprintf(f, "{\"array\": \"layers.npy.zst\", \"dtype\": \"u8\", \"shape\": [%d, %ld, %ld], \"layer_offset_l0_voxels\": \"layer l at (l - %d) level-0 voxels along the normal\",\n"
                   " \"normal\": \"%s\", \"zero\": \"no surface (or no CT) at this pixel\",\n"
                   " \"map_crop_px\": [%ld, %ld, %ld, %ld], \"sub\": %d, \"pixel\": \"(fy, fx) samples the flat map at x %ld + (fx + 0.5) / %d - 0.5, y %ld + (fy + 0.5) / %d - 0.5\",\n"
                   " \"ct\": \"level-0 CT, the strip's level-2 frame x 4\", \"geo\": \"geo.npy.zst f32 (6, H/g, W/g): px (g i, g j): level-0 z, y, x of offset 0 (layer c), then the unit normal (z, y, x) in the layers' + direction; NaN: no surface\"%s}\n",
                NL, FH, FW, C, RX_numb ? "outward: away from the umbilicus (layer 0 the innermost, toward it)" : "the strip's own normal (unoriented)", x0, x0 + W, y0, y0 + H, F, x0, F, y0, F,
                fopt(argc, argv, "--label", nullptr) ? ", \"label\": \"label.png on the same grid: 255 ink, 110 supervised no ink, 50 unsupervised, 30 validation mask (keep out), 0 no mesh node within 4 level-2 voxels\"" : "");
        fclose(f);
    }
    const char *labd = fopt(argc, argv, "--label", nullptr);
    if (labd) {
        uint8_t *lab = label_proj(S, fc, fr, FW, FN, x0, labd);
        if (!lab) return 1;
        snprintf(p, sizeof p, "%s/label.png", out), png_write(p, lab, FW, FH, FW);
        free(lab);
    }
    free(fc), free(fr);
    printf("uw layers: done in %.1f s -> %s (layers.npy.zst %.2f GB)\n", fl_now() - t0, out, (double)zn / 1e9);
    return 0;
}
int cmd_ink(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: uw ink FLATDIR OUTDIR [--px X0:X1[:Y0:Y1]] [--where] [--plan] [--ink DIR [--depth 2]] [--ct ZARR [--ct-depth 8]]\n");
        return 2;
    }
    const char *e = getenv("UW_THREADS");
    NTH = e && atoi(e) > 0 ? atoi(e) : 16;
    const char *fd = argv[2], *out = argv[3], *inkd = fopt(argc, argv, "--ink", nullptr), *ctp = fopt(argc, argv, "--ct", nullptr);
    const double t0 = fl_now();
    char p[1400];
    snprintf(p, sizeof p, "%s/map.zst", fd);
    size_t mn;
    uint8_t *mb = read_zst(p, &mn);
    if (!mb) return fprintf(stderr, "uw ink: cannot read %s (uw flat writes it)\n", p), 1;
    long ow, oh;
    double nat;
    int k0, k1, hl = 0;
    char wr[1200];
    if (sscanf((char *)mb, "UWMAP1 %ld %ld %lf %d %d %1199s%n", &ow, &oh, &nat, &k0, &k1, wr, &hl) != 6) return fprintf(stderr, "uw ink: %s: bad header\n", p), 1;
    hl++;   /* the newline */
    if (mn != (size_t)hl + (size_t)ow * (size_t)oh * 8) return fprintf(stderr, "uw ink: %s: size\n", p), 1;
    const float *GC = (const float *)(mb + hl), *GR = GC + (size_t)ow * (size_t)oh;
    long x0 = 0, x1 = ow, y0 = 0, y1 = oh;
    sscanf(fopt(argc, argv, "--px", ""), "%ld:%ld:%ld:%ld", &x0, &x1, &y0, &y1);
    x0 = x0 < 0 ? 0 : x0, y0 = y0 < 0 ? 0 : y0, x1 = x1 > ow ? ow : x1, y1 = y1 > oh ? oh : y1;
    if (x1 <= x0 || y1 <= y0) return fprintf(stderr, "uw ink: empty crop\n"), 1;
    const long W = x1 - x0, H = y1 - y0;
    const size_t N = (size_t)W * (size_t)H;
    float *gc = malloc(N * 4), *gr = malloc(N * 4);
    for (long y = 0; y < H; y++)
        for (long x = 0; x < W; x++) {
            const size_t i = (size_t)(y + y0) * (size_t)ow + (size_t)(x + x0);
            gc[(size_t)y * (size_t)W + (size_t)x] = GC[i], gr[(size_t)y * (size_t)W + (size_t)x] = GR[i];
        }
    free(mb);
    strip S;
    if (strip_load(wr, nat, k0, k1, &S)) return 1;
    mkdir(out, 0775);
    printf("uw ink: map %ld x %ld, crop x %ld..%ld y %ld..%ld (%ld x %ld px), strip %s w%d..w%d\n", ow, oh, x0, x1, y0, y1, W, H, wr, k0, k1);
    if (fhas(argc, argv, "--where")) {
        double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
        long n = 0;
        for (size_t i = 0; i < N; i++) {
            double q[3], nn[3];
            if (!isfinite(gc[i]) || grid_point(&S, gc[i], gr[i], q, nn)) continue;
            for (int d = 0; d < 3; d++) lo[d] = fmin(lo[d], q[d]), hi[d] = fmax(hi[d], q[d]);
            n++;
        }
        printf("uw ink: the surface in the crop (%ld px) spans level-2 voxels z %.0f..%.0f y %.0f..%.0f x %.0f..%.0f\n", n, lo[2], hi[2], lo[1], hi[1], lo[0], hi[0]);
        return 0;
    }
    const char *umbp = fopt(argc, argv, "--umb", nullptr);
    if (umbp) {
        FILE *uf = fopen(umbp, "r");
        if (!uf) return fprintf(stderr, "uw ink: cannot read %s\n", umbp), 1;
        RX_umb = malloc(sizeof *RX_umb * 65536);
        while (RX_numb < 65536 && fscanf(uf, "%lf %lf %lf", &RX_umb[RX_numb][0], &RX_umb[RX_numb][1], &RX_umb[RX_numb][2]) == 3) RX_numb++;
        fclose(uf);
        printf("uw ink: umbilicus %s: %d points; normals turned outward\n", umbp, RX_numb);
    }
    if (!strcmp(argv[1], "layers")) return ink_layers(argc, argv, &S, gc, gr, W, H, x0, y0, out);
    const char *labd = fopt(argc, argv, "--label", nullptr);
    uint8_t *labimg = nullptr;
    if (labd) {   /* a labelled segment (segitems' CASE-src: mesh/{x,y,z}.tif on the 2.4 um scan's level 0, CASE_inklabels.zarr) */
        labimg = label_proj(&S, gc, gr, W, N, x0, labd);
        if (!labimg) return 1;
        snprintf(p, sizeof p, "%s/label.png", out), png_write(p, labimg, W, H, W);
        if (!inkd) return 0;
    }
    if (fhas(argc, argv, "--plan")) {
        const int depth = atoi(fopt(argc, argv, "--depth", "2")), B = 32, C = atoi(fopt(argc, argv, "--stride", "192"));   /* 128: 50% overlap */
        if (C < 32 || C > 224 || C % B) return fprintf(stderr, "uw ink: --stride must be a multiple of 32 in 32..224\n"), 1;
        size_t cap = 1 << 20, nb = 0;
        int64_t *bk = malloc(cap * 8);
        for (size_t i = 0; i < N; i++) {
            double q[3], nn[3];
            if (!isfinite(gc[i]) || grid_point(&S, gc[i], gr[i], q, nn)) continue;
            for (int d = -(depth + 1); d <= depth + 1; d += depth + 1) {
                const int64_t z = (int64_t)floor(q[2] + d * nn[2]), y = (int64_t)floor(q[1] + d * nn[1]), x = (int64_t)floor(q[0] + d * nn[0]);
                if (z < 0 || y < 0 || x < 0) continue;
                if (nb == cap) cap *= 2, bk = realloc(bk, cap * 8);
                bk[nb++] = spk3(z / B, y / B, x / B);
            }
        }
        qsort(bk, nb, 8, cmp64u);
        size_t m = 0;
        for (size_t i = 0; i < nb; i++)
            if (!m || bk[i] != bk[m - 1]) bk[m++] = bk[i];
        int64_t *ck = malloc(m * 8 + 8);
        size_t nc = 0;
        for (size_t i = 0; i < m; i++) {
            const int64_t bz = bk[i] >> 40, by = (bk[i] >> 20) & 0xfffff, bx = bk[i] & 0xfffff;
            ck[nc++] = spk3(bz * B / C, by * B / C, bx * B / C);
        }
        qsort(ck, nc, 8, cmp64u);
        size_t u = 0;
        for (size_t i = 0; i < nc; i++)
            if (!u || ck[i] != ck[u - 1]) ck[u++] = ck[i];
        snprintf(p, sizeof p, "%s/keep.txt", out);
        FILE *f = fopen(p, "w");
        for (size_t i = 0; f && i < m; i++) fprintf(f, "%lld %lld %lld\n", (long long)(bk[i] >> 40), (long long)((bk[i] >> 20) & 0xfffff), (long long)(bk[i] & 0xfffff));
        if (f) fclose(f);
        snprintf(p, sizeof p, "%s/wins.txt", out);
        f = fopen(p, "w");
        for (size_t i = 0; f && i < u; i++)
            fprintf(f, "%lld %lld %lld\n", (long long)((ck[i] >> 40) * C - (256 - C) / 2), (long long)(((ck[i] >> 20) & 0xfffff) * C - (256 - C) / 2), (long long)((ck[i] & 0xfffff) * C - (256 - C) / 2));
        if (f) fclose(f);
        printf("uw ink: plan: %zu blocks of 32^3 to keep (%.1f GB of sums in mega), %zu windows of 256^3 -> %s/wins.txt, keep.txt\n", m, (double)m * 32768 * 8 / 1e9, u, out);
        free(bk), free(ck);
        return 0;
    }
    if (inkd) {
        char *dl = strdup(inkd), *sv = nullptr;
        int nd = 0;
        RX_dirs = malloc(sizeof *RX_dirs * (strlen(inkd) / 2 + 2));
        for (char *t = strtok_r(dl, ",", &sv); t; t = strtok_r(nullptr, ",", &sv)) RX_dirs[nd++] = t;
        snprintf(p, sizeof p, "%s/ink/index.txt", RX_dirs[0]);
        FILE *xf = fopen(p, "r");
        if (xf) {   /* the sparse output of mega infer --wins (one run, or the z bands of one: their chunks disjoint) */
            fclose(xf);
            size_t cap = 1024;
            int64_t *kd = malloc(cap * 8);
            RX_spn = 0;
            for (int d = 0; d < nd; d++) {
                snprintf(p, sizeof p, "%s/ink/index.txt", RX_dirs[d]);
                if (!(xf = fopen(p, "r"))) return fprintf(stderr, "uw ink: cannot read %s\n", p), 1;
                long long cz, cy, cx;
                while (fscanf(xf, "%lld %lld %lld", &cz, &cy, &cx) == 3) {
                    if ((size_t)RX_spn == cap) cap *= 2, kd = realloc(kd, cap * 8);
                    kd[RX_spn++] = spk3(cz, cy, cx) << 10 | d;   /* (chunk keys < 2^53) */
                }
                fclose(xf);
            }
            qsort(kd, (size_t)RX_spn, 8, cmp64u);
            RX_spk = malloc((size_t)RX_spn * 8 + 8), RX_spd = malloc((size_t)RX_spn * 2 + 2), RX_spv = calloc((size_t)RX_spn + 1, sizeof *RX_spv);
            int64_t u = 0;
            for (int64_t i = 0; i < RX_spn; i++) {
                if (u && RX_spk[u - 1] == kd[i] >> 10) return fprintf(stderr, "uw ink: chunk %lld.%lld.%lld is in two runs\n", (long long)(kd[i] >> 50), (long long)((kd[i] >> 30) & 0xfffff), (long long)((kd[i] >> 10) & 0xfffff)), 1;
                RX_spk[u] = kd[i] >> 10, RX_spd[u++] = (uint16_t)(kd[i] & 1023);
            }
            RX_spn = u;
            free(kd);
            const int depth = atoi(fopt(argc, argv, "--depth", "2"));
            uint8_t *mx = calloc(N, 1), *mean = calloc(N, 1);
            uint32_t *idx = malloc(sizeof *idx * N);
            long n = 0;
            for (size_t i = 0; i < N; i++)
                if (isfinite(gc[i])) idx[n++] = (uint32_t)i;
            RX_f = 1, RX_org[0] = RX_org[1] = RX_org[2] = 0, RX_mode = 1, RX_out2 = mean;
            rendjob J = {&S, gc, gr, idx, 0, n, depth, nullptr, 0, 0, 0, 0, 0, 0, mx};
            parfor_g(n, NTH, 1024, k_render, &J);
            RX_mode = 0, RX_out2 = nullptr;
            long hit = 0;
            for (size_t i = 0; i < N; i++) hit += mx[i] > 0;
            printf("uw ink: sparse ink, %lld chunks of 128^3; %ld of %ld surface px have a prediction\n", (long long)RX_spn, hit, n);
            if (RX_numb) printf("uw ink: normal sign: %ld of %ld (%.2f%%) pointed inward and were turned\n", (long)RX_flip, (long)RX_nflip, 100.0 * (double)RX_flip / fmax(1, (double)RX_nflip));
            int la0 = 0, la1 = -1;
            if (sscanf(fopt(argc, argv, "--layers", ""), "%d:%d", &la0, &la1) == 2 && la1 >= la0) {   /* one sample at each offset: ink, then CT */
                const int NL = la1 - la0 + 1, md = abs(la0) > abs(la1) ? abs(la0) : abs(la1);
                uint8_t *li = calloc(N * (size_t)NL, 1), *lc = calloc(N * (size_t)NL, 1);
                zarr *ct = ctp ? zarr_open(ctp) : nullptr;
                printf("uw ink: layers (offset along the normal%s): mean ink, and on the label: ink px / no-ink px; mean CT\n", RX_numb ? ", + outward" : "");
                for (int L = 0; L < NL; L++) {
                    RX_mode = 2, RX_off = la0 + L;
                    rendjob JL = {&S, gc, gr, idx, 0, n, md, nullptr, 0, 0, 0, 0, 0, 0, li + (size_t)L * N};
                    parfor_g(n, NTH, 1024, k_render, &JL);
                    RX_mode = 2;
                    const int64_t keep_spn = RX_spn;
                    RX_spn = 0;   /* (the CT through the slab path) */
                    int64_t *keep_spk = RX_spk;
                    RX_spk = nullptr;
                    if (ct && render(&S, ct, gc, gr, W, H, md, lc + (size_t)L * N)) return 1;
                    RX_spk = keep_spk, RX_spn = keep_spn, RX_mode = 0;
                    double a[3] = {0}, c[3] = {0}, cs = 0, cn = 0;
                    for (size_t i = 0; i < N; i++) {
                        const uint8_t v = li[(size_t)L * N + i], w = lc[(size_t)L * N + i];
                        if (w) cs += w, cn++;
                        if (!v) continue;
                        a[0] += v, c[0]++;
                        if (labimg && labimg[i] == 255) a[1] += v, c[1]++;
                        if (labimg && labimg[i] == 110) a[2] += v, c[2]++;
                    }
                    printf("uw ink: layer %+3d: ink %6.1f   label ink %6.1f / no ink %6.1f (diff %+6.1f)   CT %6.1f\n", RX_off, a[0] / fmax(1, c[0]), a[1] / fmax(1, c[1]),
                           a[2] / fmax(1, c[2]), a[1] / fmax(1, c[1]) - a[2] / fmax(1, c[2]), cs / fmax(1, cn));
                }
                if (ct) zarr_close(ct);
                snprintf(p, sizeof p, "%s/layers_ink.png", out), png_write(p, li, W, H * NL, W);
                if (ct) snprintf(p, sizeof p, "%s/layers_ct.png", out), png_write(p, lc, W, H * NL, W);
                free(li), free(lc);
            }
            snprintf(p, sizeof p, "%s/ink_max.png", out), png_write(p, mx, W, H, W);
            snprintf(p, sizeof p, "%s/ink_mean.png", out), png_write(p, mean, W, H, W);
            if (ctp) {
                zarr *ct = zarr_open(ctp);
                if (!ct) return fprintf(stderr, "uw ink: cannot open %s\n", ctp), 1;
                uint8_t *ci = calloc(N, 1);
                if (render(&S, ct, gc, gr, W, H, atoi(fopt(argc, argv, "--ct-depth", "8")), ci)) return 1;
                zarr_close(ct);
                snprintf(p, sizeof p, "%s/ct.png", out), png_write(p, ci, W, H, W);
                uint8_t *st = malloc(N * 2);
                memcpy(st, ci, N), memcpy(st + N, mx, N);
                snprintf(p, sizeof p, "%s/ct_ink.png", out), png_write(p, st, W, 2 * H, W);
                if (labimg) {   /* CT, ink, label */
                    uint8_t *s3 = malloc(N * 3);
                    memcpy(s3, ci, N), memcpy(s3 + N, mx, N), memcpy(s3 + 2 * N, labimg, N);
                    snprintf(p, sizeof p, "%s/ct_ink_label.png", out), png_write(p, s3, W, 3 * H, W);
                    free(s3);
                }
                free(st), free(ci);
            }
            long nl = 0;
            for (int64_t i = 0; i < RX_spn; i++)
                if (RX_spv[i] && RX_spv[i] != RX_zero) free(RX_spv[i]), nl++;
            printf("uw ink: %ld of %lld chunks touched%s\n", nl, (long long)RX_spn, RX_bad ? " (some unreadable: zero)" : "");
            free(RX_spk), free(RX_spv), free(RX_spd), RX_spk = nullptr, RX_spn = 0;
            free(mx), free(mean), free(idx);
            printf("uw ink: done in %.1f s -> %s\n", fl_now() - t0, out);
            return 0;
        }
        snprintf(p, sizeof p, "%s/infer.json", inkd);
        size_t jn;
        FILE *f = fopen(p, "rb");
        char js[4096] = {0};
        jn = f ? fread(js, 1, sizeof js - 1, f) : 0;
        if (f) fclose(f);
        int64_t org[3], sh[3];
        if (!jn || json_ints(js, "origin", org) || json_ints(js, "shape", sh)) return fprintf(stderr, "uw ink: %s: no origin / shape\n", p), 1;
        snprintf(p, sizeof p, "%s/ink.u8.zst", inkd);
        size_t vn;
        uint8_t *vol = read_zst(p, &vn);
        if (!vol || vn != (size_t)(sh[0] * sh[1] * sh[2])) return fprintf(stderr, "uw ink: cannot read %s as %lld x %lld x %lld\n", p, (long long)sh[0], (long long)sh[1], (long long)sh[2]), 1;
        const int depth = atoi(fopt(argc, argv, "--depth", "2"));
        uint8_t *mx = calloc(N, 1), *mean = calloc(N, 1);
        uint32_t *idx = malloc(sizeof *idx * N);
        long n = 0;
        for (size_t i = 0; i < N; i++)
            if (isfinite(gc[i])) idx[n++] = (uint32_t)i;
        RX_f = 1, RX_org[0] = (double)org[2], RX_org[1] = (double)org[1], RX_org[2] = (double)org[0], RX_mode = 1, RX_out2 = mean;
        rendjob J = {&S, gc, gr, idx, 0, n, depth, vol, 0, sh[0], 0, sh[1], 0, sh[2], mx};
        parfor_g(n, NTH, 1024, k_render, &J);
        int la0 = 0, la1 = -1;
        if (sscanf(fopt(argc, argv, "--layers", ""), "%d:%d", &la0, &la1) == 2 && la1 >= la0) {   /* one sample at each offset, in the box */
            uint8_t *li = malloc(N);
            printf("uw ink: layers (offset along the normal%s): mean ink in the box, and on the label: ink px / no-ink px\n", RX_numb ? ", + outward" : "");
            for (int d = la0; d <= la1; d++) {
                memset(li, 0, N);
                RX_mode = 2, RX_off = d;
                rendjob JL = {&S, gc, gr, idx, 0, n, abs(la0) > abs(la1) ? abs(la0) : abs(la1), vol, 0, sh[0], 0, sh[1], 0, sh[2], li};
                parfor_g(n, NTH, 1024, k_render, &JL);
                double a3[3] = {0}, c3[3] = {0};
                for (size_t i = 0; i < N; i++) {
                    if (!li[i]) continue;
                    a3[0] += li[i], c3[0]++;
                    if (labimg && labimg[i] == 255) a3[1] += li[i], c3[1]++;
                    if (labimg && labimg[i] == 110) a3[2] += li[i], c3[2]++;
                }
                printf("uw ink: layer %+3d: ink %6.1f (%ld px)   label ink %6.1f (%ld) / no ink %6.1f (%ld)   diff %+6.1f\n", d, a3[0] / fmax(1, c3[0]), (long)c3[0], a3[1] / fmax(1, c3[1]),
                       (long)c3[1], a3[2] / fmax(1, c3[2]), (long)c3[2], a3[1] / fmax(1, c3[1]) - a3[2] / fmax(1, c3[2]));
            }
            RX_mode = 1;
            free(li);
        }
        RX_f = 1, RX_org[0] = RX_org[1] = RX_org[2] = 0, RX_mode = 0, RX_out2 = nullptr;
        long hit = 0;
        for (size_t i = 0; i < N; i++) hit += mx[i] > 0;
        printf("uw ink: ink box origin z %lld y %lld x %lld, %lld x %lld x %lld; %ld of %ld surface px inside it\n", (long long)org[0], (long long)org[1], (long long)org[2],
               (long long)sh[0], (long long)sh[1], (long long)sh[2], hit, n);
        snprintf(p, sizeof p, "%s/ink_max.png", out), png_write(p, mx, W, H, W);
        snprintf(p, sizeof p, "%s/ink_mean.png", out), png_write(p, mean, W, H, W);
        if (ctp) {
            zarr *ct = zarr_open(ctp);
            if (!ct) return fprintf(stderr, "uw ink: cannot open %s\n", ctp), 1;
            uint8_t *ci = calloc(N, 1);
            if (render(&S, ct, gc, gr, W, H, atoi(fopt(argc, argv, "--ct-depth", "8")), ci)) return 1;
            zarr_close(ct);
            snprintf(p, sizeof p, "%s/ct.png", out), png_write(p, ci, W, H, W);
            uint8_t *st = malloc(N * 2);
            memcpy(st, ci, N), memcpy(st + N, mx, N);
            snprintf(p, sizeof p, "%s/ct_ink.png", out), png_write(p, st, W, 2 * H, W);
            free(st), free(ci);
        }
        free(mx), free(mean), free(idx), free(vol);
    }
    printf("uw ink: done in %.1f s -> %s\n", fl_now() - t0, out);
    free(gc), free(gr);
    return 0;
}
