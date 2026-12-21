/* scanstat.c: whole-scan intensity statistics (user 12-18: normalisation may use the whole scan's statistics; main: on papyrus voxels
   only, so a scan's share of air and case does not move them) and an opt-in low-frequency intensity field.

   From a subsample of the array: up to 8 boxes of 64^3 a side on an even grid (512 at most, ~134 M voxels), the whole array when it is
   smaller. The papyrus threshold t is Otsu's over the voxels > 0 (air / case below it, papyrus above); kept: the histogram of the
   voxels > t (papyrus), their mean / std (mu, sd: mega2's input, ft2's crops and infer2's windows), and the voxels > 0's (mu0, sd0:
   scrollsr upscale's convention, sr4's input, as the sr bank was made).
   The field: the papyrus mean per (z, radius from the array's y x centre) bin (16 z x 12 r), empty bins filled from their
   neighbours, 3 x 3 smoothed, over the papyrus median: dividing a voxel by it (scanstat_field) takes out cupping / beam hardening and
   flux / stitch drift along z. Applied only under MEGA_NORM_FIELD=1 (the A/B's third arm); its range is printed.
   Cached as a small text file per array (MEGA_SCANSTAT_DIR, default $NWC_CACHE/scanstat or ~/.cache/mega-scanstat; keyed by the
   array's real path and shape) and once per process. MEGA_SCANNORM=0: the old per-window / per-crop normalisation. */
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "mega.h"

int wscan_on(void)
{
    const char *e = getenv("MEGA_WSCAN");
    return e && !strcmp(e, "1");
}
int normmap_on(void)
{
    const char *e = getenv("MEGA_NORMMAP");
    return e && !strcmp(e, "1");
}
void normmap(double *mu, double *sd)   /* (x = (u - mu) / sd becomes A x + C) */
{
    const double A = 0.635, C = 0.757;
    *mu -= C * *sd / A, *sd /= A;
}
int wscan_get(const char *path, double *mu, double *sd)
{
    char p[PATH_MAX + 32];
    snprintf(p, sizeof p, "%s.wscan.txt", path);
    FILE *f = fopen(p, "r");
    int v = 0;
    const int ok = f && fscanf(f, "wscan %d %lf %lf", &v, mu, sd) == 3 && v == 1 && *sd > 0;
    if (f) fclose(f);
    if (!ok) fprintf(stderr, "mega: %s: no whole-scan statistics (tools/bankstat.py --item)\n", p);
    return ok ? 0 : -1;
}
int scanstat_on(void)
{
    const char *e = getenv("MEGA_SCANNORM");
    return !e || strcmp(e, "0");
}
int scanstat_field_on(void)
{
    const char *e = getenv("MEGA_NORM_FIELD");
    return e && !strcmp(e, "1");
}
static int otsu(const int64_t h[256])
{
    double tot = 0, sum = 0;
    for (int v = 1; v < 256; v++) tot += (double)h[v], sum += (double)h[v] * v;
    double wb = 0, sb = 0, best = -1;
    int t = 0;
    for (int v = 1; v < 255; v++) {
        wb += (double)h[v], sb += (double)h[v] * v;
        const double wf = tot - wb;
        if (wb <= 0 || wf <= 0) continue;
        const double mb = sb / wb, mf = (sum - sb) / wf, s = wb * wf * (mb - mf) * (mb - mf);
        if (s > best) best = s, t = v;
    }
    return t;
}
static void cache_path(const char *path, const int64_t sh[3], char *out, size_t on)
{
    char rp[PATH_MAX];
    if (!realpath(path, rp)) snprintf(rp, sizeof rp, "%s", path);
    uint64_t k = 1469598103934665603ull;
    for (const char *c = rp; *c; c++) k = (k ^ (uint8_t)*c) * 1099511628211ull;
    for (int i = 0; i < 3; i++) k = (k ^ (uint64_t)sh[i]) * 1099511628211ull;
    const char *d = getenv("MEGA_SCANSTAT_DIR");
    char dd[PATH_MAX];
    if (!d || !*d) {
        if (getenv("NWC_CACHE")) snprintf(dd, sizeof dd, "%s/scanstat", getenv("NWC_CACHE"));
        else snprintf(dd, sizeof dd, "%s/.cache/mega-scanstat", getenv("HOME") ? getenv("HOME") : "/tmp");
        d = dd;
    }
    mkdir(d, 0775);
    snprintf(out, on, "%s/%016llx.txt", d, (unsigned long long)k);
}
static int load(const char *f, scanstat *s)
{
    FILE *fp = fopen(f, "r");
    if (!fp) return -1;
    int ver = 0, ok = fscanf(fp, "scanstat %d %d %lf %lf %lf %lf %lf %lf %lf", &ver, &s->t, &s->mu0, &s->sd0, &s->mu, &s->sd, &s->cy, &s->cx, &s->rmax) == 9 && (ver == 1 || ver == 2);
    s->src = ver == 2;
    if (ok && s->src) ok = fscanf(fp, " map %lf %lf %lf %lf %lf", &s->so[0], &s->so[1], &s->so[2], &s->ssc, &s->sh0src) == 5;
    for (int v = 0; ok && v < 256; v++) { long long x; ok = fscanf(fp, "%lld", &x) == 1; s->h[v] = x; }
    for (int i = 0; ok && i < SS_NZ * SS_NR; i++) ok = fscanf(fp, "%f", &s->f[i]) == 1;
    ok = ok && fscanf(fp, "%f %f", &s->fmin, &s->fmax) == 2;
    fclose(fp);
    return ok ? 0 : -1;
}
static void save(const char *f, const scanstat *s)
{
    char tmp[PATH_MAX + 8];
    snprintf(tmp, sizeof tmp, "%s.part", f);
    FILE *fp = fopen(tmp, "w");
    if (!fp) return;
    fprintf(fp, "scanstat 1 %d %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", s->t, s->mu0, s->sd0, s->mu, s->sd, s->cy, s->cx, s->rmax);
    for (int v = 0; v < 256; v++) fprintf(fp, "%lld%c", (long long)s->h[v], v % 16 == 15 ? '\n' : ' ');
    for (int i = 0; i < SS_NZ * SS_NR; i++) fprintf(fp, "%.6g%c", s->f[i], i % SS_NR == SS_NR - 1 ? '\n' : ' ');
    fprintf(fp, "%.6g %.6g\n", s->fmin, s->fmax);
    fclose(fp);
    rename(tmp, f);
}
/* the subsample's boxes, read one at a time: fn(box origin, box size, voxels) */
typedef void (*boxfn)(const int64_t o[3], const int64_t b[3], const uint8_t *u, void *arg);
static int boxes(nt_arr *a, const int64_t sh[3], boxfn fn, void *arg)
{
    enum { B = 64, G = 8 };
    int64_t g[3], b[3];
    for (int k = 0; k < 3; k++) b[k] = sh[k] < B ? sh[k] : B, g[k] = (sh[k] + B - 1) / B < G ? (sh[k] + B - 1) / B : G;
    uint8_t *u = malloc((size_t)(b[0] * b[1] * b[2]));
    for (int64_t iz = 0; iz < g[0]; iz++)
        for (int64_t iy = 0; iy < g[1]; iy++)
            for (int64_t ix = 0; ix < g[2]; ix++) {
                const int64_t i3[3] = {iz, iy, ix};
                int64_t o[3];
                for (int k = 0; k < 3; k++) o[k] = g[k] > 1 ? (int64_t)llround((double)i3[k] * (double)(sh[k] - b[k]) / (double)(g[k] - 1)) : 0;
                if (nt_arr_read(a, (int64_t[]){o[0], o[1], o[2], b[0], b[1], b[2]}, NT_D_U8, u))
                    return free(u), fprintf(stderr, "mega scanstat: read: %s\n", nt_data_error()), -1;
                fn(o, b, u, arg);
            }
    free(u);
    return 0;
}
static void hist0(const int64_t o[3], const int64_t b[3], const uint8_t *u, void *arg)
{
    (void)o;
    int64_t *h = arg;
    for (int64_t i = 0; i < b[0] * b[1] * b[2]; i++) h[u[i]]++;
}
typedef struct { scanstat *s; int64_t (*hb)[256]; const int64_t *sh; } binj;
static void hist1(const int64_t o[3], const int64_t b[3], const uint8_t *u, void *arg)
{
    binj *j = arg;
    scanstat *s = j->s;
    for (int64_t z = 0; z < b[0]; z++) {
        int zb = (int)((double)(o[0] + z) * SS_NZ / (double)j->sh[0]);
        zb = zb < SS_NZ ? zb : SS_NZ - 1;
        for (int64_t y = 0; y < b[1]; y++)
            for (int64_t x = 0; x < b[2]; x++) {
                const uint8_t v = u[(z * b[1] + y) * b[2] + x];
                if (v <= s->t) continue;
                s->h[v]++;
                int rb = (int)(hypot((double)(o[1] + y) - s->cy, (double)(o[2] + x) - s->cx) * SS_NR / s->rmax);
                j->hb[zb * SS_NR + (rb < SS_NR ? rb : SS_NR - 1)][v]++;
            }
    }
}
static void moments(const int64_t *h, int lo, double *mu, double *sd)
{
    double n = 0, a = 0, q = 0;
    for (int v = lo; v < 256; v++) n += (double)h[v], a += (double)h[v] * v, q += (double)h[v] * v * v;
    *mu = n > 0 ? a / n : 0, *sd = n > 1 ? fmax(sqrt(fmax(q / n - *mu * *mu, 0)), 1e-6) : 1;
}
static int compute(nt_arr *a, const int64_t sh[3], scanstat *s)
{
    memset(s, 0, sizeof *s);
    int64_t h0[256] = {0};
    if (boxes(a, sh, hist0, h0)) return -1;
    s->t = otsu(h0);
    moments(h0, 1, &s->mu0, &s->sd0);
    s->cy = (double)(sh[1] - 1) / 2, s->cx = (double)(sh[2] - 1) / 2, s->rmax = fmax(hypot(s->cy, s->cx), 1);
    int64_t (*hb)[256] = calloc(SS_NZ * SS_NR, sizeof *hb);
    if (boxes(a, sh, hist1, &(binj){s, hb, sh})) return free(hb), -1;
    moments(s->h, 0, &s->mu, &s->sd);
    /* the field: bin medians over the scan's, filled, smoothed */
    const double gm = fmax(s->mu, 1);   /* (per bin the papyrus mean over the scan's: a median of u8 moves in whole grey levels) */
    float m[SS_NZ * SS_NR];
    int ok[SS_NZ * SS_NR];
    for (int i = 0; i < SS_NZ * SS_NR; i++) {
        double n = 0, a = 0;
        for (int v = 0; v < 256; v++) n += (double)hb[i][v], a += (double)hb[i][v] * v;
        ok[i] = n >= 2000, m[i] = ok[i] ? (float)(a / n / gm) : 1;
    }
    free(hb);
    float f2[SS_NZ * SS_NR];
    for (int z = 0; z < SS_NZ; z++)
        for (int r = 0; r < SS_NR; r++) {   /* (an empty bin: the nearest filled one, radius first, then z) */
            const int i = z * SS_NR + r;
            f2[i] = m[i];
            if (ok[i]) continue;
            int best = -1, bd = 1 << 30;
            for (int zz = 0; zz < SS_NZ; zz++)
                for (int rr = 0; rr < SS_NR; rr++)
                    if (ok[zz * SS_NR + rr] && 4 * abs(zz - z) + abs(rr - r) < bd) bd = 4 * abs(zz - z) + abs(rr - r), best = zz * SS_NR + rr;
            f2[i] = best >= 0 ? m[best] : 1;
        }
    s->fmin = 1e9f, s->fmax = -1e9f;
    for (int z = 0; z < SS_NZ; z++)
        for (int r = 0; r < SS_NR; r++) {
            double a2 = 0, w = 0;
            for (int dz = -1; dz <= 1; dz++)
                for (int dr = -1; dr <= 1; dr++) {
                    const int zz = z + dz, rr = r + dr;
                    if (zz >= 0 && zz < SS_NZ && rr >= 0 && rr < SS_NR) a2 += f2[zz * SS_NR + rr], w++;
                }
            const int i = z * SS_NR + r;
            s->f[i] = (float)fmin(fmax(a2 / w, 0.25), 4);
            if (ok[i]) s->fmin = fminf(s->fmin, s->f[i]), s->fmax = fmaxf(s->fmax, s->f[i]);
        }
    if (s->fmin > s->fmax) s->fmin = s->fmax = 1;
    return 0;
}

/* once per process and array (the ft2 workers open every row themselves) */
static pthread_mutex_t smu = PTHREAD_MUTEX_INITIALIZER;
static struct { char key[PATH_MAX]; scanstat s; } *MEMO;
static int NMEMO;
int scanstat_get(nt_arr *a, const char *path, scanstat *s)
{
    int64_t sh[3];
    nt_arr_shape(a, sh);
    char f[PATH_MAX + 64], side[PATH_MAX + 32];
    cache_path(path, sh, f, sizeof f);
    /* (a crop item: tools/scanstat.py's PATH.scanstat.txt, the statistics and field of its full source scan (main 12-18), first) */
    snprintf(side, sizeof side, "%s.scanstat.txt", path);
    {
        struct stat st_;
        if (!stat(side, &st_)) snprintf(f, sizeof f, "%s", side);
    }
    pthread_mutex_lock(&smu);
    for (int i = 0; i < NMEMO; i++)
        if (!strcmp(MEMO[i].key, f)) { *s = MEMO[i].s; pthread_mutex_unlock(&smu); return 0; }
    const double t0 = now();
    const int cached = !load(f, s);
    if (!cached && compute(a, sh, s)) { pthread_mutex_unlock(&smu); return -1; }
    if (!cached) save(f, s);
    MEMO = realloc(MEMO, sizeof *MEMO * (size_t)(NMEMO + 1));
    snprintf(MEMO[NMEMO].key, sizeof MEMO[NMEMO].key, "%s", f), MEMO[NMEMO++].s = *s;
    pthread_mutex_unlock(&smu);
    fprintf(stderr, "mega scanstat: %s%s: papyrus > %d: mu %.2f sd %.2f (voxels > 0: %.2f / %.2f); field %.3f .. %.3f (%s, %.1f s)\n", path, s->src ? " (its source scan)" : "", s->t, s->mu,
            s->sd, s->mu0, s->sd0, s->fmin, s->fmax, cached ? (s->src ? "full source scan" : "cached") : "computed (this array)", now() - t0);
    return 0;
}
/* the field at an array voxel (bilinear over the bins' centres) */
float scanstat_field(const scanstat *s, int64_t sh0, double z, double y, double x)
{
    double zz = z;
    if (s->src) z = s->so[0] + z * s->ssc, y = s->so[1] + y * s->ssc, x = s->so[2] + x * s->ssc, zz = z;   /* (the source scan's level-0 voxels) */
    (void)zz;
    const double D = s->src ? s->sh0src : (double)sh0;
    const double zf = fmin(fmax(z * SS_NZ / D - 0.5, 0), SS_NZ - 1), rf = fmin(fmax(hypot(y - s->cy, x - s->cx) * SS_NR / s->rmax - 0.5, 0), SS_NR - 1);
    const int z0 = (int)zf, r0 = (int)rf, z1 = z0 + 1 < SS_NZ ? z0 + 1 : z0, r1 = r0 + 1 < SS_NR ? r0 + 1 : r0;
    const double a = zf - z0, b = rf - r0;
    return (float)((1 - a) * ((1 - b) * s->f[z0 * SS_NR + r0] + b * s->f[z0 * SS_NR + r1]) + a * ((1 - b) * s->f[z1 * SS_NR + r0] + b * s->f[z1 * SS_NR + r1]));
}
/* a box o + [0, n) of u8 voxels divided by the field (0 stays 0: outside the scan) */
void scanstat_unfield_u8(const scanstat *s, int64_t sh0, const int64_t o[3], const int64_t n[3], uint8_t *u)
{
    for (int64_t z = 0; z < n[0]; z++)
        for (int64_t y = 0; y < n[1]; y++)
            for (int64_t x = 0; x < n[2]; x++) {
                uint8_t *p = &u[(z * n[1] + y) * n[2] + x];
                if (!*p) continue;
                const double v = *p / scanstat_field(s, sh0, (double)(o[0] + z), (double)(o[1] + y), (double)(o[2] + x));
                *p = (uint8_t)(v < 1 ? 1 : v > 255 ? 255 : lround(v));
            }
}
void scanstat_unfield_f32(const scanstat *s, int64_t sh0, const int64_t o[3], const int64_t n[3], float *u)
{
    for (int64_t z = 0; z < n[0]; z++)
        for (int64_t y = 0; y < n[1]; y++)
            for (int64_t x = 0; x < n[2]; x++) {
                float *p = &u[(z * n[1] + y) * n[2] + x];
                if (*p > 0) *p = fminf(fmaxf(*p / scanstat_field(s, sh0, (double)(o[0] + z), (double)(o[1] + y), (double)(o[2] + x)), 1), 255);
            }
}
/* mega wscan ZARR [UM (9.362)]: ZARR.wscan.txt from the array ITSELF, for an item that is its whole scan and has no open-data pyramid
   (the harness fragments frag5 / frag6: 7.91 um scans resampled to 9.362): bankstat.py's statistics computed alike - the array
   mean-pooled by 2^L (L: UM 2^L nearest 37.45 um; the open-data pyramids are 2^3 means, checked 12-19), Otsu over the pooled voxels
   > 0, the papyrus mu / sd; mode "self" */
int cmd_wscan(int argc, char **argv)
{
    if (argc < 3) return fprintf(stderr, "usage: mega wscan ZARR [UM (9.362)]\n"), 2;
    const double um = argc > 3 ? atof(argv[3]) : 9.362;
    int L = 0;
    for (int l = 1; l < 6; l++)
        if (fabs(log(um * (1 << l) / 37.45)) < fabs(log(um * (1 << L) / 37.45))) L = l;
    const int64_t B = (int64_t)1 << L;
    nt_arr *a = nt_arr_open(argv[2]);
    if (!a) return fprintf(stderr, "mega wscan: %s: cannot open\n", argv[2]), 1;
    int64_t sh[3];
    nt_arr_shape(a, sh);
    const int64_t n1 = sh[1] / B, n2 = sh[2] / B, nsl = sh[1] * sh[2] * B;
    float *buf = malloc(sizeof *buf * (size_t)nsl);
    double *acc = malloc(sizeof *acc * (size_t)(n1 * n2));
    int64_t h[256] = {0};
    for (int64_t z = 0; z + B <= sh[0]; z += B) {
        if (nt_arr_read(a, (int64_t[]){z, 0, 0, B, sh[1], sh[2]}, NT_D_F32, buf)) return fprintf(stderr, "mega wscan: read failed\n"), 1;
        memset(acc, 0, sizeof *acc * (size_t)(n1 * n2));
        for (int64_t dz = 0; dz < B; dz++)
            for (int64_t y = 0; y < n1 * B; y++)
                for (int64_t x = 0; x < n2 * B; x++) acc[(y / B) * n2 + x / B] += buf[(dz * sh[1] + y) * sh[2] + x];
        for (int64_t i = 0; i < n1 * n2; i++) h[(int)fmin(fmax(nearbyint(acc[i] / (double)(B * B * B)), 0), 255)]++;
    }
    free(buf), free(acc);
    const int t = otsu(h);
    double s = 0, q = 0, k = 0;
    for (int v = t + 1; v < 256; v++) s += (double)h[v] * v, q += (double)h[v] * v * v, k += (double)h[v];
    if (k < 1e5) return fprintf(stderr, "mega wscan: %s: %.0f papyrus voxels: too few\n", argv[2], k), 1;
    const double mu = s / k, sd = sqrt(fmax(q / k - mu * mu, 1e-12));
    char p[PATH_MAX + 32];
    snprintf(p, sizeof p, "%s.wscan.txt", argv[2]);
    FILE *f = fopen(p, "w");
    if (!f) return fprintf(stderr, "mega wscan: cannot write %s\n", p), 1;
    fprintf(f, "wscan 1 %.9g %.9g self self\n", mu, sd);
    fclose(f);
    printf("mega wscan: %s: level %d (%.1f um), papyrus > %d mu %.2f sd %.2f (%.0f pooled voxels) -> %s\n", argv[2], L, um * (double)B, t, mu, sd, k, p);
    return 0;
}
