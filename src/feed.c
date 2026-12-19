/* mega feed: M2's streaming SSL feed for megadv's ssl trainer (nwc examples/megadv.c, `--feed DIR`), run beside it on the training
   instance; reads the open-data bucket directly (no desk upload).

     mega feed SOURCES.tsv OUTDIR [--b B] [--k K] [--queue Q] [--pool P] [--reuse R] [--threads W] [--fetch F] [--n N]
               [--seed S] [--cache DIR] [--log BOXES.log] [--deg MODEL.json] [--up P_UP] [--maxzero F]

   SOURCES (tools/sslsources.py, data/sslsources.tsv): the volumes SSL may read, each with the pyramid level nearest 9.362 um, the
   level-0 z it may read (zmax: the Grand Prize volumes' reserved third excluded; zex0..zex1: the harness's held-out band), and for
   fine scans (< 3 um) the level that gives the up-res targets.

   Blocks: F fetcher threads keep a pool of P blocks, each BLK^3 voxels of a source's 9.362 um level at a random place inside the
   scroll (a coarse level's chunks, kept in the cache, say where papyrus is: the block's footprint must be at least half nonzero),
   fetched chunk by chunk with curl into CACHE (removed once read: the block lives in memory); every block read is logged
   (`scroll scan z0 y0 x0 z1 y1 x1`, level-0 voxels: build/reserved's format; check with `build/reserved -l`). A block serves about
   R samples, then is replaced. For a fine source, with probability P_UP the block also holds the fine level over the up-res
   window's possible places.

   Bandwidth: the bucket's chunks are raw 2 MB (128^3 u8), so a block costs 27-64 chunks (54-128 MB) and its fine box as much again;
   with R 64 and P_UP 0.5 that is ~2.5 MB a sample (~23 GB/h at 9.4k samples/h): prefer hosts with cheap inbound bandwidth.

   Samples (W worker threads, B a file): global 1, 192^3 at 9.362 um at a random place in a block (redrawn when either global view
   is more than --maxzero, 0.4, zero: mostly outside the scan); global 2 the same place moved by
   up to 32 voxels, flipped / transposed / gamma'd; 4 locals of 96^3 inside global 1 (also augmented); iBOT block masks over the
   24^3 patch tokens (30-50%); the stats (p1, p99, median, MAD of the u8 values); xres 0 (no cross-resolution pairs yet); the up-res
   window at (64, 64, 64) in global 1 for every sample (megadv takes one offset a micro-batch) with its target, the fine level
   resampled on the x4 grid (256^3, 2.34 um), upw 1 where the block has it and the target agrees with global 1's window (4^3 means: correlation >= 0.6, mean ratio
   0.6-1.6, as much papyrus; else upw 0: missing chunks or another scale are not trained on). A view made from a finer scan's pyramid (level > 0) gets
   M1's degradation (--deg, data/degmodel-v1.json (23 pair regions, 8 scrolls; v0 was 1 region): the anisotropic gaussian and the fitted noise spectrum and level; not the
   intensity curve, which was fitted to one scan) so it looks like a real ~9 um scan.

   Files: OUTDIR/sNNNNNNNN.kK.bin.zst (zstd of the arrays in the order layout.json gives, sample-major: sslbatches.py's layout),
   written as .tmp then renamed; at most Q of them wait (the trainer reads the oldest and removes it). Status lines (status.c, kind
   feed) every minute: files, samples/s, blocks and bytes fetched. */
#include <dirent.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>
#include "mega.h"

/* MEGA_P4HOLD=1: the old Paris 4 hold-outs (its other scans, the harness band = sslsources zex, p4h's z +-512). Default off: user
   12-18, "lets only hold out the 1/3 of the ink prize scrolls. literally everything else is fair game" - the reserved third
   (build/reserved -r, zmax) is the only exclusion; Paris 4 scores are optimistic. */
static int p4hold(void) { static int v = -1; if (v < 0) { const char *e = getenv("MEGA_P4HOLD"); v = e && *e == '1'; } return v; }

enum { G = 192, LC = 96, PT = 8, NTOK = (G / PT) * (G / PT) * (G / PT), FS = 64, UF = 4, US = FS * UF, NLOC = 4, BLK = 384,
       UPO = 64, JIT = 16, NOISE = 128 };
#define VS 9.362

typedef struct {
    char name[128], scroll[48], scan[32], url[512];
    double um, lum, flum;
    int L, Lf, fine, Lo;
    int64_t shp[3], zmax, zex0, zex1;
    double w;
} src_t;

typedef struct {
    int s;
    double o_um[3];        /* the block's level-L voxel 0's corner, um */
    uint8_t *v;            /* BLK^3 at level L */
    uint8_t *f;            /* fine box (fn^3 at level Lf) or null */
    double fo_um[3];
    int64_t fn;
    double win_um[3];      /* the up-res window's corner (um) when f */
    atomic_int refs, uses;
} blk_t;

static src_t *S;
static int NS;
static double WSUM;
static const char *OUT, *CACHE = "/tmp/mega-feed-cache", *LOG;
static int B = 1, K = 1, Q = 8, P = 32, R = 64, W = 4, F = 2;
static int64_t NFILES;
static double ZEROMAX = 0.4;   /* (--maxzero: a sample whose global view is more than this fraction zero is redrawn) */
static uint64_t SEED = 1;
static double PUP = 0.5;
static FILE *logf_;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER, logmu = PTHREAD_MUTEX_INITIALIZER;
static blk_t **pool;
static atomic_int filled, stop;
static atomic_llong seqn, files_done, claimed, blocks_done, bytes_fetched, rejected, upskipped, zskipped;
/* M1 degradation */
static double sig_xy = 0.6, sig_z = 0.8, level_bin = 32;
static double sd_lv[16];
static int nsd;
static float *noise_tile;

static uint64_t xs(uint64_t *s) { *s ^= *s << 13, *s ^= *s >> 7, *s ^= *s << 17; return *s; }
static double ur(uint64_t *s) { return (double)(xs(s) >> 11) * 0x1.0p-53; }

/* ---- the degradation model (a few numbers of degfit's JSON) ---- */
static int jarr(const char *js, const char *key, double *v, int max)
{
    char k[64];
    snprintf(k, sizeof k, "\"%s\"", key);
    const char *p = strstr(js, k);
    if (!p) return -1;
    p = strchr(p + strlen(k), ':');
    if (!p) return -1;
    p++;
    while (*p == ' ' || *p == '\n') p++;
    if (*p != '[') return v[0] = strtod(p, nullptr), 1;
    int n = 0;
    for (p++; *p && *p != ']' && n < max;) {
        char *e;
        const double d = strtod(p, &e);
        if (e == p) { p++; continue; }
        v[n++] = d, p = e;
    }
    return n;
}

/* radix-2 complex FFT in place, n a power of 2, stride st */
static void fft(double *re, double *im, int64_t n, int64_t st)
{
    for (int64_t i = 1, j = 0; i < n; i++) {
        int64_t b = n >> 1;
        for (; j & b; b >>= 1) j ^= b;
        j ^= b;
        if (i < j) {
            double t = re[i * st]; re[i * st] = re[j * st], re[j * st] = t;
            t = im[i * st], im[i * st] = im[j * st], im[j * st] = t;
        }
    }
    for (int64_t len = 2; len <= n; len <<= 1) {
        const double a = -2 * M_PI / (double)len;
        for (int64_t i = 0; i < n; i += len)
            for (int64_t k = 0; k < len / 2; k++) {
                const double c = cos(a * (double)k), s = sin(a * (double)k);
                const int64_t u = (i + k) * st, v = (i + k + len / 2) * st;
                const double xr = re[v] * c - im[v] * s, xi = re[v] * s + im[v] * c;
                re[v] = re[u] - xr, im[v] = im[u] - xi, re[u] += xr, im[u] += xi;
            }
    }
}

/* a NOISE^3 tile of unit-variance noise with the model's radial spectrum (degrade.py's noise()) */
static void make_noise(const double *psd, int nb, uint64_t seed)
{
    const int64_t n = NOISE, n3 = n * n * n;
    double *re = malloc(sizeof *re * (size_t)n3), *im = calloc((size_t)n3, sizeof *im);
    uint64_t r = seed * 0x9e3779b97f4a7c15ull + 7;
    for (int64_t i = 0; i < n3; i += 2) {   /* Box-Muller */
        const double u1 = ur(&r) + 1e-300, u2 = ur(&r), m = sqrt(-2 * log(u1));
        re[i] = m * cos(2 * M_PI * u2), re[i + 1] = m * sin(2 * M_PI * u2);
    }
    for (int ax = 0; ax < 3; ax++)
        for (int64_t a = 0; a < n; a++)
            for (int64_t b = 0; b < n; b++) {
                const int64_t o = ax == 0 ? a * n + b : ax == 1 ? a * n * n + b : a * n * n + b * n, st = ax == 0 ? n * n : ax == 1 ? n : 1;
                fft(re + o, im + o, n, st);
            }
    for (int64_t z = 0; z < n; z++)
        for (int64_t y = 0; y < n; y++)
            for (int64_t x = 0; x < n; x++) {
                const double fz = (double)(z < n / 2 ? z : z - n) / (double)n, fy = (double)(y < n / 2 ? y : y - n) / (double)n,
                             fx = (double)(x < n / 2 ? x : x - n) / (double)n, kk = sqrt(fz * fz + fy * fy + fx * fx) / 0.5 * nb;
                const double t = kk - 0.5;
                const int i0 = t <= 0 ? 0 : t >= nb - 1 ? nb - 1 : (int)t;
                const double w = t <= 0 ? 0 : t >= nb - 1 ? 0 : t - i0, p = psd[i0] * (1 - w) + (i0 + 1 < nb ? psd[i0 + 1] : psd[i0]) * w;
                const int64_t i = (z * n + y) * n + x;
                const double a = sqrt(p > 0 ? p : 0);
                re[i] *= a, im[i] *= -a;   /* (conjugate: the inverse transform by the forward one) */
            }
    for (int ax = 0; ax < 3; ax++)
        for (int64_t a = 0; a < n; a++)
            for (int64_t b = 0; b < n; b++) {
                const int64_t o = ax == 0 ? a * n + b : ax == 1 ? a * n * n + b : a * n * n + b * n, st = ax == 0 ? n * n : ax == 1 ? n : 1;
                fft(re + o, im + o, n, st);
            }
    double s2 = 0;
    for (int64_t i = 0; i < n3; i++) s2 += re[i] * re[i];
    const double sd = sqrt(s2 / (double)n3);
    noise_tile = malloc(sizeof *noise_tile * (size_t)n3);
    for (int64_t i = 0; i < n3; i++) noise_tile[i] = (float)(re[i] / (sd > 0 ? sd : 1));
    free(re), free(im);
}

static int load_deg(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return fprintf(stderr, "mega feed: %s: cannot read\n", path), -1;
    char *js = calloc(1 << 20, 1);
    fread(js, 1, (1 << 20) - 1, f), fclose(f);
    double v[256];
    if (jarr(js, "sigma_xy", v, 1) == 1) sig_xy = v[0];
    if (jarr(js, "sigma_z", v, 1) == 1) sig_z = v[0];
    if (jarr(js, "level_bin", v, 1) == 1) level_bin = v[0];
    nsd = jarr(js, "noise_sd_by_level", sd_lv, 16);
    const int nb = jarr(js, "noise_psd", v, 256);
    free(js);
    if (nsd < 1 || nb < 2) return fprintf(stderr, "mega feed: %s: no noise model\n", path), -1;
    make_noise(v, nb, SEED);
    return 0;
}

/* ---- sources ---- */
static int load_sources(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) return fprintf(stderr, "mega feed: %s: cannot read\n", path), -1;
    char ln[2048];
    int cap = 0;
    while (fgets(ln, sizeof ln, f)) {
        if (ln[0] == '#' || ln[0] == '\n') continue;
        src_t s = {0};
        char zyx[96];
        long long ch, zmax, z0, z1;
        int fine, Lf;
        if (sscanf(ln, "%127s %47s %31s %lf %d %lf %511s %95s %lld %lld %lld %lld %d %d", s.name, s.scroll, s.scan, &s.um, &s.L,
                   &s.lum, s.url, zyx, &ch, &zmax, &z0, &z1, &fine, &Lf) != 14)
            return fprintf(stderr, "mega feed: %s: bad line: %s", path, ln), fclose(f), -1;
        /* (the p4h / harness rule covers Paris 4's physical region: its other scans are out wholly until registered to
           20260411134726, as distill and tools/sr4pairs.py; main 12-18) */
        if (p4hold() && !strcmp(s.scroll, "PHercParis4") && strcmp(s.scan, "20260411134726")) continue;
        long long a, b, c;
        if (sscanf(zyx, "%lld,%lld,%lld", &a, &b, &c) != 3) return fclose(f), -1;
        s.shp[0] = a, s.shp[1] = b, s.shp[2] = c, s.zmax = zmax, s.zex0 = z0, s.zex1 = z1, s.fine = fine, s.Lf = Lf;
        s.lum = s.um * (double)(1 << s.L), s.flum = s.um * (double)(1 << s.Lf);
        const double zall = fmin((double)s.shp[0], (double)s.zmax / (double)(1 << s.L));
        s.w = sqrt(fmax(zall, 0) * (double)s.shp[1] * (double)s.shp[2] * pow(s.lum / VS, 3));
        if (NS == cap) S = realloc(S, sizeof *S * (size_t)(cap = cap ? 2 * cap : 64));
        S[NS++] = s, WSUM += s.w;
    }
    fclose(f);
    return NS ? 0 : (fprintf(stderr, "mega feed: %s: no sources\n", path), -1);
}

/* ---- the bucket: chunks fetched into CACHE/<name>/<level>, read with nt_data ---- */
static int zmeta(const char *dir, int64_t shp[3], int64_t ch[3], char *sep)
{
    char p[1024];
    snprintf(p, sizeof p, "%s/.zarray", dir);
    FILE *f = fopen(p, "r");
    if (!f) return -1;
    char js[8192] = {0};
    fread(js, 1, sizeof js - 1, f), fclose(f);
    double v[8];
    if (jarr(js, "shape", v, 3) != 3) return -1;
    for (int i = 0; i < 3; i++) shp[i] = (int64_t)v[i];
    if (jarr(js, "chunks", v, 3) != 3) return -1;
    for (int i = 0; i < 3; i++) ch[i] = (int64_t)v[i];
    const char *d = strstr(js, "\"dimension_separator\"");
    *sep = d && strstr(d, "\"/\"") && strstr(d, "\"/\"") - d < 32 ? '/' : '.';
    return 0;
}

static void ldir(const src_t *s, int L, char *d, size_t n) { snprintf(d, n, "%s/%s/%d", CACHE, s->name, L); }

static int have_level(const src_t *s, int L)
{
    char d[1024], cmd[4096];
    ldir(s, L, d, sizeof d);
    char p[1100];
    snprintf(p, sizeof p, "%s/.zarray", d);
    if (!access(p, R_OK)) return 1;
    snprintf(cmd, sizeof cmd, "mkdir -p '%s' && curl -sf --retry 3 -o '%s.part' '%s/%d/.zarray' && mv '%s.part' '%s'", d, p, s->url, L, p, p);
    return system(cmd) == 0;
}

/* fetches the chunks covering box o + [0, n) (level-L voxels, clamped) into the cache; keep = 0: their names go to keys (removed
   after the read) */
static int64_t fetch(const src_t *s, int L, const int64_t o[3], const int64_t n[3], char ***keys, int *nk)
{
    char d[1024];
    ldir(s, L, d, sizeof d);
    int64_t shp[3], ch[3];
    char sep;
    if (zmeta(d, shp, ch, &sep)) return -1;
    int64_t c0[3], c1[3];
    for (int i = 0; i < 3; i++) {
        c0[i] = (o[i] < 0 ? 0 : o[i]) / ch[i];
        int64_t e = o[i] + n[i];
        e = e > shp[i] ? shp[i] : e;
        c1[i] = e <= 0 ? -1 : (e - 1) / ch[i];
    }
    char lp[1100];
    snprintf(lp, sizeof lp, "%s/keys-%lx.txt", d, (unsigned long)pthread_self());
    FILE *f = fopen(lp, "w");
    if (!f) return -1;
    int todo = 0;
    for (int64_t z = c0[0]; z <= c1[0]; z++)
        for (int64_t y = c0[1]; y <= c1[1]; y++)
            for (int64_t x = c0[2]; x <= c1[2]; x++) {
                char k[96], p[1200];
                snprintf(k, sizeof k, "%lld%c%lld%c%lld", (long long)z, sep, (long long)y, sep, (long long)x);
                if (keys) *keys = realloc(*keys, sizeof **keys * (size_t)(*nk + 1)), (*keys)[(*nk)++] = strdup(k);
                snprintf(p, sizeof p, "%s/%s", d, k);
                if (access(p, R_OK)) fprintf(f, "%s\n", k), todo++;
            }
    fclose(f);
    if (todo) {
        char cmd[4096];
        snprintf(cmd, sizeof cmd, "D='%s' U='%s/%d' xargs -P 16 -a '%s' -I{} sh -c 'k=\"$1\"; case \"$k\" in */*) mkdir -p \"$D/${k%%/*}\";; esac; "
                 "curl -sf --retry 3 -o \"$D/$k.part\" \"$U/$k\" && mv \"$D/$k.part\" \"$D/$k\" || rm -f \"$D/$k.part\"' _ {}", d, s->url, L, lp);
        if (system(cmd) != 0) { /* (missing chunks read as zeros) */ }
        for (int i = 0; keys && i < *nk; i++) {   /* the bytes fetched */
            char p[1200];
            struct stat st;
            snprintf(p, sizeof p, "%s/%s", d, (*keys)[i]);
            if (!stat(p, &st)) bytes_fetched += st.st_size;
        }
    }
    unlink(lp);
    return todo;
}

static void unfetch(const src_t *s, int L, char **keys, int nk)
{
    char d[1024];
    ldir(s, L, d, sizeof d);
    for (int i = 0; i < nk; i++) {
        char p[1200];
        snprintf(p, sizeof p, "%s/%s", d, keys[i]);
        unlink(p), free(keys[i]);
    }
    free(keys);
}

static int readbox(const src_t *s, int L, const int64_t o[3], int64_t n, uint8_t *dst)
{
    char d[1024];
    ldir(s, L, d, sizeof d);
    nt_arr *a = nt_arr_open(d);
    if (!a) return fprintf(stderr, "mega feed: %s: %s\n", d, nt_data_error()), -1;
    nt_arr_cache(a, 0);
    const int r = nt_arr_read(a, (int64_t[]){o[0], o[1], o[2], n, n, n}, NT_D_U8, dst);
    if (r) fprintf(stderr, "mega feed: %s: %s\n", d, nt_data_error());
    nt_arr_close(a);
    return r;
}

static void logbox(const src_t *s, const double lo_um[3], double ext_um)
{
    if (!logf_) return;
    long long a[3], b[3];
    for (int i = 0; i < 3; i++) a[i] = (long long)floor(lo_um[i] / s->um), b[i] = (long long)ceil((lo_um[i] + ext_um) / s->um);
    pthread_mutex_lock(&logmu);
    fprintf(logf_, "%s %s %lld %lld %lld %lld %lld %lld\n", s->scroll, s->scan, a[0], a[1], a[2], b[0], b[1], b[2]);
    fflush(logf_);
    pthread_mutex_unlock(&logmu);
}

/* ---- blocks ---- */
static blk_t *new_block(uint64_t *rng)
{
    for (int tries = 0; tries < 400 && !stop; tries++) {
        double t = ur(rng) * WSUM;
        int si = 0;
        while (si < NS - 1 && t >= S[si].w) t -= S[si].w, si++;
        src_t *s = &S[si];
        /* the coarse level for papyrus (kept in the cache): up to 3 levels above L */
        if (!s->Lo) {
            int Lo = s->L + 3;
            while (Lo > s->L && !have_level(s, Lo)) Lo--;
            if (!have_level(s, s->L)) { s->w = 0; continue; }
            if (s->fine && !have_level(s, s->Lf)) s->fine = 0;
            s->Lo = Lo ? Lo : -1;
        }
        const int Lo = s->Lo < 0 ? 0 : s->Lo, dl = Lo - s->L;
        const double zlim = fmin((double)s->shp[0], (double)s->zmax / (double)(1 << s->L)) - BLK;   /* level-L z of the block's start */
        if (zlim < 0 || s->shp[1] < BLK || s->shp[2] < BLK) { s->w = 0; continue; }
        int64_t o[3] = {(int64_t)(ur(rng) * zlim), (int64_t)(ur(rng) * (double)(s->shp[1] - BLK)), (int64_t)(ur(rng) * (double)(s->shp[2] - BLK))};
        const int64_t z0l0 = o[0] << s->L, z1l0 = (o[0] + BLK) << s->L;
        if (z1l0 > s->zmax || (p4hold() && s->zex1 > s->zex0 && z1l0 > s->zex0 && z0l0 < s->zex1)) continue;
        /* (and p4h's z, 64512-65024 of that scan, +-512: sslsources' zex is the harness band only) */
        if (p4hold() && !strcmp(s->scroll, "PHercParis4") && z1l0 > 64512 - 512 && z0l0 < 65024 + 512) continue;
        /* papyrus: the footprint at level Lo at least half nonzero */
        const int64_t fo[3] = {o[0] >> dl, o[1] >> dl, o[2] >> dl}, fn = BLK >> dl, fnn[3] = {fn, fn, fn};
        if (fetch(s, Lo, fo, fnn, nullptr, nullptr) < 0) continue;
        uint8_t *fp = malloc((size_t)(fn * fn * fn));
        if (readbox(s, Lo, fo, fn, fp)) { free(fp); continue; }
        int64_t nz = 0;
        for (int64_t i = 0; i < fn * fn * fn; i++) nz += fp[i] != 0;
        free(fp);
        if ((double)nz < 0.5 * (double)(fn * fn * fn)) { rejected++; continue; }
        /* the block */
        blk_t *b = calloc(1, sizeof *b);
        b->s = si, b->v = malloc((size_t)BLK * BLK * BLK);
        char **keys = nullptr;
        int nk = 0;
        const int64_t nn[3] = {BLK, BLK, BLK};
        if (fetch(s, s->L, o, nn, &keys, &nk) < 0 || readbox(s, s->L, o, BLK, b->v)) { unfetch(s, s->L, keys, nk); free(b->v), free(b); continue; }
        unfetch(s, s->L, keys, nk);
        for (int i = 0; i < 3; i++) b->o_um[i] = (double)o[i] * s->lum;
        logbox(s, b->o_um, BLK * s->lum);
        int64_t bnz = 0;
        for (int64_t i = 0; i < (int64_t)BLK * BLK * BLK; i += 7) bnz += b->v[i] != 0;
        if ((double)bnz < 0.3 * (double)((int64_t)BLK * BLK * BLK / 7)) { rejected++; free(b->v), free(b); continue; }
        /* the up-res window (a fine source, P_UP): somewhere whose global-1 placements stay in the block; the fine box covers its
           places for global-1 jitter of +-JIT voxels */
        const double gext = G * VS, bext = BLK * s->lum;
        if (s->fine && ur(rng) < PUP && bext >= gext + 2 * JIT * VS) {
            for (int i = 0; i < 3; i++)
                b->win_um[i] = b->o_um[i] + JIT * VS + UPO * VS + ur(rng) * (bext - gext - 2 * JIT * VS);
            const double lo = -JIT * VS, ext = FS * VS + 2 * JIT * VS;
            int64_t fo2[3];
            for (int i = 0; i < 3; i++) fo2[i] = (int64_t)floor((b->win_um[i] + lo) / s->flum) - 1;
            b->fn = (int64_t)ceil(ext / s->flum) + 3;
            const int64_t fn3[3] = {b->fn, b->fn, b->fn};
            char **fk = nullptr;
            int nfk = 0;
            b->f = malloc((size_t)(b->fn * b->fn * b->fn));
            if (fetch(s, s->Lf, fo2, fn3, &fk, &nfk) < 0 || readbox(s, s->Lf, fo2, b->fn, b->f)) free(b->f), b->f = nullptr;
            else {
                for (int i = 0; i < 3; i++) b->fo_um[i] = (double)fo2[i] * s->flum;
                logbox(s, b->fo_um, (double)b->fn * s->flum);
            }
            unfetch(s, s->Lf, fk, nfk);
        }
        atomic_store(&b->refs, 1);
        blocks_done++;
        return b;
    }
    return nullptr;
}

static void put(blk_t *b)
{
    if (b && atomic_fetch_sub(&b->refs, 1) == 1) free(b->v), free(b->f), free(b);
}

static void *fetcher(void *arg)
{
    uint64_t rng = SEED * 0x2545F4914F6CDD1Dull + (uint64_t)(intptr_t)arg * 0x9E3779B97F4A7C15ull + 1;
    while (!stop) {
        int slot = -1;
        pthread_mutex_lock(&mu);
        for (int i = 0; i < P && slot < 0; i++)
            if (!pool[i]) slot = i;
        for (int i = 0; i < P && slot < 0; i++)
            if (atomic_load(&pool[i]->uses) >= R) slot = i;
        if (slot >= 0 && pool[slot]) atomic_store(&pool[slot]->uses, -1000000);   /* (claimed: nobody else replaces it) */
        pthread_mutex_unlock(&mu);
        if (slot < 0) { usleep(50000); continue; }
        blk_t *b = new_block(&rng);
        if (!b) { usleep(200000); continue; }
        pthread_mutex_lock(&mu);
        blk_t *old = pool[slot];
        pool[slot] = b;
        if (!old) filled++;
        pthread_mutex_unlock(&mu);
        put(old);
    }
    return nullptr;
}

/* ---- samples ---- */
/* trilinear: n^3 at VS-voxel spacing `sp` um from corner c_um, out of a cube of m^3 voxels of `vum` um whose voxel 0 corner is v_um */
static void resample(const uint8_t *v, int64_t m, double vum, const double v_um[3], const double c_um[3], double sp, int64_t n, float *out)
{
    int64_t *i0[3];
    float *w[3];
    for (int a = 0; a < 3; a++) {
        i0[a] = malloc(sizeof **i0 * (size_t)n), w[a] = malloc(sizeof **w * (size_t)n);
        for (int64_t i = 0; i < n; i++) {
            double p = (c_um[a] + ((double)i + 0.5) * sp - v_um[a]) / vum - 0.5;
            p = p < 0 ? 0 : p > (double)(m - 1) ? (double)(m - 1) : p;
            int64_t k = (int64_t)p;
            if (k > m - 2) k = m - 2;
            i0[a][i] = k, w[a][i] = (float)(p - (double)k);
        }
    }
    for (int64_t z = 0; z < n; z++)
        for (int64_t y = 0; y < n; y++) {
            const uint8_t *r00 = v + (i0[0][z] * m + i0[1][y]) * m, *r01 = r00 + m, *r10 = r00 + m * m, *r11 = r10 + m;
            const float wz = w[0][z], wy = w[1][y];
            float *o = out + (z * n + y) * n;
            for (int64_t x = 0; x < n; x++) {
                const int64_t k = i0[2][x];
                const float wx = w[2][x];
                const float a = r00[k] + wx * (float)(r00[k + 1] - r00[k]), b = r01[k] + wx * (float)(r01[k + 1] - r01[k]);
                const float c = r10[k] + wx * (float)(r10[k + 1] - r10[k]), d = r11[k] + wx * (float)(r11[k + 1] - r11[k]);
                const float e = a + wy * (b - a), f = c + wy * (d - c);
                o[x] = e + wz * (f - e);
            }
        }
    for (int a = 0; a < 3; a++) free(i0[a]), free(w[a]);
}

static void blur1(float *v, int64_t n, int axis, double sig, float *tmp)
{
    if (sig <= 0.05) return;
    const int r = (int)ceil(3 * sig);
    float k[32];
    double s = 0;
    for (int i = -r; i <= r; i++) s += exp(-0.5 * i * i / (sig * sig));
    for (int i = -r; i <= r; i++) k[i + r] = (float)(exp(-0.5 * i * i / (sig * sig)) / s);
    const int64_t st = axis == 0 ? n * n : axis == 1 ? n : 1;
    for (int64_t a = 0; a < n; a++)
        for (int64_t b = 0; b < n; b++) {
            const int64_t o = axis == 0 ? a * n + b : axis == 1 ? a * n * n + b : (a * n + b) * n;
            for (int64_t i = 0; i < n; i++) tmp[i] = v[o + i * st];
            for (int64_t i = 0; i < n; i++) {
                float acc = 0;
                for (int j = -r; j <= r; j++) {
                    int64_t q = i + j;
                    q = q < 0 ? 0 : q >= n ? n - 1 : q;
                    acc += k[j + r] * tmp[q];
                }
                v[o + i * st] = acc;
            }
        }
}

/* M1 on a float cube (9.362 um voxels): the gaussian, then noise at the level the intensity gives; to u8 (0 stays 0: the mask) */
static void to_u8(float *v, int64_t n, int deg, uint64_t *rng, uint8_t *out, float *tmp)
{
    const int64_t n3 = n * n * n;
    if (deg) {
        uint8_t *msk = malloc((size_t)n3);
        for (int64_t i = 0; i < n3; i++) msk[i] = v[i] > 0.5f;
        blur1(v, n, 0, sig_z, tmp), blur1(v, n, 1, sig_xy, tmp), blur1(v, n, 2, sig_xy, tmp);
        const int64_t oz = (int64_t)(xs(rng) % NOISE), oy = (int64_t)(xs(rng) % NOISE), ox = (int64_t)(xs(rng) % NOISE);
        for (int64_t z = 0; z < n; z++)
            for (int64_t y = 0; y < n; y++)
                for (int64_t x = 0; x < n; x++) {
                    const int64_t i = (z * n + y) * n + x;
                    if (!msk[i]) { out[i] = 0; continue; }
                    double l = v[i] / level_bin;
                    const int li = l <= 0 ? 0 : l >= nsd - 1 ? nsd - 1 : (int)l;
                    const double lw = l <= 0 || l >= nsd - 1 ? 0 : l - li, sd = sd_lv[li] * (1 - lw) + (li + 1 < nsd ? sd_lv[li + 1] : sd_lv[li]) * lw;
                    const float nv = noise_tile[(((z + oz) % NOISE) * NOISE + (y + oy) % NOISE) * NOISE + (x + ox) % NOISE];
                    const double q = v[i] + nv * sd;
                    out[i] = (uint8_t)(q < 1 ? 1 : q > 255 ? 255 : lrint(q));
                }
        free(msk);
        return;
    }
    for (int64_t i = 0; i < n3; i++) out[i] = (uint8_t)(v[i] < 0 ? 0 : v[i] > 255 ? 255 : lrintf(v[i]));
}

/* flips, an axis permutation and a gamma of a u8 cube (in place through tmp) */
static void aug(uint8_t *v, int64_t n, uint64_t *rng, uint8_t *tmp)
{
    int fl[3], pm[3] = {0, 1, 2};
    for (int i = 0; i < 3; i++) fl[i] = (int)(xs(rng) & 1);
    for (int i = 2; i > 0; i--) {
        const int j = (int)(xs(rng) % (uint64_t)(i + 1)), t = pm[i];
        pm[i] = pm[j], pm[j] = t;
    }
    const double g = exp(-0.3 + 0.6 * ur(rng));
    uint8_t lut[256];
    for (int i = 0; i < 256; i++) lut[i] = (uint8_t)(i ? fmin(255, 255 * pow(i / 255.0, g) + 0.5) : 0);
    memcpy(tmp, v, (size_t)(n * n * n));
    const int64_t st[3] = {n * n, n, 1};
    for (int64_t a = 0; a < n; a++)
        for (int64_t b = 0; b < n; b++)
            for (int64_t c = 0; c < n; c++) {
                const int64_t idx[3] = {a, b, c};
                int64_t src = 0;
                for (int k = 0; k < 3; k++) {   /* output axis k reads input axis pm[k] */
                    const int64_t q = fl[k] ? n - 1 - idx[k] : idx[k];
                    src += q * st[pm[k]];
                }
                v[(a * n + b) * n + c] = lut[tmp[src]];
            }
}

static void stats(const uint8_t *v, int64_t n, float o[4])
{
    int64_t h[256] = {0}, d[256] = {0};
    for (int64_t i = 0; i < n; i++) h[v[i]]++;
    double q[3] = {0.01, 0.99, 0.5};
    int qi[3];
    for (int k = 0; k < 3; k++) {
        int64_t c = 0, t = (int64_t)(q[k] * (double)n);
        int i = 0;
        for (; i < 255 && c + h[i] <= t; i++) c += h[i];
        qi[k] = i;
    }
    for (int i = 0; i < 256; i++) d[abs(i - qi[2])] += h[i];
    int64_t c = 0;
    int m = 0;
    for (; m < 255 && c + d[m] <= n / 2; m++) c += d[m];
    o[0] = (float)qi[0], o[1] = (float)qi[1], o[2] = (float)qi[2], o[3] = (float)m;
}

static void blockmask(uint8_t *m, uint64_t *rng)
{
    const int n = G / PT;
    memset(m, 0, NTOK);
    const double target = (0.3 + 0.2 * ur(rng)) * NTOK;
    int64_t on = 0;
    while ((double)on < target) {
        int s[3], o[3];
        for (int i = 0; i < 3; i++) s[i] = 2 + (int)(xs(rng) % 5), o[i] = (int)(xs(rng) % (uint64_t)(n - s[i] + 1));
        for (int z = o[0]; z < o[0] + s[0]; z++)
            for (int y = o[1]; y < o[1] + s[1]; y++)
                for (int x = o[2]; x < o[2] + s[2]; x++) on += !m[(z * n + y) * n + x], m[(z * n + y) * n + x] = 1;
    }
}

/* the file's layout (sslbatches.py's) */
static const char *AN[8] = {"globals", "stats", "locals", "masks", "xres", "upoff", "uptgt", "upw"};
static int64_t AOFF[8], ABYTES;
static void layout(void)
{
    const int64_t per[8] = {2LL * G * G * G, 2 * 4 * 4, (int64_t)NLOC * LC * LC * LC, 2LL * NTOK, 1, 3 * 4, (int64_t)US * US * US, 4};
    int64_t off = 0;
    for (int i = 0; i < 8; i++) AOFF[i] = off, off += per[i] * B;
    ABYTES = off;
}
static int write_layout(const char *sources)
{
    char p[1024], q[1100];   /* (written to a temporary name, then renamed: a reader never sees part of it - megadv train read a
                                 half-written one on a fresh instance and exited 2, "does not match this run") */
    snprintf(p, sizeof p, "%s/layout.json", OUT);
    snprintf(q, sizeof q, "%s.tmp", p);
    FILE *f = fopen(q, "w");
    if (!f) return -1;
    const char *dt[8] = {"uint8", "float32", "uint8", "uint8", "uint8", "int32", "uint8", "float32"};
    char sh[8][96];
    snprintf(sh[0], 96, "[%d, 2, %d, %d, %d]", B, G, G, G), snprintf(sh[1], 96, "[%d, 2, 4]", B);
    snprintf(sh[2], 96, "[%d, %d, %d, %d, %d]", B, NLOC, LC, LC, LC), snprintf(sh[3], 96, "[%d, 2, %d]", B, NTOK);
    snprintf(sh[4], 96, "[%d]", B), snprintf(sh[5], 96, "[%d, 3]", B), snprintf(sh[6], 96, "[%d, %d]", B, US * US * US), snprintf(sh[7], 96, "[%d]", B);
    fprintf(f, "{\n \"B\": %d,\n \"feed\": \"mega feed\",\n \"sources\": \"%s\",\n \"seed\": %llu,\n \"arrays\": [\n", B, sources, (unsigned long long)SEED);
    for (int i = 0; i < 8; i++)
        fprintf(f, "  {\"name\": \"%s\", \"dtype\": \"%s\", \"shape\": %s, \"offset\": %lld}%s\n", AN[i], dt[i], sh[i], (long long)AOFF[i], i < 7 ? "," : "");
    fprintf(f, " ],\n \"bytes\": %lld\n}\n", (long long)ABYTES);
    if (fclose(f)) return -1;
    return rename(q, p);
}

static blk_t *take(uint64_t *rng)
{
    for (;;) {
        pthread_mutex_lock(&mu);
        blk_t *b = nullptr;
        for (int t = 0; t < 8 * P && !b; t++) {
            blk_t *c = pool[xs(rng) % (uint64_t)P];
            if (c && atomic_load(&c->uses) >= 0 && atomic_load(&c->uses) < R) b = c;
        }
        if (!b)
            for (int i = 0; i < P && !b; i++)
                if (pool[i] && atomic_load(&pool[i]->uses) >= 0) b = pool[i];
        if (b) atomic_fetch_add(&b->refs, 1), atomic_fetch_add(&b->uses, 1);
        pthread_mutex_unlock(&mu);
        if (b || stop) return b;
        usleep(20000);
    }
}

static int64_t count_files(void)
{
    DIR *d = opendir(OUT);
    if (!d) return 0;
    int64_t n = 0;
    for (struct dirent *e; (e = readdir(d));) {
        const size_t l = strlen(e->d_name);
        n += l > 8 && !strcmp(e->d_name + l - 8, ".bin.zst");
    }
    closedir(d);
    return n;
}

static int upcheck(const uint8_t *ut, const uint8_t *g);
static void *worker(void *arg)
{
    uint64_t rng = SEED * 0xD1B54A32D192ED03ull + (uint64_t)(intptr_t)arg * 0x9E3779B97F4A7C15ull + 3;
    uint8_t *buf = malloc((size_t)ABYTES), *tmp8 = malloc((size_t)G * G * G);
    float *fv = malloc(sizeof *fv * (size_t)US * US * US), *tmpf = malloc(sizeof *tmpf * 1024);
    const size_t cap = ZSTD_compressBound((size_t)ABYTES);
    uint8_t *z = malloc(cap);
    ZSTD_CCtx *cc = ZSTD_createCCtx();
    ZSTD_CCtx_setParameter(cc, ZSTD_c_compressionLevel, 1);
    struct { const src_t *s; long long v[3]; float upw, st[4], fr[3]; } *sl = calloc((size_t)B, sizeof *sl);   /* (each sample's source, for the log) */
    while (!stop && (!NFILES || claimed++ < NFILES)) {
        while (!stop && count_files() >= Q) usleep(100000);
        if (stop) break;
        memset(buf, 0, (size_t)ABYTES);
        int ztries = 0;
        for (int b = 0; b < B && !stop; b++) {
            blk_t *k = take(&rng);
            if (!k) break;
            const src_t *s = &S[k->s];
            const int deg = s->L > 0 && noise_tile;
            const double bext = BLK * s->lum, gext = G * VS;
            double g1[3], g2[3];
            for (int i = 0; i < 3; i++) {
                if (k->f) g1[i] = k->win_um[i] - UPO * VS + (ur(&rng) * 2 - 1) * JIT * VS;
                else g1[i] = k->o_um[i] + ur(&rng) * (bext - gext);
                g1[i] = fmin(fmax(g1[i], k->o_um[i]), k->o_um[i] + bext - gext);
                g2[i] = fmin(fmax(g1[i] + (ur(&rng) * 64 - 32) * VS, k->o_um[i]), k->o_um[i] + bext - gext);
            }
            uint8_t *gl = buf + AOFF[0] + (int64_t)b * 2 * G * G * G;
            resample(k->v, BLK, s->lum, k->o_um, g1, VS, G, fv), to_u8(fv, G, deg, &rng, gl, tmpf);
            resample(k->v, BLK, s->lum, k->o_um, g2, VS, G, fv), to_u8(fv, G, deg, &rng, gl + (int64_t)G * G * G, tmpf);
            aug(gl + (int64_t)G * G * G, G, &rng, tmp8);
            float st[8];
            {   /* a view mostly outside the scan (zero) is redrawn: its median and MAD are 0, the normalisation degenerates and megadv's
                   rec loss jumps 10-30x (job 526: all 22 micro-batches with rec > 3 had zero 0.49-0.83, 21 of them MAD 0; the
                   worst rec at zero <= 0.46 was 1.6, the median 0.85) */
                const int64_t nv = (int64_t)G * G * G;
                int64_t z1 = 0, z2 = 0;
                for (int64_t i = 0; i < nv; i++) z1 += !gl[i], z2 += !gl[nv + i];
                if (ZEROMAX < 1 && (z1 > ZEROMAX * (double)nv || z2 > ZEROMAX * (double)nv) && ztries++ < 64) { zskipped++, put(k), b--; continue; }
            }
            stats(gl, (int64_t)G * G * G, st), stats(gl + (int64_t)G * G * G, (int64_t)G * G * G, st + 4);
            memcpy(buf + AOFF[1] + (int64_t)b * 32, st, 32);
            for (int l = 0; l < NLOC; l++) {
                uint8_t *lo = buf + AOFF[2] + ((int64_t)b * NLOC + l) * LC * LC * LC;
                int64_t o[3];
                for (int i = 0; i < 3; i++) o[i] = (int64_t)(xs(&rng) % (uint64_t)(G - LC + 1));
                for (int64_t zz = 0; zz < LC; zz++)
                    for (int64_t yy = 0; yy < LC; yy++)
                        memcpy(lo + (zz * LC + yy) * LC, gl + ((zz + o[0]) * G + yy + o[1]) * G + o[2], LC);
                aug(lo, LC, &rng, tmp8);
            }
            blockmask(buf + AOFF[3] + (int64_t)b * 2 * NTOK, &rng), blockmask(buf + AOFF[3] + (int64_t)b * 2 * NTOK + NTOK, &rng);
            const int32_t uo[3] = {UPO, UPO, UPO};
            memcpy(buf + AOFF[5] + (int64_t)b * 12, uo, 12);
            float upw = 0;
            if (k->f) {   /* the window's place in global 1 (VS voxels from g1, as megadv's crop) and its fine CT on the x4 grid */
                double w[3];
                for (int i = 0; i < 3; i++) w[i] = g1[i] + UPO * VS;
                resample(k->f, k->fn, s->flum, k->fo_um, w, VS / UF, US, fv);
                uint8_t *ut = buf + AOFF[6] + (int64_t)b * US * US * US;
                to_u8(fv, US, 0, &rng, ut, tmpf);
                upw = upcheck(ut, gl) ? 1.0f : 0.0f;
                if (!upw) memset(ut, 0, (size_t)US * US * US), upskipped++;
                logbox(s, w, FS * VS);
            }
            memcpy(buf + AOFF[7] + (int64_t)b * 4, &upw, 4);
            sl[b].s = s, sl[b].upw = upw, memcpy(sl[b].st, st, 16);
            {   /* (global 1's content, for the log: zero (outside the scan), saturated, and dark - below p1 + 15% of p1..p99 - fractions) */
                const int64_t nv = (int64_t)G * G * G;
                const float dk = st[0] + 0.15f * (st[1] - st[0]);
                int64_t z0 = 0, sat = 0, dark = 0;
                for (int64_t i = 0; i < nv; i++) z0 += !gl[i], sat += gl[i] == 255, dark += gl[i] < dk;
                sl[b].fr[0] = (float)z0 / (float)nv, sl[b].fr[1] = (float)sat / (float)nv, sl[b].fr[2] = (float)dark / (float)nv;
            }
            for (int i = 0; i < 3; i++) sl[b].v[i] = (long long)floor(g1[i] / s->um);
            logbox(s, g1, gext), logbox(s, g2, gext);
            put(k);
        }
        if (stop) break;
        const size_t zn = ZSTD_compress2(cc, z, cap, buf, (size_t)ABYTES);
        if (ZSTD_isError(zn)) { fprintf(stderr, "mega feed: zstd: %s\n", ZSTD_getErrorName(zn)); stop = 1; break; }
        const long long sq = seqn++;
        char tp[1024], fp[1024];
        snprintf(tp, sizeof tp, "%s/.s%08lld.tmp", OUT, sq), snprintf(fp, sizeof fp, "%s/s%08lld.k%d.bin.zst", OUT, sq, K);
        FILE *f = fopen(tp, "wb");
        if (!f || fwrite(z, 1, zn, f) != zn || fclose(f)) { fprintf(stderr, "mega feed: %s: write failed\n", tp); stop = 1; break; }
        rename(tp, fp);
        files_done++;
        if (logf_) {   /* "sample N b: scroll scan z y x upw" (global 1's corner in the scan's voxels): a loss spike traced to its sample */
            pthread_mutex_lock(&logmu);
            for (int b = 0; b < B; b++)
                if (sl[b].s) fprintf(logf_, "sample %lld %d: %s %s %lld %lld %lld %.0f p1 %.0f p99 %.0f med %.0f mad %.0f zero %.3f sat %.3f dark %.3f\n", sq, b,
                                        sl[b].s->scroll, sl[b].s->scan, sl[b].v[0], sl[b].v[1], sl[b].v[2], sl[b].upw, sl[b].st[0], sl[b].st[1], sl[b].st[2],
                                        sl[b].st[3], sl[b].fr[0], sl[b].fr[1], sl[b].fr[2]);
            fflush(logf_);
            pthread_mutex_unlock(&logmu);
        }
        memset(sl, 0, sizeof *sl * (size_t)B);
    }
    ZSTD_freeCCtx(cc);
    free(buf), free(tmp8), free(fv), free(tmpf), free(z), free(sl);
    return nullptr;
}

/* the up-res target must agree with global 1's window (its 4^3 means against the window's voxels): a target that is mostly
   missing (chunks absent, outside the scan) or of another scale is dropped (upw 0) rather than trained on */
static int upcheck(const uint8_t *ut, const uint8_t *g)
{
    double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    int64_t nz = 0, gnz = 0, n = 0;
    for (int64_t z = 0; z < FS; z++)
        for (int64_t y = 0; y < FS; y++)
            for (int64_t x = 0; x < FS; x++) {
                double m = 0;
                for (int a = 0; a < UF; a++)
                    for (int b = 0; b < UF; b++)
                        for (int c = 0; c < UF; c++) m += ut[((z * UF + a) * US + y * UF + b) * US + x * UF + c];
                m /= UF * UF * UF;
                const double v = g[((z + UPO) * G + y + UPO) * G + x + UPO];
                nz += m > 0.5, gnz += v > 0, n++;
                sa += m, sb += v, saa += m * m, sbb += v * v, sab += m * v;
            }
    if ((double)nz < 0.9 * (double)gnz) return 0;
    const double cov = sab / (double)n - sa * sb / ((double)n * (double)n), va = saa / (double)n - sa * sa / ((double)n * (double)n),
                 vb = sbb / (double)n - sb * sb / ((double)n * (double)n);
    const double r = va > 1e-6 && vb > 1e-6 ? cov / sqrt(va * vb) : 0, ratio = sb > 0 ? sa / sb : 0;
    return r >= 0.6 && ratio > 0.6 && ratio < 1.6;
}

static void onterm(int s) { (void)s; stop = 1; }

int cmd_feed(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: mega feed SOURCES.tsv OUTDIR [--b B] [--k K] [--queue Q] [--pool P] [--reuse R] [--threads W] [--fetch F] [--n N]\n"
                        "                 [--seed S] [--cache DIR] [--log BOXES.log] [--deg MODEL.json] [--up P_UP]\n");
        return 2;
    }
    const char *deg = nullptr;
    OUT = argv[3];
    for (int i = 4; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!strcmp(a, "--b")) B = atoi(v);
        else if (!strcmp(a, "--k")) K = atoi(v);
        else if (!strcmp(a, "--queue")) Q = atoi(v);
        else if (!strcmp(a, "--pool")) P = atoi(v);
        else if (!strcmp(a, "--reuse")) R = atoi(v);
        else if (!strcmp(a, "--threads")) W = atoi(v);
        else if (!strcmp(a, "--fetch")) F = atoi(v);
        else if (!strcmp(a, "--n")) NFILES = atoll(v);
        else if (!strcmp(a, "--seed")) SEED = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--cache")) CACHE = v;
        else if (!strcmp(a, "--log")) LOG = v;
        else if (!strcmp(a, "--deg")) deg = v;
        else if (!strcmp(a, "--up")) PUP = atof(v);
        else if (!strcmp(a, "--maxzero")) ZEROMAX = atof(v);
        else return fprintf(stderr, "mega feed: unknown option %s\n", a), 2;
    }
    if (B < 1 || K < 1 || Q < 1 || P < 1 || R < 1 || W < 1 || F < 1) return fprintf(stderr, "mega feed: bad sizes\n"), 2;
    if (load_sources(argv[2]) || (deg && load_deg(deg))) return 1;
    mkdir(OUT, 0775);
    char cmd[2048];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", CACHE);
    if (system(cmd)) return 1;
    if (LOG && !(logf_ = fopen(LOG, "a"))) return fprintf(stderr, "mega feed: %s: cannot append\n", LOG), 1;
    layout();
    if (write_layout(argv[2])) return fprintf(stderr, "mega feed: %s/layout.json: cannot write\n", OUT), 1;
    {   /* names go on after the ones waiting */
        DIR *d = opendir(OUT);
        long long mx = -1;
        for (struct dirent *e; d && (e = readdir(d));) {
            long long q;
            if (sscanf(e->d_name, "s%lld.", &q) == 1 && q > mx) mx = q;
        }
        if (d) closedir(d);
        seqn = mx + 1;
    }
    signal(SIGTERM, onterm), signal(SIGINT, onterm);
    status_open("feed", nullptr);
    status_line("start", "\"cfg\": {\"sources\": \"%s\", \"n_sources\": %d, \"B\": %d, \"K\": %d, \"queue\": %d, \"pool\": %d, \"reuse\": %d, \"threads\": %d, "
                "\"fetch\": %d, \"deg\": \"%s\", \"up\": %g, \"file_mb\": %.1f}", argv[2], NS, B, K, Q, P, R, W, F, deg ? deg : "", PUP, (double)ABYTES / 1e6);
    pool = calloc((size_t)P, sizeof *pool);
    pthread_t ft[64], wt[64];
    if (F > 64) F = 64;
    if (W > 64) W = 64;
    for (int i = 0; i < F; i++) pthread_create(&ft[i], nullptr, fetcher, (void *)(intptr_t)i);
    const double t0 = now();
    while (!stop && filled < (P < 4 ? P : 4)) usleep(100000);
    fprintf(stderr, "mega feed: %d sources, pool %d / %d blocks after %.0f s; writing\n", NS, (int)filled, P, now() - t0);
    for (int i = 0; i < W; i++) pthread_create(&wt[i], nullptr, worker, (void *)(intptr_t)i);
    double tl = now();
    long long fl = 0;
    while (!stop && (!NFILES || files_done < NFILES)) {
        usleep(200000);
        if (now() - tl >= 60) {
            const long long fd = files_done;
            status_line("step", "\"step\": %lld, \"sps\": %.3f, \"blocks\": %lld, \"rejected\": %lld, \"fetched_gb\": %.3f, \"pool\": %d, \"waiting\": %lld, \"up_dropped\": %lld, \"zero_redrawn\": %lld",
                        fd, (double)(fd - fl) * B / (now() - tl), (long long)blocks_done, (long long)rejected, (double)bytes_fetched / 1e9, (int)filled,
                        (long long)count_files(), (long long)upskipped, (long long)zskipped);
            fl = fd, tl = now();
        }
    }
    stop = 1;
    for (int i = 0; i < W; i++) pthread_join(wt[i], nullptr);
    for (int i = 0; i < F; i++) pthread_join(ft[i], nullptr);
    for (int i = 0; i < P; i++) put(pool[i]);
    status_line("end", "\"step\": %lld, \"blocks\": %lld, \"rejected\": %lld, \"fetched_gb\": %.3f, \"msg\": \"%.0f s\"", (long long)files_done,
                (long long)blocks_done, (long long)rejected, (double)bytes_fetched / 1e9, now() - t0);
    fprintf(stderr, "mega feed: %lld files, %lld blocks (%lld rejected), %.2f GB fetched in %.0f s\n", (long long)files_done, (long long)blocks_done,
            (long long)rejected, (double)bytes_fetched / 1e9, now() - t0);
    if (logf_) fclose(logf_);
    return 0;
}

/* ---- M1's degradation for other commands (mega distill): the noise model of MODEL (data/degmodel-v1.json), the trilinear resample
   of a u8 cube, and the gaussian + noise to u8 of a float cube of 9.362 um voxels (tmp: n floats) ---- */
int feed_deg_init(const char *model, uint64_t seed) { SEED = seed; return load_deg(model); }
void feed_resample(const uint8_t *v, int64_t m, double vum, const double v_um[3], const double c_um[3], double sp, int64_t n, float *out)
{
    resample(v, m, vum, v_um, c_um, sp, n, out);
}
void feed_degrade(float *v, int64_t n, uint64_t *rng, uint8_t *out, float *tmp) { to_u8(v, n, 1, rng, out, tmp); }
/* feed_resample's values written as u8 (rounded, clamped) into out (n^3) and summed by 4^3 boxes into box (t^3 doubles, t = n / 4,
   zeroed here): distill's view a and the sum behind its view b without an n^3 float cube (4.3 GB at P1024: 8 workers' worth was
   most of the P1024 host OOMs, jobs 1312-1314, 12-19) */
void feed_resample_u8box(const uint8_t *v, int64_t m, double vum, const double v_um[3], const double c_um[3], double sp, int64_t n, uint8_t *out,
                         double *box)
{
    const int64_t t = n / 4;
    int64_t *i0[3];
    float *w[3];
    for (int a = 0; a < 3; a++) {
        i0[a] = malloc(sizeof **i0 * (size_t)n), w[a] = malloc(sizeof **w * (size_t)n);
        for (int64_t i = 0; i < n; i++) {
            double p = (c_um[a] + ((double)i + 0.5) * sp - v_um[a]) / vum - 0.5;
            p = p < 0 ? 0 : p > (double)(m - 1) ? (double)(m - 1) : p;
            int64_t k = (int64_t)p;
            if (k > m - 2) k = m - 2;
            i0[a][i] = k, w[a][i] = (float)(p - (double)k);
        }
    }
    memset(box, 0, sizeof *box * (size_t)(t * t * t));
    float *row = malloc(sizeof *row * (size_t)n);
    for (int64_t z = 0; z < n; z++)
        for (int64_t y = 0; y < n; y++) {
            const uint8_t *r00 = v + (i0[0][z] * m + i0[1][y]) * m, *r01 = r00 + m, *r10 = r00 + m * m, *r11 = r10 + m;
            const float wz = w[0][z], wy = w[1][y];
            uint8_t *o = out + (z * n + y) * n;
            for (int64_t x = 0; x < n; x++) {
                const int64_t k = i0[2][x];
                const float wx = w[2][x];
                const float a = r00[k] + wx * (float)(r00[k + 1] - r00[k]), b = r01[k] + wx * (float)(r01[k + 1] - r01[k]);
                const float c = r10[k] + wx * (float)(r10[k + 1] - r10[k]), d = r11[k] + wx * (float)(r11[k + 1] - r11[k]);
                const float e = a + wy * (b - a), f = c + wy * (d - c);
                const float q = e + wz * (f - e);
                row[x] = q, o[x] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : lrintf(q));
            }
            double *bx = box + ((z / 4) * t + y / 4) * t;
            for (int64_t x = 0; x < t; x++) bx[x] += row[4 * x] + row[4 * x + 1] + row[4 * x + 2] + row[4 * x + 3];   /* (float sum of 4, then double: the old order, bit-equal) */
        }
    free(row);
    for (int a = 0; a < 3; a++) free(i0[a]), free(w[a]);
}
