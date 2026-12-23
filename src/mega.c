/* mega: the 3D ink entry's command line.

   mega cmp CKPT IN.f32 REF.f32 S          the dino_guided net on an S^3 input against PyTorch's logits (ref/dino_guided_ref.py)
   mega box CKPT ZARR Z Y X N OUT.f32      ink logits over the N^3 box at (Z, Y, X) of a u8 zarr (level-0 voxels): 256^3 windows
            [--tile T] [--step F]          F of a tile apart (default 0.75), each normalised on its own (percentile_minmax, p1 / p99),
                                           blended with a gaussian (sigma T / 8), as villa's inference does
   mega bench CKPT --ct ZARR --target ZARR --box Z Y X N [--side S] [--batch B] [--steps K] [--warm W] [--val-every V] [--lr LR]
                                           the fixed training benchmark: the dino_guided net fine-tuned (AdamW) on random S^3 crops of
                                           the box, its target the TARGET zarr's u8 / 255 (e.g. a published prediction: distillation),
                                           soft BCE + dice; prints step ms and input Mvox/s over the steps after W, and every V steps the
                                           dice of p > 0.5 against the target on 4 fixed crops (seeded; same crops every run). With
                                           --infer it times inference instead (forward only, Mvox/s of input).
   mega pair ...                           a registered 9 um / 2.4 um training pair with teacher ink (src/pair.c)
   mega infer CKPT ZARR OUTDIR [--box ...]  the teacher's ink over a whole array (OUTDIR/ink.u8.zst): the validation harness
                                           (CKPT: a torch checkpoint, or mega ft's .nwc)
   mega infer2 CKPT SR4 ZARR OUTDIR [...]  mega2 (a distill / ft2 .nwc) on sr4 of 9 um cubes <= 2.5 mm, ink at 9 um as infer writes it (src/infer2.c)
   mega ft CKPT ITEMS.tsv OUTDIR [...]      M4: the net fine-tuned on soft 3D targets (fragment IR, labels), resumable (cmd_ft)
   CKPT: a ink_3d_dino_guided checkpoint (its "ema_model" weights). */
#include <dirent.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zstd.h>
#define MEGA_INFER_GRAPH 1   /* (bump when teacher_run's graph changes: data/prec-infer.set's site indices follow it) */
#ifndef NWC_SHA
#define NWC_SHA ""
#endif
#include "nt.h"
#include "nt_data.h"
#include "resenc.h"
#include "mega.h"
#include "sheets.h"
#include "aug/volume.h"
#include "aug2.h"
#include "volcomp.h"

double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static float *readf(const char *path, int64_t n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return fprintf(stderr, "mega: cannot open %s\n", path), nullptr;
    float *b = malloc(sizeof *b * (size_t)n);
    const size_t r = fread(b, sizeof *b, (size_t)n, f);
    fclose(f);
    if ((int64_t)r != n) return fprintf(stderr, "mega: %s: %zu of %lld floats\n", path, r, (long long)n), free(b), nullptr;
    return b;
}

static int cmd_cmp(int argc, char **argv)
{
    if (argc < 6) return fprintf(stderr, "usage: mega cmp CKPT IN.f32 REF.f32 S\n"), 2;
    const int64_t S = atoll(argv[5]), n = S * S * S;
    float *x = readf(argv[3], n), *ref = readf(argv[4], n), *y = malloc(sizeof *y * (size_t)n);
    if (!x || !ref) return 1;
    const double t0 = now();
    teacher_run(argv[2], x, S, y);
    double se = 0, sr = 0, mx = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = (double)y[i] - ref[i];
        se += d * d, sr += (double)ref[i] * ref[i], mx = fabs(d) > mx ? fabs(d) : mx;
    }
    printf("mega cmp: %lld^3, rel rms %.3e, max abs %.3e (ref rms %.3f), %.1f s\n", (long long)S, sqrt(se / sr), mx, sqrt(sr / (double)n), now() - t0);
    return 0;
}

/* the teacher's ink logits over the region o + [0, n) of a u8 zarr: T^3 windows `step` of a tile apart along each axis (the last at
   n - T; nnU-Net's sliding window), each normalised on its own (percentile_minmax, p1 / p99), blended with a gaussian (sigma T / 8),
   as villa's inference does; a window that is almost all zeros (outside the scan's mask) is skipped, and voxels no window covers get
   logit -20. out: n[0] n[1] n[2] floats. Returns the windows run, or -1. */
static int cmd_box(int argc, char **argv)
{
    if (argc < 9) return fprintf(stderr, "usage: mega box CKPT ZARR Z Y X N OUT.f32 [--tile T] [--step F]\n"), 2;
    const char *ckpt = argv[2], *out = argv[8];
    const int64_t o[3] = {atoll(argv[4]), atoll(argv[5]), atoll(argv[6])}, N = atoll(argv[7]), n[3] = {N, N, N};
    int64_t T = 256;
    double step = 0.75;   /* (0.5 vs 0.75 on the harness: same AUC within noise, ~3x fewer windows; mega 2026-12-14) */
    for (int i = 9; i < argc; i++) {
        if (!strcmp(argv[i], "--tile") && i + 1 < argc) T = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--step") && i + 1 < argc) step = atof(argv[++i]);
    }
    nt_arr *a = nt_arr_open(argv[3]);
    if (!a) return fprintf(stderr, "mega: %s: %s\n", argv[3], nt_data_error()), 1;
    const int64_t N3 = N * N * N;
    float *acc = malloc(sizeof *acc * (size_t)N3);
    const double t0 = now();
    const int64_t nw = teacher_region(ckpt, a, o, n, T, step, acc);
    if (nw < 0) return 1;
    FILE *f = fopen(out, "wb");
    if (!f || fwrite(acc, sizeof *acc, (size_t)N3, f) != (size_t)N3) return fprintf(stderr, "mega: cannot write %s\n", out), 1;
    fclose(f);
    const double tt = now() - t0;
    printf("mega box: %lld^3 at (%lld, %lld, %lld), %lld windows of %lld^3, %.1f s (%.2f s a window, %.2f Mvox/s of output; the first compiles)\n",
           (long long)N, (long long)o[0], (long long)o[1], (long long)o[2], (long long)nw, (long long)T, tt, tt / (double)nw, (double)N3 / 1e6 / tt);
    nt_arr_close(a);
    return 0;
}

typedef struct { const float *y; uint8_t *u; } sigjob;
static void sig_range(int64_t lo, int64_t hi, void *p)
{
    const sigjob *q = p;
    for (int64_t i = lo; i < hi; i++) q->u[i] = (uint8_t)lround(255 * (1 / (1 + exp(-(double)q->y[i]))));
}

/* the teacher's ink probability (x 255, u8, zstd) over a whole u8 array, or a box of it: for the validation harness */
/* mega wsmref CKPT DIR: the WSM net (resenc.c) on DIR/ct.u8 (S^3) against tools/wsmfullref.py's PyTorch outputs there (the
   villa model's forward): the standardised input, the normed patch tokens, the 192^3 decoder features, and WSM's heads
   (mega_wsm_heads: band logits, Q, phi_96, the pooled phasor's delta_96, phi_192); max |d| over max |ref| and the relative RMS of each */
static float *wr_read(const char *dir, const char *nm, int64_t n)
{
    char p[1100];
    snprintf(p, sizeof p, "%s/%s", dir, nm);
    FILE *f = fopen(p, "rb");
    if (!f) return nullptr;
    float *v = malloc(sizeof *v * (size_t)n);
    const size_t r = fread(v, sizeof *v, (size_t)n, f);
    fclose(f);
    if (r != (size_t)n) { free(v); return nullptr; }
    return v;
}
static int wr_cmp(const char *what, const float *a, const float *r, int64_t n)
{
    double md = 0, mr = 0, sd = 0, sr = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - r[i]);
        md = d > md ? d : md, mr = fabs(r[i]) > mr ? fabs(r[i]) : mr, sd += d * d, sr += (double)r[i] * r[i];
    }
    const double rel = sqrt(sd / (sr > 0 ? sr : 1));
    printf("  %-20s max |d| %.3e (max |ref| %.3e, max rel %.3e)  rel rms %.3e %s\n", what, md, mr, md / (mr > 0 ? mr : 1), rel, rel < 1e-3 ? "ok" : "FAIL");
    return rel < 1e-3 ? 0 : 1;
}
int cmd_afvref(int argc, char **argv);   /* afv.c */
int cmd_afv(int argc, char **argv);
static int cmd_wsmref(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: mega wsmref CKPT DIR [nonzero]\n"), 2;
    char p[1100];
    snprintf(p, sizeof p, "%s/ct.u8", argv[3]);
    FILE *f = fopen(p, "rb");
    if (!f) return fprintf(stderr, "mega wsmref: no %s\n", p), 1;
    fseek(f, 0, SEEK_END);
    const int64_t N = ftell(f), S = (int64_t)llround(cbrt((double)N)), g = S / 8, T = g * g * g;
    rewind(f);
    uint8_t *u = malloc((size_t)N);
    if (fread(u, 1, (size_t)N, f) != (size_t)N) return 1;
    fclose(f);
    setenv("MEGA_BASE", "wsm2", 1);
    mega_set_base(argv[2]);
    float *x = malloc(sizeof *x * (size_t)N), *tok = malloc(sizeof *tok * (size_t)(T * 480)), *feat = malloc(sizeof *feat * (size_t)(32 * N));
    float *band = malloc(sizeof *band * (size_t)N);
    float *fg0 = malloc(sizeof *fg0 * (size_t)N);
    uint8_t *f96 = malloc((size_t)(N / 8));
    wsm_tile_in(u, S, argc > 4 && !strcmp(argv[4], "nonzero") ? WSM_NONZERO : WSM_ZSCORE, x, fg0, f96);
    free(fg0), free(f96);
    nt_step_begin();
    nt h[RESENC_MAXH];
    resenc_forward(&RESENC_DINO_GUIDED, nt_input(NT_F32, 5, (int64_t[]){1, 1, S, S, S}, x), h);
    float *fgv = malloc(sizeof *fgv * (size_t)N), *Qv = malloc(sizeof *Qv * (size_t)(5 * N)), *p96 = malloc(sizeof *p96 * (size_t)(N / 8));
    float *d96 = malloc(sizeof *d96 * (size_t)(N / 8)), *phc = malloc(sizeof *phc * (size_t)N), csv[2];
    for (int64_t i = 0; i < N; i++) fgv[i] = u[i] > 0;
    nt bd, Q, ph96, dph, phic, cs;
    mega_wsm_heads(nt_input(NT_F32, 5, (int64_t[]){1, 1, S, S, S}, fgv), &bd, &Q, &ph96, &dph, &phic, &cs);
    if (nt_load_pt(argv[2], "teacher", nullptr) < 0 || nt_load_pt(argv[2], "decoder", nullptr) < 0) return 1;
    nt_out(nt_transpose(nt_reshape(WSM_TOK, 3, (int64_t[]){1, 480, T}), 1, 2), tok), nt_out(WSM_FEAT, feat), nt_out(bd, band);
    nt_out(Q, Qv), nt_out(ph96, p96), nt_out(dph, d96), nt_out(phic, phc), nt_out(cs, csv);
    nt_step_end();
    const float c = (float)(atan2(csv[1], csv[0]) / (2 * M_PI));
    for (int64_t i = 0; i < N; i++) phc[i] -= c;
    int bad = 0;
    float *r;
    if ((r = wr_read(argv[3], "x.f32", N))) bad |= wr_cmp("x (standardise)", x, r, N), free(r);
    if ((r = wr_read(argv[3], "x_norm_patchtokens.f32", T * 480))) bad |= wr_cmp("x_norm_patchtokens", tok, r, T * 480), free(r);
    if ((r = wr_read(argv[3], "dec_feat.f32", 32 * N))) bad |= wr_cmp("decoder feat 192^3", feat, r, 32 * N), free(r);
    if ((r = wr_read(argv[3], "band.f32", N))) bad |= wr_cmp("band logits", band, r, N), free(r);
    if ((r = wr_read(argv[3], "Q.f32", 5 * N))) bad |= wr_cmp("Q", Qv, r, 5 * N), free(r);
    if ((r = wr_read(argv[3], "phi_96.f32", N / 8))) bad |= wr_cmp("phi_96", p96, r, N / 8), free(r);
    if ((r = wr_read(argv[3], "phasor_delta_96.f32", N / 8))) bad |= wr_cmp("phasor delta_96", d96, r, N / 8), free(r);
    if ((r = wr_read(argv[3], "phi_192.f32", N))) bad |= wr_cmp("phi_192", phc, r, N), free(r);
    printf("  align c %.6f\n", c);
    printf("mega wsmref: %s\n", bad ? "FAIL" : "ok");
    return bad;
}
/* a WSM tile's net input from its CT u [S^3]: standardised on its own (vin: on u8 / 255 as villa's infer_volume.py feeds it, std under 1 there,
   so only the mean comes off; WSM_NONZERO: WSM v3's, on the u8 scale by the nonzero voxels alone, zeros left at 0), the mask fg, and fg96 (any nonzero voxel in the 2^3); 0: all zero, nothing made */
int wsm_tile_in(const uint8_t *u, int64_t S, int vin, float *x, float *fg, uint8_t *f96)
{
    const int64_t S3 = S * S * S, H = S / 2;
    int64_t nz = 0;
    for (int64_t i = 0; i < S3; i++) nz += u[i] != 0;
    if (!nz) return 0;
    for (int64_t i = 0; i < S3; i++) fg[i] = u[i] != 0;
    if (vin == WSM_NONZERO) {   /* vc_reader's Normalize("zscore", nonzero): the population's standard deviation */
        double m = 0, q = 0;
        for (int64_t i = 0; i < S3; i++) m += u[i], q += (double)u[i] * u[i];
        m /= (double)nz;
        const double sd = fmax(sqrt(fmax(q / (double)nz - m * m, 0)), 1e-6);
        float lut[256] = {0};
        for (int c = 1; c < 256; c++) lut[c] = (float)((c - m) / sd);
        for (int64_t i = 0; i < S3; i++) x[i] = lut[u[i]];
    } else if (vin) {   /* villa infer_volume.py's input: standardise(u / 255) = (v - mean) / max(std, 1) on the [0, 1] scale */
        double m = 0, q = 0;
        for (int64_t i = 0; i < S3; i++) m += u[i] / 255.0;
        m /= (double)S3;
        for (int64_t i = 0; i < S3; i++) q += (u[i] / 255.0 - m) * (u[i] / 255.0 - m);
        const double sd = fmax(sqrt(q / (double)(S3 - 1)), 1.0);
        float lut[256];
        for (int c = 0; c < 256; c++) lut[c] = (float)((c / 255.0 - m) / sd);
        for (int64_t i = 0; i < S3; i++) x[i] = lut[u[i]];
    } else wsm_norm(u, S3, x);
    for (int64_t a = 0; a < H; a++)
        for (int64_t b = 0; b < H; b++)
            for (int64_t cc = 0; cc < H; cc++) {
                int any = 0;
                for (int d = 0; d < 8 && !any; d++) any = u[((2 * a + (d >> 2)) * S + 2 * b + (d >> 1 & 1)) * S + 2 * cc + (d & 1)] != 0;
                f96[(a * H + b) * H + cc] = (uint8_t)any;
            }
    return 1;
}
/* one step of WSM v2 (mega_set_base done; the checkpoint loaded on the first) on it: the outputs wsm_tile_out takes, q96 (or null) Q's mean */
extern nt WSM_FINE;   /* resenc.c */
static nt_arr *WF_ARR;   /* mega wsm --fine: the CT at 4x a side, its box's corner and the tile's */
static int64_t WF_ORG[3], WF_O[3];
static const char *WF_CK;   /* --fine-ckpt: a wsmfine checkpoint in place of CKPT (every parameter) */
/* the 4x CT under a tile as WSM_FINE's channels, standardised by its own nonzero voxels as the tile is */
static nt wsm_fine_in(int64_t S)
{
    static uint8_t *u, *c;
    const int64_t F = 4 * S, N = F * F * F;
    if (!u) u = malloc((size_t)N), c = malloc((size_t)N);
    const int64_t cr[6] = {WF_ORG[0] + 4 * WF_O[0], WF_ORG[1] + 4 * WF_O[1], WF_ORG[2] + 4 * WF_O[2], F, F, F};
    if (!u || !c || nt_arr_read(WF_ARR, cr, NT_D_U8, u)) return fprintf(stderr, "mega wsm --fine: read: %s\n", nt_data_error()), nullptr;
    double m = 0, q = 0;
    int64_t nz = 0, h[256] = {0};
    for (int64_t i = 0; i < N; i++) h[u[i]]++;
    for (int v = 1; v < 256; v++) nz += h[v], m += (double)h[v] * v, q += (double)h[v] * v * v;
    m /= (double)(nz ? nz : 1);
    const float mu = (float)m, is = (float)(1 / fmax(sqrt(fmax(q / (double)(nz ? nz : 1) - m * m, 0)), 1e-6));
    for (int64_t z = 0; z < F; z++)
        for (int64_t y = 0; y < F; y++) {
            const uint8_t *r = u + (z * F + y) * F;
            const int64_t ch = (z & 3) * 16 + (y & 3) * 4, at = ((z >> 2) * S + (y >> 2)) * S;
            for (int64_t x = 0; x < F; x++) c[(ch + (x & 3)) * S * S * S + at + (x >> 2)] = r[x];
        }
    nt x = nt_input(NT_U8, 5, (int64_t[]){1, 64, S, S, S}, c);
    return nt_mul(nt_sub(x, nt_input(NT_F32, 0, nullptr, &mu)), nt_input(NT_F32, 0, nullptr, &is));
}
extern nt WSM_HINT;
const float *WSM_HINTF;   /* mega wsmc: the tile's hint [4][(S/2)^3], or null (resenc.c, WSM_HINT) */
void wsm_ckpt2(const char *f) { WF_CK = f; }
static int wsm_tile_go(const char *ckpt, int64_t S, const float *x, const float *fg, float *bp, float *p96, float *d96, float *q96, float cs[2], int wait)
{
    static int loaded;
    const int64_t H = S / 2;
    nt_step_begin();
    nt h[RESENC_MAXH];
    if (WF_ARR && !(WSM_FINE = wsm_fine_in(S))) return 1;
    WSM_HINT = WSM_HINTF ? nt_input(NT_F32, 5, (int64_t[]){1, 4, H, H, H}, WSM_HINTF) : nullptr;
    resenc_forward(&RESENC_DINO_GUIDED, nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, S, S, S}, x), h);
    nt fgt = nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, S, S, S}, fg), bd, Q, ph96, dph, phic, ct;
    mega_wsm_heads(fgt, &bd, &Q, &ph96, &dph, &phic, &ct);
    if (!loaded) {
        if (wsm_load_torch(ckpt)) return 1;
        if (WF_CK && nt_load(WF_CK)) return fprintf(stderr, "mega wsm: %s: cannot load\n", WF_CK), 1;
        loaded = 1;
    }
    const int k2[3] = {2, 2, 2};
    nt_out(nt_avg_pool(nt_sigmoid(bd), k2, k2, nullptr), bp), nt_out(ph96, p96), nt_out(dph, d96), nt_out(ct, cs);
    if (q96) {
        nt cnt = nt_avg_pool(fgt, k2, k2, nullptr);
        nt_out(nt_div(nt_avg_pool(nt_mul(Q, fgt), k2, k2, nullptr), nt_max(cnt, nt_full(NT_F32, 5, (int64_t[]){1, 1, H, H, H}, 1e-6))), q96);
    }
    if (wait) nt_step_end();
    else nt_step_end_async();
    return 0;
}
int wsm_tile_run(const char *ckpt, int64_t S, const float *x, const float *fg, float *bp, float *p96, float *d96, float *q96, float cs[2])
{
    return wsm_tile_go(ckpt, S, x, fg, bp, p96, d96, q96, cs, 1);
}
int wsm_tile_start(const char *ckpt, int64_t S, const float *x, const float *fg, float *bp, float *p96, float *d96, float *q96, float cs[2])
{
    return wsm_tile_go(ckpt, S, x, fg, bp, p96, d96, q96, cs, 0);
}
/* p96 the phase in turns (p16 or null: x 2048, clamped to +-15.9 turns), b96 the band as u8 */
void wsm_tile_out(int64_t S, const float *bp, float *p96, const float *d96, const float cs[2], uint8_t *b96, int16_t *p16)
{
    const int64_t H3 = S * S * S / 8;
    const float c = (float)(atan2(cs[1], cs[0]) / (2 * M_PI));
    for (int64_t i = 0; i < H3; i++) p96[i] = p96[i] - c + d96[i], b96[i] = (uint8_t)lrintf(fminf(fmaxf(bp[i] * 255, 0), 255));
    if (p16)
        for (int64_t i = 0; i < H3; i++) p16[i] = (int16_t)lrintf(fminf(fmaxf(p96[i], -15.9f), 15.9f) * 2048);
}
static int64_t (*read_triples(const char *path, int64_t *n))[3];
/* cmd_wsm's tiles in flight: a thread reads and standardises them, the main thread runs the net, another finishes and writes them, each in
   the tiles' order (one thread did all of it: 0.30 s a tile on a 5060 Ti, 0.24 of them the kernels, vast job 1554) */
enum { WT_SLOTS = 4 };
typedef struct {
    int st, kind;   /* st 0 free, 1 read, 2 run; kind 0 a tile to run, 1 kept (a row of the .tsv only), 2 the end */
    int64_t g[3], o[3], idx;
    uint8_t *u, *b96, *f96;
    float *x, *fg, *bp, *p96, *d96, *q96, cs[2];
} wt_slot;
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    wt_slot s[WT_SLOTS];
    int64_t S, H, n[3], org[3], og[3][256], no[3], za, zb, nl;
    int64_t (*list)[3];
    int wq, vin, i16, fail;
    nt_arr *arr;
    const uint8_t *crop;
    const char *dir;
    FILE *tsv;
    size_t want;
    int64_t nrun, nkeep, nskip;
    double t0, tread;
} wt_run;
static int wt_to(wt_run *r, wt_slot *s, int from)   /* waits for the slot to reach a state; 0: another thread failed */
{
    pthread_mutex_lock(&r->mu);
    while (s->st != from && !r->fail) pthread_cond_wait(&r->cv, &r->mu);
    const int ok = !r->fail;
    pthread_mutex_unlock(&r->mu);
    return ok;
}
static void wt_set(wt_run *r, wt_slot *s, int st)
{
    pthread_mutex_lock(&r->mu);
    if (st < 0) r->fail = 1;
    else s->st = st;
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
}
static int cmp3(const void *a, const void *b)
{
    const int64_t *x = a, *y = b;
    for (int i = 0; i < 3; i++)
        if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
    return 0;
}
static void *wt_read(void *v)
{
    wt_run *r = v;
    const int64_t S = r->S, H = r->H, S3 = S * S * S;
    int k = 0;
    char p[1200];
    struct stat sb;
    for (int64_t iz = r->za; iz < r->zb; iz++)
        for (int64_t iy = 0; iy < r->no[1]; iy++)
            for (int64_t ix = 0; ix < r->no[2]; ix++) {
                const int64_t o[3] = {r->og[0][iz], r->og[1][iy], r->og[2][ix]};
                if (r->list && !bsearch(o, r->list, (size_t)r->nl, sizeof *r->list, cmp3)) continue;
                wt_slot *s = &r->s[k];
                if (!wt_to(r, s, 0)) return nullptr;
                s->g[0] = iz, s->g[1] = iy, s->g[2] = ix, memcpy(s->o, o, sizeof o), s->idx = (iz * r->no[1] + iy) * r->no[2] + ix, s->kind = 0;
                snprintf(p, sizeof p, "%s/t%07lld.bin", r->dir, (long long)s->idx);
                if (!stat(p, &sb) && (size_t)sb.st_size == r->want) {   /* a resumed job: kept */
                    s->kind = 1, wt_set(r, s, 1), k = (k + 1) % WT_SLOTS;
                    continue;
                }
                const double tr = now();
                uint8_t *u = s->u;
                if (r->arr) {
                    const int64_t cr[6] = {r->org[0] + o[0], r->org[1] + o[1], r->org[2] + o[2], S, S, S};
                    if (nt_arr_read(r->arr, cr, NT_D_U8, u)) return fprintf(stderr, "mega wsm: read: %s\n", nt_data_error()), wt_set(r, s, -1), nullptr;
                } else
                    for (int64_t a = 0; a < S; a++)
                        for (int64_t b = 0; b < S; b++)
                            memcpy(u + (size_t)((a * S + b) * S), r->crop + ((size_t)(o[0] + a) * (size_t)r->n[1] + (size_t)(o[1] + b)) * (size_t)r->n[2] + (size_t)o[2], (size_t)S);
                r->tread += now() - tr;
                if (!wsm_tile_in(u, S, r->vin, s->x, s->fg, s->f96)) { r->nskip++; continue; }   /* (empty; the slot stays free) */
                wt_set(r, s, 1), k = (k + 1) % WT_SLOTS;
            }
    if (wt_to(r, &r->s[k], 0)) r->s[k].kind = 2, wt_set(r, &r->s[k], 1);
    return nullptr;
}
static void *wt_write(void *v)
{
    wt_run *r = v;
    const int64_t H3 = r->H * r->H * r->H;
    int16_t *q16 = malloc(sizeof *q16 * (size_t)H3);
    char p[1200], tmp[1210];
    for (int k = 0;; k = (k + 1) % WT_SLOTS) {
        wt_slot *s = &r->s[k];
        if (!wt_to(r, s, 2) || s->kind == 2) break;
        if (!s->kind) {
            wsm_tile_out(r->S, s->bp, s->p96, s->d96, s->cs, s->b96, r->i16 ? q16 : nullptr);
            snprintf(p, sizeof p, "%s/t%07lld.bin", r->dir, (long long)s->idx), snprintf(tmp, sizeof tmp, "%s.tmp", p);
            FILE *o = fopen(tmp, "wb");
            const size_t n = (size_t)H3, ps = r->i16 ? sizeof *q16 : sizeof *s->p96;
            if (!o || fwrite(r->i16 ? (void *)q16 : (void *)s->p96, ps, n, o) != n || fwrite(s->b96, 1, n, o) != n || fwrite(s->f96, 1, n, o) != n ||
                (r->wq && fwrite(s->q96, sizeof *s->q96, 5 * n, o) != 5 * n) || fclose(o) || rename(tmp, p)) {
                fprintf(stderr, "mega wsm: cannot write %s\n", p), wt_set(r, s, -1);
                break;
            }
            r->nrun++;
        } else r->nkeep++;
        fprintf(r->tsv, "%lld\t%lld\t%lld\t%lld\t%lld\t%lld\t%lld\n", (long long)s->idx, (long long)s->g[0], (long long)s->g[1], (long long)s->g[2], (long long)s->o[0],
                (long long)s->o[1], (long long)s->o[2]);
        fflush(r->tsv);
        if (!s->kind && r->nrun % 20 == 0) fprintf(stderr, "mega wsm: %lld tiles, %.4f s per tile\n", (long long)r->nrun, (now() - r->t0) / (double)r->nrun);
        wt_set(r, s, 0);
    }
    free(q16);
    return nullptr;
}
/* mega wsm CKPT SRC NZ NY NX OUTDIR [--org Z,Y,X] [--zt A,B] [--side 192] [--overlap 38] [--q] [--villa-in | --nonzero-in] [--list FILE] [--i16]: stage 1 of the unwrap
   pipeline (villa atlas_surface infer_volume.py's): WSM v2 (resenc.c, base wsm2, every head) on side^3 tiles of a box NZ x NY x NX.
   SRC: a u8 zarr array (the box at --org, its voxels) or a raw u8 crop of the box (C order z y x, e.g. `uw box`'s). Tile origins
   every side - overlap per axis, the last one flush with the box's end (_axis_origins; the same parity for an even stride); a tile
   with no nonzero voxel is skipped. --zt A,B: only z tile rows A..B-1 (a job's share; tiles already written are kept: a rerun
   resumes). Per tile OUTDIR/tNNNNNNN.bin (NNNNNNN = (iz ny + iy) nx + ix over the box's tile grid), at half resolution
   ((side/2)^3, C order), raw: phi_96 (f32: the aligned phase plus the pooled phasor's delta, villa's base_96 + phasor_delta_96,
   turns), band_96 (u8: round(255 x the 2^3 mean of sigmoid(band))), fg_96 (u8: any nonzero CT voxel in the 2^3), and with --q Q_96
   (5 x f32: the 2^3 mean of Q over nonzero CT). OUTDIR/tiles-zA-B.tsv: idx gz gy gx oz oy ox (box voxels). The input is
   standardise()d on the u8 scale (training's); --villa-in: on u8 / 255 as villa's infer_volume.py feeds it (std under 1 there, so
   only the mean comes off); --nonzero-in: WSM v3's (wsm_tile_in). --list FILE: only the tiles whose origins ("Z Y X" a line, box voxels)
   it lists; each must lie on the box's tile grid, else nothing is run. --i16: the phase as i16, turns x 2048, clamped to +-15.9 turns. */
static int cmd_wsm(int argc, char **argv)
{
    if (argc < 8)
        return fprintf(stderr, "usage: mega wsm CKPT SRC NZ NY NX OUTDIR [--org Z,Y,X] [--zt A,B] [--side 192] [--overlap 38] [--q] [--villa-in | --nonzero-in] [--list FILE] [--i16] [--fine ZARR4 Z,Y,X [--fine-ckpt F]]\n"), 2;
    const int64_t n[3] = {atoll(argv[4]), atoll(argv[5]), atoll(argv[6])};
    int64_t S = 192, ov = 38, org[3] = {0, 0, 0}, za = 0, zb = 1 << 30;
    int wq = 0, vin = WSM_ZSCORE, i16 = 0;
    int64_t (*list)[3] = nullptr, nl = 0;
    for (int i = 8; i < argc; i++) {
        if (!strcmp(argv[i], "--side") && i + 1 < argc) S = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--overlap") && i + 1 < argc) ov = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--org") && i + 1 < argc) {
            long long a0, a1, a2;
            if (sscanf(argv[++i], "%lld,%lld,%lld", &a0, &a1, &a2) == 3) org[0] = a0, org[1] = a1, org[2] = a2;
        } else if (!strcmp(argv[i], "--zt") && i + 1 < argc) {
            long long a0, a1;
            if (sscanf(argv[++i], "%lld,%lld", &a0, &a1) == 2) za = a0, zb = a1;
        } else if (!strcmp(argv[i], "--fine") && i + 2 < argc) {   /* the box at 4x a side: a zarr and its corner there, "Z,Y,X" */
            long long a0, a1, a2;
            if (!(WF_ARR = nt_arr_open(argv[++i]))) return fprintf(stderr, "mega wsm: cannot open %s: %s\n", argv[i], nt_data_error()), 1;
            if (sscanf(argv[++i], "%lld,%lld,%lld", &a0, &a1, &a2) != 3) return fprintf(stderr, "mega wsm: --fine ZARR Z,Y,X\n"), 2;
            WF_ORG[0] = a0, WF_ORG[1] = a1, WF_ORG[2] = a2;
        } else if (!strcmp(argv[i], "--fine-ckpt") && i + 1 < argc) WF_CK = argv[++i];
        else if (!strcmp(argv[i], "--q")) wq = 1;
        else if (!strcmp(argv[i], "--villa-in")) vin = WSM_VILLA;
        else if (!strcmp(argv[i], "--nonzero-in")) vin = WSM_NONZERO;
        else if (!strcmp(argv[i], "--i16")) i16 = 1;
        else if (!strcmp(argv[i], "--list") && i + 1 < argc) {
            if (!(list = read_triples(argv[++i], &nl))) return fprintf(stderr, "mega wsm: cannot read %s\n", argv[i]), 2;
            qsort(list, (size_t)nl, sizeof *list, cmp3);
        }
    }
    const int64_t st = S - ov, H = S / 2, S3 = S * S * S, H3 = H * H * H;
    if (S % 32 || n[0] < S || n[1] < S || n[2] < S || st <= 0) return fprintf(stderr, "mega wsm: side %lld (a multiple of 32) must fit the box\n", (long long)S), 2;
    struct stat sb;
    nt_arr *za_ = nullptr;
    uint8_t *crop = nullptr;
    if (!stat(argv[3], &sb) && S_ISDIR(sb.st_mode)) {
        if (!(za_ = nt_arr_open(argv[3]))) return fprintf(stderr, "mega wsm: cannot open %s: %s\n", argv[3], nt_data_error()), 1;
        nt_arr_cache(za_, (int64_t)4 << 30);
    } else {
        const size_t N = (size_t)(n[0] * n[1] * n[2]);
        crop = malloc(N);
        FILE *f = fopen(argv[3], "rb");
        if (!crop || !f || fread(crop, 1, N, f) != N) return fprintf(stderr, "mega wsm: cannot read %zu bytes of %s\n", N, argv[3]), 1;
        fclose(f);
    }
    int64_t og[3][256], no[3];
    for (int a = 0; a < 3; a++) {   /* _axis_origins(0, n, S, st) */
        no[a] = 0;
        for (int64_t p = 0; p <= n[a] - S && no[a] < 256; p += st) og[a][no[a]++] = p;
        int64_t last = n[a] - S;
        if (og[a][no[a] - 1] < last) {
            if (st % 2 == 0 && last % 2 == 1) last++;
            if (last < n[a] && last > og[a][no[a] - 1] && no[a] < 256) og[a][no[a]++] = last;
        }
    }
    int64_t nbad = 0, bad = 0;   /* a listed tile off the grid would never be run: refused, not dropped */
    for (int64_t i = 0; i < nl; i++) {
        int on = 0;
        for (int a = 0; a < 3; a++)
            for (int64_t k = 0; k < no[a]; k++) on += og[a][k] == list[i][a];
        if (on != 3 && !nbad++) bad = i;
    }
    if (nbad)
        return fprintf(stderr, "mega wsm: --list: %lld of %lld tiles are not on the box's tile grid (every %lld voxels, at most 256 an axis, the last flush with the box's end), the first %lld %lld %lld: nothing run\n",
                       (long long)nbad, (long long)nl, (long long)st, (long long)list[bad][0], (long long)list[bad][1], (long long)list[bad][2]), 2;
    for (int a = 0; a < 3 && !list; a++)
        if (og[a][no[a] - 1] + S < n[a]) return fprintf(stderr, "mega wsm: more than 256 tiles along axis %d: take a smaller box\n", a), 2;
    mkdir(argv[7], 0755);
    if (zb > no[0]) zb = no[0];
    char p[1200];
    snprintf(p, sizeof p, "%s/tiles-z%03lld-%03lld.tsv", argv[7], (long long)za, (long long)zb);
    FILE *tsv = fopen(p, "w");
    if (!tsv) return fprintf(stderr, "mega wsm: cannot write %s\n", p), 1;
    fprintf(tsv, "# idx gz gy gx oz oy ox (side %lld, overlap %lld, crop %lld %lld %lld, org %lld %lld %lld)\n", (long long)S, (long long)ov, (long long)n[0],
            (long long)n[1], (long long)n[2], (long long)org[0], (long long)org[1], (long long)org[2]);
    /* as infer_prec's: 0.263 -> 0.255 s a tile on a 5060 Ti (vast job 1556), the phase's mean difference from bf16's .0076 -> .0077 turns */
    setenv("MEGA_UPCM", "1", 0), setenv("NWC_QCAT_WIDE", "1", 0), setenv("NWC_STORE_BF16", "40", 0);
    setenv("MEGA_BASE", "wsm2", 1);
    mega_set_base(argv[2]);
    wt_run r = {.S = S, .H = H, .za = za, .zb = zb, .nl = nl, .list = list, .wq = wq, .vin = vin, .i16 = i16, .arr = za_, .crop = crop, .dir = argv[7], .tsv = tsv,
                .want = (i16 ? 2 : 4) * (size_t)H3 + 2 * (size_t)H3 + (wq ? 5 * sizeof(float) * (size_t)H3 : 0)};
    memcpy(r.n, n, sizeof n), memcpy(r.org, org, sizeof org), memcpy(r.og, og, sizeof og), memcpy(r.no, no, sizeof no);
    pthread_mutex_init(&r.mu, nullptr), pthread_cond_init(&r.cv, nullptr);
    for (int k = 0; k < WT_SLOTS; k++) {
        wt_slot *w = &r.s[k];
        w->u = malloc((size_t)S3), w->b96 = malloc((size_t)H3), w->f96 = malloc((size_t)H3), w->x = nt_host_alloc(sizeof(float) * (size_t)S3), w->fg = nt_host_alloc(sizeof(float) * (size_t)S3);
        w->bp = malloc(sizeof(float) * (size_t)H3), w->p96 = malloc(sizeof(float) * (size_t)H3), w->d96 = malloc(sizeof(float) * (size_t)H3);
        w->q96 = wq ? malloc(sizeof(float) * 5 * (size_t)H3) : nullptr;
    }
    const double t0 = r.t0 = now();
    pthread_t rt, wt;
    if (pthread_create(&rt, nullptr, wt_read, &r)) return fprintf(stderr, "mega wsm: no thread\n"), 1;
    if (pthread_create(&wt, nullptr, wt_write, &r)) return fprintf(stderr, "mega wsm: no thread\n"), 1;
    wt_slot *fly = nullptr;
    for (int k = 0;; k = (k + 1) % WT_SLOTS) {
        wt_slot *w = &r.s[k];
        if (!wt_to(&r, w, 1)) break;
        const int kind = w->kind;
        if (!kind) {   /* (a tile's outputs are there once the next one is launched; the slots go on in order, a slot late) */
            memcpy(WF_O, w->o, sizeof WF_O);
            if (wsm_tile_start(argv[2], S, w->x, w->fg, w->bp, w->p96, w->d96, wq ? w->q96 : nullptr, w->cs)) return 1;
        } else nt_sync();
        if (fly) wt_set(&r, fly, 2);
        fly = kind ? nullptr : w;
        if (kind) wt_set(&r, w, 2);
        if (kind == 2) break;
    }
    if (fly) nt_sync(), wt_set(&r, fly, 2);
    pthread_join(rt, nullptr), pthread_join(wt, nullptr);
    const int64_t nrun = r.nrun, nkeep = r.nkeep, nskip = r.nskip;
    const double tread = r.tread;
    if (r.fail) return 1;
    fclose(tsv);
    printf("mega wsm: z rows %lld..%lld of %lld (%lld x %lld x %lld origins): %lld tiles run, %lld kept, %lld empty, in %.1f s (%.2f s per tile, reads %.1f s) -> %s\n",
           (long long)za, (long long)zb, (long long)no[0], (long long)no[0], (long long)no[1], (long long)no[2], (long long)nrun, (long long)nkeep, (long long)nskip,
           now() - t0, nrun ? (now() - t0) / (double)nrun : 0, tread, argv[7]);
    if (za_) nt_arr_close(za_);
    free(crop), free(list);
    for (int k = 0; k < WT_SLOTS; k++) {
        wt_slot *w = &r.s[k];
        free(w->u), free(w->b96), free(w->f96), nt_host_free(w->x), nt_host_free(w->fg), free(w->bp), free(w->p96), free(w->d96), free(w->q96);
    }
    return 0;
}
/* atlas-mini-h and nets of its shape (vincentl065/prism, ss3d-zero): test and scoring only, keep their outputs out of training sets.
   atlas_fwd: one S^3 u8 window -> band probability (sigmoid) [S^3] and normal [3][S^3] (x y z, up to sign). The input standardise()d
   as wsm_norm (u8 scale); the backbone is resenc's WSM / DINOvol one (MEGA_BASE=wsmb, MEGA_NO_INK: it stops at the tokens). */
static int atlas_fwd(const char *ck, const uint8_t *u, int64_t S, float *x, float *bp, float *nv, int *loaded)
{
    const int64_t S3 = S * S * S;
    wsm_norm(u, S3, x);
    nt_step_begin();
    nt h[RESENC_MAXH];
    resenc_forward(&RESENC_DINO_GUIDED, nt_input(NT_F32, 5, (int64_t[]){1, 1, S, S, S}, x), h);
    nt bd, nm;
    mega_atlas_dec(&bd, &nm);
    if (!*loaded) {
        const int a = nt_load_pt(ck, "teacher", nullptr), b = nt_load_pt(ck, "decoder", nullptr);
        if (a < 0 || b < 0) return fprintf(stderr, "mega atlas: %s: cannot load\n", ck), 1;
        *loaded = 1;
    }
    nt_out(nt_sigmoid(bd), bp);
    if (nv) nt_out(nm, nv);
    nt_step_end();
    return 0;
}
static void atlas_setup(void)
{
    setenv("MEGA_BASE", "wsmb", 1);
    mega_set_base(nullptr);
    MEGA_NO_INK = 1;
}
/* mega atlasref CKPT DIR: atlas-mini-h on DIR/ct.u8 (S^3) against tools/atlasref.py's DIR/band.f32 (logits: compared as sigmoid)
   and normal.f32 (compared up to sign per voxel) */
static int cmd_atlasref(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: mega atlasref CKPT DIR\n"), 2;
    char p[1100];
    snprintf(p, sizeof p, "%s/ct.u8", argv[3]);
    FILE *f = fopen(p, "rb");
    if (!f) return fprintf(stderr, "mega atlasref: no %s\n", p), 1;
    fseek(f, 0, SEEK_END);
    const int64_t N = ftell(f), S = (int64_t)llround(cbrt((double)N));
    rewind(f);
    uint8_t *u = malloc((size_t)N);
    if (fread(u, 1, (size_t)N, f) != (size_t)N) return 1;
    fclose(f);
    atlas_setup();
    float *x = malloc(sizeof *x * (size_t)N), *bp = malloc(sizeof *bp * (size_t)N), *nv = malloc(sizeof *nv * 3 * (size_t)N);
    int loaded = 0;
    if (atlas_fwd(argv[2], u, S, x, bp, nv, &loaded)) return 1;
    int bad = 0;
    float *r;
    if ((r = wr_read(argv[3], "x.f32", N))) bad |= wr_cmp("x (standardise)", x, r, N), free(r);
    if ((r = wr_read(argv[3], "band.f32", N))) {
        for (int64_t i = 0; i < N; i++) r[i] = 1 / (1 + expf(-r[i]));
        bad |= wr_cmp("band (sigmoid)", bp, r, N), free(r);
    }
    if ((r = wr_read(argv[3], "normal.f32", 3 * N))) {
        double dmin = 1, dsum = 0;
        int64_t nlow = 0;
        for (int64_t i = 0; i < N; i++) {
            const double d = fabs((double)nv[i] * r[i] + (double)nv[N + i] * r[N + i] + (double)nv[2 * N + i] * r[2 * N + i]);
            dmin = fmin(dmin, d), dsum += d, nlow += d < 0.99;
        }
        printf("  normal |cos|: mean %.6f, min %.4f, %lld voxels under 0.99\n", dsum / (double)N, dmin, (long long)nlow);
        bad |= dsum / (double)N < 0.999;
        free(r);
    }
    printf("mega atlasref: %s\n", bad ? "FAIL" : "ok");
    return bad;
}
/* mega atlas CKPT SRC Z0 Y0 X0 Z1 Y1 X1 OUTDIR [--zc A,B] [--margin 32] [--normals] [--q Q]: atlas-mini-h over the 128^3 chunks of
   SRC (a u8 zarr) whose index range covers [Z0, Z1) x [Y0, Y1) x [X0, X1) (voxels, rounded out to chunks); each chunk from the
   window of the chunk plus MARGIN voxels a side (zeros outside the array), its core kept. A chunk with no nonzero CT is skipped.
   OUTDIR/band.zarr: u8 round(255 sigmoid(band)) as zarr v2 in SRC's own grid and shape (128^3 chunks, volcomp q Q, default 1);
   --normals: OUTDIR/n{x,y,z}.zarr, u8 round(127.5 (n + 1)), the sign made n_z >= 0 (normals are up to sign). --zc A,B: only chunk
   rows A..B-1 (z chunk indices; a job's share). Chunks already written are kept (a rerun resumes). */
static int atlas_put(const char *dir, const char *nm, const int64_t c[3], const uint8_t *v, float q, uint8_t *e)
{
    char p[1400];
    snprintf(p, sizeof p, "%s/%s/%lld.%lld.%lld", dir, nm, (long long)c[0], (long long)c[1], (long long)c[2]);
    size_t n = 0;
    FILE *f;
    if (volcomp_encode(v, q, e, VOLCOMP_ENCODE_BOUND, &n) != VOLCOMP_OK || !(f = fopen(p, "wb"))) return 1;
    const int bad = fwrite(e, 1, n, f) != n;
    return fclose(f) || bad;
}
static int atlas_zarray(const char *dir, const char *nm, const int64_t sh[3], float q)
{
    char p[1400];
    snprintf(p, sizeof p, "%s/%s", dir, nm);
    mkdir(p, 0755);
    snprintf(p, sizeof p, "%s/%s/.zarray", dir, nm);
    FILE *f = fopen(p, "w");
    if (!f) return 1;
    fprintf(f, "{\"zarr_format\": 2, \"shape\": [%lld, %lld, %lld], \"chunks\": [128, 128, 128], \"dtype\": \"|u1\", \"compressor\": {\"id\": \"volcomp\", \"q\": %g}, "
               "\"fill_value\": 0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \".\"}\n", (long long)sh[0], (long long)sh[1], (long long)sh[2], (double)q);
    return fclose(f);
}
static int cmd_atlas(int argc, char **argv)
{
    if (argc < 11) return fprintf(stderr, "usage: mega atlas CKPT SRC Z0 Y0 X0 Z1 Y1 X1 OUTDIR [--zc A,B] [--margin 32] [--normals] [--q Q]\n"), 2;
    const int64_t lo[3] = {atoll(argv[4]), atoll(argv[5]), atoll(argv[6])}, hi[3] = {atoll(argv[7]), atoll(argv[8]), atoll(argv[9])};
    const char *od = argv[10];
    int64_t M = 32, za = -1, zb = -1;
    int wn = 0;
    float q = 1;
    for (int i = 11; i < argc; i++) {
        if (!strcmp(argv[i], "--margin") && i + 1 < argc) M = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--normals")) wn = 1;
        else if (!strcmp(argv[i], "--q") && i + 1 < argc) q = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--zc") && i + 1 < argc) {
            long long a0, a1;
            if (sscanf(argv[++i], "%lld,%lld", &a0, &a1) == 2) za = a0, zb = a1;
        }
    }
    const int64_t C = 128, S = C + 2 * M, C3 = C * C * C, S3 = S * S * S;
    if (M % 4) return fprintf(stderr, "mega atlas: --margin a multiple of 4\n"), 2;
    nt_arr *a = nt_arr_open(argv[3]);
    if (!a) return fprintf(stderr, "mega atlas: cannot open %s: %s\n", argv[3], nt_data_error()), 1;
    nt_arr_cache(a, (int64_t)4 << 30);
    int64_t sh[3], c0[3], c1[3];
    nt_arr_shape(a, sh);
    for (int k = 0; k < 3; k++) c0[k] = lo[k] / C, c1[k] = (hi[k] + C - 1) / C;
    if (za >= 0) c0[0] = za > c0[0] ? za : c0[0], c1[0] = zb < c1[0] ? zb : c1[0];
    mkdir(od, 0755);
    if (atlas_zarray(od, "band.zarr", sh, q) || (wn && (atlas_zarray(od, "nx.zarr", sh, q) || atlas_zarray(od, "ny.zarr", sh, q) || atlas_zarray(od, "nz.zarr", sh, q))))
        return fprintf(stderr, "mega atlas: cannot write %s\n", od), 1;
    atlas_setup();
    uint8_t *u = malloc((size_t)S3), *o = malloc((size_t)C3 * 4), *e = malloc(VOLCOMP_ENCODE_BOUND);
    float *x = malloc(sizeof *x * (size_t)S3), *bp = malloc(sizeof *bp * (size_t)S3), *nv = wn ? malloc(sizeof *nv * 3 * (size_t)S3) : nullptr;
    int loaded = 0;
    int64_t nrun = 0, nskip = 0, nkeep = 0;
    const double t0 = now();
    for (int64_t cz = c0[0]; cz < c1[0]; cz++)
        for (int64_t cy = c0[1]; cy < c1[1]; cy++)
            for (int64_t cx = c0[2]; cx < c1[2]; cx++) {
                const int64_t cc[3] = {cz, cy, cx};
                char p[1400];
                struct stat sb;
                snprintf(p, sizeof p, "%s/band.zarr/%lld.%lld.%lld", od, (long long)cz, (long long)cy, (long long)cx);
                if (!stat(p, &sb) && sb.st_size > 0) { nkeep++; continue; }
                const int64_t rd[6] = {cz * C - M, cy * C - M, cx * C - M, S, S, S};
                if (nt_arr_read(a, rd, NT_D_U8, u)) return fprintf(stderr, "mega atlas: read: %s\n", nt_data_error()), 1;
                int64_t nz = 0;
                for (int64_t z = M; z < M + C && !nz; z++)
                    for (int64_t y = M; y < M + C && !nz; y++)
                        for (int64_t xx = M; xx < M + C; xx++) if (u[(z * S + y) * S + xx]) { nz = 1; break; }
                if (!nz) { nskip++; continue; }
                if (atlas_fwd(argv[2], u, S, x, bp, nv, &loaded)) return 1;
                for (int64_t z = 0; z < C; z++)
                    for (int64_t y = 0; y < C; y++)
                        for (int64_t xx = 0; xx < C; xx++) {
                            const int64_t i = ((z + M) * S + y + M) * S + xx + M, j = (z * C + y) * C + xx;
                            o[j] = (uint8_t)lrintf(fminf(fmaxf(bp[i] * 255, 0), 255));
                            if (wn) {
                                const float sg = nv[2 * S3 + i] < 0 ? -1.0f : 1.0f;
                                for (int k = 0; k < 3; k++) o[(k + 1) * C3 + j] = (uint8_t)lrintf(fminf(fmaxf(127.5f * (sg * nv[k * S3 + i] + 1), 0), 255));
                            }
                        }
                if ((wn && (atlas_put(od, "nx.zarr", cc, o + C3, q, e) || atlas_put(od, "ny.zarr", cc, o + 2 * C3, q, e) || atlas_put(od, "nz.zarr", cc, o + 3 * C3, q, e))) ||
                    atlas_put(od, "band.zarr", cc, o, q, e))   /* (band last: its file marks the chunk done) */
                    return fprintf(stderr, "mega atlas: cannot write chunk %lld.%lld.%lld\n", (long long)cz, (long long)cy, (long long)cx), 1;
                nrun++;
                if (nrun % 50 == 0) fprintf(stderr, "mega atlas: %lld chunks, %.2f s a chunk\n", (long long)nrun, (now() - t0) / (double)nrun);
            }
    printf("mega atlas: chunks z %lld..%lld y %lld..%lld x %lld..%lld: %lld run, %lld kept, %lld empty, %.1f s (%.2f s a chunk) -> %s\n", (long long)c0[0],
           (long long)c1[0], (long long)c0[1], (long long)c1[1], (long long)c0[2], (long long)c1[2], (long long)nrun, (long long)nkeep, (long long)nskip, now() - t0,
           nrun ? (now() - t0) / (double)nrun : 0, od);
    nt_arr_close(a);
    free(u), free(o), free(e), free(x), free(bp), free(nv);
    return 0;
}
/* mega infer ... --wins FILE [--keep FILE]: the windows listed (one "Z Y X" origin a line, the array's voxels), blended as --box
   blends; the output sparse (teacher_wins): OUTDIR/ink/CZ.CY.CX.u8.zst, 128^3 chunks of the array's grid, listed in OUTDIR/ink/index.txt;
   0 = no prediction. --keep FILE: only the 32^3 blocks listed ("BZ BY BX" block indices a line) are kept (a sheet's neighbourhood). */
static int64_t (*read_triples(const char *path, int64_t *n))[3]
{
    FILE *f = fopen(path, "r");
    if (!f) return nullptr;
    int64_t cap = 1024, m = 0;
    int64_t (*v)[3] = malloc(sizeof *v * (size_t)cap);
    long long a, b, c;
    while (fscanf(f, "%lld %lld %lld", &a, &b, &c) == 3) {
        if (m == cap) cap *= 2, v = realloc(v, sizeof *v * (size_t)cap);
        v[m][0] = a, v[m][1] = b, v[m][2] = c, m++;
    }
    fclose(f);
    *n = m;
    return v;
}
static int cmp_i64(const void *a, const void *b) { const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x > y) - (x < y); }
static int infer_wins(char **argv, nt_arr *a, int64_t T, const char *wf, const char *kf)
{
    int64_t nwl = 0, nk = 0, *keep = nullptr;
    int64_t (*wl)[3] = read_triples(wf, &nwl);
    if (!wl || !nwl) return fprintf(stderr, "mega infer: --wins %s: no windows\n", wf), 1;
    if (kf) {
        int64_t (*kv)[3] = read_triples(kf, &nk);
        if (!kv) return fprintf(stderr, "mega infer: --keep %s: cannot read\n", kf), 1;
        keep = malloc(sizeof *keep * (size_t)(nk ? nk : 1));
        for (int64_t i = 0; i < nk; i++) keep[i] = (kv[i][0] << 40) | (kv[i][1] << 20) | kv[i][2];
        qsort(keep, (size_t)nk, sizeof *keep, cmp_i64);
        free(kv);
    }
    status_open("infer", nullptr);
    status_line("start", "\"cfg\": {\"ckpt\": \"%s\", \"zarr\": \"%s\", \"wins\": \"%s\", \"windows\": %lld}", argv[2], argv[3], wf, (long long)nwl);
    const double t0 = now();
    int64_t nc = 0, nb = 0;
    const int64_t nw = teacher_wins(argv[2], a, (const int64_t(*)[3])wl, nwl, T, keep, nk, argv[4], &nc, &nb);
    if (nw < 0) return status_line("error", "\"msg\": \"teacher_wins failed\""), 1;
    const double ti = now() - t0;
    int64_t sh[3];
    nt_arr_shape(a, sh);
    char b[2048];
    const int m = snprintf(b, sizeof b, "{\"ckpt\": \"%s\", \"zarr\": \"%s\", \"format\": \"sparse\", \"chunk\": 128, \"origin\": [0, 0, 0], \"shape\": [%lld, %lld, %lld], \"tile\": %lld, \"wins\": \"%s\", \"keep\": \"%s\", \"windows\": %lld, \"listed\": %lld, \"chunks\": %lld, \"blocks\": %lld, \"s\": %.1f}\n",
                           argv[2], argv[3], (long long)sh[0], (long long)sh[1], (long long)sh[2], (long long)T, wf, kf ? kf : "", (long long)nw, (long long)nwl,
                           (long long)nc, (long long)nb, ti);
    if (wfile(argv[4], "infer.json", b, (size_t)m)) return 1;
    status_line("end", "\"gpu_s\": %.1f, \"msg\": \"%lld windows, %lld chunks, out %s\"", ti, (long long)nw, (long long)nc, argv[4]);
    printf("mega infer: %lld of %lld listed windows run, %lld chunks of 128^3 written (%lld blocks of 32^3), %.1f s (%.2f s a window)\n", (long long)nw,
           (long long)nwl, (long long)nc, (long long)nb, ti, nw ? ti / (double)nw : 0.0);
    free(wl), free(keep), nt_arr_close(a);
    return 0;
}
/* the windows' normalisation: MEGA_SCANNORM=1 by the whole scan's papyrus histogram, MEGA_NORM_FIELD=1 its field taken out; else each
   window's own (net_norm). what: it in words */
int infer_norm_setup(nt_arr *a, const char *path, char *what, size_t n)
{
    static scanstat iss;
    const char *e1 = getenv("MEGA_SCANNORM");
    INFER_SCAN = e1 && !strcmp(e1, "1"), INFER_FIELD = scanstat_field_on();
    snprintf(what, n, "per window");
    if (!INFER_SCAN && !INFER_FIELD) return 0;
    if (scanstat_get(a, path, &iss)) return -1;
    int64_t sh[3];
    nt_arr_shape(a, sh);
    INFER_SS = &iss, INFER_SH0 = sh[0];
    int64_t tn = 0;
    for (int v = 0; v < 256; v++) tn += iss.h[v];
    net_norm_hist(iss.h, tn, INFER_SNP);
    snprintf(what, n, "%s%s (%.6g %.6g %.6g %.6g)", INFER_SCAN ? "whole scan" : "per window", INFER_FIELD ? ", field" : "", INFER_SNP[0], INFER_SNP[1], INFER_SNP[2], INFER_SNP[3]);
    return 0;
}
static int cmd_infer(int argc, char **argv)
{
    for (int i = 5; i < argc; i++)
        if (!strcmp(argv[i], "--stream")) return infer_stream(argc, argv);
    if (argc < 5) return fprintf(stderr, "usage: mega infer CKPT ZARR OUTDIR [--box Z Y X DZ DY DX] [--tile T] [--step F] [--qmatch REF] [--wins FILE [--keep FILE]]\n"
                                 "       mega infer CKPT ZARR|URL OUTDIR --stream [--z Z0 Z1] [--slab I/N] [--tile T] [--step F] [--volcomp Q] [--cache DIR] [--source URL [--allow-mismatch]] [--dry]   (src/stream.c)\n"), 2;
    nt_arr *a = nt_arr_open(argv[3]);
    if (!a) return fprintf(stderr, "mega: %s: %s\n", argv[3], nt_data_error()), 1;
    int64_t o[3] = {0, 0, 0}, n[3], T = 256;
    const char *qm = nullptr, *wf = nullptr, *kf = nullptr;
    double step = 0.75;   /* (0.5 vs 0.75 on the harness: same AUC within noise, ~3x fewer windows; mega 2026-12-14) */
    nt_arr_shape(a, n);
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--box") && i + 6 < argc) for (int k = 0; k < 6; k++) (k < 3 ? o : n)[k % 3] = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--tile") && i + 1 < argc) T = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--step") && i + 1 < argc) step = atof(argv[++i]);
        else if (!strcmp(argv[i], "--qmatch") && i + 1 < argc) qm = argv[++i];
        else if (!strcmp(argv[i], "--wins") && i + 1 < argc) wf = argv[++i];
        else if (!strcmp(argv[i], "--keep") && i + 1 < argc) kf = argv[++i];
        else return fprintf(stderr, "mega infer: unknown %s\n", argv[i]), 2;
    }
    mega_set_base(argv[2]);
    static uint8_t lut[256];
    if (qm) {
        if (qmatch_lut(a, o, n, qm, lut)) return 1;
        INFER_LUT = lut;
    }
    char nmode[256];
    if (infer_norm_setup(a, argv[3], nmode, sizeof nmode)) return 1;
    if (wf) return infer_wins(argv, a, T, wf, kf);
    const int64_t N = n[0] * n[1] * n[2];
    float *y = malloc(sizeof *y * (size_t)N);
    uint8_t *u = malloc((size_t)N);
    status_open("infer", nullptr);
    status_line("start", "\"cfg\": {\"ckpt\": \"%s\", \"zarr\": \"%s\", \"shape\": [%lld, %lld, %lld]}", argv[2], argv[3], (long long)n[0], (long long)n[1],
                (long long)n[2]);
    const double t0 = now();
    const int64_t nw = teacher_region(argv[2], a, o, n, T, step, y);
    if (nw < 0) status_line("error", "\"msg\": \"teacher_region failed\"");
    if (nw < 0) return 1;
    const double ti = now() - t0, ta = now();
    par_for(N, sig_range, &(sigjob){y, u});   /* (on the cores: one thread took 40-70 s of a fragment's run, the GPU idle) */
    const double tsg = now() - ta;
    if (wfile(argv[4], "ink.u8.zst", u, (size_t)N)) return 1;
    char b[512];
    const int m = snprintf(b, sizeof b, "{\"ckpt\": \"%s\", \"zarr\": \"%s\", \"origin\": [%lld, %lld, %lld], \"shape\": [%lld, %lld, %lld], \"tile\": %lld, \"step\": %g, \"windows\": %lld, \"s\": %.1f}\n",
                           argv[2], argv[3], (long long)o[0], (long long)o[1], (long long)o[2], (long long)n[0], (long long)n[1], (long long)n[2], (long long)T,
                           step, (long long)nw, ti);
    if (wfile(argv[4], "infer.json", b, (size_t)m)) return 1;
    fprintf(stderr, "mega infer wall: windows %.1f s, sigmoid %.1f s, write %.1f s\n", ti, tsg, now() - ta - tsg);
    status_line("end", "\"mvox_s\": %.4g, \"gpu_s\": %.1f, \"msg\": \"%lld windows, out %s\"", (double)N / 1e6 / ti, ti, (long long)nw, argv[4]);
    printf("mega infer: %lld x %lld x %lld, %lld windows, %.1f s (%.2f Mvox/s of output)\n", (long long)n[0], (long long)n[1], (long long)n[2], (long long)nw,
           ti, (double)N / 1e6 / ti);
    free(y), free(u), nt_arr_close(a);
    return 0;
}

/* a crop of the box: u8 CT normalised into x, the target / 255 into t (either may be null) */
static int crop2(nt_arr *ct, nt_arr *tg, const int64_t o[3], int64_t S, float *x, float *t, uint8_t *u)
{
    const int64_t c[6] = {o[0], o[1], o[2], S, S, S}, n = S * S * S;
    if (x) {
        if (nt_arr_read(ct, c, NT_D_U8, u)) return fprintf(stderr, "mega: read: %s\n", nt_data_error()), -1;
        resenc_norm_pct(u, n, x, 1.0, 99.0);
    }
    if (t) {
        if (nt_arr_read(tg, c, NT_D_U8, u)) return fprintf(stderr, "mega: read: %s\n", nt_data_error()), -1;
        for (int64_t i = 0; i < n; i++) t[i] = (float)u[i] / 255.0f;
    }
    return 0;
}
static uint64_t rng(uint64_t *s)
{
    *s ^= *s << 13, *s ^= *s >> 7, *s ^= *s << 17;
    return *s;
}
static int cmp_d(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static int cmd_bench(int argc, char **argv)
{
    const char *ckpt = argc > 2 ? argv[2] : nullptr, *ctp = nullptr, *tgp = nullptr;
    int64_t o[3] = {0}, N = 0, S = 256;
    int B = 1, steps = 20, warm = 3, ve = 0, infer = 0;
    double lr = 1e-4;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--ct") && i + 1 < argc) ctp = argv[++i];
        else if (!strcmp(argv[i], "--target") && i + 1 < argc) tgp = argv[++i];
        else if (!strcmp(argv[i], "--box") && i + 4 < argc) o[0] = atoll(argv[++i]), o[1] = atoll(argv[++i]), o[2] = atoll(argv[++i]), N = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--side") && i + 1 < argc) S = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) B = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warm") && i + 1 < argc) warm = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--val-every") && i + 1 < argc) ve = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = atof(argv[++i]);
        else if (!strcmp(argv[i], "--infer")) infer = 1;
        else return fprintf(stderr, "mega bench: unknown %s\n", argv[i]), 2;
    }
    if (!ckpt || !ctp || (!tgp && !infer) || N < S) return fprintf(stderr, "usage: see src/mega.c (mega bench)\n"), 2;
    nt_arr *ct = nt_arr_open(ctp), *tg = tgp ? nt_arr_open(tgp) : nullptr;
    if (!ct || (tgp && !tg)) return fprintf(stderr, "mega: %s\n", nt_data_error()), 1;
    const int64_t n = S * S * S, nb = (int64_t)B * n;
    float *x = malloc(sizeof *x * (size_t)nb), *t = malloc(sizeof *t * (size_t)nb), *y = malloc(sizeof *y * (size_t)n);
    uint8_t *u = malloc((size_t)n);
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    const resenc_cfg *c = &RESENC_DINO_GUIDED;
    nt_opt opt = {0};
    int loaded = 0;
    double *ms = malloc(sizeof *ms * (size_t)(steps + 1));
    int nms = 0;
    const int64_t vo[4][3] = {{0, 0, 0}, {N - S, N - S, 0}, {N - S, 0, N - S}, {0, N - S, N - S}};
    status_open("bench", nullptr);
    status_line("start", "\"of\": %d, \"cfg\": {\"mode\": \"%s\", \"side\": %lld, \"batch\": %d, \"ckpt\": \"%s\"}", steps, infer ? "infer" : "train",
                (long long)S, B, ckpt);
    double tlast = 0, tall = 0;
    for (int st = 0; st < steps; st++) {
        const double t0 = now();   /* (end to end: the crops' read and normalisation included) */
        for (int b = 0; b < B; b++) {   /* random crops of the box (a pure function of the seed) */
            int64_t q[3];
            for (int k = 0; k < 3; k++) q[k] = o[k] + (int64_t)(rng(&seed) % (uint64_t)(N - S + 1));
            if (crop2(ct, tg, q, S, x + b * n, infer ? nullptr : t + b * n, u)) return 1;
        }
        nt_step_begin();
        nt in = nt_input(NT_F32, 5, (int64_t[]){B, 1, S, S, S}, x);
        nt h[RESENC_MAXH];
        resenc_forward(c, in, h);
        if (!loaded) {
            if (nt_load_pt(ckpt, "ema_model", nullptr) != resenc_params(nullptr, nullptr)) return fprintf(stderr, "mega: %s: not every parameter loaded\n", ckpt), 1;
            loaded = 1;
        }
        float loss = 0;
        if (infer) nt_out(nt_sum_all(h[0]), &loss);
        else {
            const int np = resenc_params(nullptr, nullptr);
            nt *p = malloc(sizeof *p * (size_t)np), *g = malloc(sizeof *g * (size_t)np);
            resenc_params(p, nullptr);
            if (!opt.n) nt_opt_init(&opt, NT_ADAMW, np, p), opt.lr = lr, opt.wd = 0;
            nt l = nt_soft_bce_dice(h[0], nt_input(NT_F32, 5, (int64_t[]){B, 1, S, S, S}, t), nullptr, 1.0, 1.0);
            nt_out(l, &loss);
            nt_grad(l, np, p, g);
            nt_opt_step(&opt, g);
            free(p), free(g);
        }
        nt_step_end();
        const double dt = now() - t0;
        if (st >= warm) ms[nms++] = 1e3 * dt;
        printf("step %d %s %.5f %.1f ms\n", st, infer ? "sum" : "loss", loss, 1e3 * dt);
        tall += dt;
        if (tall - tlast >= 30 || st + 1 == steps)
            tlast = tall, status_line("step", "\"step\": %d, \"of\": %d, \"loss\": {\"total\": %.6g}, \"sps\": %.4g, \"mvox_s\": %.4g, \"gpu_s\": %.1f", st + 1,
                                      steps, loss, (double)B / dt, (double)nb / 1e6 / dt, tall);
        if (!infer && ve && (st + 1) % ve == 0) {   /* dice of p > 0.5 against the target on the fixed crops */
            double inter = 0, sp = 0, stt = 0;
            for (int v = 0; v < 4; v++) {
                int64_t q[3] = {o[0] + vo[v][0], o[1] + vo[v][1], o[2] + vo[v][2]};
                if (crop2(ct, tg, q, S, x, t, u)) return 1;
                nt_step_begin();
                nt hv[RESENC_MAXH];
                resenc_forward(c, nt_input(NT_F32, 5, (int64_t[]){1, 1, S, S, S}, x), hv);
                nt_out(hv[0], y);
                nt_step_end();
                for (int64_t i = 0; i < n; i++) {
                    const int a = y[i] > 0, bb = t[i] > 0.5f;
                    inter += a && bb, sp += a, stt += bb;
                }
            }
            printf("val step %d dice %.4f (4 fixed %lld^3 crops of the box vs target > 0.5)\n", st + 1, 2 * inter / (sp + stt > 0 ? sp + stt : 1), (long long)S);
            status_line("probe", "\"step\": %d, \"scores\": {\"bench_val\": {\"dice\": %.4f}}", st + 1, 2 * inter / (sp + stt > 0 ? sp + stt : 1));
        }
    }
    if (nms) {
        qsort(ms, (size_t)nms, sizeof *ms, cmp_d);
        double sum = 0;
        for (int i = 0; i < nms; i++) sum += ms[i];
        const double med = ms[nms / 2];
        printf("mega bench %s: side %lld batch %d: step ms min %.1f median %.1f mean %.1f over %d; %.2f Mvox/s (input, at the median); %.0f steps/h\n",
               infer ? "infer" : "train", (long long)S, B, ms[0], med, sum / nms, nms, (double)nb / 1e6 / (med / 1e3), 3.6e6 / med);
        status_line("end", "\"step\": %d, \"mvox_s\": %.4g, \"msg\": \"step ms median %.1f, %.0f steps/h\"", steps, (double)nb / 1e6 / (med / 1e3), med, 3.6e6 / med);
    }
    return 0;
}

/* ---- mega ft: M4's ink-head fine-tune of the dino_guided net on soft 3D targets ----
   mega ft CKPT ITEMS.tsv OUTDIR [--side S] [--batch B] [--steps N] [--lr LR] [--min-lr LR] [--warmup N] [--ckpt-min M] [--seed S] [--det 0|1] [--until N] [--aug-int P] [--aug-rc P] [--aug-deg P] [--lr-backbone F] [--lr-decoder F] [--upres PAIRS] [--up-every K] [--up-w W] [--up-grad G] [--aug-inv P] [--aug-illum P] [--aug-blank P] [--label-smooth L]
   (--aug-int P: with probability P a crop's normalised CT gets a random contrast (x0.75..1.25), brightness (+-0.1), curvature
   (+-0.15 v^2) and gaussian noise (sd 0..0.08): the fragments' DLS, the M1-degraded ESRF boxes and real 9 um scans differ in these)
   (CKPT: dino_guided's torch checkpoint (base dg), tools/wsmextract.py's WSM v2 file (base wsm2: resenc.c's WSM net, a new ink
   head on its 192^3 decoder features; --lr-backbone F, default 0.1: its backbone's lr is F x the lr (WSM's own fine-tune
   config: backbone 2e-6, heads 3e-5), by a second AdamW whose moments a checkpoint does not keep: a resume restarts them) or a mega ft .nwc; MEGA_BASE overrides; OUTDIR/base.txt records it)
   (base wsmb, the default for a WSM file: WSM v2's backbone, mega's arm B decoder and ink head; --upres PAIRS (pair directories, one a
   line: tools/pair's bulk pairs) adds the up-res task every --up-every K (2) steps: WSM's own decoder (pretrained, lr x --lr-decoder,
   0.3) to 32 channels at 9 um, a 64^3 window at a pair's sub-window, megadv's uphr stages to 256^3 at 4x; the loss --up-w (1) x
   (L1 + --up-grad (0.5) x the finite differences' L1) on the 2.4 um CT standardised by its own mean / std)
   (ink_9um's recipe pieces: --aug-inv P intensity inversion about the crop's mean, --aug-illum P a smooth random gain field and
   per-slice gain, --aug-blank P 1-3 boxes set to the mean, --label-smooth L on the BCE term; MEGA_NORM=mad: the base's input
   normalisation replaced by clip to p1 / p99, then (v - median) / max(1.4826 MAD, 1))
   (--until N: stop, with a checkpoint, at global step N; the schedules still span --steps: a long run in slices)
   (--aug-crush P: with probability P a crop is a crushed-scroll view (SuperOptimizer/augmentations' deform, third_party/augmentations:
   gaps between sheets collapsed column by column from the CT, in-plane squash, bends, a kink, plus an elastic field with its default
   probability --aug-crush-elastic E, default 0.5; milder than ufsm's: squash x1.1..1.5, void ratio 0.25..0.7), about the crop's centre and its sheet normal (the
   CT's structure tensor). CT pulled trilinear, target and confidence nearest, all at the same source points; a crop is kept when
   90 % of it comes from inside the item (up to 4 seeds, else the plain crop); the rest gets no loss)
   ITEMS.tsv (tab-separated, # comments): name, vol9 zarr (u8 CT at ~9.4 um), target zarr (u8), confidence zarr or -, weight, encoding:
     irt   tools/irtarget.py's: 0 = no target (not trained on), 1..255 = ink (v - 1) / 254
     prob  every voxel a probability v / 255
   and a 7th field, the item's sources (comma-separated IDs of data/allowed.tsv: its scan's scroll, its labels, reserved-checked for a
   Grand-Prize scroll's lower two-thirds): the prize data filter (src/allow.c) leaves out an item whose sources are excluded or not
   listed, warns on a pending one, and logs every verdict, the base's and the up-res pairs' (PAIRS: an optional second field) too, to
   OUTDIR/allow.txt
   Each step: B crops of S^3 (default 192), each from an item picked by weight, centred on a random 32^3 block that holds targets
   (found once per item at the start), jittered, with random flips and axis transposes; loss nt_soft_bce_dice (dice weight 1) over
   the known voxels (irt: target > 0; and confidence > 0 where given). AdamW, lr warm-up then cosine to --min-lr. Checkpoints
   (nt_save_opt: weights and optimiser) every M minutes (30), at the end and on SIGTERM to OUTDIR/ft-NNNNNNNN.nwc (the older one
   removed); a run resumes from the newest there. `mega infer OUTDIR/ft-*.nwc ...` scores it with the harness (tools/val.sh). */
typedef struct {
    char name[64];
    nt_arr *ct, *tg, *cf;
    double w;
    int irt;
    int64_t shape[3], nb;
    int32_t *blk;   /* [nb][3] block origins (z y x) holding targets */
} ftitem;
static volatile sig_atomic_t FT_TERM;
static void ft_on_term(int sg) { (void)sg, FT_TERM = 1; }
static int ft_scan(ftitem *it)   /* the 32^3 blocks with at least 64 target voxels */
{
    enum { BS = 32 };
    const int64_t *n = it->shape;
    const int64_t nby = (n[1] + BS - 1) / BS, nbx = (n[2] + BS - 1) / BS;
    uint8_t *u = malloc((size_t)(BS * n[1] * n[2]));
    int64_t cap = 1024;
    it->blk = malloc(sizeof *it->blk * 3 * (size_t)cap), it->nb = 0;
    for (int64_t z0 = 0; z0 + BS <= n[0]; z0 += BS) {
        const int64_t c[6] = {z0, 0, 0, BS, n[1], n[2]};
        if (nt_arr_read(it->tg, c, NT_D_U8, u)) return fprintf(stderr, "mega ft: %s: read: %s\n", it->name, nt_data_error()), -1;
        for (int64_t by = 0; by < nby; by++)
            for (int64_t bx = 0; bx < nbx; bx++) {
                int64_t k = 0;
                for (int64_t z = 0; z < BS; z++)
                    for (int64_t y = by * BS; y < (by + 1) * BS && y < n[1]; y++)
                        for (int64_t x = bx * BS; x < (bx + 1) * BS && x < n[2]; x++) k += u[(z * n[1] + y) * n[2] + x] != 0;
                if (k < 64) continue;
                if (it->nb == cap) cap *= 2, it->blk = realloc(it->blk, sizeof *it->blk * 3 * (size_t)cap);
                it->blk[3 * it->nb] = (int32_t)z0, it->blk[3 * it->nb + 1] = (int32_t)(by * BS), it->blk[3 * it->nb + 2] = (int32_t)(bx * BS);
                it->nb++;
            }
    }
    free(u);
    return 0;
}
/* flip / transpose a [S][S][S] array in place by code (bits 0-2 flip z y x, bits 3-4 a transpose of (y, x) or (z, y)) */
static void ft_aug(float *a, int64_t S, unsigned code, float *tmp)
{
    const int64_t n = S * S * S;
    memcpy(tmp, a, sizeof *a * (size_t)n);
    for (int64_t z = 0; z < S; z++)
        for (int64_t y = 0; y < S; y++)
            for (int64_t x = 0; x < S; x++) {
                int64_t q[3] = {z, y, x}, t;
                if (code & 8) t = q[1], q[1] = q[2], q[2] = t;
                if (code & 16) t = q[0], q[0] = q[1], q[1] = t;
                for (int k = 0; k < 3; k++) if (code >> k & 1) q[k] = S - 1 - q[k];
                a[(z * S + y) * S + x] = tmp[(q[0] * S + q[1]) * S + q[2]];
            }
}
static int64_t ft_newest(const char *dir, char *path, size_t pn)
{
    DIR *d = opendir(dir);
    int64_t best = -1;
    if (!d) return -1;
    for (struct dirent *e; (e = readdir(d));) {
        long long st;
        char tail[8];
        if (sscanf(e->d_name, "ft-%lld.nw%1s", &st, tail) == 2 && !strcmp(tail, "c") && st > best) best = st, snprintf(path, pn, "%s/%s", dir, e->d_name);
    }
    closedir(d);
    return best;
}
/* the batch maker of mega ft: B crops (CT normalised and augmented, target, mask) from the items, by the seed; runs on its own thread,
   one batch ahead of the GPU (two buffers), so the step does not wait on zarr reads, normalisation and augmentation */
typedef struct {
    ftitem *it;
    int ni, B;
    double wsum, augi, augrc, augdeg, augv, augl, augb, augcr, augcre;
    int64_t S;
    struct crslot *crs;   /* --aug-crush: a ring of crn crushed crops, made ahead by crw worker threads (crop k from crseed and k) */
    int crn, crw, crstop;
    int64_t crnext, crtake;
    uint64_t crseed;
    pthread_t *crth;
    pthread_mutex_t crmu;
    pthread_cond_t crcv;
    uint64_t seed;
    float *x[2], *t[2], *m[2], *tmp, *nz;
    uint8_t *u, *uc;
    int ready[2], stop, err;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} ftfill;
struct crslot { uint8_t *b[4]; int64_t k, q[3]; int st, ok, item; };   /* b: CT, target, valid, confidence; st 0 free, 1 making, 2 ready */
static double ft_u(uint64_t *s) { return (double)(rng(s) % 1000000) / 1e6; }
static double ft_g(uint64_t *s) { double g = 0; for (int k = 0; k < 4; k++) g += (double)(rng(s) & 0xFFFF) / 65536.0; return (g - 2.0) * 1.7320508; }
/* a separable gaussian blur of a [S][S][S] array along axis ax (0 z, 1 y, 2 x), sigma sg voxels (radius 3 sg, at most 4), clamped */
static void ft_blur1(float *a, int64_t S, int ax, double sg, float *tmp)
{
    if (sg < 0.05) return;
    int R = (int)ceil(3 * sg);
    if (R > 4) R = 4;
    double w[9], ws = 0;
    for (int k = -R; k <= R; k++) w[k + R] = exp(-0.5 * k * k / (sg * sg)), ws += w[k + R];
    const int64_t st = ax == 0 ? S * S : ax == 1 ? S : 1;
    memcpy(tmp, a, sizeof *a * (size_t)(S * S * S));
    for (int64_t z = 0; z < S; z++)
        for (int64_t y = 0; y < S; y++)
            for (int64_t x = 0; x < S; x++) {
                const int64_t i = (z * S + y) * S + x, c = ax == 0 ? z : ax == 1 ? y : x;
                double v = 0;
                for (int k = -R; k <= R; k++) {
                    int64_t cc = c + k;
                    cc = cc < 0 ? 0 : cc >= S ? S - 1 : cc;
                    v += w[k + R] * tmp[i + (cc - c) * st];
                }
                a[i] = (float)(v / ws);
            }
}
/* --aug-rc P (M4's RandConv): a random 3^3 kernel (gaussian weights, dilation 1 or 2) over the crop, blended with the crop by a random
   alpha, then put back to the crop's own mean and sd: random local texture / contrast transfer functions, the label unchanged */
static void ft_randconv(float *a, int64_t S, uint64_t *s, float *tmp)
{
    const int64_t n = S * S * S;
    double k[27], kn = 0, m0 = 0, q0 = 0;
    for (int i = 0; i < 27; i++) k[i] = ft_g(s), kn += k[i] * k[i];
    for (int i = 0; i < 27; i++) k[i] /= sqrt(kn);
    const int d = 1 + (int)(rng(s) % 2);
    const double al = ft_u(s);
    for (int64_t i = 0; i < n; i++) m0 += a[i], q0 += (double)a[i] * a[i];
    m0 /= (double)n, q0 = sqrt(fmax(q0 / (double)n - m0 * m0, 1e-12));
    memcpy(tmp, a, sizeof *a * (size_t)n);
    double m1 = 0, q1 = 0;
    for (int64_t z = 0; z < S; z++)
        for (int64_t y = 0; y < S; y++)
            for (int64_t x = 0; x < S; x++) {
                double v = 0;
                int j = 0;
                for (int dz = -1; dz <= 1; dz++)
                    for (int dy = -1; dy <= 1; dy++)
                        for (int dx = -1; dx <= 1; dx++, j++) {
                            int64_t zz = z + d * dz, yy = y + d * dy, xx = x + d * dx;
                            zz = zz < 0 ? 0 : zz >= S ? S - 1 : zz, yy = yy < 0 ? 0 : yy >= S ? S - 1 : yy, xx = xx < 0 ? 0 : xx >= S ? S - 1 : xx;
                            v += k[j] * tmp[(zz * S + yy) * S + xx];
                        }
                a[(z * S + y) * S + x] = (float)v, m1 += v, q1 += v * v;
            }
    m1 /= (double)n, q1 = sqrt(fmax(q1 / (double)n - m1 * m1, 1e-12));
    for (int64_t i = 0; i < n; i++) {
        const double c = (a[i] - m1) / q1 * q0 + m0;
        a[i] = (float)(al * tmp[i] + (1 - al) * c);
    }
}
/* --aug-deg P (M4's degradation augmentation, after M1's model data/degmodel-v1.json: an anisotropic gaussian sigma xy 0.6, z 0.8 at
   2.4 -> 9.4 um, and spatially correlated noise): a further blur of random strength (sigma xy 0..0.6, z 0..0.8 voxels) and noise
   (white blurred by sigma 0.7, sd 0..0.15 of the normalised CT): scans and degradations blurrier and noisier than the training items */
static void ft_degrade(float *a, int64_t S, uint64_t *s, float *tmp, float *nz)
{
    const int64_t n = S * S * S;
    const double sxy = 0.6 * ft_u(s), sz = 0.8 * ft_u(s), sd = 0.15 * ft_u(s);
    ft_blur1(a, S, 0, sz, tmp), ft_blur1(a, S, 1, sxy, tmp), ft_blur1(a, S, 2, sxy, tmp);
    uint64_t ns = rng(s);
    for (int64_t i = 0; i < n; i++) nz[i] = (float)ft_g(&ns);
    for (int ax = 0; ax < 3; ax++) ft_blur1(nz, S, ax, 0.7, tmp);
    double q = 0;
    for (int64_t i = 0; i < n; i++) q += (double)nz[i] * nz[i];
    q = sqrt(q / (double)n);
    for (int64_t i = 0; i < n; i++) a[i] += (float)(sd * nz[i] / (q > 0 ? q : 1));
}
/* ink_9um's InhomogeneousSliceIllumination, in 3D: the crop times a smooth random gain field (1 + a f, f a 4^3 grid of U(-1, 1)
   upsampled trilinearly, a in [0.1, 0.4]) plus a per-z-slice gain (1 +- 0.1, smoothed over 8 slices); about the crop's mean */
static void ft_illum(float *x, int64_t S, uint64_t *seed)
{
    float g[4][4][4], zs[1024];
    const double a = 0.1 + 0.3 * ft_u(seed);
    for (int i = 0; i < 64; i++) (&g[0][0][0])[i] = (float)(2 * ft_u(seed) - 1);
    for (int64_t z = 0; z < S && z < 1024; z++) zs[z] = (float)(0.2 * ft_u(seed) - 0.1);
    for (int pass = 0; pass < 3; pass++)
        for (int64_t z = 1; z < S && z < 1024; z++) zs[z] = 0.6f * zs[z - 1] + 0.4f * zs[z];
    double mu = 0;
    const int64_t n = S * S * S;
    for (int64_t i = 0; i < n; i++) mu += x[i];
    mu /= (double)n;
    for (int64_t z = 0; z < S; z++) {
        const double fz = 3.0 * (double)z / (double)(S - 1);
        const int z0 = fz >= 3 ? 2 : (int)fz;
        const double wz = fz - z0;
        for (int64_t y = 0; y < S; y++) {
            const double fy = 3.0 * (double)y / (double)(S - 1);
            const int y0 = fy >= 3 ? 2 : (int)fy;
            const double wy = fy - y0;
            for (int64_t xx = 0; xx < S; xx++) {
                const double fx = 3.0 * (double)xx / (double)(S - 1);
                const int x0 = fx >= 3 ? 2 : (int)fx;
                const double wx = fx - x0;
                double f = 0;
                for (int c = 0; c < 8; c++) {
                    const int dz = c >> 2, dy = (c >> 1) & 1, dx = c & 1;
                    f += (dz ? wz : 1 - wz) * (dy ? wy : 1 - wy) * (dx ? wx : 1 - wx) * g[z0 + dz][y0 + dy][x0 + dx];
                }
                float *v = &x[(z * S + y) * S + xx];
                *v = (float)(mu + (*v - mu) * (1 + a * f) * (1 + zs[z < 1024 ? z : 1023]));
            }
        }
    }
}
/* ink_9um's BlankRectangle: 1 to 3 boxes (each side 10-40% of the crop) set to the crop's mean */
static void ft_blank(float *x, int64_t S, uint64_t *seed)
{
    const int64_t n = S * S * S;
    double mu = 0;
    for (int64_t i = 0; i < n; i++) mu += x[i];
    mu /= (double)n;
    const int nb = 1 + (int)(rng(seed) % 3);
    for (int k = 0; k < nb; k++) {
        int64_t lo[3], hi[3];
        for (int a = 0; a < 3; a++) {
            const int64_t w = (int64_t)((0.1 + 0.3 * ft_u(seed)) * (double)S);
            lo[a] = (int64_t)(rng(seed) % (uint64_t)(S - w + 1)), hi[a] = lo[a] + w;
        }
        for (int64_t z = lo[0]; z < hi[0]; z++)
            for (int64_t y = lo[1]; y < hi[1]; y++)
                for (int64_t xx = lo[2]; xx < hi[2]; xx++) x[(z * S + y) * S + xx] = (float)mu;
    }
}
/* --aug-crush: the dominant sheet normal of a u8 box (its CT's gradient structure tensor over the central S^3, stride 3; the largest
   eigenvector by power iteration); 0 ok, 1 too little structure */
static int ft_sheet_normal(const uint8_t *v, const int64_t d[3], const int64_t c0[3], int64_t S, double n[3])
{
    double T[3][3] = {{0}};
    int64_t cnt = 0;
    for (int64_t z = c0[0] + 1; z < c0[0] + S - 1 && z < d[0] - 1; z += 3)
        for (int64_t y = c0[1] + 1; y < c0[1] + S - 1 && y < d[1] - 1; y += 3)
            for (int64_t x = c0[2] + 1; x < c0[2] + S - 1 && x < d[2] - 1; x += 3) {
                if (z < 1 || y < 1 || x < 1) continue;
                const int64_t i = (z * d[1] + y) * d[2] + x;
                const double g[3] = {(double)v[i + d[1] * d[2]] - v[i - d[1] * d[2]], (double)v[i + d[2]] - v[i - d[2]], (double)v[i + 1] - v[i - 1]};
                for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) T[a][b] += g[a] * g[b];
                cnt++;
            }
    if (cnt < 64 || T[0][0] + T[1][1] + T[2][2] <= 0) return 1;
    double e[3] = {0.577, 0.577, 0.577};
    for (int it = 0; it < 60; it++) {
        double w[3] = {0, 0, 0};
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) w[a] += T[a][b] * e[b];
        const double l = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        if (l <= 0) return 1;
        for (int a = 0; a < 3; a++) e[a] = w[a] / l;
    }
    for (int a = 0; a < 3; a++) n[a] = e[a];
    return 0;
}
/* read [lo, hi) of an item's array (clamped to its shape; a null array: zeros) into a box with origin lo */
static int ft_read_box(nt_arr *A, const int64_t shape[3], const int64_t lo[3], const int64_t hi[3], uint8_t *out)
{
    const int64_t d[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    memset(out, 0, (size_t)(d[0] * d[1] * d[2]));
    if (!A) return 0;
    int64_t a[3], b[3];
    for (int k = 0; k < 3; k++) { a[k] = lo[k] < 0 ? 0 : lo[k]; b[k] = hi[k] > shape[k] ? shape[k] : hi[k]; if (b[k] <= a[k]) return 0; }
    const int64_t w[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, cr[6] = {a[0], a[1], a[2], w[0], w[1], w[2]};
    uint8_t *tmp = malloc((size_t)(w[0] * w[1] * w[2]));
    if (!tmp) return -1;
    if (nt_arr_read(A, cr, NT_D_U8, tmp)) return free(tmp), -1;
    for (int64_t z = 0; z < w[0]; z++) for (int64_t y = 0; y < w[1]; y++)
        memcpy(out + ((z + a[0] - lo[0]) * d[1] + (y + a[1] - lo[1])) * d[2] + (a[2] - lo[2]), tmp + (z * w[1] + y) * w[2], (size_t)w[2]);
    free(tmp);
    return 0;
}
/* --aug-crush: the crop at q (S^3) of item I through a deform into out[4] (CT, target, valid, confidence). Up to 4 seeds (from seed) are tried; a
   seed is kept when >= 90 % of a coarse grid of its pulls (every 8 voxels) lands inside the item, checked before any target is
   read. 1 when none qualified (or too little CT structure): the caller reads the crop plainly; -1 on a read or alloc failure */
static int ft_crush(int64_t S, ftitem *I, const int64_t q[3], uint64_t *seed, uint8_t *const out[4], int64_t dk, double elp)
{
    const int64_t P = S + 32;
    const double c[3] = {(double)q[0] + 0.5 * (double)(S - 1), (double)q[1] + 0.5 * (double)(S - 1), (double)q[2] + 0.5 * (double)(S - 1)};
    int64_t lo[3], hi[3];
    for (int k = 0; k < 3; k++) lo[k] = q[k] - S / 2, hi[k] = q[k] + S + S / 2;   /* the CT the columns read: the crop +- S / 2 */
    const int64_t d1[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]}, c0[3] = {S / 2, S / 2, S / 2};
    uint8_t *b1 = malloc((size_t)(d1[0] * d1[1] * d1[2]));
    if (!b1 || ft_read_box(I->ct, I->shape, lo, hi, b1)) return free(b1), -1;
    double n[3];
    if (ft_sheet_normal(b1, d1, c0, S, n)) return free(b1), 1;
    const aug_vol V1 = {b1, {d1[0], d1[1], d1[2]}, {(double)lo[0], (double)lo[1], (double)lo[2]}, 0};
    aug_ct ctx = aug_ct_for(&V1, c, (int)P);
    deform_cfg cfg = deform_cfg_default();   /* (milder than ufsm's: mega's items hold ~64 voxels around a crop) */
    cfg.crush_p = 1, cfg.elastic_p = (float)elp, cfg.crush.klo = 1.1f, cfg.crush.khi = 1.5f, cfg.crush.jlo = 0.25f, cfg.crush.jhi = 0.7f;
    deform D;
    int ok = 0;
    for (int tr = 0; tr < 4 && !ok; tr++) {
        if (deform_make(&D, &cfg, rng(seed), c, n, (int)P, aug_ct_fn, &ctx)) return free(b1), -1;
        int64_t in = 0, all = 0;
        if (deform_on(&D))
            for (int64_t z = 4; z < S; z += 8) for (int64_t y = 4; y < S; y += 8) for (int64_t x = 4; x < S; x += 8) {
                const double u[3] = {(double)(q[0] + z), (double)(q[1] + y), (double)(q[2] + x)};
                double sp[3];
                deform_pull(&D, u, sp, nullptr);
                int inside = 1;
                for (int k = 0; k < 3; k++) inside &= sp[k] >= 0 && sp[k] <= (double)(I->shape[k] - 1);
                in += inside, all++;
            }
        ok = all && (double)in >= 0.9 * (double)all;
        if (!ok) deform_free(&D);
    }
    free(b1);
    if (!ok) return 1;
    const double uo[3] = {(double)q[0], (double)q[1], (double)q[2]};
    const int64_t od[3] = {S, S, S};
    aug_deform_src_box(&D, uo, od, lo, hi);
    for (int k = 0; k < 3; k++) {   /* (within the item: what lies outside is invalid anyway) */
        if (lo[k] < 0) lo[k] = 0;
        if (hi[k] > I->shape[k] - 1) hi[k] = I->shape[k] - 1;
        hi[k]++;
    }
    const int64_t d2[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]}, n2 = d2[0] * d2[1] * d2[2];
    uint8_t *bc = malloc((size_t)n2), *bt = malloc((size_t)n2), *bf = malloc((size_t)n2), *bv = malloc((size_t)n2);
    int e = !bc || !bt || !bf || !bv;
    if (!e) e = ft_read_box(I->ct, I->shape, lo, hi, bc) || ft_read_box(I->tg, I->shape, lo, hi, bt) || ft_read_box(I->cf, I->shape, lo, hi, bf);
    if (!e) {
        memset(bv, 255, (size_t)n2);   /* valid: the box lies inside the item, its outside (fill 0) does not */
        const double o2[3] = {(double)lo[0], (double)lo[1], (double)lo[2]};
        const aug_vol Vc = {bc, {d2[0], d2[1], d2[2]}, {o2[0], o2[1], o2[2]}, 0}, Vt = {bt, {d2[0], d2[1], d2[2]}, {o2[0], o2[1], o2[2]}, 0},
                      Vf = {bf, {d2[0], d2[1], d2[2]}, {o2[0], o2[1], o2[2]}, 0}, Vv = {bv, {d2[0], d2[1], d2[2]}, {o2[0], o2[1], o2[2]}, 0};
        aug_layer L[4] = {{&Vc, AUG_LINEAR, out[0]}, {&Vt, AUG_NEAREST, out[1]}, {&Vv, AUG_NEAREST, out[2]}, {&Vf, AUG_NEAREST, out[3]}};
        e = aug_deform_box(&D, uo, od, L, I->cf ? 4 : 3, 2, 2) != 0;   /* (lat 2: exact pulls every 2 voxels, ufsm's crush_window's choice) */
    }
    free(bc), free(bt), free(bf), free(bv);
    deform_free(&D);
    const char *dd = getenv("MEGA_CRUSH_DUMP");
    if (!e && dd) {   /* (the check: DIR/crushK-{ct,tg,valid,plain}.u8.zst, S^3 raw u8, zstd) */
        const int64_t k = dk;
        uint8_t *pl = malloc((size_t)(S * S * S));
        const int64_t cr[6] = {q[0], q[1], q[2], S, S, S};
        const uint8_t *bufs[4] = {out[0], out[1], out[2], pl};
        const char *nm[4] = {"ct", "tg", "valid", "plain"};
        if (pl && !nt_arr_read(I->ct, cr, NT_D_U8, pl))
            for (int j = 0; j < 4; j++) {
                char fn[1024];
                snprintf(fn, sizeof fn, "%s/crush%lld-%s.u8.zst", dd, (long long)k, nm[j]);
                const size_t cap = ZSTD_compressBound((size_t)(S * S * S));
                void *z = malloc(cap);
                FILE *f = fopen(fn, "wb");
                if (z && f) { const size_t w = ZSTD_compress(z, cap, bufs[j], (size_t)(S * S * S), 3); if (!ZSTD_isError(w)) fwrite(z, 1, w, f); }
                if (f) fclose(f);
                free(z);
            }
        free(pl);
        fprintf(stderr, "mega ft: --aug-crush dump %lld: %s, normal from the CT\n", (long long)k, I->name);
    }
    return e ? -1 : 0;
}
/* a crop's item (by weight) and origin q: a random target block of it, jittered +-32, clamped */
static int ft_pick(const ftfill *F, uint64_t *seed, int64_t q[3])
{
    const int64_t S = F->S;
    double r = (double)(rng(seed) % 1000000) / 1e6 * F->wsum;
    int k = 0;
    while (k < F->ni - 1 && r >= F->it[k].w) r -= F->it[k].w, k++;
    const ftitem *I = &F->it[k];
    const int32_t *bk = I->blk + 3 * (int64_t)(rng(seed) % (uint64_t)I->nb);
    for (int a = 0; a < 3; a++) {
        int64_t o = bk[a] + 16 - S / 2 + (int64_t)(rng(seed) % 65) - 32;
        q[a] = o < 0 ? 0 : o > I->shape[a] - S ? I->shape[a] - S : o;
    }
    return k;
}
/* --aug-crush's workers: crop k (taken in order) from seed crseed ^ k: up to 8 picks until one crushes; ok 1 crushed, 0 none, -1 error */
static void *ft_crworker(void *arg)
{
    ftfill *F = arg;
    for (;;) {
        pthread_mutex_lock(&F->crmu);
        struct crslot *sl = &F->crs[F->crnext % F->crn];
        while (!F->crstop && sl->st != 0) pthread_cond_wait(&F->crcv, &F->crmu), sl = &F->crs[F->crnext % F->crn];
        if (F->crstop) { pthread_mutex_unlock(&F->crmu); break; }
        const int64_t k = F->crnext++;
        sl->st = 1, sl->k = k;
        pthread_mutex_unlock(&F->crmu);
        uint64_t sd = F->crseed ^ (uint64_t)(k + 1) * 0x9E3779B97F4A7C15ull;
        (void)rng(&sd);
        int ok = 0;
        for (int tr = 0; tr < 8 && !ok; tr++) {
            int64_t q[3];
            const int it = ft_pick(F, &sd, q);
            uint64_t cs = rng(&sd);
            const int e = ft_crush(F->S, &F->it[it], q, &cs, sl->b, k, F->augcre);
            if (e < 0) { ok = -1; break; }
            if (e == 0) ok = 1, sl->item = it, memcpy(sl->q, q, sizeof q);
        }
        pthread_mutex_lock(&F->crmu);
        sl->ok = ok, sl->st = 2;
        pthread_cond_broadcast(&F->crcv);
        pthread_mutex_unlock(&F->crmu);
    }
    return nullptr;
}
static int ft_fill(ftfill *F, float *x, float *t, float *m)
{
    const int64_t S = F->S, n = S * S * S;
    uint64_t *seed = &F->seed;
    for (int b = 0; b < F->B; b++) {
        /* --aug-crush: the next crushed crop of the workers' ring, in order (its coin drawn only when on: runs without it keep their
           crops); a ring entry with no crush falls back to this crop, plain */
        struct crslot *cs = nullptr;
        if (F->augcr > 0 && ft_u(seed) < F->augcr) {
            pthread_mutex_lock(&F->crmu);
            cs = &F->crs[F->crtake % F->crn];
            while (cs->st != 2 || cs->k != F->crtake) pthread_cond_wait(&F->crcv, &F->crmu);
            pthread_mutex_unlock(&F->crmu);
            if (cs->ok < 0) return fprintf(stderr, "mega ft: --aug-crush: read or alloc failure\n"), -1;
        }
        const int crushed = cs && cs->ok > 0;
        int64_t q[3];
        const int k = ft_pick(F, seed, q);
        ftitem *I = &F->it[crushed ? cs->item : k];
        if (crushed) memcpy(q, cs->q, sizeof q);
        const int64_t cr[6] = {q[0], q[1], q[2], S, S, S};
        if (crushed) memcpy(F->u, cs->b[0], (size_t)n);
        else if (nt_arr_read(I->ct, cr, NT_D_U8, F->u)) return fprintf(stderr, "mega ft: read: %s\n", nt_data_error()), -1;
        net_norm(F->u, n, x + b * n);
        if (F->augi > 0 && (double)(rng(seed) % 1000000) / 1e6 < F->augi) {   /* intensity: contrast, brightness, curvature, noise */
            const double ca = 0.75 + 0.5 * (double)(rng(seed) % 1000000) / 1e6, cb = 0.2 * ((double)(rng(seed) % 1000000) / 1e6 - 0.5);
            const double gk = 0.3 * ((double)(rng(seed) % 1000000) / 1e6 - 0.5), sd = 0.08 * (double)(rng(seed) % 1000000) / 1e6;
            float *xb = x + b * n;
            uint64_t ns = rng(seed);
            for (int64_t i = 0; i < n; i++) {
                double v = xb[i];
                v = ca * (v + gk * v * v) + cb;
                double gsum = 0;   /* (a cheap gaussian: the sum of 4 uniforms, centred and scaled) */
                for (int kk = 0; kk < 4; kk++) gsum += (double)(rng(&ns) & 0xFFFF) / 65536.0;
                xb[i] = (float)(v + sd * (gsum - 2.0) * 1.7320508);
            }
        }
        if (F->augdeg > 0 && ft_u(seed) < F->augdeg) ft_degrade(x + b * n, S, seed, F->tmp, F->nz);
        if (F->augrc > 0 && ft_u(seed) < F->augrc) ft_randconv(x + b * n, S, seed, F->tmp);
        if (F->augl > 0 && ft_u(seed) < F->augl) ft_illum(x + b * n, S, seed);
        if (F->augv > 0 && ft_u(seed) < F->augv) {   /* intensity inversion about the crop's mean (ink_9um's InvertImageTransform) */
            float *xb = x + b * n;
            double mu = 0;
            for (int64_t i = 0; i < n; i++) mu += xb[i];
            mu /= (double)n;
            for (int64_t i = 0; i < n; i++) xb[i] = (float)(2 * mu - xb[i]);
        }
        if (F->augb > 0 && ft_u(seed) < F->augb) ft_blank(x + b * n, S, seed);
        if (crushed) {
            memcpy(F->u, cs->b[1], (size_t)n);
            if (I->cf) memcpy(F->uc, cs->b[3], (size_t)n);
        } else {
            if (nt_arr_read(I->tg, cr, NT_D_U8, F->u)) return fprintf(stderr, "mega ft: read: %s\n", nt_data_error()), -1;
            if (I->cf && nt_arr_read(I->cf, cr, NT_D_U8, F->uc)) return fprintf(stderr, "mega ft: read: %s\n", nt_data_error()), -1;
        }
        float *tb = t + b * n, *mb = m + b * n;
        const uint8_t *u = F->u, *uc = F->uc;
        for (int64_t i = 0; i < n; i++) {
            if (I->irt) tb[i] = u[i] ? (float)(u[i] - 1) / 254.0f : 0.0f, mb[i] = u[i] && (!I->cf || uc[i]) ? 1.0f : 0.0f;
            else tb[i] = (float)u[i] / 255.0f, mb[i] = !I->cf || uc[i] ? 1.0f : 0.0f;
            if (crushed && !cs->b[2][i]) mb[i] = 0.0f;   /* (pulled from outside the item) */
        }
        if (cs) {   /* (the ring entry back to the workers) */
            pthread_mutex_lock(&F->crmu);
            cs->st = 0, F->crtake++;
            pthread_cond_broadcast(&F->crcv);
            pthread_mutex_unlock(&F->crmu);
        }
        const unsigned code = (unsigned)(rng(seed) % 32);
        if (code) ft_aug(x + b * n, S, code, F->tmp), ft_aug(tb, S, code, F->tmp), ft_aug(mb, S, code, F->tmp);
    }
    return 0;
}
/* --det 1: a batch's bits, printed a step with its exact loss, to compare two runs (the crops' order never depends on the threads) */
static uint64_t ft_hash(const float *x, const float *t, const float *m, int64_t n)
{
    const float *v[3] = {x, t, m};
    uint64_t h = 1469598103934665603ull;
    for (int a = 0; a < 3; a++)
        for (int64_t i = 0; i < n; i++) {
            uint32_t u;
            memcpy(&u, v[a] + i, 4);
            h = (h ^ u) * 1099511628211ull, h ^= h >> 32;
        }
    return h;
}
static void *ft_producer(void *arg)
{
    ftfill *F = arg;
    for (int64_t k = 0;; k++) {
        const int s = (int)(k & 1);
        pthread_mutex_lock(&F->mu);
        while (F->ready[s] && !F->stop) pthread_cond_wait(&F->cv, &F->mu);
        const int stop = F->stop;
        pthread_mutex_unlock(&F->mu);
        if (stop) break;
        const int e = ft_fill(F, F->x[s], F->t[s], F->m[s]);
        pthread_mutex_lock(&F->mu);
        if (e) F->err = 1;
        F->ready[s] = 1;
        pthread_cond_broadcast(&F->cv);
        pthread_mutex_unlock(&F->mu);
        if (e) break;
    }
    return nullptr;
}
/* ---- the up-res task (mega ft --upres PAIRS): tools/pair's bulk pairs (DIR/ct9.u8.zst, 384^3 at 9 um; DIR/pair.json's subs_zyx:
   64^3 windows of it with the registered 2.4 um CT at 4x, DIR/subNN_ct2.u8.zst, 256^3) ---- */
typedef struct { char dir[512], src[256]; int64_t R; int ns; int32_t sub[8][3]; uint8_t *ct9, *ct2[8]; } uppair;
static uint8_t *zread(const char *path, size_t want)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    rewind(f);
    void *z = malloc((size_t)n);
    uint8_t *o = malloc(want);
    const int ok = fread(z, 1, (size_t)n, f) == (size_t)n;
    fclose(f);
    const size_t r = ok ? ZSTD_decompress(o, want, z, (size_t)n) : 0;
    free(z);
    if (!ok || ZSTD_isError(r) || r != want) return free(o), nullptr;
    return o;
}
int up_load(const char *list, uppair **out)   /* PAIRS: one pair directory a line (# comments); the count, or -1 */
{
    FILE *f = fopen(list, "r");
    if (!f) return fprintf(stderr, "mega: cannot read %s\n", list), -1;
    uppair *P = nullptr;
    int n = 0;
    for (char ln[1024]; fgets(ln, sizeof ln, f);) {
        if (ln[0] == '#' || ln[0] == '\n') continue;
        char src[256] = "-";   /* (an optional second field: the pair's sources for the prize filter, src/allow.c) */
        sscanf(ln, "%*s %255s", src);
        ln[strcspn(ln, " \t\n")] = 0;
        P = realloc(P, sizeof *P * (size_t)(n + 1));
        uppair *q = &P[n];
        memset(q, 0, sizeof *q);
        snprintf(q->dir, sizeof q->dir, "%s", ln), snprintf(q->src, sizeof q->src, "%s", src);
        char pj[1100], js[8192] = "";
        snprintf(pj, sizeof pj, "%s/pair.json", ln);
        FILE *g = fopen(pj, "r");
        if (!g) return fprintf(stderr, "mega: no %s\n", pj), -1;
        const size_t jl = fread(js, 1, sizeof js - 1, g);
        fclose(g);
        js[jl] = 0;
        const char *r = strstr(js, "\"R\":"), *sb = strstr(js, "\"subs_zyx\":");
        q->R = r ? atoll(r + 4) : 384;
        for (const char *c = sb ? strchr(sb, '[') + 1 : nullptr; c && q->ns < 8;) {
            c = strchr(c, '[');
            if (!c || sscanf(c, "[%d, %d, %d]", &q->sub[q->ns][0], &q->sub[q->ns][1], &q->sub[q->ns][2]) != 3) break;
            q->ns++, c++;
        }
        char zp[1100];
        snprintf(zp, sizeof zp, "%s/ct9.u8.zst", ln);
        if (!(q->ct9 = zread(zp, (size_t)(q->R * q->R * q->R)))) return fprintf(stderr, "mega: %s: cannot read\n", zp), -1;
        for (int j = 0; j < q->ns; j++) {
            snprintf(zp, sizeof zp, "%s/sub%02d_ct2.u8.zst", ln, j);
            if (!(q->ct2[j] = zread(zp, 256 * 256 * 256))) return fprintf(stderr, "mega: %s: cannot read\n", zp), -1;
        }
        n++;
    }
    fclose(f);
    *out = P;
    return n;
}
/* one up-res sample: pair p's sub-window j inside an S^3 crop (origin random where it holds the window): the crop normalised as the
   base's input into x, the window's offset in the crop into zyx, the 2.4 um target standardised by its own mean / std into t */
void up_sample(const uppair *q, int j, int64_t S, uint64_t *rs, float *x, uint8_t *u, float *t, int32_t *zyx)
{
    int64_t o[3];
    for (int a = 0; a < 3; a++) {
        const int64_t lo = q->sub[j][a] + 64 - S > 0 ? q->sub[j][a] + 64 - S : 0, hi = q->sub[j][a] < q->R - S ? q->sub[j][a] : q->R - S;
        o[a] = lo + (hi > lo ? (int64_t)(rng(rs) % (uint64_t)(hi - lo + 1)) : 0);
        zyx[a] = (int32_t)(q->sub[j][a] - o[a]);
    }
    for (int64_t z = 0; z < S; z++)
        for (int64_t y = 0; y < S; y++)
            memcpy(u + (z * S + y) * S, q->ct9 + ((z + o[0]) * q->R + y + o[1]) * q->R + o[2], (size_t)S);
    net_norm(u, S * S * S, x);
    wsm_norm(q->ct2[j], 256 * 256 * 256, t);
}
static nt shift_d(nt v, int a, int hi)   /* v along axis a (2..4) without its first (hi) or last voxel */
{
    int64_t lo[5] = {0}, up[5];
    for (int i = 0; i < 5; i++) up[i] = nt_dim(v, i);
    if (hi) lo[a] = 1;
    else up[a] -= 1;
    return nt_slice(v, lo, up);
}
nt up_loss(nt u, nt t, double gw)   /* L1 + gw x L1 of the finite differences along the 3 axes */
{
    nt l = nt_mean_all(nt_abs(nt_sub(u, t)));
    for (int a = 2; a < 5 && gw > 0; a++)
        l = nt_add(l, nt_muls(nt_mean_all(nt_abs(nt_sub(nt_sub(shift_d(u, a, 1), shift_d(u, a, 0)), nt_sub(shift_d(t, a, 1), shift_d(t, a, 0))))), gw / 3));
    return l;
}

/* mega upinfer CKPT PAIRS OUTDIR: the up-res head (base wsmb) on every sub-window of each pair: an S^3 (192) crop centred on the
   window (clamped to the cube), WSM's decoder, uphr -> OUTDIR/PAIRNAME-subNN.f32.zst (256^3 f32, the target's standardised units),
   for tools/upscore.py */
static int cmd_upinfer(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: mega upinfer CKPT PAIRS OUTDIR\n"), 2;
    setenv("MEGA_BASE", "wsmb", 0);
    mega_set_base(argv[2]);
    if (mega_wsm() != 2) return fprintf(stderr, "mega upinfer: needs base wsmb\n"), 1;
    uppair *UP;
    const int n = up_load(argv[3], &UP);
    if (n < 0) return 1;
    mkdir(argv[4], 0777);
    const int64_t S = 192, N = S * S * S, M = 256 * 256 * 256;
    float *x = malloc(sizeof *x * (size_t)N), *y = malloc(sizeof *y * (size_t)M);
    uint8_t *u = malloc((size_t)N);
    int loaded = 0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < UP[i].ns; j++) {
            int64_t o[3];
            int32_t zyx[3];
            for (int a = 0; a < 3; a++) {
                int64_t c = UP[i].sub[j][a] + 32 - S / 2;
                c = c < 0 ? 0 : c > UP[i].R - S ? UP[i].R - S : c;
                o[a] = c, zyx[a] = (int32_t)(UP[i].sub[j][a] - c);
            }
            for (int64_t z = 0; z < S; z++)
                for (int64_t yy = 0; yy < S; yy++)
                    memcpy(u + (z * S + yy) * S, UP[i].ct9 + ((z + o[0]) * UP[i].R + yy + o[1]) * UP[i].R + o[2], (size_t)S);
            net_norm(u, N, x);
            nt_step_begin();
            nt h[RESENC_MAXH];
            MEGA_NO_INK = 1;
            resenc_forward(&RESENC_DINO_GUIDED, nt_input(NT_F32, 5, (int64_t[]){1, 1, S, S, S}, x), h);
            nt up = mega_uphr(mega_wsm_dec(), zyx);
            if (!loaded) {
                const char *ck = argv[2];
                if (strlen(ck) > 4 && !strcmp(ck + strlen(ck) - 4, ".nwc")) {
                    if (nt_load(ck)) return fprintf(stderr, "mega upinfer: %s: cannot load\n", ck), 1;
                } else if (wsm_load_torch(ck)) return 1;
                loaded = 1;
            }
            nt_out(up, y);
            nt_step_end();
            const char *b = strrchr(UP[i].dir, '/');
            char op[1200];
            snprintf(op, sizeof op, "%s/%s-sub%02d.f32.zst", argv[4], b ? b + 1 : UP[i].dir, j);
            const size_t cap = ZSTD_compressBound(sizeof *y * (size_t)M);
            void *z = malloc(cap);
            const size_t zn = ZSTD_compress(z, cap, y, sizeof *y * (size_t)M, 3);
            FILE *f = fopen(op, "wb");
            if (!f || ZSTD_isError(zn) || fwrite(z, 1, zn, f) != zn) return fprintf(stderr, "mega upinfer: cannot write %s\n", op), 1;
            fclose(f), free(z);
            fprintf(stderr, "mega upinfer: %s\n", op);
        }
    return 0;
}
static int cmd_ft(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: mega ft CKPT ITEMS.tsv OUTDIR [--side S] [--batch B] [--steps N] [--lr LR] [--min-lr LR] [--warmup N] [--ckpt-min M] [--seed S] [--det 0|1]\n"), 2;
    const char *ckpt = argv[2], *out = argv[4];
    int64_t S = 192, steps = 20000, warm = 500, until = -1;
    int B = 1, det = 0;
    double lr0 = 1e-4, lr1 = 1e-6, ckmin = 30, augi = 0, augrc = 0, augdeg = 0, bbm = 0.1, dlm = 0.3, upw = 1, upg = 0.5, augv = 0, augl = 0, augb = 0, lsm = 0, augcr = 0, augcre = 0.5;
    const char *upf = nullptr;
    int upk = 2;
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (int i = 5; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!strcmp(a, "--side")) S = atoll(v);
        else if (!strcmp(a, "--batch")) B = atoi(v);
        else if (!strcmp(a, "--steps")) steps = atoll(v);
        else if (!strcmp(a, "--lr")) lr0 = atof(v);
        else if (!strcmp(a, "--min-lr")) lr1 = atof(v);
        else if (!strcmp(a, "--warmup")) warm = atoll(v);
        else if (!strcmp(a, "--ckpt-min")) ckmin = atof(v);
        else if (!strcmp(a, "--until")) until = atoll(v);
        else if (!strcmp(a, "--aug-int")) augi = atof(v);
        else if (!strcmp(a, "--aug-rc")) augrc = atof(v);
        else if (!strcmp(a, "--aug-deg")) augdeg = atof(v);
        else if (!strcmp(a, "--lr-backbone")) bbm = atof(v);
        else if (!strcmp(a, "--lr-decoder")) dlm = atof(v);
        else if (!strcmp(a, "--aug-inv")) augv = atof(v);
        else if (!strcmp(a, "--aug-illum")) augl = atof(v);
        else if (!strcmp(a, "--aug-blank")) augb = atof(v);
        else if (!strcmp(a, "--aug-crush")) augcr = atof(v);
        else if (!strcmp(a, "--aug-crush-elastic")) augcre = atof(v);
        else if (!strcmp(a, "--label-smooth")) lsm = atof(v);
        else if (!strcmp(a, "--upres")) upf = v;
        else if (!strcmp(a, "--up-every")) upk = atoi(v);
        else if (!strcmp(a, "--up-w")) upw = atof(v);
        else if (!strcmp(a, "--up-grad")) upg = atof(v);
        else if (!strcmp(a, "--seed")) seed ^= (uint64_t)atoll(v) * 0x2545F4914F6CDD1Dull;
        else if (!strcmp(a, "--det")) det = atoi(v);
        else return fprintf(stderr, "mega ft: unknown %s\n", a), 2;
    }
    const double tstart = now();
    ftitem *it = nullptr;   /* (grown as lines come: a fixed 64 dropped every item past the 64th without a word, 12-13..12-17) */
    int nit = 0, ni = 0, nexcl = 0, npend = 0;
    char *al = nullptr;   /* (OUTDIR/allow.txt: every source's verdict) */
    size_t al_n = 0;
    double wsum = 0;
    FILE *f = fopen(argv[3], "r");
    if (!f) return fprintf(stderr, "mega ft: cannot read %s\n", argv[3]), 1;
    for (char ln[4096]; fgets(ln, sizeof ln, f);) {
        if (ln[0] == '#' || ln[0] == '\n') continue;
        char nm[64], ctp[1024], tgp[1024], cfp[1024], enc[16], src[512] = "-", why[512];
        double w;
        if (sscanf(ln, "%63s %1023s %1023s %1023s %lf %15s %511s", nm, ctp, tgp, cfp, &w, enc, src) < 6) return fprintf(stderr, "mega ft: bad line: %s", ln), 1;
        {   /* (the prize data filter: data/allowed.tsv, src/allow.c) */
            const int av = allow_check(src, why, sizeof why);
            al = realloc(al, al_n + 1200), al_n += (size_t)snprintf(al + al_n, 1200, "item\t%s\t%s\t%s\t%s\n", nm, allow_name(av), src, why);
            if (av == ALLOW_EXCLUDED) { fprintf(stderr, "mega ft: allow: %s EXCLUDED (%s): %s\n", nm, src, why), nexcl++; continue; }
            if (av == ALLOW_PENDING) fprintf(stderr, "mega ft: allow: WARNING %s uses a pending source: %s\n", nm, why), npend++;
        }
        if (ni == nit && !(it = realloc(it, sizeof *it * (size_t)(nit = nit ? 2 * nit : 64)))) return fprintf(stderr, "mega ft: out of memory\n"), 1;
        ftitem *t = &it[ni];
        memset(t, 0, sizeof *t);
        snprintf(t->name, sizeof t->name, "%s", nm), t->w = w, t->irt = !strcmp(enc, "irt");
        if (!(t->ct = nt_arr_open(ctp)) || !(t->tg = nt_arr_open(tgp)) || (strcmp(cfp, "-") && !(t->cf = nt_arr_open(cfp))))
            return fprintf(stderr, "mega ft: %s: %s\n", nm, nt_data_error()), 1;
        nt_arr_shape(t->ct, t->shape);
        if (ft_scan(t)) return 1;
        fprintf(stderr, "mega ft: %s: %lld x %lld x %lld, %lld target blocks, weight %g (%s)\n", nm, (long long)t->shape[0], (long long)t->shape[1],
                (long long)t->shape[2], (long long)t->nb, w, enc);
        if (t->nb && t->shape[0] >= S && t->shape[1] >= S && t->shape[2] >= S) wsum += w, ni++;
        else fprintf(stderr, "mega ft: %s: skipped (no targets, or smaller than %lld)\n", nm, (long long)S);
    }
    fclose(f);
    if (!ni) return fprintf(stderr, "mega ft: no items\n"), 1;
    fprintf(stderr, "mega ft: %d items used, %d excluded, %d pending\n", ni, nexcl, npend);
    mkdir(out, 0777);
    mega_set_base(ckpt);
    {   /* (the base's source; the up-res pairs' are checked where they load) */
        char why[512];
        const char *bs = getenv("MEGA_BASE_SRC");   /* (MEGA_BASE_SRC: a base whose source is not its net's, e.g. base:dinovol for wsmb on DINOVOL) */
        if (!bs) bs = mega_wsm() ? "base:wsm2" : "base:dg";
        const int av = allow_check(bs, why, sizeof why);
        al = realloc(al, al_n + 1200), al_n += (size_t)snprintf(al + al_n, 1200, "base\t%s\t%s\t%s\t%s\n", ckpt, allow_name(av), bs, why);
        if (av == ALLOW_EXCLUDED) return fprintf(stderr, "mega ft: allow: the base %s is EXCLUDED: %s\n", bs, why), 1;
        if (av == ALLOW_PENDING) fprintf(stderr, "mega ft: allow: WARNING the base uses a pending source: %s\n", why), npend++;
    }
    {   /* (OUTDIR/base.txt: the net its checkpoints hold, for mega infer and later rounds) */
        char bp[1100];
        snprintf(bp, sizeof bp, "%s/base.txt", out);
        FILE *bf = fopen(bp, "w");
        const char *nmz = getenv("MEGA_NORM");
        if (bf) fprintf(bf, "%s%s\n", mega_base_name(), nmz && !strcmp(nmz, "mad") ? " mad" : ""), fclose(bf);
        fprintf(stderr, "mega ft: base %s%s\n", (const char *[]){"dg (dino_guided ResEnc)", "wsm2 (the full winding surface model v2 + ink head)",
                "wsmb (WSM v2 backbone + mega's arm B decoder, ink head)"}[mega_wsm()],
                mega_wsm() ? (bbm != 1 ? ", backbone lr x the --lr-backbone factor" : "") : "");
    }
    const int64_t n = S * S * S, nb = (int64_t)B * n;
    ftfill F = {.it = it, .ni = ni, .B = B, .wsum = wsum, .augi = augi, .augrc = augrc, .augdeg = augdeg, .augv = augv, .augl = augl, .augb = augb, .augcr = augcr, .augcre = augcre, .S = S, .tmp = malloc(sizeof(float) * (size_t)n),
                .nz = malloc(sizeof(float) * (size_t)n), .u = malloc((size_t)n),
                .uc = malloc((size_t)n)};
    if (augcr > 0) {   /* (MEGA_CRUSH_WORKERS, default 8: each crop takes ~1-4 s on one core, mostly the crush columns) */
        const char *cw = getenv("MEGA_CRUSH_WORKERS");
        F.crw = cw && atoi(cw) > 0 ? atoi(cw) : 8, F.crn = 2 * F.crw, F.crseed = seed ^ 0xC2B2AE3D27D4EB4Full;
        F.crs = calloc((size_t)F.crn, sizeof *F.crs), F.crth = calloc((size_t)F.crw, sizeof *F.crth);
        if (!F.crs || !F.crth) return fprintf(stderr, "mega ft: --aug-crush: out of memory\n"), 1;
        for (int i = 0; i < F.crn; i++)
            for (int j = 0; j < 4; j++)
                if (!(F.crs[i].b[j] = malloc((size_t)n))) return fprintf(stderr, "mega ft: --aug-crush: out of memory\n"), 1;
        pthread_mutex_init(&F.crmu, nullptr), pthread_cond_init(&F.crcv, nullptr);
        for (int i = 0; i < F.crw; i++) pthread_create(&F.crth[i], nullptr, ft_crworker, &F);
        fprintf(stderr, "mega ft: --aug-crush %g (augmentations' deform: crush p 1 (squash 1.1..1.5, void 0.25..0.7), elastic p %g; lat 2;"
                " kept at >= 90 %% inside the item; %d workers)\n", augcr, augcre, F.crw);
    }
    for (int s2 = 0; s2 < 2; s2++)
        F.x[s2] = malloc(sizeof(float) * (size_t)nb), F.t[s2] = malloc(sizeof(float) * (size_t)nb), F.m[s2] = malloc(sizeof(float) * (size_t)nb);
    pthread_mutex_init(&F.mu, nullptr), pthread_cond_init(&F.cv, nullptr);
    const resenc_cfg *c = &RESENC_DINO_GUIDED;
    nt_opt opt[3] = {0};   /* (by wsm_group: new parameters at the lr, the WSM backbone at --lr-backbone x, WSM's decoder at --lr-decoder x
                              (wsmb; 1 for wsm2); the last two's moments are not checkpointed: a resume restarts them) */
    const double gm[3] = {1, mega_wsm() ? bbm : 1, mega_wsm() == 2 ? dlm : 1};
    uppair *UP = nullptr;
    int nup = upf ? up_load(upf, &UP) : 0;
    if (nup < 0) return 1;
    int kup = 0;
    for (int i = 0; i < nup; i++) {   /* (the prize filter on the up-res pairs: excluded ones dropped) */
        char why[512];
        const int av = allow_check(UP[i].src, why, sizeof why);
        al = realloc(al, al_n + 1200), al_n += (size_t)snprintf(al + al_n, 1200, "upres\t%s\t%s\t%s\t%s\n", UP[i].dir, allow_name(av), UP[i].src, why);
        if (av == ALLOW_EXCLUDED) fprintf(stderr, "mega ft: allow: up-res pair %s EXCLUDED (%s): %s\n", UP[i].dir, UP[i].src, why), nexcl++;
        else {
            if (av == ALLOW_PENDING) fprintf(stderr, "mega ft: allow: WARNING up-res pair %s uses a pending source: %s\n", UP[i].dir, why), npend++;
            UP[kup++] = UP[i];
        }
    }
    nup = kup;
    {   /* (OUTDIR/allow.txt: what this run used and left out, for the submission's training-data list) */
        char ap[1100];
        snprintf(ap, sizeof ap, "%s/allow.txt", out);
        FILE *af = fopen(ap, "a");
        if (af) fprintf(af, "# mega ft %s: %d excluded, %d pending (src/allow.c, data/allowed.tsv)\n%s", out, nexcl, npend, al ? al : ""), fclose(af);
        fprintf(stderr, "mega ft: allow: %d item(s) or pair(s) excluded, %d pending%s (%s)\n", nexcl, npend,
                npend ? ": WARNING this run uses pending sources and its checkpoints are not for a submission" : "", ap);
        free(al);
    }
    if (upf && mega_wsm() != 2) return fprintf(stderr, "mega ft: --upres needs the wsmb base\n"), 1;
    float *ux = nup ? malloc(sizeof(float) * (size_t)(S * S * S)) : nullptr, *ut = nup ? malloc(sizeof(float) * 256 * 256 * 256) : nullptr;
    uint8_t *uu = nup ? malloc((size_t)(S * S * S)) : nullptr;
    uint64_t urs = seed ^ 0xA5A5A5A5u;
    if (nup) {
        int nw = 0;
        for (int i = 0; i < nup; i++) nw += UP[i].ns;
        fprintf(stderr, "mega ft: up-res: %d pairs, %d windows; every %d steps, weight %g, gradient term %g\n", nup, nw, upk, upw, upg);
    }
    char rp[1024];
    int64_t step0 = ft_newest(out, rp, sizeof rp);
    int loaded = 0;
    signal(SIGTERM, ft_on_term), signal(SIGINT, ft_on_term);
    status_open("ft", nullptr);
    status_line("start", "\"of\": %lld, \"cfg\": {\"side\": %lld, \"batch\": %d, \"lr\": %g, \"items\": %d, \"ckpt\": \"%s\", \"resume\": %lld}", (long long)steps,
                (long long)S, B, lr0, ni, ckpt, (long long)(step0 > 0 ? step0 : 0));
    const double topen = now() - tstart;
    double tlast = now(), tck = now(), lsum = 0, usum = 0, twait = 0, tsave = 0, tfirst = 0, tsteps = 0, tup = 0;
    int64_t lnum = 0, unum = 0, st = step0 > 0 ? step0 : 0, ki = 0, nis = 0, nus = 0;
    seed ^= (uint64_t)st * 0x9E3779B97F4A7C15ull;
    F.seed = seed;
    pthread_t prod;
    if (getenv("MEGA_CRUSH_DUMP") && augcr > 0)   /* (MEGA_CRUSH_DUMP=DIR: one batch's crushed crops written there, then exit: a CPU check) */
        _exit(ft_fill(&F, F.x[0], F.t[0], F.m[0]) ? 1 : 0);   /* (_exit: the workers are still running) */
    pthread_create(&prod, nullptr, ft_producer, &F);
    char last[1024] = "";
    for (int64_t k = 0; st < steps && (until < 0 || st < until) && !FT_TERM; st++, k++) {
        /* a step: ink (a producer batch) or, every --up-every steps, up-res (one pair window); the first step both (every parameter made) */
        const int dou = nup && k % upk == 0, doi = !dou || k == 0;
        const int slot = (int)(ki & 1);
        const double tw0 = now();
        if (doi) {
            pthread_mutex_lock(&F.mu);
            while (!F.ready[slot]) pthread_cond_wait(&F.cv, &F.mu);
            const int ferr = F.err;
            pthread_mutex_unlock(&F.mu);
            if (ferr) return 1;
        }
        const double ts0 = now();
        if (k) twait += ts0 - tw0;
        float *x = F.x[slot], *t = F.t[slot], *m = F.m[slot];
        int32_t zyx[3] = {0};
        if (dou) {
            const int pi = (int)(rng(&urs) % (uint64_t)nup), j = (int)(rng(&urs) % (uint64_t)UP[pi].ns);
            up_sample(&UP[pi], j, S, &urs, ux, uu, ut, zyx);
        }
        const double lr = st < warm ? lr0 * (double)(st + 1) / (double)warm
                                    : lr1 + 0.5 * (lr0 - lr1) * (1 + cos(M_PI * (double)(st - warm) / (double)(steps > warm ? steps - warm : 1)));
        nt_step_begin();
        nt h[RESENC_MAXH], l = nullptr, lu = nullptr;
        if (doi) {
            MEGA_NO_INK = 0;
            resenc_forward(c, nt_input(NT_F32, 5, (int64_t[]){B, 1, S, S, S}, x), h);
            nt tt = nt_input(NT_F32, 5, (int64_t[]){B, 1, S, S, S}, t), mm = nt_input(NT_F32, 4, (int64_t[]){B, S, S, S}, m);   /* (mask [N][spatial]) */
            if (lsm > 0)   /* --label-smooth L: the BCE term's target t (1 - L) + L / 2 (ink_9um's 0.5: 0.25 .. 0.75), the Dice term's t as it is */
                l = nt_add(nt_soft_bce_dice(h[0], nt_adds(nt_muls(tt, 1 - lsm), lsm / 2), mm, 1.0, 0.0), nt_soft_bce_dice(h[0], tt, mm, 0.0, 1.0));
            else l = nt_soft_bce_dice(h[0], tt, mm, 1.0, 1.0);
        }
        if (dou) {
            MEGA_NO_INK = 1;
            resenc_forward(c, nt_input(NT_F32, 5, (int64_t[]){1, 1, S, S, S}, ux), h);
            lu = nt_muls(up_loss(mega_uphr(mega_wsm_dec(), zyx), nt_input(NT_F32, 5, (int64_t[]){1, 1, 256, 256, 256}, ut), upg), upw);
            MEGA_NO_INK = 0;
        }
        const int np = resenc_params(nullptr, nullptr);
        nt *p = malloc(sizeof *p * (size_t)np), *g = malloc(sizeof *g * (size_t)np), *pg[3], *gg[3];
        resenc_params(p, nullptr);
        int ng[3] = {0};
        for (int q = 0; q < 3; q++) pg[q] = malloc(sizeof(nt) * (size_t)np), gg[q] = malloc(sizeof(nt) * (size_t)np);
        for (int i = 0; i < np; i++) {
            const int q = mega_wsm() ? wsm_group(i) : 0;
            pg[q][ng[q]++] = p[i];
        }
        if (!opt[0].n)
            for (int q = 0; q < 3; q++)
                if (ng[q]) nt_opt_init(&opt[q], NT_ADAMW, ng[q], pg[q]), opt[q].lr = lr0 * gm[q], opt[q].wd = 1e-4;
        if (!loaded) {
            if (step0 > 0) {
                if (nt_load_opt(rp, &opt[0])) return fprintf(stderr, "mega ft: cannot resume from %s\n", rp), 1;
                fprintf(stderr, "mega ft: resumed from %s (step %lld)\n", rp, (long long)step0);
                snprintf(last, sizeof last, "%s", rp);
            } else if (strlen(ckpt) > 4 && !strcmp(ckpt + strlen(ckpt) - 4, ".nwc")) {   /* a mega ft checkpoint (M5's rounds): its weights, a fresh optimiser */
                if (nt_load(ckpt)) return fprintf(stderr, "mega ft: %s: cannot load\n", ckpt), 1;
                fprintf(stderr, "mega ft: started from %s (weights; the optimiser fresh)\n", ckpt);
            } else if (mega_wsm()) {
                if (wsm_load_torch(ckpt)) return 1;
            } else if (nt_load_pt(ckpt, "ema_model", nullptr) != np - resenc_ctprior()) return fprintf(stderr, "mega ft: %s: not every parameter loaded\n", ckpt), 1;
            loaded = 1;
        }
        for (int q = 0; q < 3; q++) opt[q].lr = lr * gm[q];
        float loss = 0, lossu = 0;
        nt lt = l && lu ? nt_add(l, lu) : l ? l : lu;
        if (l) nt_out(l, &loss);
        if (lu) nt_out(lu, &lossu);
        nt_grad(lt, np, p, g);
        int jg[3] = {0};
        for (int i = 0; i < np; i++) {
            const int q = mega_wsm() ? wsm_group(i) : 0;
            gg[q][jg[q]++] = g[i];
        }
        for (int q = 0; q < 3; q++)
            if (ng[q]) nt_opt_step(&opt[q], gg[q]);
        free(p), free(g);
        for (int q = 0; q < 3; q++) free(pg[q]), free(gg[q]);
        nt_step_end();
        if (det) printf("det %lld: crop %016llx loss %a up-res %a\n", (long long)st + 1, doi ? (unsigned long long)ft_hash(x, t, m, B * S * S * S) : 0ull, (double)loss, (double)lossu);
        if (k < 3) {   /* (each program's memory plan: the first step's, then an ink and an up-res one) */
            const nt_mem_info mi = nt_mem_last();
            fprintf(stderr, "mega ft: step %lld (%s) memory: live peak %.2f GB, arena %.2f GB, parameters %.2f GB, budget %.2f GB, host %.2f GB; "
                    "%d recomputed, %d offloaded (+%.3f s)\n", (long long)k, dou && doi ? "ink + up-res" : dou ? "up-res" : "ink", (double)mi.live / 1e9,
                    (double)mi.arena / 1e9, (double)mi.params / 1e9, (double)mi.budget / 1e9, (double)mi.host / 1e9, mi.recompute, mi.offload, mi.extra_s);
        }
        if (!k) tfirst = now() - tw0;
        else if (dou) tup += now() - ts0, nus++;
        else tsteps += now() - ts0, nis++;
        if (doi) {
            pthread_mutex_lock(&F.mu);
            F.ready[slot] = 0;
            pthread_cond_broadcast(&F.cv);
            pthread_mutex_unlock(&F.mu);
            ki++;
            lsum += loss, lnum++;
        }
        if (dou) usum += lossu, unum++;
        if (now() - tlast >= 60 || st + 1 == steps) {
            status_line("step", "\"step\": %lld, \"of\": %lld, \"loss\": {\"total\": %.6g, \"upres\": %.6g}, \"lr\": %.3g", (long long)(st + 1), (long long)steps,
                        lnum ? lsum / (double)lnum : 0.0, unum ? usum / (double)unum : 0.0, lr);
            printf("step %lld loss %.5f%s lr %.3g\n", (long long)(st + 1), lnum ? lsum / (double)lnum : 0.0, "", lr);
            if (unum) printf("step %lld upres %.5f\n", (long long)(st + 1), usum / (double)unum);
            fflush(stdout);
            tlast = now(), lsum = 0, lnum = 0, usum = 0, unum = 0;
        }
        if (now() - tck >= 60 * ckmin) {
            char pth[1024];
            snprintf(pth, sizeof pth, "%s/ft-%08lld.nwc", out, (long long)(st + 1));
            const double tv = now();
            if (nt_save_opt(pth, &opt[0])) return fprintf(stderr, "mega ft: cannot write %s\n", pth), 1;
            if (last[0]) remove(last);
            snprintf(last, sizeof last, "%s", pth), tck = now(), tsave += tck - tv;
        }
    }
    pthread_mutex_lock(&F.mu);
    F.stop = 1;
    pthread_cond_broadcast(&F.cv);
    pthread_mutex_unlock(&F.mu);
    pthread_join(prod, nullptr);
    if (F.crw) {
        pthread_mutex_lock(&F.crmu);
        F.crstop = 1;
        pthread_cond_broadcast(&F.crcv);
        pthread_mutex_unlock(&F.crmu);
        for (int i = 0; i < F.crw; i++) pthread_join(F.crth[i], nullptr);
    }
    if (loaded) {
        char pth[1024];
        snprintf(pth, sizeof pth, "%s/ft-%08lld.nwc", out, (long long)st);
        if (strcmp(pth, last)) {
            const double tv = now();
            if (nt_save_opt(pth, &opt[0])) return fprintf(stderr, "mega ft: cannot write %s\n", pth), 1;
            if (last[0]) remove(last);
            tsave += now() - tv;
        }
        if (npend) fprintf(stderr, "mega ft: allow: WARNING this run used %d pending source(s) (OUTDIR/allow.txt): not for a submission\n", npend);
        printf("mega ft wall: %.1f s: items %.1f s, first step %.1f s (load + compile), %lld ink steps %.1f s (%.3f s a step), %lld up-res steps %.1f s (%.3f s a step), data wait %.1f s, saves %.1f s\n",
               now() - tstart, topen, tfirst, (long long)nis, tsteps, nis ? tsteps / (double)nis : 0.0, (long long)nus, tup, nus ? tup / (double)nus : 0.0, twait, tsave);
        printf("mega ft: %lld steps, %s\n", (long long)st, pth);
        status_line("end", "\"step\": %lld, \"msg\": \"%s\"", (long long)st, pth);
    }
    return 0;
}

/* inference's precision: data/prec-infer.set (a7da's S2: fp8 on the decoder and the deep encoder stages, bf16 on the stem, the
   high-res stages and the skips; within the user's 0.003 AUC rule, frag5's windows -13% vs bf16). Its sites go by index, so it holds
   a key ("# key nwc=SHA net=HASH": nwc's sha, the net's shape and MEGA_INFER_GRAPH, bumped when teacher_run's graph changes): on a mismatch (another nwc or net) data/prec-infer-any.set (every activation e4m3, -8%, also
   accepted) instead. NWC_PREC_SET set already wins; MEGA_INFER_PREC=bf16 keeps nwc's default (and attention's). */
static void net_key(char *want, size_t wn)
{
    const resenc_cfg *c = &RESENC_DINO_GUIDED;   /* (the net's shape: FNV-1a over its stages, widths, blocks, strides and heads) */
    uint64_t h = 1469598103934665603ull;
    const int v[] = {c->ns, c->dconv, c->nheads, MEGA_INFER_GRAPH};
    for (size_t i = 0; i < sizeof v / sizeof *v; i++) h = (h ^ (uint64_t)(uint32_t)v[i]) * 1099511628211ull;
    for (int i = 0; i < RESENC_MAXS; i++) h = (((((h ^ (uint64_t)(uint32_t)c->feat[i]) * 1099511628211ull) ^ (uint64_t)(uint32_t)c->blocks[i]) * 1099511628211ull) ^ (uint64_t)(uint32_t)c->stride[i]) * 1099511628211ull;
    for (int i = 0; i < RESENC_MAXH; i++) h = (h ^ (uint64_t)(uint32_t)c->hout[i]) * 1099511628211ull;
    if (mega_wsm()) h = (h ^ 0x77736d32u) * 1099511628211ull;   /* (the WSM net: another graph, so dg's sites never apply to it) */
    snprintf(want, wn, "# key nwc=%s net=%016llx", NWC_SHA, (unsigned long long)h);
}
static void infer_prec(int argc, char **argv)
{
    const char *e = getenv("MEGA_INFER_PREC");
    if (e && !strcmp(e, "bf16")) return;
    setenv("NWC_ATTN_FP8", "1", 0);   /* (attention in fp8 too: a7da, 2026-12-15, w4deg-s7 and b4up s7 within 0.003 of bf16 on frag6 / p4h /
                                         frag5 with the ViT GEMMs bf16; 0.297 vs 0.383 s a window bf16. NWC_ATTN_FP8=0 turns it off) */
    /* the up-convolutions' channels in voxel order, the concats' fp8 writers reading the skips' stored codes, buffers of 100 MB or
       more bf16: 0.248 -> 0.234 s a window on a 5060 Ti (vast job 1550), the output no further from bf16's */
    setenv("MEGA_UPCM", "1", 0), setenv("NWC_QCAT_WIDE", "1", 0), setenv("NWC_STORE_BF16", "100", 0);
    if (getenv("NWC_PREC_SET")) return;
    char x[1024], want[128], ln[256];
    const ssize_t k = readlink("/proc/self/exe", x, sizeof x - 64);
    if (k <= 0) return;
    x[k] = 0;
    char *sl = strrchr(x, '/');
    if (!sl) return;
    strcpy(sl, "/../data/prec-infer.set");   /* (build/mega -> data/) */
    if (access(x, R_OK) && !access("data/prec-infer.set", R_OK) && getcwd(x, sizeof x - 64))
        strcat(x, "/data/prec-infer.set");   /* (a binary copied out of the tree, run from a mega checkout) */
    net_key(want, sizeof want);
    long long tile = 256;   /* (the set's "index" line is this graph's at the default tile: another tile's graph has other site sizes, so
                               nwc refuses its "#i" lines; such a run takes prec-infer-any.set) */
    for (int i = 2; i + 1 < argc; i++)
        if (!strcmp(argv[i], "--tile")) tile = atoll(argv[i + 1]);
    FILE *f = tile == 256 ? fopen(x, "r") : nullptr;
    int ok = 0, keyed = 0;
    while (f && fgets(ln, sizeof ln, f)) {
        if (strncmp(ln, "# key ", 6)) continue;
        keyed = 1, ln[strcspn(ln, "\n")] = 0, ok = !strcmp(ln, want);
    }
    if (f) fclose(f);
    if (!f || (keyed && !ok)) {
        fprintf(stderr, "mega: %s %s (want \"%s\"): data/prec-infer-any.set instead\n", x, tile != 256 ? "holds tile 256's sites" : f ? "is keyed to another graph" : "missing", want);
        strcpy(strrchr(x, '/'), "/prec-infer-any.set");
        if (access(x, R_OK)) {   /* (nwc's default here is bf16: a copied binary ran bf16 silently, a7da's jobs 668 / 671) */
            fprintf(stderr, "mega: %s missing (neither beside the binary nor under ./data): no fp8 precision set; run from a mega checkout, "
                            "set NWC_PREC_SET, or MEGA_INFER_PREC=bf16 to run bf16\n", x);
            exit(2);
        }
    }
    setenv("NWC_PREC_SET", x, 1);
}

int main(int argc, char **argv)
{
    status_argv(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "netkey")) {   /* (the key line data/prec-infer.set needs for this build) */
        char k[128];
        net_key(k, sizeof k);
        return puts(k), 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "infer")) mega_set_base(argv[2]);   /* (before infer_prec: the key names the base) */
    if (argc >= 2 && (!strcmp(argv[1], "box") || !strcmp(argv[1], "infer"))) infer_prec(argc, argv);
    if (argc >= 3 && !strcmp(argv[1], "scanstat")) {   /* (mega scanstat ZARR [Z Y X]: the whole-scan statistics infer / infer2 / ft2 use, and the field at a voxel) */
        nt_arr *a = nt_arr_open(argv[2]);
        scanstat s;
        if (!a || scanstat_get(a, argv[2], &s)) return fprintf(stderr, "mega scanstat: %s: failed\n", argv[2]), 1;
        printf("papyrus > %d mu %.2f sd %.2f; > 0 %.2f / %.2f; field %.3f..%.3f%s\n", s.t, s.mu, s.sd, s.mu0, s.sd0, (double)s.fmin, (double)s.fmax,
               s.src ? " (its source scan)" : "");
        int64_t sh[3];
        nt_arr_shape(a, sh);
        if (argc >= 6) printf("field at %s %s %s: %.4f\n", argv[3], argv[4], argv[5], (double)scanstat_field(&s, sh[0], atof(argv[3]), atof(argv[4]), atof(argv[5])));
        return 0;
    }
    if (argc >= 2 && !strcmp(argv[1], "wscan")) return cmd_wscan(argc, argv);   /* (mega wscan ZARR [UM]: ZARR.wscan.txt from the array itself) */
    if (argc >= 2 && !strcmp(argv[1], "cmp")) return cmd_cmp(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "box")) return cmd_box(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "bench")) return cmd_bench(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "pair")) return cmd_pair(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "feed")) return cmd_feed(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "infer")) return cmd_infer(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "sheetink")) return cmd_sheetink(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "sheets")) return cmd_sheets(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "wsmref")) return cmd_wsmref(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "wsmcmp")) return cmd_wsmcmp(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "wsmc")) return cmd_wsmc(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "wsmw")) return cmd_wsmw(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "wsmlink")) return cmd_wsmlink(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "wsmreal")) return cmd_wsmreal(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "wsmtrain")) return cmd_wsmtrain(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "afvref")) return cmd_afvref(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "afv")) return cmd_afv(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "wsm")) return cmd_wsm(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "atlasref")) return cmd_atlasref(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "atlas")) return cmd_atlas(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "upinfer")) return cmd_upinfer(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "ft")) return cmd_ft(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "aug2test")) return cmd_aug2test(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "unet2")) return cmd_unet2(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "distill")) return cmd_distill(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "ft2")) return cmd_ft2(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "ft2test")) return cmd_ft2test(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "infer2")) return cmd_infer2(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "diloco")) return cmd_diloco(argc, argv);
    fprintf(stderr, "usage: mega cmp|box|bench|pair ... (see src/mega.c)\n");
    return 2;
}
