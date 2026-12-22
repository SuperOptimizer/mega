/* mega2's student (src/unet2.c) outside fine-tuning: `mega unet2` (a build / timing check) and, next, `mega distill` (S1). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nt.h"
#include "mega.h"
#include "unet2.h"

/* mega unet2 [P (64)] [steps (3)] [--infer]: the student at 1 x P^3 on random u8-like input: its parameters, then steps of
   training (AdamW; MSE of the heads to 0, a stand-in) or of inference, the wall time of each */
int cmd_unet2(int argc, char **argv)
{
    int64_t P = argc > 2 ? atoll(argv[2]) : 64;
    const int steps = argc > 3 ? atoi(argv[3]) : 3, infer = argc > 4 && !strcmp(argv[4], "--infer");
    if (P % 32) return fprintf(stderr, "mega unet2: P %lld (a multiple of 32)\n", (long long)P), 2;
    const int64_t n = P * P * P;
    float *x = nt_host_alloc((size_t)n * sizeof *x), *l = nt_host_alloc(sizeof *l);
    uint64_t r = 88172645463325252ull;
    for (int64_t i = 0; i < n; i++) r ^= r << 13, r ^= r >> 7, r ^= r << 17, x[i] = (float)((double)(r >> 11) / 9007199254740992.0 * 2 - 1);
    nt_mega2_out o;
    nt_step_begin();
    (void)unet2_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, x), &o);
    nt_step_end();
    const int np = unet2_params(nullptr, nullptr);
    nt *p = malloc(sizeof *p * (size_t)np), *g = malloc(sizeof *g * (size_t)np);
    unet2_params(p, nullptr);
    printf("mega unet2: %d tensors, %.2fM parameters, P %lld, %s\n", np, (double)unet2_count() / 1e6, (long long)P, infer ? "inference" : "training");
    fflush(stdout);
    nt_opt opt = {0};
    if (!infer) nt_opt_init(&opt, NT_ADAMW, np, p), opt.lr = 1e-4;
    for (int s = 0; s < steps; s++) {
        const double t0 = now();
        nt_step_begin();
        nt h = unet2_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, x), &o);
        nt L = nt_mean_all(nt_square(h));
        if (!infer) nt_grad(L, np, p, g), nt_opt_step(&opt, g);
        nt_out(L, l);
        nt_step_end();
        printf("step %d: loss %.6g, %.1f ms\n", s + 1, (double)*l, (now() - t0) * 1e3);
        fflush(stdout);
    }
    if (!infer) nt_opt_free(&opt);
    free(p), free(g);
    nt_free_all();
    return 0;
}

/* ======== mega distill: S1 (docs/plan-mega2.md): the student distilled from WSM v2 on fine (~2.4 um) crops ========
   mega distill WSM.pt.zst OUTDIR [--p P (256)] [--steps N (20000)] [--lr LR (3e-4)] [--workers W (4)] [--block BH (512)]
                [--reuse R (16)] [--sources TSV (data/sslsources.tsv)] [--seed S] [--log BOXES.log] [--wh WH (1)] [--eval E (500)]
                [--cache DIR (OUTDIR/cache: each source's level-5 candidates)] [--prep 1 (fill the cache and stop: CPU only)]
   Samples: a fine scan's crop (sslsources fine=1: level 0, or level 1 of a 1.129 um scan) cut from a block of BH^3 (fetched from
   the open-data bucket chunk by chunk, every block checked by build/reserved -r and logged first; R crops a block):
     view a: the crop trilinear on the 4x grid of a 9.362 um grid, P^3 (~2.34 um voxels)
     view b: view a mean-pooled 4^3 (T = P / 4 voxels of 9.362 um a side), then M1's gaussian + noise (data/degmodel-v1.json) to u8
     view c: view b trilinear x4 (in the graph; sr4 later)
   The teacher, frozen: WSM v2 (resenc.c, MEGA_BASE wsm2) on view b: its patch tokens (T/8 a side = the student's level 5, P/32)
   and its band / Q / phase heads (T^3, trilinear x4 to P^3). The student on view a (even steps) or c (odd): loss = 1 - the mean
   cosine of its level-5 tokens (a 384 -> 480 projection, m2.dproj) to the teacher's + WH x (BCE of the sheet head to sigmoid(band)
   + MSE of the 5 Q heads to Q + the band-weighted MSE of the phase heads (cos, sin) to WSM's demodulated phase). Scrolls
   PHerc0814 / PHerc1667 (the ink harness's) are never trained on: every E steps the held-out loss and token cosine over a FIXED
   held set (--held N, 64; 12-19): N views of those scrolls made once at the start from a constant seed (16 blocks, N/16 views each:
   the same set in every eval, run and resume with the same bank and P), so evals compare across steps and checkpoints (Phase A's
   random 20 a time swung .59-.79 in token cosine); the set lives in OUTDIR/held (zstd), read one view at a time. --ring N (2): the
   loader's ring slots per split. --held 0: the old E/50 fresh samples a time. --evalonly: OUTDIR/last.nwc's held
   eval, then exit (no training, no checkpoint): score saved checkpoints on the same set. --aug I,R,L,V,B (0.5,0.3,0.3,0,0; "0" all off): aug2's intensity / RandConv / illumination / inversion /
   blank-box probabilities on the student's input only (the teacher sees view b clean; no flips, no deform yet: the deform comes with
   nwc's nt_sample3), view a at 2.4 um (RandConv dilation 4..8, gain nodes every 256) and view c before its x4 at 9.362 um (1..2, 64);
   the held-out loss is unaugmented. --dv FILE (tools/dvprefix.py's DinoVol g256 compassrope, dv.* names): DinoVol as a second
   frozen teacher on view b (mad_norm'd): + WDV (--wdv, 1) x (1 - the token cosine through a second projection, m2.dproj2).
   OUTDIR/d-<step>.nwc every --save S steps (2000) and at the end (weights + optimiser; the teacher's are in it too). */
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#include <libgen.h>
#include "resenc.h"
#include "aug2.h"
#include "nt_data.h"
#include "volcomp.h"
#include <zstd.h>
#include <sys/stat.h>

typedef struct {
    char name[96], scroll[48], scan[32], url[512], url5[512];
    int hl, held;
    double hum;
    int64_t shp[3], zmax, zex0, zex1;
    int32_t *cand;   /* level-5 papyrus points (z y x) */
    int64_t ncand;
    float smu, ssd, smud, ssdd;   /* (--scanstat: the scan's whole-scan papyrus mean / sd, raw and as M1 degrades it; tools/bankstat.py) */
    int shas;
} dsrc;
typedef struct { uint8_t *a, *b; int held; float mu, sd, mud, sdd; } dsamp;
static dsrc *DS;
static int NDS;
static int64_t DP = 256, DT = 64, DBH = 512;
static int DR = 16;
static char DRES[1200], DLOG[1200], DCACHE[1200];
/* --blocks DIR: the blocks read from a local bank (DIR/index.tsv "k name held", DIR/bK.zarr: DBH^3 u8, volcomp q1) instead of fetched
   from the sources' buckets - the fetch was 2.5-6.3 s of worker time a sample (curl per 128^3 chunk; P256, 4-8 workers, desk 12-18)
   and the step waited on it. --make-blocks N fills DIR (resumable): N blocks by dblock's own rules (papyrus, reserved, zex, z max),
   one in 16 from the held split */
static char DBANK[1200];
static int *DBSI, *DBHELD, NBK;
static int DDV;   /* (--dv: DinoVol the second teacher) */
/* --scanstat TSV (user 12-19: the next phase, S2 and inference normalise by whole-scan statistics; docs/plan-mega2.md "Normalisation"):
   tools/bankstat.py's table (name ... mu sd ... mu_d sd_d). The student's input is x = (u8 - mu) / sd with its block's scan's stats:
   view a mu / sd, view c (from the degraded view b) mu_d / sd_d; the held set alike. Without it: each view's own foreground z-score
   (dnorm / unet2_norm, Phase A's). A source of the bank with no row is refused. Checkpoints carry the mode: m2.meta.norm (unet2.h) */
static int DSCN;
static double DNM[4];   /* (the sample in the step: mu_a, sd_a, mu_c, sd_c; set by the trainer before dprep / dgraph) */
static void dset(const dsamp *s) { DNM[0] = s->mu, DNM[1] = s->sd, DNM[2] = s->mud, DNM[3] = s->sdd; }
static int dscan_load(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) return fprintf(stderr, "mega distill: --scanstat %s: cannot read\n", path), -1;
    char ln[1024], nm[128];
    int n = 0;
    while (fgets(ln, sizeof ln, f)) {
        if (ln[0] == '#') continue;
        double c[13];
        if (sscanf(ln, "%127s %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf", nm, &c[0], &c[1], &c[2], &c[3], &c[4], &c[5], &c[6], &c[7], &c[8], &c[9],
                   &c[10], &c[11], &c[12]) != 14) continue;
        for (int i = 0; i < NDS; i++)
            if (!strcmp(DS[i].name, nm)) DS[i].smu = (float)c[6], DS[i].ssd = (float)c[7], DS[i].smud = (float)c[11], DS[i].ssdd = (float)c[12], DS[i].shas = 1, n++;
    }
    fclose(f);
    printf("mega distill: whole-scan normalisation (--scanstat %s): %d sources\n", path, n);
    return 0;
}
static void *dcand_w(void *arg);
static void dthin(dsrc *s, const char *cp);
static pthread_mutex_t dmu = PTHREAD_MUTEX_INITIALIZER, dlogmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t dcv = PTHREAD_COND_INITIALIZER, dcv2 = PTHREAD_COND_INITIALIZER;
enum { DQ = 6 };
static dsamp DQB[2][DQ];   /* (ring per split: 0 train, 1 held) */
/* --ring N (2, at most DQ): the ring's slots per split. Each slot is a view a (P^3 u8: 1.07 GB at P1024); 6 slots of both splits
   were 13 GB of host at P1024 while a worker makes a sample in ~3 s and a step takes ~10 s (12-19). DHELDW 0: a fixed held set
   (--held) is evaluated from disk, so worker 0 serves training too (it filled a held ring nobody read: 6.5 GB at P1024, and idle) */
static int DQN = 2, DHELDW = 1;
static int dqn[2], dqh[2];
static atomic_int dstop;
static atomic_llong dbytes, dblocks;
static atomic_llong dt_fetch, dt_res, dt_deg, dt_full, dsamples;   /* (the workers' time, us, by stage: block fetch, view a resample + view b box mean, degrade + u8, queue full) */

static uint64_t dxs(uint64_t *s) { *s ^= *s << 13, *s ^= *s >> 7, *s ^= *s << 17; return *s; }
/* chunk (k) of level url (raw 128^3 u8) into dst; 0 absent (zeros), 1 read, -1 failed */
static int dchunk(const char *url, const int64_t k[3], uint8_t *dst)
{
    char cmd[1400];
    snprintf(cmd, sizeof cmd, "curl -s --retry 3 -w '%%{http_code}' -o - '%s/%lld/%lld/%lld'", url, (long long)k[0], (long long)k[1], (long long)k[2]);
    for (int t = 0; t < 4; t++) {
        FILE *f = popen(cmd, "r");
        if (!f) continue;
        static const size_t N = 128 * 128 * 128;
        uint8_t *buf = malloc(N + 8);
        const size_t got = fread(buf, 1, N + 8, f);
        pclose(f);
        if (got == 3 && (!memcmp(buf, "404", 3) || !memcmp(buf, "403", 3))) return free(buf), memset(dst, 0, N), 0;
        if (got == N + 3 && !memcmp(buf + N, "200", 3)) return memcpy(dst, buf, N), free(buf), 1;
        free(buf);
    }
    return -1;
}
typedef struct { const char *url; int64_t (*ks)[3]; int nk; atomic_int next; uint8_t *v; int64_t o[3], n; atomic_int bad; } dfetch;
static void *dfetch_w(void *arg)
{
    dfetch *f = arg;
    uint8_t *c = malloc(128 * 128 * 128);
    for (int i; (i = atomic_fetch_add(&f->next, 1)) < f->nk;) {
        const int64_t *k = f->ks[i];
        const int r = dchunk(f->url, k, c);
        if (r < 0) { atomic_store(&f->bad, 1); continue; }
        dbytes += r ? 128 * 128 * 128 : 0;
        for (int64_t z = 0; z < 128; z++)
            for (int64_t y = 0; y < 128; y++) {
                const int64_t gz = k[0] * 128 + z - f->o[0], gy = k[1] * 128 + y - f->o[1], gx = k[2] * 128 - f->o[2];
                if (gz < 0 || gz >= f->n || gy < 0 || gy >= f->n) continue;
                for (int64_t x = 0; x < 128; x++)
                    if (gx + x >= 0 && gx + x < f->n) f->v[(gz * f->n + gy) * f->n + gx + x] = c[(z * 128 + y) * 128 + x];
            }
    }
    free(c);
    return nullptr;
}
/* the n^3 box at o of a level (aligned or not), 8 curl threads; 0, or -1 */
static int dbox(const char *url, const int64_t o[3], int64_t n, uint8_t *v)
{
    dfetch f = {.url = url, .v = v, .n = n};
    memcpy(f.o, o, sizeof f.o);
    const int64_t a0 = o[0] / 128, a1 = (o[0] + n - 1) / 128, b0 = o[1] / 128, b1 = (o[1] + n - 1) / 128, c0 = o[2] / 128, c1 = (o[2] + n - 1) / 128;
    f.ks = malloc(sizeof *f.ks * (size_t)((a1 - a0 + 1) * (b1 - b0 + 1) * (c1 - c0 + 1)));
    for (int64_t a = a0; a <= a1; a++)
        for (int64_t b = b0; b <= b1; b++)
            for (int64_t c = c0; c <= c1; c++) f.ks[f.nk][0] = a, f.ks[f.nk][1] = b, f.ks[f.nk][2] = c, f.nk++;
    memset(v, 0, (size_t)(n * n * n));
    pthread_t th[8];
    for (int i = 0; i < 8; i++) pthread_create(&th[i], nullptr, dfetch_w, &f);
    for (int i = 0; i < 8; i++) pthread_join(th[i], nullptr);
    free(f.ks);
    return atomic_load(&f.bad) ? -1 : 0;
}
/* dbox in one curl process (--parallel, connections kept): a popen per chunk (two forks and a TLS handshake each) put the bank2 pod's
   load at 340 with 48 workers and its S3 rate down 6x. tmp is a directory of the caller's; 0, or -1 */
static int dbox1(const char *url, const int64_t o[3], int64_t n, uint8_t *v, const char *tmp)
{
    const int64_t a0 = o[0] / 128, a1 = (o[0] + n - 1) / 128, b0 = o[1] / 128, b1 = (o[1] + n - 1) / 128, c0 = o[2] / 128, c1 = (o[2] + n - 1) / 128;
    char cfg[1300], cmd[1500], fn[1400], ln[1600];
    snprintf(cfg, sizeof cfg, "%s/curl.cfg", tmp);
    FILE *f = fopen(cfg, "w");
    if (!f) return -1;
    for (int64_t a = a0; a <= a1; a++)
        for (int64_t b = b0; b <= b1; b++)
            for (int64_t c = c0; c <= c1; c++)
                fprintf(f, "url = \"%s/%lld/%lld/%lld\"\noutput = \"%s/%lld.%lld.%lld\"\n", url, (long long)a, (long long)b, (long long)c, tmp, (long long)a,
                        (long long)b, (long long)c);
    fclose(f);
    memset(v, 0, (size_t)(n * n * n));
    snprintf(cmd, sizeof cmd, "curl -s --parallel --parallel-max 16 --retry 3 -K '%s' -w '%%{http_code} %%{filename_effective}\\n'", cfg);
    f = popen(cmd, "r");
    if (!f) return -1;
    static const size_t N = 128 * 128 * 128;
    uint8_t *c = malloc(N);
    int bad = 0, got = 0;
    while (fgets(ln, sizeof ln, f)) {
        int code = 0;
        long long a, b, d;
        if (sscanf(ln, "%d %1399s", &code, fn) != 2) continue;
        const char *bn = strrchr(fn, '/');
        if (!bn || sscanf(bn + 1, "%lld.%lld.%lld", &a, &b, &d) != 3) { bad = 1; continue; }
        got++;
        if (code == 404 || code == 403) { unlink(fn); continue; }
        FILE *g = code == 200 ? fopen(fn, "rb") : nullptr;
        const size_t r = g ? fread(c, 1, N, g) : 0;
        if (g) fclose(g);
        unlink(fn);
        if (r != N) { bad = 1; continue; }
        dbytes += (long long)N;
        for (int64_t z = 0; z < 128; z++)
            for (int64_t y = 0; y < 128; y++) {
                const int64_t gz = a * 128 + z - o[0], gy = b * 128 + y - o[1], gx = d * 128 - o[2];
                if (gz < 0 || gz >= n || gy < 0 || gy >= n) continue;
                for (int64_t x = 0; x < 128; x++)
                    if (gx + x >= 0 && gx + x < n) v[(gz * n + gy) * n + gx + x] = c[(z * 128 + y) * 128 + x];
            }
    }
    pclose(f);
    free(c);
    return bad || got != (int)((a1 - a0 + 1) * (b1 - b0 + 1) * (c1 - c0 + 1)) ? -1 : 0;
}
static int djson_shape(const char *url, int64_t shp[3])
{
    char cmd[1200], buf[4096];
    snprintf(cmd, sizeof cmd, "curl -sf --retry 3 '%s/.zarray'", url);
    FILE *f = popen(cmd, "r");
    if (!f) return -1;
    const size_t n = fread(buf, 1, sizeof buf - 1, f);
    pclose(f);
    buf[n] = 0;
    const char *p = strstr(buf, "\"shape\"");
    if (!p || !(p = strchr(p, '['))) return -1;
    return sscanf(p, "[ %lld , %lld , %lld", (long long *)&shp[0], (long long *)&shp[1], (long long *)&shp[2]) == 3 ? 0 : -1;
}
/* MEGA_P4HOLD=1: the old Paris 4 hold-outs (its other scans, the harness band = sslsources zex, p4h's z +-512). Default off: user
   12-18, "lets only hold out the 1/3 of the ink prize scrolls. literally everything else is fair game" - the reserved third
   (build/reserved -r, zmax) is the only exclusion; Paris 4 scores are optimistic. */
static int p4hold(void) { static int v = -1; if (v < 0) { const char *e = getenv("MEGA_P4HOLD"); v = e && *e == '1'; } return v; }
/* reserved -r on a level-0 box, logged; 1 ok */
static int dreserved_ok(const dsrc *s, const int64_t b0[3], const int64_t b1[3])
{
    char cmd[2600];
    snprintf(cmd, sizeof cmd, "echo '%s %s %lld %lld %lld %lld %lld %lld' | '%s' -r -l '%s' - > /dev/null 2>&1", s->scroll, s->scan, (long long)b0[0], (long long)b0[1],
             (long long)b0[2], (long long)b1[0], (long long)b1[1], (long long)b1[2], DRES, DLOG);
    pthread_mutex_lock(&dlogmu);
    const int r = system(cmd);
    pthread_mutex_unlock(&dlogmu);
    return r == 0;
}
static char DPLAN[1024];   /* (--make-plan FILE: below) */
static int DMK_N;   /* (--make-blocks N: below) */
static int dsources(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) return fprintf(stderr, "mega distill: cannot read %s\n", path), -1;
    char ln[4096];
    while (fgets(ln, sizeof ln, f)) {
        if (ln[0] == '#') continue;
        char *fld[16] = {0}, *sv = nullptr;
        int k = 0;
        for (char *t = strtok_r(ln, "\t\n", &sv); t && k < 16; t = strtok_r(nullptr, "\t\n", &sv)) fld[k++] = t;
        if (k < 13 || strcmp(fld[12], "1") || atof(fld[3]) < 1.0) continue;
        /* (the p4h / harness rule protects Paris 4's physical region, so every scan imaging it: the other Paris 4 scans are out
           wholly until they are registered to 20260411134726 - then their registered z ranges instead; main, 12-18) */
        if (p4hold() && !strncmp(fld[0], "PHercParis4-", 12) && strcmp(fld[0], "PHercParis4-20260411134726")) continue;
        DS = realloc(DS, sizeof *DS * (size_t)(NDS + 1));
        dsrc *s = &DS[NDS];
        memset(s, 0, sizeof *s);
        snprintf(s->name, sizeof s->name, "%s", fld[0]), snprintf(s->scroll, sizeof s->scroll, "%s", fld[1]), snprintf(s->scan, sizeof s->scan, "%s", fld[2]);
        const double um = atof(fld[3]);
        s->hl = um > 2.0 ? 0 : 1, s->hum = um * (1 << s->hl);
        snprintf(s->url, sizeof s->url, "%s/%d", fld[6], s->hl);
        s->zmax = atoll(fld[9]), s->zex0 = atoll(fld[10]), s->zex1 = atoll(fld[11]);
        s->held = !strcmp(s->scroll, "PHerc0814") || !strcmp(s->scroll, "PHerc1667");
        snprintf(s->url5, sizeof s->url5, "%s/5", fld[6]);
        NDS++;
    }
    fclose(f);
    pthread_t th[16];
    const int nt_ = NDS < 16 ? NDS : 16;
    if (*DPLAN)   /* (a plan's blocks need no candidates: the plan has the positions) */
        for (int i = 0; i < NDS; i++) DS[i].ncand = 100;
    else {
        for (int i = 0; i < nt_; i++) pthread_create(&th[i], nullptr, dcand_w, nullptr);
        for (int i = 0; i < nt_; i++) pthread_join(th[i], nullptr);
    }
    int k = 0;
    for (int i = 0; i < NDS; i++) {
        dsrc *s = &DS[i];
        if (s->ncand < 100) { fprintf(stderr, "mega distill: %s: no shape or no papyrus at level 5, skipped\n", s->name); continue; }
        /* (a view's crop is H = ceil(DT 9.362 / hum) + 2 block voxels: a source finer than the block allows can never yield a view (at P512,
           the 2.215 / 2.258 um scans: H 532-543 > 512), and its blocks used to be fetched and retried forever - compiler #16, 12-19. Bank
           making (--make-blocks / --make-plan) keeps every source: the block size is the bank's) */
        const int64_t H = (int64_t)ceil((double)DT * 9.362 / s->hum) + 2;
        if (!DMK_N && !*DPLAN && H > DBH) {
            fprintf(stderr, "mega distill: %s (%s, %.3f um): a P%lld view needs %lld^3 block voxels, --block is %lld: source dropped\n", s->name,
                    s->held ? "held" : "train", s->hum, (long long)DP, (long long)H, (long long)DBH);
            continue;
        }
        printf("mega distill: source %s (%s, %.3f um, level %d): %lld candidates\n", s->name, s->held ? "held" : "train", s->hum, s->hl, (long long)s->ncand);
        DS[k++] = *s;
    }
    fflush(stdout);
    int nh = 0;
    for (int i = 0; i < k; i++) nh += DS[i].held;
    if (k && !nh && !DMK_N && !*DPLAN) return fprintf(stderr, "mega distill: no held source left at P%lld with --block %lld (raise --block)\n", (long long)DP, (long long)DBH), -1;
    return NDS = k;
}
static void dcand(dsrc *s, int idx)
{
    if (djson_shape(s->url, s->shp)) return;
    char cp[1400];
    snprintf(cp, sizeof cp, "%s/cand-%s.i32", DCACHE, s->name);
    FILE *cf = fopen(cp, "rb");
    if (cf) {
        fseek(cf, 0, SEEK_END);
        const long L = ftell(cf);
        fseek(cf, 0, SEEK_SET);
        s->ncand = L / 12, s->cand = malloc((size_t)L);
        if (fread(s->cand, 1, (size_t)L, cf) != (size_t)L) s->ncand = 0;
        fclose(cf);
        dthin(s, cp);
        return;
    }
    {
        /* level-5 papyrus points: 12 random non-empty level-5 chunks below zmax, voxels over the median of their foreground */
        const char *u5 = s->url5;
        int64_t s5[3];
        if (djson_shape(u5, s5)) return;
        const int64_t zl = s5[0] < s->zmax / 32 ? s5[0] : s->zmax / 32, nc[3] = {(zl + 127) / 128, (s5[1] + 127) / 128, (s5[2] + 127) / 128};
        uint64_t r = 0x5ca1ab1eull + (uint64_t)idx * 7919;
        uint8_t *c = malloc(128 * 128 * 128);
        int got = 0;
        int64_t hist[256] = {0}, nfg = 0;
        int64_t (*keep)[3] = malloc(sizeof *keep * 12);
        uint8_t **kv = malloc(sizeof *kv * 12);
        for (int t = 0; t < 120 && got < 12 && nc[0] > 0; t++) {
            const int64_t k[3] = {(int64_t)(dxs(&r) % (uint64_t)nc[0]), (int64_t)(dxs(&r) % (uint64_t)nc[1]), (int64_t)(dxs(&r) % (uint64_t)nc[2])};
            if (dchunk(u5, k, c) != 1) continue;
            int64_t nz = 0;
            for (int64_t i = 0; i < 128 * 128 * 128; i++) nz += c[i] != 0;
            if (nz < 128 * 128 * 128 / 5) continue;
            for (int64_t i = 0; i < 128 * 128 * 128; i++) if (c[i]) hist[c[i]]++, nfg++;
            memcpy(keep[got], k, sizeof k), kv[got] = malloc(128 * 128 * 128), memcpy(kv[got], c, 128 * 128 * 128), got++;
        }
        int med = 1;
        for (int64_t acc = 0; med < 255 && (acc += hist[med]) < nfg / 2; med++) {}
        for (int g = 0; g < got; g++)
            for (int64_t i = 0; i < 128 * 128 * 128; i++) {
                const int64_t z = keep[g][0] * 128 + i / (128 * 128);
                if (kv[g][i] > med && z < zl) {
                    if (!(s->ncand & 1023)) s->cand = realloc(s->cand, sizeof *s->cand * 3 * (size_t)(s->ncand + 1024));
                    s->cand[3 * s->ncand] = (int32_t)z, s->cand[3 * s->ncand + 1] = (int32_t)(keep[g][1] * 128 + i / 128 % 128),
                    s->cand[3 * s->ncand + 2] = (int32_t)(keep[g][2] * 128 + i % 128), s->ncand++;
                }
            }
        for (int g = 0; g < got; g++) free(kv[g]);
        free(kv), free(keep), free(c);
        if (s->ncand >= 100 && (cf = fopen(cp, "wb"))) fwrite(s->cand, 12, (size_t)s->ncand, cf), fclose(cf);
        dthin(s, cp);
    }
}
static void dthin(dsrc *s, const char *cp)   /* at most 200k candidates (an even stride), the cache rewritten so */
{
    enum { MAXC = 200000 };
    if (s->ncand <= MAXC) return;
    const int64_t st = (s->ncand + MAXC - 1) / MAXC;
    int64_t k = 0;
    for (int64_t i = 0; i < s->ncand; i += st, k++) memmove(s->cand + 3 * k, s->cand + 3 * i, 12);
    s->ncand = k;
    FILE *cf = fopen(cp, "wb");
    if (cf) fwrite(s->cand, 12, (size_t)k, cf), fclose(cf);
}
static atomic_int dcand_next;
static void *dcand_w(void *arg)
{
    (void)arg;
    for (int i; (i = atomic_fetch_add(&dcand_next, 1)) < NDS;) dcand(&DS[i], i);
    return nullptr;
}
/* a block: a random papyrus point of a source of the split, the block aligned to chunks around it, z within the readable range;
   reserved-checked, then fetched */
static int dblock(int held, uint64_t *r, int *si, int64_t o[3], uint8_t *v)
{
    if (NBK > 0) {
        for (int t = 0; t < 1000; t++) {
            const int k = (int)(dxs(r) % (uint64_t)NBK);
            if (DBHELD[k] != held) continue;
            char p[1300];
            snprintf(p, sizeof p, "%s/b%05d.zarr", DBANK, k);
            nt_arr *a = nt_arr_open(p);
            if (!a) continue;
            nt_arr_cache(a, 0);
            const int bad = nt_arr_read(a, (int64_t[]){0, 0, 0, DBH, DBH, DBH}, NT_D_U8, v);
            nt_arr_close(a);
            if (bad) continue;
            *si = DBSI[k], o[0] = o[1] = o[2] = 0;
            dblocks++, dbytes += DBH * DBH * DBH;
            return 0;
        }
        return -1;
    }
    for (int t = 0; t < 200; t++) {
        const int i = (int)(dxs(r) % (uint64_t)NDS);
        const dsrc *s = &DS[i];
        if (s->held != held) continue;
        const int64_t L0 = 1 << s->hl, f5 = 32 / L0;
        const int32_t *c = s->cand + 3 * (int64_t)(dxs(r) % (uint64_t)s->ncand);
        for (int a = 0; a < 3; a++) {
            int64_t p = (int64_t)c[a] * f5 - DBH / 2;
            p = p < 0 ? 0 : p > s->shp[a] - DBH ? s->shp[a] - DBH : p;
            o[a] = p / 128 * 128;
        }
        if (o[0] < 0 || o[1] < 0 || o[2] < 0) continue;
        const int64_t b0[3] = {o[0] * L0, o[1] * L0, o[2] * L0}, b1[3] = {(o[0] + DBH) * L0, (o[1] + DBH) * L0, (o[2] + DBH) * L0};
        if (b1[0] > s->zmax || (p4hold() && s->zex1 > 0 && b1[0] > s->zex0 && b0[0] < s->zex1)) continue;
        /* (and the p4h ink-eval box's z, 64512-65024 of that scan, with tools/p4native.py's 512 guard: sslsources' zex is the
           harness band only, so distill could read p4h's CT - found 12-18) */
        if (p4hold() && strstr(s->name, "PHercParis4-20260411134726") && b1[0] > 64512 - 512 && b0[0] < 65024 + 512) continue;
        if (!dreserved_ok(s, b0, b1)) continue;
        if (dbox(s->url, o, DBH, v)) continue;
        int64_t nz = 0;
        for (int64_t k = 0; k < DBH * DBH * DBH; k += 97) nz += v[k] != 0;
        if (nz * 97 < DBH * DBH * DBH / 3) continue;
        *si = i;
        dblocks++;
        return 0;
    }
    return -1;
}
/* views a (P^3 u8) and b (T^3 u8) of a crop of block v at a random place; -1 when b is mostly masked */
static int dviews(const uint8_t *v, double hum, uint64_t *r, uint8_t *a, uint8_t *b, double *af, float *bf, float *tmp)
{
    const double s = 9.362 / hum, sp = s / 4;   /* (block voxels a view-a voxel) */
    const int64_t H = (int64_t)ceil((double)DT * s) + 2, P = DP, T = DT;
    if (H > DBH) return -1;
    const double org[3] = {(double)(dxs(r) % (uint64_t)(DBH - H + 1)), (double)(dxs(r) % (uint64_t)(DBH - H + 1)), (double)(dxs(r) % (uint64_t)(DBH - H + 1))};
    const double z0[3] = {0, 0, 0};
    const double tr0 = now();
    /* (view a straight to u8 and its 4^3 box sums into af (T^3 doubles): no P^3 float cube, 12-19) */
    feed_resample_u8box(v, DBH, 1.0, z0, org, sp, P, a, af);   /* (block-voxel units: point k at org + (k + 1/2) sp - 1/2) */
    int64_t nz = 0;
    for (int64_t i = 0; i < T * T * T; i++) bf[i] = (float)(af[i] / 64), nz += af[i] > 32;
    const double tr1 = now();
    dt_res += (long long)((tr1 - tr0) * 1e6);
    if (nz < T * T * T * 6 / 10) return -1;
    feed_degrade(bf, T, r, b, tmp);
    dt_deg += (long long)((now() - tr1) * 1e6);
    return 0;
}
static int dbank_load(void)
{
    char p[1300], line[512], nm[128];
    snprintf(p, sizeof p, "%s/index.tsv", DBANK);
    FILE *f = fopen(p, "r");
    if (!f) return fprintf(stderr, "mega distill: --blocks %s: no index.tsv\n", DBANK), -1;
    int k, h, n = 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "%d\t%127s\t%d", &k, nm, &h) == 3 && k >= n) n = k + 1;
    DBSI = malloc(sizeof *DBSI * (size_t)(n + 1)), DBHELD = malloc(sizeof *DBHELD * (size_t)(n + 1));
    for (int i = 0; i < n; i++) DBSI[i] = -1, DBHELD[i] = -1;
    rewind(f);
    int ok = 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "%d\t%127s\t%d", &k, nm, &h) == 3)
            for (int i = 0; i < NDS; i++)
                if (!strcmp(DS[i].name, nm)) { DBSI[k] = i, DBHELD[k] = h, ok++; break; }
    fclose(f);
    NBK = n;
    for (int i = 0; i < n && DSCN; i++)
        if (DBSI[i] >= 0 && !DS[DBSI[i]].shas) return fprintf(stderr, "mega distill: --scanstat: no row for %s (block %d): run tools/bankstat.py on the bank\n", DS[DBSI[i]].name, i), -1;
    int nh = 0;
    for (int i = 0; i < n; i++) nh += DBHELD[i] == 1;
    printf("mega distill: block bank %s: %d blocks (%d held) of %lld^3, of %d sources\n", DBANK, ok, nh, (long long)DBH, NDS);
    return ok > 0 && nh > 0 ? 0 : -1;
}
static atomic_int dmk_next;
/* --make-plan FILE (tools/bank2.py plan's plan.tsv: k name held level z y x, HR-level voxels) --plan-k0 K0 --plan-k1 K1: the bank's
   blocks k in [K0, K1) of that plan instead of dblock's draws (bank2's builders on pods: no python there, 12-19). A block under half
   foreground is listed in DIR/drop.txt; index.tsv lines carry the plan row (distill reads its first three fields). */
static int DPK0, DPK1 = -1, DPN;
static struct { int k, held, level, si; int64_t o[3]; } *DPR;
static int dplan_load(void)
{
    FILE *f = fopen(DPLAN, "r");
    if (!f) return fprintf(stderr, "mega distill: --make-plan %s: cannot read\n", DPLAN), -1;
    char ln[512], nm[128];
    int k, h, l, miss = 0;
    long long z, y, x;
    while (fgets(ln, sizeof ln, f)) {
        if (sscanf(ln, "%d\t%127s\t%d\t%d\t%lld\t%lld\t%lld", &k, nm, &h, &l, &z, &y, &x) != 7 || k < DPK0 || (DPK1 >= 0 && k >= DPK1)) continue;
        int si = -1;
        for (int i = 0; i < NDS; i++)
            if (!strcmp(DS[i].name, nm)) { si = i; break; }
        if (si < 0 || DS[si].hl != l) { miss++; continue; }
        DPR = realloc(DPR, sizeof *DPR * (size_t)(DPN + 1));
        DPR[DPN].k = k, DPR[DPN].held = h, DPR[DPN].level = l, DPR[DPN].si = si, DPR[DPN].o[0] = z, DPR[DPN].o[1] = y, DPR[DPN].o[2] = x, DPN++;
    }
    fclose(f);
    printf("mega distill: plan %s: %d blocks in [%d, %d)%s\n", DPLAN, DPN, DPK0, DPK1, miss ? " (some rows' sources missing: skipped)" : "");
    if (miss) fprintf(stderr, "mega distill: plan: %d rows with no source of that name and level\n", miss);
    return DPN > 0 ? 0 : -1;
}
static uint64_t DMK_SEED;
static pthread_mutex_t dmk_mu = PTHREAD_MUTEX_INITIALIZER;
static void *dbank_make_w(void *arg)
{
    (void)arg;
    uint8_t *v = malloc((size_t)(DBH * DBH * DBH)), *c = malloc(128 * 128 * 128), *e = malloc(VOLCOMP_ENCODE_BOUND);
    const int64_t nc = DBH / 128;
    for (int k, i; (i = atomic_fetch_add(&dmk_next, 1)) < (DPN ? DPN : DMK_N);) {
        k = DPN ? DPR[i].k : i;
        char p[1300], q[1400];
        snprintf(p, sizeof p, "%s/b%05d.zarr", DBANK, k);
        snprintf(q, sizeof q, "%s/.zarray", p);
        if (!access(q, R_OK)) continue;   /* (done before: resumed) */
        uint64_t r = DMK_SEED * 0x9e3779b97f4a7c15ull + (uint64_t)k * 0xbf58476d1ce4e5b9ull + 1;
        int si = -1;
        const int held = DPN ? DPR[i].held : k % 16 == 0;
        if (DPN) {
            si = DPR[i].si;
            /* (S3 answers some chunks with errors under ~128 curls (8% of blocks on the first pod): 5 tries, backing off; a block that
               still fails goes to drop.txt as "fetch", so its shard completes and a later pass can take it) */
            int fb = 1;
            char tmp[1300];
            snprintf(tmp, sizeof tmp, "%s/.f%05d", DBANK, k);
            mkdir(tmp, 0755);
            for (int t = 0; t < 5 && (fb = dbox1(DS[si].url, DPR[i].o, DBH, v, tmp)); t++) sleep((unsigned)(10 * (t + 1)));
            snprintf(q, sizeof q, "%s/curl.cfg", tmp), unlink(q), rmdir(tmp);
            int64_t nz = 0;
            if (!fb) {
                dblocks++;
                for (int64_t j = 0; j < DBH * DBH * DBH; j++) nz += v[j] != 0;
            }
            if (fb || 2 * nz < DBH * DBH * DBH) {
                pthread_mutex_lock(&dmk_mu);
                snprintf(q, sizeof q, "%s/drop.txt", DBANK);
                FILE *df = fopen(q, "a");
                if (df) {
                    if (fb) fprintf(df, "%d\t%s\tfetch\n", k, DS[si].name);
                    else fprintf(df, "%d\t%s\tmasked %.2f\n", k, DS[si].name, (double)nz / (double)(DBH * DBH * DBH));
                    fclose(df);
                }
                pthread_mutex_unlock(&dmk_mu);
                if (fb) fprintf(stderr, "mega distill: block %d: fetch failed 5 times (drop.txt)\n", k);
                continue;
            }
        } else if (dblock(held, &r, &si, (int64_t[3]){0}, v)) { fprintf(stderr, "mega distill: block %d: none\n", k); continue; }
        mkdir(p, 0755);
        int bad = 0;
        for (int64_t a = 0; a < nc && !bad; a++)
            for (int64_t b = 0; b < nc && !bad; b++)
                for (int64_t d = 0; d < nc && !bad; d++) {
                    for (int64_t z = 0; z < 128; z++)
                        for (int64_t y = 0; y < 128; y++) memcpy(c + (z * 128 + y) * 128, v + ((a * 128 + z) * DBH + b * 128 + y) * DBH + d * 128, 128);
                    size_t n = 0;
                    snprintf(q, sizeof q, "%s/%lld.%lld.%lld", p, (long long)a, (long long)b, (long long)d);
                    FILE *f;
                    bad = volcomp_encode(c, 1.0f, e, VOLCOMP_ENCODE_BOUND, &n) != VOLCOMP_OK || !(f = fopen(q, "wb"));
                    if (!bad) bad = fwrite(e, 1, n, f) != n, fclose(f);
                }
        snprintf(q, sizeof q, "%s/.zarray", p);
        FILE *f = bad ? nullptr : fopen(q, "w");
        if (!f) { fprintf(stderr, "mega distill: block %d: cannot write %s\n", k, p); continue; }
        fprintf(f, "{\"zarr_format\": 2, \"shape\": [%lld, %lld, %lld], \"chunks\": [128, 128, 128], \"dtype\": \"|u1\", \"compressor\": {\"id\": \"volcomp\", \"q\": 1}, "
                   "\"fill_value\": 0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \".\"}\n", (long long)DBH, (long long)DBH, (long long)DBH);
        fclose(f);
        pthread_mutex_lock(&dmk_mu);
        snprintf(q, sizeof q, "%s/index.tsv", DBANK);
        if ((f = fopen(q, "a"))) {
            if (DPN) fprintf(f, "%d\t%s\t%d\t%d\t%lld\t%lld\t%lld\n", k, DS[si].name, held, DPR[i].level, (long long)DPR[i].o[0], (long long)DPR[i].o[1],
                             (long long)DPR[i].o[2]);
            else fprintf(f, "%d\t%s\t%d\n", k, DS[si].name, held);
            fclose(f);
        }
        pthread_mutex_unlock(&dmk_mu);
    }
    free(v), free(c), free(e);
    return nullptr;
}
static void *dworker(void *arg)
{
    const int id = (int)(intptr_t)arg, held = id == 0 && DHELDW;   /* (worker 0 serves the held-out split, unless the held set is fixed) */
    uint64_t r = 0x9e3779b97f4a7c15ull * (uint64_t)(id + 1) + 12345;
    uint8_t *v = malloc((size_t)(DBH * DBH * DBH));
    double *af = malloc(sizeof *af * (size_t)(DT * DT * DT));
    float *bf = malloc(sizeof *bf * (size_t)(DT * DT * DT)), *tmp = malloc(sizeof *tmp * (size_t)DBH);
    int si = -1, uses = 0;
    while (!atomic_load(&dstop)) {
        if (si < 0 || uses >= DR) {
            const double tf = now();
            if (dblock(held, &r, &si, (int64_t[3]){0}, v)) { fprintf(stderr, "mega distill: worker %d: no block\n", id); sleep(5); continue; }
            dt_fetch += (long long)((now() - tf) * 1e6);
            uses = 0;
        }
        uint8_t *a = malloc((size_t)(DP * DP * DP)), *b = malloc((size_t)(DT * DT * DT));
        int ok = -1;
        for (int t = 0; t < 8 && ok; t++) ok = dviews(v, DS[si].hum, &r, a, b, af, bf, tmp);
        uses++;
        if (ok) { free(a), free(b), uses = DR; continue; }
        const double tq = now();
        pthread_mutex_lock(&dmu);
        while (dqn[held] == DQN && !atomic_load(&dstop)) pthread_cond_wait(&dcv2, &dmu);
        dt_full += (long long)((now() - tq) * 1e6), dsamples++;
        DQB[held][(dqh[held] + dqn[held]++) % DQN] = (dsamp){a, b, held, DS[si].smu, DS[si].ssd, DS[si].smud, DS[si].ssdd};
        pthread_cond_broadcast(&dcv);
        pthread_mutex_unlock(&dmu);
    }
    free(v), free(af), free(bf), free(tmp);
    return nullptr;
}
static dsamp dtake(int held)
{
    pthread_mutex_lock(&dmu);
    while (!dqn[held]) pthread_cond_wait(&dcv, &dmu);
    dsamp s = DQB[held][dqh[held]];
    dqh[held] = (dqh[held] + 1) % DQN, dqn[held]--;
    pthread_cond_broadcast(&dcv2);
    pthread_mutex_unlock(&dmu);
    return s;
}
/* the fixed held set (--held): N views of the held split from a constant seed, made once in this thread and written to DIR/hK.zst
   (views a and b, zstd 1: lossless), one writer thread behind the maker; the evaluation reads one view at a time, the next one
   read ahead (dheld_get). In memory they were 1.07 GB a view at P1024: the default 64, 70 GB of host (12-19) */
static char DHDIR[1300];
static float (*DHM)[4];   /* (each held view's scan stats, mu / sd / mu_d / sd_d: the views are on disk, these are not) */
typedef struct { uint8_t *a, *b; int k, rc; } dhjob;
static void *dheld_put(void *arg)   /* (streamed: views a then b through one compressor, no staging copy) */
{
    dhjob *j = arg;
    char p[1400];
    snprintf(p, sizeof p, "%s/h%03d.zst", DHDIR, j->k);
    FILE *f = fopen(p, "wb");
    ZSTD_CStream *z = ZSTD_createCStream();
    const size_t no = ZSTD_CStreamOutSize();
    uint8_t *o = malloc(no);
    j->rc = -1;
    if (f && z && o && !ZSTD_isError(ZSTD_initCStream(z, 1))) {
        int bad = 0;
        const struct { const uint8_t *p; size_t n; } part[2] = {{j->a, (size_t)(DP * DP * DP)}, {j->b, (size_t)(DT * DT * DT)}};
        for (int s = 0; s < 2 && !bad; s++) {
            ZSTD_inBuffer in = {part[s].p, part[s].n, 0};
            while (in.pos < in.size && !bad) {
                ZSTD_outBuffer ob = {o, no, 0};
                bad |= ZSTD_isError(ZSTD_compressStream(z, &ob, &in)) || fwrite(o, 1, ob.pos, f) != ob.pos;
            }
        }
        for (size_t left = 1; left && !bad;) {
            ZSTD_outBuffer ob = {o, no, 0};
            left = ZSTD_endStream(z, &ob);
            bad |= ZSTD_isError(left) || fwrite(o, 1, ob.pos, f) != ob.pos;
        }
        j->rc = bad ? -1 : 0;
    }
    if (f && fclose(f)) j->rc = -1;
    ZSTD_freeCStream(z), free(o), free(j->a), free(j->b);
    return nullptr;
}
static int dheld_make(int n, const char *out)
{
    snprintf(DHDIR, sizeof DHDIR, "%s/held", out);
    DHM = calloc((size_t)n, sizeof *DHM);
    char d[1400];
    snprintf(d, sizeof d, "mkdir -p '%s'", DHDIR);
    if (system(d)) return -1;
    uint64_t r = 0x48454c4430313231ull;   /* (constant: the same set for every --seed) */
    uint8_t *v = malloc((size_t)(DBH * DBH * DBH));
    double *af = malloc(sizeof *af * (size_t)(DT * DT * DT));
    float *bf = malloc(sizeof *bf * (size_t)(DT * DT * DT)), *tmp = malloc(sizeof *tmp * (size_t)DBH);
    const int per = n >= 16 ? n / 16 : 1;
    int si = -1, k = 0, bad = 0;
    pthread_t wt;
    dhjob job;
    int pend = 0;
    for (int tries = 0; k < n && tries < 64 * n; tries++) {
        if (k % per == 0 || si < 0)
            if (dblock(1, &r, &si, (int64_t[3]){0}, v)) { si = -1; continue; }
        uint8_t *a = malloc((size_t)(DP * DP * DP)), *b = malloc((size_t)(DT * DT * DT));
        int ok = -1;
        for (int t = 0; t < 8 && ok; t++) ok = dviews(v, DS[si].hum, &r, a, b, af, bf, tmp);
        if (ok) { free(a), free(b), si = -1; continue; }
        if (pend) pthread_join(wt, nullptr), bad |= job.rc;
        DHM[k][0] = DS[si].smu, DHM[k][1] = DS[si].ssd, DHM[k][2] = DS[si].smud, DHM[k][3] = DS[si].ssdd;   /* (its scan's stats: --scanstat) */
        job = (dhjob){a, b, k++, 0};
        if (pthread_create(&wt, nullptr, dheld_put, &job)) dheld_put(&job), bad |= job.rc, pend = 0;
        else pend = 1;
    }
    if (pend) pthread_join(wt, nullptr), bad |= job.rc;
    free(v), free(af), free(bf), free(tmp);
    if (bad) return fprintf(stderr, "mega distill: held set: cannot write %s\n", DHDIR), -1;
    if (k < n) return fprintf(stderr, "mega distill: held set: %d of %d views\n", k, n), -1;
    return 0;
}
/* view k of the fixed held set into a (P^3) and b (T^3), streamed (no staging copy); 0, -1 */
static int dheld_read(int k, uint8_t *a, uint8_t *b)
{
    char p[1400];
    snprintf(p, sizeof p, "%s/h%03d.zst", DHDIR, k);
    FILE *f = fopen(p, "rb");
    ZSTD_DStream *z = ZSTD_createDStream();
    const size_t ni = ZSTD_DStreamInSize();
    uint8_t *ib = malloc(ni);
    int rc = -1;
    if (f && z && ib && !ZSTD_isError(ZSTD_initDStream(z))) {
        ZSTD_outBuffer ob[2] = {{a, (size_t)(DP * DP * DP), 0}, {b, (size_t)(DT * DT * DT), 0}};
        int s = 0, bad = 0;
        size_t got, ret = 1;
        while (!bad && (got = fread(ib, 1, ni, f)) > 0) {
            ZSTD_inBuffer in = {ib, got, 0};
            while (in.pos < in.size && !bad) {
                if (s < 2 && ob[s].pos == ob[s].size) s++;
                if (s == 2) { bad = 1; break; }   /* (more than a view holds) */
                ret = ZSTD_decompressStream(z, &ob[s], &in);
                bad |= ZSTD_isError(ret);
            }
        }
        for (int g = 0; !bad && ret != 0 && g < 64; g++) {   /* (output the decoder still holds once the input is read) */
            if (s < 2 && ob[s].pos == ob[s].size) s++;
            if (s == 2) { bad = 1; break; }
            ZSTD_inBuffer in = {ib, 0, 0};
            ret = ZSTD_decompressStream(z, &ob[s], &in);
            bad |= ZSTD_isError(ret);
        }
        rc = !bad && ret == 0 && ob[0].pos == ob[0].size && ob[1].pos == ob[1].size ? 0 : -1;
    }
    if (f) fclose(f);
    ZSTD_freeDStream(z), free(ib);
    return rc;
}
typedef struct { uint8_t *a, *b; int k, rc; } dhread;
static void *dheld_read_w(void *arg)
{
    dhread *q = arg;
    q->rc = dheld_read(q->k, q->a, q->b);
    return nullptr;
}
static nt dch(nt x, int64_t lo, int64_t hi)   /* channels lo..hi of [N][C][...] */
{
    int64_t st[5] = {0, lo, 0, 0, 0}, sp[5];
    for (int i = 0; i < 5; i++) sp[i] = nt_dim(x, i);
    sp[1] = hi;
    return nt_slice(x, st, sp);
}
static nt dup4(nt x) { return nt_upsample_linear(x, (int64_t[]){4 * nt_dim(x, 2), 4 * nt_dim(x, 3), 4 * nt_dim(x, 4)}, 0); }
/* fine z-planes [a, b) of dup4(x), from a coarse slab with one plane of margin each side: exact (align_corners 0, an integer
   factor), and no full-size upsampled tensor */
static nt dup4z(nt x, int64_t a, int64_t b)
{
    const int64_t nc = nt_dim(x, 2), ca = a / 4 - 1 > 0 ? a / 4 - 1 : 0, cb = (b + 3) / 4 + 1 < nc ? (b + 3) / 4 + 1 : nc;
    int64_t s0[5] = {0, 0, ca, 0, 0}, s1[5] = {nt_dim(x, 0), nt_dim(x, 1), cb, nt_dim(x, 3), nt_dim(x, 4)};
    nt u = dup4(nt_slice(x, s0, s1));
    int64_t f0[5] = {0, 0, a - 4 * ca, 0, 0}, f1[5] = {nt_dim(u, 0), nt_dim(u, 1), b - 4 * ca, nt_dim(u, 3), nt_dim(u, 4)};
    return nt_slice(u, f0, f1);
}
/* aug2_in's norm: unet2_norm's foreground z-score as x = (clamp(u, 0, 255) - mu) / sd */
static void dnorm(const uint8_t *u, int64_t n, double p[4])
{
    /* (from a histogram: the same sums - integers, exact in a double below 2^53 - at a third of the time; zeros add nothing, so the
       sums over all voxels are the foreground's) */
    int64_t c[4][256] = {{0}};
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) c[0][u[i]]++, c[1][u[i + 1]]++, c[2][u[i + 2]]++, c[3][u[i + 3]]++;
    for (; i < n; i++) c[0][u[i]]++;
    double s = 0, q = 0;
    for (int v = 1; v < 256; v++) {
        const double m = (double)(c[0][v] + c[1][v] + c[2][v] + c[3][v]);
        s += v * m, q += (double)v * v * m;
    }
    const int64_t k = n - (c[0][0] + c[1][0] + c[2][0] + c[3][0]);
    const double sa = s, qa = q;
    const int fg = k > 1000;
    const double nn = fg ? (double)k : (double)n, mu = (fg ? s : sa) / nn, sd = fmax(sqrt(fmax((fg ? q : qa) / nn - mu * mu, 0)), 1e-6);
    p[0] = 0, p[1] = 255, p[2] = mu, p[3] = 1 / sd;
}
/* the student's input [1][1][S][S][S] from a u8 view: x = (u - mu) / sd in the graph, mu and 1 / sd per sample as scalar inputs (one
   graph for every sample), not P^3 floats from the host (8.6 GB pinned at P1024, 12-19). dnorm's crop statistics today; a whole-scan
   (mu, sd) table plugs in here. ref: the view is unchanged until the step ends (a synchronous step) */
/* a u8 view's norm as aug2_in.norm (clamp lo, hi, mu, 1 / sd): the scan's whole-scan stats (--scanstat: DNM, set by dset) or the
   view's own foreground z-score (dnorm) */
static void dnormp(const uint8_t *u, int64_t n, int viewc, double p[4])
{
    if (DSCN) p[0] = 0, p[1] = 255, p[2] = DNM[2 * viewc], p[3] = DNM[2 * viewc + 1] > 0 ? 1 / fmax(DNM[2 * viewc + 1], 1) : 1;   /* (no sample yet: the first build's zeros; sd clamped to >= 1 u8 level) */
    else dnorm(u, n, p);
}
static nt dnorm_in(const uint8_t *u, int64_t S, int ref, int viewc)
{
    double p[4];
    dnormp(u, S * S * S, viewc, p);
    const float mu = (float)p[2], is = (float)p[3];
    const int64_t sh[5] = {1, 1, S, S, S};
    nt x = ref ? nt_input_ref(NT_U8, 5, sh, u) : nt_input(NT_U8, 5, sh, u);
    return nt_mul(nt_sub(x, nt_input(NT_F32, 0, nullptr, &mu)), nt_input(NT_F32, 0, nullptr, &is));
}
/* MEGA_GNORM=N: every N steps (and the first), the gradient and weight L2 norms per level of the student (parameters named
   m2.enc.L.* / m2.dec.L.*; the rest "other") and their ratio |g| / |w|: whether a level is learning (12-19: levels 0-1's 3^3
   weight gradients were corrupt at P >= 512 before nwc d727ed4) */
static int GNN, LRR, EV0;
static float *GNV;
static const char **GNM;
static void dgnorm_print(int step, int n)
{
    char key[64][16];
    double gs[64] = {0}, ws[64] = {0};
    int nk = 0;
    for (int i = 0; i < n; i++) {
        const char *nm = GNM[i], *q = !strncmp(nm, "m2.", 3) ? nm + 3 : nm;
        char k[16] = "other";
        if ((!strncmp(q, "enc.", 4) || !strncmp(q, "dec.", 4)) && q[4] >= '0' && q[4] <= '9') {
            int j = 0;
            while (j < 15 && q[j] && (j < 4 || q[j] != '.')) k[j] = q[j], j++;
            k[j] = 0;
        }
        int t = 0;
        while (t < nk && strcmp(key[t], k)) t++;
        if (t == nk && nk < 64) memcpy(key[nk++], k, sizeof k);
        if (t < 64) gs[t] += GNV[2 * i], ws[t] += GNV[2 * i + 1];
    }
    printf("gnorm step %d:", step);
    for (int t = 0; t < nk; t++) printf(" %s |g| %.3g |w| %.3g r %.2e;", key[t], sqrt(gs[t]), sqrt(ws[t]), sqrt(gs[t]) / fmax(sqrt(ws[t]), 1e-30));
    printf("\n");
    fflush(stdout);
}
static int DINREF;   /* (dgraph's u8 views by reference: the held evaluation's synchronous steps) */
/* 1 - the mean cosine of the student's tokens (o.tok [1][G^3][384] x proj -> 480) to a teacher's [1][480][G][G][G] */
static nt dtokloss(nt stok, nt proj, nt ttok, int64_t G3)
{
    nt sp = nt_matmul(stok, proj), tt = nt_transpose(nt_reshape(ttok, 3, (int64_t[]){1, 480, G3}), 1, 2);
    nt dot = nt_sum(nt_mul(sp, tt), 1u << 2, 0), ns = nt_sum(nt_square(sp), 1u << 2, 0), nt2 = nt_sum(nt_square(tt), 1u << 2, 0);
    return nt_adds(nt_neg(nt_mean_all(nt_mul(dot, nt_rsqrt(nt_adds(nt_mul(ns, nt2), 1e-12))))), 1);
}
/* the step's graph: the student on view a (va) or c (from vb), the teacher on vb; *Ltok / *Lhead; the loss. ac (null: none):
   aug2 on the student's input (ac[0] view a, ac[1] view c), from ua / ub (the views' u8) with seed aseed */
/* the frozen teachers' outputs (and with MEGA2_AUGSPLIT=1 aug2's input view), made by their own program (dprep) before the
   student's step and kept on the device in states the step reads: the teachers' activations and aug2's stay out of the student
   step's plan (distill P512 planned 15 GB with them in it, 2026-12-18). Small (the tokens and the T^3 head targets, ~8 MB at T 64)
   but for the aug view (P^3 floats; saved in the checkpoints too: hence behind a flag) */
static nt DS_TOK, DS_DV, DS_BD, DS_Q, DS_PHIC, DS_CS, DS_XA, DS_XC;
static int DAUGSPLIT = -1;
static void dkeep(nt *st, const char *name, nt v)
{
    if (!*st) {
        int64_t sh[8];
        for (int i = 0; i < nt_rank(v); i++) sh[i] = nt_dim(v, i);
        *st = nt_state(name, nt_rank(v), sh);
    }
    nt_assign(*st, nt_detach(v));
}
/* the teachers on vb (xt WSM's normalisation, xd DinoVol's, fg the foreground) and, with ac and the aug split, aug2 on the student's
   view (viewc: c from ub, else a from ua; seed aseed); its own program: the caller brackets it with nt_step_begin / end */
static void dprep(float *xt, float *fg, float *xd, int viewc, const aug2_cfg *ac, uint64_t aseed, const uint8_t *ua, const uint8_t *ub)
{
    const int64_t P = DP, T = DT;
    nt th[RESENC_MAXH], bd, Q, ph96, dph, phic, cs;
    resenc_forward(&RESENC_DINO_GUIDED, nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, xt), th);
    mega_wsm_heads(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, fg), &bd, &Q, &ph96, &dph, &phic, &cs);
    dkeep(&DS_TOK, "dst.tok", WSM_TOK), dkeep(&DS_BD, "dst.bd", bd), dkeep(&DS_Q, "dst.q", Q), dkeep(&DS_PHIC, "dst.phic", phic), dkeep(&DS_CS, "dst.cs", cs);
    if (DDV) dkeep(&DS_DV, "dst.dv", dinovol_tokens(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, xd)));
    if (ac && DAUGSPLIT) {
        const int64_t S = viewc ? T : P;
        const uint8_t *u = viewc ? ub : ua;
        aug2_in in = {.irt = 0};
        dnormp(u, S * S * S, viewc, in.norm);
        in.ct = in.tg = nt_input(NT_U8, 3, (int64_t[]){S, S, S}, u);
        nt xx, t_, m_;
        aug2_apply(&ac[viewc], aseed, nullptr, S, &in, &xx, &t_, &m_);
        dkeep(viewc ? &DS_XC : &DS_XA, viewc ? "dst.xc" : "dst.xa", xx);
    }
}
static double DTR[8];   /* (MEGA_DTRACE=1: the student trace's parts, seconds summed: dnorm, u8 input, aug2, forward, losses, grad, opt, outs) */
static nt dgraph(float *xa, float *xb, float *xt, float *fg, int viewc, nt proj, double wh, nt *Ltok, nt *Lhead, const aug2_cfg *ac,
                 uint64_t aseed, const uint8_t *ua, const uint8_t *ub, float *xd, nt proj2, double wdv, nt *Ldv)
{
    (void)xa, (void)xb, (void)xt, (void)fg, (void)xd;
    const int64_t P = DP, T = DT;
    nt x;
    if (ac && DAUGSPLIT) x = viewc ? dup4(DS_XC) : DS_XA;
    else if (ac) {
        const int64_t S = viewc ? T : P;
        const uint8_t *u = viewc ? ub : ua;
        aug2_in in = {.irt = 0};
        const double q0 = now();
        dnormp(u, S * S * S, viewc, in.norm);
        const double q1 = now();
        in.ct = in.tg = nt_input(NT_U8, 3, (int64_t[]){S, S, S}, u);
        const double q2 = now();
        nt xx, t_, m_;
        aug2_apply(&ac[viewc], aseed, nullptr, S, &in, &xx, &t_, &m_);
        DTR[0] += q1 - q0, DTR[1] += q2 - q1, DTR[2] += now() - q2;
        x = viewc ? dup4(xx) : xx;
    } else
        x = viewc ? dup4(dnorm_in(ub, T, DINREF, 1)) : dnorm_in(ua, P, DINREF, 0);
    nt_mega2_out o;
    const double q3 = now();
    nt h = unet2_forward(x, &o);
    const double q4 = now();
    DTR[3] += q4 - q3;
    nt bd = DS_BD, Q = DS_Q, phic = DS_PHIC, cs = DS_CS;
    /* tokens: student [1][G^3][384] x proj -> [1][G^3][480]; teacher WSM_TOK [1][480][G][G][G] (kept: DS_TOK) */
    const int64_t G = T / 8, G3 = G * G * G;
    *Ltok = dtokloss(o.tok, proj, DS_TOK, G3);
    *Ldv = DDV ? dtokloss(o.tok, proj2, DS_DV, G3) : nullptr;
    /* heads; MEGA2_SLAB=S: per z-slab of S planes (each slab's mean weighted by its share: the same loss; with nwc's slice fold
       a slice of h is the slab's own head, so no full-size head, target or gradient exists) */
    nt c0 = nt_reshape(nt_slice(cs, (int64_t[]){0, 0}, (int64_t[]){1, 1}), 5, (int64_t[]){1, 1, 1, 1, 1});
    nt s0 = nt_reshape(nt_slice(cs, (int64_t[]){0, 1}, (int64_t[]){1, 2}), 5, (int64_t[]){1, 1, 1, 1, 1});
    nt sbd = nt_sigmoid(bd);
    const int64_t SL = getenv("MEGA2_SLAB") && atoll(getenv("MEGA2_SLAB")) > 0 ? atoll(getenv("MEGA2_SLAB")) : P;
    *Lhead = nullptr;
    for (int64_t a = 0; a < P; a += SL) {
        const int64_t b = a + SL < P ? a + SL : P;
        nt hs = nt_slice(h, (int64_t[]){0, 0, a, 0, 0}, (int64_t[]){1, nt_dim(h, 1), b, P, P});
        nt pb = dup4z(sbd, a, b), xs = dch(hs, U2_SHEET, U2_SHEET + 1);
        nt bce = nt_mean_all(nt_sub(nt_add(nt_relu(xs), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(xs))), 1))), nt_mul(xs, pb)));
        nt lq = nt_mean_all(nt_square(nt_sub(dch(hs, U2_Q, U2_Q + 5), dup4z(Q, a, b))));
        nt ang = nt_muls(dup4z(phic, a, b), 2 * M_PI), ca = nt_cos(ang), sa = nt_sin(ang);
        nt tc = nt_add(nt_mul(ca, c0), nt_mul(sa, s0)), ts = nt_sub(nt_mul(sa, c0), nt_mul(ca, s0));
        nt lph = nt_mean_all(nt_mul(pb, nt_add(nt_square(nt_sub(dch(hs, U2_PHC, U2_PHC + 1), tc)), nt_square(nt_sub(dch(hs, U2_PHS, U2_PHS + 1), ts)))));
        nt l = nt_muls(nt_add(nt_add(bce, lq), lph), (double)(b - a) / (double)P);
        *Lhead = *Lhead ? nt_add(*Lhead, l) : l;
    }
    nt L = nt_add(*Ltok, nt_muls(*Lhead, wh));
    DTR[4] += now() - q4;
    return DDV ? nt_add(L, nt_muls(*Ldv, wdv)) : L;
}
/* DinoVol's dv.* parameters from tools/dvprefix.py's file (null: none); 0, -1 */
static int dload(const char *f)
{
    if (!f) return 0;
    const int n = resenc_params(nullptr, nullptr);
    const char **nm = malloc(sizeof *nm * (size_t)n);
    resenc_params(nullptr, nm);
    int want = 0;
    for (int i = 0; i < n; i++) want += !strncmp(nm[i], "dv.", 3);
    free(nm);
    const int a = nt_load_pt(f, "teacher", nullptr);
    if (a != want) return fprintf(stderr, "mega distill: %s: %d tensors loaded, DinoVol has %d\n", f, a, want), -1;
    return 0;
}
int cmd_distill(int argc, char **argv)
{
    unet2_prec_defaults();
    if (argc < 4) return fprintf(stderr, "usage: mega distill WSM.pt.zst OUTDIR [--p P] [--steps N] [--lr LR] [--workers W] [--block BH] [--reuse R] [--sources TSV] [--log LOG] [--wh WH] [--eval E] [--aug I,R,L,V,B] [--dv DV.pt.zst] [--wdv W] [--save S (2000)] [--held N (64)] [--ring N (2)]\n"), 2;
    const char *wsm = argv[2], *out = argv[3], *srcs = "data/sslsources.tsv", *dvf = nullptr, *sst = nullptr;
    int steps = 20000, nw = 4, ev = 500, prep = 0, nviews = 0, sv = 2000, nhf = 64, evonly = 0;
    snprintf(DCACHE, sizeof DCACHE, "%s/cache", argv[3]);
    double lr = 3e-4, wh = 1, wdv = 1;
    uint64_t seed = 1;
    aug2_cfg ac[2] = {aug2_cfg_default(), aug2_cfg_default()};
    ac[0].int_p = .5f, ac[0].rc_p = .3f, ac[0].il_p = .3f;
    snprintf(DLOG, sizeof DLOG, "%s/boxes.log", out);
    for (int i = 4; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) return fprintf(stderr, "mega distill: %s needs a value\n", a), 2;
        if (!strcmp(a, "--p")) DP = atoll(v);
        else if (!strcmp(a, "--steps")) steps = atoi(v);
        else if (!strcmp(a, "--lr")) lr = atof(v);
        else if (!strcmp(a, "--workers")) nw = atoi(v);
        else if (!strcmp(a, "--block")) DBH = atoll(v);
        else if (!strcmp(a, "--reuse")) DR = atoi(v);
        else if (!strcmp(a, "--sources")) srcs = v;
        else if (!strcmp(a, "--log")) snprintf(DLOG, sizeof DLOG, "%s", v);
        else if (!strcmp(a, "--wh")) wh = atof(v);
        else if (!strcmp(a, "--eval")) ev = atoi(v);
        else if (!strcmp(a, "--held")) nhf = atoi(v) > 0 ? atoi(v) : 0;
        else if (!strcmp(a, "--ring")) DQN = atoi(v) < 1 ? 1 : atoi(v) > DQ ? DQ : atoi(v);
        else if (!strcmp(a, "--evalonly")) evonly = atoi(v) != 0;
        else if (!strcmp(a, "--save")) sv = atoi(v) > 0 ? atoi(v) : 2000;
        else if (!strcmp(a, "--seed")) seed = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--cache")) snprintf(DCACHE, sizeof DCACHE, "%s", v);
        else if (!strcmp(a, "--prep")) prep = atoi(v);
        else if (!strcmp(a, "--views")) nviews = atoi(v);
        else if (!strcmp(a, "--blocks")) snprintf(DBANK, sizeof DBANK, "%s", v);
        else if (!strcmp(a, "--make-blocks")) DMK_N = atoi(v);
        else if (!strcmp(a, "--make-plan")) snprintf(DPLAN, sizeof DPLAN, "%s", v);
        else if (!strcmp(a, "--plan-k0")) DPK0 = atoi(v);
        else if (!strcmp(a, "--plan-k1")) DPK1 = atoi(v);
        else if (!strcmp(a, "--dv")) dvf = v, DDV = 1;
        else if (!strcmp(a, "--scanstat")) sst = v, DSCN = 1;
        else if (!strcmp(a, "--wdv")) wdv = atof(v);
        else if (!strcmp(a, "--aug")) {
            ac[0].int_p = ac[0].rc_p = ac[0].il_p = ac[0].inv_p = ac[0].blank_p = 0;
            sscanf(v, "%f,%f,%f,%f,%f", &ac[0].int_p, &ac[0].rc_p, &ac[0].il_p, &ac[0].inv_p, &ac[0].blank_p);
        }
        else return fprintf(stderr, "mega distill: unknown %s\n", a), 2;
        i++;
    }
    if (DP % 32 || DBH % 128 || nw < 2) return fprintf(stderr, "mega distill: --p a multiple of 32, --block of 128, --workers >= 2\n"), 2;
    DT = DP / 4;
    ac[0].geo_p = 0, ac[0].flips = 0;   /* (the teacher's targets are not flipped or deformed with it) */
    ac[1] = ac[0], ac[1].rc_dlo = 1, ac[1].rc_dhi = 2, ac[1].il_cell = 64;   /* (view c: 9.362 um voxels) */
    const int aon = ac[0].int_p > 0 || ac[0].rc_p > 0 || ac[0].il_p > 0 || ac[0].inv_p > 0 || ac[0].blank_p > 0;
    char d[1200];
    snprintf(d, sizeof d, "%s", argv[0]);
    snprintf(DRES, sizeof DRES, "%s/reserved", dirname(d));
    if (access(DRES, X_OK)) return fprintf(stderr, "mega distill: %s: not found (make build/reserved)\n", DRES), 1;
    snprintf(d, sizeof d, "mkdir -p '%s' '%s'", out, DCACHE);
    if (system(d)) return 1;
    if (feed_deg_init("data/degmodel-v1.json", seed)) return 1;
    if (dsources(srcs) <= 0) return fprintf(stderr, "mega distill: no sources\n"), 1;
    if (sst && dscan_load(sst)) return 1;
    if (prep) return 0;   /* (--prep 1: the sources' candidates into the cache, no GPU) */
    if (*DPLAN) {   /* (--make-plan: the bank's blocks from a plan; DMK_N only has to be > 0) */
        if (dplan_load()) return 1;
        DMK_N = DPN;
    }
    if (DMK_N > 0) {   /* (--make-blocks N --blocks DIR: the bank, no GPU) */
        if (!*DBANK) return fprintf(stderr, "mega distill: --make-blocks needs --blocks DIR\n"), 2;
        snprintf(d, sizeof d, "mkdir -p '%s'", DBANK);
        if (system(d)) return 1;
        DMK_SEED = seed;
        pthread_t th[64];
        const int n = nw < 64 ? nw : 64;
        for (int i = 0; i < n; i++) pthread_create(&th[i], nullptr, dbank_make_w, nullptr);
        for (int i = 0; i < n; i++) pthread_join(th[i], nullptr);
        printf("mega distill: block bank %s: %d asked, %lld fetched, %.1f GB raw\n", DBANK, DMK_N, (long long)dblocks, (double)dbytes / 1e9);
        return 0;
    }
    if (*DBANK && dbank_load()) return 1;
    if (nviews > 0) {   /* (--views N: N training views (block + views a / b) made on the CPU and timed, no GPU: a bank's loader check) */
        uint8_t *v = malloc((size_t)(DBH * DBH * DBH)), *a = malloc((size_t)(DP * DP * DP)), *b = malloc((size_t)(DT * DT * DT));
        double *af = malloc(sizeof *af * (size_t)(DT * DT * DT));
    float *bf = malloc(sizeof *bf * (size_t)(DT * DT * DT)), *tmp = malloc(sizeof *tmp * (size_t)DBH);
        uint64_t r = 0x5eed1234ull + (uint64_t)seed;
        int got = 0, fails = 0;
        double tb = 0, tv = 0;
        for (int i = 0; i < nviews; i++) {
            int si = -1;
            double t0 = now();
            if (dblock(i % 8 == 0, &r, &si, (int64_t[3]){0}, v)) { fails++; continue; }
            double t1 = now();
            int ok = -1;
            for (int t = 0; t < 8 && ok; t++) ok = dviews(v, DS[si].hum, &r, a, b, af, bf, tmp);
            double t2 = now();
            tb += t1 - t0, tv += t2 - t1;
            int64_t nz = 0;
            uint64_t ha = 1469598103934665603ull, hb = ha;   /* (FNV-1a of views a and b: equal views across builds) */
            for (int64_t j = 0; j < DP * DP * DP; j++) nz += a[j] != 0, ha = (ha ^ a[j]) * 1099511628211ull;
            for (int64_t j = 0; j < DT * DT * DT; j++) hb = (hb ^ b[j]) * 1099511628211ull;
            printf("mega distill: view %d: %s (%s): %s, view a %.0f%% nonzero, block %.2f s, views %.2f s, a %016llx b %016llx\n", i, DS[si].name,
                   i % 8 == 0 ? "held" : "train", ok ? "no view" : "ok", 100.0 * (double)nz / (double)(DP * DP * DP), t1 - t0, t2 - t1,
                   (unsigned long long)ha, (unsigned long long)hb);
            got += !ok;
        }
        printf("mega distill: --views %d: %d made, %d without a block; mean block read %.2f s, views %.2f s (one CPU thread)\n", nviews, got, fails,
               tb / (nviews - fails > 0 ? nviews - fails : 1), tv / (nviews - fails > 0 ? nviews - fails : 1));
        return got > 0 ? 0 : 1;
    }
    setenv("MEGA_BASE", "wsm2", 1);
    mega_set_base(wsm);
    const int64_t P = DP, T = DT, P3 = P * P * P, T3 = T * T * T;
    float *xa = nullptr, *xb = nullptr, *xt = nt_host_alloc(sizeof(float) * (size_t)T3),
          *fg = nt_host_alloc(sizeof(float) * (size_t)T3), *lv = nt_host_alloc(sizeof(float) * 3), *xd = nt_host_alloc(sizeof(float) * (size_t)T3);
    memset(xt, 0, sizeof(float) * (size_t)T3);
    memset(xd, 0, sizeof(float) * (size_t)T3);
    for (int64_t i = 0; i < T3; i++) fg[i] = 1;
    /* MEGA_DASYNC (default 1): the teachers' and the student's steps end with nt_step_end_async, so the next sample's host prep and the
       next step's graph run while the device works (job 1091: device wait 54% of host time). The inputs go up from these page-locked
       buffers asynchronously, so a second set is filled on odd steps; at most one step is in flight, so a set is free again two steps on.
       The logged losses lag one step (an nt_out lands at the next step's end) */
    const int dasync = !getenv("MEGA_DASYNC") || strcmp(getenv("MEGA_DASYNC"), "0");
    float *xs[2][5] = {{xa, xb, xt, fg, xd}};
    for (int k = 2; k < 5; k++) {   /* (views a and b go up as u8: dnorm_in) */
        const size_t n = (size_t)T3;
        xs[1][k] = dasync ? nt_host_alloc(sizeof(float) * n) : xs[0][k];
        if (dasync) memcpy(xs[1][k], xs[0][k], sizeof(float) * n);
    }
    /* the parameters: student, projection, teacher (loaded after this first build) */
    nt_step_begin();
    nt proj = nt_param("m2.dproj.w", 2, (int64_t[]){384, 480});
    nt_init_normal(proj, 1 / sqrt(384.0), seed + 77);
    nt proj2 = nullptr;
    if (DDV) proj2 = nt_param("m2.dproj2.w", 2, (int64_t[]){384, 480}), nt_init_normal(proj2, 1 / sqrt(384.0), seed + 78);
    nt lt, lh, ld;
    nt_step_end();
    if (DAUGSPLIT < 0) DAUGSPLIT = getenv("MEGA2_AUGSPLIT") && atoi(getenv("MEGA2_AUGSPLIT"));
    nt_step_begin();   /* (the teachers' parameters and the kept outputs' states; the aug view's at its first use) */
    dprep(xt, fg, xd, 0, nullptr, 0, nullptr, nullptr);
    nt_step_end();
    nt_step_begin();
    {   /* (zero views for this first build: calloc's pages, no host memory until written) */
        uint8_t *za = calloc((size_t)P3, 1), *zb = calloc((size_t)T3, 1);
        DINREF = 1;
        (void)dgraph(xa, xb, xt, fg, 0, proj, wh, &lt, &lh, nullptr, 0, za, zb, xd, proj2, wdv, &ld);
        nt_step_end();
        DINREF = 0;
        free(za), free(zb);
    }
    if (wsm_load_torch(wsm) || dload(dvf)) return 1;
    const int np0 = unet2_params(nullptr, nullptr), np = np0 + 1 + DDV;
    nt *p = malloc(sizeof *p * (size_t)np), *g = malloc(sizeof *g * (size_t)np);
    unet2_params(p, nullptr), p[np0] = proj;
    if (DDV) p[np0 + 1] = proj2;
    nt_opt opt = {0};
    nt_opt_init(&opt, NT_ADAMW, np, p);
    opt.lr = lr, opt.wd = 0.05;
    snprintf(d, sizeof d, "%s/last.nwc", out);
    if (!access(d, R_OK)) {
        unet2_meta_pre();
        if (nt_load_opt(d, &opt)) return fprintf(stderr, "mega distill: %s: cannot resume\n", d), 1;
        if (unet2_meta_post("mega distill: resume", 0)) return 1;
    }
    unet2_set_norm(DSCN);   /* (m2.meta.norm: 1 whole-scan --scanstat, 0 per-view z-score) */
    unet2_meta_tag();
    if (wsm_load_torch(wsm) || dload(dvf)) return 1;   /* (the teachers' values again: a resumed file holds them too, as they were) */
    printf("mega distill: P %lld (teacher %lld^3 at 9.362 um, %lld^3 tokens), %.2fM student parameters, %d sources, lr %.3g, wh %.2f, %d steps from %lld, "
           "aug %.2f,%.2f,%.2f,%.2f,%.2f\n", (long long)P, (long long)T, (long long)(T / 8), (double)unet2_count() / 1e6, NDS, lr, wh, steps, (long long)opt.t,
           ac[0].int_p, ac[0].rc_p, ac[0].il_p, ac[0].inv_p, ac[0].blank_p);
    fflush(stdout);
    const int HS = nhf > 0;
    if (nhf) {
        const double th0 = now();
        if (dheld_make(nhf, out)) return 1;
        DHELDW = 0;
        printf("mega distill: fixed held set: %d views of the held split, on disk in %s (%.1f s)\n", nhf, DHDIR, now() - th0);
        fflush(stdout);
    }
    if (evonly && access(d, R_OK)) return fprintf(stderr, "mega distill: --evalonly needs %s\n", d), 2;
    if (evonly) steps = (int)opt.t + 1;
    pthread_t *th = malloc(sizeof *th * (size_t)nw);
    for (int i = 0; i < nw; i++) pthread_create(&th[i], nullptr, dworker, (void *)(intptr_t)i);
    double t0 = now(), sl[3] = {0}, tw = 0, th_ = 0, tdp = 0, tst = 0, tse = 0;   /* (per 50 steps: host prep, dprep, student trace, student step end) */
    int nsw = 0;   /* (steps in the window: 50, or fewer at the run's last step - a short timing run reports its step too) */
    int ns = 0, dnf = 0;   /* (dnf: non-finite steps so far) */
    const int dry = getenv("MCUDA_DRY") && *getenv("MCUDA_DRY") && strcmp(getenv("MCUDA_DRY"), "0");
    const int it0 = (int)opt.t;
    {
        const char *e = getenv("MEGA_GNORM");
        GNN = e ? atoi(e) : 0;
        LRR = getenv("MEGA_LR_RESTART") && strcmp(getenv("MEGA_LR_RESTART"), "0");
        EV0 = getenv("MEGA_EVAL0") && strcmp(getenv("MEGA_EVAL0"), "0");
        if (LRR && it0 > 0) printf("mega distill: MEGA_LR_RESTART: cosine from lr %.3g over steps %d..%d (no warmup)\n", lr, it0, steps), fflush(stdout);
        if (GNN > 0) GNV = calloc(2 * (size_t)np0, sizeof *GNV), GNM = calloc((size_t)np0, sizeof *GNM), unet2_params(nullptr, GNM);
    }
    for (int it = it0; it < steps; it++) {
        const int e0 = EV0 && it == it0 && it0 > 0;   /* (MEGA_EVAL0=1: a resumed run's held eval before its first step, as "held at step it0 + 1") */
        if (evonly || e0) goto held;
        const double tq = now();
        xa = xs[it & 1][0], xb = xs[it & 1][1], xt = xs[it & 1][2], fg = xs[it & 1][3], xd = xs[it & 1][4];
        dsamp s = dtake(0);
        const double tp0 = now();
        tw += tp0 - tq;
        dset(&s);
        wsm_norm(s.b, T3, xt);
        if (DDV) mad_norm(s.b, T3, xd);
        for (int64_t i = 0; i < T3; i++) fg[i] = s.b[i] != 0;
        /* (MEGA_LR_RESTART=1: a resumed run's own cosine from --lr over its steps, no warmup - a repair / continuation of trained
           weights; else the schedule of the whole run: 1000 warmup steps, cosine to 2% at --steps) */
        const int lrr = LRR && it0 > 0;
        const double w = lrr ? 1 : it < 1000 ? (it + 1) / 1000.0 : 1,
                     f = lrr ? (double)(it - it0) / fmax(steps - it0 - 1, 1) : (double)(it > 1000 ? it - 1000 : 0) / fmax(steps - 1000, 1);
        opt.lr = lr * w * (0.02 + 0.98 * 0.5 * (1 + cos(M_PI * f)));
        const uint64_t aseed = seed * 0x9e3779b97f4a7c15ull + (uint64_t)it;
        const double tp1 = now();
        th_ += tp1 - tp0;
        nt_step_begin();
        dprep(xt, fg, xd, it & 1, aon ? ac : nullptr, aseed, s.a, s.b);
        if (dasync) nt_step_end_async();
        else nt_step_end();
        const double tp2 = now();
        tdp += tp2 - tp1;
        nt_step_begin();
        nt L = dgraph(xa, xb, xt, fg, it & 1, proj, wh, &lt, &lh, aon ? ac : nullptr, aseed, s.a, s.b, xd, proj2, wdv, &ld);
        const double q5 = now();
        nt_grad(L, np, p, g);
        const double q6 = now();
        nt_opt_step(&opt, g);
        const int gq = GNN > 0 && ((it + 1) % GNN == 0 || it == it0);   /* (MEGA_GNORM=N: per-level gradient and weight norms every N steps) */
        if (gq)
            for (int i = 0; i < np0; i++) nt_out(nt_sum_all(nt_square(g[i])), &GNV[2 * i]), nt_out(nt_sum_all(nt_square(p[i])), &GNV[2 * i + 1]);
        const double q7 = now();
        nt_out(lt, lv), nt_out(lh, lv + 1);
        if (DDV) nt_out(ld, lv + 2);
        DTR[5] += q6 - q5, DTR[6] += q7 - q6, DTR[7] += now() - q7;
        const double tp3 = now();
        if (dasync) nt_step_end_async();
        else nt_step_end();
        tst += tp3 - tp2, tse += now() - tp3;
        if (gq) nt_sync(), dgnorm_print(it + 1, np0);
        free(s.a), free(s.b);
        if (isfinite(lv[0]) && isfinite(lv[1]) && (!DDV || isfinite(lv[2]))) sl[0] += lv[0], sl[1] += lv[1], sl[2] += DDV ? lv[2] : 0, ns++;
        else if (!dnf++) {   /* (the window means skip non-finite steps: the first one is said when it happens, the window line counts them) */
            printf("mega distill: step %d: first non-finite loss (tok %g head %g dv %g, lr %.3g)\n", it + 1, (double)lv[0], (double)lv[1], DDV ? (double)lv[2] : 0.0, opt.lr);
            fflush(stdout);
        }
        nsw++;
        if ((it + 1) % 50 == 0 || it + 1 == steps) {
            const double K = 1000.0 / nsw;   /* (seconds summed over the window -> ms a step) */
            printf("step %d: tok %.4f head %.4f dv %.4f lr %.3g | %.0f ms/step (wait %.0f) | %lld blocks %.1f GB | %d of %d steps finite\n", it + 1,
                   sl[0] / fmax(ns, 1), sl[1] / fmax(ns, 1), sl[2] / fmax(ns, 1), opt.lr, (now() - t0) * K, tw * K, (long long)dblocks, (double)dbytes / 1e9, ns, nsw);
            printf("  step parts (ms/step): host prep %.0f, teachers (dprep, begin..end) %.0f, student trace %.0f, student step end %.0f\n", th_ * K, tdp * K,
                   tst * K, tse * K);
            printf("  student trace parts (ms/step): dnorm %.0f, u8 input %.0f, aug2 %.0f, forward %.0f, losses %.0f, grad %.0f, opt %.0f, outs %.0f\n", DTR[0] * K,
                   DTR[1] * K, DTR[2] * K, DTR[3] * K, DTR[4] * K, DTR[5] * K, DTR[6] * K, DTR[7] * K);
            memset(DTR, 0, sizeof DTR);
            th_ = tdp = tst = tse = 0;
            {   /* (the loader by stage, per sample made, worker time: worker time / workers is the rate it can feed) */
                const double ns_ = (double)(dsamples > 0 ? dsamples : 1);
                printf("  data: %lld samples, per sample (worker ms): fetch %.0f, view a resample + view b %.0f, degrade + u8 %.0f, queue full %.0f\n",
                       (long long)dsamples, dt_fetch / ns_ / 1e3, dt_res / ns_ / 1e3, dt_deg / ns_ / 1e3, dt_full / ns_ / 1e3);
                dsamples = 0, dt_fetch = 0, dt_res = 0, dt_deg = 0, dt_full = 0;
            }
            fflush(stdout);
            sl[0] = sl[1] = sl[2] = 0, ns = 0, nsw = 0, t0 = now(), tw = 0;
        }
    held:
        if (evonly || e0 || (it + 1) % ev == 0 || it + 1 == steps) {   /* the held-out scrolls: forward only (the step's graph without its update) */
            nt_sync();   /* (the step in flight may read xs[0]) */
            xa = xs[0][0], xb = xs[0][1], xt = xs[0][2], fg = xs[0][3], xd = xs[0][4];
            double ht[2] = {0}, hh[2] = {0}, hd[2] = {0};
            const int nh = HS ? nhf : ev / 50 > 2 ? ev / 50 : 2;
            uint8_t *hb[2][2] = {{nullptr}};   /* (the fixed set's views: this one and the next, read ahead) */
            pthread_t hrt;
            dhread hr;
            int hpend = 0;
            if (HS) {
                for (int z = 0; z < 2; z++) hb[z][0] = malloc((size_t)P3), hb[z][1] = malloc((size_t)T3);
                hr = (dhread){hb[0][0], hb[0][1], 0, 0};
                dheld_read_w(&hr);
                if (hr.rc) return fprintf(stderr, "mega distill: held view 0: cannot read %s\n", DHDIR), 1;
            }
            DINREF = 1;
            for (int k = 0; k < nh; k++) {
                dsamp q;
                if (HS) {
                    if (hpend) {
                        pthread_join(hrt, nullptr), hpend = 0;
                        if (hr.rc) return fprintf(stderr, "mega distill: held view %d: cannot read %s\n", k, DHDIR), 1;
                    }
                    q = (dsamp){hb[k & 1][0], hb[k & 1][1], 1, DHM[k][0], DHM[k][1], DHM[k][2], DHM[k][3]};
                    if (k + 1 < nh) {
                        hr = (dhread){hb[(k + 1) & 1][0], hb[(k + 1) & 1][1], k + 1, 0};
                        if (pthread_create(&hrt, nullptr, dheld_read_w, &hr)) dheld_read_w(&hr);
                        else hpend = 1;
                    }
                } else q = dtake(1);
                dset(&q);
                wsm_norm(q.b, T3, xt);
                if (DDV) mad_norm(q.b, T3, xd);
                for (int64_t i = 0; i < T3; i++) fg[i] = q.b[i] != 0;
                nt_step_begin();
                dprep(xt, fg, xd, 0, nullptr, 0, nullptr, nullptr);
                nt_step_end();
                for (int vc = 0; vc < 2; vc++) {
                    nt_step_begin();
                    (void)dgraph(xa, xb, xt, fg, vc, proj, wh, &lt, &lh, nullptr, 0, q.a, q.b, xd, proj2, wdv, &ld);
                    nt_out(lt, lv), nt_out(lh, lv + 1);
                    if (DDV) nt_out(ld, lv + 2);
                    nt_step_end();
                    ht[vc] += lv[0], hh[vc] += lv[1], hd[vc] += DDV ? lv[2] : 1;
                }
                if (!HS) free(q.a), free(q.b);
            }
            DINREF = 0;
            if (hpend) pthread_join(hrt, nullptr);
            for (int z = 0; z < 2; z++) free(hb[z][0]), free(hb[z][1]);
            printf("held at step %d (%d samples%s): view a: token cosine %.4f head %.4f dv cosine %.4f | view c: token cosine %.4f head %.4f dv cosine %.4f\n",
                   evonly ? it : it + 1, nh, HS ? ", fixed" : "", 1 - ht[0] / nh, hh[0] / nh, 1 - hd[0] / nh, 1 - ht[1] / nh, hh[1] / nh, 1 - hd[1] / nh);
            fflush(stdout);
            t0 = now();
            if (evonly) break;
        }
        if (((it + 1) % sv == 0 || it + 1 == steps) && !dry) {   /* (no checkpoint from gpurun's dry pass: the real run would resume from it and train nothing) */
            char pth[1300];
            snprintf(pth, sizeof pth, "%s/d-%08d.nwc", out, it + 1);
            if (nt_save_opt(pth, &opt)) return fprintf(stderr, "mega distill: cannot write %s\n", pth), 1;
            snprintf(d, sizeof d, "ln -sf 'd-%08d.nwc' '%s/last.nwc'", it + 1, out);
            if (system(d)) {}
        }
    }
    nt_sync();
    atomic_store(&dstop, 1);
    pthread_mutex_lock(&dmu), pthread_cond_broadcast(&dcv2), pthread_mutex_unlock(&dmu);
    for (int i = 0; i < nw; i++) pthread_join(th[i], nullptr);
    nt_opt_free(&opt);
    nt_free_all();
    return 0;
}
