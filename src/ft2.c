/* ======== mega ft2: S2 (docs/plan-mega2.md): mega2's ink fine-tune at 2.4 um on items2 rows with aug2 ========
   mega ft2 INIT OUTDIR --items TSV [--p P (256)] [--steps N (20000)] [--lr LR (1e-4)] [--min-lr LR (1e-6)] [--warmup N (500)]
                [--workers W (4)] [--seed S] [--det 0|1 (crops in index order, exact losses: A/Bs)] [--geo G (0.5)] [--aug I,R,L,V,B (.5,.3,.3,0,.1)] [--save N (2000)]
   INIT: a `mega distill` checkpoint (d-*.nwc: its m2.* weights; the teachers' and the optimiser's are skipped) or "-" (the init).
   items2 (tsv, a header row "name ..." and '#' lines skipped): name ct coarse tg cf src w enc ("-" for none; coarse "-": the x4 box
   mean of ct; w the row's sampling weight; enc irt | prob, prob when missing; a 9th column box z0,y0,x0,z1,y1,x1 (or "-"): crops only inside it; a 10th, DIR (or "-"), the fibre teacher's DIR/fibre-{v,h}.zarr for
   MEGA_FIBRE=W's fibre head, tools/fibre4c.py). A crop: a row by w, a place at random (16 tries for
   >= 30 % foreground and, irt rows, >= 10 % labelled), aug2's deform (geo_p G) sampled in the step by nwc's nt_sample3 from the source box the workers read
   (--gpu-sample 0: on the CPU by the workers), then aug2_apply in the step (intensity, RandConv, illumination, inversion, blank boxes, the 32 flips); the input normalised
   as unet2_norm (the crop's foreground z-score; since 12-18 by default the item's whole-scan papyrus statistics instead, scanstat.c, as infer2's
   windows; MEGA_SCANNORM=0: per crop). Loss: nt_soft_bce_dice of the ink head (U2_INK) against the target over aug2's
   mask. AdamW (wd 0.05), linear warm-up then a cosine to the min lr. OUTDIR/f-<step>.nwc every N steps and at the end (last.nwc,
   resumed when present). --val TSV: held-out rows (p4n: items2-p4n-val.tsv, b3 b9; train on items2-p4n-train.tsv), the AUC every
   --val-every steps (f2val below). Held-out scoring is the ink harness's on the checkpoints (G4: frag5 frag6 p4h 0814 w029 ink9). */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "nt.h"
#include "nt_data.h"
#include "mega.h"
#include "unet2.h"
#include "aug2.h"

typedef struct {
    char name[128];
    nt_arr *ct, *co, *tg, *cf;
    nt_arr *fv, *fh;   /* (MEGA_FIBRE: the 10th column's DIR/fibre-v.zarr, fibre-h.zarr: tools/fibre4c.py's targets) */
    int64_t sh[3], lo[3], hi[3];   /* (crops inside [lo, hi): the 9th column's box, else the whole array) */
    double w;
    int irt;
    int32_t *blk;      /* (up4 irt rows: the 32^3 fine blocks - 8^3 at 9 um - with >= 64 9 um target voxels, z y x fine origins; crops centre on one, as mega ft's) */
    int64_t nb;
    int up4;
    umb_line umb;      /* MEGA2_UMB: the item's umbilicus (ZARR.umb.txt; none: zeros) */
    int hasn;          /* snorm: the item's whole-scan papyrus statistics as f2norm's affine (scanstat.c; MEGA_SCANNORM=0: per crop) */
    double snorm[4];
    int pth;           /* (the scan's papyrus threshold, u8: scanstat's t; 0 unknown - the papyrus-only val AUC and MEGA_FT2_NEGPAP) */
} f2row;
typedef struct { uint8_t *ct, *tg, *cf, *va, *fb; double norm[4], lab; int irt; uint64_t seed; int row; aug2_geo g; int64_t d[3], off[3]; int flipped; float umb[3]; int pth; } f2crop;   /* (flipped: aug2_flip_code's flip done here, on the host) */   /* (g.on with va null: the source box [d], sampled on the GPU) */
static f2row *FR;
static int NFR;
static char FTSV[1024];
static int64_t FP = 256;
static aug2_cfg FC;
static double FUD = 0.2;   /* (MEGA2_UMB: the umbilicus channels' dropout, MEGA2_UMB_DROP; 0 for the --val crops) */
static uint64_t FSEED = 1;
static int FGPU = 1;
/* MEGA_FIBRE=W (> 0): the fibre head (ft2's own 1^3 conv on level 0's features, m2.fib.w / m2.fib.b: vertical, horizontal logits) trained
   at weight W against the rows' fibre targets (10th column), on crops without the deform (their targets are read as the CT's, flipped
   alike on the host) and without a transpose that moves z (code 16: it would turn vertical fibres horizontal and some horizontal ones
   vertical; those crops have no fibre loss) */
static double FFW;
static int FFON = 1;
static nt FFWT, FFB;
static char FFMSG[64];   /* (--gpu-sample: the deform sampled in the step by nt_sample3; 0: on the CPU by the workers) */
/* the GPU-sample path's source box, one shape for the run: FD^3 (FD = max_box P + 2, to 16), the box at off[] in it, zeros around.
   A source box of its own size each step made each step a new program (new plan, kernels, device buffers kept): 77k live device
   allocations, OOM at ~step 200 at P256, 2.3 s/step (vast 956 / 960, 12-18). off[a] puts the box at the far end of an axis where it
   ends at the item's end, so a sample past the item still falls outside the buffer and stays invalid (the old box's mask). */
static int64_t FD;
static uint8_t *FPAD[3];
enum { FQ = 4 };
static f2crop FQB[FQ];
static int fqn, fqh;
static atomic_int fstop;
static atomic_llong fnext;
static int FDET;           /* --det 1: the crops are taken in index order whatever the workers' speed, and each step's loss is printed exactly: two runs match bit for bit */
static long long ftaken;   /* (--det: the next index f2take hands out; slot i % FQ holds crop i) */
static char FFULL[FQ];     /* (--det: 1 a crop, 2 one that failed: skipped) */
static pthread_mutex_t fmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t fcv = PTHREAD_COND_INITIALIZER, fcv2 = PTHREAD_COND_INITIALIZER;

static uint64_t f2mix(uint64_t z) { z += 0x9e3779b97f4a7c15ull, z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull, z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static double f2u(uint64_t *r) { *r = f2mix(*r); return (double)(*r >> 11) * 0x1p-53; }

/* the rows of an items2 tsv, each array opened (per caller: the workers open their own). n, or -1 */
static void f2up_add(nt_arr *A, int m);
/* an up4 irt row's labelled blocks (12-20: the S2 up4 crops were 0.000-0.002 labelled - the 16-try picker over a whole item hardly
   ever lands on the thin label shells, so those rows trained on nothing; mega ft, r9's trainer, centres every crop on a random 32^3
   block holding >= 64 target voxels: the same here, 8^3 blocks of the native 9 um target = 32^3 fine) */
static pthread_mutex_t f2smu = PTHREAD_MUTEX_INITIALIZER;
static int32_t **F2SB;
static int64_t *F2SNB;
static char **F2SK;
static int F2SN;
static int f2scan(f2row *r)
{
    enum { BS = 8 };
    int64_t n[3];
    for (int a = 0; a < 3; a++) n[a] = r->sh[a] / 4;
    const int64_t nby = (n[1] + BS - 1) / BS, nbx = (n[2] + BS - 1) / BS;
    uint8_t *u = malloc((size_t)(BS * n[1] * n[2]));
    int64_t cap = 1024;
    r->blk = malloc(sizeof *r->blk * 3 * (size_t)cap), r->nb = 0;
    for (int64_t z0 = 0; z0 + BS <= n[0]; z0 += BS) {
        if (nt_arr_read(r->tg, (int64_t[]){z0, 0, 0, BS, n[1], n[2]}, NT_D_U8, u)) return free(u), fprintf(stderr, "mega ft2: %s: read: %s\n", r->name, nt_data_error()), -1;
        for (int64_t by = 0; by < nby; by++)
            for (int64_t bx = 0; bx < nbx; bx++) {
                int64_t k = 0;
                for (int64_t z = 0; z < BS; z++)
                    for (int64_t y = by * BS; y < (by + 1) * BS && y < n[1]; y++)
                        for (int64_t x = bx * BS; x < (bx + 1) * BS && x < n[2]; x++) k += u[(z * n[1] + y) * n[2] + x] != 0;
                if (k < 64) continue;
                if (r->nb == cap) cap *= 2, r->blk = realloc(r->blk, sizeof *r->blk * 3 * (size_t)cap);
                r->blk[3 * r->nb] = (int32_t)(4 * z0), r->blk[3 * r->nb + 1] = (int32_t)(4 * by * BS), r->blk[3 * r->nb + 2] = (int32_t)(4 * bx * BS);
                r->nb++;
            }
    }
    free(u);
    if (!r->nb) fprintf(stderr, "mega ft2: %s: no labelled 8^3 block (random crops)\n", r->name);
    return 0;
}
static int f2rows(const char *tsv, f2row **out)
{
    FILE *f = fopen(tsv, "r");
    if (!f) return fprintf(stderr, "mega ft2: cannot open %s\n", tsv), -1;
    char line[8192];
    int n = 0;
    f2row *R = nullptr;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || !strncmp(line, "name\t", 5) || line[0] == '\n') continue;
        char nm[128] = "", ctp[2048] = "", cop[2048] = "", tgp[2048] = "", cfp[2048] = "", srcs[1024] = "", ws[64] = "", enc[32] = "", bx[256] = "", fbp[2048] = "";
        if (sscanf(line, "%127[^\t]\t%2047[^\t]\t%2047[^\t]\t%2047[^\t]\t%2047[^\t\n]\t%1023[^\t\n]\t%63[^\t\n]\t%31[^\t\n]\t%255[^\t\n]\t%2047[^\t\n]", nm, ctp, cop, tgp, cfp, srcs, ws, enc, bx, fbp) < 5) continue;
        R = realloc(R, sizeof *R * (size_t)(n + 1));
        f2row *r = &R[n];
        memset(r, 0, sizeof *r);
        snprintf(r->name, sizeof r->name, "%s", nm);
        r->w = *ws ? atof(ws) : 1, r->irt = !strcmp(enc, "irt");
        const int up4 = !strncmp(ctp, "up4:", 4);   /* (a 9.362 um item read 4x: f2read_up) */
        if (up4) memmove(ctp, ctp + 4, strlen(ctp + 4) + 1);
        r->ct = nt_arr_open(ctp), r->co = strcmp(cop, "-") ? nt_arr_open(cop) : up4 ? nt_arr_open(ctp) : nullptr;
        r->tg = strcmp(tgp, "-") ? nt_arr_open(tgp) : nullptr, r->cf = strcmp(cfp, "-") ? nt_arr_open(cfp) : nullptr;
        if (*fbp && strcmp(fbp, "-")) {   /* (MEGA_FIBRE: the fibre teacher's targets, classes 1-2 of fiber_ink_4class only: docs/prize-data.md) */
            char pv[2100], ph[2100];
            snprintf(pv, sizeof pv, "%s/fibre-v.zarr", fbp), snprintf(ph, sizeof ph, "%s/fibre-h.zarr", fbp);
            if (!(r->fv = nt_arr_open(pv)) || !(r->fh = nt_arr_open(ph))) return fprintf(stderr, "mega ft2: %s: fibre %s: %s\n", nm, fbp, nt_data_error()), fclose(f), -1;
        }
        if (!r->ct || !r->tg || (strcmp(cop, "-") && !r->co) || (strcmp(cfp, "-") && !r->cf))
            return fprintf(stderr, "mega ft2: %s: open (a target is needed): %s\n", nm, nt_data_error()), fclose(f), -1;
        /* (no decoded-chunk cache by default: nwc's is 1 GB per handle, and every worker opens every row's arrays - the host grew
           ~170 MB a step at P256 until killed, 12-18; MEGA_FT2_CACHE_MB sets a cap per handle) */
        const int64_t cb = getenv("MEGA_FT2_CACHE_MB") ? (int64_t)atoll(getenv("MEGA_FT2_CACHE_MB")) << 20 : 0;
        nt_arr *hs[6] = {r->ct, r->co, r->tg, r->cf, r->fv, r->fh};
        for (int i = 0; i < 6; i++)
            if (hs[i]) nt_arr_cache(hs[i], cb);
        nt_arr_shape(r->ct, r->sh);
        if (up4) {
            if (!strcmp(cop, "-")) strcpy(cop, ctp);   /* (the coarse input: the 9 um CT itself, read as it is) */
            f2up_add(r->ct, 1), f2up_add(r->co, 0), f2up_add(r->tg, 2), f2up_add(r->cf, 2), f2up_add(r->fv, 2), f2up_add(r->fh, 2);
            for (int a = 0; a < 3; a++) r->sh[a] *= 4;
            r->up4 = 1;   /* (and native rows' handles below as mode 0: a registry miss aborts) */
            if (r->irt) {   /* (scanned once per row index, shared by every worker's f2rows) */
                pthread_mutex_lock(&f2smu);   /* (keyed by the target's path: --items and --val TSVs share the cache) */
                int si = -1, bad = 0;
                for (int i = 0; i < F2SN; i++)
                    if (!strcmp(F2SK[i], tgp)) { si = i; break; }
                if (si >= 0) r->blk = F2SB[si], r->nb = F2SNB[si];
                else if (!(bad = f2scan(r))) {
                    F2SB = realloc(F2SB, sizeof *F2SB * (size_t)(F2SN + 1)), F2SNB = realloc(F2SNB, sizeof *F2SNB * (size_t)(F2SN + 1)), F2SK = realloc(F2SK, sizeof *F2SK * (size_t)(F2SN + 1));
                    F2SB[F2SN] = r->blk, F2SNB[F2SN] = r->nb, F2SK[F2SN] = strdup(tgp), F2SN++;
                }
                pthread_mutex_unlock(&f2smu);
                if (bad) return fclose(f), -1;
            }
        }
        if (!up4) f2up_add(r->ct, 0), f2up_add(r->co, 0), f2up_add(r->tg, 0), f2up_add(r->cf, 0), f2up_add(r->fv, 0), f2up_add(r->fh, 0);
        if (unet2_umb()) umb_load(ctp, &r->umb);
        double wmu, wsd;
        if (wscan_on()) {   /* (mode 1, bankstat: the S1 bank's mapping, x = (u8 - mu) / sd of the source scan) */
            if (wscan_get(ctp, &wmu, &wsd)) return fclose(f), -1;
            r->hasn = 1, r->snorm[0] = 0, r->snorm[1] = 255, r->snorm[2] = wmu, r->snorm[3] = 1 / wsd;
        } else if (scanstat_on()) {   /* (inference normalises by the scan's statistics: the crops alike) */
            scanstat ss;
            if (scanstat_get(r->ct, ctp, &ss)) return fprintf(stderr, "mega ft2: %s: scan statistics failed\n", nm), fclose(f), -1;
            if (normmap_on()) normmap(&ss.mu, &ss.sd);   /* (ss: this row's copy) */
            r->hasn = 1, r->snorm[0] = 0, r->snorm[1] = 255, r->snorm[2] = ss.mu, r->snorm[3] = 1 / ss.sd, r->pth = ss.t;
        }
        long long b[6];
        const int hb = *bx && strcmp(bx, "-") && sscanf(bx, "%lld,%lld,%lld,%lld,%lld,%lld", &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]) == 6;
        for (int a = 0; a < 3; a++) r->lo[a] = hb ? b[a] : 0, r->hi[a] = hb ? b[3 + a] : r->sh[a];
        if (r->hi[0] - r->lo[0] < FP || r->hi[1] - r->lo[1] < FP || r->hi[2] - r->lo[2] < FP) { fprintf(stderr, "mega ft2: %s is smaller than P, skipped\n", nm); continue; }
        n++;
    }
    fclose(f);
    *out = R;
    return n;
}
/* "up4:" rows (a 9.362 um item at 2.4 um, its arrays read 4x): the CT by trilinear (sample centres, (j + 0.5) / 4 - 0.5, edges
   clamped: infer2's SR4 "-"), targets and confidences nearest; the coarse input is the 9 um CT itself */
/* (the up4 handles' registry: growable and locked - 12-20: it was a fixed 1024 entries, unlocked; every worker's f2rows opens its own
   handles, so with 231 up4 rows x 3 handles x (main + 8 workers) the workers' handles were never registered and read natively -
   the up4 crops of every S2 run read 9 um arrays at 2.4 um coordinates: 0.003 labelled) */
static nt_arr **F2UPA;
static int *F2UPM, F2UPC, F2UPCAP;
static pthread_mutex_t f2upmu = PTHREAD_MUTEX_INITIALIZER;
static void f2up_add(nt_arr *A, int m)
{
    if (!A) return;
    pthread_mutex_lock(&f2upmu);
    if (F2UPC == F2UPCAP) F2UPCAP = F2UPCAP ? 2 * F2UPCAP : 4096, F2UPA = realloc(F2UPA, sizeof *F2UPA * (size_t)F2UPCAP), F2UPM = realloc(F2UPM, sizeof *F2UPM * (size_t)F2UPCAP);
    F2UPA[F2UPC] = A, F2UPM[F2UPC++] = m;
    pthread_mutex_unlock(&f2upmu);
}
static int f2up_mode(const nt_arr *A)
{
    pthread_mutex_lock(&f2upmu);
    int m = -1;
    for (int i = 0; i < F2UPC; i++)
        if (F2UPA[i] == A) { m = F2UPM[i]; break; }
    pthread_mutex_unlock(&f2upmu);
    if (m < 0) fprintf(stderr, "mega ft2: an array handle missing from the up4 registry (every row's handles are registered, native ones as 0): aborting\n"), abort();
    return m;
}
static int f2read(nt_arr *A, const int64_t lo[3], const int64_t hi[3], uint8_t *out);
static int f2read_up(nt_arr *A, int m, const int64_t lo[3], const int64_t hi[3], uint8_t *out)
{
    int64_t sh[3], nl[3], nh[3];
    nt_arr_shape(A, sh);
    for (int k = 0; k < 3; k++) {
        nl[k] = (int64_t)floor(((double)lo[k] + 0.5) / 4 - 0.5) - 1, nh[k] = (int64_t)ceil(((double)hi[k] + 0.5) / 4 - 0.5) + 2;
        nl[k] = nl[k] < 0 ? 0 : nl[k], nh[k] = nh[k] > sh[k] ? sh[k] : nh[k];
        if (nh[k] <= nl[k]) return 0;
    }
    const int64_t nd[3] = {nh[0] - nl[0], nh[1] - nl[1], nh[2] - nl[2]}, d[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    uint8_t *v = malloc((size_t)(nd[0] * nd[1] * nd[2]));
    const int64_t cr[6] = {nl[0], nl[1], nl[2], nd[0], nd[1], nd[2]};
    if (!v || nt_arr_read(A, cr, NT_D_U8, v)) return free(v), -1;
    int64_t *i0[3], *i1[3];
    float *wt[3];
    for (int k = 0; k < 3; k++) {
        i0[k] = malloc(sizeof(int64_t) * (size_t)d[k]), i1[k] = malloc(sizeof(int64_t) * (size_t)d[k]), wt[k] = malloc(sizeof(float) * (size_t)d[k]);
        for (int64_t j = 0; j < d[k]; j++) {
            const int64_t g = lo[k] + j;
            double f = fmin(fmax(((double)g + 0.5) / 4 - 0.5, 0), (double)(sh[k] - 1));
            if (m == 2) f = fmin(fmax(floor((double)g / 4), 0), (double)(sh[k] - 1));   /* (nearest: the 9 um voxel holding it) */
            int64_t a = (int64_t)f, b = a + 1 < sh[k] ? a + 1 : a;
            a = a < nl[k] ? nl[k] : a >= nh[k] ? nh[k] - 1 : a, b = b < nl[k] ? nl[k] : b >= nh[k] ? nh[k] - 1 : b;
            i0[k][j] = a - nl[k], i1[k][j] = b - nl[k], wt[k][j] = m == 2 ? 0.f : (float)(f - floor(f));
            if (g < 0 || g >= 4 * sh[k]) i0[k][j] = -1;   /* (outside the item: zeros) */
        }
    }
    for (int64_t z = 0; z < d[0]; z++)
        for (int64_t y = 0; y < d[1]; y++) {
            uint8_t *o = out + (z * d[1] + y) * d[2];
            if (i0[0][z] < 0 || i0[1][y] < 0) { memset(o, 0, (size_t)d[2]); continue; }
            const uint8_t *p00 = v + (i0[0][z] * nd[1] + i0[1][y]) * nd[2], *p01 = v + (i0[0][z] * nd[1] + i1[1][y]) * nd[2],
                          *p10 = v + (i1[0][z] * nd[1] + i0[1][y]) * nd[2], *p11 = v + (i1[0][z] * nd[1] + i1[1][y]) * nd[2];
            const float wz = wt[0][z], wy = wt[1][y];
            for (int64_t x = 0; x < d[2]; x++) {
                if (i0[2][x] < 0) { o[x] = 0; continue; }
                const int64_t a = i0[2][x], b = i1[2][x];
                const float wx = wt[2][x];
                const float c0 = (p00[a] * (1 - wx) + p00[b] * wx) * (1 - wy) + (p01[a] * (1 - wx) + p01[b] * wx) * wy,
                            c1 = (p10[a] * (1 - wx) + p10[b] * wx) * (1 - wy) + (p11[a] * (1 - wx) + p11[b] * wx) * wy;
                o[x] = (uint8_t)nearbyintf(fminf(fmaxf(c0 * (1 - wz) + c1 * wz, 0), 255));
            }
        }
    for (int k = 0; k < 3; k++) free(i0[k]), free(i1[k]), free(wt[k]);
    free(v);
    return 0;
}
/* [lo, hi) of an array (zeros outside it; null: zeros) */
static int f2read(nt_arr *A, const int64_t lo[3], const int64_t hi[3], uint8_t *out)
{
    const int64_t d[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    memset(out, 0, (size_t)(d[0] * d[1] * d[2]));
    if (!A) return 0;
    const int um = f2up_mode(A);
    if (um) return f2read_up(A, um, lo, hi, out);
    int64_t sh[3], a[3], b[3];
    nt_arr_shape(A, sh);
    for (int k = 0; k < 3; k++) { a[k] = lo[k] < 0 ? 0 : lo[k], b[k] = hi[k] > sh[k] ? sh[k] : hi[k]; if (b[k] <= a[k]) return 0; }
    const int64_t w[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, cr[6] = {a[0], a[1], a[2], w[0], w[1], w[2]};
    uint8_t *tmp = malloc((size_t)(w[0] * w[1] * w[2]));
    if (!tmp || nt_arr_read(A, cr, NT_D_U8, tmp)) return free(tmp), -1;
    for (int64_t z = 0; z < w[0]; z++)
        for (int64_t y = 0; y < w[1]; y++)
            memcpy(out + ((z + a[0] - lo[0]) * d[1] + (y + a[1] - lo[1])) * d[2] + (a[2] - lo[2]), tmp + (z * w[1] + y) * w[2], (size_t)w[2]);
    free(tmp);
    return 0;
}
/* unet2_norm from a histogram: x = (clamp(u, 0, 255) - mu) / sd, the foreground's (bins > 0) unless 1000 voxels or fewer */
static void f2norm(const int64_t h[256], double p[4])
{
    double s = 0, q = 0, sa = 0, qa = 0, k = 0, na = 0;
    for (int v = 0; v < 256; v++) {
        sa += (double)h[v] * v, qa += (double)h[v] * v * v, na += (double)h[v];
        if (v) s += (double)h[v] * v, q += (double)h[v] * v * v, k += (double)h[v];
    }
    const int fg = k > 1000;
    const double nn = fg ? k : na, mu = (fg ? s : sa) / nn, sd = fmax(sqrt(fmax((fg ? q : qa) / nn - mu * mu, 0)), 1e-6);
    p[0] = 0, p[1] = 255, p[2] = mu, p[3] = 1 / sd;
}
/* one crop: 0, -1 */
static int f2make(f2row *R, int nr, double wsum, uint64_t idx, f2crop *o)
{
    const int64_t P = FP, n = P * P * P;
    uint64_t sd = f2mix(FSEED * 1000003u + idx), r = f2mix(sd ^ 0x71);
    double pick = f2u(&r) * wsum;
    int ri = 0;
    while (ri < nr - 1 && (pick -= R[ri].w) >= 0) ri++;
    f2row *w = &R[ri];
    o->fb = nullptr;
    int64_t q[3] = {0, 0, 0}, phi[3];
    uint8_t *pc = malloc((size_t)n);
    uint8_t *pt = malloc((size_t)n);
    const char *vq = getenv("MEGA_FT2_VQ");   /* (MEGA_FT2_VQ=z,y,x: every crop at that origin - the infer2 tensor check; MEGA_FT2_VDUMP) */
    long long vqz, vqy, vqx;
    if (vq && sscanf(vq, "%lld,%lld,%lld", &vqz, &vqy, &vqx) == 3) {
        q[0] = vqz, q[1] = vqy, q[2] = vqx;
        for (int a = 0; a < 3; a++) phi[a] = q[a] + P;
        if (f2read(w->ct, q, phi, pc)) return free(pc), free(pt), -1;
    } else
    for (int t = 0; t < 16; t++) {   /* (a place with >= 30 % foreground and, irt rows, >= 10 % labelled: irt 0 is no label) */
        if (w->nb > 0) {   /* (a labelled block, jittered +-P/8: f2scan) */
            const int32_t *bk = w->blk + 3 * (int64_t)(f2mix(r += 0x9e37) % (uint64_t)w->nb);
            for (int a = 0; a < 3; a++) {
                const int64_t o = bk[a] + 16 - P / 2 + (int64_t)(f2mix(r += 0x9e37) % (uint64_t)(P / 4 + 1)) - P / 8;
                q[a] = o < w->lo[a] ? w->lo[a] : o > w->hi[a] - P ? w->hi[a] - P : o, phi[a] = q[a] + P;
            }
        } else
        for (int a = 0; a < 3; a++) q[a] = w->lo[a] + (int64_t)(f2mix(r += 0x9e37) % (uint64_t)(w->hi[a] - w->lo[a] - P + 1)), phi[a] = q[a] + P;
        if (f2read(w->ct, q, phi, pc) || (w->irt && f2read(w->tg, q, phi, pt))) return free(pc), free(pt), -1;
        int64_t nz = 0, nl = 0;
        for (int64_t i = 0; i < n; i += 64) nz += pc[i] != 0, nl += w->irt ? pt[i] != 0 : 1;
        if (nz * 64 >= n * 3 / 10 && nl * 64 >= n / 10) break;
    }
    free(pt);
    if (unet2_umb()) {   /* (the umbilicus at the crop's centre, dropped FUD of the time, flipped as the crop) */
        uint64_t ru = f2mix(sd ^ 0x756d62);
        umb_vec(&w->umb, (double)q[0] + 0.5 * (double)P, (double)q[1] + 0.5 * (double)P, (double)q[2] + 0.5 * (double)P, o->umb);
        if (f2u(&ru) < FUD) o->umb[0] = o->umb[1] = o->umb[2] = 0;
        umb_flip(o->umb, aug2_flip_code(&FC, sd));
    }
    int64_t clo[3], chi[3];
    aug2_coarse_box(&FC, q, P, clo, chi);
    aug_vol C;
    uint8_t *cb = nullptr;
    if (w->co) {
        const int64_t cd[3] = {chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]};
        if (!(cb = malloc((size_t)(cd[0] * cd[1] * cd[2]))) || f2read(w->co, clo, chi, cb)) return free(pc), free(cb), -1;
        const double off = (FC.s - 1) / (2 * FC.s);
        C = (aug_vol){cb, {cd[0], cd[1], cd[2]}, {(double)clo[0] + off, (double)clo[1] + off, (double)clo[2] + off}, 0};
    } else {
        int64_t flo[3], fhi[3];
        for (int a = 0; a < 3; a++) flo[a] = clo[a] * (int64_t)FC.s, fhi[a] = chi[a] * (int64_t)FC.s;
        const int64_t fd[3] = {fhi[0] - flo[0], fhi[1] - flo[1], fhi[2] - flo[2]};
        uint8_t *fb = malloc((size_t)(fd[0] * fd[1] * fd[2]));
        if (!fb || f2read(w->ct, flo, fhi, fb)) return free(pc), free(fb), -1;
        const aug_vol Fv = {fb, {fd[0], fd[1], fd[2]}, {(double)flo[0], (double)flo[1], (double)flo[2]}, 0};
        if (aug_vol_boxmean(&Fv, FC.s, &C)) return free(pc), free(fb), -1;
        cb = (uint8_t *)C.v;
        free(fb);
    }
    aug2_geo g;
    if (aug2_geo_make(&FC, sd, &C, q, P, w->sh, &g)) return free(pc), free(cb), -1;
    int bad = 0;
    o->g = (aug2_geo){0};
    if (g.on && FGPU) {   /* (the source box and the lattice go to the step) */
        for (int a = 0; a < 3; a++) o->d[a] = g.hi[a] - g.lo[a];
        const size_t nb = (size_t)(o->d[0] * o->d[1] * o->d[2]);
        o->ct = malloc(nb), o->tg = malloc(nb), o->cf = w->cf ? malloc(nb) : nullptr, o->va = nullptr;
        bad = !o->ct || !o->tg || f2read(w->ct, g.lo, g.hi, o->ct) || f2read(w->tg, g.lo, g.hi, o->tg) || (w->cf && f2read(w->cf, g.lo, g.hi, o->cf));
        free(cb), free(pc);
        if (bad) return aug2_geo_free(&g), free(o->ct), free(o->tg), free(o->cf), -1;
        int64_t h[256], nl = 0;
        aug2_geo_hist(&g, o->ct, P, h);
        f2norm(h, o->norm);
        if (w->hasn) memcpy(o->norm, w->snorm, sizeof o->norm);
        const int64_t nn = g.nk[0] * g.nk[1] * g.nk[2];
        for (int a = 0; a < 3; a++) {
            float mn = 0;
            for (int64_t i = 0; i < nn; i++) mn = fminf(mn, g.lat[a * nn + i]);
            /* (both ends of the item inside the box with samples below it: the far end is not used - those samples past the item's
               end, if any, then read the zeros as valid; a box over the whole axis, rare) */
            o->off[a] = g.hi[a] == w->sh[a] && !(g.lo[a] == 0 && mn < 0) ? FD - o->d[a] : 0;
            if (o->d[a] > FD) { aug2_geo_free(&g), free(o->ct), free(o->tg), free(o->cf); return -1; }
            for (int64_t i = 0; i < nn; i++) g.lat[a * nn + i] += (float)o->off[a];
        }
        for (size_t i = 0; i < nb; i += 8) nl += (w->irt ? o->tg[i] != 0 : 1) && (!o->cf || o->cf[i]);
        o->lab = (double)nl * 8 / (double)nb, o->irt = w->irt, o->seed = sd, o->row = ri, o->g = g, o->pth = w->pth;
        if (getenv("MEGA_FT2_LABDBG")) printf("crop %s (nb %lld): geo box %lld..%lld %lld..%lld %lld..%lld, q %lld %lld %lld, labelled %.4f\n", w->name, (long long)w->nb,
                                              (long long)g.lo[0], (long long)g.hi[0], (long long)g.lo[1], (long long)g.hi[1], (long long)g.lo[2], (long long)g.hi[2], (long long)q[0], (long long)q[1], (long long)q[2], o->lab);
        o->flipped = !aug2_flip_geo(&o->g, aug2_flip_code(&FC, sd));   /* (the output's flip as the lattice's: one program, not 32) */
        return 0;
    }
    for (int a = 0; a < 3; a++) o->d[a] = P;
    o->ct = malloc((size_t)n), o->tg = malloc((size_t)n), o->va = malloc((size_t)n), o->cf = w->cf ? malloc((size_t)n) : nullptr;
    if (g.on) {
        const size_t nb = (size_t)((g.hi[0] - g.lo[0]) * (g.hi[1] - g.lo[1]) * (g.hi[2] - g.lo[2]));
        uint8_t *bc = malloc(nb), *bt = malloc(nb), *bf = w->cf ? malloc(nb) : nullptr;
        bad = !bc || !bt || f2read(w->ct, g.lo, g.hi, bc) || f2read(w->tg, g.lo, g.hi, bt) || (w->cf && f2read(w->cf, g.lo, g.hi, bf)) ||
              aug2_geo_sample(&g, P, bc, bt, bf, o->ct, o->tg, o->cf, o->va, 1);
        free(bc), free(bt), free(bf);
    } else {
        memcpy(o->ct, pc, (size_t)n), memset(o->va, 255, (size_t)n);
        bad = f2read(w->tg, q, phi, o->tg) || (w->cf && f2read(w->cf, q, phi, o->cf));
        if (!bad && FFW > 0 && FFON && w->fv && !(aug2_flip_code(&FC, sd) & 16)) {
            o->fb = malloc(2 * (size_t)n);
            bad = !o->fb || f2read(w->fv, q, phi, o->fb) || f2read(w->fh, q, phi, o->fb + n);
        }
    }
    aug2_geo_free(&g), free(cb), free(pc);
    if (bad) return free(o->ct), free(o->tg), free(o->va), free(o->cf), free(o->fb), o->fb = nullptr, -1;
    const unsigned fc = aug2_flip_code(&FC, sd);   /* (the flip on the host: one program, not 32) */
    aug2_flip_u8(o->ct, P, fc), aug2_flip_u8(o->tg, P, fc), aug2_flip_u8(o->va, P, fc), aug2_flip_u8(o->cf, P, fc), o->flipped = 1;
    if (o->fb) aug2_flip_u8(o->fb, P, fc), aug2_flip_u8(o->fb + n, P, fc);
    int64_t h[256];
    aug2_hist(o->ct, n, h);
    f2norm(h, o->norm);
    if (w->hasn) memcpy(o->norm, w->snorm, sizeof o->norm);
    o->irt = w->irt, o->seed = sd, o->row = ri, o->pth = w->pth;
    int64_t nl = 0;
    for (int64_t i = 0; i < n; i += 8) nl += (w->irt ? o->tg[i] != 0 : 1) && o->va[i] && (!o->cf || o->cf[i]);
    o->lab = (double)nl * 8 / (double)n;
    if (getenv("MEGA_FT2_LABDBG")) printf("crop %s (nb %lld): q %lld %lld %lld, labelled %.4f\n", w->name, (long long)w->nb, (long long)q[0], (long long)q[1], (long long)q[2], o->lab);
    return 0;
}
static void *f2worker(void *arg)
{
    (void)arg;
    f2row *R;
    const int nr = f2rows(FTSV, &R);   /* (each worker its own array handles) */
    if (nr <= 0) return nullptr;
    double ws = 0;
    for (int i = 0; i < nr; i++) ws += R[i].w;
    while (!atomic_load(&fstop)) {
        f2crop c;
        const long long ix = atomic_fetch_add(&fnext, 1);
        const int bad = f2make(R, nr, ws, (uint64_t)ix, &c);
        if (FDET) {
            if (bad) fprintf(stderr, "mega ft2: crop %lld failed\n", ix);
            pthread_mutex_lock(&fmu);
            while (ix >= ftaken + FQ && !atomic_load(&fstop)) pthread_cond_wait(&fcv2, &fmu);
            if (ix < ftaken + FQ) FQB[ix % FQ] = c, FFULL[ix % FQ] = bad ? 2 : 1;
            pthread_cond_broadcast(&fcv);
            pthread_mutex_unlock(&fmu);
            continue;
        }
        if (bad) { fprintf(stderr, "mega ft2: a crop failed\n"); sleep(1); continue; }
        pthread_mutex_lock(&fmu);
        while (fqn == FQ && !atomic_load(&fstop)) pthread_cond_wait(&fcv2, &fmu);
        FQB[(fqh + fqn++) % FQ] = c;
        pthread_cond_broadcast(&fcv);
        pthread_mutex_unlock(&fmu);
    }
    return nullptr;
}
/* (--det) everything of a crop the step reads */
static uint64_t f2hash(const f2crop *k)
{
    uint64_t h = 1469598103934665603ull;
    const size_t n = (size_t)(k->d[0] * k->d[1] * k->d[2]);
    const void *b[] = {k->ct, k->tg, k->cf, k->va, k->norm, k->g.on ? k->g.lat : nullptr};
    const size_t z[] = {n, n, n, n, sizeof k->norm, k->g.on ? 3 * sizeof *k->g.lat * (size_t)(k->g.nk[0] * k->g.nk[1] * k->g.nk[2]) : 0};
    for (int i = 0; i < 6; i++)
        for (size_t j = 0; b[i] && j < z[i]; j += 8) {   /* (a word at a time) */
            uint64_t v = 0;
            memcpy(&v, (const uint8_t *)b[i] + j, z[i] - j < 8 ? z[i] - j : 8);
            h = (h ^ v) * 1099511628211ull, h ^= h >> 32;
        }
    return h;
}
static f2crop f2take(void)
{
    pthread_mutex_lock(&fmu);
    if (FDET) {
        for (int st = 0; st != 1; pthread_cond_broadcast(&fcv2)) {
            while (!(st = FFULL[ftaken % FQ])) pthread_cond_wait(&fcv, &fmu);
            FFULL[ftaken++ % FQ] = 0;
        }
        f2crop c = FQB[(ftaken - 1) % FQ];
        pthread_mutex_unlock(&fmu);
        return c;
    }
    while (!fqn) pthread_cond_wait(&fcv, &fmu);
    f2crop c = FQB[fqh];
    fqh = (fqh + 1) % FQ, fqn--;
    pthread_cond_broadcast(&fcv2);
    pthread_mutex_unlock(&fmu);
    return c;
}
/* the process's resident memory (MB) and nwc's programs built so far: the step log's leak watch (--leak-check) */
typedef struct { int programs, compiles, runs; } f2jst;   /* (nwc jit.h nwc_jit_stats' leading fields) */
extern f2jst nwc_jit_get_stats(void);
static double f2rss(void)
{
    long pg = 0, rs = 0;
    FILE *f = fopen("/proc/self/statm", "r");
    if (f) { if (fscanf(f, "%ld %ld", &pg, &rs) != 2) rs = 0; fclose(f); }
    return (double)rs * (double)sysconf(_SC_PAGESIZE) / 1e6;
}
static double f2now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
/* the step's graph */
static nt f2loss(const aug2_cfg *c, const f2crop *k, const aug2_in *in);
/* a GPU-sample crop's box into FPAD[i] (FD^3, at k->off, zeros around) */
static void f2pad(const uint8_t *src, const f2crop *k, uint8_t *dst)
{
    const int64_t D = FD, *d = k->d, *o = k->off;
    memset(dst, 0, (size_t)(D * D * D));
    for (int64_t z = 0; z < d[0]; z++)
        for (int64_t y = 0; y < d[1]; y++) memcpy(dst + ((z + o[0]) * D + y + o[1]) * D + o[2], src + (z * d[1] + y) * d[2], (size_t)d[2]);
}
static nt f2graph(const aug2_cfg *c, const f2crop *k)
{
    const int64_t P = FP, *Pd = k->d;
    if (k->g.on && FGPU && k->ct) {
        const int64_t Dd[3] = {FD, FD, FD};
        f2pad(k->ct, k, FPAD[0]), f2pad(k->tg, k, FPAD[1]);
        if (k->cf) f2pad(k->cf, k, FPAD[2]);
        aug2_in in = {.ct = nt_input_ref(NT_U8, 3, Dd, FPAD[0]), .tg = nt_input_ref(NT_U8, 3, Dd, FPAD[1]), .cf = k->cf ? nt_input_ref(NT_U8, 3, Dd, FPAD[2]) : nullptr,
                      .valid = nullptr, .irt = k->irt, .norm = {k->norm[0], k->norm[1], k->norm[2], k->norm[3]}, .flipped = k->flipped};
        return f2loss(c, k, &in);
    }
    aug2_in in = {.ct = nt_input(NT_U8, 3, Pd, k->ct), .tg = nt_input(NT_U8, 3, Pd, k->tg), .cf = k->cf ? nt_input(NT_U8, 3, Pd, k->cf) : nullptr,
                  .valid = k->va ? nt_input(NT_U8, 3, Pd, k->va) : nullptr, .irt = k->irt, .norm = {k->norm[0], k->norm[1], k->norm[2], k->norm[3]},
                  .flipped = k->flipped};
    return f2loss(c, k, &in);
}
/* aug2_apply -> the student -> the ink loss */
static nt f2loss(const aug2_cfg *c, const f2crop *k, const aug2_in *in)
{
    const int64_t P = FP;
    nt x, t, m;
    aug2_apply(c, k->seed, k->g.on ? &k->g : nullptr, P, in, &x, &t, &m);
    if (unet2_umb()) x = umb_input(k->umb, P, x);
    if (k->pth > 0 && getenv("MEGA_FT2_NEGPAP") && atoi(getenv("MEGA_FT2_NEGPAP"))) {
        /* (MEGA_FT2_NEGPAP=1, 12-20: a negative label counts only on papyrus - CT at or above the scan's papyrus threshold, on the
           normalised input x = (u8 - mu) / sd before the net; positives always. The p4n shells' negatives were 41 % air, and the
           ink head learnt brightness: val .65 = raw CT's .647, papyrus-only .53) */
        const double xt = ((double)k->pth - k->norm[2]) * k->norm[3];
        nt xs = nt_reshape(nt_slice(x, (int64_t[]){0, 0, 0, 0, 0}, (int64_t[]){1, 1, P, P, P}), 4, (int64_t[]){1, P, P, P});
        nt tp = nt_reshape(t, 4, (int64_t[]){1, P, P, P});
        nt keep = nt_max(nt_cast(nt_ge(xs, nt_const(xt)), NT_F32), nt_cast(nt_gt(tp, nt_const(0.5)), NT_F32));
        m = nt_mul(m, keep);
    }
    nt_mega2_out o;
    nt h = unet2_forward(x, &o);
    /* MEGA2_SLAB=S: the loss per z-slab of S planes, each slab's mean weighted by its share (nwc's slice fold makes a slice of h
       the slab's own head: no full-size head, loss or gradient; Dice is then per slab) */
    const int64_t S = getenv("MEGA2_SLAB") && atoll(getenv("MEGA2_SLAB")) > 0 ? atoll(getenv("MEGA2_SLAB")) : P;
    nt L = nullptr;
    for (int64_t a = 0; a < P; a += S) {
        const int64_t b = a + S < P ? a + S : P;
        nt ink = nt_slice(h, (int64_t[]){0, U2_INK, a, 0, 0}, (int64_t[]){1, U2_INK + 1, b, P, P});
        nt ts = nt_slice(t, (int64_t[]){0, 0, a, 0, 0}, (int64_t[]){1, 1, b, P, P}), ms = nt_slice(m, (int64_t[]){0, a, 0, 0}, (int64_t[]){1, b, P, P});
        nt l = nt_muls(nt_soft_bce_dice(ink, ts, ms, 1.0, 1.0), (double)(b - a) / (double)P);
        L = L ? nt_add(L, l) : l;
    }
    if (k->fb && FFWT) {   /* (MEGA_FIBRE: the fibre head per slab, as the ink's) */
        nt fl = nt_add(nt_conv(o.f0, FFWT, (int[]){1, 1, 1}, (int[]){0, 0, 0}, (int[]){1, 1, 1}, 1), FFB);
        nt tf = nt_muls(nt_cast(nt_input(NT_U8, 5, (int64_t[]){1, 2, P, P, P}, k->fb), NT_F32), 1.0 / 255);
        for (int64_t a = 0; a < P; a += S) {
            const int64_t b = a + S < P ? a + S : P;
            nt ms = nt_slice(m, (int64_t[]){0, a, 0, 0}, (int64_t[]){1, b, P, P});
            for (int64_t ch = 0; ch < 2; ch++) {
                nt lg = nt_slice(fl, (int64_t[]){0, ch, a, 0, 0}, (int64_t[]){1, ch + 1, b, P, P}), ts = nt_slice(tf, (int64_t[]){0, ch, a, 0, 0}, (int64_t[]){1, ch + 1, b, P, P});
                L = nt_add(L, nt_muls(nt_soft_bce_dice(lg, ts, ms, 1.0, 1.0), FFW * (double)(b - a) / (double)P));
            }
        }
    }
    return L;
}
/* ---- held-out validation (--val TSV: items2 rows kept out of --items; never p4h or the harness band): VN fixed crops (made once,
   no augmentation, no deform, no flips), the ink head's AUC over the labelled voxels (m > 0, ink: t > 0.5) at k 0 (the voxel) and
   k 2 (the prediction's maximum over a cube of +-8 fine voxels: the harness's k 2 is +-2 voxels at 9.362 um along the normal, here
   a cube, so a little kinder) ---- */
static f2crop *VC;
static int VN;
static float *VX[3];
static int f2val_make(const char *tsv, int n)
{
    f2row *R;
    const int nr = f2rows(tsv, &R);
    if (nr <= 0) return fprintf(stderr, "mega ft2: --val %s: no rows\n", tsv), -1;
    double ws = 0;
    for (int i = 0; i < nr; i++) ws += R[i].w;
    const aug2_cfg keep = FC;
    FC = aug2_cfg_default();
    FC.geo_p = FC.int_p = FC.rc_p = FC.il_p = FC.inv_p = FC.blank_p = 0, FC.flips = 0;
    const double fud = FUD;
    FUD = 0;
    VC = calloc((size_t)n, sizeof *VC);
    for (uint64_t idx = 0; VN < n && idx < (uint64_t)n * 8; idx++)
        if (!f2make(R, nr, ws, 0x7a1000000ull + idx, &VC[VN])) VN++;
    FC = keep, FUD = fud;
    const int64_t P3 = FP * FP * FP;
    for (int i = 0; i < 3; i++) VX[i] = nt_host_alloc(sizeof(float) * (size_t)P3);
    printf("mega ft2: --val %s: %d rows, %d fixed crops\n", tsv, nr, VN);
    return VN ? 0 : -1;
}
static void f2max1(float *v, int64_t P, int axis, int r, float *tmp)   /* the max over +-r along one axis, in place */
{
    const int64_t st = axis == 0 ? P * P : axis == 1 ? P : 1;
    for (int64_t a = 0; a < P; a++)
        for (int64_t b = 0; b < P; b++) {
            const int64_t base = axis == 0 ? a * P + b : axis == 1 ? a * P * P + b : (a * P + b) * P;
            for (int64_t i = 0; i < P; i++) tmp[i] = v[base + i * st];
            for (int64_t i = 0; i < P; i++) {
                float m = tmp[i];
                for (int64_t j = i - r < 0 ? 0 : i - r; j <= i + r && j < P; j++) m = fmaxf(m, tmp[j]);
                v[base + i * st] = m;
            }
        }
}
static double f2auc(const int64_t *hp, const int64_t *hn, int nb)   /* the AUC from score histograms (ties half) */
{
    double np = 0, nn = 0, a = 0, below = 0;
    for (int i = 0; i < nb; i++) np += (double)hp[i], nn += (double)hn[i];
    for (int i = 0; i < nb; i++) a += (double)hp[i] * (below + 0.5 * (double)hn[i]), below += (double)hn[i];
    return np > 0 && nn > 0 ? a / (np * nn) : NAN;
}
static void f2val(int step)
{
    enum { NB = 4096 };
    const int64_t P = FP, P3 = P * P * P;
    int64_t *h = calloc(4 * NB, sizeof *h);   /* (k 0 ink, k 0 not, k 2 ink, k 2 not) */
    int64_t *hp = calloc(4 * NB, sizeof *hp);   /* (the same over papyrus voxels only: CT >= the scan's threshold) */
    int64_t *hf = calloc(4 * NB, sizeof *hf);   /* (MEGA_FIBRE: v fibre, v not, h fibre, h not - against the teacher's p > 0.5, papyrus voxels) */
    float *fv = FFWT ? malloc(sizeof(float) * 2 * (size_t)P3) : nullptr;
    int nfv = 0;
    float *tmp = malloc(sizeof(float) * (size_t)P);
    aug2_cfg c = aug2_cfg_default();
    c.geo_p = c.int_p = c.rc_p = c.il_p = c.inv_p = c.blank_p = 0, c.flips = 0;
    for (int v = 0; v < VN; v++) {
        const f2crop *k = &VC[v];
        nt_step_begin();
        aug2_in in = {.ct = nt_input_ref(NT_U8, 3, k->d, k->ct), .tg = nt_input_ref(NT_U8, 3, k->d, k->tg), .cf = k->cf ? nt_input_ref(NT_U8, 3, k->d, k->cf) : nullptr,
                      .valid = k->va ? nt_input_ref(NT_U8, 3, k->d, k->va) : nullptr, .irt = k->irt, .norm = {k->norm[0], k->norm[1], k->norm[2], k->norm[3]}};
        nt x, t, m;
        aug2_apply(&c, k->seed, nullptr, P, &in, &x, &t, &m);
        if (unet2_umb()) x = umb_input(k->umb, P, x);
        nt_mega2_out o;
        nt hh = unet2_forward(x, &o);
        const char *vdd = v == 0 ? getenv("MEGA_FT2_VDUMP") : nullptr;
        float *vxx = vdd ? malloc(sizeof(float) * (size_t)P3) : nullptr;
        if (vxx) nt_out(x, vxx);
        nt_out(nt_sigmoid(nt_slice(hh, (int64_t[]){0, U2_INK, 0, 0, 0}, (int64_t[]){1, U2_INK + 1, P, P, P})), VX[0]), nt_out(t, VX[1]), nt_out(m, VX[2]);
        if (fv && k->fb) nt_out(nt_sigmoid(nt_add(nt_conv(o.f0, FFWT, (int[]){1, 1, 1}, (int[]){0, 0, 0}, (int[]){1, 1, 1}, 1), FFB)), fv);
        nt_step_end();
        if (vxx) {
            wfile(vdd, "x.f32", vxx, sizeof(float) * (size_t)P3), wfile(vdd, "y.f32", VX[0], sizeof(float) * (size_t)P3), free(vxx);
            printf("mega ft2: val crop 0 dumped to %s (row %d, norm %g %g %g %g, P %lld)\n", vdd, k->row, k->norm[0], k->norm[1], k->norm[2], k->norm[3], (long long)P);
        }
        if (fv && k->fb) {
            nfv++;
            for (int ch = 0; ch < 2; ch++)
                for (int64_t i = 0; i < P3; i++) {
                    if (!k->ct[i]) continue;
                    int b = (int)(fv[ch * P3 + i] * NB);
                    b = b < 0 ? 0 : b >= NB ? NB - 1 : b;
                    hf[(2 * ch + (k->fb[ch * P3 + i] > 127 ? 0 : 1)) * NB + b]++;
                }
        }
        for (int pass = 0; pass < 2; pass++) {
            if (pass)
                for (int ax = 0; ax < 3; ax++) f2max1(VX[0], P, ax, 8, tmp);
            for (int64_t i = 0; i < P3; i++) {
                if (VX[2][i] <= 0) continue;
                int b = (int)(VX[0][i] * NB);
                b = b < 0 ? 0 : b >= NB ? NB - 1 : b;
                h[(2 * pass + (VX[1][i] > 0.5f ? 0 : 1)) * NB + b]++;
                if (k->pth > 0 && !k->g.on && k->ct[i] >= k->pth) hp[(2 * pass + (VX[1][i] > 0.5f ? 0 : 1)) * NB + b]++;
            }
        }
    }
    int64_t npos = 0, nall = 0;
    for (int i = 0; i < NB; i++) npos += h[i], nall += h[i] + h[NB + i];
    if (unet2_umb()) {   /* (the umbilicus channels' weights: 0 at init; growing = the net uses them) */
        const int np = unet2_params(nullptr, nullptr);
        nt *p = malloc(sizeof *p * (size_t)np);
        const char **nm = malloc(sizeof *nm * (size_t)np);
        unet2_params(p, nm);
        for (int i = 0; i < np; i++)
            if (!strncmp(nm[i], "m2.umb.", 7)) {
                const int64_t n = nt_numel(p[i]);
                float *w = malloc(sizeof *w * (size_t)n);
                nt_param_get(p[i], w);
                double q = 0;
                for (int64_t j = 0; j < n; j++) q += (double)w[j] * w[j];
                printf("umbilicus weights at step %d: %s |w| %.4g (%lld)\n", step, nm[i], sqrt(q), (long long)n);
                free(w);
            }
        free(p), free(nm);
    }
    int64_t ppos = 0, pall = 0;
    for (int i = 0; i < NB; i++) ppos += hp[i], pall += hp[i] + hp[NB + i];
    if (pall) printf("val papyrus at step %d (%lld labelled papyrus voxels, ink %.3f): AUC k 0 %.4f k 2 %.4f\n", step, (long long)pall, (double)ppos / (double)pall,
                     f2auc(hp, hp + NB, NB), f2auc(hp + 2 * NB, hp + 3 * NB, NB));
    free(hp);
    printf("val at step %d (%d crops, %lld labelled voxels, ink %.3f): AUC k 0 %.4f k 2 %.4f\n", step, VN, (long long)nall, nall ? (double)npos / (double)nall : 0.0,
           f2auc(h, h + NB, NB), f2auc(h + 2 * NB, h + 3 * NB, NB));
    if (nfv) printf("fibre val at step %d (%d crops; vs the teacher's p > 0.5 on papyrus): AUC vertical %.4f horizontal %.4f\n", step, nfv,
                    f2auc(hf, hf + NB, NB), f2auc(hf + 2 * NB, hf + 3 * NB, NB));
    fflush(stdout);
    free(h), free(hf), free(fv), free(tmp);
}
int cmd_ft2(int argc, char **argv)
{
    unet2_prec_defaults();
    if (argc < 4) return fprintf(stderr, "usage: mega ft2 INIT|- OUTDIR --items TSV [--p P] [--steps N] [--lr LR] [--min-lr LR] [--warmup N] [--workers W] [--seed S] [--det 0|1] [--geo G] [--aug I,R,L,V,B] [--save N] [--gpu-sample 0|1] [--val TSV] [--val-every N (1000)] [--val-n N (8)] [--leak-check W]\n"), 2;
    const char *init = argv[2], *out = argv[3];
    int steps = 20000, warm = 500, nw = 4, save = 2000, vevery = 1000, vn = 8, leak = 0;
    const char *vtsv = nullptr;
    double lr0 = 1e-4, lr1 = 1e-6;
    FC = aug2_cfg_default();
    FC.geo_p = .5f, FC.int_p = .5f, FC.rc_p = .3f, FC.il_p = .3f, FC.blank_p = .1f;
    FC.max_box = 1.4;   /* (the GPU-sample source box FD^3 sized by it: 1.6 -> 1.4 is ~0.6 GB at P512; ft2test's deformed boxes were <= 1.2 P) */
    FTSV[0] = 0;
    for (int i = 4; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) return fprintf(stderr, "mega ft2: %s needs a value\n", a), 2;
        if (!strcmp(a, "--items")) snprintf(FTSV, sizeof FTSV, "%s", v);
        else if (!strcmp(a, "--p")) FP = atoll(v);
        else if (!strcmp(a, "--steps")) steps = atoi(v);
        else if (!strcmp(a, "--lr")) lr0 = atof(v);
        else if (!strcmp(a, "--min-lr")) lr1 = atof(v);
        else if (!strcmp(a, "--warmup")) warm = atoi(v);
        else if (!strcmp(a, "--workers")) nw = atoi(v);
        else if (!strcmp(a, "--seed")) FSEED = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--det")) FDET = atoi(v);
        else if (!strcmp(a, "--geo")) FC.geo_p = (float)atof(v);
        else if (!strcmp(a, "--flips")) FC.flips = atoi(v);   /* (0: no flips / transposes, for a fit test) */
        else if (!strcmp(a, "--save")) save = atoi(v);
        else if (!strcmp(a, "--gpu-sample")) FGPU = atoi(v);
        else if (!strcmp(a, "--val")) vtsv = v;
        else if (!strcmp(a, "--max-box")) FC.max_box = atof(v);
        else if (!strcmp(a, "--val-every")) vevery = atoi(v);
        else if (!strcmp(a, "--val-n")) vn = atoi(v);
        else if (!strcmp(a, "--leak-check")) leak = atoi(v);   /* (W: fail if a program is built or memory grows after W steps) */
        else if (!strcmp(a, "--aug")) {
            FC.int_p = FC.rc_p = FC.il_p = FC.inv_p = FC.blank_p = 0;
            sscanf(v, "%f,%f,%f,%f,%f", &FC.int_p, &FC.rc_p, &FC.il_p, &FC.inv_p, &FC.blank_p);
        } else return fprintf(stderr, "mega ft2: unknown %s\n", a), 2;
        i++;
    }
    if (!*FTSV || FP % 32 || nw < 1) return fprintf(stderr, "mega ft2: --items TSV needed, --p a multiple of 32, --workers >= 1\n"), 2;
    if (getenv("MEGA2_UMB_DROP")) FUD = atof(getenv("MEGA2_UMB_DROP"));
    f2row *R;
    const int nr = f2rows(FTSV, &R);
    if (nr <= 0) return fprintf(stderr, "mega ft2: no rows in %s\n", FTSV), 1;
    if (unet2_umb()) {
        int nu = 0;
        for (int i = 0; i < nr; i++) nu += R[i].umb.n > 0;
        printf("mega ft2: umbilicus channels (MEGA2_UMB): %d of %d rows have one (ZARR.umb.txt), dropout %.2f\n", nu, nr, FUD);
    }
    FD = ((int64_t)ceil(FC.max_box * (double)FP) + 2 + 15) / 16 * 16;
    if (FGPU && FC.geo_p > 0)
        for (int i = 0; i < 3; i++) FPAD[i] = nt_host_alloc((size_t)(FD * FD * FD));
    char d[1300];
    snprintf(d, sizeof d, "mkdir -p '%s'", out);
    if (system(d)) return 1;
    const int64_t P = FP;
    FFW = getenv("MEGA_FIBRE") ? atof(getenv("MEGA_FIBRE")) : 0;
    if (FFW > 0) {
        int nf = 0;
        for (int i = 0; i < nr; i++) nf += R[i].fv != nullptr;
        FFWT = unet2_param("fib.w", 5, (int64_t[]){2, unet2_cfg()->w[0], 1, 1, 1}, NT_M2_ZERO, 0), FFB = unet2_param("fib.b", 5, (int64_t[]){1, 2, 1, 1, 1}, NT_M2_ZERO, 0);
        printf("mega ft2: fibre head (MEGA_FIBRE=%g): %d of %d rows have fibre targets; crops without the deform or a z transpose\n", FFW, nf, nr);
    }
    {   /* the parameters (a first build on a blank crop), then INIT's weights before the optimiser's state exists. Scoring only (--steps 0):
           the build at P 64 - the parameters do not depend on P, and a P384 training step's plan (16.5 GB, w32 rms01) aborted the
           val-only run before it scored (job 1003) */
        const int64_t Pb = steps == 0 && P > 64 ? 64 : P, n = Pb * Pb * Pb;
        f2crop z = {.ct = calloc((size_t)n, 1), .tg = calloc((size_t)n, 1), .va = malloc((size_t)n), .norm = {0, 255, 0, 1}, .d = {Pb, Pb, Pb}};
        memset(z.va, 255, (size_t)n);
        FP = Pb;
        nt_step_begin();
        (void)f2graph(&FC, &z);
        nt_step_end();
        FP = P;
        free(z.ct), free(z.tg), free(z.va);
    }
    unet2_meta_pre();
    if (strcmp(init, "-") && nt_load(init)) return fprintf(stderr, "mega ft2: %s: cannot load\n", init), 1;
    if (strcmp(init, "-") && unet2_meta_post("mega ft2: INIT", 0)) return 1;
    if (strcmp(init, "-") && (unet2_meta_norm() == 1) != wscan_on())
        return fprintf(stderr, "mega ft2: INIT %s was trained with m2.meta.norm %d, this run %s: set MEGA_WSCAN=%d (train and infer normalisation match per model)\n",
                       init, unet2_meta_norm(), wscan_on() ? "MEGA_WSCAN=1" : "not", unet2_meta_norm() == 1), 2;
    const int np = unet2_params(nullptr, nullptr);
    nt *p = malloc(sizeof *p * (size_t)np), *g = malloc(sizeof *g * (size_t)np);
    unet2_params(p, nullptr);
    nt_opt opt = {0};
    nt_opt_init(&opt, NT_ADAMW, np, p);
    opt.lr = lr0, opt.wd = 0.05;
    snprintf(d, sizeof d, "%s/last.nwc", out);
    if (!access(d, R_OK)) {
        unet2_meta_pre();
        if (nt_load_opt(d, &opt)) return fprintf(stderr, "mega ft2: %s: cannot resume\n", d), 1;
        if (unet2_meta_post("mega ft2: resume", 0)) return 1;
    }
    const int nm = wscan_on() ? 1 : scanstat_on() ? normmap_on() ? 3 : 2 : 0;
    if (opt.t > 0 && unet2_meta_norm() >= 0 && unet2_meta_norm() != nm) return fprintf(stderr, "mega ft2: %s: m2.meta.norm %d, this run %d\n", d, unet2_meta_norm(), nm), 2;
    unet2_set_norm(nm);   /* (m2.meta.norm 2: scanstat.c's whole-scan v2 sidecars, level-0 boxes; S2 moves to 1, bankstat) */
    unet2_meta_tag();
    atomic_store(&fnext, (long long)opt.t * 2), ftaken = (long long)opt.t * 2;
    printf("mega ft2: P %lld, %d rows (%s), init %s, %.2fM parameters, lr %.3g -> %.3g (warm-up %d), %d steps from %lld, geo %.2f aug %.2f,%.2f,%.2f,%.2f,%.2f\n",
           (long long)P, nr, FTSV, init, (double)unet2_count() / 1e6, lr0, lr1, warm, steps, (long long)opt.t, FC.geo_p, FC.int_p, FC.rc_p, FC.il_p, FC.inv_p, FC.blank_p);
    fflush(stdout);
    if (vtsv && f2val_make(vtsv, vn)) return 1;
    if (VN && opt.t >= steps) {   /* (scoring only: INIT or OUTDIR's last.nwc at or past --steps, e.g. --steps 0) */
        f2val((int)opt.t);
        nt_opt_free(&opt);
        nt_free_all();
        return 0;
    }
    pthread_t *th = malloc(sizeof *th * (size_t)nw);
    for (int i = 0; i < nw; i++) pthread_create(&th[i], nullptr, f2worker, nullptr);
    float *lv = nt_host_alloc(sizeof(float));
    double t0 = f2now(), sl = 0, tw = 0, slab = 0, lkr = 0;
    int ns = 0, lkp = 0, nfib = 0;
    const int lk0 = (int)opt.t;
    const int dry = getenv("MCUDA_DRY") && *getenv("MCUDA_DRY") && strcmp(getenv("MCUDA_DRY"), "0");
    double kl[3] = {0, 0, 0}, kl0[3] = {0, 0, 0};
    int kn[3] = {0, 0, 0}, kn0[3] = {0, 0, 0};
    const int itfirst = (int)opt.t;
    const double lfl = getenv("MEGA_FT2_LABFLOOR") ? atof(getenv("MEGA_FT2_LABFLOOR")) : 0.006;   /* (about half the up4 mix's expected .012-.064 at P512) */
    const char *lexp = getenv("MEGA_FT2_LABEXP");   /* (the expected fraction, logged beside the measured: from the TSV's maker) */
    for (int it = (int)opt.t; it < steps; it++) {
        const double tq = f2now();
        f2crop k = f2take();
        tw += f2now() - tq;
        opt.lr = it < warm ? lr0 * (it + 1) / warm : lr1 + 0.5 * (lr0 - lr1) * (1 + cos(M_PI * (double)(it - warm) / (double)(steps > warm ? steps - warm : 1)));
        const uint64_t kh = FDET ? f2hash(&k) : 0;
        nt_step_begin();
        nt L = f2graph(&FC, &k);
        nt_grad(L, np, p, g);
        nt_opt_step(&opt, g);
        nt_out(L, lv);
        nt_step_end();
        nfib += k.fb != nullptr;
        free(k.ct), free(k.tg), free(k.va), free(k.cf), free(k.fb), aug2_geo_free(&k.g);
        if (FDET) printf("det %d: seed %016llx crop %016llx loss %a\n", it + 1, (unsigned long long)k.seed, (unsigned long long)kh, (double)lv[0]);
        if (isfinite(lv[0])) sl += lv[0], slab += k.lab, ns++;
        {   /* (labelled fraction by kind: up4 irt, native irt, prob; MEGA_FT2_LABFLOOR (0.02): an irt kind under it over the run's
               first 50 steps stops the run - 12-20, the up4 crops had been ~0 labelled for days) */
            const int kd = R[k.row].irt ? (R[k.row].up4 ? 0 : 1) : 2;
            kl[kd] += k.lab, kn[kd]++, kl0[kd] += k.lab, kn0[kd]++;
        }
        if ((it + 1) % 50 == 0) {
            printf("step %d: loss %.4f lr %.3g labelled %.3f | %.0f ms/step (wait %.0f) | rss %.0f MB, %d programs%s\n", it + 1, sl / fmax(ns, 1), opt.lr,
                   slab / fmax(ns, 1), (f2now() - t0) * 20, tw * 20, f2rss(), nwc_jit_get_stats().programs, FFW > 0 ? (snprintf(FFMSG, sizeof FFMSG, " | fibre crops %d", nfib), FFMSG) : "");
            fflush(stdout);
            printf("  labelled by kind%s%s%s: up4 %.3f (%d crops), native %.3f (%d), prob %.3f (%d)\n", lexp ? " (expected " : "", lexp ? lexp : "", lexp ? ")" : "", kn[0] ? kl[0] / kn[0] : 0.0, kn[0], kn[1] ? kl[1] / kn[1] : 0.0, kn[1],
                   kn[2] ? kl[2] / kn[2] : 0.0, kn[2]);
            for (int d = 0; d < 3; d++) kl[d] = 0, kn[d] = 0;
            sl = slab = 0, ns = 0, nfib = 0, tw = 0, t0 = f2now();
        }
        if (it + 1 == itfirst + 50)
            for (int d = 0; d < 2; d++)
                if (kn0[d] && kl0[d] / kn0[d] < lfl) {
                    printf("mega ft2: STARVED: %s rows' crops %.4f labelled over the first 50 steps (< MEGA_FT2_LABFLOOR %g): stopping\n", d ? "native irt" : "up4 irt", kl0[d] / kn0[d], lfl);
                    fflush(stdout);
                    atomic_store(&fstop, 1);
                    return 4;
                }
        if (leak && it + 1 == lk0 + leak) lkr = f2rss(), lkp = nwc_jit_get_stats().programs;   /* (after the warm-up steps: every graph seen) */
        if (VN && ((it + 1) % vevery == 0 || it + 1 == steps)) f2val(it + 1);
        if (((it + 1) % save == 0 || it + 1 == steps) && !dry) {   /* (no checkpoint from gpurun's dry pass: the real run would resume from it and train nothing) */
            char pth[1400];
            snprintf(pth, sizeof pth, "%s/f-%08d.nwc", out, it + 1);
            if (nt_save_opt(pth, &opt)) return fprintf(stderr, "mega ft2: cannot write %s\n", pth), 1;
            snprintf(d, sizeof d, "ln -sf 'f-%08d.nwc' '%s/last.nwc'", it + 1, out);
            if (system(d)) {}
            /* (MEGA_FT2_STOP=1: stop after this checkpoint - the schedule stays --steps' - so a harness eval can have the GPU, then resume) */
            if (getenv("MEGA_FT2_STOP") && atoi(getenv("MEGA_FT2_STOP")) && it + 1 < steps) { printf("mega ft2: stopped after the step %d checkpoint (MEGA_FT2_STOP)\n", it + 1); break; }
        }
    }
    atomic_store(&fstop, 1);
    pthread_mutex_lock(&fmu), pthread_cond_broadcast(&fcv2), pthread_mutex_unlock(&fmu);
    for (int i = 0; i < nw; i++) pthread_join(th[i], nullptr);
    int lbad = 0;
    if (leak && lkp) {   /* (--leak-check W: from step W on no new program, resident memory within 10 % + 64 MB) */
        const double r1 = f2rss();
        const int p1 = nwc_jit_get_stats().programs;
        lbad = p1 > lkp || r1 > lkr * 1.10 + 64;
        printf("mega ft2 leak check: steps %d..%d: programs %d -> %d, rss %.0f -> %.0f MB: %s\n", lk0 + leak, steps, lkp, p1, lkr, r1, lbad ? "FAIL" : "ok");
    }
    nt_opt_free(&opt);
    nt_free_all();
    return lbad;
}
/* ---- mega ft2test --items TSV [--p 64] [--n 8] [--seed S]: the GPU-sample path's fixed source box (FD^3, the box at off, the
   lattice shifted) against the box at its own size (the lattice as made): aug2_apply's x, t, m equal on N deformed crops; and every
   padded step the same input shape (one program for the run). CPU backend is enough (nt_sample3 runs there too). ---- */
static void f2t_run(const f2crop *k, const aug2_geo *g, const aug2_in *in, float *x, float *t, float *m)
{   /* (inside a step the caller began: its inputs are made in it) */
    nt X, T, M;
    aug2_apply(&FC, k->seed, g, FP, in, &X, &T, &M);
    nt_out(X, x), nt_out(T, t), nt_out(M, m);
    nt_step_end();
}
int cmd_ft2test(int argc, char **argv)
{
    int n = 8;
    FP = 64, FTSV[0] = 0;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--items")) snprintf(FTSV, sizeof FTSV, "%s", argv[i + 1]);
        else if (!strcmp(argv[i], "--p")) FP = atoll(argv[i + 1]);
        else if (!strcmp(argv[i], "--n")) n = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--seed")) FSEED = strtoull(argv[i + 1], nullptr, 10);
        else return fprintf(stderr, "usage: mega ft2test --items TSV [--p 64] [--n 8] [--seed S]\n"), 2;
    }
    if (!*FTSV) return fprintf(stderr, "mega ft2test: --items TSV\n"), 2;
    FC = aug2_cfg_default();
    FC.geo_p = 1, FC.int_p = .5f, FC.rc_p = .3f, FC.il_p = .3f, FC.blank_p = .1f, FGPU = 1;
    FD = ((int64_t)ceil(FC.max_box * (double)FP) + 2 + 15) / 16 * 16;
    for (int i = 0; i < 3; i++) FPAD[i] = nt_host_alloc((size_t)(FD * FD * FD));
    f2row *R;
    const int nr = f2rows(FTSV, &R);
    if (nr <= 0) return fprintf(stderr, "mega ft2test: no rows in %s\n", FTSV), 1;
    double ws = 0;
    for (int i = 0; i < nr; i++) ws += R[i].w;
    const int64_t P = FP, P3 = P * P * P;
    float *b[6];
    for (int i = 0; i < 6; i++) b[i] = malloc(sizeof(float) * (size_t)P3);
    int bad = 0, done = 0, edge = 0;
    for (uint64_t idx = 0; done < n && idx < (uint64_t)n * 20; idx++) {
        f2crop k;
        if (f2make(R, nr, ws, idx, &k)) continue;
        if (!k.g.on) { free(k.ct), free(k.tg), free(k.va), free(k.cf), free(k.fb); continue; }
        /* (a) the box as it is, the lattice back at the box's origin */
        aug2_geo g0 = k.g;
        const int64_t nn = g0.nk[0] * g0.nk[1] * g0.nk[2];
        g0.lat = malloc(sizeof(float) * 3 * (size_t)nn);
        for (int a = 0; a < 3; a++)
            for (int64_t i = 0; i < nn; i++) g0.lat[a * nn + i] = k.g.lat[a * nn + i] - (float)k.off[a];
        nt_step_begin();
        aug2_in ia = {.ct = nt_input(NT_U8, 3, k.d, k.ct), .tg = nt_input(NT_U8, 3, k.d, k.tg), .cf = k.cf ? nt_input(NT_U8, 3, k.d, k.cf) : nullptr,
                      .irt = k.irt, .norm = {k.norm[0], k.norm[1], k.norm[2], k.norm[3]}, .flipped = k.flipped};
        f2t_run(&k, &g0, &ia, b[0], b[1], b[2]);
        /* (b) the step's way: FD^3 at off */
        const int64_t Dd[3] = {FD, FD, FD};
        f2pad(k.ct, &k, FPAD[0]), f2pad(k.tg, &k, FPAD[1]);
        if (k.cf) f2pad(k.cf, &k, FPAD[2]);
        nt_step_begin();
        aug2_in ib = {.ct = nt_input_ref(NT_U8, 3, Dd, FPAD[0]), .tg = nt_input_ref(NT_U8, 3, Dd, FPAD[1]), .cf = k.cf ? nt_input_ref(NT_U8, 3, Dd, FPAD[2]) : nullptr,
                      .irt = k.irt, .norm = {k.norm[0], k.norm[1], k.norm[2], k.norm[3]}, .flipped = k.flipped};
        f2t_run(&k, &k.g, &ib, b[3], b[4], b[5]);
        double dm[3] = {0};
        int64_t nd[3] = {0};
        for (int j = 0; j < 3; j++)
            for (int64_t i = 0; i < P3; i++) {
                const double e = fabs((double)b[j][i] - (double)b[3 + j][i]);
                dm[j] = fmax(dm[j], e), nd[j] += e > 1e-3;
            }
        const int e = k.off[0] || k.off[1] || k.off[2];
        edge += e;
        printf("crop %d (row %d, box %lld %lld %lld, off %lld %lld %lld): max |diff| x %.3g t %.3g m %.3g (voxels over 1e-3: %lld %lld %lld)\n", done, k.row, (long long)k.d[0],
               (long long)k.d[1], (long long)k.d[2], (long long)k.off[0], (long long)k.off[1], (long long)k.off[2], dm[0], dm[1], dm[2], (long long)nd[0],
               (long long)nd[1], (long long)nd[2]);
        /* (the lattice + off in f32 rounds a coordinate at ~400 to 3e-5: a nearest sample within that of a half voxel can flip;
           1e-5 of the crop's voxels allowed) */
        bad |= dm[0] > 1e-2 || (double)(nd[0] + nd[1] + nd[2]) > 1e-5 * (double)P3;
        free(g0.lat), free(k.ct), free(k.tg), free(k.cf), aug2_geo_free(&k.g);
        done++;
    }
    for (int i = 0; i < 6; i++) free(b[i]);
    printf("mega ft2test: %d deformed crops (%d at an item's end), source box %lld^3 for every one: %s\n", done, edge, (long long)FD,
           bad || done < n ? "FAILED" : "all equal");
    nt_free_all();
    return bad || done < n;
}
