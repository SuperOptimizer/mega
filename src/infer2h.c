/* mega infer2 CKPT - ZARR OUTDIR --heads ...: mega2's sheet heads (sheet, Q, winding phase) on a ~2.4 um array read as it is (no sr4, no
   upsampling). For finding sheets and unrolling, not for the ink entry: the 2.5 mm rule is not checked here.

   mega infer2 CKPT - ZARR OUTDIR --heads [--box Z Y X DZ DY DX] [--p 512] [--stride 384] [--minfg .05]
   ZARR: u8 at ~2.4 um; the box in its voxels, origin and size multiples of 8. Windows of P^3, --stride apart, the last flush with the
   box's end; under --minfg nonzero: left out. Input: the checkpoint's own normalisation (m2.meta.norm): each window's foreground z-score
   (0 or untagged), or ZARR.wscan.txt (1). A window is laid out as distill's: heads over the whole window.
   OUTDIR/wZZZZZ.YYYYY.XXXXX.zst (the window's origin in the box), zstd of [8][H^3] bytes, H = P / 8 (cells of 8^3 voxels = one half-res
   WSM voxel): sheet u8 (255 x the mean sigmoid), then i8 x 100: cos and sin of the winding phase (one unknown constant a window: S1's
   target is WSM's phase less its crop's own), Q[5]; then the window's middle z plane at full resolution, [3][P][P]: sheet u8, cos, sin i8;
   then the sheet at 4^3 voxels a cell (a WSM voxel), [2 H]^3 u8.
   OUTDIR/heads.tsv: "z y x nonzero-share" a window; heads.json: the run. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "nt.h"
#include "nt_data.h"
#include "mega.h"
#include "unet2.h"

static nt hch(nt h, int a, int b)
{
    return nt_slice(h, (int64_t[]){0, a, 0, 0, 0}, (int64_t[]){1, b, nt_dim(h, 2), nt_dim(h, 3), nt_dim(h, 4)});
}
static uint8_t i8of(float v) { return (uint8_t)(int8_t)lrintf(fminf(fmaxf(v * 100, -127), 127)); }

int infer2_heads(int argc, char **argv)
{
    const char *ck = argv[2], *zp = argv[4], *od = argv[5];
    int64_t box[6] = {0}, P = 512, st = 384;
    int hasbox = 0;
    double minfg = .05;
    for (int i = 6; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--heads")) continue;
        if (!strcmp(a, "--box") && i + 6 < argc) {
            for (int k = 0; k < 6; k++) box[k] = atoll(argv[i + 1 + k]);
            hasbox = 1, i += 6;
            continue;
        }
        if (i + 1 >= argc) return fprintf(stderr, "mega infer2 --heads: %s needs a value\n", a), 2;
        const char *v = argv[++i];
        if (!strcmp(a, "--p")) P = atoll(v);
        else if (!strcmp(a, "--stride")) st = atoll(v);
        else if (!strcmp(a, "--minfg")) minfg = atof(v);
        else return fprintf(stderr, "mega infer2 --heads: unknown %s\n", a), 2;
    }
    if (strcmp(argv[3], "-")) return fprintf(stderr, "mega infer2 --heads: SR4 must be \"-\": the array is read at ~2.4 um\n"), 2;
    nt_arr *a = nt_arr_open(zp);
    if (!a) return fprintf(stderr, "mega infer2 --heads: %s: %s\n", zp, nt_data_error()), 1;
    int64_t sh[3];
    nt_arr_shape(a, sh);
    if (!hasbox) memcpy(box + 3, sh, sizeof sh);
    const int64_t *n = box + 3;
    int64_t og[3][512], no[3];
    for (int k = 0; k < 3; k++) {
        if (P % 32 || st < 8 || st % 8 || st > P || box[k] < 0 || box[k] % 8 || n[k] % 8 || n[k] < P || box[k] + n[k] > sh[k] || (n[k] - P) / st > 500)
            return fprintf(stderr, "mega infer2 --heads: the box must lie in the array, be at least P a side, and with --stride be on 8 voxels (P on 32)\n"), 2;
        no[k] = 0;
        for (int64_t p = 0; p <= n[k] - P; p += st) og[k][no[k]++] = p;
        if (og[k][no[k] - 1] < n[k] - P) og[k][no[k]++] = n[k] - P;
    }
    nt_arr_cache(a, (int64_t)8 << 30);
    const int64_t P2 = P * P, P3 = P * P2, H = P / 8, H3 = H * H * H;
    uint8_t *u = malloc((size_t)P3), *b = malloc((size_t)(16 * H3 + 3 * P2));
    float *x = nt_host_alloc(sizeof(float) * (size_t)P3), *y = nt_host_alloc(sizeof(float) * (size_t)(8 * H3)), *m = nt_host_alloc(sizeof(float) * (size_t)(3 * P2)), *q = nt_host_alloc(sizeof(float) * (size_t)(8 * H3));
    if (!u || !b) return fprintf(stderr, "mega infer2 --heads: out of memory\n"), 1;
    char p[1200], nm[64];
    mkdir(od, 0755);
    snprintf(p, sizeof p, "%s/heads.tsv", od);
    FILE *tsv = fopen(p, "w");
    if (!tsv) return fprintf(stderr, "mega infer2 --heads: cannot write %s\n", p), 1;
    double mu = 0, sd = 1, tnet = 0, t0 = now();
    int loaded = 0, ws = 0;
    int64_t nrun = 0, nall = 0;
    memset(x, 0, sizeof(float) * (size_t)P3);
    for (int64_t iz = 0; iz < no[0]; iz++)
        for (int64_t iy = 0; iy < no[1]; iy++)
            for (int64_t ix = 0; ix < no[2]; ix++, nall++) {
                const int64_t o[3] = {og[0][iz], og[1][iy], og[2][ix]};
                if (nt_arr_read(a, (int64_t[]){box[0] + o[0], box[1] + o[1], box[2] + o[2], P, P, P}, NT_D_U8, u))
                    return fprintf(stderr, "mega infer2 --heads: read: %s\n", nt_data_error()), 1;
                int64_t nz = 0;
                for (int64_t i = 0; i < P3; i++) nz += u[i] != 0;
                if ((double)nz < minfg * (double)P3) continue;
                for (int rep = loaded; rep < 2; rep++) {   /* (the first pass makes the parameters; then they are loaded and the window run) */
                    if (loaded) {
                        if (ws) for (int64_t i = 0; i < P3; i++) x[i] = (float)((u[i] - mu) / sd);
                        else unet2_norm(u, P3, x);
                    }
                    const double t = now();
                    nt_step_begin();
                    nt_mega2_out mo;
                    nt h = unet2_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, x), &mo);
                    const int k8[3] = {8, 8, 8}, k4[3] = {4, 4, 4};
                    nt s = nt_sigmoid(hch(h, U2_SHEET, U2_SHEET + 1));
                    nt all = nt_concat(3, (nt[]){nt_avg_pool(s, k8, k8, nullptr), nt_avg_pool(hch(h, U2_PHC, U2_PHS + 1), k8, k8, nullptr),
                                                 nt_avg_pool(hch(h, U2_Q, U2_Q + 5), k8, k8, nullptr)}, 1);
                    nt mid = nt_concat(2, (nt[]){nt_slice(s, (int64_t[]){0, 0, P / 2, 0, 0}, (int64_t[]){1, 1, P / 2 + 1, P, P}),
                                                 nt_slice(h, (int64_t[]){0, U2_PHC, P / 2, 0, 0}, (int64_t[]){1, U2_PHS + 1, P / 2 + 1, P, P})}, 1);
                    nt_out(all, y), nt_out(mid, m), nt_out(nt_avg_pool(s, k4, k4, nullptr), q);
                    nt_step_end();
                    if (!loaded) {
                        unet2_meta_pre();
                        if (nt_load(ck)) return fprintf(stderr, "mega infer2 --heads: %s: cannot load\n", ck), 1;
                        if (unet2_meta_post("mega infer2 --heads", 0)) return 3;
                        const int nm_ = unet2_meta_norm();
                        if (nm_ > 1) return fprintf(stderr, "mega infer2 --heads: m2.meta.norm %d is not supported here\n", nm_), 3;
                        if (nm_ == 1 && (ws = 1, wscan_get(zp, &mu, &sd))) return 1;
                        loaded = 1;
                        printf("mega infer2 --heads: %.2fM parameters; normalisation: %s; built in %.1f s\n", (double)unet2_count() / 1e6,
                               ws ? "whole scan" : "each window's own", now() - t0);
                        fflush(stdout);
                        continue;
                    }
                    tnet += now() - t;
                    break;
                }
                for (int64_t i = 0; i < H3; i++) b[i] = (uint8_t)lrintf(fminf(fmaxf(y[i], 0), 1) * 255);
                for (int64_t i = H3; i < 8 * H3; i++) b[i] = i8of(y[i]);
                for (int64_t i = 0; i < P2; i++) b[8 * H3 + i] = (uint8_t)lrintf(fminf(fmaxf(m[i], 0), 1) * 255);
                for (int64_t i = P2; i < 3 * P2; i++) b[8 * H3 + i] = i8of(m[i]);
                for (int64_t i = 0; i < 8 * H3; i++) b[8 * H3 + 3 * P2 + i] = (uint8_t)lrintf(fminf(fmaxf(q[i], 0), 1) * 255);
                snprintf(nm, sizeof nm, "w%05lld.%05lld.%05lld.zst", (long long)o[0], (long long)o[1], (long long)o[2]);
                if (wfile(od, nm, b, (size_t)(16 * H3 + 3 * P2))) return 1;
                fprintf(tsv, "%lld %lld %lld %.4f\n", (long long)o[0], (long long)o[1], (long long)o[2], (double)nz / (double)P3);
                if (++nrun % 20 == 0) printf("mega infer2 --heads: %lld windows, %.0f s (%.2f s a window in the net)\n", (long long)nrun, now() - t0, tnet / (double)nrun), fflush(stdout);
            }
    fclose(tsv), nt_arr_close(a);
    char j[1600];
    const int k = snprintf(j, sizeof j, "{\"ckpt\": \"%s\", \"zarr\": \"%s\", \"box\": [%lld, %lld, %lld, %lld, %lld, %lld], \"p\": %lld, \"stride\": %lld, \"windows\": %lld, "
                           "\"of\": %lld, \"net_s\": %.1f, \"s\": %.1f, \"norm\": %d}\n", ck, zp, (long long)box[0], (long long)box[1], (long long)box[2], (long long)n[0],
                           (long long)n[1], (long long)n[2], (long long)P, (long long)st, (long long)nrun, (long long)nall, tnet, now() - t0, unet2_meta_norm());
    if (wfile(od, "heads.json", j, (size_t)k)) return 1;
    printf("mega infer2 --heads: %lld of %lld windows in %.0f s, %.2f s each in the net -> %s\n", (long long)nrun, (long long)nall, now() - t0, nrun ? tnet / (double)nrun : 0, od);
    return 0;
}
