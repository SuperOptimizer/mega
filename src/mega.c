/* mega: the 3D ink entry's command line.

   mega cmp CKPT IN.f32 REF.f32 S          the dino_guided net on an S^3 input against PyTorch's logits (ref/dino_guided_ref.py)
   mega box CKPT ZARR Z Y X N OUT.f32      ink logits over the N^3 box at (Z, Y, X) of a u8 zarr (level-0 voxels): 256^3 windows
            [--tile T] [--step F]          F of a tile apart (default 0.5), each normalised on its own (percentile_minmax, p1 / p99),
                                           blended with a gaussian (sigma T / 8), as villa's inference does
   mega bench CKPT --ct ZARR --target ZARR --box Z Y X N [--side S] [--batch B] [--steps K] [--warm W] [--val-every V] [--lr LR]
                                           the fixed training benchmark: the dino_guided net fine-tuned (AdamW) on random S^3 crops of
                                           the box, its target the TARGET zarr's u8 / 255 (e.g. a published prediction: distillation),
                                           soft BCE + dice; prints step ms and input Mvox/s over the steps after W, and every V steps the
                                           dice of p > 0.5 against the target on 4 fixed crops (seeded; same crops every run). With
                                           --infer it times inference instead (forward only, Mvox/s of input).
   mega pair ...                           a registered 9 um / 2.4 um training pair with teacher ink (src/pair.c)
   mega infer CKPT ZARR OUTDIR [--box ...]  the teacher's ink over a whole array (OUTDIR/ink.u8.zst): the validation harness
   CKPT: a ink_3d_dino_guided checkpoint (its "ema_model" weights). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nt.h"
#include "nt_data.h"
#include "resenc.h"
#include "mega.h"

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

/* one step of the net on x [1][1][T][T][T] (host floats): the ink logits into out; the checkpoint loaded on the first */
static void run(const char *ckpt, const float *x, int64_t T, float *out)
{
    static int loaded;
    nt_step_begin();
    nt in = nt_input(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, x);
    nt h[RESENC_MAXH];
    resenc_forward(&RESENC_DINO_GUIDED, in, h);
    if (!loaded) {
        const int n = nt_load_pt(ckpt, "ema_model", nullptr);
        if (n < 0) { fprintf(stderr, "mega: %s: not a torch checkpoint\n", ckpt); exit(1); }
        if (n != resenc_params(nullptr, nullptr)) {
            fprintf(stderr, "mega: %s: %d tensors loaded, the net has %d parameters\n", ckpt, n, resenc_params(nullptr, nullptr));
            exit(1);
        }
        fprintf(stderr, "mega: %s: %d tensors, %.1fM parameters\n", ckpt, n, (double)resenc_count() / 1e6);
        loaded = 1;
    }
    nt_out(h[0], out);
    nt_step_end();
}

static int cmd_cmp(int argc, char **argv)
{
    if (argc < 6) return fprintf(stderr, "usage: mega cmp CKPT IN.f32 REF.f32 S\n"), 2;
    const int64_t S = atoll(argv[5]), n = S * S * S;
    float *x = readf(argv[3], n), *ref = readf(argv[4], n), *y = malloc(sizeof *y * (size_t)n);
    if (!x || !ref) return 1;
    const double t0 = now();
    run(argv[2], x, S, y);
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
int64_t teacher_region(const char *ckpt, nt_arr *a, const int64_t o[3], const int64_t n[3], int64_t T, double step, float *out)
{
    int64_t ns[3], pos[3][256];
    for (int k = 0; k < 3; k++) {
        if (n[k] < T) return fprintf(stderr, "mega: region %lld under the tile %lld\n", (long long)n[k], (long long)T), -1;
        ns[k] = (int64_t)ceil((double)(n[k] - T) / ((double)T * step)) + 1;
        if (ns[k] > 256) return fprintf(stderr, "mega: region too large\n"), -1;
        for (int64_t i = 0; i < ns[k]; i++) pos[k][i] = ns[k] > 1 ? (int64_t)llround((double)i * (double)(n[k] - T) / (double)(ns[k] - 1)) : 0;
    }
    const int64_t T3 = T * T * T, N3 = n[0] * n[1] * n[2];
    float *g = malloc(sizeof *g * (size_t)T3), *x = malloc(sizeof *x * (size_t)T3), *y = malloc(sizeof *y * (size_t)T3);
    float *wsum = calloc((size_t)N3, sizeof *wsum);
    uint8_t *u = malloc((size_t)T3);
    {   /* gaussian importance (sigma T / 8, max 1, zeros raised to the smallest positive) */
        const double sg = (double)T / 8, c = (double)(T - 1) / 2;
        double mn = 1;
        for (int64_t z = 0; z < T; z++)
            for (int64_t yy = 0; yy < T; yy++)
                for (int64_t xx = 0; xx < T; xx++) {
                    const double d2 = (z - c) * (z - c) + (yy - c) * (yy - c) + (xx - c) * (xx - c);
                    const double v = exp(-d2 / (2 * sg * sg));
                    g[(z * T + yy) * T + xx] = (float)v, mn = v > 0 && v < mn ? v : mn;
                }
        for (int64_t i = 0; i < T3; i++) g[i] = g[i] > 0 ? g[i] : (float)mn;
    }
    memset(out, 0, sizeof *out * (size_t)N3);
    int64_t nw = 0, skipped = 0;
    for (int64_t iz = 0; iz < ns[0]; iz++)
        for (int64_t iy = 0; iy < ns[1]; iy++)
            for (int64_t ix = 0; ix < ns[2]; ix++) {
                const int64_t crop[6] = {o[0] + pos[0][iz], o[1] + pos[1][iy], o[2] + pos[2][ix], T, T, T};
                if (nt_arr_read(a, crop, NT_D_U8, u)) return fprintf(stderr, "mega: read: %s\n", nt_data_error()), -1;
                int64_t nz = 0;
                for (int64_t i = 0; i < T3; i++) nz += u[i] != 0;
                if (nz < T3 / 200) { skipped++; continue; }   /* outside the scan's mask (zeros): no papyrus to read */
                resenc_norm_pct(u, T3, x, 1.0, 99.0);
                run(ckpt, x, T, y);
                nw++;
                for (int64_t z = 0; z < T; z++)
                    for (int64_t yy = 0; yy < T; yy++) {
                        const int64_t d = ((pos[0][iz] + z) * n[1] + pos[1][iy] + yy) * n[2] + pos[2][ix], s = (z * T + yy) * T;
                        for (int64_t xx = 0; xx < T; xx++) out[d + xx] += g[s + xx] * y[s + xx], wsum[d + xx] += g[s + xx];
                    }
            }
    for (int64_t i = 0; i < N3; i++) out[i] = wsum[i] > 0 ? out[i] / wsum[i] : -20.0f;   /* no window read it: masked, no ink */
    if (skipped) fprintf(stderr, "mega: teacher: %lld of %lld windows outside the mask, skipped\n", (long long)skipped, (long long)(nw + skipped));
    free(g), free(x), free(y), free(wsum), free(u);
    return nw;
}

static int cmd_box(int argc, char **argv)
{
    if (argc < 9) return fprintf(stderr, "usage: mega box CKPT ZARR Z Y X N OUT.f32 [--tile T] [--step F]\n"), 2;
    const char *ckpt = argv[2], *out = argv[8];
    const int64_t o[3] = {atoll(argv[4]), atoll(argv[5]), atoll(argv[6])}, N = atoll(argv[7]), n[3] = {N, N, N};
    int64_t T = 256;
    double step = 0.5;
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

/* the teacher's ink probability (x 255, u8, zstd) over a whole u8 array, or a box of it: for the validation harness */
static int cmd_infer(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: mega infer CKPT ZARR OUTDIR [--box Z Y X DZ DY DX] [--tile T] [--step F]\n"), 2;
    nt_arr *a = nt_arr_open(argv[3]);
    if (!a) return fprintf(stderr, "mega: %s: %s\n", argv[3], nt_data_error()), 1;
    int64_t o[3] = {0, 0, 0}, n[3], T = 256;
    double step = 0.5;
    nt_arr_shape(a, n);
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--box") && i + 6 < argc) for (int k = 0; k < 6; k++) (k < 3 ? o : n)[k % 3] = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--tile") && i + 1 < argc) T = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--step") && i + 1 < argc) step = atof(argv[++i]);
        else return fprintf(stderr, "mega infer: unknown %s\n", argv[i]), 2;
    }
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
    const double ti = now() - t0;
    for (int64_t i = 0; i < N; i++) {
        const double p = 1 / (1 + exp(-(double)y[i]));
        u[i] = (uint8_t)lround(255 * p);
    }
    if (wfile(argv[4], "ink.u8.zst", u, (size_t)N)) return 1;
    char b[512];
    const int m = snprintf(b, sizeof b, "{\"ckpt\": \"%s\", \"zarr\": \"%s\", \"origin\": [%lld, %lld, %lld], \"shape\": [%lld, %lld, %lld], \"tile\": %lld, \"step\": %g, \"windows\": %lld, \"s\": %.1f}\n",
                           argv[2], argv[3], (long long)o[0], (long long)o[1], (long long)o[2], (long long)n[0], (long long)n[1], (long long)n[2], (long long)T,
                           step, (long long)nw, ti);
    if (wfile(argv[4], "infer.json", b, (size_t)m)) return 1;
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

int main(int argc, char **argv)
{
    status_argv(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "cmp")) return cmd_cmp(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "box")) return cmd_box(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "bench")) return cmd_bench(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "pair")) return cmd_pair(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "feed")) return cmd_feed(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "infer")) return cmd_infer(argc, argv);
    fprintf(stderr, "usage: mega cmp|box|bench|pair ... (see src/mega.c)\n");
    return 2;
}
