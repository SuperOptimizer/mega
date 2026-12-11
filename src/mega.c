/* mega: the 3D ink entry's command line.

   mega cmp CKPT IN.f32 REF.f32 S          the dino_guided net on an S^3 input against PyTorch's logits (ref/dino_guided_ref.py)
   mega box CKPT ZARR Z Y X N OUT.f32      ink logits over the N^3 box at (Z, Y, X) of a u8 zarr (level-0 voxels): 256^3 windows
            [--tile T] [--step F]          F of a tile apart (default 0.5), each normalised on its own (percentile_minmax, p1 / p99),
                                           blended with a gaussian (sigma T / 8), as villa's inference does
   CKPT: a ink_3d_dino_guided checkpoint (its "ema_model" weights). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nt.h"
#include "nt_data.h"
#include "resenc.h"

static double now(void)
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

static int cmd_box(int argc, char **argv)
{
    if (argc < 9) return fprintf(stderr, "usage: mega box CKPT ZARR Z Y X N OUT.f32 [--tile T] [--step F]\n"), 2;
    const char *ckpt = argv[2], *out = argv[8];
    const int64_t o[3] = {atoll(argv[4]), atoll(argv[5]), atoll(argv[6])}, N = atoll(argv[7]);
    int64_t T = 256;
    double step = 0.5;
    for (int i = 9; i < argc; i++) {
        if (!strcmp(argv[i], "--tile") && i + 1 < argc) T = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--step") && i + 1 < argc) step = atof(argv[++i]);
    }
    if (N < T) return fprintf(stderr, "mega box: N %lld under the tile %lld\n", (long long)N, (long long)T), 2;
    nt_arr *a = nt_arr_open(argv[3]);
    if (!a) return fprintf(stderr, "mega: %s: %s\n", argv[3], nt_data_error()), 1;
    /* window origins along an axis: evenly spaced, the last at N - T (nnU-Net's compute_steps_for_sliding_window) */
    const int64_t T3 = T * T * T, ns = (int64_t)ceil((double)(N - T) / ((double)T * step)) + 1;
    int64_t pos[256];
    for (int64_t i = 0; i < ns; i++) pos[i] = ns > 1 ? (int64_t)llround((double)i * (double)(N - T) / (double)(ns - 1)) : 0;
    float *g = malloc(sizeof *g * (size_t)T3), *x = malloc(sizeof *x * (size_t)T3), *y = malloc(sizeof *y * (size_t)T3);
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
    const int64_t N3 = N * N * N;
    float *acc = calloc((size_t)N3, sizeof *acc), *wsum = calloc((size_t)N3, sizeof *wsum);
    const double t0 = now();
    double tfirst = 0;
    int64_t nw = 0;
    for (int64_t iz = 0; iz < ns; iz++)
        for (int64_t iy = 0; iy < ns; iy++)
            for (int64_t ix = 0; ix < ns; ix++) {
                const int64_t crop[6] = {o[0] + pos[iz], o[1] + pos[iy], o[2] + pos[ix], T, T, T};
                if (nt_arr_read(a, crop, NT_D_U8, u)) return fprintf(stderr, "mega: read: %s\n", nt_data_error()), 1;
                resenc_norm_pct(u, T3, x, 1.0, 99.0);
                run(ckpt, x, T, y);
                if (!nw++) tfirst = now() - t0;
                for (int64_t z = 0; z < T; z++)
                    for (int64_t yy = 0; yy < T; yy++) {
                        const int64_t d = ((pos[iz] + z) * N + pos[iy] + yy) * N + pos[ix], s = (z * T + yy) * T;
                        for (int64_t xx = 0; xx < T; xx++) acc[d + xx] += g[s + xx] * y[s + xx], wsum[d + xx] += g[s + xx];
                    }
            }
    for (int64_t i = 0; i < N3; i++) acc[i] /= wsum[i];
    FILE *f = fopen(out, "wb");
    if (!f || fwrite(acc, sizeof *acc, (size_t)N3, f) != (size_t)N3) return fprintf(stderr, "mega: cannot write %s\n", out), 1;
    fclose(f);
    const double tt = now() - t0;
    printf("mega box: %lld^3 at (%lld, %lld, %lld), %lld windows of %lld^3, %.1f s (first %.1f s; then %.2f s a window, %.2f Mvox/s of output)\n",
           (long long)N, (long long)o[0], (long long)o[1], (long long)o[2], (long long)nw, (long long)T, tt, tfirst,
           nw > 1 ? (tt - tfirst) / (double)(nw - 1) : 0.0, nw > 1 ? (double)N3 / 1e6 / (tt - tfirst) * (double)(nw - 1) / (double)nw : 0.0);
    nt_arr_close(a);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && !strcmp(argv[1], "cmp")) return cmd_cmp(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "box")) return cmd_box(argc, argv);
    fprintf(stderr, "usage: mega cmp|box ... (see src/mega.c)\n");
    return 2;
}
