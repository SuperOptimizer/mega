/* qual's AFV fibre model V2 (HF Qualzz20/afv_fiber_9um_v2, Apache-2.0; resenc.c's RESENC_AFV) in nwc:
     mega afvref CKPT DIR: the net on DIR/ct.u8 (S^3, S a multiple of 64) against tools/afvref.py's PyTorch outputs there
       (seg.f32 [4][S^3], centre.f32, affinity.f32 [6], direction.f32 [3]): relative RMS of each.
     mega afv CKPT ZARR OUT Z0 Y0 X0 Z1 Y1 X1 [--tile 192] [--margin 32] [--sparse]: the model over the 128^3 chunks of a u8 zarr array that the
       box touches (chunk-aligned): each chunk from a TILE^3 window around it (MARGIN on every side, read zeros past the array),
       input normalised as the model's normalize_ct ((v - mean) / max(std, 10) over the window), the centre 128^3 kept. Writes
       zarr v2 arrays (the input's shape, 128^3 chunks, volcomp lossless): OUT/h, OUT/v (round(255 p) of the horizontal and the
       vertical fibre class, softmax of the 4 seg logits), OUT/c (round(255 sigmoid) of the fibre-centre head) and OUT/dx, dy, dz
       (the unit fibre axis, 128 + round(127 d), its sign with the largest component positive). --sparse: c, dx, dy, dz are
       0 where neither fibre class reaches 0.3 (a whole scroll's output ~5x smaller; tracing reads them only on fibres).
   CKPT: the checkpoint as published (checkpoint_final.pth: network_weights encoder.* / decoder.*, auxiliary_weights). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include "resenc.h"
#include "nt_data.h"
#include "volcomp.h"

static int afv_load(const char *ckpt)
{
    const int np = resenc_params(nullptr, nullptr);
    const int a = nt_load_pt(ckpt, "network_weights", nullptr), b = nt_load_pt(ckpt, "auxiliary_weights", nullptr);
    if (a < 0 || b < 0) return fprintf(stderr, "mega afv: %s: not a torch checkpoint\n", ckpt), -1;
    nt *p = malloc(sizeof *p * (size_t)np);
    const char **nm = malloc(sizeof *nm * (size_t)np);
    resenc_params(p, nm);
    int miss = 0;
    for (int i = 0; i < np; i++)
        if (!nt_pt_loaded(p[i])) fprintf(stderr, "mega afv: %s not in the checkpoint\n", nm[i]), miss++;
    free(p), free(nm);
    return miss ? -1 : 0;
}
static void afv_norm(const uint8_t *u, int64_t n, float *x)
{
    double s = 0, s2 = 0;
    for (int64_t i = 0; i < n; i++) s += u[i];
    const double m = s / (double)n;
    for (int64_t i = 0; i < n; i++) s2 += (u[i] - m) * (u[i] - m);
    const double sd = fmax(sqrt(s2 / (double)(n > 1 ? n - 1 : 1)), 10.0);   /* torch.std: unbiased */
    for (int64_t i = 0; i < n; i++) x[i] = (float)((u[i] - m) / sd);
}
static float *rd(const char *dir, const char *nm, int64_t n)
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
static int cmpv(const char *what, const float *a, const float *r, int64_t n)
{
    double sd = 0, sr = 0, md = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - r[i]);
        sd += d * d, sr += (double)r[i] * r[i], md = d > md ? d : md;
    }
    const double rel = sqrt(sd / (sr > 0 ? sr : 1));
    printf("  %-10s max |d| %.3e  rel rms %.3e %s\n", what, md, rel, rel < 1e-3 ? "ok" : "FAIL");
    return rel < 1e-3 ? 0 : 1;
}
int cmd_afvref(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: mega afvref CKPT DIR\n"), 2;
    char p[1100];
    snprintf(p, sizeof p, "%s/ct.u8", argv[3]);
    FILE *f = fopen(p, "rb");
    if (!f) return fprintf(stderr, "mega afvref: no %s\n", p), 1;
    fseek(f, 0, SEEK_END);
    const int64_t N = ftell(f), S = (int64_t)llround(cbrt((double)N));
    rewind(f);
    uint8_t *u = malloc((size_t)N);
    if (fread(u, 1, (size_t)N, f) != (size_t)N) return 1;
    fclose(f);
    float *x = malloc(sizeof *x * (size_t)N);
    afv_norm(u, N, x);
    const int hc[4] = {4, 1, 6, 3};
    const char *hn[4] = {"seg", "centre", "affinity", "direction"};
    float *o[4];
    for (int h = 0; h < 4; h++) o[h] = malloc(sizeof *o[h] * (size_t)(hc[h] * N));
    nt_step_begin();
    nt hd[RESENC_MAXH];
    resenc_forward(&RESENC_AFV, nt_input(NT_F32, 5, (int64_t[]){1, 1, S, S, S}, x), hd);
    if (afv_load(argv[2])) return 1;
    for (int h = 0; h < 4; h++) nt_out(hd[h], o[h]);
    nt_step_end();
    int bad = 0;
    for (int h = 0; h < 4; h++) {
        char nm[64];
        snprintf(nm, sizeof nm, "%s.f32", hn[h]);
        float *r = rd(argv[3], nm, hc[h] * N);
        if (!r) { printf("  %-10s no reference\n", hn[h]); bad = 1; continue; }
        bad |= cmpv(hn[h], o[h], r, hc[h] * N), free(r);
    }
    printf("mega afvref: %lld^3, %s\n", (long long)S, bad ? "FAIL" : "ok");
    return bad;
}

static int put(const char *dir, const char *name, const void *d, size_t n)
{
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    char *slash = strrchr(p, '/');
    for (char *q = p + strlen(dir) + 1; q <= slash; q++)
        if (*q == '/') *q = 0, mkdir(p, 0775), *q = '/';
    FILE *f = fopen(p, "wb");
    return !f || fwrite(d, 1, n, f) != n || fclose(f) ? -1 : 0;
}
static const char *AN[6] = {"h", "v", "c", "dx", "dy", "dz"};
int cmd_afv(int argc, char **argv)
{
    if (argc < 11) return fprintf(stderr, "usage: mega afv CKPT ZARR OUT Z0 Y0 X0 Z1 Y1 X1 [--tile 192] [--margin 32] [--sparse]\n"), 2;
    int64_t T = 192, Mg = 32, b0[3], b1[3], sh[3];
    int sparse = 0;
    for (int k = 0; k < 3; k++) b0[k] = atoll(argv[5 + k]), b1[k] = atoll(argv[8 + k]);
    for (int i = 11; i < argc; i++) {
        if (!strcmp(argv[i], "--tile") && i + 1 < argc) T = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--margin") && i + 1 < argc) Mg = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--sparse")) sparse = 1;
    }
    if (T - 2 * Mg != 128 || T % 64) return fprintf(stderr, "mega afv: tile - 2 margin must be 128, tile a multiple of 64\n"), 2;
    nt_arr *a = nt_arr_open(argv[3]);
    if (!a) return fprintf(stderr, "mega afv: %s: %s\n", argv[3], nt_data_error()), 1;
    nt_arr_shape(a, sh);
    const char *out = argv[4];
    mkdir(out, 0775);
    for (int c = 0; c < 6; c++) {
        char z[640], d[1200];
        snprintf(d, sizeof d, "%s/%s", out, AN[c]);
        mkdir(d, 0775);
        snprintf(z, sizeof z, "{\"chunks\": [128, 128, 128], \"compressor\": {\"id\": \"volcomp\", \"q\": 0}, \"dimension_separator\": \"/\", "
                              "\"dtype\": \"|u1\", \"fill_value\": 0, \"filters\": null, \"order\": \"C\", \"shape\": [%lld, %lld, %lld], \"zarr_format\": 2}\n",
                 (long long)sh[0], (long long)sh[1], (long long)sh[2]);
        if (put(d, ".zarray", z, strlen(z))) return fprintf(stderr, "mega afv: cannot write %s\n", d), 1;
    }
    int64_t c0[3], c1[3];
    for (int k = 0; k < 3; k++) c0[k] = b0[k] / 128, c1[k] = (b1[k] + 127) / 128;
    const int64_t nch = (c1[0] - c0[0]) * (c1[1] - c0[1]) * (c1[2] - c0[2]), T3 = T * T * T, C3 = 128 * 128 * 128;
    uint8_t *u = malloc((size_t)T3), *ob[6], *enc = malloc(VOLCOMP_ENCODE_BOUND);
    for (int c = 0; c < 6; c++) ob[c] = malloc((size_t)C3);
    float *x = malloc(sizeof *x * (size_t)T3), *sg = malloc(sizeof *sg * (size_t)(4 * T3)), *ce = malloc(sizeof *ce * (size_t)T3),
          *dr = malloc(sizeof *dr * (size_t)(3 * T3));
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int64_t done = 0, empty = 0;
    for (int64_t cz = c0[0]; cz < c1[0]; cz++)
        for (int64_t cy = c0[1]; cy < c1[1]; cy++)
            for (int64_t cx = c0[2]; cx < c1[2]; cx++) {
                const int64_t o[3] = {cz * 128 - Mg, cy * 128 - Mg, cx * 128 - Mg};
                if (nt_arr_read(a, (int64_t[]){o[0], o[1], o[2], T, T, T}, NT_D_U8, u)) return fprintf(stderr, "mega afv: read: %s\n", nt_data_error()), 1;
                int64_t nz = 0;   /* a chunk with no CT (masked scan): nothing written */
                for (int64_t i = 0; i < T3; i++) nz += u[i] != 0;
                done++;
                if (nz < T3 / 64) { empty++; continue; }
                afv_norm(u, T3, x);
                nt_step_begin();
                nt hd[RESENC_MAXH];
                resenc_forward(&RESENC_AFV, nt_input(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, x), hd);
                static int loaded;
                if (!loaded) {
                    if (afv_load(argv[2])) return 1;
                    loaded = 1;
                }
                nt_out(hd[0], sg), nt_out(hd[1], ce), nt_out(hd[3], dr);
                nt_step_end();
                for (int64_t z = 0; z < 128; z++)
                    for (int64_t y = 0; y < 128; y++)
                        for (int64_t xx = 0; xx < 128; xx++) {
                            const int64_t v = ((z + Mg) * T + y + Mg) * T + xx + Mg, q = (z * 128 + y) * 128 + xx;
                            double l[4], mx = -1e30, s = 0;
                            for (int k = 0; k < 4; k++) l[k] = sg[k * T3 + v], mx = l[k] > mx ? l[k] : mx;
                            for (int k = 0; k < 4; k++) s += (l[k] = exp(l[k] - mx));
                            ob[0][q] = (uint8_t)lround(255 * l[2] / s), ob[1][q] = (uint8_t)lround(255 * l[1] / s);
                            ob[2][q] = (uint8_t)lround(255 / (1 + exp(-(double)ce[v])));
                            double d[3] = {dr[v], dr[T3 + v], dr[2 * T3 + v]};
                            const double nn = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                            int big = 0;
                            for (int k = 1; k < 3; k++) big = fabs(d[k]) > fabs(d[big]) ? k : big;
                            const double sgn = (d[big] < 0 ? -1 : 1) / (nn > 1e-12 ? nn : 1);
                            for (int k = 0; k < 3; k++) ob[3 + k][q] = nn > 1e-12 ? (uint8_t)lround(128 + 127 * d[k] * sgn) : 0;
                            if (sparse && ob[0][q] < 77 && ob[1][q] < 77) ob[2][q] = ob[3][q] = ob[4][q] = ob[5][q] = 0;
                        }
                for (int c = 0; c < 6; c++) {
                    size_t en = 0;
                    if (volcomp_encode(ob[c], VOLCOMP_Q_LOSSLESS, enc, VOLCOMP_ENCODE_BOUND, &en) != VOLCOMP_OK) return fprintf(stderr, "mega afv: encode failed\n"), 1;
                    char p[256];
                    snprintf(p, sizeof p, "%s/%lld/%lld/%lld", AN[c], (long long)cz, (long long)cy, (long long)cx);
                    if (put(out, p, enc, en)) return fprintf(stderr, "mega afv: cannot write %s/%s\n", out, p), 1;
                }
                if (done % 50 == 0) {
                    clock_gettime(CLOCK_MONOTONIC, &t1);
                    fprintf(stderr, "mega afv: %lld / %lld chunks (%lld empty), %.1f s\n", (long long)done, (long long)nch, (long long)empty,
                            (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec));
                }
            }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double tt = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    printf("mega afv: %lld chunks (%lld without CT) in %.1f s (%.2f s a chunk) -> %s\n", (long long)nch, (long long)empty, tt, tt / (double)(nch - empty > 0 ? nch - empty : 1), out);
    nt_arr_close(a);
    return 0;
}
