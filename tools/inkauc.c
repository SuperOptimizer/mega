/* inkauc K SURF.bin PREDDIR [SURF.bin PREDDIR ...]: tools/fragscore.py's AUC at slab half-width K without Python (vast images have
   none). SURF.bin: u64 N, f32 pos[N][3], f32 nrm[N][3], u8 ink[N] (surf.npz's arrays). PREDDIR/infer.json (origin, shape) and
   PREDDIR/ink.u8.zst. Per point: max over t in -K..K step 0.5 of the trilinear sample (scipy map_coordinates order 1, mode nearest,
   u8 output rounded) / 255; pooled AUC over the points inside, ties ranked in input order (fragscore's stable argsort).
   Env INKAUC_OUT: a file for the points' values (u8, in order; refused when a point lies outside, so it lines up with SURF.bin). */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <zstd.h>
static void die(const char *m, const char *a) { fprintf(stderr, "inkauc: %s %s\n", m, a ? a : ""); exit(1); }
static uint8_t *rdzst(const char *p, size_t want)
{
    FILE *f = fopen(p, "rb"); if (!f) die("cannot open", p);
    uint8_t *o = malloc(want); if (!o) die("no memory for", p);
    ZSTD_DStream *z = ZSTD_createDStream(); ZSTD_initDStream(z);
    size_t ib = ZSTD_DStreamInSize(); void *in = malloc(ib);
    ZSTD_outBuffer ob = {o, want, 0};
    size_t n;
    while ((n = fread(in, 1, ib, f)) > 0) {
        ZSTD_inBuffer zi = {in, n, 0};
        while (zi.pos < zi.size) { size_t r = ZSTD_decompressStream(z, &ob, &zi); if (ZSTD_isError(r)) die("zstd error in", p); }
    }
    if (ob.pos != want) die("short prediction", p);
    fclose(f), free(in), ZSTD_freeDStream(z);
    return o;
}
static int jarr(const char *js, const char *key, int64_t v[3])
{
    const char *s = strstr(js, key); if (!s) return 0;
    s = strchr(s, '['); if (!s) return 0;
    long long a, b, c; if (sscanf(s, "[%lld, %lld, %lld]", &a, &b, &c) != 3 && sscanf(s, "[%lld,%lld,%lld]", &a, &b, &c) != 3) return 0;
    v[0] = a, v[1] = b, v[2] = c; return 1;
}
int main(int argc, char **argv)
{
    if (argc < 4 || argc % 2) die("usage: inkauc K SURF.bin PREDDIR [SURF.bin PREDDIR ...]", nullptr);
    const double K = atof(argv[1]);
    uint8_t *sc = nullptr, *lab = nullptr; size_t tot = 0, ins = 0;
    for (int a = 2; a < argc; a += 2) {
        FILE *f = fopen(argv[a], "rb"); if (!f) die("cannot open", argv[a]);
        uint64_t N; if (fread(&N, 8, 1, f) != 1) die("bad", argv[a]);
        float *pos = malloc(N * 12), *nrm = malloc(N * 12); uint8_t *ink = malloc(N);
        if (fread(pos, 12, N, f) != N || fread(nrm, 12, N, f) != N || fread(ink, 1, N, f) != N) die("short", argv[a]);
        fclose(f);
        char jp[4096]; snprintf(jp, sizeof jp, "%s/infer.json", argv[a + 1]);
        FILE *jf = fopen(jp, "rb"); if (!jf) die("cannot open", jp);
        char js[65536]; size_t jn = fread(js, 1, sizeof js - 1, jf); js[jn] = 0; fclose(jf);
        int64_t o[3], s[3]; if (!jarr(js, "\"origin\"", o) || !jarr(js, "\"shape\"", s)) die("bad", jp);
        char pp[4096]; snprintf(pp, sizeof pp, "%s/ink.u8.zst", argv[a + 1]);
        const uint8_t *pr = rdzst(pp, (size_t)(s[0] * s[1] * s[2]));
        sc = realloc(sc, tot + N), lab = realloc(lab, tot + N);
        for (uint64_t i = 0; i < N; i++) {
            float p[3]; int in = 1;
            for (int d = 0; d < 3; d++) { p[d] = pos[i * 3 + d] - (float)o[d]; if (!(p[d] >= 0 && p[d] <= (float)(s[d] - 1))) in = 0; }
            if (!in) continue;
            int best = 0;
            for (double t = -K; t < K + 0.25; t += 0.5) {
                double c[3]; int64_t i0[3], i1[3]; double w[3];
                for (int d = 0; d < 3; d++) {
                    c[d] = (double)p[d] + t * (double)nrm[i * 3 + d];
                    if (c[d] < 0) c[d] = 0; if (c[d] > (double)(s[d] - 1)) c[d] = (double)(s[d] - 1);
                    i0[d] = (int64_t)floor(c[d]); i1[d] = i0[d] + 1 < s[d] ? i0[d] + 1 : i0[d]; w[d] = c[d] - (double)i0[d];
                }
                double v = 0;
                for (int b = 0; b < 8; b++) {
                    int64_t z = b & 4 ? i1[0] : i0[0], y = b & 2 ? i1[1] : i0[1], x = b & 1 ? i1[2] : i0[2];
                    double ww = (b & 4 ? w[0] : 1 - w[0]) * (b & 2 ? w[1] : 1 - w[1]) * (b & 1 ? w[2] : 1 - w[2]);
                    v += ww * pr[(z * s[1] + y) * s[2] + x];
                }
                int u = (int)floor(v + 0.5); if (u > 255) u = 255; if (u < 0) u = 0;
                if (u > best) best = u;
            }
            sc[ins] = (uint8_t)best, lab[ins] = ink[i] != 0, ins++;
        }
        tot += N;
        free(pos), free(nrm), free(ink), free((void *)pr);
    }
    const char *of = getenv("INKAUC_OUT");
    if (of) {
        FILE *g = ins == tot ? fopen(of, "wb") : nullptr;
        if (!g || fwrite(sc, 1, ins, g) != ins || fclose(g)) die("points outside, or cannot write", of);
    }
    uint64_t cnt[256] = {0}, off[256]; double n1 = 0;
    for (size_t i = 0; i < ins; i++) cnt[sc[i]]++, n1 += lab[i];
    uint64_t c = 0; for (int v = 0; v < 256; v++) off[v] = c, c += cnt[v];
    double rs = 0; for (size_t i = 0; i < ins; i++) { uint64_t r = ++off[sc[i]]; if (lab[i]) rs += (double)r; }
    const double n0 = (double)ins - n1;
    printf("  k %g: AUC %.4f  (%zu of %zu points inside, ink %.4f)\n", K, (rs - n1 * (n1 + 1) / 2) / fmax(n1 * n0, 1), ins, tot, ins ? n1 / (double)ins : 0);
    return 0;
}
