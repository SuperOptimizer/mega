/* boxauc NAME BOX.bin PREDDIR [BOX.bin PREDDIR ...]: tools/poolbox.py without Python (vast images have none): the pooled AUC of
   PREDDIR/ink.u8.zst (the box's shape, z-y-x) on the box's labelled voxels, ties at their average rank. BOX.bin (tools/losobins.py):
   i64 shape[3], u64 N, u32 index[N], u8 ink[N]. Prints poolbox.py's line. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <zstd.h>
static void die(const char *m, const char *a) { fprintf(stderr, "boxauc: %s %s\n", m, a ? a : ""); exit(1); }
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
int main(int argc, char **argv)
{
    if (argc < 4 || argc % 2) die("usage: boxauc NAME BOX.bin PREDDIR [BOX.bin PREDDIR ...]", nullptr);
    double cnt[2][256] = {{0}};
    uint64_t tot = 0;
    for (int a = 2; a < argc; a += 2) {
        FILE *f = fopen(argv[a], "rb"); if (!f) die("cannot open", argv[a]);
        int64_t s[3]; uint64_t N;
        if (fread(s, 8, 3, f) != 3 || fread(&N, 8, 1, f) != 1) die("bad", argv[a]);
        uint32_t *ix = malloc(N * 4 + 4); uint8_t *ink = malloc(N + 1);
        if (fread(ix, 4, N, f) != N || fread(ink, 1, N, f) != N) die("short", argv[a]);
        fclose(f);
        char pp[4096]; snprintf(pp, sizeof pp, "%s/ink.u8.zst", argv[a + 1]);
        const uint64_t V = (uint64_t)(s[0] * s[1] * s[2]);
        uint8_t *pr = rdzst(pp, V);
        for (uint64_t i = 0; i < N; i++) { if (ix[i] >= V) die("index outside", argv[a]); cnt[ink[i] != 0][pr[ix[i]]] += 1; }
        tot += N; free(ix), free(ink), free(pr);
    }
    double n1 = 0, n0 = 0, rs = 0, below = 0;
    for (int v = 0; v < 256; v++) n1 += cnt[1][v], n0 += cnt[0][v];
    for (int v = 0; v < 256; v++) {
        const double c = cnt[0][v] + cnt[1][v];
        rs += cnt[1][v] * (below + (c + 1) / 2);   /* the average rank of the tie group */
        below += c;
    }
    const double d = n1 * n0 > 1 ? n1 * n0 : 1;
    printf("POOL %s: %d boxes, %llu voxels, ink %.3f, AUC %.4f\n", argv[1], (argc - 2) / 2, (unsigned long long)tot, tot ? n1 / (double)tot : 0,
           (rs - n1 * (n1 + 1) / 2) / d);
    return 0;
}
