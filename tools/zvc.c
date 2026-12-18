/* zvc IN.zarr OUT.zarr Q [threads]: a u8 zarr v2 of 128^3 zstd chunks (scrollsr upscale --u8) re-encoded as volcomp at step Q.
   Edge chunks are padded (edge-replicated) to 128^3 as volcomp requires; nt_arr reads only the array's shape back. */
#include "volcomp.h"
#include <dirent.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <zstd.h>
enum { C = 128, C3 = C * C * C };
static const char *in, *out;
static float q;
static long long sh[3], nc[3], next, total;
static double rawb, encb;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static int bad;
static void *work(void *u)
{
    (void)u;
    uint8_t *raw = malloc(C3), *ch = malloc(C3), *enc = malloc(VOLCOMP_ENCODE_BOUND), *src = malloc(VOLCOMP_ENCODE_BOUND);
    char p[4096];
    for (;;) {
        pthread_mutex_lock(&mu);
        const long long k = next++;
        pthread_mutex_unlock(&mu);
        if (k >= total) break;
        const long long cz = k / (nc[1] * nc[2]), cy = k / nc[2] % nc[1], cx = k % nc[2];
        const long long d[3] = {sh[0] - cz * C < C ? sh[0] - cz * C : C, sh[1] - cy * C < C ? sh[1] - cy * C : C, sh[2] - cx * C < C ? sh[2] - cx * C : C};
        snprintf(p, sizeof p, "%s/%lld.%lld.%lld", in, cz, cy, cx);
        FILE *f = fopen(p, "rb");
        size_t n = 0;
        if (f) n = fread(src, 1, VOLCOMP_ENCODE_BOUND, f), fclose(f);
        if (!f) memset(ch, 0, C3);
        else {
            const size_t m = ZSTD_decompress(raw, C3, src, n);
            if (ZSTD_isError(m) || m != (size_t)C3) { fprintf(stderr, "zvc: %s: bad zstd chunk\n", p); bad = 1; continue; }
            for (int z = 0; z < C; z++)   /* (the stored chunk is full 128^3 with zero past the edge: replicate the last valid plane/row/voxel) */
                for (int y = 0; y < C; y++)
                    for (int x = 0; x < C; x++) {
                        const int zz = z < d[0] ? z : (int)d[0] - 1, yy = y < d[1] ? y : (int)d[1] - 1, xx = x < d[2] ? x : (int)d[2] - 1;
                        ch[(z * C + y) * C + x] = raw[(zz * C + yy) * C + xx];
                    }
        }
        size_t m = 0;
        if (volcomp_encode(ch, q, enc, VOLCOMP_ENCODE_BOUND, &m) != VOLCOMP_OK) { fprintf(stderr, "zvc: encode failed\n"); bad = 1; continue; }
        snprintf(p, sizeof p, "%s/%lld.%lld.%lld", out, cz, cy, cx);
        if (!(f = fopen(p, "wb")) || fwrite(enc, 1, m, f) != m) { fprintf(stderr, "zvc: cannot write %s\n", p); bad = 1; if (f) fclose(f); continue; }
        fclose(f);
        pthread_mutex_lock(&mu);
        rawb += (double)d[0] * d[1] * d[2], encb += (double)m;
        pthread_mutex_unlock(&mu);
    }
    free(raw), free(ch), free(enc), free(src);
    return nullptr;
}
int main(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: zvc IN.zarr OUT.zarr Q [threads]\n"), 2;
    in = argv[1], out = argv[2], q = (float)atof(argv[3]);
    const int nt = argc > 4 ? atoi(argv[4]) : 8;
    char p[4096], js[4096];
    snprintf(p, sizeof p, "%s/.zarray", in);
    FILE *f = fopen(p, "r");
    if (!f) return fprintf(stderr, "zvc: no %s\n", p), 1;
    const size_t n = fread(js, 1, sizeof js - 1, f);
    fclose(f), js[n] = 0;
    const char *s = strstr(js, "\"shape\"");
    if (!s || sscanf(strchr(s, '['), "[%lld, %lld, %lld]", &sh[0], &sh[1], &sh[2]) != 3 || !strstr(js, "|u1") || !strstr(js, "\"chunks\": [128, 128, 128]"))
        return fprintf(stderr, "zvc: %s is not a u8 zarr of 128^3 chunks\n", in), 1;
    if (mkdir(out, 0755) && errno != EEXIST) return fprintf(stderr, "zvc: cannot make %s\n", out), 1;
    snprintf(p, sizeof p, "%s/.zarray", out);
    if (!(f = fopen(p, "w"))) return 1;
    fprintf(f, "{\"zarr_format\": 2, \"shape\": [%lld, %lld, %lld], \"chunks\": [128, 128, 128], \"dtype\": \"|u1\", \"compressor\": "
               "{\"id\": \"volcomp\", \"q\": %g}, \"fill_value\": 0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \".\"}\n",
            sh[0], sh[1], sh[2], (double)q);
    fclose(f);
    for (int i = 0; i < 3; i++) nc[i] = (sh[i] + C - 1) / C;
    total = nc[0] * nc[1] * nc[2];
    pthread_t t[64];
    for (int i = 0; i < nt && i < 64; i++) pthread_create(&t[i], nullptr, work, nullptr);
    for (int i = 0; i < nt && i < 64; i++) pthread_join(t[i], nullptr);
    printf("zvc %s -> %s q %g: %lld chunks, %.1f MB -> %.2f MB (%.1fx)\n", in, out, (double)q, total, rawb / 1e6, encb / 1e6, rawb / encb);
    return bad;
}
