/* uw wrapdist WRAPSDIR CODES [--lf 2] [--um 4.798] [--max 32] [--chunk 192]
   ufsm's wrapdist (src/main.c cmd_wrapdist, read only): how far the wraps' vertices (every WRAPSDIR/wNNN tifxyz written by
   `uw wraps`, level-0 voxels) lie from the nearest labelled sheet voxel (code != 0) of a label array on a grid --lf times
   coarser than level 0 (PHerc1667's codes: level 1, --lf 2; voxel --um um). Exact Euclidean distance transform (separable,
   Felzenszwalb) in blocks of --chunk^3 label voxels holding a vertex, with a --max halo: distances up to
   --max label voxels are exact, larger ones reported as beyond it. Per wrap and over all: median / p75 / p90 in um, the shares
   within 9.6 / 19.2 um and beyond 38.4 um. */
#include "uwzarr.h"
#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *tif_read(const char *path, int *w, int *h)   /* `uw wraps`' baseline float32 TIFF (one strip, uncompressed) */
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    uint8_t hd[8];
    uint32_t ifd, off = 0;
    if (fread(hd, 1, 8, f) != 8 || hd[0] != 'I') return fclose(f), nullptr;
    memcpy(&ifd, hd + 4, 4);
    fseek(f, ifd, SEEK_SET);
    uint16_t n;
    if (fread(&n, 2, 1, f) != 1) return fclose(f), nullptr;
    *w = *h = 0;
    for (int i = 0; i < n; i++) {
        struct { uint16_t tag, type; uint32_t cnt, val; } e;
        if (fread(&e, 12, 1, f) != 1) return fclose(f), nullptr;
        if (e.tag == 256) *w = (int)e.val;
        if (e.tag == 257) *h = (int)e.val;
        if (e.tag == 273) off = e.val;
        if (e.tag == 259 && (e.val & 0xffff) != 1) return fclose(f), nullptr;
    }
    float *v = malloc(sizeof *v * (size_t)*w * (size_t)*h);
    fseek(f, off, SEEK_SET);
    if (!v || fread(v, 4, (size_t)*w * (size_t)*h, f) != (size_t)*w * (size_t)*h) return fclose(f), free(v), nullptr;
    fclose(f);
    return v;
}

static void edt1(const float *f, int n, float *d, int *v, float *z)   /* squared distance, 1D lower envelope */
{
    int k = 0;
    v[0] = 0, z[0] = -INFINITY, z[1] = INFINITY;
    for (int q = 1; q < n; q++) {
        if (f[q] >= 1e20f) continue;
        if (f[v[k]] >= 1e20f) { v[k] = q; continue; }
        float s;
        for (;;) {
            s = ((f[q] + (float)q * q) - (f[v[k]] + (float)v[k] * v[k])) / (2.0f * (q - v[k]));
            if (s <= z[k] && k > 0) k--;
            else break;
        }
        k++, v[k] = q, z[k] = s, z[k + 1] = INFINITY;
    }
    if (f[v[0]] >= 1e20f) { for (int q = 0; q < n; q++) d[q] = 1e20f; return; }
    k = 0;
    for (int q = 0; q < n; q++) {
        while (z[k + 1] < q) k++;
        d[q] = (float)(q - v[k]) * (q - v[k]) + f[v[k]];
    }
}
static void edt3(float *a, const int64_t n[3])   /* in place: 0 at labels, 1e20 elsewhere -> squared distances */
{
    const int64_t M = n[0] > n[1] ? (n[0] > n[2] ? n[0] : n[2]) : (n[1] > n[2] ? n[1] : n[2]);
    float *f = malloc(sizeof *f * (size_t)M), *d = malloc(sizeof *d * (size_t)M), *z = malloc(sizeof *z * (size_t)(M + 1));
    int *v = malloc(sizeof *v * (size_t)M);
    const int64_t st[3] = {n[1] * n[2], n[2], 1};
    for (int ax = 2; ax >= 0; ax--) {
        const int a1 = (ax + 1) % 3, a2 = (ax + 2) % 3;
        for (int64_t i = 0; i < n[a1]; i++)
            for (int64_t j = 0; j < n[a2]; j++) {
                const int64_t b = i * st[a1] + j * st[a2];
                for (int64_t q = 0; q < n[ax]; q++) f[q] = a[b + q * st[ax]];
                edt1(f, (int)n[ax], d, v, z);
                for (int64_t q = 0; q < n[ax]; q++) a[b + q * st[ax]] = fminf(d[q], 1e20f);
            }
    }
    free(f), free(d), free(z), free(v);
}
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }

int cmd_wrapdist(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: uw wrapdist WRAPSDIR CODES [--lf 2] [--um 4.798] [--max 32] [--chunk 192]\n"), 2;
    double lf = 2, lum = 4.798;
    int M = 32, C = 192;
    for (int i = 4; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--lf")) lf = atof(argv[++i]);
        else if (!strcmp(argv[i], "--um")) lum = atof(argv[++i]);
        else if (!strcmp(argv[i], "--max")) M = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chunk")) C = atoi(argv[++i]);
    }
    zarr *zl = zarr_open(argv[3]);
    if (!zl) return fprintf(stderr, "uw wrapdist: cannot open %s\n", argv[3]), 1;
    const int64_t *shp = zarr_shape(zl);
    size_t nv = 0, cap = 1 << 20;
    float (*v)[3] = malloc(sizeof *v * cap);
    int *wid = malloc(sizeof *wid * cap), nw = 0, ids[4096];
    DIR *dd = opendir(argv[2]);
    struct dirent *de;
    if (!dd) return fprintf(stderr, "uw wrapdist: no %s\n", argv[2]), 1;
    while ((de = readdir(dd)) && nw < 4096) {
        if (de->d_name[0] != 'w' || strchr(de->d_name, '.')) continue;
        char p[1400];
        int w, h, w2, h2, w3, h3;
        snprintf(p, sizeof p, "%s/%s/x.tif", argv[2], de->d_name);
        float *X = tif_read(p, &w, &h);
        snprintf(p, sizeof p, "%s/%s/y.tif", argv[2], de->d_name);
        float *Y = tif_read(p, &w2, &h2);
        snprintf(p, sizeof p, "%s/%s/z.tif", argv[2], de->d_name);
        float *Z = tif_read(p, &w3, &h3);
        if (!X || !Y || !Z || w != w2 || w != w3 || h != h2 || h != h3) { free(X), free(Y), free(Z); continue; }
        for (size_t i = 0; i < (size_t)w * (size_t)h; i++) {
            if (Z[i] < 0) continue;
            if (nv == cap) cap *= 2, v = realloc(v, sizeof *v * cap), wid = realloc(wid, sizeof *wid * cap);
            v[nv][0] = (float)(Z[i] / lf - 0.5), v[nv][1] = (float)(Y[i] / lf - 0.5), v[nv][2] = (float)(X[i] / lf - 0.5), wid[nv++] = nw;   /* label voxel index */
        }
        ids[nw++] = atoi(de->d_name + 1), free(X), free(Y), free(Z);
    }
    closedir(dd);
    if (!nv) return fprintf(stderr, "uw wrapdist: no vertices\n"), 1;
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (size_t i = 0; i < nv; i++)
        for (int d = 0; d < 3; d++) lo[d] = fmin(lo[d], v[i][d]), hi[d] = fmax(hi[d], v[i][d]);
    int64_t bo[3], bn[3];
    for (int d = 0; d < 3; d++) {
        bo[d] = (int64_t)floor(lo[d]) - M;
        if (bo[d] < 0) bo[d] = 0;
        int64_t e = (int64_t)ceil(hi[d]) + M + 1;
        if (e > shp[d]) e = shp[d];
        bn[d] = e - bo[d];
    }
    float *dist = malloc(sizeof *dist * nv);
    for (size_t i = 0; i < nv; i++) dist[i] = INFINITY;
    /* blocks of C^3 label voxels (+-M halo) holding a vertex: vertices bucketed by block */
    int64_t nb[3];
    for (int d = 0; d < 3; d++) nb[d] = (bn[d] + C - 1) / C;
    const int64_t NB = nb[0] * nb[1] * nb[2];
    int64_t *bc = calloc((size_t)NB + 1, sizeof *bc);
    size_t *ord = malloc(sizeof *ord * nv);
    int64_t *bi = malloc(sizeof *bi * nv);
    for (size_t i = 0; i < nv; i++) {
        int64_t q[3];
        for (int d = 0; d < 3; d++) {
            q[d] = ((int64_t)lround(v[i][d]) - bo[d]) / C;
            q[d] = q[d] < 0 ? 0 : q[d] >= nb[d] ? nb[d] - 1 : q[d];
        }
        bi[i] = (q[0] * nb[1] + q[1]) * nb[2] + q[2], bc[bi[i] + 1]++;
    }
    for (int64_t k = 0; k < NB; k++) bc[k + 1] += bc[k];
    {
        int64_t *fill = malloc(sizeof *fill * (size_t)NB);
        memcpy(fill, bc, sizeof *fill * (size_t)NB);
        for (size_t i = 0; i < nv; i++) ord[fill[bi[i]]++] = i;
        free(fill);
    }
    const size_t BV = (size_t)(C + 2 * M) * (size_t)(C + 2 * M) * (size_t)(C + 2 * M);
    uint8_t *lab = malloc(BV);
    float *dsq = malloc(sizeof *dsq * BV);
    int64_t done = 0;
    for (int64_t k = 0; k < NB; k++) {
        if (bc[k + 1] == bc[k]) continue;
        const int64_t q[3] = {k / (nb[1] * nb[2]), k / nb[2] % nb[1], k % nb[2]};
        int64_t a[3], n[3];
        for (int d = 0; d < 3; d++) {
            const int64_t s0 = bo[d] + q[d] * C - M, s1 = bo[d] + (q[d] + 1) * C + M;
            a[d] = s0 < 0 ? 0 : s0, n[d] = (s1 > shp[d] ? shp[d] : s1) - a[d];
        }
        if (zarr_read(zl, a, n, lab)) return fprintf(stderr, "uw wrapdist: label read failed\n"), 1;
        for (size_t i = 0; i < (size_t)(n[0] * n[1] * n[2]); i++) dsq[i] = lab[i] ? 0 : 1e20f;
        edt3(dsq, n);
        for (int64_t j = bc[k]; j < bc[k + 1]; j++) {
            const size_t i = ord[j];
            const int64_t p0 = (int64_t)lround(v[i][0]) - a[0], p1 = (int64_t)lround(v[i][1]) - a[1], p2 = (int64_t)lround(v[i][2]) - a[2];
            if (p0 < 0 || p1 < 0 || p2 < 0 || p0 >= n[0] || p1 >= n[1] || p2 >= n[2]) continue;
            const float s = dsq[((size_t)p0 * (size_t)n[1] + (size_t)p1) * (size_t)n[2] + (size_t)p2];
            dist[i] = s >= 1e19f ? (float)(M + 1) : fminf(sqrtf(s), (float)(M + 1));
        }
        if (++done % 200 == 0) fprintf(stderr, "uw wrapdist: %lld blocks\n", (long long)done);
    }
    free(bc), free(ord), free(bi);
    free(lab), free(dsq), zarr_close(zl);
    float *a = malloc(sizeof *a * nv);
    for (int w = -1; w < nw; w++) {
        size_t k = 0;
        for (size_t i = 0; i < nv; i++)
            if (isfinite(dist[i]) && (w < 0 || wid[i] == w)) a[k++] = dist[i];
        if (!k) continue;
        qsort(a, k, sizeof *a, cmpf);
        size_t c1 = 0, c2 = 0, c4 = 0, cm = 0;
        for (size_t i = 0; i < k; i++) c1 += a[i] * lum <= 9.6, c2 += a[i] * lum <= 19.2, c4 += a[i] * lum > 38.4, cm += a[i] > M;
        if (w < 0) printf("uw wrapdist: %zu vertices of %d wraps (%zu outside the labels' box); distance to the nearest labelled voxel (%.3g um):\n", k, nw, nv - k, lum);
        char nm[16];
        snprintf(nm, sizeof nm, w < 0 ? "all" : "w%03d", w < 0 ? 0 : ids[w]);
        printf("  %-5s %8zu vertices: median %.1f um, p75 %.1f, p90 %.1f; <= 9.6 um %.3f, <= 19.2 um %.3f, > 38.4 um %.3f, beyond %.0f um %.3f\n", nm, k,
               a[k / 2] * lum, a[k * 3 / 4] * lum, a[k * 9 / 10] * lum, (double)c1 / k, (double)c2 / k, (double)c4 / k, M * lum, (double)cm / k);
    }
    free(a), free(v), free(wid), free(dist);
    return 0;
}
