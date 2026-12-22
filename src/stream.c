/* stream.c: `mega infer CKPT ZARR OUTDIR --stream`: a whole scan or a z-range of it, in bounded memory, restartable, splittable.

   The windows are the ones the in-memory path (teacher_region) places over the whole array, in the same z, y, x order, and every voxel
   takes its windows' contributions in that order, so the output is the in-memory path's byte for byte (tests/stream.sh). A z-range or
   a slab runs every window that touches it, also those reaching outside, and keeps only its own voxels: a split run equals an unsplit
   one, with no seam; a boundary costs the window layer across it twice.

   Memory: f32 logit sums in blocks of 8 x 64 x 64, made when a window first touches them and finished as soon as no later window can
   (between two layers only their overlap stays); the weights' sums are not kept but added up again, in window order, when a block is
   finished. A block no window touched costs nothing.

   ZARR: a local zarr, or an http(s) URL of a v2 level, or of a sharded v3 one: its chunks are fetched ahead of the windows into a cache directory and removed
   once no window needs them. A chunk is taken as absent only on the status the server gives for a chunk that cannot exist; anything
   else is retried, then fails the run.

   OUTDIR: ink.zarr       u8 [z y x], the array's shape and origin, 128^3 chunks, "/" keys: round(255 sigmoid); chunks all 0 not written
           infer.json     checkpoint (sha256), input, tile, step, blend, normalisation, the windows' origins (grid_z, grid_y, grid_x)
           windows.u8     a byte per window [grid_z grid_y grid_x]: 0 not run, 1 run, 2 skipped (under 0.5% of it nonzero: no papyrus)
           coverage.u8    a byte per 128^3 chunk [z y x]: 0 not covered by a window that ran, 1 covered, all 0; 2 covered, written;
                          3 partly covered, written; 4 partly covered, all 0
           layers.u8      a byte per layer of chunks: 1 finished (what a restart goes by)
           run-ZZ-ZZ.json what one run did: windows run and skipped, times, memory, precision settings, versions
   Slabs run on different machines: ink.zarr's chunks are disjoint; the three .u8 files merge by the byte-wise maximum. */
#include <math.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <zstd.h>
#include "nt.h"
#include "nt_data.h"
#include "resenc.h"
#include "mega.h"
#include "volcomp.h"
#include "stream.h"
#ifndef MEGA_SHA
#define MEGA_SHA ""
#endif
#ifndef NWC_SHA
#define NWC_SHA ""
#endif

/* a URL's chunk. A window is read only when every chunk under it is READY (in the cache) or ABSENT (the server's word for it), and they
   must still be when it has been read (on_read): a chunk missed any other way would read as zeros, which the net takes for no ink */
static const char *const CST[] = {"never asked for", "still loading", "ready", "absent", "failed", "removed"};
/* build/mega-streamtest only (-DSTREAM_TEST, tests/stream.sh): the timing that broke the first version, and its safeguards off.
   MEGA_TEST_ROW=R: row R takes its chunks only after row R + 1 has (or 3 s), and row R + 1's download starts 1 s after row R's windows
   are asked for. MEGA_TEST_UNORDERED: rows take their chunks in any order. MEGA_TEST_UNCHECKED: chunk states not checked.
   MEGA_TEST_EARLYDROP: chunks removed a row too soon */
#ifdef STREAM_TEST
static int tst(const char *e) { return getenv(e) != nullptr; }
#else
static int tst(const char *e) { (void)e; return 0; }
#endif


/* ---- workers: fn(i, arg) for i in [0, n), taken in turn ---- */
typedef struct { atomic_llong next; int64_t n; void (*fn)(int64_t, void *); void *arg; } pool;
static void *pool_main(void *p)
{
    pool *q = p;
    for (int64_t i; (i = atomic_fetch_add(&q->next, 1)) < q->n;) q->fn(i, q->arg);
    return nullptr;
}
void par(int64_t n, int nth, void (*fn)(int64_t, void *), void *arg)
{
    pool q = {.n = n, .fn = fn, .arg = arg};
    pthread_t th[NTH];
    int nt = 0;
    const int want = (int)mn(mn(nth, NTH), n) - 1;
    while (nt < want && !pthread_create(&th[nt], nullptr, pool_main, &q)) nt++;
    pool_main(&q);
    for (int t = 0; t < nt; t++) pthread_join(th[t], nullptr);
}
int put_file(const char *path, const void *b, size_t n)
{
    char tmp[1400];
    /* (a chunk has one writer, and a killed run's half chunk is overwritten by the restart, which does its layer again) */
    snprintf(tmp, sizeof tmp, strstr(path, "/ink.zarr/") && !strstr(path, "/.zarray") ? "%s.part" : "%s.part%d", path, (int)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) return fprintf(stderr, "mega infer: cannot write %s: %s\n", tmp, strerror(errno)), -1;
    const int ok = fwrite(b, 1, n, f) == n;
    if ((fclose(f) != 0) || !ok || rename(tmp, path)) return fprintf(stderr, "mega infer: writing %s failed: %s\n", path, strerror(errno)), unlink(tmp), -1;
    return 0;
}

/* ---- finished chunk layers, made to last and then marked, by a thread of their own: a layer counts once its chunks and their directories are on
   the disk. Only what this run wrote is synced (not the file system: that waits for everybody's writes, minutes on a busy disk), and the net
   never waits for it ---- */
static void sync_path(strm *s, const char *p, int dir)
{
    const int fd = open(p, dir ? O_RDONLY | O_DIRECTORY : O_RDONLY);
    if (fd < 0 || fsync(fd)) s->bad = 1, fprintf(stderr, "mega: syncing %s failed: %s\n", p, strerror(errno));
    if (fd >= 0) close(fd);
}
typedef struct { strm *s; int64_t cz; } lsjob;
static void sync_row(int64_t cy, void *arg)   /* a row's chunks, then their directory */
{
    const lsjob *j = arg;
    strm *s = j->s;
    const uint8_t *c = s->lcv + ((j->cz - s->z0 / C) * s->nc[1] + cy) * s->nc[2];
    char p[1300];
    int n = 0;
    for (int64_t cx = 0; cx < s->nc[2] && !s->bad; cx++)
        if (c[cx] == 2 || c[cx] == 3) snprintf(p, sizeof p, "%s/ink.zarr/%lld/%lld/%lld", s->dir, (long long)j->cz, (long long)cy, (long long)cx), sync_path(s, p, 0), n++;
    if (n) snprintf(p, sizeof p, "%s/ink.zarr/%lld/%lld", s->dir, (long long)j->cz, (long long)cy), sync_path(s, p, 1);
}
static void *layers_main(void *arg)
{
    strm *s = arg;
    const int64_t ln = s->nc[1] * s->nc[2];
    for (int64_t k = s->z0 / C;; k++) {
        pthread_mutex_lock(&s->mu);
        while (s->lto <= k && !s->lquit) pthread_cond_wait(&s->lcond, &s->mu);
        const int go = s->lto > k && !s->bad;
        pthread_mutex_unlock(&s->mu);
        if (!go) return nullptr;
        const double t0 = now();
        const uint8_t *c = s->lcv + (k - s->z0 / C) * ln, one[1] = {1};
        int any = 0;
        for (int64_t i = 0; i < ln; i++) any |= c[i] == 2 || c[i] == 3;
        if (any) {
            char p[1300];
            lsjob j = {s, k};
            par(s->nc[1], 4, sync_row, &j);
            snprintf(p, sizeof p, "%s/ink.zarr/%lld", s->dir, (long long)k), sync_path(s, p, 1);
            snprintf(p, sizeof p, "%s/ink.zarr", s->dir), sync_path(s, p, 1), sync_path(s, s->dir, 1);
        }
        if (!s->bad && (pwrite(s->fcov, c, (size_t)ln, k * ln) != ln || fsync(s->fcov) || fsync(s->fwin) || pwrite(s->flay, one, 1, k) != 1 || fsync(s->flay)))
            s->bad = 1, fprintf(stderr, "mega: writing %s failed: %s\n", s->dir, strerror(errno));
        s->tsync += now() - t0;
        if (s->bad) return nullptr;
    }
}
int layers_start(strm *s, const uint8_t *cvc)
{
    s->lcv = cvc, s->lto = s->z0 / C, s->lquit = 0;
    pthread_cond_init(&s->lcond, nullptr);
    return pthread_create(&s->lth, nullptr, layers_main, s);
}
void layers_done(strm *s, int64_t k)
{
    pthread_mutex_lock(&s->mu), s->lto = k, pthread_cond_signal(&s->lcond), pthread_mutex_unlock(&s->mu);
}
void layers_end(strm *s)
{
    pthread_mutex_lock(&s->mu), s->lquit = 1, pthread_cond_signal(&s->lcond), pthread_mutex_unlock(&s->mu);
    pthread_join(s->lth, nullptr);
}

/* ---- a window's logits added into the blocks ---- */
typedef struct { strm *s; const float *g, *y; int64_t o[3], b0; } bjob;
static float *block_new(strm *s)
{
    pthread_mutex_lock(&s->mu);
    float *p = s->nfre ? s->fre[--s->nfre] : nullptr;
    s->nblk++, s->pblk = mx(s->pblk, s->nblk);
    pthread_mutex_unlock(&s->mu);
    if (s->dry) return s->g;   /* (counted, not made) */
    if (!p && !(p = malloc(sizeof(float) * B3))) { fprintf(stderr, "mega infer: out of memory\n"); exit(1); }
    return memset(p, 0, sizeof(float) * B3);
}
static void block_free(strm *s, float *p)
{
    pthread_mutex_lock(&s->mu);
    s->nblk--;
    if (!s->dry) {
        if (!(s->nfre & (s->nfre - 1))) s->fre = realloc(s->fre, sizeof *s->fre * (size_t)(s->nfre ? 2 * s->nfre : 1));
        s->fre[s->nfre++] = p;
    }
    pthread_mutex_unlock(&s->mu);
}
static void add_layer(int64_t i, void *arg)
{
    const bjob *j = arg;
    strm *s = j->s;
    const int64_t T = s->T, bz = j->b0 + i, za = mx(mx(bz * BZ, j->o[0]), s->z0), ze = mn(mn((bz + 1) * BZ, j->o[0] + T), s->z1);
    if (za >= ze) return;
    float ***t = &s->tab[bz - s->z0 / BZ];
    if (!*t) *t = calloc((size_t)(s->nby * s->nbx), sizeof **t);
    for (int64_t by = j->o[1] / BYX; by * BYX < j->o[1] + T; by++)
        for (int64_t bx = j->o[2] / BYX; bx * BYX < j->o[2] + T; bx++) {
            float **pp = &(*t)[by * s->nbx + bx];
            if (!*pp) *pp = block_new(s);
            if (s->dry) continue;
            const int64_t ya = mx(by * BYX, j->o[1]), ye = mn((by + 1) * BYX, j->o[1] + T), xa = mx(bx * BYX, j->o[2]), xe = mn((bx + 1) * BYX, j->o[2] + T);
            for (int64_t z = za; z < ze; z++)
                for (int64_t y = ya; y < ye; y++) {
                    float *d = *pp + ((z - bz * BZ) * BYX + y - by * BYX) * BYX + xa - bx * BYX;
                    const int64_t w = ((z - j->o[0]) * T + y - j->o[1]) * T + xa - j->o[2];
                    for (int64_t x = 0; x < xe - xa; x++) d[x] += j->g[w + x] * j->y[w + x];
                }
        }
}

/* ---- blocks no later window touches: normalised, to u8, into their chunks; full chunks written ---- */
typedef struct { strm *s; const int64_t *to, *cys; } rjob2;
static void chunk_done(strm *s, int64_t cz, int64_t cy, int64_t cx)
{
    const int64_t i = ((cz - s->z0 / C) * s->nc[1] + cy) * s->nc[2] + cx;
    const int64_t vol = mn(C, s->sh[0] - cz * C) * mn(C, s->sh[1] - cy * C) * mn(C, s->sh[2] - cx * C);
    uint8_t *u = s->stg[i];
    const int full = s->cov[i] == vol;
    s->cvc[i] = (uint8_t)(!s->cov[i] ? 0 : u ? (full ? 2 : 3) : (full ? 1 : 4));
    if (!u) return;
    char p[1300];
    const int m = snprintf(p, sizeof p, "%s/ink.zarr/%lld", s->dir, (long long)cz);
    mkdir(p, 0777);
    snprintf(p + m, sizeof p - (size_t)m, "/%lld", (long long)cy);
    mkdir(p, 0777);
    const int m2 = (int)strlen(p);
    snprintf(p + m2, sizeof p - (size_t)m2, "/%lld", (long long)cx);
    const size_t cap = s->vq > 0 ? VOLCOMP_ENCODE_BOUND : ZSTD_compressBound(C * C * C);
    void *z = malloc(cap);
    size_t n = 0;
    int ok;
    if (s->vq > 0) ok = volcomp_encode(u, s->vq, z, cap, &n) == VOLCOMP_OK;
    else n = ZSTD_compress(z, cap, u, C * C * C, 3), ok = !ZSTD_isError(n);
    if (!ok || put_file(p, z, n)) s->bad = 1;
    s->nwrit++, s->bout += (long long)n;
    free(z), free(u), s->stg[i] = nullptr, s->nstg--;
}
static int64_t row_front(const strm *s, const int64_t *f, int64_t cy) { return mn(f[2 * cy], 2 * cy + 1 < s->nby ? f[2 * cy + 1] : INT64_MAX); }
static int64_t zend_block(const strm *s, int64_t cz) { return mn((cz + 1) * (C / BZ), s->nbz); }
static void finish_col(int64_t job, void *arg)
{
    const rjob2 *j = arg;
    strm *s = j->s;
    const int64_t T = s->T, cy = j->cys[job / s->nc[2]], cx = job % s->nc[2];
    float ws[B3];
    for (int64_t by = 2 * cy; by < mn(2 * cy + 2, s->nby); by++)
        for (int64_t bz = s->front[by]; bz < j->to[by]; bz++) {
            float **t = s->tab[bz - s->z0 / BZ];
            if (!t) continue;
            for (int64_t bx = 2 * cx; bx < mn(2 * cx + 2, s->nbx); bx++) {
                float *p = t[by * s->nbx + bx];
                if (!p) continue;
                t[by * s->nbx + bx] = nullptr;
                if (s->dry) { block_free(s, p); continue; }
                const int64_t o[3] = {bz * BZ, by * BYX, bx * BYX};
                const int64_t ze = mn(o[0] + BZ, s->z1), ye = mn(o[1] + BYX, s->sh[1]), xe = mn(o[2] + BYX, s->sh[2]);
                memset(ws, 0, sizeof ws);
                for (int64_t iz = s->iz0; iz < s->iz1; iz++) {
                    const int64_t pz = s->pos[0][iz];
                    if (pz + T <= o[0] || pz >= ze) continue;
                    for (int64_t iy = 0; iy < s->ng[1]; iy++) {
                        const int64_t py = s->pos[1][iy];
                        if (py + T <= o[1] || py >= ye) continue;
                        for (int64_t ix = 0; ix < s->ng[2]; ix++) {
                            const int64_t px = s->pos[2][ix];
                            if (px + T <= o[2] || px >= xe || !s->ran[((iz - s->iz0) * s->ng[1] + iy) * s->ng[2] + ix]) continue;
                            const int64_t xa = mx(o[2], px), xb = mn(xe, px + T);
                            for (int64_t z = mx(o[0], pz); z < mn(ze, pz + T); z++)
                                for (int64_t y = mx(o[1], py); y < mn(ye, py + T); y++) {
                                    float *d = ws + ((z - o[0]) * BYX + y - o[1]) * BYX + xa - o[2];
                                    const float *g = s->g + ((z - pz) * T + y - py) * T + xa - px;
                                    for (int64_t x = 0; x < xb - xa; x++) d[x] += g[x];
                                }
                        }
                    }
                }
                const int64_t cz = o[0] / C, i = ((cz - s->z0 / C) * s->nc[1] + cy) * s->nc[2] + cx;
                uint8_t v[B3];
                int32_t cov = 0;
                int any = 0;
                for (int64_t k = 0; k < B3; k++) {   /* (as norm_range and sig_range) */
                    const float lg = ws[k] > 0 ? p[k] / ws[k] : -20.0f;
                    v[k] = (uint8_t)lround(255 * (1 / (1 + exp(-(double)lg))));
                    cov += ws[k] > 0, any |= v[k];
                }
                block_free(s, p);
                s->cov[i] += cov;
                if (!any) continue;
                if (!s->stg[i]) {
                    if (!(s->stg[i] = calloc(C * C, C))) { fprintf(stderr, "mega infer: out of memory\n"); exit(1); }
                    const long long ns = ++s->nstg;
                    if (ns > s->pstg) s->pstg = ns;
                }
                for (int64_t z = 0; z < BZ; z++)
                    for (int64_t y = 0; y < BYX; y++)
                        memcpy(s->stg[i] + ((o[0] % C + z) * C + o[1] % C + y) * C + o[2] % C, v + (z * BYX + y) * BYX, BYX);
            }
        }
    const int64_t f0 = row_front(s, s->front, cy), f1 = row_front(s, j->to, cy);
    for (int64_t cz = s->z0 / C; cz * C < s->z1; cz++)
        if (zend_block(s, cz) > f0 && zend_block(s, cz) <= f1 && !s->dry) chunk_done(s, cz, cy, cx);
}
/* the windows before (iz, iy, 0) are all in: what they alone reach is final (iz = iz1: everything) */
static void retire(strm *s, int nth, int64_t iz, int64_t iy)
{
    const double t0 = now();
    const int end = iz >= s->iz1;
    const int64_t A = end ? s->z1 : mn(s->pos[0][iz], s->z1), B = end || iz + 1 >= s->iz1 ? s->z1 : mn(s->pos[0][iz + 1], s->z1), Y = end ? INT64_MAX : s->pos[1][iy];
    int64_t *to = malloc(sizeof *to * (size_t)s->nby), *cys = malloc(sizeof *cys * (size_t)s->nc[1]), n = 0;
    for (int64_t by = 0; by < s->nby; by++) {
        const int64_t l = (by + 1) * BYX <= Y ? B : A;
        to[by] = mx(s->front[by], l >= s->z1 ? (s->z1 + BZ - 1) / BZ : l / BZ);
    }
    for (int64_t cy = 0; cy < s->nc[1]; cy++)
        for (int64_t by = 2 * cy; by < mn(2 * cy + 2, s->nby); by++)
            if (to[by] > s->front[by]) { cys[n++] = cy; break; }
    if (n) {
        rjob2 j = {s, to, cys};
        par(n * s->nc[2], nth, finish_col, &j);
        memcpy(s->front, to, sizeof *to * (size_t)s->nby);
        int64_t f = INT64_MAX;
        for (int64_t by = 0; by < s->nby; by++) f = mn(f, to[by]);
        for (int64_t bz = s->z0 / BZ; bz < f; bz++) free(s->tab[bz - s->z0 / BZ]), s->tab[bz - s->z0 / BZ] = nullptr;
        /* the window layers all in: their record; then the chunk layers finished */
        const int64_t ly = s->ng[1] * s->ng[2], ln = s->nc[1] * s->nc[2];
        if (!s->dry) {
            for (; s->wdone < (end ? s->iz1 : iz); s->wdone++) {
                uint8_t *w = malloc((size_t)ly);
                for (int64_t k = 0; k < ly; k++) w[k] = s->ran[(s->wdone - s->iz0) * ly + k] ? 1 : 2;
                if (pwrite(s->fwin, w, (size_t)ly, s->wdone * ly) != ly) s->bad = 1;
                free(w);
            }
            int64_t k = s->ldone;
            while (k * C < s->z1 && zend_block(s, k) <= f) k++;
            if (k > s->ldone && !s->bad) layers_done(s, k), s->ldone = k;
        }
    }
    free(to), free(cys);
    if (s->http) drop_chunks(s, A, B, Y);
    s->tret += now() - t0;
}
/* teacher_core's hooks */
static void on_blend(void *arg, int nth, const float *g, const float *y, int64_t z, int64_t yy, int64_t x)
{
    strm *s = arg;
    if (!s->g) s->g = malloc(sizeof *g * (size_t)(s->T * s->T * s->T)), memcpy(s->g, g, sizeof *g * (size_t)(s->T * s->T * s->T));
    const int64_t nx = s->ng[2], ny = s->ng[1], r0 = s->cur < 0 ? -1 : s->cur / nx;
    int64_t w = s->cur + 1;
    while (s->wl[w][0] != z || s->wl[w][1] != yy || s->wl[w][2] != x) w++;   /* (those between: skipped) */
    if (w / nx != r0) {
        retire(s, nth, s->iz0 + w / (nx * ny), w / nx % ny);
        if (w / (nx * ny) != s->stage_iz) {
            s->stage_iz = w / (nx * ny);
            struct rusage ru;
            getrusage(RUSAGE_SELF, &ru);
            printf("mega infer: window layer %lld of %lld, chunk layers finished to z %lld, sums %.1f GB, rss peak %.1f GB\n", (long long)s->stage_iz + 1,
                   (long long)(s->iz1 - s->iz0), (long long)mn(s->ldone * C, s->z1), (double)s->nblk * B3 * 4 / 1e9, (double)ru.ru_maxrss / 1e6);
            fflush(stdout);
        }
        if (s->http) pthread_mutex_lock(&s->mu), s->crow = w / nx, pthread_cond_broadcast(&s->fcv), pthread_mutex_unlock(&s->mu);
    }
    s->cur = w, s->ran[w] = 1;
    if (s->dry && getenv("MEGA_DRY_PACE")) usleep((useconds_t)(1e6 * fmin(fmax(atof(getenv("MEGA_DRY_PACE")), 0), 60)));   /* (s a window: a net's speed, to try the fetcher at) */
    bjob j = {s, g, y, {z, yy, x}, mx(z, s->z0) / BZ};
    par((mn(z + s->T, s->z1) + BZ - 1) / BZ - j.b0, nth, add_layer, &j);
}

/* ---- the line a minute ---- */
static double beat_every(void)
{
    const char *e = getenv("MEGA_BEAT");
    return e ? atof(e) : 60;
}
static void *beat_main(void *arg)
{
    beat *b = arg;
    strm *s = b->s;
    const double ev = beat_every(), t0 = now();
    double tm = t0, tl = t0;   /* the last time anything had moved; the last line */
    int64_t was = -1, got = 0;
    pthread_mutex_lock(&b->mu);
    while (!b->quit) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        const double w = (double)ts.tv_nsec * 1e-9 + ev;
        ts.tv_sec += (time_t)w, ts.tv_nsec = (long)((w - floor(w)) * 1e9);
        while (!b->quit && pthread_cond_timedwait(&b->cv, &b->mu, &ts) != ETIMEDOUT) { }
        if (b->quit) break;
        char m[256], f[256] = "";
        int64_t v = b->say(b->arg, m, sizeof m);
        const double t = now();
        if (s->http) {
            pthread_mutex_lock(&s->mu);
            const int64_t g = s->bget, n = s->nget, row = s->frow;
            pthread_mutex_unlock(&s->mu);
            snprintf(f, sizeof f, ", %.2f GB down (%.1f MB/s), rows here %lld, stalls %lld", (double)g / 1e9, (double)(g - got) / 1e6 / (t - tl), (long long)row, (long long)s->nstall);
            v += n, got = g;
        }
        if (v != was) was = v, tm = t;
        printf("%s: %.0f min, %s%s\n", b->prog, (t - t0) / 60, m, f);
        if (t - tm > .9 * ev) printf("%s: WARNING: nothing has moved for %.0f s\n", b->prog, t - tm);
        fflush(stdout);
        tl = t;
    }
    pthread_mutex_unlock(&b->mu);
    return nullptr;
}
void beat_start(beat *b, strm *s, const char *prog, int64_t (*say)(void *, char *, size_t), void *arg)
{
    *b = (beat){.s = s, .prog = prog, .say = say, .arg = arg};
    pthread_mutex_init(&b->mu, nullptr), pthread_cond_init(&b->cv, nullptr);
    b->on = beat_every() > 0 && !pthread_create(&b->th, nullptr, beat_main, b);
}
void beat_stop(beat *b)
{
    if (!b->on) return;
    pthread_mutex_lock(&b->mu), b->quit = 1, pthread_cond_broadcast(&b->cv), pthread_mutex_unlock(&b->mu);
    pthread_join(b->th, nullptr);
}
static int64_t say_windows(void *arg, char *b, size_t n)
{
    strm *s = arg;
    const int64_t w = __atomic_load_n(&s->cur, __ATOMIC_RELAXED) + 1, k = s->nwrit;
    snprintf(b, n, "window %lld of %lld, %lld chunks written", (long long)w, (long long)((s->iz1 - s->iz0) * s->ng[1] * s->ng[2]), (long long)k);
    return w + k;
}

/* ---- a URL: the chunks of the rows of windows ahead, by one curl a row ---- */
static void set_state(strm *s, const char *key, int v)
{
    long long z, y, x;
    char a, b;
    if (!s->st || sscanf(key, "%lld%c%lld%c%lld", &z, &a, &y, &b, &x) != 5) return;   /* (.zarray) */
    pthread_mutex_lock(&s->mu);
    s->st[(z * s->cnc[1] + y) * s->cnc[2] + x] = (uint8_t)v;
    pthread_mutex_unlock(&s->mu);
}
/* a batch of curl's, its lines read as they come. curl's own limits do not always end a transfer that has died (seen: 64 of them asleep
   for half an hour), so when no line has come and no part has grown for a while it is killed: what is missing is asked for again */
typedef struct { pid_t pid; int fd, eof; size_t n; char b[8192]; } batch;
static int batch_run(batch *b, const char *cfg)
{
    int fd[2];
    if (pipe2(fd, O_CLOEXEC)) return -1;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fd[1], 1);
    char *av[] = {"curl", "-s", "--parallel", "--parallel-max", "64", "--connect-timeout", "20", "--speed-limit", "1000", "--speed-time", "60", "-K", (char *)(uintptr_t)cfg,
                  "-w", "%{http_code} %{exitcode} %{filename_effective}\\n", nullptr};
    const int e = posix_spawnp(&b->pid, "curl", &fa, nullptr, av, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fd[1]);
    if (e) return close(fd[0]), -1;
    b->fd = fd[0], b->n = 0, b->eof = 0;
    return 0;
}
static int batch_line(strm *s, batch *b, int id, const uint8_t *done, int64_t n, char *ln, size_t m)   /* 0: no more */
{
    const char *e = getenv("MEGA_FETCH_STALL");   /* (seconds) */
    const double lim = e && atof(e) > 0 ? atof(e) : 60;
    double t0 = now();
    int64_t had = -1;
    for (;;) {
        const char *q = memchr(b->b, '\n', b->n);
        if (q) {
            const size_t l = (size_t)(q - b->b);
            snprintf(ln, m, "%.*s", (int)l, b->b);
            b->n -= l + 1, memmove(b->b, q + 1, b->n);
            return 1;
        }
        if (b->eof || b->n == sizeof b->b) return 0;
        struct pollfd pf = {.fd = b->fd, .events = POLLIN};
        const int r = poll(&pf, 1, (int)(lim * 250));
        if (r > 0) {
            const ssize_t k = read(b->fd, b->b + b->n, sizeof b->b - b->n);
            if (k > 0) b->n += (size_t)k;
            else b->eof = 1;
            continue;
        }
        int64_t sz = 0;   /* the parts under way */
        for (int64_t i = 0; i < n; i++) {
            char p[1300];
            struct stat st;
            snprintf(p, sizeof p, "%s/part%d.%lld", s->cache, id, (long long)i);
            if (!done[i] && !stat(p, &st)) sz += st.st_size;
        }
        if (sz != had) had = sz, t0 = now();
        else if (now() - t0 > lim) {
            fprintf(stderr, "mega: a download stood still for %.0f s: started again\n", now() - t0);
            kill(b->pid, SIGKILL), b->eof = 1, s->nstall++;
        }
    }
}
static uint64_t NOSHARD[1];
/* a key's address and the bytes of it to ask for ("": all of them; *len: their number, 0 not known). A sharded level's keys are its inner
   chunks' z/y/x, and index/z/y/x for a shard's index. 1: the shard has no such chunk */
static int where(const strm *s, const char *key, char *u, size_t m, char rng[64], int64_t *len)
{
    long long z, y, x;
    *rng = 0, *len = 0;
    if (s->shd && sscanf(key, "index/%lld/%lld/%lld", &z, &y, &x) == 3) {
        *len = 16 * s->sm[0] * s->sm[1] * s->sm[2] + 4;
        snprintf(u, m, "%s/c/%lld/%lld/%lld", s->url, z, y, x), snprintf(rng, 64, "-%lld", (long long)*len);
    } else if (s->shd && sscanf(key, "%lld/%lld/%lld", &z, &y, &x) == 3) {
        const int64_t *g = s->sm, a[3] = {z / g[0], y / g[1], x / g[2]};
        const uint64_t *ix = s->six[(a[0] * s->sn[1] + a[1]) * s->sn[2] + a[2]];
        const int64_t i = ((z % g[0]) * g[1] + y % g[1]) * g[2] + x % g[2];
        if (ix == NOSHARD || ix[2 * i] == UINT64_MAX) return 1;
        *len = (int64_t)ix[2 * i + 1];
        snprintf(u, m, "%s/c/%lld/%lld/%lld", s->url, (long long)a[0], (long long)a[1], (long long)a[2]);
        snprintf(rng, 64, "%llu-%llu", (unsigned long long)ix[2 * i], (unsigned long long)(ix[2 * i] + ix[2 * i + 1] - 1));
    } else snprintf(u, m, "%s/%s", s->url, key);
    return 0;
}
static int curl_get(strm *s, int id, char **keys, int64_t n, int64_t *left)   /* n keys; the ones not settled moved to the front, *left of them; -1: curl not run */
{
    char cfg[1200], ln[2600];
    snprintf(cfg, sizeof cfg, "%s/curl%d.cfg", s->cache, id);
    FILE *f = fopen(cfg, "w");
    if (!f) return -1;
    uint8_t *done = calloc((size_t)n, 1);
    int64_t *len = calloc((size_t)n, sizeof *len), na = 0;
    for (int64_t i = 0; i < n; i++) {
        char u[1400], g[64];
        if (where(s, keys[i], u, sizeof u, g, &len[i])) { done[i] = 1, na++, set_state(s, keys[i], ABSENT); continue; }
        fprintf(f, "%surl = \"%s\"\noutput = \"%s/part%d.%lld\"\n", *g && i > na ? "next\n" : "", u, s->cache, id, (long long)i);
        if (*g)   /* (a range is an operation's own, and a new operation starts with none of the options) */
            fprintf(f, "range = \"%s\"\nsilent\nconnect-timeout = 20\nspeed-limit = 1000\nspeed-time = 60\nwrite-out = \"%%{http_code} %%{exitcode} %%{filename_effective}\\n\"\n", g);
    }
    fclose(f);
    batch *b_ = malloc(sizeof *b_);
    if (na == n) b_->eof = 1, b_->n = 0, b_->pid = 0;
    else if (!b_ || batch_run(b_, cfg)) return free(b_), free(done), free(len), -1;
    while (batch_line(s, b_, id, done, n, ln, sizeof ln)) {
        int code = 0, ex = 0;
        char fn[2048];
        if (sscanf(ln, "%d %d %2047s", &code, &ex, fn) != 3) continue;
        const char *b = strrchr(fn, '.');
        const long long i = b ? atoll(b + 1) : -1;
        if (i < 0 || i >= n) continue;
        if (code == (len[i] ? 206 : 200) && !ex) {
            char p[1300];
            struct stat st;
            if (len[i] && (stat(fn, &st) || st.st_size != len[i])) { unlink(fn); continue; }
            snprintf(p, sizeof p, "%s/%s", s->cache, keys[i]);
            for (char *q = p + strlen(s->cache) + 1; (q = strchr(q, '/')); q++) *q = 0, mkdir(p, 0777), *q = '/';
            if (!stat(fn, &st) && !rename(fn, p)) {
                done[i] = 1, set_state(s, keys[i], READY);
                pthread_mutex_lock(&s->mu);
                s->bget += st.st_size, s->nget++, s->dbytes += st.st_size, s->dpeak = mx(s->dpeak, s->dbytes);
                pthread_mutex_unlock(&s->mu);
            }
        } else {
            unlink(fn);
            if (!ex && s->absent && code == s->absent) done[i] = 1, set_state(s, keys[i], ABSENT);
        }
    }
    if (b_->pid) {
        close(b_->fd);
        while (waitpid(b_->pid, nullptr, 0) < 0 && errno == EINTR) { }
    }
    free(b_), free(len);
    int64_t m = 0;
    for (int64_t i = 0; i < n; i++)
        if (done[i]) free(keys[i]);
        else keys[m++] = keys[i];
    free(done);
    *left = m;
    return 0;
}
static uint32_t crc32c(const uint8_t *b, size_t n)
{
    uint32_t c = ~0u;
    for (size_t i = 0; i < n; i++) {
        c ^= b[i];
        for (int k = 0; k < 8; k++) c = c & 1 ? c >> 1 ^ 0x82f63b78u : c >> 1;
    }
    return ~c;
}
static int fetch_all(strm *s, int id, char **k, int64_t n);
/* the indices of the shards that hold these chunks, those not here yet: fetched, checked, kept */
static int need_index(strm *s, int id, char **k, int64_t n)
{
    pthread_mutex_lock(&s->ixmu);   /* (one thread at a time: rows side by side want the same shards) */
    const int64_t ns = s->sn[0] * s->sn[1] * s->sn[2], ne = s->sm[0] * s->sm[1] * s->sm[2];
    const size_t il = (size_t)ne * 16 + 4;
    uint8_t *w = calloc((size_t)ns, 1), *b = malloc(il);
    char **q = malloc(sizeof *q * (size_t)n), p[1300];
    int64_t m = 0;
    int bad = 0;
    for (int64_t i = 0; i < n; i++) {
        long long z, y, x;
        if (sscanf(k[i], "%lld/%lld/%lld", &z, &y, &x) != 3) continue;
        const int64_t a[3] = {z / s->sm[0], y / s->sm[1], x / s->sm[2]}, j = (a[0] * s->sn[1] + a[1]) * s->sn[2] + a[2];
        if (s->six[j] || w[j]) continue;
        w[j] = 1, snprintf(p, sizeof p, "index/%lld/%lld/%lld", (long long)a[0], (long long)a[1], (long long)a[2]), q[m++] = strdup(p);
    }
    if (m) bad = fetch_all(s, id, q, m);
    for (int64_t j = 0; j < ns && !bad; j++) {
        if (!w[j]) continue;
        snprintf(p, sizeof p, "%s/index/%lld/%lld/%lld", s->cache, (long long)(j / s->sn[2] / s->sn[1]), (long long)(j / s->sn[2] % s->sn[1]), (long long)(j % s->sn[2]));
        FILE *f = fopen(p, "rb");
        if (!f) { s->six[j] = NOSHARD; continue; }   /* (fetched without a failure: the server's word that there is none) */
        uint32_t c;
        bad = fread(b, 1, il, f) != il;
        fclose(f), unlink(p), memcpy(&c, b + il - 4, 4);
        if (bad || crc32c(b, il - 4) != c) { bad = 1, fprintf(stderr, "mega: %s: a shard's index is damaged (%s)\n", s->url, p); break; }
        uint64_t *ix = malloc((size_t)ne * 16);
        memcpy(ix, b, (size_t)ne * 16), s->six[j] = ix;
        pthread_mutex_lock(&s->mu), s->dbytes -= (int64_t)il, pthread_mutex_unlock(&s->mu);
    }
    free(w), free(b), free(q);
    pthread_mutex_unlock(&s->ixmu);
    return bad;
}
static int fetch_keys(strm *s, int id, char **k, int64_t n)
{
    if (s->shd && need_index(s, id, k, n)) {
        for (int64_t i = 0; i < n; i++) set_state(s, k[i], FAILED), free(k[i]);
        return -1;
    }
    return fetch_all(s, id, k, n);
}
static int fetch_all(strm *s, int id, char **k, int64_t n)
{
    const char *te = getenv("MEGA_FETCH_TRIES");   /* (8: about two minutes of a server not answering) */
    const int nt = te && atoi(te) > 0 ? atoi(te) : 8;
    for (int t = 0; n && t < nt && !s->fquit; t++) {
        if (t) sleep(t < 5 ? 1u << t : 30);
        if (curl_get(s, id, k, n, &n)) return -1;
    }
    if (n) fprintf(stderr, "mega infer: %s: %lld chunks could not be fetched (first %s)\n", s->url, (long long)n, k[0]);
    for (int64_t i = 0; i < n; i++) set_state(s, k[i], FAILED), free(k[i]);
    return n ? -1 : 0;
}
static char *ckey(const strm *s, int64_t z, int64_t y, int64_t x)
{
    char b[96];
    snprintf(b, sizeof b, "%lld%c%lld%c%lld", (long long)z, s->sep, (long long)y, s->sep, (long long)x);
    return strdup(b);
}
/* the chunks of nb boxes (o, of n voxels) nobody has taken yet, taken (s->mu held): their keys, *mm of them */
static char **take(strm *s, const int64_t (*o)[3], int64_t nb, const int64_t n[3], int64_t *mm)
{
    char **ks = nullptr;
    int64_t m = 0, cap = 0;
    for (int64_t q = 0; q < nb; q++) {
        int64_t a[3], b[3];
        for (int k = 0; k < 3; k++) a[k] = o[q][k] / s->cch[k], b[k] = (mn(o[q][k] + n[k], s->sh[k]) - 1) / s->cch[k];
        for (int64_t z = a[0]; z <= b[0]; z++)
            for (int64_t y = a[1]; y <= b[1]; y++)
                for (int64_t x = a[2]; x <= b[2]; x++) {
                    uint8_t *h = &s->st[(z * s->cnc[1] + y) * s->cnc[2] + x];
                    if (*h) continue;
                    if (m == cap) ks = realloc(ks, sizeof *ks * (size_t)(cap = cap ? 2 * cap : 1024));
                    *h = LOADING, ks[m++] = ckey(s, z, y, x);
                }
    }
    *mm = m;
    return ks;
}
void *fetch_main(void *arg)
{
    strm *s = ((fjob *)arg)->s;
    const int id = ((fjob *)arg)->id;
    free(arg);
    const int64_t nr = (s->iz1 - s->iz0) * s->ng[1];
    for (;;) {
        pthread_mutex_lock(&s->mu);
        const int64_t r = s->fnext++;
        while (r < nr && !s->fquit && !s->bad && r > s->crow + AHEAD) pthread_cond_wait(&s->fcv, &s->mu);
        /* (the chunks taken in row order: one taken by a later row first would be missing from the earlier row when that counts as here) */
        const char *te = tst("MEGA_TEST_ROW") ? getenv("MEGA_TEST_ROW") : nullptr;
        const int64_t tr = te ? atoll(te) : -2;
        if (r == tr) for (int t = 0; t < 300 && !s->ttook; t++) pthread_mutex_unlock(&s->mu), usleep(10000), pthread_mutex_lock(&s->mu);
        while (r < nr && !s->fquit && !s->bad && s->ftake != r && !tst("MEGA_TEST_UNORDERED")) pthread_cond_wait(&s->fcv, &s->mu);
        const int q = r >= nr || s->fquit || s->bad;
        int64_t m = 0;
        char **ks = nullptr;
        if (!q && !s->use) ks = take(s, (int64_t[][3]){{s->pos[0][s->iz0 + r / s->ng[1]], s->pos[1][r % s->ng[1]], 0}}, 1, (int64_t[]){s->T, s->T, s->sh[2]}, &m);
        else if (!q) {   /* the row's windows asked for alone */
            int64_t (*bx)[3] = malloc(sizeof *bx * (size_t)s->ng[2]), nb = 0;
            for (int64_t i = r * s->ng[2]; i < (r + 1) * s->ng[2]; i++)
                if (s->use[i]) memcpy(bx[nb++], s->wl[i], sizeof *bx);
            if (nb) ks = take(s, bx, nb, (int64_t[]){s->T, s->T, s->T}, &m);
            free(bx);
        }
        if (r == tr + 1) s->ttook = 1;
        if (!q) s->ftake = r + 1, pthread_cond_broadcast(&s->fcv);
        pthread_mutex_unlock(&s->mu);
        if (q) break;
        if (r == tr + 1) {
            while (!s->fquit && !s->bad && s->asked < tr) usleep(10000);
            sleep(1);
        }
        const int e = m ? fetch_keys(s, id, ks, m) : 0;
        free(ks);
        pthread_mutex_lock(&s->mu);
        if (e) s->bad = 1;
        else for (s->fdone[r] = 1; s->frow < nr && s->fdone[s->frow];) s->frow++;
        pthread_cond_broadcast(&s->fcv);
        pthread_mutex_unlock(&s->mu);
        if (e) break;
    }
    return nullptr;
}
int on_read(void *arg, int64_t w, int after)   /* a reader is about to read window w (after: has read it); nonzero: stop */
{
    strm *s = arg;
    if (!s->http || s->bad) return s->bad;
    const double t0 = now();
    pthread_mutex_lock(&s->mu);
    const int64_t r = w / s->ng[2];
    if (!after) {
        /* (rows with nothing to blend do not reach on_blend: the readers' own progress moves the fetcher on, their buffers bound it) */
        if (r > s->crow) s->crow = r, pthread_cond_broadcast(&s->fcv);
        if (r > s->asked) s->asked = r;
        while (s->frow <= r && !s->bad) pthread_cond_wait(&s->fcv, &s->mu);
        s->twait += now() - t0;
    }
    int64_t a[3], b[3];
    for (int k = 0; k < 3; k++) a[k] = s->wl[w][k] / s->cch[k], b[k] = (s->wl[w][k] + s->T - 1) / s->cch[k];
    for (int64_t z = a[0]; z <= b[0] && !s->bad && !tst("MEGA_TEST_UNCHECKED"); z++)
        for (int64_t y = a[1]; y <= b[1]; y++)
            for (int64_t x = a[2]; x <= b[2]; x++) {
                const int v = s->st[(z * s->cnc[1] + y) * s->cnc[2] + x];
                if (v == READY || v == ABSENT || s->bad) continue;
                fprintf(stderr, "mega infer: BUG: chunk %lld/%lld/%lld is %s %s window %lld was read: stopped, or it would count as no papyrus\n", (long long)z, (long long)y, (long long)x,
                        CST[v], after ? "after" : "when", (long long)w);
                s->bad = 1, pthread_cond_broadcast(&s->fcv);
            }
    pthread_mutex_unlock(&s->mu);
    return s->bad;
}
void drop_chunks(strm *s, int64_t A, int64_t B, int64_t Y)
{
    if (tst("MEGA_TEST_EARLYDROP") && Y < INT64_MAX) Y += s->T;
    for (int64_t z = 0; z < s->cnc[0] && z * s->cch[0] < B; z++)
        for (int64_t y = 0; y < s->cnc[1]; y++) {
            const int64_t ze = (z + 1) * s->cch[0];
            if (s->gone[z * s->cnc[1] + y] || !(ze <= A || (ze <= B && (y + 1) * s->cch[1] <= Y))) continue;
            s->gone[z * s->cnc[1] + y] = 1;
            for (int64_t x = 0; x < s->cnc[2]; x++) {
                uint8_t *h = &s->st[(z * s->cnc[1] + y) * s->cnc[2] + x];
                pthread_mutex_lock(&s->mu);
                const int was = *h;
                if (was) *h = REMOVED;   /* (before the file goes) */
                pthread_mutex_unlock(&s->mu);
                if (was != READY) continue;
                char p[1300], *k = ckey(s, z, y, x);
                struct stat st;
                snprintf(p, sizeof p, "%s/%s", s->cache, k), free(k);
                if (!stat(p, &st) && !unlink(p)) pthread_mutex_lock(&s->mu), s->dbytes -= st.st_size, pthread_mutex_unlock(&s->mu);
            }
        }
}
static int status(const char *url)   /* what the server answers for it: 0 nothing */
{
    char cmd[1600];
    int c = 0;
    snprintf(cmd, sizeof cmd, "curl -s -o /dev/null --retry 3 --connect-timeout 20 --max-time 60 -w '%%{http_code}' '%s'", url);
    FILE *f = popen(cmd, "r");
    if (f && fscanf(f, "%d", &c) != 1) c = 0;
    if (f) pclose(f);
    return c;
}
static const char *jval(const char *j, const char *k)   /* the value after the next "k" of j */
{
    char q[64];
    snprintf(q, sizeof q, "\"%s\"", k);
    if (!j || !(j = strstr(j, q))) return nullptr;
    j += strlen(q), j += strspn(j, " \n\r\t:");
    return j;
}
static int j3(const char *j, int64_t v[3])
{
    long long a[3];
    if (!j || sscanf(j, " [ %lld , %lld , %lld ]", &a[0], &a[1], &a[2]) != 3) return -1;
    for (int k = 0; k < 3; k++)
        if ((v[k] = a[k]) <= 0) return -1;
    return 0;
}
/* A sharded v3 level (the challenge keeps a lossless copy of each scan so: ...-q1-c64-....vcd3d.zarr, 0.4 of the plain one's bytes, the same
   voxels): the cache holds its inner chunks as a v2 array's. Only what is known to give the scan's own voxels: u8, vc-delta3d at quant 1,
   zstd, or nothing */
static int shard_open(strm *s, const char *js)
{
    static const char *const NM[] = {"\"sharding_indexed\"", "\"crc32c\"", "\"bytes\"", "\"vc-delta3d\"", "\"zstd\"", "\"name\"", "\"start\""};
    int64_t sh[3], S[3], ch[3];
    int c[7] = {0};
    const char *cd = jval(js, "codecs"), *t = jval(js, "data_type"), *fv = jval(js, "fill_value"), *q;
    for (int i = 0; i < 7; i++)
        for (const char *p = cd; p && (p = strstr(p, NM[i])); p++) c[i]++;
    if (!cd || !t || strncmp(t, "\"uint8\"", 7) || !fv || *fv != '0' || j3(jval(js, "shape"), sh) || j3(jval(jval(js, "chunk_grid"), "chunk_shape"), S) || j3(jval(cd, "chunk_shape"), ch)
        || c[0] != 1 || c[1] != 1 || c[6] || c[3] + c[4] > 1 || c[5] - (strstr(cd, "\"chunk_grid\"") ? 1 : 0) - (strstr(cd, "\"chunk_key_encoding\"") ? 1 : 0) != c[0] + c[1] + c[2] + c[3] + c[4]
        || (q = jval(js, "separator"), q && strncmp(q, "\"/\"", 3)))
        return fprintf(stderr, "mega: %s: a zarr v3 array this does not read over http (u8 shards of vc-delta3d, zstd or plain chunks)\n", s->url), -1;
    q = jval(cd, "quant");
    if (c[3] && (!q || atof(q) != 1)) return fprintf(stderr, "mega: %s: a lossy copy (vc-delta3d, quant not 1): not read\n", s->url), -1;
    for (int k = 0; k < 3; k++) {
        if (S[k] % ch[k]) return fprintf(stderr, "mega: %s: shards not whole chunks\n", s->url), -1;
        s->sm[k] = S[k] / ch[k], s->sn[k] = (sh[k] + S[k] - 1) / S[k];
    }
    s->shd = 1, s->sep = '/', s->six = calloc((size_t)(s->sn[0] * s->sn[1] * s->sn[2]), sizeof *s->six);
    pthread_mutex_init(&s->ixmu, nullptr);
    char p[1300], b[600];
    snprintf(p, sizeof p, "%s/.zarray", s->cache);
    const int n = snprintf(b, sizeof b, "{\"zarr_format\": 2, \"shape\": [%lld, %lld, %lld], \"chunks\": [%lld, %lld, %lld], \"dtype\": \"|u1\", \"compressor\": %s, \"fill_value\": 0, "
        "\"order\": \"C\", \"filters\": null, \"dimension_separator\": \"/\"}\n", (long long)sh[0], (long long)sh[1], (long long)sh[2], (long long)ch[0], (long long)ch[1], (long long)ch[2],
        c[3] ? "{\"id\": \"vc-delta3d\"}" : c[4] ? "{\"id\": \"zstd\"}" : "null");
    return !s->six || put_file(p, b, (size_t)n) ? -1 : 0;
}
int http_open(strm *s, const char *url)
{
    if (strpbrk(url, "'\"\\ \n") || strpbrk(s->cache, "'\"\\ \n")) return fprintf(stderr, "mega infer: a URL or cache path with quotes or spaces\n"), -1;
    snprintf(s->url, sizeof s->url, "%s", url);
    for (size_t n = strlen(s->url); n && s->url[n - 1] == '/';) s->url[--n] = 0;
    if (mkdir(s->cache, 0777) && errno != EEXIST) return fprintf(stderr, "mega infer: cannot make %s\n", s->cache), -1;
    s->http = 1;
    {   /* (chunks left by another array's run would pass for this one's) */
        char p[1300], u[1024] = {0};
        snprintf(p, sizeof p, "%s/url.txt", s->cache);
        FILE *f = fopen(p, "r");
        if (f) {
            fread(u, 1, sizeof u - 1, f), fclose(f);
            if (strcmp(u, s->url)) return fprintf(stderr, "mega infer: %s holds chunks of %s\n", s->cache, u), -1;
        } else if (put_file(p, s->url, strlen(s->url))) return -1;
    }
    char p[1300], js[8192] = {0};
    snprintf(p, sizeof p, "%s/.zarray", s->url);
    int v3 = status(p);
    if (v3 == 404 || v3 == 403) {
        const int c = v3;
        snprintf(p, sizeof p, "%s/zarr.json", s->url), v3 = status(p);
        if (v3 == 404 || v3 == 403) {
            snprintf(p, sizeof p, "%s/url.txt", s->cache), unlink(p);   /* (the right address may follow in the same directory) */
            return fprintf(stderr, "mega: %s: no array there (status %d for .zarray, %d for zarr.json): the address of one level, SCAN.zarr/0?\n", s->url, c, v3), -1;
        }
        v3 = v3 == 200;
    } else {
        if (v3 != 200) fprintf(stderr, "mega: %s: %s (status %d): trying again, two minutes at most\n", s->url, v3 ? "the server does not give the array" : "no answer", v3);
        v3 = 0;
    }
    if (fetch_keys(s, 0, (char *[]){strdup(v3 ? "zarr.json" : ".zarray")}, 1)) return -1;
    snprintf(p, sizeof p, "%s/%s", s->cache, v3 ? "zarr.json" : ".zarray");
    FILE *f = fopen(p, "r");
    if (!f) return -1;
    fread(js, 1, sizeof js - 1, f), fclose(f);
    if (v3 && (unlink(p), shard_open(s, js))) return -1;   /* (nt_arr_open reads the .zarray that stands for it) */
    const char *d = strstr(js, "\"dimension_separator\"");
    if (!v3) s->sep = d && strstr(d, "\"/\"") && strstr(d, "\"/\"") - d < 32 ? '/' : '.';
    /* what the server says of a chunk that cannot exist */
    snprintf(p, sizeof p, "%s/%s999999%c0%c0", s->url, v3 ? "c/" : "", s->sep, s->sep);
    s->absent = status(p);
    if (s->absent != 404 && s->absent != 403) return fprintf(stderr, "mega infer: %s: status %d for an absent chunk, not 404 or 403\n", s->url, s->absent), -1;
    return 0;
}
void http_forget(strm *s)   /* the cache as if empty (a new pass) */
{
    const int64_t n = s->cnc[0] * s->cnc[1];
    memset(s->gone, 0, (size_t)n);
    for (int64_t z = 0; z < s->cnc[0]; z++)
        for (int64_t y = 0; y < s->cnc[1]; y++)
            for (int64_t x = 0; x < s->cnc[2]; x++) {
                uint8_t *h = &s->st[(z * s->cnc[1] + y) * s->cnc[2] + x];
                if (!*h) continue;
                char p[1300], *k = ckey(s, z, y, x);
                snprintf(p, sizeof p, "%s/%s", s->cache, k), free(k);
                *h = 0, unlink(p);
            }
    s->dbytes = 0;
}

/* ---- a local copy: a chunk with no file reads as zeros, which is right only if the scan has none there ---- */
/* the bucket's (S3) list of the chunks of layer z of URL: their sizes into sz [cy cx] (-1 not there); 0, 1 no listing to be had, -1 failed on the way */
static int list_layer(const char *url, char sep, int64_t z, const int64_t cn[3], int64_t *sz)
{
    const char *h = strstr(url, "://"), *k = h ? strchr(h + 3, '/') : nullptr;
    if (!k || strpbrk(url, "'\"\\ \n&?")) return 1;
    char pre[1100], after[1200] = "", cmd[4096];
    snprintf(pre, sizeof pre, "%s/%lld%c", k + 1, (long long)z, sep);
    for (int64_t i = 0; i < cn[1] * cn[2]; i++) sz[i] = -1;
    const size_t cap = 4 << 20;
    char *b = malloc(cap);
    int res = 1;
    for (int page = 0; res == 1; page++) {
        snprintf(cmd, sizeof cmd, "curl -s --retry 5 --max-time 120 '%.*s/?list-type=2&prefix=%s%s%s'", (int)(k - url), url, pre, *after ? "&start-after=" : "", after);
        FILE *f = popen(cmd, "r");
        if (!f) break;
        const size_t n = fread(b, 1, cap - 1, f);
        b[n] = 0;
        if (pclose(f) || !strstr(b, "<ListBucketResult") || !strstr(b, "</ListBucketResult>")) { res = page ? -1 : 1; break; }
        for (const char *q = b; (q = strstr(q, "<Key>"));) {
            q += 5;
            const char *e = strstr(q, "</Key>"), *zs = e ? strstr(e, "<Size>") : nullptr;
            if (!zs || e - q >= (long)sizeof after) break;
            snprintf(after, sizeof after, "%.*s", (int)(e - q), q);
            long long y, x;
            char c;
            if (!strncmp(after, pre, strlen(pre)) && sscanf(after + strlen(pre), "%lld%c%lld", &y, &c, &x) == 3 && y >= 0 && y < cn[1] && x >= 0 && x < cn[2])
                sz[y * cn[2] + x] = atoll(zs + 6);
        }
        if (!strstr(b, "<IsTruncated>true")) res = 0;
    }
    free(b);
    return res;
}
int slurp(const char *cmd_or_path, int cmd, char *b, size_t n)
{
    FILE *f = cmd ? popen(cmd_or_path, "r") : fopen(cmd_or_path, "r");
    if (!f) return -1;
    b[fread(b, 1, n - 1, f)] = 0;
    return cmd ? pclose(f) : fclose(f);
}
/* the local zarr's chunks under voxels [z0, z1) against URL's listing: names, and sizes when the two arrays' .zarray agree byte for byte
   (a copy coded otherwise has its own). 0 go on, -1 refuse */
int check_copy(nt_arr *a, const char *zarr, const char *url, const int64_t sh[3], int64_t z0, int64_t z1, int force)
{
    int64_t ch[3], cn[3];
    char p[1300], js[8192], rj[8192] = "", u[1024] = "";
    snprintf(p, sizeof p, "%s/.zarray", zarr);
    if (slurp(p, 0, js, sizeof js)) return fprintf(stderr, "mega infer: WARNING: %s has no .zarray (not a v2 array): not checked for missing chunks, which would read as no papyrus\n", zarr), 0;
    nt_arr_chunks(a, ch);
    for (int k = 0; k < 3; k++) cn[k] = (sh[k] + ch[k] - 1) / ch[k];
    const char *d = strstr(js, "\"dimension_separator\"");
    const char sep = d && strstr(d, "\"/\"") && strstr(d, "\"/\"") - d < 32 ? '/' : '.';
    char rsep = sep;
    int same = 0, listed = url != nullptr;
    if (url) {
        snprintf(u, sizeof u, "%s", url);
        for (size_t n = strlen(u); n && u[n - 1] == '/';) u[--n] = 0;
        snprintf(p, sizeof p, "curl -s -f --retry 5 --connect-timeout 20 --max-time 60 '%s/.zarray'", u);
        if (strpbrk(u, "'\"\\ \n&?") || slurp(p, 1, rj, sizeof rj)) return fprintf(stderr, "mega infer: --source %s: no .zarray there\n", url), force ? 0 : -1;
        same = !strcmp(js, rj);
        d = strstr(rj, "\"dimension_separator\"");
        rsep = d && strstr(d, "\"/\"") && strstr(d, "\"/\"") - d < 32 ? '/' : '.';
        /* (the chunk grid must be one: a layer's names mean the same) */
        long long v[6] = {0};
        const char *x = strstr(rj, "\"shape\""), *y = strstr(rj, "\"chunks\"");
        if (!x || !y || sscanf(strchr(x, ':'), ": [ %lld , %lld , %lld", &v[0], &v[1], &v[2]) != 3 || sscanf(strchr(y, ':'), ": [ %lld , %lld , %lld", &v[3], &v[4], &v[5]) != 3 ||
            v[0] != sh[0] || v[1] != sh[1] || v[2] != sh[2] || v[3] != ch[0] || v[4] != ch[1] || v[5] != ch[2])
            return fprintf(stderr, "mega infer: --source %s: another shape or chunk size than %s\n", url, zarr), force ? 0 : -1;
    }
    int64_t *sz = malloc(sizeof *sz * (size_t)(cn[1] * cn[2])), nmiss = 0, lack = 0, extra = 0, diff = 0, tot = 0;
    char first[128] = "";
    for (int64_t z = z0 / ch[0]; z <= (z1 - 1) / ch[0]; z++) {
        const int l = listed ? list_layer(u, rsep, z, cn, sz) : 1;
        if (l < 0 && !force) return free(sz), fprintf(stderr, "mega infer: --source %s: the listing broke off at chunk layer %lld\n", url, (long long)z), -1;
        if (l) listed = 0;
        for (int64_t i = 0; i < cn[1] * cn[2]; i++, tot++) {
            struct stat st;
            snprintf(p, sizeof p, "%s/%lld%c%lld%c%lld", zarr, (long long)z, sep, (long long)(i / cn[2]), sep, (long long)(i % cn[2]));
            const int64_t n = stat(p, &st) ? -1 : (int64_t)st.st_size;
            nmiss += n < 0;
            if (!listed) continue;
            const int bad = n < 0 && sz[i] >= 0 ? 1 : n >= 0 && sz[i] < 0 ? 2 : same && n != sz[i] ? 3 : 0;
            lack += bad == 1, extra += bad == 2, diff += bad == 3;
            if (bad && !*first) snprintf(first, sizeof first, "%s", p + strlen(zarr) + 1);
        }
    }
    free(sz);
    if (!listed) {
        if (nmiss) fprintf(stderr, "mega infer: WARNING: %lld of the %lld chunks under this z-range have no file in %s and will be read as no papyrus. %s\n", (long long)nmiss, (long long)tot, zarr,
                url ? "--source gives no listing, so an incomplete copy cannot be told from a complete one" : "If the copy could be incomplete, --source URL checks it against the bucket");
        return 0;
    }
    if (!(lack + extra + diff)) return printf("mega infer: the local copy has the source's %lld chunks of this z-range%s\n", (long long)(tot - nmiss), same ? ", of the same sizes" : " (coded otherwise: sizes not compared)"), 0;
    fprintf(stderr, "mega infer: %s is not the source's copy in this z-range: %lld chunks missing, %lld the source does not have, %lld of another size (first: %s)%s\n", zarr, (long long)lack,
            (long long)extra, (long long)diff, first, force ? "; going on (--allow-mismatch)" : "; --allow-mismatch runs it all the same");
    return force ? 0 : -1;
}

/* ---- one pass: the unfinished chunk layers [c0, c1) ---- */
static int64_t pass(strm *s, const char *ckpt, nt_arr *a, int64_t c0, int64_t c1, int64_t *nwin)
{
    s->z0 = c0 * C, s->z1 = mn(c1 * C, s->sh[0]);
    s->iz0 = 0, s->iz1 = s->ng[0];
    while (s->pos[0][s->iz0] + s->T <= s->z0) s->iz0++;
    while (s->pos[0][s->iz1 - 1] >= s->z1) s->iz1--;
    const int64_t nl = s->iz1 - s->iz0, NW = nl * s->ng[1] * s->ng[2], NC = (c1 - c0) * s->nc[1] * s->nc[2];
    int64_t (*wl)[3] = malloc(sizeof *wl * (size_t)NW), w = 0;
    for (int64_t z = 0; z < nl; z++)
        for (int64_t y = 0; y < s->ng[1]; y++)
            for (int64_t x = 0; x < s->ng[2]; x++) wl[w][0] = s->pos[0][s->iz0 + z], wl[w][1] = s->pos[1][y], wl[w++][2] = s->pos[2][x];
    s->wl = (const int64_t(*)[3])wl, s->cur = -1, s->stage_iz = -1, s->ldone = c0, s->wdone = s->iz0;
    s->ran = calloc((size_t)NW, 1);
    s->tab = calloc((size_t)((s->z1 - s->z0 + BZ - 1) / BZ), sizeof *s->tab);
    s->front = malloc(sizeof *s->front * (size_t)s->nby);
    for (int64_t i = 0; i < s->nby; i++) s->front[i] = s->z0 / BZ;
    s->stg = calloc((size_t)NC, sizeof *s->stg), s->cov = calloc((size_t)NC, sizeof *s->cov), s->cvc = calloc((size_t)NC, 1);
    s->frow = 0, s->crow = 0, s->fquit = 0, s->fnext = 0, s->ftake = 0, s->ttook = 0, s->asked = 0;
    if (s->http) {
        http_forget(s);
        s->fdone = calloc((size_t)(nl * s->ng[1]), 1);
        for (int t = 0; t < FT; t++) {
            fjob *j = malloc(sizeof *j);
            *j = (fjob){s, t};
            if (pthread_create(&s->fth[t], nullptr, fetch_main, j)) return -1;
        }
    }
    printf("mega infer: z %lld .. %lld: %lld windows in %lld layers of %lld x %lld\n", (long long)s->z0, (long long)s->z1, (long long)NW, (long long)nl,
           (long long)s->ng[1], (long long)s->ng[2]);
    fflush(stdout);
    const tc_hooks h = {on_blend, on_read, &s->bad, s->dry, s};
    if (!s->dry && layers_start(s, s->cvc)) return -1;
    beat bt;
    beat_start(&bt, s, "mega infer", say_windows, s);
    int64_t nw = teacher_stream(ckpt, a, s->wl, NW, s->T, &h);
    if (nw >= 0 && !s->bad) retire(s, NTH, s->iz1, 0);
    if (!s->dry) layers_end(s);
    beat_stop(&bt);
    if (s->http) {
        pthread_mutex_lock(&s->mu), s->fquit = 1, pthread_cond_broadcast(&s->fcv), pthread_mutex_unlock(&s->mu);
        for (int t = 0; t < FT; t++) pthread_join(s->fth[t], nullptr);
        free(s->fdone);
    }
    if (s->bad) nw = -1;
    if (nw < 0) return -1;   /* (the process ends) */
    *nwin += NW;
    free(wl), free(s->ran), free(s->tab), free(s->front), free(s->stg), free(s->cov), free(s->cvc);
    return nw;
}

int sha256(const char *path, char out[65])
{
    char cmd[1400];
    snprintf(out, 65, "unknown");
    if (strchr(path, '\'')) return -1;
    snprintf(cmd, sizeof cmd, "sha256sum '%s'", path);
    FILE *f = popen(cmd, "r");
    if (!f) return -1;
    const int ok = fscanf(f, "%64s", out) == 1;
    return pclose(f) || !ok ? -1 : 0;
}
static size_t jpos(char *b, size_t n, const char *k, const int64_t *p, int64_t m)
{
    size_t u = (size_t)snprintf(b, n, "  \"%s\": [", k);
    for (int64_t i = 0; i < m; i++) u += (size_t)snprintf(b + u, n - u, "%s%lld", i ? ", " : "", (long long)p[i]);
    return u + (size_t)snprintf(b + u, n - u, "],\n");
}
/* infer.json as this run would write it; an OUTDIR holding another one is another run's */
static int config(strm *s, const char *ckpt, const char *zarr, double step, const char *norm)
{
    char sha[65], p[1300], um[32] = "null";
    if (sha256(ckpt, sha)) return fprintf(stderr, "mega infer: %s: no sha256\n", ckpt), -1;
    for (const char *q = zarr; (q = strstr(q, "um")); q += 2) {   /* (the voxel size as the scan's name gives it: ...-9.362um-...) */
        const char *b = q;
        while (b > zarr && ((b[-1] >= '0' && b[-1] <= '9') || b[-1] == '.')) b--;
        if (b < q && q - b < 16) { snprintf(um, sizeof um, "%.*s", (int)(q - b), b); break; }
    }
    const size_t cap = 65536;
    char *b = malloc(cap), *old = calloc(cap, 1);
    size_t u = (size_t)snprintf(b, cap,
        "{\n  \"format\": \"ink.zarr\",\n  \"ckpt\": \"%s\",\n  \"ckpt_sha256\": \"%s\",\n  \"zarr\": \"%s\",\n  \"voxel_um\": %s,\n  \"origin\": [0, 0, 0],\n"
        "  \"shape\": [%lld, %lld, %lld],\n  \"tile\": %lld,\n  \"step\": %g,\n  \"blend\": \"gaussian, sigma tile/8\",\n  \"norm\": \"%s\",\n",
        ckpt, sha, zarr, um, (long long)s->sh[0], (long long)s->sh[1], (long long)s->sh[2], (long long)s->T, step, norm);
    u += (size_t)snprintf(b + u, cap - u, s->vq > 0 ? "  \"codec\": \"volcomp q%g\",\n" : "  \"codec\": \"zstd\",\n", (double)s->vq);
    for (int k = 0; k < 3; k++) u += jpos(b + u, cap - u, (const char *[]){"grid_z", "grid_y", "grid_x"}[k], s->pos[k], s->ng[k]);
    u += (size_t)snprintf(b + u, cap - u,
        "  \"windows.u8\": \"[grid_z][grid_y][grid_x]: 0 not run, 1 run, 2 skipped (under 0.5%% of its voxels nonzero)\",\n"
        "  \"coverage.u8\": \"[z][y][x] chunks of 128: 0 not covered, 1 covered and all 0 (not written), 2 covered, 3 partly covered, 4 partly covered and all 0 (not written)\",\n"
        "  \"layers.u8\": \"[z] chunk layers: 1 finished\"\n}\n");
    snprintf(p, sizeof p, "%s/infer.json", s->dir);
    FILE *f = fopen(p, "r");
    if (f) {
        fread(old, 1, cap - 1, f), fclose(f);
        if (strcmp(old, b)) return fprintf(stderr, "mega infer: %s is another run's (its infer.json differs in checkpoint, input, tile, step, normalisation or codec)\n", s->dir), -1;
    } else if (put_file(p, b, u)) return -1;
    free(b), free(old);
    char z[1024];
    char cz[64];
    snprintf(cz, sizeof cz, s->vq > 0 ? "{\"id\": \"volcomp\", \"q\": %g}" : "{\"id\": \"zstd\", \"level\": 3}", (double)s->vq);
    const int m = snprintf(z, sizeof z, "{\"zarr_format\": 2, \"shape\": [%lld, %lld, %lld], \"chunks\": [128, 128, 128], \"dtype\": \"|u1\", \"compressor\": %s, "
                           "\"fill_value\": 0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \"/\"}\n", (long long)s->sh[0], (long long)s->sh[1], (long long)s->sh[2], cz);
    snprintf(p, sizeof p, "%s/ink.zarr", s->dir), mkdir(p, 0777);
    snprintf(p, sizeof p, "%s/ink.zarr/.zarray", s->dir);
    return access(p, R_OK) ? put_file(p, z, (size_t)m) : 0;
}
int open_map(const strm *s, const char *nm, int64_t n)
{
    char p[1300];
    snprintf(p, sizeof p, "%s/%s", s->dir, nm);
    const int fd = open(p, O_RDWR | O_CREAT, 0666);
    if (fd < 0 || ftruncate(fd, n)) return fprintf(stderr, "mega infer: cannot write %s: %s\n", p, strerror(errno)), -1;
    return fd;
}

int infer_stream(int argc, char **argv)
{
    const char *ckpt = argv[2], *zarr = argv[3], *cache = nullptr, *source = nullptr;
    int force = 0;
    static strm s;
    int64_t Z0 = 0, Z1 = INT64_MAX, si = 0, sn = 1;
    double step = 0.75;
    s.T = 256;
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--stream")) continue;
        else if (!strcmp(argv[i], "--z") && i + 2 < argc) Z0 = atoll(argv[i + 1]), Z1 = atoll(argv[i + 2]), i += 2;
        else if (!strcmp(argv[i], "--slab") && i + 1 < argc && sscanf(argv[i + 1], "%ld/%ld", &si, &sn) == 2) i++;
        else if (!strcmp(argv[i], "--tile") && i + 1 < argc) s.T = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--step") && i + 1 < argc) step = atof(argv[++i]);
        else if (!strcmp(argv[i], "--volcomp") && i + 1 < argc) s.vq = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--cache") && i + 1 < argc) cache = argv[++i];
        else if (!strcmp(argv[i], "--source") && i + 1 < argc) source = argv[++i];
        else if (!strcmp(argv[i], "--allow-mismatch")) force = 1;
        else if (!strcmp(argv[i], "--dry")) s.dry = 1;
        else return fprintf(stderr, "mega infer --stream: unknown %s (--z Z0 Z1, --slab I/N, --tile, --step, --volcomp Q, --cache DIR, --source URL, --allow-mismatch, --dry)\n", argv[i]), 2;
    }
    if (sn < 1 || si < 0 || si >= sn || s.T < 64 || step <= 0 || step > 1) return fprintf(stderr, "mega infer --stream: bad --slab, --tile or --step\n"), 2;
    snprintf(s.dir, sizeof s.dir, "%s", argv[4]);
    if (mkdir(s.dir, 0777) && errno != EEXIST) return fprintf(stderr, "mega infer: cannot make %s: %s\n", s.dir, strerror(errno)), 1;
    pthread_mutex_init(&s.mu, nullptr), pthread_cond_init(&s.fcv, nullptr);
    const char *in = zarr;
    if (!strncmp(zarr, "http://", 7) || !strncmp(zarr, "https://", 8)) {
        if (cache) snprintf(s.cache, sizeof s.cache, "%s", cache);   /* (a directory per process: two slabs do not share one) */
        else snprintf(s.cache, sizeof s.cache, "%s/ct-cache-%lld-%lld", s.dir, (long long)si, (long long)sn);
        if (http_open(&s, zarr)) return 1;
        in = s.cache;
    }
    nt_arr *a = nt_arr_open(in);
    if (!a) return fprintf(stderr, "mega: %s: %s\n", in, nt_data_error()), 1;
    if (!getenv("NT_ZARR_CACHE_MB")) nt_arr_cache(a, 3LL << 30);   /* (a row of windows' chunks, decoded once) */
    nt_arr_shape(a, s.sh);
    if (s.http) {
        nt_arr_chunks(a, s.cch);
        for (int k = 0; k < 3; k++) s.cnc[k] = (s.sh[k] + s.cch[k] - 1) / s.cch[k];
        s.st = calloc((size_t)(s.cnc[0] * s.cnc[1]), (size_t)s.cnc[2]), s.gone = calloc((size_t)s.cnc[0], (size_t)s.cnc[1]);
    }
    for (int k = 0; k < 3; k++) {   /* (teacher_core's placement, over the whole array) */
        const int64_t n = s.sh[k];
        if (n < s.T) return fprintf(stderr, "mega: the array's axis %d (%lld) under the tile %lld\n", k, (long long)n, (long long)s.T), 1;
        s.ng[k] = (int64_t)ceil((double)(n - s.T) / ((double)s.T * step)) + 1;
        s.pos[k] = malloc(sizeof(int64_t) * (size_t)s.ng[k]);
        for (int64_t i = 0; i < s.ng[k]; i++) s.pos[k][i] = s.ng[k] > 1 ? (int64_t)llround((double)i * (double)(n - s.T) / (double)(s.ng[k] - 1)) : 0;
        s.nc[k] = (n + C - 1) / C;
    }
    s.nbz = (s.sh[0] + BZ - 1) / BZ, s.nby = (s.sh[1] + BYX - 1) / BYX, s.nbx = (s.sh[2] + BYX - 1) / BYX;
    Z0 = mx(Z0, 0), Z1 = mn(Z1, s.sh[0]);
    if (Z0 >= Z1) return fprintf(stderr, "mega infer --stream: empty z-range\n"), 2;
    const int64_t ca = Z0 / C, cb = (Z1 + C - 1) / C, c0 = ca + (cb - ca) * si / sn, c1 = ca + (cb - ca) * (si + 1) / sn;   /* (whole chunks, outwards) */
    if (c0 >= c1) return fprintf(stderr, "mega infer --stream: slab %lld/%lld is empty\n", (long long)si, (long long)sn), 2;
    if (!s.http) {
        int64_t lo = 0, hi = s.ng[0];   /* (the window layers that touch it reach outside) */
        while (s.pos[0][lo] + s.T <= c0 * C) lo++;
        while (s.pos[0][hi - 1] >= mn(c1 * C, s.sh[0])) hi--;
        if (check_copy(a, zarr, source, s.sh, s.pos[0][lo], s.pos[0][hi - 1] + s.T, force)) return 1;
    }
    mega_set_base(ckpt);
    const char *e1 = getenv("MEGA_SCANNORM");
    if (s.http && ((e1 && !strcmp(e1, "1")) || scanstat_field_on())) {   /* (scanstat.c reads 8^3 boxes of 64^3: their chunks first) */
        int64_t o[512][3];
        for (int64_t i = 0; i < 512; i++)
            for (int k = 0; k < 3; k++) {
                const int64_t e = k == 0 ? i / 64 : k == 1 ? i / 8 % 8 : i % 8, gk = mn((s.sh[k] + 63) / 64, 8);
                o[i][k] = gk > 1 ? (int64_t)llround((double)mn(e, gk - 1) * (double)(s.sh[k] - 64) / (double)(gk - 1)) : 0;
            }
        int64_t m;
        char **ks = take(&s, (const int64_t(*)[3])o, 512, (int64_t[]){64, 64, 64}, &m);
        if (m && fetch_keys(&s, 0, ks, m)) return 1;
        free(ks);
    }
    char norm[300];
    if (infer_norm_setup(a, in, norm, sizeof norm)) return 1;
    if (getenv("MEGA_INFER_FAKE")) strcat(norm, "; FAKE NET (a test)");
    const char *de = getenv("MCUDA_DRY");
    if (de && !strcmp(de, "1") && !s.dry) {   /* (nwc's gpurun first runs a command on a GPU that computes zeros, to compile: they must not count as
                                                 finished layers. One window compiles all there is) */
        float *x = nt_host_alloc(sizeof *x * (size_t)(s.T * s.T * s.T)), *y = nt_host_alloc(sizeof *y * (size_t)(s.T * s.T * s.T));
        for (int64_t i = 0; i < s.T * s.T * s.T; i++) x[i] = (float)(i % 7) - 3;
        for (int k = 0; k < 2; k++) teacher_run(ckpt, x, s.T, y);
        return fprintf(stderr, "mega infer --stream: MCUDA_DRY: kernels compiled, nothing written\n"), 0;
    }
    if (!s.dry) {
        if (config(&s, ckpt, zarr, step, norm)) return 1;
        if ((s.fcov = open_map(&s, "coverage.u8", s.nc[0] * s.nc[1] * s.nc[2])) < 0 || (s.fwin = open_map(&s, "windows.u8", s.ng[0] * s.ng[1] * s.ng[2])) < 0 ||
            (s.flay = open_map(&s, "layers.u8", s.nc[0])) < 0) return 1;
    }
    uint8_t *ld = calloc((size_t)s.nc[0], 1);
    if (!s.dry && pread(s.flay, ld, (size_t)s.nc[0], 0) != s.nc[0]) return 1;
    int64_t was = 0, nw = 0, NW = 0;
    for (int64_t c = c0; c < c1; c++) was += ld[c];
    if (was) printf("mega infer: %lld of %lld chunk layers finished before, kept\n", (long long)was, (long long)(c1 - c0));
    status_open("infer", nullptr);
    status_line("start", "\"cfg\": {\"ckpt\": \"%s\", \"zarr\": \"%s\", \"z\": [%lld, %lld]}", ckpt, zarr, (long long)(c0 * C), (long long)mn(c1 * C, s.sh[0]));
    const double t0 = now();
    for (int64_t c = c0; c < c1;) {
        if (ld[c]) { c++; continue; }
        int64_t e = c;
        while (e < c1 && !ld[e]) e++;
        const int64_t r = pass(&s, ckpt, a, c, e, &NW);
        if (r < 0) return status_line("error", "\"msg\": \"stream failed\""), fprintf(stderr, "mega infer: failed; the same command goes on from the last finished layer\n"), 1;
        nw += r, c = e;
    }
    const double t = now() - t0;
    if (s.http) http_forget(&s);
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    char b[4096], p[1300];
    const char *ev[] = {"NWC_ACT", "NWC_PREC_SET", "NWC_CONV_FP", "NWC_STORE_BF", "NWC_GRAPHOPT", "NWC_BACKEND", "NWC_VRAM"};
    int m = snprintf(b, sizeof b, "{\"z\": [%lld, %lld], \"layers_kept\": %lld, \"windows\": %lld, \"windows_run\": %lld, \"windows_skipped\": %lld, \"skipped_fraction\": %.4f, \"s\": %.1f, "
                     "\"finish_s\": %.1f, \"sync_s\": %.1f, \"chunks_written\": %lld, \"bytes_written\": %lld, \"sums_peak_gb\": %.2f, \"u8_peak_gb\": %.2f, \"rss_peak_gb\": %.2f, "
                     "\"fetched_chunks\": %lld, \"fetched_gb\": %.2f, \"cache_peak_gb\": %.2f, \"fetch_wait_s\": %.1f, \"mega\": \"%s\", \"nwc\": \"%s\", \"env\": {",
                     (long long)(c0 * C), (long long)mn(c1 * C, s.sh[0]), (long long)was, (long long)NW, (long long)nw, (long long)(NW - nw), NW ? (double)(NW - nw) / (double)NW : 0.0, t, s.tret, s.tsync,
                     (long long)s.nwrit, (long long)s.bout, (double)s.pblk * B3 * 4 / 1e9, (double)s.pstg * C * C * C / 1e9, (double)ru.ru_maxrss / 1e6, (long long)s.nget, (double)s.bget / 1e9,
                     (double)s.dpeak / 1e9, s.twait, MEGA_SHA, NWC_SHA);
    int nv = 0;
    for (size_t i = 0; i < sizeof ev / sizeof *ev; i++)
        if (getenv(ev[i])) m += snprintf(b + m, sizeof b - (size_t)m, "%s\"%s\": \"%.200s\"", nv++ ? ", " : "", ev[i], getenv(ev[i]));
    m += snprintf(b + m, sizeof b - (size_t)m, "}}\n");
    snprintf(p, sizeof p, "%s/run-%lld-%lld%s.json", s.dir, (long long)(c0 * C), (long long)mn(c1 * C, s.sh[0]), s.dry ? "-dry" : was ? "-resumed" : "");
    if (put_file(p, b, (size_t)m)) return 1;
    status_line("end", "\"gpu_s\": %.1f, \"msg\": \"%lld windows, out %s\"", t, (long long)nw, s.dir);
    printf("mega infer: z %lld .. %lld complete: %lld windows run, %lld skipped (%.1f%%), %.1f s (%.3f s a window run); %lld chunks, %.3f GB; peak: sums %.1f GB, u8 %.1f GB, rss %.1f GB\n",
           (long long)(c0 * C), (long long)mn(c1 * C, s.sh[0]), (long long)nw, (long long)(NW - nw), NW ? 100.0 * (double)(NW - nw) / (double)NW : 0.0, t, nw ? t / (double)nw : 0.0,
           (long long)s.nwrit, (double)s.bout / 1e9, (double)s.pblk * B3 * 4 / 1e9, (double)s.pstg * C * C * C / 1e9, (double)ru.ru_maxrss / 1e6);
    nt_arr_close(a);
    return 0;
}
