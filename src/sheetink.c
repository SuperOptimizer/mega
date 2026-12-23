/* sheetink.c: `mega sheetink WSM READER ZARR|URL OUTDIR`: a scan's ink in 3D from crops of at most 2.5 mm, each on its own.

   A crop: WSM v2 on its corner tiles of 192^3 (each standardised on its own voxels, computed once however many crops hold it), the sheets
   those and the CT show (sheets.c), the 2D reader on each sheet flattened (17 layers; what is off the sheet mirrored from it), and the
   reader's ink put back round each sheet's inner face, from `out` voxels into the sheet to `in` voxels past the face toward the umbilicus. Nothing outside the crop
   is read for it but the umbilicus's place. Crops meet only in the output, a mean weighted by a Hann window over each sheet's tile.
   The reader's batches never hold two crops' sheets: a stored format's scale is shared by a batch.

   Crops lie on a grid (--step, --lattice; the axis's last flush with its end), are taken in z, y, x order and added in that order, so a
   slab or a restart gives the bytes of a whole run. The scan is read, fetched ahead and checked as `mega infer --stream` does (stream.h).

   OUTDIR: ink.zarr       u8 [z y x], the scan's shape, 128^3 chunks, zstd: 0 not predicted, else 1 + round(254 p), p the reader's probability;
                          chunks all 0 not written
           sheetink.json  the checkpoints (sha256), input, crops, constants, the value map
           crops.u8       a byte per grid place [grid_z grid_y grid_x]: 0 not run, 1 run, 2 empty, 3 no phase field, 4 no band, 5 folded, 6 not asked for
           coverage.u8    a byte per chunk: 0 no crop that ran touches it, 1 one does, nothing predicted (not written), 2 written
           layers.u8      a byte per layer of chunks: 1 finished (what a restart goes by)
           run-ZZ-ZZ.json what one run did */
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>
#include "nt.h"
#include "nt_data.h"
#include "nt_ink.h"
#include "resenc.h"
#include "mega.h"
#include "sheets.h"
#include "stream.h"
#ifndef MEGA_SHA
#define MEGA_SHA ""
#endif
#ifndef NWC_SHA
#define NWC_SHA ""
#endif

enum { WS = SHEET_TILE, WH = SHEET_HALF, WS3 = WS * WS * WS, WH3 = WH * WH * WH };
enum { NTB = 5, MAXW = 32, MAXH = 6 };            /* WSM tiles between the reading thread and the GPU; sheet threads, the write-back's helpers at most */
enum { SZ = 8, SY = 16, S3N = SZ * SY * SY };     /* the sums' blocks */
enum { CK_NONE, CK_RUN, CK_EMPTY, CK_NOFIELD, CK_NOBAND, CK_FOLDED, CK_NOTASKED };
enum { FREE, FULL, SHEETS, READING, READ };       /* a crop in flight: free, its CT in, its sheets found, on the GPU, its ink read */

typedef struct tile {   /* a WSM tile's outputs, kept while a later crop of the pass needs them */
    struct tile *next;
    int64_t o[3];
    int refs, ready;
    int16_t *ph;
    uint8_t *bd, *fg;
} tile;
typedef struct {
    int st, why, n;
    int64_t w, o[3];
    uint8_t *ct;
    tile *t[8];
    sheet *s;
    float *x, *y;       /* the reader's input [n][17][T][T] and output [n][T][T] */
    uint8_t *u3;        /* --average with --sheets: the three readers' bytes [n][3][C][C] */
    uint8_t *has;       /* a sheet with any CT in it */
    int64_t T;          /* its reader tiles' side: RT, or RTT where they are turned */
    double b, str;      /* the turn its tiles were read at (--turn), and the fibres' strength */
} crop;
typedef struct {
    int st;             /* 0 free, 1 to run, 3 on the GPU, 2 run */
    tile *t;
    float *x, *fg, *bp, *p96, *d96, cs[2];
} tbuf;
typedef struct run {
    strm s;             /* the grid (pos, ng), the pass, the fetcher; T the crop's side */
    sheets_cfg c;
    nt_arr *a;
    const char *wsm, *rdr;
    ink_model *m;
    int64_t RT, RTT;    /* the reader's tile side; a turned crop's */
    ink_model *mt;      /* the reader at RTT */
    /* --average: the mean of three readers' ranks in the reader's place */
    const char *avg[3];     /* reader-v3, Studio, the rank tables; [0] null: off */
    ink_model *m3, *mt3, *ms;
    float rank[3][256];     /* a reader's u8 value -> its rank among its own values on papyrus (0 .. 1): reader, reader-v3, Studio */
    float *sx, *sy;         /* Studio's windows in flight */
    int64_t nwin;
    double tv3, tstudio;
    FILE *ka;
    double tdeg, tstr;  /* a crop is turned from this angle (degrees) and this strength up; else it is read as it stands */
    int dir, batch, nw, nc, fake, turn;
    double out, in;     /* voxels written from the inner face into the sheet, and toward the umbilicus */
    int keep;           /* --sheets 1: the crops' sheets kept in OUTDIR/sheets with their ink, read in both layer orders */
    int64_t nkeep;
    FILE *kix, *kr, *kf;
    int wsmin;          /* how WSM's tiles are standardised (wsm_tile_in) */
    int cap;            /* neither past half way to the crop's next sheet */
    double (*umb)[3];   /* z y x, z rising */
    int numb;
    uint8_t *want;      /* [ng]: a grid place a crop is asked for at */
    uint8_t *stat;      /* the pass's crops, CK_ */
    float *hann;
    /* the threads */
    pthread_mutex_t mu;
    pthread_cond_t cv;
    crop *q;
    int64_t nq, qhead;  /* crops put in the ring in order; the next one a sheet thread takes */
    int fed;            /* no more crops will come */
    tbuf tb[NTB];
    tile **hash;
    /* the sums: tab[bz - z0 / SZ][by * nbx + bx]: [S3N] of w p, then [S3N] of w */
    float ***tab;
    int64_t by, bx, *front, pblk;
    float **fre;        /* finished blocks, used again */
    int64_t nfre, cfre;
    pthread_mutex_t fm;
    uint8_t **stg, *cvc;
    atomic_llong nblk, nstg, chunks, bytes, voxels;
    int64_t pstg;
    /* the write-back's helpers: each() */
    pthread_mutex_t pm;
    pthread_cond_t pcv, pdone;
    void (*pf)(struct run *, int64_t);
    int64_t pn;
    atomic_llong pnext;
    int pbusy, pquit, nh;
    const crop *pq;     /* put()'s crop, its sheets' rows' reach in z; retire()'s bounds */
    int16_t *zr;
    int64_t rA, rB, rY;
    int64_t ldone, wdone, stage;
    /* what was done */
    int64_t ntile, nshared, ntempty, ncrop[7], nsheet, ntkeep, ptkeep;
    double twsm, tread, tsheet, tidle, tblend, tretire;
} run;
static void die(const char *m) { fprintf(stderr, "mega sheetink: %s\n", m), exit(1); }
static void *xm(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory");
    return p;
}
static void fail(run *r)
{
    pthread_mutex_lock(&r->mu), r->s.bad = 1, pthread_cond_broadcast(&r->cv), pthread_mutex_unlock(&r->mu);
    pthread_mutex_lock(&r->s.mu), pthread_cond_broadcast(&r->s.fcv), pthread_mutex_unlock(&r->s.mu);
}

/* ---- the tiles ---- */
enum { NHASH = 1 << 16 };
static size_t hkey(const int64_t o[3]) { return (size_t)((o[0] * 73856093LL ^ o[1] * 19349663LL ^ o[2] * 83492791LL) >> 3 & (NHASH - 1)); }
static tile *tfind(run *r, const int64_t o[3])
{
    for (tile *t = r->hash[hkey(o)]; t; t = t->next)
        if (t->o[0] == o[0] && t->o[1] == o[1] && t->o[2] == o[2]) return t;
    return nullptr;
}
static void tdrop(run *r, tile *t)   /* one use fewer (r->mu held) */
{
    if (--t->refs) return;
    tile **p = &r->hash[hkey(t->o)];
    while (*p != t) p = &(*p)->next;
    *p = t->next, r->ntkeep--;
    free(t->ph), free(t->bd), free(t->fg), free(t);
}
static int64_t at(const int64_t *pos, int64_t n, int64_t v)
{
    int64_t a = 0, b = n;
    while (a < b) { const int64_t m = (a + b) / 2; if (pos[m] < v) a = m + 1; else b = m; }
    return a < n && pos[a] == v ? a : -1;
}
static void corner(const run *r, const int64_t o[3], int i, int64_t c[3])
{
    for (int k = 0; k < 3; k++) c[k] = o[k] + (i >> (2 - k) & 1) * (r->s.T - WS);
}
static int uses(const run *r, const int64_t c[3], int64_t w)   /* the pass's crops from w on that hold the tile at c */
{
    const strm *s = &r->s;
    int n = 0;
    for (int i = 0; i < (s->T == WS ? 1 : 8); i++) {
        if (!sheets_uses(&r->c, i)) continue;
        int64_t g[3];
        for (int k = 0; k < 3; k++) g[k] = at(s->pos[k], s->ng[k], c[k] - (i >> (2 - k) & 1) * (s->T - WS));
        if (g[0] < s->iz0 || g[0] >= s->iz1 || g[1] < 0 || g[2] < 0) continue;
        const int64_t v = (g[0] * s->ng[1] + g[1]) * s->ng[2] + g[2];
        n += r->want[v] && v - s->iz0 * s->ng[1] * s->ng[2] >= w;
    }
    return n;
}
/* the crops in order: their CT, and the inputs of the tiles no crop before them had */
static void *feeder(void *v)
{
    run *r = v;
    strm *s = &r->s;
    const int64_t T = s->T, T3 = T * T * T, NW = (s->iz1 - s->iz0) * s->ng[1] * s->ng[2], base = s->iz0 * s->ng[1] * s->ng[2];
    const int nt = T == WS ? 1 : 8;
    uint8_t *u = xm(WS3);
    for (int64_t w = 0; w < NW; w++) {
        if (!r->want[base + w]) { r->stat[w] = CK_NOTASKED; continue; }
        crop *q = &r->q[r->nq % r->nc];
        pthread_mutex_lock(&r->mu);
        while (q->st != FREE && !s->bad) pthread_cond_wait(&r->cv, &r->mu);
        pthread_mutex_unlock(&r->mu);
        if (s->bad || on_read(s, w, 0)) { fail(r); break; }
        q->w = w, q->n = 0, q->why = CK_RUN, memcpy(q->o, s->wl[w], sizeof q->o), memset(q->t, 0, sizeof q->t);
        if (nt_arr_read(r->a, (int64_t[]){q->o[0], q->o[1], q->o[2], T, T, T}, NT_D_U8, q->ct)) { fprintf(stderr, "mega sheetink: read: %s\n", nt_data_error()), fail(r); break; }
        if (on_read(s, w, 1)) { fail(r); break; }
        int64_t nz = 0;
        for (int64_t i = 0; i < T3; i++) nz += q->ct[i] != 0;
        const int empty = (double)nz < .05 * (double)T3;
        if (empty) q->why = CK_EMPTY;
        for (int i = 0; i < nt; i++) {
            if (!sheets_uses(&r->c, i)) continue;
            int64_t c[3];
            corner(r, q->o, i, c);
            pthread_mutex_lock(&r->mu);
            tile *t = tfind(r, c);
            if (empty) {
                if (t) tdrop(r, t);
                pthread_mutex_unlock(&r->mu);
                continue;
            }
            if (t) {
                q->t[i] = t, r->nshared++;
                pthread_mutex_unlock(&r->mu);
                continue;
            }
            t = calloc(1, sizeof *t);
            memcpy(t->o, c, sizeof c), t->refs = uses(r, c, w), t->ph = xm(2 * WH3), t->bd = xm(WH3), t->fg = xm(WH3);
            t->next = r->hash[hkey(c)], r->hash[hkey(c)] = t, q->t[i] = t, r->ntkeep++, r->ptkeep = mx(r->ptkeep, r->ntkeep);
            tbuf *b = nullptr;
            while (!s->bad) {
                for (int k = 0; k < NTB && !b; k++)
                    if (!r->tb[k].st) b = &r->tb[k];
                if (b) break;
                pthread_cond_wait(&r->cv, &r->mu);
            }
            pthread_mutex_unlock(&r->mu);
            if (s->bad) break;
            for (int64_t z = 0; z < WS; z++)
                for (int64_t y = 0; y < WS; y++)
                    memcpy(u + (z * WS + y) * WS, q->ct + ((c[0] - q->o[0] + z) * T + c[1] - q->o[1] + y) * T + c[2] - q->o[2], WS);
            const int any = wsm_tile_in(u, WS, r->wsmin, b->x, b->fg, t->fg);
            if (!any) memset(t->ph, 0, 2 * WH3), memset(t->bd, 0, WH3), memset(t->fg, 0, WH3);
            pthread_mutex_lock(&r->mu);
            if (any) b->t = t, b->st = 1;
            else t->ready = 1, r->ntempty++;
            pthread_cond_broadcast(&r->cv);
            pthread_mutex_unlock(&r->mu);
        }
        pthread_mutex_lock(&r->mu);
        q->st = FULL, r->nq++;
        pthread_cond_broadcast(&r->cv);
        pthread_mutex_unlock(&r->mu);
        if (s->bad) break;
    }
    pthread_mutex_lock(&r->mu), r->fed = 1, pthread_cond_broadcast(&r->cv), pthread_mutex_unlock(&r->mu);
    free(u);
    return nullptr;
}
/* the net's tiles made what sheets.c reads */
static void *tileout(void *v)
{
    run *r = v;
    for (;;) {
        tbuf *b = nullptr;
        pthread_mutex_lock(&r->mu);
        for (;;) {
            int busy = 0;
            for (int k = 0; k < NTB; k++) {
                if (r->tb[k].st == 2) b = &r->tb[k];
                busy |= r->tb[k].st;
            }
            if (b || r->s.bad || (r->fed && !busy)) break;
            pthread_cond_wait(&r->cv, &r->mu);
        }
        pthread_mutex_unlock(&r->mu);
        if (!b) return nullptr;
        wsm_tile_out(WS, b->bp, b->p96, b->d96, b->cs, b->t->bd, b->t->ph);
        pthread_mutex_lock(&r->mu);
        b->t->ready = 1, b->st = 0;
        pthread_cond_broadcast(&r->cv);
        pthread_mutex_unlock(&r->mu);
    }
}
/* ---- the sheets of a crop, and the reader's input ---- */
/* --turn: the reader reads letters turned some 45 degrees badly, and a crop's tiles stand with z up whichever way the papyrus lies. So the tile
   the reader sees is the sheet turned until the fibres lie along its axes: layer d [T^2] from the square a [C^2] and its mirror image */
static inline float bil(const float w[4], float p00, float p01, float p10, float p11) { return w[0] * p00 + w[1] * p01 + w[2] * p10 + w[3] * p11; }
typedef struct { int i[4]; float w[4]; } turnpx;
static void turn_map(turnpx *t, int T, int C, double b)
{
    const double cb = cos(b), sb = sin(b);
    for (int y = 0; y < T; y++)
        for (int x = 0; x < T; x++) {
            const double Y = y - T / 2. + .5, X = x - T / 2. + .5, v = Y * cb + X * sb + C / 2. - .5, u = -Y * sb + X * cb + C / 2. - .5;
            const int v0 = (int)floor(v), u0 = (int)floor(u);
            const float fv = (float)(v - v0), fu = (float)(u - u0);
            int c[4] = {v0, v0 + 1, u0, u0 + 1};
            for (int k = 0; k < 4; k++) c[k] = c[k] < 0 ? -c[k] : c[k], c[k] = c[k] >= C ? 2 * (C - 1) - c[k] : c[k];
            t[(int64_t)y * T + x] = (turnpx){{c[0] * C + c[2], c[0] * C + c[3], c[1] * C + c[2], c[1] * C + c[3]}, {(1 - fv) * (1 - fu), (1 - fv) * fu, fv * (1 - fu), fv * fu}};
        }
}
/* the read tile y [T^2] turned back, its middle C^2 in place */
static void turn_back(float *y, float *tmp, int T, int C, double b)
{
    const double cb = cos(b), sb = sin(b);
    const int o = (T - C) / 2;
    memcpy(tmp, y, sizeof(float) * (size_t)((int64_t)T * T));
    for (int i = 0; i < C; i++)
        for (int j = 0; j < C; j++) {
            const double v = i - C / 2. + .5, u = j - C / 2. + .5, h = T - 1.001;
            const double Y = fmin(fmax(v * cb - u * sb + T / 2. - .5, 0), h), X = fmin(fmax(v * sb + u * cb + T / 2. - .5, 0), h);
            const int Y0 = (int)Y, X0 = (int)X;
            const float fv = (float)(Y - Y0), fu = (float)(X - X0), *p = tmp + (int64_t)Y0 * T + X0;
            y[(int64_t)(i + o) * T + j + o] = bil((float[4]){(1 - fv) * (1 - fu), (1 - fv) * fu, fv * (1 - fu), fv * fu}, p[0], p[1], p[T], p[T + 1]);
        }
}
static void umbilicus(const run *r, double z, double o[2])
{
    int i = 0;
    while (i + 1 < r->numb && r->umb[i + 1][0] <= z) i++;
    const double *a = r->umb[i], *b = r->umb[i + 1 < r->numb ? i + 1 : i];
    double f = b[0] > a[0] ? (z - a[0]) / (b[0] - a[0]) : 0;
    f = f < 0 ? 0 : f > 1 ? 1 : f;
    o[0] = a[1] + f * (b[1] - a[1]), o[1] = a[2] + f * (b[2] - a[2]);
}
static void *sheeter(void *v)
{
    run *r = v;
    const int cs = r->c.C, o0 = (int)(r->RT - cs) / 2;
    sheets_work *wk = sheets_work_new(&r->c);
    uint8_t *t = xm((size_t)(SHEET_LAYERS * mx(r->RT, r->RTT) * mx(r->RT, r->RTT)));
    turnpx *tm = r->turn ? xm(sizeof *tm * (size_t)(r->RTT * r->RTT)) : nullptr;
    int *from = xm(sizeof(int) * (size_t)r->RT);
    for (int i = 0; i < r->RT; i++) {   /* the tile round the crop's square: its mirror image */
        int a = i - o0;
        if (a < 0) a = -a;
        if (a >= cs) a = 2 * (cs - 1) - a;
        from[i] = a;
    }
    for (;;) {
        pthread_mutex_lock(&r->mu);
        while (r->qhead >= r->nq && !r->fed && !r->s.bad) pthread_cond_wait(&r->cv, &r->mu);
        if (r->qhead >= r->nq || r->s.bad) { pthread_mutex_unlock(&r->mu); break; }
        crop *q = &r->q[r->qhead++ % r->nc];
        for (int i = 0; i < 8 && q->why == CK_RUN; i++)
            while (q->t[i] && !q->t[i]->ready && !r->s.bad) pthread_cond_wait(&r->cv, &r->mu);
        pthread_mutex_unlock(&r->mu);
        if (r->s.bad) break;
        struct timespec c0, c1;
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
        if (q->why == CK_RUN) {
            sheets_tile st[8] = {0};
            for (int i = 0; i < 8; i++)
                if (q->t[i]) st[i] = (sheets_tile){q->t[i]->ph, q->t[i]->bd, q->t[i]->fg};
            double u[2], coh, ali;
            umbilicus(r, (double)q->o[0] + cs / 2., u);
            const int why = sheets_crop(wk, q->o, q->ct, st, u, &q->s, &q->n, &coh, &ali);
            if (r->cap) sheets_caps(q->s, q->n, cs);
            q->why = (int[]){CK_RUN, CK_EMPTY, CK_NOFIELD, CK_NOBAND, CK_FOLDED}[why];
            double str = 0;
            q->b = r->turn && q->n ? sheets_turn(wk, q->s, q->n, &str) : 0, q->str = str;
            const int turn = r->turn && q->n && fabs(q->b) * 180 / M_PI >= r->tdeg && str >= r->tstr, T = (int)(turn ? r->RTT : r->RT);
            const int64_t T2 = (int64_t)T * T, tv = SHEET_LAYERS * T2;
            q->T = T;
            if (turn) turn_map(tm, T, cs, q->b);
            const int nr = r->keep ? 2 : 1;   /* (then sheet i's other layer order is tile n + i) */
            q->x = xm(sizeof(float) * (size_t)(q->n * nr * tv)), q->y = xm(sizeof(float) * (size_t)(q->n * nr * T2)), q->has = xm((size_t)q->n);
            for (int i = 0; i < q->n; i++) {
                for (int z = 0; z < SHEET_LAYERS && turn; z++) {
                    const uint8_t *a = q->s[i].img + (int64_t)z * cs * cs;
                    uint8_t *d = t + z * T2;
                    for (int64_t k = 0; k < T2; k++) d[k] = (uint8_t)(bil(tm[k].w, a[tm[k].i[0]], a[tm[k].i[1]], a[tm[k].i[2]], a[tm[k].i[3]]) + .5f);
                }
                for (int z = 0; z < SHEET_LAYERS && !turn; z++)
                    for (int y = 0; y < T; y++) {
                        const uint8_t *a = q->s[i].img + ((int64_t)z * cs + from[y]) * cs;
                        uint8_t *d = t + ((int64_t)z * T + y) * T;
                        for (int x = 0; x < T; x++) d[x] = a[from[x]];
                    }
                float *x = q->x + i * tv;
                if (r->fake) {
                    q->has[i] = 1;
                    for (int64_t k = 0; k < tv; k++) x[k] = t[k];
                } else q->has[i] = ink_prepare_tile(turn ? r->mt : r->m, t, SHEET_LAYERS, T, T, r->dir, 0, 0, x) == 1;
                if (!q->has[i]) memset(x, 0, sizeof(float) * (size_t)tv);
                if (r->keep) {
                    float *o = x + q->n * tv;
                    for (int z = 0; z < SHEET_LAYERS; z++) memcpy(o + z * T2, x + (SHEET_LAYERS - 1 - z) * T2, sizeof(float) * (size_t)T2);
                }
                if (!r->avg[0]) free(q->s[i].img), q->s[i].img = nullptr;   /* (Studio reads it) */
            }
        }
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
        pthread_mutex_lock(&r->mu);
        for (int i = 0; i < 8; i++)
            if (q->t[i]) tdrop(r, q->t[i]), q->t[i] = nullptr;
        r->tsheet += (double)(c1.tv_sec - c0.tv_sec) + 1e-9 * (double)(c1.tv_nsec - c0.tv_nsec), r->nsheet += q->n;
        q->st = q->n ? SHEETS : READ;
        pthread_cond_broadcast(&r->cv);
        pthread_mutex_unlock(&r->mu);
    }
    free(t), free(tm), free(from), sheets_work_free(wk);
    return nullptr;
}
/* a test's nets (MEGA_INFER_FAKE): the phase of round sheets 14 voxels apart about the umbilicus, off by a constant that hangs on the tile's
   voxels; ink that hangs on the sheet's */
static void fake_wsm(const run *r, tbuf *b)
{
    double k = 0;
    for (int i = 0; i < WS3; i += 97) k += (double)b->x[i];
    double c[2];
    umbilicus(r, (double)b->t->o[0] + WH, c);
    k = 3 * sin(k) + rint(hypot((double)b->t->o[1] + WH - c[0], (double)b->t->o[2] + WH - c[1]) / 14);   /* (a phase is kept within 16 turns) */
    for (int z = 0; z < WH; z++)
        for (int y = 0; y < WH; y++)
            for (int x = 0; x < WH; x++) {
                double u[2];
                umbilicus(r, (double)b->t->o[0] + 2 * z, u);
                const int i = (z * WH + y) * WH + x;
                const double d = hypot((double)b->t->o[1] + 2 * y + .5 - u[0], (double)b->t->o[2] + 2 * x + .5 - u[1]) / 14, f = d - rint(d);
                b->p96[i] = (float)(d - k), b->d96[i] = 0, b->bp[i] = b->t->fg[i] ? (float)exp(-20 * f * f) : 0;
            }
    b->cs[0] = 1, b->cs[1] = 0;
}
static void tile_run(run *r, tbuf *b)   /* its outputs are there */
{
    pthread_mutex_lock(&r->mu), b->st = 2, pthread_cond_broadcast(&r->cv), pthread_mutex_unlock(&r->mu);
}
/* ---- the average of three readers (--average) ----
   Each reader's probability of a sheet's pixel, as a byte, becomes its rank among the reader's own values on papyrus (a fixed table, the same
   for every scroll and either layer order); the mean of the three ranks takes the reader's place. reader-v3 sees what the reader sees. Studio
   (inksdk's studio lane) sees the sheet as it stands with SB pixels of its mirror image round it: windows of 128 px, their middle 96 on
   multiples of 64, Hann-weighted, on the middle 16 layers. Windows whose middle holds no papyrus of the sheet are not run: they change nothing
   that is written */
enum { SB = 60, SW = 128, SK = 96, SO = (SW - SK) / 2, SS = 64, SD = 16, SBATCH = 16, SCH = 4 * SBATCH };
static const int64_t SV = (int64_t)SD * SW * SW;
static uint8_t byte(float p) { return (uint8_t)(fminf(fmaxf(p, 0), 1) * 255 + .5f); }
typedef struct { int n, i[SCH], y[SCH], x[SCH]; float *out, *wt; } wins;   /* windows waiting: of map i, the middle's corner in the sheet's square */
static void studio_run(run *r, wins *w)
{
    const int C = r->c.C;
    float h[SK];
    for (int k = 0; k < SK; k++) h[k] = (float)(.5 - .5 * cos(2 * M_PI * (k + .5) / SK));
    if (r->fake)   /* (a middle layer) */
        for (int64_t j = 0; j < w->n; j++)
            for (int64_t k = 0; k < SW * SW; k++) r->sy[j * SW * SW + k] = r->sx[j * SV + 7 * SW * SW + k] / 255;
    else if (w->n) ink_run_tiles(r->ms, r->sx, w->n, r->sy);
    for (int j = 0; j < w->n; j++)
        for (int a = 0; a < SK; a++)
            for (int b = 0; b < SK; b++) {
                const int y = w->y[j] + a, x = w->x[j] + b;
                if (y < 0 || y >= C || x < 0 || x >= C) continue;
                const int64_t k = ((int64_t)w->i[j] * C + y) * C + x;
                w->out[k] += r->sy[((int64_t)j * SW + a + SO) * SW + b + SO] * (h[a] * h[b]), w->wt[k] += h[a] * h[b];
            }
    r->nwin += w->n, w->n = 0;
}
static void fake_window(const uint8_t *v, int S, int dir, int y0, int x0, float *t)
{
    for (int z = 0; z < SD; z++)
        for (int a = 0; a < SW; a++)
            for (int b = 0; b < SW; b++) {
                const int64_t y = mx(0, mn(S - 1, y0 + a)), x = mx(0, mn(S - 1, x0 + b)), l = dir == INK_REVERSE ? SD - z : z + 1;
                t[((int64_t)z * SW + a) * SW + b] = v[(l * S + y) * S + x];
            }
}
static void studio(run *r, const crop *q, float *out)   /* out [n][C][C], n the sheets, or both layer orders of them */
{
    const int C = r->c.C, S = C + 2 * SB, n = q->n * (r->keep ? 2 : 1);
    const int64_t C2 = (int64_t)C * C, S2 = (int64_t)S * S;
    uint8_t *v = xm((size_t)(SHEET_LAYERS * S2)), *any = xm((size_t)C2);
    int *from = xm(sizeof(int) * (size_t)S);
    wins w = {.out = out, .wt = calloc((size_t)(n * C2), sizeof(float))};
    if (!w.wt) die("out of memory");
    memset(out, 0, sizeof(float) * (size_t)(n * C2));
    for (int i = 0; i < S; i++) from[i] = i - SB >= C ? 2 * (C - 1) - (i - SB) : abs(i - SB);
    for (int i = 0; i < n; i++) {
        const sheet *e = q->s + i % q->n;
        const int dir = i < q->n ? r->dir : INK_BOTH - r->dir;
        for (int z = 0; z < SHEET_LAYERS; z++)
            for (int y = 0; y < S; y++) {
                const uint8_t *a = e->img + ((int64_t)z * C + from[y]) * C;
                uint8_t *d = v + ((int64_t)z * S + y) * S;
                for (int x = 0; x < S; x++) d[x] = a[from[x]];
            }
        for (int y = 0; y < SB + C; y += SS)
            for (int x = 0; x < SB + C; x += SS) {
                int in = 0;
                for (int a = y > SB ? y - SB : 0; a < y - SB + SK && a < C && !in; a++)
                    for (int b = x > SB ? x - SB : 0; b < x - SB + SK && b < C && !in; b++) in = e->m[(int64_t)a * C + b];
                if (!in) continue;
                float *t = r->sx + w.n * SV;
                if (r->fake) fake_window(v, S, dir, y - SO, x - SO, t);
                else if (ink_prepare_tile(r->ms, v, SHEET_LAYERS, S, S, dir, y - SO, x - SO, t) < 0) die("Studio's window cannot be made");
                w.i[w.n] = i, w.y[w.n] = y - SB, w.x[w.n] = x - SB;
                if (++w.n == SCH) studio_run(r, &w);
            }
    }
    studio_run(r, &w);
    for (int i = 0; i < n; i++) {
        const uint8_t *g = q->s[i % q->n].img;   /* no CT in any of the layers read: 0, as the lane has it */
        memset(any, 0, (size_t)C2);
        for (int64_t z = 1; z <= SD; z++)
            for (int64_t k = 0; k < C2; k++) any[k] |= g[z * C2 + k];
        for (int64_t k = 0; k < C2; k++) {
            const float t = w.wt[i * C2 + k];
            out[i * C2 + k] = any[k] && t > 0 ? out[i * C2 + k] / fmaxf(t, 1e-12f) : 0;
        }
    }
    free(v), free(any), free(w.wt), free(from);
}
static void average(run *r, crop *q, float *tmp)   /* q->y, the reader's probabilities, made the mean of the three ranks */
{
    const int C = r->c.C, o = (int)(q->T - C) / 2, turn = q->T == r->RTT;
    const int64_t T2 = q->T * q->T, C2 = (int64_t)C * C, n = q->n * (r->keep ? 2 : 1);
    float *y3 = xm(sizeof(float) * (size_t)(n * T2)), *ys = xm(sizeof(float) * (size_t)(n * C2));
    if (r->ka) q->u3 = xm((size_t)(q->n * 3 * C2));
    const double t0 = now();
    if (r->fake)
        for (int64_t i = 0; i < n * T2; i++) y3[i] = 1 - q->y[i];
    else {
        ink_run_tiles(turn ? r->mt3 : r->m3, q->x, n, y3);
        for (int64_t i = 0; turn && i < n; i++) turn_back(y3 + i * T2, tmp, (int)q->T, C, q->b);
    }
    const double t1 = now();
    studio(r, q, ys);
    r->tv3 += t1 - t0, r->tstudio += now() - t1;
    for (int64_t i = 0; i < n; i++) {
        uint8_t *k3 = r->ka && i < q->n ? q->u3 + i * 3 * C2 : nullptr;
        for (int y = 0; y < C; y++) {
            float *a = q->y + i * T2 + (y + o) * q->T + o;
            const float *b = y3 + i * T2 + (y + o) * q->T + o, *c = ys + i * C2 + (int64_t)y * C;
            for (int x = 0; x < C; x++) {
                const uint8_t u[3] = {q->has[i % q->n] ? byte(a[x]) : 0, q->has[i % q->n] ? byte(b[x]) : 0, byte(c[x])};
                if (k3) k3[(int64_t)y * C + x] = u[0], k3[C2 + (int64_t)y * C + x] = u[1], k3[2 * C2 + (int64_t)y * C + x] = u[2];
                a[x] = (r->rank[0][u[0]] + r->rank[1][u[1]] + r->rank[2][u[2]]) / 3;
            }
        }
    }
    for (int i = 0; i < q->n; i++) free(q->s[i].img), q->s[i].img = nullptr;
    free(y3), free(ys);
}
static int ranks_open(run *r)   /* 256 lines of three numbers, each column rising within 0 .. 1; # comments */
{
    FILE *f = fopen(r->avg[2], "r");
    char ln[512];
    int n = 0, bad = !f;
    while (f && fgets(ln, sizeof ln, f)) {
        if (*ln == '#' || *ln == '\n') continue;
        if (n == 256 || sscanf(ln, "%f %f %f", &r->rank[0][n < 256 ? n : 0], &r->rank[1][n < 256 ? n : 0], &r->rank[2][n < 256 ? n : 0]) != 3) { bad = 1; break; }
        for (int k = 0; k < 3; k++) bad |= !(r->rank[k][n] >= 0 && r->rank[k][n] <= 1) || (n && r->rank[k][n] < r->rank[k][n - 1]);
        n++;
    }
    if (f) fclose(f);
    if (bad || n != 256) return fprintf(stderr, "mega sheetink: %s: not 256 lines of three rising ranks\n", r->avg[2]), 1;
    return 0;
}
static void gpu(run *r)   /* the two nets, on the thread that made them: a crop's sheets as soon as they are there, else the next tile */
{
    float *tmp = xm(sizeof(float) * (size_t)(mx(r->RT, r->RTT) * mx(r->RT, r->RTT)));
    tbuf *fly = nullptr;   /* the tile whose step is launched and not waited for: its outputs are there once the next step is launched */
    for (;;) {
        crop *q = nullptr;
        tbuf *b = nullptr;
        const double t0 = now();
        pthread_mutex_lock(&r->mu);
        for (;;) {
            int busy = 0;
            for (int i = 0; i < r->nc; i++) {
                crop *c = &r->q[i];
                if (c->st == SHEETS && (!q || c->w < q->w)) q = c;
                busy |= c->st == FULL || c->st == SHEETS;
            }
            for (int i = 0; i < NTB; i++) {
                if (r->tb[i].st == 1 && (!b || r->tb[i].t->ready < b->t->ready)) b = &r->tb[i];
                busy |= r->tb[i].st;
            }
            if (q || b || fly || r->s.bad || (r->fed && !busy)) break;
            pthread_cond_wait(&r->cv, &r->mu);
        }
        if (q) q->st = READING;
        else if (b) b->st = 3;
        pthread_mutex_unlock(&r->mu);
        const double t1 = now();
        r->tidle += t1 - t0;
        if (r->s.bad) { nt_sync(), free(tmp); return; }
        if (!q && !b) {
            if (!fly) { free(tmp); return; }
            nt_sync(), tile_run(r, fly), fly = nullptr, r->twsm += now() - t1;
            continue;
        }
        if (q) {
            const int64_t T2 = q->T * q->T, tv = SHEET_LAYERS * T2;
            const int turn = q->T == r->RTT;
            const int64_t n = q->n * (r->keep ? 2 : 1);
            if (r->fake)
                for (int64_t i = 0; i < n; i++)
                    for (int64_t k = 0; k < T2; k++) q->y[i * T2 + k] = (q->x[i * tv + 8 * T2 + k] + q->x[i * tv + 5 * T2 + k]) / 512;
            else ink_run_tiles(turn ? r->mt : r->m, q->x, n, q->y);
            if (fly) nt_sync(), tile_run(r, fly), fly = nullptr;
            for (int64_t i = 0; turn && i < n; i++) turn_back(q->y + i * T2, tmp, (int)q->T, r->c.C, q->b);
            r->tread += now() - t1;
            if (r->avg[0]) average(r, q, tmp);
        } else {
            if (r->fake) fake_wsm(r, b);
            else if (wsm_tile_start(r->wsm, WS, b->x, b->fg, b->bp, b->p96, b->d96, nullptr, b->cs)) return fail(r);
            r->twsm += now() - t1, r->ntile++;
            if (fly) tile_run(r, fly);
            fly = b;
        }
        if (!q) continue;
        pthread_mutex_lock(&r->mu);
        q->st = READ, free(q->x), q->x = nullptr;
        pthread_cond_broadcast(&r->cv);
        pthread_mutex_unlock(&r->mu);
    }
}

/* ---- the output ---- */
/* f(r, 0 .. n - 1), shared with the helpers; every call done on return. One caller, the blender */
static void *helper(void *v)
{
    run *r = v;
    pthread_mutex_lock(&r->pm);
    for (;;) {
        while (!r->pquit && !(r->pf && r->pnext < r->pn)) pthread_cond_wait(&r->pcv, &r->pm);
        if (r->pquit) break;
        r->pbusy++;
        pthread_mutex_unlock(&r->pm);
        for (int64_t i; (i = r->pnext++) < r->pn;) r->pf(r, i);
        pthread_mutex_lock(&r->pm);
        if (!--r->pbusy) pthread_cond_signal(&r->pdone);
    }
    pthread_mutex_unlock(&r->pm);
    return nullptr;
}
static void each(run *r, void (*f)(run *, int64_t), int64_t n)
{
    pthread_mutex_lock(&r->pm), r->pnext = 0, r->pn = n, r->pf = f, pthread_cond_broadcast(&r->pcv), pthread_mutex_unlock(&r->pm);
    for (int64_t i; (i = r->pnext++) < n;) f(r, i);
    pthread_mutex_lock(&r->pm);
    while (r->pbusy) pthread_cond_wait(&r->pdone, &r->pm);
    r->pf = nullptr;
    pthread_mutex_unlock(&r->pm);
}
static float *block(run *r, int64_t z, int64_t y, int64_t x)   /* (one thread at a time has a z's blocks) */
{
    float ***t = &r->tab[z / SZ - r->s.z0 / SZ];
    if (!*t && !(*t = calloc((size_t)(r->by * r->bx), sizeof **t))) die("out of memory");
    float **p = &(*t)[y / SY * r->bx + x / SY];
    if (!*p) {
        pthread_mutex_lock(&r->fm);
        if (r->nfre) *p = r->fre[--r->nfre];
        pthread_mutex_unlock(&r->fm);
        if (*p) memset(*p, 0, 2 * S3N * sizeof(float));
        else if (!(*p = calloc(2 * S3N, sizeof(float)))) die("out of memory");
        r->nblk++;
    }
    return *p;
}
static void block_done(run *r, float *p)
{
    r->nblk--;
    pthread_mutex_lock(&r->fm);
    if (r->nfre == r->cfre && !(r->fre = realloc(r->fre, sizeof *r->fre * (size_t)(r->cfre = 2 * r->cfre + 4096)))) die("out of memory");
    r->fre[r->nfre++] = p;
    pthread_mutex_unlock(&r->fm);
}
/* A crop's ink round its sheets' inner faces, inside the crop. A sum's bytes hang on the order of its terms (sheet, distance from the face,
   pixel), so the helpers share a crop by the voxels they write, ZT layers each, and each goes through the terms in that order */
enum { ZT = 2 * SZ };
static void reach(run *r, int64_t i)   /* the layers of the crop each row of sheet i may write to */
{
    const int cs = r->c.C;
    const int64_t C2 = (int64_t)cs * cs;
    const sheet *e = r->pq->s + i;
    const float far = (float)fmax(fabs(r->out), fabs(r->in)) + .5f;
    for (int y = 0; y < cs; y++) {
        float lo = 1e9f, hi = -1e9f;
        for (int64_t k = (int64_t)y * cs; k < (int64_t)(y + 1) * cs; k++) {
            if (!e->m[k]) continue;
            const float p = e->P[k] + e->N[k] * e->f[k], d = fabsf(e->N[k]) * far;
            lo = fminf(lo, p - d), hi = fmaxf(hi, p + d);
        }
        r->zr[(i * cs + y) * 2] = (int16_t)fminf(fmaxf(lo - 2, -1), 2.f * (float)cs), r->zr[(i * cs + y) * 2 + 1] = (int16_t)fminf(fmaxf(hi + 2, -1), 2.f * (float)cs);
    }
}
static void put_layers(run *r, int64_t n)
{
    const crop *q = r->pq;
    const strm *s = &r->s;
    const int cs = r->c.C, o0 = (int)(q->T - cs) / 2, nd = (int)lrint((r->out + r->in) * 2) + 1;
    const int64_t C2 = (int64_t)cs * cs, T2 = q->T * q->T, za = (q->o[0] / ZT + n) * ZT, z0 = mx(mx(za, q->o[0]), s->z0) - q->o[0], z1 = mn(mn(za + ZT, q->o[0] + cs), s->z1) - q->o[0];
    if (z0 >= z1) return;
    int v[3][2 * SHEET_TILE];
    for (int i = 0; i < q->n; i++) {
        const sheet *e = q->s + i;
        const int16_t *zr = r->zr + (int64_t)i * cs * 2;
        for (int d = 0; d < nd; d++) {
            const float dd = (float)(d * .5 - r->out);
            for (int y = 0; y < cs; y++) {
                if (zr[2 * y] >= z1 || zr[2 * y + 1] < z0) continue;
                const int64_t k0 = (int64_t)y * cs;
                for (int a = 0; a < 3; a++) {
                    const float *P = e->P + a * C2 + k0, *N = e->N + a * C2 + k0, *f = e->f + k0;
                    for (int x = 0; x < cs; x++) {
                        const float h = f[x] + dd;
                        v[a][x] = (int)floorf(P[x] - N[x] * -h + .5f);
                    }
                }
                const float *Y = q->y + i * T2 + (y + o0) * q->T + o0;
                for (int x = 0; x < cs; x++) {
                    const int64_t k = k0 + x;
                    if (v[0][x] < z0 || v[0][x] >= z1 || !e->m[k] || (e->cap && (dd < -e->cap[k] || dd > e->cap[C2 + k]))) continue;
                    if (v[1][x] < 0 || v[1][x] >= cs || v[2][x] < 0 || v[2][x] >= cs) continue;
                    const int64_t c[3] = {q->o[0] + v[0][x], q->o[1] + v[1][x], q->o[2] + v[2][x]};
                    float *b = block(r, c[0], c[1], c[2]);
                    const int64_t j = ((c[0] % SZ) * SY + c[1] % SY) * SY + c[2] % SY;
                    const float p = q->has[i] ? Y[x] : 0;
                    b[j] += r->hann[k] * p, b[S3N + j] += r->hann[k];
                }
            }
        }
    }
}
static void put(run *r, const crop *q)
{
    if (!q->n) return;
    const int cs = r->c.C;
    r->pq = q, r->zr = xm(sizeof *r->zr * 2 * (size_t)(q->n * cs));
    each(r, reach, q->n);
    each(r, put_layers, (q->o[0] + cs - 1) / ZT - q->o[0] / ZT + 1);
    free(r->zr), r->pblk = mx(r->pblk, r->nblk);
}
static void write_chunk(run *r, int64_t cz, int64_t cy, int64_t cx)
{
    strm *s = &r->s;
    const int64_t i = ((cz - s->z0 / C) * s->nc[1] + cy) * s->nc[2] + cx;
    uint8_t *u = r->stg[i];
    if (!u) return;
    char p[1300];
    int m = snprintf(p, sizeof p, "%s/ink.zarr/%lld", s->dir, (long long)cz);
    mkdir(p, 0777);
    m += snprintf(p + m, sizeof p - (size_t)m, "/%lld", (long long)cy);
    mkdir(p, 0777);
    snprintf(p + m, sizeof p - (size_t)m, "/%lld", (long long)cx);
    const size_t cap = ZSTD_compressBound(C * C * C);
    void *z = xm(cap);
    const size_t n = ZSTD_compress(z, cap, u, C * C * C, 3);
    if (ZSTD_isError(n) || put_file(p, z, n)) s->bad = 1;
    r->cvc[i] = 2, r->chunks++, r->bytes += (long long)n;
    free(z), free(u), r->stg[i] = nullptr, r->nstg--;
}
static void retire_row(run *r, int64_t cy)   /* a row of chunks' finished sums, made bytes */
{
    strm *s = &r->s;
    int64_t vox = 0;
    for (int64_t by = cy * C / SY; by < mn((cy + 1) * C / SY, r->by); by++) {
        const int64_t l = (by + 1) * SY <= r->rY ? r->rB : r->rA, to = mx(r->front[by], l >= s->z1 ? (s->z1 + SZ - 1) / SZ : l / SZ);
        for (int64_t bz = r->front[by]; bz < to; bz++) {
            float **t = r->tab[bz - s->z0 / SZ];
            if (!t) continue;
            for (int64_t bx = 0; bx < r->bx; bx++) {
                float *p = t[by * r->bx + bx];
                if (!p) continue;
                const int64_t cz = bz * SZ / C, cx = bx * SY / C, i = ((cz - s->z0 / C) * s->nc[1] + cy) * s->nc[2] + cx;
                if (!r->stg[i]) {
                    if (!(r->stg[i] = calloc(C * C, C))) die("out of memory");
                    r->nstg++;
                }
                for (int64_t k = 0; k < S3N; k++) {
                    if (!(p[S3N + k] > 0)) continue;
                    const float v = fminf(fmaxf(p[k] / p[S3N + k], 0), 1);
                    r->stg[i][((bz * SZ % C + k / (SY * SY)) * C + by * SY % C + k / SY % SY) * C + bx * SY % C + k % SY] = (uint8_t)(1 + lrintf(254 * v)), vox++;
                }
                t[by * r->bx + bx] = nullptr, block_done(r, p);
            }
        }
        r->front[by] = to;
    }
    r->voxels += vox;
}
static void write_col(run *r, int64_t i)   /* the chunks no block is still to come for */
{
    strm *s = &r->s;
    const int64_t cy = i / s->nc[2];
    int64_t g = INT64_MAX;
    for (int64_t by = cy * C / SY; by < mn((cy + 1) * C / SY, r->by); by++) g = mn(g, r->front[by]);
    for (int64_t cz = s->z0 / C; cz * C < s->z1 && mn((cz + 1) * C, s->z1) <= g * SZ; cz++) write_chunk(r, cz, cy, i % s->nc[2]);
}
/* the crops before grid row (iz, iy) are all in: what they alone reach is final (iz = iz1: everything) */
static void retire(run *r, int64_t iz, int64_t iy)
{
    strm *s = &r->s;
    const int end = iz >= s->iz1;
    const int64_t A = end ? s->z1 : mn(s->pos[0][iz], s->z1), B = end || iz + 1 >= s->iz1 ? s->z1 : mn(s->pos[0][iz + 1], s->z1), Y = end ? INT64_MAX : s->pos[1][iy];
    const double t0 = now();
    int64_t f = INT64_MAX;
    r->rA = A, r->rB = B, r->rY = Y;
    each(r, retire_row, s->nc[1]);
    r->pstg = mx(r->pstg, r->nstg);
    for (int64_t by = 0; by < r->by; by++) f = mn(f, r->front[by]);
    each(r, write_col, s->nc[1] * s->nc[2]);
    for (int64_t bz = s->z0 / SZ; bz < f; bz++) free(r->tab[bz - s->z0 / SZ]), r->tab[bz - s->z0 / SZ] = nullptr;
    const int64_t ly = s->ng[1] * s->ng[2], ln = s->nc[1] * s->nc[2];
    for (; r->wdone < (end ? s->iz1 : iz); r->wdone++)
        if (pwrite(s->fwin, r->stat + (r->wdone - s->iz0) * ly, (size_t)ly, r->wdone * ly) != ly) s->bad = 1;
    int64_t k = r->ldone;
    while (k * C < s->z1 && mn((k + 1) * C, s->z1) <= f * SZ) k++;
    if (k > r->ldone && !s->bad) layers_done(s, k), r->ldone = k;   /* (made to last, then marked, by its own thread) */
    if (s->bad) fprintf(stderr, "mega sheetink: writing %s failed: %s\n", s->dir, strerror(errno));
    if (s->http) drop_chunks(s, A, B, Y);
    r->tretire += now() - t0;
}
/* a crop's sheets to OUTDIR/sheets: `mega sheets`' index.tsv and geo, ink-r.u8 and ink-f.u8 [n][C][C] (255 x the probability): the layers from
   the outer side in, and the other way round (a control) */
static int keep_sheets(run *r, const crop *q)
{
    char d[1300];
    const int C = r->c.C, o = (int)(q->T - C) / 2;
    uint8_t *u = xm((size_t)C);
    snprintf(d, sizeof d, "%s/sheets", r->s.dir);
    int bad = sheets_save(d, q->o, q->s, q->n, C, 0);
    for (int i = 0; i < q->n; i++) {
        const sheet *s = q->s + i;
        fprintf(r->kix, "%lld\t%lld\t%lld\t%lld\t%d\t%d\t%.1f\t%.2f\tok\t%.1f\t%.3f\n", (long long)r->nkeep++, (long long)q->o[0], (long long)q->o[1], (long long)q->o[2], s->k + 1000 * s->fr, s->area,
                (double)s->con, (double)s->shift, q->b * 180 / M_PI, q->str);
        for (int f = 0; f < 2; f++)
            for (int y = 0; y < C; y++) {
                const float *p = q->y + (i + f * q->n) * q->T * q->T + (y + o) * q->T + o;
                for (int x = 0; x < C; x++) u[x] = q->has[i] ? (uint8_t)(fminf(fmaxf(p[x], 0), 1) * 255 + .5f) : 0;
                fwrite(u, 1, (size_t)C, f ? r->kf : r->kr);
            }
    }
    if (r->ka) fwrite(q->u3, 1, (size_t)(q->n * 3 * (int64_t)C * C), r->ka), bad |= ferror(r->ka);
    free(u);
    bad |= ferror(r->kix) || ferror(r->kr) || ferror(r->kf);
    if (bad) fprintf(stderr, "mega sheetink: cannot write in %s\n", d);
    return bad;
}
static void *blender(void *v)
{
    run *r = v;
    strm *s = &r->s;
    int64_t row = -1;
    for (int64_t n = 0;; n++) {
        crop *q = &r->q[n % r->nc];
        pthread_mutex_lock(&r->mu);
        while (!(n < r->nq && q->st == READ) && !(r->fed && n >= r->nq) && !s->bad) pthread_cond_wait(&r->cv, &r->mu);
        const int stop = s->bad || (r->fed && n >= r->nq);
        pthread_mutex_unlock(&r->mu);
        if (stop) break;
        const double t0 = now();
        const int64_t w = q->w, nx = s->ng[2], ny = s->ng[1];
        if (w / nx != row) {
            row = w / nx;
            retire(r, s->iz0 + row / ny, row % ny);
            if (row / ny != r->stage) {
                r->stage = row / ny;
                struct rusage ru;
                getrusage(RUSAGE_SELF, &ru);
                printf("mega sheetink: crop layer %lld of %lld, chunk layers finished to z %lld, %lld crops run, %lld sheets, sums %.1f GB, %lld tiles held, rss peak %.1f GB\n", (long long)r->stage + 1,
                       (long long)(s->iz1 - s->iz0), (long long)mn(r->ldone * C, s->z1), (long long)r->ncrop[CK_RUN], (long long)r->nsheet, (double)r->nblk * S3N * 8 / 1e9, (long long)r->ntkeep,
                       (double)ru.ru_maxrss / 1e6);
                fflush(stdout);
            }
            if (s->http) pthread_mutex_lock(&s->mu), s->crow = mx(s->crow, row), pthread_cond_broadcast(&s->fcv), pthread_mutex_unlock(&s->mu);
        }
        put(r, q);
        if (r->keep && q->n && keep_sheets(r, q)) s->bad = 1;
        r->stat[w] = (uint8_t)q->why, r->ncrop[q->why]++;
        if (q->why == CK_RUN)   /* (its chunks count as looked at) */
            for (int64_t z = mx(q->o[0], s->z0) / C; z * C < mn(q->o[0] + s->T, s->z1); z++)
                for (int64_t y = q->o[1] / C; y * C < q->o[1] + s->T; y++)
                    for (int64_t x = q->o[2] / C; x * C < q->o[2] + s->T; x++) {
                        uint8_t *c = &r->cvc[((z - s->z0 / C) * s->nc[1] + y) * s->nc[2] + x];
                        if (!*c) *c = 1;
                    }
        sheets_free(q->s, q->n), q->s = nullptr;
        free(q->x), free(q->y), free(q->has), free(q->u3), q->x = q->y = nullptr, q->has = q->u3 = nullptr;
        r->tblend += now() - t0;
        pthread_mutex_lock(&r->mu);
        q->st = FREE;
        pthread_cond_broadcast(&r->cv);
        pthread_mutex_unlock(&r->mu);
        if (s->bad) { fail(r); break; }
    }
    if (!s->bad) retire(r, s->iz1, 0);
    return nullptr;
}
static int64_t say_crops(void *arg, char *b, size_t n)
{
    run *r = arg;
    pthread_mutex_lock(&r->mu);
    int64_t c = 0;
    for (int i = 0; i < 7; i++) c += r->ncrop[i];
    const int64_t v = c + r->ntile + r->nsheet + r->chunks;
    snprintf(b, n, "%lld crops done (%lld run, %lld empty), %lld tiles, %lld sheets, %lld chunks written", (long long)c, (long long)r->ncrop[CK_RUN], (long long)r->ncrop[CK_EMPTY],
             (long long)r->ntile, (long long)r->nsheet, (long long)r->chunks);
    pthread_mutex_unlock(&r->mu);
    return v;
}
static int pass(run *r, int64_t c0, int64_t c1)   /* the unfinished chunk layers [c0, c1) */
{
    strm *s = &r->s;
    s->z0 = c0 * C, s->z1 = mn(c1 * C, s->sh[0]), s->iz0 = 0, s->iz1 = s->ng[0];
    while (s->iz0 < s->iz1 && s->pos[0][s->iz0] + s->T <= s->z0) s->iz0++;
    while (s->iz1 > s->iz0 && s->pos[0][s->iz1 - 1] >= s->z1) s->iz1--;
    const int64_t nl = s->iz1 - s->iz0, NW = nl * s->ng[1] * s->ng[2], NC = (c1 - c0) * s->nc[1] * s->nc[2];
    int64_t (*wl)[3] = xm(sizeof *wl * (size_t)NW), w = 0;
    for (int64_t z = 0; z < nl; z++)
        for (int64_t y = 0; y < s->ng[1]; y++)
            for (int64_t x = 0; x < s->ng[2]; x++) wl[w][0] = s->pos[0][s->iz0 + z], wl[w][1] = s->pos[1][y], wl[w++][2] = s->pos[2][x];
    s->wl = (const int64_t(*)[3])wl;
    r->stat = calloc((size_t)NW + 1, 1), r->tab = calloc((size_t)((s->z1 - s->z0 + SZ - 1) / SZ), sizeof *r->tab);
    r->front = xm(sizeof *r->front * (size_t)r->by);
    for (int64_t i = 0; i < r->by; i++) r->front[i] = s->z0 / SZ;
    r->stg = calloc((size_t)NC, sizeof *r->stg), r->cvc = calloc((size_t)NC, 1);
    r->hash = calloc(NHASH, sizeof *r->hash);
    r->nq = r->qhead = 0, r->fed = 0, r->ldone = c0, r->wdone = s->iz0, r->stage = -1;
    s->use = r->want + s->iz0 * s->ng[1] * s->ng[2];
    s->frow = 0, s->crow = 0, s->fquit = 0, s->fnext = 0, s->ftake = 0, s->ttook = 0, s->asked = 0;
    if (s->http) {
        http_forget(s);
        s->fdone = calloc((size_t)(nl * s->ng[1]) + 1, 1);
        for (int t = 0; t < FT; t++) {
            fjob *j = xm(sizeof *j);
            *j = (fjob){s, t};
            if (pthread_create(&s->fth[t], nullptr, fetch_main, j)) return -1;
        }
    }
    int64_t want = 0;
    for (int64_t i = 0; i < NW; i++) want += r->want[s->iz0 * s->ng[1] * s->ng[2] + i];
    printf("mega sheetink: z %lld .. %lld: %lld crops of %lld in %lld layers\n", (long long)s->z0, (long long)s->z1, (long long)want, (long long)s->T, (long long)nl);
    fflush(stdout);
    if (layers_start(s, r->cvc)) return -1;
    pthread_t th[MAXW + 3], hp[MAXH];
    int n = 0;
    r->pquit = 0;
    for (int i = 0; i < r->nh; i++)
        if (pthread_create(&hp[i], nullptr, helper, r)) return -1;
    if (pthread_create(&th[n++], nullptr, feeder, r) || pthread_create(&th[n++], nullptr, tileout, r) || pthread_create(&th[n++], nullptr, blender, r)) return -1;
    for (int i = 0; i < r->nw; i++)
        if (pthread_create(&th[n++], nullptr, sheeter, r)) return -1;
    beat bt;
    beat_start(&bt, s, "mega sheetink", say_crops, r);
    gpu(r);
    for (int i = 0; i < n; i++) pthread_join(th[i], nullptr);
    pthread_mutex_lock(&r->pm), r->pquit = 1, pthread_cond_broadcast(&r->pcv), pthread_mutex_unlock(&r->pm);
    for (int i = 0; i < r->nh; i++) pthread_join(hp[i], nullptr);
    layers_end(s);
    beat_stop(&bt);
    if (s->http) {
        pthread_mutex_lock(&s->mu), s->fquit = 1, pthread_cond_broadcast(&s->fcv), pthread_mutex_unlock(&s->mu);
        for (int t = 0; t < FT; t++) pthread_join(s->fth[t], nullptr);
        free(s->fdone);
    }
    if (s->bad) return -1;   /* (the process ends) */
    if (r->ntkeep) fprintf(stderr, "mega sheetink: BUG: %lld tiles still held\n", (long long)r->ntkeep);
    free(wl), free(r->stat), free(r->tab), free(r->front), free(r->stg), free(r->cvc), free(r->hash);
    return 0;
}

/* how a WSM file's tiles are to be standardised: its own training setting (WSM v3's holds ct_norm "zscore_nonzero", kept by tools/wsmextract.py), else
   WSM v2's, as villa's first inference script had it (its training's z-score kept less ink: .383 of the labels on PHerc0358 against .396) */
static int wsm_in_of(const char *path)
{
    static const char K[] = "zscore_nonzero";
    enum { KN = sizeof K - 1 };
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    const size_t in = ZSTD_DStreamInSize(), out = ZSTD_DStreamOutSize();
    char *a = xm(in), *b = xm(out + KN);
    ZSTD_DStream *d = ZSTD_createDStream();
    ZSTD_initDStream(d);
    size_t keep = 0, n;
    int r = WSM_VILLA;
    while (r == WSM_VILLA && (n = fread(a, 1, in, f)) > 0)
        for (ZSTD_inBuffer i = {a, n, 0}; r == WSM_VILLA && i.pos < i.size;) {
            ZSTD_outBuffer o = {b + keep, out, 0};
            if (ZSTD_isError(ZSTD_decompressStream(d, &o, &i))) { r = -1; break; }
            const size_t m = keep + o.pos;
            if (memmem(b, m, K, KN)) r = WSM_NONZERO;
            keep = m < KN - 1 ? m : KN - 1;
            memmove(b, b + m - keep, keep);
        }
    ZSTD_freeDStream(d), fclose(f), free(a), free(b);
    return r;
}
static int same_or_put(const char *path, const char *b)
{
    char *o = calloc(1 << 20, 1);
    FILE *f = fopen(path, "r");
    int e = 0;
    if (f) {
        fread(o, 1, (1 << 20) - 1, f), fclose(f);
        if (strcmp(o, b)) e = 1, fprintf(stderr, "mega sheetink: %s is another run's: its checkpoints, input, crops or settings differ\n", path);
    } else e = put_file(path, b, strlen(b)) != 0;
    free(o);
    return e;
}
static int config(run *r, const char *zarr, const char *lattice, int64_t step, const char *list)
{
    strm *s = &r->s;
    char sw[65] = "fake", sr[65] = "fake", sl[65] = "", sp[65] = "", ps[400] = "", p[1300], *b = xm(1 << 20), sa[3][65] = {"fake", "fake", "fake"}, av[600] = "";
    if (!r->fake && (sha256(r->wsm, sw) || sha256(r->rdr, sr))) return fprintf(stderr, "mega sheetink: a checkpoint cannot be read\n"), 1;
    const char *pf = getenv("NWC_PREC_SET"), *pn = pf ? strrchr(pf, '/') : nullptr;
    if (pf && *pf && !r->fake && sha256(pf, sp)) return fprintf(stderr, "mega sheetink: %s cannot be read\n", pf), 1;
    if (pf && *pf) snprintf(ps, sizeof ps, "%s sha256 %s", pn ? pn + 1 : pf, sp);   /* (by its bytes: a run may go on in another checkout) */
    if (list && sha256(list, sl)) return fprintf(stderr, "mega sheetink: %s cannot be read\n", list), 1;
    if (r->avg[0]) {
        if ((!r->fake && (sha256(r->avg[0], sa[0]) || sha256(r->avg[1], sa[1]))) || sha256(r->avg[2], sa[2])) return fprintf(stderr, "mega sheetink: a reader of --average cannot be read\n"), 1;
        snprintf(av, sizeof av, "  \"average\": \"the mean of the ranks of three readers: reader, reader-v3 (16 bits), studio@softloss-20261023 (16 bits)\",\n  \"average_sha256\": [\"%s\", \"%s\"],\n  \"ranks_sha256\": \"%s\",\n", sa[0], sa[1], sa[2]);
    }
    size_t u = (size_t)snprintf(b, 1 << 20,
        "{\n  \"format\": \"ink.zarr\",\n  \"value\": \"0 not predicted; v = 1..255: %s (v - 1) / 254, a weighted mean over crops, not rescaled\",\n%s"
        "  \"wsm_sha256\": \"%s\",\n  \"reader\": \"ink_9um@reader-v4\",\n  \"reader_sha256\": \"%s\",\n  \"zarr\": \"%s\",\n  \"origin\": [0, 0, 0],\n  \"shape\": [%lld, %lld, %lld],\n"
        "  \"crop\": %lld,\n  \"lattice\": \"%s\",\n  \"step\": %lld,\n  \"crops_only\": \"%s\",\n  \"wsm_tile\": %d,\n  \"wsm_tiles_a_crop\": %d,\n  \"wsm_input\": \"%s\",\n  \"reader_tile\": %lld,\n  \"reader_batch\": %d,\n  \"reader_layers\": \"%s\",\n"
        "  \"min_area\": %d,\n  \"band_join_normal_cross\": [%d, %d, %d],\n  \"fold\": %g,\n  \"split\": %d,\n  \"turn_to_fibres\": %d,\n  \"turn_from\": [%g, %g],\n  \"turned_tile\": %lld,\n  \"search\": %d,\n  \"ink_out_in\": [%g, %g],\n  \"ink_half_way\": %s,\n  \"codec\": \"zstd\",\n  \"prec\": \"%s\",\n  \"prec_set\": \"%s\",\n  \"umbilicus\": [",
        r->avg[0] ? "the mean of three readers' ranks, no probability," : "the reader's probability", av, sw, sr, zarr, (long long)s->sh[0], (long long)s->sh[1], (long long)s->sh[2], (long long)s->T, lattice, (long long)step, sl, WS, s->T == WS ? 1 : r->c.tiles, (const char *[]){"zscore", "villa", "nonzero"}[r->wsmin], (long long)r->RT, r->batch, r->dir == INK_REVERSE ? "from the outer side in" : "flipped (a control)", r->c.minarea, r->c.join, r->c.norm,
        r->c.cross, r->c.fold, r->c.split, r->turn, r->tdeg, r->tstr, (long long)r->RTT, r->c.search, r->out, r->in, r->cap ? "true" : "false", getenv("NWC_PREC") ? getenv("NWC_PREC") : "", ps);
    for (int i = 0; i < r->numb && u < (1 << 20) - 200; i++) u += (size_t)snprintf(b + u, (1 << 20) - u, "%s[%g, %g, %g]", i ? ", " : "", r->umb[i][0], r->umb[i][1], r->umb[i][2]);
    for (int k = 0; k < 3; k++) {
        u += (size_t)snprintf(b + u, (1 << 20) - u, "],\n  \"grid_%c\": [", "zyx"[k]);
        for (int64_t i = 0; i < s->ng[k] && u < (1 << 20) - 200; i++) u += (size_t)snprintf(b + u, (1 << 20) - u, "%s%lld", i ? ", " : "", (long long)s->pos[k][i]);
    }
    snprintf(b + u, (1 << 20) - u, "],\n  \"crops.u8\": \"[grid_z][grid_y][grid_x]: 0 not run, 1 run, 2 empty, 3 no phase field, 4 no band, 5 folded, 6 not asked for\",\n"
             "  \"coverage.u8\": \"[z][y][x] chunks of 128: 0 no crop that ran, 1 looked at, nothing predicted (not written), 2 written\",\n  \"layers.u8\": \"[z] chunk layers: 1 finished\"\n}\n");
    snprintf(p, sizeof p, "%s/sheetink.json", s->dir);
    int e = same_or_put(p, b);
    snprintf(p, sizeof p, "%s/ink.zarr", s->dir), mkdir(p, 0777);
    snprintf(p, sizeof p, "%s/ink.zarr/.zarray", s->dir);
    snprintf(b, 1 << 20, "{\"zarr_format\": 2, \"shape\": [%lld, %lld, %lld], \"chunks\": [128, 128, 128], \"dtype\": \"|u1\", \"compressor\": {\"id\": \"zstd\", \"level\": 3}, "
             "\"fill_value\": 0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \"/\"}\n", (long long)s->sh[0], (long long)s->sh[1], (long long)s->sh[2]);
    e = e || same_or_put(p, b);
    free(b);
    return e;
}
static int umb_cmp(const void *a, const void *b) { const double d = *(const double *)a - *(const double *)b; return (d > 0) - (d < 0); }
/* "Y,X", or a file: "z y x" lines, or json whose "control_points" are [z, y, x] or {"z": , "y": , "x": } (in any order; linear between, flat
   beyond). The points are in the input's voxels */
static int umb_open(run *r, const char *a)
{
    double v[3];
    r->umb = xm(sizeof *r->umb * 100000);
    if (sscanf(a, "%lf,%lf", &v[1], &v[2]) == 2) return r->umb[0][0] = 0, r->umb[0][1] = v[1], r->umb[0][2] = v[2], r->numb = 1, 0;
    FILE *f = fopen(a, "r");
    if (!f) return 1;
    char *t = calloc(1 << 24, 1), *q;
    const size_t n = fread(t, 1, (1 << 24) - 1, f);
    fclose(f);
    if ((q = strstr(t, "\"control_points\""))) {
        if ((q = strchr(q, '['))) q++;
        for (int have = 0; q && *q && r->numb < 100000;) {
            if (*q == ']') break;
            if (*q != '[' && *q != '{') { q++; continue; }
            const char close = *q == '[' ? ']' : '}';
            int k = 0;
            for (q++, have = 0; *q && *q != close;) {
                char *e;
                if (*q == '"') {
                    k = q[1] == 'z' ? 0 : q[1] == 'y' ? 1 : q[1] == 'x' ? 2 : 3;
                    if (q[2] != '"') k = 3;
                    if (!(q = strchr(q + 1, '"'))) break;
                    q++;
                    continue;
                }
                const double d = strtod(q, &e);
                if (e == q) { q++; continue; }
                if (k < 3) v[k] = d, have |= 1 << k;
                q = e, k = close == ']' ? k + 1 : 3;
            }
            if (have != 7 || !q) return free(t), 1;
            memcpy(r->umb[r->numb++], v, sizeof v);
        }
    } else
        for (q = strtok(t, "\n"); q && r->numb < 100000; q = strtok(nullptr, "\n"))
            if (sscanf(q, "%lf %lf %lf", &v[0], &v[1], &v[2]) == 3) memcpy(r->umb[r->numb++], v, sizeof v);
    free(t);
    qsort(r->umb, (size_t)r->numb, sizeof *r->umb, umb_cmp);
    for (int i = 1; i < r->numb; i++)
        if (r->umb[i][0] <= r->umb[i - 1][0]) return 1;
    return !r->numb || !n;
}
/* a file's points against the scan: refused outside it (another scan's or level's voxels); what a hand slips on is said */
static int umb_check(const run *r)
{
    const int64_t *sh = r->s.sh;
    double gap = 0, far = 0, gz = 0, fz = 0;
    for (int i = 0; i < r->numb; i++) {
        const double *a = r->umb[i];
        for (int k = 0; k < 3; k++)
            if (a[k] < 0 || a[k] >= (double)sh[k]) return fprintf(stderr, "mega sheetink: --umb: the point z %g y %g x %g is outside the scan (%lld %lld %lld): another level's or scan's voxels?\n", a[0], a[1], a[2], (long long)sh[0], (long long)sh[1], (long long)sh[2]), 1;
        if (!i) continue;
        const double *b = r->umb[i - 1], d = hypot(a[1] - b[1], a[2] - b[2]);
        if (a[0] - b[0] > gap) gap = a[0] - b[0], gz = b[0];
        if (d > far) far = d, fz = b[0];
        const double *c = r->umb[i + 1 < r->numb ? i + 1 : i], e = hypot(a[1] - c[1], a[2] - c[2]);
        if (d > 1000 && e > 1000 && hypot(c[1] - b[1], c[2] - b[2]) < d / 4) fprintf(stderr, "mega sheetink: --umb: warning: the point at z %g stands %.0f voxels off both its neighbours: a slip?\n", a[0], fmin(d, e));
    }
    printf("mega sheetink: umbilicus: %d points, z %g .. %g of %lld (flat beyond), the widest gap %g from z %g, the largest step across %.0f from z %g\n", r->numb, r->umb[0][0], r->umb[r->numb - 1][0], (long long)sh[0], gap, gz, far, fz);
    return 0;
}
int cmd_sheetink(int argc, char **argv)
{
    static run r;
    strm *s = &r.s;
    const char *cache = nullptr, *source = nullptr, *lattice = "cubic", *list = nullptr, *umb = nullptr;
    int64_t Z0 = 0, Z1 = INT64_MAX, si = 0, sn = 1, step = 192;
    int force = 0;
    r.c = SHEETS_DEFAULT, r.dir = INK_REVERSE, r.batch = 1, r.nw = 4, r.out = 4, r.in = 4, r.cap = 1, r.wsmin = -1, r.turn = 1, r.tdeg = 30, r.tstr = .05;
    for (int i = 6; i < argc; i++) {
        const int m = i + 1 < argc;
        if (!strcmp(argv[i], "--z") && i + 2 < argc) Z0 = atoll(argv[i + 1]), Z1 = atoll(argv[i + 2]), i += 2;
        else if (!strcmp(argv[i], "--slab") && m && sscanf(argv[i + 1], "%ld/%ld", &si, &sn) == 2) i++;
        else if (!strcmp(argv[i], "--umb") && m) umb = argv[++i];
        else if (!strcmp(argv[i], "--crop") && m) r.c.C = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--step") && m) step = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--lattice") && m) lattice = argv[++i];
        else if (!strcmp(argv[i], "--only") && m) list = argv[++i];
        else if (!strcmp(argv[i], "--cap") && m) r.cap = atoi(argv[++i]) != 0;
        else if (!strcmp(argv[i], "--turn") && m) r.turn = atoi(argv[++i]) != 0;
        else if (!strcmp(argv[i], "--turn-from") && m && sscanf(argv[i + 1], "%lf,%lf", &r.tdeg, &r.tstr) == 2) i++;
        else if (!strcmp(argv[i], "--sheets") && m) r.keep = atoi(argv[++i]) != 0;
        else if (!strcmp(argv[i], "--average") && i + 3 < argc) r.avg[0] = argv[i + 1], r.avg[1] = argv[i + 2], r.avg[2] = argv[i + 3], i += 3;
        else if (!strcmp(argv[i], "--split") && m) r.c.split = atoi(argv[++i]) != 0;
        else if (!strcmp(argv[i], "--wsm-in") && m) {
            const char *w = argv[++i];
            r.wsmin = !strcmp(w, "zscore") ? WSM_ZSCORE : !strcmp(w, "villa") ? WSM_VILLA : !strcmp(w, "nonzero") ? WSM_NONZERO : -1;
            if (r.wsmin < 0) return fprintf(stderr, "mega sheetink: --wsm-in zscore, villa or nonzero\n"), 2;
        } else if (!strcmp(argv[i], "--tiles") && m) r.c.tiles = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--minarea") && m) r.c.minarea = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fold") && m) r.c.fold = atof(argv[++i]);
        else if (!strcmp(argv[i], "--search") && m) r.c.search = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--band") && m && sscanf(argv[i + 1], "%d,%d,%d", &r.c.join, &r.c.norm, &r.c.cross) == 3) i++;
        else if (!strcmp(argv[i], "--ink") && m && sscanf(argv[i + 1], "%lf,%lf", &r.out, &r.in) == 2) i++;
        else if (!strcmp(argv[i], "--batch") && m) r.batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--flip")) r.dir = r.dir == INK_REVERSE ? INK_FORWARD : INK_REVERSE;
        else if (!strcmp(argv[i], "--rtile") && m) r.RT = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--jobs") && m) r.nw = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cache") && m) cache = argv[++i];
        else if (!strcmp(argv[i], "--source") && m) source = argv[++i];
        else if (!strcmp(argv[i], "--allow-mismatch")) force = 1;
        else return fprintf(stderr, "mega sheetink: unknown %s\n", argv[i]), 2;
    }
    const int even = !strcmp(lattice, "even"), body = !strcmp(lattice, "body");
    if (argc < 6 || !umb || (!even && !body && strcmp(lattice, "cubic")))
        return fprintf(stderr, "usage: mega sheetink WSM.pt.zst READER.pth ZARR|URL OUTDIR --umb Y,X|FILE [--z Z0 Z1] [--slab I/N] [--crop 288] [--step 192] [--lattice cubic|even|body] [--only FILE]\n"
                               "       [--ink OUT,IN] [--cap 0|1] [--tiles 8|4] [--wsm-in villa|zscore|nonzero] [--minarea N] [--band J,N,C] [--fold F] [--split 1|0] [--sheets 0|1] [--turn 1|0] [--turn-from DEG,STRENGTH] [--search V] [--batch B] [--rtile T] [--jobs N] [--cache DIR] [--source URL] [--average V3.pth STUDIO.safetensors RANKS] [--allow-mismatch] [--flip]\n"
                               "  the crops' corners on multiples of --step: all of them; even: those whose three multiples sum to an even number; body: all even or all odd\n"
                               "  --umb FILE: \"z y x\" lines or json with \"control_points\", linear in z. --flip: the reader is shown each sheet's layers the other way round (a control: ink should go)\n"
                               "  --wsm-in: how WSM's tiles are standardised; else as the checkpoint says (v3: over its nonzero voxels; v2: villa)\n"
                               "  --split 1 (default): a folded crop's sheets are found over up to four planes; 0: the crop is dropped. 1 covers more papyrus (PHerc0211: 93 to 97%%)\n"
                               "    and changes unfolded crops not at all. Ink read in folds is not validated, and about 1 folded plane in 7 may be read from the wrong side\n"
                               "  --sheets 1: the crops' sheets and their ink, read in both layer orders, kept in OUTDIR/sheets (one unbroken run; the second order is a control)\n"
                               "  --average: the mean of the ranks of three readers (READER, reader-v3, Studio) in the reader's place; RANKS: the readers' rank tables\n"
                               "    (data/three-ranks.txt). What is written is then no probability. About 22 s more a crop (RTX 5060 Ti)\n"
                               "  --turn 1 (default): the reader sees a crop's sheets turned to the papyrus's fibres (it reads letters turned some 45 degrees badly) where these stand\n"
                               "    --turn-from DEG,STRENGTH (30,.05) or more off the tile's axes; 0: never\n"
                               "  --rtile: the reader's tile, the crop's square with its mirror image round it (the crop rounded up to 32)\n"), 2;
    s->T = r.c.C, r.RT = r.RT ? r.RT : (r.c.C + 31) / 32 * 32;
    if (r.turn && r.RT % 32 == 0) r.RTT = mx(r.RT + 32, mn(384, r.c.C * 3 / 64 * 32));   /* (a side of its own: which reader a crop goes to hangs on it) */
    if ((r.c.tiles != 8 && r.c.tiles != 4) || r.c.C < WS || r.c.C > 2 * WS || r.c.C % 8 || step < 8 || sn < 1 || si < 0 || si >= sn || r.batch < 1 || r.nw < 1 || r.nw > MAXW || r.c.search < 1 || r.c.search > 12 || r.RT % 32 || r.RT < r.c.C || r.RT > 3 * r.c.C / 2 || r.out + r.in < 0 || r.out + r.in > 32)
        return fprintf(stderr, "mega sheetink: --crop 192 to 384 and a multiple of 8, --jobs 1 to %d, --search 1 to 12, or another option out of range\n", MAXW), 2;
    r.wsm = argv[2], r.rdr = argv[3];
    const char *zarr = argv[4], *in = zarr, *de = getenv("MCUDA_DRY");
    r.fake = getenv("MEGA_INFER_FAKE") != nullptr;
    if (umb_open(&r, umb)) return fprintf(stderr, "mega sheetink: --umb: Y,X or a file of points, each at its own z\n"), 2;
    snprintf(s->dir, sizeof s->dir, "%s", argv[5]);
    if (mkdir(s->dir, 0777) && errno != EEXIST) return fprintf(stderr, "mega sheetink: cannot make %s: %s\n", s->dir, strerror(errno)), 1;
    pthread_mutex_init(&s->mu, nullptr), pthread_cond_init(&s->fcv, nullptr), pthread_mutex_init(&r.mu, nullptr), pthread_cond_init(&r.cv, nullptr);
    if (!strncmp(zarr, "http://", 7) || !strncmp(zarr, "https://", 8)) {
        if (cache) snprintf(s->cache, sizeof s->cache, "%s", cache);
        else snprintf(s->cache, sizeof s->cache, "%s/ct-cache-%lld-%lld", s->dir, (long long)si, (long long)sn);
        if (http_open(s, zarr)) return 1;
        in = s->cache;
    }
    if (r.wsmin < 0 && (r.wsmin = r.fake ? WSM_VILLA : wsm_in_of(r.wsm)) < 0) return fprintf(stderr, "mega sheetink: %s cannot be read\n", r.wsm), 1;
    if (!(r.a = nt_arr_open(in))) return fprintf(stderr, "mega sheetink: %s: %s\n", in, nt_data_error()), 1;
    if (!getenv("NT_ZARR_CACHE_MB")) nt_arr_cache(r.a, 3LL << 30);
    nt_arr_shape(r.a, s->sh);
    double yx[2];
    if (sscanf(umb, "%lf,%lf", &yx[0], &yx[1]) != 2 && umb_check(&r)) return 1;
    for (int i = 0; i < r.numb; i++)   /* (one Y,X as well) */
        if (!(r.umb[i][1] >= 0 && r.umb[i][1] < (double)s->sh[1] && r.umb[i][2] >= 0 && r.umb[i][2] < (double)s->sh[2]))
            return fprintf(stderr, "mega sheetink: --umb: y %g x %g is outside the scan (%lld %lld): another level's or scan's voxels?\n", r.umb[i][1], r.umb[i][2], (long long)s->sh[1], (long long)s->sh[2]), 1;
    if (s->http) {
        nt_arr_chunks(r.a, s->cch);
        for (int k = 0; k < 3; k++) s->cnc[k] = (s->sh[k] + s->cch[k] - 1) / s->cch[k];
        s->st = calloc((size_t)(s->cnc[0] * s->cnc[1]), (size_t)s->cnc[2]), s->gone = calloc((size_t)s->cnc[0], (size_t)s->cnc[1]);
    }
    for (int k = 0; k < 3; k++) {
        const int64_t n = s->sh[k];
        if (n < s->T) return fprintf(stderr, "mega sheetink: the array's axis %d (%lld) under the crop %lld\n", k, (long long)n, (long long)s->T), 1;
        s->pos[k] = xm(sizeof(int64_t) * (size_t)(n / step + 2));
        for (int64_t p = 0; p <= n - s->T; p += step) s->pos[k][s->ng[k]++] = p;
        if (s->pos[k][s->ng[k] - 1] != n - s->T) s->pos[k][s->ng[k]++] = n - s->T;
        s->nc[k] = (n + C - 1) / C;
    }
    r.by = (s->sh[1] + SY - 1) / SY, r.bx = (s->sh[2] + SY - 1) / SY;
    const int64_t NG = s->ng[0] * s->ng[1] * s->ng[2];
    r.want = calloc((size_t)NG, 1);
    if (list) {
        FILE *f = fopen(list, "r");
        long long a, b, c;
        char ln[512];
        int64_t miss = 0, n = 0;
        while (f && fgets(ln, sizeof ln, f))
            if (sscanf(ln, "%lld %lld %lld", &a, &b, &c) == 3) {
                const int64_t g[3] = {at(s->pos[0], s->ng[0], a), at(s->pos[1], s->ng[1], b), at(s->pos[2], s->ng[2], c)};
                if (g[0] < 0 || g[1] < 0 || g[2] < 0) miss++;
                else r.want[(g[0] * s->ng[1] + g[1]) * s->ng[2] + g[2]] = 1, n++;
            }
        if (f) fclose(f);
        if (!n || miss) return fprintf(stderr, "mega sheetink: --only %s: %lld crops on the grid of --step %lld, %lld not\n", list, (long long)n, (long long)step, (long long)miss), 1;
    } else
        for (int64_t i = 0; i < NG; i++) {
            const int64_t z = i / (s->ng[1] * s->ng[2]), y = i / s->ng[2] % s->ng[1], x = i % s->ng[2];
            r.want[i] = even ? (z + y + x) % 2 == 0 : body ? z % 2 == y % 2 && y % 2 == x % 2 : 1;
        }
    r.hann = xm(sizeof(float) * (size_t)(s->T * s->T));
    for (int64_t i = 0; i < s->T * s->T; i++) {
        const double k = 2 * M_PI / (double)s->T;
        r.hann[i] = (float)fmax((.5 - .5 * cos(k * ((double)(i / s->T) + .5))) * (.5 - .5 * cos(k * ((double)(i % s->T) + .5))), 1e-3);
    }
    Z0 = mx(Z0, 0), Z1 = mn(Z1, s->sh[0]);
    if (Z0 >= Z1) return fprintf(stderr, "mega sheetink: empty z-range\n"), 2;
    const int64_t ca = Z0 / C, cb = (Z1 + C - 1) / C, c0 = ca + (cb - ca) * si / sn, c1 = ca + (cb - ca) * (si + 1) / sn;
    if (c0 >= c1) return fprintf(stderr, "mega sheetink: slab %lld/%lld is empty\n", (long long)si, (long long)sn), 2;
    if (!s->http && list) fprintf(stderr, "mega sheetink: --only: %s is not checked for missing chunks%s: one that is missing reads as no papyrus\n", zarr, source ? " (--source is not used)" : "");
    if (!s->http && !list && check_copy(r.a, zarr, source, s->sh, mx(0, c0 * C - s->T), mn(s->sh[0], c1 * C + s->T), force)) return 1;
    /* the nets: WSM's first step makes and loads its parameters, then the reader's are added */
    r.nh = (int)mn(r.nw / 3, MAXH), pthread_mutex_init(&r.pm, nullptr), pthread_mutex_init(&r.fm, nullptr), pthread_cond_init(&r.pcv, nullptr), pthread_cond_init(&r.pdone, nullptr);
    r.nc = r.nw + 4, r.q = calloc((size_t)r.nc, sizeof *r.q);
    for (int i = 0; i < r.nc; i++) r.q[i].ct = xm((size_t)(s->T * s->T * s->T));
    if (r.avg[0]) {
        if (ranks_open(&r)) return 1;
        r.sx = xm(sizeof(float) * (size_t)(SCH * SV)), r.sy = xm(sizeof(float) * SCH * SW * SW);
    }
    if (!r.fake) {
        /* as mega wsm's; auto without a set runs the reader as NWC_PREC=f32 NWC_GEMM=bf16 does */
        setenv("NWC_PREC", "auto", 0), setenv("MEGA_UPCM", "1", 0), setenv("NWC_QCAT_WIDE", "1", 0), setenv("NWC_STORE_BF16", "40", 0), setenv("MEGA_BASE", "wsm2", 1);
        mega_set_base(r.wsm);
    }
    for (int i = 0; i < NTB; i++) {
        tbuf *b = &r.tb[i];
        b->x = nt_host_alloc(4 * WS3), b->fg = nt_host_alloc(4 * WS3), b->bp = xm(4 * WH3), b->p96 = xm(4 * WH3), b->d96 = xm(4 * WH3);
    }
    if (!r.fake) {
        tbuf *b = &r.tb[0];
        for (int64_t i = 0; i < WS3; i++) b->x[i] = (float)(i % 7) * .01f - .03f, b->fg[i] = 1;
        const double t0 = now();
        if (wsm_tile_run(r.wsm, WS, b->x, b->fg, b->bp, b->p96, b->d96, nullptr, b->cs)) return 1;
        static ink_profile p;
        p = *ink_profile_find("ink_9um@reader-v4"), p.tile = (int)r.RT, p.stride = p.tile / 2;
        if (!(r.m = ink_model_open(&p, r.rdr, r.batch))) return 1;
        float *x = calloc((size_t)(r.batch * SHEET_LAYERS * r.RT * r.RT), sizeof *x), *y = xm(sizeof *y * (size_t)(r.batch * r.RT * r.RT));
        ink_run_tiles(r.m, x, r.batch, y);
        free(x), free(y);
        if (r.turn) {
            static ink_profile pt;
            pt = p, pt.tile = (int)r.RTT, pt.stride = pt.tile / 2;
            if (!(r.mt = ink_model_open(&pt, r.rdr, r.batch))) return 1;
            x = calloc((size_t)(r.batch * SHEET_LAYERS * r.RTT * r.RTT), sizeof *x), y = xm(sizeof *y * (size_t)(r.batch * r.RTT * r.RTT));
            ink_run_tiles(r.mt, x, r.batch, y);
            free(x), free(y);
        }
        if (r.avg[0]) {   /* reader-v3 in 16 bits but for the attention's weights, Studio by nwc's rules alone: as they were scored */
            char *ps = xm(1200);
            const char *e8 = getenv("NWC_PREC_SET"), *sl = e8 ? strrchr(e8, '/') : nullptr;
            snprintf(ps, 1200, "%.*sprec-sheetink.set", sl ? (int)(sl - e8 + 1) : 0, sl ? e8 : "");
            if (!sl || access(ps, R_OK)) return fprintf(stderr, "mega sheetink: --average: prec-sheetink.set is not beside NWC_PREC_SET (run sheetink.sh)\n"), 1;
            static ink_profile p3, pt3, pw;
            p3 = *ink_profile_find("ink_9um@reader-v4"), p3.tile = (int)r.RT, p3.stride = p3.tile / 2;
            pt3 = p3, pt3.tile = (int)(r.turn ? r.RTT : r.RT), pt3.stride = pt3.tile / 2, pw = *ink_profile_find("studio@softloss-20261023");
            if (!(r.m3 = ink_model_open(&p3, r.avg[0], r.batch)) || (r.turn && !(r.mt3 = ink_model_open(&pt3, r.avg[0], r.batch))) || !(r.ms = ink_model_open(&pw, r.avg[1], SBATCH))) return 1;
            ink_model_prec(r.m3, ps), ink_model_prec(r.ms, "");
            if (r.mt3) ink_model_prec(r.mt3, ps);
            struct { ink_model *m; int64_t in, out; int b; } a[] = {{r.m3, SHEET_LAYERS * r.RT * r.RT, r.RT * r.RT, r.batch}, {r.mt3, SHEET_LAYERS * r.RTT * r.RTT, r.RTT * r.RTT, r.batch}, {r.ms, SV, SW * SW, SBATCH}};
            for (int i = 0; i < 3; i++) {
                if (!a[i].m) continue;
                x = calloc((size_t)(a[i].b * a[i].in), sizeof *x), y = xm(sizeof *y * (size_t)(a[i].b * a[i].out));
                ink_run_tiles(a[i].m, x, a[i].b, y);
                free(x), free(y);
            }
        }
        printf("mega sheetink: the nets loaded and compiled in %.1f s\n", now() - t0);
        if (de && !strcmp(de, "1")) return fprintf(stderr, "mega sheetink: MCUDA_DRY: kernels compiled, nothing written\n"), 0;
    } else fprintf(stderr, "mega sheetink: MEGA_INFER_FAKE: no net is run, the output is a test pattern\n");
    if (config(&r, zarr, lattice, step, list)) return 1;
    if ((s->fcov = open_map(s, "coverage.u8", s->nc[0] * s->nc[1] * s->nc[2])) < 0 || (s->fwin = open_map(s, "crops.u8", NG)) < 0 || (s->flay = open_map(s, "layers.u8", s->nc[0])) < 0) return 1;
    uint8_t *ld = calloc((size_t)s->nc[0], 1);
    if (pread(s->flay, ld, (size_t)s->nc[0], 0) != s->nc[0]) return 1;
    int64_t was = 0;
    for (int64_t c = c0; c < c1; c++) was += ld[c];
    if (r.keep) {
        char kd[1300], kp[1400];
        if (was || r.dir != INK_REVERSE) return fprintf(stderr, "mega sheetink: --sheets 1 needs a fresh OUTDIR and no --flip\n"), 1;
        snprintf(kd, sizeof kd, "%s/sheets", s->dir), mkdir(kd, 0777), snprintf(kp, sizeof kp, "%s/geo", kd), mkdir(kp, 0777);
        snprintf(kp, sizeof kp, "%s/index.tsv", kd), r.kix = fopen(kp, "w"), snprintf(kp, sizeof kp, "%s/ink-r.u8", kd), r.kr = fopen(kp, "wb"), snprintf(kp, sizeof kp, "%s/ink-f.u8", kd), r.kf = fopen(kp, "wb");
        if (r.avg[0]) snprintf(kp, sizeof kp, "%s/readers-r.u8", kd), r.ka = fopen(kp, "wb");
        if (!r.kix || !r.kr || !r.kf || (r.avg[0] && !r.ka)) return fprintf(stderr, "mega sheetink: cannot write in %s\n", kd), 1;
    }
    if (was) printf("mega sheetink: %lld of %lld chunk layers finished before, kept\n", (long long)was, (long long)(c1 - c0));
    status_open("sheetink", nullptr);
    status_line("start", "\"cfg\": {\"zarr\": \"%s\", \"z\": [%lld, %lld]}", zarr, (long long)(c0 * C), (long long)mn(c1 * C, s->sh[0]));
    const double t0 = now();
    for (int64_t c = c0; c < c1;) {
        if (ld[c]) { c++; continue; }
        int64_t e = c;
        while (e < c1 && !ld[e]) e++;
        if (pass(&r, c, e)) return status_line("error", "\"msg\": \"sheetink failed\""), fprintf(stderr, "mega sheetink: failed; the same command goes on from the last finished layer\n"), 1;
        c = e;
    }
    if (r.keep && (fclose(r.kix) | fclose(r.kr) | fclose(r.kf) | (r.ka ? fclose(r.ka) : 0))) return fprintf(stderr, "mega sheetink: %s/sheets: not all written\n", s->dir), 1;
    const double t = now() - t0;
    if (s->http) http_forget(s);
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    char b[4096], p[1300], av[200] = "";
    if (r.avg[0]) snprintf(av, sizeof av, "\"reader3_s\": %.1f, \"studio_s\": %.1f, \"studio_windows\": %lld, ", r.tv3, r.tstudio, (long long)r.nwin);
    const int64_t nr = r.ncrop[CK_RUN];
    snprintf(b, sizeof b, "{\"z\": [%lld, %lld], \"layers_kept\": %lld, \"s\": %.1f, \"crops_run\": %lld, \"empty\": %lld, \"no_field\": %lld, \"no_band\": %lld, \"folded\": %lld, \"wsm_tiles\": %lld, \"tiles_shared\": %lld, "
             "\"tiles_empty\": %lld, \"sheets\": %lld, \"wsm_s\": %.1f, \"reader_s\": %.1f, \"gpu_idle_s\": %.1f, \"sheet_core_s\": %.1f, \"blend_s\": %.1f, \"blend_write_s\": %.1f, \"chunks_written\": %lld, \"bytes_written\": %lld, "
             "\"voxels_predicted\": %lld, \"sums_peak_gb\": %.2f, \"u8_peak_gb\": %.2f, \"tiles_peak_gb\": %.2f, \"rss_peak_gb\": %.2f, \"fetched_gb\": %.2f, \"fetch_wait_s\": %.1f, %s\"mega\": \"%s\", \"nwc\": \"%s\"}\n",
             (long long)(c0 * C), (long long)mn(c1 * C, s->sh[0]), (long long)was, t, (long long)nr, (long long)r.ncrop[CK_EMPTY], (long long)r.ncrop[CK_NOFIELD], (long long)r.ncrop[CK_NOBAND],
             (long long)r.ncrop[CK_FOLDED], (long long)r.ntile, (long long)r.nshared, (long long)r.ntempty, (long long)r.nsheet, r.twsm, r.tread, r.tidle, r.tsheet, r.tblend, r.tretire, (long long)r.chunks,
             (long long)r.bytes, (long long)r.voxels, (double)r.pblk * S3N * 8 / 1e9, (double)r.pstg * C * C * C / 1e9, (double)r.ptkeep * 4 * WH3 / 1e9, (double)ru.ru_maxrss / 1e6,
             (double)s->bget / 1e9, s->twait, av, MEGA_SHA, NWC_SHA);
    snprintf(p, sizeof p, "%s/run-%lld-%lld%s.json", s->dir, (long long)(c0 * C), (long long)mn(c1 * C, s->sh[0]), was ? "-resumed" : "");
    if (put_file(p, b, strlen(b))) return 1;
    status_line("end", "\"gpu_s\": %.1f, \"msg\": \"%lld crops, out %s\"", t, (long long)nr, s->dir);
    printf("mega sheetink: z %lld .. %lld complete in %.1f s: %s", (long long)(c0 * C), (long long)mn(c1 * C, s->sh[0]), t, b);
    if (r.ms) ink_model_free(r.ms);
    if (r.mt3) ink_model_free(r.mt3);
    if (r.m3) ink_model_free(r.m3);
    if (r.mt) ink_model_free(r.mt);
    ink_model_free(r.m), nt_arr_close(r.a);
    return 0;
}
