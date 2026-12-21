/* infer.c: the dino_guided teacher over a region (teacher_region) and its one-window step (teacher_run).

   The windows run in order on the GPU; the next window's read from the zarr, its mask test and its normalisation run on a
   thread while the GPU runs this one (two buffers), and each window's blend into the output is split across cores by z rows.
   Every voxel still takes its windows' contributions in window order, so the output is bit for bit the serial loop's.
   MEGA_INFER_SERIAL=1: no prefetch thread, the blend on one core (the A/B). */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>
#include "nt.h"
#include "nt_data.h"
#include "resenc.h"
#include "mega.h"

/* one step of the net on x [1][1][T][T][T] (host floats): the ink logits into out; the checkpoint loaded on the first */
/* (async: x is read in place (nt_input_ref: unchanged until the step's end) and the step only launched, nt_step_end_async: its
   logits land in out at the next step's end or nt_sync(), while the host traces the next window - teacher_core's pipeline) */
static double TS_TRACE, TS_END;   /* teacher_step's wall: tracing the graph (begin .. nt_out), and nt_step_end(_async) (the GPU wait) */
static void teacher_step(const char *ckpt, const float *x, int64_t T, float *out, int async)
{
    static int loaded;
    if (getenv("MEGA_INFER_FAKE")) {   /* (tests/stream.sh: no net, no checkpoint; logits that depend on the voxel and its place in the window) */
        if (!loaded++) fprintf(stderr, "mega: MEGA_INFER_FAKE: no net is run, the output is a test pattern\n");
        for (int64_t i = 0; i < T * T * T; i++) out[i] = 2.7f * x[i] - 1.3f + 0.013f * (float)(i % T) - 0.017f * (float)(i / T % T) + 0.011f * (float)(i / (T * T));
        return;
    }
    const double t0 = now();
    const int warm = loaded;   /* (the first step loads and compiles: not counted) */
    nt_step_begin();
    nt in = async ? nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, x) : nt_input(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, x);
    nt h[RESENC_MAXH];
    resenc_forward(&RESENC_DINO_GUIDED, in, h);
    if (!loaded && strlen(ckpt) > 4 && !strcmp(ckpt + strlen(ckpt) - 4, ".nwc")) {   /* mega ft's checkpoint */
        if (nt_load(ckpt)) { fprintf(stderr, "mega: %s: cannot load\n", ckpt); exit(1); }
        fprintf(stderr, "mega: %s (mega ft), %.1fM parameters\n", ckpt, (double)resenc_count() / 1e6);
        loaded = 1;
    }
    if (!loaded && mega_wsm()) {
        if (wsm_load_torch(ckpt)) exit(1);
        fprintf(stderr, "mega: %s (WSM v2, the ink head untrained), %.1fM parameters\n", ckpt, (double)resenc_count() / 1e6);
        loaded = 1;
    }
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
    const double t1 = now();
    if (async) nt_step_end_async();
    else nt_step_end();
    if (warm) TS_TRACE += t1 - t0, TS_END += now() - t1;
}
void teacher_run(const char *ckpt, const float *x, int64_t T, float *out) { teacher_step(ckpt, x, T, out, 0); }

const uint8_t *INFER_LUT;
const scanstat *INFER_SS;
int INFER_SCAN, INFER_FIELD;
int64_t INFER_SH0;
double INFER_SNP[4];
/* the item's nonzero CT distribution (64-deep slabs every 192 z, whole y x) matched to REF's quantiles (a text file: 1001 values, the
   reference's 0.0 .. 100.0 % quantiles of its nonzero u8 voxels): lut[v] = Qref(F_item(v)), 0 kept 0 (outside the scan) */
int qmatch_lut(nt_arr *a, const int64_t o[3], const int64_t n[3], const char *ref, uint8_t lut[256])
{
    double q[1001];
    FILE *f = fopen(ref, "r");
    if (!f) return fprintf(stderr, "mega: --qmatch: cannot read %s\n", ref), -1;
    int nq = 0;
    while (nq < 1001 && fscanf(f, "%lf", &q[nq]) == 1) nq++;
    fclose(f);
    if (nq != 1001) return fprintf(stderr, "mega: --qmatch: %s holds %d values, not 1001\n", ref, nq), -1;
    double h[256] = {0};
    const int64_t dz = n[0] < 64 ? n[0] : 64;
    uint8_t *u = malloc((size_t)(dz * n[1] * n[2]));
    for (int64_t z = 0; z + dz <= n[0]; z += 192) {
        const int64_t c[6] = {o[0] + z, o[1], o[2], dz, n[1], n[2]};
        if (nt_arr_read(a, c, NT_D_U8, u)) { free(u); return fprintf(stderr, "mega: --qmatch: read: %s\n", nt_data_error()), -1; }
        for (int64_t i = 0; i < dz * n[1] * n[2]; i++) h[u[i]]++;
    }
    free(u);
    double tot = 0;
    for (int v = 1; v < 256; v++) tot += h[v];
    if (tot <= 0) return fprintf(stderr, "mega: --qmatch: no nonzero voxels\n"), -1;
    lut[0] = 0;
    double c = 0;
    for (int v = 1; v < 256; v++) {
        const double F = (c + 0.5 * h[v]) / tot, x = F * 1000;
        c += h[v];
        const int i0 = x >= 1000 ? 999 : (int)x;
        const double r = q[i0] + (x - i0) * (q[i0 + 1] - q[i0]);
        const long lv = lround(r);
        lut[v] = (uint8_t)(lv < 1 ? 1 : lv > 255 ? 255 : lv);
    }
    fprintf(stderr, "mega: --qmatch %s: the item's 32 / 64 / 128 / 192 -> %d / %d / %d / %d\n", ref, lut[32], lut[64], lut[128], lut[192]);
    return 0;
}

/* ---- the windows' reads, on RT threads ahead of the GPU: window w by thread w % RT into buffer w % RB (a7da, job 648: with the
   steps pipelined, one reader's read + normalisation was ~50 ms a window the GPU waited for) ---- */
enum { RB = 4, RT = 2 };   /* (RT at most: MEGA_INFER_READERS, default 2) */
typedef struct {
    int64_t w;      /* the window (in z, y, x order) this buffer holds; -1 none */
    int skip, err;  /* outside the scan's mask; the read failed */
    uint8_t *u;
    float *x;
} wbuf;
typedef struct {
    nt_arr *a;
    const int64_t *o, *ns, (*pos)[256];
    const int64_t (*wl)[3];   /* --wins: the windows' origins (array voxels, z y x); else the region's grid */
    int64_t T, nw;  /* tile, windows in all */
    wbuf b[RB];
    int64_t next;   /* the window the reader reads next */
    int full[RB], quit;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} reader;
static const tc_hooks *TCH;   /* teacher_stream's caller (src/stream.c); nullptr otherwise */
static void read_window(reader *r, int64_t w, wbuf *b)
{
    const int64_t T3 = r->T * r->T * r->T;
    int64_t crop[6] = {0, 0, 0, r->T, r->T, r->T};
    if (r->wl) crop[0] = r->wl[w][0], crop[1] = r->wl[w][1], crop[2] = r->wl[w][2];
    else {
        const int64_t ny = r->ns[1], nx = r->ns[2], iz = w / (ny * nx), iy = w / nx % ny, ix = w % nx;
        crop[0] = r->o[0] + r->pos[0][iz], crop[1] = r->o[1] + r->pos[1][iy], crop[2] = r->o[2] + r->pos[2][ix];
    }
    b->w = w, b->skip = 0, b->err = 0;
    if (TCH && TCH->read(TCH->arg, w, 0)) { b->err = 1; return; }
    if (nt_arr_read(r->a, crop, NT_D_U8, b->u)) {
        fprintf(stderr, "mega: read: %s\n", nt_data_error());
        b->err = 1;
        return;
    }
    if (TCH && TCH->read(TCH->arg, w, 1)) { b->err = 1; return; }
    int64_t nz = 0;
    for (int64_t i = 0; i < T3; i++) nz += b->u[i] != 0;
    if (nz < T3 / 200) { b->skip = 1; return; }   /* outside the scan's mask (zeros): no papyrus to read */
    if (TCH && TCH->dry) return;
    if (INFER_LUT) for (int64_t i = 0; i < T3; i++) b->u[i] = INFER_LUT[b->u[i]];
    if (INFER_SS && INFER_FIELD) scanstat_unfield_u8(INFER_SS, INFER_SH0, crop, (int64_t[]){r->T, r->T, r->T}, b->u);
    if (INFER_SS && INFER_SCAN)
        for (int64_t i = 0; i < T3; i++) b->x[i] = (float)((fmin(fmax(b->u[i], INFER_SNP[0]), INFER_SNP[1]) - INFER_SNP[2]) * INFER_SNP[3]);
    else net_norm(b->u, T3, b->x);
}
typedef struct { reader *r; int t, n; } rjob;
static void *reader_main(void *p)
{
    reader *r = ((rjob *)p)->r;
    const int nr = ((rjob *)p)->n;
    /* reads (and nt_arr_read's decode threads, which inherit it) below the main thread: they run ahead in its idle time instead of
       slowing the step's tracing (a7da, job 664: two readers at the main thread's priority, 0.293 -> 0.351 s a window on a small box) */
    setpriority(PRIO_PROCESS, (id_t)gettid(), 10);
    for (int64_t w = ((rjob *)p)->t; w < r->nw; w += nr) {
        const int s = (int)(w % RB);
        pthread_mutex_lock(&r->mu);
        while (r->full[s] && !r->quit) pthread_cond_wait(&r->cv, &r->mu);
        const int q = r->quit;
        pthread_mutex_unlock(&r->mu);
        if (q) break;
        read_window(r, w, &r->b[s]);
        pthread_mutex_lock(&r->mu);
        r->full[s] = 1;
        pthread_cond_broadcast(&r->cv);
        pthread_mutex_unlock(&r->mu);
    }
    return nullptr;
}

/* ---- a window's blend into the output, split by z rows ---- */
typedef struct {
    float *out, *wsum;
    const float *g, *y;
    int64_t T, n1, n2, pz, py, px, z0, z1;
} blend;
static void *blend_rows(void *p)
{
    const blend *b = p;
    const int64_t T = b->T;
    for (int64_t z = b->z0; z < b->z1; z++)
        for (int64_t yy = 0; yy < T; yy++) {
            const int64_t d = ((b->pz + z) * b->n1 + b->py + yy) * b->n2 + b->px, s = (z * T + yy) * T;
            for (int64_t xx = 0; xx < T; xx++) b->out[d + xx] += b->g[s + xx] * b->y[s + xx], b->wsum[d + xx] += b->g[s + xx];
        }
    return nullptr;
}
static void blend_window(int nth, float *out, float *wsum, const float *g, const float *y, int64_t T, int64_t n1, int64_t n2, int64_t pz,
                         int64_t py, int64_t px)
{
    enum { MAXT = 32 };
    blend b[MAXT];
    pthread_t th[MAXT];
    if (nth > MAXT) nth = MAXT;
    if (nth > T) nth = (int)T;
    for (int t = 0; t < nth; t++)
        b[t] = (blend){out, wsum, g, y, T, n1, n2, pz, py, px, T * t / nth, T * (t + 1) / nth};
    for (int t = 1; t < nth; t++)
        if (pthread_create(&th[t], nullptr, blend_rows, &b[t])) blend_rows(&b[t]), th[t] = 0;
    blend_rows(&b[0]);
    for (int t = 1; t < nth; t++)
        if (th[t]) pthread_join(th[t], nullptr);
}

/* ---- --wins: the output kept sparse, in 32^3 blocks of the array's grid (logit sum, weight sum), made before the windows run ---- */
static int64_t *SPK;   /* the blocks' keys (sorted), and their sums: block i at SPS + i * 2 * 32^3 (logit sums, then weights) */
static float *SPS;
static int64_t SPN;
static inline int64_t sp_key(int64_t bz, int64_t by, int64_t bx) { return (bz << 40) | (by << 20) | bx; }
static int64_t sp_find(int64_t k)
{
    int64_t lo = 0, hi = SPN;
    while (lo < hi) {
        const int64_t m = (lo + hi) / 2;
        if (SPK[m] < k) lo = m + 1;
        else hi = m;
    }
    return lo < SPN && SPK[lo] == k ? lo : -1;
}
typedef struct { const float *g, *y; int64_t T, wz, wy, wx; const int64_t *bl; int64_t b0, b1; } sblend;
static void *sblend_rows(void *p)   /* the window's blocks [b0, b1): each voxel of a block is this thread's alone */
{
    const sblend *b = p;
    const int64_t T = b->T, B = 32;
    for (int64_t q = b->b0; q < b->b1; q++) {
        const int64_t i = b->bl[q], k = SPK[i], bz = k >> 40, by = (k >> 20) & 0xfffff, bx = k & 0xfffff;
        float *s = SPS + (size_t)i * 2 * B * B * B, *ws = s + B * B * B;
        const int64_t z0 = bz * B > b->wz ? bz * B : b->wz, z1 = (bz + 1) * B < b->wz + T ? (bz + 1) * B : b->wz + T;
        const int64_t y0 = by * B > b->wy ? by * B : b->wy, y1 = (by + 1) * B < b->wy + T ? (by + 1) * B : b->wy + T;
        const int64_t x0 = bx * B > b->wx ? bx * B : b->wx, x1 = (bx + 1) * B < b->wx + T ? (bx + 1) * B : b->wx + T;
        for (int64_t z = z0; z < z1; z++)
            for (int64_t yy = y0; yy < y1; yy++) {
                const int64_t d = ((z - bz * B) * B + (yy - by * B)) * B - bx * B, sw = ((z - b->wz) * T + (yy - b->wy)) * T - b->wx;
                for (int64_t xx = x0; xx < x1; xx++) s[d + xx] += b->g[sw + xx] * b->y[sw + xx], ws[d + xx] += b->g[sw + xx];
            }
    }
    return nullptr;
}
static void blend_sparse(int nth, const float *g, const float *y, int64_t T, int64_t wz, int64_t wy, int64_t wx)
{
    enum { MAXT = 32 };
    const int64_t B = 32, nb = (T + B - 1) / B + 1;
    int64_t *bl = malloc(sizeof *bl * (size_t)(nb * nb * nb)), n = 0;
    for (int64_t bz = wz / B; bz * B < wz + T; bz++)
        for (int64_t by = wy / B; by * B < wy + T; by++)
            for (int64_t bx = wx / B; bx * B < wx + T; bx++) {
                const int64_t i = sp_find(sp_key(bz, by, bx));
                if (i >= 0) bl[n++] = i;
            }
    sblend b[MAXT];
    pthread_t th[MAXT];
    if (nth > MAXT) nth = MAXT;
    if (nth > n) nth = n > 0 ? (int)n : 1;
    for (int t = 0; t < nth; t++) b[t] = (sblend){g, y, T, wz, wy, wx, bl, n * t / nth, n * (t + 1) / nth};
    for (int t = 1; t < nth; t++)
        if (pthread_create(&th[t], nullptr, sblend_rows, &b[t])) sblend_rows(&b[t]), th[t] = 0;
    sblend_rows(&b[0]);
    for (int t = 1; t < nth; t++)
        if (th[t]) pthread_join(th[t], nullptr);
    free(bl);
}

/* fn(lo, hi, arg) over [0, n) split across the cores (at most 32 threads) */
typedef struct { void (*fn)(int64_t, int64_t, void *); void *arg; int64_t lo, hi; } pfjob;
static void *pf_main(void *p) { const pfjob *j = p; j->fn(j->lo, j->hi, j->arg); return nullptr; }
void par_for(int64_t n, void (*fn)(int64_t lo, int64_t hi, void *arg), void *arg)
{
    enum { MAXT = 32 };
    long nc = sysconf(_SC_NPROCESSORS_ONLN);
    int nt = (int)(nc < 1 ? 1 : nc > MAXT ? MAXT : nc);
    if (n < (int64_t)nt * 65536) nt = 1;
    pfjob j[MAXT];
    pthread_t th[MAXT];
    for (int t = 0; t < nt; t++) j[t] = (pfjob){fn, arg, n * t / nt, n * (t + 1) / nt};
    for (int t = 1; t < nt; t++)
        if (pthread_create(&th[t], nullptr, pf_main, &j[t])) pf_main(&j[t]), th[t] = 0;
    pf_main(&j[0]);
    for (int t = 1; t < nt; t++)
        if (th[t]) pthread_join(th[t], nullptr);
}
typedef struct { float *out; const float *wsum; } normjob;
static void norm_range(int64_t lo, int64_t hi, void *p)
{
    const normjob *q = p;
    for (int64_t i = lo; i < hi; i++) q->out[i] = q->wsum[i] > 0 ? q->out[i] / q->wsum[i] : -20.0f;   /* no window read it: masked, no ink */
}

/* a window's blend on its own thread, overlapping the next window's net */
typedef struct {
    int nth;
    float *out, *wsum;   /* (nullptr: --wins, the sparse blocks; pz, py, px the window's origin in the array) */
    const float *g, *y;
    int64_t T, n1, n2, pz, py, px;
} ablend;
static void *ablend_main(void *p)
{
    const ablend *a = p;
    if (!a->out && TCH) TCH->blend(TCH->arg, a->nth, a->g, a->y, a->pz, a->py, a->px);
    else if (!a->out) blend_sparse(a->nth, a->g, a->y, a->T, a->pz, a->py, a->px);
    else blend_window(a->nth, a->out, a->wsum, a->g, a->y, a->T, a->n1, a->n2, a->pz, a->py, a->px);
    return nullptr;
}

/* the windows' loop: a region's grid (o, n, step: blended into out, dense) or, with wl, a list of NWL windows (into the sparse blocks) */
static int64_t teacher_core(const char *ckpt, nt_arr *a, const int64_t o[3], const int64_t n[3], int64_t T, double step, float *out, const int64_t (*wl)[3],
                            int64_t nwl)
{
    int64_t ns[3] = {1, 1, 1}, pos[3][256] = {{0}};
    for (int k = 0; k < 3 && !wl; k++) {
        if (n[k] < T) return fprintf(stderr, "mega: region %lld under the tile %lld\n", (long long)n[k], (long long)T), -1;
        ns[k] = (int64_t)ceil((double)(n[k] - T) / ((double)T * step)) + 1;
        if (ns[k] > 256) return fprintf(stderr, "mega: region too large\n"), -1;
        for (int64_t i = 0; i < ns[k]; i++) pos[k][i] = ns[k] > 1 ? (int64_t)llround((double)i * (double)(n[k] - T) / (double)(ns[k] - 1)) : 0;
    }
    const int64_t T3 = T * T * T, N3 = wl ? 0 : n[0] * n[1] * n[2], NW = wl ? nwl : ns[0] * ns[1] * ns[2];
    const char *ae = getenv("MEGA_INFER_ASYNC");   /* (the pipeline: window w's step runs while w + 1 is traced; MEGA_INFER_ASYNC=0: one at a time) */
    const int async = !(ae && !strcmp(ae, "0")) && !(getenv("MEGA_INFER_SERIAL") && strcmp(getenv("MEGA_INFER_SERIAL"), "0"));
    float *g = malloc(sizeof *g * (size_t)T3), *yb[3];   /* (three logit slots: one blending, one in flight, one landing; page-locked) */
    for (int k = 0; k < 3; k++) yb[k] = nt_host_alloc(sizeof(float) * (size_t)T3);
    float *wsum = wl ? nullptr : calloc((size_t)N3, sizeof *wsum);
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
    if (!wl) memset(out, 0, sizeof *out * (size_t)N3);
    const char *se = getenv("MEGA_INFER_SERIAL");
    const int serial = se && strcmp(se, "0");
    long nc = sysconf(_SC_NPROCESSORS_ONLN);
    const int nth = serial ? 1 : (int)(nc < 1 ? 1 : nc > 16 ? 16 : nc);
    reader r = {.a = a, .o = o, .ns = ns, .pos = (const int64_t(*)[256])pos, .wl = wl, .T = T, .nw = NW};
    for (int s = 0; s < RB; s++) r.b[s] = (wbuf){-1, 0, 0, malloc((size_t)T3), nt_host_alloc(sizeof(float) * (size_t)T3)};
    pthread_mutex_init(&r.mu, nullptr), pthread_cond_init(&r.cv, nullptr);
    pthread_t rt[RT];
    rjob rj[RT];
    int nrt = 0;
    const char *re = getenv("MEGA_INFER_READERS");
    const int nwant = re && atoi(re) >= 1 && atoi(re) <= RT ? atoi(re) : RT;
    for (int t = 0; t < nwant && !serial; t++) {
        rj[t] = (rjob){&r, t, nwant};
        if (pthread_create(&rt[t], nullptr, reader_main, &rj[t])) break;
        nrt++;
    }
    if (nrt && nrt < nwant) {   /* (a reader thread short: its windows would never come; stop the others and read in line) */
        pthread_mutex_lock(&r.mu), r.quit = 1, pthread_cond_broadcast(&r.cv), pthread_mutex_unlock(&r.mu);
        for (int t = 0; t < nrt; t++) pthread_join(rt[t], nullptr);
        nrt = 0, r.quit = 0;
        for (int s = 0; s < RB; s++) r.full[s] = 0;
    }
    const int threaded = nrt == nwant;
    int64_t nw = 0, skipped = 0, bad = 0;
    ablend ab;
    pthread_t bt;
    int bon = 0;   /* a blend running on bt (the previous window's, from yb[the other]) */
    double tw = 0, tg = 0, tb = 0, tfirst = 0, tq = now();   /* wall time: waiting on reads, the net (GPU, synchronous), the blend; the first window */
    struct { int on, s, k; int64_t z, y, x; } pend = {0};   /* (the window whose step is in flight: its read buffer, logit slot, origin) */
    #define GIVE_BACK(S) do { if (threaded) { pthread_mutex_lock(&r.mu); r.full[S] = 0; pthread_cond_broadcast(&r.cv); pthread_mutex_unlock(&r.mu); } } while (0)
    #define BLEND(K, Z, Y, X) do { \
            if (bon) pthread_join(bt, nullptr), bon = 0;   /* (the blend before must finish: same output) */ \
            ab = (ablend){nth, wl ? nullptr : out, wsum, g, yb[K], T, wl ? 0 : n[1], wl ? 0 : n[2], Z, Y, X}; \
            if (serial || pthread_create(&bt, nullptr, ablend_main, &ab)) ablend_main(&ab); \
            else bon = 1; \
        } while (0)
    const int dry = TCH && TCH->dry;
    for (int64_t w = 0; w < NW && !bad; w++) {
        if (TCH && *TCH->bad) bad = 1;
        const int s = (int)(w % RB);
        wbuf *b = &r.b[s];
        if (pend.on && pend.s == s) {   /* (masked windows ran the buffers round to the one the step in flight reads: deliver it first) */
            const double t0 = now();
            nt_sync();
            tg += now() - t0;
            GIVE_BACK(pend.s); BLEND(pend.k, pend.z, pend.y, pend.x); pend.on = 0;
        }
        if (threaded) {
            pthread_mutex_lock(&r.mu);
            while (!r.full[s]) pthread_cond_wait(&r.cv, &r.mu);
            pthread_mutex_unlock(&r.mu);
        } else read_window(&r, w, b);
        const double t1 = now();
        tw += t1 - tq;
        const int64_t iz = w / (ns[1] * ns[2]), iy = w / ns[2] % ns[1], ix = w % ns[2];
        const int64_t wz = wl ? wl[w][0] : pos[0][iz], wy = wl ? wl[w][1] : pos[1][iy], wx = wl ? wl[w][2] : pos[2][ix];
        double t2 = t1;
        if (b->err || b->skip) {
            if (b->err) bad = 1;
            else skipped++;
            GIVE_BACK(s);   /* (the step in flight, if any, stays in flight: the next window's step end delivers it; its buffer is held,
                               the others turn over. Syncing here drained the pipeline at every masked window: PHerc0139 w016 skips 99 of 150) */
        } else {
            const int k = (int)(nw % 3);
            if (!dry) teacher_step(ckpt, b->x, T, yb[k], async);   /* (async: returns once launched; the step before has landed) */
            t2 = now();
            if (!nw) tfirst = t2 - t1;
            else tg += t2 - t1;
            nw++;
            if (pend.on) { GIVE_BACK(pend.s); BLEND(pend.k, pend.z, pend.y, pend.x); pend.on = 0; }
            if (async && !dry) pend.on = 1, pend.s = s, pend.k = k, pend.z = wz, pend.y = wy, pend.x = wx;
            else { GIVE_BACK(s); BLEND(k, wz, wy, wx); }
        }
        tq = now(), tb += tq - t2;
    }
    if (pend.on) {
        nt_sync();
        GIVE_BACK(pend.s); BLEND(pend.k, pend.z, pend.y, pend.x); pend.on = 0;
    }
    #undef GIVE_BACK
    #undef BLEND
    if (bon) pthread_join(bt, nullptr);
    if (threaded) {
        pthread_mutex_lock(&r.mu);
        r.quit = 1;
        pthread_cond_broadcast(&r.cv);
        pthread_mutex_unlock(&r.mu);
        for (int t = 0; t < nrt; t++) pthread_join(rt[t], nullptr);
    }
    pthread_mutex_destroy(&r.mu), pthread_cond_destroy(&r.cv);
    for (int s = 0; s < RB; s++) free(r.b[s].u), nt_host_free(r.b[s].x);
    if (bad) {
        free(g), nt_host_free(yb[0]), nt_host_free(yb[1]), nt_host_free(yb[2]), free(wsum);
        return -1;
    }
    if (!wl) par_for(N3, norm_range, &(normjob){out, wsum});
    if (skipped) fprintf(stderr, "mega: teacher: %lld of %lld windows outside the mask, skipped\n", (long long)skipped, (long long)(nw + skipped));
    fprintf(stderr, "mega: teacher wall: first window %.1f s (load + compile), net %.1f s (%.3f s a window), read wait %.1f s, blend wait %.1f s\n", tfirst, tg,
            nw > 1 ? tg / (double)(nw - 1) : 0.0, tw, tb);
    fprintf(stderr, "mega: teacher net: trace %.3f s a window, step end (the device) %.3f s a window\n", nw > 1 ? TS_TRACE / (double)(nw - 1) : 0.0,
            nw > 1 ? TS_END / (double)(nw - 1) : 0.0);
    free(g), nt_host_free(yb[0]), nt_host_free(yb[1]), nt_host_free(yb[2]), free(wsum);
    return nw;
}

int64_t teacher_region(const char *ckpt, nt_arr *a, const int64_t o[3], const int64_t n[3], int64_t T, double step, float *out)
{
    return teacher_core(ckpt, a, o, n, T, step, out, nullptr, 0);
}

/* the windows at wl[0 .. nwl), in order, each one's logits given to h's blend (src/stream.c). Returns the windows run, -1 on failure */
int64_t teacher_stream(const char *ckpt, nt_arr *a, const int64_t (*wl)[3], int64_t nwl, int64_t T, const tc_hooks *h)
{
    TCH = h;
    const int64_t nw = teacher_core(ckpt, a, nullptr, nullptr, T, 0, nullptr, wl, nwl);
    TCH = nullptr;
    return nw;
}

/* --wins: the windows at the origins wl[0 .. nwl) (array voxels, z y x), blended as teacher_region blends; the output kept only in the
   32^3 blocks of the array's grid that a window covers and that keep (sorted block keys, nkeep; nullptr: all) holds. Then each 128^3
   chunk of the array's grid holding a kept block is written to dir/ink/CZ.CY.CX.u8.zst (128^3 u8, z y x: round(255 sigmoid), 0 where no
   window reached; the logit sum over the weight sum, as teacher_region normalises), listed in dir/ink/index.txt. Returns the windows
   run, -1 on failure; *nchunk the chunks written, *nblock the blocks kept. */
/* one 128^3 chunk of the sparse output: its blocks normalised, round(255 sigmoid), zstd level 3, to dir/ink/CZ.CY.CX.u8.zst */
typedef struct { const int64_t *ck; const char *dir; _Atomic int bad; } wjob;
static void wchunk_range(int64_t lo, int64_t hi, void *p)
{
    wjob *q = p;
    const int64_t B = 32, B3 = B * B * B, C = 128, R = C / B, CN = C * C * C;
    uint8_t *cu = malloc((size_t)CN);
    const size_t cap = ZSTD_compressBound((size_t)CN);
    void *z = malloc(cap);
    for (int64_t j = lo; j < hi; j++) {
        const int64_t cz = q->ck[j] >> 40, cy = (q->ck[j] >> 20) & 0xfffff, cx = q->ck[j] & 0xfffff;
        memset(cu, 0, (size_t)CN);
        for (int64_t bz = 0; bz < R; bz++)
            for (int64_t by = 0; by < R; by++)
                for (int64_t bx = 0; bx < R; bx++) {
                    const int64_t i = sp_find(sp_key(cz * R + bz, cy * R + by, cx * R + bx));
                    if (i < 0) continue;
                    const float *s = SPS + (size_t)i * 2 * (size_t)B3, *ws = s + B3;
                    for (int64_t zz = 0; zz < B; zz++)
                        for (int64_t yy = 0; yy < B; yy++)
                            for (int64_t xx = 0; xx < B; xx++) {
                                const int64_t k = (zz * B + yy) * B + xx;
                                if (!(ws[k] > 0)) continue;
                                const float lg = s[k] / ws[k];
                                cu[((bz * B + zz) * C + by * B + yy) * C + bx * B + xx] = (uint8_t)lround(255 * (1 / (1 + exp(-(double)lg))));
                            }
                }
        const size_t zn = ZSTD_compress(z, cap, cu, (size_t)CN, 3);
        char path[1200];
        snprintf(path, sizeof path, "%s/ink/%lld.%lld.%lld.u8.zst", q->dir, (long long)cz, (long long)cy, (long long)cx);
        FILE *f = ZSTD_isError(zn) ? nullptr : fopen(path, "wb");
        if (!f || fwrite(z, 1, zn, f) != zn) q->bad = 1;
        if (f) fclose(f);
    }
    free(cu), free(z);
}
static void par_for_n(int64_t n, void (*fn)(int64_t, int64_t, void *), void *arg)   /* par_for without its small-n cut-off */
{
    enum { MAXT = 16 };
    pfjob j[MAXT];
    pthread_t th[MAXT];
    const int nt = n < MAXT ? (int)(n > 0 ? n : 1) : MAXT;
    for (int t = 0; t < nt; t++) j[t] = (pfjob){fn, arg, n * t / nt, n * (t + 1) / nt};
    for (int t = 1; t < nt; t++)
        if (pthread_create(&th[t], nullptr, pf_main, &j[t])) pf_main(&j[t]), th[t] = 0;
    pf_main(&j[0]);
    for (int t = 1; t < nt; t++)
        if (th[t]) pthread_join(th[t], nullptr);
}
static int cmp64(const void *a, const void *b) { const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x > y) - (x < y); }
int64_t teacher_wins(const char *ckpt, nt_arr *a, const int64_t (*wl)[3], int64_t nwl, int64_t T, const int64_t *keep, int64_t nkeep, const char *dir,
                     int64_t *nchunk, int64_t *nblock)
{
    const int64_t B = 32, B3 = B * B * B, per = (T + B - 1) / B + 1;
    int64_t cap = nwl * per * per * per, n = 0;
    SPK = malloc(sizeof *SPK * (size_t)(cap ? cap : 1));
    for (int64_t w = 0; w < nwl; w++)
        for (int64_t bz = wl[w][0] / B; bz * B < wl[w][0] + T; bz++)
            for (int64_t by = wl[w][1] / B; by * B < wl[w][1] + T; by++)
                for (int64_t bx = wl[w][2] / B; bx * B < wl[w][2] + T; bx++) {
                    const int64_t k = sp_key(bz, by, bx);
                    if (keep && !bsearch(&k, keep, (size_t)nkeep, sizeof *keep, cmp64)) continue;
                    SPK[n++] = k;
                }
    qsort(SPK, (size_t)n, sizeof *SPK, cmp64);
    int64_t m = 0;
    for (int64_t i = 0; i < n; i++)
        if (!m || SPK[i] != SPK[m - 1]) SPK[m++] = SPK[i];
    SPN = m;
    SPS = calloc((size_t)m * 2 * (size_t)B3, sizeof *SPS);
    if (!SPS) return fprintf(stderr, "mega: --wins: %lld blocks (%.1f GB) do not fit\n", (long long)m, (double)m * 2 * B3 * 4 / 1e9), -1;
    fprintf(stderr, "mega: --wins: %lld windows, %lld blocks of 32^3 kept (%.1f GB of sums)\n", (long long)nwl, (long long)m, (double)m * 2 * B3 * 4 / 1e9);
    const int64_t nw = teacher_core(ckpt, a, nullptr, nullptr, T, 0, nullptr, wl, nwl);
    if (nw < 0) return free(SPK), free(SPS), SPK = nullptr, SPS = nullptr, -1;
    /* the 128^3 chunks: the blocks in key order are grouped by chunk */
    const int64_t C = 128, R = C / B;
    int64_t *ck = malloc(sizeof *ck * (size_t)(m ? m : 1)), nc = 0;
    for (int64_t i = 0; i < m; i++) {
        const int64_t k = SPK[i], c = sp_key((k >> 40) / R, ((k >> 20) & 0xfffff) / R, (k & 0xfffff) / R);
        ck[nc++] = c;
    }
    qsort(ck, (size_t)nc, sizeof *ck, cmp64);
    int64_t u = 0;
    for (int64_t i = 0; i < nc; i++)
        if (!u || ck[i] != ck[u - 1]) ck[u++] = ck[i];
    nc = u;
    char sub[1100], ip[1200];
    snprintf(sub, sizeof sub, "%s/ink", dir);
    mkdir(dir, 0777), mkdir(sub, 0777);
    snprintf(ip, sizeof ip, "%s/index.txt", sub);
    FILE *ix = fopen(ip, "w");
    if (!ix) return fprintf(stderr, "mega: cannot write %s\n", ip), -1;
    wjob wj = {ck, dir, 0};
    par_for_n(nc, wchunk_range, &wj);   /* (the chunks in parallel, zstd level 3: one at a time at wfile's level 19 took 340 s of 494, the GPU held) */
    for (int64_t j = 0; j < nc; j++) fprintf(ix, "%lld %lld %lld\n", (long long)(ck[j] >> 40), (long long)((ck[j] >> 20) & 0xfffff), (long long)(ck[j] & 0xfffff));
    const int bad = wj.bad;
    fclose(ix);
    free(ck), free(SPK), free(SPS), SPK = nullptr, SPS = nullptr, SPN = 0;
    *nchunk = nc, *nblock = m;
    return bad ? -1 : nw;
}
