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
#include <unistd.h>
#include "nt.h"
#include "nt_data.h"
#include "resenc.h"
#include "mega.h"

/* one step of the net on x [1][1][T][T][T] (host floats): the ink logits into out; the checkpoint loaded on the first */
void teacher_run(const char *ckpt, const float *x, int64_t T, float *out)
{
    static int loaded;
    nt_step_begin();
    nt in = nt_input(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, x);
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
    nt_step_end();
}

const uint8_t *INFER_LUT;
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

/* ---- the windows' reads, on a thread ahead of the GPU ---- */
typedef struct {
    int64_t w;      /* the window (in z, y, x order) this buffer holds; -1 none */
    int skip, err;  /* outside the scan's mask; the read failed */
    uint8_t *u;
    float *x;
} wbuf;
typedef struct {
    nt_arr *a;
    const int64_t *o, *ns, (*pos)[256];
    int64_t T, nw;  /* tile, windows in all */
    wbuf b[2];
    int64_t next;   /* the window the reader reads next */
    int full[2], quit;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} reader;
static void read_window(reader *r, int64_t w, wbuf *b)
{
    const int64_t ny = r->ns[1], nx = r->ns[2], iz = w / (ny * nx), iy = w / nx % ny, ix = w % nx, T3 = r->T * r->T * r->T;
    const int64_t crop[6] = {r->o[0] + r->pos[0][iz], r->o[1] + r->pos[1][iy], r->o[2] + r->pos[2][ix], r->T, r->T, r->T};
    b->w = w, b->skip = 0, b->err = 0;
    if (nt_arr_read(r->a, crop, NT_D_U8, b->u)) {
        fprintf(stderr, "mega: read: %s\n", nt_data_error());
        b->err = 1;
        return;
    }
    int64_t nz = 0;
    for (int64_t i = 0; i < T3; i++) nz += b->u[i] != 0;
    if (nz < T3 / 200) { b->skip = 1; return; }   /* outside the scan's mask (zeros): no papyrus to read */
    if (INFER_LUT) for (int64_t i = 0; i < T3; i++) b->u[i] = INFER_LUT[b->u[i]];
    net_norm(b->u, T3, b->x);
}
static void *reader_main(void *p)
{
    reader *r = p;
    for (int64_t w = 0; w < r->nw; w++) {
        const int s = (int)(w & 1);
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
    float *out, *wsum;
    const float *g, *y;
    int64_t T, n1, n2, pz, py, px;
} ablend;
static void *ablend_main(void *p)
{
    const ablend *a = p;
    blend_window(a->nth, a->out, a->wsum, a->g, a->y, a->T, a->n1, a->n2, a->pz, a->py, a->px);
    return nullptr;
}

int64_t teacher_region(const char *ckpt, nt_arr *a, const int64_t o[3], const int64_t n[3], int64_t T, double step, float *out)
{
    int64_t ns[3], pos[3][256];
    for (int k = 0; k < 3; k++) {
        if (n[k] < T) return fprintf(stderr, "mega: region %lld under the tile %lld\n", (long long)n[k], (long long)T), -1;
        ns[k] = (int64_t)ceil((double)(n[k] - T) / ((double)T * step)) + 1;
        if (ns[k] > 256) return fprintf(stderr, "mega: region too large\n"), -1;
        for (int64_t i = 0; i < ns[k]; i++) pos[k][i] = ns[k] > 1 ? (int64_t)llround((double)i * (double)(n[k] - T) / (double)(ns[k] - 1)) : 0;
    }
    const int64_t T3 = T * T * T, N3 = n[0] * n[1] * n[2], NW = ns[0] * ns[1] * ns[2];
    float *g = malloc(sizeof *g * (size_t)T3), *yb[2] = {malloc(sizeof(float) * (size_t)T3), malloc(sizeof(float) * (size_t)T3)};
    float *wsum = calloc((size_t)N3, sizeof *wsum);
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
    const char *se = getenv("MEGA_INFER_SERIAL");
    const int serial = se && strcmp(se, "0");
    long nc = sysconf(_SC_NPROCESSORS_ONLN);
    const int nth = serial ? 1 : (int)(nc < 1 ? 1 : nc > 16 ? 16 : nc);
    reader r = {.a = a, .o = o, .ns = ns, .pos = (const int64_t(*)[256])pos, .T = T, .nw = NW};
    for (int s = 0; s < 2; s++) r.b[s] = (wbuf){-1, 0, 0, malloc((size_t)T3), malloc(sizeof(float) * (size_t)T3)};
    pthread_mutex_init(&r.mu, nullptr), pthread_cond_init(&r.cv, nullptr);
    pthread_t rt;
    const int threaded = !serial && !pthread_create(&rt, nullptr, reader_main, &r);
    int64_t nw = 0, skipped = 0, bad = 0;
    ablend ab;
    pthread_t bt;
    int bon = 0;   /* a blend running on bt (the previous window's, from yb[the other]) */
    double tw = 0, tg = 0, tb = 0, tfirst = 0, tq = now();   /* wall time: waiting on reads, the net (GPU, synchronous), the blend; the first window */
    for (int64_t w = 0; w < NW && !bad; w++) {
        const int s = (int)(w & 1);
        wbuf *b = &r.b[s];
        if (threaded) {
            pthread_mutex_lock(&r.mu);
            while (!r.full[s]) pthread_cond_wait(&r.cv, &r.mu);
            pthread_mutex_unlock(&r.mu);
        } else read_window(&r, w, b);
        const double t1 = now();
        tw += t1 - tq;
        if (b->err) bad = 1;
        else if (b->skip) skipped++;
        else {
            teacher_run(ckpt, b->x, T, yb[nw & 1]);
            if (!nw) tfirst = now() - t1;
            else tg += now() - t1;
            nw++;
        }
        const double t2 = now();
        const int64_t iz = w / (ns[1] * ns[2]), iy = w / ns[2] % ns[1], ix = w % ns[2], run_it = !b->err && !b->skip;
        if (threaded) {   /* (the buffer back to the reader: y holds this window's logits) */
            pthread_mutex_lock(&r.mu);
            r.full[s] = 0;
            pthread_cond_broadcast(&r.cv);
            pthread_mutex_unlock(&r.mu);
        }
        if (bon) pthread_join(bt, nullptr), bon = 0;   /* (the blend before must finish: same output, and its buffer is next) */
        if (run_it) {
            ab = (ablend){nth, out, wsum, g, yb[(nw - 1) & 1], T, n[1], n[2], pos[0][iz], pos[1][iy], pos[2][ix]};
            if (serial || pthread_create(&bt, nullptr, ablend_main, &ab)) ablend_main(&ab);
            else bon = 1;
        }
        tq = now(), tb += tq - t2;
    }
    if (bon) pthread_join(bt, nullptr);
    if (threaded) {
        pthread_mutex_lock(&r.mu);
        r.quit = 1;
        pthread_cond_broadcast(&r.cv);
        pthread_mutex_unlock(&r.mu);
        pthread_join(rt, nullptr);
    }
    pthread_mutex_destroy(&r.mu), pthread_cond_destroy(&r.cv);
    for (int s = 0; s < 2; s++) free(r.b[s].u), free(r.b[s].x);
    if (bad) {
        free(g), free(yb[0]), free(yb[1]), free(wsum);
        return -1;
    }
    par_for(N3, norm_range, &(normjob){out, wsum});
    if (skipped) fprintf(stderr, "mega: teacher: %lld of %lld windows outside the mask, skipped\n", (long long)skipped, (long long)(nw + skipped));
    fprintf(stderr, "mega: teacher wall: first window %.1f s (load + compile), net %.1f s (%.3f s a window), read wait %.1f s, blend wait %.1f s\n", tfirst, tg,
            nw > 1 ? tg / (double)(nw - 1) : 0.0, tw, tb);
    free(g), free(yb[0]), free(yb[1]), free(wsum);
    return nw;
}
