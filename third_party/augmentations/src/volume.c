#include "aug/volume.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>

double aug_vol_linear(const aug_vol *V, const double p[3]) {
    double f[3]; int64_t i0[3];
    for (int d = 0; d < 3; d++) {
        const double q = p[d] - V->o[d];
        if (!(q > -1 && q < (double)V->d[d])) return V->fill;
        i0[d] = (int64_t)floor(q); f[d] = q - (double)i0[d];
    }
    double s = 0;
    for (int c = 0; c < 8; c++) {
        double w = 1; int64_t k[3];
        for (int d = 0; d < 3; d++) { const int b = (c >> (2 - d)) & 1; k[d] = i0[d] + b; w *= b ? f[d] : 1 - f[d]; }
        if (w == 0) continue;
        const int in = k[0] >= 0 && k[0] < V->d[0] && k[1] >= 0 && k[1] < V->d[1] && k[2] >= 0 && k[2] < V->d[2];
        s += w * (in ? V->v[(k[0] * V->d[1] + k[1]) * V->d[2] + k[2]] : V->fill);
    }
    return s;
}

int aug_vol_nearest(const aug_vol *V, const double p[3]) {
    int64_t k[3];
    for (int d = 0; d < 3; d++) {
        k[d] = (int64_t)floor(p[d] - V->o[d] + .5);
        if (k[d] < 0 || k[d] >= V->d[d]) return V->fill;
    }
    return V->v[(k[0] * V->d[1] + k[1]) * V->d[2] + k[2]];
}

double aug_ct_fn(void *ud, const double x[3]) {
    const aug_ct *c = ud; const double p[3] = {x[0] + c->w[0], x[1] + c->w[1], x[2] + c->w[2]};
    return aug_vol_linear(c->vol, p);
}

aug_ct aug_ct_for(const aug_vol *vol, const double c[3], int P) {
    aug_ct r = {.vol = vol};
    for (int d = 0; d < 3; d++) r.w[d] = c[d] - .5 * (P - 1);
    return r;
}

/* the lattice: node k of axis d at output offset min(k lat, od - 1); nodes nk[d] = ceil((od - 1) / lat) + 1 */
typedef struct {
    const deform *D; const double *uo; const int64_t *od; aug_layer *L; int nl, lat, nth, th;
    int64_t nk[3]; double *node;   /* [nk0][nk1][nk2][3] source coordinates */
} job;

static int64_t node_at(const job *J, int d, int64_t k) { const int64_t u = k * J->lat; return u < J->od[d] - 1 ? u : J->od[d] - 1; }

static void *nodes(void *a) {
    job *J = a; const int64_t n = J->nk[0] * J->nk[1] * J->nk[2];
    for (int64_t i = J->th; i < n; i += J->nth) {
        const int64_t k0 = i / (J->nk[1] * J->nk[2]), k1 = i / J->nk[2] % J->nk[1], k2 = i % J->nk[2];
        const double p[3] = {J->uo[0] + (double)node_at(J, 0, k0), J->uo[1] + (double)node_at(J, 1, k1), J->uo[2] + (double)node_at(J, 2, k2)};
        deform_pull(J->D, p, J->node + 3 * i, nullptr);
    }
    return nullptr;
}

static void *fill(void *a) {
    job *J = a;
    for (int64_t z = J->th; z < J->od[0]; z += J->nth)
        for (int64_t y = 0; y < J->od[1]; y++)
            for (int64_t x = 0; x < J->od[2]; x++) {
                const int64_t u[3] = {z, y, x}; int64_t k[3]; double t[3];
                for (int d = 0; d < 3; d++) {
                    k[d] = u[d] / J->lat; if (k[d] >= J->nk[d] - 1) k[d] = J->nk[d] > 1 ? J->nk[d] - 2 : 0;
                    const int64_t a0 = node_at(J, d, k[d]), a1 = J->nk[d] > 1 ? node_at(J, d, k[d] + 1) : a0;
                    t[d] = a1 > a0 ? (double)(u[d] - a0) / (double)(a1 - a0) : 0;
                }
                double s[3] = {0, 0, 0};
                for (int c = 0; c < 8; c++) {
                    double w = 1; int64_t q[3];
                    for (int d = 0; d < 3; d++) {
                        const int b = (c >> (2 - d)) & 1; w *= b ? t[d] : 1 - t[d];
                        q[d] = k[d] + b < J->nk[d] ? k[d] + b : J->nk[d] - 1;
                    }
                    if (w == 0) continue;
                    const double *nd = J->node + 3 * ((q[0] * J->nk[1] + q[1]) * J->nk[2] + q[2]);
                    for (int d = 0; d < 3; d++) s[d] += w * nd[d];
                }
                const int64_t o = (z * J->od[1] + y) * J->od[2] + x;
                for (int l = 0; l < J->nl; l++) {
                    const aug_layer *Ly = J->L + l;
                    if (Ly->mode == AUG_NEAREST) Ly->out[o] = (uint8_t)aug_vol_nearest(Ly->src, s);
                    else { const double v = aug_vol_linear(Ly->src, s); Ly->out[o] = (uint8_t)(v <= 0 ? 0 : v >= 255 ? 255 : floor(v + .5)); }
                }
            }
    return nullptr;
}

static void run(job *base, void *(*f)(void *)) {
    const int n = base->nth; job *J = malloc(sizeof *J * (size_t)n); pthread_t *t = malloc(sizeof *t * (size_t)n);
    if (!J || !t) { base->th = 0; base->nth = 1; f(base); free(J); free(t); base->nth = n; return; }
    for (int i = 0; i < n; i++) { J[i] = *base; J[i].th = i; }
    int started = 0;
    for (int i = 1; i < n; i++) { if (pthread_create(&t[i], nullptr, f, &J[i])) break; started = i; }
    f(&J[0]);
    for (int i = 1; i <= started; i++) pthread_join(t[i], nullptr);
    for (int i = started + 1; i < n; i++) f(&J[i]);   /* (threads that failed to start: run here) */
    free(J); free(t);
}

int aug_deform_box(const deform *D, const double uo[3], const int64_t od[3], aug_layer *L, int nl, int lat, int threads) {
    if (!D || !uo || !od || (nl && !L) || lat < 1 || threads < 1) return -1;
    for (int d = 0; d < 3; d++) if (od[d] < 1) return -1;
    job J = {.D = D, .uo = uo, .od = od, .L = L, .nl = nl, .lat = lat, .nth = threads};
    for (int d = 0; d < 3; d++) J.nk[d] = (od[d] - 1 + lat - 1) / lat + 1;
    J.node = malloc(sizeof(double) * 3 * (size_t)(J.nk[0] * J.nk[1] * J.nk[2]));
    if (!J.node) return -1;
    run(&J, nodes); run(&J, fill);
    free(J.node);
    return 0;
}

void aug_deform_src_box(const deform *D, const double uo[3], const int64_t od[3], int64_t lo[3], int64_t hi[3]) {
    double l[3] = {1e300, 1e300, 1e300}, h[3] = {-1e300, -1e300, -1e300};
    const int S = 16;
    for (int f = 0; f < 6; f++) for (int a = 0; a <= S; a++) for (int b = 0; b <= S; b++) {
        const int ax = f / 2; double p[3]; int q = 0;
        for (int d = 0; d < 3; d++) {
            if (d == ax) p[d] = uo[d] + (f & 1 ? (double)(od[d] - 1) : 0);
            else p[d] = uo[d] + (double)(od[d] - 1) * (q++ ? b : a) / S;
        }
        double s[3]; deform_pull(D, p, s, nullptr);
        for (int d = 0; d < 3; d++) { l[d] = fmin(l[d], s[d]); h[d] = fmax(h[d], s[d]); }
    }
    for (int d = 0; d < 3; d++) { lo[d] = (int64_t)floor(l[d]) - 3; hi[d] = (int64_t)ceil(h[d]) + 3; }
}


/* ---- scaled deforms and the lattice sampler ---- */

typedef struct { void (*fn)(void *, int, int); void *ctx; int th, nth; } par_arg;
static void *par_tramp(void *a) { par_arg *p = a; p->fn(p->ctx, p->th, p->nth); return nullptr; }
/* fn(ctx, th, nth) for th 0..nth-1 on threads (0 on the caller; one that fails to start runs here) */
static void par(void (*fn)(void *, int, int), void *ctx, int nth) {
    pthread_t *t = malloc(sizeof *t * (size_t)nth); par_arg *A = malloc(sizeof *A * (size_t)nth); char *ok = calloc((size_t)nth, 1);
    if (!t || !A || !ok) { for (int i = 0; i < nth; i++) fn(ctx, i, nth); free(t); free(A); free(ok); return; }
    for (int i = 1; i < nth; i++) { A[i] = (par_arg){fn, ctx, i, nth}; ok[i] = !pthread_create(&t[i], nullptr, par_tramp, &A[i]); }
    fn(ctx, 0, nth);
    for (int i = 1; i < nth; i++) { if (ok[i]) pthread_join(t[i], nullptr); else fn(ctx, i, nth); }
    free(t); free(A); free(ok);
}

/* one axis of the box mean: coarse c0 + j covers fine voxels i0[j] .. i0[j] + n[j] - 1 (indices into F) with weights w[j * W + k] */
typedef struct { int64_t c0, nc; int W; int64_t *i0; int *n; float *w; } bm_axis;
static int bm_make(bm_axis *A, double fo, int64_t nf, double s) {
    const double lo = fo - .5, hi = fo + (double)nf - .5;
    A->c0 = (int64_t)ceil((lo + s / 2) / s - 1e-9); const int64_t c1 = (int64_t)floor((hi - s / 2) / s + 1e-9);
    A->nc = c1 - A->c0 + 1; A->W = (int)ceil(s) + 2;
    if (A->nc < 1) return -1;
    A->i0 = malloc(sizeof *A->i0 * (size_t)A->nc); A->n = malloc(sizeof *A->n * (size_t)A->nc); A->w = calloc((size_t)(A->nc * A->W), sizeof *A->w);
    if (!A->i0 || !A->n || !A->w) return -1;
    for (int64_t j = 0; j < A->nc; j++) {
        const double a = s * (double)(A->c0 + j) - s / 2, b = a + s;
        int64_t i = (int64_t)floor(a - fo + .5); if (i < 0) i = 0;
        A->i0[j] = i; A->n[j] = 0;
        for (; i < nf && fo + (double)i - .5 < b; i++) {
            const double ov = fmin(b, fo + (double)i + .5) - fmax(a, fo + (double)i - .5);
            if (ov <= 0) { if (A->n[j] == 0) A->i0[j] = i + 1; continue; }
            if (A->n[j] < A->W) A->w[j * A->W + A->n[j]++] = (float)(ov / s);
        }
    }
    return 0;
}
static void bm_free(bm_axis *A) { free(A->i0); free(A->n); free(A->w); }
typedef struct { const aug_vol *F; aug_vol *C; bm_axis ax[3]; int fail; } bm_job;
static void bm_run(void *a, int th, int nth) {
    bm_job *J = a; const aug_vol *F = J->F; const bm_axis *Z = &J->ax[0], *Y = &J->ax[1], *X = &J->ax[2];
    const int64_t d1 = F->d[1], d2 = F->d[2];
    float *pl = malloc(sizeof *pl * (size_t)(d1 * d2)), *row = malloc(sizeof *row * (size_t)d2);
    if (!pl || !row) { J->fail = 1; free(pl); free(row); return; }
    uint8_t *out = (uint8_t *)J->C->v;
    for (int64_t cz = th; cz < Z->nc; cz += nth) {
        for (int64_t i = 0; i < d1 * d2; i++) pl[i] = 0;
        for (int k = 0; k < Z->n[cz]; k++) {
            const float w = Z->w[cz * Z->W + k]; const uint8_t *src = F->v + (Z->i0[cz] + k) * d1 * d2;
            for (int64_t i = 0; i < d1 * d2; i++) pl[i] += w * (float)src[i];
        }
        for (int64_t cy = 0; cy < Y->nc; cy++) {
            for (int64_t x = 0; x < d2; x++) row[x] = 0;
            for (int k = 0; k < Y->n[cy]; k++) {
                const float w = Y->w[cy * Y->W + k]; const float *src = pl + (Y->i0[cy] + k) * d2;
                for (int64_t x = 0; x < d2; x++) row[x] += w * src[x];
            }
            for (int64_t cx = 0; cx < X->nc; cx++) {
                float v = 0;
                for (int k = 0; k < X->n[cx]; k++) v += X->w[cx * X->W + k] * row[X->i0[cx] + k];
                out[(cz * Y->nc + cy) * X->nc + cx] = (uint8_t)(v <= 0 ? 0 : v >= 255 ? 255 : (int)(v + .5f));
            }
        }
    }
    free(pl); free(row);
}
int aug_vol_boxmean(const aug_vol *F, double s, aug_vol *C) {
    if (!F || !C || !F->v || !(s >= 1)) return -1;
    bm_job J = {.F = F, .C = C};
    int e = 0;
    for (int d = 0; d < 3; d++) e |= bm_make(&J.ax[d], F->o[d], F->d[d], s);
    uint8_t *v = e ? nullptr : malloc((size_t)(J.ax[0].nc * J.ax[1].nc * J.ax[2].nc));
    if (v) {
        *C = (aug_vol){.v = v, .fill = F->fill};
        for (int d = 0; d < 3; d++) C->d[d] = J.ax[d].nc, C->o[d] = (double)J.ax[d].c0;
        int nth = (int)(J.ax[0].nc < 8 ? J.ax[0].nc : 8);
        par(bm_run, &J, nth);
        if (J.fail) { free(v); v = nullptr; C->v = nullptr; }
    }
    for (int d = 0; d < 3; d++) bm_free(&J.ax[d]);
    return v ? 0 : -1;
}

void aug_deform_pull_s(const deform *D, double s, const double out[3], double src[3]) {
    const double c[3] = {out[0] / s, out[1] / s, out[2] / s};
    deform_pull(D, c, src, nullptr);
    for (int d = 0; d < 3; d++) src[d] *= s;
}

void aug_deform_src_box_s(const deform *D, double s, const double uo[3], const int64_t od[3], int64_t lo[3], int64_t hi[3]) {
    double l[3] = {1e300, 1e300, 1e300}, h[3] = {-1e300, -1e300, -1e300};
    const int S = 32;
    for (int f = 0; f < 6; f++) for (int a = 0; a <= S; a++) for (int b = 0; b <= S; b++) {
        const int ax = f / 2; double p[3]; int q = 0;
        for (int d = 0; d < 3; d++) {
            if (d == ax) p[d] = uo[d] + (f & 1 ? (double)(od[d] - 1) : 0);
            else p[d] = uo[d] + (double)(od[d] - 1) * (q++ ? b : a) / S;
        }
        double x[3]; aug_deform_pull_s(D, s, p, x);
        for (int d = 0; d < 3; d++) { l[d] = fmin(l[d], x[d]); h[d] = fmax(h[d], x[d]); }
    }
    for (int d = 0; d < 3; d++) { lo[d] = (int64_t)floor(l[d]) - 4; hi[d] = (int64_t)ceil(h[d]) + 4; }
}

void aug_lattice_dims(const int64_t od[3], int lat, int64_t nk[3]) {
    if (lat < 1) lat = 1;
    for (int d = 0; d < 3; d++) { nk[d] = (od[d] - 1 + lat - 1) / lat + 1; if (nk[d] < 2) nk[d] = 2; }
}

static double lat_off(int64_t k, int64_t nk, int64_t od) { return (double)k * (double)(od - 1) / (double)(nk - 1); }

typedef struct { const deform *D; double s; const double *uo, *so; const int64_t *od, *nk; float *node; } lat_job;
static void lat_run(void *a, int th, int nth) {
    lat_job *J = a; const int64_t n = J->nk[0] * J->nk[1] * J->nk[2];
    for (int64_t i = th; i < n; i += nth) {
        const int64_t k[3] = {i / (J->nk[1] * J->nk[2]), i / J->nk[2] % J->nk[1], i % J->nk[2]};
        double p[3], x[3];
        for (int d = 0; d < 3; d++) p[d] = J->uo[d] + lat_off(k[d], J->nk[d], J->od[d]);
        aug_deform_pull_s(J->D, J->s, p, x);
        for (int d = 0; d < 3; d++) J->node[d * n + i] = (float)(x[d] - J->so[d]);
    }
}
int aug_deform_lattice(const deform *D, double s, const double uo[3], const int64_t od[3], const int64_t nk[3], const double so[3], float *node, int threads) {
    if (!D || !uo || !od || !nk || !so || !node || threads < 1 || !(s > 0)) return -1;
    for (int d = 0; d < 3; d++) if (od[d] < 1 || nk[d] < 2) return -1;
    lat_job J = {D, s, uo, so, od, nk, node};
    par(lat_run, &J, threads);
    return 0;
}

/* the align-corners blend per axis: output u at lattice cell k[u], weight t[u] of node k + 1 */
typedef struct { const float *node; const int64_t *nk, *od; const double *so; aug_layer *L; int nl; int32_t *k[3]; float *t[3]; int fail; } lb_job;
static void lb_run(void *a, int th, int nth) {
    lb_job *J = a; const int64_t nk1 = J->nk[1], nk2 = J->nk[2], n = J->nk[0] * nk1 * nk2, od1 = J->od[1], od2 = J->od[2];
    float *row = malloc(sizeof *row * 3 * (size_t)nk2);
    if (!row) { J->fail = 1; return; }
    float off[16][3];   /* per layer: so - the layer's origin (lattice coordinates -> the layer's voxel indices) */
    for (int l = 0; l < J->nl && l < 16; l++) for (int d = 0; d < 3; d++) off[l][d] = (float)(J->so[d] - J->L[l].src->o[d]);
    for (int64_t z = th; z < J->od[0]; z += nth)
        for (int64_t y = 0; y < od1; y++) {
            const int64_t kz = J->k[0][z], ky = J->k[1][y]; const float tz = J->t[0][z], ty = J->t[1][y];
            const float w00 = (1 - tz) * (1 - ty), w01 = (1 - tz) * ty, w10 = tz * (1 - ty), w11 = tz * ty;
            for (int a = 0; a < 3; a++) {
                const float *b = J->node + a * n;
                const float *r00 = b + (kz * nk1 + ky) * nk2, *r01 = r00 + nk2, *r10 = r00 + nk1 * nk2, *r11 = r10 + nk2;
                for (int64_t kx = 0; kx < nk2; kx++) row[a * nk2 + kx] = w00 * r00[kx] + w01 * r01[kx] + w10 * r10[kx] + w11 * r11[kx];
            }
            for (int64_t x = 0; x < od2; x++) {
                const int64_t kx = J->k[2][x]; const float tx = J->t[2][x];
                float p[3];
                for (int a = 0; a < 3; a++) p[a] = (1 - tx) * row[a * nk2 + kx] + tx * row[a * nk2 + kx + 1];
                const int64_t o = (z * od1 + y) * od2 + x;
                for (int l = 0; l < J->nl; l++) {
                    const aug_layer *Ly = J->L + l; const aug_vol *V = Ly->src;
                    const float q0 = p[0] + off[l][0], q1 = p[1] + off[l][1], q2 = p[2] + off[l][2];
                    if (Ly->mode == AUG_NEAREST) {
                        const int64_t i0 = (int64_t)floorf(q0 + .5f), i1 = (int64_t)floorf(q1 + .5f), i2 = (int64_t)floorf(q2 + .5f);
                        const int out = i0 < 0 || i0 >= V->d[0] || i1 < 0 || i1 >= V->d[1] || i2 < 0 || i2 >= V->d[2];
                        Ly->out[o] = out ? V->fill : V->v ? V->v[(i0 * V->d[1] + i1) * V->d[2] + i2] : 255;
                        continue;
                    }
                    const float f0 = floorf(q0), f1 = floorf(q1), f2 = floorf(q2);
                    const int64_t i0 = (int64_t)f0, i1 = (int64_t)f1, i2 = (int64_t)f2;
                    float v;
                    if (i0 >= 0 && i0 + 1 < V->d[0] && i1 >= 0 && i1 + 1 < V->d[1] && i2 >= 0 && i2 + 1 < V->d[2]) {
                        const float a0 = q0 - f0, a1 = q1 - f1, a2 = q2 - f2; const int64_t sy = V->d[2], sz = V->d[1] * V->d[2];
                        const uint8_t *c = V->v + i0 * sz + i1 * sy + i2;
                        const float x00 = c[0] + a2 * (float)(c[1] - c[0]), x01 = c[sy] + a2 * (float)(c[sy + 1] - c[sy]);
                        const float x10 = c[sz] + a2 * (float)(c[sz + 1] - c[sz]), x11 = c[sz + sy] + a2 * (float)(c[sz + sy + 1] - c[sz + sy]);
                        const float y0 = x00 + a1 * (x01 - x00), y1 = x10 + a1 * (x11 - x10);
                        v = y0 + a0 * (y1 - y0);
                    } else {
                        const double pp[3] = {(double)q0 + V->o[0], (double)q1 + V->o[1], (double)q2 + V->o[2]};
                        v = (float)aug_vol_linear(V, pp);
                    }
                    Ly->out[o] = (uint8_t)(v <= 0 ? 0 : v >= 255 ? 255 : (int)(v + .5f));
                }
            }
        }
    free(row);
}
int aug_lattice_box(const float *node, const int64_t nk[3], const double so[3], const int64_t od[3], aug_layer *L, int nl, int threads) {
    if (!node || !nk || !so || !od || (nl && !L) || nl > 16 || threads < 1) return -1;
    for (int l = 0; l < nl; l++) if (!L[l].src || !L[l].out || (!L[l].src->v && L[l].mode != AUG_NEAREST)) return -1;
    for (int d = 0; d < 3; d++) if (od[d] < 1 || nk[d] < 2) return -1;
    lb_job J = {.node = node, .nk = nk, .od = od, .so = so, .L = L, .nl = nl};
    int e = 0;
    for (int d = 0; d < 3; d++) {
        J.k[d] = malloc(sizeof *J.k[d] * (size_t)od[d]); J.t[d] = malloc(sizeof *J.t[d] * (size_t)od[d]);
        if (!J.k[d] || !J.t[d]) { e = 1; continue; }
        for (int64_t u = 0; u < od[d]; u++) {
            const double g = od[d] > 1 ? (double)u * (double)(nk[d] - 1) / (double)(od[d] - 1) : 0;
            int64_t k = (int64_t)floor(g); if (k > nk[d] - 2) k = nk[d] - 2;
            J.k[d][u] = (int32_t)k; J.t[d][u] = (float)(g - (double)k);
        }
    }
    if (!e) { par(lb_run, &J, threads); e = J.fail; }
    for (int d = 0; d < 3; d++) { free(J.k[d]); free(J.t[d]); }
    return e ? -1 : 0;
}
