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
