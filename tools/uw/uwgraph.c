/* uwgraph.c: villa's shared robust graph-offset solver (winding_models/_robust_graph_solver.py at 78180bea4) and the tile Z2 sign
   solver (atlas_surface/tiled_stitch.py _solve_z2_from_edges), in C. */
#include "uwgraph.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int uf_find(int *par, int a)
{
    while (par[a] != a) par[a] = par[par[a]], a = par[a];
    return a;
}

typedef struct { const double *w; } wsort_ctx;
static const double *g_sort_w;
static int by_weight_desc(const void *a, const void *b)   /* stable enough: ties by index (mergesort's order) */
{
    const int i = *(const int *)a, j = *(const int *)b;
    const double wi = g_sort_w[i], wj = g_sort_w[j];
    return wi > wj ? -1 : wi < wj ? 1 : (i > j) - (i < j);
}
static const int64_t *g_sort_deg;
static int by_deg_desc(const void *a, const void *b)
{
    const int i = *(const int *)a, j = *(const int *)b;
    return g_sort_deg[i] > g_sort_deg[j] ? -1 : g_sort_deg[i] < g_sort_deg[j] ? 1 : (i > j) - (i < j);
}

/* offsets along a maximum-weight spanning forest, each component seeded at its highest-degree node */
static void mst_init(int n, int m, const int *eu, const int *ev, const double *t, const double *w, const int64_t *deg, double *x0)
{
    int *ord = malloc(sizeof *ord * (size_t)(m > n ? m : n)), *par = malloc(sizeof *par * (size_t)n);
    int *head = malloc(sizeof *head * (size_t)n), *nxt = malloc(sizeof *nxt * 2 * (size_t)m), *to = malloc(sizeof *to * 2 * (size_t)m);
    double *dt = malloc(sizeof *dt * 2 * (size_t)m);
    int ne = 0;
    for (int i = 0; i < n; i++) par[i] = i, head[i] = -1;
    for (int i = 0; i < m; i++) ord[i] = i;
    g_sort_w = w, qsort(ord, (size_t)m, sizeof *ord, by_weight_desc);
    for (int k = 0; k < m; k++) {
        const int e = ord[k], u = eu[e], v = ev[e], ru = uf_find(par, u), rv = uf_find(par, v);
        if (ru == rv) continue;
        par[rv] = ru;
        to[ne] = v, dt[ne] = t[e], nxt[ne] = head[u], head[u] = ne++;
        to[ne] = u, dt[ne] = -t[e], nxt[ne] = head[v], head[v] = ne++;
    }
    /* python appends to each adjacency list and pops a stack: visit order does not change the values (a tree) */
    for (int i = 0; i < n; i++) ord[i] = i, x0[i] = 0;
    g_sort_deg = deg, qsort(ord, (size_t)n, sizeof *ord, by_deg_desc);
    uint8_t *vis = calloc((size_t)n, 1);
    int *st = malloc(sizeof *st * (size_t)n);
    for (int k = 0; k < n; k++) {
        const int s = ord[k];
        if (vis[s] || head[s] < 0) continue;
        int sp = 0;
        vis[s] = 1, st[sp++] = s;
        while (sp) {
            const int u = st[--sp];
            for (int e = head[u]; e >= 0; e = nxt[e])
                if (!vis[to[e]]) vis[to[e]] = 1, x0[to[e]] = x0[u] + dt[e], st[sp++] = to[e];
        }
    }
    free(ord), free(par), free(head), free(nxt), free(to), free(dt), free(vis), free(st);
}

/* Jacobi-preconditioned CG on L x = b, L = sum_e w_e (e_v - e_u)(e_v - e_u)^T + diag(p): scipy's cg (rtol on |b|, atol) */
static void cg_solve(int n, int m, const int *eu, const int *ev, const double *w, const double *p, const double *b, double *x, double rtol, double atol, int maxit)
{
    double *dg = calloc((size_t)n, sizeof *dg), *r = malloc(sizeof *r * (size_t)n), *z = malloc(sizeof *z * (size_t)n), *pp = malloc(sizeof *pp * (size_t)n),
           *q = malloc(sizeof *q * (size_t)n);
    for (int e = 0; e < m; e++) dg[eu[e]] += w[e], dg[ev[e]] += w[e];
    for (int i = 0; i < n; i++) dg[i] += p[i];
#define MATVEC(src, dst)                                                                         \
    do {                                                                                         \
        for (int i = 0; i < n; i++) dst[i] = dg[i] * src[i];                                     \
        for (int e = 0; e < m; e++) dst[eu[e]] -= w[e] * src[ev[e]], dst[ev[e]] -= w[e] * src[eu[e]]; \
    } while (0)
    double bn = 0;
    for (int i = 0; i < n; i++) bn += b[i] * b[i];
    const double tol = fmax(rtol * sqrt(bn), atol);
    MATVEC(x, q);
    double rz = 0, rn = 0;
    for (int i = 0; i < n; i++) r[i] = b[i] - q[i], z[i] = r[i] / fmax(dg[i], 1e-12), pp[i] = z[i], rz += r[i] * z[i], rn += r[i] * r[i];
    for (int it = 0; it < maxit && sqrt(rn) > tol; it++) {
        MATVEC(pp, q);
        double pq = 0;
        for (int i = 0; i < n; i++) pq += pp[i] * q[i];
        if (!(pq > 0)) break;
        const double a = rz / pq;
        double rz2 = 0;
        rn = 0;
        for (int i = 0; i < n; i++) x[i] += a * pp[i], r[i] -= a * q[i], z[i] = r[i] / fmax(dg[i], 1e-12), rz2 += r[i] * z[i], rn += r[i] * r[i];
        const double be = rz2 / rz;
        rz = rz2;
        for (int i = 0; i < n; i++) pp[i] = z[i] + be * pp[i];
    }
#undef MATVEC
    free(dg), free(r), free(z), free(pp), free(q);
}

int uw_graph_offsets(int n, int m0, const int *eu0, const int *ev0, const double *delta0, const double *w0, const double *prior, const uw_graph_cfg *c,
                     double *solved, double *residual, int64_t *degree)
{
    int *eu = malloc(sizeof *eu * (size_t)(m0 + 1)), *ev = malloc(sizeof *ev * (size_t)(m0 + 1));
    double *t = malloc(sizeof *t * (size_t)(m0 + 1)), *bw = malloc(sizeof *bw * (size_t)(m0 + 1)), *rw = malloc(sizeof *rw * (size_t)(m0 + 1));
    double *corr = calloc((size_t)n, sizeof *corr), *pw = malloc(sizeof *pw * (size_t)n), *rhs = malloc(sizeof *rhs * (size_t)n);
    if (!eu || !ev || !t || !bw || !rw || !corr || !pw || !rhs) return -1;
    int m = 0;
    for (int e = 0; e < m0; e++) {
        const int u = eu0[e], v = ev0[e];
        if (!isfinite(delta0[e]) || !isfinite(w0[e]) || !(w0[e] > 0) || u < 0 || u >= n || v < 0 || v >= n || u == v) continue;
        eu[m] = u, ev[m] = v, t[m] = delta0[e] - (prior[v] - prior[u]), bw[m] = w0[e], m++;
    }
    memset(degree, 0, sizeof *degree * (size_t)n);
    for (int e = 0; e < m; e++) degree[eu[e]]++, degree[ev[e]]++;
    for (int i = 0; i < n; i++) solved[i] = prior[i];
    if (!m) goto done;
    if (c->init_from_mst || (c->prior_weight <= 1e-4 && n > 256)) {
        mst_init(n, m, eu, ev, t, bw, degree, corr);
        for (int i = 0; i < n; i++) corr[i] = fmin(fmax(corr[i], -c->max_correction), c->max_correction);
        for (int e = 0; e < m; e++) rw[e] = bw[e] * fmin(1.0, c->huber / fmax(fabs(corr[ev[e]] - corr[eu[e]] - t[e]), 1e-12));
    } else
        for (int e = 0; e < m; e++) rw[e] = bw[e];
    for (int i = 0; i < n; i++) pw[i] = c->prior_weight;
    for (int it = 0; it < (c->iterations > 1 ? c->iterations : 1); it++) {
        memset(rhs, 0, sizeof *rhs * (size_t)n);
        for (int e = 0; e < m; e++) rhs[ev[e]] += rw[e] * t[e], rhs[eu[e]] -= rw[e] * t[e];
        cg_solve(n, m, eu, ev, rw, pw, rhs, corr, c->rtol, 1e-8, c->maxiter);
        for (int i = 0; i < n; i++) corr[i] = fmin(fmax(corr[i], -c->max_correction), c->max_correction);
        for (int e = 0; e < m; e++) rw[e] = bw[e] * fmin(1.0, c->huber / fmax(fabs(corr[ev[e]] - corr[eu[e]] - t[e]), 1e-12));
        for (int i = 0; i < n; i++) pw[i] = c->prior_weight * fmin(1.0, c->prior_huber / fmax(fabs(corr[i]), 1e-12));
    }
    for (int i = 0; i < n; i++) solved[i] = prior[i] + corr[i];
done:
    if (residual)   /* over the input edges (invalid ones: NaN) */
        for (int e = 0; e < m0; e++) {
            const int u = eu0[e], v = ev0[e];
            residual[e] = u >= 0 && u < n && v >= 0 && v < n ? solved[v] - solved[u] - delta0[e] : NAN;
        }
    free(eu), free(ev), free(t), free(bw), free(rw), free(corr), free(pw), free(rhs);
    return m;
}

int uw_z2_signs(int n, int m, const int *eu, const int *ev, const int8_t *s, const double *w, int8_t *sign)
{
    if (n <= 1) {
        for (int i = 0; i < n; i++) sign[i] = 1;
        return 0;
    }
    int *ord = malloc(sizeof *ord * (size_t)(m ? m : 1)), *par = malloc(sizeof *par * (size_t)n);
    int8_t *rel = malloc((size_t)n);
    for (int i = 0; i < n; i++) par[i] = i, rel[i] = 1;
    for (int i = 0; i < m; i++) ord[i] = i;
    g_sort_w = w, qsort(ord, (size_t)m, sizeof *ord, by_weight_desc);
    /* union-find with the sign relative to the root (path compression keeps it) */
#define FIND(x, root, sg)                                                     \
    do {                                                                       \
        int cur_ = (x), acc_ = 1;                                              \
        while (par[cur_] != cur_) acc_ *= rel[cur_], cur_ = par[cur_];         \
        root = cur_, sg = acc_;                                                \
        int y_ = (x), a2_ = acc_;                                              \
        while (par[y_] != y_) { const int nx_ = par[y_], r_ = rel[y_]; rel[y_] = (int8_t)a2_, par[y_] = cur_, a2_ *= r_, y_ = nx_; } \
    } while (0)
    for (int k = 0; k < m; k++) {
        const int e = ord[k];
        int ri, rj, si, sj;
        FIND(eu[e], ri, si);
        FIND(ev[e], rj, sj);
        if (ri != rj) par[rj] = ri, rel[rj] = (int8_t)(si * sj * s[e]);
    }
    for (int i = 0; i < n; i++) {
        int r, sg;
        FIND(i, r, sg);
        (void)r;
        sign[i] = (int8_t)sg;
    }
#undef FIND
    /* local flips maximising sum w s_ij sigma_i sigma_j (tile 0 anchored) */
    double *sc = malloc(sizeof *sc * (size_t)n);
    for (int pass = 0; pass < 10; pass++) {
        int flipped = 0;
        for (int i = 1; i < n; i++) {
            double v = 0;
            for (int e = 0; e < m; e++)
                if (eu[e] == i) v += w[e] * s[e] * sign[i] * sign[ev[e]];
                else if (ev[e] == i) v += w[e] * s[e] * sign[i] * sign[eu[e]];
            if (v < -1e-6) sign[i] = (int8_t)-sign[i], flipped = 1;
        }
        if (!flipped) break;
    }
    int fr = 0;
    for (int e = 0; e < m; e++) fr += sign[eu[e]] * sign[ev[e]] != s[e];
    free(ord), free(par), free(rel), free(sc);
    return fr;
}
