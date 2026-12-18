/* mega2's augmentations at 2.4 um: aug2.h says what and how */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
#include "aug2.h"
#include "resenc.h"

aug2_cfg aug2_cfg_default(void)
{
    return (aug2_cfg){.s = 4, .geo_p = 0, .crush_p = .5f, .elastic_p = .5f, .klo = 1.1f, .khi = 1.5f, .jlo = .25f, .jhi = .7f, .lat = 8,
                      .rc_dlo = 4, .rc_dhi = 8, .il_cell = 256, .flips = 1};
}

/* the crop's random streams: xorshift64 (mega's rng) from a splitmix of the seed and a tag */
static uint64_t a2_mix(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull, x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x ? x : 1;
}
static uint64_t a2_rng(uint64_t *s) { *s ^= *s << 13, *s ^= *s >> 7, *s ^= *s << 17; return *s; }
static double a2_u(uint64_t *s) { return (double)(a2_rng(s) >> 11) * 0x1.0p-53; }
static double a2_g(uint64_t *s) { double g = 0; for (int k = 0; k < 4; k++) g += a2_u(s); return (g - 2.0) * 1.7320508; }

void aug2_coarse_box(const aug2_cfg *c, const int64_t q[3], int64_t P, int64_t lo[3], int64_t hi[3])
{
    for (int a = 0; a < 3; a++)   /* the crop +- P / 2 (mega ft's crush margin), in coarse voxels */
        lo[a] = (int64_t)floor((double)(q[a] - P / 2) / c->s), hi[a] = (int64_t)ceil((double)(q[a] + P + P / 2) / c->s) + 1;
}

/* the dominant sheet normal of the coarse CT over the coarse cube [c0, c0 + n) (the gradient structure tensor's largest
   eigenvector, power iteration); 0 ok, 1 too little structure */
static int a2_normal(const aug_vol *V, const int64_t c0[3], int64_t n, double nr[3])
{
    double T[3][3] = {{0}};
    int64_t cnt = 0;
    const int64_t d1 = V->d[1], d2 = V->d[2];
    for (int64_t z = c0[0]; z < c0[0] + n; z++)
        for (int64_t y = c0[1]; y < c0[1] + n; y++)
            for (int64_t x = c0[2]; x < c0[2] + n; x++) {
                if (z < 1 || y < 1 || x < 1 || z >= V->d[0] - 1 || y >= d1 - 1 || x >= d2 - 1) continue;
                const int64_t i = (z * d1 + y) * d2 + x;
                const double g[3] = {(double)V->v[i + d1 * d2] - V->v[i - d1 * d2], (double)V->v[i + d2] - V->v[i - d2], (double)V->v[i + 1] - V->v[i - 1]};
                for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) T[a][b] += g[a] * g[b];
                cnt++;
            }
    if (cnt < 64 || T[0][0] + T[1][1] + T[2][2] <= 0) return 1;
    double e[3] = {.577, .577, .577};
    for (int it = 0; it < 60; it++) {
        double w[3] = {0, 0, 0};
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) w[a] += T[a][b] * e[b];
        const double l = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        if (l <= 0) return 1;
        for (int a = 0; a < 3; a++) e[a] = w[a] / l;
    }
    memcpy(nr, e, sizeof e);
    return 0;
}

int aug2_geo_make(const aug2_cfg *c, uint64_t seed, const aug_vol *coarse, const int64_t q[3], int64_t P, const int64_t shape[3], aug2_geo *g)
{
    memset(g, 0, sizeof *g);
    uint64_t r = a2_mix(seed ^ 0x67656Full);   /* ("geo") */
    if (!(a2_u(&r) < c->geo_p)) return 0;
    const double s = c->s, half = .5 * (double)(P - 1);
    const double cc[3] = {((double)q[0] + half) / s, ((double)q[1] + half) / s, ((double)q[2] + half) / s};
    const int64_t nc = (int64_t)ceil((double)P / s);
    int64_t c0[3];
    for (int a = 0; a < 3; a++) c0[a] = (int64_t)floor(cc[a] - coarse->o[a]) - nc / 2;
    double n[3];
    if (a2_normal(coarse, c0, nc, n)) return 0;
    deform_cfg dc = deform_cfg_default();
    dc.crush_p = c->crush_p, dc.elastic_p = c->elastic_p, dc.crush.klo = c->klo, dc.crush.khi = c->khi, dc.crush.jlo = c->jlo, dc.crush.jhi = c->jhi;
    const int Pc = (int)nc + 32;
    aug_ct ctx = aug_ct_for(coarse, cc, Pc);
    deform D;
    int ok = 0;
    for (int tr = 0; tr < 4 && !ok; tr++) {
        if (deform_make(&D, &dc, a2_rng(&r), cc, n, Pc, aug_ct_fn, &ctx)) return -1;
        if (!deform_on(&D)) { deform_free(&D); return 0; }   /* (neither stage drawn: the plain crop) */
        int64_t in = 0, all = 0;
        const int64_t st = P / 16 > 1 ? P / 16 : 1;
        for (int64_t z = st / 2; z < P; z += st) for (int64_t y = st / 2; y < P; y += st) for (int64_t x = st / 2; x < P; x += st) {
            const double u[3] = {(double)(q[0] + z), (double)(q[1] + y), (double)(q[2] + x)};
            double sp[3];
            aug_deform_pull_s(&D, s, u, sp);
            int inside = 1;
            for (int a = 0; a < 3; a++) inside &= sp[a] >= 0 && sp[a] <= (double)(shape[a] - 1);
            in += inside, all++;
        }
        ok = all && (double)in >= .9 * (double)all;
        if (!ok) deform_free(&D);
    }
    if (!ok) return 0;
    const double uo[3] = {(double)q[0], (double)q[1], (double)q[2]};
    const int64_t od[3] = {P, P, P};
    aug_deform_src_box_s(&D, s, uo, od, g->lo, g->hi);
    for (int a = 0; a < 3; a++) {
        if (g->lo[a] < 0) g->lo[a] = 0;
        g->hi[a]++;
        if (g->hi[a] > shape[a]) g->hi[a] = shape[a];
    }
    aug_lattice_dims(od, c->lat, g->nk);
    g->lat = malloc(sizeof *g->lat * 3 * (size_t)(g->nk[0] * g->nk[1] * g->nk[2]));
    const double so[3] = {(double)g->lo[0], (double)g->lo[1], (double)g->lo[2]};
    if (!g->lat || aug_deform_lattice(&D, s, uo, od, g->nk, so, g->lat, 1)) { deform_free(&D); free(g->lat); g->lat = nullptr; return -1; }
    deform_free(&D);
    g->on = 1;
    return 0;
}

void aug2_geo_free(aug2_geo *g) { free(g->lat); g->lat = nullptr; g->on = 0; }

int aug2_geo_sample(const aug2_geo *g, int64_t P, const uint8_t *ct, const uint8_t *tg, const uint8_t *cf, uint8_t *oct, uint8_t *otg,
                    uint8_t *ocf, uint8_t *ovalid, int threads)
{
    const int64_t d[3] = {g->hi[0] - g->lo[0], g->hi[1] - g->lo[1], g->hi[2] - g->lo[2]}, od[3] = {P, P, P};
    const aug_vol Vc = {ct, {d[0], d[1], d[2]}, {0, 0, 0}, 0}, Vt = {tg, {d[0], d[1], d[2]}, {0, 0, 0}, 0}, Vf = {cf, {d[0], d[1], d[2]}, {0, 0, 0}, 0},
                  Vm = {nullptr, {d[0], d[1], d[2]}, {0, 0, 0}, 0};
    aug_layer L[4] = {{&Vc, AUG_LINEAR, oct}, {&Vt, AUG_NEAREST, otg}, {&Vm, AUG_NEAREST, ovalid}, {&Vf, AUG_NEAREST, ocf}};
    return aug_lattice_box(g->lat, g->nk, (const double[]){0, 0, 0}, od, L, cf ? 4 : 3, threads);
}

void aug2_hist(const uint8_t *u, int64_t n, int64_t cnt[256])
{
    memset(cnt, 0, sizeof *cnt * 256);
    for (int64_t i = 0; i < n; i++) cnt[u[i]]++;
}

void aug2_geo_hist(const aug2_geo *g, const uint8_t *ct, int64_t P, int64_t cnt[256])
{
    memset(cnt, 0, sizeof *cnt * 256);
    const int64_t *nk = g->nk, nn = nk[0] * nk[1] * nk[2], d[3] = {g->hi[0] - g->lo[0], g->hi[1] - g->lo[1], g->hi[2] - g->lo[2]};
    for (int64_t z = 1; z < P; z += 4) for (int64_t y = 1; y < P; y += 4) for (int64_t x = 1; x < P; x += 4) {
        const int64_t u[3] = {z, y, x};
        int64_t k[3];
        double t[3], p[3] = {0, 0, 0};
        for (int a = 0; a < 3; a++) {
            const double gg = (double)u[a] * (double)(nk[a] - 1) / (double)(P - 1);
            k[a] = (int64_t)floor(gg);
            if (k[a] > nk[a] - 2) k[a] = nk[a] - 2;
            t[a] = gg - (double)k[a];
        }
        for (int cn = 0; cn < 8; cn++) {
            double w = 1;
            int64_t m[3];
            for (int a = 0; a < 3; a++) { const int b = (cn >> (2 - a)) & 1; m[a] = k[a] + b, w *= b ? t[a] : 1 - t[a]; }
            const int64_t i = (m[0] * nk[1] + m[1]) * nk[2] + m[2];
            for (int a = 0; a < 3; a++) p[a] += w * g->lat[a * nn + i];
        }
        int64_t j[3], in = 1;
        for (int a = 0; a < 3; a++) j[a] = (int64_t)floor(p[a] + .5), in &= j[a] >= 0 && j[a] < d[a];
        if (in) cnt[ct[(j[0] * d[1] + j[1]) * d[2] + j[2]]]++;
    }
}

/* ---- the GPU side (nt ops) ---- */

static nt a2_axis(int a, int64_t P)   /* f32 0..P-1 along spatial axis a of [1][1][P][P][P] */
{
    int64_t sh[5] = {1, 1, 1, 1, 1};
    sh[2 + a] = P;
    return nt_reshape(nt_cast(nt_arange(P), NT_F32), 5, sh);
}
/* [1][1][...] padded by e on both sides of each spatial axis with its edge values (F.pad replicate) */
static nt a2_pad_edge(nt x, int64_t e)
{
    for (int a = 2; a < 5; a++) {
        int64_t lo[5] = {0}, hi[5], sh[5];
        for (int k = 0; k < 5; k++) hi[k] = sh[k] = nt_dim(x, k);
        const int64_t n = sh[a];
        sh[a] = e;
        nt z = nt_full(NT_F32, 5, sh, 0);
        hi[a] = 1;
        nt l = nt_add(nt_slice(x, lo, hi), z);
        lo[a] = n - 1, hi[a] = n;
        nt r = nt_add(nt_slice(x, lo, hi), z);
        x = nt_concat(3, (nt[]){l, x, r}, a);
    }
    return x;
}
static nt a2_f(nt b) { return nt_cast(b, NT_F32); }
static nt a2_mean(nt x) { return nt_mean(x, 0x1f, 1); }

/* the deformed crop on the GPU: CT trilinear (zeros outside the box, aug_vol_linear's fill 0), target / confidence nearest, valid
   (the nearest source voxel inside the box), all f32 [1][1][P][P][P]. (The swap-in point for nwc's fused sampler.) */
static void a2_sample(const aug2_geo *g, int64_t P, const aug2_in *in, nt *ct, nt *tg, nt *cf, nt *valid)
{
    const int64_t d[3] = {nt_dim(in->ct, 0), nt_dim(in->ct, 1), nt_dim(in->ct, 2)}, Pd[3] = {P, P, P};
    nt L = nt_input(NT_F32, 5, (int64_t[]){1, 3, g->nk[0], g->nk[1], g->nk[2]}, g->lat);
    nt p = nt_upsample_linear(L, Pd, 1);   /* [1][3][P][P][P]: source z y x, box voxels */
    nt pa[3];
    for (int a = 0; a < 3; a++) pa[a] = nt_slice(p, (int64_t[]){0, a, 0, 0, 0}, (int64_t[]){1, a + 1, P, P, P});
    nt gx[3];   /* grid_sample's x y z, normalised to [-1, 1] (align corners) */
    for (int a = 0; a < 3; a++) gx[a] = nt_adds(nt_muls(pa[2 - a], 2.0 / (double)(d[2 - a] > 1 ? d[2 - a] - 1 : 1)), -1);
    nt grid = nt_transpose(nt_reshape(nt_concat(3, gx, 1), 3, (int64_t[]){1, 3, P * P * P}), 1, 2);   /* [1][P^3][3] */
    nt vol = nt_reshape(nt_cast(in->ct, NT_F32), 5, (int64_t[]){1, 1, d[0], d[1], d[2]});
    *ct = nt_reshape(nt_grid_sample(vol, grid, 1, NT_PAD_ZEROS), 5, (int64_t[]){1, 1, P, P, P});
    nt idx = nullptr, ok = nullptr;
    const int64_t st[3] = {d[1] * d[2], d[2], 1};
    for (int a = 0; a < 3; a++) {
        nt n = nt_floor(nt_adds(pa[a], .5));
        nt in_a = nt_mul(a2_f(nt_ge(n, nt_const(0))), a2_f(nt_le(n, nt_const((double)(d[a] - 1)))));
        ok = ok ? nt_mul(ok, in_a) : in_a;
        nt ia = nt_muls(nt_clamp(n, 0, (double)(d[a] - 1)), (double)st[a]);
        idx = idx ? nt_add(idx, ia) : ia;
    }
    idx = nt_cast(idx, NT_I32);
    const int64_t nb = d[0] * d[1] * d[2];
    *valid = ok;
    *tg = nt_mul(a2_f(nt_gather(nt_reshape(in->tg, 1, &nb), idx)), ok);
    *cf = in->cf ? nt_mul(a2_f(nt_gather(nt_reshape(in->cf, 1, &nb), idx)), ok) : nullptr;
}

void aug2_apply(const aug2_cfg *c, uint64_t seed, const aug2_geo *g, int64_t P, const aug2_in *in, nt *xo, nt *to, nt *mo)
{
    const int64_t sh[5] = {1, 1, P, P, P};
    nt ct, tg, cf = nullptr, valid = nullptr;
    if (g && g->on) a2_sample(g, P, in, &ct, &tg, &cf, &valid);
    else {
        ct = nt_reshape(a2_f(in->ct), 5, sh), tg = nt_reshape(a2_f(in->tg), 5, sh);
        if (in->cf) cf = nt_reshape(a2_f(in->cf), 5, sh);
        if (in->valid) valid = a2_f(nt_gt(nt_reshape(in->valid, 5, sh), nt_const(0)));
    }
    uint64_t r = a2_mix(seed ^ 0x696E74ull);   /* ("int") */
    nt x = nt_muls(nt_adds(nt_clamp(ct, in->norm[0], in->norm[1]), -in->norm[2]), in->norm[3]);
    if (a2_u(&r) < c->int_p) {   /* mega ft's intensity: contrast, brightness, curvature, white noise */
        const double ca = .75 + .5 * a2_u(&r), cb = .2 * (a2_u(&r) - .5), gk = .3 * (a2_u(&r) - .5), sd = .08 * a2_u(&r);
        const uint64_t ns = a2_rng(&r);
        nt u1 = nt_adds(nt_rand(5, sh, a2_mix(ns)), 1e-7), u2 = nt_rand(5, sh, a2_mix(ns + 1));
        nt gn = nt_mul(nt_sqrt(nt_muls(nt_log(u1), -2)), nt_cos(nt_muls(u2, 2 * M_PI)));
        x = nt_add(nt_adds(nt_muls(nt_add(x, nt_muls(nt_square(x), gk)), ca), cb), nt_muls(gn, sd));
    }
    if (a2_u(&r) < c->rc_p) {   /* RandConv: a random 3^3 kernel at dilation rc_dlo..rc_dhi, rescaled to the crop's mean / sd, blended */
        float k[27];
        double kn = 0, kv[27];
        for (int i = 0; i < 27; i++) kv[i] = a2_g(&r), kn += kv[i] * kv[i];
        for (int i = 0; i < 27; i++) k[i] = (float)(kv[i] / sqrt(kn));
        const int dl = c->rc_dlo + (int)(a2_rng(&r) % (uint64_t)(c->rc_dhi - c->rc_dlo + 1));
        const double al = a2_u(&r);
        nt w = nt_input(NT_F32, 5, (int64_t[]){1, 1, 3, 3, 3}, k);
        nt xp = a2_pad_edge(x, dl);
        nt y = nt_conv(xp, w, nullptr, nullptr, (int[]){dl, dl, dl}, 1);
        nt m0 = a2_mean(x), q0 = nt_sqrt(nt_max(nt_sub(a2_mean(nt_square(x)), nt_square(m0)), nt_const(1e-12)));
        nt m1 = a2_mean(y), q1 = nt_sqrt(nt_max(nt_sub(a2_mean(nt_square(y)), nt_square(m1)), nt_const(1e-12)));
        nt cy = nt_add(nt_mul(nt_div(nt_sub(y, m1), q1), q0), m0);
        x = nt_add(nt_muls(x, al), nt_muls(cy, 1 - al));
    }
    if (a2_u(&r) < c->il_p) {   /* illumination: a smooth gain field (nodes every il_cell voxels), a per-z gain on the coarse z grid */
        const int64_t G = (int64_t)fmax(2, (double)lround((double)(P - 1) / c->il_cell) + 1), G3 = G * G * G;
        const int64_t nz = (int64_t)fmax(2, ceil((double)P / c->s));
        const double a = .1 + .3 * a2_u(&r);
        float *gv = malloc(sizeof *gv * (size_t)(G3 + P));
        double *zc = malloc(sizeof *zc * (size_t)nz);
        float *zs = gv + G3;
        for (int64_t i = 0; i < G3; i++) gv[i] = (float)(2 * a2_u(&r) - 1);
        for (int64_t z = 0; z < nz; z++) zc[z] = .2 * a2_u(&r) - .1;
        for (int pass = 0; pass < 3; pass++) for (int64_t z = 1; z < nz; z++) zc[z] = .6 * zc[z - 1] + .4 * zc[z];
        for (int64_t z = 0; z < P; z++) {
            const double f = (double)z * (double)(nz - 1) / (double)(P > 1 ? P - 1 : 1);
            int64_t z0 = (int64_t)f;
            if (z0 > nz - 2) z0 = nz - 2;
            zs[z] = (float)(zc[z0] + (f - (double)z0) * (zc[z0 + 1] - zc[z0]));
        }
        nt f = nt_upsample_linear(nt_input(NT_F32, 5, (int64_t[]){1, 1, G, G, G}, gv), (int64_t[]){P, P, P}, 1);
        nt zg = nt_input(NT_F32, 5, (int64_t[]){1, 1, P, 1, 1}, zs);
        free(gv), free(zc);
        nt mu = a2_mean(x);
        x = nt_add(mu, nt_mul(nt_mul(nt_sub(x, mu), nt_adds(nt_muls(f, a), 1)), nt_adds(zg, 1)));
    }
    if (a2_u(&r) < c->inv_p) x = nt_sub(nt_muls(a2_mean(x), 2), x);   /* inversion about the crop's mean */
    if (a2_u(&r) < c->blank_p) {   /* 1 to 3 boxes (each side 10-40 % of the crop) set to the crop's mean */
        const int nb = 1 + (int)(a2_rng(&r) % 3);
        nt any = nullptr;
        for (int k = 0; k < nb; k++) {
            nt inb = nullptr;
            for (int a = 0; a < 3; a++) {
                const int64_t w = (int64_t)((.1 + .3 * a2_u(&r)) * (double)P), lo = (int64_t)(a2_rng(&r) % (uint64_t)(P - w + 1));
                nt ax = a2_axis(a, P), ia = nt_mul(a2_f(nt_ge(ax, nt_const((double)lo))), a2_f(nt_lt(ax, nt_const((double)(lo + w)))));
                inb = inb ? nt_mul(inb, ia) : ia;
            }
            any = any ? nt_max(any, inb) : inb;
        }
        x = nt_add(x, nt_mul(any, nt_sub(a2_mean(x), x)));
    }
    /* target and mask (mega ft's coding), then one flip / transpose for x, t and m */
    nt t, m;
    if (in->irt) {
        nt has = a2_f(nt_gt(tg, nt_const(0)));
        t = nt_mul(nt_muls(nt_adds(tg, -1), 1.0 / 254), has), m = has;
    } else t = nt_muls(tg, 1.0 / 255), m = nt_full(NT_F32, 5, sh, 1);
    if (cf) m = nt_mul(m, a2_f(nt_gt(cf, nt_const(0))));
    if (valid) m = nt_mul(m, valid);
    if (c->flips) {
        const unsigned code = (unsigned)(a2_rng(&r) % 32);
        nt *v[3] = {&x, &t, &m};
        for (int i = 0; i < 3; i++) {
            if (code & 8) *v[i] = nt_transpose(*v[i], 3, 4);
            if (code & 16) *v[i] = nt_transpose(*v[i], 2, 3);
            if (code & 7) *v[i] = nt_flip(*v[i], (code & 7) << 2);
        }
    }
    *xo = x, *to = t, *mo = nt_reshape(m, 4, (int64_t[]){1, P, P, P});
}

/* ---- mega aug2test: CPU-backend checks on a synthetic scroll (flat sheets, period 64 fine voxels, normal near x) ---- */

static int a2_fails;
static void a2_check(int ok, const char *what, double v) { printf("%s %-60s %g\n", ok ? "ok  " : "FAIL", what, v); a2_fails += !ok; }

static void a2_dump(const char *dir, const char *nm, const float *v, int64_t n, double lo, double hi)
{
    uint8_t *u = malloc((size_t)n);
    for (int64_t i = 0; i < n; i++) { const double q = (v[i] - lo) / (hi - lo) * 255; u[i] = (uint8_t)(q <= 0 ? 0 : q >= 255 ? 255 : q + .5); }
    char fn[1024];
    snprintf(fn, sizeof fn, "%s/%s.u8.zst", dir, nm);
    const size_t cap = ZSTD_compressBound((size_t)n);
    void *z = malloc(cap);
    FILE *f = fopen(fn, "wb");
    if (z && f) { const size_t w = ZSTD_compress(z, cap, u, (size_t)n, 3); if (!ZSTD_isError(w)) fwrite(z, 1, w, f); }
    if (f) fclose(f);
    free(z), free(u);
}

/* one aug2_apply step: x, t, m into xo, to, mo (P^3 floats each) */
static void a2_run(const aug2_cfg *c, uint64_t seed, const aug2_geo *g, int64_t P, const int64_t d[3], const uint8_t *ct, const uint8_t *tg,
                   const uint8_t *valid, float *xo, float *to, float *mo)
{
    nt_step_begin();
    aug2_in in = {.irt = 0, .norm = {0, 255, 0, 1}};   /* (identity normalisation: x is the sampled CT) */
    in.ct = nt_input(NT_U8, 3, d, ct), in.tg = nt_input(NT_U8, 3, d, tg);
    if (valid) in.valid = nt_input(NT_U8, 3, (int64_t[]){P, P, P}, valid);
    nt x, t, m;
    aug2_apply(c, seed, g, P, &in, &x, &t, &m);
    nt_out(x, xo), nt_out(t, to), nt_out(m, mo);
    nt_step_end();
}

int cmd_aug2test(int argc, char **argv)
{
    const char *dump = argc >= 4 && !strcmp(argv[2], "--dump") ? argv[3] : nullptr;
    enum { SF = 256, P = 96 };
    const int64_t shape[3] = {SF, SF, SF}, n = (int64_t)P * P * P, Pd[3] = {P, P, P};
    uint8_t *ct = malloc((size_t)SF * SF * SF), *lab = malloc((size_t)SF * SF * SF);
    for (int z = 0; z < SF; z++) for (int y = 0; y < SF; y++) for (int x = 0; x < SF; x++) {
        const double s = x + .15 * y + .05 * z, f = s / 64 - floor(s / 64);
        const int pap = f < 28.0 / 64;
        const size_t i = ((size_t)z * SF + (size_t)y) * SF + (size_t)x;
        ct[i] = (uint8_t)(pap ? 190 + (x * 7 + y * 3 + z) % 9 : 35 + (x + 2 * y + 5 * z) % 7), lab[i] = (uint8_t)(pap ? 255 : 0);
    }
    const aug_vol F = {ct, {SF, SF, SF}, {0, 0, 0}, 0};
    aug_vol C;
    if (aug_vol_boxmean(&F, 4, &C)) return 1;
    aug2_cfg c = aug2_cfg_default();
    c.geo_p = 1, c.crush_p = 1, c.elastic_p = 1, c.flips = 0;
    const int64_t q[3] = {80, 80, 80};
    aug2_geo g, g2;
    int ok = 0;
    uint64_t seed = 0;
    while (!ok && ++seed < 40) {   /* (the first seed whose deform qualifies) */
        if (aug2_geo_make(&c, seed, &C, q, P, shape, &g)) return 1;
        if (!(ok = g.on)) aug2_geo_free(&g);
    }
    a2_check(ok, "a deform qualifies (seed)", (double)seed);
    if (!ok) return 1;
    aug2_geo_make(&c, seed, &C, q, P, shape, &g2);
    const int64_t nn = g.nk[0] * g.nk[1] * g.nk[2];
    a2_check(g2.on && !memcmp(g.lo, g2.lo, sizeof g.lo) && !memcmp(g.lat, g2.lat, sizeof *g.lat * 3 * (size_t)nn), "aug2_geo_make deterministic in the seed", 0);
    /* the source boxes, the CPU sampler */
    const int64_t d[3] = {g.hi[0] - g.lo[0], g.hi[1] - g.lo[1], g.hi[2] - g.lo[2]}, nb = d[0] * d[1] * d[2];
    uint8_t *bc = malloc((size_t)nb), *bl = malloc((size_t)nb), *rc = malloc((size_t)n), *rl = malloc((size_t)n), *rv = malloc((size_t)n);
    for (int64_t z = 0; z < d[0]; z++) for (int64_t y = 0; y < d[1]; y++) {
        const size_t o = (size_t)((z * d[1] + y) * d[2]), i = (size_t)(((z + g.lo[0]) * SF + y + g.lo[1]) * SF + g.lo[2]);
        memcpy(bc + o, ct + i, (size_t)d[2]), memcpy(bl + o, lab + i, (size_t)d[2]);
    }
    a2_check(!aug2_geo_sample(&g, P, bc, bl, nullptr, rc, rl, nullptr, rv, 4), "aug2_geo_sample (CPU)", 0);
    int64_t hist[256], hn = 0;
    aug2_geo_hist(&g, bc, P, hist);
    for (int b = 0; b < 256; b++) hn += hist[b];
    a2_check(hn > n / 80, "aug2_geo_hist samples the crop (count)", (double)hn);
    float *x = malloc(sizeof *x * (size_t)n * 9), *t = x + n, *m = t + n, *x2 = m + n, *t2 = x2 + n, *m2 = t2 + n, *x3 = m2 + n, *t3 = x3 + n, *m3 = t3 + n;
    a2_run(&c, seed, &g, P, d, bc, bl, nullptr, x, t, m);   /* the GPU path (nt sampler) */
    a2_run(&c, seed, &g, P, d, bc, bl, nullptr, x2, t2, m2);
    a2_run(&c, seed, nullptr, P, Pd, rc, rl, rv, x3, t3, m3);   /* the CPU path (sampled crop + valid) */
    double ce = 0;
    int64_t le = 0, me = 0, agree = 0;
    for (int64_t i = 0; i < n; i++)
        ce = fmax(ce, fabs(x[i] - x3[i])), le += fabs(t[i] - t3[i]) > 1e-6, me += m[i] != m3[i], agree += (x[i] > 112) == (t[i] > .5);
    a2_check(ce <= .51, "nt sampler CT = CPU sampler (max |diff|, grey levels)", ce);
    a2_check(le <= n / 10000 && me <= n / 10000, "nt sampler target / mask = CPU sampler (voxels differing)", (double)(le + me));
    a2_check(!memcmp(x, x2, sizeof *x * (size_t)n * 3), "aug2_apply deterministic (two steps, same seed)", 0);
    a2_check((double)agree / (double)n > .97, "the target agrees with the pulled CT (fraction)", (double)agree / (double)n);
    {   /* net_norm_hist = net_norm on the plain crop */
        uint8_t *u = malloc((size_t)n);
        for (int64_t z = 0; z < P; z++) for (int64_t y = 0; y < P; y++) memcpy(u + (z * P + y) * P, ct + ((z + q[0]) * SF + y + q[1]) * SF + q[2], P);
        int64_t h[256];
        double prm[4];
        aug2_hist(u, n, h);
        net_norm_hist(h, n, prm);
        float *ref = malloc(sizeof *ref * (size_t)n);
        net_norm(u, n, ref);
        double e = 0;
        for (int64_t i = 0; i < n; i++) e = fmax(e, fabs(ref[i] - (fmin(fmax(u[i], prm[0]), prm[1]) - prm[2]) * prm[3]));
        a2_check(e < 1e-4, "net_norm_hist's affine = net_norm (max |diff|)", e);
        free(ref), free(u);
    }
    /* every augmentation on: finite, deterministic */
    c.int_p = c.rc_p = c.il_p = c.inv_p = c.blank_p = 1, c.flips = 1;
    a2_run(&c, seed, nullptr, P, Pd, rc, rl, rv, x, t, m);
    a2_run(&c, seed, nullptr, P, Pd, rc, rl, rv, x2, t2, m2);
    int fin = 1;
    for (int64_t i = 0; i < 3 * n; i++) fin &= isfinite(x[i]);
    a2_check(fin && !memcmp(x, x2, sizeof *x * (size_t)n * 3), "all augmentations: finite and deterministic", 0);
    if (dump) {
        float *rf = malloc(sizeof *rf * (size_t)n);
        for (int64_t i = 0; i < n; i++) rf[i] = rc[i];
        a2_dump(dump, "geo-ct", rf, n, 0, 255), a2_dump(dump, "geo-tg", t3, n, 0, 1), a2_dump(dump, "geo-valid", m3, n, 0, 1);
        a2_dump(dump, "all-x", x, n, 0, 255), a2_dump(dump, "all-t", t, n, 0, 1), a2_dump(dump, "all-m", m, n, 0, 1);
        free(rf);
        printf("     dumps (%d^3 u8, zstd) in %s\n", P, dump);
    }
    free(x), free(bc), free(bl), free(rc), free(rl), free(rv), free(ct), free(lab), free((void *)C.v);
    aug2_geo_free(&g), aug2_geo_free(&g2);
    printf("%s\n", a2_fails ? "FAILED" : "all passed");
    return a2_fails != 0;
}
