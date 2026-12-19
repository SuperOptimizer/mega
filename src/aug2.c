/* mega2's augmentations at 2.4 um: aug2.h says what and how */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zstd.h>
#include "nt_data.h"
#include "aug2.h"
#include "resenc.h"

aug2_cfg aug2_cfg_default(void)
{
    return (aug2_cfg){.s = 4, .geo_p = 0, .crush_p = .5f, .elastic_p = .5f, .klo = 1.1f, .khi = 1.5f, .jlo = .25f, .jhi = .7f, .lat = 8, .max_box = 1.6,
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
    const double uo[3] = {(double)q[0], (double)q[1], (double)q[2]};
    const int64_t od[3] = {P, P, P};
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
        if (ok) {   /* (and a source box the workers can hold: squash + bends can pull from ~2 P) */
            aug_deform_src_box_s(&D, s, uo, od, g->lo, g->hi);
            for (int a = 0; a < 3; a++) ok &= (double)(g->hi[a] - g->lo[a]) <= c->max_box * (double)P;
        }
        if (!ok) deform_free(&D);
    }
    if (!ok) return 0;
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

#if __has_include("nt_sample3.h")
#include "nt_sample3.h"
/* the deformed crop on the GPU (nwc's nt_sample3, aug_lattice_box's semantics): CT trilinear (fill 0), target / confidence nearest,
   valid = the nearest source voxel inside the box; all f32 [1][1][P][P][P]. The lattice is already in box voxels (relative to g->lo). */
static void a2_sample(const aug2_geo *g, int64_t P, const aug2_in *in, nt *ct, nt *tg, nt *cf, nt *valid)
{
    const int64_t od[3] = {P, P, P}, sh[5] = {1, 1, P, P, P};
    nt L = nt_input(NT_F32, 4, (int64_t[]){3, g->nk[0], g->nk[1], g->nk[2]}, g->lat), mk;
    *ct = nt_reshape(nt_sample3(in->ct, L, od, NT_S3_LINEAR, 0, nullptr), 5, sh);
    /* (the nearest samples and the mask are whole bytes: kept as u8, a quarter of f32 when the plan stores them - P512's geo program,
       the VRAM agent 12-18) */
    *tg = a2_f(nt_cast(nt_reshape(nt_sample3(in->tg, L, od, NT_S3_NEAREST, 0, &mk), 5, sh), NT_U8));
    *valid = a2_f(nt_cast(nt_reshape(mk, 5, sh), NT_U8));
    *cf = in->cf ? a2_f(nt_cast(nt_reshape(nt_sample3(in->cf, L, od, NT_S3_NEAREST, 0, nullptr), 5, sh), NT_U8)) : nullptr;
}
#else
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
#endif

/* a per-crop value as a rank-0 input, not a constant: nwc keys a step's program by its graph, constants' values included, so a
   value baked in made every step a new program, each kept with its memory (ft2 and distill --aug grew until killed, 12-18) */
static nt a2_s(double v)
{
    const float f = (float)v;
    return nt_input(NT_F32, 0, nullptr, &f);
}
static nt a2_frac(nt v) { return nt_sub(v, nt_floor(v)); }

unsigned aug2_flip_code(const aug2_cfg *c, uint64_t seed) { return c->flips ? (unsigned)(a2_mix(seed ^ 0x666C70ull) % 32) : 0; }   /* ("flp") */
/* the cube n^3 of es-byte elements, flipped as aug2_apply's graph would: transpose(3,4) (code 8), transpose(2,3) (16), then the
   flips of code & 7 (bit 0 z, 1 y, 2 x) */
static void a2_flip_cube(void *v, int64_t n, size_t es, unsigned code)
{
    if (!(code & 31)) return;
    const size_t nb = (size_t)(n * n * n) * es;
    char *src = malloc(nb), *dst = v;
    if (!src) return;
    memcpy(src, v, nb);
    for (int64_t i0 = 0; i0 < n; i0++)
        for (int64_t i1 = 0; i1 < n; i1++)
            for (int64_t i2 = 0; i2 < n; i2++) {
                int64_t a = code & 1 ? n - 1 - i0 : i0, b = code & 2 ? n - 1 - i1 : i1, c = code & 4 ? n - 1 - i2 : i2, t;
                if (code & 16) t = a, a = b, b = t;
                if (code & 8) t = b, b = c, c = t;
                memcpy(dst + (size_t)((i0 * n + i1) * n + i2) * es, src + (size_t)((a * n + b) * n + c) * es, es);
            }
    free(src);
}
void aug2_flip_u8(uint8_t *v, int64_t P, unsigned code) { if (v) a2_flip_cube(v, P, 1, code); }
int aug2_flip_geo(aug2_geo *g, unsigned code)
{   /* (the output's flip is the lattice's: an output voxel u reads the lattice at u (nk - 1) / (P - 1), symmetric in u -> P - 1 - u) */
    if (!(code & 31) || !g->on) return 0;
    if (g->nk[0] != g->nk[1] || g->nk[1] != g->nk[2]) return -1;
    const int64_t nn = g->nk[0] * g->nk[1] * g->nk[2];
    for (int a = 0; a < 3; a++) a2_flip_cube(g->lat + a * nn, g->nk[0], sizeof *g->lat, code);
    return 0;
}

/* the noise's fixed uniform fields (a per-crop shift mod 1 makes each crop's field: the graph keeps one seed) */
enum { A2_NSEED = 0x6E6F6973 };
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
    /* every per-crop value is an input (a2_s); an augmentation that is off this crop runs at its identity values, so the step's graph
       is one of a few: RandConv off or at one of its dilations, the deform on or off */
    uint64_t r = a2_mix(seed ^ 0x696E74ull);   /* ("int") */
    nt x = nt_mul(nt_sub(nt_min(nt_max(ct, a2_s(in->norm[0])), a2_s(in->norm[1])), a2_s(in->norm[2])), a2_s(in->norm[3]));
    if (c->int_p > 0) {   /* mega ft's intensity: contrast, brightness, curvature, white noise */
        double ca = 1, cb = 0, gk = 0, sd = 0, s1 = 0, s2 = 0;
        if (a2_u(&r) < c->int_p) ca = .75 + .5 * a2_u(&r), cb = .2 * (a2_u(&r) - .5), gk = .3 * (a2_u(&r) - .5), sd = .08 * a2_u(&r), s1 = a2_u(&r), s2 = a2_u(&r);
        nt u1 = nt_clamp(nt_adds(nt_neg(a2_frac(nt_add(nt_rand(5, sh, a2_mix(A2_NSEED)), a2_s(s1)))), 1), 1e-7, 1);
        nt u2 = a2_frac(nt_add(nt_rand(5, sh, a2_mix(A2_NSEED + 1)), a2_s(s2)));
        /* (u1 = 1 - u, clamped: u + 1e-7 rounds above 1 near u = 1 in f32, and sqrt(-2 log u1) was NaN) */
        nt gn = nt_mul(nt_sqrt(nt_muls(nt_log(u1), -2)), nt_cos(nt_muls(u2, 2 * M_PI)));
        x = nt_add(nt_add(nt_mul(nt_add(x, nt_mul(nt_square(x), a2_s(gk))), a2_s(ca)), a2_s(cb)), nt_mul(gn, a2_s(sd)));
    }
    if (c->rc_p > 0) {   /* RandConv: a random 3^3 kernel at dilation rc_dlo..rc_dhi, rescaled to the crop's mean / sd, blended. Off, it
                            runs at its identity (blend 1, a centre tap, rc_dlo), so on and off are one graph: one program, not two, per dilation */
        float k[27] = {[13] = 1};
        int dl = c->rc_dlo;
        double al = 1;
        if (a2_u(&r) < c->rc_p) {
            double kn = 0, kv[27];
            for (int i = 0; i < 27; i++) kv[i] = a2_g(&r), kn += kv[i] * kv[i];
            for (int i = 0; i < 27; i++) k[i] = (float)(kv[i] / sqrt(kn));
            dl = c->rc_dlo + (int)(a2_rng(&r) % (uint64_t)(c->rc_dhi - c->rc_dlo + 1));
            al = a2_u(&r);
        }
        nt w = nt_input(NT_F32, 5, (int64_t[]){1, 1, 3, 3, 3}, k);
        nt xp = a2_pad_edge(x, dl);
        nt y = nt_conv(xp, w, nullptr, nullptr, (int[]){dl, dl, dl}, 1);
        nt m0 = a2_mean(x), q0 = nt_sqrt(nt_max(nt_sub(a2_mean(nt_square(x)), nt_square(m0)), nt_const(1e-12)));
        nt m1 = a2_mean(y), q1 = nt_sqrt(nt_max(nt_sub(a2_mean(nt_square(y)), nt_square(m1)), nt_const(1e-12)));
        nt cy = nt_add(nt_mul(nt_div(nt_sub(y, m1), q1), q0), m0);
        x = nt_add(nt_mul(x, a2_s(al)), nt_mul(cy, a2_s(1 - al)));
    }
    if (c->il_p > 0) {   /* illumination: a smooth gain field (nodes every il_cell voxels), a per-z gain on the coarse z grid */
        const int64_t G = (int64_t)fmax(2, (double)lround((double)(P - 1) / c->il_cell) + 1), G3 = G * G * G;
        const int64_t nz = (int64_t)fmax(2, ceil((double)P / c->s));
        float *gv = calloc((size_t)(G3 + P), sizeof *gv);
        double *zc = calloc((size_t)nz, sizeof *zc);
        float *zs = gv + G3;
        double a = 0;
        if (a2_u(&r) < c->il_p) {
            a = .1 + .3 * a2_u(&r);
            for (int64_t i = 0; i < G3; i++) gv[i] = (float)(2 * a2_u(&r) - 1);
            for (int64_t z = 0; z < nz; z++) zc[z] = .2 * a2_u(&r) - .1;
            for (int pass = 0; pass < 3; pass++) for (int64_t z = 1; z < nz; z++) zc[z] = .6 * zc[z - 1] + .4 * zc[z];
            for (int64_t z = 0; z < P; z++) {
                const double f = (double)z * (double)(nz - 1) / (double)(P > 1 ? P - 1 : 1);
                int64_t z0 = (int64_t)f;
                if (z0 > nz - 2) z0 = nz - 2;
                zs[z] = (float)(zc[z0] + (f - (double)z0) * (zc[z0 + 1] - zc[z0]));
            }
        }
        nt f = nt_upsample_linear(nt_input(NT_F32, 5, (int64_t[]){1, 1, G, G, G}, gv), (int64_t[]){P, P, P}, 1);
        nt zg = nt_input(NT_F32, 5, (int64_t[]){1, 1, P, 1, 1}, zs);
        free(gv), free(zc);
        nt mu = a2_mean(x);
        x = nt_add(mu, nt_mul(nt_mul(nt_sub(x, mu), nt_adds(nt_mul(f, a2_s(a)), 1)), nt_adds(zg, 1)));
    }
    if (c->inv_p > 0) {   /* inversion about the crop's mean: x + w (2 mean - 2 x), w 1 or 0 */
        const double w = a2_u(&r) < c->inv_p;
        x = nt_add(x, nt_mul(nt_muls(nt_sub(a2_mean(x), x), 2), a2_s(w)));
    }
    if (c->blank_p > 0) {   /* 1 to 3 boxes (each side 10-40 % of the crop) set to the crop's mean (always 3: the unused ones empty) */
        const int nb = a2_u(&r) < c->blank_p ? 1 + (int)(a2_rng(&r) % 3) : 0;
        nt any = nullptr;
        for (int k = 0; k < 3; k++) {
            nt inb = nullptr;
            for (int a = 0; a < 3; a++) {
                int64_t w = 0, lo = 0;
                if (k < nb) w = (int64_t)((.1 + .3 * a2_u(&r)) * (double)P), lo = (int64_t)(a2_rng(&r) % (uint64_t)(P - w + 1));
                nt ax = a2_axis(a, P), ia = nt_mul(a2_f(nt_ge(ax, a2_s((double)lo))), a2_f(nt_lt(ax, a2_s((double)(lo + w)))));
                inb = inb ? nt_mul(inb, ia) : ia;
            }
            any = any ? nt_max(any, inb) : inb;
        }
        x = nt_add(x, nt_mul(any, nt_sub(a2_mean(x), x)));
    }
    /* target and mask (mega ft's coding), then one flip / transpose for x, t and m (in the graph only if the caller did not flip the
       inputs on the host, in->flipped: the graph's 32 codes are 32 programs) */
    nt t, m;
    if (in->irt) {
        nt has = a2_f(nt_gt(tg, nt_const(0)));
        t = nt_mul(nt_muls(nt_adds(tg, -1), 1.0 / 254), has), m = has;
    } else t = nt_muls(tg, 1.0 / 255), m = nt_full(NT_F32, 5, sh, 1);
    if (cf) m = nt_mul(m, a2_f(nt_gt(cf, nt_const(0))));
    if (valid) m = nt_mul(m, valid);
    const unsigned code = in->flipped ? 0 : aug2_flip_code(c, seed);
    if (code) {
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
static int a2_flipped;   /* (aug2test: the next a2_run's inputs are flipped on the host) */
static void a2_run(const aug2_cfg *c, uint64_t seed, const aug2_geo *g, int64_t P, const int64_t d[3], const uint8_t *ct, const uint8_t *tg,
                   const uint8_t *valid, float *xo, float *to, float *mo)
{
    nt_step_begin();
    aug2_in in = {.irt = 0, .norm = {0, 255, 0, 1}, .flipped = a2_flipped};   /* (identity normalisation: x is the sampled CT) */
    in.ct = nt_input(NT_U8, 3, d, ct), in.tg = nt_input(NT_U8, 3, d, tg);
    if (valid) in.valid = nt_input(NT_U8, 3, (int64_t[]){P, P, P}, valid);
    nt x, t, m;
    aug2_apply(c, seed, g, P, &in, &x, &t, &m);
    nt_out(x, xo), nt_out(t, to), nt_out(m, mo);
    nt_step_end();
}

/* ---- mega aug2test --items: real crops of an items2 row (tsv: name ct coarse tg cf src w; "-" for none; coarse "-": the x4 box
   mean of ct, made here) through the CPU path and aug2_apply (CPU backend), dumped ---- */

static double a2_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

/* [lo, hi) of an array (zeros outside its shape; a null array: zeros) into out */
static int a2_read(nt_arr *A, const int64_t lo[3], const int64_t hi[3], uint8_t *out)
{
    const int64_t d[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    memset(out, 0, (size_t)(d[0] * d[1] * d[2]));
    if (!A) return 0;
    int64_t sh[3], a[3], b[3];
    nt_arr_shape(A, sh);
    for (int k = 0; k < 3; k++) { a[k] = lo[k] < 0 ? 0 : lo[k], b[k] = hi[k] > sh[k] ? sh[k] : hi[k]; if (b[k] <= a[k]) return 0; }
    const int64_t w[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, cr[6] = {a[0], a[1], a[2], w[0], w[1], w[2]};
    uint8_t *tmp = malloc((size_t)(w[0] * w[1] * w[2]));
    if (!tmp || nt_arr_read(A, cr, NT_D_U8, tmp)) return free(tmp), -1;
    for (int64_t z = 0; z < w[0]; z++) for (int64_t y = 0; y < w[1]; y++)
        memcpy(out + ((z + a[0] - lo[0]) * d[1] + (y + a[1] - lo[1])) * d[2] + (a[2] - lo[2]), tmp + (z * w[1] + y) * w[2], (size_t)w[2]);
    free(tmp);
    return 0;
}
static void a2_dump8(const char *dir, int k, const char *nm, const uint8_t *u, int64_t n)
{
    char fn[1024];
    snprintf(fn, sizeof fn, "%s/c%d-%s.u8.zst", dir, k, nm);
    const size_t cap = ZSTD_compressBound((size_t)n);
    void *z = malloc(cap);
    FILE *f = fopen(fn, "wb");
    if (z && f) { const size_t w = ZSTD_compress(z, cap, u, (size_t)n, 3); if (!ZSTD_isError(w)) fwrite(z, 1, w, f); }
    if (f) fclose(f);
    free(z);
}

static int a2_items(int argc, char **argv)
{
    const char *tsv = nullptr, *dir = nullptr;
    int row = 0, ncrop = 4, irt = -1, haveq = 0, k0 = 0;
    int64_t P = 256, qq[3] = {0, 0, 0};
    uint64_t seed = 1;
    aug2_cfg c = aug2_cfg_default();
    c.geo_p = 1, c.int_p = c.rc_p = c.il_p = .5f, c.blank_p = .2f;
    for (int i = 2; i < argc; i++) {
        const int more = i + 1 < argc;
        if (!strcmp(argv[i], "--items") && more) tsv = argv[++i];
        else if (!strcmp(argv[i], "--dump") && more) dir = argv[++i];
        else if (!strcmp(argv[i], "--row") && more) row = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n") && more) ncrop = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--P") && more) P = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && more) seed = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--irt") && more) irt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--geo") && more) c.geo_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--aug") && more) sscanf(argv[++i], "%f,%f,%f,%f,%f", &c.int_p, &c.rc_p, &c.il_p, &c.inv_p, &c.blank_p);
        else if (!strcmp(argv[i], "--k0") && more) k0 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--q") && more) haveq = sscanf(argv[++i], "%lld,%lld,%lld", (long long *)&qq[0], (long long *)&qq[1], (long long *)&qq[2]) == 3;
        else return fprintf(stderr, "mega aug2test --items TSV --dump DIR [--row K] [--n N] [--P P] [--seed S] [--irt 0|1] [--geo P] [--q z,y,x] [--aug INT,RC,IL,INV,BLANK] [--k0 K]\n"), 2;
    }
    if (!tsv || !dir) return fprintf(stderr, "mega aug2test --items: needs --items TSV and --dump DIR\n"), 2;
    FILE *f = fopen(tsv, "r");
    if (!f) return fprintf(stderr, "mega aug2test: cannot open %s\n", tsv), 1;
    char line[8192], nm[512] = "", ctp[2048] = "", cop[2048] = "", tgp[2048] = "", cfp[2048] = "", srcs[1024] = "", ws[64] = "", enc[32] = "";
    int r = -1;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || !strncmp(line, "name\t", 5) || line[0] == '\n') continue;
        if (++r == row) {
            sscanf(line, "%511[^\t]\t%2047[^\t]\t%2047[^\t]\t%2047[^\t]\t%2047[^\t\n]\t%1023[^\t\n]\t%63[^\t\n]\t%31[^\t\n]", nm, ctp, cop, tgp, cfp, srcs, ws, enc);
            break;
        }
    }
    fclose(f);
    if (r != row || !*cfp) return fprintf(stderr, "mega aug2test: %s has no row %d with 5+ columns\n", tsv, row), 1;
    if (*enc && strcmp(enc, "irt") && strcmp(enc, "prob")) return fprintf(stderr, "mega aug2test: %s: enc %s (irt | prob)\n", nm, enc), 1;
    if (irt < 0) irt = !strcmp(enc, "irt");   /* (the 8th column, enc: irt | prob, prob when missing; --irt overrides) */
    nt_arr *ct = nt_arr_open(ctp), *co = strcmp(cop, "-") ? nt_arr_open(cop) : nullptr, *tg = strcmp(tgp, "-") ? nt_arr_open(tgp) : nullptr,
           *cf = strcmp(cfp, "-") ? nt_arr_open(cfp) : nullptr;
    if (!ct || (strcmp(cop, "-") && !co) || (strcmp(tgp, "-") && !tg) || (strcmp(cfp, "-") && !cf))
        return fprintf(stderr, "mega aug2test: %s: open: %s\n", nm, nt_data_error()), 1;
    int64_t sh[3];
    nt_arr_shape(ct, sh);
    if (co) {   /* the coarse layer: exactly x s coarser on the same origin */
        int64_t cs[3];
        nt_arr_shape(co, cs);
        for (int a = 0; a < 3; a++)
            if (llabs(cs[a] * (int64_t)c.s - sh[a]) > (int64_t)c.s) return fprintf(stderr, "mega aug2test: %s: coarse shape %lld is not ct's %lld / %g\n", nm, (long long)cs[a], (long long)sh[a], c.s), 1;
    }
    for (int a = 0; a < 3; a++) if (sh[a] < P) return fprintf(stderr, "mega aug2test: %s is smaller than P %lld\n", nm, (long long)P), 1;
    printf("aug2test --items %s row %d (%s, %s): ct %lld %lld %lld, coarse %s, P %lld\n", tsv, row, nm, irt ? "irt" : "prob", (long long)sh[0], (long long)sh[1], (long long)sh[2], co ? "stored" : "made (x4 box mean)", (long long)P);
    const int64_t n = P * P * P, Pd[3] = {P, P, P};
    uint8_t *pc = malloc((size_t)n), *oc = malloc((size_t)n), *ot = malloc((size_t)n), *of = malloc((size_t)n), *ov = malloc((size_t)n), *u8 = malloc((size_t)n);
    float *x = malloc(sizeof *x * (size_t)n * 3), *t = x + n, *m = t + n;
    int fails = 0;
    for (int k = k0; k < k0 + ncrop; k++) {
        uint64_t sd = a2_mix(seed * 1000003u + (uint64_t)k), rq = a2_mix(sd ^ 0x71);
        int64_t q[3];
        for (int a = 0; a < 3; a++) q[a] = haveq ? qq[a] : (int64_t)(a2_rng(&rq) % (uint64_t)(sh[a] - P + 1));
        double t0 = a2_now();
        int64_t clo[3], chi[3];
        aug2_coarse_box(&c, q, P, clo, chi);
        aug_vol C;
        uint8_t *cb = nullptr;
        if (co) {
            const int64_t cd[3] = {chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]};
            if (!(cb = malloc((size_t)(cd[0] * cd[1] * cd[2]))) || a2_read(co, clo, chi, cb)) return fprintf(stderr, "mega aug2test: coarse read\n"), 1;
            const double off = (c.s - 1) / (2 * c.s);   /* (coarse voxel j averages fine [s j, s j + s): its centre is fine s j + (s - 1) / 2) */
            C = (aug_vol){cb, {cd[0], cd[1], cd[2]}, {(double)clo[0] + off, (double)clo[1] + off, (double)clo[2] + off}, 0};
        } else {
            int64_t flo[3], fhi[3];
            for (int a = 0; a < 3; a++) flo[a] = clo[a] * (int64_t)c.s, fhi[a] = chi[a] * (int64_t)c.s;
            const int64_t fd[3] = {fhi[0] - flo[0], fhi[1] - flo[1], fhi[2] - flo[2]};
            uint8_t *fb = malloc((size_t)(fd[0] * fd[1] * fd[2]));
            if (!fb || a2_read(ct, flo, fhi, fb)) return fprintf(stderr, "mega aug2test: ct read\n"), 1;
            const aug_vol Fv = {fb, {fd[0], fd[1], fd[2]}, {(double)flo[0], (double)flo[1], (double)flo[2]}, 0};
            if (aug_vol_boxmean(&Fv, c.s, &C)) return 1;
            cb = (uint8_t *)C.v;
            free(fb);
        }
        const double t1 = a2_now();
        aug2_geo g, g2;
        if (aug2_geo_make(&c, sd, &C, q, P, sh, &g) || aug2_geo_make(&c, sd, &C, q, P, sh, &g2)) return 1;
        const int64_t nn = g.on ? g.nk[0] * g.nk[1] * g.nk[2] : 0;
        const int det = g.on == g2.on && (!g.on || (!memcmp(g.lo, g2.lo, sizeof g.lo) && !memcmp(g.lat, g2.lat, sizeof *g.lat * 3 * (size_t)nn)));
        fails += !det;
        const double t2 = a2_now();
        double t3 = t2, t4 = t2;
        const int64_t phi[3] = {q[0] + P, q[1] + P, q[2] + P};
        if (a2_read(ct, q, phi, pc)) return 1;
        int64_t bd[3] = {0, 0, 0};
        if (g.on) {
            for (int a = 0; a < 3; a++) bd[a] = g.hi[a] - g.lo[a];
            const size_t nb = (size_t)(bd[0] * bd[1] * bd[2]);
            uint8_t *bc = malloc(nb), *bt = malloc(nb), *bf = cf ? malloc(nb) : nullptr;
            if (!bc || !bt || a2_read(ct, g.lo, g.hi, bc) || a2_read(tg, g.lo, g.hi, bt) || (cf && a2_read(cf, g.lo, g.hi, bf))) return 1;
            t3 = a2_now();
            if (aug2_geo_sample(&g, P, bc, bt, bf, oc, ot, of, ov, 1)) return 1;
            t4 = a2_now();
            free(bc), free(bt), free(bf);
        } else {
            memcpy(oc, pc, (size_t)n), memset(ov, 255, (size_t)n);
            if (a2_read(tg, q, phi, ot) || (cf && a2_read(cf, q, phi, of))) return 1;
            t3 = t4 = a2_now();
        }
        int64_t h[256], inside = 0;
        double prm[4];
        aug2_hist(oc, n, h);
        net_norm_hist(h, n, prm);
        for (int64_t i = 0; i < n; i++) inside += ov[i] != 0;
        nt_step_begin();
        aug2_in in = {.ct = nt_input(NT_U8, 3, Pd, oc), .tg = nt_input(NT_U8, 3, Pd, ot), .cf = cf ? nt_input(NT_U8, 3, Pd, of) : nullptr,
                      .valid = nt_input(NT_U8, 3, Pd, ov), .irt = irt, .norm = {prm[0], prm[1], prm[2], prm[3]}};
        nt xo, to, mo;
        aug2_apply(&c, sd, nullptr, P, &in, &xo, &to, &mo);
        nt_out(xo, x), nt_out(to, t), nt_out(mo, m);
        nt_step_end();
        const double t5 = a2_now();
        int fin = 1;
        for (int64_t i = 0; i < 3 * n; i++) fin &= isfinite(x[i]);
        fails += !fin;
        printf("crop %d q %lld %lld %lld: deform %s (box %lld %lld %lld, lattice %lld^3), inside %.3f, geometry deterministic %s, finite %s;"
               " coarse %.2f s, geometry %.2f s, box read %.2f s, CPU sample %.2f s (1 thread), aug2_apply %.2f s (CPU backend)\n", k, (long long)q[0], (long long)q[1],
               (long long)q[2], g.on ? "on" : "off", (long long)bd[0], (long long)bd[1], (long long)bd[2], (long long)(g.on ? g.nk[0] : 0), (double)inside / (double)n,
               det ? "yes" : "NO", fin ? "yes" : "NO", t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4);
        a2_dump8(dir, k, "plain", pc, n), a2_dump8(dir, k, "ct", oc, n), a2_dump8(dir, k, "tg", ot, n), a2_dump8(dir, k, "valid", ov, n);
        for (int64_t i = 0; i < n; i++) { const double v = 128 + 40 * x[i]; u8[i] = (uint8_t)(v <= 0 ? 0 : v >= 255 ? 255 : v + .5); }
        a2_dump8(dir, k, "x", u8, n);   /* (128 + 40 x) */
        for (int64_t i = 0; i < n; i++) u8[i] = m[i] > 0 ? (uint8_t)(t[i] * 254 + .5) : 255;
        a2_dump8(dir, k, "tm", u8, n);   /* (target 0..254 where masked in, 255 masked out) */
        aug2_geo_free(&g), aug2_geo_free(&g2), free(cb);
    }
    printf("dumps: %s/cK-{plain,ct,tg,valid,x,tm}.u8.zst (%lld^3 u8, zstd)\n%s\n", dir, (long long)P, fails ? "FAILED" : "all passed");
    free(pc), free(oc), free(ot), free(of), free(ov), free(u8), free(x);
    nt_arr_close(ct), nt_arr_close(co), nt_arr_close(tg), nt_arr_close(cf);
    return fails != 0;
}

int cmd_aug2test(int argc, char **argv)
{
    for (int i = 2; i < argc; i++) if (!strcmp(argv[i], "--items")) return a2_items(argc, argv);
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
    {   /* host flips (aug2_flip_geo / aug2_flip_u8, in->flipped) = the graph's, on the deform path and the plain one, every code seen */
        aug2_cfg cf0 = aug2_cfg_default();
        cf0.flips = 1;
        double eg = 0, eu = 0;
        int64_t ng = 0, nu = 0, codes = 0;
        const int64_t nn = g.nk[0] * g.nk[1] * g.nk[2];
        aug2_geo gf = g;
        gf.lat = malloc(sizeof *gf.lat * 3 * (size_t)nn);
        uint8_t *fc = malloc((size_t)n * 3), *fl = fc + n, *fv = fl + n;
        for (uint64_t sd = 1; codes != 0xffffffff && sd < 4000; sd++) {
            const unsigned code = aug2_flip_code(&cf0, sd);
            if ((codes >> code) & 1) continue;
            codes |= 1ll << code;
            memcpy(gf.lat, g.lat, sizeof *gf.lat * 3 * (size_t)nn);
            aug2_flip_geo(&gf, code);
            a2_flipped = 0, a2_run(&cf0, sd, &g, P, d, bc, bl, nullptr, x, t, m);
            a2_flipped = 1, a2_run(&cf0, sd, &gf, P, d, bc, bl, nullptr, x2, t2, m2);
            for (int64_t i = 0; i < n; i++) eg = fmax(eg, fabs(x[i] - x2[i])), ng += t[i] != t2[i] || m[i] != m2[i];
            memcpy(fc, rc, (size_t)n), memcpy(fl, rl, (size_t)n), memcpy(fv, rv, (size_t)n);
            aug2_flip_u8(fc, P, code), aug2_flip_u8(fl, P, code), aug2_flip_u8(fv, P, code);
            a2_flipped = 0, a2_run(&cf0, sd, nullptr, P, Pd, rc, rl, rv, x, t, m);
            a2_flipped = 1, a2_run(&cf0, sd, nullptr, P, Pd, fc, fl, fv, x2, t2, m2);
            a2_flipped = 0;
            for (int64_t i = 0; i < n; i++) eu = fmax(eu, fabs(x[i] - x2[i])), nu += t[i] != t2[i] || m[i] != m2[i];
        }
        a2_check(codes == 0xffffffff, "flip codes seen (of 32)", (double)__builtin_popcountll(codes));
        a2_check(eg <= .02 && ng <= n / 10000, "lattice flip = graph flip (max |x diff|; t / m voxels differing below)", eg);
        a2_check(eu == 0 && nu == 0, "u8 flip = graph flip (exact)", eu + (double)nu);
        free(gf.lat), free(fc);
    }
    {   /* one program for many crops: every per-crop value an input (12-18: a new program each step, kept, until out of memory) */
        typedef struct { int programs, compiles, runs; } jst;
        extern jst nwc_jit_get_stats(void);
        aug2_cfg ca = aug2_cfg_default();
        ca.int_p = ca.il_p = ca.inv_p = ca.blank_p = .5f, ca.rc_p = 0;
        a2_flipped = 1;
        a2_run(&ca, 1, nullptr, P, Pd, rc, rl, rv, x, t, m);
        const int p0 = nwc_jit_get_stats().programs;
        for (uint64_t sd = 2; sd < 14; sd++) a2_run(&ca, sd, nullptr, P, Pd, rc, rl, rv, x, t, m);
        a2_flipped = 0;
        a2_check(nwc_jit_get_stats().programs == p0, "12 crops, all but RandConv on at .5, host flips: new programs", nwc_jit_get_stats().programs - p0);
    {   /* RandConv on and off at one dilation: one program (12-18: off was its own graph, a distill variant built at ~25 s each) */
        ca = aug2_cfg_default();
        ca.int_p = ca.il_p = ca.inv_p = ca.blank_p = 0, ca.rc_p = .5f, ca.rc_dlo = ca.rc_dhi = 2;
        a2_flipped = 1;
        a2_run(&ca, 1, nullptr, P, Pd, rc, rl, rv, x, t, m);
        const int p0 = nwc_jit_get_stats().programs;
        for (uint64_t sd = 2; sd < 14; sd++) a2_run(&ca, sd, nullptr, P, Pd, rc, rl, rv, x, t, m);
        a2_flipped = 0;
        a2_check(nwc_jit_get_stats().programs == p0, "12 crops, RandConv on at .5 at one dilation: new programs", nwc_jit_get_stats().programs - p0);
    }
    }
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
