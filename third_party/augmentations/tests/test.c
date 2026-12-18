/* CPU reference tests: a synthetic scroll box (flat sheets 7 voxels thick, 16 apart, normal along x, slightly tilted) and its
   papyrus label pulled through deforms. Prints one line a check; exit 1 on any failure. */
#include "aug/volume.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
static void check(int ok, const char *what, double v) { printf("%s %-44s %g\n", ok ? "ok  " : "FAIL", what, v); fails += !ok; }

enum { S = 160, O = 96 };   /* source box S^3, output box O^3 centred in it */
static uint8_t ct[S * S * S], lab[S * S * S];

static void scene(void) {
    for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
        const double s = x + .15 * y + .05 * z, f = s / 16 - floor(s / 16);
        const int pap = f < 7.0 / 16;
        const size_t i = ((size_t)z * S + (size_t)y) * S + (size_t)x;
        ct[i] = (uint8_t)(pap ? 190 + (x * 7 + y * 3 + z) % 9 : 35 + (x + 2 * y + 5 * z) % 7);
        lab[i] = (uint8_t)(pap ? 255 : 0);
    }
}

static int make(deform *D, const deform_cfg *cfg, uint64_t seed, const aug_vol *V) {
    const double c[3] = {S / 2.0 - .5, S / 2.0 - .5, S / 2.0 - .5}, n[3] = {.05, .15, 1};
    aug_ct ctx = aug_ct_for(V, c, O + 32);
    return deform_make(D, cfg, seed, c, n, O + 32, aug_ct_fn, &ctx);
}

static void pull(const deform *D, const aug_vol *V, const aug_vol *Lv, uint8_t *oc, uint8_t *ol, int lat, int th) {
    const double uo[3] = {(S - O) / 2.0, (S - O) / 2.0, (S - O) / 2.0}; const int64_t od[3] = {O, O, O};
    aug_layer L[2] = {{V, AUG_LINEAR, oc}, {Lv, AUG_NEAREST, ol}};
    if (aug_deform_box(D, uo, od, L, 2, lat, th)) { check(0, "aug_deform_box", -1); exit(1); }
}


/* the scaled path (mega2: a deform built on a x4 coarse volume, applied to the fine one through the lattice sampler) */
enum { SF = 256, OF = 160, SC = 4 };
static uint8_t fct[SF * SF * SF], flab[SF * SF * SF];
static void scaled(void) {
    for (int z = 0; z < SF; z++) for (int y = 0; y < SF; y++) for (int x = 0; x < SF; x++) {   /* the scene x4: period 64, sheets 28 */
        const double s = x + .15 * y + .05 * z, f = s / 64 - floor(s / 64);
        const int pap = f < 28.0 / 64;
        const size_t i = ((size_t)z * SF + (size_t)y) * SF + (size_t)x;
        fct[i] = (uint8_t)(pap ? 190 + (x * 7 + y * 3 + z) % 9 : 35 + (x + 2 * y + 5 * z) % 7);
        flab[i] = (uint8_t)(pap ? 255 : 0);
    }
    const aug_vol F = {fct, {SF, SF, SF}, {0, 0, 0}, 0}, Fl = {flab, {SF, SF, SF}, {0, 0, 0}, 0};
    aug_vol C;
    if (aug_vol_boxmean(&F, SC, &C)) { check(0, "aug_vol_boxmean", -1); return; }
    /* coarse voxel j at level c covers fine [4c - 2, 4c + 2]: voxels 4c - 2 (half), 4c - 1 .. 4c + 1, 4c + 2 (half) */
    double merr = 0;
    for (int k = 0; k < 200; k++) {
        const int64_t j[3] = {3 + k % 50, 5 + k * 7 % 50, 2 + k * 13 % 50}; double sum = 0, wsum = 0;
        int64_t f[3];
        for (f[0] = 4 * (j[0] + (int64_t)C.o[0]) - 2; f[0] <= 4 * (j[0] + (int64_t)C.o[0]) + 2; f[0]++)
        for (f[1] = 4 * (j[1] + (int64_t)C.o[1]) - 2; f[1] <= 4 * (j[1] + (int64_t)C.o[1]) + 2; f[1]++)
        for (f[2] = 4 * (j[2] + (int64_t)C.o[2]) - 2; f[2] <= 4 * (j[2] + (int64_t)C.o[2]) + 2; f[2]++) {
            double w = 1; for (int d = 0; d < 3; d++) w *= f[d] == 4 * (j[d] + (int64_t)C.o[d]) - 2 || f[d] == 4 * (j[d] + (int64_t)C.o[d]) + 2 ? .5 : 1;
            sum += w * fct[(f[0] * SF + f[1]) * SF + f[2]]; wsum += w;
        }
        merr = fmax(merr, fabs(sum / wsum - C.v[(j[0] * C.d[1] + j[1]) * C.d[2] + j[2]]));
    }
    check(C.d[0] == SF / SC - 1 && merr <= .51, "boxmean x4 = the overlap-weighted mean (max error)", merr);

    deform_cfg cfg = deform_cfg_default(); cfg.crush_p = 1; cfg.elastic_p = 1;
    const int P = OF / SC + 32; const double cc[3] = {(SF - 1) / 2.0 / SC, (SF - 1) / 2.0 / SC, (SF - 1) / 2.0 / SC}, n[3] = {.05, .15, 1};
    aug_ct ctx = aug_ct_for(&C, cc, P);
    deform D; deform_make(&D, &cfg, 7, cc, n, P, aug_ct_fn, &ctx);
    check(deform_on(&D) && D.ncr, "scaled: crush on the coarse volume", D.ncr);
    const double uo[3] = {(SF - OF) / 2.0, (SF - OF) / 2.0, (SF - OF) / 2.0}; const int64_t od[3] = {OF, OF, OF};
    int64_t lo[3], hi[3]; aug_deform_src_box_s(&D, SC, uo, od, lo, hi);
    const double so[3] = {(double)lo[0], (double)lo[1], (double)lo[2]};
    int64_t nk[3]; aug_lattice_dims(od, 8, nk);
    const size_t nn = (size_t)(nk[0] * nk[1] * nk[2]);
    float *node = malloc(sizeof *node * 3 * nn), *node4 = malloc(sizeof *node * 3 * nn);
    const size_t no = (size_t)OF * OF * OF;
    uint8_t *a = malloc(no), *la = malloc(no), *b = malloc(no), *lb = malloc(no);
    aug_deform_lattice(&D, SC, uo, od, nk, so, node, 1); aug_deform_lattice(&D, SC, uo, od, nk, so, node4, 4);
    aug_layer L1[2] = {{&F, AUG_LINEAR, a}, {&Fl, AUG_NEAREST, la}}, L4[2] = {{&F, AUG_LINEAR, b}, {&Fl, AUG_NEAREST, lb}};
    aug_lattice_box(node, nk, so, od, L1, 2, 1); aug_lattice_box(node4, nk, so, od, L4, 2, 4);
    {   /* the inside mask (a NEAREST layer with no array) = the nearest source voxel inside the box */
        const aug_vol Vm = {nullptr, {SF, SF, SF}, {0, 0, 0}, 0}; aug_layer Lm[1] = {{&Vm, AUG_NEAREST, b}};
        aug_lattice_box(node, nk, so, od, Lm, 1, 2);
        size_t in = 0; for (size_t i = 0; i < no; i++) in += b[i] == 255;
        check(in > no / 2 && in <= no, "scaled: inside mask (fraction inside)", (double)in / (double)no);
    }
    aug_lattice_box(node4, nk, so, od, L4, 2, 4);
    check(!memcmp(node, node4, sizeof *node * 3 * nn) && !memcmp(a, b, no) && !memcmp(la, lb, no), "scaled: deterministic, 1 vs 4 threads", 0);
    size_t agree = 0; for (size_t i = 0; i < no; i++) agree += (a[i] > 112) == (la[i] > 127);
    check((double)agree / (double)no > .97, "scaled: label agrees with the pulled CT (fraction)", (double)agree / (double)no);
    /* the lattice (8 fine voxels) against the exact scaled pull, and the source box */
    double lm = 0, lx = 0; int cover = 1; unsigned long long r = 4242;
    for (int k = 0; k < 4000; k++) {
        int64_t u[3]; double p[3], x[3], q[3] = {0, 0, 0};
        for (int d = 0; d < 3; d++) { r = r * 6364136223846793005ull + 1442695040888963407ull; u[d] = (int64_t)((r >> 11) % OF); p[d] = uo[d] + (double)u[d]; }
        aug_deform_pull_s(&D, SC, p, x);
        for (int d = 0; d < 3; d++) cover &= x[d] >= (double)lo[d] && x[d] <= (double)hi[d];
        double g[3]; int64_t kk[3];
        for (int d = 0; d < 3; d++) { g[d] = (double)u[d] * (double)(nk[d] - 1) / (OF - 1); kk[d] = (int64_t)floor(g[d]); if (kk[d] > nk[d] - 2) kk[d] = nk[d] - 2; g[d] -= (double)kk[d]; }
        for (int c = 0; c < 8; c++) {
            double w = 1; int64_t m[3];
            for (int d = 0; d < 3; d++) { const int bb = (c >> (2 - d)) & 1; m[d] = kk[d] + bb; w *= bb ? g[d] : 1 - g[d]; }
            for (int d = 0; d < 3; d++) q[d] += w * node[(size_t)d * nn + (size_t)((m[0] * nk[1] + m[1]) * nk[2] + m[2])];
        }
        double e = 0; for (int d = 0; d < 3; d++) e += (q[d] + so[d] - x[d]) * (q[d] + so[d] - x[d]);
        e = sqrt(e); lm += e / 4000; lx = fmax(lx, e);
    }
    check(lm < 2, "scaled: lat 8 vs exact pull, mean error (fine voxels)", lm);
    printf("     (max %.3f fine voxels)\n", lx);
    check(cover, "scaled: aug_deform_src_box_s covers the pulls", (double)(hi[0] - lo[0]));
    deform_free(&D); free(node); free(node4); free(a); free(la); free(b); free(lb); free((void *)C.v);
}

int main(void) {
    scene();
    const aug_vol V = {ct, {S, S, S}, {0, 0, 0}, 0}, Lv = {lab, {S, S, S}, {0, 0, 0}, 0};
    static uint8_t a[O * O * O], b[O * O * O], la[O * O * O], lb[O * O * O];

    /* identity: every stage off */
    deform_cfg off = deform_cfg_default(); off.crush_p = 0; off.elastic_p = 0;
    deform D0; make(&D0, &off, 1, &V);
    pull(&D0, &V, &Lv, a, la, 2, 1);
    size_t bad = 0;
    for (int z = 0; z < O; z++) for (int y = 0; y < O; y++) for (int x = 0; x < O; x++) {
        const size_t s = ((size_t)(z + (S - O) / 2) * S + (size_t)(y + (S - O) / 2)) * S + (size_t)(x + (S - O) / 2);
        bad += a[((size_t)z * O + (size_t)y) * O + (size_t)x] != ct[s];
    }
    check(!deform_on(&D0) && bad == 0, "identity: off stages copy the box (bad voxels)", (double)bad);
    deform_free(&D0);

    /* a crushed + elastic deform */
    deform_cfg cfg = deform_cfg_default(); cfg.crush_p = 1; cfg.elastic_p = 1;
    deform D1, D2;
    make(&D1, &cfg, 7, &V); make(&D2, &cfg, 7, &V);
    check(deform_on(&D1) && D1.ncr, "crush and elastic on", D1.ncr);
    pull(&D1, &V, &Lv, a, la, 2, 1); pull(&D2, &V, &Lv, b, lb, 2, 4);
    check(!memcmp(a, b, sizeof a) && !memcmp(la, lb, sizeof la), "deterministic by seed, any thread count", 0);
    size_t diff = 0; for (size_t i = 0; i < sizeof a; i++) diff += a[i] != ct[i % (S * S * S)];
    check(diff > sizeof a / 4, "the deform changes the box (voxels changed)", (double)diff);

    /* CT and label consistent: the label (nearest) vs the pulled CT thresholded at the papyrus / void midpoint */
    size_t agree = 0; for (size_t i = 0; i < sizeof a; i++) agree += (a[i] > 112) == (la[i] > 127);
    check((double)agree / (double)sizeof a > .97, "label agrees with the pulled CT (fraction)", (double)agree / (double)sizeof a);

    /* the lattice: the trilinear blend of exact pulls 2 voxels apart against the exact pull at points between (source voxels) */
    double lerr = 0, lmean = 0; unsigned long long q = 99;
    for (int k = 0; k < 4000; k++) {
        double u0[3], t[3], s[3] = {0, 0, 0}, e[3];
        for (int d = 0; d < 3; d++) { q = q * 6364136223846793005ull + 1442695040888963407ull; const double v = (S - O) / 2.0 + (O - 2) * (double)(q >> 11) * 0x1.0p-53; u0[d] = 2 * floor(v / 2); t[d] = (v - u0[d]) / 2; }
        for (int c = 0; c < 8; c++) {
            double p[3], w = 1, x[3];
            for (int d = 0; d < 3; d++) { const int bb = (c >> (2 - d)) & 1; p[d] = u0[d] + 2 * bb; w *= bb ? t[d] : 1 - t[d]; }
            deform_pull(&D1, p, x, nullptr); for (int d = 0; d < 3; d++) s[d] += w * x[d];
        }
        const double p[3] = {u0[0] + 2 * t[0], u0[1] + 2 * t[1], u0[2] + 2 * t[2]}; deform_pull(&D1, p, e, nullptr);
        const double m = sqrt((s[0] - e[0]) * (s[0] - e[0]) + (s[1] - e[1]) * (s[1] - e[1]) + (s[2] - e[2]) * (s[2] - e[2]));
        lerr = fmax(lerr, m); lmean += m / 4000;
    }
    check(lmean < .5, "lat 2 vs exact pull: mean source error (voxels)", lmean);   /* (collapsed gaps: up to 1 / j) */
    printf("     (max %.3f voxels)\n", lerr);


    /* s = 1, lat 1: the lattice sampler against aug_deform_box lat 1 (the same pulls; f32 vs f64 rounding only) */
    {
        const double uo1[3] = {(S - O) / 2.0, (S - O) / 2.0, (S - O) / 2.0}, so1[3] = {0, 0, 0}; const int64_t od1[3] = {O, O, O}, nk1[3] = {O, O, O};
        float *nd = malloc(sizeof *nd * 3 * O * O * O);
        aug_deform_lattice(&D1, 1, uo1, od1, nk1, so1, nd, 4);
        aug_layer L[2] = {{&V, AUG_LINEAR, b}, {&Lv, AUG_NEAREST, lb}};
        aug_lattice_box(nd, nk1, so1, od1, L, 2, 4);
        pull(&D1, &V, &Lv, a, la, 1, 4);
        size_t dl = 0, dc = 0; for (size_t i = 0; i < sizeof a; i++) dl += la[i] != lb[i], dc += abs(a[i] - b[i]) > 1;
        check(dl < sizeof a / 10000 && dc == 0, "lattice sampler (s 1, lat 1) = aug_deform_box lat 1 (label diffs)", (double)dl);
        free(nd);
    }

    /* the crush map: push inverts pull; the Jacobian determinant stays positive */
    unsigned long long r = 12345; double err = 0, jmin = 1e9;
    for (int k = 0; k < 2000; k++) {
        double u[3], x[3], v[3], j;
        for (int d = 0; d < 3; d++) { r = r * 6364136223846793005ull + 1442695040888963407ull; u[d] = (O + 32) * (.25 + .5 * (double)(r >> 11) * 0x1.0p-53); }
        crush_pull(&D1.m, u, x, &j); crush_push(&D1.m, x, v);
        for (int d = 0; d < 3; d++) err = fmax(err, fabs(v[d] - u[d]));
        double s[3], jd; deform_pull(&D1, u, s, &jd); jmin = fmin(jmin, fmin(j, jd));
    }
    check(err < 1e-6, "crush_push(crush_pull(u)) = u (max error, voxels)", err);
    check(jmin > 0, "Jacobian determinant > 0 (min over 2000 points)", jmin);

    /* the source box covers every pull */
    int64_t lo[3], hi[3]; const double uo[3] = {(S - O) / 2.0, (S - O) / 2.0, (S - O) / 2.0}; const int64_t od[3] = {O, O, O};
    aug_deform_src_box(&D1, uo, od, lo, hi);
    int cover = 1;
    for (int k = 0; k < 500; k++) {
        double p[3], s[3];
        for (int d = 0; d < 3; d++) { r = r * 6364136223846793005ull + 1442695040888963407ull; p[d] = uo[d] + (O - 1) * (double)(r >> 11) * 0x1.0p-53; }
        deform_pull(&D1, p, s, nullptr);
        for (int d = 0; d < 3; d++) cover &= s[d] >= (double)lo[d] && s[d] <= (double)hi[d];
    }
    check(cover, "aug_deform_src_box covers the pulls", (double)(hi[0] - lo[0]));
    deform_free(&D1); deform_free(&D2);

    scaled();
    printf("%s\n", fails ? "FAILED" : "all passed");
    return fails != 0;
}
