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

    printf("%s\n", fails ? "FAILED" : "all passed");
    return fails != 0;
}
