/* timing of the scaled path at mega2's crop size: bench [P=512] [threads=8] [lat=8]. A synthetic fine source (sheets period 64)
   of (P * 1.25)^3, its x4 box mean, a crush + elastic deform on it, the lattice, and the CPU sampler (CT linear + label nearest). */
#include "aug/volume.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

int main(int argc, char **argv) {
    const int64_t P = argc > 1 ? atoll(argv[1]) : 512; const int th = argc > 2 ? atoi(argv[2]) : 8, lat = argc > 3 ? atoi(argv[3]) : 8;
    const int64_t SF = P + P / 4; const size_t nf = (size_t)(SF * SF * SF), no = (size_t)(P * P * P);
    uint8_t *ct = malloc(nf), *lab = malloc(nf), *oc = malloc(no), *ol = malloc(no);
    if (!ct || !lab || !oc || !ol) return 1;
    for (int64_t z = 0; z < SF; z++) for (int64_t y = 0; y < SF; y++) for (int64_t x = 0; x < SF; x++) {
        const double s = (double)x + .15 * (double)y + .05 * (double)z, f = s / 64 - floor(s / 64); const int pap = f < 28.0 / 64;
        const size_t i = (size_t)((z * SF + y) * SF + x);
        ct[i] = (uint8_t)(pap ? 190 + (x * 7 + y * 3 + z) % 9 : 35 + (x + 2 * y + 5 * z) % 7); lab[i] = (uint8_t)(pap ? 255 : 0);
    }
    const aug_vol F = {ct, {SF, SF, SF}, {0, 0, 0}, 0}, Fl = {lab, {SF, SF, SF}, {0, 0, 0}, 0};
    double t0 = now(); aug_vol C; if (aug_vol_boxmean(&F, 4, &C)) return 1;
    const double tb = now() - t0;
    deform_cfg cfg = deform_cfg_default(); cfg.crush_p = 1; cfg.elastic_p = 1;
    const int Pc = (int)(P / 4) + 32; const double cc[3] = {(double)(SF - 1) / 8, (double)(SF - 1) / 8, (double)(SF - 1) / 8}, n[3] = {.05, .15, 1};
    aug_ct ctx = aug_ct_for(&C, cc, Pc); deform D;
    t0 = now(); deform_make(&D, &cfg, 7, cc, n, Pc, aug_ct_fn, &ctx); const double tm = now() - t0;
    const double uo[3] = {(double)(SF - P) / 2, (double)(SF - P) / 2, (double)(SF - P) / 2}; const int64_t od[3] = {P, P, P};
    int64_t lo[3], hi[3]; t0 = now(); aug_deform_src_box_s(&D, 4, uo, od, lo, hi); const double ts = now() - t0;
    const double so[3] = {(double)lo[0], (double)lo[1], (double)lo[2]}; int64_t nk[3]; aug_lattice_dims(od, lat, nk);
    float *node = malloc(sizeof *node * 3 * (size_t)(nk[0] * nk[1] * nk[2]));
    t0 = now(); aug_deform_lattice(&D, 4, uo, od, nk, so, node, th); const double tl = now() - t0;
    aug_layer L[2] = {{&F, AUG_LINEAR, oc}, {&Fl, AUG_NEAREST, ol}};
    t0 = now(); aug_lattice_box(node, nk, so, od, L, 2, th); const double tx = now() - t0;
    printf("P %lld threads %d lat %d: boxmean %.3f s (coarse %lld^3), deform_make %.3f s (crush %d), src_box %.3f s (%lld^3), lattice %.3f s (%lld^3 nodes), "
           "CPU sampler CT+label %.3f s\n", (long long)P, th, lat, tb, (long long)C.d[0], tm, D.ncr, ts, (long long)(hi[0] - lo[0] + 1), tl, (long long)nk[0], tx);
    return 0;
}
