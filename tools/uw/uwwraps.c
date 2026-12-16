/* uw wraps PHASE NZ NY NX UMB OUTDIR [--i16] [--org Z,Y,X] [--step 2] [--um 9.596] [--native 4] [--ct ZARR] [--k0 K --k1 K]
   One tifxyz per wrap from `uw sync`'s half-resolution phase (NZ x NY x NX: half of the box, f32 or --i16; --org: the box's
   origin in the CT level's voxels, e.g. level 2) and its umbilicus curve (UMB: lines z y x, box voxels). WSM's phase is a sheet index
   with a branch cut at theta 0 (+x): wrap k is the level set s phi = k over theta' in [0, 2 pi) (s so that it grows outward; the
   jump across the cut, about one turn, is reported as a check). Rows every --step half-res
   voxels in z, columns every --step / r_k in theta (r_k the wrap's median radius), each vertex the first root of U = k along the ray
   from the umbilicus (linear between half-res samples of a 0.5-voxel march). tifxyz: OUTDIR/wNNN/{x,y,z}.tif (NNN = the wrap's U + 500) (float32, CT-level
   voxel units times --native, i.e. level-0 voxels by default for level 2; -1 where no root) + meta.json (scale, voxel_size_um).
   With --ct (the CT array at the box's level): each wrap rendered to OUTDIR/wNNN.pgm, --up pixels per vertex step (the vertex grid
   interpolated bilinearly; the CT trilinear, mean over +-1 voxel along the ray; --depth D: the brightest such mean within +-D
   voxels along the ray, which snaps a root that missed the sheet back onto it), and OUTDIR/strip.pgm: every wrap side by side,
   inner to outer (the unrolled scroll), downsampled --strip-ds times (default: to at most 60000 px wide). --cutw W: within W
   half-res voxels of arc either side of the cut the phase's turn step is moved exactly onto the cut (0: as the sync left it, a few
   degrees off, which closes each wrap into a ring with a one-sheet tear inside), so wrap k ends where wrap k + 1 starts.
   --reroot T: each vertex moved along its ray to the CT ridge within its phase band, at most T voxels; --reroot-sigma S: the ridge
   offsets taken as a smooth field instead (a 5x5 median against outliers, a Gaussian of S vertices along u and v, clamped to T, kept
   in the band), so the surface stays a smooth sheet; --reroot-snap D: then each vertex once more to the ridge within D voxels.
   --empty T (with --reroot): per vertex the brightest CT mean of 3 in its band window goes to wNNN/conf.tif and wNNN/mask.tif (1: at
   least T, on the sheet; 0: dim, delaminated, a gap), the render shows mask 0 at half brightness, and only vertices whose window is
   all zero (air outside the masked volume) are dropped; the on-page report gives both shares per wrap. After rendering, the on-page report per wrap: ridge contrast, off-sheet share,
   band distance, re-root moves and the grid distortion (s1/s2 of the vertex grid's Jacobian). */
#include "uwzarr.h"
#include "uwio.h"
#include "uwpar.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static double wsec(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static int64_t PN[3];
static const float *PF;
static const int16_t *PI;
static double ph(int64_t z, int64_t y, int64_t x)   /* NaN outside / without CT */
{
    if (z < 0 || y < 0 || x < 0 || z >= PN[0] || y >= PN[1] || x >= PN[2]) return NAN;
    const size_t i = ((size_t)z * (size_t)PN[1] + (size_t)y) * (size_t)PN[2] + (size_t)x;
    if (PI) return PI[i] == INT16_MIN ? NAN : PI[i] / 128.0;
    return PF[i];
}
static double ph_lin(double z, double y, double x)   /* trilinear; NaN if a corner is */
{
    const int64_t z0 = (int64_t)floor(z), y0 = (int64_t)floor(y), x0 = (int64_t)floor(x);
    const double fz = z - z0, fy = y - y0, fx = x - x0;
    double v = 0;
    for (int c = 0; c < 8; c++) {
        const double w = (c & 4 ? fz : 1 - fz) * (c & 2 ? fy : 1 - fy) * (c & 1 ? fx : 1 - fx);
        if (w == 0) continue;
        const double s = ph(z0 + (c >> 2 & 1), y0 + (c >> 1 & 1), x0 + (c & 1));
        if (!(s == s)) return NAN;
        v += w * s;
    }
    return v;
}
static int nc;
static double (*CV)[3];
static void umb(double z, double *y, double *x)   /* box voxels */
{
    if (z <= CV[0][0] || nc == 1) { *y = CV[0][1], *x = CV[0][2]; return; }
    for (int i = 1; i < nc; i++)
        if (z <= CV[i][0]) {
            const double t = (z - CV[i - 1][0]) / fmax(CV[i][0] - CV[i - 1][0], 1e-9);
            *y = CV[i - 1][1] + t * (CV[i][1] - CV[i - 1][1]), *x = CV[i - 1][2] + t * (CV[i][2] - CV[i - 1][2]);
            return;
        }
    *y = CV[nc - 1][1], *x = CV[nc - 1][2];
}
static double CUTW = 160;   /* --cutw: arc (half-res voxels) either side of the cut over which the phase is unwrapped across rays */

static int cmpd2(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static int tiff_f32(const char *path, const float *v, int w, int h)   /* baseline TIFF, one strip, uncompressed float32 */
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const uint32_t nb = (uint32_t)w * (uint32_t)h * 4, ifd = 8 + nb;
    uint8_t hd[8] = {'I', 'I', 42, 0};
    memcpy(hd + 4, &ifd, 4);
    fwrite(hd, 1, 8, f), fwrite(v, 4, (size_t)w * (size_t)h, f);
    struct { uint16_t tag, type; uint32_t cnt, val; } e[] = {
        {256, 4, 1, (uint32_t)w}, {257, 4, 1, (uint32_t)h}, {258, 3, 1, 32}, {259, 3, 1, 1}, {262, 3, 1, 1},
        {273, 4, 1, 8},           {277, 3, 1, 1},           {278, 4, 1, (uint32_t)h}, {279, 4, 1, nb}, {339, 3, 1, 3}};
    const uint16_t n = sizeof e / sizeof e[0];
    const uint32_t z = 0;
    fwrite(&n, 2, 1, f);
    for (int i = 0; i < n; i++) fwrite(&e[i], 12, 1, f);
    fwrite(&z, 4, 1, f);
    return fclose(f);
}
static int pgm(const char *path, const uint8_t *v, int w, int h)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fprintf(f, "P5\n%d %d\n255\n", w, h);
    fwrite(v, 1, (size_t)w * (size_t)h, f);
    return fclose(f);
}

typedef struct { int k, w, h; float *z, *y, *x, *off; float *conf; double rmed; } wrap;   /* conf (--empty): per vertex the brightest CT mean of 3 in its band window, -1 unknown */   /* off: the re-root's ridge offset per vertex (--reroot-sigma) */

typedef struct { int R, TH, kmin, kmax; double step, rmax, d, s; float *rad; } rayjob;
static void ray_row(int64_t row_, void *p)   /* one row of rays: the roots of every integer U along each. The sync puts the
                                                turn step at tile edges near the cut, a few degrees off it, which would close
                                                each wrap into a ring with a one-sheet tear inside; so within --cutw of arc either
                                                side of the cut the phase is unwrapped ray to ray at each radius (rays are at most
                                                --step apart there), walking towards the cut from either side, which puts the
                                                step exactly on it and wrap k's end on wrap k + 1's start */
{
    const rayjob *J = p;
    const int row = (int)row_, R = J->R, TH = J->TH, kmin = J->kmin, kmax = J->kmax;
    const double step = J->step, rmax = J->rmax, s = J->s;
    float *rad = J->rad;
    const double z = row * step;
    double uy, ux;
    umb(z, &uy, &ux);
    const int nr = (int)((rmax - 1) / 0.5) + 1, T6 = TH / 6;
    double *pa = malloc(sizeof *pa * (size_t)nr * 3), *pv = pa + nr, *cr = pv + nr;
    for (int pass = 0; pass < 3; pass++) {   /* 0: the rays away from the cut; 1: towards it from theta 60 deg; 2: from 300 deg */
        int t = pass == 0 ? T6 : pass == 1 ? T6 : TH - T6 - 1;
        const int tend = pass == 0 ? TH - T6 : pass == 1 ? -1 : TH, dt = pass == 2 ? 1 : pass == 1 ? -1 : 1;
        if (pass) {   /* the reference ray just outside the window, uncorrected */
            const double th = 2 * M_PI * (t + 0.5) / TH;
            for (int i = 0; i < nr; i++) pv[i] = ph_lin(z, uy + (1 + 0.5 * i) * sin(th), ux + (1 + 0.5 * i) * cos(th)), cr[i] = 0;   /* pv: the reference, cr: arc since it */
            t += dt;
        }
        for (; t != tend; t += dt) {
            const double th = 2 * M_PI * (t + 0.5) / TH, sn = sin(th), cs = cos(th), dc = pass == 1 ? th : 2 * M_PI - th;
            for (int i = 0; i < nr; i++) {
                const double r = 1 + 0.5 * i, ph = ph_lin(z, uy + r * sn, ux + r * cs);
                pa[i] = ph;
                if (pass && CUTW > 0) {   /* against a reference 2-4 voxels of arc back: trilinear spreads the step over a voxel,
                                             i.e. over several rays, each step too small to round to a turn */
                    if (r * dc >= CUTW || !(pv[i] == pv[i])) pv[i] = ph, cr[i] = 0;
                    else {
                        if (ph == ph) pa[i] = ph + round(pv[i] - ph);
                        cr[i] += r * 2 * M_PI / TH;
                        if (cr[i] >= 2 && pa[i] == pa[i]) pv[i] = pa[i], cr[i] = 0;
                    }
                }
            }
            double pu = NAN, pr = 0;
            for (int i = 0; i < nr; i++) {
                const double r = 1 + 0.5 * i;
                if (!(pa[i] == pa[i])) { pu = NAN; continue; }
                const double U = s * pa[i];
                if (pu == pu && fabs(U - pu) < 0.5) {   /* a crossing of an integer between the samples (no jumps over half a turn) */
                    const double lo = fmin(U, pu), hi = fmax(U, pu);
                    for (int k = (int)ceil(lo); k <= (int)floor(hi) && k <= kmax; k++) {
                        if (k < kmin || (k == hi && k == lo)) continue;
                        float *o = &rad[((size_t)(k - kmin) * (size_t)R + (size_t)row) * (size_t)TH + (size_t)t];
                        if (!(*o == *o)) *o = (float)(pr + (k - pu) / (U - pu) * (r - pr));
                    }
                }
                pu = U, pr = r;
            }
        }
    }
    free(pa);
}

typedef struct { _Atomic long long n, off, ch[257], bh[51], mv, ms, emp, dim; } opst;   /* per wrap, on-page: vertices, off-sheet, contrast and band-distance histograms, re-root moves */
typedef struct { wrap *W; uint8_t **img; int nw, up, r0, r1, R, depth, reroot; double nat, sgn, sig, empty; _Atomic long long *moved; const long long *org; const uint8_t *slab; int64_t za, zb, ylo, ny, xlo, nx; opst *op; } rjob;
static double ct_lin(const rjob *J, double z, double y, double x)   /* trilinear CT (CT-level voxel centres at integers); -1 outside the slab */
{
    z -= (double)J->za, y -= (double)J->ylo, x -= (double)J->xlo;
    const int64_t z0 = (int64_t)floor(z), y0 = (int64_t)floor(y), x0 = (int64_t)floor(x);
    if (z0 < 0 || y0 < 0 || x0 < 0 || z0 + 1 >= J->zb - J->za || y0 + 1 >= J->ny || x0 + 1 >= J->nx) return -1;
    const double fz = z - (double)z0, fy = y - (double)y0, fx = x - (double)x0;
    double v = 0;
    for (int c = 0; c < 8; c++)
        v += (c & 4 ? fz : 1 - fz) * (c & 2 ? fy : 1 - fy) * (c & 1 ? fx : 1 - fx) *
             J->slab[((size_t)(z0 + (c >> 2 & 1)) * (size_t)J->ny + (size_t)(y0 + (c >> 1 & 1))) * (size_t)J->nx + (size_t)(x0 + (c & 1))];
    return v;
}
static void reroot_row(int64_t q, void *p)   /* one vertex row of every wrap: the root moved along its ray to the CT ridge (the
                                                brightest mean of 3) within the wrap's own phase band, |s phi - k| < 0.5, at most
                                                --reroot voxels away, walking out from the root and stopping where the band ends */
{
    const rjob *J = p;
    const int row = J->r0 + (int)q;
    long long mv = 0, dsum = 0;
    for (int i = 0; i < J->nw; i++) {
        wrap *w = &J->W[i];
        for (int j = 0; j < w->w; j++) {
            const size_t o = (size_t)row * (size_t)w->w + (size_t)j;
            if (w->z[o] < 0) continue;
            const double zz = w->z[o] / J->nat, yy = w->y[o] / J->nat, xx = w->x[o] / J->nat;   /* CT-level units, centres at +0.5 */
            double uy, ux;
            umb((zz - (double)J->org[0] - 0.5) / 2, &uy, &ux);
            double ry = yy - (2 * uy + 0.5 + (double)J->org[1]), rx = xx - (2 * ux + 0.5 + (double)J->org[2]);
            const double rl = fmax(hypot(ry, rx), 1e-6);
            ry /= rl, rx /= rl;
            double best = -1, bt = 0;
            for (int dir = -1; dir <= 1; dir += 2)
                for (double t = dir > 0 ? 0.5 : 0; t <= J->reroot; t += 0.5) {
                    const double y = yy + dir * t * ry, x = xx + dir * t * rx;
                    const double ph = ph_lin((zz - (double)J->org[0] - 0.5) / 2, (y - (double)J->org[1] - 0.5) / 2, (x - (double)J->org[2] - 0.5) / 2);
                    if (!(ph == ph) || fabs(J->sgn * ph - w->k) >= 0.5) break;   /* left the wrap's band */
                    double v = 0;
                    int nv = 0;
                    for (int u = -1; u <= 1; u++) {
                        const double c = ct_lin(J, zz - 0.5, y + u * ry - 0.5, x + u * rx - 0.5);
                        if (c >= 0) v += c, nv++;
                    }
                    if (nv == 3 && v / 3 > best) best = v / 3, bt = dir * t;
                }
            if (J->empty > 0 && best >= 0) {   /* --empty: the window's brightest mean of 3 kept as the vertex's confidence; under 1 (the
                                                  masked volume's zero: air past the outer surface) the vertex is dropped */
                if (w->conf) w->conf[o] = (float)best;
                if (best < 1) {
                    w->z[o] = w->y[o] = w->x[o] = -1;
                    if (J->op) J->op[i].emp++;
                    continue;
                }
                if (best < J->empty && J->op) J->op[i].dim++;
            }
            if (J->sig > 0) { w->off[o] = best >= 0 ? (float)bt : NAN; continue; }   /* smoothed and applied after the pass */
            if (best >= 0 && bt != 0 && J->op) J->op[i].mv++, J->op[i].ms += llround(fabs(bt) * 2);
            if (best >= 0 && bt != 0) {
                w->y[o] = (float)((yy + bt * ry) * J->nat), w->x[o] = (float)((xx + bt * rx) * J->nat), mv++, dsum += llround(fabs(bt) * 2);
            }
        }
    }
    J->moved[0] += mv, J->moved[1] += dsum;
}

static void onpage_row(int64_t q, void *p)   /* uw judge's on-page group for one vertex row: per vertex (every 2nd), the ridge contrast
                                                (the CT mean of 3 along the ray at the vertex minus the mean of the same at +-8 voxels,
                                                the gaps between sheets), off-sheet when it is negative, and the distance to the wrap's
                                                band centre |s phi - k| (turns) at the vertex */
{
    const rjob *J = p;
    const int row = J->r0 + (int)q;
    for (int i = 0; i < J->nw; i++) {
        const wrap *w = &J->W[i];
        for (int j = 0; j < w->w; j += 2) {
            const size_t o = (size_t)row * (size_t)w->w + (size_t)j;
            if (w->z[o] < 0) continue;
            const double zz = w->z[o] / J->nat, yy = w->y[o] / J->nat, xx = w->x[o] / J->nat;
            double uy, ux;
            umb((zz - (double)J->org[0] - 0.5) / 2, &uy, &ux);
            double ry = yy - (2 * uy + 0.5 + (double)J->org[1]), rx = xx - (2 * ux + 0.5 + (double)J->org[2]);
            const double rl = fmax(hypot(ry, rx), 1e-6);
            ry /= rl, rx /= rl;
            double m[3];
            int ok = 1;
            for (int a = 0; a < 3 && ok; a++) {
                const double t = (a - 1) * 8.0;
                double v = 0;
                for (int u = -1; u <= 1; u++) {
                    const double c = ct_lin(J, zz - 0.5, yy + (t + u) * ry - 0.5, xx + (t + u) * rx - 0.5);
                    if (c < 0) { ok = 0; break; }
                    v += c;
                }
                m[a] = v / 3;
            }
            if (!ok) continue;
            const double con = m[1] - 0.5 * (m[0] + m[2]);
            const double ph = ph_lin((zz - (double)J->org[0] - 0.5) / 2, (yy - (double)J->org[1] - 0.5) / 2, (xx - (double)J->org[2] - 0.5) / 2);
            opst *st = &J->op[i];
            st->n++, st->off += con < 0, st->ch[(int)fmin(256, fmax(0, lround(con) + 128))]++;
            if (ph == ph) st->bh[(int)fmin(50, fabs(J->sgn * ph - w->k) * 100)]++;
        }
    }
}

static void render_row(int64_t q, void *p)   /* one pixel row of every wrap: the vertex grid interpolated bilinearly, the CT averaged over +-1 voxel along the ray */
{
    const rjob *J = p;
    const int up = J->up;
    const int64_t pr = (int64_t)J->r0 * up + q;
    const double fr = ((double)pr + 0.5) / up - 0.5;
    int ra = (int)floor(fr);
    double tr = fr - ra;
    if (ra < 0) ra = 0, tr = 0;
    if (ra >= J->R - 1) ra = J->R - 1, tr = 0;
    const int rb = ra + 1 < J->R ? ra + 1 : ra;
    for (int i = 0; i < J->nw; i++) {
        const wrap *w = &J->W[i];
        const int64_t iw = (int64_t)w->w * up;
        for (int64_t pc = 0; pc < iw; pc++) {
            const double fc = ((double)pc + 0.5) / up - 0.5;
            int ca = (int)floor(fc);
            double tc = fc - ca;
            if (ca < 0) ca = 0, tc = 0;
            if (ca >= w->w - 1) ca = w->w - 1, tc = 0;
            const int cb = ca + 1 < w->w ? ca + 1 : ca;
            const size_t o[4] = {(size_t)ra * (size_t)w->w + (size_t)ca, (size_t)ra * (size_t)w->w + (size_t)cb, (size_t)rb * (size_t)w->w + (size_t)ca,
                                 (size_t)rb * (size_t)w->w + (size_t)cb};
            const double wt[4] = {(1 - tr) * (1 - tc), (1 - tr) * tc, tr * (1 - tc), tr * tc};
            double zz = 0, yy = 0, xx = 0, ws = 0;
            for (int k = 0; k < 4; k++)
                if (wt[k] > 0 && w->z[o[k]] >= 0) zz += wt[k] * w->z[o[k]], yy += wt[k] * w->y[o[k]], xx += wt[k] * w->x[o[k]], ws += wt[k];
            if (ws < 0.999) continue;   /* a corner without a root */
            zz /= J->nat, yy /= J->nat, xx /= J->nat;   /* CT-level voxel units (centres at +0.5 from the corner: the -0.5 below) */
            double uy, ux;
            umb((zz - (double)J->org[0] - 0.5) / 2, &uy, &ux);
            double ry = yy - (2 * uy + 0.5 + (double)J->org[1]), rx = xx - (2 * ux + 0.5 + (double)J->org[2]);
            const double rl = fmax(hypot(ry, rx), 1e-6);
            ry /= rl, rx /= rl;
            double best = -1;   /* the brightest mean of 3 along the ray within +-depth voxels (0: at the root): the sheet's centre */
            for (int d = -J->depth; d <= J->depth; d++) {
                double v = 0;
                int nv = 0;
                for (int t = d - 1; t <= d + 1; t++) {
                    const double c = ct_lin(J, zz - 0.5, yy + t * ry - 0.5, xx + t * rx - 0.5);
                    if (c >= 0) v += c, nv++;
                }
                if (nv && v / nv > best) best = v / nv;
            }
            if (best >= 0 && w->conf && J->empty > 0) {   /* off the sheet (--empty): shown at half brightness */
                const size_t on = (size_t)(tr < 0.5 ? ra : rb) * (size_t)w->w + (size_t)(tc < 0.5 ? ca : cb);
                if (w->conf[on] >= 0 && w->conf[on] < J->empty) best *= 0.5;
            }
            if (best >= 0) J->img[i][(size_t)pr * (size_t)iw + (size_t)pc] = (uint8_t)lround(best);
        }
    }
}

int cmd_wraps(int argc, char **argv)
{
    if (argc < 9) return fprintf(stderr, "usage: uw wraps PHASE NZ NY NX UMB OUTDIR [--i16] [--org Z,Y,X] [--step 2] [--um 9.596] [--native 4] [--ct ZARR [--up 1] [--strip-ds N] [--depth 0] [--reroot 0 [--reroot-sigma 0 [--reroot-snap 0]] [--empty 0]]] [--k0 K --k1 K] [--cutw 160]\n"), 2;
    PN[0] = atoll(argv[3]), PN[1] = atoll(argv[4]), PN[2] = atoll(argv[5]);
    double step = 2, um = 9.596, nat = 4;
    long long org[3] = {0, 0, 0};
    int i16 = 0, k0 = INT32_MIN, k1 = INT32_MIN, up = 1, sds = 0, depth = 0, reroot = 0;
    double rsig = 0;
    int rsnap = 0;
    double empty = 0;   /* --empty T: with --reroot, a vertex whose band window holds no CT mean of 3 >= T is dropped (a turn in air or a gap) */   /* --reroot-snap D: after the smoothing, each vertex once more to the ridge within D voxels (and its band) */   /* --reroot-sigma S: the ridge offsets as a smooth field (a 5x5 median, then a Gaussian of S vertices) */
    const char *ctp = nullptr;
    for (int i = 8; i < argc; i++) {
        if (!strcmp(argv[i], "--i16")) i16 = 1;
        else if (i + 1 >= argc) break;
        else if (!strcmp(argv[i], "--org")) sscanf(argv[++i], "%lld,%lld,%lld", &org[0], &org[1], &org[2]);
        else if (!strcmp(argv[i], "--step")) step = atof(argv[++i]);
        else if (!strcmp(argv[i], "--um")) um = atof(argv[++i]);
        else if (!strcmp(argv[i], "--native")) nat = atof(argv[++i]);
        else if (!strcmp(argv[i], "--ct")) ctp = argv[++i];
        else if (!strcmp(argv[i], "--k0")) k0 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--up")) up = atoi(argv[++i]) > 0 ? atoi(argv[i]) : 1;
        else if (!strcmp(argv[i], "--strip-ds")) sds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--depth")) depth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reroot")) reroot = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reroot-sigma")) rsig = atof(argv[++i]);
        else if (!strcmp(argv[i], "--reroot-snap")) rsnap = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--empty")) empty = atof(argv[++i]);
        else if (!strcmp(argv[i], "--k1")) k1 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cutw")) CUTW = atof(argv[++i]);
    }
    const double t0 = wsec();
    const size_t N = (size_t)(PN[0] * PN[1] * PN[2]);
    void *buf = malloc(N * (i16 ? 2 : 4));
    FILE *f = uw_open(argv[2], 0);
    if (!buf || !f || fread(buf, i16 ? 2 : 4, N, f) != N) return fprintf(stderr, "uw wraps: cannot read %s\n", argv[2]), 1;
    uw_close(f, argv[2]);
    if (i16) PI = buf;
    else PF = buf;
    f = fopen(argv[6], "r");
    double a, b, c;
    while (f && fscanf(f, "%lf %lf %lf", &a, &b, &c) == 3) CV = realloc(CV, sizeof *CV * (size_t)(nc + 1)), CV[nc][0] = a / 2, CV[nc][1] = b / 2, CV[nc++][2] = c / 2;   /* half-res */
    if (f) fclose(f);
    if (!nc) return fprintf(stderr, "uw wraps: no umbilicus in %s\n", argv[6]), 1;
    mkdir(argv[7], 0755);
    /* the cut's jump d and the outward sign s: sampled on rays every 16 rows */
    double jump = 0, out = 0;
    int64_t nj = 0, no = 0;
    for (int64_t z = 8; z < PN[0]; z += 16) {
        double uy, ux;
        umb((double)z, &uy, &ux);
        for (double r = 8; r < 4000; r += 4) {
            const double e = 0.02;   /* radians either side of the cut (theta 0: +x) */
            const double p1 = ph_lin((double)z, uy + r * sin(e), ux + r * cos(e)), p2 = ph_lin((double)z, uy + r * sin(-e), ux + r * cos(-e));
            if (p1 == p1 && p2 == p2) jump += p1 - p2, nj++;   /* phi(theta' = 0+) - phi(theta' = 2 pi -) */
            for (int t = 0; t < 8; t++) {
                const double th = 0.3 + t * 0.7, q1 = ph_lin((double)z, uy + r * sin(th), ux + r * cos(th)), q2 = ph_lin((double)z, uy + (r + 2) * sin(th), ux + (r + 2) * cos(th));
                if (q1 == q1 && q2 == q2) out += q2 - q1, no++;
            }
        }
    }
    const double d = nj && jump / nj < 0 ? -1 : 1, s = out < 0 ? -1 : 1;
    printf("uw wraps: cut jump %.3f turns (d %+g, %lld rays), outward dphi/dr %.4f per voxel (s %+g)\n", nj ? jump / nj : 0, d, (long long)nj, no ? out / no / 2 : 0, s);
    /* U along rays: rows every step, theta on a fine common grid; each ray's crossings of every integer */
    const int R = (int)(PN[0] / step);
    double rmax = 0;
    for (int64_t z = 0; z < PN[0]; z += 64) {
        double uy, ux;
        umb((double)z, &uy, &ux);
        const double cand[4] = {hypot(uy, ux), hypot(uy, PN[2] - ux), hypot(PN[1] - uy, ux), hypot(PN[1] - uy, PN[2] - ux)};
        for (int q = 0; q < 4; q++) rmax = fmax(rmax, cand[q]);
    }
    const int TH = (int)ceil(2 * M_PI * rmax / step);
    int kmin = INT32_MAX, kmax = INT32_MIN;
    /* per wrap k a grid R x TH of radii (NaN: none), filled in one ray walk per ray; the k range first from a coarse pass */
    for (int row = 0; row < R; row += 8) {
        const double z = row * step;
        double uy, ux;
        umb(z, &uy, &ux);
        for (int t = 0; t < TH; t += 16) {
            const double th = 2 * M_PI * (t + 0.5) / TH;
            for (double r = 2; r < rmax; r += 2) {
                const double p = ph_lin(z, uy + r * sin(th), ux + r * cos(th));
                if (!(p == p)) continue;
                const double U = s * p;
                kmin = (int)fmin(kmin, floor(U)), kmax = (int)fmax(kmax, ceil(U));
            }
        }
    }
    if (kmin > kmax) return fprintf(stderr, "uw wraps: no phase along the rays\n"), 1;
    if (k0 != INT32_MIN) kmin = k0 > kmin ? k0 : kmin;
    if (k1 != INT32_MIN) kmax = k1 < kmax ? k1 : kmax;
    const int nk = kmax - kmin + 1;
    printf("uw wraps: wraps %d .. %d, rows %d (step %.1f), rays per row %d (rmax %.0f)\n", kmin, kmax, R, step, TH, rmax);
    float *rad = malloc(sizeof *rad * (size_t)nk * (size_t)R * (size_t)TH);
    if (!rad) return fprintf(stderr, "uw wraps: no memory for %d x %d x %d radii\n", nk, R, TH), 1;
    for (size_t i = 0; i < (size_t)nk * (size_t)R * (size_t)TH; i++) rad[i] = NAN;
    const double t1 = wsec();
    rayjob rj = {R, TH, kmin, kmax, step, rmax, d, s, rad};
    uw_par_for(R, ray_row, &rj);
    const double t2 = wsec();
    /* per wrap: the median radius, columns every step / r_k, tifxyz in level-0 (x --native) voxels */
    zarr *ct = ctp ? zarr_open(ctp) : nullptr;
    if (ctp && !ct) return fprintf(stderr, "uw wraps: cannot open %s\n", ctp), 1;
    wrap *W = calloc((size_t)nk, sizeof *W);
    int nw = 0;
    for (int k = kmin; k <= kmax; k++) {
        const float *rk = rad + (size_t)(k - kmin) * (size_t)R * (size_t)TH;
        int64_t cnt = 0;
        double sum = 0;
        for (size_t i = 0; i < (size_t)R * (size_t)TH; i += 7)
            if (rk[i] == rk[i]) sum += rk[i], cnt++;
        if (cnt < 1000) continue;
        const double rm = sum / cnt;
        const int w = (int)fmax(8, round(2 * M_PI * rm / step));   /* columns at theta 2 pi (j + 0.5) / w, radii interpolated between the rays */
        wrap *q = &W[nw++];
        q->k = k, q->w = w, q->h = R, q->rmed = rm;
        q->z = malloc(sizeof *q->z * (size_t)w * R), q->y = malloc(sizeof *q->y * (size_t)w * R), q->x = malloc(sizeof *q->x * (size_t)w * R);
        q->off = rsig > 0 && reroot > 0 ? malloc(sizeof *q->off * (size_t)w * R) : nullptr;
        q->conf = empty > 0 && reroot > 0 ? malloc(sizeof *q->conf * (size_t)w * R) : nullptr;
        if (q->conf) for (size_t o = 0; o < (size_t)w * R; o++) q->conf[o] = -1;
        if (q->off) for (size_t o = 0; o < (size_t)w * R; o++) q->off[o] = NAN;
        int64_t nvv = 0;
        for (int row = 0; row < R; row++) {
            const double z = row * step;
            double uy, ux;
            umb(z, &uy, &ux);
            for (int j = 0; j < w; j++) {
                const double th = 2 * M_PI * (j + 0.5) / w, ft = th / (2 * M_PI) * TH - 0.5;
                const int ta = (int)floor(ft), tb = ta + 1;
                const double fr = ft - ta, rb0 = rk[(size_t)row * TH + (size_t)(tb % TH)], ra0 = rk[(size_t)row * TH + (size_t)((ta + TH) % TH)];
                const double ra = ta < 0 ? rb0 : ra0, rb = tb >= TH ? ra0 : rb0;   /* never across the cut */
                const double r = ra == ra && rb == rb && fabs(ra - rb) < 4 ? ra + fr * (rb - ra) : fr < 0.5 ? ra : rb;
                const size_t o = (size_t)row * (size_t)w + (size_t)j;
                if (!(r == r)) { q->z[o] = q->y[o] = q->x[o] = -1; continue; }
                /* half-res voxel centre -> CT-level voxel centre: 2 v + 0.5; then the box origin; then x --native */
                q->z[o] = (float)(((2 * z + 0.5) + org[0]) * nat), q->y[o] = (float)(((2 * (uy + r * sin(th)) + 0.5) + org[1]) * nat);
                q->x[o] = (float)(((2 * (ux + r * cos(th)) + 0.5) + org[2]) * nat), nvv++;
            }
        }
        char p[1400];
        snprintf(p, sizeof p, "%s/w%03d", argv[7], k + 500);
        mkdir(p, 0755);
        char fp[1500];
        snprintf(fp, sizeof fp, "%s/x.tif", p), tiff_f32(fp, q->x, w, R);
        snprintf(fp, sizeof fp, "%s/y.tif", p), tiff_f32(fp, q->y, w, R);
        snprintf(fp, sizeof fp, "%s/z.tif", p), tiff_f32(fp, q->z, w, R);
        snprintf(fp, sizeof fp, "%s/meta.json", p);
        FILE *mf = fopen(fp, "w");
        if (mf) {
            fprintf(mf, "{\"format\": \"tifxyz\", \"type\": \"seg\", \"uuid\": \"w%03d\", \"scale\": [%.6f, %.6f], \"voxel_size_um\": %.4f, \"winding\": %d, \"vertices\": %lld}\n",
                    k + 500, 1 / (2 * step * nat), 1 / (2 * step * nat), um / nat, k, (long long)nvv);
            fclose(mf);
        }
        printf("uw wraps: w%03d (U = %d): %d x %d, radius %.0f half-res voxels, %.3f with a root\n", k + 500, k, w, R, rm, (double)nvv / ((double)w * R));
    }
    {   /* seams: wrap k's last column against the first column of wrap k + d (a spiral: d = +-1 meets, d = 0 does not) */
        double med[3] = {0, 0, 0};
        int nm[3] = {0, 0, 0};
        float *ds = malloc(sizeof *ds * (size_t)R);
        for (int i = 0; i < nw; i++)
            for (int e = -1; e <= 1; e++)
                for (int i2 = 0; i2 < nw; i2++) {
                    if (W[i2].k != W[i].k + e) continue;
                    const wrap *A = &W[i], *B = &W[i2];
                    int n = 0;
                    for (int row = 0; row < R; row++) {
                        const size_t oa = (size_t)row * (size_t)A->w + (size_t)(A->w - 1), ob = (size_t)row * (size_t)B->w;
                        if (A->z[oa] < 0 || B->z[ob] < 0) continue;
                        ds[n++] = (float)(sqrt(pow(A->z[oa] - B->z[ob], 2) + pow(A->y[oa] - B->y[ob], 2) + pow(A->x[oa] - B->x[ob], 2)) / nat);
                    }
                    if (n < 16) continue;
                    qsort(ds, (size_t)n, sizeof *ds, cmpf);
                    med[e + 1] += ds[n / 2], nm[e + 1]++;
                }
        free(ds);
        printf("uw wraps: seams (mean over wraps of the median CT-level distance, last column of k to first of k + d): d -1 %.1f, d 0 %.1f, d +1 %.1f\n",
               nm[0] ? med[0] / nm[0] : NAN, nm[1] ? med[1] / nm[1] : NAN, nm[2] ? med[2] / nm[2] : NAN);
    }
    const double t3 = wsec();
    printf("uw wraps: time: read + setup %.1f s, ray roots %.1f s, tifxyz %.1f s\n", t1 - t0, t2 - t1, t3 - t2);
    if (ct) {   /* render: per z band of rows, the CT slab, every wrap's pixels there (--up pixels per vertex step) */
        uint8_t **img = calloc((size_t)nw, sizeof *img);
        for (int i = 0; i < nw; i++) img[i] = calloc((size_t)W[i].w * (size_t)up * (size_t)R * (size_t)up, 1);
        const int64_t *cs = zarr_shape(ct);
        const int mg = depth + reroot + 10;   /* the on-page background at +-9 */
        int64_t ylo = INT64_MAX, yhi = 0, xlo = INT64_MAX, xhi = 0;
        for (int i = 0; i < nw; i++)
            for (size_t o = 0; o < (size_t)W[i].w * R; o++)
                if (W[i].z[o] >= 0) ylo = (int64_t)fmin(ylo, W[i].y[o] / nat - 3 - mg), yhi = (int64_t)fmax(yhi, W[i].y[o] / nat + 4 + mg),
                                    xlo = (int64_t)fmin(xlo, W[i].x[o] / nat - 3 - mg), xhi = (int64_t)fmax(xhi, W[i].x[o] / nat + 4 + mg);
        ylo = ylo < 0 ? 0 : ylo, xlo = xlo < 0 ? 0 : xlo, yhi = yhi > cs[1] ? cs[1] : yhi, xhi = xhi > cs[2] ? cs[2] : xhi;
        const int BR = 16;   /* vertex rows per band */
        const int64_t ny = yhi - ylo, nx = xhi - xlo;
        uint8_t *slab = malloc((size_t)(2 * step * (BR + 1) + 12) * (size_t)ny * (size_t)nx);   /* zb - za below, at most */
        _Atomic long long moved[2] = {0, 0};
        opst *op = calloc((size_t)nw, sizeof *op);
        const int snapped = rsnap > 0 && rsig > 0 && reroot > 0;
        for (int si = 0; si < 3; si++) {   /* pass 0: re-root the vertices on the CT ridge; 2: --reroot-snap after the smoothing; 1: render */
            const int pass = si == 0 ? 0 : si == 1 ? 2 : 1;
            if ((pass == 0 && reroot <= 0) || (pass == 2 && !snapped)) continue;
            const double tp = wsec();
            for (int r0 = 0; r0 < R; r0 += BR) {
                const int r1 = r0 + BR < R ? r0 + BR : R;
                int64_t za = (int64_t)floor(2 * (r0 - 1) * step + org[0]) - 3, zb = (int64_t)ceil(2 * r1 * step + 0.5 + org[0]) + 4;
                za = za < 0 ? 0 : za, zb = zb > cs[0] ? cs[0] : zb;
                if (zb <= za) continue;
                if (zarr_read(ct, (int64_t[]){za, ylo, xlo}, (int64_t[]){zb - za, ny, nx}, slab)) return fprintf(stderr, "uw wraps: CT read failed\n"), 1;
                rjob rj = {W, img, nw, up, r0, r1, R, depth, pass == 2 ? rsnap : reroot, nat, s, pass == 2 ? 0 : rsig, pass == 2 ? 0 : empty, moved, org, slab, za, zb, ylo, ny, xlo, nx, op};
                if (pass == 0 || pass == 2) uw_par_for(r1 - r0, reroot_row, &rj);
                else uw_par_for((int64_t)(r1 - r0) * up, render_row, &rj), uw_par_for(r1 - r0, onpage_row, &rj);
            }
            if (pass == 0 && rsig > 0) {   /* the offsets as a smooth field: outliers out (5x5 median), a Gaussian, clamped, applied where
                                              the new point stays in the wrap's phase band (else halved, up to 3 times) */
                const int rad = (int)ceil(3 * rsig);
                double *gk = malloc(sizeof *gk * (size_t)(2 * rad + 1));
                for (int d = -rad; d <= rad; d++) gk[d + rad] = exp(-0.5 * d * d / (rsig * rsig));
                for (int i = 0; i < nw; i++) {
                    wrap *w = &W[i];
                    const int ww = w->w;
                    float *md = malloc(sizeof *md * (size_t)ww * R), *t1 = malloc(sizeof *t1 * (size_t)ww * R), *t1w = malloc(sizeof *t1w * (size_t)ww * R);
                    for (int r = 0; r < R; r++)
                        for (int j = 0; j < ww; j++) {
                            float v[25];
                            int n = 0;
                            for (int a = -2; a <= 2; a++)
                                for (int b = -2; b <= 2; b++) {
                                    const int rr = r + a, jj = j + b;
                                    if (rr < 0 || rr >= R || jj < 0 || jj >= ww) continue;
                                    const float x = w->off[(size_t)rr * ww + jj];
                                    if (x == x) v[n++] = x;
                                }
                            if (n < 5) { md[(size_t)r * ww + j] = NAN; continue; }
                            qsort(v, (size_t)n, sizeof *v, cmpf);
                            md[(size_t)r * ww + j] = v[n / 2];
                        }
                    for (int r = 0; r < R; r++)   /* the Gaussian along u (columns), NaN-aware */
                        for (int j = 0; j < ww; j++) {
                            double sv = 0, sw = 0;
                            for (int d = -rad; d <= rad; d++) {
                                const int jj = j + d;
                                if (jj < 0 || jj >= ww) continue;
                                const float x = md[(size_t)r * ww + jj];
                                if (x == x) sv += gk[d + rad] * x, sw += gk[d + rad];
                            }
                            t1[(size_t)r * ww + j] = (float)sv, t1w[(size_t)r * ww + j] = (float)sw;
                        }
                    for (int r = 0; r < R; r++)   /* and along v (rows) */
                        for (int j = 0; j < ww; j++) {
                            const size_t o = (size_t)r * ww + j;
                            if (w->z[o] < 0) continue;
                            double sv = 0, sw = 0;
                            for (int d = -rad; d <= rad; d++) {
                                const int rr = r + d;
                                if (rr < 0 || rr >= R) continue;
                                sv += gk[d + rad] * t1[(size_t)rr * ww + j], sw += gk[d + rad] * t1w[(size_t)rr * ww + j];
                            }
                            if (sw < 0.2) continue;
                            double bt = fmax(-reroot, fmin(reroot, sv / sw));
                            const double zz = w->z[o] / nat, yy = w->y[o] / nat, xx = w->x[o] / nat;
                            double uy, ux;
                            umb((zz - (double)org[0] - 0.5) / 2, &uy, &ux);
                            double ry = yy - (2 * uy + 0.5 + (double)org[1]), rx = xx - (2 * ux + 0.5 + (double)org[2]);
                            const double rl = fmax(hypot(ry, rx), 1e-6);
                            ry /= rl, rx /= rl;
                            for (int h = 0; h < 4 && bt != 0; h++, bt *= 0.5) {
                                const double ph = ph_lin((zz - (double)org[0] - 0.5) / 2, (yy + bt * ry - (double)org[1] - 0.5) / 2, (xx + bt * rx - (double)org[2] - 0.5) / 2);
                                if (ph == ph && fabs(s * ph - w->k) < 0.5) break;
                                if (h == 3) bt = 0;
                            }
                            if (fabs(bt) < 0.25) continue;
                            w->y[o] = (float)((yy + bt * ry) * nat), w->x[o] = (float)((xx + bt * rx) * nat);
                            moved[0]++, moved[1] += llround(fabs(bt) * 2), op[i].mv++, op[i].ms += llround(fabs(bt) * 2);
                        }
                    free(md), free(t1), free(t1w), free(w->off), w->off = nullptr;
                }
                free(gk);
            }
            if ((pass == 0 && !snapped) || pass == 2) {   /* the re-rooted vertices replace the tifxyz */
                int64_t nv = 0;
                for (int i = 0; i < nw; i++) {
                    char fp[1500];
                    snprintf(fp, sizeof fp, "%s/w%03d/x.tif", argv[7], W[i].k + 500), tiff_f32(fp, W[i].x, W[i].w, R);
                    snprintf(fp, sizeof fp, "%s/w%03d/y.tif", argv[7], W[i].k + 500), tiff_f32(fp, W[i].y, W[i].w, R);
                    if (W[i].conf) {   /* conf.tif: the brightest CT mean of 3 in the band window (-1 unknown); mask.tif: 1 on the sheet (>= --empty), 0 not */
                        float *mk = malloc(sizeof *mk * (size_t)W[i].w * R);
                        for (size_t o = 0; o < (size_t)W[i].w * R; o++) mk[o] = W[i].z[o] < 0 ? 0 : W[i].conf[o] < 0 || W[i].conf[o] >= empty ? 1.0f : 0.0f;
                        snprintf(fp, sizeof fp, "%s/w%03d/conf.tif", argv[7], W[i].k + 500), tiff_f32(fp, W[i].conf, W[i].w, R);
                        snprintf(fp, sizeof fp, "%s/w%03d/mask.tif", argv[7], W[i].k + 500), tiff_f32(fp, mk, W[i].w, R);
                        free(mk);
                    }
                    for (size_t o = 0; o < (size_t)W[i].w * R; o++) nv += W[i].z[o] >= 0;
                }
                printf("uw wraps: re-rooted %lld of %lld vertices on the CT ridge within their phase band (mean move %.2f voxels) in %.1f s\n",
                       (long long)moved[0], (long long)nv, moved[0] ? (double)moved[1] / 2 / (double)moved[0] : 0, wsec() - tp);
            }
        }
        free(slab);
        {   /* uw judge's on-page group, per wrap and all */
            printf("uw wraps: on-page per wrap: wNNN U | vertices (every 2nd) | ridge contrast median (CT units) | off-sheet %% | band distance median p90 (turns) | re-rooted %% mean move (voxels) | grid distortion s1/s2 median | off-sheet marked %% | dropped (air) %%\n");
            long long T[5] = {0, 0, 0, 0, 0};
            double gsum = 0;
            int gn = 0;
            static long long cha[257], bha[51];
            for (int i = 0; i < nw; i++) {
                const opst *st = &op[i];
                if (!st->n) continue;
                long long c = 0, nb = 0;
                int cm = 0, bm = 0, b9 = 0;
                for (int k = 0; k < 257; k++) cha[k] += st->ch[k];
                for (int k = 0; k < 51; k++) bha[k] += st->bh[k], nb += st->bh[k];
                for (int k = 0; k < 257; k++) if ((c += st->ch[k]) * 2 >= st->n) { cm = k - 128; break; }
                c = 0;
                for (int k = 0; k < 51; k++) { c += st->bh[k]; if (!bm && c * 2 >= nb) bm = k; if (c * 10 >= nb * 9) { b9 = k; break; } }
                long long nv = 0;
                for (size_t o = 0; o < (size_t)W[i].w * R; o++) nv += W[i].z[o] >= 0;
                double gd = NAN;   /* grid distortion: per vertex (every 2nd) s1/s2 of the 3D grid's Jacobian over (u: the row's median
                                      column spacing, v: the row step), median */
                {
                    const wrap *w = &W[i];
                    const int ww = w->w;
                    double *sr = malloc(sizeof *sr * ((size_t)ww * R / 4 + 8)), *cl = malloc(sizeof *cl * (size_t)ww);
                    int64_t ns = 0;
                    const double dv = 2 * step * nat;
                    for (int r = 0; r + 1 < R; r += 2) {
                        int nc2 = 0;
                        for (int j = 0; j + 1 < ww; j++) {
                            const size_t o = (size_t)r * ww + j;
                            if (w->z[o] < 0 || w->z[o + 1] < 0) continue;
                            cl[nc2++] = sqrt(pow(w->y[o + 1] - w->y[o], 2) + pow(w->x[o + 1] - w->x[o], 2) + pow(w->z[o + 1] - w->z[o], 2));
                        }
                        if (nc2 < 16) continue;
                        qsort(cl, (size_t)nc2, sizeof *cl, cmpd2);
                        const double du = cl[nc2 / 2];
                        for (int j = 0; j + 1 < ww; j += 2) {
                            const size_t o = (size_t)r * ww + j, ou = o + 1, ov = o + (size_t)ww;
                            if (w->z[o] < 0 || w->z[ou] < 0 || w->z[ov] < 0) continue;
                            const double a[3] = {(w->z[ou] - w->z[o]) / du, (w->y[ou] - w->y[o]) / du, (w->x[ou] - w->x[o]) / du};
                            const double b[3] = {(w->z[ov] - w->z[o]) / dv, (w->y[ov] - w->y[o]) / dv, (w->x[ov] - w->x[o]) / dv};
                            const double aa = a[0] * a[0] + a[1] * a[1] + a[2] * a[2], bb = b[0] * b[0] + b[1] * b[1] + b[2] * b[2], ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                            const double tr = aa + bb, det = aa * bb - ab * ab, disc = sqrt(fmax(0, tr * tr / 4 - det));
                            const double l1 = tr / 2 + disc, l2 = tr / 2 - disc;
                            if (l2 > 1e-9) sr[ns++] = sqrt(l1 / l2);
                        }
                    }
                    if (ns) qsort(sr, (size_t)ns, sizeof *sr, cmpd2), gd = sr[ns / 2];
                    free(sr), free(cl);
                }
                printf("  w%03d %+4d | %9lld | %+4d | %5.1f | %.2f %.2f | %5.1f %.2f | %.3f | %5.1f | %5.1f\n", W[i].k + 500, W[i].k, (long long)st->n, cm, 100.0 * (double)st->off / (double)st->n, bm / 100.0,
                       b9 / 100.0, nv ? 100.0 * (double)st->mv / (double)nv : 0, st->mv ? (double)st->ms / 2 / (double)st->mv : 0, gd, nv ? 100.0 * (double)st->dim / (double)nv : 0, nv + st->emp ? 100.0 * (double)st->emp / (double)(nv + st->emp) : 0);
                if (gd == gd) gsum += gd, gn++;
                T[0] += st->n, T[1] += st->off;
            }
            long long c = 0;
            int cm = 0;
            for (int k = 0; k < 257; k++) if ((c += cha[k]) * 2 >= T[0]) { cm = k - 128; break; }
            printf("uw wraps: on-page all wraps: %lld vertices, ridge contrast median %+d, off-sheet %.1f%%, grid distortion (mean of the wraps' medians) %.3f\n", T[0], cm,
                   T[0] ? 100.0 * (double)T[1] / (double)T[0] : 0, gn ? gsum / gn : NAN);
            free(op);
        }
        /* the strip: every wrap side by side, inner to outer, downsampled --strip-ds times (default: to at most 60000 px wide) */
        int64_t full = 0;
        for (int i = 0; i < nw; i++) full += (int64_t)W[i].w * up;
        int ds = sds > 0 ? sds : (int)((full + 59999) / 60000);
        if (ds < 1) ds = 1;
        int64_t sw = 0;
        for (int i = 0; i < nw; i++) sw += (int64_t)W[i].w * up / ds;
        const int64_t sh = (int64_t)R * up / ds;
        uint8_t *strip = calloc((size_t)sw * (size_t)sh, 1);
        int64_t x0 = 0;
        for (int i = 0; i < nw; i++) {
            const int64_t iw = (int64_t)W[i].w * up, ih = (int64_t)R * up, ow = iw / ds;
            char p[1400];
            snprintf(p, sizeof p, "%s/w%03d.pgm", argv[7], W[i].k + 500);
            if (iw <= 65535 && ih <= 65535) pgm(p, img[i], (int)iw, (int)ih);
            for (int64_t r = 0; r < sh; r++)
                for (int64_t c = 0; c < ow; c++) {
                    unsigned sum = 0;
                    for (int a = 0; a < ds; a++)
                        for (int b = 0; b < ds; b++) sum += img[i][(size_t)(r * ds + a) * (size_t)iw + (size_t)(c * ds + b)];
                    strip[(size_t)r * (size_t)sw + (size_t)(x0 + c)] = (uint8_t)(sum / (unsigned)(ds * ds));
                }
            x0 += ow, free(img[i]);
        }
        char p[1400];
        snprintf(p, sizeof p, "%s/strip.pgm", argv[7]);
        if (sw <= 65535 && sh <= 65535) pgm(p, strip, (int)sw, (int)sh);
        printf("uw wraps: rendered %d wraps at %.1f um per px; strip %lld x %lld px (%.1f um per px) -> %s\n", nw, 2 * step * um / up, (long long)sw, (long long)sh,
               2 * step * um / up * ds, p);
        free(strip), free(img);
        zarr_close(ct);
        printf("uw wraps: time: render %.1f s\n", wsec() - t3);
    }
    return 0;
}
