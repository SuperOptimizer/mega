/* uw judge PHASE NZ NY NX UMB [--i16] [--edges FILE] [--zband 256] [--cmp OTHER] [--out PREFIX] [--ct ZARR --org Z,Y,X [--rstep 16] [--prom 8]]
   An unwrap judged by itself and by an ideal scroll, not by published segments: the half-resolution phase of `uw sync` (NZ x NY x NX,
   f32 or --i16, .zst read through zstd) and its umbilicus curve (UMB: lines z y x, box voxels), whole scroll and per band of --zband
   half-res rows, and per turn (floor of U, U = s phi with s so that U grows outward).
   1 local consistency: the sync's offset edge residuals (--edges, OUT.edges of `uw sync`: median, p95, share over a quarter turn);
     point defects (2x2 loops in z slices whose wrapped phase differences do not sum to zero, the umbilicus excepted), islands (small
     closed contours: a strict extremum over its ring of 8 at distance 2 with another integer turn than all of them) and integer
     slips (neighbours whose phase differs by over half a turn, the branch cut excepted), per million loops / pairs.
   3/4 rays from the umbilicus (every 4th row, 720 directions, the 3 degrees either side of the cut left out), 1 voxel steps:
     reversals (U falling more than half a turn below its running maximum outward: two wraps crossing or a fold), slips along the
     ray, the inner terminus U_in (the first U of the ray's first run of 8 valid samples) and outer end U_out, the turn count
     U_out - U_in, and the spacing dr between successive integer crossings (half-res voxels) and its smoothness |dr_k+1 - dr_k| / dr.
     An ideal scroll: no reversals or slips, the same turn count at every z (one number for the whole height), one clean inner
     terminus (its spread over theta and z small), dr smooth.
   --cmp OTHER: another phase of the same box (a perturbed sync: --keep/--seed, --tz halves, another --zw); per band and per turn
     the share of voxels (every 2nd in y, x) whose integer turn differs at the best global integer gauge, and the median fractional
     difference. --out PREFIX: PREFIX.z.tsv (per z row sampled) and PREFIX.turn.tsv (per turn).
   --ct ZARR (the CT at the box's level, twice the phase's resolution; --org: the box's origin in it): ridges per turn, every --rstep
   phase rows, 720 rays: the CT along the ray (0.5 voxel steps, a Gaussian of 1 voxel) and its peaks (the maximum within 3 voxels,
   standing --prom above the lowest within 6), counted between successive integer crossings of U outward. A real turn holds one
   sheet: 0 ridges is an empty turn (a spurious turn, cheap to delete), 2+ a merged one. Per band and turn: mean ridges per turn,
   share of turns with 0 and with 2+. */
#include "uwpar.h"
#include "uwio.h"
#include "uwzarr.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int64_t N3[3];
static const float *JF;
static const int16_t *JI;
static double jph(int64_t z, int64_t y, int64_t x)
{
    if (z < 0 || y < 0 || x < 0 || z >= N3[0] || y >= N3[1] || x >= N3[2]) return NAN;
    const size_t i = ((size_t)z * (size_t)N3[1] + (size_t)y) * (size_t)N3[2] + (size_t)x;
    if (JI) return JI[i] == INT16_MIN ? NAN : JI[i] / 128.0;
    return JF[i];
}
static int nc;
static double (*CV)[3];
static void umb(double z, double *y, double *x)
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
static double wrap1(double v) { return v - round(v); }
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double pct(double *v, int64_t n, double p)
{
    if (n <= 0) return NAN;
    qsort(v, (size_t)n, sizeof *v, cmpd);
    return v[(int64_t)(p * (double)(n - 1))];
}

enum { NK = 160, K0 = 80, NA = 720 };   /* turns -80 .. 79 */
typedef struct {   /* one sampled z row */
    double plaq, def, pairs, slip, isl;   /* loops / defects, neighbour pairs / slips, islands (small closed contours) */
    double rays, rrev, nrev, rslip, nslip;   /* rays with data, rays with a reversal, reversals, rays with a slip, slips */
    double uin, uout, turns, uin_iqr;   /* medians over the rays */
    double tp[NK], td[NK], tpa[NK], tsl[NK], tdr[NK], tdn[NK], tds[NK], tdsn[NK], tis[NK];   /* per turn: loops, defects, pairs, slips, dr sum / n, smoothness sum / n */
} zrow;
typedef struct { zrow *R; double s; } jjob;

static void judge_row(int64_t q, void *p)
{
    const jjob *J = p;
    zrow *o = &J->R[q];
    memset(o, 0, sizeof *o);
    const int64_t z = q * 4, NY = N3[1], NX = N3[2];
    const double s = J->s;
    double uy, ux;
    umb((double)z, &uy, &ux);
    for (int64_t y = 0; y + 2 < NY; y += 2)   /* loops and pairs on a stride-2 grid */
        for (int64_t x = 0; x + 2 < NX; x += 2) {
            const double a = jph(z, y, x), b = jph(z, y, x + 2), c = jph(z, y + 2, x + 2), d = jph(z, y + 2, x);
            if (!(a == a)) continue;
            const int k = (int)floor(s * a) + K0;
            const int kk = k < 0 ? 0 : k >= NK ? NK - 1 : k;
            for (int e = 0; e < 2; e++) {   /* pairs (y, x)-(y, x+2) and (y, x)-(y+2, x) */
                const double v = e ? d : b;
                if (!(v == v)) continue;
                const double y2 = (double)(e ? y + 2 : y), x2 = (double)(e ? x : x + 2);
                /* the branch cut: theta 0 is +x from the umbilicus; a pair with x beyond it and y on either side crosses it */
                if ((x > ux || x2 > ux) && (((double)y - uy) * (y2 - uy) <= 0)) continue;
                o->pairs++, o->tpa[kk]++;
                if (fabs(v - a) > 0.5) o->slip++, o->tsl[kk]++;
            }
            {   /* an island: a strict local extremum over the ring of 8 at distance 2 whose integer turn differs from all of them (a small
                   closed contour around it) */
                int up = 1, dn = 1, ok = 1;
                for (int dy = -2; dy <= 2 && ok; dy += 2)
                    for (int dx = -2; dx <= 2 && ok; dx += 2) {
                        if (!dy && !dx) continue;
                        const double v = jph(z, y + dy, x + dx);
                        if (!(v == v) || floor(s * v) == floor(s * a)) { ok = 0; break; }
                        up &= s * a > s * v, dn &= s * a < s * v;
                    }
                if (ok && (up || dn)) o->isl++, o->tis[kk]++;
            }
            if (!(b == b && c == c && d == d)) continue;
            if (hypot((double)y + 1 - uy, (double)x + 1 - ux) < 6) continue;   /* the umbilicus winds legitimately */
            const double w = wrap1(b - a) + wrap1(c - b) + wrap1(d - c) + wrap1(a - d);
            o->plaq++, o->tp[kk]++;
            if (fabs(w) > 0.5) o->def++, o->td[kk]++;
        }
    double *uin = malloc(sizeof *uin * NA * 3), *uout = uin + NA, *tu = uout + NA;
    int nr = 0;
    const double rmax = hypot((double)NY, (double)NX);
    for (int t = 0; t < NA; t++) {
        const double th = 2 * M_PI * (t + 0.5) / NA;
        if (th < 3 * M_PI / 180 || th > 2 * M_PI - 3 * M_PI / 180) continue;
        const double sn = sin(th), cs = cos(th);
        double run_max = -INFINITY, prev = NAN, first = NAN, last = NAN, rlast = NAN, drp = NAN;
        int run = 0, started = 0, rev = 0, sl = 0;
        for (double r = 1; r < rmax; r += 1) {
            const double yy = uy + r * sn, xx = ux + r * cs;
            if (yy < 0 || xx < 0 || yy >= (double)NY || xx >= (double)NX) break;
            const double ph = jph(z, (int64_t)lround(yy), (int64_t)lround(xx));
            if (!(ph == ph)) { prev = NAN, run = 0; continue; }
            const double U = s * ph;
            if (!started) {
                run++;
                if (run < 8) { prev = U; continue; }
                started = 1, first = U, run_max = U;
            }
            if (prev == prev) {
                if (fabs(U - prev) > 0.5) sl++;
                const double lo = fmin(U, prev), hi = fmax(U, prev);
                if (U > prev && fabs(U - prev) <= 0.5)   /* an outward integer crossing: the spacing since the last one */
                    for (int k = (int)ceil(lo); k <= (int)floor(hi); k++) {
                        if (k == lo) continue;
                        const double rc = r - 1 + (k - prev) / (U - prev);
                        if (rlast == rlast) {
                            const double dr = rc - rlast;
                            const int kk = k - 1 + K0;
                            if (kk >= 0 && kk < NK && dr > 0) {
                                o->tdr[kk] += dr, o->tdn[kk]++;
                                if (drp == drp) o->tds[kk] += fabs(dr - drp) / fmax(dr, 1e-3), o->tdsn[kk]++;
                            }
                            drp = dr;
                        }
                        rlast = rc;
                    }
            }
            if (U < run_max - 0.5) rev++, run_max = U;   /* count once per fall, then follow it */
            run_max = fmax(run_max, U), prev = U, last = U;
        }
        if (!started) continue;
        o->rays++, o->nrev += rev, o->rrev += rev > 0, o->nslip += sl, o->rslip += sl > 0;
        uin[nr] = first, uout[nr] = last, tu[nr] = last - first, nr++;
    }
    if (nr) {
        o->uin = pct(uin, nr, 0.5), o->uin_iqr = pct(uin, nr, 0.75) - pct(uin, nr, 0.25);
        o->uout = pct(uout, nr, 0.5), o->turns = pct(tu, nr, 0.5);
    } else o->uin = o->uout = o->turns = o->uin_iqr = NAN;
    free(uin);
}

enum { RB = 32 };   /* ridge map: bands x turns, counts of turns with 0, 1, 2, 3+ ridges */
typedef struct { const uint8_t **sl; int64_t cy, cx; const long long *org; double s, prom; int rstep; _Atomic long long (*cnt)[NK][4]; int zband; double *ulr, *uir; } rgjob;   /* ulr, uir: per sampled row, the median U at the last / first ridge of the rays */
static double ct2(const rgjob *J, int q, double y, double x)   /* bilinear CT in a sampled slice (CT-level voxel centres at integers); -1 outside */
{
    const int64_t y0 = (int64_t)floor(y), x0 = (int64_t)floor(x);
    if (y0 < 0 || x0 < 0 || y0 + 1 >= J->cy || x0 + 1 >= J->cx) return -1;
    const double fy = y - y0, fx = x - x0;
    const uint8_t *p = J->sl[q] + y0 * J->cx + x0;
    return (1 - fy) * ((1 - fx) * p[0] + fx * p[1]) + fy * ((1 - fx) * p[J->cx] + fx * p[J->cx + 1]);
}
static double jph_lin2(int64_t z, double y, double x)   /* bilinear in the slice; NaN if a corner is */
{
    const int64_t y0 = (int64_t)floor(y), x0 = (int64_t)floor(x);
    const double fy = y - y0, fx = x - x0, a = jph(z, y0, x0), b = jph(z, y0, x0 + 1), c = jph(z, y0 + 1, x0), d = jph(z, y0 + 1, x0 + 1);
    return (1 - fy) * ((1 - fx) * a + fx * b) + fy * ((1 - fx) * c + fx * d);
}
static void ridge_row(int64_t q, void *p)
{
    const rgjob *J = p;
    const int64_t z = q * J->rstep;
    double uy, ux;
    umb((double)z, &uy, &ux);
    const double rmax = hypot((double)N3[1], (double)N3[2]);
    const int NS = (int)(rmax * 4) + 8;   /* samples every 0.25 phase voxel = 0.5 CT voxel */
    double *U = malloc(sizeof *U * (size_t)NS * 3), *C = U + NS, *G = C + NS, *ul = malloc(sizeof *ul * NA * 2), *ui = ul + NA;
    int nul = 0;
    const int bnd = (int)(z / J->zband) < RB ? (int)(z / J->zband) : RB - 1;
    for (int t = 0; t < NA; t++) {
        const double th = 2 * M_PI * (t + 0.5) / NA;
        if (th < 3 * M_PI / 180 || th > 2 * M_PI - 3 * M_PI / 180) continue;
        const double sn = sin(th), cs = cos(th);
        int n = 0;
        for (; n < NS; n++) {
            const double r = 1 + 0.25 * n, y = uy + r * sn, x = ux + r * cs;
            if (y < 0 || x < 0 || y >= (double)N3[1] - 1 || x >= (double)N3[2] - 1) break;
            const double ph = jph_lin2(z, y, x);
            U[n] = ph == ph ? J->s * ph : NAN;
            C[n] = ct2(J, (int)q, 2 * y + 0.5 + (double)J->org[1], 2 * x + 0.5 + (double)J->org[2]);
        }
        for (int i = 0; i < n; i++) {   /* a Gaussian of 1 CT voxel (2 samples) */
            double sv = 0, sw = 0;
            for (int d = -4; d <= 4; d++) {
                const int j = i + d;
                if (j < 0 || j >= n || C[j] < 0) continue;
                const double w = exp(-0.5 * d * d / 4.0);
                sv += w * C[j], sw += w;
            }
            G[i] = sw > 0 && C[i] >= 0 ? sv / sw : -1;
        }
        /* walk outward: integer crossings of U close a turn; peaks counted in between */
        int open = 0, kk = 0, peaks = 0;
        double ulast = NAN, ufirst = NAN;
        for (int i = 1; i < n; i++) {
            if (!(U[i] == U[i]) || !(U[i - 1] == U[i - 1]) || fabs(U[i] - U[i - 1]) > 0.5) { open = 0; continue; }
            if (G[i] >= 0 && i >= 12 && i + 12 < n) {   /* a peak: the maximum within +-6 samples, --prom above the lowest within +-12 */
                int pk = 1;
                double lo = G[i];
                for (int d = -12; d <= 12 && pk; d++) {
                    const double g = G[i + d];
                    if (g < 0) { pk = 0; break; }
                    if (abs(d) <= 6 && d != 0 && g > G[i]) pk = 0;
                    lo = fmin(lo, g);
                }
                if (pk && G[i] - lo >= J->prom) {
                    peaks++, ulast = U[i];
                    if (!(ufirst == ufirst)) ufirst = U[i];
                }
            }
            if (floor(U[i]) > floor(U[i - 1])) {   /* crossed an integer outward */
                const int k = (int)floor(U[i]);
                if (open && k - 1 + K0 >= 0 && k - 1 + K0 < NK) J->cnt[bnd][k - 1 + K0][peaks > 3 ? 3 : peaks]++;
                open = 1, kk = k, peaks = 0;
            } else if (floor(U[i]) < floor(U[i - 1])) open = 0;   /* a fall: the turn is not clean, not counted */
        }
        (void)kk;
        if (ulast == ulast) ul[nul] = ulast, ui[nul++] = ufirst;
    }
    J->ulr[q] = nul > 20 ? pct(ul, nul, 0.5) : NAN, J->uir[q] = nul > 20 ? pct(ui, nul, 0.5) : NAN;
    free(U), free(ul);
}

int cmd_judge(int argc, char **argv)
{
    if (argc < 7) return fprintf(stderr, "usage: uw judge PHASE NZ NY NX UMB [--i16] [--edges FILE] [--zband 256] [--cmp OTHER] [--out PREFIX]\n"), 2;
    N3[0] = atoll(argv[3]), N3[1] = atoll(argv[4]), N3[2] = atoll(argv[5]);
    int i16 = 0;
    const char *edp = nullptr, *cmp = nullptr, *outp = nullptr, *ctp = nullptr;
    long long org[3] = {0, 0, 0};
    int rstep = 16;
    double prom = 8;
    long long slz = -1;   /* --slice Z OUT.ppm: the CT slice through phase row Z (grey) with the integer-U contours in red (needs --ct) */
    const char *slp = nullptr;
    int zband = 256;
    for (int i = 7; i < argc; i++) {
        if (!strcmp(argv[i], "--i16")) i16 = 1;
        else if (i + 1 >= argc) break;
        else if (!strcmp(argv[i], "--edges")) edp = argv[++i];
        else if (!strcmp(argv[i], "--zband")) zband = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cmp")) cmp = argv[++i];
        else if (!strcmp(argv[i], "--out")) outp = argv[++i];
        else if (!strcmp(argv[i], "--ct")) ctp = argv[++i];
        else if (!strcmp(argv[i], "--org")) sscanf(argv[++i], "%lld,%lld,%lld", &org[0], &org[1], &org[2]);
        else if (!strcmp(argv[i], "--rstep")) rstep = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prom")) prom = atof(argv[++i]);
        else if (!strcmp(argv[i], "--slice") && i + 2 < argc) slz = atoll(argv[++i]), slp = argv[++i];
    }
    const size_t N = (size_t)(N3[0] * N3[1] * N3[2]), PL = (size_t)(N3[1] * N3[2]);
    void *buf = malloc(N * (i16 ? 2 : 4));
    FILE *f = uw_open(argv[2], 0);
    if (!buf || !f || fread(buf, i16 ? 2 : 4, N, f) != N) return fprintf(stderr, "uw judge: cannot read %s\n", argv[2]), 1;
    uw_close(f, argv[2]);
    if (i16) JI = buf;
    else JF = buf;
    f = fopen(argv[6], "r");
    double a, b, c;
    while (f && fscanf(f, "%lf %lf %lf", &a, &b, &c) == 3) CV = realloc(CV, sizeof *CV * (size_t)(nc + 1)), CV[nc][0] = a / 2, CV[nc][1] = b / 2, CV[nc++][2] = c / 2;
    if (f) fclose(f);
    if (!nc) return fprintf(stderr, "uw judge: no umbilicus in %s\n", argv[6]), 1;
    double out = 0;   /* the outward sign, as uw wraps finds it */
    for (int64_t z = 8; z < N3[0]; z += 64) {
        double uy, ux;
        umb((double)z, &uy, &ux);
        for (double r = 8; r < 3000; r += 8)
            for (int t = 0; t < 8; t++) {
                const double th = 0.3 + t * 0.7;
                const double q1 = jph(z, (int64_t)lround(uy + r * sin(th)), (int64_t)lround(ux + r * cos(th))), q2 = jph(z, (int64_t)lround(uy + (r + 2) * sin(th)), (int64_t)lround(ux + (r + 2) * cos(th)));
                if (q1 == q1 && q2 == q2 && fabs(q2 - q1) < 0.5) out += q2 - q1;
            }
    }
    const double s = out < 0 ? -1 : 1;
    const int64_t NR = (N3[0] + 3) / 4, NB = (N3[0] + zband - 1) / zband;
    zrow *R = malloc(sizeof *R * (size_t)NR);
    jjob jj = {R, s};
    uw_par_for(NR, judge_row, &jj);
    printf("uw judge: %s, %lld x %lld x %lld, U = %+g phi, %lld rows sampled, bands of %d rows\n", argv[2], (long long)N3[0], (long long)N3[1], (long long)N3[2], s, (long long)NR, zband);
    /* the sync's edge residuals per band */
    double *er = nullptr;
    int64_t *ebz = nullptr, ne = 0;
    if (edp) {
        FILE *ef = fopen(edp, "r");
        char line[512];
        int64_t cap = 0;
        while (ef && fgets(line, sizeof line, ef)) {
            long long zi, yi, xi, zj, yj, xj;
            double w, rs;
            if (line[0] == '#' || sscanf(line, "%lld %lld %lld %lld %lld %lld %lf %lf", &zi, &yi, &xi, &zj, &yj, &xj, &w, &rs) != 8) continue;
            if (ne == cap) cap = cap ? 2 * cap : 4096, er = realloc(er, sizeof *er * (size_t)cap), ebz = realloc(ebz, sizeof *ebz * (size_t)cap);
            er[ne] = fabs(rs), ebz[ne++] = (zi + zj + 192) / 4 / zband;   /* tile centre (side 192) in half-res rows */
        }
        if (ef) fclose(ef);
    }
    /* per band */
    printf("uw judge: per band: z rows | edges: n median p95 >0.25 | defects, islands per 1e6 loops | slips per 1e6 pairs | rays: reversal %%, slip %% | U_in median (spread over z, IQR over theta) | U_out | turns median (spread over z)\n");
    double *tv = malloc(sizeof *tv * (size_t)(NR + ne + 1));
    for (int64_t bnd = -1; bnd < NB; bnd++) {   /* -1: the whole scroll */
        const int64_t r0 = bnd < 0 ? 0 : bnd * zband / 4, r1 = bnd < 0 ? NR : ((bnd + 1) * zband / 4 < NR ? (bnd + 1) * zband / 4 : NR);
        double pl = 0, de = 0, pa = 0, sl = 0, ra = 0, rr = 0, rs = 0, iq = 0, is = 0;
        int64_t nn = 0;
        for (int64_t q = r0; q < r1; q++) {
            const zrow *o = &R[q];
            pl += o->plaq, de += o->def, pa += o->pairs, sl += o->slip, ra += o->rays, rr += o->rrev, rs += o->rslip, is += o->isl;
            if (o->rays > 50 && o->turns == o->turns) iq += o->uin_iqr, nn++;
        }
        if (ra < 1) continue;
        double em = NAN, e95 = NAN, eq = NAN;
        int64_t m = 0;
        for (int64_t e = 0; e < ne; e++)
            if (bnd < 0 || ebz[e] == bnd) tv[m++] = er[e];
        if (m) {
            int64_t big = 0;
            for (int64_t e = 0; e < m; e++) big += tv[e] > 0.25;
            eq = (double)big / (double)m, em = pct(tv, m, 0.5), e95 = pct(tv, m, 0.95);
        }
        double st[3][3];   /* uin, uout, turns: median over rows, p5, p95 */
        for (int w = 0; w < 3; w++) {
            int64_t k2 = 0;
            for (int64_t q = r0; q < r1; q++) {
                const zrow *o = &R[q];
                const double v = w == 0 ? o->uin : w == 1 ? o->uout : o->turns;
                if (o->rays > 50 && v == v) tv[k2++] = v;
            }
            st[w][0] = pct(tv, k2, 0.5), st[w][1] = pct(tv, k2, 0.05), st[w][2] = pct(tv, k2, 0.95);
        }
        if (bnd < 0) printf("  whole       ");
        else printf("  %5lld-%-5lld ", (long long)(bnd * zband), (long long)((bnd + 1) * zband < N3[0] ? (bnd + 1) * zband : N3[0]));
        printf("| %7lld %.3f %.3f %.3f | %8.0f %6.0f | %8.0f | %5.1f %5.1f | %+6.2f (%.2f, %.2f) | %+6.2f (%.2f) | %5.2f (%.2f)\n", (long long)m, em, e95, eq, pl ? 1e6 * de / pl : NAN, pl ? 1e6 * is / pl : NAN,
               pa ? 1e6 * sl / pa : NAN, 100 * rr / ra, 100 * rs / ra, st[0][0], st[0][2] - st[0][1], nn ? iq / (double)nn : NAN, st[1][0], st[1][2] - st[1][1], st[2][0],
               st[2][2] - st[2][1]);
    }
    printf("uw judge: the ideal scroll's one turn count: rows' median turns p5 .. p95 above; reversal %%: rays where two wraps cross\n");
    /* per turn */
    double tp[NK] = {0}, td[NK] = {0}, tpa[NK] = {0}, tsl[NK] = {0}, tdr[NK] = {0}, tdn[NK] = {0}, tds[NK] = {0}, tdsn[NK] = {0}, tis[NK] = {0};
    for (int64_t q = 0; q < NR; q++)
        for (int k = 0; k < NK; k++)
            tp[k] += R[q].tp[k], td[k] += R[q].td[k], tpa[k] += R[q].tpa[k], tsl[k] += R[q].tsl[k], tdr[k] += R[q].tdr[k], tdn[k] += R[q].tdn[k], tds[k] += R[q].tds[k],
                tdsn[k] += R[q].tdsn[k], tis[k] += R[q].tis[k];
    printf("uw judge: per turn: U | defects, islands per 1e6 loops | slips per 1e6 pairs | spacing dr (half-res voxels) | dr roughness |dr_k+1 - dr_k| / dr\n");
    for (int k = 0; k < NK; k++)
        if (tpa[k] > 20000) printf("  %+4d | %8.0f %6.0f | %8.0f | %6.2f | %.3f\n", k - K0, tp[k] ? 1e6 * td[k] / tp[k] : NAN, tp[k] ? 1e6 * tis[k] / tp[k] : NAN, 1e6 * tsl[k] / tpa[k], tdn[k] ? tdr[k] / tdn[k] : NAN, tdsn[k] ? tds[k] / tdsn[k] : NAN);
    if (outp) {
        char p[1200];
        snprintf(p, sizeof p, "%s.z.tsv", outp);
        FILE *zf = fopen(p, "w");
        if (zf) {
            fprintf(zf, "z\tloops\tdefects\tpairs\tslips\trays\trays_rev\trays_slip\tuin\tuin_iqr\tuout\tturns\n");
            for (int64_t q = 0; q < NR; q++)
                fprintf(zf, "%lld\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.3f\t%.3f\t%.3f\t%.3f\n", (long long)(q * 4), R[q].plaq, R[q].def, R[q].pairs, R[q].slip, R[q].rays, R[q].rrev,
                        R[q].rslip, R[q].uin, R[q].uin_iqr, R[q].uout, R[q].turns);
            fclose(zf);
        }
        snprintf(p, sizeof p, "%s.turn.tsv", outp);
        FILE *tf = fopen(p, "w");
        if (tf) {
            fprintf(tf, "U\tloops\tdefects\tpairs\tslips\tdr\tdr_rough\n");
            for (int k = 0; k < NK; k++)
                if (tpa[k] > 0) fprintf(tf, "%d\t%.0f\t%.0f\t%.0f\t%.0f\t%.3f\t%.4f\n", k - K0, tp[k], td[k], tpa[k], tsl[k], tdn[k] ? tdr[k] / tdn[k] : NAN, tdsn[k] ? tds[k] / tdsn[k] : NAN);
            fclose(tf);
        }
    }
    if (ctp && slp && slz >= 0 && slz < N3[0]) {
        zarr *ct = zarr_open(ctp);
        if (!ct) return fprintf(stderr, "uw judge: cannot open %s\n", ctp), 1;
        const int64_t *cs = zarr_shape(ct), cy = cs[1] - org[1] < 2 * N3[1] ? cs[1] - org[1] : 2 * N3[1], cx = cs[2] - org[2] < 2 * N3[2] ? cs[2] - org[2] : 2 * N3[2];
        uint8_t *b = malloc((size_t)(cy * cx)), *rgb = malloc((size_t)(cy * cx * 3));
        if (zarr_read(ct, (int64_t[]){2 * slz + org[0], org[1], org[2]}, (int64_t[]){1, cy, cx}, b)) return fprintf(stderr, "uw judge: slice read failed\n"), 1;
        for (int64_t y = 0; y + 1 < cy; y++)
            for (int64_t x = 0; x + 1 < cx; x++) {   /* CT pixel (y, x) is phase (y - 0.5) / 2, (x - 0.5) / 2 */
                const double py = (y - 0.5) / 2, px = (x - 0.5) / 2;
                const double u0 = jph_lin2(slz, py, px), u1 = jph_lin2(slz, py, px + 0.5), u2 = jph_lin2(slz, py + 0.5, px);
                uint8_t *o = &rgb[(y * cx + x) * 3];
                const uint8_t g = b[y * cx + x];
                if (u0 == u0 && ((u1 == u1 && floor(s * u1) != floor(s * u0)) || (u2 == u2 && floor(s * u2) != floor(s * u0)))) o[0] = 255, o[1] = 0, o[2] = 0;
                else o[0] = o[1] = o[2] = g;
            }
        FILE *pf = fopen(slp, "wb");
        if (pf) fprintf(pf, "P6\n%lld %lld\n255\n", (long long)cx, (long long)cy), fwrite(rgb, 1, (size_t)(cy * cx * 3), pf), fclose(pf);
        printf("uw judge: slice z %lld with the integer-U contours -> %s\n", slz, slp);
        free(b), free(rgb), zarr_close(ct);
    }
    if (ctp) {   /* ridges per turn */
        zarr *ct = zarr_open(ctp);
        if (!ct) return fprintf(stderr, "uw judge: cannot open %s\n", ctp), 1;
        const int64_t *cs = zarr_shape(ct), cy = cs[1] - org[1] < 2 * N3[1] ? cs[1] - org[1] : 2 * N3[1], cx = cs[2] - org[2] < 2 * N3[2] ? cs[2] - org[2] : 2 * N3[2];
        const int64_t nq = (N3[0] + rstep - 1) / rstep;
        const uint8_t **sl = calloc((size_t)nq, sizeof *sl);
        for (int64_t q = 0; q < nq; q++) {   /* the CT slice through the phase row's centre */
            uint8_t *b = malloc((size_t)(cy * cx));
            const int64_t zc = 2 * q * rstep + org[0];
            if (zc >= cs[0] || zarr_read(ct, (int64_t[]){zc, org[1], org[2]}, (int64_t[]){1, cy, cx}, b)) memset(b, 0, (size_t)(cy * cx));
            sl[q] = b;
        }
        _Atomic long long (*cnt)[NK][4] = calloc(RB, sizeof *cnt);
        double *ulr = malloc(sizeof *ulr * (size_t)nq * 2), *uir = ulr + nq;
        rgjob rg = {sl, cy, cx, org, s, prom, rstep, cnt, zband, ulr, uir};
        uw_par_for(nq, ridge_row, &rg);
        printf("uw judge: ridges per turn (every %d rows, 720 rays, prominence %g): per band: z rows | turns | ridges per turn | empty %% | 2+ %%\n", rstep, prom);
        long long tot[4] = {0, 0, 0, 0};
        for (int b = 0; b < RB && b < NB; b++) {
            long long c[4] = {0, 0, 0, 0};
            for (int k = 0; k < NK; k++)
                for (int e = 0; e < 4; e++) c[e] += cnt[b][k][e], tot[e] += cnt[b][k][e];
            const long long n = c[0] + c[1] + c[2] + c[3];
            if (n < 100) continue;
            printf("  %5lld-%-5lld | %8lld | %.3f | %5.1f | %5.1f\n", (long long)(b * zband), (long long)((b + 1) * zband), n, (double)(c[1] + 2 * c[2] + 3 * c[3]) / (double)n,
                   100.0 * (double)c[0] / (double)n, 100.0 * (double)(c[2] + c[3]) / (double)n);
        }
        const long long nt = tot[0] + tot[1] + tot[2] + tot[3];
        printf("  whole       | %8lld | %.3f | %5.1f | %5.1f\n", nt, nt ? (double)(tot[1] + 2 * tot[2] + 3 * tot[3]) / (double)nt : NAN, nt ? 100.0 * (double)tot[0] / (double)nt : NAN,
               nt ? 100.0 * (double)(tot[2] + tot[3]) / (double)nt : NAN);
        printf("uw judge: the scroll's own extent along the rays (U at the first and last CT ridge, medians over rays and rows): per band: z rows | U_first_ridge | U_last_ridge | turns between (p5 .. p95 over rows)\n");
        for (int64_t b = 0; b < NB; b++) {
            double *v = malloc(sizeof *v * (size_t)nq * 3), *v2 = v + nq, *v3 = v2 + nq;
            int64_t n = 0;
            for (int64_t q = 0; q < nq; q++)
                if (q * rstep / zband == b && ulr[q] == ulr[q]) v[n] = uir[q], v2[n] = ulr[q], v3[n] = ulr[q] - uir[q], n++;
            if (n) {
                const double a = pct(v, n, 0.5), c = pct(v2, n, 0.5), t5 = pct(v3, n, 0.05), t95 = pct(v3, n, 0.95), t50 = pct(v3, n, 0.5);
                printf("  %5lld-%-5lld | %+6.2f | %+6.2f | %5.2f (%.2f .. %.2f)\n", (long long)(b * zband), (long long)((b + 1) * zband), a, c, t50, t5, t95);
            }
            free(v);
        }
        printf("uw judge: ridges per turn, map: rows z band, columns U (mean ridges per turn; . under 200 turns)\n      ");
        for (int k = 0; k < NK; k++) {
            long long a = 0;
            for (int b = 0; b < RB; b++) a += cnt[b][k][0] + cnt[b][k][1] + cnt[b][k][2] + cnt[b][k][3];
            if (a >= 2000) printf(" %+4d", k - K0);
        }
        printf("\n");
        for (int b = 0; b < RB && b < NB; b++) {
            printf("  %5lld", (long long)(b * zband));
            for (int k = 0; k < NK; k++) {
                long long a = 0;
                for (int b2 = 0; b2 < RB; b2++) a += cnt[b2][k][0] + cnt[b2][k][1] + cnt[b2][k][2] + cnt[b2][k][3];
                if (a < 2000) continue;
                const long long n = cnt[b][k][0] + cnt[b][k][1] + cnt[b][k][2] + cnt[b][k][3];
                if (n < 200) printf("    .");
                else printf(" %4.2f", (double)(cnt[b][k][1] + 2 * cnt[b][k][2] + 3 * cnt[b][k][3]) / (double)n);
            }
            printf("\n");
        }
        if (outp) {
            char p[1200];
            snprintf(p, sizeof p, "%s.ridges.tsv", outp);
            FILE *rf = fopen(p, "w");
            if (rf) {
                fprintf(rf, "z0\tU\tturns0\tturns1\tturns2\tturns3+\n");
                for (int b = 0; b < RB && b < NB; b++)
                    for (int k = 0; k < NK; k++)
                        if (cnt[b][k][0] + cnt[b][k][1] + cnt[b][k][2] + cnt[b][k][3]) fprintf(rf, "%lld\t%d\t%lld\t%lld\t%lld\t%lld\n", (long long)(b * zband), k - K0, (long long)cnt[b][k][0], (long long)cnt[b][k][1], (long long)cnt[b][k][2], (long long)cnt[b][k][3]);
                fclose(rf);
            }
        }
        for (int64_t q = 0; q < nq; q++) free((void *)sl[q]);
        free(sl), free(cnt), free(ulr), zarr_close(ct);
    }
    if (cmp) {   /* streamed by z plane */
        FILE *g = uw_open(cmp, 0);
        if (!g) return fprintf(stderr, "uw judge: cannot read %s\n", cmp), 1;
        void *pb = malloc(PL * (i16 ? 2 : 4));
        int64_t *hist = calloc(64, sizeof *hist);   /* round(U_a - U_b) + 32 over the whole scroll: the gauge */
        int64_t (*bh)[64] = calloc((size_t)NB, sizeof *bh), (*kh)[64] = calloc(NK, sizeof *kh);
        double *fr = malloc(sizeof *fr * 1000000);
        int64_t nfr = 0;
        double sb = 0;   /* the other's outward sign from the agreement: s_b = sign of sum U_a phi_b */
        for (int64_t z = 0; z < N3[0]; z++) {
            if (fread(pb, i16 ? 2 : 4, PL, g) != PL) return fprintf(stderr, "uw judge: %s is short\n", cmp), 1;
            if (z % 2) continue;
            for (size_t i = 0; i < PL; i += 2) {
                const double pa2 = jph(z, (int64_t)(i / (size_t)N3[2]), (int64_t)(i % (size_t)N3[2]));
                const double pbv = i16 ? (((int16_t *)pb)[i] == INT16_MIN ? NAN : ((int16_t *)pb)[i] / 128.0) : ((float *)pb)[i];
                if (!(pa2 == pa2 && pbv == pbv)) continue;
                if (sb == 0) sb = 1;   /* both syncs share the tiles and their signs: the same s */
                const double d = s * pa2 - s * pbv;
                const long di = lround(d) + 32;
                if (di < 0 || di >= 64) continue;
                hist[di]++, bh[z / zband][di]++;
                const int k = (int)floor(s * pa2) + K0;
                if (k >= 0 && k < NK) kh[k][di]++;
                if (nfr < 1000000 && (i * 7 + (size_t)z) % 97 == 0) fr[nfr++] = fabs(wrap1(d));
            }
        }
        uw_close(g, cmp);
        int gi = 0;
        for (int i = 0; i < 64; i++)
            if (hist[i] > hist[gi]) gi = i;
        int64_t tot = 0;
        for (int i = 0; i < 64; i++) tot += hist[i];
        printf("uw judge --cmp %s: %lld voxels in common, gauge %+d turns; integer turn differs at %.4f; |fractional difference| median %.4f turn\n", cmp, (long long)tot, gi - 32,
               tot ? 1 - (double)hist[gi] / (double)tot : NAN, pct(fr, nfr, 0.5));
        printf("  per band (z rows: share differing):");
        for (int64_t bnd = 0; bnd < NB; bnd++) {
            int64_t t2 = 0;
            for (int i = 0; i < 64; i++) t2 += bh[bnd][i];
            if (t2 > 1000) printf(" %lld %.3f;", (long long)(bnd * zband), 1 - (double)bh[bnd][gi] / (double)t2);
        }
        printf("\n  per turn (U: share differing):");
        for (int k = 0; k < NK; k++) {
            int64_t t2 = 0;
            for (int i = 0; i < 64; i++) t2 += kh[k][i];
            if (t2 > 10000) printf(" %+d %.3f;", k - K0, 1 - (double)kh[k][gi] / (double)t2);
        }
        printf("\n");
        free(pb), free(hist), free(bh), free(kh), free(fr);
    }
    free(R), free(tv), free(er), free(ebz), free(buf);
    return 0;
}
