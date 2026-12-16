/* uw trace PHASE NZ NY NX UMB WRAPSDIR CT --org Z,Y,X [--i16] [--native 4] [--seed-row R] [--wraps 505,510,515,518] [--snap 3]
            [--min 80] [--rows N] [--out PREFIX]
   Sheets traced upward through the CT alone, the phase only read: from each listed wrap (WRAPSDIR/wNNN tifxyz, level-0 voxels =
   CT-level x --native) at vertex row R (default: the middle of the lower half), every column's vertex steps up one phase row
   (2 CT slices) at a time and snaps to the nearest CT ridge along the sheet's normal (from its wrap neighbours; the ray where
   they are missing) within +-snap voxels, taking the median move of its 9 wrap neighbours; a column stops after 6 steps in a row
   without a ridge over --min, or after --rows. At every step U = s phi
   there is read (its start value 4 steps in, once on the ridge): a drift of over 0.75 turn is where the phase puts a turn into a
   sheet that the CT shows as continuous.
   Caveat (PHerc1667): in crushed regions columns lose their sheet within ~100-150 phase rows (sheets move more than the snap
   window between slices), so the drift there measures the tracer, not the phase; not a judge metric.
   Report: per band of 256 rows, columns alive, the median drift, the share drifted by over half a turn; the first crossing of
   every column (theta sector, z band, U); --out PREFIX: PREFIX.cross.tsv (wrap, column, z, y, x, U start, U there). */
#include "uwpar.h"
#include "uwio.h"
#include "uwzarr.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int64_t TN[3];
static const int16_t *TI;
static const float *TF;
static double tph(int64_t z, int64_t y, int64_t x)
{
    if (z < 0 || y < 0 || x < 0 || z >= TN[0] || y >= TN[1] || x >= TN[2]) return NAN;
    const size_t i = ((size_t)z * (size_t)TN[1] + (size_t)y) * (size_t)TN[2] + (size_t)x;
    if (TI) return TI[i] == INT16_MIN ? NAN : TI[i] / 128.0;
    return TF[i];
}
static double tph_lin(double z, double y, double x)
{
    const int64_t z0 = (int64_t)floor(z), y0 = (int64_t)floor(y), x0 = (int64_t)floor(x);
    const double fz = z - z0, fy = y - y0, fx = x - x0;
    double v = 0;
    for (int c = 0; c < 8; c++) {
        const double w = (c & 4 ? fz : 1 - fz) * (c & 2 ? fy : 1 - fy) * (c & 1 ? fx : 1 - fx);
        if (w == 0) continue;
        const double s = tph(z0 + (c >> 2 & 1), y0 + (c >> 1 & 1), x0 + (c & 1));
        if (!(s == s)) return NAN;
        v += w * s;
    }
    return v;
}
static int tnc;
static double (*TCV)[3];
static void tumb(double z, double *y, double *x)   /* half-res box voxels */
{
    if (z <= TCV[0][0] || tnc == 1) { *y = TCV[0][1], *x = TCV[0][2]; return; }
    for (int i = 1; i < tnc; i++)
        if (z <= TCV[i][0]) {
            const double t = (z - TCV[i - 1][0]) / fmax(TCV[i][0] - TCV[i - 1][0], 1e-9);
            *y = TCV[i - 1][1] + t * (TCV[i][1] - TCV[i - 1][1]), *x = TCV[i - 1][2] + t * (TCV[i][2] - TCV[i - 1][2]);
            return;
        }
    *y = TCV[tnc - 1][1], *x = TCV[tnc - 1][2];
}
static float *rtif(const char *path, int *w, int *h)   /* our own uncompressed float32 tifxyz */
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long L = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)L);
    if (fread(b, 1, (size_t)L, f) != (size_t)L) return fclose(f), free(b), nullptr;
    fclose(f);
    uint32_t ifd;
    memcpy(&ifd, b + 4, 4);
    uint16_t ne;
    memcpy(&ne, b + ifd, 2);
    uint32_t W = 0, H = 0, off = 0;
    for (int i = 0; i < ne; i++) {
        uint16_t tag, ty;
        uint32_t c, v;
        memcpy(&tag, b + ifd + 2 + 12 * i, 2), memcpy(&ty, b + ifd + 4 + 12 * i, 2), memcpy(&c, b + ifd + 6 + 12 * i, 4), memcpy(&v, b + ifd + 10 + 12 * i, 4);
        if (ty == 3) v &= 0xffff;
        if (tag == 256) W = v;
        if (tag == 257) H = v;
        if (tag == 273) off = v;
    }
    float *o = malloc(sizeof *o * (size_t)W * H);
    memcpy(o, b + off, sizeof *o * (size_t)W * H);
    free(b);
    *w = (int)W, *h = (int)H;
    return o;
}

static int cmpd_t(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
typedef struct { double y, x, u0; int alive, crossed, miss; } col;   /* miss: steps in a row without a ridge in the window */   /* y, x: CT-level voxels */
typedef struct { col *C; int n; const double *sy, *sx; const int *cw; double *mv;   /* mv: per column the move (y, x) proposed this step */ const uint8_t *sl[3]; int64_t cy, cx; double zct, uy, ux, snap, mn, s; const long long *org; int64_t prow; } tjob;
static double ctv(const tjob *J, int k, double y, double x)   /* bilinear in CT slice k; -1 outside */
{
    y -= (double)J->org[1], x -= (double)J->org[2];
    const int64_t y0 = (int64_t)floor(y), x0 = (int64_t)floor(x);
    if (y0 < 0 || x0 < 0 || y0 + 1 >= J->cy || x0 + 1 >= J->cx) return -1;
    const double fy = y - y0, fx = x - x0;
    const uint8_t *p = J->sl[k] + y0 * J->cx + x0;
    return (1 - fy) * ((1 - fx) * p[0] + fx * p[1]) + fy * ((1 - fx) * p[J->cx] + fx * p[J->cx + 1]);
}
static void step_cols(int64_t a, void *p)
{
    const tjob *J = p;
    for (int64_t i = a * 256; i < (a + 1) * 256 && i < J->n; i++) {
        col *c = &J->C[i];
        J->mv[2 * i] = J->mv[2 * i + 1] = NAN;
        if (!c->alive) continue;
        const double uy = 2 * J->uy + 0.5 + (double)J->org[1], ux = 2 * J->ux + 0.5 + (double)J->org[2];
        double ry = c->y - uy, rx = c->x - ux;
        double rl = fmax(hypot(ry, rx), 1e-6);
        ry /= rl, rx /= rl;
        /* snap along the sheet's normal in the slice where the neighbouring columns of the same wrap give its tangent (rays run
           nearly along the sheets where the scroll is crushed); the ray otherwise; the normal's sign: outward */
        if (i > 0 && i + 1 < J->n && J->cw[i - 1] == J->cw[i] && J->cw[i + 1] == J->cw[i] && J->C[i - 1].alive && J->C[i + 1].alive) {
            const double ty = J->sy[i + 1] - J->sy[i - 1], tx = J->sx[i + 1] - J->sx[i - 1], tl = hypot(ty, tx);
            if (tl > 0.5 && tl < 40) {
                double ny = -tx / tl, nx = ty / tl;
                if (ny * ry + nx * rx < 0) ny = -ny, nx = -nx;
                ry = ny, rx = nx;
            }
        }
        (void)rl;
        /* the profile along the ray, then the local maximum nearest to where the sheet was (not the brightest in the window: a
           brighter neighbour sheet would capture the column) */
        double pv[64];
        int np = 0, ok = 1;
        for (double t = -J->snap - 0.5; t <= J->snap + 0.5 + 1e-9 && np < 64; t += 0.5) {
            double v = 0;
            for (int k = 0; k < 3 && ok; k++)
                for (int u = -1; u <= 1; u++) {
                    const double cv = ctv(J, k, c->y + (t + u) * ry, c->x + (t + u) * rx);
                    if (cv < 0) { ok = 0; break; }
                    v += cv;
                }
            pv[np++] = v / 9;
        }
        if (!ok) { c->alive = 0, c->crossed |= 2; continue; }
        double best = -1, bt = 0, bd = 1e9;
        for (int k = 1; k + 1 < np; k++)
            if (pv[k] >= pv[k - 1] && pv[k] >= pv[k + 1]) {
                const double t = -J->snap + 0.5 * (k - 1);
                if (fabs(t) < bd) bd = fabs(t), best = pv[k], bt = t;
            }
        if (best < J->mn) {   /* no ridge here: stay, and stop after 6 such steps in a row */
            if (++c->miss >= 6) c->alive = 0, c->crossed |= best < 0 ? 4 : 8;
            continue;
        }
        c->miss = 0;
        J->mv[2 * i] = bt * ry, J->mv[2 * i + 1] = bt * rx;
    }
}

int cmd_trace(int argc, char **argv)
{
    if (argc < 9) return fprintf(stderr, "usage: uw trace PHASE NZ NY NX UMB WRAPSDIR CT --org Z,Y,X [--i16] [--native 4] [--seed-row R] [--wraps 505,510,515,518] [--snap 3] [--min 80] [--rows N] [--out PREFIX]\n"), 2;
    TN[0] = atoll(argv[3]), TN[1] = atoll(argv[4]), TN[2] = atoll(argv[5]);
    int i16 = 0, seed = -1, rows = 1 << 30;
    long long org[3] = {0, 0, 0};
    double nat = 4, snap = 3, mn = 80;
    const char *wl = "505,510,515,518", *outp = nullptr;
    for (int i = 9; i < argc; i++) {
        if (!strcmp(argv[i], "--i16")) i16 = 1;
        else if (i + 1 >= argc) break;
        else if (!strcmp(argv[i], "--org")) sscanf(argv[++i], "%lld,%lld,%lld", &org[0], &org[1], &org[2]);
        else if (!strcmp(argv[i], "--native")) nat = atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed-row")) seed = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--wraps")) wl = argv[++i];
        else if (!strcmp(argv[i], "--snap")) snap = atof(argv[++i]);
        else if (!strcmp(argv[i], "--min")) mn = atof(argv[++i]);
        else if (!strcmp(argv[i], "--rows")) rows = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out")) outp = argv[++i];
    }
    const size_t N = (size_t)(TN[0] * TN[1] * TN[2]);
    void *buf = malloc(N * (i16 ? 2 : 4));
    FILE *f = uw_open(argv[2], 0);
    if (!buf || !f || fread(buf, i16 ? 2 : 4, N, f) != N) return fprintf(stderr, "uw trace: cannot read %s\n", argv[2]), 1;
    uw_close(f, argv[2]);
    if (i16) TI = buf;
    else TF = buf;
    f = fopen(argv[6], "r");
    double a, b, c;
    while (f && fscanf(f, "%lf %lf %lf", &a, &b, &c) == 3) TCV = realloc(TCV, sizeof *TCV * (size_t)(tnc + 1)), TCV[tnc][0] = a / 2, TCV[tnc][1] = b / 2, TCV[tnc++][2] = c / 2;
    if (f) fclose(f);
    if (!tnc) return fprintf(stderr, "uw trace: no umbilicus\n"), 1;
    zarr *ct = zarr_open(argv[8]);
    if (!ct) return fprintf(stderr, "uw trace: cannot open %s\n", argv[8]), 1;
    nt_arr_cache(ct->a, (int64_t)4 << 30);   /* a 128-deep slab of chunks whole: slices are read one by one upward */
    const int64_t *cs = zarr_shape(ct), cy = cs[1] - org[1] < 2 * TN[1] ? cs[1] - org[1] : 2 * TN[1], cx = cs[2] - org[2] < 2 * TN[2] ? cs[2] - org[2] : 2 * TN[2];
    /* the outward sign, as uw wraps finds it */
    double out = 0;
    for (int64_t z = 8; z < TN[0]; z += 64) {
        double uy, ux;
        tumb((double)z, &uy, &ux);
        for (double r = 8; r < 3000; r += 8)
            for (int t = 0; t < 8; t++) {
                const double th = 0.3 + t * 0.7, q1 = tph_lin((double)z, uy + r * sin(th), ux + r * cos(th)), q2 = tph_lin((double)z, uy + (r + 2) * sin(th), ux + (r + 2) * cos(th));
                if (q1 == q1 && q2 == q2 && fabs(q2 - q1) < 0.5) out += q2 - q1;
            }
    }
    const double s = out < 0 ? -1 : 1;
    /* seeds */
    col *C = nullptr;
    int nC = 0, *cw = nullptr;   /* cw: the wrap of each column */
    int wraps[64], nwr = 0, R = 0;
    for (const char *p = wl; *p && nwr < 64;) {
        wraps[nwr++] = atoi(p);
        while (*p && *p != ',') p++;
        if (*p == ',') p++;
    }
    double zseed = -1;
    for (int k = 0; k < nwr; k++) {
        char p[1400];
        int w, h, w2, h2, w3, h3;
        snprintf(p, sizeof p, "%s/w%03d/z.tif", argv[7], wraps[k]);
        float *Z = rtif(p, &w, &h);
        snprintf(p, sizeof p, "%s/w%03d/y.tif", argv[7], wraps[k]);
        float *Y = rtif(p, &w2, &h2);
        snprintf(p, sizeof p, "%s/w%03d/x.tif", argv[7], wraps[k]);
        float *X = rtif(p, &w3, &h3);
        if (!Z || !Y || !X || w != w2 || w != w3 || h != h2 || h != h3) return fprintf(stderr, "uw trace: cannot read wrap w%03d\n", wraps[k]), 1;
        R = h;
        const int row = seed >= 0 ? seed : h / 4;
        for (int j = 0; j < w; j++) {
            const size_t o = (size_t)row * w + j;
            if (Z[o] < 0) continue;
            C = realloc(C, sizeof *C * (size_t)(nC + 1)), cw = realloc(cw, sizeof *cw * (size_t)(nC + 1));
            C[nC] = (col){Y[o] / nat, X[o] / nat, NAN, 1, 0, 0}, cw[nC++] = wraps[k];
            zseed = Z[o] / nat;
        }
        free(Z), free(Y), free(X);
    }
    if (!nC) return fprintf(stderr, "uw trace: no seed vertices\n"), 1;
    (void)R;
    const int64_t z0 = (int64_t)lround(zseed);   /* CT-level z of the seed row (all wraps share the row grid) */
    int64_t pr0 = (int64_t)lround((zseed - (double)org[0] - 0.5) / 2);
    printf("uw trace: %d columns from %d wraps, seed at phase row %lld (CT z %lld), U = %+g phi, snap +-%g, min %g\n", nC, nwr, (long long)pr0, (long long)z0, s, snap, mn);
    for (int i = 0; i < nC; i++) {
        const double ph = tph_lin((double)pr0, (C[i].y - (double)org[1] - 0.5) / 2, (C[i].x - (double)org[2] - 0.5) / 2);
        C[i].u0 = ph == ph ? s * ph : NAN;
        if (!(ph == ph)) C[i].alive = 0;
    }
    FILE *xf = nullptr;
    if (outp) {
        char p[1200];
        snprintf(p, sizeof p, "%s.cross.tsv", outp);
        xf = fopen(p, "w");
        if (xf) fprintf(xf, "wrap\tcol\tz\ty\tx\ttheta\tr\tu0\tu\n");
    }
    uint8_t *sl[3];
    for (int k = 0; k < 3; k++) sl[k] = malloc((size_t)(cy * cx));
    enum { ZB = 256, NBD = 64, NTH = 12 };
    long long alive[NBD] = {0}, cross[NBD] = {0}, xth[NBD][NTH] = {{0}};
    double *dv = malloc(sizeof *dv * (size_t)nC), *sy = malloc(sizeof *sy * (size_t)nC), *sx = malloc(sizeof *sx * (size_t)nC), *mv = malloc(sizeof *mv * 2 * (size_t)nC);
    double dmed[NBD];
    for (int b = 0; b < NBD; b++) dmed[b] = NAN;
    int steps = 0;
    for (int64_t pr = pr0 + 1; pr < TN[0] && steps < rows; pr++, steps++) {
        const int64_t zc = 2 * pr + org[0];   /* the row's two CT slices, and one above */
        for (int k = 0; k < 3; k++)
            if (zc + k - 1 >= cs[0] || zarr_read(ct, (int64_t[]){zc + k - 1, org[1], org[2]}, (int64_t[]){1, cy, cx}, sl[k])) memset(sl[k], 0, (size_t)(cy * cx));
        double uy, ux;
        tumb((double)pr, &uy, &ux);
        for (int i = 0; i < nC; i++) sy[i] = C[i].y, sx[i] = C[i].x;
        tjob J = {C, nC, sy, sx, cw, mv, {sl[0], sl[1], sl[2]}, cy, cx, (double)zc, uy, ux, snap, mn, s, org, pr};
        uw_par_for((nC + 255) / 256, step_cols, &J);
        for (int i = 0; i < nC; i++) {   /* the sheet moves as a whole: each column takes the median move of the 9 columns of its wrap
                                            around it (its own included), so one noisy ridge pick does not carry it to a neighbour sheet */
            if (!C[i].alive) continue;
            double my[9], mx[9];
            int n = 0;
            for (int d = -4; d <= 4; d++) {
                const int j = i + d;
                if (j < 0 || j >= nC || cw[j] != cw[i] || !(mv[2 * j] == mv[2 * j])) continue;
                my[n] = mv[2 * j], mx[n++] = mv[2 * j + 1];
            }
            if (n < 3) continue;
            qsort(my, (size_t)n, sizeof *my, cmpd_t), qsort(mx, (size_t)n, sizeof *mx, cmpd_t);
            C[i].y += my[n / 2], C[i].x += mx[n / 2];
        }
        const int b = (int)(pr / ZB) < NBD ? (int)(pr / ZB) : NBD - 1;
        int nd = 0;
        for (int i = 0; i < nC; i++) {
            col *c = &C[i];
            if (!c->alive) continue;
            const double ph = tph_lin((double)pr, (c->y - (double)org[1] - 0.5) / 2, (c->x - (double)org[2] - 0.5) / 2);
            if (!(ph == ph)) continue;
            if (steps < 4) { c->u0 = s * ph; continue; }   /* the start value once the column sits on its ridge (4 steps in) */
            const double d = s * ph - c->u0;
            dv[nd++] = d;
            if (!(c->crossed & 1) && fabs(d) > 0.75) {
                c->crossed |= 1, cross[b]++;
                const double th = atan2((c->y - (double)org[1] - 0.5) / 2 - uy, (c->x - (double)org[2] - 0.5) / 2 - ux);
                const int ts = (int)((th < 0 ? th + 2 * M_PI : th) / (2 * M_PI) * NTH) % NTH;
                xth[b][ts]++;
                if (xf) fprintf(xf, "%d\t%d\t%lld\t%.1f\t%.1f\t%.3f\t%.1f\t%.3f\t%.3f\n", cw[i], i, (long long)pr, c->y, c->x, th, hypot((c->y - (double)org[1] - 0.5) / 2 - uy, (c->x - (double)org[2] - 0.5) / 2 - ux), c->u0, s * ph);
            }
        }
        if (pr % ZB == ZB - 1 || pr == TN[0] - 1) {   /* band summary at its last row */
            if (nd) {
                for (int i = 0; i < nd; i++) dv[i] = fabs(dv[i]);
                qsort(dv, (size_t)nd, sizeof *dv, cmpd_t);
                dmed[b] = dv[nd / 2];
            }
            alive[b] = nd;
        }
    }
    if (xf) fclose(xf);
    printf("uw trace: per band (phase rows): columns alive at the band's top | median |U drift| | columns first drifting over 0.75 turn here | by theta sector (12, from the cut)\n");
    long long tc = 0;
    for (int b = 0; b < NBD; b++) {
        if (!alive[b] && !cross[b]) continue;
        tc += cross[b];
        printf("  %5d-%-5d | %7lld | %.3f | %6lld |", b * ZB, (b + 1) * ZB, alive[b], dmed[b], cross[b]);
        for (int t = 0; t < NTH; t++) printf(" %lld", xth[b][t]);
        printf("\n");
    }
    printf("uw trace: %lld of %d columns drifted over 0.75 turn before they stopped\n", tc, nC);
    {
        int dk[4] = {0, 0, 0, 0};
        for (int i = 0; i < nC; i++) dk[C[i].alive ? 0 : C[i].crossed & 2 ? 1 : C[i].crossed & 4 ? 2 : 3]++;
        printf("uw trace: columns at the end: alive %d, stopped: outside the CT %d, no ridge within the window %d, ridge under --min %d\n", dk[0], dk[1], dk[2], dk[3]);
    }
    for (int k = 0; k < 3; k++) free(sl[k]);
    free(C), free(cw), free(dv), free(sy), free(sx), free(mv), free(buf), zarr_close(ct);
    return 0;
}
