/* synscroll: synthetic scroll blocks with exact labels. One papyrus sheet wound as a spiral around a hollow core, optionally thrown
   into an S-fold; every voxel's place in the sheet is known by construction.

   Geometry. A closed guide curve (a ring; with a fold, a ring holding arc - limb - arc back) is drawn in every section across the
   scroll, its parameters changing slowly along z. d = signed distance to it (outward > 0). The sheet lies on the surfaces
   d = P(x, k + a / 2 pi), a the angle about the centre: P is the running sum of thickness + gap, so the sheets keep their thickness
   round a fold, those too far from the guide to enter the fold bridge over it, and k is the turn as the sheet itself counts it. Along
   a ray through an S-fold k goes up, down and up again.
   W = k + (d - P_k) / (P_k+1 - P_k) is the continuous turn coordinate (integer on the middle of the sheet).
   u is the sheet's length measured along its middle line in the section (0 at the inner end), v the height (z), w the depth in the
   sheet from recto (-.5, towards the core) to verso (.5). u is exact in each section; between sections the fold may change shape, so
   the sheet is stretched a little there (reported).

   synscroll OUTDIR --nz 384 --n 2048 --shape s|mild|v|none --seed 1 [--turn DEG] [--limb L] [--rad R] [--ring RHO] [--outer R: the scan's radius] [--split 1|0] [--press .2: more = fewer gaps] [--tex .2 --blur .6 --rim .7 --noise 8: the look] [--damage 0..1, or apart: --fuse --pieces --loose] [--crumple 1] [--strands 0..1: up to three strands a sheet, that part and rejoin, inside stacks too] [--bunch 0: more = stacks and wide gaps side by side] [--pores .3] [--wander 0: voxels each sheet strays on its own over 25-60 voxels, touching and leaving its neighbours] [--shut 0: how far a fused stack presses its strands' openings shut, 0..1] [--lumps 0: thickness along a sheet, a share] (both want --lattice 8) [--thick 7.6 --thickvar 1.3 (over the sheet) --turnvar 0 (turn to turn, a share)] [--fib 1.6: a fibre strip, voxels] [--lattice 16: 8 bends smoothly, 8 times the memory] [--box Z,Y,X,S]... [--fine Z,Y,X,S] [--truth 0: boxes only] [--whole 0: with --truth 0, only the boxes are worked out: the same boxes and mid.f32, in less time; the shares in meta.txt are then the boxes' own] [-j threads]
   [--flow R: a round scroll of radius R, pressed and folded by a map that keeps area: --oval --eddies --eddy --eddysize --unrest --flowz; wants --shape none --ply] [--turnnoise 1: 0 = the old noise, a pattern every 17 rows and columns; only to make old blocks again]
   recipes.txt has settings that go together; README.md says what is wrong with them.
   OUTDIR: ct.u8 (nz n n); half resolution (every even voxel; nz/2 n/2 n/2): u.f32 v.f32 depth.f32 (w; not w.f32, which a Windows directory takes for W.f32) (-1 outside papyrus), s.i32 (sheet id),
   turn.i32 (-1), hinge.f32 (length along the sheet to the nearest place where it turns back; 1e6: none), flags.u8 (1 papyrus, 2 papyrus
   missing here, 4 the sheet runs back: its verso faces the core, 8 touches the next sheet inward, 16 outward,
   32 its two fibre layers are apart here (still one turn), 64 whole here but apart in the --split 1 block of the same seed,
   128 no length label: the count along the sheet is over 5 % off its true length here; or not a shape a sheet can take: a turn that enters the fold at one height and bridges over it at another;
   in the vertical fold, where its height changes by over .4 a voxel round the scroll or the sheet is
   squeezed or pulled round it by over .6-1.7; smaller stretch is everywhere in that fold: v is slanted there and above it), W.f32 (the turn as a running number, defined in the gaps too; NaN: outside the sheet);
   dmg.u8 (with --damage: 1 fused to the neighbour, no seam to see; 2 a crack; 4 a piece moved off its place, mid.f32 and W keep the place;
   8 a loose flake, of no turn; 16 a bright grain; 32 no label for a trainer: turns under 3 voxels apart, a closed loop, or a sheet hanging back over itself in or beside a crumpled patch; 64 in a crumpled patch: labelled, but hard to follow by eye), mid.f32 (nv nu 3): the middle surface z y x every 8 voxels of u and v (NaN: none); meta.txt. */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

static const double PI = 3.14159265358979323846;
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) fprintf(stderr, "synscroll: no memory\n"), exit(1); return p; }
static double dmin(double a, double b) { return a < b ? a : b; }
static double dmax(double a, double b) { return a > b ? a : b; }
static double smooth01(double t) { t = dmin(1, dmax(0, t)); return t * t * (3 - 2 * t); }

/* ---- value noise, smooth, about N(0, 1); pure function of seed and place ---- */
static uint64_t mix(uint64_t h) { h ^= h >> 30, h *= 0xbf58476d1ce4e5b9u, h ^= h >> 27, h *= 0x94d049bb133111ebu; return h ^ h >> 31; }
static const uint64_t HK = 0x9e3779b97f4a7c15u;
static uint64_t step(uint64_t h, int64_t c) { return mix(h ^ ((uint64_t)c + HK + (h << 6))); }   /* one coordinate into the hash */
static double unit(uint64_t h) { return ((double)(h >> 11) / 9007199254740992.0 - 0.5) * 2; }
/* the corners of a cell, coordinate i in bit i: their hashes (of the first n coordinates) and weights */
static void corners(uint64_t seed, const double *x, int n, uint64_t *h, double *w)
{
    h[0] = mix(seed + HK), w[0] = 1;
    for (int i = 0; i < n; i++) {
        const int64_t b = (int64_t)floor(x[i]);
        const double f = smooth01(x[i] - (double)b);
        for (int j = 0, m = 1 << i; j < m; j++) h[j + m] = step(h[j], b + 1), h[j] = step(h[j], b), w[j + m] = w[j] * f, w[j] *= 1 - f;
    }
}
static double noise(uint64_t seed, const double *x, int n)
{
    uint64_t h[16];
    double w[16], s = 0, v2 = 0;
    corners(seed, x, n, h, w);
    for (int m = 0; m < 1 << n; m++) s += w[m] * unit(h[m]), v2 += w[m] * w[m];
    return s / sqrt(v2 / 3);
}
/* ---- the same noise along a line ----
   Many places in a row share their cells' hashes, and four are weighed at a time. Every sum is taken in noise()'s order, so the numbers are
   its own to the last bit (build with -ffp-contract=off). Without AVX2 the plain loops give the same. */
#ifdef __AVX2__
typedef __m256d v4;
static inline void turned(const double *a, const double *b, const double *c, const double *d, v4 *o)   /* four rows of four, transposed */
{
    const v4 p = _mm256_loadu_pd(a), q = _mm256_loadu_pd(b), r = _mm256_loadu_pd(c), t = _mm256_loadu_pd(d);
    const v4 e = _mm256_unpacklo_pd(p, q), f = _mm256_unpackhi_pd(p, q), g = _mm256_unpacklo_pd(r, t), h = _mm256_unpackhi_pd(r, t);
    o[0] = _mm256_permute2f128_pd(e, g, 0x20), o[1] = _mm256_permute2f128_pd(f, h, 0x20), o[2] = _mm256_permute2f128_pd(e, g, 0x31), o[3] = _mm256_permute2f128_pd(f, h, 0x31);
}
#endif
/* noise at n places that differ in the last coordinate only, given by the corners (nc = 4 or 8) of the others: T[(c - c0) nc + m], the lattice's
   values at the last coordinate's cells; c, f: each place's cell and its smooth part. All arrays hold a multiple of 4 */
static void along(const double *w, int nc, const double *T, const int32_t *c, int32_t c0, const double *f, int64_t n, double *o)
{
#ifdef __AVX2__
    const v4 one = _mm256_set1_pd(1), three = _mm256_set1_pd(3);
    for (int64_t i = 0; i < n; i += 4) {
        const v4 g = _mm256_loadu_pd(f + i), e = _mm256_sub_pd(one, g);
        const double *a[4];
        for (int j = 0; j < 4; j++) a[j] = T + (int64_t)(c[i + j] - c0) * nc;
        v4 s = _mm256_setzero_pd(), v = s, l[4];
        for (int m = 0; m < nc; m += 4) {
            turned(a[0] + m, a[1] + m, a[2] + m, a[3] + m, l);
            for (int k = 0; k < 4; k++) { const v4 q = _mm256_mul_pd(_mm256_set1_pd(w[m + k]), e); s = _mm256_add_pd(s, _mm256_mul_pd(q, l[k])), v = _mm256_add_pd(v, _mm256_mul_pd(q, q)); }
        }
        for (int m = 0; m < nc; m += 4) {
            turned(a[0] + nc + m, a[1] + nc + m, a[2] + nc + m, a[3] + nc + m, l);
            for (int k = 0; k < 4; k++) { const v4 q = _mm256_mul_pd(_mm256_set1_pd(w[m + k]), g); s = _mm256_add_pd(s, _mm256_mul_pd(q, l[k])), v = _mm256_add_pd(v, _mm256_mul_pd(q, q)); }
        }
        _mm256_storeu_pd(o + i, _mm256_div_pd(s, _mm256_sqrt_pd(_mm256_div_pd(v, three))));
    }
#else
    for (int64_t i = 0; i < n; i++) {
        const double *a = T + (int64_t)(c[i] - c0) * nc, e = 1 - f[i];
        double s = 0, v = 0;
        for (int m = 0; m < nc; m++) { const double q = w[m] * e; s += q * a[m], v += q * q; }
        for (int m = 0; m < nc; m++) { const double q = w[m] * f[i]; s += q * a[nc + m], v += q * q; }
        o[i] = s / sqrt(v / 3);
    }
#endif
}
/* noise in three dimensions along rows of a slice, voxels i * m / L in y and x: a place's cell and smooth part are worked out once for all slices */
typedef struct { int32_t *c; double *f; int64_t n; } axis;
static axis axis_new(int64_t n, double m, double L)
{
    axis a = {xm(4 * (size_t)(n + 8)), xm(8 * (size_t)(n + 8)), n};
    for (int64_t i = 0; i < n + 8; i++) { const double q = (double)i * m / L, b = floor(q); a.c[i] = (int32_t)b, a.f[i] = smooth01(q - b); }
    return a;
}
typedef struct { uint64_t seed; const axis *a; double z, *T; int64_t x0, x1; int32_t cy; int on; } rows;   /* one thread's, for a seed, a slice and x0 .. x1 */
static void rows_at(rows *r, uint64_t seed, const axis *a, double z, int64_t x0, int64_t x1)
{
    if (!r->T || r->a != a) free(r->T), r->T = xm(32 * (size_t)(a->c[a->n + 7] + 3));
    r->seed = seed, r->a = a, r->z = z, r->x0 = x0, r->x1 = x1, r->on = 0;
}
static void row3(rows *r, int64_t y, double *o)   /* o[x - x0] */
{
    const axis *a = r->a;
    const double q[2] = {r->z, 0};
    const int32_t cy = a->c[y], c0 = a->c[r->x0], c1 = a->c[r->x1 + 3] + 1;
    double w[4];
    uint64_t h[4];
    corners(r->seed, q, 1, h, w);
    const double f = a->f[y];
    w[2] = w[0] * f, w[3] = w[1] * f, w[0] *= 1 - f, w[1] *= 1 - f;
    if (!r->on || r->cy != cy) {
        const int next = r->on && r->cy + 1 == cy;
        for (int s = next; s < 2; s++) {
            if (next) for (int32_t c = 0; c <= c1 - c0; c++) r->T[4 * c] = r->T[4 * c + 2], r->T[4 * c + 1] = r->T[4 * c + 3];
            const uint64_t p = step(h[0], cy + s), t = step(h[1], cy + s);
            for (int32_t c = c0; c <= c1; c++) r->T[4 * (c - c0) + 2 * s] = unit(step(p, c)), r->T[4 * (c - c0) + 2 * s + 1] = unit(step(t, c));
        }
        r->cy = cy, r->on = 1;
    }
    along(w, 4, r->T, a->c + r->x0, c0, a->f + r->x0, r->x1 - r->x0, o);
}
/* noise in four dimensions at n <= 64 places (z y x of q fixed) whose last coordinate is t[i], rising or falling */
static void line4(uint64_t seed, const double *q, const double *t, int n, double *o)
{
    uint64_t h[8];
    double w[8], f[68], T[8 * 260];
    int32_t c[68], lo = INT32_MAX, hi = INT32_MIN;
    corners(seed, q, 3, h, w);
    for (int i = 0; i < n; i++) { const double b = floor(t[i]); c[i] = (int32_t)b, f[i] = smooth01(t[i] - b); if (c[i] < lo) lo = c[i]; if (c[i] > hi) hi = c[i]; }
    if (hi - lo + 2 > 260) { for (int i = 0; i < n; i++) o[i] = noise(seed, (double[]){q[0], q[1], q[2], t[i]}, 4); return; }
    for (int i = n; i & 3; i++) c[i] = c[n - 1], f[i] = f[n - 1];
    for (int32_t e = lo; e <= hi + 1; e++) for (int m = 0; m < 8; m++) T[8 * (e - lo) + m] = unit(step(h[m], e));
    along(w, 8, T, c, lo, f, n, o);
}

/* ---- parameters ---- */
static struct { int64_t nz, n; int shape, nj, truth, whole; uint64_t seed; int parts; double rough, strand3, turn, limb, rad, ring, outer, split, press, dm, dfuse, dpiece, dloose, crumple, strands, bunch, pores, wander, lumps, shut, thick, tvar, turnvar, fib, tex, blur, rim, noise, lam, wave, air, ply, seam, tangle, own, swell, calm, weave, grains, grainsize, seamlen, fill, pit, pitlen, pitdark, untorn, tall, lean, leanlen, jumble, bead; int why; double core, flow, oval, eddies, eddy, eddysize, unrest, flowz, turnnoise; } O = {384, 2048, 1, 8, 1, 1, 1000, 0, 0, 0, 178, 320, 95, 520, 960, 1, 0.2, 0, 0, 0, 0, 1, 0, 0, 0.3, 0, 0, 0, 7.6, 1.3, 0, 1.6, 0.2, 0.6, 0.7, 8, .turnnoise = 1};
enum { ZS = 8, GS = 2, KN = 160, K0 = 80 };   /* section step, distance grid step, spacing lattice step, turns held and the index of turn 0 */

static double rnd(uint64_t h, int i);
static void turned3(uint64_t seed, double tm[3][3])   /* a turn in space, any way, one for each seed */
{
    double a_ = 2 * PI * rnd(seed + 401, 0), b_ = 2 * PI * rnd(seed + 401, 1), c_ = rnd(seed + 401, 2);
    const double q0 = sqrt(1 - c_) * sin(a_), q1 = sqrt(1 - c_) * cos(a_), q2 = sqrt(c_) * sin(b_), q3 = sqrt(c_) * cos(b_);
    const double m[3][3] = {{1 - 2 * (q1 * q1 + q2 * q2), 2 * (q0 * q1 - q2 * q3), 2 * (q0 * q2 + q1 * q3)}, {2 * (q0 * q1 + q2 * q3), 1 - 2 * (q0 * q0 + q2 * q2), 2 * (q1 * q2 - q0 * q3)}, {2 * (q0 * q2 - q1 * q3), 2 * (q1 * q2 + q0 * q3), 1 - 2 * (q0 * q0 + q1 * q1)}};
    memcpy(tm, m, sizeof m);
}
static double turnednoise(const double tm[3][3], uint64_t seed, int64_t z, int64_t y, int64_t x)
{
    const double q[3] = {(double)z / 2.6, (double)y / 1.7, (double)x / 1.7}, w[3] = {tm[0][0] * q[0] + tm[0][1] * q[1] + tm[0][2] * q[2], tm[1][0] * q[0] + tm[1][1] * q[1] + tm[1][2] * q[2], tm[2][0] * q[0] + tm[2][1] * q[1] + tm[2][2] * q[2]};
    return noise(seed + 61, w, 3);
}
/* ---- the guide curve of a section ---- */
typedef struct { double y, x; } pt;
/* the S in a strip's frame (x along, y out), centred on the middle of the limb */
static int scurve(double th, double L, pt *S)
{
    const double R = O.rad;
    int m = 0;
    double pt_ = 0, ps = 0, h = 0;
    const double st = 2;
    if (th > 0) {
        const int na = (int)ceil(R * th / st), nl = (int)ceil(L / st);
        S[m++] = (pt){ps, pt_};
        for (int i = 0; i < na; i++) h += th / na / 2, pt_ += R * th / na * cos(h), ps += R * th / na * sin(h), h += th / na / 2, S[m++] = (pt){ps, pt_};
        for (int i = 0; i < nl; i++) pt_ += L / nl * cos(h), ps += L / nl * sin(h), S[m++] = (pt){ps, pt_};
        for (int i = 0; i < na; i++) h -= th / na / 2, pt_ += R * th / na * cos(h), ps += R * th / na * sin(h), h -= th / na / 2, S[m++] = (pt){ps, pt_};
        for (int i = 0; i < m; i++) S[i].x -= pt_ / 2, S[i].y -= ps / 2;
    } else S[m++] = (pt){0, 0};
    return m;
}
/* ---- --flow R: the round scroll, R voxels in radius, pressed and folded by a flow that keeps area ----
   Everything is made for a round scroll and looked up where the flow took it from. In every section the flow is v = rot psi, psi one smooth function:
   an oval pressing, some eddies in patches (each makes a broad S of a whole pack) and a little unrest. Such a map can neither close a turn on itself nor
   open a hollow, and as nothing moves up or down, it keeps volume too. The axis stays where it is. Turns are counted from the same straight line
   in the picture as ever: the angle a place was carried round by is followed along its way (FM[2]). FM[3]: how much closer the sheets lie than before */
static float *FM_[4];   /* [DZ][FG][FG]: y, x where the place came from, the angle, the closeness; node i at voxel 8 (i - 1) */
static int64_t FG;
static double psiat(double z, double y, double x)   /* y, x in radii */
{
    const double t = z / (O.flowz > 0 ? O.flowz : 2500);
    const double th = PI * rnd(O.seed + 201, 0) + 0.15 * noise(O.seed + 202, (double[]){t}, 1), xr = x * cos(th) + y * sin(th), yr = y * cos(th) - x * sin(th);
    double p = O.oval * (1 + 0.1 * noise(O.seed + 203, (double[]){t}, 1)) * xr * yr;
    for (int i = 0; i < (int)O.eddies; i++) {
        const uint64_t h = O.seed + 210 + (uint64_t)i;
        const double sz = O.eddysize * (0.4 + 0.6 * rnd(h, 0)), rr = 0.35 + 0.6 * rnd(h, 1), a = 2 * PI * rnd(h, 2), w = O.eddy * (0.33 + 0.67 * rnd(h, 3)) * (rnd(h, 4) < 0.5 ? -1 : 1), q = 0.6 + rnd(h, 5), b = PI * rnd(h, 6);
        const double dx = x - rr * cos(a) - 0.05 * noise(h + 1000, (double[]){t}, 1), dy = y - rr * sin(a) - 0.05 * noise(h + 2000, (double[]){t}, 1), u = dx * cos(b) + dy * sin(b), v = dy * cos(b) - dx * sin(b);
        p += w * (1 + 0.15 * noise(h + 3000, (double[]){t}, 1)) * sz * sz * exp(-(u * u * q + v * v / q) / (2 * sz * sz));
    }
    if (O.unrest > 0) {
        const double k[3] = {2.5 * t, y / 0.2, x / 0.2}, l[3] = {4 * t, y / 0.09, x / 0.09};
        p += O.unrest * (0.0045 * noise(O.seed + 204, k, 3) + 0.0012 * noise(O.seed + 205, l, 3));
    }
    return p;
}
static void flowsec(int64_t iz)   /* a section of the map */
{
    const int64_t G = FG;
    const double R = O.flow, c = (double)O.n / 2, z = (double)(iz * ZS), h = 8 / R, e = 1e-3;
    double *p = xm(8 * (size_t)(G * G)), *vy = xm(8 * (size_t)(G * G)), *vx = xm(8 * (size_t)(G * G));
    const double gy = (psiat(z, e, 0) - psiat(z, -e, 0)) / 2 / e, gx = (psiat(z, 0, e) - psiat(z, 0, -e)) / 2 / e;
    for (int64_t i = 0; i < G; i++) for (int64_t j = 0; j < G; j++) {
        const double y = ((double)(i - 1) * 8 - c) / R, x = ((double)(j - 1) * 8 - c) / R;
        p[i * G + j] = psiat(z, y, x) - (gy * y + gx * x) * exp(-(y * y + x * x) / 0.08);   /* the axis stays */
    }
    for (int64_t i = 0; i < G; i++) for (int64_t j = 0; j < G; j++) {
        const int64_t a = i > 0 ? i - 1 : 0, b = i < G - 1 ? i + 1 : i, f = j > 0 ? j - 1 : 0, g = j < G - 1 ? j + 1 : j;
        vx[i * G + j] = (p[b * G + j] - p[a * G + j]) / (double)(b - a) / h * R, vy[i * G + j] = -(p[i * G + g] - p[i * G + f]) / (double)(g - f) / h * R;
    }
    const int T = 32;
    for (int64_t i = 0; i < G; i++) for (int64_t j = 0; j < G; j++) {
        double Y = (double)(i - 1) * 8, X = (double)(j - 1) * 8, turned_ = 0;
        for (int t = 0; t < T; t++) {
            double my = Y, mx = X, wy = 0, wx = 0;
            for (int half = 0; half < 2; half++) {
                const double u = dmin((double)G - 1.001, dmax(0, my / 8 + 1)), v = dmin((double)G - 1.001, dmax(0, mx / 8 + 1));
                const int64_t a = (int64_t)u, b = (int64_t)v, q = a * G + b;
                const double fu = u - (double)a, fv = v - (double)b;
                wy = (1 - fu) * ((1 - fv) * vy[q] + fv * vy[q + 1]) + fu * ((1 - fv) * vy[q + G] + fv * vy[q + G + 1]);
                wx = (1 - fu) * ((1 - fv) * vx[q] + fv * vx[q + 1]) + fu * ((1 - fv) * vx[q + G] + fv * vx[q + G + 1]);
                if (!half) my = Y - wy / T / 2, mx = X - wx / T / 2;
            }
            const double ny = Y - wy / T, nx = X - wx / T;
            turned_ += atan2((Y - c) * -(nx - c) + (X - c) * (ny - c), (X - c) * (nx - c) + (Y - c) * (ny - c));
            Y = ny, X = nx;
        }
        const int64_t q = (iz * G + i) * G + j;
        FM_[0][q] = (float)Y, FM_[1][q] = (float)X, FM_[2][q] = (float)(turned_ / 2 / PI);
    }
    free(p), free(vy), free(vx);
}
static float *DS;
static int64_t DG, DZ;
static void flowclose(int64_t iz)   /* the closeness: how fast the distance from the guide grows there, across the sheets */
{
    const int64_t G = FG;
    float *Y = FM_[0] + iz * G * G, *X = FM_[1] + iz * G * G, *S = FM_[3] + iz * G * G;
#define DAT(y_, x_) (DS[(iz * DG + (int64_t)dmin((double)DG - 1, dmax(0, (y_) / GS))) * DG + (int64_t)dmin((double)DG - 1, dmax(0, (x_) / GS))])
    for (int64_t i = 0; i < G; i++) for (int64_t j = 0; j < G; j++) {
        const int64_t a = i > 0 ? i - 1 : 0, b = i < G - 1 ? i + 1 : i, f = j > 0 ? j - 1 : 0, g = j < G - 1 ? j + 1 : j, q = i * G + j;
        const double y = (double)Y[q], x = (double)X[q], dy = (double)(DAT(y + 8, x) - DAT(y - 8, x)), dx = (double)(DAT(y, x + 8) - DAT(y, x - 8)), l = hypot(dy, dx) + 1e-6;
        const double uy = ((double)Y[b * G + j] - Y[a * G + j]) * dy / l + ((double)X[b * G + j] - X[a * G + j]) * dx / l, ux = ((double)Y[i * G + g] - Y[i * G + f]) * dy / l + ((double)X[i * G + g] - X[i * G + f]) * dx / l;
        S[q] = (float)dmin(6, dmax(0.15, hypot(uy / 8 / (double)(b - a), ux / 8 / (double)(g - f))));
    }
#undef DAT
}
static _Thread_local double FA, FS = 1, FY, FX;   /* the voxel being worked on: its angle in turns, the closeness, where it came from */
static double SHY, SHX;   /* with a fold: the guide moved as a whole, see centre() */
static int guide1(double z, double bulge, pt *g, int cap, double *len)
{
    const double c = (double)O.n / 2, cy = c + SHY, cx = c + SHX, t = z / (double)O.nz;
    double th = 0, L = 0;
    const double nq[1] = {z / 900.0};
    if (O.shape) {
        th = (O.shape == 2 ? 70 : O.turn) * (1 - 0.03 * smooth01(fabs(t - 0.5) * 2) + 0.004 * noise(O.seed + 11, nq, 1)) * PI / 180;
        if (O.shape == 1) L = O.limb * smooth01((th * 180 / PI - 140) / 36) * (1 + 0.05 * noise(O.seed + 12, nq, 1));
    }
    static _Thread_local pt S[4096];
    const int m = scurve(th, L, S);
    const double st = 2;
    /* bent round the ring; then the long way back from its outer end to its inner end */
    int n = 0;
    const double a0 = 0.5 * PI;
    for (int i = 0; i < m; i++) {
        const double a = a0 + S[i].x / O.ring, r = O.ring + S[i].y;
        if (n < cap) g[n++] = (pt){cy + r * sin(a), cx + r * cos(a)};
    }
    const double re = O.ring + S[m - 1].y, rs = O.ring + S[0].y, ae = S[m - 1].x / O.ring, sw = 2 * PI + S[0].x / O.ring - ae;
    const int nb = (int)ceil(O.ring * sw / st);
    for (int i = 1; i < nb; i++) {
        const double q = (double)i / nb, a = a0 + ae + sw * q;
        /* (oval and lumpy as real scrolls are; the lumps fade towards the fold's ends) */
        const double nn[2] = {5 * sin(a), 5 * cos(a) + z / 2500}, e = O.flow > 0 ? 0 : sin(PI * q);
        const double r = re + (rs - re) * smooth01(q) + O.ring * e * e * (bulge + 0.05 * noise(O.seed + 13, nn, 2));
        if (n < cap) g[n++] = (pt){cy + r * sin(a), cx + r * cos(a)};
    }
    *len = 0;
    for (int i = 0; i < n; i++) *len += hypot(g[(i + 1) % n].y - g[i].y, g[(i + 1) % n].x - g[i].x);
    return n;
}
static int guide(double z, pt *g, int cap)   /* papyrus does not stretch: the guide is as long in every section as in the middle one */
{
    double L0, L, b0 = 0, b1 = 0.02, l0, d;
    guide1((double)O.nz / 2, 0, g, cap, &L0);
    guide1(z, 0, g, cap, &l0);
    int n = guide1(z, b1, g, cap, &L);
    for (int i = 0; i < 8 && fabs(L - L0) > 0.05; i++) d = b1 - (L - L0) * (b1 - b0) / (L - l0 + 1e-12), b0 = b1, l0 = L, b1 = d, n = guide1(z, b1, g, cap, &L);
    return n;
}
/* signed distance (outward > 0) on the GS grid: nearest segment by two sweeps, then its neighbours exactly; the sign by parity along rows */
static double segd(pt a, pt b, double y, double x)
{
    const double dy = b.y - a.y, dx = b.x - a.x, l = dy * dy + dx * dx, t = l > 0 ? dmin(1, dmax(0, ((y - a.y) * dy + (x - a.x) * dx) / l)) : 0;
    const double ey = y - a.y - t * dy, ex = x - a.x - t * dx;
    return ey * ey + ex * ex;
}
static void sdist(const pt *g, int n, int64_t G, float *d)
{
    int32_t *id = xm(sizeof *id * (size_t)(G * G));
    memset(id, -1, sizeof *id * (size_t)(G * G));
#define D2(i, y, x) segd(g[i], g[((i) + 1) % n], (double)(y) * GS, (double)(x) * GS)
    for (int i = 0; i < n; i++) {
        const int64_t y = llround((g[i].y + g[(i + 1) % n].y) / 2 / GS), x = llround((g[i].x + g[(i + 1) % n].x) / 2 / GS);
        if (y < 0 || x < 0 || y >= G || x >= G) continue;
        if (id[y * G + x] < 0 || D2(i, y, x) < D2(id[y * G + x], y, x)) id[y * G + x] = i;
    }
    for (int pass = 0; pass < 4; pass++)
        for (int64_t a = 0; a < G; a++)
            for (int64_t b = 0; b < G; b++) {
                const int64_t y = pass & 1 ? G - 1 - a : a, x = pass & 1 ? G - 1 - b : b;
                int32_t *me = &id[y * G + x];
                double best = *me >= 0 ? D2(*me, y, x) : 1e30;
                static const int oy[8] = {-1, -1, -1, 0, 0, 1, 1, 1}, ox[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
                for (int k = 0; k < 8; k++) {
                    const int64_t yy = y + oy[k], xx = x + ox[k];
                    if (yy < 0 || xx < 0 || yy >= G || xx >= G || id[yy * G + xx] < 0 || id[yy * G + xx] == *me) continue;
                    const double q = D2(id[yy * G + xx], y, x);
                    if (q < best) best = q, *me = id[yy * G + xx];
                }
            }
    double *cr = xm(sizeof *cr * (size_t)n);
    for (int64_t y = 0; y < G; y++) {
        const double Y = (double)y * GS + 1e-7;
        int nc = 0;
        for (int i = 0; i < n; i++) {
            const pt a = g[i], b = g[(i + 1) % n];
            if ((a.y > Y) != (b.y > Y)) cr[nc++] = a.x + (Y - a.y) / (b.y - a.y) * (b.x - a.x);
        }
        for (int i = 1; i < nc; i++) for (int j = i; j && cr[j] < cr[j - 1]; j--) { const double t = cr[j]; cr[j] = cr[j - 1], cr[j - 1] = t; }
        int in = 0, c = 0;
        for (int64_t x = 0; x < G; x++) {
            while (c < nc && cr[c] < (double)x * GS) c++, in ^= 1;
            const int32_t i0 = id[y * G + x];
            double best = 1e30;
            for (int k = -3; k <= 3; k++) best = dmin(best, D2((i0 + k + n) % n, y, x));
            d[y * G + x] = (float)(in ? -sqrt(best) : sqrt(best));
        }
    }
#undef D2
    free(cr), free(id);
}

static void blur(float *d, int64_t n);
/* With a fold the hollow of the scroll lies well off the ring's middle. Turns are counted by the angle about the axis, so turns that shrank to
   a place beside it would all have to run through the axis itself. The guide is moved so that the place deepest inside it lies on the axis: the
   deepest on the mean of three sections, the guide being the same shape but for a little from end to end */
static void centre(void)
{
    const int64_t G = O.n / GS + 2;
    float *d = xm(4 * (size_t)(G * G)), *m = calloc((size_t)(G * G), 4);
    pt *g = xm(sizeof *g * 16384);
    for (int i = 0; i < 3; i++) {
        const int n = guide((double)O.nz * i / 2, g, 16384);
        sdist(g, n, G, d), blur(d, G);
        for (int64_t j = 0; j < G * G; j++) m[j] += d[j] / 3;
    }
    int64_t b = 0;
    for (int64_t j = 0; j < G * G; j++) if (m[j] < m[b]) b = j;
    SHY = (double)O.n / 2 - (double)(b / G * GS), SHX = (double)O.n / 2 - (double)(b % G * GS);
    fprintf(stderr, "the guide moved by %.0f %.0f (y x): its inmost place, %.0f deep, is on the axis\n", SHY, SHX, -(double)m[b]);
    free(d), free(m), free(g);
}
/* --core R: inside a fold the ground has arms, and every arm may have an inmost place of its own, with turns closed round it that no sheet can
   make. So the distance is held above a flat cone about the axis, rising by .4 a voxel: all turns run round the axis then, and ground that is not
   too deep stays as it was. R: within about that of the axis the scroll does not lean */
static void coned(float *d, int64_t G)
{
    const int64_t m = G / 2 - 1;   /* the axis: n / 2 = (n / 2 / GS) nodes in */
    const double d0 = (double)d[m * G + m];
    for (int64_t y = 0; y < G; y++) for (int64_t x = 0; x < G; x++) {
        const double a = (double)d[y * G + x], c = d0 + 0.4 * hypot((double)(y - m), (double)(x - m)) * GS;
        d[y * G + x] = (float)((a + c + sqrt((a - c) * (a - c) + 1600)) / 2);
    }
}
/* ---- the fold along the axis (--shape v): in the section holding the axis at angle a the guide climbs, doubles back down by the limb and
   climbs on; full within a third of a right angle or so of the fold's middle (angle pi / 2), dying away to either side ---- */
enum { NTH = 256 };
static int64_t DGV;
static float *VT;   /* [NTH][DG][DG]: the distance at (z, r) / GS */
static double lump(double a) { const double q[2] = {5 * sin(a), 5 * cos(a)}; return O.ring * 0.05 * noise(O.seed + 13, q, 2); }
static int guidev(double a, pt *g, int cap)
{
    const double e = fabs(a - PI / 2) > PI ? 2 * PI - fabs(a - PI / 2) : fabs(a - PI / 2), on = 1 - smooth01((e - 0.6) / 0.9);
    const double q[2] = {3 * sin(a), 3 * cos(a)}, th = O.turn * on * PI / 180, L = O.limb * smooth01((th * 180 / PI - 140) / 36) * (1 + 0.15 * noise(O.seed + 14, q, 2));
    static _Thread_local pt S[4096];
    const int m = scurve(th, L, S);
    const double zc = (double)O.nz / 2 + 30 * noise(O.seed + 15, q, 2), z0 = zc + S[0].x, z1 = zc + S[m - 1].x;
    const double by = z0 > z1 ? z0 - z1 + 1.4 * O.rad : 0;   /* an arm runs straight until it is past the limb and the far hinge: the folds stay open for the sheets inside */
    int n = 0;
    for (double z = -300; z < z0; z += 2) if (n < cap) g[n++] = (pt){z, O.ring + S[0].y * smooth01(1 - (z0 - z - by) / 220)};
    for (int i = 0; i < m; i++) if (n < cap) g[n++] = (pt){zc + S[i].x, O.ring + S[i].y};
    for (double z = z1 + 2; z < (double)O.nz + 300; z += 2) if (n < cap) g[n++] = (pt){z, O.ring + S[m - 1].y * smooth01(1 - (z - z1 - by) / 220)};
    g[n++] = (pt){(double)O.nz + 300, -9000}, g[n++] = (pt){-300, -9000};
    return n;
}
static void polar(double y, double x, double *r, double *f)   /* a place's distance from the axis, the lumps off, and its angle, as VT counts them */
{
    const double c = (double)O.n / 2, a = atan2(y - c + 1e-9, x - c);
    *r = dmax(0, hypot(y - c, x - c) - lump(a)) / GS, *f = (a + PI) / 2 / PI * NTH - 0.5;
}
static double (*VP)[2];   /* polar() at every voxel of a slice */
static double distp(double z, double r, double f)
{
    const double zz = z / GS;
    const int64_t i0 = (int64_t)floor(f), rr = (int64_t)r, zi = (int64_t)zz;
    if (rr + 1 >= DGV) return 1e6;
    const double u = f - (double)i0, p = r - (double)rr, q = zz - (double)zi;
    double d = 0;
    for (int k = 0; k < 2; k++) {
        const float *T = VT + ((i0 + k + NTH) % NTH) * DGV * DGV + zi * DGV + rr;
        d += (k ? u : 1 - u) * ((1 - q) * ((1 - p) * T[0] + p * T[1]) + q * ((1 - p) * T[DGV] + p * T[DGV + 1]));
    }
    return d;
}
static double distv(double z, double y, double x) { double r, f; polar(y, x, &r, &f); return distp(z, r, f); }

/* ---- the spacing lattice: the middle of turn k at a node, as a distance from the guide ---- */
static int64_t LZ, LN, LS = 16;
static float *PL, *TL, *AL, *QL, *FL;   /* [LZ][LN][LN][KN], the thickness and the angle at the nodes */
static double ang(double y, double x) { return atan2(y - (double)O.n / 2 + 1e-9, x - (double)O.n / 2); }   /* the cut (where turn k becomes k + 1): angle pi, away from the fold at pi / 2 */
/* spacing noise is read at a place drawn towards the ring: along the sheets as given, across them 4 times slower, so that the room between
   sheets cannot grow outward as fast as the distance itself (the sheets would swell) */
static void drawn(double *y, double *x)
{
    const double c = (double)O.n / 2, dy = *y - c, dx = *x - c, r = hypot(dy, dx) + 1e-6, f = (O.ring + 0.25 * (r - O.ring)) / r;
    *y = c + dy * f, *x = c + dx * f;
}
static double thick(double z, double y, double x) { const double q[3] = {z / 900, y / 300, x / 300}; return dmin(O.thick + 4.4, dmax(O.thick < 7 ? 4.5 : 5.5, O.thick + O.tvar * noise(O.seed + 21, q, 3))); }
static double tk(double M) { return O.turnvar > 0 ? dmin(1.6, dmax(0.6, 1 + O.turnvar * noise(O.seed + 27, (double[]){M / 1.4}, 1))) : 1; }   /* some turns thicker than others */
/* a sheet's own straying: the room between two sheets changes by the difference, so it does not pile up over the turns */
static double stray(double z, double y, double x, double M)
{
    const double q[4] = {z / 75, y / 30, x / 30, M / 0.7}, p[4] = {z / 150, y / 62, x / 62, M / 0.9};
    return O.wander * (0.7 * noise(O.seed + 81, q, 4) + 1.1 * noise(O.seed + 82, p, 4));
}
static double lumpy(double z, double y, double x, double M)
{
    if (O.lumps <= 0) return 1;
    const double q[4] = {z / 70, y / 32, x / 32, M / 0.7}, p[4] = {z / 260, y / 110, x / 110, M / 0.9};
    return dmin(1.7, dmax(0.5, 1 + O.lumps * (0.7 * noise(O.seed + 83, q, 4) + 0.7 * noise(O.seed + 84, p, 4))));
}
static double gapat(double z, double y, double x, double M)
{ if (O.calm > 0) z /= O.calm, y /= O.calm, x /= O.calm;
    const double q[4] = {z / 500, y / 170, x / 170, M / 1.3}, p[4] = {z / 1200, y / 420, x / 420, M / 6};
    const double a = 0.75 * noise(O.seed + 22, q, 4) + 0.65 * (1 + O.bunch) * noise(O.seed + 23, p, 4) - O.press;
    const double g0 = a < 0 ? 0.6 * exp(a) : 0.6 + 7.5 * a * a + 3 * a;
    if (O.wander <= 0) return g0;
    const double g = 30 * (1 - exp(-g0 / 30));   /* no gap so wide that turns run out of the scan */
    const double t = 0.12 + 0.88 * smooth01((g - 0.5) / 3.5);   /* sheets in a tight stack follow one another */
    return dmax(0.15, g + t * (stray(z, y, x, M + 0.5) - stray(z, y, x, M - 0.5)));
}
/* the two fibre layers of a sheet apart: how far, voxels (0 most places). The room is always there; --split 0 leaves it as a gap beside a
   whole sheet, so that two runs differ in the splitting alone */
/* --damage: stretches where neighbours are fused: no room between them, no seam to see, no layers apart */
static double fuse(double z, double y, double x, double M)
{ if (O.calm > 0) z /= O.calm, y /= O.calm, x /= O.calm;
    if (O.dfuse <= 0) return 0;
    const double q[4] = {z / 420, y / 210, x / 210, M / 2.4};
    return smooth01((noise(O.seed + 26, q, 4) - 1.15 + 0.75 * O.dfuse) / 0.25);
}
static double splitat(double z, double y, double x, double M)
{ if (O.calm > 0) z /= O.calm, y /= O.calm, x /= O.calm;
    if (O.strands > 0) {   /* long low openings */
        const double q[4] = {z / 260, y / 105, x / 105, M / 0.8}, p[4] = {z / 600, y / 300, x / 300, M / 1.5};
        const double a = 0.8 * noise(O.seed + 24, q, 4) + 0.6 * noise(O.seed + 25, p, 4) - 0.55 + 0.6 * O.strands;
        return a <= 0 ? 0 : dmin(12, (O.ply > 0 ? 0 : 1.2) + 3.4 * a);   /* (--ply: it opens from nothing) */
    }
    const double q[4] = {z / 170, y / 62, x / 62, M / 0.9}, p[4] = {z / 500, y / 260, x / 260, M / 0.9};   /* lenses, in stretches where the sheet has come apart */
    const double a = 0.75 * noise(O.seed + 24, q, 4) + 0.65 * noise(O.seed + 25, p, 4) - 0.1;
    return a <= 0 ? 0 : dmin(14, 1 + 5.5 * a);
}
static float *DS;   /* the distance sections */
static int64_t DG, DZ;
static double opened(double z, double y, double x, double M) { return splitat(z, y, x, M) * (1 - (O.strands > 0 ? O.shut : 1) * fuse(z, y, x, M)); }
static float *DS;   /* the distance sections */
static int64_t DG, DZ;
/* what the running sum of a node needs at places M: the room between the sheets with the layers' parting (gap), the parting (open), the lumps */
typedef struct { double z, y, x; } nodeat;
static void lined(uint64_t seed, const nodeat *p, double lz, double ly, double lx, double lm, const double *M, double add, int n, double *o)
{
    const double q[3] = {p->z / lz, p->y / ly, p->x / lx};
    double t[64];
    for (int i = 0; i < n; i++) t[i] = (add != 0 ? M[i] + add : M[i]) / lm;
    line4(seed, q, t, n, o);
}
static void strays(const nodeat *p, const double *M, double add, int n, double *o)   /* stray() */
{
    double a[68], b[68];
    lined(O.seed + 81, p, 75, 30, 30, 0.7, M, add, n, a), lined(O.seed + 82, p, 150, 62, 62, 0.9, M, add, n, b);
    for (int i = 0; i < n; i++) o[i] = O.wander * (0.7 * a[i] + 1.1 * b[i]);
}
static void lumpies(const nodeat *p, const double *M, int n, double *o)   /* lumpy() */
{
    double a[68], b[68];
    if (O.lumps <= 0) { for (int i = 0; i < n; i++) o[i] = 1; return; }
    lined(O.seed + 83, p, 70, 32, 32, 0.7, M, 0, n, a), lined(O.seed + 84, p, 260, 110, 110, 0.9, M, 0, n, b);
    for (int i = 0; i < n; i++) o[i] = dmin(1.7, dmax(0.5, 1 + O.lumps * (0.7 * a[i] + 0.7 * b[i])));
}
static void rooms(const nodeat *p, const double *M, int n, double *gap, double *open)   /* gapat() * (1 - fuse()) + opened(), and opened() */
{
    const nodeat slow = {p->z / dmax(1, O.calm), p->y / dmax(1, O.calm), p->x / dmax(1, O.calm)}, *was = p;
    if (O.calm > 0) p = &slow;
    double a[68], b[68], f[68], u[68], l[68];
    if (O.dfuse > 0) { lined(O.seed + 26, p, 420, 210, 210, 2.4, M, 0, n, f); for (int i = 0; i < n; i++) f[i] = smooth01((f[i] - 1.15 + 0.75 * O.dfuse) / 0.25); }
    else for (int i = 0; i < n; i++) f[i] = 0;
    if (O.strands > 0) {
        lined(O.seed + 24, p, 260, 105, 105, 0.8, M, 0, n, a), lined(O.seed + 25, p, 600, 300, 300, 1.5, M, 0, n, b);
        for (int i = 0; i < n; i++) { const double e = 0.8 * a[i] + 0.6 * b[i] - 0.55 + 0.6 * O.strands; open[i] = (e <= 0 ? 0 : dmin(12, (O.ply > 0 ? 0 : 1.2) + 3.4 * e)) * (1 - O.shut * f[i]); }
    } else {
        lined(O.seed + 24, p, 170, 62, 62, 0.9, M, 0, n, a), lined(O.seed + 25, p, 500, 260, 260, 0.9, M, 0, n, b);
        for (int i = 0; i < n; i++) { const double e = 0.75 * a[i] + 0.65 * b[i] - 0.1; open[i] = (e <= 0 ? 0 : dmin(14, 1 + 5.5 * e)) * (1 - 1 * f[i]); }
    }
    lined(O.seed + 22, p, 500, 170, 170, 1.3, M, 0, n, a), lined(O.seed + 23, p, 1200, 420, 420, 6, M, 0, n, b);
    if (O.wander > 0) strays(was, M, 0.5, n, u), strays(was, M, -0.5, n, l);
    for (int i = 0; i < n; i++) {
        const double e = 0.75 * a[i] + 0.65 * (1 + O.bunch) * b[i] - O.press;
        double g = e < 0 ? 0.6 * exp(e) : 0.6 + 7.5 * e * e + 3 * e;
        if (O.wander > 0) {
            g = 30 * (1 - exp(-g / 30));   /* no gap so wide that turns run out of the scan */
            const double t = 0.12 + 0.88 * smooth01((g - 0.5) / 3.5);   /* sheets in a tight stack follow one another */
            g = dmax(0.15, g + t * (u[i] - l[i]));
        }
        gap[i] = g * (1 - f[i]) + open[i];
    }
}
/* --own: every sheet's own course about the place the running sum gives it, up to .45 of the way to either neighbour: what one sheet does,
   the others do not follow (in PHerc0332 two neighbours' courses are .42 alike at 96 voxels, .28 at 40, the fifth neighbours' .10 and .03) */
static void owncourse(double z, double y, double x, double a, float *P)
{
    enum { B = 64 };
    const nodeat at = {z, y, x};
    static _Thread_local float N[KN];
    memcpy(N, P, sizeof N);
    for (int k0 = 1; k0 < KN - 1; k0 += B) {
        double M[68], u[68], v[68];
        const int n = k0 + B < KN - 1 ? B : KN - 1 - k0;
        for (int i = 0; i < n; i++) M[i] = k0 + i - K0 + a;
        lined(O.seed + 110, &at, 210, 95, 95, 0.75, M, 0, n, u), lined(O.seed + 111, &at, 95, 42, 42, 0.7, M, 0, n, v);
        for (int i = 0; i < n; i++) {
            const int k = k0 + i;
            const double up = 0.45 * ((double)N[k + 1] - N[k]), dn = 0.45 * ((double)N[k] - N[k - 1]), c = O.own * (0.9 * u[i] + 1.2 * v[i]), l = c > 0 ? up : dn;
            if (l > 0) P[k] = (float)(N[k] + l * tanh(c / l));
        }
    }
}
/* --tall: how much faster with height the sheets' own shapes change than they would by themselves (every noise of theirs is drawn out 1.5 to 2.9
   times along the scroll; real sheets lean, bulge and part as fast up the scroll as round it). Noise alone is read there: distances are not */
static double tall(double z) { return O.tall > 0 ? z * O.tall : z; }
static double leaning(double z, double y, double x);
static void column(double z, double y, double x, double a, double here, double T, float *P, float *Q, float *F)   /* where a node's turns k + a lie, voxels from the guide */
{
    enum { SUB = 2, BATCH = 32 };
    const nodeat at = {z, y, x};
    const double far = 160, zero[1] = {0};
    double gz[4], oz[4];
    rooms(&at, zero, 1, gz, oz);
    for (int dir = -1; dir <= 1; dir += 2) {   /* the running sum of thickness + gap from the guide (M = 0) */
        double M = 0, D = 0, g0 = gz[0];
        int k = dir > 0 ? (int)ceil(-a) : (int)floor(-a);
        const double end = O.crumple > 2 || !(fabs(here) < 1e5) ? 1e9 : far + 3 * O.lean + dmax(0, here * dir);
        while (k + K0 >= 0 && k + K0 < KN) {
            if (fabs(D) > end) {
                const double to = k + a;
                D += (T + 8) * (to - M), M = to;
                P[k + K0] = (float)D, Q[k + K0] = 0;
                if (F) F[k + K0] = 1;
                k += dir;
                continue;
            }
            /* the next turns' steps, half a turn or less each; their noise all at once; then the sum */
            double nx[68], md[68], tn[68], g1[68], op[68], lm[68], lt[68];
            int n = 0, nt = 0, upto[BATCH];
            double m = M;
            for (int e = k; nt < 12 && n + SUB + 1 < BATCH && e + K0 >= 0 && e + K0 < KN; e += dir) {
                const double to = e + a;
                while ((to - m) * dir > 1e-9) nx[n] = dir > 0 ? dmin(to, m + 1.0 / SUB) : dmax(to, m - 1.0 / SUB), md[n] = (m + nx[n]) / 2, m = nx[n++];
                tn[nt] = to, upto[nt++] = n;
            }
            if (n) rooms(&at, nx, n, g1, op), lumpies(&at, md, n, lm);
            if (F) lumpies(&at, tn, nt, lt);
            for (int t = 0, i = 0; t < nt && !(fabs(D) > end); t++, k += dir) {
                for (; i < upto[t]; i++) D += (T * tk(md[i]) * lm[i] + (g0 + g1[i]) / 2) * (nx[i] - M), M = nx[i], g0 = g1[i];
                P[k + K0] = (float)D, Q[k + K0] = (float)(i && nx[i - 1] == tn[t] ? op[i - 1] : opened(z, y, x, tn[t]));
                if (F) F[k + K0] = (float)lt[t];
            }
        }
    }
}
/* --core: from the guide inwards the room between turns goes over, by 200 voxels' depth, into that of one column for the whole section, the axis's.
   Were it another at every place all the way in, the inmost turns would lie round some place beside the axis, where turns are not counted from.
   AXP, AXQ: that column at each level of the lattice, at whole turns; AXT: its thickness */
static float *AXP, *AXQ, *AXT;
static void axiscolumn(int64_t iz)
{
    double z = tall((double)(iz * LS)), y = (double)O.n / 2, x = y;
    drawn(&y, &x);
    AXT[iz] = (float)thick(z, y, x);
    column(z, y, x, 0, 1e9, AXT[iz], AXP + iz * KN, AXQ + iz * KN, nullptr);
}
static double between(const float *p, double m)   /* a rising column at m turns: through its own values, never falling, no corner at whole turns */
{
    const int k = (int)dmin(KN - 3, dmax(1, floor(m) + K0));
    const double t = m + K0 - k, a = (double)p[k] - p[k - 1], b = (double)p[k + 1] - p[k], c = (double)p[k + 2] - p[k + 1], u = a * b > 0 ? 2 * a * b / (a + b) : 0, v = b * c > 0 ? 2 * b * c / (b + c) : 0;
    if (t < 0 || t > 1) return p[k] + t * b;
    return p[k] + t * (u + t * (3 * b - 2 * u - v + t * (u + v - 2 * b)));
}
static void inward(float *P, float *Q, double a, const float *A, const float *B)
{
    int k = K0 - 1;
    while (k > 0 && k - K0 + a > 0) k--;   /* the first turn inside the guide keeps its place */
    double m = 0;   /* where the axis's column is as deep */
    float was = P[k];
    for (k--; k >= 0; k--) {
        const double d = (double)P[k + 1], w = 1 - smooth01(-d / 200), own = (double)was - (double)P[k];
        while (m > 2 - K0 && between(A, m) > d) m -= 1;
        double lo = m, hi = m + 1;
        for (int i = 0; i < 12; i++) { const double h = (lo + hi) / 2; if (between(A, h) > d) hi = h; else lo = h; }
        const double at = dmax(2 - K0, lo);
        was = P[k], P[k] = (float)(d - w * own - (1 - w) * (d - between(A, dmax(1 - K0, at - 1)))), Q[k] = (float)(w * (double)Q[k] + (1 - w) * dmax(0, between(B, dmax(1 - K0, at - 1))));
    }
}
static void latnode(int64_t iz, int64_t iy, int64_t ix)
{
    double z = tall((double)(iz * LS)), y = (double)(iy * LS), x = (double)(ix * LS);
    const double a = ang(y, x) / 2 / PI;
    drawn(&y, &x);
    double T = thick(z, y, x);
    const int64_t j = (iz * LN + iy) * LN + ix;
    TL[j] = (float)T, AL[j] = (float)a;
    float *P = PL + j * KN;
    /* how far from the guide this node is: turns further out than that, by a wide margin, are never looked up; they only have to go on rising */
    const double zq = dmin((double)(iz * LS), (double)O.nz + 7), yq = dmin((double)(iy * LS), (double)O.n - 1), xq = dmin((double)(ix * LS), (double)O.n - 1), here = O.shape == 3 ? distv(zq, yq, xq) : (double)DS[((int64_t)(zq / ZS) * DG + (int64_t)(yq / GS)) * DG + (int64_t)(xq / GS)];
    column(z, y, x, a, here, T, P, QL + j * KN, FL ? FL + j * KN : nullptr);
    if (AXP) {
        inward(P, QL + j * KN, a, AXP + iz * KN, AXQ + iz * KN);
        const double c = (double)O.n / 2, e = 1 - smooth01((hypot((double)(iy * LS) - c, (double)(ix * LS) - c) - 40) / 400);
        /* what the ground outside the guide has put them apart by, a few turns, dies away towards the axis */
        if (e > 0) for (int k = 0; k < KN; k++) P[k] = (float)((1 - e) * (double)P[k] + e * between(AXP + iz * KN, k - K0 + a)), QL[j * KN + k] = (float)((1 - e) * (double)QL[j * KN + k] + e * dmax(0, between(AXQ + iz * KN, k - K0 + a)));
        T = (1 - e) * T + e * (double)AXT[iz], TL[j] = (float)T;
    }
    if (O.own > 0) owncourse(tall(zq), yq, xq, a, P);
    if (O.lean > 0) {   /* a leaning sheet is cut slantwise by a section: thicker there, so that across itself it keeps its thickness */
        const double sl = (leaning(zq + 6, yq, xq) - leaning(zq - 6, yq, xq)) / 12;
        TL[j] = (float)(T * dmin(1.7, sqrt(1 + sl * sl)));
    }
}

/* ---- one slice: W, turn and thickness; then the middle lines traced and measured ---- */
/* full-resolution boxes cut from the run (--box Z,Y,X,S, up to 16): boxI/{ct.u8 W.f32 depth.f32 flags.u8 turn.i16}, for synbox */
static struct { int64_t o[3], s; FILE *f[8]; } BX[16];
static int NBX;
typedef struct { float *W, *w, *u, *h; int32_t *k; uint8_t *f; float *T, *o, *q, *gz, *sp, *cv; uint8_t *dg; } slice;   /* o: from the sheet's middle, q: how far its layers are apart, voxels */
/* --lean A --leanlen L: the whole stack leans and bulges, A voxels rms along the normal over L voxels of height and of the sheet. Across the
   sheets it changes 4 times slower (drawn()), so that no sheet is pushed through the next; picture and labels are read through the same shift */
static double leaning(double z, double y, double x)
{
    if (O.lean <= 0) return 0;
    const double L = O.leanlen > 0 ? O.leanlen : 200, q0 = (y - (double)O.n / 2) * (y - (double)O.n / 2) + (x - (double)O.n / 2) * (x - (double)O.n / 2);
    const double A = O.core > 0 ? O.lean * q0 / (q0 + O.core * O.core) : O.lean;   /* --core: it dies away to nothing at the axis, slope and all */
    drawn(&y, &x);
    /* a slide sideways, changing with height and hardly from one side of the scroll to the other: what it moves out on one side it moves in on the
       other, and no turn gets longer. (Pushed in and out along its radius a sheet would have to stretch, by a seventh in places) */
    const double B = 8 * L, p[3] = {z / L, y / B, x / B}, u[3] = {2.3 * z / L, 2.3 * y / B, 2.3 * x / B}, dy = y - (double)O.n / 2, dx = x - (double)O.n / 2, r = hypot(dy, dx) + 40;
    return A * ((noise(O.seed + 121, p, 3) + 0.12 * noise(O.seed + 122, u, 3)) * dy + (noise(O.seed + 123, p, 3) + 0.12 * noise(O.seed + 124, u, 3)) * dx) / r;
}
/* --jumble J: patches, about J of the scroll, where the pressed stack is crumpled sharply (up to --tangle voxels over 34, alike in all directions) and
   cracked across. The turns stay known there (dmg bit 2 in the cracks), but nobody could follow them: dmg bit 32, no label for a trainer */
static double jumbled(double z, double y, double x)
{
    if (O.jumble <= 0) return 0;
    const double q[3] = {z / 110, y / 110, x / 110}, u[3] = {z / 45, y / 45, x / 45}, n = noise(O.seed + 106, q, 3) + 0.35 * noise(O.seed + 105, u, 3);
    return smooth01((n - (1.55 - 2.6 * O.jumble)) / 0.5);   /* .1: 11 %, .2: 17 %, .3: 24 % at least half way in */
}
static double tangled(double z, double y, double x)
{
    const double shared = leaning(z, y, x);
    if (O.tangle <= 0) return shared;
    const double q[3] = {z / 260, y / 150, x / 150}, m = O.jumble > 0 ? jumbled(z, y, x) : smooth01((noise(O.seed + 106, q, 3) - 1.25) / 0.5), lz = O.jumble > 0 ? 34 : 90;
    if (m <= 0) return shared;
    /* the sheets of a patch buckle together: sharp along the sheet and up it (34 voxels), slow from sheet to sheet (110). Were it as sharp across the stack, neighbours would be
       pinched together and turned on end, and their seams close into rings, as no scan shows. Direction from the axis, not its angle, so that nothing happens at the turn line */
    const double dy = y - (double)O.n / 2, dx = x - (double)O.n / 2, r = hypot(dy, dx) + 1, a = 600 / r, s = r / 110;
    const double p[3] = {z / lz + s, a * dy / 34, a * dx / 34}, u[3] = {2 * z / lz + 1.5 * s, a * dy / 17, a * dx / 17};
    return shared + O.tangle * m * (noise(O.seed + 107, p, 3) + 0.2 * noise(O.seed + 108, u, 3));
}
static double rough(double z, double y, double x)   /* crumpling: moves the sheets along their normal */
{
    double s = 0;
    static const double L[4] = {46, 90, 200, 480}, A[4] = {0.9, 2.2, 5, 12};
    for (int i = 0; i < 4; i++) { const double q[3] = {z / L[i] / 2, y / L[i], x / L[i]}; s += A[i] * noise(O.seed + 31 + (uint64_t)i, q, 3); }
    return s * O.crumple + tangled(z, y, x);
}
typedef struct { double W, w, T, off, q, sp, gp, cv; int k; uint8_t dg; } spot;   /* gp: the room to the neighbour on this side; dg: damage bits */
enum { DG_FUSED = 1, DG_CRACK = 2, DG_MOVED = 4, DG_FLAKE = 8, DG_GRAIN = 16, DG_JUMBLE = 32, DG_PATCH = 64, DG_NEAR = 128 };   /* 64: in a crumpled patch (labelled all the same; hard to follow by eye); 128: beside a tight place, written only with --why 1 */
static double rnd(uint64_t h, int i) { h += 0x9e3779b97f4a7c15u * (uint64_t)(i + 1); h ^= h >> 30, h *= 0xbf58476d1ce4e5b9u, h ^= h >> 27, h *= 0x94d049bb133111ebu, h ^= h >> 31; return (double)(h >> 11) * 0x1p-53; }
static uint64_t cellh(uint64_t s, int64_t z, int64_t y, int64_t x, int64_t k) { return s * 0x9e3779b97f4a7c15u ^ (uint64_t)(z * 73856093 + y * 19349663 + x * 83492791 + k * 1299721) * 0xd6e8feb86659fd93u; }
/* how sharply the sheets bend at a place: 1 / radius, from the distance's second differences */
static double bend(double z, double y, double x)
{
    if (O.shape == 3) {
        if (z < 8 || z > (double)O.nz - 8) return 0;
        return fabs(distv(z + 8, y, x) + distv(z - 8, y, x) + distv(z, y + 8, x) + distv(z, y - 8, x) + distv(z, y, x + 8) + distv(z, y, x - 8) - 6 * distv(z, y, x)) / 64;
    }
    const int64_t m = 8 / GS, zz = (int64_t)dmin((double)DZ - 1, dmax(0, z / ZS)), yy = (int64_t)(y / GS), xx = (int64_t)(x / GS);
    if (yy < m || xx < m || yy >= DG - m || xx >= DG - m) return 0;
    const float *c = DS + (zz * DG + yy) * DG + xx;
    return fabs((double)c[m] + c[-m] + c[m * DG] + c[-m * DG] - 4 * (double)c[0]) / 64;
}
/* --damage: sheets broken into pieces, each a cell of its own turn; a piece comes loose the likelier the harder the sheet is bent there, and
   then sits off its place along the normal, tilted, within its half of the free room (lo below, hi above). 1: in a crack */
static int piece(double z, double y, double x, int k, double lo, double hi, double *mv)
{
    const double C[3] = {74, 52, 52}, p[3] = {z / C[0], y / C[1], x / C[2]};
    double b = 1e9, b2 = 1e9, bc[3] = {0}, on = 0, on2 = 0;
    uint64_t bh = 0;
    for (int c = 0; c < 8; c++) {
        const int64_t g[3] = {(int64_t)floor(p[0] - 0.5) + (c >> 2), (int64_t)floor(p[1] - 0.5) + (c >> 1 & 1), (int64_t)floor(p[2] - 0.5) + (c & 1)};
        const uint64_t h = cellh(O.seed + 71, g[0], g[1], g[2], k);
        double e = 0, q[3];
        for (int i = 0; i < 3; i++) q[i] = ((double)g[i] + 0.5 + 0.7 * (rnd(h, i) - 0.5)) * C[i];
        e = sqrt((z - q[0]) * (z - q[0]) + (y - q[1]) * (y - q[1]) + (x - q[2]) * (x - q[2]));
        if (e < b2) {
            const double l = rnd(h, 3) < O.dpiece * (0.04 + dmin(0.8, 28 * dmax(0, bend(q[0], q[1], q[2]) - 0.006)));
            if (e < b) b2 = b, on2 = on, b = e, bh = h, on = l, memcpy(bc, q, sizeof q); else b2 = e, on2 = l;
        }
    }
    *mv = 0;
    if (on > 0) {
        const double t = (rnd(bh, 4) - 0.5) * 9 + 0.14 * ((rnd(bh, 5) - 0.5) * (z - bc[0]) + (rnd(bh, 6) - 0.5) * (y - bc[1]) + (rnd(bh, 7) - 0.5) * (x - bc[2]));
        *mv = dmin(hi, dmax(-lo, t));
    }
    return (on > 0 || on2 > 0) && b2 - b < 1.6 + 1.6 * fabs(noise(O.seed + 72, (double[]){z / 7, y / 7, x / 7}, 3));
}
/* what the sheet is at a point: lo the turn at or below it, p0 p1 the distances of lo and lo + 1; P, wt the lattice's nodes round it; a its angle, turns */
/* how far a face stands out, in voxels; below 0: how far in. side -1, 1: the two faces; 0: inside the sheet (never below 0) */
static double roughat(double z, double y, double x, int k, int side)
{
    const double q[3] = {z / (O.wave > 0 ? 1.5 * O.wave : 13) + 7.3 * k, y / (O.wave > 0 ? O.wave : 8.5) + 3.1 * side, x / (O.wave > 0 ? O.wave : 8.5) + 5.7 * k};
    const double n = noise(O.seed + 30 + (uint64_t)(side + 1), q, 3) * O.rough;
    return side ? n + 0.25 * O.rough : dmax(0, n + 0.35 * O.rough);
}
/* --ply: a sheet is one body whose two plies part and come together again (sometimes a third), each of them whole all along; the air
   between and beside them is drawn by how much of a voxel it fills, so that a gap narrows to nothing without a step. An air gap has its own
   density too (--seam): a narrow one may be nearly as dense as the papyrus, more or less so along it, down to no line at all.
   Thickness and opening are each turn's own, and W is half way between two turns in the middle of their gap */
static double seamat(double z, double y, double x, double id, double g)   /* how dark the gap is, 1: air */
{
    if (O.seam <= 0) return 1;
    const double L = O.seamlen > 0 ? O.seamlen : 26, p[3] = {z / 1.7 / L, y / L + 3.7 * id, x / L - 2.9 * id}, q[3] = {z / 5.8 / L, y / 3.3 / L - 1.3 * id, x / 3.3 / L + 4.1 * id};
    return 1 - smooth01((5.5 - g) / 4) * dmin(1, dmax(0, O.seam + 0.33 * noise(O.seed + 101, p, 3) + 0.3 * noise(O.seed + 102, q, 3)));
}
static double faceat(double z, double y, double x, double k, int side)   /* a slow swelling of one face, voxels */
{
    const double L = O.wave > 0 ? O.wave : 40, p[3] = {z / 1.5 / L + 7.3 * k, y / L + 3.1 * side, x / L + 5.7 * k};
    if (O.bead <= 0) return O.rough * noise(O.seed + 103, p, 3);
    const double t = O.tall > 0 ? O.tall : 1, b[3] = {z / t / 4.5 + 3.3 * k, y / 4.5 + 7.1 * side, x / 4.5 + 2.7 * k};   /* beads: strips and grains standing out, some 5 voxels each */
    return O.rough * noise(O.seed + 103, p, 3) + O.bead * noise(O.seed + 147, b, 3);
}
static double over(double m, double a, double b) { return dmax(0, dmin(m + 0.5, b) - dmax(m - 0.5, a)); }
static void plies(double z, double y, double x, double d, double a, const float *const *P, const double *wt, int lo, spot *o)
{
    double T0 = 0, D[4], T[4], q[4], h[4];   /* turns lo - 1 .. lo + 2 */
    for (int c = 0; c < 8; c++) T0 += wt[c] * TL[(P[c] - PL) / KN];
    for (int i = 0; i < 4; i++) {
        const int k = lo - 1 + i;
        double f = 1;
        D[i] = 0;
        for (int c = 0; c < 8; c++) D[i] += wt[c] * P[c][k];
        if (FL) { f = 0; for (int c = 0; c < 8; c++) f += wt[c] * FL[P[c] - PL + k]; }
        T[i] = T0 * tk(k + a) * f;
        if (O.flow > 0) D[i] /= FS;   /* the flow moved the sheets, not their thickness */
    }
    if (O.flow > 0) d /= FS;
    for (int i = 0; i < 4 && O.swell > 0; i++) {   /* its own thickness along it: no other sheet moves for it */
        const double K = lo - 1 + i + a, p[4] = {z / 70, y / 36, x / 36, K / 0.6}, u[4] = {z / 32, y / 16, x / 16, K / 0.6 + 9};
        T[i] *= dmin(1.6, dmax(0.45, 1 + O.swell * (0.8 * noise(O.seed + 113, p, 4) + 0.5 * noise(O.seed + 114, u, 4))));
    }
    for (int i = 1; i < 3; i++) {
        const double K = lo - 1 + i + a, p[4] = {z * O.ply / 260, y * O.ply / 105, x * O.ply / 105, K / 0.8};
        q[i] = 0;
        for (int c = 0; c < 8; c++) q[i] += wt[c] * QL[P[c] - PL + lo - 1 + i];
        q[i] *= 1.35 * smooth01(0.62 + 0.9 * noise(O.seed + 112, p, 4));   /* the short partings */
        q[i] = dmax(0, dmin(q[i], dmin(D[i + 1] - D[i] - (T[i] + T[i + 1]) / 2, D[i] - D[i - 1] - (T[i] + T[i - 1]) / 2)));
        h[i] = (T[i] + q[i]) / 2;
    }
    const double ds = D[2] - D[1], hs = h[1] + h[2], sc = hs > ds ? ds / hs : 1;
    if (sc < 1) for (int i = 1; i < 3; i++) h[i] *= sc, T[i] *= sc, q[i] *= sc;
    const double g = dmax(0, ds - h[1] - h[2]), c = h[1] + g / 2, t = d - D[1];
    o->W = lo + (t < c ? 0.5 * t / c : 0.5 + 0.5 * (t - c) / dmax(1e-6, ds - c));
    const int i = t < c ? 1 : 2, k = o->k = lo + i - 1, sd = i == 1 ? 1 : -1;
    o->off = d - D[i], o->T = T[i], o->q = q[i], o->sp = ds, o->gp = g, o->dg = 0;
    double fc[2] = {faceat(z, y, x, lo + a, 1), faceat(z, y, x, lo + 1 + a, -1)};
    for (int e = 0; e < 2; e++) fc[e] = dmin(g / 2, dmax(-0.18 * T[e + 1], fc[e]));
    if (O.fill > 0) { const double f = O.fill * smooth01((24 - g) / 12); for (int e = 0; e < 2; e++) fc[e] += f * (g / 2 - fc[e]); }   /* pressed sheets take up the room between them; wide air stays */
    const double m = o->off * sd, fa = h[i] + fc[i - 1], ga = g - fc[0] - fc[1];   /* m: towards the gap on this side; fa: the face there */
    double cv = 1 - (ga > 0 ? over(m, fa, fa + ga) * seamat(z, y, x, lo + a + 0.5, ga) : 0);
    /* the openings: the main one near the middle, a second one now and then */
    int open = 0;
    double w = m;
    if (q[i] > 0) {
        const double K = k + a;   /* goes on across the cut, where k steps */
        const double p[4] = {z / 420, y / 210, x / 210, K / 0.8}, u[4] = {z / 500, y / 260, x / 260, K / 0.8 + 40};
        const double r = smooth01(1.05 + 1.1 * noise(O.seed + 104, p, 4)), at = 0.09 * noise(O.seed + 105, u, 4) * T[i], q1 = r * q[i],
                     sh = smooth01(0.5 + 2 * noise(O.seed + 109, (double[]){z / 380, y / 190, x / 190, K / 0.8 + 80}, 4)), q2 = (q[i] - q1) * sh, q3 = q[i] - q1 - q2;   /* the second one on either side alike */
        const double a3 = -q[i] / 2 + at - 0.27 * T[i], b3 = a3 + q3, a1 = -q[i] / 2 + at + q3, b1 = a1 + q1, a2 = b1 + 0.27 * T[i], b2 = a2 + q2, f = o->off;
        cv -= over(f, a1, b1) * seamat(z, y, x, K, q1) + over(f, a2, b2) * seamat(z, y, x, K + 0.3, q2) + over(f, a3, b3) * seamat(z, y, x, K - 0.3, q3);
        open = (q1 > 0.8 && f > a1 && f < b1) || (q2 > 0.8 && f > a2 && f < b2) || (q3 > 0.8 && f > a3 && f < b3);
        w = (f + q[i] / 2 - dmin(q1, dmax(0, f - a1)) - dmin(q2, dmax(0, f - a2)) - dmin(q3, dmax(0, f - a3))) * sd;
    }
    o->cv = dmax(0, cv);
    o->w = open ? 8 : sd * (m > fa ? 0.7 : dmin(0.499, w / T[i]));
}
static void spotend(double z, double y, double x, double d, double a, const float *const *P, const double *wt, int lo, double p0, double p1, spot *o)
{
    if (O.ply > 0) {
        plies(tall(z), y, x, d, a, P, wt, lo, o);
        const double m = O.flow > 0 ? jumbled(z, FY, FX) : jumbled(z, y, x);
        if (m > 0) {
            const double p[3] = {z / 30, y / 30, x / 30}, q[3] = {z / 21, y / 21, x / 21};
            double c = m * dmax(1 - fabs(noise(O.seed + 145, p, 3)) / 0.09, 0.7 * (1 - fabs(noise(O.seed + 146, q, 3)) / 0.1));   /* thin cracks, wandering through all sheets alike */
            if (c > 0) {   /* where a smooth field is nought lies a closed shell, a ring in every cut: only short open pieces of it are cracks */
                const double g[3] = {z / 15, y / 15, x / 15};
                c *= smooth01((noise(O.seed + 147, g, 3) - 0.75) / 0.35);
            }
            if (c > 0) { o->cv *= 1 - 0.9 * smooth01(1.5 * c); if (c > 0.4) o->dg |= DG_CRACK; }
            if (m > 0.1) o->dg |= DG_PATCH;   /* the turn is known here as anywhere, the CT being drawn from it; loops that the crumpling closes go by loops_off(), turns pinched together by their measured spacing */
        }
        if (o->sp < 3) o->dg |= DG_JUMBLE;   /* turns pressed closer than the scan can show */
        return;
    }
    double T = 0;
    o->cv = 0;
    for (int c = 0; c < 8; c++) T += wt[c] * TL[(P[c] - PL) / KN];
#define PK(kk) (wt[0] * P[0][kk] + wt[1] * P[1][kk] + wt[2] * P[2][kk] + wt[3] * P[3][kk] + wt[4] * P[4][kk] + wt[5] * P[5][kk] + wt[6] * P[6][kk] + wt[7] * P[7][kk])
    o->W = lo + (d - p0) / (p1 - p0);
    const int k = o->k = (int)lrint(o->W);
    T *= tk(k + a);
    if (FL) { double f = 0; for (int c = 0; c < 8; c++) f += wt[c] * FL[P[c] - PL + k]; T *= f; }
    o->off = d - (k == lo ? p0 : p1), o->T = T, o->sp = p1 - p0;
    double q = 0;
    for (int c = 0; c < 8; c++) q += wt[c] * QL[P[c] - PL + k];
    q = dmin(q, dmax(0, dmin(PK(k + 1) - PK(k), PK(k) - PK(k - 1)) - T - 1));   /* the layers part only into free room */
    if (q < 1.2) q = 0;
    o->q = O.split > 0 ? q : -q;
    if (O.split <= 0) q = 0;
    const double up = dmax(0, PK(k + 1) - PK(k) - T - q), lw = dmax(0, PK(k) - PK(k - 1) - T - q);
    double mv = 0;
    o->gp = o->off < 0 ? lw : up, o->dg = 0;
    if (O.dm > 0 && fabs(o->off) < (T + q) / 2 + 7) {
        if (O.dpiece > 0 && piece(z, y, x, k, lw / 2, up / 2, &mv)) o->dg = DG_CRACK;
        if (fabs(mv) > 0.5) o->dg |= DG_MOVED;
        if (o->gp < 0.12) o->dg |= DG_FUSED;
    }
    const double of = o->off - mv, ao = fabs(of) - q / 2;
    if (O.strands > 0 && q > 0) {   /* two openings share the room, a third of the way in from either face; often one has it all */
        const double f[4] = {z / 220, y / 90, x / 90, k / 0.8}, r = smooth01(0.5 + 1.6 * noise(O.seed + 28, f, 4)), q1 = r * q, q2 = q - q1, e1 = -0.17 * T, e2 = 0.19 * T;
        double m = of + q / 2, c1 = 0;
        int open = 0;
        if (O.rough > 0) {   /* three openings, so up to four strands; how they share the room, and where in the sheet they lie, changes along it; the strands touch again and again */
            if (fabs(of) < (T + q) / 2 + 1) c1 = roughat(z, y, x, k, 0);
            const double g[3] = {z / 60, y / 26, x / 26 + 9.7 * k};
            double sh[3], at[3], sum = 0;
            for (int b = 0; b < 3; b++) sh[b] = exp(1.1 * noise(O.seed + 34 + (uint64_t)b, g, 3)), sum += sh[b], at[b] = ((b - 1) * 0.25 + 0.05 * noise(O.seed + 37 + (uint64_t)b, g, 3)) * T;
            for (int b = 0; b < 3 && m >= at[b]; b++) {
                const double w1 = sh[b] / sum * q, cl = c1 * (0.5 + 0.5 * dmin(1, w1 / 3));
                if (m - at[b] < w1) { if (m - at[b] > cl && m - at[b] < w1 - cl) open = 1; else m = at[b]; break; }
                m -= w1;
            }
        } else
        if (m >= e1) { if (m - e1 < q1) open = 1; else if ((m -= q1) >= e2) { if (m - e2 < q2) open = 1; else m -= q2; } }
        o->w = open ? 8 : m / T;
    } else
    o->w = ao < 0 ? 8 : (of < 0 ? -ao : ao) / T;   /* 8: between its layers */
    if (O.rough > 0) {   /* each face goes up and down over some 10 voxels: a strand's thickness changes, narrow gaps close and open again, where there is no seam to see */
        const double fe = fabs(of) - (T + q) / 2, md = dmax(0, o->gp) / 2;
        if (fe > -2.5 && fe < 3.5 * O.rough) {
            const double e = roughat(z, y, x, k, of < 0 ? -1 : 1);
            if (fe > 0 && fe < e && fe <= md + 0.01) { o->w = of < 0 ? -0.499 : 0.499; if (O.dm > 0 && e >= md) o->dg |= DG_FUSED; }
            else if (fe <= 0 && fe > e && o->w != 8) o->w = of < 0 ? -0.7 : 0.7;
        }
    }
#undef PK
}
/* the sheet at a point whose distance from the guide (crumpling put on) is d; 0: none */
static int spotat(double z, double y, double x, double d, spot *o)
{
    const double a = O.flow > 0 ? FA : ang(y, x) / 2 / PI, py_ = y, px_ = x;
    if (O.flow > 0) y = FY, x = FX;
    const int64_t zl = (int64_t)(z / LS), ly = (int64_t)(y / LS), lx = (int64_t)(x / LS);
    const double lz = z / LS - (double)zl, py = y / LS - (double)ly, px = x / LS - (double)lx;
    if (ly < 0 || lx < 0 || ly + 1 >= LN || lx + 1 >= LN) return 0;
    const float *P[8];
    double wt[8];
    for (int c = 0; c < 8; c++) {
        const int64_t j = ((zl + (c >> 2)) * LN + ly + (c >> 1 & 1)) * LN + lx + (c & 1);
        wt[c] = (c & 4 ? lz : 1 - lz) * (c & 2 ? py : 1 - py) * (c & 1 ? px : 1 - px);
        P[c] = PL + j * KN + K0 + llround(a - AL[j]);   /* a node across the cut holds this turn one place on */
    }
#define PK(kk) (wt[0] * P[0][kk] + wt[1] * P[1][kk] + wt[2] * P[2][kk] + wt[3] * P[3][kk] + wt[4] * P[4][kk] + wt[5] * P[5][kk] + wt[6] * P[6][kk] + wt[7] * P[7][kk])
    int lo = -K0 + 2, hi = KN - K0 - 3;
    if (d < PK(lo) || d >= PK(hi)) return 0;
    while (hi - lo > 1) { const int m = (lo + hi) / 2; if (PK(m) <= d) lo = m; else hi = m; }
    const double p0 = PK(lo), p1 = PK(hi);
    spotend(z, py_, px_, d, a, P, wt, lo, p0, p1, o);
#undef PK
    return 1;
}
/* ---- a slice's field ----
   What does not change from slice to slice is worked out once: where the scan reaches, and the noise's cells along y and x. */
typedef struct { int64_t y0, y1, x0, x1; } rect;
static uint8_t *IN;      /* [n][n]: the field is wanted here */
static int32_t *OUTX;    /* [n][2]: the columns inside the scan */
static axis AR[4], A17, A6, A4, A2, A22, A22b;   /* rough()'s four lengths on its grid of 4; the look's and the papyrus' own noise */
static const double RL[4] = {46, 90, 200, 480}, RA[4] = {0.9, 2.2, 5, 12};
static double rough(double z, double y, double x);
static void axes_new(void)
{
    const int64_t N = O.n;
    IN = xm((size_t)(N * N)), OUTX = xm(8 * (size_t)N);
    for (int64_t y = 0; y < N; y++) {
        OUTX[2 * y] = OUTX[2 * y + 1] = 0;
        int on = 0;
        for (int64_t x = 0; x < N; x++) {
            const double r = hypot((double)y - (double)N / 2, (double)x - (double)N / 2);
            IN[y * N + x] = O.flow > 0 ? !(r < 20 || y < 8 || x < 8 || y >= N - 8 || x >= N - 8) : !(r > O.outer + 90 || r < 20);
            if (!(r > O.outer)) { if (!on) OUTX[2 * y] = (int32_t)x, on = 1; OUTX[2 * y + 1] = (int32_t)x + 1; }
        }
    }
    if (O.shape == 3) { VP = xm(16 * (size_t)(N * N)); for (int64_t i = 0; i < N * N; i++) polar((double)(i / N), (double)(i % N), &VP[i][0], &VP[i][1]); }
    for (int i = 0; i < 4; i++) AR[i] = axis_new(N / 4 + 2, 4, RL[i]);
    A17 = axis_new(N, 1, 1.7), A6 = axis_new(N, 1, 6), A4 = axis_new(N, 1, 4), A2 = axis_new(N, 1, 2), A22 = axis_new(N, 1, 2.2), A22b = axis_new(N, 1, 22);
}
/* rough() at every fourth voxel of y0 .. y1, x0 .. x1 (in fours) */
static void roughgrid(double z, const rect *g, float *R, int64_t RN, rows *rw)
{
    const int64_t n = g->x1 - g->x0;
    double *v = xm(8 * (size_t)(n + 8) * 4);
    for (int i = 0; i < 4; i++) rows_at(&rw[i], O.seed + 31 + (uint64_t)i, &AR[i], z / RL[i] / 2, g->x0, g->x1);
    for (int64_t y = g->y0; y < g->y1; y++) {
        for (int i = 0; i < 4; i++) row3(&rw[i], y, v + i * (n + 8));
        for (int64_t x = 0; x < n; x++) {
            double s = 0;
            for (int i = 0; i < 4; i++) s += RA[i] * v[i * (n + 8) + x];
            R[y * RN + g->x0 + x] = (float)(s * O.crumple + tangled(z, (double)y * 4, (double)(x + g->x0) * 4));
        }
    }
    free(v);
}
/* the turns at eight voxels in a row that lie between the same eight nodes: lo (INT32_MIN: none), and the distances of lo and lo + 1 there.
   *hint: a turn near by. The distances rise with the turn, so stepping from the hint finds what a search over all of them finds */
static void eight(const float *const *P, const double (*wt)[8], const double *d, int *hint, int32_t *lo, double *p0, double *p1)
{
    enum { A = -K0 + 2, B = KN - K0 - 3 };
    double p[8], q[8];
    int g = *hint < A ? A : *hint > B - 1 ? B - 1 : *hint, below, above;
#ifdef __AVX2__
#define ROW(kk, o) do { v4 u_ = _mm256_setzero_pd(), v_ = u_; for (int c = 0; c < 8; c++) { const v4 e_ = _mm256_set1_pd((double)P[c][kk]); \
        u_ = c ? _mm256_add_pd(u_, _mm256_mul_pd(_mm256_loadu_pd(wt[c]), e_)) : _mm256_mul_pd(_mm256_loadu_pd(wt[c]), e_); \
        v_ = c ? _mm256_add_pd(v_, _mm256_mul_pd(_mm256_loadu_pd(wt[c] + 4), e_)) : _mm256_mul_pd(_mm256_loadu_pd(wt[c] + 4), e_); } _mm256_storeu_pd(o, u_), _mm256_storeu_pd((o) + 4, v_); } while (0)
#define LESS(o, n) do { const v4 a_ = _mm256_loadu_pd(d), b_ = _mm256_loadu_pd(d + 4); \
        n = _mm256_movemask_pd(_mm256_cmp_pd(a_, _mm256_loadu_pd(o), _CMP_LT_OQ)) | _mm256_movemask_pd(_mm256_cmp_pd(b_, _mm256_loadu_pd((o) + 4), _CMP_LT_OQ)) << 4; } while (0)
#else
#define ROW(kk, o) do { for (int j = 0; j < 8; j++) { double t_ = wt[0][j] * P[0][kk]; for (int c = 1; c < 8; c++) t_ += wt[c][j] * P[c][kk]; (o)[j] = t_; } } while (0)
#define LESS(o, n) do { n = 0; for (int j = 0; j < 8; j++) n |= (d[j] < (o)[j]) << j; } while (0)
#endif
    for (;; g--) { ROW(g, p); LESS(p, below); if (!below || g == A) break; }
    for (int j = 0; j < 8; j++) lo[j] = INT32_MIN;
    for (;; g++) {   /* below: the voxels under turn g; above: not under turn g + 1 */
        ROW(g + 1, q); LESS(q, above);
        const int here = ~below & above & 255;
        for (int j = 0; j < 8; j++) if (here >> j & 1) lo[j] = g, p0[j] = p[j], p1[j] = q[j];
        above = ~above & 255;
        if (!above || g + 1 == B) break;
        below = ~above & 255, memcpy(p, q, sizeof p);
    }
    *hint = g;
#undef ROW
#undef LESS
}
/* the field of a slice inside g (x0 and x1 in eights). all 0: only W is worked out */
static void field(int64_t z, slice *s, const rect *g, int all, float *R, rows *rw)
{
    const int64_t N = O.n, z0 = z / ZS, RN = N / 4 + 2;
    const double fz = (double)(z % ZS) / ZS;
    /* (the crumpling on a grid of 4, fine enough: its shortest wave is 46) */
    const rect rg = {g->y0 / 4, (g->y1 + 3) / 4 + 1, g->x0 / 4, (g->x1 + 3) / 4 + 1};
    const rect rall = {0, N / 4 + 1, 0, N / 4 + 1};
    roughgrid((double)z, O.flow > 0 ? &rall : &rg, R, RN, rw);
    float *M = nullptr;
    if (O.flow > 0) {
        const size_t g2 = (size_t)(FG * FG);
        M = xm(16 * g2);
        for (int c = 0; c < 4; c++) for (size_t i = 0; i < g2; i++) M[4 * i + (size_t)c] = (float)((1 - fz) * (double)FM_[c][(size_t)z0 * g2 + i] + fz * (double)FM_[c][((size_t)z0 + 1) * g2 + i]);
    }
    const int64_t zl = z / LS;
    const double lz = (double)z / LS - (double)zl;
    const int fast = O.shape != 3 && LS % 8 == 0;
    for (int64_t y = g->y0; y < g->y1; y++) {
        const int64_t gy = y / GS, ry = y / 4, ly = y / LS;
        const double fy = (double)(y % GS) / GS, qy = (double)(y % 4) / 4, py = (double)y / LS - (double)ly;
        const int cuts = ly * LS < N / 2 && (ly + 1) * LS >= N / 2;   /* nodes on both sides of the cut */
        int hint = 0;
        for (int64_t x8 = g->x0; x8 < g->x1; x8 += 8) {
            const int64_t i8 = y * N + x8;
            for (int j = 0; j < 8; j++) s->W[i8 + j] = NAN;
            if (all) for (int j = 0; j < 8; j++) { const int64_t i = i8 + j; s->k[i] = INT32_MIN, s->w[i] = 9, s->T[i] = 0, s->o[i] = 0, s->q[i] = 0; if (s->dg) s->dg[i] = 0; if (s->cv) s->cv[i] = 0; }
            uint64_t any;
            memcpy(&any, IN + i8, 8);
            if (!any) continue;
            if (M) {
                for (int j = 0; j < 8; j++) {
                    const int64_t i = i8 + j, x = x8 + j, a = y / 8 + 1, b = x / 8 + 1;
                    if (!IN[i]) continue;
                    const double u = (double)(y % 8) / 8, v = (double)(x % 8) / 8;
                    const double cu[4] = {u * (-1 + u * (2 - u)) / 2, 1 + u * u * (-5 + 3 * u) / 2, u * (1 + u * (4 - 3 * u)) / 2, u * u * (u - 1) / 2}, cv[4] = {v * (-1 + v * (2 - v)) / 2, 1 + v * v * (-5 + 3 * v) / 2, v * (1 + v * (4 - 3 * v)) / 2, v * v * (v - 1) / 2};
                    double q[4] = {0};
                    for (int m = 0; m < 4; m++) { const float *w = M + 4 * ((a - 1 + m) * FG + b - 1); for (int n = 0; n < 4; n++) for (int c = 0; c < 4; c++) q[c] += cu[m] * cv[n] * (double)w[4 * n + c]; }
                    if (q[0] < 8 || q[1] < 8 || q[0] > (double)N - 9 || q[1] > (double)N - 9 || hypot(q[0] - (double)N / 2, q[1] - (double)N / 2) < 12) continue;
                    FY = q[0], FX = q[1], FS = dmax(0.15, q[3]);
                    const double am = ang(FY, FX) / 2 / PI;
                    FA = am + rint(ang((double)y, (double)x) / 2 / PI + q[2] - am);
                    const double p[2] = {FY / GS, FX / GS}, r_[2] = {FY / 4, FX / 4};
                    const int64_t gy_ = (int64_t)p[0], gx = (int64_t)p[1], y4 = (int64_t)r_[0], x4 = (int64_t)r_[1];
                    const double f0 = p[0] - (double)gy_, f1 = p[1] - (double)gx, h0 = r_[0] - (double)y4, h1 = r_[1] - (double)x4;
                    const float *D = DS + (z0 * DG + gy_) * DG + gx, *F = D + DG * DG, *Q = R + y4 * RN + x4;
                    double d = (1 - fz) * ((1 - f0) * ((1 - f1) * D[0] + f1 * D[1]) + f0 * ((1 - f1) * D[DG] + f1 * D[DG + 1])) + fz * ((1 - f0) * ((1 - f1) * F[0] + f1 * F[1]) + f0 * ((1 - f1) * F[DG] + f1 * F[DG + 1]));
                    d += (1 - h0) * ((1 - h1) * Q[0] + h1 * Q[1]) + h0 * ((1 - h1) * Q[RN] + h1 * Q[RN + 1]);
                    spot o;
                    if (!spotat((double)z, (double)y, (double)x, d, &o)) continue;
                    s->W[i] = (float)o.W;
                    if (!all) continue;
                    s->k[i] = o.k, s->w[i] = (float)o.w, s->T[i] = (float)o.T, s->o[i] = (float)o.off, s->q[i] = (float)o.q;
                    if (s->dg) s->dg[i] = o.dg;
                    if (s->cv) s->cv[i] = (float)o.cv;
                }
                continue;
            }
            double d[8], e[8];
            for (int j = 0; j < 8; j++) {
                const int64_t x = x8 + j;
                d[j] = 0;
                if (O.shape == 3) { if (IN[i8 + j]) d[j] = distp((double)z, VP[i8 + j][0], VP[i8 + j][1]); }
                else {
                    const int64_t gx = x / GS;
                    const double fx = (double)(x % GS) / GS;
                    const float *D = DS + (z0 * DG + gy) * DG + gx, *F = D + DG * DG;
                    const double ax = 1 - fx, ay = 1 - fy, az = 1 - fz;   /* (a place off the grid has weight 0 and adds nothing) */
                    d[j] = az * ay * ax * D[0] + az * ay * fx * D[1] + az * fy * ax * D[DG] + az * fy * fx * D[DG + 1] + fz * ay * ax * F[0] + fz * ay * fx * F[1] + fz * fy * ax * F[DG] + fz * fy * fx * F[DG + 1];
                }
                const int64_t rx = x / 4;
                const double qx = (double)(x % 4) / 4;
                e[j] = d[j];
                d[j] += (1 - qy) * ((1 - qx) * R[ry * RN + rx] + qx * R[ry * RN + rx + 1]) + qy * ((1 - qx) * R[(ry + 1) * RN + rx] + qx * R[(ry + 1) * RN + rx + 1]);
            }
            const int64_t lx = x8 / LS;
            const int64_t cy = ly * LS - N / 2, cx = lx * LS - N / 2;
            if (fast && !(cuts && lx * LS < N / 2) && !(llabs(cy) < 4 * LS && llabs(cx) < 4 * LS)) {
                const float *P[8];
                double wt[8][8], p0[8], p1[8];
                int32_t lo[8];
                for (int c = 0; c < 8; c++) {
                    P[c] = PL + (((zl + (c >> 2)) * LN + ly + (c >> 1 & 1)) * LN + lx + (c & 1)) * KN + K0;
                    const double yz = (c & 4 ? lz : 1 - lz) * (c & 2 ? py : 1 - py);
                    for (int j = 0; j < 8; j++) { const double px = (double)(x8 + j) / LS - (double)lx; wt[c][j] = yz * (c & 1 ? px : 1 - px); }
                }
                eight(P, wt, d, &hint, lo, p0, p1);
                for (int j = 0; j < 8; j++) {
                    const int64_t i = i8 + j;
                    if (lo[j] == INT32_MIN || !IN[i]) continue;
                    if (!all) { s->W[i] = (float)(lo[j] + (d[j] - p0[j]) / (p1[j] - p0[j])); continue; }
                    double w1[8];
                    for (int c = 0; c < 8; c++) w1[c] = wt[c][j];
                    const double x = (double)(x8 + j);
                    spot o;
                    spotend((double)z, (double)y, x, d[j], O.turnvar > 0 || O.ply > 0 ? ang((double)y, x) / 2 / PI : 0, P, w1, lo[j], p0[j], p1[j], &o);
                    s->W[i] = (float)o.W, s->k[i] = o.k, s->w[i] = (float)o.w, s->T[i] = (float)o.T, s->o[i] = (float)o.off, s->q[i] = (float)o.q;
                    if (s->dg) s->dg[i] = o.dg;
                    if (s->cv) s->cv[i] = (float)o.cv;
                }
                continue;
            }
            for (int j = 0; j < 8; j++) {
                const int64_t i = i8 + j, x = x8 + j;
                spot o;
                if (!IN[i] || !spotat((double)z, (double)y, (double)x, d[j], &o)) continue;
                s->W[i] = (float)o.W;
                if (!all) continue;
                s->k[i] = o.k, s->w[i] = (float)o.w, s->T[i] = (float)o.T, s->o[i] = (float)o.off, s->q[i] = (float)o.q;
                if (s->dg) s->dg[i] = o.dg;
                    if (s->cv) s->cv[i] = (float)o.cv;
                if (O.shape == 3 && fabs(o.w) <= 0.5) {   /* W's step up the axis, the crumpling's own left out */
                    spot p, m;
                    const double f = d[j] - e[j], zp = dmin((double)z + 1, (double)O.nz), zm = dmax((double)z - 1, 0);
                    s->sp[i] = (float)o.sp, s->gz[i] = NAN;
                    if (spotat(zp, (double)y, (double)x, f + distp(zp, VP[i][0], VP[i][1]), &p) && spotat(zm, (double)y, (double)x, f + distp(zm, VP[i][0], VP[i][1]), &m)) s->gz[i] = (float)((p.W - m.W) * 2 / (zp - zm));
                }
            }
        }
    }
    free(M);
}
/* the middle lines: marching squares of W = k; nodes on the grid's edges, linked cell by cell, walked from the cut */
typedef struct { float y, x, u; int32_t k, a, b, next, e; uint8_t main, skip; } node;   /* e: its edge */
typedef struct { int32_t k, first, n; double len; int part; double at; } line;   /* part: 0 a whole turn, 1 begins at the cut, 2 ends there, 3 neither: 'at' (0 to 1) of the way round */
enum { MAXLN = 16384 };
static int cmpl(const void *a, const void *b) { const line *x = a, *y = b; return x->k < y->k ? -1 : x->k > y->k; }
static int32_t enode(int32_t *E, node *nd, int32_t *nn, const float *W, int64_t N, int64_t e, int64_t i, int64_t j, int kk)
{
    if (E[e] >= 0) return nd[E[e]].k == kk ? E[e] : -1;
    const double t = (kk - (double)W[i]) / ((double)W[j] - W[i]);
    nd[*nn] = (node){(float)((double)(i / N) + t * (double)(j / N - i / N)), (float)((double)(i % N) + t * (double)(j % N - i % N)), 0, kk, -1, -1, -1, (int32_t)e, 0, 0};
    return E[e] = (*nn)++;
}
static void lnk(node *nd, int32_t a, int32_t b)
{
    if (a < 0 || b < 0) return;
    if (nd[a].a < 0) nd[a].a = b; else if (nd[a].b < 0) nd[a].b = b;
    if (nd[b].a < 0) nd[b].a = a; else if (nd[b].b < 0) nd[b].b = a;
}
typedef struct { node *nd; int32_t nn, cap, *E; line *ln; int nl; int64_t lost; } trace;   /* E: [2 n n], -1 between slices */
static void untrace(trace *t) { for (int32_t i = 0; i < t->nn; i++) t->E[t->nd[i].e] = -1; t->nn = 0, t->nl = 0, t->lost = 0; }
static void cellat(const float *W, int64_t N, int64_t i, trace *t)
{
    const int64_t q[4] = {i, i + 1, i + N + 1, i + N};
    const float a = W[q[0]], b = W[q[1]], c = W[q[2]], d = W[q[3]];
    if (!(a == a && b == b && c == c && d == d)) return;
    const float lo = fminf(fminf(a, b), fminf(c, d)), hi = fmaxf(fmaxf(a, b), fmaxf(c, d));
    for (int kk = (int)ceilf(lo); (float)kk <= hi && kk < ceilf(lo) + 2; kk++) {
        if (t->nn + 4 > t->cap) t->nd = realloc(t->nd, sizeof(node) * (size_t)(t->cap *= 2));
        int32_t e[4];
        int m = 0;
        const int64_t ed[4] = {2 * q[0], 2 * q[1] + 1, 2 * q[3], 2 * q[0] + 1};
        static const int p0[4] = {0, 1, 3, 0}, p1[4] = {1, 2, 2, 3};
        for (int g = 0; g < 4; g++)
            if ((W[q[p0[g]]] < (float)kk) != (W[q[p1[g]]] < (float)kk)) e[m++] = enode(t->E, t->nd, &t->nn, W, N, ed[g], q[p0[g]], q[p1[g]], kk);
        if (m >= 2) lnk(t->nd, e[0], e[1]);
        if (m == 4) lnk(t->nd, e[2], e[3]);
    }
}
/* +1: from node c to its neighbour q the angle grows on a sheet whose outside is where W is larger; -1: the other way */
static int fwd(const float *W, int64_t N, const trace *t, int32_t c, int32_t q)
{
    const double my = ((double)t->nd[c].y + t->nd[q].y) / 2, mx = ((double)t->nd[c].x + t->nd[q].x) / 2;
    const int64_t i = (int64_t)my * N + (int64_t)mx;
    const double gy = ((double)W[i + N] + W[i + N + 1] - W[i] - W[i + 1]) / 2, gx = ((double)W[i + 1] + W[i + N + 1] - W[i] - W[i + N]) / 2;
    return ((double)t->nd[q].y - t->nd[c].y) * gx - ((double)t->nd[q].x - t->nd[c].x) * gy >= 0 ? 1 : -1;
}
/* --parts 1: the pieces of a turn that are no whole line in this slice (it leaves the block, or a stray sheet crosses the cut more than once).
   They are papyrus like the rest: their place, turn and W come from the field; only the length along the sheet, for the texture, is made up at the nearer end.
   Closed loops stay out. */
static void partlines(const float *W, int64_t N, trace *t)
{
    const int64_t mid = N / 2;
    for (int pass = 0; pass < 2; pass++)
        for (int32_t e = 0; e < t->nn; e++) {
            if (t->nd[e].main || (t->nd[e].a >= 0) == (t->nd[e].b >= 0) || t->nl == MAXLN) continue;
            if (!pass && fwd(W, N, t, e, t->nd[e].a >= 0 ? t->nd[e].a : t->nd[e].b) < 0) continue;
            line L = {t->nd[e].k, e, 0, 0, 3, 0};
            int32_t p = -1, c = e;
            for (;;) {
                node *m = &t->nd[c];
                m->u = (float)L.len, m->main = 1, L.n++;
                int32_t nx = m->a == p ? m->b : m->a;
                if (nx < 0 || t->nd[nx].main) break;
                m->next = nx;
                L.len += hypot((double)t->nd[nx].y - m->y, (double)t->nd[nx].x - m->x);
                p = c, c = nx;
            }
            t->nd[c].next = -1;   /* (an earlier walk may have come through the other way) */
            const node *a = &t->nd[e], *b = &t->nd[c];
            const int ca = fabs((double)a->y - (double)(mid - 1)) < 0.01 && a->x < (float)mid, cb = fabs((double)b->y - (double)mid) < 0.01 && b->x < (float)mid;
            if (cb && !ca) L.len += 1;   /* (the step over the cut) */
            L.part = ca ? 1 : cb ? 2 : 3, L.at = (atan2((double)a->y - ((double)mid - 0.5), (double)a->x - (double)mid) + PI) / 2 / PI;
            t->ln[t->nl++] = L;
        }
}
static void traceit(const slice *s, trace *t)
{
    const int64_t N = O.n;
    const float *W = s->W;
    const int64_t mid = N / 2;
    for (int64_t y = 0; y + 1 < N; y++) {
        int64_t x = y == mid - 1 ? mid : 0;                /* (the cut: atan2 changes sign between rows mid - 1 and mid) */
#ifdef __AVX2__
        for (; x + 9 <= N; x += 8) {   /* eight cells at once: most hold no whole turn */
            const float *w = W + y * N + x;
            const __m256 a = _mm256_loadu_ps(w), b = _mm256_loadu_ps(w + 1), c = _mm256_loadu_ps(w + N + 1), d = _mm256_loadu_ps(w + N);
            const __m256 lo = _mm256_min_ps(_mm256_min_ps(a, b), _mm256_min_ps(c, d)), hi = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d));
            const __m256 ok = _mm256_and_ps(_mm256_cmp_ps(a, b, _CMP_ORD_Q), _mm256_cmp_ps(c, d, _CMP_ORD_Q));
            int m = _mm256_movemask_ps(_mm256_and_ps(ok, _mm256_cmp_ps(_mm256_ceil_ps(lo), hi, _CMP_LE_OQ)));
            for (; m; m &= m - 1) cellat(W, N, y * N + x + __builtin_ctz((unsigned)m), t);
        }
#endif
        for (; x + 1 < N; x++) cellat(W, N, y * N + x, t);
    }
    /* starts: on the row just past the cut where a turn begins (y = mid - 1 side: angle -pi; that is the turn's start) */
    for (int64_t x = 0; x < mid; x++) {
        const int32_t e = t->E[2 * ((mid - 1) * N + x)];
        if (e < 0 || t->nd[e].main || (t->nd[e].a >= 0 && t->nd[e].b >= 0)) continue;
        line L = {t->nd[e].k, e, 0, 0, 0, 0};
        int32_t p = -1, c = e;
        for (;;) {
            node *m = &t->nd[c];
            m->u = (float)L.len, m->main = 1, L.n++;
            int32_t nx = m->a == p ? m->b : m->a;
            if (nx < 0 || t->nd[nx].main) break;
            m->next = nx;
            L.len += hypot((double)t->nd[nx].y - m->y, (double)t->nd[nx].x - m->x);
            p = c, c = nx;
        }
        /* a whole turn ends on the cut again, on its other side */
        const int full = fabs((double)t->nd[c].y - (double)mid) < 1.01 && t->nd[c].x < (float)mid;
        if (!full || t->nl == KN) { for (int32_t q = e; q >= 0; q = t->nd[q].next) t->nd[q].main = 0; t->lost++; continue; }
        L.len += 1;   /* the step over the cut to where the next turn begins: left out, the texture stood still for one row there */
        t->ln[t->nl++] = L;
    }
    if (O.parts) partlines(W, N, t);
    qsort(t->ln, (size_t)t->nl, sizeof(line), cmpl);
}
/* the first pass' lines, kept for the second: line after line, each node's place, length so far and edge */
typedef struct { float y, x, u; int32_t e; } knode;
typedef struct { knode *nd; line *ln; int nl; int64_t lost; } kept;
static kept *KT;   /* [nz] */
static void keep(const trace *t, kept *o)
{
    size_t n = 0;
    for (int i = 0; i < t->nl; i++) n += (size_t)t->ln[i].n;
    o->nd = xm(sizeof(knode) * n), o->ln = xm(sizeof(line) * (size_t)t->nl), o->nl = t->nl, o->lost = t->lost, n = 0;
    for (int i = 0; i < t->nl; i++) {
        o->ln[i] = t->ln[i];
        int32_t m = 0;
        for (int32_t c = t->ln[i].first; c >= 0; c = t->nd[c].next, m++) o->nd[n++] = (knode){t->nd[c].y, t->nd[c].x, t->nd[c].u, t->nd[c].e};
        if (m != t->ln[i].n) fprintf(stderr, "synscroll: a line lost its count\n"), exit(1);
    }
}
static void recall(kept *o, trace *t)
{
    int32_t n = 0;
    for (int i = 0; i < o->nl; i++) n += o->ln[i].n;
    if (n > t->cap) free(t->nd), t->nd = xm(sizeof(node) * (size_t)(t->cap = n));
    t->nl = o->nl, t->lost = o->lost, n = 0;
    for (int i = 0; i < o->nl; i++) {
        t->ln[i] = o->ln[i], t->ln[i].first = n;
        for (int32_t j = 0; j < o->ln[i].n; j++, n++) {
            const knode *q = &o->nd[n];
            t->nd[n] = (node){q->y, q->x, q->u, o->ln[i].k, -1, -1, j + 1 < o->ln[i].n ? n + 1 : -1, q->e, 1, 0}, t->E[q->e] = n;
        }
    }
    t->nn = n, free(o->nd), free(o->ln), o->nd = nullptr, o->ln = nullptr;
}

static struct { pthread_mutex_t m; int64_t next, tot[9]; double len[KN], ulo; int have[KN]; int pass, kmin, kmax; FILE *f[10]; float *mid; int64_t nu, nv, seen; int part; double u0[KN + 1], smax, ssum; int64_t sn; } G;
/* the length along the sheet, one count for all heights. Counted in every slice for itself it jumps from one height to the next where sheets lean
   (another line end is seen first; the turn is longer, and the difference is taken up somewhere else), and holes and texture, placed by it, are
   cut off flat there. So it is counted once, at mid height, and carried up and down: a node takes the count of the nearest place on the same sheet
   in the slice before, over the cut and through folds alike. What it costs: in a slice the count is stretched against the true length (STP) */
static double STP[3][3];   /* |stretch| 50 90 99 %, over about 30, 120 and 480 nodes */
static int CARRY;
static int64_t NOLAB[2];   /* nodes whose length is labelled, and not */
static int64_t FRESH, FRN;   /* nodes that found nothing below them, of all */
/* one slice: raw is what every node took from the slice before. The sheet is followed from turn to turn over the cut; papyrus does not stretch, so where
   it has grown longer (a bump) it is fed by sliding along itself: what a place has over its own length may change only slowly along the sheet */
static void settle(const kept *B, const double *raw)
{
    int *next = xm(4 * (size_t)(B->nl + 1) * 2), *prev = next + B->nl + 1;
    int64_t *at0 = xm(8 * (size_t)(B->nl + 1)), all = 0;
    for (int e = 0; e < B->nl; e++) at0[e] = all, all += B->ln[e].n, next[e] = prev[e] = -1;
    for (int e = 0; e < B->nl; e++) if (B->ln[e].k >= G.kmin && B->ln[e].k < G.kmax && (B->ln[e].part == 0 || B->ln[e].part == 2)) for (int f = 0; f < B->nl; f++)
        if (f != e && B->ln[f].k == B->ln[e].k + 1 && B->ln[f].part <= 1 && prev[f] < 0 && next[e] < 0) next[e] = f, prev[f] = e;
    double *len = xm(8 * (size_t)(all + 1) * 5), *r = len + all + 1, *a = r + all + 1, *b = a + all + 1, *c = b + all + 1;
    int64_t *who = xm(8 * (size_t)(all + 1));
    for (int e0 = 0; e0 < B->nl; e0++) {
        if (prev[e0] >= 0) continue;
        int64_t n = 0, got = 0, up = 0, last = -1, turns = 0;
        double s0 = 0;
        for (int e = e0; e >= 0 && turns <= B->nl; e = next[e], turns++) {
            for (int j = 0; j < B->ln[e].n; j++, n++) who[n] = at0[e] + j, len[n] = s0 + B->nd[who[n]].u, r[n] = raw[who[n]];
            s0 = len[n - 1] + 1;
        }
        for (int64_t j = 0; j < n; j++) if (r[j] == r[j]) { if (last >= 0) up += r[j] > r[last] ? 1 : -1; last = j, got++; }
        const double sg = up >= 0 ? 1 : -1;
        if (got * 5 < n) {   /* new here: by itself */
            const line *l = &B->ln[e0];
            const double whole = G.u0[l->k + K0 + 1] - G.u0[l->k + K0], at = l->part == 0 || l->part == 1 ? 0 : l->part == 2 ? dmax(0, whole - l->len) : l->at * whole;
            for (int64_t j = 0; j < n; j++) B->nd[who[j]].u = (float)(G.u0[l->k + K0] + at + len[j]);
            continue;
        }
        for (int64_t j = 0, p = -1; j < n; j++) if (r[j] == r[j]) {   /* what it has over its own length; between two known places straight */
            a[j] = r[j] - sg * len[j];
            for (int64_t i = p + 1; i < j; i++) a[i] = p < 0 ? a[j] : a[p] + (a[j] - a[p]) * (double)(i - p) / (double)(j - p);
            p = j;
        } else if (j == n - 1) for (int64_t i = p + 1; i < n; i++) a[i] = a[p];
        for (int g = 0; g < 2; g++) {   /* a wide window twice: no corners left */
            const int64_t R = 150;
            double q = 0;
            for (int64_t j = 0, lo = 0, hi = 0; j < n; j++) {
                while (hi < n && hi <= j + R) q += a[hi++];
                while (lo < j - R) q -= a[lo++];
                b[j] = q / (double)(hi - lo);
            }
            memcpy(g ? c : a, b, 8 * (size_t)n);
        }
        double w = c[0] + sg * len[0];
        for (int64_t j = 0; j < n; j++) {
            const double v = c[j] + sg * len[j];
            if (j) w = sg > 0 ? dmax(v, w + 0.3 * (len[j] - len[j - 1])) : dmin(v, w - 0.3 * (len[j] - len[j - 1]));
            B->nd[who[j]].u = (float)w;
        }
    }
    free(next), free(at0), free(len), free(who);
}
typedef struct { int64_t from; int dir; } way;
static void *carry(void *p_)
{
    const way *p = p_;
    const int64_t N = O.n;
    int32_t *at = xm(4 * (size_t)(N * N)), *nx = nullptr;
    int8_t *tk_ = nullptr;
    int64_t cap = 0, fresh = 0, all = 0;
    for (int64_t i = 0; i < N * N; i++) at[i] = -1;
    for (int64_t z = p->from; z + p->dir >= 0 && z + p->dir < O.nz; z += p->dir) {
        const kept *A = &KT[z], *B = &KT[z + p->dir];
        int64_t na = 0, nb = 0;
        for (int i = 0; i < A->nl; i++) na += A->ln[i].n;
        for (int i = 0; i < B->nl; i++) nb += B->ln[i].n;
        if (na > cap) cap = na + na / 4, free(nx), free(tk_), nx = xm(4 * (size_t)cap), tk_ = xm((size_t)cap);
        for (int64_t i = 0, e = 0; e < A->nl; e++) for (int j = 0; j < A->ln[e].n; j++, i++) {
            const int64_t c = (int64_t)A->nd[i].y * N + (int64_t)A->nd[i].x;
            nx[i] = at[c], at[c] = (int32_t)i, tk_[i] = (int8_t)A->ln[e].k;
        }
        double *raw = xm(8 * (size_t)(nb + 1));
        for (int64_t i = 0, e = 0; e < B->nl; e++) {
            const int k = B->ln[e].k;
            for (int j = 0; j < B->ln[e].n; j++, i++) {
                const double y = (double)B->nd[i].y, x = (double)B->nd[i].x;
                const int cut_ = fabs(y - (double)N / 2) < 9 && x < (double)N / 2;
                double best = 1e30;
                int32_t bn = -1;
                for (int R = 1; R <= 4 && bn < 0; R += 3) for (int64_t yy = (int64_t)y - R; yy <= (int64_t)y + R; yy++) for (int64_t xx = (int64_t)x - R; xx <= (int64_t)x + R; xx++) {
                    if (yy < 0 || xx < 0 || yy >= N || xx >= N) continue;
                    for (int32_t c = at[yy * N + xx]; c >= 0; c = nx[c]) {
                        if (tk_[c] != k && !(cut_ && tk_[c] == (yy < N / 2 ? k + 1 : k - 1) && (y < (double)N / 2) != (yy < N / 2))) continue;
                        const double d = ((double)A->nd[c].y - y) * ((double)A->nd[c].y - y) + ((double)A->nd[c].x - x) * ((double)A->nd[c].x - x);
                        if (d < best) best = d, bn = c;
                    }
                }
                raw[i] = NAN, all++;
                if (bn < 0) { fresh++; continue; }
                /* the foot on the line there, between that node and the ones beside it */
                raw[i] = (double)A->nd[bn].u;
                double bd = best;
                for (int s_ = -1; s_ <= 1; s_ += 2) {
                    const int64_t c = bn + s_;
                    if (c < 0 || c >= na || tk_[c] != tk_[bn]) continue;
                    const double ay = (double)A->nd[bn].y, ax = (double)A->nd[bn].x, vy = (double)A->nd[c].y - ay, vx = (double)A->nd[c].x - ax, l2 = vy * vy + vx * vx;
                    if (l2 > 4 || l2 < 1e-6) continue;   /* (another line's end) */
                    const double t = dmin(1, dmax(0, ((y - ay) * vy + (x - ax) * vx) / l2)), dy = ay + t * vy - y, dx = ax + t * vx - x;
                    if (dy * dy + dx * dx < bd - 1e-9) bd = dy * dy + dx * dx, raw[i] = (double)A->nd[bn].u + t * ((double)A->nd[c].u - A->nd[bn].u);
                }
            }
        }
        settle(B, raw), free(raw);
        for (int64_t i = 0; i < na; i++) at[(int64_t)A->nd[i].y * N + (int64_t)A->nd[i].x] = -1;
    }
    free(at), free(nx), free(tk_);
    __atomic_fetch_add(&FRESH, fresh, __ATOMIC_RELAXED), __atomic_fetch_add(&FRN, all, __ATOMIC_RELAXED);
    return nullptr;
}
static void carryall(double *utot)
{
    float **own = xm(sizeof(float *) * (size_t)O.nz);   /* the true lengths, to compare with */
    for (int64_t z = 0; z < O.nz; z += 4) {
        size_t n = 0;
        for (int i = 0; i < KT[z].nl; i++) n += (size_t)KT[z].ln[i].n;
        own[z] = xm(4 * n + 4);
        for (size_t i = 0; i < n; i++) own[z][i] = KT[z].nd[i].u;
    }
    const int64_t m = O.nz / 2;
    double u = 0;
    for (int k = G.kmin; k <= G.kmax; k++) {
        double f0 = 0, r0 = -1;   /* the angle and radius reached so far */
        G.u0[k + K0] = u;
        for (;;) {   /* the next piece round */
            int64_t bi = -1;
            int be = -1;
            double bf = 1e9;
            for (int64_t i = 0, e = 0; e < KT[m].nl; i += KT[m].ln[e++].n) {
                if (KT[m].ln[e].k != k || KT[m].ln[e].at < -1) continue;
                const knode *q = KT[m].nd + i, *z_ = q + KT[m].ln[e].n - 1;
                const double fa = ang((double)q->y, (double)q->x) + PI, fb = ang((double)z_->y, (double)z_->x) + PI, f = KT[m].ln[e].part == 0 ? 0 : dmin(fa, fb);
                if (f < bf) bf = f, bi = i, be = (int)e;
            }
            if (be < 0) break;
            line *l = &KT[m].ln[be];
            knode *q = KT[m].nd + bi, *z_ = q + l->n - 1;
            const double fa = ang((double)q->y, (double)q->x) + PI, fb = ang((double)z_->y, (double)z_->x) + PI, ra = hypot((double)q->y - (double)O.n / 2, (double)q->x - (double)O.n / 2), rb = hypot((double)z_->y - (double)O.n / 2, (double)z_->x - (double)O.n / 2);
            const int turned = l->part != 0 && fb < fa;   /* walked backwards */
            const double r1 = turned ? rb : ra, L = (double)z_->u;
            u += dmax(0, bf - f0) * (r0 > 0 ? (r0 + r1) / 2 : r1);
            for (int j = 0; j < l->n; j++) q[j].u = (float)(turned ? u + L - q[j].u : u + q[j].u);
            u += L, f0 = l->part == 0 ? 2 * PI : dmax(f0, dmax(fa, fb)), r0 = turned ? ra : rb, l->at = -2 - l->at;   /* (done) */
        }
        u += dmax(0, 2 * PI - f0) * (r0 > 0 ? r0 : (double)O.outer);
        G.u0[k + K0 + 1] = u;
    }
    for (int e = 0; e < KT[m].nl; e++) if (KT[m].ln[e].at < -1) KT[m].ln[e].at = -2 - KT[m].ln[e].at;
    *utot = u;
    way w[2] = {{m, 1}, {m, -1}};
    pthread_t t;
    pthread_create(&t, nullptr, carry, &w[0]), carry(&w[1]), pthread_join(t, nullptr);
    for (int a = 0; a < 3; a++) {
        const int st = 30 << 2 * a;
        int64_t h[1001] = {0}, n = 0, c = 0;
        for (int64_t z = 0; z < O.nz; z += 4) for (int64_t i = 0, e = 0; e < KT[z].nl; i += KT[z].ln[e++].n) for (int j = 0; j + st < KT[z].ln[e].n; j += st) {
            const double d = fabs(fabs((double)KT[z].nd[i + j + st].u - KT[z].nd[i + j].u) / dmax(1, (double)own[z][i + j + st] - own[z][i + j]) - 1);
            h[(int)dmin(1000, d * 1000)]++, n++;
        }
        for (int v = 0, p = 0; v <= 1000 && p < 3; v++) for (c += h[v]; p < 3 && (double)c >= (double[]){0.5, 0.9, 0.99}[p] * (double)n; p++) STP[a][p] = v / 10.0;
    }
    for (int64_t z = 0; z < O.nz; z += 4) free(own[z]);
    free(own), CARRY = 1;
}

/* ---- the run over slices ---- */
static void gauss(float *a, float *t, int64_t w, int64_t h, double sg)   /* a slice h by w, edges wrap (air there) */
{
    float k[15];
    double sum = 0;
    const int R = (int)dmin(7, ceil(3 * sg));
    for (int i = -R; i <= R; i++) k[i + R] = (float)exp(-i * i / (2 * sg * sg)), sum += k[i + R];
    const float su = (float)sum;
    for (int p = 0; p < 2; p++) {
        const int64_t st = p ? w : 1, m = w * h, in0 = R * st < m ? R * st : m, in1 = m - in0 > in0 ? m - in0 : in0;
        for (int64_t i = 0; i < m; i++) {
            if (i == in0) {
#ifdef __AVX2__
                const __m256 dv = _mm256_set1_ps(su);
                for (; i + 8 <= in1; i += 8) {
                    __m256 q = _mm256_setzero_ps();
                    for (int j = -R; j <= R; j++) q = _mm256_add_ps(q, _mm256_mul_ps(_mm256_set1_ps(k[j + R]), _mm256_loadu_ps(a + i + j * st)));
                    _mm256_storeu_ps(t + i, _mm256_div_ps(q, dv));
                }
#endif
                for (; i < in1; i++) { float q = 0; for (int j = -R; j <= R; j++) q += k[j + R] * a[i + j * st]; t[i] = q / su; }
                if (i >= m) break;
            }
            float q = 0;
            for (int j = -R; j <= R; j++) { const int64_t e = i + j * st; q += k[j + R] * a[e < 0 ? e + m : e >= m ? e - m : e]; }
            t[i] = q / su;
        }
        memcpy(a, t, 4 * (size_t)m);
    }
}
static void put(FILE *f, int64_t off, const void *p, size_t n)   /* (nothing goes through f itself: any thread, any place) */
{
    for (size_t at = 0; at < n;) {
        const ssize_t w = pwrite(fileno(f), (const char *)p + at, n - at, off + (int64_t)at);
        if (w <= 0) fprintf(stderr, "synscroll: cannot write\n"), exit(1);
        at += (size_t)w;
    }
}
/* what is left between two layers that have come apart: threads and crumbs, denser where the opening is small */
static double sponge(double n45, double n46) { return dmin(1, dmax(0, 0.7 * n45 + 0.45 * n46 - (O.strands > 0 ? 0.75 : 0.35))); }
/* a sheet is dense at its two faces and full of holes inside */
static double porousn(double n48, double w) { const double in = dmax(0, 1 - 4.8 * w * w); return 1.12 - in * (0.28 * O.pores / 0.3 + O.pores * n48); }
static double porous(double z, double y, double x, double w) { const double q[3] = {z / 3, y / 2, x / 2}; return porousn(noise(O.seed + 48, q, 3), w); }
/* ---- --fine Z,Y,X,S: the same sheets once more at quarter voxels (2.4 um) in one box of S coarse voxels, now made of laminae and fibres ----
   The turn, the thickness and the layers' parting come straight from spotat() at the fine places; u and v are carried from the coarse
   voxels of the same turn along the sheet. A sheet is a stack of laminae of about 6.5 fine voxels, the recto half's fibres along the
   wrap, the verso half's upwards; a lamina is a row of fibres 7.5 apart that wander, end and start again; one in 11 is a thick bundle.
   OUT/fine/: ct.u8 (4 S)^3, ct96.u8 S^3 (its 4^3 means), fib.i32 (a fibre's id, 0 none), hv.u8 (1 along the wrap, 2 up, 0 none),
   dir.i8 3 x (4 S)^3 (z y x, 127 = 1), turn.i16 (-1 off papyrus). --damage is in it as in the coarse block */
enum { FM = 4 };   /* the coarse margin kept round the box */
static struct { int64_t o[3], s, m; float *u, *v; int32_t *k; uint8_t *f; FILE *o_[7]; double *sum; } FN;
static double ff(double z, double y, double x, spot *o, int *ok)   /* W at a fine place */
{
    double d;
    if (O.shape == 3) d = distv(z, y, x);
    else {
        const double p[3] = {dmin((double)DZ - 1.001, z / ZS), y / GS, x / GS};
        const int64_t a = (int64_t)p[0], b = (int64_t)p[1], c = (int64_t)p[2];
        d = 0;
        for (int i = 0; i < 8; i++) d += (i & 4 ? p[0] - (double)a : 1 - p[0] + (double)a) * (i & 2 ? p[1] - (double)b : 1 - p[1] + (double)b) * (i & 1 ? p[2] - (double)c : 1 - p[2] + (double)c) * DS[((a + (i >> 2)) * DG + b + (i >> 1 & 1)) * DG + c + (i & 1)];
    }
    *ok = spotat(z, y, x, d + rough(z, y, x), o);
    return o->W;
}
static double flake(double z, double y, double x), grain(double z, double y, double x);
static void finework(int64_t zf)
{
    const int64_t S = FN.s, F = 4 * S, M = FN.m, F2 = F * F;
    const double z = (double)FN.o[0] + ((double)zf + 0.5) / 4 - 0.5;
    float *cf = calloc((size_t)F2, 4), *tmp = xm(4 * (size_t)F2), *wide = xm(4 * (size_t)F2);
    int32_t *id = calloc((size_t)F2, 4);
    uint8_t *hv = calloc((size_t)F2, 1), *ct = xm((size_t)F2);
    int8_t *dr = calloc((size_t)F2 * 3, 1);
    int16_t *tn = xm(2 * (size_t)F2);
    float *W = xm(4 * (size_t)F2);
    spot *sp = xm(sizeof *sp * (size_t)F2);
    uint8_t *okv = xm((size_t)F2);
    for (int64_t j = 0; j < F2; j++) { int ok; W[j] = (float)ff(z, (double)FN.o[1] + ((double)(j / F) + 0.5) / 4 - 0.5, (double)FN.o[2] + ((double)(j % F) + 0.5) / 4 - 0.5, &sp[j], &ok); okv[j] = (uint8_t)ok; if (!ok) W[j] = NAN; tn[j] = -1; }
    for (int64_t yf = 1; yf < F - 1; yf++)
        for (int64_t xf = 1; xf < F - 1; xf++) {
            const int64_t j = yf * F + xf;
            const spot *p = &sp[j];
            if (!okv[j] || p->k < G.kmin || p->k > G.kmax) continue;
            const double y = (double)FN.o[1] + ((double)yf + 0.5) / 4 - 0.5, x = (double)FN.o[2] + ((double)xf + 0.5) / 4 - 0.5;
            if (fabs(p->w) > 0.5 || p->dg & DG_CRACK) {   /* the free room: loose flakes */
                if (O.dm > 0) cf[j] = (float)(0.95 * flake(z, y, x));
                continue;
            }
            double n[3] = {0, ((double)W[j + F] - W[j - F]) * 2, ((double)W[j + 1] - W[j - 1]) * 2};
            if (!(n[1] == n[1] && n[2] == n[2])) continue;
            if (fabs(n[1]) > 1.2) n[1] -= rint(n[1] / 2) * 2;   /* (across the cut) */
            spot q0, q1;
            int a, b;
            ff(z + 0.5, y, x, &q1, &a), ff(z - 0.5, y, x, &q0, &b);
            if (a && b) n[0] = q1.W - q0.W;
            const double l = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) + 1e-9, h = hypot(n[1], n[2]) + 1e-9;
            const double t[3] = {0, n[2] / h, -n[1] / h};   /* u grows with the angle: (y, x) turned a quarter */
            for (int i = 0; i < 3; i++) n[i] /= l;
            /* u and v from the coarse voxels of this turn round about, each carried here along the sheet */
            double u = 0, v = 0, ws = 0;
            int gone = 0, seen = 0;
            const int64_t cz = llround(z) - FN.o[0] + FM, cy = llround(y) - FN.o[1] + FM, cx = llround(x) - FN.o[2] + FM;
            const double up[3] = {1 - n[0] * n[0], -n[0] * n[1], -n[0] * n[2]}, ul = sqrt(up[0]) + 1e-9;
            for (int R = 1; R <= 2 && ws <= 0; R++)
                for (int64_t e = -R; e <= R; e++) for (int64_t g = -R; g <= R; g++) for (int64_t c = -R; c <= R; c++) {
                    if (cz + e < 0 || cz + e >= M) continue;
                    const int64_t i = ((cz + e) * M + cy + g) * M + cx + c;
                    if (FN.k[i] != p->k || FN.u[i] < 0) continue;
                    const double dz = z - (double)(cz + e + FN.o[0] - FM), dy = y - (double)(cy + g + FN.o[1] - FM), dx = x - (double)(cx + c + FN.o[2] - FM);
                    const double w = exp(-(dz * dz + dy * dy + dx * dx) / 0.8);
                    u += w * ((double)FN.u[i] + dy * t[1] + dx * t[2]);
                    v += w * (O.shape == 3 ? (double)FN.v[i] + dy * up[1] / ul + dx * up[2] / ul + dz * up[0] / ul : (double)FN.v[i] + dz);
                    ws += w, seen++, gone += !(FN.f[i] & 1);
                }
            if (ws <= 0 || gone * 2 > seen) continue;
            u /= ws, v /= ws;
            /* the lamina */
            const double T = p->T * 4, s = (p->w + 0.5) * T;
            const int nl = (int)dmax(2, rint(T / 6.5)), half = nl / 2;
            const double ln[2] = {u / 60 + 7 * p->k, v / 60}, sw = dmin(T - 0.01, dmax(0, s + 1.5 * noise(O.seed + 91, ln, 2) * smooth01(dmin(s, T - s) / 4))), lh = T / nl;
            const int la = (int)(sw / lh), vert = la >= half;
            const double dep = sw - (la + 0.5) * lh;   /* from the lamina's middle */
            /* its fibres: c across them, a along, fine voxels */
            const uint64_t lh_ = cellh(O.seed + 92, p->k, la, 0, 0);
            const double c = (vert ? u : v) * 4 + 1000 * rnd(lh_, 0), al = (vert ? v : u) * 4;
            const double wv[2] = {al / 220, c / 70}, wv2[2] = {al / 60, c / 25}, off = 9 * noise(O.seed + 93 + (uint64_t)la, wv, 2) + 1.6 * noise(O.seed + 94, wv2, 2);
            const double pit = 7.5, cc = (c + off) / pit;
            double best = 1e9, br = 1;
            uint64_t bh = 0;
            for (int64_t e = (int64_t)floor(cc) - 1; e <= (int64_t)floor(cc) + 1; e++) {
                const uint64_t fh = cellh(O.seed + 95, p->k, la, e, 0);
                const double run = 700 + 1800 * rnd(fh, 0), ph = al / run + rnd(fh, 1), seg = floor(ph), in = (ph - seg) * run;   /* a fibre ends and another starts in its row */
                if (in < 14) continue;
                const uint64_t sh = cellh(O.seed + 96, p->k, la, e, (int64_t)seg);
                const double big = rnd(sh, 0) < 1.0 / 11 ? 1.9 : 0.6 + 0.75 * rnd(sh, 1), rr = 2.7 * big;
                const double dc = (cc - ((double)e + 0.5 + 0.8 * (rnd(fh, 2) - 0.5) + 0.35 * noise(O.seed + 90, (double[]){al / 90, (double)e * 3.7 + la}, 2))) * pit, dd = dep - 2.6 * (rnd(sh, 2) - 0.5), dist = sqrt(dc * dc + dd * dd * 0.8) / rr;
                if (dist < best) best = dist, br = big, bh = sh;
            }
            const double g[3] = {z / 1.6, y / 1.6, x / 1.6}, sq[2] = {u / 45 + 3 * p->k, v / 45};
            const double open = smooth01((noise(O.seed + 97, sq, 2) - 0.5) / 0.7);   /* swollen, spongy stretches: the ground between fibres gone */
            const double edge = dmin(1, dmin(s, T - s) + 0.5), gap = smooth01((lh / 2 - fabs(dep)) / 1.1), rim = dmin(1, dmax(0, 1.25 - best) * 3);
            double val = 0.86 * (1 - 0.75 * open) * (0.55 + 0.45 * gap) + 0.16 * noise(O.seed + 98, g, 3);
            val = dmax(val, 0) * (1 - rim) + rim * ((br > 1.5 ? 1.25 : 0.86 + 0.3 * rnd(bh, 3)) + 0.1 * noise(O.seed + 99, g, 3) - (br > 1.5 && best < 0.35 ? 0.5 : 0));   /* a bundle is hollow */
            if (O.dm > 0) val += 0.8 * grain(z, y, x);
            cf[j] = (float)((p->dg & DG_FUSED ? dmax(edge, 0.9) : edge) * val), tn[j] = (int16_t)(p->k - G.kmin), hv[j] = vert ? 2 : 1;
            if (best < 1.1 && bh) id[j] = (int32_t)(1 + (bh >> 20) % 0x7ffffffe);
            for (int i = 0; i < 3; i++) dr[i * F2 + j] = (int8_t)lrint(127 * (vert ? up[i] / ul : t[i]));
        }
    /* the scan: sharper than the coarse one, the same rim and halo at its own scale */
    gauss(cf, tmp, F, F, 1.25), memcpy(wide, cf, 4 * (size_t)F2), gauss(wide, tmp, F, F, 3.2);
    for (int64_t j = 0; j < F2; j++) {
        const double q[3] = {(double)zf / 3.4, (double)(j / F) / 3.4, (double)(j % F) / 3.4}, e[3] = {(double)zf / 18, (double)(j / F) / 14, (double)(j % F) / 14};
        ct[j] = (uint8_t)dmin(255, dmax(1, 37 + 98 * ((double)cf[j] + 0.55 * ((double)cf[j] - wide[j])) + O.noise * (0.75 * noise(O.seed + 63, q, 3) + 0.7 * noise(O.seed + 64, e, 3))));
    }
    put(FN.o_[0], zf * F2, ct, (size_t)F2), put(FN.o_[1], zf * F2 * 4, id, 4 * (size_t)F2), put(FN.o_[2], zf * F2, hv, (size_t)F2), put(FN.o_[3], zf * F2 * 2, tn, 2 * (size_t)F2);
    for (int i = 0; i < 3; i++) put(FN.o_[4], (i * F + zf) * F2, dr + i * F2, (size_t)F2);
    pthread_mutex_lock(&G.m);
    for (int64_t j = 0; j < F2; j++) FN.sum[(zf / 4 * S + j / F / 4) * S + j % F / 4] += ct[j];
    pthread_mutex_unlock(&G.m);
    free(cf), free(tmp), free(wide), free(id), free(hv), free(ct), free(dr), free(tn), free(W), free(sp), free(okv);
}
static int64_t PARTS[KN];   /* [KN]: nodes of a turn's lines that are not whole */
static int KW;   /* the outermost turn that is whole in half the slices */
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return x < y ? -1 : x > y; }
static float *LEN;   /* [nz][KN]: the length of every turn in every slice */
/* the fibres' own places: they wander some degrees along the sheet, each stretch its own way. Read by u and v alone, the level ones of every
   sheet lay at the same heights all through the scroll. fu is constant along an upright fibre, fv along a level one */
static void fibred(double u, double v, double *fu, double *fv)
{
    const double a[2] = {u / 260, v / 900}, b[2] = {u / 900 + 31, v / 260}, c[2] = {u / 70, v / 300}, d[2] = {u / 300 + 31, v / 70};
    *fv = v + 9 * noise(O.seed + 141, a, 2) + 1.2 * noise(O.seed + 142, c, 2), *fu = u + 9 * noise(O.seed + 143, b, 2) + 1.2 * noise(O.seed + 144, d, 2);
}
static double texture(double u, double v, double w, int64_t vox)
{
    /* two crossed layers of strips: along u on the recto half, along v on the verso half; a strip is made of long fibres */
    const double t = 0.5 + 0.5 * tanh(w * 9), a[2] = {v / O.fib, u / 90}, b[2] = {u / O.fib, v / 90}, c[2] = {v / 11, u / 700}, e[2] = {u / 11, v / 700};
    const double h = noise(O.seed + 41, a, 2) + 0.7 * noise(O.seed + 42, c, 2), g = noise(O.seed + 43, b, 2) + 0.7 * noise(O.seed + 44, e, 2);
    (void)vox;
    return (1 - t) * h + t * g;
}
/* fine layers inside the sheet, some two voxels thick and long along it, d voxels from its middle: lighter and darker, with thin dark partings */
static double weave(double u, double v)   /* the threads up the scroll, pressed through both layers: faint lines across the sheet in a slice */
{
    const double a[2] = {u / 3.2, v / 70}, b[2] = {u / 7.5, v / 160};
    return 0.75 * noise(O.seed + 121, a, 2) + 0.65 * noise(O.seed + 122, b, 2);
}
/* --pit: the hollow cells of the papyrus: dark pits a voxel or two across, longer along the sheet, inside a whole skin; some stretches are full
   of them, some nearly solid. 0: papyrus, 1: air. d: voxels from the sheet's middle, e: from its nearer face. The label stays papyrus */
static double pits(double u, double v, double d, double e)
{
    const double q[2] = {u / 70, v / 110}, L = O.pitlen > 0 ? O.pitlen : 1, p[3] = {u / 2.2 / L, v / 2.8 / L, d / 1.5 / L}, f[3] = {u / 4.6 / L, v / 6 / L, d / 1.9 / L + 50};
    const double much = smooth01(0.5 + 0.8 * noise(O.seed + 131, q, 2)), n = 0.75 * noise(O.seed + 132, p, 3) + 0.65 * noise(O.seed + 133, f, 3);
    return smooth01((n - 1.7 + 1.9 * O.pit * much) / 0.7) * (0.25 + 0.7 * smooth01((e - 0.3) / 0.8)) * dmin(1, 0.4 + much) * (O.pitdark > 0 ? O.pitdark : 1);
}
/* small bright grains, --grains of them in a million voxels; most of a voxel or two, a few of some 5 across. In the papyrus and on it */
static double speck(double z, double y, double x)
{
    enum { S = 9 };
    const double p[3] = {z, y, x};
    double s = 0;
    for (int c = 0; c < 8; c++) {
        int64_t g[3];
        for (int i = 0; i < 3; i++) g[i] = (int64_t)floor(p[i] / S - 0.5) + (c >> (2 - i) & 1);
        const uint64_t h = cellh(O.seed + 123, g[0], g[1], g[2], 0);
        if (rnd(h, 0) > O.grains * 1e-6 * S * S * S) continue;
        double r = 0;
        for (int i = 0; i < 3; i++) { const double e = p[i] - ((double)g[i] + 0.25 + 0.5 * rnd(h, 1 + i)) * S; r += e * e; }
        const double big = rnd(h, 4), gs = O.grainsize > 0 ? O.grainsize : 1, R = gs * (0.55 + 2 * big * big * big * big);
        s += (2 + 2 * rnd(h, 5)) / gs * exp(-r / (R * R));
    }
    return s > 0.05 ? s : 0;
}
static double laminae(double u, double v, double d)
{
    const double q[3] = {d / 1.7 + 0.8 * noise(O.seed + 71, (double[]){u / 60, v / 60}, 2), u / 38, v / 38}, n = noise(O.seed + 70, q, 3);
    return n < -0.9 ? n - 0.6 * (-0.9 - n) : n;
}
/* the vertical fold's own length and height. In the section at each of NTH angles every turn's line is followed from the bottom of the
   block to its top: v is its length so far. u is measured round the scroll on the mean of the line's radius at the bottom and the top,
   where the fold does not reach. So v is exact in each section, u away from the fold; in the fold the sheet is stretched (reported) */
typedef struct { float r, z, v; int32_t k; float h; } vnode;
typedef struct { vnode *nd; int32_t nn, *E, first[KN]; float len[KN], rm[KN]; } vsec;
static vsec *VS;
static double *VU;   /* [KN][NTH + 1]: u at the sections; NTH: the turn's end */
static void section(int64_t i)
{
    const double a = ((double)i + 0.5) / NTH * 2 * PI - PI, c = (double)O.n / 2, sa = sin(a), ca = cos(a);
    const int64_t R = O.n / 2, Z = O.nz;
    float *W = xm(4 * (size_t)(R * Z)), *ro = xm(4 * (size_t)((R / 4 + 2) * (Z / 4 + 2)));
    for (int64_t z = 0; z < Z / 4 + 2; z++) for (int64_t q = 0; q < R / 4 + 2; q++) ro[z * (R / 4 + 2) + q] = (float)rough((double)z * 4, c + (double)q * 4 * sa, c + (double)q * 4 * ca);
    for (int64_t z = 0; z < Z; z++)
        for (int64_t q = 0; q < R; q++) {
            W[z * R + q] = NAN;
            if (q < 22 || (double)q > O.outer + 60) continue;
            const double y = c + (double)q * sa, x = c + (double)q * ca, fz = (double)(z % 4) / 4, fq = (double)(q % 4) / 4;
            const float *p = ro + z / 4 * (R / 4 + 2) + q / 4;
            spot o;
            if (spotat((double)z, y, x, distv((double)z, y, x) + (1 - fz) * ((1 - fq) * p[0] + fq * p[1]) + fz * ((1 - fq) * p[R / 4 + 2] + fq * p[R / 4 + 3]), &o)) W[z * R + q] = (float)o.W;
        }
    vsec *s = &VS[i];
    int32_t cap = (int32_t)(R * Z / 6);
    s->E = xm(4 * (size_t)(2 * R * Z)), memset(s->E, -1, 4 * (size_t)(2 * R * Z)), s->nd = xm(sizeof(vnode) * (size_t)cap), s->nn = 0;
    int32_t (*lk)[2] = xm(8 * (size_t)cap);
    for (int64_t z = 0; z + 1 < Z; z++)
        for (int64_t x = 0; x + 1 < R; x++) {
            const int64_t j = z * R + x, q[4] = {j, j + 1, j + R + 1, j + R};
            const float A = W[q[0]], B = W[q[1]], C = W[q[2]], D = W[q[3]];
            if (!(A == A && B == B && C == C && D == D)) continue;
            const float lo = fminf(fminf(A, B), fminf(C, D)), hi = fmaxf(fmaxf(A, B), fmaxf(C, D));
            for (int kk = (int)ceilf(lo); (float)kk <= hi && kk < ceilf(lo) + 2; kk++) {
                int32_t e[4];
                int m = 0;
                const int64_t ed[4] = {2 * q[0], 2 * q[1] + 1, 2 * q[3], 2 * q[0] + 1};
                static const int p0[4] = {0, 1, 3, 0}, p1[4] = {1, 2, 2, 3};
                for (int g = 0; g < 4; g++) {
                    const int64_t u = q[p0[g]], w = q[p1[g]];
                    if ((W[u] < (float)kk) == (W[w] < (float)kk)) continue;
                    if (s->E[ed[g]] < 0) {
                        if (s->nn == cap) s->nd = realloc(s->nd, sizeof(vnode) * (size_t)(cap *= 2)), lk = realloc(lk, 8 * (size_t)cap);
                        const double t = (kk - (double)W[u]) / ((double)W[w] - W[u]);
                        s->nd[s->nn] = (vnode){(float)((double)(u % R) + t * (double)(w % R - u % R)), (float)((double)(u / R) + t * (double)(w / R - u / R)), -1, kk, 1e6f};
                        lk[s->nn][0] = lk[s->nn][1] = -1, s->E[ed[g]] = s->nn++;
                    }
                    e[m++] = s->nd[s->E[ed[g]]].k == kk ? s->E[ed[g]] : -1;
                }
                for (int g = 0; g + 1 < m; g += 2)
                    if (e[g] >= 0 && e[g + 1] >= 0)
                        for (int b = 0; b < 2; b++) { int32_t *l = lk[e[g + b]]; if (l[0] < 0) l[0] = e[g + 1 - b]; else if (l[1] < 0) l[1] = e[g + 1 - b]; }
            }
        }
    for (int k = 0; k < KN; k++) s->first[k] = -1, s->len[k] = 0;
    int32_t *nx = xm(4 * (size_t)(s->nn + 1));
    for (int64_t x = 0; x < R; x++) {
        const int32_t e = s->E[2 * x];
        if (e < 0 || s->nd[e].k + K0 < 0 || s->nd[e].k + K0 >= KN) continue;
        int32_t p = -1, n = e;
        double L = 0;
        for (;;) {
            s->nd[n].v = (float)L;
            const int32_t t = lk[n][0] == p ? lk[n][1] : lk[n][0];
            nx[n] = -1;
            if (t < 0 || s->nd[t].v >= 0) break;
            nx[n] = t, L += hypot((double)s->nd[t].r - s->nd[n].r, (double)s->nd[t].z - s->nd[n].z), p = n, n = t;
        }
        const int k = s->nd[e].k + K0;
        if (s->nd[n].z < (float)(Z - 1) - 0.01f || s->first[k] >= 0) { for (int32_t q = e; q >= 0; q = nx[q]) s->nd[q].v = -1; continue; }
        s->first[k] = e, s->len[k] = (float)L, s->rm[k] = (s->nd[e].r + s->nd[n].r) / 2;
        double hv[32];
        int nh = 0, st = 1;
        for (int32_t q = e, l = e; q >= 0; q = nx[q])
            while (s->nd[q].v - s->nd[l].v > 12) {
                if (((double)s->nd[q].z - s->nd[l].z) * st < -4) { if (nh < 32) hv[nh++] = s->nd[l].v; st = -st; }
                l = nx[l];
            }
        for (int32_t q = e; q >= 0; q = nx[q]) for (int b = 0; b < nh; b++) s->nd[q].h = fminf(s->nd[q].h, (float)fabs((double)s->nd[q].v - hv[b]));
    }
    free(W), free(ro), free(lk), free(nx);
}
/* u, v and the distance to a hinge at a point of turn k whose foot on the sheet's middle is (z, y, x); 0: no whole sheet there */
static _Atomic int64_t LC[4];   /* why a voxel became air: the ridge between two sheets, a closed loop, no line near */
static int uvat(int k, double z, double y, double x, float *u, float *v, float *h, int *skew)
{
    const double c = (double)O.n / 2, r = hypot(y - c, x - c), f = (ang(y, x) + PI) / 2 / PI * NTH - 0.5;
    const int64_t i0 = (int64_t)floor(f), R = O.n / 2;
    const double t = f - (double)i0;
    double vv[2], uu[2], hh = 1e6;
    int got[2] = {1, 1}, nl_ = 0, nn_ = 0;
    *skew = 0;
    for (int b = 0; b < 2; b++) {
        int64_t i = i0 + b;
        int kk = k;
        double add = 0;
        if (i < 0) i += NTH, kk--; else if (i >= NTH) i -= NTH, kk++;
        if (kk < G.kmin || kk > G.kmax || VS[i].first[kk + K0] < 0) { if (b) { vv[1] = vv[0], uu[1] = VU[(k + K0) * (NTH + 1) + NTH]; break; } vv[0] = -1, uu[0] = VU[(k + K0) * (NTH + 1)] - 0; continue; }
        const vsec *s = &VS[i];
        double best = 1e30;
        int32_t bn = -1;
        int loop = 0;
        for (int q = 3; q <= 15 && bn < 0; q += 6)
            for (int64_t zz = llround(z) - q; zz <= llround(z) + q; zz++)
                for (int64_t xx = llround(r) - q; xx <= llround(r) + q; xx++) {
                    if (zz < 0 || xx < 0 || zz >= O.nz || xx >= R) continue;
                    for (int g = 0; g < 2; g++) {
                        const int32_t e = s->E[2 * (zz * R + xx) + g];
                        if (e < 0 || s->nd[e].k != kk) continue;
                        if (s->nd[e].v < 0) { loop = 1; continue; }
                        const double d = ((double)s->nd[e].z - z) * ((double)s->nd[e].z - z) + ((double)s->nd[e].r - r) * ((double)s->nd[e].r - r);
                        if (d < best) best = d, bn = e;
                    }
                }
        if (bn < 0) { if (b || t > 0.5) nl_ += loop, nn_ += !loop; got[b] = 0, vv[b] = 0, uu[b] = VU[(kk + K0) * (NTH + 1) + i]; continue; }
        vv[b] = s->nd[bn].v, uu[b] = VU[(kk + K0) * (NTH + 1) + i] + add, hh = dmin(hh, s->nd[bn].h);
        if (b && vv[0] < 0) vv[0] = vv[1];
    }
    if (!got[0] && !got[1]) { LC[nl_ ? 1 : 2]++; return 0; }
    /* the fold's height changes faster round the scroll than a sheet can follow: the nearer section's v, and the place is marked */
    const double dv = fabs(vv[0] - vv[1]);
    if (!got[0] || !got[1]) { const int b = got[1]; vv[!b] = vv[b], *skew = 1; }
    else if (dv > 0.4 * r * 2 * PI / NTH) { *skew = hh < O.limb + 60; if (*skew && dv > 12) vv[0] = vv[1] = vv[t > 0.5]; }
    const double sq = VS[(i0 + NTH) % NTH].rm[k + K0] / dmax(r, 1);   /* a fold reaching far in or out: the sheet squeezed or pulled round the scroll */
    if (sq > 1.7 || sq < 0.6) *skew = 1;
    *u = (float)((1 - t) * uu[0] + t * uu[1]), *v = (float)((1 - t) * vv[0] + t * vv[1]), *h = (float)hh;
    return 1;
}
/* thin plates, bent a little, 16 to 50 across, 3 to 6 thick, any way up, one in some cells of 40 */
static double flake(double z, double y, double x)
{
    const double p[3] = {z, y, x};
    double best = 0;
    for (int c = 0; c < 8; c++) {
        int64_t g[3];
        for (int i = 0; i < 3; i++) g[i] = (int64_t)floor(p[i] / 40 - 0.5) + (c >> (2 - i) & 1);
        const uint64_t h = cellh(O.seed + 81, g[0], g[1], g[2], 0);
        if (rnd(h, 0) > 0.55 * O.dloose) continue;
        double e[3], n[3], l = 0, dn = 0, r = 0;
        for (int i = 0; i < 3; i++) e[i] = p[i] - ((double)g[i] + 0.25 + 0.5 * rnd(h, 1 + i)) * 40, n[i] = rnd(h, 4 + i) - 0.5, l += n[i] * n[i];
        l = sqrt(l) + 1e-9;
        for (int i = 0; i < 3; i++) dn += e[i] * n[i] / l, r += e[i] * e[i];
        r = sqrt(dmax(0, r - dn * dn));
        const double R = 8 + 17 * rnd(h, 7), t = 1.5 + 1.5 * rnd(h, 8), dd = dn - 0.012 * (rnd(h, 9) - 0.5) * r * r;
        const double q[3] = {z / 6, y / 6, x / 6}, a = dmin(dmin(1, t + 0.5 - fabs(dd)), dmin(1, R * (1 + 0.25 * noise(O.seed + 82, q, 3)) - r));
        if (a > best) best = a;
    }
    return best > 0 ? best * porous(z, y, x, 0.3) : 0;
}
static double grain(double z, double y, double x)
{
    const double p[3] = {z, y, x};
    double s = 0;
    for (int c = 0; c < 8; c++) {
        int64_t g[3];
        for (int i = 0; i < 3; i++) g[i] = (int64_t)floor(p[i] / 13 - 0.5) + (c >> (2 - i) & 1);
        const uint64_t h = cellh(O.seed + 85, g[0], g[1], g[2], 0);
        if (rnd(h, 0) > 0.07 * O.dloose) continue;
        double r = 0;
        for (int i = 0; i < 3; i++) { const double e = p[i] - ((double)g[i] + 0.25 + 0.5 * rnd(h, 1 + i)) * 13; r += e * e; }
        s += (0.6 + 1.6 * rnd(h, 4)) * exp(-r / (0.6 + 1.6 * rnd(h, 5)));
    }
    return s > 0.05 ? s : 0;
}
/* a thread's own arrays, kept from slice to slice */
typedef struct { slice s; trace t; float *vf, *cf, *R, *bl, *wide, *tmp; uint8_t *ct; rows r[10]; } scratch;
static scratch *scratch_new(void)
{
    const size_t N2 = (size_t)(O.n * O.n), RN = (size_t)(O.n / 4 + 2);
    scratch *q = calloc(1, sizeof *q);
    if (!q) fprintf(stderr, "synscroll: no memory\n"), exit(1);
    q->s = (slice){xm(4 * N2), xm(4 * N2), xm(4 * N2), xm(4 * N2), xm(4 * N2), xm(N2), xm(4 * N2), xm(4 * N2), xm(4 * N2), nullptr, nullptr, nullptr};
    if (O.dm > 0) q->s.dg = xm(N2);
    if (O.ply > 0) q->s.cv = xm(4 * (size_t)N2);
    if (O.shape == 3) q->s.gz = xm(4 * N2), q->s.sp = xm(4 * N2), q->vf = xm(4 * N2);
    else q->t.E = xm(8 * N2), memset(q->t.E, -1, 8 * N2), q->t.cap = 1 << 18, q->t.nd = xm(sizeof(node) * (size_t)q->t.cap), q->t.ln = xm(sizeof(line) * MAXLN);
    q->cf = xm(4 * N2), q->R = xm(4 * RN * RN), q->bl = xm(4 * N2), q->wide = xm(4 * N2), q->tmp = xm(4 * N2), q->ct = xm(N2);
    return q;
}
static void scratch_free(scratch *q)
{
    if (!q) return;
    slice *s = &q->s;
    free(s->W), free(s->w), free(s->u), free(s->h), free(s->k), free(s->f), free(s->T), free(s->o), free(s->q), free(s->gz), free(s->sp), free(s->dg), free(s->cv);
    free(q->t.nd), free(q->t.E), free(q->t.ln), free(q->vf), free(q->cf), free(q->R), free(q->bl), free(q->wide), free(q->tmp), free(q->ct);
    for (int i = 0; i < 10; i++) free(q->r[i].T);
    free(q);
}
/* the parts of slice z to work out: all of it, or (--whole 0) round each box: V, the voxels the box and its blur need; F, those they look at */
static int parts(int64_t z, rect *V, rect *F, rect *C)
{
    const int64_t N = O.n;
    const rect all = {0, N, 0, N};
    if (!G.part) return V[0] = F[0] = C[0] = all, 1;
    /* a voxel's foot is up to half a sheet and its opening off, and the neighbour is looked for as far again */
    const int64_t far = (int64_t)ceil(2 * ((O.thick + 4.4) * (O.lumps > 0 ? 1.7 : 1) * (O.turnvar > 0 ? 1.6 : 1) / 2 + 7 + 1)) + 6, bl = 10;
    int n = 0;
    for (int b = 0; b < NBX; b++) {
        if (z < BX[b].o[0] || z >= BX[b].o[0] + BX[b].s) continue;
        const int64_t y0 = BX[b].o[1], x0 = BX[b].o[2], S = BX[b].s;
        if (y0 < bl + 2 || x0 < bl + 2 || y0 + S + bl + 2 > N || x0 + S + bl + 2 > N) return V[0] = F[0] = C[0] = all, 1;   /* at the edge the blur wraps: the whole slice, as ever */
        C[n] = (rect){y0, y0 + S, x0, x0 + S}, V[n] = (rect){y0 - bl, y0 + S + bl, x0 - bl, x0 + S + bl};
        F[n] = (rect){V[n].y0 > far ? V[n].y0 - far : 0, V[n].y1 + far < N ? V[n].y1 + far : N, V[n].x0 > far ? (V[n].x0 - far) / 8 * 8 : 0, V[n].x1 + far < N ? (V[n].x1 + far + 7) / 8 * 8 : N};
        if (F[n].x1 > N) F[n].x1 = N;
        n++;
    }
    return n;
}
static uint16_t *RAW;   /* [nz n n] how much papyrus a voxel holds, before the scan's blur; 16384: all */
/* No label on ground that is not of the one sheet: in a section every turn joins the next over the turn line, so all the turns are one piece, but for arcs that the scroll's outside cuts off.
   A piece apart from it and clear of the outside is a loop closed on itself (a fold's tongue pinched off at its neck, a crumpled place), which no sheet can make. */
static int32_t root_(int32_t *p, int32_t i) { while (p[i] != i) p[i] = p[p[i]], i = p[i]; return i; }
static void join_(int32_t *p, int32_t a, int32_t b) { a = root_(p, a), b = root_(p, b); if (a < b) p[b] = a; else p[a] = b; }
static void loops_off(slice *s, int64_t N, int32_t least, uint8_t bit)   /* least: pieces of fewer voxels are let be */
{
    int32_t *p = xm(4 * (size_t)(N * N)), *c = xm(4 * (size_t)(N * N));
    uint8_t *rim = xm((size_t)(N * N));
#define GROUND(i) (s->k[i] != INT32_MIN && s->k[i] >= G.kmin && s->k[i] <= G.kmax)
    for (int64_t i = 0; i < N * N; i++) p[i] = (int32_t)i, c[i] = 0, rim[i] = 0;
    for (int64_t y = 0; y < N; y++) for (int64_t x = 0; x < N; x++) {
        const int64_t i = y * N + x;
        if (!GROUND(i)) continue;
        const int over = y == N / 2 && x < N / 2;   /* just below the turn line: the same sheet is one number lower than above it */
        if (x > 0 && s->k[i - 1] == s->k[i]) join_(p, (int32_t)i, (int32_t)(i - 1));
        for (int64_t d = -1; d <= 1; d++) if (y > 0 && x + d >= 0 && x + d < N) { const int64_t j = i - N + d; if (GROUND(j) && s->k[j] - over == s->k[i]) join_(p, (int32_t)i, (int32_t)j); }
    }
    int32_t m = -1;
    for (int64_t i = 0; i < N * N; i++) if (GROUND(i)) {
        const int32_t r = root_(p, (int32_t)i);
        const int64_t y = i / N, x = i % N;
        const double dy = (double)y - (double)N / 2, dx = (double)x - (double)N / 2;
        c[r]++;
        if (y < 3 || x < 3 || y > N - 4 || x > N - 4 || ((!GROUND(i - 1) || !GROUND(i + 1) || !GROUND(i - N) || !GROUND(i + N)) && dy * dy + dx * dx > 0.2 * (double)(N * N))) rim[r] = 1;
        if (m < 0 || c[r] > c[m]) m = r;
    }
    for (int64_t i = 0; i < N * N; i++) if (GROUND(i)) { const int32_t r = root_(p, (int32_t)i); if (r != m && !rim[r] && c[r] >= least) s->dg[i] |= bit; }
#undef GROUND
    free(p), free(c), free(rim);
}
/* No label where a crumpled patch's sheets have buckled so far that they hang back over themselves: a line outward from the axis then meets a turn it has passed already.
   The turn there is true, but the order of turns outward, which a trainer may count on, is not kept. Lines from the axis, 0.77 voxels apart at the rim; W more than .3 below its highest so far.
   Just outside a patch too: what a sheet hangs over may lie past the patch's edge. */
static void hangs_off(slice *s, int64_t N)
{
    enum { NA = 8192 };
    const int64_t R = N / 2 + 2, c = N / 2;
    float *m = xm(4 * (size_t)(NA * R));
    for (int64_t a = 0; a < NA; a++) {
        const double t = ((double)a + 0.5) * 6.283185307179586 / NA, sy = sin(t), sx = cos(t);
        float top = -1e9f;
        for (int64_t q = 0; q < R; q++) {
            m[a * R + q] = top;
            const int64_t y = c + (int64_t)lround((double)q * sy), x = c + (int64_t)lround((double)q * sx);
            if (q < 100 || y < 0 || x < 0 || y >= N || x >= N) continue;
            const int64_t i = y * N + x;
            if (s->k[i] != INT32_MIN && !(s->dg[i] & DG_JUMBLE) && isfinite(s->W[i])) top = fmaxf(top, s->W[i]);
        }
    }
    for (int64_t y = 0; y < N; y++) for (int64_t x = 0; x < N; x++) {
        const int64_t i = y * N + x;
        if (s->k[i] == INT32_MIN || !isfinite(s->W[i])) continue;
        const double dy = (double)(y - c), dx = (double)(x - c), t = atan2(dy, dx);
        const int64_t q = (int64_t)hypot(dy, dx), a = (int64_t)((t < 0 ? t + 6.283185307179586 : t) * NA / 6.283185307179586) % NA;
        if (q <= 100 || q >= R) continue;
        float top = m[a * R + q];   /* the lines within 1.5 voxels each way too: where turns are tight they read quite different ones */
        const int64_t e = (int64_t)(1.5 * NA / 6.283185307179586 / (double)q) + 1;
        for (int64_t b = -e; b <= e; b++) top = fmaxf(top, m[(a + b + NA) % NA * R + q]);
        if (top - s->W[i] > 0.3f && !(y >= c - 6 && y <= c + 6 && x < c)) s->dg[i] |= DG_JUMBLE;   /* (not across the turn line, where W steps) */
    }
    free(m);
}
static void work(int64_t z, scratch *S_)
{
    const int64_t N = O.n, H = N / 2, N2 = N * N;
    slice s = S_->s;
    trace *tp = &S_->t;
    float *vf = S_->vf, *cf = S_->cf;
    if (G.pass == 0) {   /* the turns' lengths; their lines are kept */
        const rect all = {0, N, 0, N};
        field(z, &s, &all, 0, S_->R, S_->r + 6);
        traceit(&s, tp);
        for (int i = 0; i < tp->nl; i++) {
            float *l = &LEN[z * KN + tp->ln[i].k + K0];
            if (!O.parts) *l = (float)tp->ln[i].len;
            else if (!tp->ln[i].part) *l = fmaxf(*l, (float)tp->ln[i].len);
            else __atomic_fetch_add(&PARTS[tp->ln[i].k + K0], tp->ln[i].n, __ATOMIC_RELAXED);
        }
        keep(tp, &KT[z]);
        untrace(tp);
        return;
    }
    if (O.shape != 3) recall(&KT[z], tp);
    trace t = *tp;
    /* where each middle line turns back: its step has no part along the angle */
    for (int i = 0; i < t.nl; i++) {
        const int kk = t.ln[i].k;
        if (kk < G.kmin || kk > G.kmax) continue;
        double hu[64];
        int nh = 0;
        /* the direction over 12 voxels, so that crumpling is no fold; back from 30 degrees past radial */
        int32_t c = t.ln[i].first, l = c;
        int st = 1;
        for (; c >= 0; c = t.nd[c].next)
            while (t.nd[c].u - t.nd[l].u > 12) {
                const double dy = (double)t.nd[c].y - t.nd[l].y, dx = (double)t.nd[c].x - t.nd[l].x, my = (double)t.nd[l].y - (double)N / 2, mx = (double)t.nd[l].x - (double)N / 2;
                const double al = (dy * mx - dx * my) / (hypot(dy, dx) * hypot(my, mx) + 1e-9);
                if (al * st < -0.5) { if (nh < 64) hu[nh++] = t.nd[l].u; st = -st; }
                l = t.nd[l].next;
            }
        /* the sheet's own length is one number: a slice's small difference is taken up at the fold, over 300 voxels or more */
        const double whole = G.u0[kk + K0 + 1] - G.u0[kk + K0], dl = t.ln[i].part ? 0 : whole - t.ln[i].len, rw = dmin(t.ln[i].len, dmax(300, 6 * fabs(dl)));
        double pv = t.ln[i].len * 0.75;
        for (c = t.ln[i].first; c >= 0; c = t.nd[c].next)
            if (t.nd[c].y > (float)N / 2 && t.nd[c].next >= 0 && (t.nd[c].x < (float)N / 2) != (t.nd[t.nd[c].next].x < (float)N / 2)) pv = t.nd[c].u;
        pv = dmin(t.ln[i].len - rw / 2, dmax(rw / 2, pv));
        const double u1 = !t.ln[i].part || t.ln[i].part == 1 ? 0 : t.ln[i].part == 2 ? dmax(0, whole - t.ln[i].len) : t.ln[i].at * whole;
        if (CARRY) {   /* no label (flag 128) where the count runs over 5 % faster or slower than the sheet, over 30 nodes */
            int n = 0;
            for (c = t.ln[i].first; c >= 0; c = t.nd[c].next) n++;
            int32_t *id = xm(4 * (size_t)(n + 1));
            double *cum = xm(8 * (size_t)(n + 1));
            n = 0;
            for (c = t.ln[i].first; c >= 0; c = t.nd[c].next, n++) id[n] = c, cum[n] = n ? cum[n - 1] + hypot((double)t.nd[c].y - t.nd[id[n - 1]].y, (double)t.nd[c].x - t.nd[id[n - 1]].x) : 0;
            for (int j = 0; j < n; j++) {
                const int e0 = j > 15 ? j - 15 : 0, e1 = j + 15 < n ? j + 15 : n - 1;
                t.nd[id[j]].skip = e1 > e0 && fabs(fabs((double)t.nd[id[e1]].u - t.nd[id[e0]].u) / dmax(1, cum[e1] - cum[e0]) - 1) > 0.05;
                __atomic_fetch_add(&NOLAB[t.nd[id[j]].skip], 1, __ATOMIC_RELAXED);
            }
            free(id), free(cum);
        }
        double top = -1;
        for (c = t.ln[i].first; c >= 0; c = t.nd[c].next) {
            node *m = &t.nd[c];
            double h = 1e6;
            for (int q = 0; q < nh; q++) h = dmin(h, fabs((double)m->u - hu[q]));
            m->a = (int32_t)lrint(dmin(h, 1e6) * 16);
            if (!CARRY) m->skip = fabs(dl) > 0.015 * t.ln[i].len && fabs((double)m->u - pv) < rw / 2 + 100;
            const double u = CARRY ? (double)m->u : G.u0[kk + K0] + u1 + m->u + dl * dmin(1, dmax(0, (m->u - pv) / rw + 0.5));
            if (z % 8 == 0 && u - top >= 0) {
                for (int64_t j = (int64_t)ceil(dmax(top, u - 6) / 8); (double)j * 8 <= u; j++)
                    if (j >= 0 && j < G.nu) { float *q = G.mid + (z / 8 * G.nu + j) * 3; q[0] = (float)z, q[1] = m->y, q[2] = m->x; }
                top = u;
            }
            m->u = (float)u;
        }
    }
    /* every voxel of a sheet: the nearest node of its own middle line, looked for round its foot */
    int64_t npap = 0, nlost = 0, nmiss = 0, nin = 0, nout = 0, nboth = 0, nback = 0, nsplit = 0, seen = 0;
    rect Vs[16], Fs[16], Cs[16];
    const int np = parts(z, Vs, Fs, Cs);
    double *nb = xm(8 * (size_t)(N + 8) * 6), *n45 = nb, *n46 = nb + N + 8, *n47 = n46 + N + 8, *n48 = n47 + N + 8, *n61 = n48 + N + 8;
    (void)n61;
    for (int part = 0; part < np; part++) {
    const rect V = Vs[part], C = Cs[part];
    field(z, &s, &Fs[part], 1, S_->R, S_->r + 6);
    const int pockets = O.core > 0 && s.dg && np == 1;
    if (pockets) loops_off(&s, N, 1000, DG_NEAR);   /* --core: ground no sheet can reach is air all over, along its own edge */
    seen += (V.y1 - V.y0) * (V.x1 - V.x0);
    rows_at(&S_->r[0], O.seed + 47, &A4, (double)z / 4, V.x0, V.x1), rows_at(&S_->r[1], O.seed + 48, &A2, (double)z / 3, V.x0, V.x1);
    rows_at(&S_->r[2], O.seed + 45, &A22, (double)z / 4, V.x0, V.x1), rows_at(&S_->r[3], O.seed + 46, &A22b, (double)z / 30, V.x0, V.x1);
    for (int64_t y = V.y0; y < V.y1; y++) {
        int have = 0, spun = 0;
        for (int64_t x = V.x0; x < V.x1; x++) {
            const int64_t i = y * N + x, e_ = x - V.x0;
            const int k = s.k[i];
            cf[i] = 0, s.f[i] = 0, s.u[i] = -1, s.h[i] = 1e6f;
            if (pockets && (s.dg[i] & DG_NEAR)) continue;
            const int in = k != INT32_MIN && fabsf(s.w[i]) <= 0.5f && k >= G.kmin && k <= G.kmax && y > 1 && x > 1 && y < N - 2 && x < N - 2;
            if (!in) {
                if (s.cv) { if (k != INT32_MIN && k >= G.kmin && k <= G.kmax) cf[i] = s.cv[i]; continue; }
                if (O.split > 0 && k != INT32_MIN && s.w[i] == 8 && k >= G.kmin && k <= G.kmax) { if (!spun) row3(&S_->r[2], y, n45), row3(&S_->r[3], y, n46), spun = 1; cf[i] = (float)sponge(n45[e_], n46[e_]); }
                continue;
            }
            float gy = s.W[i + N] - s.W[i - N], gx = s.W[i + 1] - s.W[i - 1];
            if (fabsf(gy) > 0.8f) gy -= rintf(gy);   /* (across the cut) */
            if (!(gy == gy && gx == gx)) continue;
            int skp = 0;
            const float gg = hypotf(gy, gx) + 1e-9f, off = s.o[i];
            const double fy = (double)y - off * gy / gg, fx = (double)x - off * gx / gg;
            if (O.shape == 3) {
                float uv = 0, vv = 0, hv = 0;
                /* the foot, out of the slice too: the sheet lies flat at a hinge */
                const double gz = s.gz[i], g3 = sqrt((double)gy * gy + (double)gx * gx + gz * gz) + 1e-9;
                if (!(g3 * s.sp[i] >= 1.1)) { LC[gz == gz ? 0 : 3]++; nlost++; continue; }
                if (!uvat(k, (double)z - off * gz / g3, (double)y - off * gy / g3, (double)x - off * gx / g3, &uv, &vv, &hv, &skp)) { nlost++; continue; }
                s.u[i] = uv, vf[i] = vv, s.h[i] = hv;
            } else {
            double best = 1e30;
            int32_t bn = -1;
            for (int R = 2; R <= (O.core > 0 ? 20 : 8) && bn < 0; R += 3)
                for (int64_t yy = (int64_t)fy - R; yy <= (int64_t)fy + R; yy++)
                    for (int64_t xx = (int64_t)fx - R; xx <= (int64_t)fx + R; xx++) {
                        if (yy < 0 || xx < 0 || yy >= N || xx >= N) continue;
                        for (int g = 0; g < 2; g++) {
                            const int32_t e = t.E[2 * (yy * N + xx) + g];
                            if (e < 0 || !t.nd[e].main || t.nd[e].k < G.kmin || t.nd[e].k > G.kmax) continue;
                            const node *m = &t.nd[e];
                            if (abs(m->k - k) > 1) continue;
                            if (m->k != k && !(llabs(y - N / 2) < 14 && x < N / 2)) continue;
                            const double q = ((double)m->y - fy) * ((double)m->y - fy) + ((double)m->x - fx) * ((double)m->x - fx);
                            if (q < best) best = q, bn = e;
                        }
                    }
            if (bn < 0) { nlost++; continue; }   /* a closed loop in a pocket of the fold: no sheet can be there: air */
            const node *m = &t.nd[bn];
            /* along the line from the node to the foot */
            const double ty = gx / gg, tx = -gy / gg, sg = 1;   /* W grows outward: turned a quarter, the way angle and u grow */
            const double du = ((fy - m->y) * ty + (fx - m->x) * tx) * sg;
            s.u[i] = (float)(m->u + dmin(1.5, dmax(-1.5, du)));
            s.h[i] = (float)m->a / 16;
            skp = m->skip;
            }
            /* the core of a pocket, where the distance has no slope: a sheet cannot be there either */
            if (O.shape != 3 && !(O.core > 0) && s.k[i + 1] == k && s.k[i - 1] == k && s.k[i + N] == k && s.k[i - N] == k && hypotf(s.o[i + N] - s.o[i - N], s.o[i + 1] - s.o[i - 1]) < (O.own > 0 ? 0.25f : 1.1f)) { s.u[i] = -1, nlost++; continue; }
            const double cy = (double)y - (double)N / 2, cx = (double)x - (double)N / 2;
            const int back = (gy * cy + gx * cx) < 0;
            /* the sheets beside it: how far off */
            uint8_t f = (uint8_t)(1 | (back ? 4 : 0) | (s.q[i] > 0 ? 32 : s.q[i] < 0 ? 64 : 0) | (skp ? 128 : 0));
            nsplit += s.q[i] != 0;
            const double st = s.T[i] * 0.5 + fmaxf(0, s.q[i]) * 0.5 + 1.0;
            for (int dir = -1; dir <= 1; dir += 2) for (int more = 0; more <= (O.rough > 0 ? 3 : 0); more++) {
                const int64_t yy = llround(fy + dir * (st + more) * gy / gg), xx = llround(fx + dir * (st + more) * gx / gg);
                if (more && (yy < 0 || xx < 0 || yy >= N || xx >= N || s.k[yy * N + xx] == INT32_MIN || !(fabsf(s.w[yy * N + xx]) <= 0.5f))) break;
                if (yy >= 0 && xx >= 0 && yy < N && xx < N && s.k[yy * N + xx] != INT32_MIN && s.k[yy * N + xx] != k && fabsf(s.w[yy * N + xx]) <= 0.5f) f |= dir < 0 ? 8 : 16;
            }
            const double vp = vf ? vf[i] : (double)z;
            /* holes and ragged edges, in the sheet's own coordinates */
            const double hq[2] = {s.u[i] / 150, vp / 150}, hf[2] = {s.u[i] / 17, vp / 17};
            const double hw[3] = {s.u[i] / 6, vp / 6, s.w[i] * 2.5};   /* a torn edge is not cut square: it reaches further in one strand than in the next */
            /* the scroll's inner end: torn off somewhere along the first turn, not where the turns are counted from (that would show the turn line) */
            const int gone = k == G.kmin && s.u[i] - G.u0[k + K0] < (0.15 + 0.7 * rnd(O.seed, 77)) * (G.u0[k + K0 + 1] - G.u0[k + K0]) + 90 * noise(O.seed + 111, (double[]){vp / 150}, 1) + 12 * noise(O.seed + 112, (double[]){s.w[i] * 4, vp / 20}, 2);
            if (gone || noise(O.seed + 51, hq, 2) + 0.25 * noise(O.seed + 52, hf, 2) + (O.rough > 0 ? 0.3 * noise(O.seed + 40, hw, 3) + 0.25 * noise(O.seed + 41, (double[]){s.w[i] * 4, s.u[i] / 40, vp / 40}, 3) : 0) > 2.05 + O.untorn) f = (uint8_t)((f & ~1) | 2), nmiss++;
            /* breaks: thin, across the sheet, where it is bent hard (beside a hinge) */
            else if (s.h[i] < 60 && !(O.core > 0)) {   /* (no scan of a fold shows them: PHerc0139 z 10000) */
                const double across = vf ? vp : s.u[i], along = vf ? s.u[i] : vp;   /* the crack runs along the hinge */
                const double bq[2] = {across / 26 + 1.2 * noise(O.seed + 54, (double[]){along / 40}, 1), along / 170};
                if (fabs(noise(O.seed + 53, bq, 2)) < 0.035) f = (uint8_t)((f & ~1) | 2), nmiss++;
            }
            const uint8_t dg = s.dg ? s.dg[i] : 0;
            if ((f & 1) && (dg & DG_CRACK)) f = (uint8_t)((f & ~1) | 2), nmiss++;
            const double seam = dg & DG_FUSED ? 0.5 : 0;
            s.f[i] = f;
            if (f & 1) {
                if (!have) row3(&S_->r[0], y, n47), row3(&S_->r[1], y, n48), have = 1;
                npap++, nin += (f & 24) == 8 || (f & 24) == 16, nboth += (f & 24) == 24, nout += !(f & 24), nback += back;
                double fu_, fv_;
                fibred(s.u[i], vp, &fu_, &fv_);
                cf[i] = (float)((s.cv ? (double)s.cv[i] : dmin(1, dmax(0, 0.5 + (0.5 - fabs((double)s.w[i])) * s.T[i] + 0.25 + seam - (0.55 - seam) * fabs(n47[e_])))) * dmax(0.2, (1 + O.tex * texture(fu_, fv_, s.w[i], i) + (O.weave > 0 ? O.weave * weave(fu_, fv_) : 0) + (O.lam > 0 ? O.lam * laminae(fu_, fv_, s.w[i] * s.T[i]) : 0)) * porousn(n48[e_], s.w[i])));
                if (O.pit > 0) cf[i] *= (float)(1 - pits(fu_, fv_, s.w[i] * s.T[i], (0.5 - fabs((double)s.w[i])) * s.T[i]));
            }
        }
    }
    if (O.core > 0)   /* where a sheet has been taken away its edge voxels, partly filled, go with it: no ghosts of it in the air */
        for (int64_t y = V.y0 > 2 ? V.y0 : 2; y < V.y1 && y < N - 2; y++) for (int64_t x = V.x0 > 2 ? V.x0 : 2; x < V.x1 && x < N - 2; x++) {
            const int64_t i = y * N + x;
            if (!(cf[i] > 0) || (s.f[i] & 1)) continue;
            int by = 0;   /* papyrus within two voxels */
            for (int q = 0; q < 25 && !by; q++) by = s.f[i + (q / 5 - 2) * N + q % 5 - 2] & 1;
            if (!by) cf[i] = 0;
        }
    if (O.dloose > 0)   /* loose flakes in the free room inside the scroll, and bright grains on and in the papyrus */
        for (int64_t y = V.y0 > 2 ? V.y0 : 2; y < V.y1 && y < N - 2; y++)
            for (int64_t x = V.x0 > 2 ? V.x0 : 2; x < V.x1 && x < N - 2; x++) {
                const int64_t i = y * N + x;
                if (s.k[i] == INT32_MIN || s.k[i] < G.kmin || s.k[i] > G.kmax) continue;
                if (cf[i] < 0.3f && !(s.f[i] & 1)) {
                    const double a = flake((double)z, (double)y, (double)x);
                    if (a > cf[i]) { cf[i] = (float)a; if (a > 0.5) s.dg[i] |= DG_FLAKE; }
                }
                if (cf[i] > 0.3f) { const double a = grain((double)z, (double)y, (double)x); if (a > 0) { cf[i] += (float)a; if (a > 0.4) s.dg[i] |= DG_GRAIN; } }
            }
    if (O.grains > 0)
        for (int64_t y = V.y0; y < V.y1; y++) for (int64_t x = V.x0; x < V.x1; x++) if (cf[y * N + x] > 0.3f) cf[y * N + x] += (float)speck((double)z, (double)y, (double)x);
    for (int64_t y = V.y0; y < V.y1; y++) for (int64_t x = V.x0; x < V.x1; x++) RAW[(z * N + y) * N + x] = (uint16_t)dmin(65535, dmax(0, (double)cf[y * N + x] * 16384 + 0.5));   /* (the look: look()) */
    if (s.dg && np == 1) loops_off(&s, N, 0, DG_JUMBLE);
    if (s.dg)   /* no label where the turns, as they came out, lie under 3 voxels apart: W read across 2 voxels (over the turn line, where W steps by 1, without that step) */
        for (int64_t y = V.y0 > 1 ? V.y0 : 1; y < V.y1 && y < N - 1; y++) for (int64_t x = V.x0 > 1 ? V.x0 : 1; x < V.x1 && x < N - 1; x++) {
            const int64_t i = y * N + x;
            float gy = fabsf(s.W[i + N] - s.W[i - N]);
            const float gx = fabsf(s.W[i + 1] - s.W[i - 1]);
            if ((y == N / 2 || y == N / 2 - 1) && x < N / 2 + 2) gy = fminf(gy, fabsf(gy - 1));
            if (gy > 0.67f || gx > 0.67f) for (int q = 0; q < 9; q++) { const int64_t j = i + (q / 3 - 1) * N + q % 3 - 1; if (s.k[j] != INT32_MIN) s.dg[j] |= q == 4 || O.why == 2 ? DG_JUMBLE : DG_NEAR; }
        }
    if (s.dg && np == 1 && O.jumble > 0) hangs_off(&s, N);
    if (s.dg && !O.why) for (int64_t i = 0; i < N * N; i++) s.dg[i] &= 127;
    /* what is written lies in this part: out before the next part's margin is worked out over it */
    for (int b = 0; b < NBX; b++) {
        const int64_t S = BX[b].s, zz = z - BX[b].o[0];
        if (zz < 0 || zz >= S || BX[b].o[1] < C.y0 || BX[b].o[1] + S > C.y1 || BX[b].o[2] < C.x0 || BX[b].o[2] + S > C.x1) continue;
        uint8_t *f = xm((size_t)(S * S));
        float *a = xm(4 * (size_t)(S * S)), *e = xm(4 * (size_t)(S * S));
        int16_t *t2 = xm(2 * (size_t)(S * S));
        for (int64_t y = 0; y < S; y++)
            for (int64_t x = 0; x < S; x++) {
                const int64_t i = (y + BX[b].o[1]) * N + x + BX[b].o[2], j = y * S + x;
                const int in = s.k[i] != INT32_MIN && s.k[i] >= G.kmin && s.k[i] <= G.kmax;
                f[j] = s.f[i], a[j] = in ? s.W[i] - (float)G.kmin : NAN, e[j] = s.f[i] & 1 ? s.w[i] : 9, t2[j] = (int16_t)(s.f[i] & 1 ? s.k[i] - G.kmin : -1);
            }
        const size_t S2 = (size_t)(S * S);
        put(BX[b].f[1], zz * S * S * 4, a, 4 * S2), put(BX[b].f[2], zz * S * S * 4, e, 4 * S2), put(BX[b].f[3], zz * S * S, f, S2);
        for (int64_t j = 0; j < S * S; j++) { const int64_t i = (j / S + BX[b].o[1]) * N + j % S + BX[b].o[2]; f[j] = s.f[i] & 1 ? (uint8_t)lrintf(s.T[i] * 10) : 0; }
        put(BX[b].f[6], zz * S * S, f, S2);
        for (int64_t j = 0; j < S * S; j++) { const int64_t i = (j / S + BX[b].o[1]) * N + j % S + BX[b].o[2]; f[j] = s.f[i] & 1 && s.h[i] >= 0 && s.h[i] < 24; }
        put(BX[b].f[7], zz * S * S, f, S2);
        if (s.dg) { for (int64_t y = 0; y < S; y++) memcpy(f + y * S, s.dg + (y + BX[b].o[1]) * N + BX[b].o[2], (size_t)S); put(BX[b].f[5], zz * S * S, f, S2); }
         put(BX[b].f[4], zz * S * S * 2, t2, 2 * S2);
        free(f), free(a), free(e), free(t2);
    }
    }
    free(nb);
    pthread_mutex_lock(&G.m);
    G.seen += seen;
    pthread_mutex_unlock(&G.m);
    if (FN.s && z >= FN.o[0] - FM && z < FN.o[0] + FN.s + FM)
        for (int64_t y = 0; y < FN.m; y++)
            for (int64_t x = 0; x < FN.m; x++) {
                const int64_t i = (y + FN.o[1] - FM) * N + x + FN.o[2] - FM, j = ((z - FN.o[0] + FM) * FN.m + y) * FN.m + x;
                FN.k[j] = s.k[i], FN.f[j] = s.f[i], FN.u[j] = s.f[i] & 3 ? s.u[i] : -1, FN.v[j] = vf ? vf[i] : (float)z;
            }
    if (z % 2 == 0 && O.truth) {
        const int64_t H2 = H * H, zo = z / 2 * H2;
        float *a = xm(4 * (size_t)H2 * 5);
        int32_t *b = xm(4 * (size_t)H2 * 2);
        uint8_t *c = xm((size_t)H2);
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < H; x++) {
                const int64_t i = 2 * y * N + 2 * x, j = y * H + x;
                const int p = s.f[i] & 1;
                a[j] = p ? s.u[i] : -1, a[H2 + j] = p ? vf ? vf[i] : (float)z : -1, a[2 * H2 + j] = p ? s.w[i] : -1, a[3 * H2 + j] = p ? s.h[i] : -1;
                a[4 * H2 + j] = s.k[i] != INT32_MIN && s.k[i] >= G.kmin && s.k[i] <= G.kmax ? s.W[i] - (float)G.kmin : NAN;
                b[j] = p ? 0 : -1, b[H2 + j] = p ? s.k[i] - G.kmin : -1, c[j] = s.f[i];
            }
        for (int q = 0; q < 5; q++) put(G.f[1 + q], zo * 4, a + q * H2, 4 * (size_t)H2);
        put(G.f[6], zo * 4, b, 4 * (size_t)H2), put(G.f[7], zo * 4, b + H2, 4 * (size_t)H2), put(G.f[8], zo, c, (size_t)H2);
        if (s.dg) { for (int64_t j = 0; j < H2; j++) c[j] = s.dg[j / H * 2 * N + j % H * 2]; put(G.f[9], zo, c, (size_t)H2); }
        free(a), free(b), free(c);
    }
    pthread_mutex_lock(&G.m);
    G.tot[0] += npap, G.tot[1] += nmiss, G.tot[2] += nlost, G.tot[3] += nout, G.tot[4] += nin, G.tot[5] += nboth, G.tot[6] += nback, G.tot[7] += t.lost, G.tot[8] += nsplit;
    pthread_mutex_unlock(&G.m);
    if (O.shape != 3) untrace(&S_->t);
}
static void blur(float *d, int64_t n)   /* the creases where a fold's limbs meet, rounded: three means of 7 each way */
{
    float *t = xm(4 * (size_t)n), *c = xm(4 * (size_t)n);
    for (int p = 0; p < 6; p++)
        for (int64_t a = 0; a < n; a++) {
            const int64_t st = p & 1 ? n : 1, of = p & 1 ? a : a * n;
            for (int64_t b = 0; b < n; b++) t[b] = d[of + b * st];
            for (int64_t b = 0; b < n; b++) { float q = 0; for (int64_t e = -3; e <= 3; e++) { const int64_t g = b + e; q += t[g < 0 ? 0 : g >= n ? n - 1 : g]; } c[b] = q / 7; }
            for (int64_t b = 3; b < n - 3; b++) d[of + b * st] = c[b];
        }
    free(t), free(c);
}
/* the look: papyrus on air, the scan's own blur, the bright rim and dark halo of phase contrast (an unsharp mask), alike in all three directions
   (blurred within the sections alone, level fibres stood out as a comb of rows up the scroll), and noise that is smooth over a voxel or two and
   drawn out along z. Fitted to four cubes of PHerc0332 at 9.6 um */
static void upblur(int64_t z, const rect *V, double sd, float *o)   /* RAW blurred up and down only; past the ends of what is there, the last slice again */
{
    const int64_t N = O.n, vw = V->x1 - V->x0, vh = V->y1 - V->y0, R = (int64_t)ceil(3 * sd);
    double sum = 0;
    memset(o, 0, 4 * (size_t)(vw * vh));
    for (int64_t e = -R; e <= R; e++) sum += exp(-0.5 * (double)(e * e) / sd / sd);
    for (int64_t e = -R; e <= R; e++) {
        int64_t q = z;   /* as far that way as slices hold this part */
        for (int64_t t = 1; t <= llabs(e); t++) {
            const int64_t g = z + (e < 0 ? -t : t);
            int ok = 0;
            if (g >= 0 && g < O.nz) { rect Vs[16], Fs[16], Cs[16]; const int n = parts(g, Vs, Fs, Cs); for (int b = 0; b < n; b++) ok |= Vs[b].y0 <= V->y0 && Vs[b].y1 >= V->y1 && Vs[b].x0 <= V->x0 && Vs[b].x1 >= V->x1; }
            if (!ok) break;
            q = g;
        }
        const float w = (float)(exp(-0.5 * (double)(e * e) / sd / sd) / sum / 16384);
        for (int64_t y = 0; y < vh; y++) { const uint16_t *p = RAW + (q * N + y + V->y0) * N + V->x0; float *t = o + y * vw; for (int64_t x = 0; x < vw; x++) t[x] += w * (float)p[x]; }
    }
}
static void look(int64_t z, scratch *S_)
{
    const int64_t N = O.n;
    float *bl = S_->bl, *wide = S_->wide;
    uint8_t *ct = S_->ct;
    rect Vs[16], Fs[16], Cs[16];
    const int np = parts(z, Vs, Fs, Cs);
    double *n61 = xm(16 * (size_t)(N + 8)), *n62 = n61 + N + 8;
    /* --turnnoise 1, the default: the finest noise on a grid turned any way in space, each seed its own. Along the picture's own rows its cells of 1.7 made
       a comb that came back every 17 rows and columns, the same in every scroll; a real scan has none. 0: the old noise, only to make old blocks again */
    double tm[3][3];
    turned3(O.seed, tm);
    for (int part = 0; part < np; part++) {
        const rect V = Vs[part], C = Cs[part];
        const int64_t vw = V.x1 - V.x0, vh = V.y1 - V.y0;
        upblur(z, &V, O.blur, bl), gauss(bl, S_->tmp, vw, vh, O.blur);
        const double nf = O.rough > 0 ? 0.84 : 0.75, ns = O.rough > 0 ? 0.3 : 0.65, wd = sqrt(2.2 * 2.2 + O.blur * O.blur);   /* (real air is less blotchy) */
        upblur(z, &V, wd, wide), gauss(wide, S_->tmp, vw, vh, wd);
        rows_at(&S_->r[4], O.seed + 61, &A17, (double)z / 2.6, C.x0, C.x1), rows_at(&S_->r[5], O.seed + 62, &A6, (double)z / 9, C.x0, C.x1);
        for (int64_t y = C.y0; y < C.y1; y++) {
            const int64_t a0 = OUTX[2 * y] > C.x0 ? OUTX[2 * y] : C.x0, a1 = OUTX[2 * y + 1] < C.x1 ? OUTX[2 * y + 1] : C.x1;
            memset(ct + y * N + C.x0, 0, (size_t)(C.x1 - C.x0));   /* 0 outside: a masked scan */
            if (a0 >= a1) continue;
            row3(&S_->r[5], y, n62);
            if (O.turnnoise > 0) for (int64_t x = a0; x < a1; x++) {
                n61[x - C.x0] = turnednoise(tm, O.seed, z, y, x);
            } else row3(&S_->r[4], y, n61);
            for (int64_t x = a0; x < a1; x++) {
                const int64_t j = (y - V.y0) * vw + x - V.x0;
                const double a = bl[j] + O.rim * (bl[j] - wide[j]);
                ct[y * N + x] = (uint8_t)dmin(255, dmax(1, 43 + O.air + 82 * a + O.noise * (nf * n61[x - C.x0] + ns * n62[x - C.x0])));
            }
        }
        for (int b = 0; b < NBX; b++) {
            const int64_t S = BX[b].s, zz = z - BX[b].o[0];
            if (zz < 0 || zz >= S || BX[b].o[1] < C.y0 || BX[b].o[1] + S > C.y1 || BX[b].o[2] < C.x0 || BX[b].o[2] + S > C.x1) continue;
            uint8_t *c = xm((size_t)(S * S));
            for (int64_t y = 0; y < S; y++) memcpy(c + y * S, ct + (y + BX[b].o[1]) * N + BX[b].o[2], (size_t)S);
            put(BX[b].f[0], zz * S * S, c, (size_t)(S * S)), free(c);
        }
    }
    free(n61);
    if (O.truth) put(G.f[0], z * N * N, ct, (size_t)(N * N));
}
static void *run(void *v)
{
    (void)v;
    scratch *S_ = G.pass < 2 || G.pass == 6 ? scratch_new() : nullptr;
    const int64_t end = G.pass == 0 ? O.nz : G.pass == 1 || G.pass == 6 ? O.nz : G.pass == 2 ? O.shape == 3 ? NTH : DZ : G.pass == 4 ? NTH : G.pass == 5 ? 4 * FN.s : G.pass == 7 || G.pass == 8 ? DZ : LZ * LN;
    for (;;) {
        pthread_mutex_lock(&G.m);
        const int64_t i = G.next++;
        pthread_mutex_unlock(&G.m);
        if (i >= end) return scratch_free(S_), nullptr;
        if (G.pass < 2) work(i, S_);
        else if (G.pass == 6) look(i, S_);
        else if (G.pass == 4) section(i);
        else if (G.pass == 5) finework(i);
        else if (G.pass == 7) flowsec(i);
        else if (G.pass == 8) flowclose(i);
        else if (G.pass == 2 && O.shape == 3) {
            pt *g = xm(sizeof *g * 16384);
            sdist(g, guidev(((double)i + 0.5) / NTH * 2 * PI - PI, g, 16384), DGV, VT + i * DGV * DGV), blur(VT + i * DGV * DGV, DGV), free(g);
        } else if (G.pass == 2) {
            pt *g = xm(sizeof *g * 16384);
            const int n = guide((double)(i * ZS), g, 16384);
            sdist(g, n, DG, DS + i * DG * DG), blur(DS + i * DG * DG, DG), free(g);
            if (O.shape && O.core > 0) coned(DS + i * DG * DG, DG);
        } else for (int64_t x = 0; x < LN; x++) latnode(i / LN, i % LN, x);
    }
}
static void go(int pass)
{
    pthread_t t[64];
    G.pass = pass, G.next = 0;
    for (int i = 0; i < O.nj; i++) pthread_create(&t[i], nullptr, run, nullptr);
    for (int i = 0; i < O.nj; i++) pthread_join(t[i], nullptr);
}
int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: synscroll OUTDIR [--nz 384] [--n 2048] [--shape s|mild|v|none] [--seed 1] [--turn 178] [--limb 320] [--rad 95] [--ring 520] [-j 8]\n"), 2;
    for (int i = 2; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!strcmp(a, "--nz")) O.nz = atoll(v); else if (!strcmp(a, "--n")) O.n = atoll(v); else if (!strcmp(a, "--seed")) O.seed = strtoull(v, nullptr, 10) * 1000;
        else if (!strcmp(a, "--shape")) O.shape = !strcmp(v, "s") ? 1 : !strcmp(v, "mild") ? 2 : !strcmp(v, "v") ? 3 : 0; else if (!strcmp(a, "--turn")) O.turn = atof(v);
        else if (!strcmp(a, "--limb")) O.limb = atof(v); else if (!strcmp(a, "--rad")) O.rad = atof(v); else if (!strcmp(a, "--ring")) O.ring = atof(v);
        else if (!strcmp(a, "--turnnoise")) O.turnnoise = atof(v); else if (!strcmp(a, "--split")) O.split = atof(v); else if (!strcmp(a, "--truth")) O.truth = atoi(v); else if (!strcmp(a, "--parts")) O.parts = atoi(v); else if (!strcmp(a, "--weave")) O.weave = atof(v); else if (!strcmp(a, "--tall")) O.tall = atof(v); else if (!strcmp(a, "--jumble")) O.jumble = atof(v); else if (!strcmp(a, "--core")) O.core = atof(v); else if (!strcmp(a, "--flow")) O.flow = atof(v); else if (!strcmp(a, "--oval")) O.oval = atof(v); else if (!strcmp(a, "--eddies")) O.eddies = atof(v); else if (!strcmp(a, "--eddy")) O.eddy = atof(v); else if (!strcmp(a, "--eddysize")) O.eddysize = atof(v); else if (!strcmp(a, "--unrest")) O.unrest = atof(v); else if (!strcmp(a, "--flowz")) O.flowz = atof(v); else if (!strcmp(a, "--why")) O.why = atoi(v); else if (!strcmp(a, "--bead")) O.bead = atof(v); else if (!strcmp(a, "--lean")) O.lean = atof(v); else if (!strcmp(a, "--leanlen")) O.leanlen = atof(v); else if (!strcmp(a, "--grains")) O.grains = atof(v); else if (!strcmp(a, "--grainsize")) O.grainsize = atof(v); else if (!strcmp(a, "--untorn")) O.untorn = atof(v); else if (!strcmp(a, "--pitdark")) O.pitdark = atof(v); else if (!strcmp(a, "--pitlen")) O.pitlen = atof(v); else if (!strcmp(a, "--pit")) O.pit = atof(v); else if (!strcmp(a, "--fill")) O.fill = atof(v); else if (!strcmp(a, "--seamlen")) O.seamlen = atof(v); else if (!strcmp(a, "--calm")) O.calm = atof(v); else if (!strcmp(a, "--own")) O.own = atof(v); else if (!strcmp(a, "--swell")) O.swell = atof(v); else if (!strcmp(a, "--ply")) O.ply = atof(v); else if (!strcmp(a, "--seam")) O.seam = atof(v); else if (!strcmp(a, "--tangle")) O.tangle = atof(v); else if (!strcmp(a, "--air")) O.air = atof(v); else if (!strcmp(a, "--lam")) O.lam = atof(v); else if (!strcmp(a, "--wave")) O.wave = atof(v); else if (!strcmp(a, "--rough")) O.rough = atof(v); else if (!strcmp(a, "--whole")) O.whole = atoi(v);
        else if (!strcmp(a, "--box")) {
            long long q[4];
            if (NBX == 16 || sscanf(v, "%lld,%lld,%lld,%lld", q, q + 1, q + 2, q + 3) != 4) return fprintf(stderr, "synscroll: --box Z,Y,X,S\n"), 2;
            for (int k = 0; k < 3; k++) BX[NBX].o[k] = q[k];
            BX[NBX++].s = q[3];
        } else if (!strcmp(a, "--fine")) {
            long long q[4];
            if (sscanf(v, "%lld,%lld,%lld,%lld", q, q + 1, q + 2, q + 3) != 4) return fprintf(stderr, "synscroll: --fine Z,Y,X,S\n"), 2;
            for (int k = 0; k < 3; k++) FN.o[k] = q[k];
            FN.s = q[3], FN.m = q[3] + 2 * FM;
        } else if (!strcmp(a, "--outer")) O.outer = atof(v); else if (!strcmp(a, "--thick")) O.thick = atof(v); else if (!strcmp(a, "--thickvar")) O.tvar = atof(v); else if (!strcmp(a, "--turnvar")) O.turnvar = atof(v); else if (!strcmp(a, "--fib")) O.fib = atof(v);
        else if (!strcmp(a, "--lattice")) LS = atoi(v);
        else if (!strcmp(a, "--damage")) O.dm = O.dfuse = O.dpiece = O.dloose = atof(v); else if (!strcmp(a, "--fuse")) O.dfuse = atof(v); else if (!strcmp(a, "--pieces")) O.dpiece = atof(v); else if (!strcmp(a, "--loose")) O.dloose = atof(v); else if (!strcmp(a, "--strands")) O.strands = atof(v); else if (!strcmp(a, "--bunch")) O.bunch = atof(v); else if (!strcmp(a, "--wander")) O.wander = atof(v); else if (!strcmp(a, "--shut")) O.shut = atof(v); else if (!strcmp(a, "--lumps")) O.lumps = atof(v); else if (!strcmp(a, "--pores")) O.pores = atof(v); else if (!strcmp(a, "--crumple")) O.crumple = atof(v); else if (!strcmp(a, "--press")) O.press = atof(v);
        else if (!strcmp(a, "--tex")) O.tex = atof(v); else if (!strcmp(a, "--blur")) O.blur = atof(v); else if (!strcmp(a, "--rim")) O.rim = atof(v); else if (!strcmp(a, "--noise")) O.noise = atof(v);
        else if (!strcmp(a, "-j")) O.nj = atoi(v); else return fprintf(stderr, "synscroll: what is %s?\n", a), 2;
    }
    if (O.nj < 1 || O.nj > 64 || O.nz % 16 || O.n % 16) return fprintf(stderr, "synscroll: sizes in 16s, 1 to 64 threads\n"), 2;
    O.outer = (double)O.n / 2 - 40;
    mkdir(argv[1], 0755);
    pthread_mutex_init(&G.m, nullptr);
    DG = O.n / GS + 2, DZ = O.nz / ZS + 2;
    DGV = (O.nz > O.n / 2 ? O.nz : O.n / 2) / GS + 4;
    if (O.shape == 3) VT = xm(4 * (size_t)(NTH * DGV * DGV)), VS = calloc(NTH, sizeof *VS), VU = calloc(KN * (NTH + 1), 8);
    else DS = xm(4 * (size_t)(DZ * DG * DG));
    O.dm = dmax(O.dfuse, dmax(O.dpiece, O.dloose));
    LN = O.n / LS + 2, LZ = O.nz / LS + 2, PL = xm(4 * (size_t)(LZ * LN * LN * KN)), TL = xm(4 * (size_t)(LZ * LN * LN)), AL = xm(4 * (size_t)(LZ * LN * LN)), QL = xm(4 * (size_t)(LZ * LN * LN * KN)), FL = O.lumps > 0 ? xm(4 * (size_t)(LZ * LN * LN * KN)) : NULL;
    LEN = calloc((size_t)(O.nz * KN), 4);
    axes_new(), KT = calloc((size_t)O.nz, sizeof *KT), RAW = calloc((size_t)(O.nz * O.n * O.n), 2);
    if (!RAW) return fprintf(stderr, "synscroll: no memory\n"), 1;
    if (O.flow > 0) {
        if (O.shape || O.ply <= 0) return fprintf(stderr, "synscroll: --flow goes with --shape none and --ply\n"), 2;
        FG = O.n / 8 + 4;
        for (int i = 0; i < 4; i++) FM_[i] = xm(4 * (size_t)(DZ * FG * FG));
    }
    if (O.shape == 1 || O.shape == 2 || (O.flow > 0 && O.core > 0)) {
        if (O.shape) centre();
        if (O.core > 0) {
            AXP = xm(4 * (size_t)(LZ * KN)), AXQ = xm(4 * (size_t)(LZ * KN)), AXT = xm(4 * (size_t)LZ);
            for (int64_t i = 0; i < LZ; i++) axiscolumn(i);
        }
    }
    go(2);
    if (O.flow > 0) go(7), go(8);
    go(3), go(O.shape == 3 ? 4 : 0);
    if (O.shape == 3)   /* a turn is whole if its line runs from bottom to top at every angle */
        for (int k = 0; k < KN; k++) for (int64_t i = 0; i < NTH; i++) if (VS[i].first[k] >= 0) LEN[(i % O.nz) * KN + k] += 1.0f / NTH;
    /* the sheet: the longest run of turns whole in every slice */
    static char TL_[KN][160];
    int bl = 0, bk = 0, r = 0;
    for (int k = 0; k < KN; k++) {
        int ok = 1;
        if (O.shape == 3) { double m = 0; for (int64_t z = 0; z < O.nz; z++) m += LEN[z * KN + k]; ok = m > 1 - 0.5 / NTH; }
        else for (int64_t z = 0; z < O.nz && ok; z++) ok = LEN[z * KN + k] > 0 && (!z || fabs(LEN[z * KN + k] / LEN[(z - 1) * KN + k] - 1) < 0.1);
        r = ok ? r + 1 : 0;
        if (r > bl) bl = r, bk = k - r + 1;
    }
    int meant = 0;
    if (O.parts && O.shape != 3) {
        /* every turn that the scroll has: from the innermost that is whole in half the slices out to the last one that shows at all */
        int a = -1, b = -1, w0 = K0;
        for (int k = 0; k < KN; k++) {
            int64_t n = 0;
            for (int64_t z = 0; z < O.nz; z++) n += LEN[z * KN + k] > 0;
            meant += n > 0 || PARTS[k] > 200;
            if (n > O.nz / 2 && a < 0) a = k;
            if (a >= 0 && (n > O.nz / 2)) w0 = k;
            if (a >= 0 && (n > 0 || PARTS[k] > 200)) b = k;
        }
        if (a < 0) return fprintf(stderr, "synscroll: no whole turn\n"), 1;
        if (O.core > 0) {   /* folded, a turn is seldom traced whole in many slices. All turns run round the axis, so inner ones that are mostly there stay, down to a hollow 700 voxels round */
            double was = 0;
            for (int k = a; k >= 0; k--) {
                double t = (double)PARTS[k];
                for (int64_t z = 0; z < O.nz; z++) t += (double)LEN[z * KN + k];
                t /= (double)O.nz;
                if (k < a && (t < (O.flow > 0 ? 220 : 700) || t < (O.flow > 0 ? 0.4 : 0.6) * was)) break;
                a = k, was = t;
            }
        }
        if (O.flow > 0) {   /* the scroll's outside: the turn that lies about --flow out; no turn is cut by the scan */
            for (int in = 0; in < 2; in++) {   /* and its inside, 25 to 50 voxels off the axis: every turn runs right round it, traced whole or not */
            int kk[64], n = 0;
            const double at = in ? 25 + 25 * rnd(O.seed, 78) : O.flow;
            for (int i = 0; i < 64; i++) {
                const double t = 2 * PI * (i + 0.5) / 64, y = (double)O.n / 2 + at * sin(t), x = (double)O.n / 2 + at * cos(t);
                const float *P = PL + ((LZ / 2 * LN + llround(y / LS)) * LN + llround(x / LS)) * KN, d = DS[(DZ / 2 * DG + (int64_t)(y / GS)) * DG + (int64_t)(x / GS)];
                int k = in ? 1 : K0;
                while (k < KN - 2 && P[k + 1] < d) k++;
                int j = n++;
                for (; j && kk[j - 1] > k; j--) kk[j] = kk[j - 1];
                kk[j] = k;
            }
            if (in) { a = kk[32] + 1; break; }
            if (b > kk[32]) b = kk[32];
            }
            if (w0 > b) w0 = b;
        }
        bk = a, bl = b - a + 1, KW = w0;
    }
    if (!bl) return fprintf(stderr, "synscroll: no whole turn\n"), 1;
    G.kmin = bk - K0, G.kmax = bk + bl - 1 - K0;
    double u = 0, sd = 0;
    double vmax = 0, vmin = 1e30;
    if (O.shape == 3)
        for (int k = bk; k < bk + bl; k++) {
            G.u0[k] = u;
            for (int64_t i = 0; i <= NTH; i++) {   /* half a step from the cut to the first section, whole steps, half a step to the cut */
                const int64_t a = i ? i - 1 : 0, b = i < NTH ? i : NTH - 1;
                u += hypot((VS[a].rm[k] + VS[b].rm[k]) / 2 * (2 * PI / NTH), (double)VS[b].rm[k] - VS[a].rm[k]) * (i && i < NTH ? 1 : 0.5), VU[k * (NTH + 1) + i] = u;
            }
            G.u0[k + 1] = u;
            for (int64_t i = 0; i < NTH; i++) vmax = dmax(vmax, VS[i].len[k]), vmin = dmin(vmin, VS[i].len[k]);
        }
    else for (int k = bk; k < bk + bl; k++) {
        double m = 0, q = 0;
        for (int64_t z = 0; z < O.nz; z++) m += LEN[z * KN + k], q += (double)LEN[z * KN + k] * LEN[z * KN + k];
        if (O.parts) {   /* the usual length: the median of the slices where the turn is whole; outside the block's edge, on in steps like the last two */
            int64_t n = 0;
            float *q_ = xm(4 * (size_t)O.nz);
            for (int64_t z = 0; z < O.nz; z++) if (LEN[z * KN + k] > 0) q_[n++] = LEN[z * KN + k];
            qsort(q_, (size_t)n, 4, cmpf);
            const double l = k <= KW && n ? (double)q_[n / 2] : k - bk > 1 ? (G.u0[k] - G.u0[k - 1]) + dmax(0, (G.u0[k] - G.u0[k - 1]) - (G.u0[k - 1] - G.u0[k - 2])) : O.core > 0 ? dmax(700, (double)PARTS[k] / (double)O.nz) : 6000;
            snprintf(TL_[k - bk], sizeof TL_[0], "turn %2d length %.0f, whole in %.2f of the slices, largest there %.0f\n", k - bk, l, (double)n / (double)O.nz, n ? (double)q_[n - 1] : 0);
            G.u0[k] = u, u += l, G.u0[k + 1] = u, free(q_);
            continue;
        }
        m /= (double)O.nz, sd = dmax(sd, sqrt(dmax(0, q / (double)O.nz - m * m)) / m);
        double lo = 1e30, hi = 0, st = 0;
        for (int64_t z = 0; z < O.nz; z++) { const double l = LEN[z * KN + k]; lo = dmin(lo, l), hi = dmax(hi, l); if (z) st = dmax(st, fabs(l - LEN[(z - 1) * KN + k])); }
        snprintf(TL_[k - bk], sizeof TL_[0], "turn %2d length %.0f, over z %.0f to %.0f, largest step between slices %.1f%s\n", k - bk, m, lo, hi, st, st > 30 ? " JUMPS: over the fold in some slices, into it in others" : "");
        G.u0[k] = u, u += m, G.u0[k + 1] = u;
    }
    if (O.shape != 3 && O.parts) carryall(&u);
    G.nu = (int64_t)(u / 8) + 40, G.nv = O.shape == 3 ? (int64_t)(vmax / 8) + 1 : O.nz / 8, G.mid = xm(12 * (size_t)(G.nu * G.nv));
    for (int64_t i = 0; i < 3 * G.nu * G.nv; i++) G.mid[i] = NAN;
    static const char *nm[10] = {"ct.u8", "u.f32", "v.f32", "depth.f32", "hinge.f32", "W.f32", "s.i32", "turn.i32", "flags.u8", "dmg.u8"};
    const int nf = O.dm > 0 ? 10 : 9;
    char p[1200];
    for (int i = 0; i < nf; i++) { snprintf(p, sizeof p, "%s/%s", argv[1], nm[i]); if (!(G.f[i] = fopen(p, "wb"))) return fprintf(stderr, "synscroll: no %s\n", p), 1; }
    for (int b = 0; b < NBX; b++) {
        static const char *bn[8] = {"ct.u8", "W.f32", "depth.f32", "flags.u8", "turn.i16", "dmg.u8", "thick.u8", "hinge.u8"};
        for (int k = 0; k < 3; k++) if (BX[b].o[k] < 0 || BX[b].o[k] + BX[b].s > (k ? O.n : O.nz)) return fprintf(stderr, "synscroll: box %d reaches outside\n", b), 2;
        snprintf(p, sizeof p, "%s/box%d", argv[1], b), mkdir(p, 0755);
        for (int k = 0; k < 8; k++) { snprintf(p, sizeof p, "%s/box%d/%s", argv[1], b, bn[k]); if (k == 5 && O.dm <= 0) { remove(p); continue; }   /* (an earlier run's) */ if (!(BX[b].f[k] = fopen(p, "wb"))) return fprintf(stderr, "synscroll: no %s\n", p), 1; }
    }
    if (O.shape == 3) {   /* the middle surface from the sections, straight between them */
        float (*pp)[3] = xm(12 * (size_t)(NTH * G.nv));
        for (int k = bk; k < bk + bl; k++) {
            for (int64_t i = 0; i < NTH * G.nv; i++) pp[i][0] = NAN;
            for (int64_t i = 0; i < NTH; i++) {
                const vsec *q = &VS[i];
                const double a = ((double)i + 0.5) / NTH * 2 * PI - PI, c = (double)O.n / 2;
                for (int32_t e = 0; e < q->nn; e++) {
                    const vnode *m = &q->nd[e];
                    const int64_t j = llround((double)m->v / 8);
                    if (m->k + K0 != k || m->v < 0 || fabs((double)m->v - (double)j * 8) > 0.8 || j >= G.nv) continue;
                    float *o = pp[i * G.nv + j];
                    o[0] = m->z, o[1] = (float)(c + m->r * sin(a)), o[2] = (float)(c + m->r * cos(a));
                }
            }
            for (int64_t j = (int64_t)ceil(G.u0[k] / 8); (double)j * 8 < G.u0[k + 1]; j++) {
                int64_t b = 0;
                while (b < NTH && VU[k * (NTH + 1) + b] <= (double)j * 8) b++;
                if (!b || b == NTH) continue;
                const float t = (float)(((double)j * 8 - VU[k * (NTH + 1) + b - 1]) / (VU[k * (NTH + 1) + b] - VU[k * (NTH + 1) + b - 1]));
                for (int64_t v = 0; v < G.nv; v++) for (int c = 0; c < 3; c++) G.mid[(v * G.nu + j) * 3 + c] = (1 - t) * pp[(b - 1) * G.nv + v][c] + t * pp[b * G.nv + v][c];
            }
        }
        free(pp);
    }
    if (FN.s) {
        const size_t m = (size_t)(FN.m * FN.m * FN.m);
        for (int k = 0; k < 3; k++) if (FN.o[k] < (k ? FM : 0) || FN.o[k] + FN.s + (k ? FM : 0) > (k ? O.n : O.nz)) return fprintf(stderr, "synscroll: the fine box reaches outside\n"), 2;
        FN.u = xm(4 * m), FN.v = xm(4 * m), FN.k = xm(4 * m), FN.f = calloc(m, 1), FN.sum = calloc((size_t)(FN.s * FN.s * FN.s), 8);
        for (size_t i = 0; i < m; i++) FN.k[i] = INT32_MIN, FN.u[i] = -1;
    }
    G.part = !O.whole && !O.truth && !FN.s && NBX;
    go(1), go(6);
    if (FN.s) {
        static const char *fn[5] = {"ct.u8", "fib.i32", "hv.u8", "turn.i16", "dir.i8"};
        snprintf(p, sizeof p, "%s/fine", argv[1]), mkdir(p, 0755);
        for (int k = 0; k < 5; k++) { snprintf(p, sizeof p, "%s/fine/%s", argv[1], fn[k]); if (!(FN.o_[k] = fopen(p, "wb"))) return fprintf(stderr, "synscroll: no %s\n", p), 1; }
        go(5);
        for (int k = 0; k < 5; k++) if (fclose(FN.o_[k])) return fprintf(stderr, "synscroll: fine: write error\n"), 1;
        snprintf(p, sizeof p, "%s/fine/ct96.u8", argv[1]);
        FILE *o = fopen(p, "wb");
        if (!o) return 1;
        for (int64_t i = 0; i < FN.s * FN.s * FN.s; i++) fputc((int)lrint(FN.sum[i] / 64), o);
        if (fclose(o)) return 1;
    }
    for (int b = 0; b < NBX; b++) for (int k = 0; k < 8; k++) if ((k != 5 || O.dm > 0) && fclose(BX[b].f[k])) return fprintf(stderr, "synscroll: box: write error\n"), 1;
    for (int i = 0; i < nf; i++) if (fclose(G.f[i])) return fprintf(stderr, "synscroll: %s: write error\n", nm[i]), 1;
    snprintf(p, sizeof p, "%s/mid.f32", argv[1]);
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(G.mid, 12, (size_t)(G.nu * G.nv), f) != (size_t)(G.nu * G.nv) || fclose(f)) return 1;
    snprintf(p, sizeof p, "%s/meta.txt", argv[1]);
    f = fopen(p, "w");
    const double np = (double)G.tot[0];
    for (int q = 0; q < 2; q++) {
        FILE *o = q ? stdout : f;
        fprintf(o, "shape %s seed %llu\nct %lld %lld %lld u8\ntruth %lld %lld %lld (even voxels)\nmid %lld %lld 3\n", O.shape == 1 ? "s" : O.shape == 2 ? "mild" : O.shape == 3 ? "v" : "none", (unsigned long long)O.seed / 1000,
                (long long)O.nz, (long long)O.n, (long long)O.n, (long long)O.nz / 2, (long long)O.n / 2, (long long)O.n / 2, (long long)G.nv, (long long)G.nu);
        if (O.parts && O.shape != 3) fprintf(o, "turns the scroll has %d, whole in half the slices or more %d\n", meant, KW - bk + 1);
        fprintf(o, "turns %d\nlength %.0f\nlength_varies_with_z %.4f (largest sd / mean over turns)\n", bl, u, sd);
        if (O.shape == 3) fprintf(o, "made air: ridge %lld, closed loop %lld, no line near %lld, no slope %lld\n", (long long)LC[0], (long long)LC[1], (long long)LC[2], (long long)LC[3]);
        if (O.shape == 3) fprintf(o, "height along the sheet %.0f to %.0f over a block %lld high\n", vmin, vmax, (long long)O.nz);
        if (G.part) fprintf(o, "(shares of the %d boxes and a margin, not of the whole block)\n", NBX);
        fprintf(o, "papyrus %.4f of the block; missing %.4f, closed loops made air %.5f, running back %.4f (of papyrus)\n", np / (G.part ? (double)G.seen : (double)(O.nz * O.n * O.n)), (double)G.tot[1] / np, (double)G.tot[2] / np, (double)G.tot[6] / np);
        if (CARRY) fprintf(o, "length along the sheet: carried from mid height, %.4f of nodes found nothing below them; %.4f of places without a length label (over 5 %% off); stretch against the slice's own, 50 90 99 %%: over 30 nodes %.1f %.1f %.1f, 120: %.1f %.1f %.1f, 480: %.1f %.1f %.1f %%\n", (double)FRESH / dmax(1, (double)FRN), (double)NOLAB[1] / dmax(1, (double)(NOLAB[0] + NOLAB[1])), STP[0][0], STP[0][1], STP[0][2], STP[1][0], STP[1][1], STP[1][2], STP[2][0], STP[2][1], STP[2][2]);
        fprintf(o, "free on both sides %.3f, touching on one %.3f, on both %.3f; lines dropped %lld; %s %.3f\n", (double)G.tot[3] / np, (double)G.tot[4] / np, (double)G.tot[5] / np, (long long)G.tot[7], O.split > 0 ? "layers apart" : "layers kept together where the paired block has them apart", (double)G.tot[8] / np);
        if (!q && O.shape != 3) for (int k = 0; k < bl; k++) fputs(TL_[k], o);
    }
    return fclose(f) != 0;
}
