/* sheets.c: the papyrus sheets of one crop, from that crop's voxels alone (sheets.h), and `mega sheets`, which runs it on a list of crops
   whose WSM tiles are files.

   WSM v2 gives each voxel a phase that grows by one turn a sheet, up to a constant a tile. The crop's 8 tiles are joined by one constant
   each (their overlaps' median differences, least squares), the phases' gradients on the band give the main normal n, and each whole turn
   is a height map h(u, v) along n, u across, v down z. A sheet is then moved to the CT's sheet centre along its own normal, its inner
   face is where the CT has fallen half way to the gap toward the umbilicus, and 17 layers one voxel apart are cut for the reader.
   Nothing outside the crop is read but the umbilicus, which gives the side.
   A folded crop (its main normal holds too little of the band) is worked on so over up to four planes, each with the band that lies along it.

   The steps and constants are those of the Python it replaces (scipy.ndimage's filters: 'reflect' borders, truncated at 4 sigma);
   nearest-pixel fills may take another of two pixels equally near. */
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "nt_data.h"
#include "mega.h"
#include "sheets.h"

const sheets_cfg SHEETS_DEFAULT = {.C = 288, .tiles = 8, .minarea = 5000, .join = 100, .norm = 90, .cross = 40, .fold = .6, .search = 6, .snap = 1, .split = 1};
const char *const SHEETS_WHY[] = {"ok", "empty", "nofield", "noband", "folded"};
enum { ND = 29, NCAND = 256 };   /* the CT's profile: -14..14 voxels */

struct sheets_work {
    sheets_cfg c;
    float *F[8];                      /* unused below 193 */
    float *ph, *g3, *t3, *pf;         /* [n^3] the joined phase, smoothed; the phase on the (h, v, u) grid */
    double *acc, *wac;
    uint8_t *spr;
    uint8_t *bd, *bf, *own;           /* own: a folded crop's band voxels by frame (.split) */
    float *a, *b, *d, *e, *S, *line;  /* 2D scratch [C^2], the profile [ND][n^2] */
    float *P, *N, *q0, *q1;
    uint8_t *m, *m0, *m1;
    int *lab, *st, *ny, *nx, *jy;
    float *sel;
};
static double SX(const char *n, double d) { const char *v = getenv(n); return v ? atof(v) : d; }   /* (experiment) */
static void *xm(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) fprintf(stderr, "mega sheets: out of memory\n"), exit(1);
    return p;
}
sheets_work *sheets_work_new(const sheets_cfg *c)
{
    sheets_work *w = calloc(1, sizeof *w);
    w->c = *c;
    if (!w->c.G) w->c.G = c->C;
    const size_t C = (size_t)c->C, G = (size_t)w->c.G, C2 = G * G, g = G / 2, n = C / 2, n3 = n * n * n, nh = (size_t)(2 * (int)(c->C * .8) / 2 + 2);
    w->ph = xm(4 * n3), w->g3 = xm(4 * n3), w->t3 = xm(4 * n3), w->acc = xm(8 * n3), w->wac = xm(8 * n3), w->bd = xm(n3), w->spr = calloc(n3, 1);
    w->pf = xm(4 * nh * g * g), w->bf = xm(nh * g * g), w->own = c->split ? xm(n3) : nullptr;
    w->a = xm(4 * C2), w->b = xm(4 * C2), w->d = xm(4 * C2), w->e = xm(4 * C2), w->S = xm(4 * ND * g * g), w->line = xm(sizeof(float) * (3 * G + 256));
    w->P = xm(12 * C2), w->N = xm(12 * C2), w->q0 = xm(4 * C2), w->q1 = xm(4 * C2);
    w->m = xm(C2), w->m0 = xm(C2), w->m1 = xm(C2);
    w->lab = xm(sizeof(int) * C2), w->st = xm(sizeof(int) * C2), w->ny = xm(sizeof(int) * C2), w->nx = xm(sizeof(int) * C2), w->jy = xm(sizeof(int) * C2);
    w->sel = xm(4 * (nh * g * g / 9 + n3 / 4 + C2));
    return w;
}
void sheets_work_free(sheets_work *w)
{
    if (!w) return;
    free(w->spr), free(w->ph), free(w->g3), free(w->t3), free(w->acc), free(w->wac), free(w->bd), free(w->pf), free(w->bf), free(w->own), free(w->a), free(w->b), free(w->d), free(w->e);
    free(w->S), free(w->line), free(w->P), free(w->N), free(w->q0), free(w->q1), free(w->m), free(w->m0), free(w->m1), free(w->lab), free(w->st), free(w->ny);
    free(w->nx), free(w->jy), free(w->sel), free(w);
}
void sheets_free(sheet *s, int n)
{
    for (int i = 0; i < n; i++) free(s[i].img), free(s[i].m), free(s[i].f), free(s[i].cap), free(s[i].P), free(s[i].N);
    free(s);
}

/* the sheets of a crop are heights over one plane, so two of them meet a pixel's column at about the same place: the distance there is the
   other's face's, along its own normal */
void sheets_caps(sheet *s, int n, int C)
{
    const int64_t C2 = (int64_t)C * C;
    for (int i = 0; i < n; i++) {
        float *c = s[i].cap = xm(sizeof(float) * 2 * (size_t)C2);
        for (int64_t k = 0; k < 2 * C2; k++) c[k] = SHEET_NOCAP;
        for (int j = 0; j < n; j++) {
            if (j == i || s[i].fr != s[j].fr) continue;   /* (a pixel is the same column in one frame only) */
            const sheet *a = s + i, *b = s + j;
            for (int64_t k = 0; k < C2; k++) {
                if (!a->m[k] || !b->m[k]) continue;
                float d = 0;
                for (int e = 0; e < 3; e++) {
                    const int64_t q = e * C2 + k;
                    d += (b->P[q] + b->N[q] * b->f[k] - a->P[q] - a->N[q] * a->f[k]) * b->N[q];
                }
                float *t = d < 0 ? c + k : c + C2 + k;
                *t = fminf(*t, fabsf(d) / 2);
            }
        }
    }
}

/* ---- filters ---- */
static int kern(double sigma, double trunc, float *k)   /* k[0..r]: a half of the normalised window */
{
    const int r = (int)(trunc * sigma + .5);
    double s = 0, v[64];
    for (int i = 0; i <= r; i++) v[i] = exp(-.5 * i * i / (sigma * sigma)), s += i ? 2 * v[i] : v[i];
    for (int i = 0; i <= r; i++) k[i] = (float)(v[i] / s);
    return r;
}
static int refl(int i, int n)   /* d c b a | a b c d | d c b a */
{
    while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i;
    return i;
}
/* rows of w values, n of them, s apart: out = the window over the rows */
static void gcol(const float *x, float *y, int n, int64_t s, int w, const float *k, int r)
{
    for (int i = 0; i < n; i++) {
        float *o = y + i * s;
        const float *c = x + i * s;
        for (int j = 0; j < w; j++) o[j] = k[0] * c[j];
        for (int q = 1; q <= r; q++) {
            const float *a = x + refl(i - q, n) * s, *b = x + refl(i + q, n) * s, kq = k[q];
            for (int j = 0; j < w; j++) o[j] += kq * (a[j] + b[j]);
        }
    }
}
static void grow(const float *x, float *y, int n, const float *k, int r, float *line)   /* along one row */
{
    float *l = line + r;
    memcpy(l, x, sizeof(float) * (size_t)n);
    for (int i = 1; i <= r; i++) l[-i] = x[refl(-i, n)], l[n - 1 + i] = x[refl(n - 1 + i, n)];
    for (int i = 0; i < n; i++) y[i] = k[0] * l[i];
    for (int q = 1; q <= r; q++) {
        const float kq = k[q];
        for (int i = 0; i < n; i++) y[i] += kq * (l[i - q] + l[i + q]);
    }
}
static void gauss2(const float *x, float *y, int h, int w, double sigma, double trunc, float *tmp, float *line)
{
    float k[64];
    const int r = kern(sigma, trunc, k);
    gcol(x, tmp, h, w, w, k, r);
    for (int i = 0; i < h; i++) grow(tmp + (int64_t)i * w, y + (int64_t)i * w, w, k, r, line);
}
static void gauss3(const float *x, float *y, int n, double sigma, float *tmp, float *line)
{
    float k[64];
    const int r = kern(sigma, 4, k);
    const int64_t n2 = (int64_t)n * n;
    gcol(x, y, n, n2, (int)n2, k, r);
    for (int z = 0; z < n; z++) gcol(y + z * n2, tmp + z * n2, n, n, n, k, r);
    for (int64_t i = 0; i < n2; i++) grow(tmp + i * n, y + i * n, n, k, r, line);
}
static float kth(float *a, int64_t n, int64_t k)   /* the k-th smallest; a is reordered */
{
    int64_t lo = 0, hi = n - 1;
    while (lo < hi) {
        const float p = a[(lo + hi) / 2];
        int64_t i = lo, j = hi;
        while (i <= j) {
            while (a[i] < p) i++;
            while (a[j] > p) j--;
            if (i <= j) { const float t = a[i]; a[i++] = a[j], a[j--] = t; }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    return a[k];
}
static float median(float *a, int64_t n) { return n % 2 ? kth(a, n, n / 2) : (kth(a, n, n / 2 - 1) + kth(a, n, n / 2)) / 2; }
static double percentile(float *a, int64_t n, double q)
{
    const double v = q / 100 * (double)(n - 1);
    const int64_t i = (int64_t)v, j = i + 1 < n ? i + 1 : i;
    const double x = kth(a, n, i), y = kth(a, n, j);
    return x + (v - (double)i) * (y - x);
}
static void medfilt(const float *x, float *y, int h, int w, int size)
{
    float b[81];
    const int r = size / 2;
    for (int i = 0; i < h; i++)
        for (int j = 0; j < w; j++) {
            int n = 0;
            for (int p = -r; p <= r; p++) {
                const float *l = x + (int64_t)refl(i + p, h) * w;
                for (int q = -r; q <= r; q++) b[n++] = l[j >= r && j < w - r ? j + q : refl(j + q, w)];
            }
            y[(int64_t)i * w + j] = kth(b, n, n / 2);
        }
}
/* the nearest set pixel of each (itself where set) into ny, nx; 0: none is set */
static int nearest(sheets_work *w, const uint8_t *m, int h, int wd)
{
    int *ny = w->ny, *nx = w->nx, *up = w->jy, any = 0, v[512];
    double z[513];
    for (int x = 0; x < wd; x++) {   /* the nearest in the column */
        int l = -1;
        for (int y = 0; y < h; y++) {
            if (m[(int64_t)y * wd + x]) l = y, any = 1;
            up[(int64_t)y * wd + x] = l;
        }
        l = -1;
        for (int y = h - 1; y >= 0; y--) {
            const int64_t i = (int64_t)y * wd + x;
            if (m[i]) l = y;
            if (up[i] < 0 || (l >= 0 && l - y < y - up[i])) up[i] = l;
        }
    }
    if (!any) return 0;
    for (int y = 0; y < h; y++) {   /* the lower envelope of the row's parabolas */
        const int *u = up + (int64_t)y * wd;
        int k = -1;
        for (int x = 0; x < wd; x++) {
            if (u[x] < 0) continue;
            const double f = (double)(u[x] - y) * (u[x] - y) + (double)x * x;
            double s = -1e30;
            while (k >= 0) {
                const int p = v[k];
                s = (f - ((double)(u[p] - y) * (u[p] - y) + (double)p * p)) / (2.0 * (x - p));
                if (s > z[k]) break;
                k--;
            }
            if (k < 0) s = -1e30;
            v[++k] = x, z[k] = s, z[k + 1] = 1e30;
        }
        for (int x = 0, q = 0; x < wd; x++) {
            while (z[q + 1] < x) q++;
            ny[(int64_t)y * wd + x] = u[v[q]], nx[(int64_t)y * wd + x] = v[q];
        }
    }
    return 1;
}
/* x with every pixel off the mask the nearest one's on it */
static void fillnear(sheets_work *w, float *x, const uint8_t *m, int h, int wd, float *tmp)
{
    if (!nearest(w, m, h, wd)) return;
    const int64_t n = (int64_t)h * wd;
    for (int64_t i = 0; i < n; i++) tmp[i] = x[(int64_t)w->ny[i] * wd + w->nx[i]];
    memcpy(x, tmp, sizeof(float) * (size_t)n);
}
static void morph(const uint8_t *a, uint8_t *b, int n, int dil)   /* the 4-neighbour cross; 0 outside */
{
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            const int64_t i = (int64_t)y * n + x;
            const int u = y ? a[i - n] : 0, d = y < n - 1 ? a[i + n] : 0, l = x ? a[i - 1] : 0, r = x < n - 1 ? a[i + 1] : 0;
            b[i] = (uint8_t)(dil ? a[i] | u | d | l | r : a[i] & u & d & l & r);
        }
}
/* the 4-connected component from pixel i of the pixels that are v in m and unlabelled, given label l; its size */
static int flood(sheets_work *w, const uint8_t *m, int n, int i, int v, int l)
{
    int *st = w->st, *lab = w->lab, k = 0, c = 0;
    st[k++] = i, lab[i] = l;
    while (k) {
        const int p = st[--k], y = p / n, x = p % n, q[4] = {y ? p - n : -1, y < n - 1 ? p + n : -1, x ? p - 1 : -1, x < n - 1 ? p + 1 : -1};
        c++;
        for (int j = 0; j < 4; j++)
            if (q[j] >= 0 && !lab[q[j]] && m[q[j]] == v) lab[q[j]] = l, st[k++] = q[j];
    }
    return c;
}
/* linear upsampling h x w -> n x n of a grid whose sample i lies at a i + b of the output's */
static void upsample(const float *x, int w, float *y, int n, int grid, int nout)
{
    int i0[512];
    float f[512];
    for (int i = 0; i < n; i++) {
        double p = grid ? (i + .5) * w / nout - .5 : i * (double)(w - 1) / (nout - 1);
        p = p < 0 ? 0 : p > w - 1 ? w - 1 : p;
        i0[i] = (int)p > w - 2 ? w - 2 : (int)p, f[i] = (float)(p - i0[i]);
    }
    for (int i = 0; i < n; i++) {
        const float *a = x + (int64_t)i0[i] * w, *b = a + w, g = f[i];
        for (int j = 0; j < n; j++) {
            const int q = i0[j];
            const float t = a[q] + f[j] * (a[q + 1] - a[q]), u = b[q] + f[j] * (b[q + 1] - b[q]);
            y[(int64_t)i * n + j] = t + g * (u - t);
        }
    }
}
/* trilinear at p (z y x), every coordinate in [0, n - 1] */
#define TRI(T, name)                                                                                                                       \
    static inline float name(const T *v, int n, float pz, float py, float px)                                                              \
    {                                                                                                                                      \
        int z = (int)pz, y = (int)py, x = (int)px;                                                                                         \
        z = z > n - 2 ? n - 2 : z, y = y > n - 2 ? n - 2 : y, x = x > n - 2 ? n - 2 : x;                                                   \
        const float fz = pz - (float)z, fy = py - (float)y, fx = px - (float)x;                                                            \
        const T *a = v + ((int64_t)z * n + y) * n + x, *b = a + n, *c = a + (int64_t)n * n, *d = c + n;                                    \
        const float a0 = (float)a[0], b0 = (float)b[0], c0 = (float)c[0], d0 = (float)d[0];                                                \
        const float A = a0 + fx * ((float)a[1] - a0), Bb = b0 + fx * ((float)b[1] - b0), Cc = c0 + fx * ((float)c[1] - c0),                \
                    D = d0 + fx * ((float)d[1] - d0), E = A + fy * (Bb - A), F = Cc + fy * (D - Cc);                                       \
        return E + fz * (F - E);                                                                                                           \
    }
TRI(uint8_t, tri8)
TRI(float, trif)

/* ---- small linear algebra ---- */
static void jacobi(double *a, double *v, int n)   /* symmetric a [n][n] -> its eigenvalues on the diagonal, eigenvectors in v's columns */
{
    for (int i = 0; i < n * n; i++) v[i] = i % (n + 1) == 0;
    for (int s = 0; s < 60; s++) {
        double off = 0, dia = 0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) *(i == j ? &dia : &off) += a[i * n + j] * a[i * n + j];
        if (off <= 1e-30 * dia) break;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++) {
                const double g = a[p * n + q];
                if (fabs(g) < 1e-300) continue;
                const double th = (a[q * n + q] - a[p * n + p]) / (2 * g), t = (th < 0 ? -1 : 1) / (fabs(th) + sqrt(th * th + 1)), c = 1 / sqrt(t * t + 1), d = t * c;
                for (int i = 0; i < n; i++) { const double x = a[i * n + p], y = a[i * n + q]; a[i * n + p] = c * x - d * y, a[i * n + q] = d * x + c * y; }
                for (int i = 0; i < n; i++) { const double x = a[p * n + i], y = a[q * n + i]; a[p * n + i] = c * x - d * y, a[q * n + i] = d * x + c * y; }
                for (int i = 0; i < n; i++) { const double x = v[i * n + p], y = v[i * n + q]; v[i * n + p] = c * x - d * y, v[i * n + q] = d * x + c * y; }
            }
    }
}
/* ---- the tiles joined: w->ph (turns), w->bd, on the crop's 2-voxel grid; 0: too few overlaps agree ---- */
static int join(sheets_work *w, const sheets_tile t[8])
{
    const int C = w->c.C, n = C / 2, H = SHEET_HALF, s = (C - SHEET_TILE) / 2, J = w->c.join;
    const int64_t n3 = (int64_t)n * n * n, H3 = (int64_t)H * H * H;
    if (C == SHEET_TILE) {
        for (int64_t i = 0; i < H3; i++) w->ph[i] = (float)t[0].ph[i] / 2048;
        memcpy(w->bd, t[0].bd, (size_t)H3);
        return 1;
    }
    double A[64] = {0}, b[8] = {0}, V[64], of[8] = {0};
    int np = 0;
    static const int HB = 1 << 17;
    int64_t *hist = calloc((size_t)HB, sizeof *hist);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < i; j++) {
            if (!sheets_uses(&w->c, i) || !sheets_uses(&w->c, j)) continue;
            int lo[3], hi[3];
            const int di[3] = {(i >> 2 & 1) * s, (i >> 1 & 1) * s, (i & 1) * s}, dj[3] = {(j >> 2 & 1) * s, (j >> 1 & 1) * s, (j & 1) * s};
            for (int a = 0; a < 3; a++) lo[a] = di[a] > dj[a] ? di[a] : dj[a], hi[a] = (di[a] < dj[a] ? di[a] : dj[a]) + H;
            int64_t c = 0;
            int mn = HB, mx = 0;
            for (int z = lo[0]; z < hi[0]; z++)
                for (int y = lo[1]; y < hi[1]; y++) {
                    const int64_t pi = ((int64_t)(z - di[0]) * H + y - di[1]) * H - di[2], pj = ((int64_t)(z - dj[0]) * H + y - dj[1]) * H - dj[2];
                    for (int x = lo[2]; x < hi[2]; x++)
                        if (t[i].bd[pi + x] > J && t[j].bd[pj + x] > J && t[i].fg[pi + x] && t[j].fg[pj + x]) {
                            const int d = t[i].ph[pi + x] - t[j].ph[pj + x] + HB / 2;
                            hist[d]++, c++, mn = d < mn ? d : mn, mx = d > mx ? d : mx;
                        }
                }
            if (c >= 300) {
                int64_t k = 0, near = 0;
                int m0 = -1, m1 = -1;
                for (int d = mn; d <= mx && m1 < 0; d++) {
                    k += hist[d];
                    if (m0 < 0 && k > (c - 1) / 2) m0 = d;
                    if (k > c / 2) m1 = d;
                }
                const double q = (m0 + m1) * .5;
                for (int d = mn; d <= mx; d++)
                    if (fabs(d - q) < .25 * 2048) near += hist[d];
                const double f = (double)near / (double)c, wt = (double)c * f * f * f * f, v = (q - HB / 2) / 2048;   /* (its weight squared) */
                A[i * 8 + i] += wt, A[j * 8 + j] += wt, A[i * 8 + j] -= wt, A[j * 8 + i] -= wt, b[i] += wt * v, b[j] -= wt * v, np++;
            }
            if (c) memset(hist + mn, 0, sizeof *hist * (size_t)(mx - mn + 1));
        }
    free(hist);
    if (np < 3) return 0;
    jacobi(A, V, 8);   /* least squares, the constants no pair ties at zero mean */
    double top = 0;
    for (int e = 0; e < 8; e++) top = fmax(top, A[e * 9]);
    for (int e = 0; e < 8; e++) {
        if (A[e * 9] <= 1e-10 * top) continue;
        double p = 0;
        for (int i = 0; i < 8; i++) p += V[i * 8 + e] * b[i];
        for (int i = 0; i < 8; i++) of[i] += V[i * 8 + e] * p / A[e * 9];
    }
    double h[SHEET_HALF];
    for (int i = 0; i < H; i++) h[i] = .5 - .5 * cos(2 * M_PI * (i + 1) / 97);
    memset(w->acc, 0, sizeof(double) * (size_t)n3), memset(w->wac, 0, sizeof(double) * (size_t)n3), memset(w->bd, 0, (size_t)n3);
    for (int i = 0; i < 8; i++)
        for (int z = 0; z < H && sheets_uses(&w->c, i); z++)
            for (int y = 0; y < H; y++) {
                const int64_t q = ((int64_t)z * H + y) * H, p = ((int64_t)(z + (i >> 2 & 1) * s) * n + y + (i >> 1 & 1) * s) * n + (i & 1) * s;
                const double hh = h[z] * h[y];
                for (int x = 0; x < H; x++) {
                    const double g = t[i].fg[q + x] ? hh * h[x] + 1e-4 : 0;
                    w->acc[p + x] += g * (t[i].ph[q + x] / 2048. - of[i]), w->wac[p + x] += g;
                    if (t[i].bd[q + x] > w->bd[p + x]) w->bd[p + x] = t[i].bd[q + x];
                }
            }
    for (int64_t i = 0; i < n3; i++) w->ph[i] = (float)(w->acc[i] / fmax(w->wac[i], 1e-6));
    memset(w->spr, 0, (size_t)n3);
    const double rob = SX("SX_ROB", 0);
    for (int z = 0; z < n; z++)
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++) {
                const int64_t p = ((int64_t)z * n + y) * n + x;
                double v[8], g[8], gb = 0, vb = 0, sp = 0, a = 0, c = 0;
                int m = 0;
                for (int i = 0; i < 8; i++) {
                    const int q[3] = {z - (i >> 2 & 1) * s, y - (i >> 1 & 1) * s, x - (i & 1) * s};
                    if (!sheets_uses(&w->c, i) || q[0] < 0 || q[1] < 0 || q[2] < 0 || q[0] >= H || q[1] >= H || q[2] >= H) continue;
                    const int64_t e = ((int64_t)q[0] * H + q[1]) * H + q[2];
                    if (!t[i].fg[e]) continue;
                    v[m] = t[i].ph[e] / 2048. - of[i], g[m] = h[q[0]] * h[q[1]] * h[q[2]] + 1e-4;
                    if (g[m] > gb) gb = g[m], vb = v[m];
                    m++;
                }
                for (int i = 0; i < m; i++) {
                    const double d = fabs(v[i] - vb);
                    if (g[i] > .1 * gb && d > sp) sp = d;
                    if (d < rob) a += g[i] * v[i], c += g[i];
                }
                w->spr[p] = (uint8_t)fmin(255, 100 * sp);
                if (rob > 0 && c > 0) w->ph[p] = (float)(a / c);
            }
    for (int i = 0; i < 8; i++)   /* a corner no tile sees: no band, the phase of the nearest voxel one does see (the filters reach over the edge) */
        for (int z = 0; z < s && !sheets_uses(&w->c, i); z++)
            for (int y = 0; y < s; y++)
                for (int x = 0; x < s; x++) {
                    /* (z, y, x: how far from the crop's corner i; the first seen voxel along the axis with least to go) */
                    int q[3] = {z, y, x}, a = z >= y && z >= x ? 0 : y >= x ? 1 : 2, r[3];
                    int64_t to = 0, from = 0;
                    for (int d = 0; d < 3; d++) r[d] = i >> (2 - d) & 1 ? n - 1 - q[d] : q[d], to = to * n + r[d];
                    q[a] = s;
                    for (int d = 0; d < 3; d++) r[d] = i >> (2 - d) & 1 ? n - 1 - q[d] : q[d], from = from * n + r[d];
                    w->ph[to] = w->ph[from], w->bd[to] = 0;
                }
    return 1;
}

/* ---- one sheet ---- */
typedef struct { float n[3], r[3], c[3]; } frame;
/* the surface of a height map h [C^2]: its points P (crop voxels) and unit normals N, every step-th pixel */
static void surface(sheets_work *w, const float *h, const frame *f, int step, float *P, float *N)
{
    const int C = w->c.G, n = C / step;
    const int64_t n2 = (int64_t)n * n;
    float *g = w->e;
    gauss2(h, g, C, C, 4, 4, w->q1, w->line);
    const float mid = (float)C / 2 - .5f, cm = (float)w->c.C / 2 - .5f;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            const int y = i * step, x = j * step, y0 = y ? y - 1 : y, y1 = y < C - 1 ? y + 1 : y, x0 = x ? x - 1 : x, x1 = x < C - 1 ? x + 1 : x;
            const float hv = (g[(int64_t)y1 * C + x] - g[(int64_t)y0 * C + x]) / (float)(y1 - y0), hu = (g[(int64_t)y * C + x1] - g[(int64_t)y * C + x0]) / (float)(x1 - x0);
            const float u = (float)x - mid, v = (float)y - mid, z = h[(int64_t)y * C + x], l = 1 / sqrtf(1 + hv * hv + hu * hu);
            const int64_t q = (int64_t)i * n + j;
            for (int a = 0; a < 3; a++) P[a * n2 + q] = cm + f->c[a] * u + f->r[a] * v + f->n[a] * z, N[a * n2 + q] = (f->n[a] - f->r[a] * hv - f->c[a] * hu) * l;
        }
}
static int inside(const float p[3], float e, int C)
{
    const float hi = (float)(C - 1) - e;
    return p[0] >= e && p[1] >= e && p[2] >= e && p[0] <= hi && p[1] <= hi && p[2] <= hi;
}
/* the per-pixel field x [n^2] (n = C / 2) made whole and smooth: filled off the mask, every 4th pixel's 9 x 9 median, linear between */
static void smoothfield(sheets_work *w, float *x, const uint8_t *m, float *out)
{
    const int C = w->c.G, n = C / 2, k = (n + 3) / 4;
    fillnear(w, x, m, n, n, w->q0);
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++) w->q0[i * k + j] = x[(int64_t)(4 * i) * n + 4 * j];
    medfilt(w->q0, w->q1, k, k, 9);
    upsample(w->q1, k, out, C, 0, 8 * k);
}
/* the height map h [C^2], valid where m: the finished sheet, 0 if too little is left */
static int finish(sheets_work *w, const uint8_t *ct, const frame *f, float *h, uint8_t *m, int k, int rank, sheet *out)
{
    const int C = w->c.G, CC = w->c.C, n = C / 2, MA = w->c.minarea;
    const int64_t C2 = (int64_t)C * C, n2 = (int64_t)n * n;
    /* the largest piece of the opened mask, its holes filled */
    morph(m, w->m0, C, 0), morph(w->m0, w->m1, C, 0), morph(w->m1, w->m0, C, 1), morph(w->m0, w->m1, C, 1);
    memset(w->lab, 0, sizeof(int) * (size_t)C2);
    int nl = 0, best = 0, bs = 0;
    static thread_local int sz[4096];
    for (int i = 0; i < C2; i++)
        if (w->m1[i] && !w->lab[i]) {
            const int c = flood(w, w->m1, C, i, 1, ++nl);
            if (nl < 4096) sz[nl] = c;
            if (c > bs) bs = c, best = nl;
        }
    for (int j = 0; j < rank && bs; j++) {
        sz[best] = 0, bs = 0;
        for (int l = 1; l <= nl && l < 4096; l++)
            if (sz[l] > bs) bs = sz[l], best = l;
    }
    if (!bs || bs < MA) return 0;
    for (int64_t i = 0; i < C2; i++) m[i] = w->lab[i] == best;
    memset(w->lab, 0, sizeof(int) * (size_t)C2);
    for (int i = 0; i < C; i++) {
        const int e[4] = {i, (C - 1) * C + i, i * C, i * C + C - 1};
        for (int j = 0; j < 4; j++)
            if (!m[e[j]] && !w->lab[e[j]]) flood(w, m, C, e[j], 0, 1);
    }
    for (int64_t i = 0; i < C2; i++) m[i] = !w->lab[i];
    /* smoothed over the mask */
    for (int64_t i = 0; i < C2; i++) w->a[i] = m[i], w->b[i] = m[i] && isfinite(h[i]) ? h[i] : 0;
    gauss2(w->a, w->d, C, C, 3, 4, w->q1, w->line), gauss2(w->b, w->e, C, C, 3, 4, w->q1, w->line);
    for (int64_t i = 0; i < C2; i++) h[i] = w->e[i] / fmaxf(w->d[i], 1e-3f);
    fillnear(w, h, m, C, C, w->q0);
    /* the CT along the normal at every second pixel, each depth smoothed over the sheet */
    surface(w, h, f, 2, w->P, w->N);
    uint8_t *m2 = w->m0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) m2[(int64_t)i * n + j] = m[(int64_t)(2 * i) * C + 2 * j];
    for (int q = 0; q < ND; q++) {
        const float d = (float)(q - ND / 2);
        for (int64_t i = 0; i < n2; i++) {
            const float p[3] = {w->P[i] + w->N[i] * d, w->P[n2 + i] + w->N[n2 + i] * d, w->P[2 * n2 + i] + w->N[2 * n2 + i] * d};
            const int ok = m2[i] && inside(p, 0, CC);
            w->a[i] = (float)ok, w->b[i] = ok ? tri8(ct, CC, p[0], p[1], p[2]) : 0;
        }
        gauss2(w->a, w->d, n, n, 4, 3, w->q1, w->line), gauss2(w->b, w->e, n, n, 4, 3, w->q1, w->line);
        for (int64_t i = 0; i < n2; i++) w->S[q * n2 + i] = w->e[i] / fmaxf(w->d[i], .02f);
    }
    /* its centre: the brightest within the search; its inner face: half way down to the darkest of the next 8 voxels inward */
    float *pk = w->a, *fa = w->b;
    int64_t nm = 0;
    for (int64_t i = 0; i < n2; i++) {
        const float *S = w->S + i;
        int b = ND / 2 - w->c.search, e = -1;
        for (int q = b + 1; q <= ND / 2 + w->c.search; q++)
            if (S[q * n2] > S[b * n2]) b = q;
        const float top = S[b * n2], s0 = S[(b - 1) * n2], s2 = S[(b + 1) * n2], den = s0 - 2 * top + s2;
        const int last = b + 8 < ND - 1 ? b + 8 : ND - 1;
        float low = top;
        for (int q = b; q <= last; q++) low = fminf(low, S[q * n2]);
        const float hf = (top + low) / 2;
        for (int q = b; q <= last && e < 0; q++)
            if (S[q * n2] <= hf) e = q;
        const float o = den < -1e-3f ? fminf(fmaxf(.5f * (s0 - s2) / den, -.5f), .5f) : 0;
        pk[i] = (float)(b - ND / 2) + o;
        if (e > 0) {
            const float a1 = S[e * n2], a0 = S[(e - 1) * n2];
            fa[i] = (float)(e - ND / 2) - (hf - a1) / fmaxf(a0 - a1, 1e-3f);
        } else fa[i] = pk[i] + 3;
        if (m2[i]) w->sel[nm++] = top - low;
    }
    out->con = nm ? median(w->sel, nm) : 0, out->cap = nullptr;
    float *mv = w->d, *face = xm(sizeof(float) * (size_t)C2);
    smoothfield(w, pk, m2, mv), smoothfield(w, fa, m2, face);
    if (w->c.snap)
        for (int64_t i = 0; i < C2; i++) h[i] += mv[i], face[i] -= mv[i];
    float *P = xm(sizeof(float) * 3 * (size_t)C2), *N = xm(sizeof(float) * 3 * (size_t)C2);
    surface(w, h, f, 1, P, N);
    int area = 0;
    nm = 0;
    for (int64_t i = 0; i < C2; i++) {
        const float p[3] = {P[i], P[C2 + i], P[2 * C2 + i]};
        m[i] = m[i] && inside(p, 4, CC);
        if (m[i]) area++, w->sel[nm++] = mv[i];
    }
    if (area < MA || !area) return free(face), free(P), free(N), 0;
    /* the layers, mirrored about the mask's edge outside it */
    uint8_t *img = xm((size_t)(SHEET_LAYERS * C2)), *mk = xm((size_t)C2);
    float *t = w->a;
    nearest(w, m, C, C);
    for (int y = 0; y < C; y++)
        for (int x = 0; x < C; x++) {
            const int64_t i = (int64_t)y * C + x;
            int a = 2 * w->ny[i] - y, b = 2 * w->nx[i] - x;
            a = a < 0 ? 0 : a > C - 1 ? C - 1 : a, b = b < 0 ? 0 : b > C - 1 ? C - 1 : b;
            w->st[i] = m[(int64_t)a * C + b] ? a * C + b : w->ny[i] * C + w->nx[i];
        }
    const float hi = (float)(CC - 1);
    for (int q = 0; q < SHEET_LAYERS; q++) {
        const float d = (float)(SHEET_LAYERS / 2 - q);
        for (int64_t i = 0; i < C2; i++)
            if (m[i]) t[i] = tri8(ct, CC, fminf(fmaxf(P[i] + N[i] * d, 0), hi), fminf(fmaxf(P[C2 + i] + N[C2 + i] * d, 0), hi), fminf(fmaxf(P[2 * C2 + i] + N[2 * C2 + i] * d, 0), hi));
        uint8_t *o = img + q * C2;
        for (int64_t i = 0; i < C2; i++) o[i] = (uint8_t)fminf(fmaxf(t[w->st[i]] + .5f, 0), 255);
    }
    memcpy(mk, m, (size_t)C2);
    out->k = k, out->fr = 0, out->area = area, out->shift = median(w->sel, nm), out->img = img, out->m = mk, out->f = face, out->P = P, out->N = N;
    return 1;
}
/* the sheets as heights over the plane of normal nv (toward the umbilicus), appended to *out: the phase in g3, turns from c0, rising along
   s2 nv; bd the band. 0: the plane lies flat in z, or is outside the crop */
static void *xmr(void *p, size_t n)
{
    p = realloc(p, n);
    if (!p) fprintf(stderr, "mega sheets: out of memory\n"), exit(1);
    return p;
}
static int plane(sheets_work *w, const uint8_t *ct, const uint8_t *bd, const double nv[3], double c0, double s2, int fr, sheet **out, int *nout)
{
    const int CC = w->c.C, nc = CC / 2, C = w->c.G, n = C / 2, MA = w->c.minarea;
    const int64_t n2 = (int64_t)n * n;
    double r[3] = {1 - nv[0] * nv[0], -nv[0] * nv[1], -nv[0] * nv[2]};
    const double rl = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    if (rl < .3) return 0;
    for (int d = 0; d < 3; d++) r[d] /= rl;
    const double cc[3] = {r[1] * nv[2] - r[2] * nv[1], r[2] * nv[0] - r[0] * nv[2], r[0] * nv[1] - r[1] * nv[0]};
    frame f;
    for (int d = 0; d < 3; d++) f.n[d] = (float)nv[d], f.r[d] = (float)r[d], f.c[d] = (float)cc[d];
    /* the phase and band on the frame's grid: heights 2 voxels apart, every second pixel */
    const int h0 = -(int)(CC * .8), nh = (2 * -h0 + 2) / 2;
    int64_t ns = 0;
    const int pieces = (int)SX("SX_PIECES", 1);
    const float cut = (float)SX("SX_CUT", 3);
    for (int i = 0; i < nh; i++) {
        const float x = (float)(h0 + 2 * i);
        for (int v = 0; v < n; v++)
            for (int u = 0; u < n; u++) {
                const float U = (float)(2 * u + 1 - n), V = (float)(2 * v + 1 - n);
                float p[3];
                for (int d = 0; d < 3; d++) p[d] = (f.c[d] * U + f.r[d] * V + ((float)nc - .5f) + f.n[d] * x - .5f) / 2;
                const int64_t q = (i * (int64_t)n + v) * n + u;
                if (inside(p, 0, nc)) {
                    w->pf[q] = (trif(w->g3, nc, p[0], p[1], p[2]) - (float)c0) * (float)s2, w->bf[q] = (uint8_t)tri8(bd, nc, p[0], p[1], p[2]);
                    if (i % 2 == 0 && v % 3 == 0 && u % 3 == 0) w->sel[ns++] = w->pf[q];
                } else w->pf[q] = 1e9f, w->bf[q] = 0;   /* (outside the crop) */
            }
    }
    if (!ns) return 0;
    const int klo = (int)ceil(percentile(w->sel, ns, 1)), khi = (int)floor(percentile(w->sel, ns, 99));
    sheet *S = *out = xmr(*out, sizeof *S * (size_t)(*nout + (khi >= klo ? khi - klo + 1 : 1) * (size_t)pieces));
    int nsh = *nout;
    float *h = xm(sizeof(float) * (size_t)((int64_t)C * C)), *hq = xm(sizeof(float) * (size_t)n2), *hm = xm(sizeof(float) * (size_t)n2);
    uint8_t *mq = xm((size_t)n2), *ms = xm((size_t)((int64_t)C * C));
    float *hs = xm(sizeof(float) * (size_t)((int64_t)C * C));
    for (int k = klo; k <= khi; k++) {
        const float fk = (float)k;
        int64_t c = 0;
        for (int64_t q = 0; q < n2; q++) {   /* the upward crossing where the band is brightest */
            int b = w->c.cross, at = -1;
            for (int i = 0; i + 1 < nh; i++) {
                const float a0 = w->pf[i * n2 + q], a1 = w->pf[(i + 1) * n2 + q];
                if (!(a0 <= fk && a1 > fk) || a1 > 1e8f) continue;
                const int d = w->bf[i * n2 + q] > w->bf[(i + 1) * n2 + q] ? w->bf[i * n2 + q] : w->bf[(i + 1) * n2 + q];
                if (d > b) b = d, at = i;
            }
            mq[q] = at >= 0;
            if (at >= 0) {
                const float a0 = w->pf[at * n2 + q] - fk, a1 = w->pf[(at + 1) * n2 + q] - fk;
                hq[q] = (float)(h0 + 2 * at) + 2 * -a0 / (a1 - a0), w->sel[c++] = hq[q];
            }
        }
        if (c * 4 < MA || !c) continue;
        const float md = median(w->sel, c);
        for (int64_t q = 0; q < n2; q++)
            if (!mq[q]) hq[q] = md;
        medfilt(hq, hm, n, n, 5);
        for (int64_t q = 0; q < n2; q++) mq[q] = mq[q] && fabsf(hq[q] - hm[q]) < cut;
        fillnear(w, hq, mq, n, n, w->q0);
        upsample(hq, n, h, C, 1, C);
        for (int y = 0; y < C; y++)
            for (int x = 0; x < C; x++) w->m[(int64_t)y * C + x] = mq[(int64_t)(y / 2) * n + x / 2];
        memcpy(hs, h, sizeof(float) * (size_t)((int64_t)C * C)), memcpy(ms, w->m, (size_t)((int64_t)C * C));
        for (int j = 0; j < pieces; j++) {
            if (j) memcpy(h, hs, sizeof(float) * (size_t)((int64_t)C * C)), memcpy(w->m, ms, (size_t)((int64_t)C * C));
            if (!finish(w, ct, &f, h, w->m, k, j, S + nsh)) { if (j) break; else continue; }
            S[nsh++].fr = fr + 10 * j;
        }
    }
    free(h), free(hq), free(hm), free(mq), free(ms), free(hs);
    *nout = nsh;
    return 1;
}
/* a folded crop: up to SHEET_FRAMES planes, each the direction that most of the band left lies within 40 degrees of; every voxel of the band goes to
   the nearest plane's (own: 1 + its number, 0 none). The gradients are g3's. -> the planes; nv their normals (any sign), gs the band's
   weighted gradients' sum, at their voxels' mean place */
enum { SHEET_FRAMES = 4 };
static int voxdir(const sheets_work *w, int z, int y, int x, double g[3])
{
    const int n = w->c.C / 2, c[3] = {z, y, x};
    const int64_t s[3] = {(int64_t)n * n, n, 1}, i = z * s[0] + y * s[1] + x;
    double l = 0;
    for (int d = 0; d < 3; d++) {
        const int64_t lo = c[d] ? i - s[d] : i, hi = c[d] < n - 1 ? i + s[d] : i;
        g[d] = (double)(w->g3[hi] - w->g3[lo]) / (double)((hi - lo) / s[d]), l += g[d] * g[d];
    }
    l = sqrt(l);
    if (!(l > 1e-4)) return 0;
    for (int d = 0; d < 3; d++) g[d] /= l;
    return 1;
}
static int planes(sheets_work *w, double nv[][3], double gs[][3], double at[][3], double sw[])
{
    enum { ND0 = 200, ST = 3 };
    const int n = w->c.C / 2, BN = w->c.norm;
    const double cone = cos(40 * M_PI / 180);
    const int m = (n + ST - 1) / ST;
    float *g = xm(sizeof(float) * 4 * (size_t)m * (size_t)m * (size_t)m);
    int64_t ng = 0;
    double all = 0;
    for (int z = 0; z < n; z += ST)
        for (int y = 0; y < n; y += ST)
            for (int x = 0; x < n; x += ST) {
                const uint8_t b = w->bd[((int64_t)z * n + y) * n + x];
                double v[3];
                if (b <= BN || !voxdir(w, z, y, x, v)) continue;
                for (int d = 0; d < 3; d++) g[4 * ng + d] = (float)v[d];
                g[4 * ng++ + 3] = b, all += b;
            }
    int k = 0;
    for (; k < SHEET_FRAMES; k++) {
        double best = 0, v[3] = {0};
        for (int j = 0; j < ND0; j++) {   /* directions of a half sphere */
            const double z = (j + .5) / ND0, r = sqrt(1 - z * z), a = j * M_PI * (3 - sqrt(5.)), t[3] = {z, r * cos(a), r * sin(a)};
            double q = 0;
            for (int64_t i = 0; i < ng; i++) q += fabs(g[4 * i] * t[0] + g[4 * i + 1] * t[1] + g[4 * i + 2] * t[2]) > cone ? (double)g[4 * i + 3] : 0;
            if (q > best) best = q, memcpy(v, t, sizeof v);
        }
        if (best < .08 * all || best <= 0) break;
        for (int it = 0; it < 3; it++) {   /* their mean */
            double u[3] = {0}, l;
            for (int64_t i = 0; i < ng; i++) {
                const double c = g[4 * i] * v[0] + g[4 * i + 1] * v[1] + g[4 * i + 2] * v[2];
                if (fabs(c) > cone)
                    for (int d = 0; d < 3; d++) u[d] += (c < 0 ? -1 : 1) * (double)g[4 * i + 3] * (double)g[4 * i + d];
            }
            l = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
            for (int d = 0; d < 3 && l > 0; d++) v[d] = u[d] / l;
        }
        memcpy(nv[k], v, sizeof v);
        for (int64_t i = 0; i < ng; i++)
            if (fabs(g[4 * i] * v[0] + g[4 * i + 1] * v[1] + g[4 * i + 2] * v[2]) > cone) g[4 * i + 3] = 0;
    }
    free(g);
    for (int j = 0; j < k; j++)
        for (int d = sw[j] = 0; d < 3; d++) gs[j][d] = at[j][d] = 0;
    for (int z = 0; z < n; z++)
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++) {
                const int64_t i = ((int64_t)z * n + y) * n + x;
                double v[3], b = .6;   /* (53 degrees at most) */
                w->own[i] = 0;
                if (w->bd[i] <= w->c.cross || !voxdir(w, z, y, x, v)) continue;
                int e = -1;
                for (int j = 0; j < k; j++) {
                    const double c = fabs(v[0] * nv[j][0] + v[1] * nv[j][1] + v[2] * nv[j][2]);
                    if (c > b) b = c, e = j;
                }
                if (e < 0) continue;
                w->own[i] = (uint8_t)(1 + e), b = w->bd[i], sw[e] += b;
                for (int d = 0; d < 3; d++) gs[e][d] += b * v[d], at[e][d] += b * (2 * (d ? d == 1 ? y : x : z) + 1);
            }
    for (int j = 0; j < k; j++)
        for (int d = 0; d < 3 && sw[j] > 0; d++) at[j][d] /= sw[j];
    return k;
}
int sheets_crop(sheets_work *w, const int64_t o[3], const uint8_t *ct, const sheets_tile t[8], const double umb[2], sheet **out, int *nout, double *coh, double *ali)
{
    const int C = w->c.C, n = C / 2, MA = w->c.minarea;
    const int64_t C3 = (int64_t)C * C * C, n2 = (int64_t)n * n, n3 = n2 * n;
    *out = nullptr, *nout = 0, *coh = *ali = 0;
    int64_t nz = 0;
    for (int64_t i = 0; i < C3; i++) nz += ct[i] != 0;
    if ((double)nz < .05 * (double)C3) return SHEETS_EMPTY;
    if (!join(w, t)) return SHEETS_NOFIELD;
    /* the band's mean phase; the main normal: the first axis of the gradients' directions */
    const int BN = w->c.norm;
    int64_t nb = 0;
    double sw = 0, cr = 0, ci = 0, J[9] = {0}, E[9], gs[3] = {0};
    gauss3(w->ph, w->g3, n, 1.5, w->t3, w->line);
    for (int z = 0; z < n; z++)
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++) {
                const int64_t i = ((int64_t)z * n + y) * n + x;
                if (w->bd[i] <= BN) continue;
                const double b = w->bd[i];
                const float p = w->ph[i], a = 2 * (float)M_PI * (p - rintf(p));
                nb++, sw += b, cr += b * (double)cosf(a), ci += b * (double)sinf(a);
                const int64_t s[3] = {n2, n, 1};
                const int c[3] = {z, y, x};
                double g[3], l = 0;
                for (int d = 0; d < 3; d++) {
                    const int64_t lo = c[d] ? i - s[d] : i, hi = c[d] < n - 1 ? i + s[d] : i;
                    g[d] = (double)(w->g3[hi] - w->g3[lo]) / (double)((hi - lo) / s[d]), l += g[d] * g[d];
                }
                l = sqrt(l);
                if (!(l > 1e-4)) continue;
                for (int d = 0; d < 3; d++) g[d] /= l, gs[d] += g[d] * b;
                for (int d = 0; d < 3; d++)
                    for (int e = 0; e < 3; e++) J[d * 3 + e] += g[d] * g[e] * b;
            }
    if (nb < 500) return SHEETS_NOBAND;
    const double c0 = atan2(ci, cr) / (2 * M_PI);
    *coh = hypot(cr, ci) / sw;
    jacobi(J, E, 3);
    int e = 0;
    for (int d = 1; d < 3; d++)
        if (J[d * 4] > J[e * 4]) e = d;
    *ali = J[e * 4] / (J[0] + J[4] + J[8]);
    const double nm[3] = {E[e], E[3 + e], E[6 + e]};
    double nv[SHEET_FRAMES][3] = {{nm[0], nm[1], nm[2]}}, G[SHEET_FRAMES][3] = {{gs[0], gs[1], gs[2]}}, at[SHEET_FRAMES][3] = {{C / 2., C / 2., C / 2.}}, wt[SHEET_FRAMES] = {0};
    const int flat = sqrt(fmax(0, 1 - nm[0] * nm[0])) < .3, fold = flat || !(*ali >= w->c.fold);
    if (fold && !w->c.split) return SHEETS_FOLDED;
    int np = fold ? planes(w, nv, G, at, wt) : 1;
    const int soft = (int)SX("SX_SOFT", 0);          /* degrees: a plane's band is every voxel within them, not only those nearest to it */
    const int extra = !fold && SX("SX_EXTRA", 0) > 0;   /* degrees: planes for the band that lies further than them off a crop's one plane */
    if (extra) {
        double v2[SHEET_FRAMES][3], g2[SHEET_FRAMES][3], a2[SHEET_FRAMES][3], w2[SHEET_FRAMES] = {0}, all = 0;
        const int m = planes(w, v2, g2, a2, w2);
        for (int j = 0; j < m; j++) all += w2[j];
        for (int j = 0; j < m && np < SHEET_FRAMES; j++)
            if (w2[j] >= .05 * all && fabs(v2[j][0] * nm[0] + v2[j][1] * nm[1] + v2[j][2] * nm[2]) < cos(35 * M_PI / 180)) {
                memcpy(nv[np], v2[j], sizeof v2[j]), memcpy(G[np], g2[j], sizeof g2[j]), memcpy(at[np], a2[j], sizeof a2[j]), np++;
            }
    }
    if (getenv("SX_DUMP")) {
        char p[1300];
        snprintf(p, sizeof p, "%s/%lld_%lld_%lld.f", getenv("SX_DUMP"), (long long)o[0], (long long)o[1], (long long)o[2]);
        FILE *g = fopen(p, "wb");
        const double hd[8] = {c0, nm[0], nm[1], nm[2], *coh, *ali, fold, np};
        if (g) fwrite(hd, 8, 8, g), fwrite(nv, 8, 12, g), fwrite(w->ph, 4, (size_t)n3, g), fwrite(w->bd, 1, (size_t)n3, g), fwrite(w->spr, 1, (size_t)n3, g), fclose(g);
    }
    gauss3(w->ph, w->g3, n, .7, w->t3, w->line);
    const int cut = fold || np > 1;
    uint8_t *bd = cut ? xm((size_t)n3) : w->bd;
    int any = 0;
    for (int j = 0; j < np; j++) {
        const double tw[3] = {0, umb[0] - ((double)o[1] + at[j][1]), umb[1] - ((double)o[2] + at[j][2])};
        /* toward the umbilicus, in a fold too. (WSM's phase, which mostly rises that way, is no better a guide: on 46 folded planes of PHerc0358 whose
           side is known each was right on 85%, and they differed on 2) */
        if (nv[j][0] * tw[0] + nv[j][1] * tw[1] + nv[j][2] * tw[2] < 0)
            for (int d = 0; d < 3; d++) nv[j][d] = -nv[j][d];
        const double s2 = G[j][0] * nv[j][0] + G[j][1] * nv[j][1] + G[j][2] * nv[j][2] < 0 ? -1 : 1;
        if (fold && !soft)
            for (int64_t i = 0; i < n3; i++) bd[i] = w->own[i] == 1 + j ? w->bd[i] : 0;
        else if (cut && !fold && !j) memcpy(bd, w->bd, (size_t)n3);
        else if (cut) {
            const double c = cos((fold ? soft : 53) * M_PI / 180), cm = cos(SX("SX_EXTRA", 0) * M_PI / 180);
            for (int z = 0; z < n; z++)
                for (int y = 0; y < n; y++)
                    for (int x = 0; x < n; x++) {
                        const int64_t i = ((int64_t)z * n + y) * n + x;
                        double v[3];
                        bd[i] = w->bd[i] > w->c.cross && voxdir(w, z, y, x, v) && fabs(v[0] * nv[j][0] + v[1] * nv[j][1] + v[2] * nv[j][2]) > c &&
                                (fold || fabs(v[0] * nm[0] + v[1] * nm[1] + v[2] * nm[2]) < cm) ? w->bd[i] : 0;
                    }
        }
        any |= plane(w, ct, bd, nv[j], c0, s2, fold ? 1 + j : j, out, nout);
    }
    if (cut) free(bd);
    return fold && !any ? SHEETS_FOLDED : SHEETS_OK;
}

/* The papyrus's turn against a crop's tiles: the angle b in (-pi/4, pi/4] by which its fibres, two families at right angles, stand off the tile's
   axes, over all the crop's sheets. Gradient directions of layers 4, 8 and 12 folded four ways, a pixel's weight its squared gradient up to 9
   times its layer's mean; *strength: how far they agree, 0 to 1; CT only, inside the masks less 6 pixels */
double sheets_turn(sheets_work *w, const sheet *s, int n, double *strength)
{
    const int C = w->c.G;
    const int64_t C2 = (int64_t)C * C;
    double zr = 0, zi = 0, all = 0;
    for (int i = 0; i < n; i++) {
        memcpy(w->m0, s[i].m, (size_t)C2);
        for (int k = 0; k < 3; k++) morph(w->m0, w->m1, C, 0), morph(w->m1, w->m0, C, 0);
        for (int l = 4; l <= 12; l += 4) {
            const uint8_t *g = s[i].img + l * C2;
            for (int64_t k = 0; k < C2; k++) w->a[k] = g[k];
            gauss2(w->a, w->b, C, C, 1.5, 4, w->q1, w->line);
            double e = 0;
            int64_t c = 0;
            for (int pass = 0; pass < 2; pass++) {
                const double top = c ? 9 * e / (double)c : 0;
                double r = 0, q = 0, v = 0;
                for (int y = 1; y < C - 1; y++)
                    for (int x = 1; x < C - 1; x++) {
                        const int64_t k = (int64_t)y * C + x;
                        if (!w->m0[k]) continue;
                        const double gx = (double)(w->b[k + 1] - w->b[k - 1]) / 2, gy = (double)(w->b[k + C] - w->b[k - C]) / 2, u = gx * gx + gy * gy;
                        if (!pass) { e += u, c++; continue; }
                        if (!(u > 1e-9)) continue;
                        const double a = gx * gx - gy * gy, b = 2 * gx * gy, f = fmin(u, top) / (u * u);
                        r += f * (a * a - b * b), q += f * 2 * a * b, v += fmin(u, top);
                    }
                if (pass && e > 0) zr += r * (double)c / e, zi += q * (double)c / e, all += v * (double)c / e;
            }
        }
    }
    *strength = all > 0 ? hypot(zr, zi) / all : 0;
    return zr == 0 && zi == 0 ? 0 : atan2(zi, zr) / 4;
}

/* ---- mega sheets: the crops of a list, their WSM tiles files; what the Python wrote (an .npz a crop) ---- */
static uint32_t crc32z(const void *b, size_t n)
{
    static uint32_t T[256];
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (!T[1])
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = c & 1 ? 0xedb88320u ^ c >> 1 : c >> 1;
            T[i] = c;
        }
    pthread_mutex_unlock(&mu);
    uint32_t c = ~0u;
    for (size_t i = 0; i < n; i++) c = T[(c ^ ((const uint8_t *)b)[i]) & 255] ^ c >> 8;
    return ~c;
}
typedef struct { FILE *f; uint8_t *dir; size_t nd, cap; uint32_t off; int n; } npz;
static void le(uint8_t *p, uint64_t v, int n) { for (int i = 0; i < n; i++) p[i] = (uint8_t)(v >> 8 * i); }
static void npz_add(npz *z, const char *name, const char *descr, const char *shape, const void *b, size_t n)
{
    char h[256];
    int l = snprintf(h + 10, 200, "{'descr': '%s', 'fortran_order': False, 'shape': (%s), }", descr, shape);
    while ((l + 11) % 64) h[10 + l++] = ' ';
    h[10 + l++] = '\n';
    memcpy(h, "\x93NUMPY\x01\x00", 8), le((uint8_t *)h + 8, (uint64_t)l, 2);
    const size_t hn = (size_t)l + 10, tot = hn + n, nn = strlen(name);
    uint8_t *all = xm(tot), r[46] = {0};
    memcpy(all, h, hn), memcpy(all + hn, b, n);
    const uint32_t c = crc32z(all, tot);
    le(r, 0x04034b50, 4), le(r + 4, 20, 2), le(r + 12, 0x21, 2), le(r + 14, c, 4), le(r + 18, tot, 4), le(r + 22, tot, 4), le(r + 26, nn, 2);
    fwrite(r, 1, 30, z->f), fwrite(name, 1, nn, z->f), fwrite(all, 1, tot, z->f);
    free(all);
    if (z->nd + 46 + nn > z->cap) z->dir = realloc(z->dir, z->cap = 2 * z->cap + 46 + nn + 4096);
    uint8_t *d = z->dir + z->nd;
    memset(d, 0, 46), le(d, 0x02014b50, 4), le(d + 4, 20, 2), le(d + 6, 20, 2), le(d + 14, 0x21, 2), le(d + 16, c, 4), le(d + 20, tot, 4), le(d + 24, tot, 4);
    le(d + 28, nn, 2), le(d + 42, z->off, 4), memcpy(d + 46, name, nn);
    z->nd += 46 + nn, z->off += (uint32_t)(30 + nn + tot), z->n++;
}
static int npz_end(npz *z)
{
    uint8_t e[22] = {0};
    le(e, 0x06054b50, 4), le(e + 8, (uint64_t)z->n, 2), le(e + 10, (uint64_t)z->n, 2), le(e + 12, z->nd, 4), le(e + 16, z->off, 4);
    fwrite(z->dir, 1, z->nd, z->f), fwrite(e, 1, 22, z->f);
    free(z->dir);
    const int bad = ferror(z->f);
    return fclose(z->f) || bad;
}
static uint16_t half(float v)   /* to the nearest, ties to even */
{
    const _Float16 h = (_Float16)v;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}
typedef struct { int64_t o[3], idx; } tilerow;
typedef struct {
    sheets_cfg c;
    const char *td, *out;
    nt_arr *a;
    pthread_mutex_t mu, rd;
    pthread_cond_t cv;
    int64_t (*o)[3], n, next, done;   /* done: crops written; a thread stays within WIN of it */
    tilerow *t;
    int64_t nt;
    struct { sheet *s; int n, why, ready; double coh, ali, turn, str; } *r;
    double umb[2], cpu;
    int fail;
} srun;
static int cmpt(const void *a, const void *b)
{
    const tilerow *x = a, *y = b;
    for (int i = 0; i < 3; i++)
        if (x->o[i] != y->o[i]) return x->o[i] < y->o[i] ? -1 : 1;
    return 0;
}
int sheets_save(const char *dir, const int64_t o[3], const sheet *s, int n, int C, int all)
{
    const int h = C / 2;
    const size_t C2 = (size_t)C * (size_t)C, h2 = (size_t)h * (size_t)h;
    char p[1300], nm[32], s3[48], s2[32];
    snprintf(p, sizeof p, "%s/geo/%lld_%lld_%lld.npz", dir, (long long)o[0], (long long)o[1], (long long)o[2]);
    npz z = {.f = fopen(p, "wb")};
    if (!z.f) return 1;
    snprintf(s3, sizeof s3, "3, %d, %d", h, h), snprintf(s2, sizeof s2, "%d, %d", C, C);
    float *P = xm(12 * h2);
    uint16_t *H = xm(2 * (C2 > 3 * h2 ? C2 : 3 * h2));
    for (int i = 0; i < n; i++) {
        for (int a = 0; a < 3; a++)
            for (int y = 0; y < h; y++)
                for (int x = 0; x < h; x++) {
                    const size_t q = ((size_t)a * (size_t)h + (size_t)y) * (size_t)h + (size_t)x, u = (size_t)a * C2 + (size_t)(2 * y * C + 2 * x);
                    P[q] = s[i].P[u] + (float)o[a], H[q] = half(s[i].N[u]);
                }
        snprintf(nm, sizeof nm, "%d_P.npy", s[i].k + 1000 * s[i].fr), npz_add(&z, nm, "<f4", s3, P, 12 * h2);
        snprintf(nm, sizeof nm, "%d_N.npy", s[i].k + 1000 * s[i].fr), npz_add(&z, nm, "<f2", s3, H, 6 * h2);
        snprintf(nm, sizeof nm, "%d_m.npy", s[i].k + 1000 * s[i].fr), npz_add(&z, nm, "|b1", s2, s[i].m, C2);
        if (!all) continue;
        for (size_t q = 0; q < C2; q++) H[q] = half(s[i].f[q]);
        snprintf(nm, sizeof nm, "%d_f.npy", s[i].k + 1000 * s[i].fr), npz_add(&z, nm, "<f2", s2, H, 2 * C2);
        for (int e = 0; e < 2; e++) {   /* how far ink may go from the face: into the sheet (a), toward the umbilicus (b) */
            for (size_t q = 0; q < C2; q++) H[q] = half(s[i].cap[(size_t)e * C2 + q]);
            snprintf(nm, sizeof nm, "%d_%c.npy", s[i].k + 1000 * s[i].fr, "ab"[e]), npz_add(&z, nm, "<f2", s2, H, 2 * C2);
        }
    }
    free(P), free(H);
    return npz_end(&z);
}
static void *sworker(void *v)
{
    srun *r = v;
    const int C = r->c.C, nt = C == SHEET_TILE ? 1 : 8;
    const size_t H3 = (size_t)SHEET_HALF * SHEET_HALF * SHEET_HALF;
    sheets_work *w = sheets_work_new(&r->c);
    uint8_t *ct = xm((size_t)C * (size_t)C * (size_t)C), *tb = xm(8 * 4 * H3);
    for (;;) {
        pthread_mutex_lock(&r->mu);
        while (!r->fail && r->next < r->n && r->next - r->done > 64) pthread_cond_wait(&r->cv, &r->mu);
        const int64_t q = r->fail ? r->n : r->next++;
        pthread_mutex_unlock(&r->mu);
        if (q >= r->n) break;
        const int64_t *o = r->o[q], cr[6] = {o[0], o[1], o[2], C, C, C};
        sheets_tile t[8];
        int miss = 0, bad = 0, n = 0;
        for (int i = 0; i < nt; i++) {
            if (!sheets_uses(&r->c, i)) continue;
            const tilerow k = {{o[0] + (i >> 2 & 1) * (C - SHEET_TILE), o[1] + (i >> 1 & 1) * (C - SHEET_TILE), o[2] + (i & 1) * (C - SHEET_TILE)}, 0};
            const tilerow *f = bsearch(&k, r->t, (size_t)r->nt, sizeof k, cmpt);
            if (!f) { memset(tb + (size_t)i * 4 * H3, 0, 4 * H3), t[i] = (sheets_tile){(const int16_t *)(tb + (size_t)i * 4 * H3), tb + (size_t)i * 4 * H3 + 2 * H3, tb + (size_t)i * 4 * H3 + 3 * H3}; continue; }
            char p[1300];
            snprintf(p, sizeof p, "%s/t%07lld.bin", r->td, (long long)f->idx);
            FILE *g = fopen(p, "rb");
            uint8_t *b = tb + (size_t)i * 4 * H3;
            if (!g || fread(b, 1, 4 * H3, g) != 4 * H3) bad = 1, fprintf(stderr, "mega sheets: cannot read %s\n", p);
            if (g) fclose(g);
            t[i] = (sheets_tile){(const int16_t *)b, b + 2 * H3, b + 3 * H3};
        }
        sheet *s = nullptr;
        double coh = 0, ali = 0, str = 0, turn = 0;
        int why = SHEETS_NOFIELD;
        if (!bad) {
            pthread_mutex_lock(&r->rd);
            if (nt_arr_read(r->a, cr, NT_D_U8, ct)) bad = 1, fprintf(stderr, "mega sheets: read: %s\n", nt_data_error());
            pthread_mutex_unlock(&r->rd);
        }
        struct timespec t0, t1;
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t0);
        if (!bad && !miss) why = sheets_crop(w, o, ct, t, r->umb, &s, &n, &coh, &ali);
        sheets_caps(s, n, w->c.G);
        if (n) turn = sheets_turn(w, s, n, &str);
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t1);
        if (n && sheets_save(r->out, o, s, n, w->c.G, 1)) bad = 1, fprintf(stderr, "mega sheets: cannot write a crop's geometry\n");
        pthread_mutex_lock(&r->mu);
        r->cpu += (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
        r->r[q].s = s, r->r[q].n = n, r->r[q].why = why, r->r[q].coh = coh, r->r[q].ali = ali, r->r[q].turn = turn, r->r[q].str = str, r->r[q].ready = 1, r->fail |= bad;
        pthread_cond_broadcast(&r->cv);
        pthread_mutex_unlock(&r->mu);
    }
    free(ct), free(tb), sheets_work_free(w);
    return nullptr;
}
/* mega sheets TILEDIR ZARR OUT --umb Y,X --list FILE [--crop 288] [--minarea 5000] [--jobs 4]: TILEDIR `mega wsm --i16`'s tiles and .tsv
   (origins in scan voxels), FILE the crops' corners "Z Y X" a line -> OUT/tiles.u8 [N][17][C][C], OUT/index.tsv, OUT/geo/Z_Y_X.npz */
int cmd_sheets(int argc, char **argv)
{
    srun r = {.c = SHEETS_DEFAULT, .umb = {-1, -1}};
    const char *lf = nullptr;
    int jobs = 4;
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--umb") && i + 1 < argc) {
            if (sscanf(argv[++i], "%lf,%lf", &r.umb[0], &r.umb[1]) != 2) r.umb[0] = -1;
        } else if (!strcmp(argv[i], "--list") && i + 1 < argc) lf = argv[++i];
        else if (!strcmp(argv[i], "--crop") && i + 1 < argc) r.c.C = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tiles") && i + 1 < argc) r.c.tiles = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--minarea") && i + 1 < argc) r.c.minarea = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--split") && i + 1 < argc) r.c.split = atoi(argv[++i]) != 0;
        else if (!strcmp(argv[i], "--fold") && i + 1 < argc) r.c.fold = atof(argv[++i]);
        else if (!strcmp(argv[i], "--grid") && i + 1 < argc) r.c.G = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--snap") && i + 1 < argc) r.c.snap = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--search") && i + 1 < argc) r.c.search = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--band") && i + 1 < argc && sscanf(argv[i + 1], "%d,%d,%d", &r.c.join, &r.c.norm, &r.c.cross) == 3) i++;
        else if (!strcmp(argv[i], "--jobs") && i + 1 < argc) jobs = atoi(argv[++i]);
        else return fprintf(stderr, "mega sheets: unknown option %s\n", argv[i]), 2;
    }
    const int C = r.c.C;
    if (argc < 5 || !lf || r.umb[0] < 0) return fprintf(stderr, "usage: mega sheets TILEDIR ZARR OUT --umb Y,X --list FILE [--crop 288] [--minarea 5000] [--split 1|0] [--fold F] [--jobs 4]\n"
                                                                       "  --split 0: no sheets from a folded crop (its main normal holds less than --fold of the band)\n"), 2;
    if (C < SHEET_TILE || C > 2 * SHEET_TILE || C % 8 || jobs < 1 || jobs > 64) return fprintf(stderr, "mega sheets: --crop 192 to 384, a multiple of 8; --jobs 1 to 64\n"), 2;
    r.td = argv[2], r.out = argv[4];
    char p[1300], ln[512];
    FILE *f = fopen(lf, "r");
    if (!f) return fprintf(stderr, "mega sheets: cannot read %s\n", lf), 1;
    r.o = xm(sizeof *r.o * 4000000);
    long long a, b, c, d, e, g, h;
    while (fgets(ln, sizeof ln, f))
        if (sscanf(ln, "%lld %lld %lld", &a, &b, &c) == 3 && r.n < 4000000) r.o[r.n][0] = a, r.o[r.n][1] = b, r.o[r.n][2] = c, r.n++;
    fclose(f);
    snprintf(p, sizeof p, "ls '%s'/*.tsv", r.td);
    FILE *l = strchr(r.td, '\'') ? nullptr : popen(p, "r");
    r.t = xm(sizeof *r.t * 4000000);
    while (l && fgets(p, sizeof p, l)) {
        p[strcspn(p, "\n")] = 0;
        if (!(f = fopen(p, "r"))) continue;
        while (fgets(ln, sizeof ln, f))
            if (ln[0] != '#' && sscanf(ln, "%lld %lld %lld %lld %lld %lld %lld", &a, &b, &c, &d, &e, &g, &h) == 7 && r.nt < 4000000) r.t[r.nt++] = (tilerow){{e, g, h}, a};
        fclose(f);
    }
    if (l) pclose(l);
    if (!r.nt || !r.n) return fprintf(stderr, "mega sheets: no tiles or no crops\n"), 1;
    qsort(r.t, (size_t)r.nt, sizeof *r.t, cmpt);
    if (!(r.a = nt_arr_open(argv[3]))) return fprintf(stderr, "mega sheets: %s: %s\n", argv[3], nt_data_error()), 1;
    mkdir(r.out, 0777), snprintf(p, sizeof p, "%s/geo", r.out);
    if (mkdir(p, 0777) && errno != EEXIST) return fprintf(stderr, "mega sheets: cannot make %s\n", p), 1;
    snprintf(p, sizeof p, "%s/tiles.u8", r.out);
    FILE *ti = fopen(p, "wb");
    snprintf(p, sizeof p, "%s/index.tsv", r.out);
    FILE *ix = fopen(p, "w");
    if (!ti || !ix) return fprintf(stderr, "mega sheets: cannot write in %s\n", r.out), 1;
    r.r = calloc((size_t)r.n, sizeof *r.r);
    pthread_mutex_init(&r.mu, nullptr), pthread_mutex_init(&r.rd, nullptr), pthread_cond_init(&r.cv, nullptr);
    pthread_t th[64];
    const double t0 = now();
    for (int i = 0; i < jobs; i++)
        if (pthread_create(&th[i], nullptr, sworker, &r)) return fprintf(stderr, "mega sheets: no thread\n"), 1;
    int64_t ns = 0, st[5] = {0};
    for (int64_t q = 0; q < r.n; q++) {
        pthread_mutex_lock(&r.mu);
        while (!r.r[q].ready && !r.fail) pthread_cond_wait(&r.cv, &r.mu);
        const int stop = r.fail;
        pthread_mutex_unlock(&r.mu);
        if (stop) break;
        for (int i = 0; i < r.r[q].n; i++) {
            const sheet *s = r.r[q].s + i;
            fwrite(s->img, 1, (size_t)SHEET_LAYERS * (size_t)(r.c.G ? r.c.G : C) * (size_t)(r.c.G ? r.c.G : C), ti);
            fprintf(ix, "%lld\t%lld\t%lld\t%lld\t%d\t%d\t%.1f\t%.2f\tok_coh_%.2f_ali_%.2f\t%.1f\t%.3f\n", (long long)ns++, (long long)r.o[q][0], (long long)r.o[q][1], (long long)r.o[q][2],
                    s->k + 1000 * s->fr, s->area, (double)s->con, (double)s->shift, r.r[q].coh, r.r[q].ali, r.r[q].turn * 180 / 3.14159265358979, r.r[q].str);
        }
        st[r.r[q].why]++;
        sheets_free(r.r[q].s, r.r[q].n);
        pthread_mutex_lock(&r.mu);
        r.done = q + 1;
        pthread_cond_broadcast(&r.cv);
        pthread_mutex_unlock(&r.mu);
    }
    for (int i = 0; i < jobs; i++) pthread_join(th[i], nullptr);
    if (ferror(ti) | ferror(ix) | fclose(ti) | fclose(ix)) r.fail = 1, fprintf(stderr, "mega sheets: cannot write in %s\n", r.out);
    nt_arr_close(r.a);
    if (r.fail) return 1;
    printf("mega sheets: %lld crops, %lld sheets in %.1f s, %.2f core-s a crop;", (long long)r.n, (long long)ns, now() - t0, r.cpu / (double)r.n);
    for (int i = 0; i < 5; i++) printf(" %s %lld", SHEETS_WHY[i], (long long)st[i]);
    printf("\n");
    free(r.o), free(r.t), free(r.r);
    return 0;
}
