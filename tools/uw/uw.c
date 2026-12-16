/* uw: unwrapping tools on zarr volumes (nwc's reader, nt_arr: v2 / v3, sharded, blosc / volcomp).

   uw box ZARR Z Y X NZ NY NX OUT.u8
       a raw u8 box (C order z, y, x) of a zarr array; voxels outside the array read as 0.

   uw score U.f32 NZ NY NX Z Y X CODES [--f 2] [--clamp-z Z1]
       ufsm's GT score (src/main.c score_codes, read only) of a winding field U (turns, f32, C order, NZ x NY x NX voxels at
       box offset Z Y X of its level) against band codes (winding_mod14: 1 + round(18 q) mod 252 at labelled voxels; 0 empty, 255
       conflict) on a grid --f times finer (the codes of PHerc1667-wind-20261016 sit on CT level 1, the fields on level 2: f 2).
       Label voxel i lies at U voxel (i + 0.5) / f - 0.5 (pyramid centres); U is read nearest (a phase field is not interpolated
       across its jumps). Per voxel d = (U - q) mod 14; the gauge is the mode of d in a +-0.25 turn window, refined to the mean
       error of the voxels within half a turn; ids = share with |e| < 0.5 turn, e08 = share < 0.08 turn, median / p90 |e| of those.
       Both signs of U are scored (the net's phase direction is a convention): the better one is the score. NaN U: not scored.
       --axis FILE (VC umbilicus json, native voxels; --native 2: native voxels per label voxel): U is a sheet index (constant on a
       sheet, as WSM's phase), so U +- theta / 2 pi about the axis is scored (ufsm's U = W + dir theta / 2 pi): 4 combinations.
       --clamp-z Z1: no code row at or past U-level z Z1 is read (a reserved region's top). Then the pair accuracy (see pairs()). */
#include "uwzarr.h"
#include "uwio.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *opt(int argc, char **argv, const char *k, const char *d)
{
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], k)) return argv[i + 1];
    return d;
}
static int has(int argc, char **argv, const char *k)
{
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], k)) return 1;
    return 0;
}

static int cmd_box(int argc, char **argv)
{
    if (argc < 10) return fprintf(stderr, "usage: uw box ZARR Z Y X NZ NY NX OUT.u8\n"), 2;
    zarr *z = zarr_open(argv[2]);
    if (!z) return fprintf(stderr, "uw box: cannot open %s\n", argv[2]), 1;
    const int64_t lo[3] = {atoll(argv[3]), atoll(argv[4]), atoll(argv[5])}, n[3] = {atoll(argv[6]), atoll(argv[7]), atoll(argv[8])};
    const size_t N = (size_t)(n[0] * n[1] * n[2]);
    uint8_t *b = malloc(N);
    if (!b || zarr_read(z, lo, n, b)) return fprintf(stderr, "uw box: read failed\n"), 1;
    FILE *f = fopen(argv[9], "wb");
    if (!f || fwrite(b, 1, N, f) != N || fclose(f)) return fprintf(stderr, "uw box: cannot write %s\n", argv[9]), 1;
    size_t nz = 0;
    for (size_t i = 0; i < N; i++) nz += b[i] != 0;
    printf("uw box: %lld x %lld x %lld at %lld %lld %lld: %.4f nonzero\n", (long long)n[0], (long long)n[1], (long long)n[2], (long long)lo[0],
           (long long)lo[1], (long long)lo[2], (double)nz / (double)N);
    free(b), zarr_close(z);
    return 0;
}

enum { NB = 14 * 72, NF = 14 * 1024 };   /* the gauge histogram (1/72 turn) and the fine one (1/1024 turn) */
typedef struct { size_t hist[NB], fine[NF], n; } tally;

static double report(const char *tag, const tally *t)   /* returns the gauge */
{
    size_t best = 0;
    int bi = 0;
    for (int k = 0; k < NB; k++) {
        size_t s = 0;
        for (int e = -18; e <= 18; e++) s += t->hist[(k + e + NB) % NB];
        if (s > best) best = s, bi = k;
    }
    const double mode = (bi + 0.5) * 14.0 / NB;
    size_t right = 0, close = 0;
    double mean = 0;
    for (int k = 0; k < NF; k++) {
        double e = (k + 0.5) * 14.0 / NF - mode;
        e -= 14 * round(e / 14);
        if (fabs(e) < 0.5) right += t->fine[k], mean += e * (double)t->fine[k];
    }
    mean = right ? mean / (double)right : 0;
    static size_t ah[513];
    memset(ah, 0, sizeof ah);
    size_t na = 0;
    for (int k = 0; k < NF; k++) {
        double e = (k + 0.5) * 14.0 / NF - mode - mean;
        e -= 14 * round(e / 14);
        if (fabs(e) < 0.08) close += t->fine[k];
        if (fabs(e) < 0.5) ah[(int)(fabs(e) * 1024)] += t->fine[k], na += t->fine[k];
    }
    double med = 0, p90 = 0;
    size_t c = 0;
    int got = 0;
    for (int k = 0; k <= 512; k++) {
        c += ah[k];
        if (!got && c * 2 >= na) med = (k + 0.5) / 1024, got = 1;
        if (c * 10 >= na * 9) { p90 = (k + 0.5) / 1024; break; }
    }
    const double n = t->n ? (double)t->n : 1;
    printf("uw score %s: %zu labelled voxels, gauge %.3f, ids %.4f, e08 %.4f, |e| median %.3f p90 %.3f turn\n", tag, t->n, mode + mean, (double)right / n,
           (double)close / n, med, p90);
    return mode + mean;
}

/* gauge-free pair accuracy (ufsm pairacc.h's idea): pairs of labelled voxels D +- 25 % apart (D 0.5, 1, 2, 4 mm at 4.798 um label
   voxels), right when the winding difference is right: |wrap14((U_a - q_a) - (U_b - q_b))| < 0.5 turn, for U and -U; "x": only
   pairs on different sheets (|wrap14(q_a - q_b)| >= 0.5). A slip costs only the pairs across it. */
typedef struct { float p[3], u, q, t; uint32_t h; } prec;   /* t: theta / 2 pi about the axis (0 without one) */
static int NC = 2;
static const double CS[4] = {1, -1, 1, -1}, CD[4] = {0, 0, 0, 0};
static double CDa[4] = {0, 0, 0, 0};
static const char *CN[4] = {"+U", "-U", "+U", "-U"};
enum { PR_CAP = 1 << 21 };
static double wrap14(double v) { return v - 14 * round(v / 14); }
static void pairs(const prec *pr, size_t n, const int64_t *box)
{
    if (n < 2) return;
    const double cs = 16;   /* grid cell, label voxels */
    const int64_t g[3] = {(int64_t)(box[0] / cs) + 1, (int64_t)(box[1] / cs) + 1, (int64_t)(box[2] / cs) + 1}, G = g[0] * g[1] * g[2];
    int64_t *head = malloc(sizeof *head * (size_t)G), *nxt = malloc(sizeof *nxt * n);
    for (int64_t i = 0; i < G; i++) head[i] = -1;
    for (size_t r = 0; r < n; r++) {
        const int64_t c = ((int64_t)(pr[r].p[0] / cs) * g[1] + (int64_t)(pr[r].p[1] / cs)) * g[2] + (int64_t)(pr[r].p[2] / cs);
        nxt[r] = head[c], head[c] = (int64_t)r;
    }
    static const double D[4] = {0.5, 1, 2, 4};
    uint64_t st = 0x243F6A8885A308D3ull;
#define RNG() (st ^= st << 13, st ^= st >> 7, st ^= st << 17, st)
    printf("uw score pairs (%zu records):", n);
    for (int k = 0; k < 4; k++) {
        size_t nt = 0, nx = 0, ok[4] = {0}, okx[4] = {0};
        for (size_t t = 0; t < 400000 && nt < 200000; t++) {
            const prec *A = &pr[RNG() % n];
            double v[3], l = 0;
            do {
                l = 0;
                for (int a = 0; a < 3; a++) v[a] = (double)(RNG() >> 11) / 9007199254740992.0 * 2 - 1, l += v[a] * v[a];
            } while (l > 1 || l < 1e-6);
            const double d = D[k] * 1000 / 4.798 * (0.75 + 0.5 * (double)(RNG() >> 11) / 9007199254740992.0) / sqrt(l);
            int64_t c[3];
            int in = 1;
            for (int a = 0; a < 3; a++) {
                const double q = A->p[a] + v[a] * d;
                in &= q >= 0 && q < (double)box[a];
                c[a] = (int64_t)(q / cs);
            }
            if (!in) continue;
            const int64_t r = head[(c[0] * g[1] + c[1]) * g[2] + c[2]];
            if (r < 0) continue;
            int64_t m = 0;   /* a random record of the cell */
            for (int64_t q = r; q >= 0; q = nxt[q]) m++;
            int64_t pick = (int64_t)(RNG() % (uint64_t)m), q = r;
            while (pick--) q = nxt[q];
            const prec *B = &pr[q];
            const int cross = fabs(wrap14(A->q - B->q)) >= 0.5;
            nt++, nx += cross;
            for (int s = 0; s < NC; s++) {
                const double e = wrap14((CS[s] * A->u + CDa[s] * A->t - A->q) - (CS[s] * B->u + CDa[s] * B->t - B->q));
                if (fabs(e) < 0.5) ok[s]++, okx[s] += cross;
            }
        }
        printf("\n  %.1fmm %zu pairs (%zu cross):", D[k], nt, nx);
        for (int c = 0; c < NC; c++) printf(" %s%s %.4f x %.4f;", CN[c], CDa[c] > 0 ? "+th" : CDa[c] < 0 ? "-th" : "", nt ? (double)ok[c] / nt : NAN, nx ? (double)okx[c] / nx : NAN);
    }
#undef RNG
    printf("\n");
    free(head), free(nxt);
}

static int nax;
static double (*AX)[3];   /* axis control points z y x (native voxels), z ascending */
static void axis_at(double z, double *y, double *x)
{
    if (z <= AX[0][0] || nax == 1) { *y = AX[0][1], *x = AX[0][2]; return; }
    for (int i = 1; i < nax; i++)
        if (z <= AX[i][0]) {
            const double t = (z - AX[i - 1][0]) / (AX[i][0] - AX[i - 1][0]);
            *y = AX[i - 1][1] + t * (AX[i][1] - AX[i - 1][1]), *x = AX[i - 1][2] + t * (AX[i][2] - AX[i - 1][2]);
            return;
        }
    *y = AX[nax - 1][1], *x = AX[nax - 1][2];
}
static int cmpax(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static int read_axis(const char *path)   /* VC umbilicus json: "control_points": [{"x":, "y":, "z":, ...}, ...] */
{
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    const long L = ftell(f);
    rewind(f);
    char *b = malloc((size_t)L + 1);
    if (fread(b, 1, (size_t)L, f) != (size_t)L) return fclose(f), -1;
    b[L] = 0, fclose(f);
    for (char *p = b; (p = strchr(p, '{'));) {
        p++;
        char *e = strchr(p, '}');
        if (!e) break;
        *e = 0;
        double v[3] = {NAN, NAN, NAN};
        const char *k[3] = {"\"z\"", "\"y\"", "\"x\""};
        for (int i = 0; i < 3; i++) {
            const char *q = strstr(p, k[i]);
            if (q && (q = strchr(q, ':'))) v[i] = atof(q + 1);
        }
        if (v[0] == v[0] && v[1] == v[1] && v[2] == v[2]) AX = realloc(AX, sizeof *AX * (size_t)(nax + 1)), memcpy(AX[nax++], v, sizeof v);
        p = e + 1;
    }
    free(b);
    qsort(AX, (size_t)nax, sizeof *AX, cmpax);
    return nax ? 0 : -1;
}

static int cmd_score(int argc, char **argv)
{
    if (argc < 10) return fprintf(stderr, "usage: uw score U.f32 NZ NY NX Z Y X CODES [--f 2] [--i16] [--clamp-z Z1] [--axis FILE [--native 2] [--cut-angle 0] [--rbin 2000] [--zk FILE [--combo 3]]]\n"), 2;
    const int64_t un[3] = {atoll(argv[3]), atoll(argv[4]), atoll(argv[5])}, uo[3] = {atoll(argv[6]), atoll(argv[7]), atoll(argv[8])};
    const int f = atoi(opt(argc, argv, "--f", "2"));
    const double lf = atof(opt(argc, argv, "--native", "2"));   /* native voxels per label voxel (the axis's units) */
    const char *axp = opt(argc, argv, "--axis", nullptr);
    if (axp) {
        if (read_axis(axp)) return fprintf(stderr, "uw score: cannot read the axis %s\n", axp), 1;
        NC = 4, CDa[0] = CDa[1] = 1, CDa[2] = CDa[3] = -1;
    }
    const int64_t zc = atoll(opt(argc, argv, "--clamp-z", "-1"));
    const size_t NU = (size_t)(un[0] * un[1] * un[2]);
    const int i16 = has(argc, argv, "--i16");   /* U as `uw sync --i16` writes it: int16 x128, INT16_MIN without CT */
    const double cut = atof(opt(argc, argv, "--cut-angle", "0"));
    void *Ub = malloc(NU * (i16 ? 2 : 4));
    const float *U = Ub;
    const int16_t *U16 = Ub;
    FILE *fp = uw_open(argv[2], 0);
    if (!Ub || !fp || fread(Ub, i16 ? 2 : 4, NU, fp) != NU) return fprintf(stderr, "uw score: cannot read %zu values from %s\n", NU, argv[2]), 1;
    uw_close(fp, argv[2]);
    zarr *z = zarr_open(argv[9]);
    if (!z) return fprintf(stderr, "uw score: cannot open %s\n", argv[9]), 1;
    int64_t lo[3], n[3];
    for (int d = 0; d < 3; d++) lo[d] = uo[d] * f, n[d] = un[d] * f;
    if (zc >= 0 && lo[0] + n[0] > zc * f) n[0] = zc * f - lo[0];
    if (n[0] <= 0) return fprintf(stderr, "uw score: nothing below --clamp-z\n"), 1;
    tally *tl[4];
    for (int c = 0; c < 4; c++) tl[c] = calloc(1, sizeof *tl[c]);
    enum { NRB = 16 };   /* with --axis: ids per radius bin (--rbin native voxels from the axis) against the whole box's gauge */
    const double rbin = atof(opt(argc, argv, "--rbin", "2000"));
    size_t (*rf)[4][NF] = calloc(NRB, sizeof *rf), rn[NRB] = {0};
    enum { ZK = 200, ZB = 56 };   /* --zk FILE: per (16 phase rows, turn floor(c U)) the error histogram of combination --combo (0.25 turn bins) */
    const char *zkp = opt(argc, argv, "--zk", nullptr);
    const int zc3 = atoi(opt(argc, argv, "--combo", "3")), nzb = (int)(un[0] / 16 + 1);
    uint32_t (*zk)[ZK][ZB] = zkp ? calloc((size_t)nzb, sizeof *zk) : nullptr;
    const size_t plane = (size_t)(n[1] * n[2]);
    const int64_t R = 64;   /* code rows per read */
    uint8_t *cb = malloc((size_t)R * plane);
    size_t nan = 0, npr = 0;
    prec *pr = malloc(sizeof *pr * PR_CAP);
    uint32_t pth = UINT32_MAX;
    for (int64_t z0 = 0; z0 < n[0]; z0 += R) {
        const int64_t r = z0 + R > n[0] ? n[0] - z0 : R;
        if (zarr_read(z, (int64_t[]){lo[0] + z0, lo[1], lo[2]}, (int64_t[]){r, n[1], n[2]}, cb)) return fprintf(stderr, "uw score: code read failed\n"), 1;
        for (int64_t a = 0; a < r; a++)
            for (int64_t b = 0; b < n[1]; b++)
                for (int64_t c = 0; c < n[2]; c++) {
                    const uint8_t cd = cb[((size_t)a * (size_t)n[1] + (size_t)b) * (size_t)n[2] + (size_t)c];
                    if (cd < 1 || cd > 252) continue;
                    const int64_t i0 = (int64_t)lround((z0 + a + 0.5) / f - 0.5), i1 = (int64_t)lround((b + 0.5) / f - 0.5), i2 = (int64_t)lround((c + 0.5) / f - 0.5);
                    if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= un[0] || i1 >= un[1] || i2 >= un[2]) continue;
                    const size_t ui = ((size_t)i0 * (size_t)un[1] + (size_t)i1) * (size_t)un[2] + (size_t)i2;
                    const float u = i16 ? (U16[ui] == INT16_MIN ? NAN : (float)U16[ui] / 128.0f) : U[ui];
                    if (!(u == u)) { nan++; continue; }
                    const double q = (cd - 1) / 18.0;
                    double th = 0;
                    int rb = -1;
                    if (nax) {   /* label voxel centre in native voxels: lf (i + 0.5) */
                        const double zn = lf * (lo[0] + z0 + a + 0.5), yn = lf * (lo[1] + b + 0.5), xn = lf * (lo[2] + c + 0.5);
                        double ay, axx;
                        axis_at(zn, &ay, &axx);
                        rb = (int)fmin(NRB - 1, hypot(yn - ay, xn - axx) / rbin);
                        th = atan2(yn - ay, xn - axx) - cut;   /* from the branch cut (uw sync's --cut-angle), in [0, 1) turn */
                        th = (th - 2 * M_PI * floor(th / (2 * M_PI))) / (2 * M_PI);
                    }
                    {   /* pair records: a deterministic hash subsample (the threshold halves when the buffer fills) */
                        uint64_t h = (uint64_t)(lo[0] + z0 + a) * 0x9E3779B97F4A7C15ull ^ (uint64_t)(lo[1] + b) * 0xC2B2AE3D27D4EB4Full ^ (uint64_t)(lo[2] + c) * 0x165667B19E3779F9ull;
                        h ^= h >> 29, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 32;
                        const uint32_t hh = (uint32_t)h;
                        if (hh < pth) {
                            if (npr == PR_CAP) {
                                pth >>= 1;
                                size_t k2 = 0;
                                for (size_t r = 0; r < npr; r++)
                                    if (pr[r].h < pth) pr[k2++] = pr[r];
                                npr = k2;
                            }
                            if (hh < pth) pr[npr++] = (prec){{(float)(z0 + a), (float)b, (float)c}, (float)u, (float)((cd - 1) / 18.0), (float)th, hh};
                        }
                    }
                    for (int s = 0; s < NC; s++) {
                        tally *t = tl[s];
                        double d = fmod(CS[s] * u + CDa[s] * th - q, 14.0);
                        if (d < 0) d += 14;
                        if (d >= 14) d = 0;
                        t->hist[(int)(d / 14 * NB) % NB]++, t->fine[(int)(d / 14 * NF) % NF]++, t->n++;
                        if (rb >= 0) rf[rb][s][(int)(d / 14 * NF) % NF]++, rn[rb] += s == 0;
                        if (zk && s == zc3) {
                            const int kk = (int)floor(CS[s] * u) + ZK / 2;
                            if (kk >= 0 && kk < ZK) zk[i0 / 16][kk][(int)(d / 14 * ZB) % ZB]++;
                        }
                    }
                }
    }
    if (!tl[0]->n) return fprintf(stderr, "uw score: no labelled voxels in the box (%zu without U)\n", nan), 3;
    for (int c = 0; c < NC; c++) {
        char tag[16];
        snprintf(tag, sizeof tag, "%s%s", CN[c], CDa[c] > 0 ? "+th" : CDa[c] < 0 ? "-th" : "");
        const double g = report(tag, tl[c]);
        if (zk && c == zc3) {   /* lines: z (phase rows, band centre) turn n e-2 e-1 e0 e+1 e+2 other (integer error at the box's gauge) */
            FILE *zf = fopen(zkp, "w");
            for (int b = 0; zf && b < nzb; b++)
                for (int kk = 0; kk < ZK; kk++) {
                    size_t e[6] = {0}, nn = 0;
                    for (int q2 = 0; q2 < ZB; q2++) {
                        const uint32_t v = zk[b][kk][q2];
                        if (!v) continue;
                        const long ei = lround(wrap14((q2 + 0.5) * 14.0 / ZB - g));
                        e[ei >= -2 && ei <= 2 ? ei + 2 : 5] += v, nn += v;
                    }
                    if (nn) fprintf(zf, "%d %d %zu %zu %zu %zu %zu %zu %zu\n", b * 16 + 8, kk - ZK / 2, nn, e[0], e[1], e[2], e[3], e[4], e[5]);
                }
            if (zf) fclose(zf);
        }
        if (!nax) continue;
        printf("  by radius (%s, %g native voxels per bin; ids at the box's gauge):", tag, rbin);
        for (int b = 0; b < NRB; b++) {
            if (rn[b] < 1000) continue;
            size_t ok = 0;
            for (int k = 0; k < NF; k++) {
                const double e = wrap14((k + 0.5) * 14.0 / NF - g);
                if (fabs(e) < 0.5) ok += rf[b][c][k];
            }
            printf(" %g-%g %.3f (%.1f%%);", b * rbin, b == NRB - 1 ? INFINITY : (b + 1) * rbin, (double)ok / (double)rn[b], 100.0 * (double)rn[b] / (double)tl[0]->n);
        }
        printf("\n");
    }
    pairs(pr, npr, n);
    if (nan) printf("  %zu labelled voxels without U, not scored\n", nan);
    free(rf), free(zk), free(cb), free(Ub), free(tl[0]), free(tl[1]), free(tl[2]), free(tl[3]), free(pr), zarr_close(z);
    return 0;
}

int cmd_sync(int argc, char **argv);   /* uwsync.c */
int cmd_wraps(int argc, char **argv);  /* uwwraps.c */
int cmd_wrapdist(int argc, char **argv);   /* uwdist.c */
int cmd_flat(int argc, char **argv);   /* uwflat.c */
int cmd_ink(int argc, char **argv);    /* uwflat.c */
int cmd_judge(int argc, char **argv);  /* uwjudge.c */
int cmd_trace(int argc, char **argv);  /* uwtrace.c */
int cmd_tdown(int argc, char **argv);  /* uwtdown.c */
int main(int argc, char **argv)
{
    if (argc >= 2 && !strcmp(argv[1], "sync")) return cmd_sync(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "wraps")) return cmd_wraps(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "wrapdist")) return cmd_wrapdist(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "flat")) return cmd_flat(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "ink")) return cmd_ink(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "layers")) return cmd_ink(argc, argv);   /* uwflat.c: ink_layers */
    if (argc >= 2 && !strcmp(argv[1], "judge")) return cmd_judge(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "trace")) return cmd_trace(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "tdown")) return cmd_tdown(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "box")) return cmd_box(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "score")) return cmd_score(argc, argv);
    fprintf(stderr, "usage: uw box|score|sync|wraps|wrapdist|flat|ink|layers|judge|trace|tdown ... (see uw.c, uwsync.c, uwwraps.c, uwdist.c, uwflat.c, uwjudge.c, uwtrace.c, uwtdown.c)\n");
    return 2;
}
