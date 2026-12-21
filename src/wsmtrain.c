/* mega wsmtrain: WSM v3 trained further on synthetic blocks with exact turns (docs in the usage below). Two optional extra inputs, each joined
   through 1^3 convs that start at ZERO, so the net starts as v3 bit for bit: the hint (WSM_HINT, resenc.c), the phase already known in part of
   the tile (from the tile beside it), and the 2.4 um CT (WSM_FINE).
   A block: DIR/{ct,turn,sheet,skip} (zarr; turn i16 x 1024, whole at a sheet's middle), DIR/block.json, DIR/v3 = mega wsm --i16's tiles of it.
   A window of 192^3 is a crop at a random scale s (--scale LO,HI: s 1.4 = sheets 1.4 x as thick), flipped and transposed.
   Loss: r = phase - hand x turn on papyrus, r less its mean, and r's differences 6 and 16 cells of 96^3 apart, all sqrt(r^2 + .05^2); the
   hand (which way the phase grows) differs from tile to tile in v3 and is the net's to choose. A hinted window is first run without its hint
   (no gradient), and the hint and the loss take the hand of that answer, as mega wsmc does. v3's own band is kept by a small loss. */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "mega.h"
#include "resenc.h"
#include "wsmblk.h"
extern nt WSM_HINT;   /* resenc.c */
enum { S = 192, H = 96, H3 = H * H * H, S3 = S * S * S, NQ = 6 };
enum { K_EMPTY, K_TRUTH, K_V3, K_TURN, K_DRIFT, K_SHEET, NK };
static const char *const KN[NK] = {"empty", "truth", "v3", "turn-off", "drift", "wrong-sheet"};
typedef struct { char dir[1024]; nt_arr *ct, *tn, *sh, *sk, *id; int64_t n; float off; int nt3; int64_t (*o3)[3]; int *id3; } blk;
static blk *BL[2];
static int NB[2], NOHINT, ONE = -1;   /* ONE: the block to draw from (-1: any) */
static int make(win *w, int q, uint64_t seed, int kind);
static void walloc(win *w);
static double SLO = 0.7, SHI = 1.4;
static uint64_t SEED = 1;

static uint64_t rn(uint64_t *s) { uint64_t z = *s += 0x9e3779b97f4a7c15ull; z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static double ru(uint64_t *s) { return (double)(rn(s) >> 11) * 0x1p-53; }
static nt_arr *opn(const char *d, const char *n)
{
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", d, n);
    nt_arr *a = nt_arr_open(p);
    if (a) nt_arr_cache(a, 96ll << 20);
    return a;
}
static int load_blocks(const char *list, int q)
{
    FILE *f = fopen(list, "r");
    char l[1024];
    if (!f) return fprintf(stderr, "mega wsmtrain: no %s\n", list), 1;
    while (fgets(l, sizeof l, f)) {
        l[strcspn(l, "\r\n")] = 0;
        if (!*l || *l == '#') continue;
        BL[q] = realloc(BL[q], sizeof(blk) * (size_t)(NB[q] + 1));
        blk *b = &BL[q][NB[q]];
        memset(b, 0, sizeof *b);
        snprintf(b->dir, sizeof b->dir, "%s", l);
        char p[1200], js[8192] = "";
        snprintf(p, sizeof p, "%s/block.json", l);
        FILE *j = fopen(p, "r");
        if (j) js[fread(js, 1, sizeof js - 1, j)] = 0, fclose(j);
        if (strstr(js, "\"axis_inside\":true")) { printf("mega wsmtrain: %s holds the scroll's axis (a step of a turn): left out\n", l); continue; }
        const char *of = strstr(js, "\"turn_offset\":");
        b->off = of ? strtof(of + 14, nullptr) : 0;
        b->ct = opn(l, "ct"), b->tn = opn(l, "turn"), b->sh = opn(l, "sheet"), b->sk = opn(l, "skip"), b->id = opn(l, "id");
        if (!b->ct || !b->tn || !b->sh || !b->id) return fprintf(stderr, "mega wsmtrain: %s: %s\n", l, nt_data_error()), 1;
        int64_t sh[3];
        nt_arr_shape(b->ct, sh), b->n = sh[0];
        if (sh[1] != b->n || sh[2] != b->n || b->n < S) return fprintf(stderr, "mega wsmtrain: %s: not a cube of %d or more\n", l, S), 1;
        snprintf(p, sizeof p, "%s/v3/tiles.tsv", l);
        FILE *t = fopen(p, "r");
        for (char r[256]; t && fgets(r, sizeof r, t);) {
            int id;
            long long g[3], o[3];
            if (sscanf(r, "%d %lld %lld %lld %lld %lld %lld", &id, g, g + 1, g + 2, o, o + 1, o + 2) != 7) continue;
            b->o3 = realloc(b->o3, sizeof *b->o3 * (size_t)(b->nt3 + 1)), b->id3 = realloc(b->id3, sizeof(int) * (size_t)(b->nt3 + 1));
            for (int a = 0; a < 3; a++) b->o3[b->nt3][a] = o[a];
            b->id3[b->nt3++] = id;
        }
        if (t) fclose(t);
        NB[q]++;
    }
    fclose(f);
    return NB[q] ? 0 : (fprintf(stderr, "mega wsmtrain: no blocks in %s\n", list), 1);
}
typedef struct { int16_t p[H3]; uint8_t b[H3], f[H3]; } tile3;
static int rd3(const blk *b, int k, tile3 *t)
{
    char p[1200];
    snprintf(p, sizeof p, "%s/v3/t%07d.bin", b->dir, b->id3[k]);
    FILE *f = fopen(p, "rb");
    const int ok = f && fread(t->p, 2, H3, f) == H3 && fread(t->b, 1, H3, f) == H3 && fread(t->f, 1, H3, f) == H3;
    if (f) fclose(f);
    return ok ? 0 : (fprintf(stderr, "mega wsmtrain: cannot read %s (mega wsm --i16 --nonzero-in)\n", p), 1);
}
/* the tile's phase (turns) and band at block voxel p; 0 outside it */
static int at3(const tile3 *t, const int64_t o[3], const double p[3], float *ph, float *bd)
{
    double f[3];
    int i[3];
    for (int a = 0; a < 3; a++) {
        const double c = (p[a] - (double)o[a] - 0.5) / 2;
        if (c < -0.25 || c > H - 0.75) return 0;
        i[a] = (int)fmin(fmax(floor(c), 0), H - 2), f[a] = fmin(fmax(c - i[a], 0), 1);
    }
    double q = 0, b = 0;
    for (int k = 0; k < 8; k++) {
        const size_t j = (size_t)(((i[0] + (k >> 2)) * H + i[1] + (k >> 1 & 1)) * H + i[2] + (k & 1));
        const double w = (k >> 2 ? f[0] : 1 - f[0]) * (k >> 1 & 1 ? f[1] : 1 - f[1]) * (k & 1 ? f[2] : 1 - f[2]);
        q += w * t->p[j], b += w * t->b[j];
    }
    *ph = (float)(q / 2048), *bd = (float)(b / 255);
    return 1;
}
/* a tile's hand and offset against the truth where both are on papyrus: phase = hand x turn + off (median) */
int wsmblk_load(const char *list, int q) { return load_blocks(list, q); }
int wsmblk_make(win *w, int q, uint64_t seed, double lo, double hi, int one)
{
    SLO = lo, SHI = hi, NOHINT = 1, ONE = one;
    return make(w, q, seed, K_EMPTY);
}
int wsmblk_n(int q) { return NB[q]; }
const char *wsmblk_dir(int q, int i) { return BL[q][i].dir; }
void wsmblk_alloc(win *w) { walloc(w); }
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static int fit3(const float *v, const float *t, const float *m, const float *in, float *hand, float *off)
{
    double n = 0, sv = 0, st = 0, svt = 0;
    for (int i = 0; i < H3; i += 3) if (m[i] > 0 && in[i] > 0) n++, sv += v[i], st += t[i], svt += (double)v[i] * t[i];
    if (n < 500) return 1;
    *hand = svt - sv * st / n >= 0 ? 1.f : -1.f;
    float *r = malloc(sizeof(float) * (H3 / 3 + 1));
    int k = 0;
    for (int i = 0; i < H3; i += 3) if (m[i] > 0 && in[i] > 0) r[k++] = v[i] - *hand * t[i];
    qsort(r, (size_t)k, sizeof *r, cmpf);
    *off = r[k / 2];
    free(r);
    return 0;
}
static int make(win *w, int q, uint64_t seed, int kind)
{
    uint64_t r = seed;
    const int bi = (int)(ru(&r) * NB[q]);
    const blk *b = &BL[q][ONE >= 0 ? ONE : bi];
    const double s = w->s = SLO * pow(SHI / SLO, ru(&r)), st = 1 / s, ext = S * st;
    int64_t lo[3], e = (int64_t)ceil(ext) + 3;
    double o[3];
    if (e > b->n) return fprintf(stderr, "mega wsmtrain: %s too small for scale %.2f\n", b->dir, s), 1;
    for (int a = 0; a < 3; a++) o[a] = ru(&r) * ((double)b->n - ext), lo[a] = (int64_t)fmin(floor(o[a]), (double)(b->n - e)), lo[a] = lo[a] < 0 ? 0 : lo[a];
    const int fl = (int)(rn(&r) & 7), sw = (int)(rn(&r) & 1);
    const int64_t cr[6] = {lo[0], lo[1], lo[2], e, e, e}, e3 = e * e * e;
    uint8_t *ct = malloc((size_t)e3), *sh = malloc((size_t)e3), *sk = calloc((size_t)e3, 1);
    float *tn = malloc(sizeof(float) * (size_t)e3), *id = malloc(sizeof(float) * (size_t)e3);
    int bad = nt_arr_read(b->ct, cr, NT_D_U8, ct) || nt_arr_read(b->sh, cr, NT_D_U8, sh) || nt_arr_read(b->tn, cr, NT_D_F32, tn) || nt_arr_read(b->id, cr, NT_D_F32, id) || (b->sk && nt_arr_read(b->sk, cr, NT_D_U8, sk));
    if (bad) return fprintf(stderr, "mega wsmtrain: %s: %s\n", b->dir, nt_data_error()), 1;
    /* window voxel i of axis a -> block voxel (its centre), before the y x swap */
#define POS(a, i) (o[a] + ((fl >> (a) & 1 ? (double)S - 1 - (i) : (double)(i)) + 0.5) * st - 0.5)
    static _Thread_local float gz[2 * S];
    const int ss = st > 1.15 ? 2 : 1;
    int64_t (*ix)[2 * S] = malloc(sizeof(int64_t[3][2 * S]));
    float (*fx)[2 * S] = malloc(sizeof(float[3][2 * S]));
    for (int a = 0; a < 3; a++)
        for (int i = 0; i < S * ss; i++) {
            const double p = fmin(fmax(POS(a, ss == 1 ? (double)i : (i - 0.5) / 2) - (double)lo[a], 0), (double)e - 1.001);
            ix[a][i] = (int64_t)p, fx[a][i] = (float)(p - floor(p));
        }
    const double gm = exp((ru(&r) - 0.5) * 0.5), ns = ru(&r) < 0.5 ? ru(&r) * 5 : 0;
    float lut[256];
    for (int i = 0; i < 256; i++) lut[i] = (float)(255 * pow(i / 255.0, gm));
    for (int z = 0; z < S; z++)
        for (int y = 0; y < S; y++) {
            memset(gz, 0, sizeof gz);
            for (int k = 0; k < ss * ss; k++) {
                const int a = z * ss + k / ss, c = y * ss + k % ss;
                const float fz = fx[0][a], fy = fx[1][c];
                const uint8_t *p = ct + (ix[0][a] * e + ix[1][c]) * e;
                for (int x = 0; x < S * ss; x++) {
                    const uint8_t *g = p + ix[2][x];
                    const float f = fx[2][x];
#define L2(d) ((float)g[d] + f * (float)(g[(d) + 1] - g[d]))
                    const float a0 = L2(0), a1 = L2(e), b0 = L2(e * e), b1 = L2(e * e + e);
                    const float u0 = a0 + fy * (a1 - a0), u1 = b0 + fy * (b1 - b0);
                    gz[x / ss] += u0 + fz * (u1 - u0);
                }
            }
            for (int x = 0; x < S; x++) {
                const float v = gz[x] / (float)(ss * ss * ss);
                float c = v > 0 ? lut[(int)v] + (v - floorf(v)) * (lut[(int)fminf(v + 1, 255)] - lut[(int)v]) : 0;
                if (ns > 0 && v > 0) c += (float)(ns * (ru(&r) + ru(&r) + ru(&r) - 1.5) * 2);
                w->u[sw ? (z * S + x) * S + y : (z * S + y) * S + x] = v > 0.5f ? (uint8_t)fminf(fmaxf(c + 0.5f, 1), 255) : 0;
            }
        }
    /* the truth and v3's band on the 96^3 grid */
    tile3 *T = malloc(sizeof *T);
    float *P = malloc(sizeof(float) * H3), *I = malloc(sizeof(float) * H3), *hv = calloc(H3, sizeof(float)), *hm = calloc(H3, sizeof(float));
    double (*bp)[3] = malloc(sizeof *bp * H3);
    int64_t npap = 0;
    double mt = 0;
    for (int z = 0; z < H; z++) for (int y = 0; y < H; y++) for (int x = 0; x < H; x++) {
        const int i = sw ? (z * H + x) * H + y : (z * H + y) * H + x;
        bp[i][0] = POS(0, 2 * z + 0.5), bp[i][1] = POS(1, 2 * y + 0.5), bp[i][2] = POS(2, 2 * x + 0.5);
        int64_t c[3];
        for (int a = 0; a < 3; a++) c[a] = (int64_t)fmin(fmax(rint(bp[i][a]) - (double)lo[a], 0), (double)e - 1);
        const int64_t j = (c[0] * e + c[1]) * e + c[2];
        w->m[i] = sh[j] && !sk[j] && tn[j] > -32000, w->t[i] = w->m[i] > 0 ? tn[j] / 1024 + b->off + 64 * rintf((id[j] - b->off - tn[j] / 1024) / 64) : 0;   /* (block.json's turn_offset; an older block has none and wraps every 64 turns: id, the whole turn, says which) */
        /* (tw: the turn in the air too, where the block has one; the 64-turn wrap undone from papyrus only, so not in an old block's air) */
        w->tw[i] = tn[j] <= -32000 || (sk[j] && sh[j]) ? NAN : w->m[i] > 0 ? w->t[i] : tn[j] / 1024 + b->off;
        npap += w->m[i] > 0, mt += w->t[i];
    }
    mt /= (double)(npap ? npap : 1);
    for (int i = 0; i < H3; i++) if (w->m[i] > 0) w->t[i] -= (float)mt;
    for (int i = 0; i < H3; i++) w->tw[i] -= (float)mt;
    free(ct), free(sh), free(sk), free(tn), free(id), free(ix), free(fx);
    memset(w->b3, 0, sizeof(float) * H3), memset(w->mb, 0, sizeof(float) * H3), memset(w->hint, 0, sizeof(float) * 4 * H3);
    /* v3's tile nearest the window's middle: its band there */
    if (b->nt3) {
        int best = 0;
        double bd = 1e30;
        for (int k = 0; k < b->nt3; k++) {
            double d = 0;
            for (int a = 0; a < 3; a++) d += pow((double)b->o3[k][a] + S / 2 - (o[a] + ext / 2), 2);
            if (d < bd) bd = d, best = k;
        }
        if (rd3(b, best, T)) return 1;
        for (int i = 0; i < H3; i++) { float p, c; if (at3(T, b->o3[best], bp[i], &p, &c)) w->b3[i] = c, w->mb[i] = 1; }
    }
    /* the hint, in the truth's units (hand and offset taken off) */
    double sh3[3] = {0};
    if (kind < 0) { const double u = ru(&r); kind = u < 0.4 ? K_EMPTY : u < 0.7 ? K_V3 : u < 0.8 ? K_TRUTH : u < 0.8667 ? K_TURN : u < 0.9333 ? K_DRIFT : K_SHEET; }
    if (NOHINT) kind = K_EMPTY;
    const int bad3 = kind >= K_TURN && b->nt3 && (rn(&r) & 1);   /* (a spoiled hint: made from v3's as often as from the truth) */
    if (kind == K_SHEET) {
        double l = 0;
        for (int a = 0; a < 3; a++) sh3[a] = ru(&r) - 0.5, l += sh3[a] * sh3[a];
        for (int a = 0; a < 3; a++) sh3[a] *= (5 + 7 * ru(&r)) / sqrt(l + 1e-9);   /* (5-12 cells: about one sheet over) */
    }
    if ((kind == K_V3 || bad3) && b->nt3) {
        int nt3 = 1 + (int)(rn(&r) & 1);
        for (int k = 0; k < 60 && nt3; k++) {
            const int j = (int)(ru(&r) * b->nt3);
            double ov = 1;
            for (int a = 0; a < 3; a++) ov *= fmax(0, fmin(o[a] + ext, (double)(b->o3[j][a] + S)) - fmax(o[a], (double)b->o3[j][a])) / ext;
            if (ov < 0.08 || ov > 0.65) continue;
            if (rd3(b, j, T)) return 1;
            for (int i = 0; i < H3; i++) {
                float c;
                double p[3];
                for (int a = 0; a < 3; a++) p[a] = bp[i][a];
                I[i] = at3(T, b->o3[j], p, &P[i], &c) && c >= 0.5f;
            }
            float hd, of;
            if (fit3(P, w->t, w->m, I, &hd, &of)) continue;
            for (int i = 0; i < H3; i++) if (I[i] > 0 && hm[i] == 0) hv[i] = hd * (P[i] - of), hm[i] = 1;
            nt3--;
        }
    } else if (kind != K_EMPTY) {
        for (int k = 1 + (int)(rn(&r) % 3); k; k--) {
            const int a = (int)(rn(&r) % 3), far = (int)(rn(&r) & 1), d = 10 + (int)(ru(&r) * 50);
            for (int i = 0; i < H3; i++) {
                const int c = a == 0 ? i / (H * H) : a == 1 ? i / H % H : i % H;
                if ((far ? H - 1 - c : c) < d && w->m[i] > 0) hv[i] = w->t[i], hm[i] = 1;
            }
        }
    }
    if (kind >= K_TURN) {
        int64_t c0 = 0, n = 0;
        const int a = (int)(rn(&r) % 3), up = (int)(rn(&r) & 1);
#define CO(i) (a == 0 ? (i) / (H * H) : a == 1 ? (i) / H % H : (i) % H)
        for (int i = 0; i < H3; i++) if (hm[i] > 0) c0 += CO(i), n++;
        const double c = n ? (double)c0 / (double)n + (ru(&r) - 0.5) * 20 : 0, dr = (0.5 + ru(&r)) * (up ? 1 : -1);
        if (kind == K_TURN) { for (int i = 0; i < H3; i++) if (hm[i] > 0 && (double)CO(i) > c) hv[i] += up ? 1 : -1; }
        else if (kind == K_DRIFT) { for (int i = 0; i < H3; i++) if (hm[i] > 0) hv[i] += (float)(dr * (CO(i) - c) / H); }
        else {
            memcpy(P, hv, sizeof(float) * H3), memcpy(I, hm, sizeof(float) * H3);
            for (int z = 0; z < H; z++) for (int y = 0; y < H; y++) for (int x = 0; x < H; x++) {
                const int i = (z * H + y) * H + x, zz = z + (int)lrint(sh3[0]), yy = y + (int)lrint(sh3[1]), xx = x + (int)lrint(sh3[2]);
                if (hm[i] == 0) continue;
                const int j = (zz * H + yy) * H + xx;
                if (zz < 0 || yy < 0 || xx < 0 || zz >= H || yy >= H || xx >= H || I[j] == 0) hm[i] = 0;
                else hv[i] = P[j];
            }
        }
    }
    const float hand = 1;   /* (rehand turns it to the net's own) */
    double n = 0, mh = 0;
    for (int i = 0; i < H3; i++) if (hm[i] > 0) n++, mh += hv[i];
    w->nh = (int)n, w->kind = kind, w->pen[0] = w->pen[1] = 0;
    if (n > 200) {
        mh /= n;
        w->pen[hand > 0] = 100;   /* (pen[0] the loss at hand +, [1] at -: the hint's hand has none) */
        for (int i = 0; i < H3; i++) if (hm[i] > 0) {
            const float a = (float)(2 * M_PI) * hand * hv[i];
            w->hint[i] = cosf(a), w->hint[H3 + i] = sinf(a), w->hint[2 * H3 + i] = hand * (float)((hv[i] - mh) / 4), w->hint[3 * H3 + i] = w->mb[i] > 0 ? fmaxf(w->b3[i], 0.5f) : 1;
        }
    } else w->nh = 0, w->kind = K_EMPTY;
    static _Thread_local uint8_t f96[H3];
    const int ok = wsm_tile_in(w->u, S, WSM_NONZERO, w->x, w->fg, f96);
    free(T), free(P), free(I), free(hv), free(hm), free(bp);
    return ok && npap > 2000 ? 0 : -1;   /* (-1: an empty window, draw again) */
}
static void walloc(win *w)
{
    w->u = malloc(S3), w->x = malloc(sizeof(float) * S3), w->fg = malloc(sizeof(float) * S3), w->hint = malloc(sizeof(float) * 4 * H3);
    float **q[] = {&w->t, &w->m, &w->b3, &w->mb, &w->tw};
    for (int i = 0; i < 5; i++) *q[i] = malloc(sizeof(float) * H3);
}
static win WQ[NQ];
static _Atomic long long NEXT, DONE;   /* windows begun; windows used */
static _Atomic int STOP, FAIL;
static void *worker(void *v)
{
    (void)v;
    for (;;) {
        const long long i = atomic_fetch_add(&NEXT, 1);
        win *w = &WQ[i % NQ];
        while (i >= atomic_load(&DONE) + NQ && !atomic_load(&STOP)) usleep(500);
        if (atomic_load(&STOP)) return nullptr;
        int rc = -1;
        for (uint64_t k = 0; rc < 0 && k < 100; k++) rc = make(w, 0, SEED * 1000003 + (uint64_t)i * 7919 + k * 104729, -1);
        if (rc) atomic_store(&FAIL, 1);
        atomic_store(&w->full, 1);
    }
}
static nt chb(nt r) { return nt_adds(nt_sqrt(nt_adds(nt_square(r), 0.0025)), -0.05); }
static nt cut(nt x, int a, int64_t lo, int64_t hi)
{
    int64_t p[5] = {0, 0, 0, 0, 0}, q[5];
    for (int i = 0; i < 5; i++) q[i] = nt_dim(x, i);
    p[a] = lo, q[a] = hi;
    return nt_slice(x, p, q);
}
/* one hand's loss */
static nt lhand(nt ph, nt t, nt m, nt nm, double hand)
{
    nt r = nt_mul(nt_sub(ph, nt_muls(t, hand)), m);
    nt l = nt_div(nt_sum_all(nt_mul(chb(nt_sub(r, nt_div(nt_sum_all(r), nm))), m)), nm);
    static const int D[2] = {6, 16};
    for (int k = 0; k < 2; k++)
        for (int a = 2; a < 5; a++) {
            nt mm = nt_mul(cut(m, a, D[k], H), cut(m, a, 0, H - D[k]));
            l = nt_add(l, nt_muls(nt_div(nt_sum_all(nt_mul(chb(nt_sub(cut(r, a, D[k], H), cut(r, a, 0, H - D[k]))), mm)), nt_adds(nt_sum_all(mm), 1)), 1.0 / 3));
        }
    return l;
}
static nt graph(const win *w, nt *ph, nt *lb, nt *bd96)
{
    const int64_t s1[5] = {1, 1, S, S, S}, h1[5] = {1, 1, H, H, H}, h4[5] = {1, 4, H, H, H};
    WSM_HINT = NOHINT ? nullptr : nt_input(NT_F32, 5, h4, w->hint);
    nt h[RESENC_MAXH], bd, Q, p96, dph, phic, cs;
    resenc_forward(&RESENC_DINO_GUIDED, nt_input(NT_F32, 5, s1, w->x), h);
    mega_wsm_heads(nt_input(NT_F32, 5, s1, w->fg), &bd, &Q, &p96, &dph, &phic, &cs);
    nt m = nt_input(NT_F32, 5, h1, w->m), t = nt_input(NT_F32, 5, h1, w->t), mb = nt_input(NT_F32, 5, h1, w->mb), b3 = nt_input(NT_F32, 5, h1, w->b3);
    *ph = nt_add(p96, dph);
    nt nm = nt_adds(nt_sum_all(m), 1);
    nt lp = nt_min(nt_add(lhand(*ph, t, m, nm, 1), nt_input(NT_F32, 0, nullptr, &w->pen[0])), nt_add(lhand(*ph, t, m, nm, -1), nt_input(NT_F32, 0, nullptr, &w->pen[1])));
    *bd96 = nt_avg_pool(nt_sigmoid(bd), (int[]){2, 2, 2}, (int[]){2, 2, 2}, nullptr);
    *lb = nt_div(nt_sum_all(nt_mul(nt_square(nt_sub(*bd96, b3)), mb)), nt_adds(nt_sum_all(mb), 1));
    return lp;
}
/* a tile's phase against the truth, on the host: shares of papyrus pairs 6 cells (12 voxels) apart more than a quarter and more than half a turn off,
   and among pairs whose true step is over 3/4 of a turn, the share right within a half; the hand that fits better (the hint's when it has one) */
static void judge(const float *ph, const win *w, double out[4])
{
    double best = 1e30;
    for (int h = 0; h < 2; h++) {
        if (w->pen[h] > 0) continue;
        const float hand = h ? -1.f : 1.f;
        double n = 0, q = 0, f = 0, na = 0, ra = 0, rm = 0, rs = 0, np = 0;
        for (int i = 0; i < H3; i++) if (w->m[i] > 0) { const double r = ph[i] - hand * w->t[i]; rm += r, rs += r * r, np++; }
        for (int a = 0; a < 3; a++) {
            const int st = a == 0 ? H * H : a == 1 ? H : 1;
            for (int i = 0; i < H3; i++) {
                const int c = a == 0 ? i / (H * H) : a == 1 ? i / H % H : i % H;
                if (c + 6 >= H || w->m[i] == 0 || w->m[i + 6 * st] == 0) continue;
                const float dt = hand * (w->t[i + 6 * st] - w->t[i]), e = fabsf(ph[i + 6 * st] - ph[i] - dt);
                n++, q += e > 0.25f, f += e > 0.5f;
                if (fabsf(dt) > 0.75f) na++, ra += e < 0.5f;
            }
        }
        const double sd = sqrt(fmax(rs / fmax(np, 1) - pow(rm / fmax(np, 1), 2), 0));
        if (sd < best) best = sd, out[0] = 100 * q / fmax(n, 1), out[1] = 100 * f / fmax(n, 1), out[2] = na > 0 ? 100 * ra / na : NAN, out[3] = sd;
    }
}
/* turns w's hint and loss to the hand the net gives the window when it is told nothing; the hand is measured on the hinted cells, as in use */
static void rehand(win *w)
{
    if (w->kind == K_EMPTY || NOHINT) return;
    static float *z, *ph;
    if (!z) z = calloc(4 * H3, sizeof(float)), ph = malloc(sizeof(float) * H3);
    float *h = w->hint;
    w->hint = z;
    nt_step_begin();
    nt p, lb, bd;
    (void)graph(w, &p, &lb, &bd);
    nt_out(p, ph);
    nt_step_end();
    w->hint = h;
    double n = 0, a = 0, b = 0, ab = 0;
    for (int i = 0; i < H3; i++) if (h[3 * H3 + i] > 0) { const double v = h[2 * H3 + i]; n++, a += ph[i], b += v, ab += ph[i] * v; }
    if (ab - a * b / fmax(n, 1) < 0) {
        for (int i = H3; i < 3 * H3; i++) h[i] = -h[i];
        const float q = w->pen[0];
        w->pen[0] = w->pen[1], w->pen[1] = q;
    }
}
static int VN = 0;
static win *VW;
static int NP, NG[2];
static nt *PP, *PG[2];
static int *GR;
static int validate(int step)
{
    float *ph = malloc(sizeof(float) * H3), l[2];
    double s[NK][5] = {0}, c[3][5] = {0};
    int n[NK] = {0}, nc[3] = {0};
    for (int v = 0; v < VN; v++) {
        rehand(&VW[v]);
        nt_step_begin();
        nt p, lb, bd, lp = graph(&VW[v], &p, &lb, &bd);
        nt_out(p, ph), nt_out(lp, l), nt_out(lb, l + 1);
        nt_step_end();
        double o[4];
        judge(ph, &VW[v], o);
        const int k = VW[v].kind, b = VW[v].s < 0.88 ? 0 : VW[v].s < 1.13 ? 1 : 2;
        s[k][0] += l[0], n[k]++, c[b][0] += l[0], nc[b]++;
        for (int i = 0; i < 4; i++) { const double q = o[i] == o[i] ? o[i] : 100; s[k][i + 1] += q, c[b][i + 1] += q; }
    }
    for (int k = 0; k < NK + 3; k++) {
        const double *q = k < NK ? s[k] : c[k - NK];
        const double m = k < NK ? n[k] : nc[k - NK];
        if (m > 0) printf("val %d %-12s n %2.0f loss %.4f | 12 voxels: over 1/4 turn off %.1f%%, over 1/2 %.1f%%; next sheet right %.1f%%; spread %.2f turns\n", step,
                          k < NK ? KN[k] : (const char *[]){"thin (<.88)", "as is", "thick(>1.13)"}[k - NK], m, q[0] / m, q[1] / m, q[2] / m, q[3] / m, q[4] / m);
    }
    fflush(stdout);
    free(ph);
    return 0;
}
int cmd_wsmtrain(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: mega wsmtrain CKPT(WSM v3, or a .nwc of this) BLOCKS.txt OUTDIR [--val BLOCKS.txt] [--val-n 24] [--val-every 250] [--steps 1000] [--lr 3e-4 (new parts)] "
                                         "[--lr-v3 2e-5] [--warmup 50] [--scale .7,1.4] [--no-hint 1] [--band .5] [--workers 6] [--save 500] [--seed 1] [--gnorm 0,100] [--dump DIR (windows as made; no net)]\n"), 2;
    const char *ck = argv[2], *out = argv[4], *vl = nullptr, *dump = nullptr;
    int steps = 1000, warm = 50, nw = 6, save = 500, ve = 250, vn = 24, g0 = 0, g1 = 100;
    double lr = 3e-4, lr3 = 2e-5, wb = 0.5;
    for (int i = 5; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!strcmp(a, "--val")) vl = v;
        else if (!strcmp(a, "--val-n")) vn = atoi(v);
        else if (!strcmp(a, "--val-every")) ve = atoi(v);
        else if (!strcmp(a, "--steps")) steps = atoi(v);
        else if (!strcmp(a, "--lr")) lr = atof(v);
        else if (!strcmp(a, "--lr-v3")) lr3 = atof(v);
        else if (!strcmp(a, "--warmup")) warm = atoi(v);
        else if (!strcmp(a, "--no-hint")) NOHINT = atoi(v);
        else if (!strcmp(a, "--band")) wb = atof(v);
        else if (!strcmp(a, "--workers")) nw = atoi(v);
        else if (!strcmp(a, "--save")) save = atoi(v);
        else if (!strcmp(a, "--seed")) SEED = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--dump")) dump = v;
        else if (!strcmp(a, "--gnorm") && sscanf(v, "%d,%d", &g0, &g1) == 2) {}
        else if (!strcmp(a, "--scale") && sscanf(v, "%lf,%lf", &SLO, &SHI) == 2 && SLO > 0 && SHI >= SLO) {}
        else return fprintf(stderr, "mega wsmtrain: %s %s?\n", a, v), 2;
    }
    if (nw < 1 || steps < 0 || ve < 1 || save < 1) return fprintf(stderr, "mega wsmtrain: bad settings\n"), 2;
    if (load_blocks(argv[3], 0) || (vl && load_blocks(vl, 1))) return 1;
    if (vl) {   /* (the same windows whatever the arm: every hint kind in turn, scale over the whole .7-1.4) */
        const double a = SLO, b = SHI;
        SLO = 0.7, SHI = 1.4;
        VN = vn, VW = calloc((size_t)vn, sizeof *VW);
        for (int v = 0; v < VN; v++) {
            walloc(&VW[v]);
            int rc = -1;
            for (uint64_t k = 0; rc < 0 && k < 100; k++) rc = make(&VW[v], 1, 0x5eed0000ull + (uint64_t)v * 31337 + k * 999983, v % NK);
            if (rc) return 1;
        }
        SLO = a, SHI = b;
    }
    if (dump) {
        win w = {0};
        walloc(&w);
        for (int i = 0; i < 12; i++) {
            const int rc = make(&w, 0, SEED * 1000003 + (uint64_t)i * 7919, i % NK);
            char p[64];
            printf("window %d: rc %d kind %s scale %.3f hinted cells %d\n", i, rc, KN[w.kind], w.s, w.nh);
            if (rc) continue;
            snprintf(p, sizeof p, "w%02d.ct.u8", i), wfile(dump, p, w.u, S3);
            const void *b[] = {w.t, w.m, w.hint, w.b3};
            for (int k = 0; k < 4; k++) snprintf(p, sizeof p, "w%02d.%s.f32", i, (const char *[]){"t", "m", "hint", "b3"}[k]), wfile(dump, p, b[k], sizeof(float) * H3 * (k == 2 ? 4 : 1));
        }
        return 0;
    }
    setenv("MEGA_BASE", "wsm2", 1);
    mega_set_base(ck);
    for (int i = 0; i < NQ; i++) walloc(&WQ[i]);
    pthread_t *th = malloc(sizeof *th * (size_t)nw);
    for (int i = 0; i < nw; i++) pthread_create(&th[i], nullptr, worker, nullptr);
    nt_opt opt[2] = {0};
    double tl = now(), sl = 0, sb = 0, tw = 0;
    int ns = 0;
    char p[1300];
    snprintf(p, sizeof p, "%s/log.txt", out);
    if (wfile(out, "log.txt", "", 0)) return fprintf(stderr, "mega wsmtrain: cannot write in %s\n", out), 1;
    {   /* the parameters: a first forward, then the weights */
        while (!atomic_load(&WQ[0].full)) usleep(1000);
        if (atomic_load(&FAIL)) return 1;
        nt_step_begin();
        nt ph, lb, bd;
        (void)graph(&WQ[0], &ph, &lb, &bd);
        const char *e = strrchr(ck, '.');
        if (e && !strcmp(e, ".nwc") ? nt_load(ck) : wsm_load_torch(ck)) return fprintf(stderr, "mega wsmtrain: %s: cannot load\n", ck), 1;
        nt_step_end();
        NP = resenc_params(nullptr, nullptr);
        PP = malloc(sizeof(nt) * (size_t)NP), GR = malloc(sizeof(int) * (size_t)NP);
        const char **nm = malloc(sizeof *nm * (size_t)NP);
        resenc_params(PP, nm);
        for (int q = 0; q < 2; q++) PG[q] = malloc(sizeof(nt) * (size_t)NP);
        for (int i = 0; i < NP; i++) {   /* 0 new, 1 backbone, 2 decoder, 3 phase heads, 4 phasor head, 5 band, 6 Q and ink (no loss) */
            GR[i] = !strncmp(nm[i], "hint.", 5) || !strncmp(nm[i], "fine.", 5) ? 0 : wsm_group(i) ? wsm_group(i) : strstr(nm[i], "phi_") ? 3 : strstr(nm[i], "phasor") ? 4 : strstr(nm[i], "band") ? 5 : 6;
            if (GR[i] < 6) PG[GR[i] > 0][NG[GR[i] > 0]++] = PP[i];
        }
        for (int q = 0; q < 2; q++) if (NG[q]) nt_opt_init(&opt[q], NT_ADAMW, NG[q], PG[q]), opt[q].wd = 0;
        printf("mega wsmtrain: %d blocks (%d to check), %d new tensors, %d of v3's trained, %d left; scale %.2f-%.2f, %s\n", NB[0], NB[1], NG[0], NG[1], NP - NG[0] - NG[1], SLO, SHI, NOHINT ? "no hints" : "hints");
        free(nm);
    }
    if (VN) validate(0);
    nt *g[2] = {malloc(sizeof(nt) * (size_t)NP), malloc(sizeof(nt) * (size_t)NP)};
    for (int st = 0; st < steps; st++) {
        win *w = &WQ[st % NQ];
        const double t0 = now();
        while (!atomic_load(&w->full)) usleep(200);
        if (atomic_load(&FAIL)) return 1;
        tw += now() - t0;
        const double k = st < warm ? (st + 1.0) / warm : 0.05 + 0.95 * 0.5 * (1 + cos(M_PI * (st - warm) / (double)(steps > warm ? steps - warm : 1)));
        opt[0].lr = lr * k, opt[1].lr = lr3 * k;
        float l[2], gn[6] = {0}, spr = 0;
        rehand(w);
        nt_step_begin();
        nt ph, lb, bd, lp = graph(w, &ph, &lb, &bd), L = nt_add(lp, nt_muls(lb, wb));
        nt all[2048], ga[2048];
        const int n = NG[0] + NG[1];
        if (n > 2048) return 1;
        memcpy(all, PG[0], sizeof(nt) * (size_t)NG[0]), memcpy(all + NG[0], PG[1], sizeof(nt) * (size_t)NG[1]);
        nt_grad(L, n, all, ga);
        /* the gradient's norm held to 1 */
        nt s2 = nt_const(0), by[6] = {0};
        for (int i = 0; i < n; i++) s2 = nt_add(s2, nt_sum_all(nt_square(ga[i])));
        nt sc = nt_min(nt_const(1), nt_rsqrt(nt_adds(s2, 1e-12)));
        if (st == g0 || st == g1) {
            for (int i = 0, j[2] = {0}; i < NP; i++)
                if (GR[i] < 6) {
                    const int q = GR[i] > 0, a = (q ? NG[0] : 0) + j[q]++;
                    nt v = nt_sum_all(nt_square(ga[a]));
                    by[GR[i]] = by[GR[i]] ? nt_add(by[GR[i]], v) : v;
                }
            for (int i = 0; i < 6; i++) if (by[i]) nt_out(by[i], &gn[i]);
            nt_out(nt_sub(nt_mean_all(nt_square(ph)), nt_square(nt_mean_all(ph))), &spr);
        }
        for (int i = 0; i < n; i++) g[i >= NG[0]][i >= NG[0] ? i - NG[0] : i] = nt_mul(ga[i], sc);
        for (int q = 0; q < 2; q++) if (NG[q]) nt_opt_step(&opt[q], g[q]);
        nt_out(lp, l), nt_out(lb, l + 1);
        nt_step_end();
        if (!isfinite(l[0])) return fprintf(stderr, "mega wsmtrain: step %d: the loss is not a number\n", st + 1), 1;
        if (!st) {
            const nt_mem_info mi = nt_mem_last();
            printf("memory: live peak %.2f GB, arena %.2f GB, %d recomputed, %d offloaded; first step %.1f s\n", (double)mi.live / 1e9, (double)mi.arena / 1e9, mi.recompute, mi.offload, now() - tl), tl = now();
        }
        if (st == g0 || st == g1)
            printf("step %d gradient norms: new %.3g, backbone %.3g, decoder %.3g, phase heads %.3g, phasor head %.3g, band %.3g; phase spread %.2f turns\n", st + 1, sqrt((double)gn[0]), sqrt((double)gn[1]),
                   sqrt((double)gn[2]), sqrt((double)gn[3]), sqrt((double)gn[4]), sqrt((double)gn[5]), sqrt((double)spr));
        atomic_store(&w->full, 0), atomic_fetch_add(&DONE, 1);
        sl += l[0], sb += l[1], ns++;
        if ((st + 1) % 25 == 0) {
            printf("step %d loss %.4f band %.4f | %.2f s a step (waits %.2f)\n", st + 1, sl / ns, sb / ns, (now() - tl) / ns, tw / ns), fflush(stdout);
            sl = sb = tw = 0, ns = 0, tl = now();
        }
        if (VN && ((st + 1) % ve == 0 || st + 1 == steps)) { const double a = now(); validate(st + 1), tl += now() - a; }
        if ((st + 1) % save == 0 || st + 1 == steps) {
            snprintf(p, sizeof p, "%s/w-%06d.nwc", out, st + 1);
            if (nt_save(p)) return fprintf(stderr, "mega wsmtrain: cannot write %s\n", p), 1;
        }
    }
    atomic_store(&STOP, 1);
    for (int i = 0; i < nw; i++) pthread_join(th[i], nullptr);
    return 0;
}
