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
enum { K_EMPTY, K_TRUTH, K_V3, K_TURN, K_DRIFT, K_SHEET, K_MERGE, K_SELF, NK };
static const char *const KN[NK] = {"empty", "truth", "v3", "turn-off", "drift", "wrong-sheet", "merged", "self"};
typedef struct { char dir[1024]; nt_arr *ct, *tn, *sh, *sk, *id, *dm; int lenskip; int64_t n; float off; int nt3; int64_t (*o3)[3]; int *id3; float *kv[4]; uint8_t *kc[4]; int nk; } blk;
static blk *BL[2];
static const char *KNOWN;   /* --known A,B: fields (mega wsmw's S.i16 and conf.u8) in the blocks' folders, one drawn a window */
static int CLEAN, FROZEN;   /* --clean 1: the known part is always the truth, unspoiled; --frozen 1: only the known part's path is trained */
static int NB[2], NOHINT, ONE = -1;   /* ONE: the block to draw from (-1: any) */
static int make(win *w, int q, uint64_t seed, int kind);
static void walloc(win *w);
static double SLO = 0.7, SHI = 1.4;
static uint64_t SEED = 1;
static const float HALFW = 0.5f;   /* the turn loss's weight in a crumpled patch (RULE-pilot2) */

static uint64_t rn(uint64_t *s) { uint64_t z = *s += 0x9e3779b97f4a7c15ull; z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static int isn(float x) { uint32_t u; memcpy(&u, &x, 4); return (u & 0x7fffffffu) > 0x7f800000u; }   /* (-ffast-math takes x != x for false) */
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
        b->ct = opn(l, "ct"), b->tn = opn(l, "turn"), b->sh = opn(l, "sheet"), b->sk = opn(l, "skip"), b->id = opn(l, "id"), b->dm = opn(l, "damage");
        b->lenskip = strstr(js, "\"skip_is\":\"length\"") != nullptr;   /* skip marks a wrong length along the sheet only: the turn is right there, and learnt; else skip is no label */
        if (!b->ct || !b->tn || !b->sh || !b->id || !b->sk || !b->dm) return fprintf(stderr, "mega wsmtrain: %s: %s\n", l, nt_data_error()), 1;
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
        for (const char *k = KNOWN; k && *k && b->nk < 4; k += strcspn(k, ","), k += *k == ',') {
            const size_t n3 = (size_t)(b->n / 2 * (b->n / 2) * (b->n / 2));
            const int c = b->nk, kl = (int)strcspn(k, ",");
            b->kv[c] = malloc(4 * n3), b->kc[c] = malloc(n3);
            int16_t *s16 = malloc(2 * n3);
            snprintf(p, sizeof p, "%s/%.*s/S.i16", l, kl, k);
            FILE *f0 = fopen(p, "rb");
            snprintf(p, sizeof p, "%s/%.*s/conf.u8", l, kl, k);
            FILE *f1 = fopen(p, "rb");
            const int ok = f0 && f1 && fread(s16, 2, n3, f0) == n3 && fread(b->kc[c], 1, n3, f1) == n3;
            if (f0) fclose(f0);
            if (f1) fclose(f1);
            for (size_t j = 0; j < n3 && ok; j++) { b->kv[c][j] = (float)s16[j] / 256; if (s16[j] == -32768) b->kc[c][j] = 0; }
            free(s16);
            if (!ok) return fprintf(stderr, "mega wsmtrain: %s: no field %.*s (mega wsmw)\n", l, kl, k), 1;
            b->nk++;
        }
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
/* a block's field at block voxel p: its phase, and the confidence (0: nothing known) */
static float atk(const blk *b, int k, const double p[3], float *ph)
{
    const int64_t n = b->n / 2;
    double f[3];
    int64_t i[3], q[3];
    for (int a = 0; a < 3; a++) {
        const double c = fmin(fmax((p[a] - 0.5) / 2, 0), (double)n - 1);
        i[a] = (int64_t)fmin(floor(c), (double)n - 2), f[a] = c - (double)i[a], q[a] = (int64_t)rint(c);
    }
    double v = 0;
    int all = 1;
    for (int e = 0; e < 8; e++) {
        const int64_t j = ((i[0] + (e >> 2)) * n + i[1] + (e >> 1 & 1)) * n + i[2] + (e & 1);
        if (!b->kc[k][j]) { all = 0; break; }
        v += (e >> 2 ? f[0] : 1 - f[0]) * (e >> 1 & 1 ? f[1] : 1 - f[1]) * (e & 1 ? f[2] : 1 - f[2]) * b->kv[k][j];
    }
    const int64_t j = (q[0] * n + q[1]) * n + q[2];
    *ph = b->kc[k][j] ? all ? (float)v : b->kv[k][j] : 0;
    return (float)b->kc[k][j] / 255;
}
static const float KLEVEL = 0.3f;   /* mega wsmw's --level: under it a cell is not told */
/* what of a window is known, as mega wsmw reads: all but the middle half (the later passes), or 1 to 7 of the 8 octants, mostly 4 to 7 (the first pass) */
static void pattern(uint8_t *k, uint64_t *r)
{
    if (ru(r) < 0.35) {
        for (int i = 0; i < H3; i++) { const int z = i / (H * H), y = i / H % H, x = i % H; k[i] = !(z >= H / 4 && z < 3 * H / 4 && y >= H / 4 && y < 3 * H / 4 && x >= H / 4 && x < 3 * H / 4); }
        return;
    }
    const double u = ru(r);
    const int n = u < 0.4 ? 7 : u < 0.55 ? 6 : u < 0.7 ? 5 : u < 0.85 ? 4 : 1 + (int)(rn(r) % 3);
    int o[8] = {0, 1, 2, 3, 4, 5, 6, 7}, in[8] = {0};
    for (int i = 7; i > 0; i--) { const int j = (int)(rn(r) % (uint64_t)(i + 1)), q = o[i]; o[i] = o[j], o[j] = q; }
    if (n == 4 && (rn(r) & 1)) { const int a = (int)(rn(r) % 3), s = (int)(rn(r) & 1); for (int i = 0; i < 8; i++) in[i] = (i >> a & 1) == s; }   /* (a flat front) */
    else for (int i = 0; i < n; i++) in[o[i]] = 1;
    for (int i = 0; i < H3; i++) k[i] = (uint8_t)in[(i / (H * H) >= H / 2) << 2 | (i / H % H >= H / 2) << 1 | (i % H >= H / 2)];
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
    uint8_t *ct = malloc((size_t)e3), *sh = malloc((size_t)e3), *sk = malloc((size_t)e3), *dm = malloc((size_t)e3), *no = malloc(H3);   /* no: damage bit 32, a place nobody could label: out of every loss */
    float *tn = malloc(sizeof(float) * (size_t)e3), *id = malloc(sizeof(float) * (size_t)e3);
    int bad = nt_arr_read(b->ct, cr, NT_D_U8, ct) || nt_arr_read(b->sh, cr, NT_D_U8, sh) || nt_arr_read(b->tn, cr, NT_D_F32, tn) || nt_arr_read(b->id, cr, NT_D_F32, id) || nt_arr_read(b->sk, cr, NT_D_U8, sk) || nt_arr_read(b->dm, cr, NT_D_U8, dm);
    if (bad) return fprintf(stderr, "mega wsmtrain: %s: %s\n", b->dir, nt_data_error()), 1;
    if (b->lenskip) memset(sk, 0, (size_t)e3);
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
        no[i] = dm[j] >> 5 & 1, w->wt[i] = dm[j] & 64 ? HALFW : 1;   /* (bit 64: a crumpled patch: the turn is known, but hard to follow) */
        w->m[i] = sh[j] && !sk[j] && !no[i] && tn[j] > -32000, w->t[i] = w->m[i] > 0 ? tn[j] / 1024 + b->off + 64 * rintf((id[j] - b->off - tn[j] / 1024) / 64) : 0;   /* (block.json's turn_offset; an older block has none and wraps every 64 turns: id, the whole turn, says which) */
        /* (tw: the turn in the air too, where the block has one; the 64-turn wrap undone from papyrus only, so not in an old block's air) */
        w->tw[i] = tn[j] <= -32000 || no[i] || (sk[j] && sh[j]) ? NAN : w->m[i] > 0 ? w->t[i] : tn[j] / 1024 + b->off;
        npap += w->m[i] > 0, mt += w->t[i];
    }
    mt /= (double)(npap ? npap : 1);
    for (int i = 0; i < H3; i++) if (w->m[i] > 0) w->t[i] -= (float)mt;
    for (int i = 0; i < H3; i++) w->tw[i] -= (float)mt;
    free(ct), free(sh), free(sk), free(dm), free(tn), free(id), free(ix), free(fx);
    memset(w->b3, 0, sizeof(float) * H3), memset(w->mb, 0, sizeof(float) * H3), memset(w->hint, 0, sizeof(float) * 4 * H3), memset(w->mq, 0, sizeof(float) * H3);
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
        for (int i = 0; i < H3; i++) { float p, c; if (at3(T, b->o3[best], bp[i], &p, &c)) w->b3[i] = c, w->mb[i] = !no[i]; }
    }
    /* the hint, in the truth's units (hand and offset taken off) */
    double sh3[3] = {0};
    if (kind < 0) { const double u = ru(&r); kind = u < 0.25 ? K_EMPTY : CLEAN ? K_TRUTH : u < 0.7 ? K_V3 : u < 0.8 ? K_TRUTH : u < 0.86 ? K_TURN : u < 0.9 ? K_DRIFT : u < 0.95 ? K_SHEET : K_MERGE; }
    if (NOHINT) kind = K_EMPTY;
    float *hc = calloc(H3, sizeof(float));   /* the confidence told: always the field's own, so that it never gives a spoiled part away */
    if (kind != K_EMPTY && b->nk) {
        const int k = (int)(rn(&r) % (uint64_t)b->nk);
        float hd = 1, of = 0;
        for (int i = 0; i < H3; i++) { hc[i] = atk(b, k, bp[i], &P[i]); if (hc[i] < KLEVEL || no[i]) hc[i] = 0; I[i] = hc[i]; }
        if (fit3(P, w->t, w->m, I, &hd, &of)) kind = K_EMPTY;
        const int v3 = kind == K_V3 || (kind >= K_TURN && (rn(&r) & 1));   /* (a spoiled part: made from v3's as often as from the truth) */
        for (int i = 0; i < H3 && kind != K_EMPTY; i++) {
            if (hc[i] <= 0) continue;
            if (v3) hv[i] = hd * (P[i] - of), hm[i] = 1;
            else if (!isn(w->tw[i])) hv[i] = w->tw[i], hm[i] = 1;
        }
    } else kind = K_EMPTY;
    if (kind == K_SHEET) {
        double l = 0;
        for (int a = 0; a < 3; a++) sh3[a] = ru(&r) - 0.5, l += sh3[a] * sh3[a];
        for (int a = 0; a < 3; a++) sh3[a] *= (5 + 7 * ru(&r)) / sqrt(l + 1e-9);   /* (5-12 cells: about one sheet over) */
    }
    if (kind >= K_TURN) {
        int64_t c0 = 0, n = 0;
        const int a = (int)(rn(&r) % 3), up = (int)(rn(&r) & 1);
#define CO(i) (a == 0 ? (i) / (H * H) : a == 1 ? (i) / H % H : (i) % H)
        for (int i = 0; i < H3; i++) if (hm[i] > 0) c0 += CO(i), n++;
        const double c = n ? (double)c0 / (double)n + (ru(&r) - 0.5) * 20 : 0, dr = (0.5 + ru(&r)) * (up ? 1 : -1);
        if (kind == K_TURN) { const float j = (up ? 1.f : -1.f) * (rn(&r) & 1 ? 1.f : 0.5f); for (int i = 0; i < H3; i++) if (hm[i] > 0 && (double)CO(i) > c) hv[i] += j; }
        else if (kind == K_MERGE) {   /* two sheets read as one beyond a line: what lies further out a turn too low */
            float lo_ = 1e9f, hi_ = -1e9f;
            for (int i = 0; i < H3; i++) if (hm[i] > 0) lo_ = fminf(lo_, hv[i]), hi_ = fmaxf(hi_, hv[i]);
            const float t0 = lo_ + (float)(0.2 + 0.6 * ru(&r)) * (hi_ - lo_);
            for (int i = 0; i < H3; i++) if (hm[i] > 0 && (up ? (double)CO(i) > c : (double)CO(i) < c)) hv[i] -= fminf(fmaxf(hv[i] - t0, 0), 1);
        }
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
    if (kind != K_EMPTY && !CLEAN) {   /* a little smooth noise, holes, and a level off the sheets' middles: a field's own level is only as good as its start */
        float g[125], am = (float)(0.12 * ru(&r)), of = (float)(0.3 * (ru(&r) - 0.5));
        for (int i = 0; i < 125; i++) g[i] = (float)(2 * ru(&r) - 1);
        const int nh = ru(&r) < 0.3 ? 1 + (int)(rn(&r) % 4) : 0;
        double hl[4][4];
        for (int k = 0; k < nh; k++) for (int a = 0; a < 4; a++) hl[k][a] = a < 3 ? ru(&r) * H : 8 + 12 * ru(&r);
        for (int i = 0; i < H3; i++) {
            if (hm[i] == 0) continue;
            const int c[3] = {i / (H * H), i / H % H, i % H};
            float f[3], v = 0;
            int j[3];
            for (int a = 0; a < 3; a++) { const float q = (float)c[a] * 4 / H; j[a] = (int)q, f[a] = q - (float)j[a]; }
            for (int e = 0; e < 8; e++) v += (e >> 2 ? f[0] : 1 - f[0]) * (e >> 1 & 1 ? f[1] : 1 - f[1]) * (e & 1 ? f[2] : 1 - f[2]) * g[((j[0] + (e >> 2)) * 5 + j[1] + (e >> 1 & 1)) * 5 + j[2] + (e & 1)];
            hv[i] += am * v + of;
            for (int k = 0; k < nh; k++) if (pow(c[0] - hl[k][0], 2) + pow(c[1] - hl[k][1], 2) + pow(c[2] - hl[k][2], 2) < hl[k][3] * hl[k][3]) hm[i] = 0;
        }
    }
    if (kind != K_EMPTY) {
        uint8_t *pk = malloc(H3);
        pattern(pk, &r);
        for (int i = 0; i < H3; i++) if (!pk[i]) hm[i] = 0;
        free(pk);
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
            w->hint[i] = cosf(a), w->hint[H3 + i] = sinf(a), w->hint[2 * H3 + i] = hand * (float)((hv[i] - mh) / 4), w->hint[3 * H3 + i] = hc[i];
        }
    } else w->nh = 0, w->kind = K_EMPTY;
    static _Thread_local uint8_t f96[H3];
    const int ok = wsm_tile_in(w->u, S, WSM_NONZERO, w->x, w->fg, f96);
    free(T), free(P), free(I), free(hv), free(hm), free(hc), free(bp), free(no);
    return ok && npap > 2000 ? 0 : -1;   /* (-1: an empty window, draw again) */
}
/* REAL WINDOWS (--real): 192^3 of a real scan with what v3 itself says there, its band and its Q; no turns, for v3's are not to be learnt. A file (mega wsmreal):
   CT u8 [192^3], band u8 [96^3], mask u8 [96^3] (1: the band counts, 2: Q counts), Q i8 x 127 [5][96^3] (zz yy zy zx yx of n n' - 1/3) */
enum { RWIN = S3 + 7 * H3 };
static char (*RP)[1024];
static int NR, NRV;   /* windows; the last NRV of them only to check on */
static double RSH = 0.5, WQL = 1;
static int load_real(const char *list)
{
    FILE *f = fopen(list, "r");
    char l[1200];
    if (!f) return fprintf(stderr, "mega wsmtrain: no %s\n", list), 1;
    while (fgets(l, sizeof l, f)) {
        l[strcspn(l, " \t\r\n")] = 0;
        if (!*l || *l == '#') continue;
        RP = realloc(RP, sizeof *RP * (size_t)(NR + 1));
        snprintf(RP[NR++], sizeof *RP, "%.1023s", l);
    }
    fclose(f);
    return NR ? 0 : (fprintf(stderr, "mega wsmtrain: no windows in %s\n", list), 1);
}
static int make_real(win *w, int k, uint64_t r, int aug)
{
    uint8_t *b = malloc(RWIN);
    FILE *f = fopen(RP[k], "rb");
    const int ok = f && fread(b, 1, RWIN, f) == RWIN;
    if (f) fclose(f);
    if (!ok) return free(b), fprintf(stderr, "mega wsmtrain: cannot read %s\n", RP[k]), 1;
    const int fl = aug ? (int)(rn(&r) & 7) : 0, sw = aug ? (int)(rn(&r) & 1) : 0;
    const double gm = aug ? exp((ru(&r) - 0.5) * 0.5) : 1, ns = aug && ru(&r) < 0.5 ? ru(&r) * 5 : 0;
    float lut[256];
    for (int i = 0; i < 256; i++) lut[i] = (float)(255 * pow(i / 255.0, gm));
#define FL(a, i, n) ((fl >> (a) & 1) ? (n) - 1 - (i) : (i))
    for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
        const uint8_t v = b[(FL(0, z, S) * S + FL(1, y, S)) * S + FL(2, x, S)];
        const float c = v ? lut[v] + (ns > 0 ? (float)(ns * (ru(&r) + ru(&r) + ru(&r) - 1.5) * 2) : 0) : 0;
        w->u[sw ? (z * S + x) * S + y : (z * S + y) * S + x] = v ? (uint8_t)fminf(fmaxf(c + 0.5f, 1), 255) : 0;
    }
    const uint8_t *bd = b + S3, *mk = bd + H3;
    const int8_t *q = (const int8_t *)(mk + H3);
    const float s0 = fl & 1 ? -1.f : 1.f, s1 = fl & 2 ? -1.f : 1.f, s2 = fl & 4 ? -1.f : 1.f;   /* (the normal's signs) */
    for (int z = 0; z < H; z++) for (int y = 0; y < H; y++) for (int x = 0; x < H; x++) {
        const int j = (FL(0, z, H) * H + FL(1, y, H)) * H + FL(2, x, H), i = sw ? (z * H + x) * H + y : (z * H + y) * H + x;
        w->b3[i] = bd[j] / 255.f, w->mb[i] = mk[j] & 1, w->mq[i] = mk[j] >> 1 & 1;
        const float zz = q[j] / 127.f, yy = q[H3 + j] / 127.f, zy = s0 * s1 * q[2 * H3 + j] / 127.f, zx = s0 * s2 * q[3 * H3 + j] / 127.f, yx = s1 * s2 * q[4 * H3 + j] / 127.f;
        w->q[i] = zz, w->q[H3 + i] = sw ? -zz - yy : yy, w->q[2 * H3 + i] = sw ? zx : zy, w->q[3 * H3 + i] = sw ? zy : zx, w->q[4 * H3 + i] = yx;
    }
    free(b);
    for (int i = 0; i < H3; i++) w->wt[i] = 1;
    memset(w->t, 0, sizeof(float) * H3), memset(w->m, 0, sizeof(float) * H3), memset(w->tw, 0, sizeof(float) * H3), memset(w->hint, 0, sizeof(float) * 4 * H3);
    w->pen[0] = w->pen[1] = 0, w->kind = K_EMPTY, w->nh = 0, w->s = 1;
    if (aug && !NOHINT && ru(&r) >= 0.25) {   /* (rehand fills in the net's own answer where the confidence says known) */
        uint8_t *pk = malloc(H3);
        pattern(pk, &r), w->kind = K_SELF;
        for (int i = 0; i < H3; i++) if (pk[i] && w->b3[i] >= KLEVEL) w->hint[3 * H3 + i] = w->b3[i];
        free(pk);
    }
    static _Thread_local uint8_t f96[H3];
    return wsm_tile_in(w->u, S, WSM_NONZERO, w->x, w->fg, f96) ? 0 : -1;
}
/* step i is a real window's when the share says so: evenly spread, the same steps, windows and flips whatever the blocks */
static int isreal(long long i) { return NR > NRV && floor((double)(i + 1) * RSH) > floor((double)i * RSH); }
/* the angle between the normals of two Q (zz yy zy zx yx, st apart), degrees: with Q = n n' - 1/3, Q:P over |Q| |P| = (3 cos^2 - 1) / 2 */
static double qang(const float *p, const float *q, int st)
{
    const double a = p[0], b = p[st], c = p[2 * st], d = p[3 * st], e = p[4 * st], A = q[0], B = q[st], C = q[2 * st], D = q[3 * st], E = q[4 * st];
    const double pq = a * A + b * B + (a + b) * (A + B) + 2 * (c * C + d * D + e * E), pp = a * a + b * b + (a + b) * (a + b) + 2 * (c * c + d * d + e * e), qq = A * A + B * B + (A + B) * (A + B) + 2 * (C * C + D * D + E * E);
    if (pp < 1e-6 || qq < 1e-6) return 90;
    return acos(sqrt(fmin(fmax((2 * pq / sqrt(pp * qq) + 1) / 3, 0), 1))) * 180 / M_PI;
}
static void walloc(win *w)
{
    w->u = malloc(S3), w->x = malloc(sizeof(float) * S3), w->fg = malloc(sizeof(float) * S3), w->hint = malloc(sizeof(float) * 4 * H3), w->q = calloc(5 * H3, sizeof(float));
    float **q[] = {&w->t, &w->m, &w->b3, &w->mb, &w->tw, &w->mq, &w->wt};
    for (int i = 0; i < 7; i++) *q[i] = malloc(sizeof(float) * H3);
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
        if (isreal(i)) {
            uint64_t r = SEED * 1000003 + (uint64_t)i * 7919 + 0x4ea1;
            for (int k = 0; rc < 0 && k < 100; k++) { const int j = (int)(ru(&r) * (NR - NRV)); rc = make_real(w, j, rn(&r), 1); }
        }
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
/* one hand's loss; wt weighs a cell, and a pair by its two cells' mean, in sum and count alike (all 1: the plain means over m) */
static nt lhand(nt ph, nt t, nt m, nt wm, nt nm, double hand)
{
    nt r = nt_mul(nt_sub(ph, nt_muls(t, hand)), m);
    nt l = nt_div(nt_sum_all(nt_mul(chb(nt_sub(r, nt_div(nt_sum_all(nt_mul(r, wm)), nm))), wm)), nm);
    static const int D[2] = {6, 16};
    for (int k = 0; k < 2; k++)
        for (int a = 2; a < 5; a++) {
            nt m0 = cut(m, a, D[k], H), m1 = cut(m, a, 0, H - D[k]), mm = nt_muls(nt_add(nt_mul(cut(wm, a, D[k], H), m1), nt_mul(m0, cut(wm, a, 0, H - D[k]))), 0.5);
            l = nt_add(l, nt_muls(nt_div(nt_sum_all(nt_mul(chb(nt_sub(cut(r, a, D[k], H), cut(r, a, 0, H - D[k]))), mm)), nt_adds(nt_sum_all(mm), 1)), 1.0 / 3));
        }
    return l;
}
static nt GQ, GLQ;   /* the last graph's Q on 96^3, and its loss (nothing to it, and no node, without --real) */
static nt graph(const win *w, nt *ph, nt *lb, nt *bd96)
{
    const int64_t s1[5] = {1, 1, S, S, S}, h1[5] = {1, 1, H, H, H}, h4[5] = {1, 4, H, H, H};
    WSM_HINT = NOHINT ? nullptr : nt_input(NT_F32, 5, h4, w->hint);
    nt h[RESENC_MAXH], bd, Q, p96, dph, phic, cs;
    resenc_forward(&RESENC_DINO_GUIDED, nt_input(NT_F32, 5, s1, w->x), h);
    mega_wsm_heads(nt_input(NT_F32, 5, s1, w->fg), &bd, &Q, &p96, &dph, &phic, &cs);
    nt m = nt_input(NT_F32, 5, h1, w->m), t = nt_input(NT_F32, 5, h1, w->t), mb = nt_input(NT_F32, 5, h1, w->mb), b3 = nt_input(NT_F32, 5, h1, w->b3);
    *ph = nt_add(p96, dph);
    nt wm = nt_mul(m, nt_input(NT_F32, 5, h1, w->wt)), nm = nt_adds(nt_sum_all(wm), 1);
    nt lp = nt_min(nt_add(lhand(*ph, t, m, wm, nm, 1), nt_input(NT_F32, 0, nullptr, &w->pen[0])), nt_add(lhand(*ph, t, m, wm, nm, -1), nt_input(NT_F32, 0, nullptr, &w->pen[1])));
    *bd96 = nt_avg_pool(nt_sigmoid(bd), (int[]){2, 2, 2}, (int[]){2, 2, 2}, nullptr);
    *lb = nt_div(nt_sum_all(nt_mul(nt_square(nt_sub(*bd96, b3)), mb)), nt_adds(nt_sum_all(mb), 1));
    GQ = GLQ = nullptr;
    if (NR) {   /* |Q - v3's|^2 as 3 x 3 matrices */
        GQ = nt_avg_pool(Q, (int[]){2, 2, 2}, (int[]){2, 2, 2}, nullptr);
        nt d = nt_sub(GQ, nt_input(NT_F32, 5, (int64_t[]){1, 5, H, H, H}, w->q)), mq = nt_input(NT_F32, 5, h1, w->mq);
        nt a = cut(d, 1, 0, 1), b = cut(d, 1, 1, 2), c = cut(d, 1, 2, 5);
        nt e = nt_add(nt_add(nt_add(nt_square(a), nt_square(b)), nt_square(nt_add(a, b))), nt_muls(nt_sum(nt_square(c), 1u << 1, 1), 2));
        GLQ = nt_div(nt_sum_all(nt_mul(e, mq)), nt_adds(nt_sum_all(mq), 1));
    }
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
static float *ALONE;   /* the last hinted window's answer when it is told nothing */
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
    w->hint = h, ALONE = ph;
    if (w->kind == K_SELF) {
        double m = 0, n = 0;
        for (int i = 0; i < H3; i++) if (h[3 * H3 + i] > 0) m += ph[i], n++;
        for (int i = 0; i < H3; i++) if (h[3 * H3 + i] > 0) { const float a = (float)(2 * M_PI) * ph[i]; h[i] = cosf(a), h[H3 + i] = sinf(a), h[2 * H3 + i] = (float)((ph[i] - m / n) / 4); }
        return;
    }
    double n = 0, a = 0, b = 0, ab = 0;
    for (int i = 0; i < H3; i++) if (h[3 * H3 + i] > 0) { const double v = h[2 * H3 + i]; n++, a += ph[i], b += v, ab += ph[i] * v; }
    if (ab - a * b / fmax(n, 1) < 0) {
        for (int i = H3; i < 3 * H3; i++) h[i] = -h[i];
        const float q = w->pen[0];
        w->pen[0] = w->pen[1], w->pen[1] = q;
    }
}
/* the part of a window nothing was told of, against the truth: the mean of sqrt(r^2 + .05^2) - .05 after the window's one hand and one middle value, and the share over 1/2 turn */
static void newpart(const float *ph, const win *w, double out[2])
{
    static float *r;
    if (!r) r = malloc(sizeof(float) * H3);
    double best = 1e30;
    for (int hd = 0; hd < 2; hd++) {
        int n = 0;
        for (int i = 0; i < H3; i++) if (w->m[i] > 0) r[n++] = ph[i] - (hd ? -1.f : 1.f) * w->t[i];
        if (!n) return;
        qsort(r, (size_t)n, sizeof *r, cmpf);
        const float md = r[n / 2];
        double l = 0, f = 0, k = 0, all = 0;
        for (int i = 0; i < H3; i++) if (w->m[i] > 0) {
            const double e = ph[i] - (hd ? -1.f : 1.f) * w->t[i] - md, c = sqrt(e * e + 0.0025) - 0.05;
            all += c;
            if (w->hint[3 * H3 + i] == 0) l += c, f += fabs(e) > 0.5, k++;
        }
        if (all < best) best = all, out[0] = l / fmax(k, 1), out[1] = 100 * f / fmax(k, 1);
    }
}
static int VN = 0;
static win *VW, *RW;   /* RW: the real windows checked on */
static int NP, NG[2];
static nt *PP, *PG[2];
static int *GR;
static int validate(int step)
{
    float *ph = malloc(sizeof(float) * H3), l[2];
    double s[NK][5] = {0}, c[3][5] = {0};
    int n[NK] = {0}, nc[3] = {0};
    double nw[NK][4] = {0};
    for (int v = 0; v < VN; v++) {
        rehand(&VW[v]);
        nt_step_begin();
        nt p, lb, bd, lp = graph(&VW[v], &p, &lb, &bd);
        nt_out(p, ph), nt_out(lp, l), nt_out(lb, l + 1);
        nt_step_end();
        double o[4];
        judge(ph, &VW[v], o);
        if (VW[v].kind != K_EMPTY) { double a[2] = {0}, b[2] = {0}; newpart(ph, &VW[v], a), newpart(ALONE, &VW[v], b), nw[VW[v].kind][0] += a[0], nw[VW[v].kind][1] += b[0], nw[VW[v].kind][2] += a[1], nw[VW[v].kind][3] += b[1]; }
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
    for (int k = 1; k < NK; k++) if (n[k]) printf("val %d new part, %-12s n %2d told %.4f alone %.4f (%+.1f%%) | over 1/2 turn: told %.2f%% alone %.2f%%\n", step, KN[k], n[k], nw[k][0] / n[k], nw[k][1] / n[k], 100 * (nw[k][0] / nw[k][1] - 1), nw[k][2] / n[k], nw[k][3] / n[k]);
    /* real windows, against v3 on the cells that count: sheet cells lost and gained at the level .5, Q's middle turn */
    if (NRV) {
        float *q = malloc(sizeof(float) * 5 * H3), *b9 = malloc(sizeof(float) * H3);
        double sh0 = 0, lo = 0, ga = 0, lb1 = 0, lq1 = 0;
        int64_t ha[901] = {0}, nq = 0;
        for (int v = 0; v < NRV; v++) {
            win *w = &RW[v];
            nt_step_begin();
            nt p, lb, bd;
            (void)graph(w, &p, &lb, &bd);
            nt_out(bd, b9), nt_out(GQ, q), nt_out(lb, l), nt_out(GLQ, l + 1);
            nt_step_end();
            lb1 += l[0], lq1 += l[1];
            for (int i = 0; i < H3; i++) {
                if (w->mb[i] > 0) sh0 += w->b3[i] >= 0.5f, lo += w->b3[i] >= 0.5f && b9[i] < 0.5f, ga += w->b3[i] < 0.5f && b9[i] >= 0.5f;
                if (w->mq[i] > 0) nq++, ha[(int)(10 * qang(w->q + i, q + i, H3))]++;
            }
        }
        int m = 0;
        for (int64_t c = 0; m < 900 && (c += ha[m]) < nq / 2;) m++;
        printf("val %d real         n %2d band loss %.5f Q loss %.5f | v3's sheet cells lost %.2f%%, gained %.2f%%; Q turned by %.1f degrees (middle)\n", step, NRV, lb1 / NRV, lq1 / NRV, 100 * lo / fmax(sh0, 1), 100 * ga / fmax(sh0, 1), m / 10.0);
        free(q), free(b9);
    }
    fflush(stdout);
    free(ph);
    return 0;
}
/* mega wsmreal ZARR Z,Y,X DIR0 DIR1 DZ,DY,DX OUTDIR: real windows for wsmtrain --real. DIR0: mega wsm --i16 --q --nonzero-in's tiles of a box at Z,Y,X of ZARR;
   DIR1: the same of a box whose corner is DZ,DY,DX (even) further on, so that its tiles lie elsewhere. A window is a tile of DIR0, its answers DIR0's. A cell counts
   where DIR1's tile (the one it lies deepest in, 8 cells or more) agrees: the band when the two are within .2; Q when both see a sheet (.5) and their
   normals are within 10 degrees. Windows with papyrus under a tenth, or under a tenth of its sheet cells agreed on, are left out. OUTDIR/windows.txt: file, corner in ZARR, shares.
   Also printed: the shifted run against DIR0's as wsmcmp would, over DIR0's sheet cells 8 or more deep in a tile of DIR1: lost (under .5 there), Q's middle angle; and the angle over Q's counted cells */
typedef struct { int id; int64_t o[3]; } tl3;
static tl3 *rdtl(const char *d, int *n)
{
    char p[1200], l[256];
    snprintf(p, sizeof p, "%s/tiles.tsv", d);
    FILE *f = fopen(p, "r");
    tl3 *t = nullptr;
    *n = 0;
    if (!f) return fprintf(stderr, "mega wsmreal: no %s\n", p), nullptr;
    while (fgets(l, sizeof l, f)) {
        long long g[3], o[3];
        int id;
        if (sscanf(l, "%d %lld %lld %lld %lld %lld %lld", &id, g, g + 1, g + 2, o, o + 1, o + 2) != 7) continue;
        t = realloc(t, sizeof *t * (size_t)(*n + 1));
        t[(*n)++] = (tl3){id, {o[0], o[1], o[2]}};
    }
    fclose(f);
    return t;
}
int cmd_wsmreal(int argc, char **argv)
{
    long long a0[3], dd[3];
    if (argc != 8 || sscanf(argv[3], "%lld,%lld,%lld", a0, a0 + 1, a0 + 2) != 3 || sscanf(argv[6], "%lld,%lld,%lld", dd, dd + 1, dd + 2) != 3 || dd[0] % 2 || dd[1] % 2 || dd[2] % 2)
        return fprintf(stderr, "usage: mega wsmreal ZARR Z,Y,X DIR0 DIR1 DZ,DY,DX(even) OUTDIR (DIR: mega wsm --i16 --q --nonzero-in)\n"), 2;
    int n0, n1;
    tl3 *t0 = rdtl(argv[4], &n0), *t1 = rdtl(argv[5], &n1);
    nt_arr *za = nt_arr_open(argv[2]);
    if (!za || !t0 || !t1) return fprintf(stderr, "mega wsmreal: %s\n", za ? "no tiles" : nt_data_error()), 1;
    const size_t sz = 24 * (size_t)H3;
    uint8_t *A = malloc(sz), *B = malloc(sz), *W = malloc(RWIN), *dep = malloc(H3), *ls = malloc(H3);
    float *an = malloc(sizeof(float) * H3);
    int64_t hs[901] = {0}, hc[901] = {0}, nS = 0, nC = 0, nL = 0;
    char p[1200], nm[64], full[1024];
    if (wfile(argv[7], "windows.txt", "", 0)) return fprintf(stderr, "mega wsmreal: cannot write in %s\n", argv[7]), 1;
    if (!realpath(argv[7], full)) return 1;
    snprintf(p, sizeof p, "%s/windows.txt", argv[7]);
    FILE *o = fopen(p, "w");
    int kept = 0;
    double sA = 0, sB = 0, sQ = 0;
    for (int k = 0; k < n0 && o; k++) {
        snprintf(p, sizeof p, "%s/t%07d.bin", argv[4], t0[k].id);
        FILE *f = fopen(p, "rb");
        int ok = f && fread(A, 1, sz, f) == sz;
        if (f) fclose(f);
        if (!ok) return fprintf(stderr, "mega wsmreal: cannot read %s (wants --i16 --q)\n", p), 1;
        const uint8_t *b0 = A + 2 * H3, *fg = A + 3 * H3;
        const float *q0 = (const float *)(A + 4 * H3);
        uint8_t *bd = W + S3, *mk = bd + H3;
        int8_t *q8 = (int8_t *)(mk + H3);
        memcpy(bd, b0, H3), memset(mk, 0, H3), memset(dep, 0, H3);
        for (int i = 0; i < 5 * H3; i++) q8[i] = (int8_t)lrintf(127 * fminf(fmaxf(q0[i], -1), 1));
        for (int j = 0; j < n1; j++) {
            int64_t d[3];   /* a cell c of t0 is cell c - d of t1 */
            int in = 1;
            for (int a = 0; a < 3; a++) d[a] = (t1[j].o[a] + dd[a] - t0[k].o[a]) / 2, in &= d[a] < H - 16 && d[a] > 16 - H && (t1[j].o[a] - t0[k].o[a]) % 2 == 0;
            if (!in) continue;
            snprintf(p, sizeof p, "%s/t%07d.bin", argv[5], t1[j].id);
            f = fopen(p, "rb"), ok = f && fread(B, 1, sz, f) == sz;
            if (f) fclose(f);
            if (!ok) return fprintf(stderr, "mega wsmreal: cannot read %s\n", p), 1;
            const uint8_t *b1 = B + 2 * H3;
            const float *q1 = (const float *)(B + 4 * H3);
            for (int z = 0; z < H; z++) for (int y = 0; y < H; y++) for (int x = 0; x < H; x++) {
                const int64_t c[3] = {z - d[0], y - d[1], x - d[2]};
                int64_t e = H;
                for (int a = 0; a < 3; a++) e = c[a] < e ? c[a] : e, e = H - 1 - c[a] < e ? H - 1 - c[a] : e;
                const int i = (z * H + y) * H + x;
                if (e < 8 || e < dep[i]) continue;
                const int64_t m = (c[0] * H + c[1]) * H + c[2];
                dep[i] = (uint8_t)e, ls[i] = b1[m] < 128, an[i] = b0[i] >= 128 ? (float)qang(q0 + i, q1 + m, H3) : 0;
                mk[i] = (uint8_t)((abs((int)b0[i] - (int)b1[m]) <= 51) | (b0[i] >= 128 && b1[m] >= 128 && an[i] <= 10) << 1);
            }
        }
        for (int i = 0; i < H3; i++) {
            if (!dep[i] || b0[i] < 128 || !fg[i]) continue;
            const int h = (int)fminf(10 * an[i], 900);
            nS++, nL += ls[i], hs[h]++;
            if (mk[i] & 2) nC++, hc[h]++;
        }
        int64_t np = 0, ns = 0, nb = 0, nq = 0;
        for (int i = 0; i < H3; i++) np += fg[i] > 0, ns += b0[i] >= 128, nb += b0[i] >= 128 && (mk[i] & 1), nq += mk[i] >> 1;
        if (np * 10 < H3 || nq * 10 < ns || ns < 5000) continue;
        const int64_t cr[6] = {a0[0] + t0[k].o[0], a0[1] + t0[k].o[1], a0[2] + t0[k].o[2], S, S, S};
        if (nt_arr_read(za, cr, NT_D_U8, W)) return fprintf(stderr, "mega wsmreal: %s: %s\n", argv[2], nt_data_error()), 1;
        snprintf(nm, sizeof nm, "w%05d.bin", t0[k].id);
        if (wfile(argv[7], nm, W, RWIN)) return fprintf(stderr, "mega wsmreal: cannot write %s/%s\n", argv[7], nm), 1;
        fprintf(o, "%s/%s\t%lld\t%lld\t%lld\t%.3f\t%.3f\t%.3f\n", full, nm, (long long)cr[0], (long long)cr[1], (long long)cr[2], (double)np / H3, (double)nb / (double)ns, (double)nq / (double)ns);
        kept++, sA += (double)np / H3, sB += (double)nb / (double)ns, sQ += (double)nq / (double)ns;
    }
    if (!o || fclose(o)) return fprintf(stderr, "mega wsmreal: cannot write in %s\n", argv[7]), 1;
    const double n = kept ? kept : 1;
    printf("mega wsmreal: %d windows of %d; papyrus %.0f%% of the space; of v3's sheet cells the band agrees with the shifted run's on %.1f%%, band and direction on %.1f%% -> %s\n", kept, n0, 100 * sA / n, 100 * sB / n, 100 * sQ / n, argv[7]);
    int m0 = 0, m1 = 0;
    for (int64_t c = 0; m0 < 900 && (c += hs[m0]) < nS / 2;) m0++;
    for (int64_t c = 0; m1 < 900 && (c += hc[m1]) < nC / 2;) m1++;
    printf("mega wsmreal: v3 against itself, shifted: %lld sheet cells: %.2f%% lost; Q's middle angle %.1f degrees; over the cells counted for Q %.1f\n", (long long)nS, 100 * (double)nL / (double)(nS ? nS : 1), m0 / 10.0, m1 / 10.0);
    return kept ? 0 : 1;
}
int cmd_wsmtrain(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: mega wsmtrain CKPT(WSM v3, or a .nwc of this) BLOCKS.txt OUTDIR [--val BLOCKS.txt] [--val-n 24] [--val-every 250] [--steps 1000] [--lr 3e-4 (new parts)] "
                                         "[--lr-v3 2e-5] [--warmup 50] [--scale .7,1.4] [--no-hint 1] [--known F0,F1 (fields in the blocks, mega wsmw)] [--clean 1] [--frozen 1] [--resume F.nwc --start N] [--band .5] [--workers 6] [--save 500] [--seed 1] [--gnorm 0,100] [--dump DIR (windows as made; no net)] "
                                         "[--real WINDOWS.txt (mega wsmreal's; no phase loss) [--real-share .5 (of the steps)] [--real-val 0 (the list's last, checked on, not trained on)] [--q 1 (the weight of v3's Q)]]\n"), 2;
    const char *ck = argv[2], *out = argv[4], *vl = nullptr, *dump = nullptr, *rl = nullptr;
    const char *res = nullptr;
    int start = 0, steps = 1000, warm = 50, nw = 6, save = 500, ve = 250, vn = 24, g0 = 0, g1 = 100;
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
        else if (!strcmp(a, "--known")) KNOWN = v;
        else if (!strcmp(a, "--clean")) CLEAN = atoi(v);
        else if (!strcmp(a, "--frozen")) FROZEN = atoi(v);
        else if (!strcmp(a, "--resume")) res = v;
        else if (!strcmp(a, "--start")) start = atoi(v);
        else if (!strcmp(a, "--band")) wb = atof(v);
        else if (!strcmp(a, "--workers")) nw = atoi(v);
        else if (!strcmp(a, "--save")) save = atoi(v);
        else if (!strcmp(a, "--seed")) SEED = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--dump")) dump = v;
        else if (!strcmp(a, "--real")) rl = v;
        else if (!strcmp(a, "--real-share")) RSH = atof(v);
        else if (!strcmp(a, "--real-val")) NRV = atoi(v);
        else if (!strcmp(a, "--q")) WQL = atof(v);
        else if (!strcmp(a, "--gnorm") && sscanf(v, "%d,%d", &g0, &g1) == 2) {}
        else if (!strcmp(a, "--scale") && sscanf(v, "%lf,%lf", &SLO, &SHI) == 2 && SLO > 0 && SHI >= SLO) {}
        else return fprintf(stderr, "mega wsmtrain: %s %s?\n", a, v), 2;
    }
    if (nw < 1 || steps < 0 || ve < 1 || save < 1) return fprintf(stderr, "mega wsmtrain: bad settings\n"), 2;
    if (load_blocks(argv[3], 0) || (vl && load_blocks(vl, 1)) || (rl && load_real(rl))) return 1;
    if (rl ? NRV < 0 || NRV >= NR || !(RSH > 0 && RSH < 1) : NRV != 0) return fprintf(stderr, "mega wsmtrain: --real-share between 0 and 1, --real-val under the %d windows of --real\n", NR), 2;
    RW = calloc((size_t)NRV + 1, sizeof *RW);
    for (int v = 0; v < NRV; v++) { walloc(&RW[v]); if (make_real(&RW[v], NR - NRV + v, 1, 0)) return 1; }
    if (vl) {   /* (the same windows whatever the arm: every hint kind in turn, scale over the whole .7-1.4) */
        const double a = SLO, b = SHI;
        SLO = 0.7, SHI = 1.4;
        VN = vn, VW = calloc((size_t)vn, sizeof *VW);
        for (int v = 0; v < VN; v++) {
            walloc(&VW[v]);
            int rc = -1;
            for (uint64_t k = 0; rc < 0 && k < 100; k++) rc = make(&VW[v], 1, 0x5eed0000ull + (uint64_t)v * 31337 + k * 999983, NOHINT ? K_EMPTY : (const int[]){K_V3, K_TRUTH, K_EMPTY, K_V3, K_TURN, K_V3, K_MERGE, K_TRUTH}[v % 8]);
            if (rc) return 1;
        }
        SLO = a, SHI = b;
    }
    if (dump) {
        win w = {0};
        walloc(&w);
        for (int i = 0; i < 12; i++) {
            const int rc = isreal(i) ? make_real(&w, i % (NR - NRV), SEED + (uint64_t)i, 1) : make(&w, 0, SEED * 1000003 + (uint64_t)i * 7919, i % K_SELF);
            char p[64];
            printf("window %d: rc %d kind %s scale %.3f hinted cells %d\n", i, rc, KN[w.kind], w.s, w.nh);
            if (rc) continue;
            snprintf(p, sizeof p, "w%02d.ct.u8", i), wfile(dump, p, w.u, S3);
            const void *b[] = {w.t, w.m, w.hint, w.b3, w.mb, w.wt, w.q, w.mq};
            for (int k = 0; k < (isreal(i) ? 8 : 6); k++) snprintf(p, sizeof p, "w%02d.%s.f32", i, (const char *[]){"t", "m", "hint", "b3", "mb", "wt", "q", "mq"}[k]), wfile(dump, p, b[k], sizeof(float) * H3 * (k == 2 ? 4 : k == 6 ? 5 : 1));
            if (!isreal(i) && getenv("WSM_LOSSCHK")) {   /* the turn loss of a made-up phase, to be worked out again from the dump (losschk.py) */
                const int64_t h1[5] = {1, 1, H, H, H};
                float *f = malloc(sizeof(float) * H3), l[2];
                for (int j = 0; j < H3; j++) f[j] = 0.7f * w.t[j] + 0.4f * sinf(0.013f * (float)(j % 9973));
                nt_step_begin();
                nt m = nt_input(NT_F32, 5, h1, w.m), t = nt_input(NT_F32, 5, h1, w.t), wm = nt_mul(m, nt_input(NT_F32, 5, h1, w.wt)), nm = nt_adds(nt_sum_all(wm), 1), ph = nt_input(NT_F32, 5, h1, f);
                nt a = lhand(ph, t, m, wm, nm, 1), c = lhand(ph, t, m, wm, nm, -1);
                nt_out(a, l), nt_out(c, l + 1);
                nt_step_end();
                printf("window %d: turn loss of the made-up phase %.6f %.6f\n", i, (double)l[0], (double)l[1]), free(f);
            }
        }
        return 0;
    }
    setenv("MEGA_BASE", "wsm2", 1);
    mega_set_base(ck);
    for (int i = 0; i < NQ; i++) walloc(&WQ[i]);
    atomic_store(&NEXT, start), atomic_store(&DONE, start);
    pthread_t *th = malloc(sizeof *th * (size_t)nw);
    for (int i = 0; i < nw; i++) pthread_create(&th[i], nullptr, worker, nullptr);
    nt_opt opt[2] = {0};
    double tl = now(), sl = 0, sb = 0, tw = 0, rb = 0, rq = 0;
    int ns = 0, nr = 0;
    char p[1300];
    snprintf(p, sizeof p, "%s/log.txt", out);
    if (wfile(out, "log.txt", "", 0)) return fprintf(stderr, "mega wsmtrain: cannot write in %s\n", out), 1;
    {   /* the parameters: a first forward, then the weights */
        win *w0 = &WQ[start % NQ];
        while (!atomic_load(&w0->full)) usleep(1000);
        if (atomic_load(&FAIL)) return 1;
        nt_step_begin();
        nt ph, lb, bd;
        (void)graph(w0, &ph, &lb, &bd);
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
            if (FROZEN && GR[i]) GR[i] = 6;
            if (GR[i] < 6) PG[GR[i] > 0][NG[GR[i] > 0]++] = PP[i];
        }
        for (int q = 0; q < 2; q++) if (NG[q]) nt_opt_init(&opt[q], NT_ADAMW, NG[q], PG[q]), opt[q].wd = 0;
        if (res) { if (nt_load(res)) return fprintf(stderr, "mega wsmtrain: %s: cannot load\n", res), 1; opt[0].t = opt[1].t = start; printf("mega wsmtrain: goes on from %s at step %d\n", res, start); }
        printf("mega wsmtrain: %d blocks (%d to check), %d new tensors, %d of v3's trained, %d left; scale %.2f-%.2f, %s\n", NB[0], NB[1], NG[0], NG[1], NP - NG[0] - NG[1], SLO, SHI, NOHINT ? "no hints" : "hints");
        if (NR) printf("mega wsmtrain: %d real windows (%d more to check on), %.0f%% of the steps, Q's weight %g\n", NR - NRV, NRV, 100 * RSH, WQL);
        free(nm);
    }
    if (VN || NRV) validate(start);
    nt *g[2] = {malloc(sizeof(nt) * (size_t)NP), malloc(sizeof(nt) * (size_t)NP)};
    for (int st = start; st < steps; st++) {
        win *w = &WQ[st % NQ];
        const double t0 = now();
        while (!atomic_load(&w->full)) usleep(200);
        if (atomic_load(&FAIL)) return 1;
        tw += now() - t0;
        const double k = st < warm ? (st + 1.0) / warm : 0.05 + 0.95 * 0.5 * (1 + cos(M_PI * (st - warm) / (double)(steps > warm ? steps - warm : 1)));
        opt[0].lr = lr * k, opt[1].lr = lr3 * k;
        float l[3] = {0}, gn[6] = {0}, spr = 0;
        rehand(w);
        nt_step_begin();
        nt ph, lb, bd, lp = graph(w, &ph, &lb, &bd), L = nt_add(lp, nt_muls(lb, wb));
        if (GLQ) L = nt_add(L, nt_muls(GLQ, WQL));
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
        if (GLQ) nt_out(GLQ, l + 2);
        nt_step_end();
        if (!isfinite(l[0] + l[1] + l[2])) return fprintf(stderr, "mega wsmtrain: step %d: the loss is not a number\n", st + 1), 1;
        if (st == start) {
            const nt_mem_info mi = nt_mem_last();
            printf("memory: live peak %.2f GB, arena %.2f GB, %d recomputed, %d offloaded; first step %.1f s\n", (double)mi.live / 1e9, (double)mi.arena / 1e9, mi.recompute, mi.offload, now() - tl), tl = now();
        }
        if (st == g0 || st == g1)
            printf("step %d gradient norms: new %.3g, backbone %.3g, decoder %.3g, phase heads %.3g, phasor head %.3g, band %.3g; phase spread %.2f turns\n", st + 1, sqrt((double)gn[0]), sqrt((double)gn[1]),
                   sqrt((double)gn[2]), sqrt((double)gn[3]), sqrt((double)gn[4]), sqrt((double)gn[5]), sqrt((double)spr));
        atomic_store(&w->full, 0), atomic_fetch_add(&DONE, 1);
        if (isreal(st)) rb += l[1], rq += l[2], nr++;
        else sl += l[0], sb += l[1], ns++;
        if ((st + 1) % 25 == 0) {
            printf("step %d loss %.4f band %.4f", st + 1, sl / (ns ? ns : 1), sb / (ns ? ns : 1));
            if (nr) printf("; real: band %.5f Q %.5f", rb / nr, rq / nr);
            printf(" | %.2f s a step (waits %.2f)\n", (now() - tl) / (ns + nr), tw / (ns + nr)), fflush(stdout);
            sl = sb = tw = rb = rq = 0, ns = nr = 0, tl = now();
        }
        if ((VN || NRV) && ((st + 1) % ve == 0 || st + 1 == steps)) { const double a = now(); validate(st + 1), tl += now() - a; }
        if ((st + 1) % save == 0 || st + 1 == steps) {
            snprintf(p, sizeof p, "%s/w-%06d.nwc", out, st + 1);
            if (nt_save(p)) return fprintf(stderr, "mega wsmtrain: cannot write %s\n", p), 1;
        }
    }
    atomic_store(&STOP, 1);
    for (int i = 0; i < nw; i++) pthread_join(th[i], nullptr);
    return 0;
}
