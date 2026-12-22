/* mega wsmlink CKPT BLOCKS.txt OUTDIR ...: a small head on WSM v3 (frozen) that says where a sheet goes on, 12, 24 and 48 voxels along it.
   v3's own link: from a voxel on a sheet, a walk of that length on v3's phase, staying at equal phase, the direction carried along the sheet (so it goes
   round a hinge); two ways along the wrap (the level line in the sheet), two across it. The straight walk: the same by v3's normals alone.
   The head looks at 15 places 2 voxels apart on the normal through v3's landing point, compares v3's features there with those at the start and on the
   way, and gives each a chance, and one more to "no answer": the landing point, and how sure. It never sees which side is out.
   Truth: the same walk on the block's turn field. A link is wrong if it lands over half a turn from its start, or over 12 voxels from the true walk's end.
   Two steps a window: v3 (its features kept on the GPU as states), then the head on them. */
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
enum { S = 192, H = 96, H3 = H * H * H, S3 = S * S * S, NP = 15, NM = 3, NL = 1536, NS = NL / 12, FC = 32 + 64 + 128, E = 48, SC = 12, GS = 10, NW = 4 };
typedef struct { double v[3]; } vec;
static uint64_t rn(uint64_t *s) { uint64_t z = *s += 0x9e3779b97f4a7c15ull; z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static double dot(vec a, vec b) { return a.v[0] * b.v[0] + a.v[1] * b.v[1] + a.v[2] * b.v[2]; }
static vec add(vec a, vec b, double k) { return (vec){{a.v[0] + k * b.v[0], a.v[1] + k * b.v[1], a.v[2] + k * b.v[2]}}; }
static vec cross(vec a, vec b) { return (vec){{a.v[1] * b.v[2] - a.v[2] * b.v[1], a.v[2] * b.v[0] - a.v[0] * b.v[2], a.v[0] * b.v[1] - a.v[1] * b.v[0]}}; }
static double unit(vec *a) { const double l = sqrt(dot(*a, *a)); for (int k = 0; k < 3; k++) a->v[k] /= l + 1e-12; return l; }
/* a field at p (cells), NAN where undefined or outside */
static double at(const float *F, vec p)
{
    int i[3];
    double f[3], r = 0;
    for (int a = 0; a < 3; a++) {
        if (!(p.v[a] >= 0 && p.v[a] <= H - 1)) return NAN;
        i[a] = (int)p.v[a], i[a] = i[a] > H - 2 ? H - 2 : i[a], f[a] = p.v[a] - i[a];
    }
    for (int k = 0; k < 8; k++) r += (k >> 2 ? f[0] : 1 - f[0]) * (k >> 1 & 1 ? f[1] : 1 - f[1]) * (k & 1 ? f[2] : 1 - f[2]) * (double)F[((i[0] + (k >> 2)) * H + i[1] + (k >> 1 & 1)) * H + i[2] + (k & 1)];
    return r;
}
static int isnum(double x) { union { double d; uint64_t u; } q = {.d = x}; return (q.u >> 52 & 2047) != 2047; }   /* (-ffast-math: isnan is not to be trusted) */
static int grad(const float *F, vec p, vec *g)
{
    for (int a = 0; a < 3; a++) {
        vec q = p, r = p;
        q.v[a] += 1, r.v[a] -= 1;
        const double x = at(F, q), y = at(F, r);
        if (!isnum(x) || !isnum(y)) return 0;
        g->v[a] = (x - y) / 2;
    }
    return dot(*g, *g) > 1e-8;
}
/* a walk of d cells from p towards t on F's level surface (level 0: only along its tangents); the way's quarter points in mid; the angle turned (degrees).
   0: done; 1: out of the window; 2: the field ends there */
static int walk(const float *F, vec p, vec t, double d, int level, vec *end, vec mid[NM], double *turned)
{
    vec g, n0 = {{0, 0, 0}};
    const double f0 = at(F, p);
    const int ns = (int)lrint(d);
    double mx = 0;
    for (int s = 0; s <= ns; s++) {
        for (int a = 0; a < 3; a++) if (p.v[a] < 1.01 || p.v[a] > H - 2.01) return 1;
        if (!grad(F, p, &g)) return 2;
        const double l = unit(&g);
        if (!s) n0 = g;
        const double c = dot(g, n0);
        const double an = acos(fmin(fmax(c, -1), 1)) * 180 / M_PI;
        if (an > mx) mx = an;
        if (level) {
            const double f = at(F, p);
            if (!isnum(f)) return 2;
            p = add(p, g, fmin(fmax((f0 - f) / l, -1), 1));
        }
        for (int k = 0; k < NM; k++) if (s == ns * (k + 1) / (NM + 1)) mid[k] = p;
        if (s == ns) break;
        t = add(t, g, -dot(t, g));
        if (unit(&t) < 1e-6) return 2;
        p = add(p, t, 1);
    }
    *end = p, *turned = mx;
    return 0;
}
static int cell(vec p) { int c[3]; for (int a = 0; a < 3; a++) c[a] = (int)fmin(fmax(rint(p.v[a]), 0), H - 1); return (c[0] * H + c[1]) * H + c[2]; }
/* the turn on the sheet voxel nearest p, within 2 cells; 0: none */
static int landed(const win *w, vec p, double *turn, vec *on)
{
    double best = 4.01;
    const int c[3] = {(int)rint(p.v[0]), (int)rint(p.v[1]), (int)rint(p.v[2])};
    for (int z = c[0] - 2; z <= c[0] + 2; z++) for (int y = c[1] - 2; y <= c[1] + 2; y++) for (int x = c[2] - 2; x <= c[2] + 2; x++) {
        if (z < 0 || y < 0 || x < 0 || z >= H || y >= H || x >= H || w->m[(z * H + y) * H + x] == 0) continue;
        const vec q = {{z, y, x}}, e = add(q, p, -1);
        const double d = dot(e, e);
        if (d < best) best = d, *turn = (double)w->t[(z * H + y) * H + x], *on = q;
    }
    return best < 4.005;
}
/* does the next sheet touch at p on one side at least: no air on the way along the normal until the turn has changed by .8 */
static int touching(const win *w, vec p)
{
    vec g;
    if (!grad(w->tw, p, &g)) return 0;
    unit(&g);
    const double f0 = at(w->tw, p);
    for (int s = -1; s < 2; s += 2)
        for (double k = 0.5; k < 9; k += 0.5) {
            const vec q = add(p, g, s * k);
            const double f = at(w->tw, q);
            if (!isnum(f) || w->m[cell(q)] == 0) break;
            if (fabs(f - f0) > 0.8) return 1;
        }
    return 0;
}
/* one window's links */
typedef struct {
    int n;                                 /* links in use (the rest repeat them with weight 0) */
    int32_t cp[NL], cm[NL * NM], cq[NL * NP];
    float sc[NL * NP * SC], gs[NL * GS], y[NL * (NP + 1)], wt[NL];
    vec p[NL], q[NL], n3[NL], st[NL], tr[NL];
    int8_t d[NL], kind[NL], known[NL], touch[NL], hinge[NL], sok[NL], tst[NL];
    double t0[NL];
} links;
static const int DD[3] = {6, 12, 24};
/* link i's inputs to the head: start p, way t, v3's landing q (its normal n, the phase's slope l there), the way's quarter points m, the angle turned a3 */
static void feats(links *L, int i, const uint8_t *u, const float *ph, const float *bd, vec p, vec t, int di, int k, vec q, const vec m[NM], double a3, vec n, double l)
{
    vec sq = q, sm[NM];
    double as;
    const int so = walk(ph, p, t, DD[di], 0, &sq, sm, &as) == 0, c = cell(p);
    L->cp[i] = c;
    float ms = 1, mp = 0;
    const double f0 = at(ph, p);
    for (int j = 0; j < NM; j++) L->cm[i * NM + j] = cell(m[j]), ms = fminf(ms, bd[cell(m[j])]), mp = fmaxf(mp, (float)fabs(at(ph, m[j]) - f0));
    const vec se = add(sq, q, -1);
    const double sn = so ? fmin(fmax(dot(se, n), -8), 8) : 0;
    for (int j = 0; j < NP; j++) {
        const double o = j - NP / 2;
        const vec x = add(q, n, o);
        const int cc = L->cq[i * NP + j] = cell(x);
        const double f = at(ph, x) - f0;
        float *z = L->sc + (i * NP + j) * SC;
        const float zz[SC] = {(float)fabs(o) / 8, (float)(o * o) / 64, (float)fabs(o - sn) / 8, (float)so, bd[cc], (float)cos(2 * M_PI * f), (float)fabs(f), (float)fmin(fabs(f), 1),
                              (float)u[(((size_t)(cc / (H * H)) * 2 * S + (size_t)(cc / H % H) * 2) * S) + (size_t)(cc % H) * 2] / 128, (float)DD[di] / 24, (float)k, (float)fmin(l * 4, 2)};
        memcpy(z, zz, sizeof zz);
    }
    const vec ch = add(q, p, -1);
    const float gg[GS] = {(float)DD[di] / 24, (float)k, (float)so, (float)fabs(sn) / 8, bd[c], ms, mp, (float)(sqrt(dot(ch, ch)) / DD[di]), (float)(a3 / 90), (float)fmin(l * 4, 2)};
    memcpy(L->gs + i * GS, gg, sizeof gg);
    L->st[i] = sq, L->sok[i] = (int8_t)so;
}
/* the rest of the head's fixed number of links: the first ones again, weight 0 */
static void fill(links *L)
{
    for (int i = L->n; i < NL && L->n > 0; i++) {
        const int j = i % L->n;
        L->cp[i] = L->cp[j], L->wt[i] = 0;
        memcpy(L->cm + i * NM, L->cm + j * NM, sizeof(int32_t) * NM), memcpy(L->cq + i * NP, L->cq + j * NP, sizeof(int32_t) * NP);
        memcpy(L->sc + i * NP * SC, L->sc + j * NP * SC, sizeof(float) * NP * SC), memcpy(L->gs + i * GS, L->gs + j * GS, sizeof(float) * GS), memcpy(L->y + i * (NP + 1), L->y + j * (NP + 1), sizeof(float) * (NP + 1));
    }
}
static void find(const win *w, const float *ph, const float *bd, uint64_t seed, links *L)
{
    L->n = 0;
    uint64_t r = seed;
    for (int tries = 0; tries < 40000 && L->n < NL; tries++) {
        const int c = (int)(rn(&r) % H3);
        if (w->m[c] == 0 || bd[c] < 0.5f) continue;
        const vec p = {{c / (H * H), c / H % H, c % H}};
        vec g, gt;
        if (!grad(ph, p, &g) || !grad(w->tw, p, &gt)) continue;
        unit(&g), unit(&gt);
        if (fabs(gt.v[0]) > 0.94) continue;   /* (the sheet lies flat) */
        vec u = cross(g, (vec){{1, 0, 0}});
        if (unit(&u) < 0.1) continue;
        const vec v = cross(u, g);
        const double t0 = (double)w->t[c];
        const int tp = touching(w, p);
        double tn[2] = {0};
        const int first = L->n;
        for (int k = 0; k < 2; k++) for (int s = -1; s < 2; s += 2) for (int di = 0; di < 3 && L->n < NL; di++) {
            const int i = L->n;
            const vec t = (vec){{s * (k ? v : u).v[0], s * (k ? v : u).v[1], s * (k ? v : u).v[2]}};
            vec q, m[NM], tq, tm[NM];
            double a3, at_ = 0;
            if (walk(ph, p, t, DD[di], 1, &q, m, &a3)) continue;
            const vec tt = add(t, gt, -dot(t, gt));
            const int ts = walk(w->tw, p, tt, DD[di], 1, &tq, tm, &at_);
            if (ts == 1) continue;   /* (the truth is outside the window) */
            vec n;
            if (!grad(ph, q, &n)) continue;
            const double l = unit(&n);
            int in = 1;
            for (int a = 0; a < 3; a++) in &= q.v[a] > 8 && q.v[a] < H - 9;
            if (!in) continue;
            int kn = ts == 0;
            if (kn && w->m[cell(tq)] == 0) { double x; vec o; kn = landed(w, tq, &x, &o) && fabs(x - t0) < 0.5; }   /* (a hole in the sheet: no answer is right) */
            tn[k] = fmax(tn[k], at_);
            const vec e = add(tq, q, -1);
            const double off = dot(e, n), side = sqrt(fmax(dot(e, e) - off * off, 0));
            const int reach = kn && fabs(off) <= NP / 2 + 0.5 && side < 6;
            float *y = L->y + i * (NP + 1), sy = 0;
            for (int j = 0; j < NP; j++) y[j] = reach ? expf((float)(-0.5 * pow((j - NP / 2 - off) / 0.8, 2))) : 0, sy += y[j];
            for (int j = 0; j < NP; j++) y[j] = reach ? y[j] / sy : 0;
            y[NP] = !reach;
            feats(L, i, w->u, ph, bd, p, t, di, k, q, m, a3, n, l);
            L->p[i] = p, L->q[i] = q, L->n3[i] = n, L->tr[i] = tq, L->t0[i] = t0, L->known[i] = (int8_t)kn, L->tst[i] = (int8_t)ts, L->d[i] = (int8_t)di, L->kind[i] = (int8_t)k;
            L->touch[i] = (int8_t)(tp || (kn && touching(w, tq))), L->hinge[i] = 0, L->wt[i] = 1;
            L->n++;
        }
        for (int i = first; i < L->n; i++) L->hinge[i] = tn[0] > 60 || tn[1] > 60;
    }
    fill(L);
}
static nt LP[64];   /* the head's weights */
static int NLP;
static nt HF;   /* v3's features, [H3][FC], kept between the two steps */
static nt lin(nt x, const char *nm, int64_t co, int zero)
{
    static struct { char n[32]; nt w, b; } R[16];
    static int nr;
    int i = 0;
    for (; i < nr; i++) if (!strcmp(R[i].n, nm)) break;
    if (i == nr) {
        char s[64];
        const int64_t ci = nt_dim(x, -1);
        snprintf(R[i].n, sizeof R[i].n, "%s", nm), nr++;
        snprintf(s, sizeof s, "link.%s.w", nm), R[i].w = nt_param(s, 2, (int64_t[]){ci, co});
        snprintf(s, sizeof s, "link.%s.b", nm), R[i].b = nt_param(s, 1, &co);
        if (!zero) nt_init_he(R[i].w, ci, 77 + (uint64_t)i);
        LP[NLP++] = R[i].w, LP[NLP++] = R[i].b;
    }
    return nt_linear(x, R[i].w, R[i].b);
}
/* the head's weights alone, f32 in order of making (nt_save would write v3 and its features too) */
static int hfile(const char *p, int save)
{
    FILE *f = fopen(p, save ? "wb" : "rb");
    int ok = f != nullptr;
    for (int i = 0; ok && i < NLP; i++) {
        const size_t n = (size_t)nt_numel(LP[i]);
        float *b = malloc(4 * n);
        if (save) nt_param_get(LP[i], b), ok = fwrite(b, 4, n, f) == n;
        else if ((ok = fread(b, 4, n, f) == n)) nt_param_set(LP[i], b);
        free(b);
    }
    if (f) ok &= !fclose(f);
    return !ok;
}
/* the head: logits [NL][NP + 1] */
static nt head(const links *L)
{
    const int64_t n = NL * (1 + NM + NP);
    static int32_t ix[NL * (1 + NM + NP)];
    memcpy(ix, L->cp, sizeof L->cp), memcpy(ix + NL, L->cm, sizeof L->cm), memcpy(ix + NL * (1 + NM), L->cq, sizeof L->cq);
    nt id = nt_add(nt_mul(nt_input(NT_I32, 2, (int64_t[]){n, 1}, ix), nt_cast(nt_full(NT_F32, 0, nullptr, FC), NT_I32)), nt_reshape(nt_arange(FC), 2, (int64_t[]){1, FC}));
    nt f = lin(nt_gather(HF, id), "proj", E, 0);
    f = nt_layer_norm(f, nullptr, nullptr, 1e-5);
    nt fp = nt_slice(f, (int64_t[]){0, 0}, (int64_t[]){NL, E}), fm = nt_reshape(nt_slice(f, (int64_t[]){NL, 0}, (int64_t[]){NL * (1 + NM), E}), 3, (int64_t[]){NL, NM, E}),
       fq = nt_reshape(nt_slice(f, (int64_t[]){NL * (1 + NM), 0}, (int64_t[]){n, E}), 3, (int64_t[]){NL, NP, E});
    nt mm = nt_mean(fm, 2, 0), gs = nt_input(NT_F32, 2, (int64_t[]){NL, GS}, L->gs);
    const int64_t x3[3] = {NL, NP, E};
    nt pe = nt_expand(nt_reshape(fp, 3, (int64_t[]){NL, 1, E}), 3, x3), me = nt_expand(nt_reshape(mm, 3, (int64_t[]){NL, 1, E}), 3, x3);
    nt h = nt_concat(5, (nt[]){pe, fq, nt_mul(pe, fq), nt_mul(me, fq), nt_input(NT_F32, 3, (int64_t[]){NL, NP, SC}, L->sc)}, 2);
    h = nt_silu(lin(h, "h0", 128, 0)), h = nt_silu(lin(h, "h1", 64, 0));
    nt lo = nt_reshape(lin(h, "place", 1, 1), 2, (int64_t[]){NL, NP});
    nt z = nt_silu(lin(nt_concat(4, (nt[]){fp, mm, nt_mul(fp, mm), gs}, 1), "n0", 64, 0));
    return nt_concat(2, (nt[]){lo, lin(z, "none", 1, 1)}, 1);
}
/* v3 on the window: its phase and band on the host, its features kept */
static int v3(const char *ck, const win *w, float *ph, float *bd)
{
    static int loaded;
    if (!HF) HF = nt_state("link.features", 2, (int64_t[]){H3, FC});
    nt_step_begin();
    nt h[RESENC_MAXH], b, Q, p96, dph, phic, cs;
    const int64_t s1[5] = {1, 1, S, S, S};
    resenc_forward(&RESENC_DINO_GUIDED, nt_input(NT_F32, 5, s1, w->x), h);
    mega_wsm_heads(nt_input(NT_F32, 5, s1, w->fg), &b, &Q, &p96, &dph, &phic, &cs);
    if (!loaded) {
        if (wsm_load_torch(ck)) return 1;
        loaded = 1;
    }
    const int k2[3] = {2, 2, 2};
    nt f = nt_concat(3, (nt[]){nt_avg_pool(WSM_FEAT, k2, k2, nullptr), WSM_Y96, nt_upsample_nearest(WSM_Y48, k2)}, 1);
    nt_assign(HF, nt_transpose(nt_reshape(f, 2, (int64_t[]){FC, H3}), 0, 1));
    nt_out(nt_add(p96, dph), ph), nt_out(nt_avg_pool(nt_sigmoid(b), k2, k2, nullptr), bd);
    nt_step_end();
    return 0;
}
/* one link of the check windows: v3, the straight walk, the head: how sure, and wrong (1), right (0), no answer (-1) */
typedef struct { float sure[3]; int8_t wrong[3], d, kind, touch, hinge, blk, known, ans, tru; } rec;   /* ans: the head's landing in turns from v3's (-1 0 1; 2 none), tru: where the start's sheet is from v3's (9: v3 gave none) */
static rec *RC;
static int64_t NR;
/* the head's landing: its best place, by the mass within 2 places of it; and that mass */
static vec lands(const links *L, int i, const float *lo, double *sure)
{
    const float *y = lo + i * (NP + 1);
    int b = 0;
    double s = 0, mx = -1e30, nr = 0, o = 0;
    for (int j = 0; j <= NP; j++) mx = fmax(mx, (double)y[j]);
    for (int j = 0; j <= NP; j++) s += exp((double)y[j] - mx);
    for (int j = 1; j < NP; j++) if (y[j] > y[b]) b = j;
    for (int j = b < 2 ? 0 : b - 2; j < NP && j <= b + 2; j++) { const double e = exp((double)y[j] - mx) / s; nr += e, o += e * (j - NP / 2); }
    *sure = nr;
    return add(L->q[i], L->n3[i], o / fmax(nr, 1e-12));
}
static void judge(const win *w, const links *L, const float *lo, int blk)
{
    for (int i = 0; i < L->n; i++) {
        double nr;
        const vec hl = lands(L, i, lo, &nr);
        const vec at3[3] = {L->q[i], L->st[i], hl};
        rec r = {.d = L->d[i], .kind = L->kind[i], .ans = 2, .tru = 9, .touch = L->touch[i], .hinge = L->hinge[i], .blk = (int8_t)blk, .known = L->known[i]};
        double tv = NAN;
        for (int k = 0; k < 3; k++) {
            double t = 0;
            vec on = {{0, 0, 0}}, e;
            const int l = (k != 1 || L->sok[i]) && landed(w, at3[k], &t, &on);
            e = add(on, L->tr[i], -1);
            r.wrong[k] = !l ? -1 : !L->known[i] ? 1 : fabs(t - L->t0[i]) > 0.5 || dot(e, e) > 36;   /* (-1: no answer) */
            if (l && k == 0) tv = t, r.tru = (int8_t)fmin(fmax(rint(L->t0[i] - t), -3), 3);
            if (l && k == 2 && isnum(tv)) r.ans = (int8_t)fmin(fmax(rint(t - tv), -1), 1);
            /* how sure: the head its own mass; v3 and the straight walk by the way's lowest band and how far the two walks part */
            r.sure[k] = k == 2 ? (float)nr : L->gs[i * GS + 5] - L->gs[i * GS + 3];
        }
        if (NR % 65536 == 0) RC = realloc(RC, sizeof *RC * (size_t)(NR + 65536));
        RC[NR++] = r;
    }
}
static int cmpd(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x < y) - (x > y); }
/* the table: every class at v3's own share answered (the head's least sure dropped), and how the head does where v3 is wrong and right */
static void table(int step, int nb)
{
    static const char *const CL[4] = {"apart", "touching", "hinge", "all"}, *const M[3] = {"v3", "straight", "head"};
    float *s = malloc(sizeof(float) * (size_t)(NR + 1));
    for (int c = 0; c < 4; c++) for (int d = 0; d < 3; d++) {
        double n = 0, an[3] = {0}, wr[3] = {0}, tn[3] = {0}, tw[3] = {0}, vw = 0, fix = 0, sfix = 0, vr = 0, brk = 0, bd = 0, bs = 0, bn = 0, own = 0, ownw = 0;
#define IN(r) ((r)->d == d && (c == 3 || (c == 2 ? (r)->hinge : (r)->touch == c)))
        for (int64_t i = 0; i < NR; i++) if (IN(&RC[i])) { n++; for (int k = 0; k < 3; k++) an[k] += RC[i].wrong[k] >= 0, wr[k] += RC[i].wrong[k] > 0; }
        if (n < 50) continue;
        float cut[3];
        const double sh = fmin(an[0], fmin(an[1], an[2]));
        for (int k = 0; k < 3; k++) {
            int64_t m = 0;
            for (int64_t i = 0; i < NR; i++) if (IN(&RC[i]) && RC[i].wrong[k] >= 0) s[m++] = RC[i].sure[k];
            qsort(s, (size_t)m, sizeof *s, cmpd), cut[k] = m && sh > 0 ? s[(int64_t)sh - 1] : 0;
        }
        for (int b = 0; b < nb; b++) {   /* (paired over blocks: head's wrong share less v3's) */
            double m = 0, x = 0;
            for (int64_t i = 0; i < NR; i++) if (IN(&RC[i]) && RC[i].blk == b && RC[i].wrong[0] >= 0 && RC[i].wrong[2] >= 0) m++, x += RC[i].wrong[2] - RC[i].wrong[0];
            if (m > 30) bd += x / m, bs += x / m * x / m, bn++;
        }
        for (int64_t i = 0; i < NR; i++) if (IN(&RC[i])) {
            const rec *r = &RC[i];
            for (int k = 0; k < 3; k++) if (r->wrong[k] >= 0 && r->sure[k] >= cut[k]) tn[k]++, tw[k] += r->wrong[k];
            if (r->wrong[0] > 0 && r->known) vw++, fix += r->wrong[2] == 0, sfix += r->wrong[1] == 0;
            if (r->wrong[0] == 0) vr++, brk += r->wrong[2] > 0;
            if (r->sure[2] >= 0.5f && r->wrong[2] >= 0) own++, ownw += r->wrong[2];
        }
        /* chance: the head's answers dealt out again among the starts of one distance, pair and touching class; and among those only where v3 is wrong */
        double ch[2] = {0}, cn[2] = {0};
        for (int g = 0; g < 4; g++) {
            double na[2] = {0}, pa[2][4] = {{0}}, nt3 = 0, pt[3] = {0};
            for (int64_t i = 0; i < NR; i++) {
                const rec *r = &RC[i];
                if (!IN(r) || r->kind != (g & 1) || r->touch != g >> 1) continue;
                const int vb = r->wrong[0] > 0 && r->known;
                na[0]++, pa[0][r->ans + 1]++;
                if (vb) na[1]++, pa[1][r->ans + 1]++, nt3++, pt[r->tru < -1 || r->tru > 1 ? 1 : r->tru + 1] += r->tru >= -1 && r->tru <= 1;
            }
            for (int k = 0; k < 2; k++) if (nt3 > 0) { cn[k] += nt3; for (int j = 0; j < 3; j++) ch[k] += pt[j] * pa[k][j] / na[k]; }
        }
        const double mb = bd / fmax(bn, 1), se = bn > 1 ? sqrt(fmax(bs / bn - mb * mb, 0) / (bn - 1)) : 0;
        printf("link %d %2d vox %-8s n %6.0f |", step, 2 * DD[d], CL[c], n);
        for (int k = 0; k < 3; k++) printf(" %s wrong %.1f%% (answers %.0f%%)", M[k], 100 * tw[k] / fmax(tn[k], 1), 100 * an[k] / n);
        printf(" | head - v3 %+.1f +- %.1f over %.0f blocks | v3 wrong %.0f: head right %.0f%% (its answers at random %.0f%%, at random among v3's wrong %.0f%%), straight %.0f%%; v3 right: head wrong %.1f%% | head at .5 sure: answers %.0f%%, wrong %.1f%%\n",
               100 * mb, 100 * se, bn, vw, 100 * fix / fmax(vw, 1), 100 * ch[0] / fmax(cn[0], 1), 100 * ch[1] / fmax(cn[1], 1), 100 * sfix / fmax(vw, 1), 100 * brk / fmax(vr, 1), 100 * own / n, 100 * ownw / fmax(own, 1));
    }
    /* inside one piece of v3's (equal phase, one tile): does the head say "another sheet" (or nothing) where the piece has slipped, and where it has not */
    for (int d = 0; d < 3; d++) for (int c = 0; c < 4; c++) {
        double n[2] = {0}, o[2] = {0}, z[2] = {0}, g = 0;
        for (int64_t i = 0; i < NR; i++) {
            const rec *r = &RC[i];
            if (!IN(r) || !r->known || r->tru == 9) continue;
            const int k = r->tru != 0;
            n[k]++, o[k] += r->ans == -1 || r->ans == 1, z[k] += r->ans == 2, g += k && r->wrong[2] == 0;
        }
        if (n[1] >= 20) printf("slip %d %2d vox %-8s v3's piece slipped %.0f of %.0f: head says another sheet %.0f%%, nothing %.0f%%, the right one %.0f%%; not slipped: another sheet %.1f%%, nothing %.1f%%\n", step, 2 * DD[d], CL[c], n[1], n[0] + n[1],
                               100 * o[1] / n[1], 100 * z[1] / n[1], 100 * g / n[1], 100 * o[0] / fmax(n[0], 1), 100 * z[0] / fmax(n[0], 1));
    }
    /* every check block on its own: wrong links of v3 and the head where both answer */
    for (int b = 0; b < nb && nb > 1; b++) {
        printf("block %s:", wsmblk_dir(1, b));
        for (int c = 0; c < 4; c++) for (int d = 1; d < 3; d++) {
            double n = 0, a = 0, h = 0;
            for (int64_t i = 0; i < NR; i++) if (IN(&RC[i]) && RC[i].blk == b && RC[i].wrong[0] >= 0 && RC[i].wrong[2] >= 0) n++, a += RC[i].wrong[0], h += RC[i].wrong[2];
            if (n >= 30) printf(" %s %d: v3 %.1f%% head %.1f%% (n %.0f);", CL[c], 2 * DD[d], 100 * a / n, 100 * h / n, n);
        }
        printf("\n");
    }
    fflush(stdout);
    free(s);
}
static win WQ[NW + 2];
static _Atomic long long NEXT, DONE;
static _Atomic int STOP, FAIL;
static uint64_t SEED = 1;
static double SLO = 0.7, SHI = 1.4;
static void *worker(void *v)
{
    (void)v;
    for (;;) {
        const long long i = atomic_fetch_add(&NEXT, 1);
        win *w = &WQ[i % (NW + 2)];
        while (i >= atomic_load(&DONE) + NW + 2 && !atomic_load(&STOP)) usleep(500);
        if (atomic_load(&STOP)) return nullptr;
        int rc = -1;
        for (uint64_t k = 0; rc < 0 && k < 100; k++) rc = wsmblk_make(w, 0, SEED * 1000003 + (uint64_t)i * 7919 + k * 104729, SLO, SHI, -1);
        if (rc) atomic_store(&FAIL, 1);
        atomic_store(&w->full, 1);
    }
}
/* --links: the head's answers for given starts in a box (linkct.py's .starts: tile corner, start, way, distance, by tile): z y x and how sure, or -1 (v3 has no
   link there: out of the tile, or no phase) */
typedef struct { int32_t o[3]; float p[3], t[3]; int32_t d; } start;
/* start s as link i; 0: v3 has none there */
static int onelink(links *L, int i, const start *s, const uint8_t *u8, const float *ph, const float *bd)
{
    vec p, t, q, m[NM], nl, u;
    double a3;
    for (int a = 0; a < 3; a++) p.v[a] = ((double)s->p[a] - s->o[a] - 0.5) / 2, t.v[a] = (double)s->t[a];
    int di = 0;
    for (; di < 3; di++) if (2 * DD[di] == s->d) break;
    if (di == 3 || !grad(ph, p, &nl) || walk(ph, p, t, DD[di], 1, &q, m, &a3)) return 0;
    unit(&nl), u = cross(nl, (vec){{1, 0, 0}});
    const int k = unit(&u) < 0.1 || fabs(dot(u, t)) < 0.7071;   /* (0: along the wrap) */
    if (!grad(ph, q, &nl)) return 0;
    const double l = unit(&nl);
    for (int a = 0; a < 3; a++) if (q.v[a] <= 8 || q.v[a] >= H - 9) return 0;
    feats(L, i, u8, ph, bd, p, t, di, k, q, m, a3, nl, l);
    L->q[i] = q, L->n3[i] = nl, L->wt[i] = 1;
    return 1;
}
static int given(const char *ck, const char *box, const int64_t nn[3], const int64_t og[3], const char *in, const char *hf, const char *out)
{
    nt_arr *zr = nt_arr_open(box);   /* a zarr, the box's corner in it og; or a raw u8 box */
    if (zr) nt_arr_cache(zr, (int64_t)2 << 30);
    FILE *f = fopen(in, "rb"), *b = zr ? nullptr : fopen(box, "rb"), *g = fopen(out, "wb");
    if (!f || (!b && !zr) || !g) return fprintf(stderr, "mega wsmlink: cannot open %s, %s or %s\n", in, box, out), 1;
    fseek(f, 0, SEEK_END);
    const int64_t n = ftell(f) / (int64_t)sizeof(start);
    rewind(f);
    start *s = malloc(sizeof *s * (size_t)(n + 1));
    float (*r)[4] = malloc(sizeof *r * (size_t)(n + 1)), *ph = malloc(sizeof(float) * H3), *bd = malloc(sizeof(float) * H3), *lo = malloc(sizeof(float) * NL * (NP + 1));
    links *L = calloc(1, sizeof *L);
    int *at_ = malloc(sizeof(int) * NL), have = 0;
    win w;
    wsmblk_alloc(&w);
    uint8_t *fg = malloc(H3);
    if (fread(s, sizeof *s, (size_t)n, f) != (size_t)n) return 1;
    for (int64_t i = 0, e; i < n; i = e) {
        for (e = i; e < n && !memcmp(s[e].o, s[i].o, sizeof s->o); e++) r[e][0] = r[e][1] = r[e][2] = 0, r[e][3] = -1;
        for (int a = 0; a < 3; a++) if (s[i].o[a] < 0 || s[i].o[a] + S > nn[a]) return fprintf(stderr, "mega wsmlink: start %lld's tile is outside the box\n", (long long)i), 1;
        if (zr && nt_arr_read(zr, (int64_t[]){og[0] + s[i].o[0], og[1] + s[i].o[1], og[2] + s[i].o[2], S, S, S}, NT_D_U8, w.u)) return fprintf(stderr, "mega wsmlink: %s: %s\n", box, nt_data_error()), 1;
        for (int64_t z = 0; !zr && z < S; z++) for (int64_t y = 0; y < S; y++)
            if (fseek(b, (long)(((s[i].o[0] + z) * nn[1] + s[i].o[1] + y) * nn[2] + s[i].o[2]), SEEK_SET) || fread(w.u + (z * S + y) * S, 1, S, b) != S) return fprintf(stderr, "mega wsmlink: %s: too short\n", box), 1;
        if (!wsm_tile_in(w.u, S, WSM_NONZERO, w.x, w.fg, fg)) continue;
        if (v3(ck, &w, ph, bd)) return 1;
        for (int64_t j = i; j < e;) {
            int c = 0;   /* (its own count: with L->n itself in the loop, mcc 4046d51 at -O2 cleared n) */
            for (; j < e && c < NL; j++) if (onelink(L, c, &s[j], w.u, ph, bd)) at_[c++] = (int)j;
            L->n = c;
            if (!L->n) continue;
            fill(L);
            nt_step_begin();
            nt_out(head(L), lo);
            if (!have) { if (hfile(hf, 0)) return fprintf(stderr, "mega wsmlink: %s: cannot load\n", hf), 1; have = 1; }
            nt_step_end();
            for (int c = 0; c < L->n; c++) {
                double sure;
                const vec h = lands(L, c, lo, &sure);
                for (int a = 0; a < 3; a++) r[at_[c]][a] = (float)(h.v[a] * 2 + 0.5 + s[at_[c]].o[a]);
                r[at_[c]][3] = (float)sure;
            }
        }
    }
    int64_t k = 0;
    for (int64_t i = 0; i < n; i++) k += r[i][3] >= 0;
    const int bad = fwrite(r, sizeof *r, (size_t)n, g) != (size_t)n || fclose(g);
    fclose(f);
    if (b) fclose(b);
    printf("mega wsmlink: %lld of %lld starts answered -> %s\n", (long long)k, (long long)n, out);
    return bad;
}
int cmd_wsmlink(int argc, char **argv)
{
    if (argc >= 9 && !strcmp(argv[3], "--links")) {   /* CKPT --links STARTS HEAD.f32 OUT BOX.u8 NZ,NY,NX */
        long long a, b, c, o[3] = {0};
        if (argc > 9 && sscanf(argv[9], "%lld,%lld,%lld", o, o + 1, o + 2) != 3) return 2;
        if (sscanf(argv[8], "%lld,%lld,%lld", &a, &b, &c) != 3) return 2;
        setenv("MEGA_BASE", "wsm2", 1);
        mega_set_base(argv[2]);
        return given(argv[2], argv[7], (int64_t[]){a, b, c}, (int64_t[]){o[0], o[1], o[2]}, argv[4], argv[5], argv[6]);
    }
    if (argc < 5) return fprintf(stderr, "usage: mega wsmlink CKPT(WSM v3) BLOCKS.txt OUTDIR [--val BLOCKS.txt] [--val-n 8 (windows a block)] [--val-every 1000] [--steps 3000] [--lr 1e-3] [--scale .7,1.4] [--head F.f32] [--seed 1] [--save 1000]\n   or: mega wsmlink CKPT --links F.starts HEAD.f32 OUT BOX(.u8 or zarr) NZ,NY,NX [Z,Y,X] (given starts in a box; its corner in a zarr)\n"), 2;
    const char *ck = argv[2], *out = argv[4], *vl = nullptr, *hf = nullptr;
    int steps = 3000, vn = 8, ve = 1000, save = 1000;
    double lr = 1e-3;
    for (int i = 5; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!strcmp(a, "--val")) vl = v;
        else if (!strcmp(a, "--val-n")) vn = atoi(v);
        else if (!strcmp(a, "--val-every")) ve = atoi(v);
        else if (!strcmp(a, "--steps")) steps = atoi(v);
        else if (!strcmp(a, "--save")) save = atoi(v);
        else if (!strcmp(a, "--lr")) lr = atof(v);
        else if (!strcmp(a, "--head")) hf = v;
        else if (!strcmp(a, "--seed")) SEED = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--scale") && sscanf(v, "%lf,%lf", &SLO, &SHI) == 2) {}
        else return fprintf(stderr, "mega wsmlink: %s %s?\n", a, v), 2;
    }
    if (wsmblk_load(argv[3], 0) || (vl && wsmblk_load(vl, 1))) return 1;
    if (wfile(out, "log.txt", "", 0)) return fprintf(stderr, "mega wsmlink: cannot write in %s\n", out), 1;
    setenv("MEGA_BASE", "wsm2", 1);
    mega_set_base(ck);
    float *ph = malloc(sizeof(float) * H3), *bd = malloc(sizeof(float) * H3), *lo = malloc(sizeof(float) * NL * (NP + 1));
    links *L = malloc(sizeof *L);
    const int nb = vl ? wsmblk_n(1) : 0, nv = nb * vn;
    win *V = calloc((size_t)(nv + 1), sizeof *V);   /* (made before the workers start: the windows' settings are the file's) */
    for (int v = 0; v < nv; v++) {
        wsmblk_alloc(&V[v]);
        int rc = -1;
        for (uint64_t k = 0; rc < 0 && k < 100; k++) rc = wsmblk_make(&V[v], 1, 0x11770000ull + (uint64_t)v * 31337 + k * 999983, 1, 1, v / vn);
        if (rc) return fprintf(stderr, "mega wsmlink: no window in %s\n", wsmblk_dir(1, v / vn)), 1;
    }
    for (int i = 0; i < NW + 2; i++) wsmblk_alloc(&WQ[i]);
    pthread_t th[NW];
    for (int i = 0; i < NW; i++) pthread_create(&th[i], nullptr, worker, nullptr);
    nt_opt opt = {0};
    double tl = now(), sl = 0;
    int ns = 0, bad = 0;
    for (int st = 0; st <= steps; st++) {
        if (nv && (st % ve == 0 || st == steps)) {
            const double a = now();
            NR = 0;
            for (int v = 0; v < nv; v++) {
                if (v3(ck, &V[v], ph, bd)) return 1;
                find(&V[v], ph, bd, 0xabc + (uint64_t)v, L);
                if (L->n < 12) continue;
                nt_step_begin();
                nt_out(head(L), lo);
                if (hf) { if (hfile(hf, 0)) return fprintf(stderr, "mega wsmlink: %s: cannot load\n", hf), 1; hf = nullptr; }
                nt_step_end();
                judge(&V[v], L, lo, v / vn);
            }
            table(st, nb), tl += now() - a;
        }
        if (st == steps) break;
        win *w = &WQ[st % (NW + 2)];
        while (!atomic_load(&w->full)) usleep(200);
        if (atomic_load(&FAIL)) { bad = 1; break; }
        if (v3(ck, w, ph, bd)) return 1;
        find(w, ph, bd, SEED * 77 + (uint64_t)st, L);
        atomic_store(&w->full, 0), atomic_fetch_add(&DONE, 1);
        if (L->n < 12) continue;
        float l = 0;
        nt_step_begin();
        nt y = head(L), wt = nt_input(NT_F32, 1, (int64_t[]){NL}, L->wt);
        nt ce = nt_neg(nt_sum(nt_mul(nt_log_softmax(y, 1), nt_input(NT_F32, 2, (int64_t[]){NL, NP + 1}, L->y)), 2, 0));
        nt lf = nt_div(nt_sum_all(nt_mul(ce, wt)), nt_sum_all(wt));
        if (hf) { if (hfile(hf, 0)) return fprintf(stderr, "mega wsmlink: %s: cannot load\n", hf), 1; hf = nullptr; }
        if (!opt.n) {
            nt_opt_init(&opt, NT_ADAMW, NLP, LP), opt.wd = 0.01;
            int64_t k = 0;
            for (int i = 0; i < NLP; i++) k += nt_numel(LP[i]);
            printf("mega wsmlink: %d blocks (%d to check), the head %.0f k weights, v3 frozen\n", wsmblk_n(0), nb, (double)k / 1e3);
        }
        opt.lr = lr * (st < 100 ? (st + 1) / 100.0 : 0.02 + 0.98 * 0.5 * (1 + cos(M_PI * (st - 100) / fmax(steps - 100, 1))));
        nt g[64];
        nt_grad(lf, NLP, LP, g);
        nt_opt_step(&opt, g);
        nt_out(lf, &l);
        nt_step_end();
        if (!isnum((double)l)) return fprintf(stderr, "mega wsmlink: step %d: the loss is not a number\n", st + 1), 1;
        sl += l, ns++;
        if ((st + 1) % 100 == 0) printf("step %d loss %.4f | %.2f s a step, %d links\n", st + 1, sl / ns, (now() - tl) / ns, L->n), fflush(stdout), sl = 0, ns = 0, tl = now();
        if ((st + 1) % save == 0 || st + 1 == steps) {
            char p[1300];
            snprintf(p, sizeof p, "%s/link-%06d.f32", out, st + 1);
            if (hfile(p, 1)) return fprintf(stderr, "mega wsmlink: cannot write %s\n", p), 1;
        }
    }
    atomic_store(&STOP, 1);
    for (int i = 0; i < NW; i++) pthread_join(th[i], nullptr);
    return bad;
}
