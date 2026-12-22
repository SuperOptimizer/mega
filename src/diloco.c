/* diloco.c: mega's multi-instance M3 (DiLoCo-style local SGD; docs/plan-m1.md M3): N workers (one 5060 Ti instance each, megadv with
   MEGADV_CROPS=2 and gradient accumulation inside it) run H local steps from the round's global weights, then exchange their
   compressed parameter deltas; an outer Nesterov step on the averaged delta makes the next round's global weights.

   The checkpoints are nwc's (src/ckpt.c of third_party/nwc): "NWCKPTZ1", the raw length (u64), the shuffle stride (u32 4), one zstd
   frame of the raw blob byte-transposed in lanes of 4; the raw blob "NWCKPT\0\0", version (u32 1|2), count (u32), per tensor: name
   length (u32), name, dtype (u32 0 = f32), rank (u32), shape (i64 x rank), f32 values; version 2 then metadata: count (u32), and
   length-prefixed key / value strings (the optimiser's step, lr, ...).

   Which tensors travel (shared): the student's parameters (outer Nesterov step), the teacher (t.*) and the DINO centre
   (dino_center*) (plain average: they are EMAs, not trained). Local to a worker: the optimiser moments (*.m, *.v), the gradient
   accumulators (acc.*) and the metadata (its step count and schedule) - DiLoCo keeps the inner optimiser's state per worker.

     mega diloco delta GLOBAL LOCAL OUT.dz      the shared tensors' (GLOBAL - LOCAL) as bf16, zstd: a worker's round result
     mega diloco merge GLOBAL MOM|- OUTG OUTMOM [--lr L] [--mu M] D.dz...
                                                 the outer step: avg the deltas; student: mom = mu mom + avg,
                                                 g -= lr (avg + mu mom) (Nesterov); teacher / centre: g -= avg
     mega diloco patch LOCAL GLOBAL OUT          LOCAL with GLOBAL's shared tensors (its own moments and metadata kept)
     mega diloco init CKPT OUTG                  the shared tensors of a worker checkpoint: round 0's global weights
   Files are written to OUT.tmp then renamed. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
#include "mega.h"

typedef struct {
    char *name;
    uint32_t rank;
    int64_t shape[8];
    int64_t n;
    float *v;
} dten;
typedef struct {
    int nt, nm;
    dten *t;
    char **mk, **mv;
} dckpt;

static void *slurp(const char *p, size_t *n)
{
    FILE *f = fopen(p, "rb");
    if (!f) return fprintf(stderr, "diloco: cannot read %s\n", p), nullptr;
    fseek(f, 0, SEEK_END);
    const long l = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *b = malloc(l > 0 ? (size_t)l : 1);
    if (l < 0 || fread(b, 1, (size_t)l, f) != (size_t)l) return fclose(f), free(b), fprintf(stderr, "diloco: cannot read %s\n", p), nullptr;
    fclose(f);
    *n = (size_t)l;
    return b;
}
static int spit(const char *p, const void *b, size_t n)
{
    char t[1100];
    snprintf(t, sizeof t, "%s.tmp", p);
    FILE *f = fopen(t, "wb");
    if (!f || fwrite(b, 1, n, f) != n) return fprintf(stderr, "diloco: cannot write %s\n", t), f ? fclose(f) : 0, -1;
    if (fclose(f) || rename(t, p)) return fprintf(stderr, "diloco: cannot write %s\n", p), -1;
    return 0;
}
static void shuf(uint8_t *d, const uint8_t *s, size_t n, int inv)
{
    const size_t m = n / 4;
    for (size_t i = 0; i < m; i++)
        for (size_t k = 0; k < 4; k++) {
            if (inv) d[4 * i + k] = s[k * m + i];
            else d[k * m + i] = s[4 * i + k];
        }
    memcpy(d + 4 * m, s + 4 * m, n - 4 * m);
}
/* nwc's compressed form <-> the raw blob */
static uint8_t *unpack(const uint8_t *b, size_t n, size_t *rn)
{
    if (n >= 8 && !memcmp(b, "NWCKPT\0\0", 8)) {
        uint8_t *r = malloc(n);
        memcpy(r, b, n);
        return *rn = n, r;
    }
    uint64_t rl;
    uint32_t st;
    if (n < 20 || memcmp(b, "NWCKPTZ1", 8)) return nullptr;
    memcpy(&rl, b + 8, 8), memcpy(&st, b + 16, 4);
    if (st != 4) return nullptr;
    uint8_t *s = malloc(rl ? rl : 1), *r = malloc(rl ? rl : 1);
    const size_t z = ZSTD_decompress(s, rl, b + 20, n - 20);
    if (ZSTD_isError(z) || z != rl) return free(s), free(r), nullptr;
    shuf(r, s, rl, 1), free(s);
    return *rn = rl, r;
}
static uint8_t *pack(const uint8_t *r, size_t n, size_t *zn)
{
    uint8_t *s = malloc(n ? n : 1);
    shuf(s, r, n, 0);
    const size_t cap = 20 + ZSTD_compressBound(n);
    uint8_t *z = malloc(cap);
    const uint64_t rl = n;
    const uint32_t st = 4;
    memcpy(z, "NWCKPTZ1", 8), memcpy(z + 8, &rl, 8), memcpy(z + 16, &st, 4);
    ZSTD_CCtx *c = ZSTD_createCCtx();
    ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, 3), ZSTD_CCtx_setParameter(c, ZSTD_c_nbWorkers, 8);
    const size_t k = ZSTD_compress2(c, z + 20, cap - 20, s, n);
    ZSTD_freeCCtx(c), free(s);
    if (ZSTD_isError(k)) return free(z), nullptr;
    return *zn = 20 + k, z;
}

static int ck_read(const char *p, dckpt *c)
{
    size_t n, rn;
    uint8_t *b = slurp(p, &n), *r = b ? unpack(b, n, &rn) : nullptr;
    free(b);
    if (!r) return fprintf(stderr, "diloco: %s: not an nwc checkpoint\n", p), -1;
    memset(c, 0, sizeof *c);
    uint32_t ver, cnt;
    size_t o = 16;
    if (rn < 16 || memcmp(r, "NWCKPT\0\0", 8)) goto bad;
    memcpy(&ver, r + 8, 4), memcpy(&cnt, r + 12, 4);
    if ((ver != 1 && ver != 2) || cnt > 1000000) goto bad;
    c->t = calloc(cnt + 1, sizeof *c->t);
    for (uint32_t i = 0; i < cnt; i++) {
        dten *t = &c->t[i];
        uint32_t nl, dt;
        if (o + 4 > rn) goto bad;
        memcpy(&nl, r + o, 4), o += 4;
        if (o + nl + 8 > rn) goto bad;
        t->name = strndup((const char *)r + o, nl), o += nl;
        memcpy(&dt, r + o, 4), memcpy(&t->rank, r + o + 4, 4), o += 8;
        if (dt || t->rank > 8 || o + 8 * (size_t)t->rank > rn) goto bad;
        memcpy(t->shape, r + o, 8 * (size_t)t->rank), o += 8 * (size_t)t->rank;
        t->n = 1;
        for (uint32_t d = 0; d < t->rank; d++) t->n *= t->shape[d];
        if (o + 4 * (size_t)t->n > rn) goto bad;
        t->v = malloc(4 * (size_t)(t->n ? t->n : 1)), memcpy(t->v, r + o, 4 * (size_t)t->n), o += 4 * (size_t)t->n;
        c->nt++;
    }
    if (ver == 2) {
        uint32_t mc;
        if (o + 4 > rn) goto bad;
        memcpy(&mc, r + o, 4), o += 4;
        c->mk = calloc(mc + 1, sizeof *c->mk), c->mv = calloc(mc + 1, sizeof *c->mv);
        for (uint32_t i = 0; i < 2 * mc; i++) {
            uint32_t l;
            if (o + 4 > rn) goto bad;
            memcpy(&l, r + o, 4), o += 4;
            if (o + l > rn) goto bad;
            char *s = strndup((const char *)r + o, l);
            o += l;
            if (i & 1) c->mv[c->nm++] = s;
            else c->mk[c->nm] = s;
        }
    }
    free(r);
    return 0;
bad:
    free(r);
    return fprintf(stderr, "diloco: %s: malformed\n", p), -1;
}
typedef struct { uint8_t *b; size_t n, cap; } obuf;
static void put(obuf *f, const void *p, size_t n)
{
    if (f->n + n > f->cap) f->cap = (f->n + n) * 2, f->b = realloc(f->b, f->cap);
    memcpy(f->b + f->n, p, n), f->n += n;
}
static int ck_write(const char *p, const dckpt *c, const char *only)   /* only: a mask by index (null: all) */
{
    obuf f = {0};
    uint32_t ver = c->nm ? 2 : 1, cnt = 0;
    for (int i = 0; i < c->nt; i++) cnt += !only || only[i];
    put(&f, "NWCKPT\0\0", 8), put(&f, &ver, 4), put(&f, &cnt, 4);
    for (int i = 0; i < c->nt; i++) {
        if (only && !only[i]) continue;
        const dten *t = &c->t[i];
        const uint32_t nl = (uint32_t)strlen(t->name), dt = 0;
        put(&f, &nl, 4), put(&f, t->name, nl), put(&f, &dt, 4), put(&f, &t->rank, 4), put(&f, t->shape, 8 * (size_t)t->rank);
        put(&f, t->v, 4 * (size_t)t->n);
    }
    if (ver == 2) {
        const uint32_t mc = (uint32_t)c->nm;
        put(&f, &mc, 4);
        for (int i = 0; i < c->nm; i++) {
            const uint32_t a = (uint32_t)strlen(c->mk[i]), b = (uint32_t)strlen(c->mv[i]);
            put(&f, &a, 4), put(&f, c->mk[i], a), put(&f, &b, 4), put(&f, c->mv[i], b);
        }
    }
    size_t zn;
    uint8_t *z = pack(f.b, f.n, &zn);
    free(f.b);
    if (!z) return fprintf(stderr, "diloco: %s: zstd failed\n", p), -1;
    const int r = spit(p, z, zn);
    free(z);
    return r;
}
static int ends(const char *s, const char *e) { const size_t a = strlen(s), b = strlen(e); return a >= b && !strcmp(s + a - b, e); }
/* 0 local (moments, accumulators), 1 the student's parameters (outer step), 2 an EMA (teacher, DINO centre: averaged) */
static int kind(const char *nm)
{
    /* (per-worker: optimiser moments, the micro-batch / MEGADV_CROPS accumulators and the kept teacher targets) */
    if (ends(nm, ".m") || ends(nm, ".v") || ends(nm, ".acc") || !strncmp(nm, "acc.", 4) || !strncmp(nm, "crop.", 5)) return 0;
    if (!strncmp(nm, "t.", 2) || !strncmp(nm, "dino_center", 11) || !strncmp(nm, "ibot_center", 11)) return 2;
    return 1;
}
static dten *find(dckpt *c, const char *nm)
{
    for (int i = 0; i < c->nt; i++)
        if (!strcmp(c->t[i].name, nm)) return &c->t[i];
    return nullptr;
}
static int same(const dten *a, const dten *b) { return a->rank == b->rank && !memcmp(a->shape, b->shape, 8 * (size_t)a->rank); }
static uint16_t bf(float x)   /* round to nearest even */
{
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)(u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static float fb(uint16_t h) { const uint32_t u = (uint32_t)h << 16; float x; memcpy(&x, &u, 4); return x; }

/* the delta file: "MEGADZ1\0", count (u32); per tensor: name length (u32), name, n (i64), n bf16; all zstd'd (level 3) */
static int cmd_delta(const char *gp, const char *lp, const char *out)
{
    dckpt g, l;
    if (ck_read(gp, &g) || ck_read(lp, &l)) return 1;
    obuf f = {0};
    uint32_t cnt = 0;
    put(&f, "MEGADZ1\0", 8), put(&f, &cnt, 4);
    double s2 = 0, n2 = 0;
    for (int i = 0; i < g.nt; i++) {
        dten *a = &g.t[i], *b = find(&l, a->name);
        if (!kind(a->name)) continue;
        if (!b || !same(a, b)) return fprintf(stderr, "diloco delta: %s: missing or another shape in %s\n", a->name, lp), 1;
        const uint32_t nl = (uint32_t)strlen(a->name);
        put(&f, &nl, 4), put(&f, a->name, nl), put(&f, &a->n, 8);
        uint16_t *h = malloc(2 * (size_t)(a->n ? a->n : 1));
        for (int64_t k = 0; k < a->n; k++) {
            const float d = a->v[k] - b->v[k];
            h[k] = bf(d), s2 += (double)d * d, n2 += (double)a->v[k] * a->v[k];
        }
        put(&f, h, 2 * (size_t)a->n), free(h), cnt++;
    }
    memcpy(f.b + 8, &cnt, 4);
    const size_t cap = ZSTD_compressBound(f.n);
    uint8_t *z = malloc(cap);
    ZSTD_CCtx *c = ZSTD_createCCtx();
    ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, 3), ZSTD_CCtx_setParameter(c, ZSTD_c_nbWorkers, 8);
    const size_t zn = ZSTD_compress2(c, z, cap, f.b, f.n);
    ZSTD_freeCCtx(c);
    if (ZSTD_isError(zn) || spit(out, z, zn)) return 1;
    printf("diloco delta: %u tensors, |delta| / |global| %.3e, %.1f MB\n", cnt, sqrt(s2 / (n2 > 0 ? n2 : 1)), (double)zn / 1e6);
    return 0;
}
static int cmd_merge(int argc, char **argv)
{
    if (argc < 7) return fprintf(stderr, "usage: mega diloco merge GLOBAL MOM|- OUTG OUTMOM [--lr L] [--mu M] D.dz...\n"), 2;
    const char *gp = argv[3], *mp = argv[4], *og = argv[5], *om = argv[6];
    double lr = 0.7, mu = 0.9;
    dckpt g, m = {0};
    if (ck_read(gp, &g)) return 1;
    if (strcmp(mp, "-") && ck_read(mp, &m)) return 1;
    float **acc = calloc((size_t)g.nt, sizeof *acc);
    int nd = 0;
    for (int i = 7; i < argc; i++) {
        if (!strcmp(argv[i], "--lr") && i + 1 < argc) { lr = atof(argv[++i]); continue; }
        if (!strcmp(argv[i], "--mu") && i + 1 < argc) { mu = atof(argv[++i]); continue; }
        size_t n;
        uint8_t *zb = slurp(argv[i], &n);
        if (!zb) return 1;
        const unsigned long long rl = ZSTD_getFrameContentSize(zb, n);
        if (rl == ZSTD_CONTENTSIZE_ERROR || rl == ZSTD_CONTENTSIZE_UNKNOWN) return fprintf(stderr, "diloco merge: %s: not a delta\n", argv[i]), 1;
        uint8_t *b = malloc(rl ? rl : 1);
        if (ZSTD_isError(ZSTD_decompress(b, rl, zb, n)) || rl < 12 || memcmp(b, "MEGADZ1\0", 8)) return fprintf(stderr, "diloco merge: %s: not a delta\n", argv[i]), 1;
        free(zb);
        uint32_t cnt;
        size_t o = 12;
        memcpy(&cnt, b + 8, 4);
        for (uint32_t k = 0; k < cnt; k++) {
            uint32_t nl;
            int64_t tn;
            memcpy(&nl, b + o, 4), o += 4;
            char nm[512];
            snprintf(nm, sizeof nm, "%.*s", (int)nl, (const char *)b + o), o += nl;
            memcpy(&tn, b + o, 8), o += 8;
            int j = -1;
            for (int q = 0; q < g.nt; q++)
                if (!strcmp(g.t[q].name, nm)) { j = q; break; }
            if (j < 0 || g.t[j].n != tn || o + 2 * (size_t)tn > rl) return fprintf(stderr, "diloco merge: %s: %s not in the global weights\n", argv[i], nm), 1;
            if (!acc[j]) acc[j] = calloc((size_t)(tn ? tn : 1), sizeof(float));
            const uint16_t *h = (const uint16_t *)(b + o);
            for (int64_t e = 0; e < tn; e++) { uint16_t v; memcpy(&v, h + e, 2); acc[j][e] += fb(v); }
            o += 2 * (size_t)tn;
        }
        free(b), nd++;
    }
    if (!nd) return fprintf(stderr, "diloco merge: no deltas\n"), 1;
    /* the momentum file: one tensor per student parameter (its name), zeros when absent */
    dckpt nm2 = {.nt = 0, .t = calloc((size_t)g.nt + 1, sizeof(dten))};
    double s2 = 0, n2 = 0;
    for (int j = 0; j < g.nt; j++) {
        dten *t = &g.t[j];
        const int k = kind(t->name);
        if (!k || !acc[j]) continue;
        for (int64_t e = 0; e < t->n; e++) acc[j][e] /= (float)nd;
        if (k == 2) {
            for (int64_t e = 0; e < t->n; e++) t->v[e] -= acc[j][e];
            continue;
        }
        dten *mt = m.nt ? find(&m, t->name) : nullptr;
        dten *o2 = &nm2.t[nm2.nt++];
        *o2 = (dten){strdup(t->name), t->rank, {0}, t->n, calloc((size_t)(t->n ? t->n : 1), sizeof(float))};
        memcpy(o2->shape, t->shape, sizeof o2->shape);
        for (int64_t e = 0; e < t->n; e++) {
            const float a = acc[j][e], mm = (float)mu * (mt && same(mt, t) ? mt->v[e] : 0.0f) + a;
            o2->v[e] = mm;
            const float u = (float)lr * (a + (float)mu * mm);
            t->v[e] -= u, s2 += (double)u * u, n2 += (double)t->v[e] * t->v[e];
        }
    }
    if (ck_write(og, &g, nullptr) || ck_write(om, &nm2, nullptr)) return 1;
    printf("diloco merge: %d deltas, outer lr %g mu %g, |step| / |global| %.3e\n", nd, lr, mu, sqrt(s2 / (n2 > 0 ? n2 : 1)));
    return 0;
}
static int cmd_patch(const char *lp, const char *gp, const char *out)
{
    dckpt l, g;
    if (ck_read(lp, &l) || ck_read(gp, &g)) return 1;
    int n = 0;
    for (int i = 0; i < g.nt; i++) {
        if (!kind(g.t[i].name)) continue;
        dten *t = find(&l, g.t[i].name);
        if (!t || !same(t, &g.t[i])) return fprintf(stderr, "diloco patch: %s: missing or another shape in %s\n", g.t[i].name, lp), 1;
        memcpy(t->v, g.t[i].v, 4 * (size_t)t->n), n++;
    }
    if (ck_write(out, &l, nullptr)) return 1;
    printf("diloco patch: %d shared tensors from %s\n", n, gp);
    return 0;
}
static int cmd_init(const char *cp, const char *out)
{
    dckpt c;
    if (ck_read(cp, &c)) return 1;
    char *only = calloc((size_t)c.nt + 1, 1);
    int n = 0;
    for (int i = 0; i < c.nt; i++) n += only[i] = (char)(kind(c.t[i].name) != 0);
    c.nm = 0;   /* (no optimiser metadata: the global weights are not a worker's) */
    if (ck_write(out, &c, only)) return 1;
    printf("diloco init: %d shared tensors of %d\n", n, c.nt);
    return 0;
}
int cmd_diloco(int argc, char **argv)
{
    if (argc >= 6 && !strcmp(argv[2], "delta")) return cmd_delta(argv[3], argv[4], argv[5]);
    if (argc >= 3 && !strcmp(argv[2], "merge")) return cmd_merge(argc, argv);
    if (argc >= 6 && !strcmp(argv[2], "patch")) return cmd_patch(argv[3], argv[4], argv[5]);
    if (argc >= 5 && !strcmp(argv[2], "init")) return cmd_init(argv[3], argv[4]);
    fprintf(stderr, "usage: mega diloco delta GLOBAL LOCAL OUT.dz | merge GLOBAL MOM|- OUTG OUTMOM [--lr L] [--mu M] D.dz... | patch LOCAL GLOBAL OUT | init CKPT OUTG\n");
    return 2;
}
