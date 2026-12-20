/* mega2's network: nwc's nt_mega2 with mega-owned, named parameters. See unet2.h. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "unet2.h"

static struct { nt p; char *name; } *REG;
static int NREG, CREG;
static int64_t NPAR;

static nt u2par1(const char *name, int rank, const int64_t *sh, int init, double a);
int unet2_umb(void)
{
    static int v = -1;
    if (v < 0) v = getenv("MEGA2_UMB") && atoi(getenv("MEGA2_UMB"));
    return v;
}
static nt u2par(void *ctx, const char *name, int rank, const int64_t *sh, int init, double a)
{
    (void)ctx;
    if (unet2_umb() && rank == 5 && sh[1] == 4) {   /* (the first conv under MEGA2_UMB: its CT weight + the umbilicus channels' own) */
        int64_t s1[5] = {sh[0], 1, sh[2], sh[3], sh[4]}, s3[5] = {sh[0], 3, sh[2], sh[3], sh[4]};
        char nu[256];
        snprintf(nu, sizeof nu, "umb.%s", name);
        nt w1 = u2par1(name, 5, s1, init, a), w3 = u2par1(nu, 5, s3, NT_M2_ZERO, 0);
        return nt_concat(2, (nt[]){w1, w3}, 1);
    }
    return u2par1(name, rank, sh, init, a);
}
static nt u2par1(const char *name, int rank, const int64_t *sh, int init, double a)
{
    char nm[256];
    snprintf(nm, sizeof nm, "m2.%s", name);
    for (int i = NREG - 1; i >= 0; i--)
        if (!strcmp(REG[i].name, nm)) {
            for (int k = 0; k < rank; k++)
                if (nt_dim(REG[i].p, k) != sh[k]) { fprintf(stderr, "unet2: %s: shape changed\n", nm); exit(1); }
            return REG[i].p;
        }
    nt p = nt_param(nm, rank, sh);
    const uint64_t seed = (uint64_t)NREG + 1;
    if (init == NT_M2_ONE) nt_init_uniform(p, 1, 1, 0);
    else if (init == NT_M2_HE) nt_init_he(p, (int64_t)a, seed);
    else if (init == NT_M2_NORMAL) nt_init_normal(p, a, seed);
    if (NREG == CREG) REG = realloc(REG, sizeof *REG * (size_t)(CREG = CREG ? 2 * CREG : 256));
    REG[NREG].p = p, REG[NREG].name = strdup(nm), NREG++;
    NPAR += nt_numel(p);
    return p;
}
/* mega2's training precision (12-18): q3 (fp8 convs, bf16 stores and master, 8-bit AdamW) with fp4 storage only (mx4 activations
   stored, fp8 compute: NWC_MXF4=0, weight grads fp8); MEGA2_PREC=off: none of it; any of the variables set wins. Also (any precision)
   NWC_WGQ_ZCAP=1G. */
void unet2_prec_defaults(void)
{
    setenv("NWC_WGQ_ZCAP", "1G", 0);   /* (the weight-gradient workspace split along z past 1 GB: ~0.7 GB less at P512, no step time; VRAM agent 12-18) */
    const char *e = getenv("MEGA2_PREC");
    if (e && !strcmp(e, "off")) return;
    static const char *kv[][2] = {{"NWC_STORE_BF16", "100"}, {"NWC_MASTER_BF16", "1"}, {"NWC_ADAMW8", "1"}, {"NWC_CONV_FP8", "1"},
                                  {"NWC_ACT", "mx4"}, {"NWC_MXF4", "0"}, {"NWC_WG_FMT", "fp8"}};
    for (size_t i = 0; i < sizeof kv / sizeof *kv; i++) setenv(kv[i][0], kv[i][1], 0);
    /* (q3's site table: data/prec-ft-88888.set beside build/mega; a graph it has no line for gets nwc's rules) */
    char ex[1024], ps[1100];
    const ssize_t n = readlink("/proc/self/exe", ex, sizeof ex - 1);
    if (n > 0 && !getenv("NWC_PREC_SET")) {
        ex[n] = 0;
        char *sl = strrchr(ex, '/');
        if (sl) *sl = 0;
        snprintf(ps, sizeof ps, "%s/../data/prec-ft-88888.set", ex);
        if (!access(ps, R_OK)) setenv("NWC_PREC_SET", ps, 0);
    }
    printf("mega2 precision: q3 + fp4 store-only (MEGA2_PREC=off: none)\n");
}
const nt_mega2_cfg *unet2_cfg(void)
{
    static nt_mega2_cfg c;
    static int init;
    if (!init) {
        init = 1;
        /* mega2's net (user 12-18: "just do the 32 width regardless"): full resolution at width 32, the learned per-channel scale
           (a385's job 908: better in every precision); MEGA2_WIDTHS / MEGA2_CSCALE set override */
        setenv("MEGA2_WIDTHS", "32,32,64,96,128,384", 0), setenv("MEGA2_CSCALE", "1", 0);
        /* (slab 64 throughout - S1, ft2, infer2, val, P512 and P1024 alike: main 12-18; level 0's GroupNorms slab-local, so the slab is
           part of the network: checkpoints carry it, m2.meta.slab; MEGA2_SLAB=0: whole windows) */
        setenv("MEGA2_SLAB", "64", 0);
        nt_mega2_defaults(&c);
        const char *e = getenv("MEGA2_BLOCKS");
        if (e) c.blocks = atoi(e);
        c.out = U2_NOUT;
    }
    return &c;
}
nt unet2_forward(nt x, nt_mega2_out *o) { return nt_mega2_forward(unet2_cfg(), x, o, u2par, nullptr); }
nt unet2_param(const char *name, int rank, const int64_t *sh, int init, double a) { return u2par1(name, rank, sh, init, a); }
int unet2_params(nt *p, const char **names)
{
    for (int i = 0; i < NREG; i++) {
        if (p) p[i] = REG[i].p;
        if (names) names[i] = REG[i].name;
    }
    return NREG;
}
int64_t unet2_count(void) { return NPAR; }
static nt META, METAN;
static int NORM_LOADED = -1, NORM_SET;
void unet2_meta_pre(void)
{
    if (!META) META = nt_state("m2.meta.slab", 1, (int64_t[]){1});
    if (!METAN) METAN = nt_state("m2.meta.norm", 1, (int64_t[]){1});
    const float v = -1;
    nt_param_set(META, &v), nt_param_set(METAN, &v);
}
int unet2_meta_norm(void) { return NORM_LOADED; }
void unet2_set_norm(int mode) { NORM_SET = mode; }
int unet2_meta_post(const char *what, int train)
{
    if (!META) unet2_meta_pre();
    float v, vn;
    nt_param_get(META, &v), nt_param_get(METAN, &vn);
    NORM_LOADED = vn < 0 ? -1 : (int)vn;
    const int s = unet2_cfg()->slab, any = getenv("MEGA2_SLAB_ANY") && strcmp(getenv("MEGA2_SLAB_ANY"), "0");
    if (v < 0) fprintf(stderr, "%s: untagged checkpoint (no m2.meta.slab): its training slab unknown; this run's MEGA2_SLAB %d\n", what, s);
    else if ((int)v != s) {
        fprintf(stderr, "%s: trained at MEGA2_SLAB=%d, this run %d: slab-local GroupNorms make that another network%s\n", what, (int)v, s,
                any ? " (MEGA2_SLAB_ANY: going on)" : "; refused (set MEGA2_SLAB to match, or MEGA2_SLAB_ANY=1)");
        if (!any) return -1;
    }
    if (train) unet2_meta_tag();
    return 0;
}
void unet2_meta_tag(void)
{
    if (!META) META = nt_state("m2.meta.slab", 1, (int64_t[]){1});
    if (!METAN) METAN = nt_state("m2.meta.norm", 1, (int64_t[]){1});
    const float w = (float)unet2_cfg()->slab, wn = (float)NORM_SET;
    nt_param_set(META, &w), nt_param_set(METAN, &wn);
}
void unet2_norm(const uint8_t *u, int64_t n, float *dst)
{
    double s = 0, q = 0, sa = 0, qa = 0;
    int64_t k = 0;
    for (int64_t i = 0; i < n; i++) {
        const double v = u[i];
        sa += v, qa += v * v;
        if (u[i]) s += v, q += v * v, k++;
    }
    const int fg = k > 1000;
    const double nn = fg ? (double)k : (double)n, mu = (fg ? s : sa) / nn, sd = fmax(sqrt(fmax((fg ? q : qa) / nn - mu * mu, 0)), 1e-6);
    for (int64_t i = 0; i < n; i++) dst[i] = (float)((u[i] - mu) / sd);
}

/* ---- the umbilicus channels (unet2.h) ---- */
int umb_load(const char *zarr, umb_line *u)
{
    *u = (umb_line){0};
    char p[2100];
    snprintf(p, sizeof p, "%s.umb.txt", zarr);
    FILE *f = fopen(p, "r");
    if (!f) return 0;
    double z, y, x;
    int cap = 0;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || sscanf(line, "%lf %lf %lf", &z, &y, &x) != 3) continue;
        if (u->n == cap) {
            cap = cap ? 2 * cap : 64;
            u->z = realloc(u->z, sizeof *u->z * (size_t)cap), u->y = realloc(u->y, sizeof *u->y * (size_t)cap), u->x = realloc(u->x, sizeof *u->x * (size_t)cap);
        }
        if (u->n && z <= u->z[u->n - 1]) continue;   /* (sorted by z: a repeat or a step back dropped) */
        u->z[u->n] = z, u->y[u->n] = y, u->x[u->n] = x, u->n++;
    }
    fclose(f);
    if (u->n < 2) u->n = 0;
    return 0;
}
void umb_vec(const umb_line *u, double cz, double cy, double cx, float v[3])
{
    v[0] = v[1] = v[2] = 0;
    if (!u || u->n < 2) return;
    int i = 0;   /* (the segment around cz; past either end, the end segment extended) */
    while (i < u->n - 2 && u->z[i + 1] < cz) i++;
    const double t = (cz - u->z[i]) / (u->z[i + 1] - u->z[i]);
    const double uy = u->y[i] + t * (u->y[i + 1] - u->y[i]), ux = u->x[i] + t * (u->x[i + 1] - u->x[i]);
    const double dy = uy - cy, dx = ux - cx, r = sqrt(dy * dy + dx * dx);
    if (r < 1) return;   /* (on the axis: no direction) */
    v[1] = (float)(dy / r), v[2] = (float)(dx / r);
}
void umb_flip(float v[3], unsigned code)
{
    float t;
    if (code & 8) t = v[1], v[1] = v[2], v[2] = t;
    if (code & 16) t = v[0], v[0] = v[1], v[1] = t;
    for (int a = 0; a < 3; a++)
        if (code & (1u << a)) v[a] = -v[a];
}
nt umb_input(const float v[3], int64_t P, nt x)
{
    nt u = nt_expand(nt_input(NT_F32, 5, (int64_t[]){1, 3, 1, 1, 1}, v), 5, (int64_t[]){1, 3, P, P, P});
    return nt_concat(2, (nt[]){x, u}, 1);
}
