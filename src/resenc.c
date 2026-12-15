/* The vesuvius ResEnc U-Net (villa NetworkFromConfig, nnU-Net's ResidualEncoderUNet) in nwc, its parameters named as in the
   PyTorch state dict so nt_load_pt fills them from a checkpoint. See resenc.h. */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "resenc.h"

/* ---- named parameters: made on first use, found by name after ---- */
static struct { nt p; char *name; } *REG;
static int NREG, CREG;
static int64_t NPAR;

static nt find(const char *name)
{
    for (int i = NREG - 1; i >= 0; i--)
        if (!strcmp(REG[i].name, name)) return REG[i].p;
    return nullptr;
}
static nt P(int rank, const int64_t *sh, double std, const char *fmt, ...)   /* std > 0: normal; < 0: constant -std; 0: zero */
{
    char nm[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(nm, sizeof nm, fmt, ap);
    va_end(ap);
    nt p = find(nm);
    if (p) {
        for (int i = 0; i < rank; i++)
            if (nt_dim(p, i) != sh[i]) { fprintf(stderr, "resenc: %s: shape changed\n", nm); exit(1); }
        return p;
    }
    p = nt_param(nm, rank, sh);
    if (std > 0) nt_init_normal(p, std, (uint64_t)NREG + 1);
    else if (std < 0) nt_init_uniform(p, -std, -std, 0);
    if (NREG == CREG) REG = realloc(REG, sizeof *REG * (size_t)(CREG = CREG ? 2 * CREG : 512));
    REG[NREG].p = p, REG[NREG].name = strdup(nm), NREG++;
    NPAR += nt_numel(p);
    return p;
}
int resenc_params(nt *p, const char **names)
{
    for (int i = 0; i < NREG; i++) {
        if (p) p[i] = REG[i].p;
        if (names) names[i] = REG[i].name;
    }
    return NREG;
}
int64_t resenc_count(void) { return NPAR; }
int resenc_ctprior(void)   /* MEGA_CTPRIOR set (not 0): the CT-prior branch's 4 parameters, which no torch checkpoint holds */
{
    static int ctp = -1;
    if (ctp < 0) { const char *e = getenv("MEGA_CTPRIOR"); ctp = e && strcmp(e, "0") ? 4 : 0; }
    return ctp;
}

/* ---- layers ---- */
static nt chanv(nt v, int rank)   /* [C] -> [1][C][1...] */
{
    int64_t s[NT_MAXDIM];
    for (int i = 0; i < rank; i++) s[i] = i == 1 ? nt_dim(v, 0) : 1;
    return nt_reshape(v, rank, s);
}
static nt lrelu(nt x) { return nt_max(x, nt_muls(x, 0.01)); }
static nt conv3(nt x, const char *pre, int64_t co, int k, int s, int bias)
{
    const int64_t ci = nt_dim(x, 1);
    nt w = P(5, (int64_t[]){co, ci, k, k, k}, sqrt(2.0 / (double)(ci * k * k * k)), "%s.weight", pre);
    nt y = nt_conv(x, w, (int[]){s, s, s}, (int[]){k / 2, k / 2, k / 2}, nullptr, 1);
    return bias ? nt_add(y, chanv(P(1, (int64_t[]){co}, 0, "%s.bias", pre), 5)) : y;
}
static nt inorm(nt x, const char *pre)   /* InstanceNorm3d(affine, eps 1e-5) */
{
    const int64_t c = nt_dim(x, 1);
    return nt_group_norm(x, (int)c, P(1, (int64_t[]){c}, -1, "%s.weight", pre), P(1, (int64_t[]){c}, 0, "%s.bias", pre), 1e-5);
}
static nt cnl(nt x, const char *pre, int64_t co, int k, int s, int bias, int act)   /* ConvDropoutNormReLU: pre.conv, pre.norm */
{
    char a[200], b[200];
    snprintf(a, sizeof a, "%s.conv", pre), snprintf(b, sizeof b, "%s.norm", pre);
    nt y = inorm(conv3(x, a, co, k, s, bias), b);
    return act ? lrelu(y) : y;
}
static nt block_d(nt x, const char *pre, int64_t co, int s)   /* BasicBlockD: skip = AvgPool (stride) + 1^3 conv + IN (channels) */
{
    char nm[200];
    snprintf(nm, sizeof nm, "%s.conv1", pre);
    nt o = cnl(x, nm, co, 3, s, 1, 1);
    snprintf(nm, sizeof nm, "%s.conv2", pre);
    o = cnl(o, nm, co, 3, 1, 1, 0);
    nt r = x;
    if (s != 1) r = nt_avg_pool(r, (int[]){s, s, s}, (int[]){s, s, s}, nullptr);
    if (nt_dim(x, 1) != co) {
        snprintf(nm, sizeof nm, "%s.skip.%d", pre, s != 1);
        r = cnl(r, nm, co, 1, 1, 0, 0);
    }
    return lrelu(nt_add(o, r));
}
static nt transp(nt x, const char *pre, int64_t co, int s)   /* ConvTranspose3d(kernel = stride = s): 1^3 conv to co s^3, shuffle */
{
    const int64_t ci = nt_dim(x, 1), s3 = (int64_t)s * s * s;
    nt w = P(5, (int64_t[]){ci, co, s, s, s}, sqrt(1.0 / (double)(co * s3)), "%s.weight", pre);
    nt w2 = nt_reshape(nt_permute(w, (int[]){1, 2, 3, 4, 0}), 5, (int64_t[]){co * s3, ci, 1, 1, 1});
    nt y = nt_conv(x, w2, nullptr, nullptr, nullptr, 1);
    if (s != 1) y = nt_pixel_shuffle(y, (int[]){s, s, s});
    return nt_add(y, chanv(P(1, (int64_t[]){co}, 0, "%s.bias", pre), 5));
}

const resenc_cfg RESENC_DINO_GUIDED = {
    .ns = 7,
    .feat = {32, 64, 128, 256, 320, 320, 320},
    .blocks = {1, 3, 4, 6, 6, 6, 6},
    .stride = {1, 2, 2, 2, 2, 2, 2},
    .dconv = 1,
    .nheads = 1,
    .head = {"ink"},
    .hout = {1},
};

nt resenc_forward(const resenc_cfg *c, nt x, nt *heads)
{
    char nm[200];
    nt y = cnl(x, "shared_encoder.stem.convs.0", c->feat[0], 3, 1, 1, 1);
    nt sk[RESENC_MAXS];
    for (int s = 0; s < c->ns; s++) {
        for (int b = 0; b < c->blocks[s]; b++) {
            snprintf(nm, sizeof nm, "shared_encoder.stages.%d.blocks.%d", s, b);
            y = block_d(y, nm, c->feat[s], b ? 1 : c->stride[s]);
        }
        sk[s] = y;
    }
    nt lr = sk[c->ns - 1];
    for (int s = 0; s < c->ns - 1; s++) {
        const int lo = c->ns - 1 - s;   /* the level below */
        snprintf(nm, sizeof nm, "shared_decoder.transpconvs.%d", s);
        nt u = nt_concat(2, (nt[]){transp(lr, nm, c->feat[lo - 1], c->stride[lo]), sk[lo - 1]}, 1);
        for (int k = 0; k < c->dconv; k++) {
            snprintf(nm, sizeof nm, "shared_decoder.stages.%d.convs.%d", s, k);
            u = cnl(u, nm, c->feat[lo - 1], 3, 1, 1, 1);
        }
        lr = u;
    }
    for (int h = 0; h < c->nheads; h++) {
        snprintf(nm, sizeof nm, "task_heads.%s", c->head[h]);
        heads[h] = conv3(lr, nm, c->hout[h], 1, 1, 1);
    }
    if (resenc_ctprior() && c->nheads) {   /* MEGA_CTPRIOR=1 (M4's CT-prior arm): the input and its 9^3 / 25^3 box means (separable, zero-padded) through
                                 a per-voxel 3 -> 8 -> 1 MLP, added to the first head's logits; the last layer starts at zero (the net's
                                 output unchanged at step 0): a direct path for coarse density, which the net's texture features miss */
        static float box[25];   /* (box means as fixed separable convs: nt_avg_pool's 25-tap chains fused into one kernel past mcc's parameter limit) */
        for (int i = 0; i < 25; i++) box[i] = 1.0f / 25;
        static float box9[9];
        for (int i = 0; i < 9; i++) box9[i] = 1.0f / 9;
        nt f[3] = {x, x, x};
        for (int q = 1; q < 3; q++) {
            const int k = q == 1 ? 9 : 25;
            for (int a = 0; a < 3; a++) {
                int64_t ws[5] = {1, 1, 1, 1, 1};
                int pp[3] = {0, 0, 0};
                ws[2 + a] = k, pp[a] = k / 2;
                f[q] = nt_conv(f[q], nt_input(NT_F32, 5, ws, k == 9 ? box9 : box), nullptr, pp, nullptr, 1);
            }
        }
        nt z = nt_concat(3, f, 1);
        nt w1 = P(5, (int64_t[]){8, 3, 1, 1, 1}, sqrt(2.0 / 3), "task_heads.ctprior.0.weight");
        z = lrelu(nt_add(nt_conv(z, w1, nullptr, nullptr, nullptr, 1), chanv(P(1, (int64_t[]){8}, 0, "task_heads.ctprior.0.bias"), 5)));
        nt w2 = P(5, (int64_t[]){1, 8, 1, 1, 1}, 0, "task_heads.ctprior.1.weight");
        heads[0] = nt_add(heads[0], nt_add(nt_conv(z, w2, nullptr, nullptr, nullptr, 1), chanv(P(1, (int64_t[]){1}, 0, "task_heads.ctprior.1.bias"), 5)));
    }
    return lr;
}

/* the value of rank k (0-based) of the values a 256-bin histogram counts */
static int hrank(const int64_t *cnt, int64_t k)
{
    int64_t acc = 0;
    for (int b = 0; b < 256; b++)
        if ((acc += cnt[b]) > k) return b;
    return 255;
}
/* numpy's linear percentile (index pct / 100 (n - 1), interpolated between its two ranks) */
static double hpct(const int64_t *cnt, int64_t n, double pct)
{
    const double v = pct / 100.0 * (double)(n - 1);
    const int64_t lo = (int64_t)floor(v);
    const int a = hrank(cnt, lo), b = lo + 1 < n ? hrank(cnt, lo + 1) : a;
    return a + (v - (double)lo) * (b - a);
}
void resenc_norm_pct(const uint8_t *src, int64_t n, float *dst, double lower, double upper)
{
    int64_t cnt[256] = {0};
    for (int64_t i = 0; i < n; i++) cnt[src[i]]++;
    const double lo = hpct(cnt, n, lower), hi = hpct(cnt, n, upper), s = hi - lo;
    if (!(s >= 1e-6)) {
        memset(dst, 0, sizeof *dst * (size_t)n);
        return;
    }
    for (int64_t i = 0; i < n; i++) {
        const double v = src[i] < lo ? lo : src[i] > hi ? hi : src[i];
        dst[i] = (float)((v - lo) / s);
    }
}
