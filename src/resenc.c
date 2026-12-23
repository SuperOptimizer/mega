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
static char WPFX[16];   /* (a name prefix for every parameter made: \"dv.\" while dinovol_tokens builds its copy of the backbone) */
static nt P(int rank, const int64_t *sh, double std, const char *fmt, ...)   /* std > 0: normal; < 0: constant -std; 0: zero */
{
    char nm[256];
    const int lp = snprintf(nm, sizeof nm, "%s", WPFX);
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(nm + lp, sizeof nm - (size_t)lp, fmt, ap);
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
static nt conv3v(nt x, const char *pre, int64_t co, int k, const int *s, int bias)   /* s: the stride per axis (z y x) */
{
    const int64_t ci = nt_dim(x, 1);
    nt w = P(5, (int64_t[]){co, ci, k, k, k}, sqrt(2.0 / (double)(ci * k * k * k)), "%s.weight", pre);
    nt y = nt_conv(x, w, s, (int[]){k / 2, k / 2, k / 2}, nullptr, 1);
    return bias ? nt_add(y, chanv(P(1, (int64_t[]){co}, 0, "%s.bias", pre), 5)) : y;
}
static nt conv3(nt x, const char *pre, int64_t co, int k, int s, int bias) { return conv3v(x, pre, co, k, (int[]){s, s, s}, bias); }
static nt inorm(nt x, const char *pre)   /* InstanceNorm3d(affine, eps 1e-5) */
{
    const int64_t c = nt_dim(x, 1);
    return nt_group_norm(x, (int)c, P(1, (int64_t[]){c}, -1, "%s.weight", pre), P(1, (int64_t[]){c}, 0, "%s.bias", pre), 1e-5);
}
static nt cnlv(nt x, const char *pre, int64_t co, int k, const int *s, int bias, int act)   /* ConvDropoutNormReLU: pre.conv, pre.norm */
{
    char a[200], b[200];
    snprintf(a, sizeof a, "%s.conv", pre), snprintf(b, sizeof b, "%s.norm", pre);
    nt y = inorm(conv3v(x, a, co, k, s, bias), b);
    return act ? lrelu(y) : y;
}
static nt cnl(nt x, const char *pre, int64_t co, int k, int s, int bias, int act) { return cnlv(x, pre, co, k, (int[]){s, s, s}, bias, act); }
static nt block_dv(nt x, const char *pre, int64_t co, const int *s)   /* BasicBlockD: skip = AvgPool (stride) + 1^3 conv + IN (channels) */
{
    char nm[200];
    const int st = s[0] != 1 || s[1] != 1 || s[2] != 1;
    snprintf(nm, sizeof nm, "%s.conv1", pre);
    nt o = cnlv(x, nm, co, 3, s, 1, 1);
    snprintf(nm, sizeof nm, "%s.conv2", pre);
    o = cnl(o, nm, co, 3, 1, 1, 0);
    nt r = x;
    if (st) r = nt_avg_pool(r, s, s, nullptr);
    if (nt_dim(x, 1) != co) {
        snprintf(nm, sizeof nm, "%s.skip.%d", pre, st);
        r = cnl(r, nm, co, 1, 1, 0, 0);
    }
    return lrelu(nt_add(o, r));
}
static nt transpv(nt x, const char *pre, int64_t co, const int *s)   /* ConvTranspose3d(kernel = stride = s): 1^3 conv to co s^3, shuffle */
{
    const int64_t ci = nt_dim(x, 1), s3 = (int64_t)s[0] * s[1] * s[2];
    nt w = P(5, (int64_t[]){ci, co, s[0], s[1], s[2]}, sqrt(1.0 / (double)(co * s3)), "%s.weight", pre);
    const char *cm = getenv("MEGA_UPCM");   /* (inference: mega.c infer_prec) */
    if (s3 != 1 && cm && !strcmp(cm, "1")) {   /* (the same values, channels in voxel order: nwc then reads a voxel's co as one run) */
        const int64_t *d = (int64_t[]){nt_dim(x, 0), co, nt_dim(x, 2), nt_dim(x, 3), nt_dim(x, 4)};
        nt w3 = nt_reshape(nt_permute(w, (int[]){2, 3, 4, 1, 0}), 5, (int64_t[]){s3 * co, ci, 1, 1, 1});
        nt u = nt_reshape(nt_conv(x, w3, nullptr, nullptr, nullptr, 1), 8, (int64_t[]){d[0], s[0], s[1], s[2], co, d[2], d[3], d[4]});
        u = nt_reshape(nt_permute(u, (int[]){0, 4, 5, 1, 6, 2, 7, 3}), 5, (int64_t[]){d[0], co, s[0] * d[2], s[1] * d[3], s[2] * d[4]});
        return nt_add(u, chanv(P(1, (int64_t[]){co}, 0, "%s.bias", pre), 5));
    }
    nt w2 = nt_reshape(nt_permute(w, (int[]){1, 2, 3, 4, 0}), 5, (int64_t[]){co * s3, ci, 1, 1, 1});
    nt y = nt_conv(x, w2, nullptr, nullptr, nullptr, 1);
    if (s3 != 1) y = nt_pixel_shuffle(y, s);
    return nt_add(y, chanv(P(1, (int64_t[]){co}, 0, "%s.bias", pre), 5));
}

/* qual's AFV fibre model V2 (HF Qualzz20/afv_fiber_9um_v2, Apache-2.0): nnU-Net's ResidualEncoderUNet, the last stage stride
   (2, 2, 1); its checkpoint's network_weights as encoder.* / decoder.*, auxiliary_weights centre / affinity / direction; heads
   seg (background, vertical, horizontal, intersection logits; decoder.seg_layers.5), centre 1, affinity 6, direction 3 (x y z) */
const resenc_cfg RESENC_AFV = {
    .ns = 7,
    .feat = {32, 64, 128, 256, 320, 320, 320},
    .blocks = {1, 3, 4, 6, 6, 6, 6},
    .stride = {1, 2, 2, 2, 2, 2, 2},
    .s3 = {{1, 1, 1}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {2, 2, 1}},
    .dconv = 1,
    .nheads = 4,
    .head = {"decoder.seg_layers.5", "centre", "affinity", "direction"},
    .hout = {4, 1, 6, 3},
    .enc = "encoder",
    .dec = "decoder",
    .headabs = 1,
};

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

static nt wsm_forward(nt x, nt *heads);
nt resenc_forward(const resenc_cfg *c, nt x, nt *heads)
{
    if (c != &RESENC_AFV && mega_wsm()) return wsm_forward(x, heads);
    char nm[200];
    const char *enc = c->enc ? c->enc : "shared_encoder", *dec = c->dec ? c->dec : "shared_decoder";
    int st[RESENC_MAXS][3];
    for (int s = 0; s < c->ns; s++)
        for (int a = 0; a < 3; a++) st[s][a] = c->s3[s][0] ? c->s3[s][a] : c->stride[s];
    snprintf(nm, sizeof nm, "%s.stem.convs.0", enc);
    nt y = cnl(x, nm, c->feat[0], 3, 1, 1, 1);
    nt sk[RESENC_MAXS];
    for (int s = 0; s < c->ns; s++) {
        for (int b = 0; b < c->blocks[s]; b++) {
            snprintf(nm, sizeof nm, "%s.stages.%d.blocks.%d", enc, s, b);
            y = block_dv(y, nm, c->feat[s], b ? (int[]){1, 1, 1} : st[s]);
        }
        sk[s] = y;
    }
    nt lr = sk[c->ns - 1];
    for (int s = 0; s < c->ns - 1; s++) {
        const int lo = c->ns - 1 - s;   /* the level below */
        snprintf(nm, sizeof nm, "%s.transpconvs.%d", dec, s);
        nt u = nt_concat(2, (nt[]){transpv(lr, nm, c->feat[lo - 1], st[lo]), sk[lo - 1]}, 1);
        for (int k = 0; k < c->dconv; k++) {
            snprintf(nm, sizeof nm, "%s.stages.%d.convs.%d", dec, s, k);
            u = cnl(u, nm, c->feat[lo - 1], 3, 1, 1, 1);
        }
        lr = u;
    }
    for (int h = 0; h < c->nheads; h++) {
        if (c->headabs) snprintf(nm, sizeof nm, "%s", c->head[h]);
        else snprintf(nm, sizeof nm, "task_heads.%s", c->head[h]);
        heads[h] = conv3(lr, nm, c->hout[h], 1, 1, 1);
    }
    if (resenc_ctprior() && c->nheads && c != &RESENC_AFV) {   /* MEGA_CTPRIOR=S (M4's CT-prior arm; S scales its output, 1 plain): the input and its 9^3 / 25^3 box means (separable, zero-padded) through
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
        const double sc = atof(getenv("MEGA_CTPRIOR"));   /* (the value scales the branch's output: under Adam, its effective LR) */
        nt br = nt_add(nt_conv(z, w2, nullptr, nullptr, nullptr, 1), chanv(P(1, (int64_t[]){1}, 0, "task_heads.ctprior.1.bias"), 5));
        heads[0] = nt_add(heads[0], sc == 1 ? br : nt_muls(br, sc));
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

/* ---- the winding surface model v2 as mega's ink net (MEGA_BASE=wsm2) ----
   scrollprize/winding_surface_model_v2 (ScrollPrize/villa 78180bea4, vesuvius/src/vesuvius/neural_tracing/winding_models/
   atlas_surface/model.py AtlasV9Model): its dinovol backbone (atlas_winding/atlas_mini_h.py BACKBONE: the 'deeper' conv stem 32,
   stages 32 64 128 256 at strides 1 2 2 2, depths 1 2 2 1, zero padding, channel LN; 1^3 to 480; CLS + 4 registers; 10 EVA blocks
   of 10 heads x 48 with qk_norm (RMSNorm, eps 1e-6) and Compass RoPE (as mix_frequencies: tools/wsmextract.py), layer scale,
   SwiGLU 3456; final LN) and its CleanTrilinearDecoder (tokens -> 256 at 24^3, 2 Blocks; trilinear x2 up (align_corners false)
   after 1^3 projections, concat with 1^3-projected stage skips, Blocks of GroupNorm(8) + SiLU at 48^3 (128), 96^3 (64), 192^3 (32,
   the skip being stage 0 with the standardised CT)), then a new 1^3 ink head on the 192^3 features (heads.ink). Its input is
   standardise(): (v - mean) / max(std, 1) per crop on the u8 scale (wsm_norm). Names as the checkpoint's: backbone.*, decoder.*,
   heads.ink.*; tools/wsmextract.py's file holds the first two under "teacher" and "decoder". */
static int BASE = -1;   /* 0 dg, 1 wsm2 (the full WSM net), 2 wsmb (WSM backbone + mega's arm B decoder: the default for a WSM file) */
static int base_of(const char *b) { return !strcmp(b, "wsm2") ? 1 : !strcmp(b, "wsmb") ? 2 : 0; }
void mega_set_base(const char *ckpt)
{
    const char *e = getenv("MEGA_BASE");
    if (e && *e) { BASE = base_of(e); return; }
    BASE = 0;
    if (!ckpt) return;
    char d[1024], b[32] = "";
    snprintf(d, sizeof d, "%s", ckpt);
    char *sl = strrchr(d, '/');
    snprintf(sl ? sl + 1 : d, sizeof d - (size_t)(sl ? sl + 1 - d : 0), "base.txt");
    FILE *f = fopen(d, "r");
    if (f) {
        char nm[32] = "";
        if (fscanf(f, "%31s %31s", b, nm) >= 1) BASE = base_of(b);
        if (!strcmp(nm, "mad")) setenv("MEGA_NORM", "mad", 0);   /* (base.txt's second word: the input normalisation it trained with) */
        fclose(f);
        return;
    }
    BASE = strstr(ckpt, "wsm") ? 2 : 0;
}
const char *mega_base_name(void) { return (const char *[]){"dg", "wsm2", "wsmb"}[mega_wsm()]; }
int mega_wsm(void)
{
    if (BASE < 0) mega_set_base(nullptr);
    return BASE;
}
void wsm_norm(const uint8_t *u, int64_t n, float *dst)
{
    double s1 = 0, s2 = 0;
    for (int64_t i = 0; i < n; i++) s1 += u[i], s2 += (double)u[i] * u[i];
    const double mu = s1 / (double)n, var = n > 1 ? (s2 - (double)n * mu * mu) / (double)(n - 1) : 0, sd = sqrt(var > 0 ? var : 0);
    const double is = 1 / (sd > 1 ? sd : 1);
    for (int64_t i = 0; i < n; i++) dst[i] = (float)((u[i] - mu) * is);
}
void mad_norm(const uint8_t *u, int64_t n, float *dst)   /* MEGA_NORM=mad: ink_9um's robust_mad (and DinoVol's robust normalisation) */
{
    int64_t c[256] = {0};
    for (int64_t i = 0; i < n; i++) c[u[i]]++;
    int p1 = 0, p99 = 255, med = 0;
    int64_t a = 0;
    for (int v = 0; v < 256; v++) {
        if (a <= n / 100 && a + c[v] > n / 100) p1 = v;
        if (a <= n / 2 && a + c[v] > n / 2) med = v;
        if (a <= n - n / 100 - 1 && a + c[v] > n - n / 100 - 1) p99 = v;
        a += c[v];
    }
    int64_t d[256] = {0};
    for (int v = 0; v < 256; v++) d[abs(v - med)] += c[v];
    int mad = 0;
    a = 0;
    for (int v = 0; v < 256; v++) {
        if (a <= n / 2 && a + d[v] > n / 2) { mad = v; break; }
        a += d[v];
    }
    const double is = 1 / fmax(1.4826 * mad, 1);
    for (int64_t i = 0; i < n; i++) {
        const int v = u[i] < p1 ? p1 : u[i] > p99 ? p99 : u[i];
        dst[i] = (float)((v - med) * is);
    }
}
void net_norm(const uint8_t *u, int64_t n, float *dst)
{
    static int mad = -1;
    if (mad < 0) { const char *e = getenv("MEGA_NORM"); mad = e && !strcmp(e, "mad"); }
    if (mad) { mad_norm(u, n, dst); return; }
    if (mega_wsm()) wsm_norm(u, n, dst);
    else resenc_norm_pct(u, n, dst, 1.0, 99.0);
}
/* net_norm as an affine of a clamp, from the crop's histogram (cnt[256], n voxels): x = (clamp(u, p[0], p[1]) - p[2]) p[3] (mega2's
   augmentations normalise on the GPU) */
void net_norm_hist(const int64_t cnt[256], int64_t n, double p[4])
{
    static int mad = -1;
    if (mad < 0) { const char *e = getenv("MEGA_NORM"); mad = e && !strcmp(e, "mad"); }
    if (mad) {
        int p1 = 0, p99 = 255, med = 0;
        int64_t a = 0;
        for (int v = 0; v < 256; v++) {
            if (a <= n / 100 && a + cnt[v] > n / 100) p1 = v;
            if (a <= n / 2 && a + cnt[v] > n / 2) med = v;
            if (a <= n - n / 100 - 1 && a + cnt[v] > n - n / 100 - 1) p99 = v;
            a += cnt[v];
        }
        int64_t d[256] = {0};
        for (int v = 0; v < 256; v++) d[abs(v - med)] += cnt[v];
        int md = 0;
        a = 0;
        for (int v = 0; v < 256; v++) {
            if (a <= n / 2 && a + d[v] > n / 2) { md = v; break; }
            a += d[v];
        }
        p[0] = p1, p[1] = p99, p[2] = med, p[3] = 1 / fmax(1.4826 * md, 1);
    } else if (mega_wsm()) {
        double s1 = 0, s2 = 0;
        for (int v = 0; v < 256; v++) s1 += (double)cnt[v] * v, s2 += (double)cnt[v] * v * v;
        const double mu = s1 / (double)n, var = n > 1 ? (s2 - (double)n * mu * mu) / (double)(n - 1) : 0, sd = sqrt(var > 0 ? var : 0);
        p[0] = 0, p[1] = 255, p[2] = mu, p[3] = 1 / (sd > 1 ? sd : 1);
    } else {
        const double lo = hpct(cnt, n, 1.0), hi = hpct(cnt, n, 99.0), s = hi - lo;
        p[0] = lo, p[1] = hi, p[2] = lo, p[3] = s >= 1e-6 ? 1 / s : 0;
    }
}
int wsm_group(int i)   /* 1 backbone.*, 2 decoder.* (WSM's pretrained decoder), 0 the rest (new) */
{
    if (i < 0 || i >= NREG) return 0;
    return !strncmp(REG[i].name, "backbone.", 9) ? 1 : !strncmp(REG[i].name, "decoder.", 8) ? 2 : 0;
}
int wsm_load_torch(const char *ckpt)   /* tools/wsmextract.py's file: everything but heads.ink; 0, or -1 */
{
    const int a = nt_load_pt(ckpt, "teacher", nullptr), b = nt_load_pt(ckpt, "decoder", nullptr);
    int want = 0;
    for (int i = 0; i < NREG; i++) want += wsm_group(i) > 0 || (!strncmp(REG[i].name, "heads.", 6) && strncmp(REG[i].name, "heads.ink", 9));   /* WSM's own heads */
    if (a < 0 || b < 0 || a + b != want) return fprintf(stderr, "mega: %s: %d + %d tensors loaded, the net has %d to load\n", ckpt, a, b, want), -1;
    return 0;
}
static char *wj(const char *a, const char *b)
{
    static char buf[16][256];
    static int i;
    char *o = buf[i++ & 15];
    snprintf(o, 256, "%s%s", a, b);
    return o;
}
static nt wsl(nt x, int axis, int64_t lo, int64_t hi)
{
    int64_t a[NT_MAXDIM] = {0}, b[NT_MAXDIM];
    const int r = nt_rank(x);
    if (axis < 0) axis += r;
    for (int i = 0; i < r; i++) b[i] = nt_dim(x, i);
    a[axis] = lo, b[axis] = hi;
    return nt_slice(x, a, b);
}
static nt wch(nt v, int rank) { return chanv(v, rank); }
static nt wconv(nt x, const char *pre, int64_t co, int k, int stride, int bias)   /* zero padding */
{
    const int64_t ci = nt_dim(x, 1);
    nt w = P(5, (int64_t[]){co, ci, k, k, k}, sqrt(2.0 / (double)(ci * k * k * k)), "%s.weight", pre);
    nt y = nt_conv(x, w, (int[]){stride, stride, stride}, (int[]){k / 2, k / 2, k / 2}, nullptr, 1);
    return bias ? nt_add(y, wch(P(1, (int64_t[]){co}, 0, "%s.bias", pre), 5)) : y;
}
static nt wcln(nt x, const char *pre)   /* LayerNormNd over channels, eps 1e-5 */
{
    nt c = nt_sub(x, nt_mean(x, 2, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), 2, 1), 1e-5)));
    const int64_t C = nt_dim(x, 1);
    return nt_add(nt_mul(y, wch(P(1, (int64_t[]){C}, -1, "%s.weight", pre), 5)), wch(P(1, (int64_t[]){C}, 0, "%s.bias", pre), 5));
}
static nt wconv_norm(nt x, const char *pre, int64_t co, int k, int stride, int bias, int relu)
{
    nt y = wcln(wconv(x, wj(pre, ".conv"), co, k, stride, bias), wj(pre, ".norm"));
    return relu ? nt_relu(y) : y;
}
static nt wbasic(nt x, const char *pre, int64_t co, int stride)   /* BasicBlockD */
{
    nt r = x;
    if (stride > 1) r = nt_avg_pool(r, (int[]){2, 2, 2}, nullptr, nullptr);
    if (nt_dim(x, 1) != co) r = wconv_norm(r, wj(pre, stride > 1 ? ".skip.1" : ".skip.0"), co, 1, 1, 0, 0);
    nt y = wconv_norm(wconv_norm(x, wj(pre, ".conv1"), co, 3, stride, 0, 1), wj(pre, ".conv2"), co, 3, 1, 0, 0);
    return nt_relu(nt_add(y, r));
}
enum { W_EMB = 480, W_NH = 10, W_HD = 48, W_MLP = 3456, W_DEPTH = 10, W_NPRE = 5 };
static nt wlin(nt x, const char *pre, int64_t out, int bias)
{
    const int64_t in = nt_dim(x, -1);
    nt w = P(2, (int64_t[]){out, in}, 1 / sqrt((double)in), "%s.weight", pre);
    nt y = nt_matmul(x, nt_transpose(w, 0, 1));
    return bias ? nt_add(y, P(1, (int64_t[]){out}, 0, "%s.bias", pre)) : y;
}
static nt wln(nt x, const char *pre)
{
    const int64_t C = nt_dim(x, -1);
    return nt_layer_norm(x, P(1, (int64_t[]){C}, -1, "%s.weight", pre), P(1, (int64_t[]){C}, 0, "%s.bias", pre), 1e-5);
}
static nt wrms(nt q, const char *name)   /* RMSNorm over the last axis (48), eps 1e-6, weight */
{
    return nt_mul(nt_mul(q, nt_rsqrt(nt_adds(nt_mean(nt_mul(q, q), 1u << 3, 1), 1e-6))), P(1, (int64_t[]){W_HD}, -1, "%s", name));
}
static nt weva(nt x, int b, nt c)
{
    char pre[64];
    snprintf(pre, sizeof pre, "backbone.blocks.%d", b);
    const int64_t B = nt_dim(x, 0), N = nt_dim(x, 1);
    nt qkv = nt_permute(nt_reshape(wlin(wln(x, wj(pre, ".norm1")), wj(pre, ".attn.qkv"), 3 * W_EMB, 0), 5, (int64_t[]){B, N, 3, W_NH, W_HD}),
                        (int[]){2, 0, 3, 1, 4});
    nt q = nt_reshape(wsl(qkv, 0, 0, 1), 4, (int64_t[]){B, W_NH, N, W_HD}), k = nt_reshape(wsl(qkv, 0, 1, 2), 4, (int64_t[]){B, W_NH, N, W_HD});
    nt v = nt_reshape(wsl(qkv, 0, 2, 3), 4, (int64_t[]){B, W_NH, N, W_HD});
    q = wrms(q, wj(pre, ".attn.q_norm.weight")), k = wrms(k, wj(pre, ".attn.k_norm.weight"));
    nt mix = P(3, (int64_t[]){W_NH, W_HD / 2, 3}, 0.1, "%s.rope_embed.mix_frequencies", pre);
    nt ph = nt_muls(nt_matmul(c, nt_transpose(mix, 1, 2)), 2 * M_PI);
    ph = nt_concat(2, (nt[]){ph, ph}, 2);
    nt sn = nt_sin(ph), cs = nt_cos(ph);
    q = nt_rope_apply(q, sn, cs, W_NPRE), k = nt_rope_apply(k, sn, cs, W_NPRE);
    nt a = nt_reshape(nt_transpose(nt_attention(q, k, v, nullptr), 1, 2), 3, (int64_t[]){B, N, W_EMB});
    a = wlin(a, wj(pre, ".attn.proj"), W_EMB, 1);
    x = nt_add(x, nt_mul(P(1, (int64_t[]){W_EMB}, -1e-5, "%s.gamma_1", pre), a));
    nt m = wlin(wln(x, wj(pre, ".norm2")), wj(pre, ".mlp.fc1"), 2 * W_MLP, 1);
    m = wlin(nt_mul(nt_silu(wsl(m, -1, 0, W_MLP)), wsl(m, -1, W_MLP, 2 * W_MLP)), wj(pre, ".mlp.fc2"), W_EMB, 1);
    return nt_add(x, nt_mul(P(1, (int64_t[]){W_EMB}, -1e-5, "%s.gamma_2", pre), m));
}
static nt wgn(nt x, const char *pre, int silu)   /* GroupNorm(8), eps 1e-5 (+ SiLU) */
{
    const int64_t C = nt_dim(x, 1);
    nt y = nt_group_norm(x, 8, P(1, (int64_t[]){C}, -1, "%s.weight", pre), P(1, (int64_t[]){C}, 0, "%s.bias", pre), 1e-5);
    return silu ? nt_silu(y) : y;
}
static nt wproj(nt x, const char *pre, int64_t co)   /* ConvGNSiLU3d: 1^3 conv (no bias) .0, GroupNorm(8) .1, SiLU */
{
    return wgn(wconv(x, wj(pre, ".0"), co, 1, 1, 0), wj(pre, ".1"), 1);
}
static nt wblock(nt x, const char *pre, int64_t co)   /* atlas_mini_h Block */
{
    nt y = wgn(wconv(x, wj(pre, ".first"), co, 3, 1, 0), wj(pre, ".norm_first"), 1);
    nt z = wgn(wconv(y, wj(pre, ".second"), co, 3, 1, 0), wj(pre, ".norm_second"), 0);
    nt r = nt_dim(x, 1) != co ? wconv(x, wj(pre, ".skip"), co, 1, 1, 0) : x;
    return nt_silu(nt_add(z, r));
}
static nt wup2(nt x)   /* trilinear x2, align_corners false (torch's F.interpolate in CleanTrilinearDecoder): nwc's up2, two reads of x
                         an axis (8 in 3D) fused into the consumer; the earlier shift-and-interleave form read x 3 times an axis (27 in 3D),
                         recomputing an fp8-stored GN+SiLU source 27 times an element (a1c5's profile: ~640 of 955 ms an unwrap window) */
{
    return nt_upsample_linear(x, (int64_t[]){2 * nt_dim(x, 2), 2 * nt_dim(x, 3), 2 * nt_dim(x, 4)}, 0);
}
static nt bconv(nt x, const char *pre, int64_t co, int k)   /* megadv's conv: zero padding, bias, init 1/sqrt(fan in) */
{
    const int64_t ci = nt_dim(x, 1);
    nt w = P(5, (int64_t[]){co, ci, k, k, k}, 1 / sqrt((double)(ci * k * k * k)), "%s.weight", pre);
    nt y = nt_conv(x, w, (int[]){1, 1, 1}, (int[]){k / 2, k / 2, k / 2}, nullptr, 1);
    return nt_add(y, wch(P(1, (int64_t[]){co}, 0, "%s.bias", pre), 5));
}
static nt bconvT2(nt x, const char *pre, int64_t co)   /* ConvTranspose3d k = s = 2, weight [Ci][Co][2][2][2] */
{
    const int64_t ci = nt_dim(x, 1);
    nt w = P(5, (int64_t[]){ci, co, 2, 2, 2}, 1 / sqrt((double)ci), "%s.weight", pre);
    nt w1 = nt_reshape(nt_transpose(nt_reshape(w, 2, (int64_t[]){ci, co * 8}), 0, 1), 5, (int64_t[]){co * 8, ci, 1, 1, 1});
    nt y = nt_pixel_shuffle(nt_conv(x, w1, nullptr, nullptr, nullptr, 1), (int[]){2, 2, 2});
    return nt_add(y, wch(P(1, (int64_t[]){co}, 0, "%s.bias", pre), 5));
}
static nt bcbl(nt x, const char *pre, int64_t co)   /* conv3 + InstanceNorm (affine) + LeakyReLU(0.01) */
{
    nt y = bconv(x, wj(pre, ".conv"), co, 3);
    y = nt_group_norm(y, (int)co, P(1, (int64_t[]){co}, -1, "%s.norm.weight", pre), P(1, (int64_t[]){co}, 0, "%s.norm.bias", pre), 1e-5);
    return nt_max(y, nt_muls(y, 0.01));
}
static nt bstage(nt h, nt skip, const char *pre, int64_t w)
{
    h = bconvT2(h, wj(pre, ".up"), w);
    if (skip) h = nt_concat(2, (nt[]){h, skip}, 1);
    return bcbl(bcbl(h, wj(pre, ".c0"), w), wj(pre, ".c1"), w);
}
/* the up-resolution head (megadv's uphr, M2's pretext): a 64^3 window of the stride-1 features at the runtime offset zyx (one
   program for every window), 2 x (ConvTranspose 2^3 + 2 x conv3 IN LReLU) at 32 then 16 channels, 1^3 to one channel: the CT at
   4x per axis ([B][1][256^3]) */
nt mega_uphr(nt feat, const int32_t *zyx)
{
    const int32_t o[5] = {0, 0, zyx[0], zyx[1], zyx[2]};
    nt w = nt_slice_dyn(feat, nt_input(NT_I32, 1, (int64_t[]){5}, o), (int64_t[]){nt_dim(feat, 0), nt_dim(feat, 1), 64, 64, 64});
    w = bstage(bstage(w, nullptr, "up.s0", 32), nullptr, "up.s1", 16);
    return bconv(w, "up.head", 1, 1);
}
nt WSM_FEAT, WSM_TOK, WSM_SK0, WSM_SK1, WSM_SK2, WSM_X, WSM_Y24, WSM_Y48, WSM_Y96;
int MEGA_NO_INK;   /* wsmb: the forward stops at the backbone (an up-res step) */
static int W_TOKONLY;   /* (dinovol_tokens: the forward stops at the patch tokens) */
nt mega_wsm_dec(void);
/* the last forward's 192^3 decoder features and normed patch tokens (the check) */
/* WSM v3 at 2.4 um: the CT at 4x a side under the tile, WSM_FINE [B][64][S^3] (each voxel's 4^3 as channels, z y x order), through
   two conv3 to 32 channels and a 1^3 whose weights start at ZERO, added to the stride-1 features (after stage 0) and, through a second
   one, to the decoder's last skip (skip0): at step 0 the net is WSM v3 bit for bit. Null: no front end. */
nt WSM_FINE;
static nt WSM_FF;
static nt wfine(nt f)
{
    nt y = nt_relu(bconv(f, "fine.c0", 32, 3));
    return nt_relu(bconv(y, "fine.c1", 32, 3));
}
static nt wzero(nt x, const char *pre, int64_t co)   /* 1^3, no bias, weights from zero */
{
    return nt_conv(x, P(5, (int64_t[]){co, nt_dim(x, 1), 1, 1, 1}, 0, "%s.weight", pre), nullptr, nullptr, nullptr, 1);
}
/* the hint: what is already known of the phase, WSM_HINT [B][4][(S/2)^3]: cos and sin of 2 pi phase, the phase less its mean over 4, the
   confidence (0: nothing known there, the other three 0 too). Beside the stride-2 stage's own features through two conv3s to 64 channels, times 0
   when the window is told nothing at all, then 1^3s from ZERO onto that stage and the decoder's skip from it. So a window told nothing goes past
   this path whatever was learnt, and before any training every window is WSM v3 bit for bit. */
nt WSM_HINT;
static nt WSM_HH;
static nt wsm_forward(nt x, nt *heads)
{
    WSM_HH = nullptr;
    const int64_t B = nt_dim(x, 0);
    WSM_FF = nullptr;
    static const int CH[4] = {32, 64, 128, 256}, ST[4] = {1, 2, 2, 2}, DEP[4] = {1, 2, 2, 1};
    nt h = wconv_norm(x, "backbone.down_projection.stem.convs.0", 32, 3, 1, 1, 1), sk[4];
    for (int s = 0; s < 4; s++) {
        for (int b = 0; b < DEP[s]; b++) {
            char pre[128];
            snprintf(pre, sizeof pre, "backbone.down_projection.stages.%d.blocks.%d", s, b);
            h = wbasic(h, pre, CH[s], b == 0 ? ST[s] : 1);
        }
        if (!s && WSM_FINE && !WPFX[0]) h = nt_add(h, wzero(WSM_FF = wfine(WSM_FINE), "fine.in", CH[0]));
        if (s == 1 && WSM_HINT && !WPFX[0]) {
            nt told = nt_min(nt_sum_all(wsl(WSM_HINT, 1, 3, 4)), nt_const(1));
            WSM_HH = nt_mul(nt_relu(bconv(nt_relu(bconv(nt_concat(2, (nt[]){WSM_HINT, h}, 1), "hint.c0", 64, 3)), "hint.c1", 64, 3)), told);
        }
        if (s == 1 && WSM_HH) h = nt_add(h, wzero(WSM_HH, "hint.in", CH[1]));
        sk[s] = h;
    }
    h = wconv(h, "backbone.down_projection.final_proj", W_EMB, 1, 1, 1);
    const int64_t g = nt_dim(h, 2), T = g * g * g;
    nt t = nt_transpose(nt_reshape(h, 3, (int64_t[]){B, W_EMB, T}), 1, 2);
    nt pre = nt_concat(2, (nt[]){P(3, (int64_t[]){1, 1, W_EMB}, 1e-6, "backbone.cls_token"), P(3, (int64_t[]){1, 4, W_EMB}, 1e-6, "backbone.reg_token")}, 1);
    t = nt_concat(2, (nt[]){nt_expand(pre, 3, (int64_t[]){B, W_NPRE, W_EMB}), t}, 1);
    float *co = malloc(sizeof(float) * 3 * (size_t)T);
    nt_rope_grid_coords(co, g, g, g);
    nt c = nt_input(NT_F32, 2, (int64_t[]){T, 3}, co);
    free(co);
    for (int b = 0; b < W_DEPTH; b++) t = weva(t, b, c);
    t = wln(t, "backbone.norm");
    nt tok = WSM_TOK = nt_reshape(nt_transpose(wsl(t, 1, W_NPRE, W_NPRE + T), 1, 2), 5, (int64_t[]){B, W_EMB, g, g, g});
    WSM_SK0 = sk[0], WSM_SK1 = sk[1], WSM_SK2 = sk[2], WSM_X = x;
    if (W_TOKONLY) return heads[0] = nullptr;
    if (BASE == 2 && MEGA_NO_INK) return heads[0] = nullptr;
    if (BASE == 2) {   /* megadv's arm B decoder (mega docs/plan.md): tokens + the stride-8 stage, 1^3 to 256; up 2x (ConvTranspose 2^3),
                          concat the stage there, 2 x (conv3 + InstanceNorm + LeakyReLU 0.01) at 128 64 32; the ink head 1^3 */
        nt hd = bconv(nt_concat(2, (nt[]){tok, sk[3]}, 1), "dec.bottleneck", 256, 1);
        static const int64_t WD[3] = {128, 64, 32};
        for (int i = 0; i < 3; i++) {
            char pre[32];
            snprintf(pre, sizeof pre, "dec.s%d", i);
            hd = bstage(hd, sk[2 - i], pre, WD[i]);
        }
        WSM_FEAT = hd;
        heads[0] = bconv(hd, "heads.ink", 1, 1);
        return hd;
    }
    return heads[0] = wconv(mega_wsm_dec(), "heads.ink", 1, 1, 1, 1), WSM_FEAT;
}
/* WSM v2's CleanTrilinearDecoder on the last forward's backbone outputs -> [B][32][S^3] (wsm2's ink features; wsmb's up-res trunk) */
nt mega_wsm_dec(void)
{
    nt tok = WSM_TOK, x = WSM_X, sk[3] = {WSM_SK0, WSM_SK1, WSM_SK2};
    nt y24 = wblock(wblock(wproj(tok, "decoder.tokens_proj", 256), "decoder.bottom1", 256), "decoder.bottom2", 256);
    nt y48 = wblock(nt_concat(2, (nt[]){wup2(wproj(y24, "decoder.proj_24", 128)), wproj(sk[2], "decoder.skip2_proj", 128)}, 1), "decoder.block_48", 128);
    nt s1 = wproj(sk[1], "decoder.skip1_proj", 64);
    if (WSM_HH) s1 = nt_add(s1, wzero(WSM_HH, "hint.skip", 64));
    nt y96 = wblock(nt_concat(2, (nt[]){wup2(wproj(y48, "decoder.proj_48", 64)), s1}, 1), "decoder.block_96", 64);
    nt s0 = wproj(nt_concat(2, (nt[]){sk[0], x}, 1), "decoder.skip0_proj", 32);
    if (WSM_FF) s0 = nt_add(s0, wzero(WSM_FF, "fine.skip", 32));
    WSM_Y24 = y24, WSM_Y48 = y48, WSM_Y96 = y96;
    return WSM_FEAT = wblock(nt_concat(2, (nt[]){wup2(wproj(y96, "decoder.proj_96", 32)), s0}, 1), "decoder.block_192", 32);
}
static nt wsum3(nt x) { return nt_sum(x, 7u << 2, 1); }
static nt wmean3(nt x) { return nt_mean(x, 7u << 2, 1); }
static nt wgrad(nt x, int a)   /* torch.gradient along axis a (spacing 1): central inside, one-sided at the ends */
{
    const int64_t n = nt_dim(x, a);
    return nt_concat(3, (nt[]){nt_sub(wsl(x, a, 1, 2), wsl(x, a, 0, 1)), nt_muls(nt_sub(wsl(x, a, 2, n), wsl(x, a, 0, n - 2)), 0.5),
                               nt_sub(wsl(x, a, n - 1, n), wsl(x, a, n - 2, n - 1))}, a);
}
static nt wspline(nt x)   /* atlas_surface _spline_samples: cardinal cubic B-spline at the knots, ends replicated */
{
    for (int a = 2; a < 5; a++) {
        const int64_t n = nt_dim(x, a);
        nt lo = nt_concat(2, (nt[]){wsl(x, a, 0, 1), wsl(x, a, 0, n - 1)}, a), hi = nt_concat(2, (nt[]){wsl(x, a, 1, n), wsl(x, a, n - 1, n)}, a);
        x = nt_muls(nt_add(nt_add(lo, hi), nt_muls(x, 4)), 1.0 / 6);
    }
    return x;
}
/* WSM v2's winding heads on the last mega_wsm_dec() (atlas_surface AtlasV9Model.forward, 192^3 decoder, pooled phasor grid 16,
   max turns 0.55); fg = (raw CT > 0) as f32 [B][1][S^3]. band: logits [B][1][S^3]; Q [B][5][S^3]; phi96: phi_96 [B][1][(S/2)^3]
   (mean-free); dphi: the phasor head's delta_96; phic: phi_192 + c = up(phi_96) + up(delta_96) [B][1][S^3]; cs [B][2]: (cos, sin)
   of 2 pi c, align_phase_circular_3d's ridge-weighted mean phase (1, 0 without ridge): phi_192 = phic - atan2(sin, cos) / 2 pi.
   (nwc has no atan2, and c is one constant per cube: the demodulation uses cos / sin(2 pi (u - c)) by the angle-difference
   identities, and the head's coarse phase gradient does not see c.) */
void mega_wsm_heads(nt fg, nt *band, nt *Q, nt *phi96, nt *dphi, nt *phic, nt *cs)
{
    nt feat = WSM_FEAT, x = WSM_X;
    const int64_t B = nt_dim(feat, 0), S = nt_dim(feat, 2), G = 16, s = S / G;
    nt bd = *band = wconv(feat, "heads.band", 1, 1, 1, 1);
    *Q = wconv(wgn(wconv(feat, "heads.Q.0", 32, 3, 1, 0), "heads.Q.1", 1), "heads.Q.3", 5, 1, 1, 1);
    nt p48 = nt_add(wup2(wconv(WSM_Y24, "heads.phi_24", 1, 1, 1, 0)), wconv(WSM_Y48, "heads.delta_phi_48", 1, 1, 1, 0));
    nt p96 = nt_add(wup2(p48), wconv(WSM_Y96, "heads.delta_phi_96", 1, 1, 1, 0));
    p96 = *phi96 = nt_sub(p96, wmean3(p96));
    /* align_phase_circular_3d on up(phi_96) with w = relu(sigmoid(band) - 0.5)^2 */
    nt bp = nt_sigmoid(bd), u = wup2(p96), w = nt_square(nt_relu(nt_adds(bp, -0.5)));
    nt ang = nt_muls(u, 2 * M_PI), cu = nt_cos(ang), su = nt_sin(ang);
    nt sm = wsum3(nt_mul(w, su)), cm = wsum3(nt_mul(w, cu)), r = nt_sqrt(nt_add(nt_square(sm), nt_square(cm)));
    const int64_t s1[5] = {B, 1, 1, 1, 1};
    nt ok = nt_gt(nt_min(nt_adds(wsum3(w), -1e-4), r), nt_full(NT_F32, 5, s1, 0));
    nt rr = nt_recip(nt_max(r, nt_full(NT_F32, 5, s1, 1e-30)));
    nt cc = nt_where(ok, nt_mul(cm, rr), nt_full(NT_F32, 5, s1, 1)), ss = nt_where(ok, nt_mul(sm, rr), nt_full(NT_F32, 5, s1, 0));
    *cs = nt_reshape(nt_concat(2, (nt[]){cc, ss}, 1), 2, (int64_t[]){B, 2});
    nt cb = nt_add(nt_mul(cu, cc), nt_mul(su, ss)), sb = nt_sub(nt_mul(su, cc), nt_mul(cu, ss));   /* cos / sin 2 pi base_192 */
    /* phasor_demod_pool_3d at S^3 onto G^3: basic cues (w, bp, CT std, 1), 12 projected decoder channels */
    const int pk[3] = {(int)s, (int)s, (int)s};
    nt evb = nt_concat(3, (nt[]){w, bp, x}, 1), one = nt_full(NT_F32, 5, (int64_t[]){B, 1, G, G, G}, 1);
    nt reb = nt_concat(2, (nt[]){nt_avg_pool(nt_mul(evb, cb), pk, pk, nullptr), nt_avg_pool(cb, pk, pk, nullptr)}, 1);
    nt imb = nt_concat(2, (nt[]){nt_avg_pool(nt_mul(evb, sb), pk, pk, nullptr), nt_avg_pool(sb, pk, pk, nullptr)}, 1);
    nt mb = nt_concat(2, (nt[]){nt_avg_pool(evb, pk, pk, nullptr), one}, 1), fgp = nt_avg_pool(fg, pk, pk, nullptr);
    nt evk = wconv(feat, "heads.phasor.ev_proj", 12, 1, 1, 1);
    nt rek = nt_avg_pool(nt_mul(evk, cb), pk, pk, nullptr), imk = nt_avg_pool(nt_mul(evk, sb), pk, pk, nullptr);
    const int ak[3] = {(int)(S / 2 / G), (int)(S / 2 / G), (int)(S / 2 / G)};
    nt bg = nt_avg_pool(p96, ak, ak, nullptr);   /* F.interpolate area 96 -> G (c drops out of the gradient) */
    nt gg = nt_muls(nt_concat(3, (nt[]){wgrad(bg, 2), wgrad(bg, 3), wgrad(bg, 4)}, 1), (double)G / 24);
    nt magb = nt_sqrt(nt_adds(nt_add(nt_square(reb), nt_square(imb)), 1e-6)), magk = nt_sqrt(nt_adds(nt_add(nt_square(rek), nt_square(imk)), 1e-6));
    nt ib = nt_recip(nt_adds(magb, 0.05)), ik = nt_recip(nt_adds(magk, 0.05));
    nt in = nt_concat(9, (nt[]){nt_mul(reb, ib), nt_mul(imb, ib), magb, nt_mul(rek, ik), nt_mul(imk, ik), magk, mb, gg, fgp}, 1);
    nt h0 = wblock(in, "heads.phasor.e0", 48);
    nt h1 = wblock(nt_avg_pool(h0, (int[]){2, 2, 2}, (int[]){2, 2, 2}, nullptr), "heads.phasor.e1", 96);
    h1 = nt_add(h1, wmean3(h1));
    nt u0 = wblock(nt_concat(2, (nt[]){wup2(h1), h0}, 1), "heads.phasor.u0", 48);
    nt kn = wspline(nt_muls(nt_tanh(wconv(u0, "heads.phasor.out_proj", 1, 1, 1, 1)), 0.55));
    nt d96 = *dphi = nt_upsample_linear(kn, (int64_t[]){S / 2, S / 2, S / 2}, 0);
    *phic = nt_add(u, wup2(d96));
}

/* atlas-mini-h (github Qualzz/atlas-mini-h, MIT; a trial model, not prize data: Qualzz20/atlas-mini-h is trained on ATLAS-15k without
   the 3D Ink Prize flag filter) on the last wsm_forward's backbone outputs (the DINOvol base with its fine-tuned blocks 6-9 and norm,
   loaded as "teacher" by tools/atlasextract.py's file): its Decoder - tokens 1^3 -> 120 (GN 8, SiLU) + Block; per level ConvTranspose
   2^3 up, concat a 1^3-projected stage skip (128 -> 88, 64 -> 56, 32 -> 32, the last with the standardised CT), Block (conv3 GN SiLU,
   conv3 GN, + 1^3 skip conv, SiLU); refine Block; band = 1^3 conv (logits); normal = conv3 GN SiLU, 1^3 conv to 3, L2-normalised
   (eps 1e-6). [B][1][S^3] and [B][3][S^3] (x, y, z; up to sign). */
void mega_atlas_dec(nt *band, nt *normal)
{
    nt tok = WSM_TOK, x = WSM_X, sk[3] = {WSM_SK0, WSM_SK1, WSM_SK2};
    nt h = wblock(wproj(tok, "decoder.tokens", 120), "decoder.bottom", 120);
    h = wblock(nt_concat(2, (nt[]){bconvT2(h, "decoder.up2", 88), wproj(sk[2], "decoder.skip2", 88)}, 1), "decoder.block2", 88);
    h = wblock(nt_concat(2, (nt[]){bconvT2(h, "decoder.up1", 56), wproj(sk[1], "decoder.skip1", 56)}, 1), "decoder.block1", 56);
    h = wblock(nt_concat(3, (nt[]){bconvT2(h, "decoder.up0", 32), wproj(sk[0], "decoder.skip0", 32), x}, 1), "decoder.block0", 32);
    h = wblock(h, "decoder.refine", 32);
    *band = wconv(h, "decoder.band", 1, 1, 1, 1);
    nt n = wconv(wgn(wconv(h, "decoder.normal.0", 32, 3, 1, 0), "decoder.normal.1", 1), "decoder.normal.3", 3, 1, 1, 1);
    nt r = nt_sqrt(nt_sum(nt_square(n), 1u << 1, 1));
    *normal = nt_div(n, nt_max(r, nt_full(NT_F32, 5, (int64_t[]){nt_dim(n, 0), 1, nt_dim(n, 2), nt_dim(n, 3), nt_dim(n, 4)}, 1e-6)));
}
/* DinoVol (g256 compassrope qknorm, the WSM v2 backbone's architecture) as a second teacher: the backbone again with every parameter
   named dv.<name> (a file of dv.-prefixed names: tools/dvprefix.py), x mad_norm's; its normed patch tokens [B][480][S/8^3]. The
   WSM_* globals of the last WSM forward are kept. */
nt dinovol_tokens(nt x)
{
    const nt sv[6] = {WSM_FEAT, WSM_TOK, WSM_SK0, WSM_SK1, WSM_SK2, WSM_X};
    snprintf(WPFX, sizeof WPFX, "dv.");
    W_TOKONLY = 1;
    nt h[1];
    (void)wsm_forward(x, h);
    const nt tok = WSM_TOK;
    W_TOKONLY = 0, WPFX[0] = 0;
    WSM_FEAT = sv[0], WSM_TOK = sv[1], WSM_SK0 = sv[2], WSM_SK1 = sv[3], WSM_SK2 = sv[4], WSM_X = sv[5];
    return tok;
}
