/* The vesuvius ResEnc U-Net (villa NetworkFromConfig / nnU-Net ResidualEncoderUNet, 3D): a conv3 + IN + LeakyReLU stem,
   BasicBlockD stages, a decoder of ConvTranspose3d + concat + conv3 + IN + LeakyReLU, 1^3 heads. Parameters carry the PyTorch
   state-dict names (shared_encoder.*, shared_decoder.*, task_heads.<name>.*), so nt_load_pt(ckpt, "ema_model", nullptr) fills them. */
#ifndef MEGA_RESENC_H
#define MEGA_RESENC_H
#include <stdint.h>
#include "nt.h"

enum { RESENC_MAXS = 8, RESENC_MAXH = 4 };
typedef struct {
    int ns;                         /* stages */
    int feat[RESENC_MAXS], blocks[RESENC_MAXS], stride[RESENC_MAXS];
    int dconv;                      /* convs per decoder stage */
    int nheads;
    const char *head[RESENC_MAXH];  /* task_heads.<head> */
    int hout[RESENC_MAXH];
    int s3[RESENC_MAXS][3];         /* per-axis strides (z y x) where a stage's differ (zero: stride[] on every axis) */
    const char *enc, *dec;          /* parameter name prefixes (null: shared_encoder, shared_decoder) */
    int headabs;                    /* heads named head[h] itself (else task_heads.<head>) */
} resenc_cfg;

/* ink_3d_dino_guided (scrollprize HF, ckpt_78k_fullsup.pth): autoconfigured for 256^3, 141.9M parameters, one ink head */
extern const resenc_cfg RESENC_DINO_GUIDED;
/* qual's AFV fibre model V2 (afv.c: mega afv / afvref) */
extern const resenc_cfg RESENC_AFV;

/* x [N][1][D][H][W] (D, H, W multiples of the total stride, 64 here; at least 128 so the bottleneck has more than one voxel);
   heads[h]: [N][hout][D][H][W] logits. Returns the last decoder features [N][feat0][D][H][W]. */
nt resenc_forward(const resenc_cfg *, nt x, nt *heads);
int resenc_params(nt *p, const char **names);   /* the parameters made so far (null: the count) */
int64_t resenc_count(void);
int resenc_ctprior(void);                     /* their elements */

/* villa's percentile_minmax (vc_reader Normalize('percentile', lower, upper)): clipped to the crop's own numpy-linear lower / upper
   percentiles, scaled to [0, 1]; a span under 1e-6 gives zeros */
void resenc_norm_pct(const uint8_t *src, int64_t n, float *dst, double lower, double upper);
/* the base net (MEGA_BASE=wsmb|wsm2|dg; unset: the checkpoint's directory's base.txt, else wsmb for "wsm" in its path; else dg):
   mega_wsm() 1 (wsm2): resenc_forward is the full winding surface model v2 with an ink head; 2 (wsmb): its backbone with mega's arm B
   decoder and ink head (resenc.c) */
void mega_set_base(const char *ckpt);
int mega_wsm(void);
void net_norm(const uint8_t *u, int64_t n, float *dst);   /* the base's input normalisation of a crop */
void net_norm_hist(const int64_t cnt[256], int64_t n, double p[4]);   /* net_norm as x = (clamp(u, p0, p1) - p2) p3, from the histogram */
void wsm_norm(const uint8_t *u, int64_t n, float *dst);   /* standardise(): (v - mean) / max(std, 1) */
int wsm_load_torch(const char *ckpt);                     /* tools/wsmextract.py's file into everything but heads.ink */
int wsm_group(int i);   /* parameter i (resenc_params' order): 1 backbone.*, 2 decoder.* (WSM's), 0 new */
extern nt WSM_FEAT, WSM_TOK;
extern nt WSM_Y24, WSM_Y48, WSM_Y96;   /* mega_wsm_dec's levels: y_24 [B][256][S/8^3], y_48 [128][S/4^3], y_96 [64][S/2^3] (atlas_surface's names) */
extern int MEGA_NO_INK;   /* wsmb: resenc_forward stops after the backbone (heads[0] null) */
nt mega_wsm_dec(void);    /* WSM's CleanTrilinearDecoder on the last forward's backbone -> [B][32][S^3] */
void mega_atlas_dec(nt *band, nt *normal);   /* atlas-mini-h's decoder on the last backbone forward (resenc.c; trial model) */
void mega_wsm_heads(nt fg, nt *band, nt *Q, nt *phi96, nt *dphi, nt *phic, nt *cs);   /* WSM's band, Q, phase and pooled-phasor heads (resenc.c) */
const char *mega_base_name(void);
nt dinovol_tokens(nt x);   /* DinoVol's normed patch tokens [B][480][S/8^3] (parameters dv.*; x mad_norm's) */
void mad_norm(const uint8_t *u, int64_t n, float *dst);   /* robust: clip p1..p99, minus the median, over 1.4826 MAD */              /* dg, wsm2 or wsmb */
nt mega_uphr(nt feat, const int32_t *zyx);    /* the up-res head on a 64^3 window of the stride-1 features -> [B][1][256^3] */
#endif
