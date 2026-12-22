/* mega2's network (docs/plan-mega2.md): nwc's nt_mega2 (include/nt_mega2.h: the hybrid GN U-Net at one 2.4 um input resolution, level-5
   attention), its parameters owned here under "m2." names (so a teacher's parameters can live in the same process), and the input
   normalisation. */
#ifndef MEGA_UNET2_H
#define MEGA_UNET2_H
#include <stdint.h>
#include "nt.h"
#include "nt_mega2.h"

/* the head channels: ink logit, sheet logit (WSM's band), WSM's Q (5), winding phase (cos, sin) */
enum { U2_INK, U2_SHEET, U2_Q, U2_PHC = 7, U2_PHS, U2_NOUT };
/* the configuration: nt_mega2_defaults with U2_NOUT outputs, then MEGA2_BLOCKS (attention blocks) */
const nt_mega2_cfg *unet2_cfg(void);
void unet2_prec_defaults(void);   /* distill / ft2: q3 + fp4 store-only unless MEGA2_PREC=off (env set before nwc reads it) */
/* x [N][1][P^3] (unet2_norm's), P a multiple of 32; o: heads [N][U2_NOUT][P^3], tok [N][T][384], f0, lv[] */
nt unet2_forward(nt x, nt_mega2_out *o);
int unet2_params(nt *p, const char **names);
/* an extra m2.<name> parameter beside the net's (ft2's fibre head, MEGA_FIBRE): registered as the net's are (optimiser, checkpoints) */
nt unet2_param(const char *name, int rank, const int64_t *sh, int init, double a);   /* the parameters made so far (null: the count) */
int64_t unet2_count(void);                     /* their elements */
/* u8 CT -> the net's input: z-scored by the foreground's (voxels > 0) mean and std (all voxels' if 1000 or fewer) */
void unet2_norm(const uint8_t *u, int64_t n, float *dst);
/* the training slab (MEGA2_SLAB: slab-local GroupNorms at level 0 - a change of the network) as checkpoint metadata, the persistent state
   m2.meta.slab (main 12-18: train and infer at one slab). unet2_meta_pre() before an nt_load of a checkpoint; unet2_meta_post(what, train)
   after: a tagged checkpoint whose slab is not this process's MEGA2_SLAB is refused (-1; MEGA2_SLAB_ANY=1: a warning only), an untagged one
   warned of; train: the state then holds this run's slab (its checkpoints carry it). */
void unet2_meta_pre(void);
int unet2_meta_post(const char *what, int train);
void unet2_meta_tag(void);
/* the input normalisation as checkpoint metadata, m2.meta.norm (user 12-19; docs/plan-mega2.md "Normalisation"): 0 each view's own
   foreground z-score (Phase A and before), 1 whole-scan (tools/bankstat.py: x = (u8 - mu) / sd of the source scan), 2 scanstat.c's v2 whole-scan sidecars (ft2 12-18). A trainer sets its
   mode before unet2_meta_tag; unet2_meta_norm() is the loaded checkpoint's (-1 untagged: per-view, as every checkpoint before 12-19) */
void unet2_set_norm(int mode);
int unet2_meta_norm(void);   /* (a trainer: the state holds this run's slab, whatever was loaded) */
/* umbilicus input channels (MEGA2_UMB=1, user 12-18 "an umbilicus is allowed"): x gains 3 channels, the unit vector (z, y, x in the
   crop's axes) from the crop's centre toward the umbilicus axis, perpendicular to the scan's z, constant over the crop (crops are
   ~0.6 mm, the umbilicus mm to cm away); zeros: unknown (fragments, no sidecar, the 20 % dropout). The first conv's weight is then
   concat(m2.<stem> [w][1][k^3], m2.umb.<stem> [w][3][k^3], zero at init), so a Cin=1 checkpoint (S1) loads unchanged.
   The umbilicus of an array: ZARR.umb.txt, "z y x" lines in the array's own voxel frame (tools/umbside.py), sorted by z. */
int unet2_umb(void);                         /* MEGA2_UMB */
typedef struct { int n; double *z, *y, *x; } umb_line;
int umb_load(const char *zarr, umb_line *u);   /* 0 with u->n > 1 when ZARR.umb.txt is there, else u->n 0 (absent: zeros) */
void umb_vec(const umb_line *u, double cz, double cy, double cx, float v[3]);   /* the unit vector at (cz, cy, cx); zeros if absent */
void umb_flip(float v[3], unsigned code);    /* as aug2_flip_code's flip of the crop: transpose y x (8), z y (16), then flips z y x (1 2 4) */
nt umb_input(const float v[3], int64_t P, nt x);   /* x [1][1][P^3] -> [1][4][P^3] with v broadcast */
#endif
