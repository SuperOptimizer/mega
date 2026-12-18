/* mega2's augmentations at 2.4 um (one crop at a time, P^3, B 1): the CPU makes a crop's geometry (a crush / elastic deform built
   on the item's coarse layer, x s coarser, applied as s * pull(u / s): ufsm's 9 um-sized deformations on 2.4 um voxels) as a
   coarse lattice of exact source coordinates; aug2_apply then samples the CT (trilinear) and labels (nearest) through it and adds
   the intensity augmentations as nt ops, so they run on the GPU inside the step. Every random draw comes from the crop's seed:
   the same seed gives the same crop on any backend and thread count. Sampling: on the GPU with g passed to aug2_apply (nwc's
   nt_sample3, when the pinned nwc has it: no coordinate field in memory; else nt grid_sample + gather, which materialises the
   [3][P^3] field, 1.6 GB at P512), or on the CPU (aug2_geo_sample: ~2 core-s for a P512 crop's CT, target and valid).

   The feeder, per crop (seed from the run's seed and the crop's index):
     aug2_coarse_box -> read the item's coarse layer there (zeros outside the item) -> aug2_geo_make, its aug_vol's o = the box's
       lo + (s - 1) / (2 s) per axis (coarse voxel j averages fine [s j, s j + s): OME level 2's and sr4's grid)
     on:  read the item's CT / target / confidence over [g.lo, g.hi) -> aug2_geo_sample (the CPU path, now): the P^3 crop and
          its valid mask, then as if read plainly (the GPU path: g passed to aug2_apply, aug2_geo_hist the histogram)
     off: read the plain P^3 crop at q
     aug2_hist of the crop
     net_norm_hist(hist) -> aug2_in.norm; in the step: aug2_apply -> x, t, m into the net and loss. */
#pragma once
#include <stdint.h>
#include "nt.h"
#include "aug/volume.h"

typedef struct {
    double s;                      /* the item's coarse layer: x s coarser (4: the x4 box mean, or the 9 um original of an sr4 item) */
    float geo_p;                   /* probability of the deform (crush and / or elastic); else the crop is read plainly */
    float crush_p, elastic_p;      /* within it, each stage's probability */
    float klo, khi, jlo, jhi;      /* crush squash factor and void spacing ratio ranges (mega ft's milder values) */
    int lat;                       /* the lattice: exact pulls every lat fine voxels (8) */
    double max_box;                /* a deform whose source box exceeds max_box P on an axis is redrawn (1.6: the read and worker memory) */
    float int_p, rc_p, il_p, inv_p, blank_p;   /* intensity, RandConv, illumination, inversion, blank-box probabilities */
    int rc_dlo, rc_dhi;            /* RandConv's dilation range, fine voxels (4..8: 9 um's 1..2 x 4) */
    double il_cell;                /* illumination gain field: node spacing, fine voxels (256: 9 um's 64 at S 192 x 4) */
    int flips;                     /* the 32 flip / transpose codes of mega ft */
} aug2_cfg;
aug2_cfg aug2_cfg_default(void);   /* geo_p 0 (off), crush .5 elastic .5, k 1.1..1.5, j 0.25..0.7, lat 8, max_box 1.6, int / rc / il / inv /
                                      blank 0 (the caller's recipe sets them), rc 4..8, il_cell 256, flips 1, s 4 */

typedef struct {
    int on;                        /* 1: a deform; 0: read the crop plainly */
    int64_t lo[3], hi[3];          /* the fine source box to read: item voxels [lo, hi), inside the item */
    int64_t nk[3]; float *lat;     /* [3][nk0][nk1][nk2]: fine source coordinates (z y x), relative to lo */
} aug2_geo;

/* the coarse box (the coarse layer's voxels [lo, hi), may reach outside the item) the geometry of the crop at q reads */
void aug2_coarse_box(const aug2_cfg *c, const int64_t q[3], int64_t P, int64_t lo[3], int64_t hi[3]);
/* the crop at q (P^3, item voxels) of an item of shape[3]: coarse = the item's coarse layer over (at least) aug2_coarse_box, its o
   in coarse voxels. Draws the deform (geo_p), up to 4 seeds until >= 90 % of a grid of its pulls lands inside the item. 0: g made
   (g->on says whether a deform is on); -1 alloc failure. Free with aug2_geo_free. */
int aug2_geo_make(const aug2_cfg *c, uint64_t seed, const aug_vol *coarse, const int64_t q[3], int64_t P, const int64_t shape[3], aug2_geo *g);
void aug2_geo_free(aug2_geo *g);
/* the deformed crop on the CPU (until nwc's fused sampler): ct / tg / cf the source boxes over [g->lo, g->hi) (cf may be null),
   out the P^3 crop: oct trilinear, otg / ocf nearest, ovalid 255 where the nearest source voxel lies in the box (the item) else 0.
   0, -1 */
int aug2_geo_sample(const aug2_geo *g, int64_t P, const uint8_t *ct, const uint8_t *tg, const uint8_t *cf, uint8_t *oct, uint8_t *otg,
                    uint8_t *ocf, uint8_t *ovalid, int threads);
/* the histogram of the deformed crop's CT (ct: the source box, as read over [g->lo, g->hi)), nearest-sampled every 4 voxels:
   for the normalisation */
void aug2_geo_hist(const aug2_geo *g, const uint8_t *ct, int64_t P, int64_t cnt[256]);
/* the histogram of a u8 array */
void aug2_hist(const uint8_t *u, int64_t n, int64_t cnt[256]);

typedef struct {
    nt ct, tg, cf;                 /* u8 [D][H][W]: the source box (g->on) or the P^3 crop; cf (the confidence) may be null */
    nt valid;                      /* u8 P^3 (aug2_geo_sample's ovalid) or null: with g null or off, the mask is 0 where it is 0 */
    int irt;                       /* the item's target coding (mega ft's irt: 0 none, 1..255 -> 0..1) */
    double norm[4];                /* x = (clamp(ct, lo, hi) - a) b: net_norm_hist of the crop's histogram */
    int flipped;                   /* 1: the caller applied aug2_flip_code's flip on the host (aug2_flip_u8 / aug2_flip_geo): none in the graph */
} aug2_in;
/* the crop's flip / transpose code (0..31; 0 with flips off). Flipping on the host keeps the step's graph one (the graph's flips are
   32 programs): the P^3 u8 arrays with aug2_flip_u8, a deform's lattice with aug2_flip_geo (-1: its lattice is not a cube) */
unsigned aug2_flip_code(const aug2_cfg *c, uint64_t seed);
void aug2_flip_u8(uint8_t *v, int64_t P, unsigned code);
int aug2_flip_geo(aug2_geo *g, unsigned code);
/* x [1][1][P][P][P] (the normalised, augmented CT), t [1][1][P][P][P] (target), m [1][P][P][P] (mask: the target's validity,
   the confidence, and inside the item); g null or off: the plain crop. Inside a step. Every per-crop value enters as an input, so
   steps share their program (a few graphs: RandConv off or at a dilation, the deform on or off). */
void aug2_apply(const aug2_cfg *c, uint64_t seed, const aug2_geo *g, int64_t P, const aug2_in *in, nt *x, nt *t, nt *m);

/* mega aug2test [--dump DIR]: CPU-backend checks of the sampler against aug_lattice_box, determinism and net_norm_hist */
int cmd_aug2test(int argc, char **argv);
