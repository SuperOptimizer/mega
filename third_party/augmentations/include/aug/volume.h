/* In-memory volumes through a deform (deform.h): the caller holds its source boxes (u8, zyx, contiguous) and gets output boxes
   whose every layer (CT, labels, masks) is read at the same pulled source coordinates, so they stay consistent.
   Coordinates are "level voxels" (zyx) as in deform.h: a volume's voxel i holds level coordinate o + i. */
#pragma once
#include "aug/deform.h"
#include <stdint.h>

typedef struct {
    const uint8_t *v;   /* d[0] * d[1] * d[2] bytes, x fastest */
    int64_t d[3];
    double o[3];        /* level coordinates of voxel (0, 0, 0) */
    uint8_t fill;       /* outside */
} aug_vol;

/* trilinear at level coordinates p (fill outside, blended at the border) */
double aug_vol_linear(const aug_vol *V, const double p[3]);
/* the nearest voxel's value at level coordinates p (fill outside) */
int aug_vol_nearest(const aug_vol *V, const double p[3]);

/* a crush_ct_fn over an aug_vol for deform_make (ud = the aug_ct): the CT at crush window coordinates x is the volume at
   level coordinates x + w, w the window origin deform_make uses (c - (P - 1) / 2 per axis) */
typedef struct { const aug_vol *vol; double w[3]; } aug_ct;
double aug_ct_fn(void *ud, const double x[3]);
/* the aug_ct for deform_make(D, cfg, seed, c, n, P, aug_ct_fn, &ct) */
aug_ct aug_ct_for(const aug_vol *vol, const double c[3], int P);

enum { AUG_LINEAR = 0, AUG_NEAREST = 1 };
typedef struct {
    const aug_vol *src;
    int mode;           /* AUG_LINEAR (CT, soft labels) or AUG_NEAREST (codes, hard labels) */
    uint8_t *out;       /* od[0] * od[1] * od[2] */
} aug_layer;

/* every layer's output box: voxel u (0 <= u < od) of the output sits at level coordinates uo + u and takes its source at
   deform_pull(D, uo + u). lat >= 1: the pull is exact every lat voxels (and at the box's far faces) and trilinear between (lat 1:
   exact everywhere; 2 is what ufsm's crush_window used). threads >= 1 slabs over z. Deterministic: same bytes for any threads.
   Returns 0, -1 on bad arguments or alloc failure. */
int aug_deform_box(const deform *D, const double uo[3], const int64_t od[3], aug_layer *L, int nl, int lat, int threads);

/* the source box (level coordinates, lo..hi inclusive, rounded out) the output box uo + [0, od) reads: for loading the source */
void aug_deform_src_box(const deform *D, const double uo[3], const int64_t od[3], int64_t lo[3], int64_t hi[3]);

/* ---- scaled deforms: a deform built at a coarser scale, applied to a finer volume (mega2: 2.4 um crops, maps at ~9 um, s = 4) ----
   The deform is made on a coarse volume whose level coordinates are c = f / s of the fine volume's level coordinates f (the
   item's coarse layer, or aug_vol_boxmean), and applied to the fine volume as src_f = s * deform_pull(D, out_f / s). Every length
   inside the deform (the crush's Otsu blur and local-field wavelengths, the elastic wavelengths and amplitude, bends as a fraction
   of P) is then s times longer in fine voxels: the 9 um augmentation's physical sizes at 2.4 um, no constant edited. Jacobians are
   unchanged. */

/* the coarse volume: voxel j (coarse level coordinates C->o + j) averages F over [s c - s / 2, s c + s / 2] per axis (fine voxels
   weighted by their overlap); C holds the coarse voxels whose footprint lies inside F; C->v malloc'd (the caller frees it). s >= 1.
   0, -1 on bad arguments, an empty result or alloc failure */
int aug_vol_boxmean(const aug_vol *F, double s, aug_vol *C);
/* src = s * deform_pull(D, out / s) (fine level coordinates) */
void aug_deform_pull_s(const deform *D, double s, const double out[3], double src[3]);
/* the source box (fine level coordinates, lo..hi inclusive, rounded out + 4) the output box uo + [0, od) reads through the scaled map */
void aug_deform_src_box_s(const deform *D, double s, const double uo[3], const int64_t od[3], int64_t lo[3], int64_t hi[3]);

/* The source-coordinate lattice, for a GPU sampler (the CPU makes ~nk^3 exact pulls; the GPU interpolates them and samples):
   nk[d] nodes per axis, node k at output offset k (od - 1) / (nk - 1) (align corners: nt_upsample_linear(lattice, od, 1) gives
   every output voxel's source coordinates). aug_lattice_dims: nk = ceil((od - 1) / lat) + 1 (at least 2), lat in fine voxels. */
void aug_lattice_dims(const int64_t od[3], int lat, int64_t nk[3]);
/* node[((a nk0 + k0) nk1 + k1) nk2 + k2] = s * deform_pull(D, (uo + offset_k) / s)[a] - so[a]: channel-major [3][nk0][nk1][nk2]
   floats, fine source coordinates relative to so (e.g. the source box's origin, so they stay small and exact in f32).
   Deterministic for any threads. 0, -1 on bad arguments */
int aug_deform_lattice(const deform *D, double s, const double uo[3], const int64_t od[3], const int64_t nk[3], const double so[3], float *node, int threads);
/* the CPU reference of the GPU sampler (and its fallback): output voxel u's source p = so + the trilinear (align corners, f32) blend
   of the lattice at u; each layer read at p: AUG_LINEAR trilinear (fill outside, rounded to u8), AUG_NEAREST the voxel
   floor(p + 1/2). Layers in fine level coordinates. A NEAREST layer whose src->v is null gives the inside mask: 255 where that voxel
   lies inside src->d, fill outside (no array read). Deterministic for any threads. 0, -1 on bad arguments or alloc failure */
int aug_lattice_box(const float *node, const int64_t nk[3], const double so[3], const int64_t od[3], aug_layer *L, int nl, int threads);
