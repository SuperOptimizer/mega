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
