/* mega2's network (docs/plan.md): nwc's nt_mega2 (include/nt_mega2.h: the hybrid GN U-Net at one 2.4 um input resolution, level-5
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
int unet2_params(nt *p, const char **names);   /* the parameters made so far (null: the count) */
int64_t unet2_count(void);                     /* their elements */
/* u8 CT -> the net's input: z-scored by the foreground's (voxels > 0) mean and std (all voxels' if 1000 or fewer) */
void unet2_norm(const uint8_t *u, int64_t n, float *dst);
#endif
