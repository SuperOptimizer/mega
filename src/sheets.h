/* sheets.c: the papyrus sheets of one crop, from that crop's voxels alone (WSM v2's phase and band, and the CT) */
#ifndef SHEETS_H
#define SHEETS_H
#include <stdint.h>

enum { SHEET_LAYERS = 17, SHEET_TILE = 192, SHEET_HALF = SHEET_TILE / 2 };   /* the reader's layers; a WSM tile's side, and its outputs' */
typedef struct {
    int G;                 /* the sheets' own side in pixels, at least C (0: C): a plane that lies aslant in the crop needs more to reach its corners */
    int C;                 /* the crop's side, even; 192, or up to 384: then 2^3 tiles, one at each corner */
    int tiles;             /* the corner tiles of 192 looked at: all 8, or the 4 of an even corner (four corner cubes of C - 192 without phase) */
    int minarea;           /* a sheet's pixels at least */
    int join, norm, cross; /* the band (0..255) over which a voxel counts: joining the tiles' phases, the main normal, a sheet's crossing */
    double fold;           /* the main normal's share of the gradients at least, else the crop is dropped as folded */
    int search;            /* the CT's sheet centre: at most this far from the phase's, voxels */
    int split;             /* 1 (default): a folded crop's sheets over up to four planes, each with the band that lies along it; 0: none of them */
    int snap;              /* 0: the phase's surface as it is */
} sheets_cfg;
static inline int sheets_uses(const sheets_cfg *c, int i) { return c->tiles != 4 || !((i >> 2 ^ i >> 1 ^ i) & 1); }
extern const sheets_cfg SHEETS_DEFAULT;
typedef struct {           /* one WSM tile's outputs on its 2-voxel grid [96^3]: the phase in turns x 2048, the band, any nonzero CT */
    const int16_t *ph;
    const uint8_t *bd, *fg;
} sheets_tile;
typedef struct {
    int fr;                /* the plane: 0, or in a folded crop 1.. */
    int k, area;           /* the turn (within the crop), the mask's pixels */
    float con, shift;      /* median of centre minus gap in the CT; median move from the phase's surface to the CT's sheet centre */
    uint8_t *img;          /* [17][C][C], layer 0 toward the umbilicus, mirrored inward outside the mask */
    uint8_t *m;            /* [C][C] */
    float *f;              /* [C][C]: the inner face along the normal, voxels from the surface */
    float *cap;            /* [2][C][C]: half the way from the inner face to the nearest other sheet's of the crop, voxels, into the sheet and toward
                              the umbilicus; SHEET_NOCAP where none is found (sheets_caps) */
    float *P, *N;          /* [3][C][C] z y x: the surface (crop voxels), the unit normal toward the umbilicus */
} sheet;
enum { SHEET_NOCAP = 99 };
enum { SHEETS_OK, SHEETS_EMPTY, SHEETS_NOFIELD, SHEETS_NOBAND, SHEETS_FOLDED };
extern const char *const SHEETS_WHY[];
typedef struct sheets_work sheets_work;
sheets_work *sheets_work_new(const sheets_cfg *c);
void sheets_work_free(sheets_work *w);
/* The crop of side C at o (scan voxels z y x), its CT ct [C^3], its tiles t[8] (corner (z y x) bit 4 2 1; C = 192: t[0]), the umbilicus's
   (y, x) at the crop's middle: SHEETS_OK and *out, *n sheets (free with sheets_free), else why not. coh, ali: the band's agreement in
   phase, the normal's share */
int sheets_crop(sheets_work *w, const int64_t o[3], const uint8_t *ct, const sheets_tile t[8], const double umb[2], sheet **out, int *n, double *coh, double *ali);
void sheets_caps(sheet *s, int n, int C);   /* every s[i].cap; sheets_crop leaves them nullptr */
double sheets_turn(sheets_work *w, const sheet *s, int n, double *strength);   /* the fibres' angle against the tiles' axes, radians within +-pi/4 */
void sheets_free(sheet *s, int n);
int sheets_save(const char *dir, const int64_t o[3], const sheet *s, int n, int C, int all);   /* DIR/geo/Z_Y_X.npz: P, N, m of each; all: f and the caps as well */
int cmd_sheets(int argc, char **argv);
#endif
