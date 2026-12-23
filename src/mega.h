/* mega's internal interfaces between its source files */
#ifndef MEGA_H
#define MEGA_H
#include <stdint.h>
#include "nt.h"
#include "nt_data.h"

double now(void);
/* diloco.c: mega diloco delta|merge|patch|init (multi-instance M3) */
int cmd_diloco(int argc, char **argv);
/* infer.c: fn(lo, hi, arg) over [0, n) on the cores */
void par_for(int64_t n, void (*fn)(int64_t lo, int64_t hi, void *arg), void *arg);
/* infer.c: the dino_guided teacher's ink logits over o + [0, n) (level-0 z y x) of a u8 zarr, villa's sliding window (T^3, `step` of a tile
   apart, per-window percentile_minmax, gaussian blend); out n[0] n[1] n[2] floats; the windows run, or -1 */
int64_t teacher_region(const char *ckpt, nt_arr *a, const int64_t o[3], const int64_t n[3], int64_t T, double step, float *out);
int64_t teacher_wins(const char *ckpt, nt_arr *a, const int64_t (*wl)[3], int64_t nwl, int64_t T, const int64_t *keep, int64_t nkeep, const char *dir,
                     int64_t *nchunk, int64_t *nblock);
/* --qmatch REF (M4's test-time quantile matching): a 256-entry map of the item's u8 CT onto the reference's distribution (the
   training items' nonzero voxels, tools/qref.py), applied to every window before its own p1/p99 normalisation; null: off */
extern const uint8_t *INFER_LUT;
/* mega infer's whole-scan arms (opt-in there: MEGA_SCANNORM=1 the windows by net_norm_hist of the scan's papyrus histogram, MEGA_NORM_FIELD=1
   the field divided out first; the old checkpoints' harness stays per window by default) */

int qmatch_lut(nt_arr *a, const int64_t o[3], const int64_t n[3], const char *ref, uint8_t lut[256]);
/* infer.c: the windows wl in order for src/stream.c: read(arg, w, 0) before window w is read and (.., 1) after (nonzero: stop), blend with each window's
   importance g and logits y (T^3; dry: no net, y meaningless) at z y x, in order, on one thread at a time; *bad set by the caller stops it */
typedef struct {
    void (*blend)(void *arg, int nth, const float *g, const float *y, int64_t z, int64_t yy, int64_t x);
    int (*read)(void *arg, int64_t w, int after);
    const _Atomic int *bad;
    int dry;
    void *arg;
} tc_hooks;
int64_t teacher_stream(const char *ckpt, nt_arr *a, const int64_t (*wl)[3], int64_t nwl, int64_t T, const tc_hooks *h);
int infer_norm_setup(nt_arr *a, const char *path, char *what, size_t n);   /* mega.c */
int infer_stream(int argc, char **argv);   /* src/stream.c: mega infer --stream */
/* infer.c: one step of the teacher on x [1][1][T][T][T] host floats, its ink logits into out (the checkpoint, torch or mega ft's .nwc,
   loaded on the first) */
void teacher_run(const char *ckpt, const float *x, int64_t T, float *out);
/* mega.c: WSM v2 on a tile, in three steps (mega wsm, mega sheetink) */
enum { WSM_ZSCORE, WSM_VILLA, WSM_NONZERO };   /* how a tile is standardised: as v2 was trained; as villa's first infer_volume.py fed it; as v3 was trained */
int wsm_tile_in(const uint8_t *u, int64_t S, int vin, float *x, float *fg, uint8_t *f96);
int wsm_tile_run(const char *ckpt, int64_t S, const float *x, const float *fg, float *bp, float *p96, float *d96, float *q96, float cs[2]);
int wsm_tile_start(const char *ckpt, int64_t S, const float *x, const float *fg, float *bp, float *p96, float *d96, float *q96, float cs[2]);   /* returns once the net is launched: x and fg are its to read, and the outputs there, once the next step is launched or nt_sync() is back */
void wsm_tile_out(int64_t S, const float *bp, float *p96, const float *d96, const float cs[2], uint8_t *b96, int16_t *p16);
int cmd_sheetink(int argc, char **argv);   /* src/sheetink.c */
int cmd_pair(int argc, char **argv);
int cmd_unet2(int argc, char **argv);   /* src/distill.c */
int cmd_feed(int argc, char **argv);
int feed_deg_init(const char *model, uint64_t seed);   /* M1's degradation (feed.c), for distill */
void feed_resample(const uint8_t *v, int64_t m, double vum, const double v_um[3], const double c_um[3], double sp, int64_t n, float *out);
void feed_resample_u8box(const uint8_t *v, int64_t m, double vum, const double v_um[3], const double c_um[3], double sp, int64_t n, uint8_t *out,
                         double *box);
void feed_degrade(float *v, int64_t n, uint64_t *rng, uint8_t *out, float *tmp);
int cmd_distill(int argc, char **argv);   /* src/distill.c */
int cmd_ft2(int argc, char **argv);       /* src/ft2.c */
int cmd_wsmtrain(int argc, char **argv);   /* src/wsmtrain.c: WSM v3 on synthetic blocks, with hints */
int cmd_wsmreal(int argc, char **argv);   /* src/wsmtrain.c: real windows for it, labelled with v3's own band and direction */
int cmd_wsmlink(int argc, char **argv);   /* src/wsmlink.c: a head on WSM v3 that points along the sheet */
int cmd_wsmcmp(int argc, char **argv);     /* src/wsmc.c: what one net's tiles changed against another's */
int cmd_wsmw(int argc, char **argv);       /* src/wsmw.c: WSM v3 told what is known, a box at window / 2 in the scroll's own field, for unwrapping */
int cmd_wsmc(int argc, char **argv);       /* src/wsmc.c: WSM v3 with hints from the tiles beside */
void wsm_ckpt2(const char *f);             /* mega.c: a .nwc over the checkpoint wsm_tile_run loads */
int cmd_ft2test(int argc, char **argv);   /* src/ft2.c: the fixed source box against the box as it is */
int cmd_infer2(int argc, char **argv);    /* src/infer2.c: the prize-legal pipeline, 9 um cubes -> sr4 -> mega2 -> ink at 9 um */
int infer2_heads(int argc, char **argv);   /* src/infer2h.c: infer2 --heads, mega2's sheet, Q and phase heads at 2.4 um */
/* writes DIR/NAME; zstd-compressed when NAME ends .zst */
int wfile(const char *dir, const char *name, const void *b, size_t n);
/* status.c: the status page's JSONL lines (see there) */
void status_open(const char *kind, const char *name);
void status_argv(int argc, char **argv);
void status_line(const char *event, const char *fmt, ...);
/* allow.c: the prize data filter (data/allowed.tsv, docs/prize-data.md): SRCS (comma-separated source IDs) -> the worst verdict;
   WHY gets the IDs that are not plainly allowed */
enum { ALLOW_OK, ALLOW_PENDING, ALLOW_LOWER, ALLOW_EXCLUDED };
int allow_check(const char *srcs, char *why, size_t wn);
const char *allow_name(int v);
/* scanstat.c: whole-scan intensity statistics from a subsample (papyrus = voxels above Otsu's threshold) and the opt-in
   low-frequency field (papyrus median per z x radius bin); cached per array. scanstat_on: MEGA_SCANNORM (default 1); field: MEGA_NORM_FIELD=1 */
enum { SS_NZ = 16, SS_NR = 12 };
typedef struct scanstat_s {
    int t;                    /* papyrus threshold: voxels > t */
    double mu, sd;            /* papyrus voxels */
    double mu0, sd0;          /* voxels > 0 (scrollsr upscale's convention) */
    int64_t h[256];           /* the papyrus histogram (subsample) */
    double cy, cx, rmax;      /* the field's axis (the array's y x centre) and radius scale */
    float f[SS_NZ * SS_NR], fmin, fmax;
    int src;                     /* from the full source scan (PATH.scanstat.txt, tools/scanstat.py): the field in its level-0 frame */
    double so[3], ssc, sh0src;   /* item voxel -> source level-0 voxel: so + v ssc; the source's depth */
} scanstat;
int scanstat_on(void);
int scanstat_field_on(void);
int scanstat_get(nt_arr *a, const char *path, scanstat *s);
/* whole-scan normalisation, mode 1 (user 12-19; docs/plan.md "Normalisation"; m2.meta.norm 1): PATH.wscan.txt, "wscan 1 MU SD NAME MODE"
   written by tools/bankstat.py --item (the item's source scan at ~37 um: native / real 9 um scans their own papyrus mu sd, items degraded
   from a 2.4 um scan its M1-degraded mu_d sd_d). mega2's input x = (u8 - MU) / SD. 0 read, -1 none / bad (printed). MEGA_WSCAN=1: ft2 uses it */
int wscan_get(const char *path, double *mu, double *sd);
int wscan_on(void);
/* whole-scan normalisation, mode 3 (12-20; m2.meta.norm 3; ft2 with MEGA_NORMMAP=1, infer2 by the checkpoint): the scan's papyrus
   z-score through one fixed affine, x = .635 z + .757 - where papyrus sat in S1's per-view z-score (medians over 124 bank views) */
int normmap_on(void);
void normmap(double *mu, double *sd);
int cmd_wscan(int argc, char **argv);
float scanstat_field(const scanstat *s, int64_t sh0, double z, double y, double x);
void scanstat_unfield_u8(const scanstat *s, int64_t sh0, const int64_t o[3], const int64_t n[3], uint8_t *u);
void scanstat_unfield_f32(const scanstat *s, int64_t sh0, const int64_t o[3], const int64_t n[3], float *u);
extern const scanstat *INFER_SS;
extern int INFER_SCAN, INFER_FIELD;
extern int64_t INFER_SH0;
extern double INFER_SNP[4];
#endif
