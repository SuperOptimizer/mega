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
/* infer.c: one step of the teacher on x [1][1][T][T][T] host floats, its ink logits into out (the checkpoint, torch or mega ft's .nwc,
   loaded on the first) */
void teacher_run(const char *ckpt, const float *x, int64_t T, float *out);
int cmd_pair(int argc, char **argv);
int cmd_feed(int argc, char **argv);
/* writes DIR/NAME; zstd-compressed when NAME ends .zst */
int wfile(const char *dir, const char *name, const void *b, size_t n);
/* status.c: the status page's JSONL lines (see there) */
void status_open(const char *kind, const char *name);
void status_argv(int argc, char **argv);
void status_line(const char *event, const char *fmt, ...);
#endif
