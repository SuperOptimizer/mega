/* windows of synthetic blocks (wsmtrain.c), for the trainers on WSM v3 */
#ifndef WSMBLK_H
#define WSMBLK_H
#include <stdint.h>
/* u the CT [192^3], x and fg v3's input; on 96^3: hint [4], t the turn less its mean and m 1 on sound papyrus, tw the turn in the air too (NAN: none, or skip),
   b3 v3's band where mb; q v3's Q [5] where mq (real windows only: wsmtrain --real); wt the turn loss's weight of a cell; pen the loss's price of each hand; s the scale */
typedef struct { uint8_t *u; float *x, *fg, *hint, *t, *m, *b3, *mb, *tw, *q, *mq, *wt; float pen[2]; int kind, nh; double s; _Atomic int full; } win;
int wsmblk_load(const char *list, int q);   /* q 0: to train on, 1: to check on */
int wsmblk_n(int q);
const char *wsmblk_dir(int q, int i);
void wsmblk_alloc(win *w);
int wsmblk_make(win *w, int q, uint64_t seed, double lo, double hi, int one);   /* no hint; 0, or -1: an empty window, draw again */
#endif
