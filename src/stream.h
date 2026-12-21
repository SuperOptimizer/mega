/* stream.c's fetcher, chunk files and helpers, for the programs that walk a scan in rows of windows (stream.c, sheetink.c) */
#ifndef STREAM_H
#define STREAM_H
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include "nt_data.h"

enum { NONE, LOADING, READY, ABSENT, FAILED, REMOVED };
enum { FT = 4, AHEAD = 10 };   /* a URL: rows of windows fetched at once (a curl each), rows ahead of the one being blended */
enum { BZ = 8, BYX = 64, C = 128, B3 = BZ * BYX * BYX, NTH = 16 };
static inline int64_t mn(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t mx(int64_t a, int64_t b) { return a > b ? a : b; }

typedef struct {
    /* the run */
    char dir[1024];
    int64_t sh[3], T, ng[3], *pos[3];   /* the array; the tile; the whole array's window grid */
    int64_t z0, z1, iz0, iz1;           /* this pass: voxels [z0, z1), whole chunks; the window layers [iz0, iz1) that touch it */
    int64_t nbz, nby, nbx, nc[3];
    int dry;
    float vq;                           /* 0: zstd; else volcomp's q */
    float *g;
    uint8_t *ran;                       /* [iz1 - iz0][ny][nx] */
    int64_t cur;                        /* the last window blended, in the pass's order */
    const int64_t (*wl)[3];
    /* the sums: tab[bz - z0 / BZ] (made on first touch) [by * nbx + bx] */
    float ***tab, **fre;
    int64_t nfre, nblk, pblk;
    pthread_mutex_t mu;
    int64_t *front;                     /* per block row by: blocks of z below this are finished */
    uint8_t **stg;                      /* u8 chunks being filled [cz - z0 / C][cy][cx], and their voxels covered */
    int32_t *cov;
    uint8_t *cvc;                       /* coverage codes of this pass's chunks */
    atomic_llong nstg, pstg, nwrit, bout;
    int64_t ldone, wdone, stage_iz;     /* chunk layers finished; window layers recorded */
    int fcov, fwin, flay;
    atomic_int bad;
    double tret;
    /* the fetcher (a URL) */
    int http, absent;
    char url[1024], cache[1100], sep;
    int64_t cch[3], cnc[3];
    int shd;                            /* a sharded v3 level: cch are its shards' inner chunks, each fetched by its byte range */
    int64_t sm[3], sn[3];               /* the inner chunks in a shard and the shards, an axis */
    uint64_t **six;                     /* the shards' indices (offset, bytes a chunk), as they are needed; NOSHARD: the server has none */
    pthread_mutex_t ixmu;
    pthread_t fth[FT];
    int64_t fnext, ftake;               /* the next row to give a thread; the next to take its chunks */
    uint8_t *fdone;                     /* rows fetched, in any order; frow: all below it */
    pthread_cond_t fcv;
    int64_t frow, crow;                 /* rows fetched; the row being blended */
    uint8_t *st, *gone;                 /* the chunks' states [cz cy cx]; [cz cy] removed */
    int64_t dbytes, dpeak, nget, bget;
    int fquit, ttook;
    _Atomic int64_t asked;              /* the last row a reader asked for */
    double twait;
    const uint8_t *use;                 /* null, or the pass's windows that will be read (the others' chunks are not fetched) */
    const uint8_t *lcv;                 /* the layers' thread: the pass's coverage codes, layers finished to lto */
    int64_t lto;
    int lquit;
    pthread_t lth;
    pthread_cond_t lcond;
    double tsync;
    _Atomic int64_t nstall;             /* downloads that stood still, killed and asked for again */
} strm;
/* a line a minute on what has moved (MEGA_BEAT: seconds, 0 none), and a warning when nothing has: say writes the program's own part to b and
   returns a number that grows with its work */
typedef struct {
    strm *s;
    const char *prog;
    int64_t (*say)(void *arg, char *b, size_t n);
    void *arg;
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int quit, on;
} beat;
typedef struct { strm *s; int id; } fjob;

void par(int64_t n, int nth, void (*fn)(int64_t, void *), void *arg);   /* fn(i, arg) for i in [0, n) on nth threads, taken in turn */
int put_file(const char *path, const void *b, size_t n);                /* whole or not at all */
int http_open(strm *s, const char *url);                                /* s->url, cache, sep, absent; the cache holds .zarray after it */
void http_forget(strm *s);
/* the fetcher's threads (arg a malloc'd fjob): the chunks under the rows of windows (T x T x the whole x), AHEAD rows ahead of s->crow */
void *fetch_main(void *arg);
int on_read(void *s, int64_t w, int after);                             /* before and after window w is read: waits for its chunks, checks them */
void drop_chunks(strm *s, int64_t A, int64_t B, int64_t Y);             /* the cached chunks below z A, and those below z B and y Y */
int check_copy(nt_arr *a, const char *zarr, const char *url, const int64_t sh[3], int64_t z0, int64_t z1, int force);
void beat_start(beat *b, strm *s, const char *prog, int64_t (*say)(void *, char *, size_t), void *arg);
void beat_stop(beat *b);
/* finished chunk layers made to last and marked behind the run: start (cvc the pass's codes, 2 and 3 written), the layers below k are done, wait for all */
int layers_start(strm *s, const uint8_t *cvc);
void layers_done(strm *s, int64_t k);
void layers_end(strm *s);
int sha256(const char *path, char out[65]);
int open_map(const strm *s, const char *nm, int64_t n);
int slurp(const char *cmd_or_path, int cmd, char *b, size_t n);
#endif
