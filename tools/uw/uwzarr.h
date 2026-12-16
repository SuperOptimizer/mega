/* uwzarr.h: the few zarr calls of the uw tools, on nwc's reader (nt_arr: v2 / v3, sharded, blosc / volcomp). Reads are u8. */
#pragma once
#include "nt_data.h"
#include <stdint.h>
#include <stdlib.h>
typedef struct { nt_arr *a; int64_t shape[3]; } zarr;
static inline zarr *zarr_open(const char *path)
{
    nt_arr *a = nt_arr_open(path);
    if (!a) return nullptr;
    zarr *z = malloc(sizeof *z);
    z->a = a, nt_arr_shape(a, z->shape), nt_arr_cache(a, (int64_t)1 << 30);
    return z;
}
static inline const int64_t *zarr_shape(const zarr *z) { return z->shape; }
static inline int zarr_read(zarr *z, const int64_t lo[3], const int64_t n[3], void *dst)   /* outside the array: 0 */
{
    const int64_t c[6] = {lo[0], lo[1], lo[2], n[0], n[1], n[2]};
    return nt_arr_read(z->a, c, NT_D_U8, dst);
}
static inline void zarr_close(zarr *z)
{
    if (z) nt_arr_close(z->a), free(z);
}
