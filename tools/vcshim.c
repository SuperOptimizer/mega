/* libvcshim.so: volcomp (nwc third_party/volcomp/volcomp.h) for tools/vccodec.py over ctypes */
#include "volcomp.h"
size_t vc_bound(void) { return VOLCOMP_ENCODE_BOUND; }
int vc_encode(const uint8_t *src, float q, void *dst, size_t cap, size_t *n) { return (int)volcomp_encode(src, q, dst, cap, n); }
int vc_decode(const void *enc, size_t n, uint8_t *dst, size_t cap) { return (int)volcomp_decode(enc, n, dst, cap); }
/* the stream's q (0: lossless or a mask chunk; -1: not a volcomp stream) */
float vc_stream_q(const void *enc, size_t n) { float q = 0; return volcomp_stream_q(enc, n, &q) == VOLCOMP_OK ? q : -1.0f; }
/* volcomp_deblock_ex on an assembled region (block faces at multiples of 16 from its start), masked air's zeros guarded (mega 12-19) */
void vc_deblock(uint8_t *vol, size_t nz, size_t ny, size_t nx, float q) { volcomp_deblock_ex(vol, nz, ny, nx, q, VOLCOMP_DEBLOCK_ZERO_GUARD); }
