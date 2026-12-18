/* libvcshim.so: volcomp (nwc third_party/volcomp/volcomp.h) for tools/vccodec.py over ctypes */
#include "volcomp.h"
size_t vc_bound(void) { return VOLCOMP_ENCODE_BOUND; }
int vc_encode(const uint8_t *src, float q, void *dst, size_t cap, size_t *n) { return (int)volcomp_encode(src, q, dst, cap, n); }
int vc_decode(const void *enc, size_t n, uint8_t *dst, size_t cap) { return (int)volcomp_decode(enc, n, dst, cap); }
