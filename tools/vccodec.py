"""numcodecs codec "volcomp" (zarr v2 compressor {"id": "volcomp", "q": Q}): u8 128^3 chunks through nwc's volcomp.h via
tools/libvcshim.so (built by tools/vcshim.sh). `import vccodec` registers it; then zarr.open reads volcomp arrays as nwc writes them."""
import ctypes, os
import numpy as np
from numcodecs.abc import Codec
from numcodecs.registry import register_codec

_L = ctypes.CDLL(os.environ.get("VCSHIM", os.path.join(os.path.dirname(os.path.abspath(__file__)), "libvcshim.so")))
_L.vc_bound.restype = ctypes.c_size_t
_L.vc_encode.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
_L.vc_decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
N = 128 ** 3


class Volcomp(Codec):
    codec_id = "volcomp"

    def __init__(self, q=1.0):
        self.q = float(q)

    def encode(self, buf):
        a = np.ascontiguousarray(np.frombuffer(memoryview(buf).cast("B"), dtype=np.uint8))
        if a.size != N:
            raise ValueError("volcomp: chunks are 128^3 of u8")
        cap = _L.vc_bound()
        out = np.empty(cap, np.uint8)
        n = ctypes.c_size_t(0)
        s = _L.vc_encode(a.ctypes.data, self.q, out.ctypes.data, cap, ctypes.byref(n))
        if s:
            raise RuntimeError(f"volcomp encode failed ({s})")
        return out[: n.value].tobytes()

    def decode(self, buf, out=None):
        b = np.frombuffer(memoryview(buf).cast("B"), dtype=np.uint8)
        o = np.empty(N, np.uint8)
        s = _L.vc_decode(b.ctypes.data, b.size, o.ctypes.data, N)
        if s:
            raise RuntimeError(f"volcomp decode failed ({s})")
        if out is not None:
            np.copyto(np.frombuffer(memoryview(out).cast("B"), dtype=np.uint8), o)
            return out
        return o

    def get_config(self):
        return {"id": self.codec_id, "q": self.q}


register_codec(Volcomp)
