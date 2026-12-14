"""degvol.py IN.zarr OUT.zarr [SEED] [WORKERS]: a 9.362 um volume through M1's degradation (tools/degrade.py degrade9: the
anisotropic gaussian, the intensity curve and the fitted noise; data/degmodel-v1.json) on the same grid, so targets on IN serve
OUT unchanged. For the fragments (clean 7.91 um scans resampled to 9.362 um): scroll-like inputs for M4's fine-tune.
Blocks of 256^3 with an 8-voxel halo; each block's noise is drawn from its own seed (SEED, block index)."""
import json, os, sys
import numpy as np
import zarr
from numcodecs import Blosc
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import degrade

B, H = 256, 8
IN, OUT = sys.argv[1], sys.argv[2]
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 11
NW = int(sys.argv[4]) if len(sys.argv) > 4 else 8
MODEL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/degmodel-v1.json")))

def block(job):
    i, (z, y, x) = job
    src = zarr.open(IN, mode="r"); sh = src.shape
    lo = [max(c - H, 0) for c in (z, y, x)]; hi = [min(c + B + H, n) for c, n in zip((z, y, x), sh)]
    p = np.asarray(src[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
    if not p.any():
        return
    d = degrade.degrade9(p.astype(np.float32), MODEL, np.random.default_rng([SEED, i]))
    o = [c - l for c, l in zip((z, y, x), lo)]; e = [min(B, n - c) for c, n in zip((z, y, x), sh)]
    zarr.open(OUT, mode="r+")[z:z + e[0], y:y + e[1], x:x + e[2]] = d[o[0]:o[0] + e[0], o[1]:o[1] + e[1], o[2]:o[2] + e[2]]

if __name__ == "__main__":
    src = zarr.open(IN, mode="r")
    zarr.open(OUT, mode="w", shape=src.shape, chunks=(128, 128, 128), dtype="u1", zarr_format=2,
              compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE))
    jobs = list(enumerate((z, y, x) for z in range(0, src.shape[0], B) for y in range(0, src.shape[1], B)
                          for x in range(0, src.shape[2], B)))
    with Pool(NW) as pool:
        for k, _ in enumerate(pool.imap_unordered(block, jobs)):
            if k % 50 == 0:
                print(f"degvol: {OUT}: {k}/{len(jobs)} blocks", flush=True)
    print(f"degvol: {OUT}: done, {src.shape}", flush=True)
