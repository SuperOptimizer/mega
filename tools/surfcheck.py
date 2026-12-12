"""surfcheck.py FRAGDIR: is the harness surface on the papyrus? Mean vol9 intensity along the normal at offsets -8..8 (9 um voxels)
over a random 200k of the surface points, and the same for ink vs no-ink points"""
import sys, numpy as np, zarr
from scipy.ndimage import map_coordinates
d = sys.argv[1]; S = np.load(d + "/surf.npz"); v = zarr.open(d + "/vol9.zarr", mode="r")
rng = np.random.default_rng(0); i = rng.choice(len(S["pos"]), 200000, replace=False)
p, n, ink = S["pos"][i], S["nrm"][i], S["ink"][i].astype(bool)
lo = np.maximum(np.floor(p.min(0)).astype(int) - 10, 0); hi = np.minimum(np.ceil(p.max(0)).astype(int) + 10, np.array(v.shape))
vol = v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32); p = p - lo
print("t   all    ink    noink")
for t in range(-8, 9):
    s = map_coordinates(vol, (p + t * n).T, order=1)
    print(f"{t:+d} {s.mean():6.1f} {s[ink].mean():6.1f} {s[~ink].mean():6.1f}")
