"""fragir/irface.py FRAGDIR [--inv]: the two images tools/fragir/reg2d.py registers for a canvas fragment (prepped by fragprep.py):
fixed = the CT face (FRAGDIR/vol9.zarr sampled along the normal over t = -2..0 voxels, the exposed face, on surf.npz's grid: every
STEP-th canvas px), moving = the published IR on the same grid (box mean; --inv: inverted). Writes FRAGDIR/reg_ct.npy, reg_ir.npy;
pixel = STEP * canvas um (prep.json). 0 = outside the surface."""
import json, sys
import numpy as np
import zarr
from PIL import Image
from scipy.ndimage import map_coordinates
Image.MAX_IMAGE_PIXELS = None
D = sys.argv[1]; S = np.load(D + "/surf.npz"); P = json.load(open(D + "/prep.json")); st = P.get("pixel_step", 3)
ij, pos, nrm = S["ij"], S["pos"], S["nrm"]; h, w = (int(v) for v in S["shape"])
v9 = zarr.open(D + "/vol9.zarr", mode="r")
lo = np.maximum(np.floor(pos.min(0)).astype(int) - 4, 0); hi = np.minimum(np.ceil(pos.max(0)).astype(int) + 5, np.array(v9.shape))
f = np.zeros(len(pos), np.float32)
for z0 in range(lo[0], hi[0], 96):   # by slabs of the volume, points whose samples fall in the slab
    z1 = min(z0 + 96 + 8, hi[0]); k = np.flatnonzero((pos[:, 0] >= z0 + 4 - (z0 == lo[0]) * 4) & (pos[:, 0] < z1 - 4))
    if not len(k): continue
    blk = np.asarray(v9[z0:z1, lo[1]:hi[1], lo[2]:hi[2]]).astype(np.float32)
    for t in (-2, -1, 0):
        q = pos[k] + t * nrm[k] - np.array([z0, lo[1], lo[2]])
        f[k] += map_coordinates(blk, q.T, order=1, mode="nearest") / 3
ct = np.zeros((h, w), np.float32); ct[ij[:, 0], ij[:, 1]] = np.maximum(f, 1)
ir = np.array(Image.open(D + "/ir.png").convert("L"), np.float32)
H, W = ir.shape[0] // st, ir.shape[1] // st; irb = ir[:H * st, :W * st].reshape(H, st, W, st).mean((1, 3))
if "--inv" in sys.argv: irb = 256 - irb
im = np.zeros((h, w), np.float32); a, b = min(h, H), min(w, W); im[:a, :b] = irb[:a, :b]
m = np.zeros((h, w), bool); m[ij[:, 0], ij[:, 1]] = True; im[~m] = 0; im[m] = np.maximum(im[m], 1)
np.save(D + "/reg_ct.npy", ct); np.save(D + "/reg_ir.npy", im)
print(D, "reg images", ct.shape, "px", st * P.get("canvas_um", 3.24), "um")
