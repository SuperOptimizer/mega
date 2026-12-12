"""fragprep.py FRAGDIR: turns a fragment fetched by tools/fragfetch.sh into mega's validation form (fragments 5 and 6 are validation
only, never trained on).

  vol9.zarr   the fragment's 7.91 um scan resampled to the 9.362 um grid (trilinear) over the surface's bounding box grown by MARGIN
              voxels, u8 (the scan's nonzero p0.5 .. p99.9 window), zarr v2, 128^3 chunks, blosc zstd
  surf.npz    (compressed) the labelled surface on a ~9.7 um pixel grid (every 3rd pixel of the 3.24 um label image):
              pos (N, 3) z y x in vol9 voxels, nrm (N, 3) unit normals z y x, ink (N,) u8 0/1, ij (N, 2) the pixel's (row, col) in
              the subsampled grid, shape (2,) that grid's size
  prep.json   origins, sizes, scales, counts

Coordinates: the surface map (result.ppm) holds x y z and a normal per label pixel in the 3.24 um scan's voxels; affine.json maps
3.24 um voxels (x y z) to 7.91 um voxels (x y z); then 7.91 / 9.362."""
import json, sys
import numpy as np
import zarr
from numcodecs import Blosc
from PIL import Image
from scipy.ndimage import map_coordinates

Image.MAX_IMAGE_PIXELS = None
D = sys.argv[1]
STEP, MARGIN, VS9, VS79 = 3, 96, 9.362, 7.91

# the surface map
with open(D + "/result.ppm", "rb") as f:
    hdr = {}
    while True:
        ln = f.readline().decode().strip()
        if ln == "<>": break
        k, v = ln.split(":", 1); hdr[k.strip()] = v.strip()
    W, H, dim = int(hdr["width"]), int(hdr["height"]), int(hdr["dim"])
    ppm = np.fromfile(f, np.float64, W * H * dim).reshape(H, W, dim)[::STEP, ::STEP]
ink = np.array(Image.open(D + "/inklabels.png").convert("L"))[::STEP, ::STEP]
mask = np.array(Image.open(D + "/mask.png").convert("L"))[::STEP, ::STEP]
h, w = min(ppm.shape[0], ink.shape[0], mask.shape[0]), min(ppm.shape[1], ink.shape[1], mask.shape[1])
ppm, ink, mask = ppm[:h, :w], ink[:h, :w], mask[:h, :w]
ok = (mask > 127) & np.any(ppm[..., :3] != 0, -1)
ij = np.argwhere(ok)
p = ppm[ok]
xyz, n = p[:, :3], p[:, 3:6]

A = np.array(json.load(open(D + "/affine.json"))["params"])[:3]
s = VS79 / VS9
xyz9 = (xyz @ A[:, :3].T + A[:, 3]) * s
n9 = n @ A[:, :3].T
n9 /= np.maximum(np.linalg.norm(n9, axis=1, keepdims=True), 1e-9)
zyx9, nz = xyz9[:, ::-1], n9[:, ::-1]

src = zarr.open(D + "/vol79.zarr", mode="r")
r = VS9 / VS79   # 9.362 um voxel index -> 7.91 um voxel index
lo = np.maximum(np.floor(zyx9.min(0)).astype(int) - MARGIN, 0)
hi = np.minimum(np.ceil(zyx9.max(0)).astype(int) + MARGIN, np.floor((np.array(src.shape) - 1) / r).astype(int))
shape = hi - lo
# the 7.91 um block that covers it, then the window, then the resample slab by slab
b0 = np.maximum(np.floor(lo * r).astype(int) - 2, 0)
b1 = np.minimum(np.ceil(hi * r).astype(int) + 3, np.array(src.shape))
blk = src[b0[0]:b1[0], b0[1]:b1[1], b0[2]:b1[2]]
nzv = blk[blk > 0][::97]
w0, w1 = np.percentile(nzv, 0.5), np.percentile(nzv, 99.9)
out = zarr.open(D + "/vol9.zarr", mode="w", shape=tuple(int(v) for v in shape), chunks=(128, 128, 128), dtype="u1",
                compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE), zarr_format=2)
yy, xx = np.meshgrid((np.arange(shape[1]) + lo[1]) * r - b0[1], (np.arange(shape[2]) + lo[2]) * r - b0[2], indexing="ij")
for z0 in range(0, shape[0], 128):
    z1 = min(z0 + 128, shape[0])
    sl = np.empty((z1 - z0, shape[1], shape[2]), np.uint8)
    for z in range(z0, z1):
        zz = np.full(yy.shape, (z + lo[0]) * r - b0[0])
        v = map_coordinates(blk, [zz, yy, xx], order=1, mode="nearest").astype(np.float32)
        sl[z - z0] = np.clip((v - w0) / (w1 - w0) * 255 + 0.5, 0, 255).astype(np.uint8) * (v > 0)
    out[z0:z1] = sl
np.savez_compressed(D + "/surf.npz", pos=(zyx9 - lo).astype(np.float32), nrm=nz.astype(np.float32), ink=(ink[ok] > 127).astype(np.uint8),
                    ij=ij.astype(np.int32), shape=np.array([h, w], np.int32))
json.dump({"origin_zyx_9um": lo.tolist(), "shape": shape.tolist(), "scale_79_to_9": s, "window_u16": [float(w0), float(w1)],
           "points": int(ok.sum()), "ink_points": int((ink[ok] > 127).sum()), "pixel_step": STEP}, open(D + "/prep.json", "w"), indent=1)
print(D, json.load(open(D + "/prep.json")))
