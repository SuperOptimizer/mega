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
import json, os, sys
import numpy as np
import zarr
from numcodecs import Blosc
from PIL import Image
from scipy.ndimage import map_coordinates

Image.MAX_IMAGE_PIXELS = None
D = sys.argv[1]
STEP, MARGIN, VS9, VS79 = 3, 96, 9.362, 7.91
# fragments fetched by tools/fragfetchir.py: the CT is a pyramid level of the surface map's own scan (DST/fetch.json): no affine,
# the source voxel 3.24 um x 2^level
FJ = json.load(open(D + "/fetch.json")) if os.path.exists(D + "/fetch.json") else None
if FJ: VS79 = FJ.get("um", 3.24) * FJ["scale"]

# the surface map: result.ppm + the canvas pngs, or (tools/fragir/p343prep.py) surfsrc.npz: points already picked on a grid of the
# mesh canvas, with the canvas images written here as the pngs irtarget.py reads
CANVAS_UM = 3.24
if os.path.exists(D + "/surfsrc.npz"):
    SS = np.load(D + "/surfsrc.npz"); STEP = 1; CANVAS_UM = FJ["pixel_um"]
    ij = SS["ij"]; h, w = (int(v) for v in SS["shape"]); xyz, n = SS["xyz"].astype(np.float64), SS["nrm"].astype(np.float64)
    ok = np.zeros((h, w), bool); ok[ij[:, 0], ij[:, 1]] = True
    ink = np.zeros((h, w), np.uint8); ink[ij[:, 0], ij[:, 1]] = SS["ink"] * 255
    ir = SS["irimg"]; mask = SS["maskimg"] * 255
    for nm, a in (("ir", ir), ("mask", mask), ("inklabels", ink)): Image.fromarray(a.astype(np.uint8)).save(f"{D}/{nm}.png")
else:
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
    ir = np.array(Image.open(D + "/ir.png").convert("L"))[::STEP, ::STEP] if os.path.exists(D + "/ir.png") else None
    mask = np.array(Image.open(D + "/mask.png").convert("L"))[::STEP, ::STEP]
    h, w = min(ppm.shape[0], ink.shape[0], mask.shape[0]), min(ppm.shape[1], ink.shape[1], mask.shape[1])
    ppm, ink, mask = ppm[:h, :w], ink[:h, :w], mask[:h, :w]
    if ir is not None: ir = ir[:h, :w]
    ok = (mask > 127) & np.any(ppm[..., :3] != 0, -1)
    ij = np.argwhere(ok)
    p = ppm[ok]
    xyz, n = p[:, :3], p[:, 3:6]

A = np.hstack([np.eye(3) / FJ["scale"], np.zeros((3, 1))]) if FJ else np.array(json.load(open(D + "/affine.json"))["params"])[:3]
s = VS79 / VS9
xyz9 = (xyz @ A[:, :3].T + A[:, 3]) * s
n9 = n @ A[:, :3].T
n9 /= np.maximum(np.linalg.norm(n9, axis=1, keepdims=True), 1e-9)
zyx9, nz = xyz9[:, ::-1], n9[:, ::-1]

src = zarr.open(D + ("/volsrc.zarr" if FJ else "/vol79.zarr"), mode="r")
r = VS9 / VS79   # 9.362 um voxel index -> 7.91 um voxel index
lo = np.maximum(np.floor(zyx9.min(0)).astype(int) - MARGIN, 0)
hi = np.minimum(np.ceil(zyx9.max(0)).astype(int) + MARGIN, np.floor((np.array(src.shape) - 1) / r).astype(int))
shape = hi - lo
# the source rows that cover it, read slab by slab (a fragment's bounding box can be tens of GB at the source's resolution)
b0 = np.maximum(np.floor(lo * r).astype(int) - 2, 0)
b1 = np.minimum(np.ceil(hi * r).astype(int) + 3, np.array(src.shape))
smp = []
for z in np.linspace(b0[0], b1[0] - 1, 12).astype(int):   # the window from 12 source slices
    a = src[z, b0[1]:b1[1], b0[2]:b1[2]]; smp.append(a[a > 0][::31])
nzv = np.concatenate(smp)
w0, w1 = np.percentile(nzv, 0.5), np.percentile(nzv, 99.9)
out = zarr.open(D + "/vol9.zarr", mode="w", shape=tuple(int(v) for v in shape), chunks=(128, 128, 128), dtype="u1",
                compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE), zarr_format=2)
yy, xx = np.meshgrid((np.arange(shape[1]) + lo[1]) * r - b0[1], (np.arange(shape[2]) + lo[2]) * r - b0[2], indexing="ij")
for z0 in range(0, shape[0], 128):
    z1 = min(z0 + 128, shape[0])
    s0 = max(int(np.floor((z0 + lo[0]) * r)) - 1, b0[0]); s1 = min(int(np.ceil((z1 - 1 + lo[0]) * r)) + 2, b1[0])
    blk = src[s0:s1, b0[1]:b1[1], b0[2]:b1[2]]
    sl = np.empty((z1 - z0, shape[1], shape[2]), np.uint8)
    for z in range(z0, z1):
        zz = np.full(yy.shape, (z + lo[0]) * r - s0)
        v = map_coordinates(blk, [zz, yy, xx], order=1, mode="nearest").astype(np.float32)
        sl[z - z0] = np.clip((v - w0) / (w1 - w0) * 255 + 0.5, 0, 255).astype(np.uint8) * (v > 0)
    out[z0:z1] = sl
np.savez_compressed(D + "/surf.npz", pos=(zyx9 - lo).astype(np.float32), nrm=nz.astype(np.float32), ink=(ink[ok] > 127).astype(np.uint8),
                    ij=ij.astype(np.int32), shape=np.array([h, w], np.int32), **({"ir": ir[ok].astype(np.uint8)} if ir is not None else {}))
json.dump({"origin_zyx_9um": lo.tolist(), "shape": shape.tolist(), "scale_79_to_9": s, "window_u16": [float(w0), float(w1)],
           "points": int(ok.sum()), "ink_points": int((ink[ok] > 127).sum()), "pixel_step": STEP, "canvas_um": CANVAS_UM}, open(D + "/prep.json", "w"), indent=1)
print(D, json.load(open(D + "/prep.json")))
