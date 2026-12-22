"""fragir/p343prep.py DST: PHerc0343P's published IR (dl.ash2txt fragments/PHerc0343P/paths/2um_front_surface/343P_{ir,inklabels,mask}.png,
a canvas of its own) onto the CT, as a fragment for tools/fragprep.py + irtarget.py.

Ported from ufsm2's fragir (ufsm is deprecated): its reg2d registered that label canvas
to the published front-surface mesh (open-data PHerc0343P/segments/20250511003658, on the 2.215 um scan 20260304131111) by
coarse-to-fine tile NCC of the canvas face against the CT's (residual p50 12.8 um, p90 27.7 um); its map (p343/MAP.npz: dz, dx on a
16-px grid of level-2 px, the matched tiles) and the mesh (src/PHerc0343P-2.215um-111keV/tifxyz_raw) are used here as they are.
warp_label.py's inverse map, re-done for every STEP-th mesh-canvas pixel: the label canvas's IR, labels and mask are sampled there;
the mesh gives the position (2.215 um level-0 voxels, x y z) and the normal (du x dv).
Writes DST/surfsrc.npz (xyz, nrm, ink, mask, ir, ij, shape: fragprep's input in place of result.ppm and the pngs), DST/fetch.json
(the CT: the 2.215 um scan's level 2, 8.86 um) and fetches that level's chunks near the surface into DST/volsrc.zarr.
  p343prep.py DST [MAP.npz]   (default map: p343/map_mesh.npz; checked against fragir's own warped labels, src/.../inklabels_raw.tif)"""
import json, os, subprocess, sys
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage as ndi

Image.MAX_IMAGE_PIXELS = None
F = os.environ.get("FRAGIR", MEGA_DATA + "/fragir")
DST = sys.argv[1]; MAPF = sys.argv[2] if len(sys.argv) > 2 else f"{F}/p343/map_mesh.npz"
MESH = f"{F}/src/PHerc0343P-2.215um-111keV/tifxyz_raw"
U = "https://dl.ash2txt.org/fragments/PHerc0343P/paths/2um_front_surface"
CT = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr"
STEP, LV, UM = 4, 2, 2.215
os.makedirs(DST + "/volsrc.zarr", exist_ok=True)
for n in ["ir", "inklabels", "mask"]:
    p = f"{DST}/343P_{n}.png"
    if not os.path.exists(p): subprocess.run(["curl", "-sfL", "--retry", "3", "-o", p, f"{U}/343P_{n}.png"], check=True)
def chan(p):
    a = np.array(Image.open(p)); return a if a.ndim == 2 else (a[..., 3] if a[..., :3].max() == 0 else a[..., :3].max(-1))
IR = np.array(Image.open(f"{DST}/343P_ir.png").convert("L"), np.float32); LB = chan(f"{DST}/343P_inklabels.png"); MK = chan(f"{DST}/343P_mask.png")
meta = json.load(open(MESH + "/meta.json")); sc = meta["scale"][0]
G = np.stack([tifffile.imread(f"{MESH}/{a}.tif") for a in "xyz"], -1).astype(np.float64); okg = G[..., 0] > 0
H = int(round((G.shape[0] - 1) / sc)) + 1; W = int(round((G.shape[1] - 1) / sc)) + 1
mp = np.load(MAPF)
# warp_label's inverse of (v, u) -> (v + dz, u + dx), level-2 px, on a 16 px grid of the mesh canvas (level 2)
rs = np.arange(0, H / 4 + 16, 16.0); cs = np.arange(0, W / 4 + 16, 16.0); R, Cc = np.meshgrid(rs, cs, indexing="ij"); v = R.copy(); u = Cc.copy()
def Dm(v, u): return ndi.map_coordinates(mp["dz"], [v / 16, u / 16], order=1, mode="nearest"), ndi.map_coordinates(mp["dx"], [v / 16, u / 16], order=1, mode="nearest")
for _ in range(12): dz, dx = Dm(v, u); v = R - dz; u = Cc - dx
Hc, Wc = LB.shape[:2]
conf = np.zeros((Hc // 4 + 1, Wc // 4 + 1), np.float32)
for t in mp["tiles"]: conf[max(int(t[0]) - 64, 0):int(t[0]) + 64, max(int(t[1]) - 64, 0):int(t[1]) + 64] = 1
conf = ndi.binary_closing(conf > 0, iterations=24)
# every STEP-th mesh-canvas pixel
r0, c0 = np.meshgrid(np.arange(0, H, STEP, dtype=np.float32), np.arange(0, W, STEP, dtype=np.float32), indexing="ij")
r2 = (r0 + 0.5) / 4 - 0.5; c2 = (c0 + 0.5) / 4 - 0.5
v2 = ndi.map_coordinates(v, [r2 / 16, c2 / 16], order=1, mode="nearest"); u2 = ndi.map_coordinates(u, [r2 / 16, c2 / 16], order=1, mode="nearest")
vf = (v2 + 0.5) * 4 - 0.5; uf = (u2 + 0.5) * 4 - 0.5
irw = ndi.map_coordinates(IR, [vf, uf], order=1, mode="constant", cval=0)
lbw = ndi.map_coordinates(LB.astype(np.float32), [vf, uf], order=1, mode="constant", cval=0)
mkw = ndi.map_coordinates(MK.astype(np.float32), [vf, uf], order=0, mode="constant", cval=0)
cw = ndi.map_coordinates(conf.astype(np.float32), [v2, u2], order=0, mode="constant", cval=0) > 0
# the mesh: positions and normals at those pixels (grid coords = canvas px * scale)
gr, gc = r0 * sc, c0 * sc
okm = ndi.map_coordinates(ndi.binary_erosion(okg, iterations=1).astype(np.float32), [gr, gc], order=0) > 0
xyz = np.stack([ndi.map_coordinates(G[..., k], [gr, gc], order=1) for k in range(3)], -1)
nn = np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0)); nn /= np.linalg.norm(nn, axis=-1, keepdims=True) + 1e-12
N = np.stack([ndi.map_coordinates(nn[..., k], [gr, gc], order=1) for k in range(3)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
ok = okm & cw & (mkw > 127)
ij = np.argwhere(ok)
# check: fragir's own warped labels (full mesh canvas) at the same pixels
ref = tifffile.imread(f"{F}/src/PHerc0343P-2.215um-111keV/inklabels_raw.tif")
rr = np.minimum(r0[ok].astype(int), ref.shape[0] - 1); cc = np.minimum(c0[ok].astype(int), ref.shape[1] - 1)
agree = float(((ref[rr, cc] > 127) == (lbw[ok] > 127)).mean())
np.savez_compressed(DST + "/surfsrc.npz", xyz=xyz[ok].astype(np.float32), nrm=N[ok].astype(np.float32), ink=(lbw[ok] > 127).astype(np.uint8),
                    ir=np.clip(irw[ok], 0, 255).astype(np.uint8), ij=ij.astype(np.int32), shape=np.array(r0.shape, np.int32),
                    irimg=np.clip(irw, 0, 255).astype(np.uint8), maskimg=((mkw > 127) & ok).astype(np.uint8))
json.dump({"volpkg": CT, "level": LV, "scale": 2 ** LV, "um": UM, "pixel_um": UM * STEP, "map": MAPF, "mesh": MESH}, open(DST + "/fetch.json", "w"), indent=1)
print(f"mesh canvas {W} x {H}, every {STEP}th px: {int(ok.sum())} surface points, ink {float((lbw[ok] > 127).mean()):.4f}, "
      f"labels agree with fragir's warp at {agree:.4f}", flush=True)
# the CT's level-2 chunks within 2 chunks of the surface
subprocess.run(["curl", "-sf", "--retry", "3", "-o", f"{DST}/volsrc.zarr/.zarray", f"{CT}/{LV}/.zarray"], check=True)
za = json.load(open(f"{DST}/volsrc.zarr/.zarray")); ch = np.array(za["chunks"]); shp = np.array(za["shape"])
zyx = xyz[ok][::16, ::-1] / 2 ** LV
c = np.unique(np.floor(zyx / ch).astype(int), axis=0); keys = set()
for d in np.array(np.meshgrid(*[[-2, -1, 0, 1, 2]] * 3, indexing="ij")).reshape(3, -1).T:
    for k in c + d:
        if np.all(k >= 0) and np.all(k * ch < shp): keys.add(tuple(int(x) for x in k))
todo = [k for k in sorted(keys) if not os.path.exists(f"{DST}/volsrc.zarr/{k[0]}/{k[1]}/{k[2]}")]
for k in todo: os.makedirs(f"{DST}/volsrc.zarr/{k[0]}/{k[1]}", exist_ok=True)
print(f"{len(keys)} chunks near the surface, {len(todo)} to fetch", flush=True)
xa = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c", f'curl -sfL --retry 3 -o "{DST}/volsrc.zarr/{{}}.part" "{CT}/{LV}/{{}}" && '
                       f'mv "{DST}/volsrc.zarr/{{}}.part" "{DST}/volsrc.zarr/{{}}" || rm -f "{DST}/volsrc.zarr/{{}}.part"'], stdin=subprocess.PIPE, text=True)
xa.communicate("\n".join(f"{a}/{b}/{c_}" for a, b, c_ in todo))
print("done")
