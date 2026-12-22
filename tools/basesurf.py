"""basesurf.py ITEMDIR CKPT OUT [NAME]: scores scrollprize/ink_9um's hybrid_3d2d (a surface-volume model: 21 layers -> 2D ink) on one
harness item. The item's surface (ITEMDIR/surf.npz: points on a 2D label grid with normals) is rendered into a 21-layer surface
volume from ITEMDIR/vol9.zarr (trilinear at offsets -10..+10 voxels along the normal, layer 10 the surface), written as an OME-Zarr
level 0 (OUT/sv.zarr/0, [21][H][W] u8), and the model's own inference (villa merge-ink-pipelines 47a9c37 koine_machines.inference.infer,
from the staged copy KOINE, CPU, both layer directions) predicts the 2D map; each point's score is the map at its grid cell. Prints
the AUC per direction and for their mean (the harness doesn't trust the normal's sign). Needs a 2D grid (p4h's points have none)."""
import json, os, subprocess, sys
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np, zarr
from scipy.ndimage import map_coordinates
import tifffile

item, ck, out = sys.argv[1:4]
name = sys.argv[4] if len(sys.argv) > 4 else os.path.basename(item.rstrip("/"))
K = os.environ.get("KOINE", MEGA_DATA + "/hf/src-koine-47a9c37/ink-detection")
os.makedirs(out, exist_ok=True)
S = np.load(item + "/surf.npz")
pos, nrm, ink, ij, sh = S["pos"].astype(np.float64), S["nrm"].astype(np.float64), S["ink"].astype(bool), S["ij"], tuple(S["shape"])
if min(sh) < 2: sys.exit(f"{name}: no 2D grid (shape {sh})")
svp = out + "/sv.zarr"
if not os.path.exists(svp + "/0"):
    V = zarr.open(item + "/vol9.zarr", mode="r")
    lo = np.maximum(np.floor(pos.min(0) - 12).astype(int), 0); hi = np.minimum(np.ceil(pos.max(0) + 12).astype(int), np.array(V.shape))
    vol = np.asarray(V[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).astype(np.float32)
    sv = np.zeros((21,) + sh, np.uint8)
    for d in range(-10, 11):
        q = (pos + d * nrm - lo).T
        sv[d + 10][ij[:, 0], ij[:, 1]] = np.clip(np.rint(map_coordinates(vol, q, order=1, mode="nearest")), 0, 255).astype(np.uint8)
    g = zarr.open_group(svp, mode="w")
    g.create_array(name="0", data=sv, chunks=(21, 256, 256))
    g.attrs["multiscales"] = [{"version": "0.4", "axes": [{"name": a, "type": "space"} for a in "zyx"],
                               "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]}]}]
tag = os.path.basename(os.path.dirname(ck)) + "-" + os.path.basename(ck).split(".")[0]
tif = f"{out}/{tag}.tif"
env = dict(os.environ, PYTHONPATH=K, CUDA_VISIBLE_DEVICES=os.environ.get("BASE_GPU", ""))
outs = [f"{out}/{tag}-{d}.tif" for d in ("forward", "reverse")]
if not all(os.path.exists(o) for o in outs):
    r = subprocess.run([sys.executable, "-m", "koine_machines.inference.infer", svp, ck, tif, "--direction", "both", "--num-workers", "0",
                        "--batch-size", "8"], env=env, capture_output=True, text=True)
    made = sorted(f for f in os.listdir(out) if f.startswith(tag) and f.endswith(".tif"))
    if r.returncode or not made:
        sys.exit(f"{name}: infer failed ({r.returncode}):\n{r.stderr[-3000:]}")
    if not os.path.exists(f"{out}/{tag}-forward.tif") and os.path.exists(tif): os.rename(tif, f"{out}/{tag}-forward.tif")   # (the CLI: TIF, TIF_reverse)
    if os.path.exists(f"{out}/{tag}_reverse.tif"): os.rename(f"{out}/{tag}_reverse.tif", f"{out}/{tag}-reverse.tif")

def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
sc = {}
for d in ("forward", "reverse"):
    m = tifffile.imread(f"{out}/{tag}-{d}.tif").astype(np.float32)
    m = m.reshape(m.shape[-2:]) if m.ndim > 2 else m
    sc[d] = m[ij[:, 0], ij[:, 1]]
sc["mean"] = (sc["forward"] + sc["reverse"]) / 2
print(f"{name} {tag}: " + "  ".join(f"{k} AUC {auc(v, ink):.4f}" for k, v in sc.items()) + f"  (points {len(ink)}, ink {ink.mean():.4f})")
