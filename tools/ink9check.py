"""ink9check.py ITEMDIR [ITEMDIR ...] --pred NAME[,NAME...]: is an ink9 item a valid yardstick? For each item (pooled when several,
e.g. PHerc1667's boxes), the AUC of the labels against (a) each prediction PREDDIR=ITEMDIR/pred-NAME and (b) the raw CT (vol9.zarr,
both signs), sampled at the surface points moved by
  - t voxels along the normal (-8..8): where the ink layer sits relative to the mesh (a peak off 0 = the mesh off the recto);
  - a rigid (dz, dy, dx) offset (-6..6, step 2), at the best t: a registration error between the labels and the volume.
A valid item: the AUC peaks near t 0 / offset 0 and clearly above 0.5 for the CT or a model; flat at 0.5 everywhere = no signal there."""
import json, subprocess, sys
import numpy as np
import zarr
from scipy.ndimage import map_coordinates

items, preds = [], []
i = 1
while i < len(sys.argv):
    if sys.argv[i] == "--pred": preds = sys.argv[i + 1].split(","); i += 2
    else: items.append(sys.argv[i]); i += 1

def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)

def load(d, name):
    S = np.load(d + "/surf.npz")
    if name == "ct":
        v = zarr.open(d + "/vol9.zarr", mode="r")
        lo = np.maximum(np.floor(S["pos"].min(0)).astype(int) - 16, 0); hi = np.minimum(np.ceil(S["pos"].max(0)).astype(int) + 17, v.shape)
        return S, np.asarray(v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).astype(np.float32), lo
    pd = f"{d}/pred-{name}"
    j = json.load(open(pd + "/infer.json"))
    pr = np.frombuffer(subprocess.run(["zstd", "-dqc", pd + "/ink.u8.zst"], capture_output=True, check=True).stdout, np.uint8).reshape(j["shape"])
    return S, pr.astype(np.float32), np.array(j["origin"])

for name in ["ct"] + preds:
    sets = [load(d, name) for d in items]
    y = np.concatenate([s[0]["ink"].astype(bool) for s in sets])
    def score(t, off):
        v = []
        for S, a, o in sets:
            p = S["pos"] - o + t * S["nrm"] + np.array(off, np.float32)
            v.append(map_coordinates(a, p.T, order=1, mode="nearest"))
        return np.concatenate(v)
    ts = np.arange(-8, 8.5, 1.0)
    at = [auc(score(t, (0, 0, 0)), y) for t in ts]
    dev = [abs(a - 0.5) for a in at]
    tb = float(ts[int(np.argmax(dev))])
    print(f"{name}: along the normal t -8..8: " + " ".join(f"{a:.3f}" for a in at) + f"  (peak |AUC-0.5| at t {tb:g})")
    best, grid = None, []
    for dz in range(-6, 7, 2):
        for dy in range(-6, 7, 2):
            for dx in range(-6, 7, 2):
                a = auc(score(tb, (dz, dy, dx)), y)
                grid.append(((dz, dy, dx), a))
    g0 = dict(grid)[(0, 0, 0)]
    bo, ba = max(grid, key=lambda q: abs(q[1] - 0.5))
    print(f"{name}: rigid offset at t {tb:g}: AUC at 0 {g0:.3f}, most separating {ba:.3f} at (dz, dy, dx) {bo}", flush=True)
