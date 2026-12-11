"""fragscore.py FRAGDIR PREDDIR [--k K,...] [--png OUT.png]: scores a 3D ink prediction (PREDDIR/ink.u8.zst over FRAGDIR/vol9.zarr,
from `mega infer`) against the fragment's IR ink on its surface (FRAGDIR/surf.npz, tools/fragprep.py). For each surface point the
prediction is sampled (trilinear) along the normal at offsets -k..+k voxels (step 0.5) and the maximum kept: a thin slab around the
surface (the normal's sign is not trusted, so the slab is symmetric). Prints AUC, the best F1 and F1 at p 0.5, per k; the PNG
shows prediction | IR ink on the label grid for the first k."""
import json, subprocess, sys
import numpy as np
from scipy.ndimage import map_coordinates

fd, pd = sys.argv[1], sys.argv[2]
ks = [0, 1, 2, 3, 4]
png = None
for i, a in enumerate(sys.argv):
    if a == "--k": ks = [float(v) for v in sys.argv[i + 1].split(",")]
    if a == "--png": png = sys.argv[i + 1]
S = np.load(fd + "/surf.npz")
pos, nrm, ink, ij, shp = S["pos"], S["nrm"], S["ink"].astype(bool), S["ij"], S["shape"]
j = json.load(open(pd + "/infer.json"))
pos = pos - np.array(j["origin"], np.float32)
pr = np.frombuffer(subprocess.run(["zstd", "-dqc", pd + "/ink.u8.zst"], capture_output=True, check=True).stdout, np.uint8).reshape(j["shape"])
inside = np.all((pos >= 0) & (pos <= np.array(j["shape"]) - 1), 1)

def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
def f1(pred, y):
    tp = (pred & y).sum(); return 2 * tp / max(pred.sum() + y.sum(), 1)
print(f"{fd}: {inside.sum()} of {len(pos)} surface points inside the prediction, ink {ink[inside].mean():.4f}")
first = None
for k in ks:
    best = np.zeros(len(pos), np.float32)
    for t in np.arange(-k, k + 0.25, 0.5):
        q = (pos + t * nrm).T
        best = np.maximum(best, map_coordinates(pr, q, order=1, mode="nearest").astype(np.float32) / 255)
    s, y = best[inside], ink[inside]
    ths = np.linspace(0.02, 0.98, 49)
    f1s = [f1(s > t, y) for t in ths]
    b = int(np.argmax(f1s))
    print(f"  k {k:g}: AUC {auc(s, y):.4f}  best F1 {f1s[b]:.4f} at p {ths[b]:.2f}  F1@0.5 {f1(s > 0.5, y):.4f}  predicted ink {(s > 0.5).mean():.4f}")
    if first is None: first = best
if png:
    from PIL import Image
    a = np.zeros(tuple(shp), np.uint8); b = np.zeros(tuple(shp), np.uint8)
    a[ij[:, 0], ij[:, 1]] = (first * 255).astype(np.uint8); b[ij[:, 0], ij[:, 1]] = ink * 255
    Image.fromarray(np.concatenate([a, b], 1)).save(png)
