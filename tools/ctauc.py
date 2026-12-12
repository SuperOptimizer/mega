"""ctauc.py ITEMDIR... : the trivial baseline: AUC of the raw CT, mean over a slab along the normal (t in [a, b]), against the ink labels"""
import sys, numpy as np, zarr
from scipy.ndimage import map_coordinates
def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
for d in sys.argv[1:]:
    S = np.load(d + "/surf.npz"); v = zarr.open(d + "/vol9.zarr", mode="r")
    rng = np.random.default_rng(0); i = rng.choice(len(S["pos"]), min(300000, len(S["pos"])), replace=False)
    p, n, y = S["pos"][i], S["nrm"][i], S["ink"][i].astype(bool)
    lo = np.maximum(np.floor(p.min(0)).astype(int) - 10, 0); hi = np.minimum(np.ceil(p.max(0)).astype(int) + 10, np.array(v.shape))
    vol = v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32); p = p - lo
    out = []
    for a, b in [(-5, -1), (-3, 0), (-1, 1), (0, 3), (1, 4)]:
        s = np.mean([map_coordinates(vol, (p + t * n).T, order=1) for t in range(a, b + 1)], 0)
        out.append(f"[{a:+d},{b:+d}] {auc(s, y):.3f}")
    print(d, "CT-slab AUC:", "  ".join(out))
