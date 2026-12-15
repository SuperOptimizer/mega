"""yardcheck.py ITEMDIR PRED [--png OUT.png] [--k K]: is a validation item a trustworthy yardstick? (the coordinator's check, 2026-12-15:
frag5 and ink9 score near chance while p4h scores 0.70). For the item's surface points (surf.npz) and a prediction
(ITEMDIR/pred-PRED, `mega infer`):
  - the CT along the normal (t -8..8 voxels): its mean and the fraction of points in air (below the volume's air level, the
    midpoint of the low and high modes) - the scored surface should sit in papyrus, the mean peaking near t 0;
  - the prediction's slab score (max over -k..k along the normal, fragscore's) on the label grid, and its AUC against the labels
    under 2D shifts of the label image (-48..48 grid pixels, step 4) and its flips / transposes: a mirrored or shifted label
    image scores higher at that transform; a valid one peaks at shift 0, no flip;
  - the PNG: the score image with the label outlines in red (and the best transform's in green when it is not the identity)."""
import json, subprocess, sys
import numpy as np
import zarr
from scipy.ndimage import map_coordinates, binary_dilation

d, pred = sys.argv[1], sys.argv[2]
png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
k = float(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else 2.0

def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)

S = np.load(d + "/surf.npz")
pos, nrm, ink, ij, shp = S["pos"].astype(np.float64), S["nrm"].astype(np.float64), S["ink"].astype(bool), S["ij"], tuple(int(v) for v in S["shape"])
v = zarr.open(d + "/vol9.zarr", mode="r")
lo = np.maximum(np.floor(pos.min(0)).astype(int) - 12, 0); hi = np.minimum(np.ceil(pos.max(0)).astype(int) + 13, v.shape)
ct = np.asarray(v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).astype(np.float32)
h = np.bincount(ct[ct > 0].astype(np.int64).ravel(), minlength=256)[1:].astype(np.float64)
cs = np.cumsum(h) / h.sum()
air = 0.5 * (np.searchsorted(cs, 0.05) + 1 + np.searchsorted(cs, 0.95) + 1)   # (between the low and high ends of the nonzero CT)
pl = pos - lo
print(f"{d}: {len(pos)} surface points, ink {ink.mean():.4f}; CT air level {air:.0f} (p5 {np.searchsorted(cs, 0.05) + 1}, p95 {np.searchsorted(cs, 0.95) + 1})")
ms, fa = [], []
for t in range(-8, 9):
    c = map_coordinates(ct, (pl + t * nrm).T, order=1, mode="nearest")
    ms.append(c.mean()), fa.append((c < air).mean())
print("CT mean along the normal t -8..8:", " ".join(f"{m:.0f}" for m in ms), f"(peak at t {int(np.argmax(ms)) - 8})")
print("air fraction along the normal:   ", " ".join(f"{f:.2f}" for f in fa), f"(at t 0: {fa[8]:.2f})")
j = json.load(open(f"{d}/pred-{pred}/infer.json"))
pr = np.frombuffer(subprocess.run(["zstd", "-dqc", f"{d}/pred-{pred}/ink.u8.zst"], capture_output=True, check=True).stdout, np.uint8).reshape(j["shape"])
pp = pos - np.array(j["origin"], np.float64)
sc = np.zeros(len(pos), np.float32)
for t in np.arange(-k, k + 0.25, 0.5):
    sc = np.maximum(sc, map_coordinates(pr, (pp + t * nrm).T, order=1, mode="nearest").astype(np.float32) / 255)
img = np.full(shp, np.nan, np.float32); img[ij[:, 0], ij[:, 1]] = sc
lab = np.zeros(shp, bool); lab[ij[:, 0], ij[:, 1]] = ink
print(f"AUC at k {k:g}, as is: {auc(sc, ink):.4f}")
o_ = np.argsort(sc, kind="stable"); rk = np.empty(len(sc)); rk[o_] = np.arange(1, len(sc) + 1)   # (the ranks once: every transform reuses them)
def auc_r(y):
    n1 = y.sum(); n0 = len(y) - n1
    return (rk[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
res = []
for nm, L in (("id", lab), ("flip-rows", lab[::-1]), ("flip-cols", lab[:, ::-1]), ("rot180", lab[::-1, ::-1])):
    for dy in range(-48, 49, 4):
        for dx in range(-48, 49, 4):
            Ls = np.zeros_like(L)
            ys, yd = (slice(dy, None), slice(0, shp[0] - dy)) if dy >= 0 else (slice(0, dy), slice(-dy, None))
            xs, xd = (slice(dx, None), slice(0, shp[1] - dx)) if dx >= 0 else (slice(0, dx), slice(-dx, None))
            Ls[ys, xs] = L[yd, xd]
            y = Ls[ij[:, 0], ij[:, 1]]
            if 0 < y.sum() < len(y): res.append((auc_r(y), nm, dy, dx))
res.sort(reverse=True)
idr = [r for r in res if r[1] == "id" and r[2] == 0 and r[3] == 0]
print(f"best label transform: {res[0][1]} shift ({res[0][2]}, {res[0][3]}) AUC {res[0][0]:.4f}; identity {idr[0][0] if idr else float('nan'):.4f}")
for nm in ("flip-rows", "flip-cols", "rot180"):
    b = max(r for r in res if r[1] == nm); print(f"  best {nm}: shift ({b[2]}, {b[3]}) AUC {b[0]:.4f}")
if png:
    from PIL import Image
    g = np.nan_to_num(img, nan=0.0); q = np.nanpercentile(img, 99.5) or 1
    rgb = np.repeat((np.clip(g / q, 0, 1) * 255).astype(np.uint8)[..., None], 3, 2)
    edge = binary_dilation(lab, iterations=2) & ~lab
    rgb[edge] = (255, 0, 0)
    Image.fromarray(rgb).save(png)
