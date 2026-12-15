"""texstrat.py ITEMDIR SVDIR [--3d NAME...] [--2d TIF...]: the texture confound of predictions on one item (frag5's question). On the
item's 2D surface grid (SVDIR/sv.zarr from tools/basesurf.py: 21 layers, layer 10 the surface), the CT's local texture is its local
standard deviation (5 px and 25 px boxes of the surface layer, holes left out). Per predictor (3D: ITEMDIR/pred-NAME, the k 2 slab
max as tools/fragscore.py; 2D: a basesurf TIF, the map at the point's cell): AUC, AUC of the texture itself, the predictor's Spearman
rank correlation with the 5 px texture, and its AUC within the 25 px texture's deciles (weighted mean: the confound removed)."""
import json, subprocess, sys
import numpy as np, zarr, tifffile
from scipy.ndimage import map_coordinates, uniform_filter
from scipy.stats import spearmanr
it, svd = sys.argv[1], sys.argv[2]
a = sys.argv[3:]; m3 = []; m2 = []; cur = None
for x in a:
    if x in ("--3d", "--2d"): cur = m3 if x == "--3d" else m2
    else: cur.append(x)
S = np.load(it + "/surf.npz"); pos, nrm, ink, ij, sh = S["pos"].astype(np.float64), S["nrm"].astype(np.float64), S["ink"].astype(bool), S["ij"], tuple(S["shape"])
sv = np.asarray(zarr.open(svd + "/sv.zarr", mode="r")["0"][10]).astype(np.float64)
have = np.zeros(sh, bool); have[ij[:, 0], ij[:, 1]] = True
def lsd(w):
    n = uniform_filter(have.astype(float), w); m1 = uniform_filter(sv * have, w) / np.maximum(n, 1e-6); m2_ = uniform_filter(sv * sv * have, w) / np.maximum(n, 1e-6)
    return np.sqrt(np.maximum(m2_ - m1 * m1, 0))[ij[:, 0], ij[:, 1]]
t5, t25 = lsd(5), lsd(25)
def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
dec = np.minimum((np.argsort(np.argsort(t25)) * 10) // len(t25), 9)
print(f"{it}: texture AUC (sd5) {auc(t5, ink):.3f}  (sd25) {auc(t25, ink):.3f}; ink by sd25 decile " + " ".join(f"{ink[dec == d].mean():.3f}" for d in range(10)))
P = {}
for n in m3:
    pd = f"{it}/pred-{n}"; j = json.load(open(pd + "/infer.json"))
    pr = np.frombuffer(subprocess.run(["zstd", "-dqc", pd + "/ink.u8.zst"], capture_output=True, check=True).stdout, np.uint8).reshape(j["shape"])
    p = pos - np.array(j["origin"], float)
    P[n] = np.max([map_coordinates(pr, (p + t * nrm).T, order=1, mode="nearest") for t in np.arange(-2, 2.01, 0.5)], 0).astype(np.float32)
for f in m2:
    m = tifffile.imread(f).astype(np.float32); m = m.reshape(m.shape[-2:]); P[f.split("/")[-1].replace(".tif", "")] = m[ij[:, 0], ij[:, 1]]
for n, s in P.items():
    st = [(auc(s[dec == d], ink[dec == d]), (dec == d).sum()) for d in range(10) if 0 < ink[dec == d].sum() < (dec == d).sum()]
    print(f"  {n}: AUC {auc(s, ink):.3f}  rho(sd5) {spearmanr(s, t5).correlation:+.2f}  within sd25 deciles " + " ".join(f"{x:.3f}" for x, _ in st)
          + f"  weighted {sum(x * k for x, k in st) / sum(k for _, k in st):.3f}", flush=True)
