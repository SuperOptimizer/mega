"""fragdiag.py NAME=ITEMDIR[,ITEMDIR...] ... --pred P[,P...]: why a model is anti-correlated with an item's labels. Per item (dirs pooled):
  (a) along the normal t -8..8: the CT mean at ink / no-ink points (in units of the item's papyrus-to-air contrast), the CT's AUC and
      each prediction's AUC and mean at ink / no-ink: where the model fires against where the CT's ink signal sits;
  (b) ink density: (CT ink - CT no-ink) / contrast at the CT's best t on the papyrus side: ink denser (> 0) or lighter (< 0) than papyrus;
  (c) the surface's height: each point's boundary t (where the CT along the normal first falls below the papyrus/air midpoint) and its
      AUC against the labels (ink on a raised / sunk surface); each prediction's rank correlation with the boundary t and the CT, and its
      AUC within boundary-t strata (the label-vs-texture confound removed)."""
import json, subprocess, sys
import numpy as np
import zarr
from scipy.ndimage import map_coordinates
from scipy.stats import spearmanr

args = sys.argv[1:]; preds = []
if "--pred" in args: i = args.index("--pred"); preds = args[i + 1].split(","); args = args[:i] + args[i + 2:]
MAXP = 600000
def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
def vol(d, name):
    if name == "ct":
        v = zarr.open(d + "/vol9.zarr", mode="r"); return v, np.zeros(3)
    pd = f"{d}/pred-{name}"; j = json.load(open(pd + "/infer.json"))
    return np.frombuffer(subprocess.run(["zstd", "-dqc", pd + "/ink.u8.zst"], capture_output=True, check=True).stdout, np.uint8).reshape(j["shape"]), np.array(j["origin"], float)
T = np.arange(-8, 9)
for spec in args:
    nm, dirs = spec.split("=", 1)
    Y, P = [], {k: [] for k in ["ct"] + preds}
    for d in dirs.split(","):
        S = np.load(d + "/surf.npz"); pos, nrm, ink = S["pos"].astype(np.float64), S["nrm"].astype(np.float64), S["ink"].astype(bool)
        if len(pos) > MAXP: k = np.random.default_rng(0).choice(len(pos), MAXP, replace=False); pos, nrm, ink = pos[k], nrm[k], ink[k]
        lo = np.maximum(np.floor((pos - 10).min(0)).astype(int), 0)
        for name in ["ct"] + preds:
            a, o = vol(d, name)
            if name == "ct":
                hi = np.minimum(np.ceil((pos + 10).max(0)).astype(int), a.shape); a = np.asarray(a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]); o = lo.astype(float)
            P[name].append(np.stack([map_coordinates(a, (pos - o + t * nrm).T, order=1, mode="nearest").astype(np.float32) for t in T], 1))
        Y.append(ink)
    y = np.concatenate(Y); C = np.concatenate(P["ct"])
    pap, air = np.percentile(C[:, :6].mean(1), 50), np.percentile(C[:, -4:].mean(1), 50); con = max(pap - air, 1)
    print(f"== {nm}: {len(y)} points, ink {y.mean():.3f}; papyrus level {pap:.0f}, air {air:.0f} (t -8..-3 / +5..+8 medians)")
    ci, cn = C[y].mean(0), C[~y].mean(0)
    print("  t:             " + " ".join(f"{t:6d}" for t in T))
    print("  CT ink-noink:  " + " ".join(f"{(a - b) / con:+6.3f}" for a, b in zip(ci, cn)) + "   (/ contrast)")
    print("  CT AUC:        " + " ".join(f"{auc(C[:, j], y):6.3f}" for j in range(len(T))))
    cj = int(np.argmax(np.abs([auc(C[:, j], y) - 0.5 for j in range(8)])))   # papyrus side t <= -1
    print(f"  (b) ink density at t {T[cj]}: {(ci[cj] - cn[cj]) / con:+.3f} of the papyrus/air contrast ({'denser' if ci[cj] > cn[cj] else 'lighter'} than papyrus)")
    mid = (pap + air) / 2; below = C < mid
    tb = np.where(below.any(1), T[np.argmax(below, 1)], 9).astype(float)
    print(f"  (c) boundary t: ink mean {tb[y].mean():+.2f}, no-ink {tb[~y].mean():+.2f}; AUC of boundary t {auc(tb + 1e-3 * np.random.default_rng(1).random(len(tb)), y):.3f}")
    for name in preds:
        M = np.concatenate(P[name]) / 255.0; sl = M[:, 6:11].max(1)   # (the harness's k 2 slab: t -2..2)
        print(f"  {name}: AUC by t " + " ".join(f"{auc(M[:, j], y):6.3f}" for j in range(len(T))) + f"  slab {auc(sl, y):.3f}")
        print(f"  {name}: mean ink / no-ink by t " + " ".join(f"{M[y, j].mean():.2f}/{M[~y, j].mean():.2f}" for j in range(4, 13, 2)) + " (t -4 -2 0 2 4)")
        rs = lambda u: spearmanr(sl, u).statistic
        print(f"  {name}: rank corr of the slab with boundary t {rs(tb):+.3f}, CT at t -2 {rs(C[:, 6]):+.3f}, CT at t +2 {rs(C[:, 10]):+.3f}")
        st = [(b, auc(sl[tb == b], y[tb == b]), int((tb == b).sum())) for b in np.unique(tb) if (tb == b).sum() > 2000 and 0 < y[tb == b].mean() < 1]
        w = sum(n for _, _, n in st)
        print(f"  {name}: AUC within boundary-t strata " + " ".join(f"t{int(b)}:{a:.3f}({n // 1000}k)" for b, a, n in st) + f"; weighted {sum(a * n for _, a, n in st) / max(w, 1):.3f}")
