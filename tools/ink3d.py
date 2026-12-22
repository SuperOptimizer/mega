"""ink3d.py ITEMDIR[,ITEMDIR...] --pred NAME[,NAME...] [--out TSV] [--max N (400000)]: mega2's 3D ink metrics (user 12-19: true
volumetric ink is the headline output; docs/plan-mega2.md "3D ink metrics"), for any prediction in an item's pred-NAME/ (infer.json + ink.u8.zst,
`mega infer` / `infer2` / val.sh's form: the 9.362 um grid by default, or a finer one when infer.json carries "scale", its voxels per
item voxel, e.g. 9.362 / 2.4 for infer2's 2.4 um output) and for a teacher volume alike.
The labels: the item's surf.npz (pos zyx in vol9 voxels, nrm unit, ink 0/1: the human labels on the labelled surface; the normal
points out of the sheet, papyrus at t < 0, as fragdiag.py found), the prediction sampled along each point's normal at t = -24..+24
item voxels (step 0.25, trilinear), the CT alike.
  vox_auc     voxel-level AUC: every labelled point's band t in [-1.5, +1.5] (segitems' splat: the 3D labels the items train on), each
              sample a voxel with its point's label.
  fwhm_um     depth localisation: the ink contrast profile (mean over ink points - mean over no-ink points, by t) - its full width at
              half maximum, in um.
  peak_um     the contrast profile's peak t, in um from the labelled face (t = 0; < 0 inside the sheet).
  recto       recto/verso correctness: the share of ink points whose own prediction peak (|t| <= 8) lies on the labelled face's side of
              the sheet's mid-surface (from the CT: the face run = where the CT along -n stays above the papyrus/air midpoint, its middle).
  leak        leakage into the neighbouring wraps: over ink points, the prediction's maximum on the next sheet on each side (the CT's next
              papyrus run beyond a gap: within 24 voxels) over the point's own peak (mean of the ratio; lower is better), and
  leak_n      the share of ink points with a neighbouring sheet found on either side.
  auc_k2      the harness's surface AUC (max over t -2..2), for reference.
One row per (item group, prediction) to --out (appended) and stdout."""
import json, os, subprocess, sys
import numpy as np
import zarr

args = sys.argv[1:]
def opt(k, d):
    global args
    if k in args: i = args.index(k); v = args[i + 1]; args = args[:i] + args[i + 2:]; return v
    return d
preds = opt("--pred", "").split(","); out = opt("--out", None); MAXP = int(opt("--max", "400000"))
T = np.arange(-24, 24.001, 0.25); UM = 9.362

def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))

def load_pred(d, name):
    """NAME: pred-NAME/ (or pred-NAME/fine/ when NAME ends /fine: infer2\'s MEGA_I2_FINE 4x output)"""
    pd = f"{d}/pred-{name}"; j = json.load(open(pd + "/infer.json"))
    a = np.frombuffer(subprocess.run(["zstd", "-dqc", pd + "/ink.u8.zst"], capture_output=True, check=True).stdout, np.uint8).reshape(j["shape"])
    return a, np.array(j["origin"], float), float(j.get("scale", 1.0))

def tri(a, q):
    """trilinear samples of a (any dtype, read in place: a 2.4 um box is GBs of u8) at q [M][3], edges clamped"""
    sh = np.array(a.shape) - 1; f = np.floor(q); w = q - f; i0 = np.clip(f.astype(np.int64), 0, sh); i1 = np.clip(i0 + 1, 0, sh)
    r = np.zeros(len(q), np.float32)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                wz = w[:, 0] if dz else 1 - w[:, 0]; wy = w[:, 1] if dy else 1 - w[:, 1]; wx = w[:, 2] if dx else 1 - w[:, 2]
                r += (wz * wy * wx).astype(np.float32) * a[(i1 if dz else i0)[:, 0], (i1 if dy else i0)[:, 1], (i1 if dx else i0)[:, 2]]
    return r

def profiles(a, o, sc, pos, nrm, div=1.0):
    """[N][len(T)] samples of a (origin o in item voxels, sc voxels per item voxel) along the normals, / div"""
    P = np.empty((len(pos), len(T)), np.float32)
    for j, t in enumerate(T):
        q = (pos + t * nrm - o) * sc + (sc - 1) / 2   # (item voxel centre -> fine voxel coordinates)
        for k in range(0, len(q), 200000): P[k:k + 200000, j] = tri(a, q[k:k + 200000]) / div
    return P

def runs(C, mid):
    """per point: the face run's far end tb (< 0: the last t <= 0 going -n with CT > mid, contiguous from the face), and the next papyrus
    runs beyond a gap on each side (centres, nan when none)"""
    N = len(C); z = int(np.argmin(np.abs(T))); hi = C > mid
    tb = np.full(N, np.nan); nb_lo = np.full(N, np.nan); nb_hi = np.full(N, np.nan); tf = np.full(N, np.nan)
    for i in range(N):
        h = hi[i]
        # the face: the papyrus run touching t in [-2, 0]
        k = next((k for k in range(z, max(z - 9, -1), -1) if h[k]), None)
        if k is None: continue
        a = k
        while a > 0 and h[a - 1]: a -= 1
        b = k
        while b < len(T) - 1 and h[b + 1]: b += 1
        tb[i], tf[i] = T[a], T[b]
        g = a - 1
        while g > 0 and not h[g]: g -= 1
        if g > 0 and h[g]:
            e = g
            while e > 0 and h[e - 1]: e -= 1
            nb_lo[i] = (T[e] + T[g]) / 2
        g = b + 1
        while g < len(T) - 1 and not h[g]: g += 1
        if g < len(T) - 1 and h[g]:
            e = g
            while e < len(T) - 1 and h[e + 1]: e += 1
            nb_hi[i] = (T[g] + T[e]) / 2
    return tb, tf, nb_lo, nb_hi

def fwhm(p):
    k = int(np.argmax(p)); m = p[k]
    if m <= 0: return float("nan"), float(T[k])
    h = m / 2; a = k
    while a > 0 and p[a - 1] >= h: a -= 1
    b = k
    while b < len(p) - 1 and p[b + 1] >= h: b += 1
    l = T[a] - (p[a] - h) / max(p[a] - p[a - 1], 1e-9) * 0.25 if a > 0 else T[a]
    r = T[b] + (p[b] - h) / max(p[b] - p[b + 1], 1e-9) * 0.25 if b < len(p) - 1 else T[b]
    return float((r - l) * UM), float(T[k] * UM)

for spec in args:
    nm, dirs = spec.split("=", 1) if "=" in spec else (os.path.basename(spec.rstrip("/").split(",")[0]), spec)
    Y, C, P = [], [], {k: [] for k in preds}
    for d in dirs.split(","):
        S = np.load(d + "/surf.npz"); pos, nrm, ink = S["pos"].astype(np.float64), S["nrm"].astype(np.float64), S["ink"].astype(bool)
        if len(pos) > MAXP: k = np.random.default_rng(0).choice(len(pos), MAXP, replace=False); pos, nrm, ink = pos[k], nrm[k], ink[k]
        v = zarr.open(d + "/vol9.zarr", mode="r")
        lo = np.maximum(np.floor((pos - 26).min(0)).astype(int), 0); hi = np.minimum(np.ceil((pos + 26).max(0)).astype(int), v.shape)
        C.append(profiles(np.asarray(v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], np.float32), lo.astype(float), 1.0, pos, nrm))
        for name in preds:
            a, o, sc = load_pred(d, name); P[name].append(profiles(a, o, sc, pos, nrm, 255.0))
        Y.append(ink)
    y = np.concatenate(Y); C = np.concatenate(C)
    z = int(np.argmin(np.abs(T)))
    pap = np.percentile(C[:, z - 24:z - 8].mean(1), 50); air = np.percentile(C[:, z + 20:z + 36].mean(1), 50); mid = (pap + air) / 2
    tb, tf, nb_lo, nb_hi = runs(C[y], mid)
    msurf = (tb + tf) / 2
    print(f"== {nm}: {len(y)} points ({y.mean():.3f} ink); CT papyrus {pap:.0f} air {air:.0f}; face run found for {np.isfinite(tb).mean():.3f} of ink points, "
          f"median sheet {np.nanmedian(tf - tb) * UM:.1f} um, mid {np.nanmedian(msurf) * UM:+.1f} um", flush=True)
    rows = []
    for name in preds:
        M = np.concatenate(P[name])
        band = (T >= -1.5) & (T <= 1.5)
        va = auc(M[:, band].ravel(), np.repeat(y, band.sum()))
        k2 = auc(M[:, (T >= -2) & (T <= 2)].max(1), y)
        prof = M[y].mean(0) - M[~y].mean(0)
        fw, pk = fwhm(prof)
        Mi = M[y]; win = np.abs(T) <= 8
        tp = T[win][np.argmax(Mi[:, win], 1)]
        ok = np.isfinite(msurf); rect = float((tp[ok] > msurf[ok]).mean()) if ok.any() else float("nan")
        own = Mi[:, win].max(1)
        lk = []
        for c in (nb_lo, nb_hi):
            f = np.isfinite(c)
            for i in np.nonzero(f)[0]:
                sel = np.abs(T - c[i]) <= 1.5
                lk.append(Mi[i, sel].max() / max(own[i], 1e-3))
        leak = float(np.mean(lk)) if lk else float("nan"); ln = float((np.isfinite(nb_lo) | np.isfinite(nb_hi)).mean())
        r = dict(item=nm, pred=name, vox_auc=va, auc_k2=k2, fwhm_um=fw, peak_um=pk, recto=rect, leak=leak, leak_n=ln, n=int(len(y)))
        rows.append(r)
        print(f"  {name}: vox_auc {va:.4f}  auc_k2 {k2:.4f}  fwhm {fw:.1f} um  peak {pk:+.1f} um  recto {rect:.3f}  leak {leak:.3f} ({ln:.2f} with a neighbour)", flush=True)
    if out:
        new = not os.path.exists(out)
        with open(out, "a") as f:
            if new: f.write("\t".join(rows[0].keys()) + "\n")
            for r in rows: f.write("\t".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.values()) + "\n")
