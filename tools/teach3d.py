"""teach3d.py STAGE TARGET OUT [--models M1,M2,...] [--slab 128]: the S2 volumetric ink teacher from the 2.5D models' splats (the ink
agent's teach/pilot/<region>/ stage: <model>-prob.zarr, <model>-weight.zarr on one grid, prob = round(255 sum(w p) / sum(w)), weight =
min(255, round(32 sum(w)))) and the 3D labels on the same grid (TARGET: irt coding, 0 no label, else ink = (v - 1) / 254 >= 0.5; e.g. p4n
bN/target.zarr, the human Paris 4 labels on the native 2.4 um box). docs/plan-mega2.md "S2 teacher".
Per model: a calibration c[v] = P(ink | prob v) from the labelled voxels it covers (256 bins, add-one), its voxel AUC there and its
coverage. The teacher, per voxel: T = sum_m om_m c_m[p_m] / sum_m om_m, om_m = (w_m / 32) * max(AUC_m - 0.5, 0.01); the confidence
C = (1 - exp(-sum_m om_m / 0.05)) * (1 - 2 sd), sd the om-weighted spread of the calibrated models (agreement). Scored fold-honestly:
calibration and AUC weights fitted on one z half, the teacher scored on the other, both ways (Paris 4 labels: optimistic anyway);
the written teacher uses all labels. Also scored: each model raw, and the plain mean of the raw probs (the 2D frozen recipe's analogue).
Out: OUT/teacher-prob.zarr, OUT/teacher-conf.zarr (u8, volcomp q0, the grid of STAGE), OUT/teach3d.tsv (per model / teacher: AUC per
fold, coverage of labelled and ink voxels), OUT/calib.json. Depth weighting toward d ~ -1 (the 2D recipe's best layer) cannot be done
after the splat (it sums over d): it needs per-d splats. CPU, slab by slab; run from a mega checkout's tools/ (vccodec)."""
import json, os, sys
import numpy as np
import zarr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vccodec

a = sys.argv[1:]
def opt(k, d):
    global a
    if k in a: i = a.index(k); v = a[i + 1]; a = a[:i] + a[i + 2:]; return v
    return d
MODELS = opt("--models", ""); SL = int(opt("--slab", "128"))
stage, target, out = a[:3]
os.makedirs(out, exist_ok=True)
if MODELS: MODELS = MODELS.split(",")
else: MODELS = sorted(f[:-len("-prob.zarr")] for f in os.listdir(stage) if f.endswith("-prob.zarr"))
P = [zarr.open(f"{stage}/{m}-prob.zarr", mode="r") for m in MODELS]
W = [zarr.open(f"{stage}/{m}-weight.zarr", mode="r") for m in MODELS]
TG = zarr.open(target, mode="r")
S = P[0].shape
assert all(p.shape == S for p in P + W) and TG.shape == S, (S, TG.shape)
NZ = S[0]; ZH = NZ // 2
M = len(MODELS)

def hauc(h):
    """AUC from a [256][2] histogram (score bin, label) with ties counted half"""
    n0, n1 = h[:, 0].astype(float), h[:, 1].astype(float)
    if n0.sum() == 0 or n1.sum() == 0: return float("nan")
    c0 = np.cumsum(n0) - n0
    return float(((c0 + n0 / 2) * n1).sum() / (n0.sum() * n1.sum()))

def slabs():
    for z0 in range(0, NZ, SL):
        z1 = min(z0 + SL, NZ)
        tg = np.asarray(TG[z0:z1])
        yield z0, z1, tg, [np.asarray(p[z0:z1]) for p in P], [np.asarray(w[z0:z1]) for w in W]

# pass 1: per model, per fold (z < ZH: 0), histograms of prob over the labelled voxels it covers; label totals
H = np.zeros((M, 2, 256, 2), np.int64); HM = np.zeros((2, 256, 2), np.int64)   # (HM: the plain mean of the raw probs)
NL = np.zeros((2, 2), np.int64)   # (fold, ink): labelled voxels
for z0, z1, tg, pp, ww in slabs():
    lab = tg > 0
    if not lab.any(): continue
    ink = ((tg.astype(np.int16) - 1) >= 127).astype(np.int64)
    fz = (np.arange(z0, z1) >= ZH).astype(np.int64)[:, None, None] * np.ones_like(tg, np.int64)
    for f in (0, 1):
        sel = lab & (fz == f)
        NL[f, 0] += int((sel & (ink == 0)).sum()); NL[f, 1] += int((sel & (ink == 1)).sum())
    num = np.zeros(tg.shape, np.float32); den = np.zeros(tg.shape, np.float32)
    for m in range(M):
        cov = lab & (ww[m] > 0)
        idx = fz[cov] * 512 + pp[m][cov].astype(np.int64) * 2 + ink[cov]
        H[m] += np.bincount(idx, minlength=1024).reshape(2, 256, 2)
        num += np.where(ww[m] > 0, pp[m], 0).astype(np.float32); den += (ww[m] > 0)
    cov = lab & (den > 0)
    mv = np.clip(np.rint(num[cov] / den[cov]), 0, 255).astype(np.int64)
    HM += np.bincount(fz[cov] * 512 + mv * 2 + ink[cov], minlength=1024).reshape(2, 256, 2)
    print(f"teach3d: pass 1 z {z0}..{z1}", flush=True)

def fit(h):
    """calibration (P(ink | v), add-one) and the AUC weight from a [256][2] histogram"""
    c = (h[:, 1] + 1) / (h.sum(1) + 2)
    return c.astype(np.float32), max(hauc(h) - 0.5, 0.01) if np.isfinite(hauc(h)) else 0.01

rows = []
for m, nm in enumerate(MODELS):
    r = dict(name=nm)
    for f in (0, 1):
        r[f"auc_f{f}"] = hauc(H[m, f]); h = H[m, f]
        r[f"cov_lab_f{f}"] = h.sum() / max(NL[f].sum(), 1); r[f"cov_ink_f{f}"] = h[:, 1].sum() / max(NL[f, 1], 1)
    rows.append(r)
rows.append(dict(name="mean-raw", auc_f0=hauc(HM[0]), auc_f1=hauc(HM[1]), cov_lab_f0=HM[0].sum() / max(NL[0].sum(), 1),
                 cov_ink_f0=HM[0][:, 1].sum() / max(NL[0, 1], 1), cov_lab_f1=HM[1].sum() / max(NL[1].sum(), 1), cov_ink_f1=HM[1][:, 1].sum() / max(NL[1, 1], 1)))
# fits: per fold (for scoring the other) and on all labels (for the written teacher)
FIT = {f: [fit(H[m, f]) for m in range(M)] for f in (0, 1)}
FIT["all"] = [fit(H[m, 0] + H[m, 1]) for m in range(M)]

def teach(pp, ww, fits):
    num = np.zeros(pp[0].shape, np.float32); den = np.zeros_like(num); sq = np.zeros_like(num)
    cs = []
    for m in range(M):
        c, om = fits[m]
        o = ww[m].astype(np.float32) * (om / 32); cm = c[pp[m]]
        num += o * cm; den += o; cs.append((o, cm))
    t = np.where(den > 0, num / np.maximum(den, 1e-12), 0)
    for o, cm in cs: sq += o * (cm - t) ** 2
    sd = np.sqrt(np.where(den > 0, sq / np.maximum(den, 1e-12), 0))
    conf = (1 - np.exp(-den / 0.05)) * np.clip(1 - 2 * sd, 0, 1)
    return t, conf, den

# pass 2: the fold-honest teacher scores, and the written teacher (all labels)
HT = np.zeros((2, 256, 2), np.int64); HC = np.zeros((2, 256, 2), np.int64)   # (HC: teacher x confidence > 0.5 only)
store = lambda n: zarr.open(f"{out}/{n}.zarr", mode="w", shape=S, chunks=(128, 128, 128), dtype="u1", zarr_format=2,
                            compressor=vccodec.Volcomp(0.0), fill_value=0, dimension_separator="/")
ZT, ZC = store("teacher-prob"), store("teacher-conf")
for z0, z1, tg, pp, ww in slabs():
    t, c, _ = teach(pp, ww, FIT["all"])
    ZT[z0:z1] = np.clip(np.rint(t * 255), 0, 255).astype(np.uint8); ZC[z0:z1] = np.clip(np.rint(c * 255), 0, 255).astype(np.uint8)
    lab = tg > 0
    if lab.any():
        ink = ((tg.astype(np.int16) - 1) >= 127).astype(np.int64)
        for f in (0, 1):   # (voxels of fold f, scored with the fit on the other fold)
            zs = np.arange(z0, z1); sel_z = (zs >= ZH) == bool(f)
            if not sel_z.any(): continue
            t2, c2, d2 = teach([p[sel_z] for p in pp], [w[sel_z] for w in ww], FIT[1 - f])
            l2 = lab[sel_z] & (d2 > 0); k2 = ink[sel_z]
            tv = np.clip(np.rint(t2 * 255), 0, 255).astype(np.int64)
            HT[f] += np.bincount(tv[l2] * 2 + k2[l2], minlength=512).reshape(256, 2)
            hc = l2 & (c2 > 0.5)
            HC[f] += np.bincount(tv[hc] * 2 + k2[hc], minlength=512).reshape(256, 2)
    print(f"teach3d: pass 2 z {z0}..{z1}", flush=True)
for nm, h in (("teacher", HT), ("teacher-conf>0.5", HC)):
    rows.append(dict(name=nm, auc_f0=hauc(h[0]), auc_f1=hauc(h[1]), cov_lab_f0=h[0].sum() / max(NL[0].sum(), 1), cov_ink_f0=h[0][:, 1].sum() / max(NL[0, 1], 1),
                     cov_lab_f1=h[1].sum() / max(NL[1].sum(), 1), cov_ink_f1=h[1][:, 1].sum() / max(NL[1, 1], 1)))
keys = ["name", "auc_f0", "auc_f1", "cov_lab_f0", "cov_ink_f0", "cov_lab_f1", "cov_ink_f1"]
with open(f"{out}/teach3d.tsv", "w") as f:
    f.write("\t".join(keys) + "\n")
    for r in rows: f.write("\t".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
json.dump(dict(models=MODELS, labelled=NL.tolist(), om_all=[float(o) for _, o in FIT["all"]], calib_all=[c.tolist() for c, _ in FIT["all"]]),
          open(f"{out}/calib.json", "w"))
print(f"teach3d: labelled voxels fold 0 {NL[0].sum()} ({NL[0, 1]} ink), fold 1 {NL[1].sum()} ({NL[1, 1]} ink)")
for r in rows:
    print(f"  {r['name']:32s} AUC f0 {r['auc_f0']:.4f} f1 {r['auc_f1']:.4f} | coverage labelled {r['cov_lab_f0']:.3f}/{r['cov_lab_f1']:.3f} ink {r['cov_ink_f0']:.3f}/{r['cov_ink_f1']:.3f}")
