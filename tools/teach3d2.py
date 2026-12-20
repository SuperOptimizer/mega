"""teach3d2.py TARGET OUT --fine DIR [--coarse DIR] [--folds z2|FOLDS.npz] [--apply CALIB.json] [--dprior SIGMA] [--dpeak D]
[--sub N] [--slab N] [--no-write]: the S2 volumetric ink teacher, v2 (teach3d.py v1: one summed splat per model on one grid).
Sources: --fine DIR: <model>-prob.zarr / -weight.zarr on TARGET's grid (gambiarra, dense); --coarse DIR: per-depth splats
<model>-d<D>-{prob,weight}.zarr on a grid of cells, cell i centred on box voxel 4 i (ink #2's splat4: 320^3 for a 1280^3 box), D the
layer (9.36 um, +D = +n toward the umbilicus). Encoding: prob = round(255 sum(w p) / sum(w)), weight = min(255, round(32 sum(w))).
Per source s: calibration c_s[v] = P(ink | prob v) (256 bins, add-one) on the labelled voxels it covers (coarse: the voxel's nearest
cell), AUC weight a_s = max(AUC_s - 0.5, 0.01), depth prior g_s = exp(-(D - dpeak)^2 / 2 sigma^2) (coarse sources; 1 for fine ones;
--dprior 0: off), om_s = a_s g_s. Teacher per voxel: T = sum_s o_s c_s / sum_s o_s, o_s = (w_s / 32) om_s - the coarse sources'
sums (o c, o, o c^2) made per cell and upsampled x4 trilinearly, the fine ones added per voxel. Confidence C = (1 - exp(-sum o / 0.05))
(1 - 2 sd), sd the o-weighted spread of the calibrated sources.
Out-of-sample scoring: --folds z2 (default: z halves, 2 folds) or FOLDS.npz from segfolds.py (leave one segment out: fold k's voxels
scored with the fit on every other labelled voxel, fold 0 fitted on only); pooled = all folds' scores in one AUC. --apply CALIB.json:
also score this box with another box's fit (calib.json of a teach3d2 run there; cross-box, fully out of sample). --sub N: every
N-th labelled voxel for fitting and scoring (default 4). The written teacher uses all labels of this box. Out: OUT/teacher-{prob,
conf}.zarr (u8, volcomp q0, TARGET's grid), OUT/teach3d.tsv, OUT/depth.tsv (per coarse model and D: AUC, coverage), OUT/calib.json.
CPU; run from a mega checkout's tools/ (vccodec)."""
import json, os, re, sys
import numpy as np
import zarr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vccodec

a = sys.argv[1:]
def opt(k, d):
    global a
    if k in a: i = a.index(k); v = a[i + 1]; a = a[:i] + a[i + 2:]; return v
    return d
def flag(k):
    global a
    if k in a: a.remove(k); return True
    return False
FINE = opt("--fine", ""); COARSE = opt("--coarse", ""); FOLDS = opt("--folds", "z2"); APPLY = opt("--apply", "")
SIG = float(opt("--dprior", "1.5")); DPK = float(opt("--dpeak", "-1")); SUB = int(opt("--sub", "4")); SL = int(opt("--slab", "64"))
NOWRITE = flag("--no-write"); CELL = 4
target, out = a[:2]
os.makedirs(out, exist_ok=True)
TG = zarr.open(target, mode="r"); S = TG.shape; NZ = S[0]

# sources: (name, kind, d, prob, weight); coarse arrays held whole in memory (u8)
src = []
if FINE:
    for f in sorted(os.listdir(FINE)):
        if f.endswith("-prob.zarr"):
            m = f[:-len("-prob.zarr")]
            p, w = zarr.open(f"{FINE}/{m}-prob.zarr", mode="r"), zarr.open(f"{FINE}/{m}-weight.zarr", mode="r")
            assert p.shape == S and w.shape == S, (m, p.shape, S)
            src.append(dict(name=m, kind="fine", d=None, p=p, w=w))
if COARSE:
    for f in sorted(os.listdir(COARSE)):
        r = re.match(r"^(.*)-d(-?\d+)-prob\.zarr$", f)
        if not r: continue
        m, d = r.group(1), int(r.group(2))
        p = np.asarray(zarr.open(f"{COARSE}/{f}", mode="r")[...]); w = np.asarray(zarr.open(f"{COARSE}/{m}-d{d}-weight.zarr", mode="r")[...])
        src.append(dict(name=f"{m}-d{d}", model=m, kind="coarse", d=d, p=p, w=w))
assert src, "no sources"
CG = next((s["p"].shape for s in src if s["kind"] == "coarse"), None)
M = len(src)
print(f"teach3d2: {M} sources ({sum(s['kind'] == 'coarse' for s in src)} coarse {CG}), target {S}", flush=True)

# folds: fold id per labelled voxel (0: fitted on, never scored)
if FOLDS == "z2": FG = None; K = 2
else:
    Z = np.load(FOLDS); FG = Z["fold"]; K = int(FG.max()); FNAMES = [str(x) for x in Z["names"]]
    assert int(Z["cell"]) == CELL
def cidx(v, n): return np.minimum(np.rint(v / CELL).astype(np.int64), n - 1)
def foldof(z, y, x):
    if FG is None: return 1 + (z >= NZ // 2).astype(np.int64)
    return FG[cidx(z, FG.shape[0]), cidx(y, FG.shape[1]), cidx(x, FG.shape[2])].astype(np.int64)

def hauc(h):
    n0, n1 = h[:, 0].astype(float), h[:, 1].astype(float)
    if n0.sum() == 0 or n1.sum() == 0: return float("nan")
    c0 = np.cumsum(n0) - n0
    return float(((c0 + n0 / 2) * n1).sum() / (n0.sum() * n1.sum()))

def labpts(z0, z1):
    """this slab's labelled voxels (every SUB-th): coords, ink, fold"""
    tg = np.asarray(TG[z0:z1])
    z, y, x = np.nonzero(tg > 0)
    if SUB > 1: z, y, x = z[::SUB], y[::SUB], x[::SUB]
    ink = ((tg[z, y, x].astype(np.int16) - 1) >= 127).astype(np.int64)
    z = z + z0
    return z, y, x, ink, foldof(z, y, x)

def srcat(s, z, y, x, fp, fw, z0):
    """source s's (prob, weight) at points; fine: from the slab arrays fp/fw (z relative to z0)"""
    if s["kind"] == "fine": return fp[z - z0, y, x], fw[z - z0, y, x]
    c = (cidx(z, CG[0]), cidx(y, CG[1]), cidx(x, CG[2]))
    return s["p"][c], s["w"][c]

# pass 1: histograms per source per fold (0..K) over the labelled voxels it covers
H = np.zeros((M, K + 1, 256, 2), np.int64); NL = np.zeros((K + 1, 2), np.int64)
for z0 in range(0, NZ, SL):
    z1 = min(z0 + SL, NZ)
    z, y, x, ink, fo = labpts(z0, z1)
    if not len(z): continue
    np.add.at(NL, (fo, ink), 1)
    for i, s in enumerate(src):
        fp = fw = None
        if s["kind"] == "fine": fp, fw = np.asarray(s["p"][z0:z1]), np.asarray(s["w"][z0:z1])
        p, w = srcat(s, z, y, x, fp, fw, z0)
        cov = w > 0
        H[i] += np.bincount(fo[cov] * 512 + p[cov].astype(np.int64) * 2 + ink[cov], minlength=(K + 1) * 512).reshape(K + 1, 256, 2)
    print(f"teach3d2: pass 1 z {z0}..{z1}", flush=True)

def prior(s): return 1.0 if s["kind"] == "fine" or SIG <= 0 else float(np.exp(-(s["d"] - DPK) ** 2 / (2 * SIG ** 2)))
def fit(h):
    c = ((h[:, 1] + 1) / (h.sum(1) + 2)).astype(np.float32); u = hauc(h)
    return c, (max(u - 0.5, 0.01) if np.isfinite(u) else 0.01)
fits = {}
for k in range(1, K + 1):   # (fold k left out)
    fits[k] = [(lambda c, aw: (c, aw * prior(s)))(*fit(H[i].sum(0) - H[i, k])) for i, s in enumerate(src)]
fits["all"] = [(lambda c, aw: (c, aw * prior(s)))(*fit(H[i].sum(0))) for i, s in enumerate(src)]
if APPLY:
    cj = json.load(open(APPLY)); byname = {n: (np.array(c, np.float32), o) for n, c, o in zip(cj["sources"], cj["calib"], cj["om"])}
    miss = [s["name"] for s in src if s["name"] not in byname]
    if miss: print(f"teach3d2: --apply: no fit for {miss} (left out)")
    fits["x"] = [byname.get(s["name"], (np.zeros(256, np.float32), 0.0)) for s in src]
    if "--write-apply" in a: fits["all"] = fits["x"]   # (the written teacher by the --apply fit: a box with no labels of its own, e.g. a zero TARGET)

def coarse_acc(fl):
    """the coarse sources' per-cell sums (o c, o, o c^2) for fit fl"""
    if CG is None: return None
    A = np.zeros((3,) + CG, np.float32)
    for i, s in enumerate(src):
        if s["kind"] != "coarse": continue
        c, om = fl[i]
        if om <= 0: continue
        o = s["w"].astype(np.float32) * (om / 32); cm = c[s["p"]]
        A[0] += o * cm; A[1] += o; A[2] += o * cm * cm
    return A
def lerp_axis(v, n):
    """fine coords v -> (i0, i1, f) for cells centred on CELL * i"""
    u = v / CELL; i0 = np.clip(np.floor(u).astype(np.int64), 0, n - 1); f = np.clip(u - i0, 0, 1).astype(np.float32)
    return i0, np.minimum(i0 + 1, n - 1), f
def tri_pts(A, z, y, x):
    (z0, z1, fz), (y0, y1, fy), (x0, x1, fx) = lerp_axis(z, CG[0]), lerp_axis(y, CG[1]), lerp_axis(x, CG[2])
    r = 0
    for zi, wz in ((z0, 1 - fz), (z1, fz)):
        for yi, wy in ((y0, 1 - fy), (y1, fy)):
            for xi, wx in ((x0, 1 - fx), (x1, fx)):
                r = r + A[:, zi, yi, xi] * (wz * wy * wx)
    return r   # [3][n]
def tri_slab(A, z0, z1):
    """A upsampled on fine z0..z1 x all y x all x (separable)"""
    zi0, zi1, fz = lerp_axis(np.arange(z0, z1), CG[0])
    B = A[:, zi0] * (1 - fz)[None, :, None, None] + A[:, zi1] * fz[None, :, None, None]
    yi0, yi1, fy = lerp_axis(np.arange(S[1]), CG[1])
    B = B[:, :, yi0] * (1 - fy)[None, None, :, None] + B[:, :, yi1] * fy[None, None, :, None]
    xi0, xi1, fx = lerp_axis(np.arange(S[2]), CG[2])
    return B[..., xi0] * (1 - fx) + B[..., xi1] * fx
def finish(acc):
    num, den, sq = acc
    t = np.where(den > 0, num / np.maximum(den, 1e-12), 0)
    sd = np.sqrt(np.clip(np.where(den > 0, sq / np.maximum(den, 1e-12), 0) - t * t, 0, None))
    return t, (1 - np.exp(-den / 0.05)) * np.clip(1 - 2 * sd, 0, 1), den
def fine_add(acc, fl, vals):
    for i, s in enumerate(src):
        if s["kind"] != "fine": continue
        c, om = fl[i]; p, w = vals[i]
        o = w.astype(np.float32) * (om / 32); cm = c[p]
        acc[0] += o * cm; acc[1] += o; acc[2] += o * cm * cm
    return acc

ACC = {k: coarse_acc(fl) for k, fl in fits.items()}
# pass 2: scores (fold k's voxels with fit k; --apply: all with fit x) and the written teacher (fit all)
HT = np.zeros((K + 1, 256, 2), np.int64); HC = np.zeros_like(HT); HX = np.zeros((256, 2), np.int64); HXC = np.zeros_like(HX)
if not NOWRITE:
    store = lambda n: zarr.open(f"{out}/{n}.zarr", mode="w", shape=S, chunks=(128, 128, 128), dtype="u1", zarr_format=2,
                                compressor=vccodec.Volcomp(0.0), fill_value=0, dimension_separator="/")
    ZT, ZC = store("teacher-prob"), store("teacher-conf")
WSL = 128 if not NOWRITE else SL   # (written in whole chunk rows)
for z0 in range(0, NZ, WSL):
    z1 = min(z0 + WSL, NZ)
    fv = {i: (np.asarray(s["p"][z0:z1]), np.asarray(s["w"][z0:z1])) for i, s in enumerate(src) if s["kind"] == "fine"}
    if not NOWRITE:
        acc = tri_slab(ACC["all"], z0, z1) if CG is not None else np.zeros((3, z1 - z0) + S[1:], np.float32)
        acc = fine_add(acc, fits["all"], fv)
        t, c, _ = finish(acc); del acc
        ZT[z0:z1] = np.clip(np.rint(t * 255), 0, 255).astype(np.uint8); ZC[z0:z1] = np.clip(np.rint(c * 255), 0, 255).astype(np.uint8)
        del t, c
    z, y, x, ink, fo = labpts(z0, z1)
    if len(z):
        pv = {i: (fp[z - z0, y, x], fw[z - z0, y, x]) for i, (fp, fw) in fv.items()}
        for k in list(range(1, K + 1)) + (["x"] if APPLY else []):
            sel = slice(None) if k == "x" else (fo == k)
            if k != "x" and not sel.any(): continue
            zz, yy, xx, kk = z[sel], y[sel], x[sel], ink[sel]
            acc = tri_pts(ACC[k], zz, yy, xx) if CG is not None else np.zeros((3, len(zz)), np.float32)
            acc = fine_add(acc, fits[k], {i: (p[sel], w[sel]) for i, (p, w) in pv.items()})
            t, c, den = finish(acc); ok = den > 0
            tv = np.clip(np.rint(t * 255), 0, 255).astype(np.int64)
            h = np.bincount(tv[ok] * 2 + kk[ok], minlength=512).reshape(256, 2); hc = ok & (c > 0.5)
            h2 = np.bincount(tv[hc] * 2 + kk[hc], minlength=512).reshape(256, 2)
            if k == "x": HX += h; HXC += h2
            else: HT[k] += h; HC[k] += h2
    print(f"teach3d2: pass 2 z {z0}..{z1}", flush=True)

# report
rows = []
def row(nm, hs, nl):
    r = dict(name=nm)
    for k in range(1, K + 1): r[f"auc{k}"] = hauc(hs[k])
    hp = hs[1:].sum(0); r["pooled"] = hauc(hp)
    r["cov_lab"] = hp.sum() / max(nl[1:].sum(), 1); r["cov_ink"] = hp[:, 1].sum() / max(nl[1:, 1].sum(), 1)
    rows.append(r)
for i, s in enumerate(src): row(s["name"] + " (raw)", H[i], NL)
row("teacher", HT, NL); row("teacher-conf>0.5", HC, NL)
fn = [f"auc{k}" for k in range(1, K + 1)]
with open(f"{out}/teach3d.tsv", "w") as f:
    f.write("\t".join(["name"] + fn + ["pooled", "cov_lab", "cov_ink"]) + "\n")
    for r in rows: f.write("\t".join([r["name"]] + [f"{r[k]:.4f}" for k in fn + ["pooled", "cov_lab", "cov_ink"]]) + "\n")
    if APPLY:
        nlt = max(NL[1:].sum() if FG is not None else NL.sum(), 1)
        for nm, h in (("teacher-apply", HX), ("teacher-apply-conf>0.5", HXC)):
            f.write(f"{nm}\t" + "\t".join(["-"] * K) + f"\t{hauc(h):.4f}\t{h.sum() / max(NL.sum(), 1):.4f}\t{h[:, 1].sum() / max(NL[:, 1].sum(), 1):.4f}\n")
with open(f"{out}/depth.tsv", "w") as f:   # (per coarse model and D: AUC on all labels it covers, coverage)
    f.write("source\td\tauc\tcov_lab\tom_all\n")
    for i, s in enumerate(src):
        h = H[i].sum(0)
        f.write(f"{s['name']}\t{s['d']}\t{hauc(h):.4f}\t{h.sum() / max(NL.sum(), 1):.4f}\t{fits['all'][i][1]:.4f}\n")
json.dump(dict(sources=[s["name"] for s in src], calib=[c.tolist() for c, _ in fits["all"]], om=[float(o) for _, o in fits["all"]],
               dprior=SIG, dpeak=DPK, labelled=NL.tolist(), folds=FOLDS, sub=SUB), open(f"{out}/calib.json", "w"))
print(f"teach3d2: labelled (sub {SUB}) per fold " + " ".join(f"{k}:{NL[k].sum()}/{NL[k, 1]}" for k in range(K + 1)))
for r in rows[-2:]: print(f"  {r['name']:28s} pooled {r['pooled']:.4f} | " + " ".join(f"{r[k]:.3f}" for k in fn) + f" | cov {r['cov_lab']:.3f} ink {r['cov_ink']:.3f}")
if APPLY: print(f"  teacher-apply (fit {APPLY}) {hauc(HX):.4f}; conf>0.5 {hauc(HXC):.4f}")
