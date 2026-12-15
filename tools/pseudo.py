"""pseudo.py [--pred NAME] [--dens-guard Q] [--weight W] OUT PAIRDIR [PAIRDIR ...]: M5's pseudo-labels (plan step 3, decision 6) from `mega pair` regions: the teacher's ink
(ink_3d_dino_guided on the 2.4 um scan, mapped to the 9 um grid: PAIRDIR/ink9.u8.zst) as ink targets on the real 9 um scan
(PAIRDIR/vol9.zarr), for mega ft (enc irt: u8 0 unknown, 1 + 254 ink).
Guards (the plan's):
  - reserved: every box the region read (PAIRDIR/boxes.txt) through `build/reserved -r` (logged to OUT/reserved.log); a region with
    any reserved box is dropped. Scrolls of the ink9 harness (PHerc0139, PHerc0814, PHerc1667) are left out whole (no leak into it).
  - sheet-gated: labels only on papyrus (the CT smoothed (sigma 1) above its Otsu threshold) and 1 voxel around it; elsewhere unknown.
  - class-normalised per scroll, with ink-fraction bounds: f = the scroll's teacher ink fraction on the sheet (p > 0.5), clipped to
    [F_LO, F_HI]; positives are the scroll's top f of sheet voxels by teacher p (and p >= 0.3), negatives its bottom 1 - 3f (and
    p < 0.5); the band between stays unknown.
Writes OUT/REGION/irtarget.zarr, OUT/items.tsv (mega ft lines, weight W each) and OUT/pseudo.json (per scroll: f, thresholds,
label fractions). The Paris 4 anchor and the fragments are added by the training loop, not here."""
import json, os, subprocess, sys
import numpy as np
import zarr
from numcodecs import Blosc
from scipy.ndimage import distance_transform_edt, gaussian_filter, uniform_filter

F_LO, F_HI, W = 0.01, 0.15, 1.0
EXCLUDE = {"PHerc0139", "PHerc0814", "PHerc1667"}
A = sys.argv[1:]
def opt(k, d=None):
    global A
    if k not in A: return d
    i = A.index(k); v = A[i + 1]; A = A[:i] + A[i + 2:]; return v
PRED = opt("--pred")                 # M5: the teacher is PAIRDIR/pred-NAME (`mega infer`'s ink.u8.zst), not the dg ink9.u8.zst
DGUARD = float(opt("--dens-guard", "0"))   # M5: no positive below this quantile of the sheet's local (9^3) CT mean (0 off; 1/3)
W = float(opt("--weight", "1"))
SOFT = "--soft" in A; A = [a for a in A if a != "--soft"]   # every sheet voxel the teacher's probability (irt 1 + 254 p; a positive capped at lo where the density guard fails), not the hi / lo classes
LAB = opt("--labels", "pseudo-mega")   # the labels' source ID for the prize filter (data/allowed.tsv): the teacher's kind
OUT, DIRS = A[0], A[1:]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(OUT, exist_ok=True)

def otsu(v):
    h, e = np.histogram(v, 256, (0, 256)); c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0; m0 = np.cumsum(h * c); mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (mt * w0 / w0[-1] - m0) ** 2 / (w0 * w1)
    return c[int(np.nanargmax(s))]

regs = {}
for d in DIRS:
    d = d.rstrip("/"); name = os.path.basename(d)
    sc = json.load(open(d + "/pair.json"))["scroll"] if os.path.exists(d + "/pair.json") else open(d + "/boxes.txt").read().split()[0]
    if sc in EXCLUDE:
        print(f"pseudo: {name}: {sc} is an ink9 harness scroll: left out", flush=True); continue
    r = subprocess.run([ROOT + "/build/reserved", "-r", "-l", OUT + "/reserved.log", d + "/boxes.txt"], capture_output=True, text=True)
    if r.returncode != 0 or " 0 reserved" not in r.stderr + r.stdout:
        print(f"pseudo: {name}: reserved check failed or hit: {(r.stderr + r.stdout).strip()}: left out", flush=True); continue
    ct = np.asarray(zarr.open(d + "/vol9.zarr", mode="r")[:])
    p = np.frombuffer(subprocess.run(["zstd", "-dqc", d + (f"/pred-{PRED}/ink.u8.zst" if PRED else "/ink9.u8.zst")], capture_output=True, check=True).stdout, np.uint8)
    if p.size != ct.size:
        print(f"pseudo: {name}: ink9 {p.size} voxels vs vol9 {ct.shape}: left out", flush=True); continue
    p = p.reshape(ct.shape)   # (u8 until used: an M5 round holds ~100 regions)
    nz = ct[ct > 0]
    if nz.size < 1000:
        print(f"pseudo: {name}: empty CT: left out", flush=True); continue
    pap = gaussian_filter(ct.astype(np.float32), 1.0) > otsu(nz)
    sheet = pap | (distance_transform_edt(~pap) <= 1)
    if DGUARD > 0:   # a positive needs local density: the CT's 9^3 mean at or above the sheet's DGUARD quantile (else not a positive)
        lm = uniform_filter(ct.astype(np.float32), 9); dok = lm >= np.quantile(lm[sheet], DGUARD)
    else: dok = None
    regs.setdefault(sc, []).append((name, d, p, sheet, dok))

items, summ = [], {}
comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
for sc, rs in sorted(regs.items()):
    ps = np.concatenate([p[s] for _, _, p, s, _ in rs]).astype(np.float32) / 255
    f = float(np.clip((ps > 0.5).mean(), F_LO, F_HI))
    hi = max(float(np.quantile(ps, 1 - f)), 0.3)
    lo = min(float(np.quantile(ps, max(1 - 3 * f, 0.0))), 0.5)
    lo = min(lo, hi - 1e-3)
    s_ = {"f_teacher": round(float((ps > 0.5).mean()), 5), "f": round(f, 5), "hi": round(hi, 4), "lo": round(lo, 4), "regions": {}}
    for name, d, p, sheet, dok in rs:
        p = p.astype(np.float32) / 255
        t = np.zeros(p.shape, np.uint8)
        if SOFT:
            q = p if dok is None else np.where(dok, p, np.minimum(p, lo))
            t[sheet] = (1 + np.rint(254 * q[sheet])).astype(np.uint8)
        else:
            t[sheet & (p >= hi) & (dok if dok is not None else True)] = 255
            t[sheet & (p <= lo)] = 1
        zo = zarr.open(f"{OUT}/{name}/irtarget.zarr", mode="w", shape=t.shape, chunks=(128, 128, 128), dtype="u1", compressor=comp,
                       zarr_format=2)
        zo[:] = t
        npos, nneg = int((t == 255).sum()), int((t == 1).sum())
        s_["regions"][name] = {"pos": npos, "neg": nneg, "sheet": int(sheet.sum()), "voxels": int(t.size)}
        items.append(f"ps-{name}\t{d}/vol9.zarr\t{OUT}/{name}/irtarget.zarr\t-\t{W:g}\tirt\tscroll:{sc},labels:{LAB},reserved-checked")
        print(f"pseudo: {name}: pos {npos / t.size:.4f} neg {nneg / t.size:.4f} of the box (sheet {sheet.mean():.3f}); {sc} f {f:.4f} hi {hi:.3f} lo {lo:.3f}",
              flush=True)
    summ[sc] = s_
open(OUT + "/items.tsv", "w").write("# name\tvol9\ttarget\tconf\tweight\tenc\tsrc\n" + "\n".join(items) + "\n")
json.dump(summ, open(OUT + "/pseudo.json", "w"), indent=1)
print(f"pseudo: {len(items)} regions of {len(summ)} scrolls -> {OUT}/items.tsv", flush=True)
