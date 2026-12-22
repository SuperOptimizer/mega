"""proxies.py [--zarr] PAIRDIR... [--pred NAME] [--json OUT]: mega's label-free proxies (docs/plan-m1.md section 0.3) on `mega pair` regions,
which sit on every scroll with two scans and outside the reserved regions (bulkpairs.sh checks every box).
  --zarr: writes PAIRDIR/vol9.zarr (ct9 as a zarr, for `mega infer PAIRDIR/vol9.zarr PAIRDIR/pred-NAME`) and stops.
Per region, for the 9 um prediction PAIRDIR/pred-NAME (ink.u8.zst + infer.json), or for the teacher's own ink9 without --pred (the
reference values of the structure statistics):
  - teacher agreement: AUC and Pearson r of the prediction against ink9 (the 2.4 um teacher's ink, averaged onto the 9 um grid; a
    diagnostic, not a target), the teacher's ink being ink9 >= 128;
  - sheet locality: ink (p >= 0.5) enrichment in the +-2 voxel band around the papyrus/air boundary of ct9 (the fraction of ink voxels
    in the band over the fraction of papyrus-or-band voxels in it; 1 = no preference; ink sits on sheet faces);
  - letter-range components: the share of ink mass in 26-connected components whose largest extent is 0.5-4 mm, and their count per
    mm^3 of papyrus.
(Random-head ensemble agreement needs heads trained on the frozen encoder: not here yet. Line-spacing periodicity needs sheet
coordinates: not here yet.) Prints a table; --json writes the rows."""
import json, os, subprocess, sys
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, label, find_objects

VS = 9.362
a = sys.argv[1:]; pred = out = None; ZARR = "--zarr" in a
if ZARR: a.remove("--zarr")
if "--pred" in a: i = a.index("--pred"); pred = a[i + 1]; del a[i:i + 2]
if "--json" in a: i = a.index("--json"); out = a[i + 1]; del a[i:i + 2]
def rd(p): return np.frombuffer(subprocess.run(["zstd", "-dqc", p], capture_output=True, check=True).stdout, np.uint8)
def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))
def otsu(v):
    h = np.bincount(v.ravel(), minlength=256).astype(np.float64); p = h / h.sum(); c = np.cumsum(p); mu = np.cumsum(p * np.arange(256))
    return int(np.argmax((mu[-1] * c - mu) ** 2 / np.maximum(c * (1 - c), 1e-12)))
rows = []
for d in a:
    d = d.rstrip("/"); j = json.load(open(d + "/pair.json")); R = j["R"]
    ct = rd(d + "/ct9.u8.zst").reshape(R, R, R)
    if ZARR:
        import zarr
        from numcodecs import Blosc
        z = zarr.open(d + "/vol9.zarr", mode="w", shape=ct.shape, chunks=(128, 128, 128), dtype="u1",
                      compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE), zarr_format=2)
        z[:] = ct; print(d + "/vol9.zarr"); continue
    t9 = rd(d + "/ink9.u8.zst").reshape(R, R, R)
    if pred:
        pj = json.load(open(f"{d}/pred-{pred}/infer.json")); o = np.array(pj["origin"]); s = np.array(pj["shape"])
        full = rd(f"{d}/pred-{pred}/ink.u8.zst").reshape(s)
        p = np.zeros((R, R, R), np.uint8); lo = np.maximum(o, 0); hi = np.minimum(o + s, R)
        p[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = full[lo[0] - o[0]:hi[0] - o[0], lo[1] - o[1]:hi[1] - o[1], lo[2] - o[2]:hi[2] - o[2]]
    else:
        p = t9
    m = 16   # away from the region's edge
    sl = (slice(m, R - m),) * 3
    pap = gaussian_filter(ct.astype(np.float32), 1.0) > otsu(ct)
    band = (distance_transform_edt(pap) <= 2) & (distance_transform_edt(~pap) <= 2)
    band, pap_, pc, tc = band[sl], pap[sl], p[sl], t9[sl]
    ink = pc >= 128
    row = {"region": os.path.basename(d), "pred": pred or "teacher", "ink_frac": round(float(ink.mean()), 5),
           "papyrus_frac": round(float(pap_.mean()), 3)}
    if pred:
        rng = np.random.default_rng(0); idx = rng.choice(pc.size, min(pc.size, 2_000_000), replace=False)
        y = tc.ravel()[idx] >= 128; s_ = pc.ravel()[idx].astype(np.float32)
        row["teacher_auc"] = round(auc(s_, y), 4) if 0 < y.sum() < len(y) else None
        row["teacher_r"] = round(float(np.corrcoef(s_, tc.ravel()[idx].astype(np.float32))[0, 1]), 4)
    sp = pap_ | band
    row["sheet_enrich"] = round(float(band[ink].mean() / max(band[sp].mean(), 1e-9)), 3) if ink.any() else None
    lab, n = label(ink, np.ones((3, 3, 3), bool))
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        ext = np.array([max(s_.stop - s_.start for s_ in f) for f in find_objects(lab)]) * VS / 1000
        let = (ext >= 0.5) & (ext <= 4)
        row["letter_mass_frac"] = round(float(sizes[let].sum() / sizes.sum()), 4)
        row["letter_cc_per_mm3"] = round(float(let.sum() / max(sp.sum() * (VS / 1000) ** 3, 1e-9)), 3)
    rows.append(row); print(json.dumps(row), flush=True)
if out: json.dump(rows, open(out, "w"), indent=1)
