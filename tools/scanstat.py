"""scanstat.py ZARR... [--boxes N]: whole-scan normalisation statistics of crop items from their FULL source scan (main 12-18: for a crop
"whole scan" is the scan it was cut from, not the crop), written beside each item array as ZARR.scanstat.txt (src/scanstat.c reads it
before computing anything from the array itself).

An item's source (from its prep.json or its boxes.txt row):
  deg     a 2.4 um open-data scan degraded to 9.362 um by M1 (tools/degrade.py, data/degmodel-v1.json): p4h/bK, p4train/bK, ink9 boxes
          with degraded_from_um. Sampled boxes of 64 x (9.362 / um) level-0 voxels are degraded alike, so the statistics are of what
          the item's pipeline makes of that scan.
  real    a real 9.362 um scan (ink9 PHerc0814 46527): 64^3 level-0 boxes as they are (the item's own transform onto its canvas is
          ignored: flagged "approx map").
  native  a crop at the scan's own level 0 (p4n/bK): 64^3 level-0 boxes as they are.
Boxes centred on papyrus (a coarse level's chunk mid-planes, one ranged read each, give the candidates: tools' candidates()), 64 for
deg (~16 MB each at level 0) and 256 for real / native, stratified along z. Every box goes through build/reserved -r BEFORE it is fetched (the prize's reserved region is never read), and Paris 4's
p4h box and harness band (z 50000-55000) are never sampled. Per source scan and mode the result is cached in
$MEGA_DATA/scanstat/SCAN-MODE.json; the item file adds the item -> source map (origin, voxel scale) for the field.
Statistics as src/scanstat.c computes them: Otsu over the voxels > 0, papyrus = voxels > t, mean / std; voxels > 0's mean / std;
the papyrus mean per 16 z x 12 radius (from the scan's y x centre) bin over the scan median, filled and 3x3 smoothed.
Run from the mega checkout on the desk (build/reserved), niced."""
import json, os, sys
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sr4pairs import fetch_box, reserved_ok
import degrade

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
CACHE = MEGA_DATA + "/scanstat"
NZ, NR = 16, 12
P4 = ("PHercParis4", "20260411134726")
P4H = ((64512, 65024), (15360, 15872), (15872, 16384)); P4BAND = (50000, 55000)

def sources():
    S = {}
    for ln in open(os.path.join(ROOT, "data/sslsources.tsv")):
        if ln.startswith("#") or not ln.strip(): continue
        f = ln.rstrip("\n").split("\t")
        S[(f[1], f[2])] = dict(um=float(f[3]), url=f[6].rstrip("/") + "/0", shape=[int(x) for x in f[7].split(",")])
    return S

def item_source(zp):
    """(scroll, scan, mode, origin level-0 zyx, item voxel -> level-0 scale, note)"""
    d = os.path.dirname(os.path.abspath(zp)); pj = os.path.join(d, "prep.json")
    P = json.load(open(pj)) if os.path.exists(pj) else {}
    par = os.path.dirname(d); k = os.path.basename(d)
    if "box_zyx_2p4um" in P: return (*P4, "deg", P["box_zyx_2p4um"], P["edge"] / P["shape9"][0], "")
    if "origin_zyx_level0" in P and P.get("degraded_from_um"):
        return (P["scroll"], P["fixed"], "deg", P["origin_zyx_level0"], 9.362 / P["degraded_from_um"], "")
    if "origin_zyx_9um" in P: return (P["scroll"], P["fixed"], "real", P["origin_zyx_9um"], 1.0, "approx map (its transform ignored)")
    if os.path.basename(par) in ("p4train", "p4n") and k.startswith("b"):
        bx = os.path.join(MEGA_DATA + "/p4train/boxes.txt")
        f = open(bx).read().split("\n")[int(k[1:])].split()
        o = [int(x) for x in f[2:5]]; e = int(f[5]) - int(f[2])
        if os.path.basename(par) == "p4n": return (f[0], f[1], "native", o, 1.0, "")
        sh = json.load(open(os.path.join(zp, ".zarray")))["shape"]
        return (f[0], f[1], "deg", o, e / sh[0], "")
    return None

def otsu(h):
    tot = h[1:].sum(); s = (h[1:] * np.arange(1, 256)).sum(); wb = sb = 0.0; best = -1; t = 0
    for v in range(1, 255):
        wb += h[v]; sb += h[v] * v; wf = tot - wb
        if wb <= 0 or wf <= 0: continue
        mb = sb / wb; mf = (s - sb) / wf; x = wb * wf * (mb - mf) ** 2
        if x > best: best, t = x, v
    return t

def hmed(h):
    c = np.cumsum(h); n = c[-1]
    return float(np.searchsorted(c, n / 2)) if n > 0 else 0.0

def moments(h, lo):
    v = np.arange(256, dtype=np.float64)[lo:]; w = h[lo:].astype(np.float64); n = w.sum()
    if n <= 0: return 0.0, 1.0
    mu = (w * v).sum() / n
    return mu, max(np.sqrt(max((w * v * v).sum() / n - mu * mu, 0)), 1e-6)

def candidates(url0, sh, B0, n):
    """n level-0 box origins (B0^3) centred on papyrus: the papyrus voxels of a coarse level's chunk mid-planes (one HTTP range per
    chunk, ~16 KB: the level whose y extent is <= 1100), Otsu over them, a seeded draw stratified along z"""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    base = url0.rsplit("/", 1)[0]
    for L in range(3, 8):
        try: za = json.loads(urllib.request.urlopen(f"{base}/{L}/.zarray", timeout=60).read())
        except Exception: continue
        if za["shape"][1] <= 1100: break
    cs = za["chunks"]; S = za["shape"]; sep = za.get("dimension_separator", ".")
    nc = [(S[a] + cs[a] - 1) // cs[a] for a in range(3)]
    def plane(k):
        cz, cy, cx = k; m = min(cs[0], S[0] - cz * cs[0]) // 2
        req = urllib.request.Request(f"{base}/{L}/{cz}{sep}{cy}{sep}{cx}", headers={"Range": f"bytes={m * cs[1] * cs[2]}-{(m + 1) * cs[1] * cs[2] - 1}"})
        try: b = urllib.request.urlopen(req, timeout=60).read()
        except Exception: return k, m, None
        return k, m, np.frombuffer(b, np.uint8).reshape(cs[1], cs[2]) if len(b) == cs[1] * cs[2] else None
    keys = [(z, y, x) for z in range(nc[0]) for y in range(nc[1]) for x in range(nc[2])]
    with ThreadPoolExecutor(32) as ex: P = [r for r in ex.map(plane, keys) if r[2] is not None]
    if not P: return []
    h = np.zeros(256, np.int64)
    for _, _, a in P: h += np.bincount(a.ravel(), minlength=256)
    t = otsu(h); pts = []
    f = [sh[a] / S[a] for a in range(3)]   # (coarse level -> level 0 from the shapes)
    for (cz, cy, cx), m, a in P:
        yy, xx = np.nonzero(a > t)
        for y, x in zip(yy, xx):
            Y, X = (cy * cs[1] + y + 0.5) * f[1], (cx * cs[2] + x + 0.5) * f[2]
            if Y < sh[1] and X < sh[2]: pts.append(((cz * cs[0] + m + 0.5) * f[0], Y, X))
    if not pts: return []
    pts = np.array(pts); rng = np.random.default_rng(11); pts = pts[np.argsort(pts[:, 0], kind="stable")]
    sel = [pts[int(i)] for i in np.linspace(0, len(pts) - 1, min(n, len(pts)))] if len(pts) <= n else \
          [pts[min(int((k + rng.random()) * len(pts) / n), len(pts) - 1)] for k in range(n)]
    return [[int(min(max(c - B0 // 2, 0), sh[a] - B0)) for a, c in enumerate(p)] for p in sel]

def scan_stats(scroll, scan, mode, S, model):
    os.makedirs(CACHE, exist_ok=True); cp = os.path.join(CACHE, f"{scan}-{mode}.json")
    if os.path.exists(cp): return json.load(open(cp))
    src = S[(scroll, scan)]
    # (the level-0 shape from the store: sslsources.tsv's zyx is the shape at its column-5 level, not level 0)
    import urllib.request
    sh = json.loads(urllib.request.urlopen(src["url"] + "/.zarray", timeout=60).read())["shape"]
    B0 = int(round(64 * 9.362 / src["um"])) if mode == "deg" else 64
    cy, cx = (sh[1] - 1) / 2, (sh[2] - 1) / 2; rmax = max(np.hypot(cy, cx), 1)
    boxes = candidates(src["url"], sh, B0, 64 if mode == "deg" else 256)
    ok = []
    for o in boxes:
        if (scroll, scan) == P4:
            if o[0] < P4BAND[1] and o[0] + B0 > P4BAND[0]: continue
            if all(o[a] < P4H[a][1] and o[a] + B0 > P4H[a][0] for a in range(3)): continue
        if reserved_ok([f"{scroll} {scan} {o[0]} {o[1]} {o[2]} {o[0] + B0} {o[1] + B0} {o[2] + B0}"], os.path.join(CACHE, "boxes.log")): ok.append(o)
    rng = np.random.default_rng(5)
    vols = []
    for o in ok:
        v = fetch_box(src["url"], o[0], o[1], o[2], (B0, B0, B0))
        if not v.any(): continue
        if mode == "deg": v = degrade.downscale(v, src["um"], model, rng)
        sc = B0 / v.shape[0]
        vols.append((o, sc, v))
    h0 = np.zeros(256, np.int64)
    for _, _, v in vols: h0 += np.bincount(v.ravel(), minlength=256)
    t = otsu(h0); mu0, sd0 = moments(h0, 1)
    h = np.zeros(256, np.int64); hb = np.zeros((NZ * NR, 256), np.int64)
    for o, sc, v in vols:
        idx = (np.arange(v.shape[0]) + 0.5) * sc
        zz, yy, xx = np.meshgrid(o[0] + idx, o[1] + idx, o[2] + idx, indexing="ij")
        m = v > t
        zb = np.minimum((zz[m] * NZ / sh[0]).astype(int), NZ - 1); rb = np.minimum((np.hypot(yy[m] - cy, xx[m] - cx) * NR / rmax).astype(int), NR - 1)
        np.add.at(hb, (zb * NR + rb, v[m]), 1); h += np.bincount(v[m], minlength=256)
    mu, sd = moments(h, 0); gm = max(hmed(h), 1)
    # (per bin the papyrus MEAN over the scan's: a median of u8 values moves in whole grey levels)
    vv = np.arange(256, dtype=np.float64); gm = max((h * vv).sum() / max(h.sum(), 1), 1)
    okb = hb.sum(1) >= 2000; med = np.array([(hb[i] * vv).sum() / hb[i].sum() / gm if okb[i] else 1.0 for i in range(NZ * NR)])
    f2 = med.copy()
    for i in range(NZ * NR):
        if okb[i]: continue
        z, r = divmod(i, NR); cand = [(4 * abs(j // NR - z) + abs(j % NR - r), j) for j in range(NZ * NR) if okb[j]]
        f2[i] = med[min(cand)[1]] if cand else 1.0
    F = np.zeros(NZ * NR)
    for z in range(NZ):
        for r in range(NR):
            nb = [f2[zz * NR + rr] for zz in (z - 1, z, z + 1) for rr in (r - 1, r, r + 1) if 0 <= zz < NZ and 0 <= rr < NR]
            F[z * NR + r] = min(max(np.mean(nb), 0.25), 4)
    fv = F[okb] if okb.any() else np.ones(1)
    R = dict(scroll=scroll, scan=scan, mode=mode, boxes=len(vols), boxes_tried=len(boxes), boxes_reserved=len(boxes) - len(ok), box_level0=B0,
             t=int(t), mu0=mu0, sd0=sd0, mu=mu, sd=sd, h=h.tolist(), cy=cy, cx=cx, rmax=rmax, sh0=sh[0], f=F.tolist(),
             fmin=float(fv.min()), fmax=float(fv.max()))
    json.dump(R, open(cp + ".part", "w")); os.replace(cp + ".part", cp)
    return R

def write_item(zp, R, o, sc):
    p = zp.rstrip("/") + ".scanstat.txt"
    with open(p + ".part", "w") as f:
        f.write(f"scanstat 2 {R['t']} {R['mu0']:.9g} {R['sd0']:.9g} {R['mu']:.9g} {R['sd']:.9g} {R['cy']:.9g} {R['cx']:.9g} {R['rmax']:.9g}\n")
        f.write(f"map {o[0]} {o[1]} {o[2]} {sc:.9g} {R['sh0']}\n")
        for i in range(0, 256, 16): f.write(" ".join(str(x) for x in R["h"][i:i + 16]) + "\n")
        for i in range(0, NZ * NR, NR): f.write(" ".join(f"{x:.6g}" for x in R["f"][i:i + NR]) + "\n")
        f.write(f"{R['fmin']:.6g} {R['fmax']:.6g}\n")
    os.replace(p + ".part", p)

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if not a: sys.exit(__doc__)
    S = sources(); model = json.load(open(os.path.join(ROOT, "data/degmodel-v1.json")))
    for zp in a:
        s = item_source(zp)
        if s is None: print(f"scanstat: {zp}: FLAG no source scan known (stats from the array itself)", flush=True); continue
        scroll, scan, mode, o, sc, note = s
        if (scroll, scan) not in S: print(f"scanstat: {zp}: FLAG {scroll} {scan} not reachable (not in sslsources)", flush=True); continue
        R = scan_stats(scroll, scan, mode, S, model)
        write_item(zp, R, o, sc)
        print(f"scanstat: {zp}: {scroll} {scan} {mode} ({R['boxes']} boxes, {R['boxes_reserved']} reserved skipped): papyrus > {R['t']} "
              f"mu {R['mu']:.1f} sd {R['sd']:.1f}; > 0 {R['mu0']:.1f}/{R['sd0']:.1f}; field {R['fmin']:.3f}..{R['fmax']:.3f}{'; ' + note if note else ''}", flush=True)
