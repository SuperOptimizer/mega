"""synthink.py ITEMS ALLOWTXT OUT --n N [--patches K] [--seed S] [--weight W]: synthetic-ink items, the cheap test of whether
synthetic ink helps (coordinator / user, 2026-12-17).

Ink sources (each a 9.362 um box with an ink map; per source its ink contrast on the sheet, in units of the nearby no-ink sheet's sd):
  Paris 4 training boxes ($MEGA_DATA/p4train/bK) with the upstream 3D ink model's prediction (pred-dg78k: ink_3d_dino_guided, base:dg,
  labels:dg-pseudo) and with their human labels (target.zarr, labels:vc-ink-human); the it5 teacher's lifted PHerc1667 boxes
  ($MEGA_DATA/teach/items/T-*, labels:teach1667).
Footprints: letter-shaped crops of the real 2D labels (a2's PHerc1667 band labels, ink_9um's human labels: labels:vc-ink-human)
resampled from 2.4 to 9.362 um.
Hosts: ITEMS' irt items (allowed: not listed as excluded or pending in ALLOWTXT, a mega ft OUT/allow.txt), boxes up to 420 voxels a
side with supervised no-ink sheet (irt 1), of another scroll than the ink source.
Painting: K patches a host. A patch centre is a supervised no-ink sheet voxel; the sheet's local normal (PCA of the sheet voxels
around it) gives a tangent plane; a 64^2 footprint is laid on it and applied to the sheet voxels within 3 voxels of the plane
(sheet-gated, so the ink follows the papyrus), only where the host says no ink (irt 1). Intensity is matched to the host: the
painted voxels move by a * sd_host * (k + s e), sd_host the host's local no-ink sheet sd, k the source's contrast, e a smoothed unit
noise field with the source's extra spread s, a the footprint feathered (gaussian 1.2 voxels) times the depth weight.
Targets: the host's, with 255 where a >= 0.5 and 0 (no target) where 0.05 < a < 0.5.
Out: OUT/syn-NNN/{vol9.zarr, irtarget.zarr, prep.json (host, sources, footprints, centres)}; on stdout one items line per synthetic
item plus its paired negative (neg-NNN: the untouched host, same weight). Sources: the host's own + the ink source's + the footprint
labels + labels:synthetic-ink."""
import argparse, glob, json, os, re, subprocess, sys
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np, zarr
from numcodecs import Blosc
from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt, zoom
Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser()
ap.add_argument("items"); ap.add_argument("allow"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=40); ap.add_argument("--patches", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--weight", type=float, default=0.5); ap.add_argument("--max-side", type=int, default=420)
ap.add_argument("--fp", default="lay")   # footprints: lay (PHerc1667's lay bands' labels) | frag (Frag1-4's inklabels.png)
ap.add_argument("--avoid", default="")    # a scroll (e.g. PHerc1667) no host and no ink source may come from (coordinator 2026-12-17:
                                          # an honest leave-1667-out test of synthetic ink needs items with nothing of 1667 in them)
ap.add_argument("--same-scroll", action="store_true")   # (an ink source may come from the host's own scroll: with --avoid PHerc1667
                                                         # the only sources and most hosts are Paris 4's)
ap.add_argument("--min-k", type=float, default=0.05)   # (sources whose ink is no brighter than the sheet around it are not used: Paris 4's
                                                     # surface-splatted human labels measure k -0.4..-0.6, the label surface off the ink)
A = ap.parse_args()
rng = np.random.default_rng(A.seed)
comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)

def otsu(v):
    h = np.bincount(v.ravel(), minlength=256).astype(np.float64); q = h / h.sum(); w = np.cumsum(q); mu = np.cumsum(q * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"): s_ = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return int(np.nanargmax(s_))
def sheet_of(v):
    sm = gaussian_filter(v.astype(np.float32), 1.0); nz = v[v > 0]
    pap = sm > otsu(nz) if nz.size > 1000 else np.ones(v.shape, bool)
    return pap | (distance_transform_edt(~pap) <= 1)
def rd(p): return zarr.open(p, mode="r")[:]

# --- ink sources: contrast k and extra spread s ---
src = []
CACHE = os.path.join(A.out, "sources.json")
cached = {c["name"]: c for c in json.load(open(CACHE))} if os.path.exists(CACHE) else {}
def add_src(name, v, ink, no, toks):
    if name in cached:
        if cached[name] and "k" in cached[name]: src.append(cached[name])   # (a skipped source is cached as {"name"} alone)
        return
    cached[name] = None
    sh = sheet_of(v); I = ink & sh
    if I.sum() < 2000: return
    near = distance_transform_edt(~I) <= 8
    N = no & sh & near & ~I
    if N.sum() < 2000: return
    mu, sd = float(v[N].mean()), float(v[N].std()) + 1e-3
    z = (v[I].astype(np.float32) - mu) / sd
    k, s = float(z.mean()), float(np.sqrt(max(z.var() - 1.0, 0.0)))
    src.append({"name": name, "k": k, "s": s, "toks": toks, "scroll": toks[0]}); cached[name] = src[-1]
    print(f"# source {name}: ink {int(I.sum())} vox, contrast k {k:+.3f} sd, extra spread {s:.3f}", file=sys.stderr)
for b in sorted(glob.glob(MEGA_DATA + "/p4train/b*/")):
    v = rd(b + "vol9.zarr")
    pf = b + "pred-dg78k/ink.u8.zst"
    if os.path.exists(pf):
        p = np.frombuffer(subprocess.run(["zstd", "-dqc", pf], capture_output=True, check=True).stdout, np.uint8).reshape(v.shape)
        add_src(f"p4dg-{os.path.basename(b[:-1])}", v, p >= 179, p <= 76, ["scroll:PHercParis4", "labels:dg-pseudo", "base:dg"])
    t = rd(b + "target.zarr")
    add_src(f"p4lab-{os.path.basename(b[:-1])}", v, t == 255, t == 1, ["scroll:PHercParis4", "labels:vc-ink-human"])
for b in sorted(glob.glob(MEGA_DATA + "/teach/items/T-*-b*/")):
    if not os.path.exists(b + "irtarget.zarr/.zarray"): continue
    v, t = rd(b + "vol9.zarr"), rd(b + "irtarget.zarr")
    add_src(f"teach-{os.path.basename(b[:-1])}", v, t >= 179, t == 1, ["scroll:PHerc1667", "labels:teach1667"])
os.makedirs(A.out, exist_ok=True); json.dump([c if c else {"name": n_} for n_, c in cached.items()], open(CACHE, "w"), indent=1)
src = [c for c in src if c["k"] >= A.min_k and not (A.avoid and any(A.avoid in t for t in c["toks"]))]
assert src, "no ink sources"

# --- footprints: 64^2 letter crops of the 2D labels at 9.362 um ---
fp = []
if A.fp == "frag":   # (the fragments' ink labels at their scans' voxel size, from fetch.json's zarr name: 54keV_3.24um_.zarr)
    FPS = [(f"{MEGA_DATA}/frag/frag{k}/inklabels.png", float(re.search(r"_([0-9.]+)um", json.load(open(f"{MEGA_DATA}/frag/frag{k}/fetch.json"))["zarr"]).group(1)))
           for k in (1, 2, 3, 4)]
    FPTOK = ["scroll:frag-dls", "labels:frag-ir"]
else: FPS, FPTOK = [(lp, 2.399) for lp in sorted(glob.glob(MEGA_DATA + "/p1667/lay/w0*/label.png"))], ["scroll:PHerc1667"]
for lp, um_ in FPS:
    L = np.asarray(Image.open(lp).convert("L")) >= 128 if A.fp == "frag" else np.asarray(Image.open(lp)) == 255
    f = 9.362 / um_; h, w = int(L.shape[0] / f), int(L.shape[1] / f)
    Ls = np.asarray(Image.fromarray(L.astype(np.uint8) * 255).resize((w, h), Image.BILINEAR)) >= 128
    ys, xs = np.nonzero(Ls)
    for _ in range(400):
        if len(ys) == 0: break
        i = rng.integers(len(ys)); y0, x0 = ys[i] - 32 + rng.integers(-16, 17), xs[i] - 32 + rng.integers(-16, 17)
        if y0 < 0 or x0 < 0 or y0 + 64 > h or x0 + 64 > w: continue
        c = Ls[y0:y0 + 64, x0:x0 + 64]
        if 0.12 <= c.mean() <= 0.6: fp.append((lp, int(y0), int(x0), c))
assert fp, "no footprints"
print(f"# {len(src)} ink sources, {len(fp)} footprint crops", file=sys.stderr)

# --- hosts ---
bad = set()
for ln in open(A.allow):
    if "EXCLUDED" in ln or "PENDING" in ln: bad.add(ln.split()[0])
hosts = []
for ln in open(A.items):
    if ln.startswith("#") or not ln.strip(): continue
    f = ln.rstrip("\n").split("\t")
    if len(f) < 7 or f[5] != "irt" or f[0] in bad or f[0].startswith(("syn-", "neg-")): continue
    toks = f[6].split(",")
    sc = [t for t in toks if t.startswith("scroll:")]
    if not sc: continue
    try: shp = zarr.open(f[1], mode="r").shape
    except Exception: continue
    if max(shp) > A.max_side: continue
    if A.avoid and any(A.avoid in t for t in sc): continue
    hosts.append({"name": f[0], "vol": f[1], "tgt": f[2], "toks": toks, "scroll": sc[0]})
print(f"# {len(hosts)} candidate hosts", file=sys.stderr)

# --- the recto side: toward the scroll's umbilicus ---
SSL = {}
for ln in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/sslsources.tsv")):
    f_ = ln.rstrip("\n").split("\t")
    if not ln.startswith("#") and len(f_) > 6: SSL[(f_[1], f_[2])] = f_[6]
_shape = {}
def scan_mid(scroll, scan):
    if (scroll, scan) not in _shape:
        u = SSL.get((scroll, scan)); _shape[(scroll, scan)] = None
        if u:
            try:
                import urllib.request
                sh_ = json.loads(urllib.request.urlopen(u + "/0/.zarray", timeout=30).read())["shape"]; _shape[(scroll, scan)] = (sh_[1] / 2, sh_[2] / 2)
            except Exception: pass
    return _shape[(scroll, scan)]
# published umbilici (control points x y z) in each host scan's frame; PHerc0139's 9.362 um scan: its 2.4 um one's through the transform
UMBS = {("PHercParis4", "20260411134726"): (MEGA_DATA + "/syn/umbP4.json", None),
        ("PHerc1667", "20251217075048"): (MEGA_DATA + "/syn/umb1667.json", None),
        ("PHerc0139", "20250728140407"): (MEGA_DATA + "/syn/umb0139.json",
                                          MEGA_DATA + "/transforms/PHerc0139/transforms/20260102150214_to_20250728140407/transform.json")}
_umb = {}
def umb_of(scroll, scan):
    if (scroll, scan) not in _umb:
        _umb[(scroll, scan)] = None; e = UMBS.get((scroll, scan))
        if e and os.path.exists(e[0]):
            c = json.load(open(e[0]))["control_points"]; X = np.array([[q["x"], q["y"], q["z"]] for q in c], float)
            if e[1]:
                T = np.array(json.load(open(e[1]))["transformation_matrix"], float).reshape(-1, 4)[:3]; X = X @ T[:, :3].T + T[:, 3]
            X = X[np.argsort(X[:, 2])]; _umb[(scroll, scan)] = X
    return _umb[(scroll, scan)]
def host_geom(h):   # (lo level-0 zyx, scale level-0 per 9.362 um voxel, umbilicus x y z points) or None
    d = os.path.dirname(h["vol"])
    try:
        if os.path.exists(d + "/prep.json"):
            j = json.load(open(d + "/prep.json")); lo = np.array(j["box_level0"][0], float)
            um = j.get("degraded_from_um"); sc = 9.362 / um if um else 1.0
            U = umb_of(j["scroll"], j.get("fixed") or j.get("scan"))
            return (lo, sc, U) if U is not None else None
        bt = os.path.join(os.path.dirname(d), "boxes.txt"); kk_ = int(os.path.basename(d)[1:])
        f_ = open(bt).read().split("\n")[kk_].split(); U = umb_of(f_[0], f_[1])
        return (np.array(f_[2:5], float), 9.362 / 2.4, U) if U is not None else None
    except Exception: return None
os.makedirs(A.out, exist_ok=True)
n = 0; tries = 0
while n < A.n and tries < A.n * 6:
    tries += 1
    h = hosts[rng.integers(len(hosts))]
    cand = [s for s in src if A.same_scroll or s["scroll"] != h["scroll"]]
    if not cand: continue
    s = cand[rng.integers(len(cand))]
    v, t = rd(h["vol"]), rd(h["tgt"])
    sh = sheet_of(v); no = sh & (t == 1); hg = host_geom(h)
    m = np.zeros(v.shape, bool); m[36:-36, 36:-36, 36:-36] = True
    cz = np.argwhere(no & m)
    if len(cz) < 5000: continue
    vf = v.astype(np.float32); a_all = np.zeros(v.shape, np.float32); delta = np.zeros(v.shape, np.float32); cents = []
    for _ in range(A.patches):
        c = cz[rng.integers(len(cz))]
        w_ = sh[c[0] - 6:c[0] + 7, c[1] - 6:c[1] + 7, c[2] - 6:c[2] + 7]
        P = np.argwhere(w_).astype(np.float64) - 6
        if len(P) < 30: continue
        ev, evec = np.linalg.eigh(np.cov(P.T)); nrm = evec[:, 0]
        e1 = np.cross(nrm, rng.normal(size=3)); e1 /= np.linalg.norm(e1); e2 = np.cross(nrm, e1)
        sl = tuple(slice(c[i] - 32, c[i] + 32) for i in range(3))
        X = np.stack(np.meshgrid(*[np.arange(-32, 32)] * 3, indexing="ij"), -1).astype(np.float32)
        d, u, w2 = X @ nrm.astype(np.float32), X @ e1.astype(np.float32), X @ e2.astype(np.float32)
        lp, y0, x0, crop = fp[rng.integers(len(fp))]
        F = gaussian_filter(crop.astype(np.float32), 1.2)
        ui, wi = np.clip(np.floor(u + 32).astype(int), 0, 63), np.clip(np.floor(w2 + 32).astype(int), 0, 63)
        inplane = (np.abs(u) < 32) & (np.abs(w2) < 32)
        # the ink at the sheet's face, not its centre (mega 2026-12-17: Paris 4 / 0139 ink sits 2-4 voxels out from the sheet's middle,
        # on one face): the face on a random side of the local sheet, where its occupancy along the normal falls under a half
        if hg:
            lo_, sc_, U_ = hg; P_ = lo_ + c * sc_ + (sc_ - 1) / 2
            uy, ux = np.interp(P_[0], U_[:, 2], U_[:, 1]), np.interp(P_[0], U_[:, 2], U_[:, 0])
            outer = 1.0 if nrm[1] * (P_[1] - uy) + nrm[2] * (P_[2] - ux) >= 0 else -1.0
            # the recto, toward the umbilicus, 85% of the time (measured: Paris 4's ink face points to its umbilicus at all of p4h's
            # 911k label points; the papyrus was rolled writing in; 0139 w016 inconclusive)
            side = -outer if rng.random() < 0.85 else outer
        else:   # (no known umbilicus: the sheet's concave side, toward its centre of curvature: the mean normal offset of the same sheet's
                # voxels 16..30 voxels away in the plane)
            ring = sh[sl] & (np.abs(d) < 6) & (np.hypot(u, w2) >= 16) & (np.hypot(u, w2) < 30)
            cv_ = float(d[ring].mean()) if ring.sum() > 50 else 0.0
            inner = 1.0 if cv_ > 0 else -1.0; outer = -inner
            side = inner if rng.random() < 0.85 else outer
        dd = d * side; prof = [(sh[sl][(np.abs(dd - x) < 0.5) & inplane & (np.abs(u) < 12) & (np.abs(w2) < 12)]).mean() for x in range(0, 9)]
        face = next((x for x in range(1, 9) if prof[x] < 0.5), 3)
        a = F[ui, wi] * np.exp(-((dd - (face - 0.5)) ** 2) / 2.0) * (np.abs(dd - (face - 0.5)) <= 1.5) * inplane * no[sl]
        loc = no[sl] & (np.abs(d) <= 6)
        sd_h = float(vf[sl][loc].std()) if loc.sum() > 100 else float(vf[no].std())
        e = gaussian_filter(rng.normal(size=a.shape).astype(np.float32), 1.0); e /= e.std() + 1e-6
        delta[sl] = np.where(a > a_all[sl], sd_h * (s["k"] + s["s"] * e), delta[sl])
        a_all[sl] = np.maximum(a_all[sl], a)
        cents.append({"c": c.tolist(), "normal": nrm.tolist(), "side": side, "outer": outer, "face": face, "footprint": [lp, y0, x0], "sd_host": sd_h})
    if not cents or (a_all >= 0.5).sum() < 2000: continue
    v2 = np.clip(np.rint(vf + a_all * delta), 0, 255).astype(np.uint8)
    t2 = t.copy(); t2[(a_all > 0.05) & (a_all < 0.5)] = 0; t2[a_all >= 0.5] = 255
    nm = f"syn-{n:03d}"; od = f"{A.out}/{nm}"; os.makedirs(od, exist_ok=True)
    for nm_, arr in (("vol9.zarr", v2), ("irtarget.zarr", t2)):
        zo = zarr.open(f"{od}/{nm_}", mode="w", shape=arr.shape, chunks=(128, 128, 128), dtype="u1", compressor=comp, zarr_format=2); zo[:] = arr
    json.dump({"name": nm, "host": h, "source": s, "patches": cents, "painted_vox": int((a_all >= 0.5).sum()),
               "mean_shift": float((a_all * delta)[a_all >= 0.5].mean())}, open(od + "/prep.json", "w"), indent=1)
    toks = list(dict.fromkeys(h["toks"] + s["toks"] + FPTOK + (["labels:vc-ink-human"] if A.fp == "lay" else []) + ["labels:synthetic-ink"]))
    # (FPTOK: the footprints' scroll and labels, so a leave-one-scroll-out fold drops every item derived from the held-out scroll)
    print(f"{nm}\t{od}/vol9.zarr\t{od}/irtarget.zarr\t-\t{A.weight}\tirt\t{','.join(toks)}", flush=True)
    print(f"neg-{n:03d}\t{h['vol']}\t{h['tgt']}\t-\t{A.weight}\tirt\t{','.join(h['toks'])}", flush=True)
    print(f"# {nm}: host {h['name']} ({h['scroll']}), source {s['name']} (k {s['k']:+.2f}), {len(cents)} patches, "
          f"{int((a_all >= 0.5).sum())} ink voxels, mean shift {float((a_all * delta)[a_all >= 0.5].mean()):+.1f}", file=sys.stderr)
    n += 1
print(f"# {n} synthetic items", file=sys.stderr)
