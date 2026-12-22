"""segitems.py CASE OUT [--box E] [--max-boxes K]: training items from one of ink_9um's human-labelled segments (scrollprize MIT, HF
bucket scrollprize/datasets ink_9um/labels/aligned-scrollprizeorg-21slices/CASE: CASE_inklabels.zarr, CASE_supervision_mask.zarr and,
where present, CASE_validation_mask.zarr; [21][H][W] on the level-2 canvas of the segment's surface volume, channel 10 the surface).
Lifted to 3D as tools/ink9prep.py places its points (the segment's tifxyz mesh on the 2.4 um scan, the refined transform to the
9.362 um scan; PHerc1667 / Paris 4 have no ~9 um scan: their 2.4 um scan degraded by M1). Supervised pixels only, the validation
mask's pixels left out (pherc0814-46527 refused: mega's ink9 validation item). Paris 4: points in the held-out band (2.4 um z
49000..56000, p4h's 50000..55000 with a margin) left out. Up to K boxes (E^3 at 9 um, default 320; degraded: (E x 9.362 / um)^3 at
2.4 um) holding the most points, each through build/reserved before any chunk is read. Per box OUT-bK/: vol9.zarr (u8), irtarget.zarr
(mega ft's irt: 0 no target, 1 not ink, 255 ink): each labelled point splatted along its normal at -1.5..+1.5 voxels (step 0.5,
nearest voxel; ink wins where both), only on the sheet (CT smoothed (sigma 1) above the box's Otsu threshold, or within 1 voxel of
it); boxes.txt, prep.json; one items line printed (name, vol9, target, -, weight 1, irt, the prize filter's sources)."""
import json, os, re, subprocess, sys, urllib.request
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np, tifffile, zarr
from numcodecs import Blosc
from scipy.ndimage import map_coordinates, gaussian_filter, distance_transform_edt

CASE, OUT = sys.argv[1], sys.argv[2]
a = sys.argv
E = int(a[a.index("--box") + 1]) if "--box" in a else 320
KMAX = int(a[a.index("--max-boxes") + 1]) if "--max-boxes" in a else 6
# --from OLD --offset auto|inner|snap|S (snap: each point moved to its own inner face, the splat --snap-range A B voxels into the papyrus from it, default -1 1; inner: the inner-face rule even where a contrast peak qualifies): rebuild the targets of OLD's boxes (their vol9.zarr reused, no fetch) with the splat centred S voxels
# along the normal (-1.5..+1.5 about S). auto: S = the peak of the case's CT ink contrast k(o) = (mean on ink - mean on no ink) / sd on
# no ink over o in -3..+6 (the labels' surface sits off the ink on 0139 / Paris 4: mega 2026-12-17), 0 if that peak is under 0.05
FROM = a[a.index("--from") + 1] if "--from" in a else None
OFFS = a[a.index("--offset") + 1] if "--offset" in a else "0"
SNR = (float(a[a.index("--snap-range") + 1]), float(a[a.index("--snap-range") + 2])) if "--snap-range" in a else (-1.0, 1.0)   # (snap's splat, voxels into the papyrus from the face)
if CASE == "pherc0814-46527": sys.exit("segitems: pherc0814-46527 is mega's ink9 validation item: refused")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
BK = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/labels/aligned-scrollprizeorg-21slices/" + CASE
TR = MEGA_DATA + "/transforms"
SRC = f"{OUT}-src"; os.makedirs(SRC, exist_ok=True)

def get(url, dst=None):
    for i in range(8):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=120).read()
            if dst: open(dst, "wb").write(b)
            return b
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            import time; time.sleep(min(2 ** i, 60))
    raise RuntimeError(url)

def bucket_zarr(name):
    d = f"{SRC}/{name}"
    for k in [".zattrs", ".zgroup", "0/.zarray"]:
        os.makedirs(os.path.dirname(f"{d}/{k}"), exist_ok=True)
        if not os.path.exists(f"{d}/{k}"):
            if get(f"{BK}/{name}/{k}", f"{d}/{k}") is None: return None
    za = json.load(open(f"{d}/0/.zarray")); sh, ch = za["shape"], za["chunks"]
    keys = [f"0/0.{i}.{j}" for i in range((sh[1] + ch[1] - 1) // ch[1]) for j in range((sh[2] + ch[2] - 1) // ch[2])]
    todo = [k for k in keys if not os.path.exists(f"{d}/{k}")]
    p = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c",
                          f'curl -sfL -A curl/8 --retry 5 --retry-all-errors -o "{d}/{{}}.part" "{BK}/{name}/{{}}" && mv "{d}/{{}}.part" "{d}/{{}}" || rm -f "{d}/{{}}.part"'],
                         stdin=subprocess.PIPE, text=True)
    p.communicate("\n".join(todo))
    return d

# 1. labels: supervised and not validation
dl, ds = bucket_zarr(f"{CASE}_inklabels.zarr"), bucket_zarr(f"{CASE}_supervision_mask.zarr")
dv = bucket_zarr(f"{CASE}_validation_mask.zarr")
att = json.load(open(f"{dl}/.zattrs"))
m = re.match(r".*amazonaws\.com/([^/]+)/segments/([^/]+)/surface-volumes/([0-9.]+)um-.*-volume-(\d+)\.zarr", att["source_surface_volume"])
SCROLL, SEG, MUM, MOVING = m.group(1), m.group(2), m.group(3), m.group(4)
assert att.get("source_surface_volume_level") == 2 and att.get("annotation_center_channel", 10) == 10, att
sup = zarr.open(ds, mode="r")["0"][10] > 0
if dv: sup &= ~(zarr.open(dv, mode="r")["0"][10] > 0)
lab = zarr.open(dl, mode="r")["0"][10] > 0
print(f"{CASE}: {SCROLL} {SEG} on {MOVING} ({MUM} um): {int(sup.sum())} supervised px (validation left out: {dv is not None}), ink {lab[sup].mean():.4f}", flush=True)

# 2. the mesh on MOVING at the supervised pixels (mesh node i <-> label px 5 i)
mdir = f"{SRC}/mesh"; os.makedirs(mdir, exist_ok=True)
lst = get(f"{S3}/?list-type=2&prefix={SCROLL}/segments/{SEG}/mesh/&delimiter=/").decode()
cands = [p for p in re.findall(r"<Prefix>([^<]*)</Prefix>", lst) if f"-on-{MOVING}-" in p and "-t2" not in p]
assert cands, f"no mesh on {MOVING}"
for c in "xyz":
    if not os.path.exists(f"{mdir}/{c}.tif"): get(f"{S3}/{cands[0]}{c}.tif", f"{mdir}/{c}.tif")
X, Y, Zm = (tifffile.imread(f"{mdir}/{c}.tif").astype(np.float64) for c in "xyz")
ok0 = ((Zm > 0) & np.isfinite(Zm)).astype(np.float64)
ij = np.argwhere(sup)
if len(ij) > 6_000_000: ij = ij[np.sort(np.random.default_rng(0).choice(len(ij), 6_000_000, replace=False))]
def lerp(A, rr, cc):
    y0 = np.clip(np.floor(rr).astype(int), 0, A.shape[0] - 2); x0 = np.clip(np.floor(cc).astype(int), 0, A.shape[1] - 2)
    fy, fx = rr - y0, cc - x0
    return A[y0, x0] * (1 - fy) * (1 - fx) + A[y0 + 1, x0] * fy * (1 - fx) + A[y0, x0 + 1] * (1 - fy) * fx + A[y0 + 1, x0 + 1] * fy * fx
rr, cc = ij[:, 0] / 5.0, ij[:, 1] / 5.0
okm = lerp(ok0, rr, cc) > 0.999
P = np.stack([lerp(A, rr, cc) for A in (X, Y, Zm)], -1)
e = 0.2   # the normal from the mesh's local tangents (finite differences of 0.2 node)
du = np.stack([lerp(A, rr, cc + e) - lerp(A, rr, cc - e) for A in (X, Y, Zm)], -1)
dv_ = np.stack([lerp(A, rr + e, cc) - lerp(A, rr - e, cc) for A in (X, Y, Zm)], -1)
Nn = np.cross(du, dv_); Nn /= np.maximum(np.linalg.norm(Nn, axis=-1, keepdims=True), 1e-9)
Pm, Nm, I = P[okm], Nn[okm], lab[ij[okm, 0], ij[okm, 1]]
if SCROLL == "PHercParis4":
    keep = (Pm[:, 2] < 49000) | (Pm[:, 2] > 56000)
    print(f"Paris 4: {int((~keep).sum())} points in the held-out band left out", flush=True)
    Pm, Nm, I = Pm[keep], Nm[keep], I[keep]
print(f"mesh: {len(Pm)} supervised points, ink {I.mean():.4f}", flush=True)

# 3. MOVING -> FIXED (tools/ink9prep.py), or the 2.4 um scan degraded by M1
src = [l.rstrip("\n").split("\t") for l in open(ROOT + "/data/sslsources.tsv") if not l.startswith("#")]
um9 = {s_[2]: float(s_[3]) for s_ in src if len(s_) > 6 and s_[1] == SCROLL}
tds = [t for t in os.listdir(f"{TR}/{SCROLL}/transforms") if t.startswith(MOVING + "_to_")] if os.path.isdir(f"{TR}/{SCROLL}/transforms") else []
tds = [t for t in tds if um9.get(t.split("_to_")[1], 0) > 8]   # (to a ~9 um scan only)
DEG = not tds
if DEG:
    FIXED = MOVING; Pf, Nf = Pm, Nm
else:
    TD = f"{TR}/{SCROLL}/transforms/{tds[0]}"; FIXED = tds[0].split("_to_")[1]
    A = np.array(json.load(open(TD + "/transform.json"))["transformation_matrix"], np.float64).reshape(-1, 4)[:3]
    fj = json.load(open(TD + "/field.json")); nz, ny, nx = fj["shape"][:3]; org = np.array(fj["origin_xyz"]); sp = fj["spacing"]
    Dfield = np.fromfile(TD + "/field.f32", np.float32).reshape(nz, ny, nx, 3)
    def Dat(p):
        g = np.clip((p - org) / sp, 0, np.array([nx, ny, nz]) - 1)
        return np.stack([map_coordinates(Dfield[..., k], [g[:, 2], g[:, 1], g[:, 0]], order=1, mode="nearest") for k in range(3)], -1)
    Am = Pm @ A[:, :3].T + A[:, 3]; Pf = Am.copy()
    for _ in range(20): Pf = Am - Dat(Pf)
    Nf = Nm @ A[:, :3].T; Nf /= np.maximum(np.linalg.norm(Nf, axis=-1, keepdims=True), 1e-9)
url = [s_[6] for s_ in src if len(s_) > 6 and s_[1] == SCROLL and s_[2] == FIXED]
assert url, f"{SCROLL} {FIXED} not in data/sslsources.tsv"
URL = url[0] + "/0"
za = json.loads(get(URL + "/.zarray")); shp = np.array(za["shape"]); ch = np.array(za["chunks"])
zyx, nzyx = Pf[:, ::-1], Nf[:, ::-1]
sc = 9.362 / float(MUM) if DEG else 1.0
EL = int(round(E * sc))   # the box's edge in FIXED's voxels

# 4. boxes: greedy, the most unused points inside (32-voxel margin), at least 20000 points
lo0 = np.floor(zyx.min(0)).astype(int); cell = np.floor((zyx - lo0) / (EL // 2)).astype(int); uc = np.unique(cell, axis=0)
used = np.zeros(len(zyx), bool); boxes = []
mg = int(32 * sc)
for k in range(KMAX):
    best, bo = 0, None
    for c in uc:
        o = np.clip(lo0 + c * (EL // 2), 0, np.maximum(shp - EL, 0)); inb = np.all((zyx >= o + mg) & (zyx < o + EL - mg), 1) & ~used
        if inb.sum() > best: best, bo = inb.sum(), o
    if bo is None or best < 20000: break
    inb = np.all((zyx >= bo + mg) & (zyx < bo + EL - mg), 1) & ~used; used |= inb
    boxes.append((bo, np.minimum(bo + EL, shp), inb))
print(f"{len(boxes)} boxes of {EL}^3 ({'2.4 um, degraded' if DEG else '9 um'}) hold {int(used.sum())} of {len(used)} points", flush=True)

def otsu(v):
    h = np.bincount(v.ravel(), minlength=256).astype(np.float64); p = h / h.sum(); w = np.cumsum(p); mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"): s = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return int(np.nanargmax(s))
comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
if DEG: sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import degrade; model = json.load(open(ROOT + "/data/degmodel-v1.json"))
if FROM:
    from scipy.ndimage import map_coordinates as mc
    got = []
    for k, (lo, hi, inb) in enumerate(boxes):
        fj = f"{FROM}-b{k}/prep.json"
        if not os.path.exists(fj): continue
        assert json.load(open(fj))["box_level0"] == [lo.tolist(), hi.tolist()], f"{fj}: another box"
        v = zarr.open(f"{FROM}-b{k}/vol9.zarr", mode="r")[:]
        pos = (zyx[inb] - lo - (sc - 1) / 2) / sc if DEG else zyx[inb] - lo
        got.append((k, lo, hi, inb, v, pos, nzyx[inb], I[inb]))
    os_ = list(range(-6, 7)); acc = {o: [[], []] for o in os_}
    for k, lo, hi, inb, v, pos, nr, ik in got:
        vf = v.astype(np.float32)
        for o in os_:
            c = mc(vf, (pos + o * nr).T, order=1, mode="nearest"); acc[o][0].append(c[ik]); acc[o][1].append(c[~ik])
    ct = {o: float(np.concatenate(acc[o][0] + acc[o][1]).mean()) for o in os_}
    # the inner face (toward the umbilicus: the recto, user 2026-12-17): which sign of the label normal points to the published umbilicus
    UMB = {("PHercParis4", "20260411134726"): MEGA_DATA + "/syn/umbP4.json", ("PHerc0139", "20260102150214"): MEGA_DATA + "/syn/umb0139.json",
           ("PHerc1667", "20251217075048"): MEGA_DATA + "/syn/umb1667.json"}
    sgn, tow = 0, float("nan")
    if (SCROLL, MOVING) in UMB and os.path.exists(UMB[(SCROLL, MOVING)]):
        cp = json.load(open(UMB[(SCROLL, MOVING)]))["control_points"]; X = np.array([[q["x"], q["y"], q["z"]] for q in cp], float); X = X[np.argsort(X[:, 2])]
        alli = np.zeros(len(Pm), bool)
        for g_ in got: alli |= g_[3]
        Pu, Nu = Pm[alli], Nm[alli]
        ux, uy = np.interp(Pu[:, 2], X[:, 2], X[:, 0]), np.interp(Pu[:, 2], X[:, 2], X[:, 1])
        tow = float(np.mean(Nu[:, 0] * (Pu[:, 0] - ux) + Nu[:, 1] * (Pu[:, 1] - uy) < 0)); sgn = 1 if tow >= 0.5 else -1
    kk = {}
    for o in os_:
        ci, cn = np.concatenate(acc[o][0]), np.concatenate(acc[o][1])
        kk[o] = float((ci.mean() - cn.mean()) / (cn.std() + 1e-6)) if len(ci) and len(cn) else float("nan")
    c0 = max((o for o in os_ if -3 <= o <= 3), key=lambda o: ct[o])   # the sheet's middle
    # a contrast peak counts if >= 0.05 and not on the outer side (more than a voxel outward of the middle); else the inner face:
    # from the middle toward the umbilicus, where the CT falls under half way to its minimum within 6 voxels, one voxel in
    cand = {o: kk[o] for o in os_ if np.isfinite(kk[o]) and (sgn == 0 and -3 <= o <= 6 or sgn != 0 and (o - c0) * sgn >= -1)}
    rule = "given"
    def snap(sm, pos, nr, sg):
        """per point: the CT profile (sigma-1 smoothed) along the normal at -6..+6 (step 0.5); the sheet's middle = its maximum within
        -3..+3; the inner face = the first offset from the middle toward the umbilicus (sg) under half way from the middle to the
        profile's minimum on that side. ok: a face found and the middle at least 8 CT levels above that minimum."""
        oo = np.arange(-6, 6.01, 0.5); pr = np.stack([mc(sm, (pos + o * nr).T, order=1, mode="nearest") for o in oo], 1)
        c = np.arange(len(oo)); win = np.abs(oo) <= 3
        mi = np.argmax(np.where(win[None], pr, -1e9), 1)
        j = np.arange(len(oo)); idx = np.clip(mi[:, None] + sg * j[None], 0, len(oo) - 1)
        inside = (mi[:, None] + sg * j[None] >= 0) & (mi[:, None] + sg * j[None] < len(oo))
        side = np.take_along_axis(pr, idx, 1); side = np.where(inside, side, np.inf)
        mid = pr[np.arange(len(pr)), mi]; lo_ = side.min(1); half = (mid + lo_) / 2
        below = (side < half[:, None]) & inside
        fj = np.argmax(below, 1); ok = below.any(1) & (mid - lo_ >= 8)
        return oo[mi] + sg * 0.5 * fj, ok
    nsnap = []
    if OFFS == "snap":
        assert sgn, f"{CASE}: snap needs the umbilicus side"
        S, rule = float("nan"), "per-point inner face"
    elif OFFS not in ("auto", "inner"): S = float(OFFS)
    elif OFFS == "auto" and cand and max(cand.values()) >= 0.05: S, rule = max(cand, key=cand.get), "contrast peak"
    elif sgn:
        side_ = [o for o in os_ if (o - c0) * sgn >= 0]; gm = min(ct[o] for o in side_); half = (ct[c0] + gm) / 2
        face = next((o for o in sorted(side_, key=lambda o: abs(o - c0)) if ct[o] < half), c0 + 3 * sgn); S, rule = face - sgn, "inner face"
    else: S, rule = 0, "no peak, no umbilicus"
    print(f"{CASE}: k(o) " + " ".join(f"{o:+d}:{kk[o]:+.3f}" for o in os_) + f"; CT middle {c0:+d}, +normal toward the umbilicus "
          f"{tow:.2f}; splat centre {S:+g} ({rule})", flush=True)
    for k, lo, hi, inb, v, pos, nr, ik in got:
        od = f"{OUT}-b{k}"; os.makedirs(od, exist_ok=True)
        sh = np.array(v.shape)
        sm = gaussian_filter(v.astype(np.float32), 1.0); nzv = v[v > 0]
        pap = sm > otsu(nzv) if nzv.size > 1000 else np.ones(v.shape, bool)
        sheet = pap | (distance_transform_edt(~pap) <= 1)
        t = np.zeros(v.shape, np.uint8)
        if OFFS == "snap":   # (each point to its own inner face: S per point; the splat SNR voxels into the papyrus from it)
            fo, okp = snap(sm, pos, nr, sgn)
            nsnap.append((int(okp.sum()), len(okp), float(np.median(fo[okp])) if okp.any() else float("nan")))
        for inkv in (False, True):
            if OFFS == "snap":
                sel = (ik == inkv) & okp; q = pos[sel] + fo[sel, None] * nr[sel]; n_ = nr[sel]
                for o in np.arange(SNR[0], SNR[1] + 0.01, 0.5):   # (o voxels from the face toward the papyrus: -sgn)
                    g = np.rint(q - sgn * o * n_).astype(int); g = g[np.all((g >= 0) & (g < sh), 1)]
                    g = g[sheet[g[:, 0], g[:, 1], g[:, 2]]]
                    t[g[:, 0], g[:, 1], g[:, 2]] = 255 if inkv else 1
                continue
            q = pos[ik == inkv]; n_ = nr[ik == inkv]
            for o in np.arange(S - 1.5, S + 1.51, 0.5):
                g = np.rint(q + o * n_).astype(int); g = g[np.all((g >= 0) & (g < sh), 1)]
                g = g[sheet[g[:, 0], g[:, 1], g[:, 2]]]
                t[g[:, 0], g[:, 1], g[:, 2]] = 255 if inkv else 1
        zo = zarr.open(f"{od}/irtarget.zarr", mode="w", shape=tuple(int(x) for x in sh), chunks=(128, 128, 128), dtype="u1", compressor=comp, zarr_format=2); zo[:] = t
        if OFFS == "snap": print(f"  b{k}: snapped {nsnap[-1][0]} of {nsnap[-1][1]} points, median face {nsnap[-1][2]:+.1f}", flush=True)
        pj = json.load(open(f"{FROM}-b{k}/prep.json")); pj.update({"snap": nsnap[-1] if nsnap else None, "vol9_from": f"{FROM}-b{k}/vol9.zarr", "splat_centre": S, "splat_rule": rule, "k_of_o": kk, "ct_of_o": ct, "normal_toward_umbilicus": tow,
                                                                   "target_ink_vox": int((t == 255).sum()), "target_noink_vox": int((t == 1).sum())})
        json.dump(pj, open(od + "/prep.json", "w"), indent=1)
        print(f"{os.path.basename(od)}	{FROM}-b{k}/vol9.zarr	{od}/irtarget.zarr	-	1	irt	scroll:{SCROLL},labels:vc-ink-human,reserved-checked", flush=True)
    sys.exit(0)
for k, (lo, hi, inb) in enumerate(boxes):
    od = f"{OUT}-b{k}"; os.makedirs(od, exist_ok=True)
    if os.path.exists(od + "/irtarget.zarr/.zarray"): print(f"{os.path.basename(od)}\t{od}/vol9.zarr\t{od}/irtarget.zarr\t-\t1\tirt\tscroll:{SCROLL},labels:vc-ink-human,reserved-checked"); continue
    box = f"{SCROLL} {FIXED} {lo[0]} {lo[1]} {lo[2]} {hi[0]} {hi[1]} {hi[2]}"
    r = subprocess.run([ROOT + "/build/reserved", "-l", OUT + "-boxes.log", "-"], input=box + "\n", capture_output=True, text=True)
    if r.returncode != 0: print(f"{od}: RESERVED, skipped ({r.stdout.strip()[:120]})", flush=True); continue
    open(od + "/boxes.txt", "w").write(box + "\n")
    d = f"{SRC}/ct.zarr"; os.makedirs(d, exist_ok=True); open(d + "/.zarray", "w").write(json.dumps(za))
    keys = [(i, j, l) for i in range(lo[0] // ch[0], (hi[0] - 1) // ch[0] + 1) for j in range(lo[1] // ch[1], (hi[1] - 1) // ch[1] + 1) for l in range(lo[2] // ch[2], (hi[2] - 1) // ch[2] + 1)]
    todo = [t for t in keys if not os.path.exists(f"{d}/{t[0]}/{t[1]}/{t[2]}")]
    for t in todo: os.makedirs(f"{d}/{t[0]}/{t[1]}", exist_ok=True)
    p = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c", f'curl -sf --retry 3 -o "{d}/{{}}.part" "{URL}/{{}}" && mv "{d}/{{}}.part" "{d}/{{}}" || rm -f "{d}/{{}}.part"'],
                         stdin=subprocess.PIPE, text=True)
    p.communicate("\n".join(f"{a_}/{b_}/{c_}" for a_, b_, c_ in todo))
    v = np.asarray(zarr.open(d, mode="r")[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
    if DEG: v = degrade.downscale(v, float(MUM), model, np.random.default_rng(7))
    pos = (zyx[inb] - lo - (sc - 1) / 2) / sc if DEG else zyx[inb] - lo
    nr, ik = nzyx[inb], I[inb]
    sh = np.array(v.shape)
    sm = gaussian_filter(v.astype(np.float32), 1.0); nzv = v[v > 0]
    pap = sm > otsu(nzv) if nzv.size > 1000 else np.ones(v.shape, bool)
    sheet = pap | (distance_transform_edt(~pap) <= 1)
    t = np.zeros(v.shape, np.uint8)
    for inkv in (False, True):   # (ink second: it wins)
        q = pos[ik == inkv]; n_ = nr[ik == inkv]
        for o in np.arange(-1.5, 1.51, 0.5):
            g = np.rint(q + o * n_).astype(int); g = g[np.all((g >= 0) & (g < sh), 1)]
            s_ = sheet[g[:, 0], g[:, 1], g[:, 2]]; g = g[s_]
            t[g[:, 0], g[:, 1], g[:, 2]] = 255 if inkv else 1
    for nm_, arr in (("vol9.zarr", v.astype(np.uint8)), ("irtarget.zarr", t)):
        zo = zarr.open(f"{od}/{nm_}", mode="w", shape=tuple(int(x) for x in sh), chunks=(128, 128, 128), dtype="u1", compressor=comp, zarr_format=2); zo[:] = arr
    json.dump({"case": CASE, "scroll": SCROLL, "segment": SEG, "moving": MOVING, "fixed": FIXED, "degraded_from_um": float(MUM) if DEG else None,
               "box_level0": [lo.tolist(), hi.tolist()], "shape9": sh.tolist(), "points": int(inb.sum()), "ink_points": int(ik.sum()),
               "target_ink_vox": int((t == 255).sum()), "target_noink_vox": int((t == 1).sum())}, open(od + "/prep.json", "w"), indent=1)
    print(f"{os.path.basename(od)}\t{od}/vol9.zarr\t{od}/irtarget.zarr\t-\t1\tirt\tscroll:{SCROLL},labels:vc-ink-human,reserved-checked", flush=True)
    print(f"  {od}: {sh.tolist()}, {int(inb.sum())} points (ink {ik.mean():.3f}), target ink {int((t == 255).sum())} / not {int((t == 1).sum())} voxels", flush=True)
