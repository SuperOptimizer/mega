"""p4train.py LABELS OUT MODEL.json [--boxes K] [--edge E] [--band A B]: Paris 4 training items for `mega ft` (M4), outside the
harness's held-out band.

As tools/p4prep.py (the same 8 labelled segments, LABELS = .../ink-segments/PHercParis4: mesh/*-on-20260411134726-2.4um.tifxyz,
ink-labels/*/*/{inklabels,supervision}.zarr, level 2 = ~9.6 um label px; the mesh every 5 label px, upsampled) but every supervised
point with z outside [Z0 - 500, Z1 + 500) of the ESRF 2.4 um scan (the band p4prep scores: z [50000, 55000)). K boxes (default 12) of
E^3 (1280) 2.4 um voxels with the most supervised points, not overlapping, each downscaled to 9.362 um by M1 (tools/degrade.py, MODEL:
data/degmodel-v1.json): OUT/bK/vol9.zarr, and the labels splatted into OUT/bK/target.zarr (tools/irtarget.py's encoding: 0 = no target,
1 + 254 ink) along the normal over t in [A, B] 9 um voxels (default -1 .. +1: the labels' surface is the papyrus face); no-ink
supervised points are targets too (1), and negative shells at +-3..5 voxels off the sheet (1: no ink). OUT/items.tsv lists the boxes in `mega ft`'s format; OUT/boxes.txt the boxes read (build/reserved).
Training data only: the harness band is kept 500 voxels clear (and the harness's own items are elsewhere)."""
import glob, json, os, subprocess, sys
import numpy as np, tifffile, zarr
from numcodecs import Blosc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import degrade

L, OUT, MODEL = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))
K, E, TA, TB = 12, 1280, -1, 1
for i, a in enumerate(sys.argv):
    if a == "--boxes": K = int(sys.argv[i + 1])
    if a == "--edge": E = int(sys.argv[i + 1])
    if a == "--band": TA, TB = int(sys.argv[i + 1]), int(sys.argv[i + 2])
# --inside: the boxes from the harness band itself (z [50000, 55000)) instead of outside it - user 12-18: only the reserved third is held
# out; the band's labels go to S2 (main), p4h (z 64512-65024, outside the band) stays out as the optimistic measure. --dry: the
# boxes' supervised / ink point counts only, nothing fetched
INSIDE, DRY = "--inside" in sys.argv, "--dry" in sys.argv
Z0, Z1, CLEAR, UM = 50000, 55000, 500, 2.4
URL = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0"

def up5(a):
    h, w = a.shape; yi = np.arange(h * 5) / 5; xi = np.arange(w * 5) / 5
    y0 = np.minimum(yi.astype(int), h - 2); x0 = np.minimum(xi.astype(int), w - 2); fy = (yi - y0)[:, None]; fx = (xi - x0)[None, :]
    return (a[y0][:, x0] * (1 - fy) * (1 - fx) + a[y0 + 1][:, x0] * fy * (1 - fx) + a[y0][:, x0 + 1] * (1 - fy) * fx + a[y0 + 1][:, x0 + 1] * fy * fx)

P, N, I = [], [], []
for seg in sorted(glob.glob(L + "/*/")):
    m = glob.glob(seg + "mesh/*-on-20260411134726-2.4um.tifxyz")
    if not m: continue
    X, Y, Zm = (tifffile.imread(f"{m[0]}/{c}.tif").astype(np.float32) for c in "xyz")
    lab = glob.glob(seg + "ink-labels/*/*/")[0]
    inkz = zarr.open(lab + "inklabels.zarr", mode="r")["2"]; supz = zarr.open(lab + "supervision.zarr", mode="r")["2"]
    for r0 in range(0, Zm.shape[0] - 1, 64):   # by bands of mesh rows (the label arrays are large)
        r1 = min(r0 + 65, Zm.shape[0])
        if r1 - r0 < 2: continue
        Xs, Ys, Zs = X[r0:r1], Y[r0:r1], Zm[r0:r1]; ok0 = (Zs > 0) & np.isfinite(Zs)
        if not ok0.any(): continue
        ink = inkz[r0 * 5:r1 * 5]; sup = supz[r0 * 5:r1 * 5]
        x, y, z = up5(Xs), up5(Ys), up5(Zs); okm = up5(ok0.astype(np.float32)) > 0.999
        h, w = min(x.shape[0], ink.shape[0]), min(x.shape[1], ink.shape[1])
        x, y, z, okm, ink, sup = x[:h, :w], y[:h, :w], z[:h, :w], okm[:h, :w], ink[:h, :w], sup[:h, :w]
        pos = np.stack([z, y, x], -1)
        nr = np.cross(np.gradient(pos, axis=1), np.gradient(pos, axis=0)); nr /= np.maximum(np.linalg.norm(nr, axis=-1, keepdims=True), 1e-9)
        sel = okm & (sup > 127) & (((z >= Z0) & (z < Z1)) if INSIDE else ((z < Z0 - CLEAR) | (z >= Z1 + CLEAR)))
        sel[-5:] = False   # (the band's last rows overlap the next band's first)
        P.append(pos[sel]); N.append(nr[sel]); I.append(ink[sel] > 127)
    print(f"{os.path.basename(seg[:-1])}: {sum(len(p) for p in P)} supervised points so far", flush=True)
P, N, I = np.concatenate(P).astype(np.float32), np.concatenate(N).astype(np.float32), np.concatenate(I)
print(f"{len(P)} supervised points outside the band (+-{CLEAR}), ink {I.mean():.3f}", flush=True)
lo = np.floor(P.min(0)).astype(int)
# greedy boxes by histograms of E/2 cells (a box anchored at cell c covers cells c .. c+1 on each axis): no full-point scans per
# candidate (79.7M points); the exact point masks only for the chosen boxes
cell = np.floor((P - lo) / (E // 2)).astype(np.int32)
key = lambda c: (c[..., 0].astype(np.int64) * 4096 + c[..., 1]) * 4096 + c[..., 2]
cnt = {}; inkc = {}
uk, inv, cn = np.unique(key(cell), return_inverse=True, return_counts=True)
ik = np.bincount(inv, weights=I.astype(np.float64), minlength=len(uk))
cnt = dict(zip(uk.tolist(), cn.tolist())); inkc = dict(zip(uk.tolist(), ik.tolist()))
cells = np.stack([uk // (4096 * 4096), (uk // 4096) % 4096, uk % 4096], 1)
taken = set(); boxes = []; used = np.zeros(len(P), bool)
for _ in range(K):
    best, bc = -1, None
    for c in cells:
        o = lo + c * (E // 2)
        if not INSIDE and o[0] < Z1 + CLEAR and o[0] + E > Z0 - CLEAR: continue
        if INSIDE and o[0] + E > 64512 - 512 and o[0] < 65024 + 512: continue   # (never p4h: band boxes end by z ~56300 anyway)
        ks = [((c[0] + a) * 4096 + c[1] + b) * 4096 + c[2] + d for a in (0, 1) for b in (0, 1) for d in (0, 1)]
        if any(k in taken for k in ks): continue
        sc_ = sum(cnt.get(k, 0) + inkc.get(k, 0) for k in ks)
        if sc_ > best: best, bc = sc_, (c, ks)
    if bc is None or best <= 0: break
    c, ks = bc; o = lo + c * (E // 2); taken.update(ks)
    inb = np.all((P >= o + 32) & (P < o + E - 32), 1)
    boxes.append((o, inb))
    if DRY: print(f"box {len(boxes) - 1}: z0 {o[0]} y0 {o[1]} x0 {o[2]}: {inb.sum()} supervised points, ink {I[inb].mean() if inb.any() else 0:.3f}", flush=True)
if DRY: sys.exit(0)
del cell, inv

def fetch_box(url, d, o, e, c=128):
    import urllib.request
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(d + "/.zarray"): open(d + "/.zarray", "wb").write(urllib.request.urlopen(url + "/.zarray").read())
    ks = [f"{a}/{b}/{c_}" for a in range(o[0] // c, (o[0] + e - 1) // c + 1) for b in range(o[1] // c, (o[1] + e - 1) // c + 1)
          for c_ in range(o[2] // c, (o[2] + e - 1) // c + 1)]
    todo = [k for k in ks if not os.path.exists(f"{d}/{k}")]
    for k in todo: os.makedirs(os.path.dirname(f"{d}/{k}"), exist_ok=True)
    p = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c", f'curl -sf --retry 3 -o "{d}/{{}}.part" "{url}/{{}}" && mv "{d}/{{}}.part" "{d}/{{}}" || rm -f "{d}/{{}}.part"'],
                         stdin=subprocess.PIPE, text=True)
    p.communicate("\n".join(todo))

s = 9.362 / UM
os.makedirs(OUT, exist_ok=True)
items = open(f"{OUT}/items.tsv", "w"); items.write("# name\tvol9\ttarget\tconf\tweight\tenc\tsrc\n")
bx = open(f"{OUT}/boxes.txt", "w")
for k, (o, inb) in enumerate(boxes):
    d = f"{OUT}/b{k}"; os.makedirs(d + "/src", exist_ok=True)
    fetch_box(URL, d + "/src/ct.zarr", o, E)
    v = zarr.open(d + "/src/ct.zarr", mode="r")[o[0]:o[0] + E, o[1]:o[1] + E, o[2]:o[2] + E]
    v9 = degrade.downscale(v, UM, MODEL, np.random.default_rng(100 + k))
    comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    zo = zarr.open(d + "/vol9.zarr", mode="w", shape=v9.shape, chunks=(128, 128, 128), dtype="u1", compressor=comp, zarr_format=2); zo[:] = v9
    tg = np.zeros(v9.shape, np.uint8)
    p9 = (P[inb] - o - (s - 1) / 2) / s; n9 = N[inb]; val = np.where(I[inb], 255, 1).astype(np.uint8)
    # negative shells (no ink off the sheet), only where it is air or papyrus interior: not within 2 voxels of any papyrus/air
    # boundary, where every sheet's face lies - a neighbour's inked face included (a scroll's sheets are ~10-20 voxels apart)
    from scipy.ndimage import gaussian_filter, distance_transform_edt
    vs = gaussian_filter(v9.astype(np.float32), 1.0); nz_ = v9[v9 > 0]
    hh = np.bincount(nz_, minlength=256).astype(np.float64); pp = hh / hh.sum(); cc = np.cumsum(pp); mu = np.cumsum(pp * np.arange(256))
    pap = vs > np.argmax((mu[-1] * cc - mu) ** 2 / np.maximum(cc * (1 - cc), 1e-12))
    okneg = (distance_transform_edt(pap) > 2) | (distance_transform_edt(~pap) > 2); del vs
    for t in list(np.arange(-5, -2.99, 0.5)) + list(np.arange(3, 5.01, 0.5)):
        q = np.rint(p9 + t * n9).astype(int); okq = np.all((q >= 0) & (q < np.array(v9.shape)), 1)
        okq[okq] = okneg[q[okq, 0], q[okq, 1], q[okq, 2]]
        tg[q[okq, 0], q[okq, 1], q[okq, 2]] = np.maximum(tg[q[okq, 0], q[okq, 1], q[okq, 2]], 1)
    for t in np.arange(TA, TB + 0.01, 0.5):
        q = np.rint(p9 + t * n9).astype(int); okq = np.all((q >= 0) & (q < np.array(v9.shape)), 1)
        np.maximum.at(tg, (q[okq, 0], q[okq, 1], q[okq, 2]), val[okq])
    zt = zarr.open(d + "/target.zarr", mode="w", shape=v9.shape, chunks=(128, 128, 128), dtype="u1", compressor=comp, zarr_format=2); zt[:] = tg
    items.write(f"p4t{k}\t{os.path.abspath(d)}/vol9.zarr\t{os.path.abspath(d)}/target.zarr\t-\t1\tirt\tscroll:PHercParis4,labels:vc-ink-human\n"); items.flush()
    bx.write(f"PHercParis4 20260411134726 {o[0]} {o[1]} {o[2]} {o[0] + E} {o[1] + E} {o[2] + E}\n"); bx.flush()
    print(f"b{k} at {o.tolist()}: {inb.sum()} points, ink {I[inb].mean():.3f}, vol9 {v9.shape}, target voxels {int((tg > 0).sum())}", flush=True)
    import shutil; shutil.rmtree(d + "/src")   # (the 2.4 um chunks: re-fetchable, ~2 GB a box)
