"""lift25d.py PRED.npy COORDS OUT --scroll S --scan ID [--box E] [--max-boxes K] [--sub N] [--min-points M] [--name NAME] [--like OUT2]
[--labels ID]: a 2D ink map
of a rendered surface band (tools/teach25d.py's output: float32 [H][W], NaN where no window) lifted to 3D soft training items, as
segitems.py lifts ink_9um's labels and pseudo.py --soft writes its targets.
COORDS: float32 [6][h][w] (.npy or .npy.zst) on the map's grid every H/h pixels: level-0 z, y, x of the band's surface (the render's
layer 31) and its unit normal (any sign: the splat is symmetric); NaN or 0 z where no surface.
Every N-th map pixel (default 4) with a finite prediction and a surface becomes a point (p, position, normal). Up to K (default 8) boxes
of E^3 voxels at 9.362 um (default 320; (E x 9.362 / um)^3 of the 2.4 um scan) holding the most points, each through build/reserved
before any chunk is read; the scan's chunks fetched from the open-data S3 (data/sslsources.tsv), degraded by M1 (tools/degrade.py).
Per box OUT-bK/: vol9.zarr (u8), irtarget.zarr (mega ft's irt: 0 no target, 1 + 254 p elsewhere: the mean p of the points splatted
there along the normal at -1.5..+1.5 voxels, step 0.5, only on the sheet: CT smoothed (sigma 1) above the box's Otsu threshold or within
1 voxel of it), prep.json; one items line printed (sources scroll:S,labels:ID,reserved-checked; ID default teach1667).
--like OUT2: OUT2's boxes (OUT2-bK/prep.json) instead of the greedy ones, and OUT2-src's CT chunks (e.g. a band's human label lifted
into the teacher's boxes: its irt 255/1 for p 1/0, so the two targets compare voxel by voxel)."""
import json, os, subprocess, sys
import numpy as np, zarr
from numcodecs import Blosc
from scipy.ndimage import gaussian_filter, distance_transform_edt

a = sys.argv
PRED, CO, OUT = a[1], a[2], a[3]
def arg(k, d): return a[a.index(k) + 1] if k in a else d
SCROLL, SCAN = arg("--scroll", None), arg("--scan", None)
E, KMAX, SUB, MINP = int(arg("--box", 320)), int(arg("--max-boxes", 8)), int(arg("--sub", 4)), int(arg("--min-points", 20000))
NAME = arg("--name", os.path.basename(OUT))
LIKE, LABID = arg("--like", None), arg("--labels", "teach1667")
assert SCROLL and SCAN, "--scroll and --scan"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import degrade
model = json.load(open(ROOT + "/data/degmodel-v1.json"))
src = [l.rstrip("\n").split("\t") for l in open(ROOT + "/data/sslsources.tsv") if not l.startswith("#")]
row = [s for s in src if len(s) > 6 and s[1] == SCROLL and s[2] == SCAN]
assert row, f"{SCROLL} {SCAN} not in data/sslsources.tsv"
MUM, URL = float(row[0][3]), row[0][6] + "/0"

# 1. points
P = np.load(PRED, mmap_mode="r")
if CO.endswith(".zst"): C = np.load(__import__("io").BytesIO(subprocess.run(["zstd", "-dqc", CO], capture_output=True, check=True).stdout))
else: C = np.load(CO)
assert C.shape[0] == 6, C.shape
H, W = P.shape; s = H / C.shape[1]
assert abs(W / C.shape[2] - s) < 1e-6, (P.shape, C.shape)
ii, jj = np.mgrid[0:H:SUB, 0:W:SUB]; ii, jj = ii.ravel(), jj.ravel()
ci, cj = np.minimum((ii / s).astype(int), C.shape[1] - 1), np.minimum((jj / s).astype(int), C.shape[2] - 1)
p = np.asarray(P[ii, jj], np.float64)
zyx = C[:3, ci, cj].T.astype(np.float64); nrm = C[3:, ci, cj].T.astype(np.float64)
ok = np.isfinite(p) & np.all(np.isfinite(zyx), 1) & (zyx[:, 0] > 0) & np.all(np.isfinite(nrm), 1)
p, zyx, nrm = p[ok], zyx[ok], nrm[ok]
nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
print(f"{NAME}: {len(p)} points from {PRED} (every {SUB} px), mean p {p.mean():.3f}", flush=True)

# 2. boxes (as segitems.py)
za = json.loads(subprocess.run(["curl", "-sf", "-A", "curl/8", URL + "/.zarray"], capture_output=True, check=True).stdout)
shp, ch = np.array(za["shape"]), np.array(za["chunks"])
sc = 9.362 / MUM; EL = int(round(E * sc))
lo0 = np.floor(zyx.min(0)).astype(int); cell = np.floor((zyx - lo0) / (EL // 2)).astype(int); uc = np.unique(cell, axis=0)
used = np.zeros(len(zyx), bool); boxes = []; mg = int(32 * sc)
for k in range(KMAX if not LIKE else 0):
    best, bo = 0, None
    for c in uc:
        o = np.clip(lo0 + c * (EL // 2), 0, np.maximum(shp - EL, 0)); inb = np.all((zyx >= o + mg) & (zyx < o + EL - mg), 1) & ~used
        if inb.sum() > best: best, bo = inb.sum(), o
    if bo is None or best < MINP: break
    inb = np.all((zyx >= bo + mg) & (zyx < bo + EL - mg), 1) & ~used; used |= inb
    boxes.append((bo, np.minimum(bo + EL, shp), inb))
if LIKE:
    k = 0
    while os.path.exists(f"{LIKE}-b{k}/prep.json"):
        lo_, hi_ = (np.array(x) for x in json.load(open(f"{LIKE}-b{k}/prep.json"))["box_level0"])
        boxes.append((lo_, hi_, np.all((zyx >= lo_ + mg) & (zyx < hi_ - mg), 1))); k += 1
print(f"{len(boxes)} boxes of {EL}^3 ({MUM} um, degraded) hold {int(used.sum())} of {len(used)} points", flush=True)

def otsu(v):
    h = np.bincount(v.ravel(), minlength=256).astype(np.float64); q = h / h.sum(); w = np.cumsum(q); mu = np.cumsum(q * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"): s_ = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return int(np.nanargmax(s_))
comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
SRC = f"{LIKE or OUT}-src"; os.makedirs(SRC, exist_ok=True)
for k, (lo, hi, inb) in enumerate(boxes):
    od = f"{OUT}-b{k}"; os.makedirs(od, exist_ok=True)
    line = f"{NAME}-b{k}\t{od}/vol9.zarr\t{od}/irtarget.zarr\t-\t1\tirt\tscroll:{SCROLL},labels:{LABID},reserved-checked"
    if os.path.exists(od + "/irtarget.zarr/.zarray"): print(line, flush=True); continue
    box = f"{SCROLL} {SCAN} {lo[0]} {lo[1]} {lo[2]} {hi[0]} {hi[1]} {hi[2]}"
    r = subprocess.run([ROOT + "/build/reserved", "-l", OUT + "-boxes.log", "-"], input=box + "\n", capture_output=True, text=True)
    if r.returncode != 0: print(f"{od}: RESERVED, skipped ({r.stdout.strip()[:120]})", flush=True); continue
    open(od + "/boxes.txt", "w").write(box + "\n")
    d = f"{SRC}/ct.zarr"; os.makedirs(d, exist_ok=True); open(d + "/.zarray", "w").write(json.dumps(za))
    keys = [(i, j, l) for i in range(lo[0] // ch[0], (hi[0] - 1) // ch[0] + 1) for j in range(lo[1] // ch[1], (hi[1] - 1) // ch[1] + 1)
            for l in range(lo[2] // ch[2], (hi[2] - 1) // ch[2] + 1)]
    todo = [t for t in keys if not os.path.exists(f"{d}/{t[0]}/{t[1]}/{t[2]}")]
    for t in todo: os.makedirs(f"{d}/{t[0]}/{t[1]}", exist_ok=True)
    pr = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c", f'curl -sf --retry 3 -o "{d}/{{}}.part" "{URL}/{{}}" && mv "{d}/{{}}.part" "{d}/{{}}" || rm -f "{d}/{{}}.part"'],
                          stdin=subprocess.PIPE, text=True)
    pr.communicate("\n".join(f"{a_}/{b_}/{c_}" for a_, b_, c_ in todo))
    v = degrade.downscale(np.asarray(zarr.open(d, mode="r")[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]), MUM, model, np.random.default_rng(7))
    pos = (zyx[inb] - lo - (sc - 1) / 2) / sc; nr = nrm[inb]; pk = p[inb]
    sh = np.array(v.shape)
    sm = gaussian_filter(v.astype(np.float32), 1.0); nzv = v[v > 0]
    pap = sm > otsu(nzv) if nzv.size > 1000 else np.ones(v.shape, bool)
    sheet = pap | (distance_transform_edt(~pap) <= 1)
    acc = np.zeros(v.shape, np.float32); cnt = np.zeros(v.shape, np.float32)
    for o in np.arange(-1.5, 1.51, 0.5):
        g = np.rint(pos + o * nr).astype(int); m = np.all((g >= 0) & (g < sh), 1); g, w_ = g[m], pk[m]
        m = sheet[g[:, 0], g[:, 1], g[:, 2]]; g, w_ = g[m], w_[m]
        np.add.at(acc, (g[:, 0], g[:, 1], g[:, 2]), w_.astype(np.float32)); np.add.at(cnt, (g[:, 0], g[:, 1], g[:, 2]), 1)
    t = np.where(cnt > 0, 1 + np.rint(254 * np.clip(acc / np.maximum(cnt, 1), 0, 1)), 0).astype(np.uint8)
    for nm_, arr in (("vol9.zarr", v.astype(np.uint8)), ("irtarget.zarr", t)):
        zo = zarr.open(f"{od}/{nm_}", mode="w", shape=tuple(int(x) for x in sh), chunks=(128, 128, 128), dtype="u1", compressor=comp, zarr_format=2); zo[:] = arr
    json.dump({"name": NAME, "scroll": SCROLL, "scan": SCAN, "degraded_from_um": MUM, "pred": PRED, "box_level0": [lo.tolist(), hi.tolist()],
               "shape9": sh.tolist(), "points": int(inb.sum()), "mean_p": float(pk.mean()), "target_vox": int((t > 0).sum()),
               "target_mean": float(t[t > 0].mean()) if (t > 0).any() else 0.0}, open(od + "/prep.json", "w"), indent=1)
    print(line, flush=True)
    print(f"  {od}: {sh.tolist()}, {int(inb.sum())} points (mean p {pk.mean():.3f}), {int((t > 0).sum())} target voxels", flush=True)
