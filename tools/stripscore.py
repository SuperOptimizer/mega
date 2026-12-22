"""stripscore.py BAND ITEMS PRED [PRED...] [--off K]: a 3D model's ink on a rendered band's surface, as a 2D map, against the band's human
label and the it5 teacher. BAND: a2's band dir (geo.npy.zst: level-0 position and outward normal every 4th px; label.png); ITEMS: the
lift prefix whose boxes cover it (ITEMS-bK/prep.json, tools/lift25d.py) with each box's prediction at ITEMS-bK/pred-NAME/ink.u8.zst
(mega infer over the box's vol9.zarr); PRED: NAMEs. Per geo pixel inside a box (16 voxels clear of its faces): the prediction's max
over -K..K voxels (9.362 um, default 2) along the normal. AUC against the label (255 vs 110) and against the teacher (p >= 0.7 vs
p <= 0.3, TEACH = $MEGA_DATA/teach/BANDNAME/it5-rev.npy), on the pixels the boxes cover."""
import io, json, os, subprocess, sys
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
Image.MAX_IMAGE_PIXELS = None
a = sys.argv
K = int(a[a.index("--off") + 1]) if "--off" in a else 2
pos_args = [x for i, x in enumerate(a[1:], 1) if not x.startswith("--") and a[i - 1] != "--off"]
BAND, ITEMS, NAMES = pos_args[0], pos_args[1], pos_args[2:]
G = np.load(io.BytesIO(subprocess.run(["zstd", "-dqc", BAND + "/geo.npy.zst"], capture_output=True, check=True).stdout))
L = np.asarray(Image.open(BAND + "/label.png"))
TP = np.load(f"{MEGA_DATA}/teach/{os.path.basename(BAND.rstrip('/'))}/it5-rev.npy", mmap_mode="r")
s = L.shape[0] // G.shape[1]
ii, jj = np.mgrid[0:G.shape[1], 0:G.shape[2]]
zyx = G[:3].reshape(3, -1).T.astype(np.float64); nrm = G[3:].reshape(3, -1).T.astype(np.float64)
li, lj = (ii.ravel() * s), (jj.ravel() * s)
lab = L[li, lj]; tp = np.asarray(TP[li, lj])
ok = np.all(np.isfinite(zyx), 1) & (zyx[:, 0] > 0)
def auc(sc, y):
    o = np.argsort(sc, kind="stable"); r = np.empty(len(sc)); r[o] = np.arange(1, len(sc) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
pred = {n: np.full(len(zyx), np.nan) for n in NAMES}
k = 0
while os.path.exists(f"{ITEMS}-b{k}/prep.json"):
    j = json.load(open(f"{ITEMS}-b{k}/prep.json")); lo = np.array(j["box_level0"][0]); sc = 9.362 / j["degraded_from_um"]
    sh = np.array(j["shape9"])
    p9 = (zyx - lo - (sc - 1) / 2) / sc
    inb = ok & np.all((p9 >= 16) & (p9 < sh - 16), 1)
    for n in NAMES:
        f = f"{ITEMS}-b{k}/pred-{n}/ink.u8.zst"
        if not os.path.exists(f): continue
        v = np.frombuffer(subprocess.run(["zstd", "-dqc", f], capture_output=True, check=True).stdout, np.uint8).reshape(sh).astype(np.float32)
        best = np.full(inb.sum(), -1.0)
        for t in range(-K, K + 1):
            q = p9[inb] + t * nrm[inb]
            best = np.maximum(best, map_coordinates(v, q.T, order=1, mode="nearest"))
        cur = pred[n][inb]; pred[n][inb] = np.where(np.isfinite(cur), np.maximum(cur, best), best)
    k += 1
for n in NAMES:
    m = np.isfinite(pred[n])
    mh = m & ((lab == 255) | (lab == 110)); mt = m & np.isfinite(tp) & ((tp >= 0.7) | (tp <= 0.3))
    ah = auc(pred[n][mh], lab[mh] == 255) if mh.any() else float("nan")
    at = auc(pred[n][mt], tp[mt] >= 0.7) if mt.any() else float("nan")
    print(f"{os.path.basename(BAND.rstrip('/'))} {n}: {m.sum()} px in {k} boxes; vs label AUC {ah:.4f} ({mh.sum()} px, ink {(lab[mh] == 255).mean():.3f}); "
          f"vs teacher AUC {at:.4f} ({mt.sum()} px)")
