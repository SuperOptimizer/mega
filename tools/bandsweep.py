"""bandsweep.py BAND ITEMS [LABEL]: where a rendered band's surface sits against the ink, along its normal. BAND: a2's band dir
(geo.npy.zst: level-0 position and outward normal every 4th px); ITEMS: the lift prefix whose boxes (ITEMS-bK: vol9.zarr at 9.362 um,
prep.json) cover it. Per offset o (-6..6 voxels at 9.362 um): mean CT on the surface points (where the sheet is) and the CT ink
contrast k(o) = (mean on ink - mean on no ink) / sd on no ink, ink and no ink from the it5 teacher ($MEGA_DATA/teach/BANDNAME/it5-rev.npy:
p >= 0.7 / p <= 0.3) and, where the band has one, the human label (255 / 110)."""
import io, json, os, subprocess, sys
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np, zarr
from PIL import Image
from scipy.ndimage import map_coordinates
Image.MAX_IMAGE_PIXELS = None
BAND, ITEMS = sys.argv[1], sys.argv[2]
TP = sys.argv[3] if len(sys.argv) > 3 else f"{MEGA_DATA}/teach/{os.path.basename(BAND.rstrip('/'))}/it5-rev.npy"
G = np.load(io.BytesIO(subprocess.run(["zstd", "-dqc", BAND + "/geo.npy.zst"], capture_output=True, check=True).stdout))
tp = np.load(TP, mmap_mode="r")
s = tp.shape[0] // G.shape[1]
ii, jj = np.mgrid[0:G.shape[1], 0:G.shape[2]]
tpv = np.asarray(tp[ii.ravel() * s, jj.ravel() * s])
L = np.asarray(Image.open(BAND + "/label.png"))[ii.ravel() * s, jj.ravel() * s] if os.path.exists(BAND + "/label.png") else None
zyx = G[:3].reshape(3, -1).T.astype(np.float64); nrm = G[3:].reshape(3, -1).T.astype(np.float64)
ok = np.all(np.isfinite(zyx), 1) & np.all(np.isfinite(nrm), 1)
acc = {}
k = 0
while os.path.exists(f"{ITEMS}-b{k}/prep.json"):
    j = json.load(open(f"{ITEMS}-b{k}/prep.json")); lo = np.array(j["box_level0"][0]); sc = 9.362 / j["degraded_from_um"]; sh = np.array(j["shape9"])
    p9 = (zyx - lo - (sc - 1) / 2) / sc
    inb = ok & np.all((p9 >= 8) & (p9 < sh - 8), 1)
    v = zarr.open(f"{ITEMS}-b{k}/vol9.zarr", mode="r")[:].astype(np.float32)
    for o in range(-6, 7):
        c = map_coordinates(v, (p9[inb] + o * nrm[inb]).T, order=1, mode="nearest")
        a = acc.setdefault(o, {"all": [], "ti": [], "tn": [], "hi": [], "hn": []})
        t = tpv[inb]; a["all"].append(c); a["ti"].append(c[t >= 0.7]); a["tn"].append(c[t <= 0.3])
        if L is not None: h = L[inb]; a["hi"].append(c[h == 255]); a["hn"].append(c[h == 110])
    k += 1
def kk(i, n):
    i, n = np.concatenate(i), np.concatenate(n)
    return (i.mean() - n.mean()) / (n.std() + 1e-6) if len(i) > 100 and len(n) > 100 else float("nan")
print(f"{os.path.basename(BAND.rstrip('/'))} ({k} boxes): o  CT  k(teacher)  k(label)")
for o in sorted(acc):
    a = acc[o]
    print(f"  {o:+d}  {np.concatenate(a['all']).mean():6.1f}  {kk(a['ti'], a['tn']):+.3f}  {kk(a['hi'], a['hn']) if L is not None else float('nan'):+.3f}")
