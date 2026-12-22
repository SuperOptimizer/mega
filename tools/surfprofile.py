"""surfprofile.py FRAGDIR PREDDIR [--name NAME] [--feed FILE]: one-sided profile of a 3D ink prediction along the fragment's surface
normal (FRAGDIR/surf.npz from tools/fragprep.py): AUC against the ink labels and mean p (ink / no ink) at each offset t = -10..+8
voxels (9.362 um), on up to 400k surface points. A model that sees ink peaks near the papyrus face (t = -3..-2 on fragments); a flat
profile means no localized signal. --feed merges the curve into the dashboard's profile feed ({"type":"series","x":"offset um",
"series":{NAME:[[um, auc]]}}; default $MEGA_DATA/profile.json)."""
import json, os, subprocess, sys
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np
from scipy.ndimage import map_coordinates
a = sys.argv[1:]; name = feed = None
if "--name" in a: i = a.index("--name"); name = a[i + 1]; del a[i:i + 2]
if "--feed" in a: i = a.index("--feed"); feed = a[i + 1]; del a[i:i + 2]
fd, pd = a[0].rstrip("/"), a[1].rstrip("/")
name = name or f"{os.path.basename(pd)} {os.path.basename(fd)}"
S = np.load(fd + "/surf.npz"); j = json.load(open(pd + "/infer.json"))
pos = S["pos"] - np.array(j["origin"], np.float32); nrm = S["nrm"]; y = S["ink"].astype(bool)
pr = np.frombuffer(subprocess.run(["zstd", "-dqc", pd + "/ink.u8.zst"], capture_output=True, check=True).stdout, np.uint8).reshape(j["shape"])
ins = np.flatnonzero(np.all((pos >= 0) & (pos <= np.array(j["shape"]) - 1), 1))
sel = np.random.default_rng(0).choice(ins, min(len(ins), 400000), replace=False)
pos, nrm, y = pos[sel], nrm[sel], y[sel]
def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1; return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
print(f"{fd} / {pd}: {len(y)} points, ink {y.mean():.4f}")
pts = []
for t in range(-10, 9):
    s = map_coordinates(pr, (pos + t * nrm).T, order=1, mode="nearest").astype(np.float32) / 255
    A = auc(s, y); pts.append([round(t * 9.362, 1), round(float(A), 4)])
    print(f"  t {t:+3d}: AUC {A:.4f}  mean p ink {s[y].mean():.4f}  no ink {s[~y].mean():.4f}")
if feed is not None:
    f = feed or MEGA_DATA + "/profile.json"
    d = json.load(open(f)) if os.path.exists(f) else {"type": "series", "x": "offset um", "series": {}}
    d["series"][name] = pts
    json.dump(d, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)
