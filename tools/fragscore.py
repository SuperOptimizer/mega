"""fragscore.py FRAGDIR PREDDIR [FRAGDIR PREDDIR ...] [--k K,...] [--png OUT.png] [--shift S] (several pairs are scored as one pooled set, e.g.
the Paris 4 band's boxes): scores a 3D ink prediction (PREDDIR/ink.u8.zst over FRAGDIR/vol9.zarr,
from `mega infer`) against the fragment's IR ink on its surface (FRAGDIR/surf.npz, tools/fragprep.py). For each surface point the
prediction is sampled (trilinear) along the normal at offsets -k..+k voxels (step 0.5) and the maximum kept: a thin slab around the
surface (the normal's sign is not trusted, so the slab is symmetric). Prints AUC, the best F1 and F1 at p 0.5, per k; the PNG
shows prediction | IR ink on the label grid for the first k."""
import json, subprocess, sys
import numpy as np
from scipy.ndimage import map_coordinates

ks = [0, 1, 2, 3, 4]
png = None
shift = 0.0
args, i = [], 1
while i < len(sys.argv):
    if sys.argv[i] == "--k": ks = [float(v) for v in sys.argv[i + 1].split(",")]; i += 2
    elif sys.argv[i] == "--png": png = sys.argv[i + 1]; i += 2
    elif sys.argv[i] == "--shift": shift = float(sys.argv[i + 1]); i += 2   # (the surface moved S voxels along its normal first: the
                                                                         # labels' measured offset from the ink, mega 2026-12-17)
    else: args.append(sys.argv[i]); i += 1
sets = []
for fd, pd in zip(args[0::2], args[1::2]):
    S = np.load(fd + "/surf.npz")
    j = json.load(open(pd + "/infer.json"))
    pos = S["pos"] + shift * S["nrm"] - np.array(j["origin"], np.float32)
    pr = np.frombuffer(subprocess.run(["zstd", "-dqc", pd + "/ink.u8.zst"], capture_output=True, check=True).stdout, np.uint8).reshape(j["shape"])
    inside = np.all((pos >= 0) & (pos <= np.array(j["shape"]) - 1), 1)
    sets.append((pos, S["nrm"], S["ink"].astype(bool), inside, pr, S["ij"], S["shape"]))
fd = " + ".join(args[0::2])
ink = np.concatenate([s_[2] for s_ in sets]); inside = np.concatenate([s_[3] for s_ in sets])
pos = np.concatenate([s_[0] for s_ in sets])

def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
def f1(pred, y):
    tp = (pred & y).sum(); return 2 * tp / max(pred.sum() + y.sum(), 1)
rows = []
print(f"{fd}: {inside.sum()} of {len(pos)} surface points inside the prediction, ink {ink[inside].mean():.4f}")
first = None
for k in ks:
    parts = []
    for p_, n_, _, _, pr_, _, _ in sets:
        b_ = np.zeros(len(p_), np.float32)
        for t in np.arange(-k, k + 0.25, 0.5):
            b_ = np.maximum(b_, map_coordinates(pr_, (p_ + t * n_).T, order=1, mode="nearest").astype(np.float32) / 255)
        parts.append(b_)
    best = np.concatenate(parts)
    s, y = best[inside], ink[inside]
    ths = np.linspace(0.02, 0.98, 49)
    f1s = [f1(s > t, y) for t in ths]
    b = int(np.argmax(f1s))
    rows.append({"k": k, "auc": round(float(auc(s, y)), 4), "f1": round(float(f1s[b]), 4), "f1_05": round(float(f1(s > 0.5, y)), 4)})
    print(f"  k {k:g}: AUC {auc(s, y):.4f}  best F1 {f1s[b]:.4f} at p {ths[b]:.2f}  F1@0.5 {f1(s > 0.5, y):.4f}  predicted ink {(s > 0.5).mean():.4f}")
    if first is None: first = best
# a probe line for the status page (MEGA_STATUS_RUN = the run's name; ITEM = MEGA_STATUS_ITEM, default the first dir's name)
import os, socket, time
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
if os.environ.get("MEGA_STATUS_RUN"):
    best = max(rows, key=lambda r: r["auc"])
    d = os.environ.get("MEGA_STATUS_DIR", MEGA_DATA + "/status"); os.makedirs(d, exist_ok=True)
    run = "".join(c if c.isalnum() or c in "._-" else "-" for c in os.environ["MEGA_STATUS_RUN"])
    item = os.environ.get("MEGA_STATUS_ITEM", os.path.basename(args[0].rstrip("/")))
    line = {"t": round(time.time(), 1), "run": run, "kind": "val", "event": "probe", "host": socket.gethostname(),
            "scores": {item: best}, "ckpt": os.environ.get("MEGA_STATUS_CKPT", "")}
    if os.environ.get("NWCQ_JOB"): line["nwcq"] = os.environ["NWCQ_JOB"]
    with open(f"{d}/{run}.jsonl", "a") as f: f.write(json.dumps(line) + "\n")
if png:
    from PIL import Image
    _, _, _, _, _, ij, shp = sets[0]; first = first[:len(sets[0][0])]; ink = sets[0][2]
    a = np.zeros(tuple(shp), np.uint8); b = np.zeros(tuple(shp), np.uint8)
    a[ij[:, 0], ij[:, 1]] = (first * 255).astype(np.uint8); b[ij[:, 0], ij[:, 1]] = ink * 255
    Image.fromarray(np.concatenate([a, b], 1)).save(png)
