"""slabscore.py K ITEMDIR PREDNAME... : a 3D prediction scored with ink_9um's protocol (tools/basesurf.py): per surface point, the
prediction sampled (trilinear) at offsets -K..+K voxels along the normal (step 1: 2K + 1 layers, as its 21-layer surface volume for
K 10), reduced by max and by mean; AUC of each against the IR ink, the same points. Prints one line per PREDNAME."""
import json, subprocess, sys
import numpy as np
from scipy.ndimage import map_coordinates
K, it = int(sys.argv[1]), sys.argv[2]
S = np.load(it + "/surf.npz"); pos0, nrm, ink = S["pos"].astype(np.float64), S["nrm"].astype(np.float64), S["ink"].astype(bool)
def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
for name in sys.argv[3:]:
    pd = f"{it}/pred-{name}"; j = json.load(open(pd + "/infer.json"))
    pr = np.frombuffer(subprocess.run(["zstd", "-dqc", pd + "/ink.u8.zst"], capture_output=True, check=True).stdout, np.uint8).reshape(j["shape"])
    pos = pos0 - np.array(j["origin"], np.float64)
    inside = np.all((pos >= 0) & (pos <= np.array(j["shape"]) - 1), 1)
    L = np.stack([map_coordinates(pr, (pos[inside] + d * nrm[inside]).T, order=1, mode="nearest") for d in range(-K, K + 1)]).astype(np.float32)
    y = ink[inside]
    print(f"{it.rstrip('/').split('/')[-1]} {name}: K {K}: max AUC {auc(L.max(0), y):.4f}  mean AUC {auc(L.mean(0), y):.4f}  centre AUC {auc(L[K], y):.4f}  ({inside.sum()} points)", flush=True)
