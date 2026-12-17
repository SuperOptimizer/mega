"""poolbox.py NAME BOXDIR...: pooled AUC of the prediction BOXDIR/pred-NAME/ink.u8.zst on the boxes' irtarget voxels (255 ink vs 1 no
ink; soft values 2..254 skipped), offset 0: the leave-one-scroll-out test on a held-out scroll's dense label boxes (tools/segitems.py)."""
import subprocess, sys
import numpy as np, zarr
name, boxes = sys.argv[1], sys.argv[2:]
S, Y = [], []
for b in boxes:
    t = zarr.open(b + "/irtarget.zarr", mode="r")[:]
    p = np.frombuffer(subprocess.run(["zstd", "-dqc", f"{b}/pred-{name}/ink.u8.zst"], capture_output=True, check=True).stdout, np.uint8).reshape(t.shape)
    m = (t == 255) | (t == 1)
    S.append(p[m]); Y.append(t[m] == 255)
s, y = np.concatenate(S).astype(np.float64), np.concatenate(Y)
o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
# (ties: average ranks)
u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True); cs = np.cumsum(cnt); r = (cs - (cnt - 1) / 2.0)[inv]
n1 = y.sum(); n0 = len(y) - n1
print(f"POOL {name}: {len(boxes)} boxes, {len(y)} voxels, ink {y.mean():.3f}, AUC {(r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1):.4f}")
