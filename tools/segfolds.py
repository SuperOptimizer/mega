"""segfolds.py STAGE TARGET OUT.npz [--cell 4] [--r 3] [--min-ink 100]: leave-one-segment-out folds for teach3d2.py on a teach/pilot
box. Each labelled voxel of TARGET (irt, 0 = no label) is given to the nearest labelled item's surface (STAGE/geom/<item>/r9 pos,
pixels the item's lab.npz supports; lab -> r9 by lab[round(i f), round(j f)], f = 3.90083 / 4) within --r cells, on a grid of
--cell box voxels (cell i centred on box voxel cell * i). Items with >= --min-ink ink pixels get folds 1..K; other items' voxels and
voxels near no item are fold 0 (always fitted on, never scored). OUT.npz: fold (u8, the cell grid), names (fold k = names[k - 1]),
cell. CPU; scipy."""
import os, subprocess, sys
import numpy as np, zarr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vccodec
from scipy.spatial import cKDTree
a = sys.argv[1:]
def opt(k, d):
    global a
    if k in a: i = a.index(k); v = a[i + 1]; a = a[:i] + a[i + 2:]; return v
    return d
CELL = int(opt("--cell", "4")); R = float(opt("--r", "3")); MI = int(opt("--min-ink", "100"))
stage, target, out = a[:3]
F = 3.90083 / 4
def zf(p, dt): return np.frombuffer(subprocess.run(["zstd", "-dqc", p], capture_output=True, check=True).stdout, dt)
TG = zarr.open(target, mode="r"); S = TG.shape; G = tuple((s + CELL - 1) // CELL for s in S)
pts, ids, names, inkn = [], [], [], []
for it in sorted(os.listdir(f"{stage}/items")):
    g = f"{stage}/geom/{it}/r9"
    if not os.path.exists(f"{g}/pos.f32.zst") or not os.path.exists(f"{stage}/items/{it}/lab.npz"): continue
    L = np.load(f"{stage}/items/{it}/lab.npz"); ink, sup = L["ink"], L["sup"]
    _, H, W = map(int, open(f"{g}/dims.txt").read().split()[:3])
    pos = zf(f"{g}/pos.f32.zst", np.float32).reshape(H, W, 3); msk = zf(f"{g}/mask.u8.zst", np.uint8).reshape(H, W)
    ii = np.clip(np.rint(np.arange(H) * F).astype(int), 0, ink.shape[0] - 1); jj = np.clip(np.rint(np.arange(W) * F).astype(int), 0, ink.shape[1] - 1)
    ik = ink[ii][:, jj] > 0; sp = (sup[ii][:, jj] > 0) & (msk > 0)
    if not sp.any(): continue
    c = np.unique(np.rint(pos[sp][:, ::-1] / CELL).astype(np.int32), axis=0)   # (xyz box voxels -> zyx cells)
    names.append(it); inkn.append(int((ik & sp).sum())); pts.append(c); ids.append(np.full(len(c), len(names) - 1, np.int32))
    print(f"segfolds: {it}: {len(c)} cells, {inkn[-1]} ink px", flush=True)
P = np.concatenate(pts); I = np.concatenate(ids)
inkitems = [k for k in range(len(names)) if inkn[k] >= MI]
fid = np.zeros(len(names) + 1, np.uint8)
for j, k in enumerate(inkitems): fid[k] = j + 1
lab = np.zeros(G, bool)   # (cells holding a labelled voxel, by the voxel's nearest cell centre)
for z0 in range(0, S[0], 128):
    t = np.asarray(TG[z0:z0 + 128]) > 0
    z, y, x = np.nonzero(t)
    lab[np.minimum(np.rint((z + z0) / CELL).astype(int), G[0] - 1), np.minimum(np.rint(y / CELL).astype(int), G[1] - 1), np.minimum(np.rint(x / CELL).astype(int), G[2] - 1)] = True
q = np.argwhere(lab)
d, j = cKDTree(P).query(q, distance_upper_bound=R)
fold = np.zeros(G, np.uint8)
ok = np.isfinite(d)
fold[tuple(q[ok].T)] = fid[I[j[ok]]]
np.savez_compressed(out, fold=fold, names=np.array([names[k] for k in inkitems]), cell=CELL)
print(f"segfolds: {lab.sum()} labelled cells; near an item {ok.sum()}; per fold " + ", ".join(f"{k + 1} {names[i]} {(fold == k + 1).sum()}" for k, i in enumerate(inkitems)))
