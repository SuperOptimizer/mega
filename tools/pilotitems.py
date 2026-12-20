"""pilotitems.py STAGE VOL9 OUT [--min-ink 100]: ink3d.py items from a teach/pilot stage on a native 2.4 um box (pilot B: Paris 4,
p4n b0's box): per labelled item OUT/<item>/surf.npz (pos zyx in 9.362 um item voxels, nrm zyx unit, ink 0/1: the labels' supported
pixels on the item's r9 render grid; lab -> r9 by lab[round(i f), round(j f)], f = 3.90083 / 4, ink #2 12-19) and vol9.zarr -> VOL9 (the
box at 9.362 um, box-local). r9 pos / nrm are x y z in box voxels (2.4 um); a box voxel q is item voxel (q - (sc - 1) / 2) / sc, sc =
3.90083 (ink3d's convention). +n = +d (toward the umbilicus; ink #2), which ink3d reads as out of the sheet (papyrus at t < 0) - the
labelled face is the inner one. Items with fewer than --min-ink ink pixels are skipped. Prints one ITEM=DIR spec per item."""
import json, os, subprocess, sys
import numpy as np
SC = 3.90083; F = SC / 4

a = sys.argv[1:]
mi = 100
if "--min-ink" in a: i = a.index("--min-ink"); mi = int(a[i + 1]); a = a[:i] + a[i + 2:]
stage, vol9, out = a[:3]
def zf(p, dt): return np.frombuffer(subprocess.run(["zstd", "-dqc", p], capture_output=True, check=True).stdout, dt)
for it in sorted(os.listdir(f"{stage}/items")):
    if not os.path.isdir(f"{stage}/items/{it}"): continue
    g = f"{stage}/geom/{it}/r9"
    if not os.path.exists(f"{g}/pos.f32.zst"): continue
    L = np.load(f"{stage}/items/{it}/lab.npz"); ink, sup = L["ink"], L["sup"]
    _, H, W = map(int, open(f"{g}/dims.txt").read().split()[:3])
    pos = zf(f"{g}/pos.f32.zst", np.float32).reshape(H, W, 3); nrm = zf(f"{g}/nrm.f32.zst", np.float32).reshape(H, W, 3)
    msk = zf(f"{g}/mask.u8.zst", np.uint8).reshape(H, W)
    ii = np.clip(np.rint(np.arange(H) * F).astype(int), 0, ink.shape[0] - 1); jj = np.clip(np.rint(np.arange(W) * F).astype(int), 0, ink.shape[1] - 1)
    ik = ink[ii][:, jj]; sp = sup[ii][:, jj]
    ok = (msk > 0) & (sp > 0) & np.isfinite(pos).all(2) & np.isfinite(nrm).all(2) & (pos[..., 0] >= 0)
    if int((ok & (ik > 0)).sum()) < mi: continue
    p = pos[ok][:, ::-1].astype(np.float64); n = nrm[ok][:, ::-1].astype(np.float64)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    p9 = (p - (SC - 1) / 2) / SC
    d = f"{out}/{it}"; os.makedirs(d, exist_ok=True)
    np.savez(f"{d}/surf.npz", pos=p9.astype(np.float32), nrm=n.astype(np.float32), ink=(ik[ok] > 0).astype(np.uint8))
    if not os.path.exists(f"{d}/vol9.zarr"): os.symlink(vol9, f"{d}/vol9.zarr")
    print(f"{it}={d}", f"# {int(ok.sum())} points, {int((ok & (ik > 0)).sum())} ink", file=sys.stderr)
    print(f"{it}={d}")
