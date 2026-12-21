"""seams.py WORK UMB CHAINS_V Z0 Y0 X0 [CHAINS_H]: is S of slabs.py (WORK/S.npy, joined; nodes not solved are nan) smooth across the slabs' joints? Traced V fibres, pieces of 24 and
48 voxels: how far psi slides (turns; and vox) over a piece that crosses a joint against pieces that cross none; and the steps of S between z nodes along the CT's sheets are not needed for it."""
import sys, numpy as np
from scipy.ndimage import map_coordinates
a = sys.argv; W, U = a[1], np.loadtxt(a[2]); S = np.load(f"{W}/S.npy", mmap_mode="r"); g = open(f"{W}/grid.txt").read().split(); ZA, DZ, NT, DR, h = int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11]); P = 12
C = np.load(a[3]); pts, off = C["pts"].astype(float) + np.array(list(map(int, a[4:7]))), C["off"]; ok = np.isfinite(np.asarray(S[:, 0, 100])); i0 = np.nonzero(ok)[0]; lo, hi = i0[0], i0[-1]; V = np.asarray(S[lo:hi + 1]); V = np.concatenate([V, V[:, :1]], 1); zl = ZA + lo * DZ; print("nodes", lo, hi, "z", zl, ZA + hi * DZ)
at = lambda V, z, t, r: map_coordinates(V, [(z - zl) / DZ, np.mod(t, 2 * np.pi) / (2 * np.pi) * NT, r / DR], order=1)
G = np.gradient(V, DR, axis=2); st = [ZA + (k * P + (13.5 if k % 2 == 0 else 13.5)) * DZ for k in range(200)]; joints = np.array(sorted({ZA + (k * P + x) * DZ for k in range(0, 200, 2) for x in (13.5, 25.5)})); R = {24: [], 48: []}
for k in range(len(off) - 1):
    q = pts[off[k]:off[k + 1]]
    if abs(q[-1, 0] - q[0, 0]) < 24: continue
    if q[0, 0] > q[-1, 0]: q = q[::-1]
    z = q[:, 0]; 
    if (np.diff(z) < -.5).any(): continue
    z = np.maximum.accumulate(z) + np.arange(len(z)) * 1e-6; s = np.arange(np.ceil(max(z[0], zl) / 4) * 4, min(z[-1], ZA + hi * DZ), 4.)
    if len(s) < 7: continue
    y, x = np.interp(s, z, q[:, 1]), np.interp(s, z, q[:, 2]); uy, ux = (np.interp(s, U[:, 0], U[:, j]) for j in (1, 2)); t = np.unwrap(np.arctan2(y - uy, x - ux)); r = np.hypot(y - uy, x - ux)
    if r.max() > DR * (V.shape[2] - 2): continue
    v = at(V, s, t, r) - h * t / (2 * np.pi); sl = at(G, s, t, r)
    for L in R:
        n = L // 4
        for i in range(0, len(s) - n, 2): R[L].append((v[i + n] - v[i], ((joints > s[i]) & (joints < s[i + n])).any(), max(sl[i], .005), s[i]))
for L, v in R.items():
    v = np.array(v); c = v[:, 1] > 0; e = abs(v[:, 0])
    for nm, m in (("across a joint", c), ("inside a slab ", ~c)): print(f"{L} vox, {nm}: {m.sum():6d} pieces, slide p50 {np.median(e[m]):.3f} p90 {np.percentile(e[m], 90):.3f} turn, > 1/4 {(e[m] > .25).mean():.2%}, > 1/2 {(e[m] > .5).mean():.2%}, vox p50 {np.median(e[m] / v[m, 2]):.2f}")
