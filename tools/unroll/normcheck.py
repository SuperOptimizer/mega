"""normcheck.py CHAINS_H CHAINS_V Z0 Y0 X0 UMB NORMALS.npz REF ZA DZ NT DR: do the CT's sheet directions follow the traced fibres? Along each fibre the
change of rho the directions predict, summed, against the fibre's own: RMS and signed mean of the gap in vox, and in turns (over REF's local spacing) beside REF's own drift on the same pairs, over 48, 120, 480 vox, by REF's wrap spacing."""
import sys, numpy as np
from scipy.ndimage import map_coordinates
a = sys.argv; B0 = np.array(list(map(int, a[3:6]))); U = np.loadtxt(a[6]); N = np.load(a[7]); ref = a[8]; ZA, DZ, NT, DR = int(a[9]), float(a[10]), int(a[11]), float(a[12]); ED = [0, 12, 16, 20, 25, 35, 1e9]
P_ = lambda V: np.concatenate([V, V[:, :1]], 1)
S0 = P_(np.load(f"{ref}/S.npy")); SL = P_(np.gradient(np.load(f"{ref}/S.npy"), DR, axis=2)); N = {k: P_(N[k]) for k in ("dt", "dz")}
def at(V, z, th, r): return map_coordinates(V, [np.clip((z - ZA) / DZ, 0, V.shape[0] - 1.001), np.mod(th, 2 * np.pi) / (2 * np.pi) * NT, np.clip(r / DR, 0, V.shape[2] - 1.001)], order=1)
for f, fn in (("H", a[1]), ("V", a[2])):
    F = np.load(fn); pts, off = F["pts"].astype(float) + B0, F["off"]; G = {8: [], 20: [], 80: []}
    for k in range(len(off) - 1):
        q = pts[off[k]:off[k + 1]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if L[-1] < 54: continue
        s = np.arange(0, L[-1], 6.0); q = np.stack([np.interp(s, L, q[:, i]) for i in range(3)], 1); uy, ux = (np.interp(q[:, 0], U[:, 0], U[:, j]) for j in (1, 2)); th = np.unwrap(np.arctan2(q[:, 1] - uy, q[:, 2] - ux)); r = np.hypot(q[:, 1] - uy, q[:, 2] - ux)
        if q[:, 0].min() < ZA or q[:, 0].max() > ZA + DZ * (len(SL) - 1) or r.max() > 980: continue
        g = np.diff(th) * NT / (2 * np.pi) * .5 * (lambda v: v[1:] + v[:-1])(at(N["dt"], q[:, 0], th, r)) + np.diff(q[:, 0]) / DZ * .5 * (lambda v: v[1:] + v[:-1])(at(N["dz"], q[:, 0], th, r)); e = np.r_[0, np.cumsum(np.diff(r) - g)]; sl = at(SL, q[:, 0], th, r); et = np.r_[0, np.cumsum((np.diff(r) - g) * .5 * (sl[1:] + sl[:-1]))]; ps = at(S0, q[:, 0], th, r) + th / (2 * np.pi); c = np.r_[0, np.cumsum(sl)]
        for n in G:
            if len(e) > n: G[n].append(np.stack([e[n:] - e[:-n], (n) / np.maximum(c[n:len(e)] - c[:len(e) - n], 1e-3), et[n:] - et[:-n], ps[n:] - ps[:-n]], 1))
    for n, v in G.items():
        if not v: continue
        v = np.concatenate(v); b = np.digitize(v[:, 1], ED) - 1; R_ = lambda x: np.sqrt((x ** 2).mean()); far = lambda x: (abs(x) > .25).mean()
        print(f"{f} {n * 6:3d} vox: {len(v):6d} pairs, gap RMS {R_(v[:, 0]):5.2f} vox, mean {v[:, 0].mean():+.2f} | off by > 1/4 turn, directions / phi: all {far(v[:, 2]):.1%} / {far(v[:, 3]):.1%}; by spacing " + "  ".join(f"{l:.0f}+: {far(v[b == k, 2]):.0%} / {far(v[b == k, 3]):.0%}" for k, l in enumerate(ED[:-1]) if (b == k).any()))
