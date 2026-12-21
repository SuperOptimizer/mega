"""fibredrift.py CHAINS_H CHAINS_V Z0 Y0 X0 UMB [NAME=]DIR...: does a solve keep traced fibres on their turn? psi = S - hand theta/2pi at points 6
vox apart along every chain; the drift between points L vox apart (not wrapped; a chain stays on one sheet, but for tracer hops, which
every solve shares). Per family and L: pairs, RMS and p50 of the drift in vox, the part beyond 1/4 and 1/2 turn. The cross test: solve
with TRAIN=s and score here, or with TRAIN=hv and score with holdlong."""
import sys, numpy as np
from scipy.ndimage import map_coordinates
a = sys.argv; B0 = np.array(list(map(int, a[3:6]))); U = np.loadtxt(a[6]); PITCH = 21.7
def load(fn):
    F = np.load(fn); pts, off = F["pts"].astype(float) + B0, F["off"]; P, CH, TH = [], [], []
    for k in range(len(off) - 1):
        q = pts[off[k]:off[k + 1]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if L[-1] < 24: continue
        s = np.arange(0, L[-1], 6.0); q = np.stack([np.interp(s, L, q[:, i]) for i in range(3)], 1)
        TH.append(np.unwrap(np.arctan2(q[:, 1] - np.interp(q[:, 0], U[:, 0], U[:, 1]), q[:, 2] - np.interp(q[:, 0], U[:, 0], U[:, 2])))); P.append(q); CH.append(np.full(len(s), k))
    P, CH, TH = map(np.concatenate, (P, CH, TH)); return P, CH, TH, np.hypot(P[:, 1] - np.interp(P[:, 0], U[:, 0], U[:, 1]), P[:, 2] - np.interp(P[:, 0], U[:, 0], U[:, 2]))
fam = {"H": load(a[1]), "V": load(a[2])}
for item in a[7:]:
    nm, _, d = item.rpartition("="); S = np.load(f"{d}/S.npy"); g = open(f"{d}/grid.txt").read().split(); ZA, DZ, NT, DR, hand = int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
    print(nm or d)
    for f, (P, CH, TH, R) in fam.items():
        ok = (P[:, 0] >= ZA) & (P[:, 0] <= int(g[2])) & (R < DR * (S.shape[2] - 1))
        v = map_coordinates(np.concatenate([S, S[:, :1]], 1), [np.clip((P[:, 0] - ZA) / DZ, 0, S.shape[0] - 1.001), np.mod(TH, 2 * np.pi) / (2 * np.pi) * NT, np.clip(R / DR, 0, S.shape[2] - 1.001)], order=1, mode="nearest") - hand * TH / (2 * np.pi)
        for L in (4, 20, 40, 80):
            i = np.arange(len(P) - L); i = i[(CH[i] == CH[i + L]) & ok[i] & ok[i + L]]; e = v[i + L] - v[i]; w = np.abs(e)
            if len(i) > 50: print(f"  {f} {L * 6:3d} vox: {len(i):7d} pairs, RMS {np.sqrt(np.mean(e ** 2)) * PITCH:5.2f} vox, p50 {np.median(w) * PITCH:4.2f}, > 1/4 turn {(w > .25).mean():6.2%}, > 1/2 {(w > .5).mean():6.2%}")
