"""driftby.py CHAINS_H CHAINS_V Z0 Y0 X0 UMB REF [NAME=]SOLVE...: phi's drift along traced fibres by wrap spacing. The spacing is REF's (a solve
dir: 1/(dS/drho) averaged over the pair), the same bins for every solve, so that a solve cannot move its own bad pairs to another bin.
Pairs 48 and 120 vox apart: RMS in vox and the part off by > 1/4 turn, per bin."""
import sys, numpy as np
from scipy.ndimage import map_coordinates
a = sys.argv; B0 = np.array(list(map(int, a[3:6]))); U = np.loadtxt(a[6]); PITCH = 21.7; ED = [0, 12, 16, 20, 25, 35, 1e9]
def grid(d): g = open(f"{d}/grid.txt").read().split(); return int(g[1]), int(g[2]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
def load(fn):
    F = np.load(fn); pts, off = F["pts"].astype(float) + B0, F["off"]; P, CH, TH = [], [], []
    for k in range(len(off) - 1):
        q = pts[off[k]:off[k + 1]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if L[-1] < 48: continue
        s = np.arange(0, L[-1], 6.0); q = np.stack([np.interp(s, L, q[:, i]) for i in range(3)], 1); uy, ux = (np.interp(q[:, 0], U[:, 0], U[:, j]) for j in (1, 2))
        P.append(q); CH.append(np.full(len(s), k)); TH.append(np.unwrap(np.arctan2(q[:, 1] - uy, q[:, 2] - ux)))
    P, CH, TH = map(np.concatenate, (P, CH, TH)); return P, CH, TH, np.hypot(P[:, 1] - np.interp(P[:, 0], U[:, 0], U[:, 1]), P[:, 2] - np.interp(P[:, 0], U[:, 0], U[:, 2]))
def at(V, d, P, TH, R):
    ZA, ZB, DZ, NT, DR, h = grid(d); return map_coordinates(np.concatenate([V, V[:, :1]], 1), [np.clip((P[:, 0] - ZA) / DZ, 0, V.shape[0] - 1.001), np.mod(TH, 2 * np.pi) / (2 * np.pi) * NT, np.clip(R / DR, 0, V.shape[2] - 1.001)], order=1), (P[:, 0] >= ZA) & (P[:, 0] <= ZB) & (R < DR * (V.shape[2] - 1))
print("wrap spacing (vox)".ljust(16) + "".join(f"{l:>10.0f}-{h if h < 1e6 else '':<6}" for l, h in zip(ED[:-1], ED[1:])))
for f, fn in (("H", a[1]), ("V", a[2])):
    P, CH, TH, R = load(fn); sl, ok = at(np.gradient(np.load(f"{a[7]}/S.npy"), grid(a[7])[4], axis=2), a[7], P, TH, R); cs = np.r_[0, np.cumsum(sl)]
    for L in (8, 20):
        i = np.arange(len(P) - L); i = i[(CH[i] == CH[i + L]) & ok[i] & ok[i + L]]; sp = 1 / np.maximum((cs[i + L + 1] - cs[i]) / (L + 1), 1e-3); b = np.digitize(sp, ED) - 1; print(f"{f} {L * 6} vox, pairs".ljust(16) + "".join(f"{(b == k).sum():>17d}" for k in range(len(ED) - 1)))
        for it in a[8:]:
            nm, _, d = it.rpartition("="); v = at(np.load(f"{d}/S.npy"), d, P, TH, R)[0] - grid(d)[5] * TH / (2 * np.pi); e = v[i + L] - v[i]
            print(("  " + (nm or d)).ljust(16) + "".join(f"{np.sqrt(np.mean(e[b == k] ** 2)) * PITCH:>9.2f} {(np.abs(e[b == k]) > .25).mean():>6.1%} " for k in range(len(ED) - 1)))
