"""geodrift.py CHAINS_H CHAINS_V Z0 Y0 X0 UMB REF [NAME=]SOLVE...: drift along traced fibres as a distance, which a solve cannot lower by losing turns
(fibredrift and driftby count the solve's own turns). From one end of a pair, phi's sheet is followed to the other end's ray; the gap is the
distance in rho from the fibre to the nearest crossing of that level (120 vox if there is none within it). Off: the gap over 1/4 of REF's local wrap
spacing, bins by that spacing, both fixed for all solves. PAIRS (20000) random pairs per family and distance, the same for every solve."""
import sys, os, numpy as np
from scipy.ndimage import map_coordinates
a = sys.argv; B0 = np.array(list(map(int, a[3:6]))); U = np.loadtxt(a[6]); ED = [0, 12, 16, 20, 25, 35, 1e9]; M = int(os.environ.get("PAIRS", "20000")); rng = np.random.default_rng(3); OFF = np.arange(-120, 121, 1.5)
g = open(f"{a[7]}/grid.txt").read().split(); ZA, ZB, DZ, NT, DR, h = int(g[1]), int(g[2]), int(g[3]), int(g[5]), float(g[7]), float(g[11]); pad = lambda V: np.concatenate([V, V[:, :1]], 1)
def at(V, z, th, r): return map_coordinates(V, [np.clip((z - ZA) / DZ, 0, V.shape[0] - 1.001), np.mod(th, 2 * np.pi) / (2 * np.pi) * NT, np.clip(r / DR, 0, V.shape[2] - 1.001)], order=1)
SL = pad(np.gradient(np.load(f"{a[7]}/S.npy"), DR, axis=2)); J = []
for f, fn in (("H", a[1]), ("V", a[2])):
    F = np.load(fn); pts, off = F["pts"].astype(float) + B0, F["off"]; P, CH, TH = [], [], []
    for k in range(len(off) - 1):
        q = pts[off[k]:off[k + 1]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if L[-1] < 48: continue
        s = np.arange(0, L[-1], 6.0); q = np.stack([np.interp(s, L, q[:, i]) for i in range(3)], 1); uy, ux = (np.interp(q[:, 0], U[:, 0], U[:, j]) for j in (1, 2)); P.append(q); CH.append(np.full(len(s), k)); TH.append(np.unwrap(np.arctan2(q[:, 1] - uy, q[:, 2] - ux)))
    P, CH, TH = map(np.concatenate, (P, CH, TH)); R = np.hypot(P[:, 1] - np.interp(P[:, 0], U[:, 0], U[:, 1]), P[:, 2] - np.interp(P[:, 0], U[:, 0], U[:, 2])); ok = (P[:, 0] >= ZA) & (P[:, 0] <= ZB) & (R > 60) & (R < DR * (SL.shape[2] - 1) - 130); cs = np.r_[0, np.cumsum(at(SL, P[:, 0], TH, R))]
    for L in (20, 80):
        i = np.arange(len(P) - L); i = i[(CH[i] == CH[i + L]) & ok[i] & ok[i + L]]
        if len(i) > 200: i = rng.choice(i, min(M, len(i)), replace=False); J.append((f, L, P[:, 0], TH, R, i, 1 / np.maximum((cs[i + L + 1] - cs[i]) / (L + 1), 1e-3)))
print(" " * 12 + "all: RMS, p50 vox, off; off by wrap spacing " + " ".join(f"{l:.0f}+" for l in ED[:-1]))
for it in a[8:]:
    nm, _, d = it.rpartition("="); S = pad(np.load(f"{d}/S.npy"))
    for f, L, z, th, r, i, sp in J:
        j = i + L; lv = at(S, z[i], th[i], r[i]) - h * (th[i] - th[j]) / (2 * np.pi); v = at(S, *(np.repeat(x[j], len(OFF)) for x in (z, th)), (r[j][:, None] + OFF).ravel()).reshape(len(j), -1) - lv[:, None]
        x = (v[:, 1:] * v[:, :-1] <= 0); t = np.where(x, OFF[:-1] + 1.5 * v[:, :-1] / np.where(v[:, :-1] == v[:, 1:], 1, v[:, :-1] - v[:, 1:]), 120.); e = np.abs(t).min(1); b = np.digitize(sp, ED) - 1; o = e > sp / 4
        print(f"{nm or d:6s}{f} {L * 6:3d} " + f"{np.sqrt((e ** 2).mean()):6.2f} {np.median(e):5.2f} {o.mean():6.1%}; " + " ".join(f"{o[b == k].mean():5.0%}" for k in range(6) if (b == k).sum() > 50))
