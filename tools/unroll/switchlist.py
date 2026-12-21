"""switchlist.py SHEETS.npz (ridgegroup, with tug) PHIDIR [PITCH]: whole-turn switches on CT-led ridge sheets under a phisolve S.
psi_u = S - hand * theta_unwrapped / 2pi along each sheet (theta unwrapped by the grouping, so whole turns are visible); a sheet whose
points round to more than one integer offset from its median is listed with the minority part's size, centroid
(z, theta' deg, r) and step (turns). Held-out sheets (id hash) marked *."""
import sys, numpy as np
from scipy.ndimage import map_coordinates
Z = np.load(sys.argv[1]); d = sys.argv[2]
S = np.load(f"{d}/S.npy"); g = open(f"{d}/grid.txt").read().split(); ZA, DZ, NT, DR, hand = int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
NTR = int(Z["ntr"]); thp = Z["t"] * 2 * np.pi / NTR; Sp = np.concatenate([S, S[:, :1]], 1)
v = map_coordinates(Sp, [np.clip((Z["z"] - ZA) / DZ, 0, S.shape[0] - 1.001), thp / (2 * np.pi) * NT, np.clip(Z["r"] / DR, 0, S.shape[2] - 1.001)], order=1, mode="nearest")
psi = v - hand * Z["tug"] / NTR; c = Z["comp"]; nc = c.max() + 1
rows = []; tot = 0
for k in range(nc):
    m = np.nonzero(c == k)[0]; p = psi[m]; o = np.round(p - np.median(p)).astype(int); tot += len(m)
    for j in np.unique(o):
        if j == 0: continue
        mm = m[o == j]
        if len(mm) < 50: continue
        rows.append((k, j, len(mm), len(m), Z["z"][mm].mean(), np.degrees(thp[mm]).mean(), Z["r"][mm].mean()))
held = lambda k: (k * 2654435761 % 2**32) % 5 == 0
sw = {r[0] for r in rows}; pts = sum(r[2] for r in rows)
print(f"{d}: {len(sw)} of {nc} sheets leave their turn ({sum(held(k) for k in sw)} held out of {sum(held(k) for k in range(nc))}); "
      f"{pts} points ({pts / tot:.1%}) off their sheet's turn")
for r in sorted(rows, key=lambda r: -r[2])[:25]:
    print(f"  sheet {r[0]:4d}{'*' if held(r[0]) else ' '} step {r[1]:+d} turn: {r[2]:6d} of {r[3]:6d} pts at z {r[4]:.0f} theta' {r[5]:.0f} deg r {r[6]:.0f}")
