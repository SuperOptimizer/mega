"""groupstat.py SHEETS.npz PHIDIR: per ridge group, the circular RMS of psi (vox) under a phisolve S; distribution over groups,
and how much of the spread is a slow drift (smooth in angle) vs. a split into two psi modes."""
import sys, numpy as np
from scipy.ndimage import map_coordinates
Z = np.load(sys.argv[1]); d = sys.argv[2]; PITCH = 21.7
S = np.load(f"{d}/S.npy"); g = open(f"{d}/grid.txt").read().split(); ZA, DZ, NT, DR, hand = int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
NTR = int(Z["ntr"]); thp = Z["t"] * 2 * np.pi / NTR
Sp = np.concatenate([S, S[:, :1]], 1)
v = map_coordinates(Sp, [np.clip((Z["z"] - ZA) / DZ, 0, S.shape[0] - 1.001), thp / (2 * np.pi) * NT, np.clip(Z["r"] / DR, 0, S.shape[2] - 1.001)], order=1, mode="nearest")
psi = v - hand * thp / (2 * np.pi); c = Z["comp"]; m = c >= 0; psi, c = psi[m], c[m]; nc = c.max() + 1
e = np.exp(2j * np.pi * psi); mean = np.angle(np.bincount(c, e.real, nc) + 1j * np.bincount(c, e.imag, nc)) / (2 * np.pi)
dev = (psi - mean[c]); dev -= np.round(dev); dev *= PITCH
rms = np.sqrt(np.bincount(c, dev ** 2, nc) / np.bincount(c, minlength=nc)); sz = np.bincount(c, minlength=nc)
# bimodality: fraction of a group's points more than 1/4 turn from its mean
far = np.bincount(c, np.abs(dev) > PITCH / 4, nc) / sz
print(f"{d}: {nc} groups; per-group psi RMS p25/p50/p75/p90 {np.percentile(rms, [25, 50, 75, 90]).round(2).tolist()} vox; "
      f"groups with > 10% of points beyond 1/4 turn: {(far > 0.1).mean():.1%} (holding {sz[far > 0.1].sum() / sz.sum():.1%} of points)")
good = far <= 0.1
print(f"  groups without a second mode: point-weighted psi RMS {np.sqrt(np.sum((rms ** 2 * sz)[good]) / sz[good].sum()):.2f} vox")
