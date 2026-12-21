"""driftwhy.py SHEETS.npz K DIR...: what the drift of psi over K angle steps of one sheet goes with. Per solve: correlation and slope
against the sheet's own radial excursion dr (slope 1: phi stayed on the circle while the sheet moved, 0: phi followed it), the part of
the variance left after that fit, the correlation of the drifts of the next sheet out (4..40 vox) at the same slice and angle (a smooth field's
error is shared), and the correlation with the first DIR's drift."""
import sys, numpy as np
from scipy.ndimage import map_coordinates
Z = np.load(sys.argv[1]); K = int(sys.argv[2]); PITCH = 21.7; NTR = int(Z["ntr"]); m = Z["comp"] >= 0
T, ZI, R, C, TU, ZZ = (Z[k][m] for k in ("t", "zi", "r", "comp", "tug", "z"))
span = int(TU.max() - TU.min()) + 1; key = (C.astype(np.int64) * (int(ZI.max()) + 1) + ZI) * (2 * span) + (TU - TU.min()); o = np.argsort(key)
key = key[o]; T, ZI, R, C, TU, ZZ = (v[o] for v in (T, ZI, R, C, TU, ZZ))
j = np.minimum(np.searchsorted(key, key + K), len(key) - 1); a = np.nonzero(key[j] == key + K)[0]; b = j[a]; dr = R[b] - R[a]
ro = np.lexsort((R[a], T[a], ZI[a])); same = (ZI[a][ro][1:] == ZI[a][ro][:-1]) & (T[a][ro][1:] == T[a][ro][:-1]); gap = np.diff(R[a][ro]); nb = np.nonzero(same & (gap > 4) & (gap < 40))[0]
print(f"lag {K * 360 / NTR:.1f} deg: {len(a)} pairs, |dr| p50 {np.median(np.abs(dr)):.1f} p90 {np.percentile(np.abs(dr), 90):.1f} vox; {len(nb)} neighbour pairs"); first = None
for d in sys.argv[3:]:
    S = np.load(f"{d}/S.npy"); g = open(f"{d}/grid.txt").read().split(); ZA, DZ, NT, DR, hand = int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
    v = map_coordinates(np.concatenate([S, S[:, :1]], 1), [np.clip((ZZ - ZA) / DZ, 0, S.shape[0] - 1.001), T / NTR * NT, np.clip(R / DR, 0, S.shape[2] - 1.001)], order=1, mode="nearest")
    p = v - hand * TU / NTR; e = (p[b] - p[a]) * PITCH; s = (e @ dr) / (dr @ dr); q = e[ro]; first = e if first is None else first
    big = np.abs(dr) > 5
    print(f"{d}: RMS {np.sqrt(np.mean(e ** 2)):.2f} vox (mean {e.mean():+.2f}); against dr: corr {np.corrcoef(e, dr)[0, 1]:+.2f} slope {s:+.2f}, left {np.mean((e - s * dr) ** 2) / np.mean(e ** 2):.0%}; "
          f"next sheet out corr {np.corrcoef(q[nb], q[nb + 1])[0, 1]:+.2f}; with first {np.corrcoef(e, first)[0, 1]:+.2f}; RMS where |dr| < 5 {np.sqrt(np.mean(e[~big] ** 2)):.2f}, else {np.sqrt(np.mean(e[big] ** 2)):.2f}")
