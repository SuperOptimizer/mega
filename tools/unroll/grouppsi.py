"""grouppsi.py SHEETS.npz PHIDIR OUT.png: psi (phi) against angle for 6 large groups, points coloured by slice (blue low z, red high)."""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
Z = np.load(sys.argv[1]); d = sys.argv[2]; PITCH = 21.7
S = np.load(f"{d}/S.npy"); g = open(f"{d}/grid.txt").read().split(); ZA, DZ, NT, DR, hand = int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
NTR = int(Z["ntr"]); thp = Z["t"] * 2 * np.pi / NTR; Sp = np.concatenate([S, S[:, :1]], 1)
v = map_coordinates(Sp, [np.clip((Z["z"] - ZA) / DZ, 0, S.shape[0] - 1.001), thp / (2 * np.pi) * NT, np.clip(Z["r"] / DR, 0, S.shape[2] - 1.001)], order=1, mode="nearest")
psi = v - hand * thp / (2 * np.pi); c = Z["comp"]
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for k, a in zip([0, 1, 2, 5, 20, 60], ax.ravel()):
    m = c == k; t = np.degrees(thp[m]); p = psi[m]; p = p - np.round(np.median(p))
    a.scatter(t, (p - np.round(p - np.median(p))) * 0 + p, s=0.3, c=Z["zi"][m], cmap="coolwarm")
    a2 = a.twinx(); a2.scatter(t, Z["r"][m], s=0.1, c="k", alpha=0.1)
    a.set_title(f"group {k}: {m.sum()} pts"); a.set_xlabel("theta' deg"); a.set_ylabel("psi (turns)"); a2.set_ylabel("r (vox, grey)")
plt.tight_layout(); plt.savefig(sys.argv[3], dpi=70)
