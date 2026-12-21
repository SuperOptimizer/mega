"""holdlong.py SHEETS.npz WIDTH NAME=DIR[@C0,C1..] ...: does a solve carry a sheet's turn across a large region it had no CT evidence in?
Sheets (ridgegroup, with tug; no phase used) are sampled inside theta' wedges WIDTH degrees wide, every z and rho. For two points of
one sheet and one slice, K angle steps apart and both in the same wedge, psi = S - hand theta/2pi must agree: the difference, not
wrapped, against K is the drift along the sheet. A term NAME=DIR@C0,C1 is scored on the wedges centred there only (a phisolve HOLD
fold); terms of one NAME are pooled, so a set of folds covers the circle once. NAME=DIR scores every wedge of the circle (WIDTH apart).
Per lag: pairs, RMS and p50 of |dpsi| in voxels, the part beyond 1/4 and 1/2 turn; then the same by radius at the longest lag."""
import sys, collections, numpy as np
from scipy.ndimage import map_coordinates
Z = np.load(sys.argv[1]); W = float(sys.argv[2]); PITCH = 21.7
NTR = int(Z["ntr"]); m = Z["comp"] >= 0; T, ZI, R, C, TU, ZZ = (Z[k][m] for k in ("t", "zi", "r", "comp", "tug", "z"))
span = int(TU.max() - TU.min()) + 1; key = (C.astype(np.int64) * (int(ZI.max()) + 1) + ZI) * (2 * span) + (TU - TU.min())
o = np.argsort(key); key = key[o]; T, ZI, R, C, TU, ZZ = (v[o] for v in (T, ZI, R, C, TU, ZZ)); th = T * 360.0 / NTR
LAGS = [k for k in (4, 16, 64, 128, 192, 240) if k * 360 / NTR < W]
pairs = {}
for k in LAGS:   # the same sheet and slice, k steps on
    j = np.searchsorted(key, key + k); j = np.minimum(j, len(key) - 1); ok = key[j] == key + k; pairs[k] = (np.nonzero(ok)[0], j[ok])
def psi_of(d):
    S = np.load(f"{d}/S.npy"); g = open(f"{d}/grid.txt").read().split(); ZA, DZ, NT, DR, hand = int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
    v = map_coordinates(np.concatenate([S, S[:, :1]], 1), [np.clip((ZZ - ZA) / DZ, 0, S.shape[0] - 1.001), th / 360 * NT, np.clip(R / DR, 0, S.shape[2] - 1.001)], order=1, mode="nearest")
    return v - hand * TU / NTR
wedge = lambda c: np.abs((th - c + 180) % 360 - 180) <= W / 2
acc = collections.OrderedDict()
for item in sys.argv[3:]:
    name, spec = item.split("=", 1); d, _, cs = spec.partition("@"); psi = psi_of(d)
    for c in (map(float, cs.split(",")) if cs else np.arange(0, 360, W)):
        w = wedge(c)
        for k, (a, b) in pairs.items():
            s = w[a] & w[b]; acc.setdefault(name, {}).setdefault(k, []).append((psi[b[s]] - psi[a[s]], R[a[s]]))
def line(d): e = np.abs(d); return f"{len(d):8d} pairs, RMS {np.sqrt(np.mean(d ** 2)) * PITCH:5.2f} vox, p50 {np.median(e) * PITCH:4.2f}, > 1/4 turn {(e > .25).mean():6.2%}, > 1/2 {(e > .5).mean():6.2%}"
for name, by in acc.items():
    print(name)
    for k, l in by.items(): print(f"  lag {k * 360 / NTR:5.1f} deg: {line(np.concatenate([x[0] for x in l]))}")
    d = np.concatenate([x[0] for x in by[128]]); r = np.concatenate([x[1] for x in by[128]])
    print("  lag 22.5 deg by r: " + "; ".join(f"{a}-{b}: RMS {np.sqrt(np.mean(d[q] ** 2)) * PITCH:.2f}, > 1/4 {(np.abs(d[q]) > .25).mean():.1%}" for a, b in ((0, 250), (250, 500), (500, 750), (750, 1000)) if (q := (r >= a) & (r < b)).sum() > 50))
