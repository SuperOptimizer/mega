"""farrows.py SHEETS.npz CHAINS_H CHAINS_V Z0 Y0 X0 UMB OUT.npz: pairs far apart on one sheet, for phisolve FAR=. Local pairs alone let a small
bias per step add up along a sheet; a far pair sees the sum. Ridge sheets (ridgegroup's comp and tug, no phase used): 16, 64 and 128 of 2048
angle steps on in one slice, 8 and 24 slices on at one angle, every 4th angle (8th for the long ones). Traced fibres: 60, 120 and 240 vox
along the chain, every 24 vox. Lags stay under a HOLD wedge, so no pair spans one. Columns: p0 p1 (scan z y x), dth (unwrapped angle),
fam (0 h, 1 v, 2 s), cid (chain or sheet), lag (index into LAGS)."""
import sys, numpy as np
a = sys.argv; Z = np.load(a[1]); B0 = np.array(list(map(int, a[4:7]))); U = np.loadtxt(a[7]); out = {k: [] for k in ("p0", "p1", "dth", "fam", "cid", "lag")}
NTR = int(Z["ntr"]); m = Z["comp"] >= 0; T, ZI, C, TU = (Z[k][m].astype(np.int64) for k in ("t", "zi", "comp", "tug"))
q = np.stack([Z["z"][m], Z["y"][m], Z["x"][m]], 1).astype(np.float32); LAGS = ["t16", "t64", "t128", "z8", "z24", "f60", "f120", "f240"]
span = int(TU.max() - TU.min()) + 1; key = (C * (int(ZI.max()) + 64) + ZI) * (2 * span) + (TU - TU.min()); o = np.argsort(key); key, T, ZI, C, q = key[o], T[o], ZI[o], C[o], q[o]
def add(p0, p1, dth, fam, cid, lag):
    for k, v in zip(out, (p0.astype(np.float32), p1.astype(np.float32), np.broadcast_to(np.float32(dth), len(p0)).copy(), np.full(len(p0), fam, np.int8), cid, np.full(len(p0), lag, np.int8))): out[k].append(v)
    print(f"{LAGS[lag]} fam {fam}: {len(p0)} pairs, chord p50 {np.median(np.linalg.norm(p0 - p1, axis=1)):.0f} vox")
for lag, (step, every, dth) in enumerate(((16, 4, 16), (64, 8, 64), (128, 8, 128), (8 * 2 * span, 8, 0), (24 * 2 * span, 8, 0))):
    i = np.nonzero(T % every == 0)[0]; j = np.minimum(np.searchsorted(key, key[i] + step), len(key) - 1); ok = key[j] == key[i] + step; add(q[i[ok]], q[j[ok]], dth * 2 * np.pi / NTR, 2, C[i[ok]], lag)
for fam, fn in enumerate(a[2:4]):
    F = np.load(fn); pts, off = F["pts"].astype(float) + B0, F["off"]; acc = {k: [] for k in (10, 20, 40)}
    for k in range(len(off) - 1):
        p = pts[off[k]:off[k + 1]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if L[-1] < 66: continue
        s = np.arange(0, L[-1], 6.0); p = np.stack([np.interp(s, L, p[:, i]) for i in range(3)], 1)
        th = np.unwrap(np.arctan2(p[:, 1] - np.interp(p[:, 0], U[:, 0], U[:, 1]), p[:, 2] - np.interp(p[:, 0], U[:, 0], U[:, 2])))
        for l in acc:
            i = np.arange(0, len(s) - l, 4)
            if len(i): acc[l].append((p[i], p[i + l], th[i + l] - th[i], np.full(len(i), k)))
    for lag, l in enumerate(acc):
        if acc[l]: v = [np.concatenate(x) for x in zip(*acc[l])]; add(v[0], v[1], v[2], fam, v[3], 5 + lag)
np.savez_compressed(a[8], **{k: np.concatenate(v) for k, v in out.items()}, lags=np.array(LAGS))
