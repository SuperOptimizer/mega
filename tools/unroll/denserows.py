"""denserows.py SHEETS.npz (ridgegroup output: succ_t after slope / fusion cuts, zlink, fused) OUT_rows.npz [PHI ...]: dense local
ridge rows: every mutual-nearest ridge link chain of 4 angle steps (from every 4th angle) and of 2 slices (z links, fused ridges skipped)
becomes a same-sheet pair (psi constant), wherever the CT has a ridge, grouped or not. cid = a spatial block (8 slices x 64 angle
steps x 64 vox of r): phisolve holds out whole blocks (id hash % 5 == 0). With PHI dirs: scores each on the held-out blocks only:
per pair |wrap(dpsi)| (> 1/4 turn = switch), and per ridge sheet (comp) piece inside held-out blocks the psi spread (vox) and whole-turn
splits."""
import sys, numpy as np
from scipy.ndimage import map_coordinates
Z = np.load(sys.argv[1]); out = sys.argv[2]; PITCH = 21.7
n = len(Z["t"]); NTR = int(Z["ntr"]); TI, ZI, RR = Z["t"], Z["zi"], Z["r"]; idx = np.arange(n)
fused = Z["fused"] if "fused" in Z else np.zeros(n, bool)
def hop(succ, k):
    p = idx.copy(); okp = np.ones(n, bool)
    for _ in range(k): nx = succ[np.maximum(p, 0)]; okp &= (p >= 0) & (nx >= 0); p = np.where(okp, nx, -1)
    return p, okp
pt, ot = hop(Z["succ_t"], 4); zl = np.where(fused, -1, Z["zlink"]); pz, oz = hop(zl, 2)
selt = ot & (TI % 4 == 0); selz = oz & (TI % 4 == 0) & ~fused
P0 = np.r_[idx[selt], idx[selz]]; P1 = np.r_[pt[selt], pz[selz]]
DT = np.r_[np.full(selt.sum(), 4 * 2 * np.pi / NTR), np.zeros(selz.sum())]
blk = ((ZI[P0] // 4).astype(np.int64) * 64 + TI[P0] // 64) * 32 + (RR[P0] // 64).astype(np.int64)
q = lambda i: np.stack([Z["z"][i], Z["y"][i], Z["x"][i]], 1).astype(np.float32)
np.savez_compressed(out, p0=q(P0), p1=q(P1), dth=DT.astype(np.float32), cid=blk.astype(np.int64))
held = (blk * 2654435761 % 2**32) % 5 == 0
print(f"dense rows: {len(P0)} pairs (theta {selt.sum()}, z {selz.sum()}), {held.mean():.0%} in held-out blocks; {fused.sum()} fused ridges skipped")
# scoring on held-out blocks
pb = np.full(n, -1, np.int64); pb[P0] = blk
ptblk = ((ZI // 4).astype(np.int64) * 64 + TI // 64) * 32 + (RR // 64).astype(np.int64); hp = (ptblk * 2654435761 % 2**32) % 5 == 0
c = Z["comp"]; tug = Z["tug"] if "tug" in Z else TI
for d in sys.argv[3:]:
    S = np.load(f"{d}/S.npy"); g = open(f"{d}/grid.txt").read().split(); ZA, DZ, NT, DR, hand = int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
    Sp = np.concatenate([S, S[:, :1]], 1); th = TI * 2 * np.pi / NTR
    v = map_coordinates(Sp, [np.clip((Z["z"] - ZA) / DZ, 0, S.shape[0] - 1.001), th / (2 * np.pi) * NT, np.clip(RR / DR, 0, S.shape[2] - 1.001)], order=1, mode="nearest")
    psi = v - hand * tug / NTR
    dps = psi[P1] - psi[P0] - hand * np.r_[np.full(selt.sum(), 4.0 / NTR), np.zeros(selz.sum())] * (0 if "tug" in Z else 1)
    w = dps - np.round(dps)
    # per comp piece inside held-out blocks: spread around the piece's circular mean and whole-turn splits
    m = (c >= 0) & hp; key = c[m] * 100000 + ptblk[m] % 100000
    u, inv = np.unique(key, return_inverse=True); e = np.exp(2j * np.pi * psi[m])
    mean = np.angle(np.bincount(inv, e.real) + 1j * np.bincount(inv, e.imag)) / (2 * np.pi)
    dev = psi[m] - mean[inv]; dev -= np.round(dev); cnt = np.bincount(inv)
    okp = cnt[inv] >= 20
    med = np.array([np.median(x) for x in np.split(psi[m][np.argsort(inv)], np.cumsum(cnt)[:-1])])
    split = np.round(psi[m] - med[inv]) != 0
    print(f"{d}: held-out blocks: pair |wrap dpsi| p50 {np.median(np.abs(w[held])):.3f} turn, > 1/4 turn {(np.abs(w[held]) > 0.25).mean():.2%} "
          f"(used blocks {(np.abs(w[~held]) > 0.25).mean():.2%}); sheet pieces ({(cnt >= 20).sum()}): psi RMS {np.sqrt(np.mean(dev[okp] ** 2)) * PITCH:.2f} vox, "
          f"|dev| p50 {np.median(np.abs(dev[okp])) * PITCH:.2f}, points off the piece's turn {split[okp].mean():.2%}")
