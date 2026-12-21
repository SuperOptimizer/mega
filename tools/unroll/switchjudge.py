"""switchjudge.py SHEETS.npz (ridgegroup, with tug) PHIDIR OUT.npz: CT evidence at each whole-turn switch of a ridge sheet.
Junction = the sheet's links (theta / z) whose ends round to different whole turns of psi_u. At each junction end, the radial gap to
the nearest other ridge of the same ray (same slice, same angle): a contact (two sheets touching, the grouping hopped) shows a small gap
(< CONTACT vox) on both sides; a clean isolated sheet (phi crossed it) a normal gap (about half the ridge spacing or more).
Per switch: junction links, median gap, verdict contact / phi / mixed. Writes OUT.npz (per switch: sheet, step, verdict, junction
point indices) for cutting groups (contact) or adding phi cuts (phi)."""
import sys, numpy as np
from scipy.ndimage import map_coordinates
Z = np.load(sys.argv[1]); d = sys.argv[2]; CONTACT = 4.0
S = np.load(f"{d}/S.npy"); g = open(f"{d}/grid.txt").read().split(); ZA, DZ, NT, DR, hand = int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
NTR = int(Z["ntr"]); TI, ZI, RR = Z["t"], Z["zi"], Z["r"]; thp = TI * 2 * np.pi / NTR; Sp = np.concatenate([S, S[:, :1]], 1)
v = map_coordinates(Sp, [np.clip((Z["z"] - ZA) / DZ, 0, S.shape[0] - 1.001), thp / (2 * np.pi) * NT, np.clip(RR / DR, 0, S.shape[2] - 1.001)], order=1, mode="nearest")
psi = v - hand * Z["tug"] / NTR; c = Z["comp"]; n = len(c); nc = c.max() + 1
med = np.full(nc, np.nan)
for k in range(nc): med[k] = np.median(psi[c == k])
o = np.where(c >= 0, np.round(psi - med[np.maximum(c, 0)]), 0).astype(int)
# nearest other ridge on the same ray (points sorted by slice, angle, radius)
key = (ZI.astype(np.int64) * NTR + TI); srt = np.lexsort((RR, key)); ks = key[srt]; rs = RR[srt]
gap = np.full(n, np.inf)
same_prev = np.r_[False, ks[1:] == ks[:-1]]; same_next = np.r_[ks[:-1] == ks[1:], False]
dprev = np.where(same_prev, rs - np.r_[np.inf, rs[:-1]], np.inf); dnext = np.where(same_next, np.r_[rs[1:], np.inf] - rs, np.inf)
gap[srt] = np.minimum(np.abs(dprev), np.abs(dnext))
lt = (Z["succ_t"] >= 0) & (c >= 0); lz = (Z["succ_z"] >= 0) & (c >= 0)
L0 = np.r_[np.nonzero(lt)[0], np.nonzero(lz)[0]]; L1 = np.r_[Z["succ_t"][lt], Z["succ_z"][lz]]
same = c[L0] == c[np.maximum(L1, 0)]; L0, L1 = L0[same], L1[same]
J = o[L0] != o[L1]; J0, J1 = L0[J], L1[J]
bg = np.median(gap[(c >= 0) & np.isfinite(gap)])
print(f"{d}: {J.sum()} junction links in {len(np.unique(c[J0]))} sheets; background nearest-ridge gap on grouped ridges p50 {bg:.1f} vox")
res = []
for k in np.unique(c[J0]):
    m = c[J0] == k; a, b = J0[m], J1[m]; gg = np.minimum(gap[a], gap[b]); gm = np.median(gg)
    frac = (gg < CONTACT).mean(); dj = np.median(np.abs(psi[b] - psi[a]))
    kind = "jump" if dj > 0.5 else "drift"
    verdict = kind + "/" + ("contact" if frac > 0.6 else ("clean" if frac < 0.3 else "mixed"))
    res.append((k, int(np.sign(np.median(o[b] - o[a]))), m.sum(), gm, frac, verdict, Z["z"][a].mean(), np.degrees(thp[a]).mean(), RR[a].mean(), dj))
from collections import Counter
cnt = Counter(r[5] for r in res); held = lambda k: (k * 2654435761 % 2**32) % 5 == 0
print(f"  verdicts: {dict(cnt)} (jump: the junction links step > 1/2 turn, drift: psi slides through the half turn; contact: two ridges within {CONTACT:.0f} vox at >60% of the junction, clean <30%)")
for r in sorted(res, key=lambda r: -r[2])[:20]:
    print(f"  sheet {r[0]:4d}{'*' if held(r[0]) else ' '} {r[2]:5d} junction links, gap p50 {r[3]:5.1f} vox, contact {r[4]:.0%}, |dpsi| p50 {r[9]:.2f} -> {r[5]:13s} at z {r[6]:.0f} theta' {r[7]:.0f} r {r[8]:.0f}")
np.savez_compressed(sys.argv[3], sheet=np.array([r[0] for r in res]), verdict=np.array([r[5] for r in res]), j0=J0, j1=J1, jc=c[J0])
