"""fibresheet.py SHEETS.npz CHAINS_H Z0 Y0 X0 UMB DIR...: are the ridge sheets right, judged by fibres, and does phi drift where they are?
Points of a traced horizontal fibre (every 6 vox) are attached to the grouped ridge at the same slice and angle within TOL (3) vox of r.
Fibre pairs L vox apart with both ends attached: the part on one sheet (at the fibre's own unwrapped angle) against another sheet (told apart:
the first sheet is on that ray at another radius, a hop; or it has simply ended). On the pairs both agree on, phi's drift; and phi's drift along the fibre where the sheets disagree."""
import sys, numpy as np
from scipy.ndimage import map_coordinates
a = sys.argv; Z = np.load(a[1]); F = np.load(a[2]); B0 = np.array(list(map(int, a[3:6]))); U = np.loadtxt(a[6]); PITCH = 21.7; TOL = 3.0
NTR = int(Z["ntr"]); zi, t, r, c, tug = Z["zi"].astype(np.int64), Z["t"].astype(np.int64), Z["r"], Z["comp"], Z["tug"]; z0 = float(Z["z"].min()); dz = 2.0
key = (zi * NTR + t) * 4096.0 + r; o = np.argsort(key); ks = key[o]
P, CH, S_, TH = [], [], [], []; pts, off = F["pts"].astype(float) + B0, F["off"]
for k in range(len(off) - 1):
    q = pts[off[k]:off[k + 1]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    if L[-1] < 60: continue
    s = np.arange(0, L[-1], 6.0); q = np.stack([np.interp(s, L, q[:, i]) for i in range(3)], 1)
    th = np.unwrap(np.arctan2(q[:, 1] - np.interp(q[:, 0], U[:, 0], U[:, 1]), q[:, 2] - np.interp(q[:, 0], U[:, 0], U[:, 2])))
    P.append(q); CH.append(np.full(len(s), k)); S_.append(np.arange(len(s))); TH.append(th)
P, CH, S_, TH = map(np.concatenate, (P, CH, S_, TH)); n = len(P)
R = np.hypot(P[:, 1] - np.interp(P[:, 0], U[:, 0], U[:, 1]), P[:, 2] - np.interp(P[:, 0], U[:, 0], U[:, 2]))
ti = np.round(TH / (2 * np.pi) * NTR).astype(np.int64); zz = np.round((P[:, 0] - z0) / dz).astype(np.int64)
i = np.searchsorted(ks, (zz * NTR + ti % NTR) * 4096.0 + R); best = np.full(n, -1); bd = np.full(n, np.inf)
for j in (i - 1, i):
    jj = o[np.clip(j, 0, len(o) - 1)]; ok = (zi[jj] == zz) & (t[jj] == ti % NTR); d = np.where(ok, np.abs(r[jj] - R), np.inf); b = d < bd; best[b] = jj[b]; bd[b] = d[b]
att = (bd <= TOL) & (best >= 0); cc = np.where(att, c[np.maximum(best, 0)], -1); lift = np.where(cc >= 0, tug[np.maximum(best, 0)] - ti, 0)
m = c >= 0; span = int(tug[m].max() - tug[m].min()) + 4 * NTR; ck = lambda g_, z_, u: (g_.astype(np.int64) * 4096 + z_) * (2 * span) + (u - tug[m].min())
cs = np.sort(ck(c[m], zi[m], tug[m]))   # (sheet, slice, unwrapped angle) columns held by a sheet
def holds(g_, z_, u): q = ck(g_, z_, u); return cs[np.clip(np.searchsorted(cs, q), 0, len(cs) - 1)] == q
print(f"{n} fibre points; {att.mean():.0%} on a ridge, {(cc >= 0).mean():.0%} on a grouped sheet")
psi = {}
for dd in a[7:]:
    S = np.load(f"{dd}/S.npy"); g = open(f"{dd}/grid.txt").read().split(); ZA, DZ, NT, DR, hand = int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
    v = map_coordinates(np.concatenate([S, S[:, :1]], 1), [np.clip((P[:, 0] - ZA) / DZ, 0, S.shape[0] - 1.001), np.mod(TH, 2 * np.pi) / (2 * np.pi) * NT, np.clip(R / DR, 0, S.shape[2] - 1.001)], order=1, mode="nearest")
    psi[dd] = v - hand * TH / (2 * np.pi)
f = lambda e: f"RMS {np.sqrt(np.mean(e ** 2)) * PITCH:.2f} vox, > 1/4 turn {(np.abs(e) > .25).mean():.1%}" if len(e) > 30 else f"n {len(e)}"
for L in (4, 10, 20, 40, 80):
    i0 = np.arange(n - L); i0 = i0[(CH[i0] == CH[i0 + L]) & (cc[i0] >= 0) & (cc[i0 + L] >= 0)]; i1 = i0 + L
    if len(i0) < 30: continue
    same = (cc[i0] == cc[i1]) & (np.abs(lift[i0] - lift[i1]) <= 2)
    print(f"{L * 6} vox along the fibre: {len(i0)} pairs, one sheet {same.mean():.1%}; the first end's sheet is "
          f"elsewhere on the second end's ray (a hop, of the fibre or the sheet) {(~same & holds(cc[i0], zz[i1], ti[i1] + lift[i0])).mean():.1%}, not there {(~same & ~holds(cc[i0], zz[i1], ti[i1] + lift[i0])).mean():.1%}")
    for dd, p in psi.items(): e = p[i1] - p[i0]; print(f"   {dd}: agreed {f(e[same])}; not {f(e[~same])}")
