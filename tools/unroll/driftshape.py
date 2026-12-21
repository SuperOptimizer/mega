"""driftshape.py CHAINS_H Z0 Y0 X0 UMB SOLVE TRUST.npy PZ0 [LAG]: is phi's drift along the traced horizontal fibres smooth or made of jumps, and where?
Pairs LAG vox apart off by > 1/2 turn, one per chain: the share of the net drift in its steepest 48 vox (even drift: 48/LAG), and how much of
the track carries half of it. Then every 48-vox step of every chain, |drift| by local wrap spacing (1/(dS/drho)), the sync's trust, distance
from the cut, radius and chain gaps."""
import sys, numpy as np
from scipy.ndimage import map_coordinates
a = sys.argv; F = np.load(a[1]); B0 = np.array(list(map(int, a[2:5]))); U = np.loadtxt(a[5]); d = a[6]; W = np.load(a[7], mmap_mode="r"); pz = int(a[8]); LAG = int(a[9]) if len(a) > 9 else 480; n = LAG // 6; m = 8
S = np.load(f"{d}/S.npy"); g = open(f"{d}/grid.txt").read().split(); ZA, ZB, DZ, NT, DR, hand = int(g[1]), int(g[2]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
SP = np.concatenate([S, S[:, :1]], 1); GR = np.concatenate([np.gradient(S, DR, axis=2)] * 1, 1); GR = np.concatenate([GR, GR[:, :1]], 1); rng = np.random.default_rng(1); st_, top, half, net = [], [], [], []
pts, off = F["pts"].astype(float) + B0, F["off"]
for k in range(len(off) - 1):
    q = pts[off[k]:off[k + 1]]; dl = np.linalg.norm(np.diff(q, axis=0), axis=1); L = np.r_[0, np.cumsum(dl)]
    if L[-1] < 60: continue
    s = np.arange(0, L[-1], 6.0); p = np.stack([np.interp(s, L, q[:, i]) for i in range(3)], 1); uy, ux = np.interp(p[:, 0], U[:, 0], U[:, 1]), np.interp(p[:, 0], U[:, 0], U[:, 2])
    th = np.unwrap(np.arctan2(p[:, 1] - uy, p[:, 2] - ux)); r = np.hypot(p[:, 1] - uy, p[:, 2] - ux); ok = (p[:, 0] >= ZA) & (p[:, 0] <= ZB) & (r < DR * (S.shape[2] - 1))
    c = [np.clip((p[:, 0] - ZA) / DZ, 0, S.shape[0] - 1.001), np.mod(th, 2 * np.pi) / (2 * np.pi) * NT, np.clip(r / DR, 0, S.shape[2] - 1.001)]; v = map_coordinates(SP, c, order=1) - hand * th / (2 * np.pi); sl = map_coordinates(GR, c, order=1)
    tw = np.asarray(W[np.clip(np.round(p[:, 0] / 2).astype(int) - pz, 0, len(W) - 1), np.round(p[:, 1] / 2).astype(int), np.round(p[:, 2] / 2).astype(int)]) / 128.; gap = np.zeros(len(s), bool)
    for j in np.nonzero(dl > 4)[0]: gap |= (s >= L[j] - 6) & (s <= L[j + 1] + 6)
    i = np.arange(0, len(p) - m, m); i = i[ok[i] & ok[i + m]]
    for x in i: st_.append((abs(v[x + m] - v[x]), 1 / max(sl[x:x + m + 1].mean(), 1e-3), tw[x:x + m + 1].min(), abs(np.degrees(np.angle(np.exp(1j * th[x + m // 2])))), r[x], gap[x:x + m + 1].any()))
    i = np.arange(max(len(p) - n, 0)); i = i[ok[i] & ok[i + n]] if len(i) else i
    if len(i):
        x = rng.choice(i); e = v[x + n] - v[x]
        if abs(e) > .5:
            u = (v[x:x + n + 1] - v[x]) * np.sign(e); w = u[m:] - u[:-m]; top.append(w.max() / abs(e)); b = np.sort(np.add.reduceat(np.diff(u), np.arange(0, n, m)))[::-1]; half.append((np.argmax(np.cumsum(b) >= abs(e) / 2) + 1) * m / n); net.append(w.max())
top, half, net = map(np.array, (top, half, net)); print(f"{len(top)} chains off by > 1/2 turn over {LAG} vox: the steepest 48 vox carry p10 {np.percentile(top, 10):.0%} p50 {np.median(top):.0%} p90 {np.percentile(top, 90):.0%} of the net drift (even: {48 / LAG:.0%}); half of it sits on p50 {np.median(half):.0%} of the track; steepest 48 vox: p50 {np.median(net):.2f} turn, > 1/2 turn in {(net > .5).mean():.0%}")
T = np.array(st_); e = T[:, 0]; o = np.sort(e)[::-1]; print(f"{len(e)} steps of 48 vox: |drift| p50 {np.median(e):.3f} p90 {np.percentile(e, 90):.3f} turn; the worst 10% of steps hold {o[:len(o) // 10].sum() / o.sum():.0%} of all |drift|")
def row(nm, x, ed):
    print(nm + ": " + "; ".join(f"{l:g}-{h:g}: n {q.sum()}, mean {e[q].mean():.3f}, > 1/4 {(e[q] > .25).mean():.0%}, share of drift {e[q].sum() / e.sum():.0%}" for l, h in zip(ed[:-1], ed[1:]) if (q := (x >= l) & (x < h)).sum() > 20))
row("wrap spacing (vox)", T[:, 1], [0, 12, 16, 20, 25, 35, 2000]); row("trust (lowest on the step)", T[:, 2], [0, .1, .25, .5, .75, 1.01]); row("degrees from the cut", T[:, 3], [0, 6, 20, 60, 120, 181]); row("radius", T[:, 4], [0, 150, 300, 450, 600, 990]); row("chain gap on the step", T[:, 5], [0, .5, 1.5])
