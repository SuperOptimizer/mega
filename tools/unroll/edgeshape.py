"""edgeshape.py TILEDIR SYNC.tsv UMB OUT.npz [PROCS]: why do the overlaps of the WSM tiles disagree after uw sync? Every pair of face neighbours
(z, y, x). In the overlap (taper x foreground weight) the two tiles' phases, signed, differ by d(x), in turns; its weighted fit c + g.x
splits the disagreement, whatever offsets the sync chose, into a constant (which an offset removes), a linear part (one tile's gradient is
off) and the rest (scatter). The same disagreement taken modulo a turn (wrms, wfar: beyond 1/4 turn; oneturn: the overlap's share on
one turn number): small when the tiles agree on where the sheets are and only count turns differently. Also per pair: the ratio of the two gradients along their mean direction (wrap spacing), the angle between them,
the residual constant left by the sync's own offsets, and per tile: ridge weight, ridge coherence, foreground share. Loops of four
neighbours: the sum of the raw constants, which is 0 when the tiles are rigid pieces of one field. Tables to stdout, all pairs to OUT."""
import sys, os, glob, numpy as np
from multiprocessing import Pool
TD, TSV, UMB, OUT = sys.argv[1:5]; NP = int(sys.argv[5]) if len(sys.argv) > 5 else 8; H = 96; H3 = H ** 3
T = {}
for f in glob.glob(f"{TD}/tiles*.tsv"):
    for l in open(f):
        if l[0] != "#": v = list(map(int, l.split())); T[v[0]] = (tuple(v[1:4]), np.array(v[4:7]) // 2)
SG = {int(l.split()[0]): (int(l.split()[1]), float(l.split()[2])) for l in open(TSV) if l[0] != "#"}
by = {g: i for i, (g, _) in T.items() if i in SG}; U = np.loadtxt(UMB)
d_ = np.minimum(np.arange(H), H - 1 - np.arange(H)); tp = np.sin(.5 * np.pi * np.clip((d_ + .5) / 9.5, 0, 1)) ** 2
def load(i):
    f = f"{TD}/t{i:07d}.bin"; return (np.memmap(f, "<f4", "r", 0, (H, H, H)), np.memmap(f, "u1", "r", 4 * H3, (H, H, H)), np.memmap(f, "u1", "r", 5 * H3, (H, H, H)))
def tile(i):
    p, b, fg = load(i); p, b, fg = np.asarray(p)[::2, ::2, ::2], np.asarray(b)[::2, ::2, ::2] / 255., np.asarray(fg)[::2, ::2, ::2] > 0
    w = np.where(fg, b, 0.) ** 2; return i, w.sum(), abs((w * np.exp(2j * np.pi * p)).sum()) / max(w.sum(), 1e-9), fg.mean(), np.median(np.sqrt(sum(np.gradient(p, axis=a)[fg] ** 2 for a in range(3)))) / 2 if fg.any() else 0
def pair(a):
    i, j, ax = a; (si, ki), (sj, kj) = SG[i], SG[j]; oi, oj = T[i][1], T[j][1]; lo, hi = np.maximum(oi, oj), np.minimum(oi, oj) + H
    A, B = load(i), load(j); ci, cj = (tuple(slice(lo[k] - o[k], hi[k] - o[k]) for k in range(3)) for o in (oi, oj)); w = np.ones(())
    ta = [tp[ci[k]] * tp[cj[k]] for k in range(3)]; w = ta[0][:, None, None] * ta[1][None, :, None] * ta[2][None, None]
    w = w * ((np.asarray(A[2][ci]) > 0) & (np.asarray(B[2][cj]) > 0)); W = w.sum()
    if W < 50: return None
    p, q = si * np.asarray(A[0][ci], float), sj * np.asarray(B[0][cj], float); d = p - q; m = w > 0; w1 = w[m] / W
    X = np.stack(np.nonzero(m), 1).astype(float); X -= w1 @ X; dm = d[m]; mean = w1 @ dm; C = (X * w1[:, None]).T @ X + 1e-3 * np.eye(3); g = np.linalg.solve(C, (X * w1[:, None]).T @ (dm - mean))
    lin = np.sqrt(max(g @ C @ g, 0)); res = np.sqrt(w1 @ (dm - mean - X @ g) ** 2); ds = d[m] - mean
    # (robust constant: the weighted median)
    o = np.argsort(dm); med = dm[o][np.searchsorted(np.cumsum(w1[o]), .5)]
    zc = w1 @ np.exp(2j * np.pi * dm); fw = dm - np.angle(zc) / (2 * np.pi); fw -= np.round(fw); wl = (np.floor(dm - np.angle(zc) / (2 * np.pi) + .5)); one = max(w1[wl == k].sum() for k in np.unique(wl))
    gp = np.stack([np.gradient(p, axis=k)[m] for k in range(3)], 1); gq = np.stack([np.gradient(q, axis=k)[m] for k in range(3)], 1)
    mp, mq = w1 @ gp, w1 @ gq; u = mp + mq; u /= np.linalg.norm(u) + 1e-9; cosg = (w1 * (gp * gq).sum(1)).sum() / np.sqrt((w1 * (gp ** 2).sum(1)).sum() * (w1 * (gq ** 2).sum(1)).sum() + 1e-12)
    c = (lo + hi) / 2; uy, ux = (np.interp(2 * c[0], U[:, 0], U[:, k]) / 2 for k in (1, 2)); r = np.array([c[1] - uy, c[2] - ux]); rr = np.hypot(*r); e = np.array([ax == 1, ax == 2], float)
    return i, j, ax, W, mean, med, lin, res, np.sqrt(w1 @ ds ** 2), (mp @ u) / (mq @ u + 1e-9), cosg, med + ki - kj, rr, abs(e @ r) / (rr + 1e-9), g @ u, *c, np.sqrt(w1 @ fw ** 2), w1 @ (np.abs(fw) > .25), one, np.angle(zc) / (2 * np.pi)
if __name__ == "__main__":
    P = [(by[g], by[h], ax) for g in by for ax in range(3) if (h := tuple(g[k] + (k == ax) for k in range(3))) in by]
    with Pool(NP) as pool: TI = np.array(pool.map(tile, list(SG), chunksize=8)); R = np.array([x for x in pool.imap_unordered(pair, P, chunksize=8) if x is not None])
    np.savez_compressed(OUT, R=R, TI=TI, cols=np.array("i j ax W mean med lin res rms ratio cosg left r radial gu cz cy cx wrms wfar oneturn cmean".split()))
    print(f"{len(TI)} tiles, {len(R)} face pairs of {len(P)}")
