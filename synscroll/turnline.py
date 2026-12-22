"""turnline.py [--plant] N DIR...: can the line where the turn number steps by one (left of the middle, row N / 2) be told from the grey?
A small model (random filters, the steps from row to row, a ridge classifier) tells patches on that line from patches 16 to 64 rows beside it;
the same on 13 lines where no number steps. Over the scrolls given: the mean of (line - the 13 lines' mean) must be <= 1.65 x the lines' mean spread / sqrt(scrolls).
Give three or more; with one, 1 clean scroll in 20 fails by chance. --plant: the two rows at the line are averaged first, a fault the test must see.
Seen in a trial: averaged rows (+7 spreads), brightness 8 % off (+3), a shift by 2 or 3 voxels (+1.6 to 2). NOT seen: a shift by 1 voxel, brightness 4 % off."""
import os, sys
import numpy as np
from scipy import ndimage as nd

A = sys.argv[1:]; plant = A[0] == "--plant"; A = A[plant:]; N = int(A.pop(0)); T = []
rg = np.random.default_rng(5)


def grab(c, z, y, x, ny, nx, na, nx_):
    u = np.arange(na) - na // 2; v = np.arange(nx_) - nx_ // 2
    Y = y[:, None, None] + u[None, :, None] * -nx[:, None, None] + v[None, None, :] * ny[:, None, None]
    X = x[:, None, None] + u[None, :, None] * ny[:, None, None] + v[None, None, :] * nx[:, None, None]
    return nd.map_coordinates(c, (np.broadcast_to(z[:, None, None], Y.shape), Y, X), order=1).astype("f4")


def feats(P, K=500):
    r = np.random.default_rng(1); F = []; n, a, b = P.shape
    P = P / (P.std() + 1e-6)
    for _ in range(K):
        ha, hb = r.integers(1, 8), r.integers(1, min(6, b) + 1); da = r.integers(1, 3)
        if (ha - 1) * da + 1 > a: da = 1
        k = r.normal(size=(ha, hb)).astype("f4"); k -= k.mean() if ha * hb > 1 else 0
        A, B = a - (ha - 1) * da, b - hb + 1
        o = np.zeros((n, A, B), "f4")
        for i in range(ha):
            for j in range(hb): o += k[i, j] * P[:, i * da:i * da + A, j:j + B]
        t = np.quantile(o[:500], r.uniform(.1, .9)); F += [o.max((1, 2)), (o > t).mean((1, 2))]
    return np.stack(F, 1)


def score2(P, Q, y, sec):
    """P turned with the sheet, Q upright (rows of the scan): the row by row steps and means of Q beside the random filters of P"""
    Z = Q / (Q.std() + 1e-6); d = np.abs(np.diff(Z, axis=1)).mean(2); dd = np.abs(Z[:, 2:] - 2 * Z[:, 1:-1] + Z[:, :-2]).mean(2); m = Z.mean(2)
    F = np.concatenate([feats(P, 150), d, dd, m, np.diff(m, axis=1)], 1)
    c = d.shape[1] // 2; F = np.concatenate([F] + [3 * x for x in (d[:, c - 1:c + 1] - d.mean(1, keepdims=True), dd[:, c - 1:c + 2] - dd.mean(1, keepdims=True), np.diff(m, axis=1)[:, c - 1:c + 1])], 1)
    ok = n = 0
    for h in range(4):
        te = sec % 4 == h; tr = ~te; mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6; X = (F - mu) / sd; T = np.where(y, 1., -1.)
        w = np.linalg.solve(X[tr].T @ X[tr] + np.eye(X.shape[1]) * tr.sum() * .3, X[tr].T @ (T[tr] - T[tr].mean())); ok += (((X[te] @ w + T[tr].mean()) > 0) == y[te]).sum(); n += te.sum()
    return ok / n


for D in A:
    name = os.path.basename(D.rstrip('/'))
    cc = np.memmap(D + "/ct.u8", "u1", "r").reshape(-1, N, N); zs = list(range(2, len(cc), 4)); c = np.stack([np.array(cc[z]) for z in zs]).astype("f4")
    if plant: c[:, N // 2 - 1, :N // 2] = c[:, N // 2, :N // 2] = (c[:, N // 2 - 1, :N // 2] + c[:, N // 2, :N // 2]) / 2
    W = np.memmap(D + "/W.f32", "f4", "r").reshape(-1, (N // 2), (N // 2)); t = np.memmap(D + "/turn.i32", "i4", "r").reshape(-1, (N // 2), (N // 2))
    lines = [("L", d) for d in (0, -384, -256, -128, 128, 256, 384)] + [("R", d) for d in (0, -256, -128, 128, 256)] + [("U", 0), ("D", 0)]
    on = {l: [] for l in lines}; off = {l: [] for l in lines}
    for i, z in enumerate(zs):
        w, tt = np.array(W[z // 2]).astype("f8"), np.array(t[z // 2]); dy, dx = np.roll(w, -1, 0) - np.roll(w, 1, 0), np.roll(w, -1, 1) - np.roll(w, 1, 1)
        dy -= np.rint(dy); dx -= np.rint(dx); l = np.hypot(dy, dx) + 1e-9; yy, xx = np.mgrid[:(N // 2), :(N // 2)]; r = np.hypot(yy - (N // 4), xx - (N // 4)) * 2
        mid = np.isfinite(w) & (r > 260) & (r < 860) & (l > 1e-3) & (l < .8) & (tt >= 0) & (np.abs(w - np.rint(w)) < l / 4)
        for L in lines:
            sd, d = L; u, v = (yy - (N // 4), xx - (N // 4)) if sd in "LR" else (xx - (N // 4), yy - (N // 4)); half = v < 0 if sd in "LU" else v >= 0; e = np.abs(u - d // 2)
            for S, m in ((on, mid & half & (e < 1)), (off, mid & half & (e >= 8) & (e <= 32))):
                j = np.flatnonzero(m); j = rg.permutation(j)[:300]; a, b = np.unravel_index(j, m.shape); S[L].append(np.stack([np.full(len(a), i), a * 2., b * 2., (dy / l)[a, b], (dx / l)[a, b]], 1))
    R = []
    for L in lines:
        a, o = np.concatenate(on[L]), np.concatenate(off[L]); m = min(len(a), len(o)); q = np.concatenate([rg.permutation(a)[:m], rg.permutation(o)[:m]]); y = np.arange(2 * m) < m
        s4 = (np.hypot(q[:, 1] - (N // 2), q[:, 2] - (N // 2)) / 37).astype(int); one = np.ones(len(q)); hz = L[0] in "LR"
        a_ = score2(grab(c, q[:, 0], q[:, 1], q[:, 2], q[:, 3], q[:, 4], 25, 13), grab(c, q[:, 0], q[:, 1], q[:, 2], 0 * one, (-one if hz else 0 * one), 25, 13) if hz else grab(c, q[:, 0], q[:, 1], q[:, 2], one, 0 * one, 25, 13), y, s4); R.append(100 * a_)
    R = np.array(R); o = R[1:]; T.append((R[0] - o.mean(), o.std(ddof=1)))
    print(f"{name}: the line {R[0]:.1f} %; 13 other lines {o.mean():.1f}, spread {o.std(ddof=1):.1f}, highest {o.max():.1f}", flush=True)
m = np.mean(T, 0); lim = 1.65 * m[1] / len(T) ** .5; ok = m[0] <= lim
print(f"mean over {len(T)}: {m[0]:+.2f} points, at most {lim:.2f}: {'pass' if ok else 'FAIL'}")
sys.exit(not ok)
