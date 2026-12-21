"""trust.py: a map of where a solve is likely to slide off its sheets. Per node of phisolve's grid, averaged over a window of about 45 voxels, from the solve, the sync's phase and
the CT alone:
  tight  1 / the wrap spacing (turns per voxel along the ray)       void  turns gained over empty runs beyond 0.8 (ctvoids)
  dir    |the turns S gains when following the CT's own sheet direction one theta' node on|, by c      dirs  the same, signed, averaged first (a steady lean)
  ridge  |turns psi slides along a CT ridge curve (RIDGES = ridgesheets.py's sheets.npz) over 60 voxels|, mean; ridges: the signed mean's size
  alt    |the same slide of the difference between this solve and ALT, one led by the sync alone|
  sync   |S's gain over 45 voxels of the ray - the sync's|          rough  spread of the CT directions (1 - c)
FIT: trust.py fit SOLVE NORMALS VOIDS PHASE.npy PZ0 UMB CHAINS_H Z0 Y0 X0 OUT.npz: a logistic fit of "off by over 1/4 wrap after 120 voxels" along traced fibres (halves of the
circle swapped for the test); MAP: trust.py map SOLVE NORMALS VOIDS PHASE.npy PZ0 UMB MODEL.npz OUT.npy: the chance p of that per node, uint8 x 250."""
import sys, os, numpy as np
from scipy.ndimage import uniform_filter, map_coordinates
NM = ["tight", "void", "dir", "dirs", "sync", "rough", "ridge", "ridges", "alt"]
def grid(d): g = open(f"{d}/grid.txt").read().split(); return int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
def feats(d, fn, fv, fp, pz, U):
    S = np.load(f"{d}/S.npy").astype(np.float32); ZA, DZ, NT, DR, h = grid(d); NZ, _, NR = S.shape; N = np.load(fn); dt, c = N["dt"], N["c"]; V = np.load(fv); rho = np.arange(NR) * DR; th = np.arange(NT) * 2 * np.pi / NT; P = np.load(fp, mmap_mode="r")
    # a window of +-22 voxels along the circle, whatever the radius: theta' nodes blocked by radius band
    def win(A, nr=15):
        A = np.nan_to_num(A); out = np.zeros_like(A)
        for a in range(0, NR, 40):
            b = min(a + 40, NR); w = max(1, int(round(45 / max((a + b) / 2 * DR * 2 * np.pi / NT, .5)))) | 1; w = min(w, 101); lo, hi = max(a - 8, 0), min(b + 8, NR)
            q = uniform_filter(A[:, :, lo:hi], (3, 1, nr), mode="nearest"); q = uniform_filter(q, (1, w, 1), mode="wrap"); out[:, :, a:b] = q[:, :, a - lo:b - lo]
        return out
    G = np.gradient(S, DR, axis=2); q = np.clip((rho + dt) / DR, 0, NR - 1.001); i = q.astype(int); w = q - i; Sn = np.roll(S, -1, 1); m = c > .1
    e = ((1 - w) * np.take_along_axis(Sn, i, 2) + w * np.take_along_axis(Sn, i + 1, 2) - S - h / NT).astype(np.float32); arc = np.maximum(rho * 2 * np.pi / NT, 1); e = np.where(m, np.clip(e, -.5, .5), 0) * c / arc; wc = win(np.where(m, c, 0)) + 1e-3
    vd = np.zeros_like(S); r = V["runs"]; iz, it = r[:, 0].astype(int), r[:, 1].astype(int); a_, b_ = (r[:, 2] / DR).astype(int), np.minimum((r[:, 3] / DR).astype(int), NR - 1); g = S[iz, it, b_] - S[iz, it, a_]; big = np.nonzero(g > .8)[0]
    for k in big: vd[iz[k], it[k], a_[k]:b_[k] + 1] = (g[k] - .8) / (b_[k] - a_[k] + 1) * 15
    sy = np.zeros_like(S)
    for iz in range(NZ):
        z = ZA + iz * DZ; uy, ux = (np.interp(z, U[:, 0], U[:, j]) for j in (1, 2)); p = np.asarray(P[z // 2 - pz])[np.clip(np.round((uy + np.outer(np.sin(th), rho)) / 2).astype(int), 0, P.shape[1] - 1), np.clip(np.round((ux + np.outer(np.cos(th), rho)) / 2).astype(int), 0, P.shape[2] - 1)]
        d_ = np.diff(p / 128., axis=1); d_ -= np.round(d_); d_[(p[:, 1:] == -32768) | (p[:, :-1] == -32768)] = np.nan; x = np.nan_to_num(np.diff(S[iz], axis=1) - d_); cs = np.concatenate([np.zeros((NT, 1)), np.cumsum(x, 1)], 1); lo = np.clip(np.arange(NR) - 7, 0, NR - 1); hi = np.clip(np.arange(NR) + 8, 0, NR - 1); sy[iz] = np.abs(cs[:, hi] - cs[:, lo])
    R = np.load(os.environ["RIDGES"]); ntr = int(R["ntr"]); t_, r_, zi, su = R["t"].astype(int), R["r"].astype(float), R["zi"].astype(int), R["succ_t"].astype(int); zv = R["zs"][zi] if "zs" in R else R["z"].astype(float)
    ok0 = (zv >= ZA) & (zv <= ZA + DZ * (NZ - 1)) & (r_ < DR * (NR - 2)); at_ = lambda Q: map_coordinates(np.concatenate([Q, Q[:, :1]], 1), [np.clip((zv - ZA) / DZ, 0, NZ - 1.001), t_ / ntr * NT, np.clip(r_ / DR, 0, NR - 1.001)], order=1)
    ps = at_(S) - h * t_ / ntr; stp = np.where(su >= 0, ps[np.maximum(su, 0)] - ps, np.nan); stp -= np.round(stp); ps_tot = np.zeros(len(t_)); cur = np.arange(len(t_)); alive = np.ones(len(t_), bool); n60 = np.maximum((60 / (r_ * 2 * np.pi / ntr)).round().astype(int), 1); acc = np.zeros(len(t_)); full = np.zeros(len(t_), bool); mid = np.arange(len(t_))
    for k in range(int(np.percentile(n60[ok0], 99))):
        go = alive & (k < n60); nx = np.where(go, su[cur], cur); br = go & (nx < 0); alive &= ~br; go &= ~br; acc[go] += np.nan_to_num(stp[cur[go]]); cur[go] = nx[go]; mid = np.where(go & (k == n60 // 2), cur, mid); full |= go & (k + 1 == n60)
    u = ok0 & full & (n60 < NT); gi = (np.round((zv[mid[u]] - ZA) / DZ).astype(int).clip(0, NZ - 1), (np.round(t_[mid[u]] / ntr * NT).astype(int)) % NT, np.round(r_[mid[u]] / DR).astype(int).clip(0, NR - 1)); cnt, sa, ss = np.zeros_like(S), np.zeros_like(S), np.zeros_like(S); v_ = np.clip(acc[u], -1, 1); np.add.at(cnt, gi, 1); np.add.at(sa, gi, np.abs(v_)); np.add.at(ss, gi, v_)
    wn = win(cnt, 3) + 2e-3; ridge, ridges = (win(sa, 3) + 2e-3 * .15) / wn, np.abs(win(ss, 3)) / wn
    alt = np.zeros_like(S)
    if os.environ.get("ALT"):
        D = np.load(os.environ["ALT"] + "/S.npy") - S
        for a_ in range(0, NR, 40): b_ = min(a_ + 40, NR); w_ = max(1, int(round(30 / max((a_ + b_) / 2 * DR * 2 * np.pi / NT, .5)))); alt[:, :, a_:b_] = np.abs(np.roll(D[:, :, a_:b_], -w_, 1) - np.roll(D[:, :, a_:b_], w_, 1))
    return np.stack([win(np.clip(G, 0, .3)) * 10, win(vd), win(np.abs(e)) / wc * 100, np.abs(win(e)) / wc * 100, win(sy), win(1 - c), ridge, ridges, win(np.clip(alt, 0, 1))], -1), S
def sig(x): return 1 / (1 + np.exp(-x))
def fit(X, y, l2=1e-3):
    w = np.zeros(X.shape[1])
    for _ in range(30): p = sig(X @ w); H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.eye(len(w)); w += np.linalg.solve(H, X.T @ (y - p) / len(y) - l2 * w)
    return w
def auc(p, y): r = np.argsort(np.argsort(p)) + 1.; n = y.sum(); return (r[y > 0].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
if __name__ == "__main__":
    a = sys.argv; U = np.loadtxt(a[7]); F, S = feats(a[2], a[3], a[4], a[5], int(a[6]), U); ZA, DZ, NT, DR, h = grid(a[2])
    if a[1] == "map":
        M = np.load(a[8]); p = sig(((F - M["mu"]) / M["sd"]) @ M["w"][:-1] + M["w"][-1]); np.save(a[9], np.round(p * 250).astype(np.uint8)); print(f"p10 50 90 {np.percentile(p, [10, 50, 90]).round(2)}"); sys.exit()
    pad = lambda V: np.concatenate([V, V[:, :1]], 1); C = np.load(a[8]); B0 = np.array(list(map(int, a[9:12]))); pts, off = C["pts"].astype(float) + B0, C["off"]; rng = np.random.default_rng(1); SP = pad(S); FP = pad(F); X, Y, TH = [], [], []; OFF = np.arange(-60, 61, 1.5)
    at = lambda V, z, t, r: map_coordinates(V, [np.clip((z - ZA) / DZ, 0, V.shape[0] - 1.001), np.mod(t, 2 * np.pi) / (2 * np.pi) * NT, np.clip(r / DR, 0, V.shape[2] - 1.001)], order=1)
    for k in range(len(off) - 1):
        q = pts[off[k]:off[k + 1]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if L[-1] < 126: continue
        s = np.arange(0, L[-1], 6.); q = np.stack([np.interp(s, L, q[:, i]) for i in range(3)], 1); uy, ux = (np.interp(q[:, 0], U[:, 0], U[:, j]) for j in (1, 2)); t = np.unwrap(np.arctan2(q[:, 1] - uy, q[:, 2] - ux)); r = np.hypot(q[:, 1] - uy, q[:, 2] - ux)
        if r.max() > DR * (S.shape[2] - 1) - 70 or r.min() < 60 or q[:, 0].min() < ZA or q[:, 0].max() > ZA + DZ * (len(S) - 1): continue
        f = np.stack([at(FP[..., j], q[:, 0], t, r) for j in range(F.shape[-1])], 1); sl = at(pad(np.gradient(S, DR, axis=2)), q[:, 0], t, r) if False else None; v = at(SP, q[:, 0], t, r) - h * t / (2 * np.pi)
        for i in range(0, len(q) - 20, 10): e = v[i + 20] - v[i]; X.append(f[i:i + 21].mean(0)); Y.append(abs(e) > .25); TH.append(t[i])
    X, Y, TH = np.array(X), np.array(Y, float), np.mod(np.array(TH), 2 * np.pi); mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[(X - mu) / sd, np.ones(len(X))]; half = TH < np.pi; pr = np.zeros(len(Y))
    for m in (half, ~half): pr[~m] = sig(Z[~m] @ fit(Z[m], Y[m]))
    w = fit(Z, Y); np.savez(a[12], w=w, mu=mu, sd=sd); print(f"{len(Y)} stretches, off {Y.mean():.1%}; AUC on the other half {auc(pr, Y):.3f}; alone: " + ", ".join(f"{n} {auc(X[:, j], Y):.2f}" for j, n in enumerate(NM)) + "; weights " + " ".join(f"{x:+.2f}" for x in w))
    for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .45), (.45, .6), (.6, 1)): m = (pr >= lo) & (pr < hi); print(f"  p {lo}-{hi}: {m.mean():5.1%} of stretches, off {Y[m].mean() if m.any() else 0:.1%}")
