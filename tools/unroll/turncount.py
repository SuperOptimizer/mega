"""turncount.py PHASE.npy PZ0 UMB [NAME=]SOLVE...: does a solve keep the turns across the sheets? The drift scores are in the solve's own turns, so one
that flattens S across the sheets drifts little for no reason. Along every ray (z, theta', rho 60..RM, RM where the phase ends): the turns S gains
against the sync's wrapped radial steps summed; per 45-vox window the ratio of the two (p5 p50 p95, the part under 0.75: turns lost, over 1.25: added);
the part of nodes with dS/drho under 1/80 turn per vox (flat) and falling; and the closure of loops at every rho."""
import sys, numpy as np
a = sys.argv; P = np.load(a[1], mmap_mode="r"); pz = int(a[2]); U = np.loadtxt(a[3])
for it in a[4:]:
    nm, _, d = it.rpartition("="); S = np.load(f"{d}/S.npy"); g = open(f"{d}/grid.txt").read().split(); ZA, DZ, NT, DR = int(g[1]), int(g[3]), int(g[5]), float(g[7]); NZ, _, NR = S.shape; rho = np.arange(NR) * DR; th = np.arange(NT) * 2 * np.pi / NT; R, T = [], []; fl = []; tot = []
    for iz in range(NZ):
        z = ZA + iz * DZ; uy, ux = (np.interp(z, U[:, 0], U[:, j]) for j in (1, 2)); p = np.asarray(P[z // 2 - pz])[np.clip(np.round((uy + np.outer(np.sin(th), rho)) / 2).astype(int), 0, P.shape[1] - 1), np.clip(np.round((ux + np.outer(np.cos(th), rho)) / 2).astype(int), 0, P.shape[2] - 1)]
        ok = p != -32768; dp = np.diff(p / 128., axis=1); dp -= np.round(dp); dp[~(ok[:, 1:] & ok[:, :-1])] = np.nan; ds = np.diff(S[iz], axis=1); w = 15; i0 = int(60 / DR)
        for k in range(i0, NR - 1 - w, w):
            u, v = dp[:, k:k + w].sum(1), ds[:, k:k + w].sum(1); m = np.isfinite(u) & (u > .5); R.append(v[m] / u[m])
        m = np.isfinite(dp); m[:, :i0] = False; fl.append((ds[m] < DR / 80).mean()); tot.append((np.where(m, ds, 0).sum(1), np.nansum(np.where(m, dp, 0), 1), (ds[m] <= 0).mean()))
    R = np.concatenate(R); a_, b_ = np.concatenate([t[0] for t in tot]), np.concatenate([t[1] for t in tot]); m = b_ > 3
    print(f"{nm or d}: turns per ray S / sync p5 p50 p95 {np.percentile(a_[m] / b_[m], [5, 50, 95]).round(3)}, median turns {np.median(a_[m]):.1f} vs {np.median(b_[m]):.1f}; 45-vox windows ratio {np.percentile(R, [5, 50, 95]).round(2)}, < 0.75 {(R < .75).mean():.1%}, > 1.25 {(R > 1.25).mean():.1%}; flat {np.mean(fl):.1%}, falling {np.mean([t[2] for t in tot]):.1%}")
