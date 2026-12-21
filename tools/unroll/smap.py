"""smap.py SOLVE UMB OUTDIR Z0 Y0 X0 D H W [STEP] [PITCH]: spiralmap's map for `volwarp map`, straight from a solve (S.npy, grid.txt; the joined one of slabs.py too): the
output is the perfect spiral R = r0 + PITCH S about the umbilicus, every ray keeps its angle and height. PITCH 0: 1 / the median slope of S. Prints, per z, the part of
the section mapped and the part of the radial steps that had to be made monotone."""
import sys, os, numpy as np
a = sys.argv; d, U, out = a[1], np.loadtxt(a[2]), a[3]; Z0, Y0, X0, D, H, W = map(int, a[4:10]); STEP = int(a[10]) if len(a) > 10 else 4; PITCH = float(a[11]) if len(a) > 11 else 0
S = np.load(f"{d}/S.npy", mmap_mode="r"); g = open(f"{d}/grid.txt").read().split(); ZA, DZ, NT, DR = int(g[1]), int(g[3]), int(g[5]), float(g[7]); rho = np.arange(S.shape[2]) * DR; os.makedirs(out, exist_ok=True)
zs = Z0 + STEP * np.arange((D - 1) // STEP + 1); ys = Y0 + STEP * np.arange((H - 1) // STEP + 1); xs = X0 + STEP * np.arange((W - 1) // STEP + 1); YY, XX = np.meshgrid(ys, xs, indexing="ij"); src = np.full((len(zs), len(ys), len(xs), 4), np.nan, np.float32); r0 = None
for iz, z in enumerate(zs):
    q = np.clip((z - ZA) / DZ, 0, len(S) - 1.001); i = int(q); s = (1 - q + i) * np.asarray(S[i]) + (q - i) * np.asarray(S[i + 1]); uy, ux = (np.interp(z, U[:, 0], U[:, j]) for j in (1, 2))
    if PITCH <= 0: PITCH = 1 / np.median(np.diff(s, axis=1)[:, 20:300]) * DR
    if r0 is None: r0 = -PITCH * np.median(s[:, :10])
    m = np.maximum.accumulate(s, axis=1) + np.arange(len(rho)) * 1e-6; R = np.hypot(YY - uy, XX - ux); T = np.mod(np.arctan2(YY - uy, XX - ux), 2 * np.pi); ft = T / (2 * np.pi) * NT; it = ft.astype(int) % NT; w = ft - ft.astype(int); want = (R - r0) / PITCH; r = np.zeros(R.shape)
    for k, wt in ((it, 1 - w), ((it + 1) % NT, w)):
        o = np.argsort(k.ravel()); kk = k.ravel()[o]; b = np.searchsorted(kk, np.arange(NT + 1)); v = np.empty(R.size); ww = want.ravel()[o]
        for t in range(NT):
            if b[t + 1] > b[t]: v[b[t]:b[t + 1]] = np.interp(ww[b[t]:b[t + 1]], m[t], rho, left=np.nan, right=np.nan)
        x = np.empty(R.size); x[o] = v; r += wt * x.reshape(R.shape)
    ok = np.isfinite(r); src[iz, ..., 0] = ux + r * np.cos(T); src[iz, ..., 1] = uy + r * np.sin(T); src[iz, ..., 2] = np.where(ok, z, np.nan); src[iz, ..., 3] = np.where(ok, 1, np.nan); print(f"z {z}: {ok.mean():.1%} mapped, steps not rising {(np.diff(s, axis=1) <= 0).mean():.1%}", flush=True)
src.tofile(f"{out}/src.f32"); open(f"{out}/map.txt", "w").write(f"{len(zs)} {len(ys)} {len(xs)} {STEP}\n"); open(f"{out}/spiral.txt", "w").write(f"origin {Z0} {Y0} {X0} step {STEP} pitch {PITCH:.3f} r0 {r0:.2f} cut_deg 0.00 hand {g[11]}\n")
