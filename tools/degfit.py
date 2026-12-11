"""degfit.py OUT.json PAIRDIR...: fits mega's M1 degradation model (ESRF 2.4 um -> a realistic 8-9 um scan) on `mega pair` regions,
and validates it on held-out sub-windows.

Per sub-window: the registered 2.4 um CT on the x4 fine grid (subNN_ct2) is box-averaged to the 9.362 um grid (the plain resample),
then blurred by an anisotropic gaussian (sigma_xy, sigma_z in 9 um voxels), mapped by a monotone intensity curve (quantile map), and
given noise with the fitted power spectrum and an intensity-dependent level; the real ESRF 9 um crop (ct9) is the target. Fit:
  1. sigma: the grid point minimising the residual after a least-squares gain/offset, pooled over the fit sub-windows;
  2. intensity curve: quantiles of the blurred plain resample -> quantiles of ct9 (101 points);
  3. noise: residual = ct9 - curve(blur(plain)); its radially binned 3D power spectrum (normalised) and its std in 8 intensity bins.
Validation (every 4th sub-window held out): histogram distance (the 1-Wasserstein in u8 levels) and the log-PSD distance between real
ct9 and the synthetic, against the same for the plain resample. Writes the model to OUT.json and prints the table."""
import glob, json, subprocess, sys
import numpy as np
from scipy.ndimage import gaussian_filter

def rd(p): return np.frombuffer(subprocess.run(["zstd", "-dqc", p], capture_output=True, check=True).stdout, np.uint8)
NB = 24
def psd(v):
    f = np.abs(np.fft.fftn(v - v.mean())) ** 2
    n = v.shape[0]; k = np.fft.fftfreq(n)
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    b = np.minimum((kk / 0.5 * NB).astype(int), NB - 1)
    return np.bincount(b.ravel(), f.ravel(), NB) / np.maximum(np.bincount(b.ravel(), None, NB), 1)

subs = []
for d in sys.argv[2:]:
    j = json.load(open(d + "/pair.json")); R, FS, F = j["R"], j["sub"], j["fine"]
    ct9 = rd(d + "/ct9.u8.zst").reshape(R, R, R)
    for k, (z, y, x) in enumerate(j["subs_zyx"]):
        c2 = rd(f"{d}/sub{k:02d}_ct2.u8.zst").reshape(FS * F, FS * F, FS * F).astype(np.float32)
        plain = c2.reshape(FS, F, FS, F, FS, F).mean((1, 3, 5))
        real = ct9[z:z + FS, y:y + FS, x:x + FS].astype(np.float32)
        if (real > 0).mean() > 0.95 and (c2 > 0).mean() > 0.95: subs.append((j["scroll"], plain, real))
fit = [s for i, s in enumerate(subs) if i % 4]
val = [s for i, s in enumerate(subs) if not i % 4]
print(f"{len(subs)} sub-windows ({len(fit)} fit, {len(val)} held out) from {len(sys.argv) - 2} regions")

C = 4  # interior margin: gaussian edges
def resid(sxy, sz, sset):
    e = 0.0
    for _, p, r in sset:
        b = gaussian_filter(p, (sz, sxy, sxy))[C:-C, C:-C, C:-C].ravel(); t = r[C:-C, C:-C, C:-C].ravel()
        A = np.stack([b, np.ones_like(b)], 1); w, *_ = np.linalg.lstsq(A, t, rcond=None)
        e += float(((A @ w - t) ** 2).mean())
    return e / len(sset)
grid = np.arange(0.0, 2.01, 0.2)
best = min(((resid(a, b, fit), a, b) for a in grid for b in grid))
_, sxy, sz = best
blur = lambda p: gaussian_filter(p, (sz, sxy, sxy))
qs = np.linspace(0, 100, 101)
src_q = np.percentile(np.concatenate([blur(p).ravel() for _, p, _ in fit]), qs)
dst_q = np.percentile(np.concatenate([r.ravel() for _, _, r in fit]), qs)
curve = lambda v: np.interp(v, src_q, dst_q)
P = np.zeros(NB); sd_b = [[] for _ in range(8)]
for _, p, r in fit:
    m = curve(blur(p)); e = (r - m)[C:-C, C:-C, C:-C]; P += psd(e)
    bi = np.minimum((m[C:-C, C:-C, C:-C] / 32).astype(int), 7)
    for i in range(8):
        if (bi == i).sum() > 100: sd_b[i].append(float(e[bi == i].std()))
P /= len(fit); sd = [float(np.mean(v)) if v else float("nan") for v in sd_b]
sdv = np.array(sd); ok = ~np.isnan(sdv); sdv = np.interp(np.arange(8), np.arange(8)[ok], sdv[ok])
model = {"sigma_xy": sxy, "sigma_z": sz, "curve_src": src_q.tolist(), "curve_dst": dst_q.tolist(), "noise_psd": (P / P.sum()).tolist(),
         "noise_sd_by_level": sdv.tolist(), "level_bin": 32, "nsub_fit": len(fit), "voxel_um": 9.362}

def synth(p, rng):
    m = curve(blur(p)); n = m.shape[0]
    k = np.fft.fftfreq(n); kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    amp = np.sqrt(np.interp(kk / 0.5 * NB, np.arange(NB) + 0.5, P))
    w = np.real(np.fft.ifftn(np.fft.fftn(rng.standard_normal(m.shape)) * amp)); w /= w.std()
    return np.clip(m + w * np.interp(m / 32, np.arange(8), sdv), 0, 255)
def w1(a, b):
    ha = np.cumsum(np.histogram(a, 256, (0, 256))[0] / a.size); hb = np.cumsum(np.histogram(b, 256, (0, 256))[0] / b.size)
    return float(np.abs(ha - hb).sum())
def lpsd(a, b): return float(np.abs(np.log(psd(a)[1:] + 1e-6) - np.log(psd(b)[1:] + 1e-6)).mean())
rng = np.random.default_rng(0); rows = {}
for sc, p, r in val:
    s = synth(p, rng); q = rows.setdefault(sc, [[], [], [], []])
    q[0].append(w1(p, r)); q[1].append(w1(s, r)); q[2].append(lpsd(p, r)); q[3].append(lpsd(s, r))
model["validation"] = {sc: {"hist_w1_plain": np.mean(q[0]), "hist_w1_synth": np.mean(q[1]), "logpsd_plain": np.mean(q[2]),
                            "logpsd_synth": np.mean(q[3]), "n": len(q[0])} for sc, q in rows.items()}
json.dump(model, open(sys.argv[1], "w"), indent=1)
print(f"sigma_xy {sxy:.1f} sigma_z {sz:.1f} (9 um voxels); noise sd by level {np.round(sdv, 1).tolist()}")
print("held out: scroll  n  hist W1 plain -> synth  log-PSD plain -> synth")
for sc, v in sorted(model["validation"].items()):
    print(f"  {sc:12s} {v['n']:3d}  {v['hist_w1_plain']:6.2f} -> {v['hist_w1_synth']:6.2f}   {v['logpsd_plain']:.3f} -> {v['logpsd_synth']:.3f}")
