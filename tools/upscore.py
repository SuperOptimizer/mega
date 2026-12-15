"""upscore.py PAIRS PREDDIR [OUT.txt]: the up-res head's held-out score. For every sub-window of each pair (PAIRS: pair directories,
tools/pair's bulk pairs), the prediction (PREDDIR/PAIR-subNN.f32.zst, `mega upinfer`: 256^3 in the target's standardised units)
against the registered 2.4 um CT (subNN_ct2.u8.zst, standardised by its own mean / std), and the floor: the 9 um window (ct9, 64^3 at
the sub's offset) upsampled 4x trilinearly, standardised the same way. Metrics: PSNR (peak: the target's range), SSIM (3D, gaussian
window sigma 1.5, the target's range), and the radial power spectrum's match: the mean |log10(P_pred / P_real)| over the radial bins
in each third of the frequency band (low / mid / high). Means over windows, per pair and overall."""
import json, sys, os
import subprocess
import numpy as np
from scipy import ndimage

def rd(p, dt, n):
    a = np.frombuffer(subprocess.run(["zstd", "-dc", p], check=True, capture_output=True).stdout, dt)
    assert a.size == n, (p, a.size, n)
    return a

def std(a): a = a.astype(np.float64); return (a - a.mean()) / max(a.std(), 1e-6)

def psnr(p, t): rng = t.max() - t.min(); return 10 * np.log10(rng * rng / max(((p - t) ** 2).mean(), 1e-12))

def ssim(p, t, s=1.5):
    L = t.max() - t.min(); c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    g = lambda a: ndimage.gaussian_filter(a, s)
    mp, mt = g(p), g(t)
    vp, vt, cv = g(p * p) - mp * mp, g(t * t) - mt * mt, g(p * t) - mp * mt
    return float((((2 * mp * mt + c1) * (2 * cv + c2)) / ((mp * mp + mt * mt + c1) * (vp + vt + c2))).mean())

def radial(a, nb=64):
    F = np.abs(np.fft.fftn(a - a.mean())) ** 2
    f = [np.fft.fftfreq(n) for n in a.shape]
    r = np.sqrt(f[0][:, None, None] ** 2 + f[1][None, :, None] ** 2 + f[2][None, None, :] ** 2)
    b = np.minimum((r / 0.5 * nb).astype(int), nb)
    return np.bincount(b.ravel(), F.ravel(), nb + 1)[:nb] / np.maximum(np.bincount(b.ravel(), None, nb + 1)[:nb], 1)

def psm(p, t):
    lr = np.abs(np.log10(np.maximum(radial(p), 1e-12) / np.maximum(radial(t), 1e-12)))[1:]
    k = len(lr) // 3
    return lr[:k].mean(), lr[k:2 * k].mean(), lr[2 * k:].mean()

pairs = [l.split()[0] for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]   # (a second field: the pair's prize-filter sources)
pd = sys.argv[2]
out = open(sys.argv[3], "w") if len(sys.argv) > 3 else None
def say(s):
    print(s, flush=True)
    if out: out.write(s + "\n"); out.flush()
say("pair window | model: psnr ssim psd(lo mid hi) | trilinear: psnr ssim psd(lo mid hi)")
allm, allf = [], []
for d in pairs:
    js = json.load(open(f"{d}/pair.json")); R = js.get("R", 384)
    c9 = rd(f"{d}/ct9.u8.zst", np.uint8, R ** 3).reshape(R, R, R)
    for j, (z, y, x) in enumerate(js["subs_zyx"]):
        t = std(rd(f"{d}/sub{j:02d}_ct2.u8.zst", np.uint8, 256 ** 3).reshape(256, 256, 256))
        fp = f"{pd}/{os.path.basename(d)}-sub{j:02d}.f32.zst"
        if not os.path.exists(fp): continue
        p = rd(fp, np.float32, 256 ** 3).reshape(256, 256, 256).astype(np.float64)
        tri = std(ndimage.zoom(c9[z:z + 64, y:y + 64, x:x + 64].astype(np.float64), 4, order=1, grid_mode=True, mode="nearest"))
        m = (psnr(p, t), ssim(p, t), *psm(p, t)); f = (psnr(tri, t), ssim(tri, t), *psm(tri, t))
        allm.append(m); allf.append(f)
        say(f"{os.path.basename(d)} {j} | {m[0]:.2f} {m[1]:.4f} {m[2]:.3f} {m[3]:.3f} {m[4]:.3f} | {f[0]:.2f} {f[1]:.4f} {f[2]:.3f} {f[3]:.3f} {f[4]:.3f}")
M, Fl = np.mean(allm, 0), np.mean(allf, 0)
say(f"mean ({len(allm)} windows) | model {M[0]:.2f} {M[1]:.4f} {M[2]:.3f} {M[3]:.3f} {M[4]:.3f} | trilinear {Fl[0]:.2f} {Fl[1]:.4f} {Fl[2]:.3f} {Fl[3]:.3f} {Fl[4]:.3f}")
