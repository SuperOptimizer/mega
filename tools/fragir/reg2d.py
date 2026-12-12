#!/usr/bin/env python3
"""fragir/reg2d.py: 2-D registration of a moving image to a fixed one by coarse-to-fine tile NCC of DoG images and a smooth field
(robust neighbourhood local-affine fit). Ported from ufsm2's fragir (read only: /vesuvius/ufsm/ufsm2/fragir/reg2d.py; ufsm is
deprecated), where it put PHerc0343P's label canvas face on the CT's ray-cast face (CT to CT, p50 12.8 um). Unchanged but for the
arguments: reg2d.py DIR dz dx [FIXED.npy [MOVING.npy [OUT.npz]]] [--um PX]: the moving image's (v, u) -> the fixed image's
(v + dz, u + dx); px size PX um (default 8.86) for the residual print. Zero = outside either image."""
import sys, json, numpy as np, scipy.fft as sf
from scipy import ndimage as ndi
from PIL import Image
UM = float(sys.argv[sys.argv.index('--um') + 1]) if '--um' in sys.argv else 8.86
if '--um' in sys.argv: i_ = sys.argv.index('--um'); del sys.argv[i_:i_ + 2]
d = sys.argv[1]; g = np.array([float(sys.argv[2]), float(sys.argv[3])])
R = np.load(sys.argv[4] if len(sys.argv) > 4 else f'{d}/ray_i.npy'); Cn = np.load(sys.argv[5] if len(sys.argv) > 5 else f'{d}/can_i.npy'); Hc, Wc = Cn.shape; OUT = sys.argv[6] if len(sys.argv) > 6 else f'{d}/map.npz'
def dog(a, s): m = a > 0; b = ndi.gaussian_filter(a, s) - ndi.gaussian_filter(a, 5 * s); b[~m] = 0; return b
def ncc_map(I, t, tm):
    """NCC of template t (mask tm) at every placement inside I (valid mode)"""
    t = (t - t[tm].mean()) * tm; n = tm.sum(); F = lambda a: sf.rfft2(a, I.shape)
    num = sf.irfft2(F(I) * np.conj(F(t)), I.shape); s1 = sf.irfft2(F(I) * np.conj(F(tm.astype(np.float32))), I.shape); s2 = sf.irfft2(F(I * I) * np.conj(F(tm.astype(np.float32))), I.shape)
    var = np.maximum(s2 - s1 * s1 / n, 1e-6); out = num / np.sqrt(var * (t * t).sum() + 1e-9)
    return out[:I.shape[0] - t.shape[0] + 1, :I.shape[1] - t.shape[1] + 1]
def level(P, T, st, W, pred, sig):
    """tiles of T canvas px (stride st) at pooling P; search +-W pooled px about pred(v, u) -> (dz, dx)"""
    pool = lambda a: a[:a.shape[0] // P * P, :a.shape[1] // P * P].reshape(a.shape[0] // P, P, a.shape[1] // P, P).mean((1, 3)) if P > 1 else a
    Rp = dog(pool(R), sig); Cp = dog(pool(Cn), sig); Cv = pool((Cn > 0).astype(np.float32)) > 0.5; t = T // P; out = []
    for v in range(0, Hc - T + 1, st):
        for u in range(0, Wc - T + 1, st):
            tm = Cv[v // P:v // P + t, u // P:u // P + t]
            if tm.mean() < 0.4: continue
            p = pred(v + T / 2, u + T / 2); z0 = int(round((v + p[0]) / P)) - W; x0 = int(round((u + p[1]) / P)) - W
            if z0 < 0 or x0 < 0 or z0 + t + 2 * W > Rp.shape[0] or x0 + t + 2 * W > Rp.shape[1]: continue
            c = ncc_map(Rp[z0:z0 + t + 2 * W, x0:x0 + t + 2 * W], Cp[v // P:v // P + t, u // P:u // P + t], tm); i = np.unravel_index(c.argmax(), c.shape); pk = c[i]
            c2 = c.copy(); c2[max(i[0] - 4, 0):i[0] + 5, max(i[1] - 4, 0):i[1] + 5] = -1; sy = sx = 0.0
            if 0 < i[0] < c.shape[0] - 1 and 0 < i[1] < c.shape[1] - 1:
                dy = c[i[0] - 1, i[1]] - 2 * pk + c[i[0] + 1, i[1]]; dx_ = c[i[0], i[1] - 1] - 2 * pk + c[i[0], i[1] + 1]
                sy = 0.5 * (c[i[0] - 1, i[1]] - c[i[0] + 1, i[1]]) / dy if dy < 0 else 0; sx = 0.5 * (c[i[0], i[1] - 1] - c[i[0], i[1] + 1]) / dx_ if dx_ < 0 else 0
            out.append((v + T / 2, u + T / 2, (z0 + i[0] + sy) * P - v, (x0 + i[1] + sx) * P - u, pk, pk - c2.max()))
    return np.array(out)
def smooth(M, rad, tol):
    """robust: keep tiles whose shift agrees with the median of neighbours within rad; return predictor"""
    keep = np.zeros(len(M), bool)
    for i, m in enumerate(M):
        nb = (np.hypot(M[:, 0] - m[0], M[:, 1] - m[1]) < rad) & (M[:, 5] > 0.03)
        if nb.sum() >= 4: keep[i] = np.hypot(m[2] - np.median(M[nb, 2]), m[3] - np.median(M[nb, 3])) < tol and m[5] > 0.03
    K = M[keep]
    def pred(v, u):
        w = np.exp(-((K[:, 0] - v) ** 2 + (K[:, 1] - u) ** 2) / (2 * (rad / 2) ** 2)) * K[:, 4] + 1e-12
        A = np.c_[np.ones(len(K)), K[:, 0] - v, K[:, 1] - u] * np.sqrt(w)[:, None]   # local affine
        if (w > 1e-3).sum() < 6: return np.array([(w * K[:, 2]).sum() / w.sum(), (w * K[:, 3]).sum() / w.sum()])
        return np.array([np.linalg.lstsq(A, K[:, 2] * np.sqrt(w), rcond=None)[0][0], np.linalg.lstsq(A, K[:, 3] * np.sqrt(w), rcond=None)[0][0]])
    return K, pred
pred = lambda v, u: g
for P, T, st, W, sig, rad, tol in ((8, 1024, 256, 40, 1.0, 1200, 80), (4, 512, 128, 24, 1.0, 600, 24), (2, 256, 64, 16, 1.0, 400, 10), (1, 128, 64, 10, 1.5, 300, 5)):
    M = level(P, T, st, W, pred, sig); K, pred = smooth(M, rad, tol)
    print(f'pool {P} tile {T}: {len(M)} tiles, kept {len(K)}; ncc p50 {np.median(M[:, 4]):.3f} kept p50 {np.median(K[:, 4]):.3f}; shift z {K[:, 2].min():.0f}..{K[:, 2].max():.0f} (median {np.median(K[:, 2]):.1f}) x {K[:, 3].min():.0f}..{K[:, 3].max():.0f} (median {np.median(K[:, 3]):.1f}) level-2 px', flush=True)
    
# dense map on a 16-px canvas grid
vs = np.arange(0, Hc, 16.0); us = np.arange(0, Wc, 16.0); D = np.array([[pred(v, u) for u in us] for v in vs])
np.savez(OUT, vs=vs, us=us, dz=D[..., 0], dx=D[..., 1], tiles=K)
res = np.array([np.hypot(k[2] - pred(k[0], k[1])[0], k[3] - pred(k[0], k[1])[1]) for k in K]); print(f'final: kept-tile residual to the smooth map p50 {np.median(res) * UM:.1f} um p90 {np.percentile(res, 90) * UM:.1f} um')
print(f'shift magnitude over the kept tiles: p50 {np.median(np.hypot(K[:, 2], K[:, 3])) * UM:.1f} um p90 {np.percentile(np.hypot(K[:, 2], K[:, 3]), 90) * UM:.1f} um, ncc p50 {np.median(K[:, 4]):.3f}')
