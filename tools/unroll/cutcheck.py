"""cutcheck.py PHASE.npy PZ0 UMB [SLICES]: the phase across uw sync's branch cut (the ray at angle 0 from the umbilicus, +x) and
the holonomy about the umbilicus. Per slice: the rows of the cut's no-data slit at x = umb + 200 (half-res), then for x along
the cut the phase 3 rows outside the slit on either side: the integer label step and the fractional mismatch (wrap of the
difference); a clean cut has one step (the turn, +-1) and mismatch ~0. Holonomy: the wrapped phase summed around closed circles
r 100..640 (half-res; gaps bridged up to 4 deg): +-1 for a spiral."""
import sys, numpy as np
from scipy.ndimage import map_coordinates
P = np.load(sys.argv[1], mmap_mode="r"); pz0 = int(sys.argv[2]); U = np.loadtxt(sys.argv[3])
sl = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [4, 24, 44, 64, 84]
def wrap(d): return d - np.round(d)
allw, allk, holo = [], [], []
for k in sl:
    f = P[k].astype(np.float32) / 128; f[P[k] == -32768] = np.nan
    z = 2 * (pz0 + k); uy, ux = np.interp(z, U[:, 0], U[:, 1]) / 2, np.interp(z, U[:, 0], U[:, 2]) / 2
    col = np.isnan(f[int(uy) - 40:int(uy) + 40, int(ux) + 200]); rows = np.nonzero(col)[0] + int(uy) - 40
    if len(rows): y0, y1 = rows.min() - 3, rows.max() + 3
    else: y0, y1 = int(uy) - 3, int(uy) + 3
    xs = np.arange(int(ux) + 20, min(int(ux) + 660, f.shape[1]))
    d = f[y1, xs] - f[y0, xs]; ok = np.isfinite(d); d = d[ok]
    allw.append(np.abs(wrap(d))); allk.append(np.round(d).astype(int))
    NT = 4096; th = np.linspace(-np.pi, np.pi, NT + 1)[:-1]; row = []
    for r in range(100, 660, 20):
        v = map_coordinates(f, [uy + r * np.sin(th), ux + r * np.cos(th)], order=0, mode="constant", cval=np.nan); g = np.isfinite(v)
        if g.mean() < 0.9: continue
        idx = np.nonzero(g)[0]; gaps = np.diff(np.append(idx, idx[0] + NT))
        if gaps.max() > NT // 90: continue
        w = v[g]; row.append(int(round(np.sum(wrap(np.diff(np.append(w, w[0])))))))
    holo += row
    print(f"slice {k}: slit rows {y0}..{y1} ({y1 - y0}), mismatch p50 {np.median(allw[-1]):.2f}, label steps {dict(zip(*np.unique(allk[-1], return_counts=True)))}, holonomy {row}")
w = np.concatenate(allw); kk = np.concatenate(allk); h = np.array(holo)
print(f"ALL: cut mismatch |wrap| p50 {np.median(w):.3f} p90 {np.percentile(w, 90):.3f}; label step mode {np.bincount(kk - kk.min()).argmax() + kk.min()} "
      f"({(kk == np.bincount(kk - kk.min()).argmax() + kk.min()).mean():.0%}); holonomy {dict(zip(*np.unique(h, return_counts=True)))} -> "
      f"{(np.abs(h) == 1).mean():.0%} of {len(h)} loops +-1")
