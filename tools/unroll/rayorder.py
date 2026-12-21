"""rayorder.py PHASE.npy PZ0 UMB OUTDIR [PITCH] [SLICES]: ray-ordering check of a winding phase (half-res slab).
Along each radial ray from the umbilicus (0.5 half-res vox steps, 2048 rays a slice), the phase is defined on papyrus only:
contiguous valid runs (>= 2 samples) are pieces of sheet. Between consecutive runs a -> b (centre distance d, in pitches p = d / PITCH;
dphi = median(b) - median(a)):
  reversal: dphi < -0.3 (the label goes back inward);
  merge:    p > 0.6 and |dphi| < 0.3 (two separate sheets, a pitch apart, with one label);
  skip:     dphi > 1.6 and p < 1.3 (a turn missing between neighbours);
  ok otherwise. Writes OUTDIR/rayflags.npy ([n][4] slice, ray, radius (half-res), code 1 rev / 2 merge / 3 skip), summary."""
import sys, os, numpy as np
from scipy.ndimage import map_coordinates
a = sys.argv
P = np.load(a[1], mmap_mode="r"); pz0 = int(a[2]); U = np.loadtxt(a[3]); out = a[4]
PITCH = float(a[5]) / 2 if len(a) > 5 else 20.7 / 2   # half-res
sl = [int(x) for x in a[6].split(",")] if len(a) > 6 else list(range(0, P.shape[0], 4))
os.makedirs(out, exist_ok=True)
NT = 2048; th = np.linspace(-np.pi, np.pi, NT, endpoint=False); rr = np.arange(10, 700, 0.5)
flags = []; npair = 0
for k in sl:
    f = P[k].astype(np.float32) / 128; f[P[k] == -32768] = np.nan
    z = 2 * (pz0 + k); uy, ux = np.interp(z, U[:, 0], U[:, 1]) / 2, np.interp(z, U[:, 0], U[:, 2]) / 2
    Y = uy + rr[None] * np.sin(th[:, None]); X = ux + rr[None] * np.cos(th[:, None])
    V = map_coordinates(f, [Y.ravel(), X.ravel()], order=0, mode="constant", cval=np.nan).reshape(NT, len(rr))
    for t in range(NT):
        v = V[t]; ok = np.isfinite(v)
        if ok.sum() < 4: continue
        e = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])); s0 = np.nonzero(e == 1)[0]; s1 = np.nonzero(e == -1)[0]
        keep = s1 - s0 >= 2; s0, s1 = s0[keep], s1[keep]
        if len(s0) < 2: continue
        med = np.array([np.median(v[i:j]) for i, j in zip(s0, s1)]); cen = rr[((s0 + s1 - 1) / 2).astype(int)]
        dph = np.diff(med); p = np.diff(cen) / PITCH; npair += len(dph)
        code = np.zeros(len(dph), np.int8)
        code[dph < -0.3] = 1; code[(p > 0.6) & (np.abs(dph) < 0.3)] = 2; code[(dph > 1.6) & (p < 1.3)] = 3
        for i in np.nonzero(code)[0]: flags.append((k, t, (cen[i] + cen[i + 1]) / 2, code[i]))
F = np.array(flags, np.float32).reshape(-1, 4); np.save(f"{out}/rayflags.npy", F)
c = {n: int((F[:, 3] == i).sum()) for i, n in ((1, "reversal"), (2, "merge"), (3, "skip"))}
rb = np.histogram(F[:, 2], bins=np.arange(0, 701, 100))[0]
s = (f"rays: {len(sl)} slices x {NT}, {npair} consecutive sheet-piece pairs; flagged {len(F)} ({len(F) / max(npair, 1):.2%}): {c}\n"
     f"flags by radius (half-res, per 100): {rb.tolist()}\n")
open(f"{out}/rays.txt", "w").write(s); print(s)
