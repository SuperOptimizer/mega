"""tmap.py TEACH.npy LABEL.png|- OUT.npy: m6teachT's target map (coordinator 2026-12-15). Labelled band: ink = human ink OR teacher
p >= 0.7 (value 1 where the human says ink, else p), no ink = human supervised no-ink AND p <= 0.3 (value 0), the rest NaN (ignored:
disagreements trained neither way). Unlabelled band (LABEL -): p >= 0.7 -> p, p <= 0.3 -> 0, the rest NaN."""
import sys, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
p = np.load(sys.argv[1]); out = np.full(p.shape, np.nan, np.float32)
fin = np.isfinite(p)
if sys.argv[2] != "-":
    L = np.asarray(Image.open(sys.argv[2])); assert L.shape == p.shape, (L.shape, p.shape)
    hi = fin & (p >= 0.7)
    out[hi] = p[hi]
    out[L == 255] = 1.0
    out[(L == 110) & fin & (p <= 0.3)] = 0.0
else:
    out[fin & (p >= 0.7)] = p[fin & (p >= 0.7)]
    out[fin & (p <= 0.3)] = 0.0
np.save(sys.argv[3], out)
k = np.isfinite(out)
print(f"{sys.argv[3]}: {k.mean():.3f} of px kept, ink {(out[k] >= 0.5).mean():.3f}, mean {out[k].mean():.3f}")
