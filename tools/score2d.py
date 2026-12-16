"""score2d.py LABEL.png PRED.npy...: AUC of each 2D prediction on the label's 255 (ink) vs 110 (supervised no ink) pixels, at in-plane
shifts -32..32 px (step 8) too (a registration check)."""
import sys, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
L = np.asarray(Image.open(sys.argv[1]))
def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
for p in sys.argv[2:]:
    P = np.load(p)
    m = ((L == 255) | (L == 110)) & np.isfinite(P)
    y = L[m] == 255
    a0 = auc(P[m], y)
    best = (a0, (0, 0))
    for dy in range(-32, 33, 8):
        for dx in range(-32, 33, 8):
            Q = np.roll(P, (dy, dx), (0, 1)); mm = ((L == 255) | (L == 110)) & np.isfinite(Q)
            a = auc(Q[mm][::7], L[mm][::7] == 255)
            if abs(a - .5) > abs(best[0] - .5): best = (a, (dy, dx))
    print(f"{p}: {m.sum()} labelled px (ink {y.mean():.3f}), AUC {a0:.4f}; mean on ink {P[m][y].mean():.3f}, no ink {P[m][~y].mean():.3f}; "
          f"furthest from 0.5 over shifts {best[0]:.4f} at {best[1]}")
