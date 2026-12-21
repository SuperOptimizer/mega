"""groupview.py SHEETS.npz ZI OUT.png: ridge groups of one slice on the polar grid (theta across, r down), random colour per group,
ungrouped ridges grey."""
import sys, numpy as np
from PIL import Image
Z = np.load(sys.argv[1]); zi = int(sys.argv[2]); m = Z["zi"] == zi
t, r, c = Z["t"][m], Z["r"][m], Z["comp"][m]; NTR = int(Z["ntr"])
H = 1000; img = np.zeros((H, NTR, 3), np.uint8)
rng = np.random.default_rng(1); col = rng.integers(60, 256, (c.max() + 2, 3)).astype(np.uint8)
ri = np.clip(np.round(r).astype(int), 0, H - 1)
g = c < 0; img[ri[g], t[g]] = 70
for d in (0, 1): img[np.clip(ri[~g] + d, 0, H - 1), t[~g]] = col[c[~g]]
Image.fromarray(img[::-1][: H - 0]).resize((NTR // 2 * 2, H)).save(sys.argv[3])
print(f"slice {zi}: {m.sum()} ridges, {(~g).mean():.1%} grouped, {len(np.unique(c[~g]))} groups")
