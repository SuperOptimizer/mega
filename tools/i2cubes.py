"""i2cubes.py ITEMDIR OUT [--core K] [--pad R]: the cores `mega infer2` runs for a val item - every core (K voxels a side, the
infer2 default 256 - 2 x 16 = 224) holding a labelled surface point of ITEMDIR/surf.npz, or one within R voxels of it (fragscore samples
k <= 4 voxels along the normal: default R 5). One "cz cy cx" a line."""
import sys
import numpy as np
a = sys.argv[1:]
core = int(a[a.index("--core") + 1]) if "--core" in a else 224
pad = float(a[a.index("--pad") + 1]) if "--pad" in a else 5.0
pos = np.load(a[0] + "/surf.npz")["pos"].astype(np.float64)
ks = set()
for d in np.array(np.meshgrid([-pad, 0, pad], [-pad, 0, pad], [-pad, 0, pad])).reshape(3, -1).T:
    k = np.floor((pos + d) / core).astype(np.int64)
    k = k[(k >= 0).all(1)]
    ks.update(map(tuple, np.unique(k, axis=0)))
with open(a[1], "w") as f:
    for z, y, x in sorted(ks): f.write(f"{z} {y} {x}\n")
print(f"i2cubes: {a[0]}: {len(pos)} surface points -> {len(ks)} cores of {core}")
