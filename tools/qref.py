"""qref.py OUT.txt ZARR [ZARR ...]: the reference distribution for `mega infer --qmatch` (M4's test-time quantile matching): the
0.0 .. 100.0 % quantiles (1001 values, step 0.1 %) of the pooled nonzero u8 voxels of the given volumes (each weighted equally:
its own histogram normalised), e.g. the ink fine-tune's training items' vol9.zarr."""
import sys
import numpy as np
import zarr
H = np.zeros(256)
for p in sys.argv[2:]:
    v = zarr.open(p, mode="r"); h = np.zeros(256)
    for z in range(0, v.shape[0], 96):
        h += np.bincount(np.asarray(v[z:z + 32]).ravel(), minlength=256)
    h[0] = 0; H += h / h.sum()
    print(f"{p}: {v.shape}", file=sys.stderr)
c = np.cumsum(H) / H.sum()
q = np.interp(np.linspace(0, 1, 1001), np.concatenate([[0], c]), np.arange(0, 257) - 0.5 + 0.5)
np.savetxt(sys.argv[1], np.clip(q, 1, 255), fmt="%.3f")
