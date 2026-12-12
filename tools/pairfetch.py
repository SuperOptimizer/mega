"""pairfetch.py TDIR FIXED_URL MOVING_URL CZ CY CX S DST: fetches the fixed crop's chunks and its moving region's (the affine image
of the crop grown by 1% + 48 voxels) into DST/fixed.zarr and DST/moving.zarr (zarr v2 '/' chunks, curl), and prints both boxes"""
import json, os, subprocess, sys
import numpy as np
tdir, fu, mu, cz, cy, cx, S, dst = sys.argv[1:9]
cz, cy, cx, S = int(cz), int(cy), int(cx), int(S)
A = np.array(json.load(open(os.path.join(tdir, "transform.json")))["transformation_matrix"])
M = np.vstack([A, [0, 0, 0, 1]]); Mi = np.linalg.inv(M)
lo = np.array([cx - S // 2, cy - S // 2, cz - S // 2], float); hi = lo + S
pts = np.array([[x, y, z, 1] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]).T
m = (Mi @ pts)[:3]
mlo, mhi = m.min(1), m.max(1)
g = 0.01 * (mhi - mlo) + 48   # (the displacement field: a few fixed voxels; the teacher pads its region 4 more)
mlo, mhi = np.floor(mlo - g).astype(int), np.ceil(mhi + g).astype(int)
def fetch(url, d, zyx0, zyx1, c=128):
    os.makedirs(d, exist_ok=True)
    subprocess.run(["curl", "-sf", "-o", d + "/.zarray", url + "/.zarray"], check=True)
    keys = [f"{z}/{y}/{x}" for z in range(max(zyx0[0], 0) // c, zyx1[0] // c + 1) for y in range(max(zyx0[1], 0) // c, zyx1[1] // c + 1)
            for x in range(max(zyx0[2], 0) // c, zyx1[2] // c + 1)]
    todo = [k for k in keys if not os.path.exists(d + "/" + k)]
    for k in todo: os.makedirs(os.path.dirname(d + "/" + k), exist_ok=True)
    p = subprocess.Popen(["xargs", "-P", "16", "-I{}", "sh", "-c", f'curl -sf --retry 3 -o "{d}/{{}}.part" "{url}/{{}}" && mv "{d}/{{}}.part" "{d}/{{}}" || rm -f "{d}/{{}}.part"'], stdin=subprocess.PIPE, text=True)
    p.communicate("\n".join(todo)); return len(keys)
nf = fetch(fu, dst + "/fixed.zarr", [cz - S // 2, cy - S // 2, cx - S // 2], [cz + S // 2, cy + S // 2, cx + S // 2])
nm = fetch(mu, dst + "/moving.zarr", [mlo[2], mlo[1], mlo[0]], [mhi[2], mhi[1], mhi[0]])
print("fixed chunks", nf, "moving chunks", nm, "moving zyx", [mlo[2], mlo[1], mlo[0]], [mhi[2], mhi[1], mhi[0]])
