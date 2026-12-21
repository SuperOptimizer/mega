"""teachapply.py SPLATDIR CALIB.json OUT [--scale S]: the S2 ink teacher on a box with no 3D labels, from another box's teach3d2.py
fit (calib.json: per source name its calibration and weight): T = sum_s o_s c_s[p_s] / sum_s o_s, o_s = (w_s / 32) om_s over the
sources SPLATDIR/<name>-{prob,weight}.zarr on one grid (names as the fit's, e.g. ink_9um-reader-v3-d-1: dense per-depth splats).
Out: OUT/teacher-prob.zarr (u8, volcomp q0) and OUT/pred/{ink.u8.zst, infer.json} (origin 0, the grid's shape, "scale" S: the
grid's voxels per item voxel, 1 for a 9.362 um item grid) for tools/ink3d.py --pred. Sources the fit lacks are left out."""
import json, os, subprocess, sys
import numpy as np, zarr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vccodec
a = sys.argv[1:]
SC = 1.0
if "--scale" in a: i = a.index("--scale"); SC = float(a[i + 1]); a = a[:i] + a[i + 2:]
sd, cj, out = a[:3]
C = json.load(open(cj)); fit = {n: (np.array(c, np.float32), o) for n, c, o in zip(C["sources"], C["calib"], C["om"])}
names = sorted(f[:-len("-prob.zarr")] for f in os.listdir(sd) if f.endswith("-prob.zarr"))
use = [n for n in names if n in fit and fit[n][1] > 0]
print(f"teachapply: {len(use)} of {len(names)} sources in the fit; left out: {[n for n in names if n not in fit]}", flush=True)
P = {n: zarr.open(f"{sd}/{n}-prob.zarr", mode="r") for n in use}; W = {n: zarr.open(f"{sd}/{n}-weight.zarr", mode="r") for n in use}
S = P[use[0]].shape
os.makedirs(f"{out}/pred", exist_ok=True)
Z = zarr.open(f"{out}/teacher-prob.zarr", mode="w", shape=S, chunks=(128, 128, 128), dtype="u1", zarr_format=2, compressor=vccodec.Volcomp(0.0), fill_value=0, dimension_separator="/")
zp = subprocess.Popen(["zstd", "-q", "-f", "-3", "-T8", "-o", f"{out}/pred/ink.u8.zst"], stdin=subprocess.PIPE)
for z0 in range(0, S[0], 128):
    num = np.zeros((min(128, S[0] - z0),) + S[1:], np.float32); den = np.zeros_like(num)
    for n in use:
        c, om = fit[n]; o = np.asarray(W[n][z0:z0 + 128]).astype(np.float32) * (om / 32)
        num += o * c[np.asarray(P[n][z0:z0 + 128])]; den += o
    t = np.clip(np.rint(np.where(den > 0, num / np.maximum(den, 1e-12), 0) * 255), 0, 255).astype(np.uint8)
    Z[z0:z0 + len(t)] = t; zp.stdin.write(np.ascontiguousarray(t).tobytes())
zp.stdin.close()
if zp.wait(): sys.exit("teachapply: zstd failed")
json.dump({"origin": [0, 0, 0], "shape": list(S), "scale": SC}, open(f"{out}/pred/infer.json", "w"))
print(f"teachapply: {sd} -> {out} {S}")
