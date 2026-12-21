"""ctvoids.py CT_LEVEL_DIR UMB OUT.npz [ZA ZB DZ NT DR RMAX]: the empty runs along the rays of phisolve's grid. A run of empty voxels lies between two neighbouring
sheets, or inside one split sheet, never across a sheet: S gains at most one turn over it, whatever its width. ev: how empty each radial edge is (0..1);
runs: (z index, theta' index, rho from, rho to) of the runs of at least MINW (8) voxels. THR (75): CT below it (smoothed at 0.7 voxel) is empty; 0..5: outside the scan's mask."""
import sys, os, subprocess, tempfile, numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
a = sys.argv; U = np.loadtxt(a[2]); ZA, ZB, DZ, NT = (int(a[4 + i]) if len(a) > 4 + i else v for i, v in enumerate((3072, 3192, 8, 1024))); DR, RMAX = (float(a[8 + i]) if len(a) > 8 + i else v for i, v in enumerate((3., 990.)))
THR, MINW = float(os.environ.get("THR", "75")), int(os.environ.get("MINW", "8")); zs = np.arange(ZA, ZB + 1, DZ); th = np.radians(float(os.environ.get("CUTDEG", "0"))) + np.arange(NT) * 2 * np.pi / NT; NR = int(RMAX / DR) + 1; rr = np.arange(0, (NR - 1) * DR, 1.); ev = np.zeros((len(zs), NT, NR - 1), np.float32); runs = []
um = np.stack([np.interp(zs, U[:, 0], U[:, k]) for k in (1, 2)], 1); e = (rr / DR).astype(int); cnt = np.bincount(e, minlength=NR - 1)
for i, z in enumerate(zs):
    lo = np.maximum(np.floor(um[i] - RMAX - 4).astype(int), 0); n = np.ceil(um[i] + RMAX + 4).astype(int) - lo
    with tempfile.TemporaryDirectory(dir=os.path.dirname(a[3]) or ".") as td: subprocess.run([os.environ["VOLWARP"], "dump", a[1], str(z), *map(str, lo), "1", *map(str, n), f"{td}/c"], check=True, capture_output=True); C = np.fromfile(f"{td}/c", np.uint8).reshape(n)
    p = map_coordinates(gaussian_filter(C.astype(np.float32), .7), [um[i, 0] + np.outer(np.sin(th), rr) - lo[0], um[i, 1] + np.outer(np.cos(th), rr) - lo[1]], order=1, cval=0); v = (p < THR) & (p > 5)
    ev[i] = np.add.reduceat(v, np.r_[0, np.cumsum(cnt)[:-1]], axis=1) / cnt
    d = np.diff(np.pad(v, ((0, 0), (1, 1))).astype(np.int8), axis=1); t, r0 = np.nonzero(d == 1); _, r1 = np.nonzero(d == -1); k = (r1 - r0 >= MINW) & (r0 > 6) & (r1 < len(rr)); runs.append(np.stack([np.full(k.sum(), i), t[k], rr[r0[k]], rr[r1[k] - 1]], 1).astype(np.float32))
runs = np.concatenate(runs); np.savez(a[3], ev=ev, runs=runs); print(f"empty {ev.mean():.0%} of the edges; {len(runs)} runs of {MINW} voxels or more, width p50 95 {np.percentile(runs[:, 3] - runs[:, 2] + 1, [50, 95])}")
