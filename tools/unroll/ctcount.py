"""ctcount.py CT_LEVEL_DIR UMB NORMALS.npz OUT.npz: neighbouring sheets along the rays of phisolve's grid, from the CT alone, for its CNT= rows (one turn apart).
The CT on the grid (rho every voxel) is averaged along the sheets: every point follows ctnormals' directions over +-KT (16) theta' steps and +-KZ (5) z steps.
Ridges of that profile (sigma 1, prominence PROM, 15) are sheets; two neighbours DMIN..DMAX (7..45) vox apart make a row if the profile between
them falls under GAP (0.7) of the lower ridge. w: how deep the gap is, 0..1. Also prints the count in the windows of WIN (lines z theta rho0) with EYE's ends.
VOLWARP = the volwarp binary; grid as ctnormals' defaults; Z0CT, Z1CT the slices that exist."""
import sys, os, subprocess, tempfile, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates, gaussian_filter1d
from scipy.signal import find_peaks
a = sys.argv; CT, U, N, OUT = a[1], np.loadtxt(a[2]), np.load(a[3]), a[4]; E = os.environ.get; KT, KZ, PROM, DMIN, DMAX, GAP = int(E("KT", "16")), int(E("KZ", "5")), float(E("PROM", "15")), float(E("DMIN", "7")), float(E("DMAX", "45")), float(E("GAP", "0.7"))
DT, DZ_ = N["dt"], N["dz"]; NZ, NT, NR = DT.shape; ZA, DZ, DR = 3072, 8, 3.; r = np.arange(0, (NR - 1) * DR, 1., np.float32); zs = ZA + DZ * np.arange(NZ); th = np.arange(NT) * 2 * np.pi / NT; um = np.stack([np.interp(zs, U[:, 0], U[:, k]) for k in (1, 2)], 1)
lo = np.maximum(np.floor(um.min(0) - r[-1] - 4).astype(int), 0); n = np.ceil(um.max(0) + r[-1] + 4).astype(int) - lo; P = np.zeros((NZ, NT, len(r)), np.float32)
with tempfile.TemporaryDirectory(dir=os.path.dirname(OUT) or ".") as td:
    for i, z in enumerate(zs):
        subprocess.run([os.environ["VOLWARP"], "dump", CT, str(z), *map(str, lo), "1", *map(str, n), f"{td}/s"], check=True, capture_output=True); A = np.fromfile(f"{td}/s", np.uint8).reshape(n).astype(np.float32)
        P[i] = map_coordinates(A, [um[i, 0] - lo[0] + np.sin(th)[:, None] * r, um[i, 1] - lo[1] + np.cos(th)[:, None] * r], order=1)
def take(V, q, s):   # V [NT][m] at rho q, m's step s, per row
    x = np.clip(q / s, 0, V.shape[1] - 1.001); i = x.astype(np.int32); f = x - i; return np.take_along_axis(V, i, 1) * (1 - f) + np.take_along_axis(V, i + 1, 1) * f
def pool(i0):
    s, c = np.zeros((NT, len(r)), np.float32), 0
    for sg in (1, -1):
        q = np.broadcast_to(r, (NT, len(r))).copy()
        for k in range(KT + 1):
            if k: q = q + sg * take(np.roll(DT[i0], -(k - 1) if sg > 0 else k, 0), q, DR)
            if (k == 0 and sg < 0) or k % 2: continue
            for sz in (1, -1):
                p = q
                for j in range(KZ + 1):
                    if j:
                        if not 0 <= i0 + sz * j < NZ: break
                        p = p + sz * take(np.roll(DZ_[i0 + j - 1 if sz > 0 else i0 - j], -sg * k, 0), p, DR)
                    elif sz < 0: continue
                    s += take(np.roll(P[i0 + sz * j], -sg * k, 0), p, 1.); c += 1
    return gaussian_filter1d(s / c, 1., axis=1)
with ThreadPoolExecutor(int(E("NP", "8"))) as ex: Q = np.stack(list(ex.map(pool, range(NZ))))
R = []
for i in range(NZ):
    for t in range(NT):
        c = Q[i, t]; k = find_peaks(c, prominence=PROM)[0]
        for u, v in zip(k, k[1:]):
            g = c[u:v].min() / min(c[u], c[v])
            if DMIN <= v - u <= DMAX and g < GAP: R.append((i, t, u, v, min(1, (1 - g) / .7)))
R = np.array(R, np.float32); np.savez(OUT, rows=R); d = R[:, 3] - R[:, 2]; print(f"{len(R)} neighbour pairs on {NZ * NT} rays, {len(R) / NZ / NT:.1f} a ray; gap p10/50/90 {np.percentile(d, [10, 50, 90])}; weight p50 {np.median(R[:, 4]):.2f}")
if E("WIN"):
    EYE = [(119, 200, 5), (18, 200, 8), (3, 215, 8), (57, 195, 6), (75, 211, 6), (50, 213, 6)]
    for l, (p, q, e) in zip(open(E("WIN")), EYE):
        z, t, r0 = map(float, l.split()[:3]); i = int(round((z - ZA) / DZ)); o = []; f = []
        for dt_ in (-2, -1, 0, 1, 2):
            c = Q[i, (int(round(t / 2 / np.pi * NT)) + dt_) % NT]; k = find_peaks(c, prominence=PROM)[0]; k = k[(k > r0 + p - 4) & (k <= r0 + q + 4)]; o.append(len(k) - 1); f.append(sum(DMIN <= v - u <= DMAX and c[u:v].min() < GAP * min(c[u], c[v]) for u, v in zip(k, k[1:])))
        print(f"eye {e}: ridges {np.median(o):.0f} ({min(o)}-{max(o)}), of the gaps {np.median(f):.0f} make rows")
