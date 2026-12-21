"""page.py WORK UMB CT_FINE OUT S0 TURNS Z0 Z1 [TH0]: a flat 3-D page out of a solve (WORK/S.npy, grid.txt): the sheet that has S = S0 at theta' = TH0 (deg, 0), followed over
TURNS turns towards growing theta', scan-level z Z0..Z1. The solve gives the sheet to a few voxels; it is then moved along its normal, by at most a third of the local wrap spacing, onto the
inner face (empty -> papyrus, going outwards) by dynamic programming along theta', each z held to the one before (SNAP=0: not at all).
Writes OUT/src.f32 + map.txt for `volwarp map` (fine voxels, SC per scan-level voxel; nodes every 4): z = layers from the inside outwards (NL 33, the face at layer FACE 12), y = height
(z ascending), x = arc length along the sheet (theta' ascending): what one sees from inside the scroll if the volume's x y z are right-handed. OUT/geom.npz: per node of the page the source
point, the turn, the wrap spacing on both sides and the move made; OUT/page.txt: the inputs."""
import sys, os, subprocess, hashlib, numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter, gaussian_filter1d, uniform_filter1d, median_filter
from concurrent.futures import ThreadPoolExecutor
a = sys.argv; W, U, CT, OUT = a[1], np.loadtxt(a[2]), a[3], a[4]; S0, TN = float(a[5]), float(a[6]); Z0, Z1 = int(a[7]), int(a[8]); T0 = np.radians(float(a[9]) if len(a) > 9 else 0); SC = int(os.environ.get("SC", "2")); NL, FACE = int(os.environ.get("NL", "33")), int(os.environ.get("FACE", "12")); os.makedirs(OUT, exist_ok=True)
S = np.load(f"{W}/S.npy", mmap_mode="r"); g = open(f"{W}/grid.txt").read().split(); ZA, DZ, NT, DR, h = int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11]); NR = S.shape[2]; rho = np.arange(NR) * DR
i0, i1 = (Z0 - ZA) // DZ, -(-(Z1 - ZA) // DZ); V = np.asarray(S[i0:i1 + 1]); zn = ZA + np.arange(i0, i1 + 1) * DZ; NZ = len(zn); nt = int(TN * NT) + 1; j = int(round(T0 / (2 * np.pi) * NT)) + np.arange(nt); tt = j * 2 * np.pi / NT; want = S0 + h * (tt - tt[0]) / (2 * np.pi)
def rad(dS):
    R = np.empty((NZ, nt))
    for iz in range(NZ):
        M = np.maximum.accumulate(V[iz], axis=1) + np.arange(NR) * 1e-6
        for t in range(nt): R[iz, t] = np.interp(want[t] + dS, M[j[t] % NT], rho, left=np.nan, right=np.nan)
    return R
R = rad(0); up, dn = rad(1) - R, R - rad(-1); sp = np.fmin(up, dn); print(f"rho {np.nanmin(R):.0f}..{np.nanmax(R):.0f}, wrap spacing p10 50 90 {np.nanpercentile(sp, [10, 50, 90]).round(1)}, off the solve {np.isnan(R).mean():.1%}")
R = np.where(np.isfinite(R), R, np.nanmedian(R)); R = gaussian_filter(R, (.7, 1.5)); uy, ux = (np.interp(zn, U[:, 0], U[:, k])[:, None] for k in (1, 2)); sn, cs = np.sin(tt), np.cos(tt)
def pos(R): return np.stack([np.broadcast_to(zn[:, None], R.shape), uy + R * sn, ux + R * cs], -1).astype(np.float64)
P = pos(R); Ps = pos(gaussian_filter(R, (1.5, 6))); du, dv = np.gradient(Ps, axis=1), np.gradient(Ps, axis=0); n = np.cross(du, dv); n /= np.linalg.norm(n, axis=-1, keepdims=True); o = np.stack([np.zeros_like(R), np.broadcast_to(sn, R.shape), np.broadcast_to(cs, R.shape)], -1); n *= np.sign((n * o).sum(-1, keepdims=True))   # outwards
shp = tuple(int(x) for x in open(f"{CT}/.zarray").read().split('"shape"')[1].split("]")[0].split("[")[1].split(",")); cache = {}
def chunk(c):
    f = f"{CT}/{c[0]}/{c[1]}/{c[2]}"; return np.memmap(f, np.uint8, "r", shape=(128, 128, 128)) if os.path.exists(f) else None
def need(Q): return {tuple(x) for x in np.unique((np.concatenate([Q.reshape(-1, 3) + d for d in (-1, 2)]) // 128).astype(int), axis=0)}
def samp(Q):   # nearest-corner trilinear over raw 128^3 chunks
    q = Q.reshape(-1, 3); f = np.floor(q).astype(int); w = q - f; out = np.zeros(len(q), np.float32)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                p = f + [dz, dy, dx]; c = p >> 7; key = (c[:, 0] << 20) | (c[:, 1] << 10) | c[:, 2]; od = np.argsort(key, kind="stable"); ks, st = np.unique(key[od], return_index=True); v = np.zeros(len(q), np.float32)
                for k, s, e in zip(ks, st, np.r_[st[1:], len(od)]):
                    k = int(k); ch = chunk((k >> 20, (k >> 10) & 1023, k & 1023))
                    if ch is not None: ii = od[s:e]; pp = p[ii] & 127; v[ii] = ch[pp[:, 0], pp[:, 1], pp[:, 2]]
                out += v * np.abs(1 - dz - w[:, 0]) * np.abs(1 - dy - w[:, 1]) * np.abs(1 - dx - w[:, 2])
    return out.reshape(Q.shape[:-1])
off = np.arange(-10, 10.01, .5); url = os.environ.get("URL")
if url:   # fetch what the page needs (raw chunks, nothing kept but the bytes)
    cs_ = need((P + n * -16) * SC) | need((P + n * 16) * SC) | need(P * SC); cs_ = [c for c in cs_ if not os.path.exists(f"{CT}/{c[0]}/{c[1]}/{c[2]}") and all(0 <= c[k] <= (shp[k] - 1) // 128 for k in range(3))]; print(f"chunks to fetch: {len(cs_)} ({len(cs_) * 2.1 / 1e3:.1f} GB)", flush=True)
    if os.environ.get("DRY"): sys.exit()
    def get(c):
        f = f"{CT}/{c[0]}/{c[1]}/{c[2]}"; os.makedirs(os.path.dirname(f), exist_ok=True); r = subprocess.run(["curl", "-s", "--retry", "5", "-m", "300", "-o", f + ".part", "-w", "%{http_code}", f"{url}/{c[0]}/{c[1]}/{c[2]}"], capture_output=True, text=True)
        if r.stdout == "200": os.replace(f + ".part", f); return 1
        if os.path.exists(f + ".part"): os.remove(f + ".part")
        return 0 if r.stdout == "404" else -1
    with ThreadPoolExecutor(12) as e: r = list(e.map(get, cs_)); print(f"fetched {r.count(1)}, not on the server {r.count(0)}, failed {r.count(-1)}", flush=True); assert r.count(-1) == 0
mv = np.zeros(R.shape)
if os.environ.get("SNAP", "1") == "1":
    with ThreadPoolExecutor(8) as e: pr = np.stack(list(e.map(lambda iz: samp((P[iz][:, None] + n[iz][:, None] * off[None, :, None]) * SC), range(NZ))))
    pr = gaussian_filter1d(uniform_filter1d(pr, 3, axis=0), 1.5, axis=1); c = np.concatenate([np.zeros(pr.shape[:2] + (1,)), np.cumsum(pr, 2)], 2); K = len(off); io = np.arange(K); hi, lo = np.minimum(io + 7, K), np.maximum(io - 5, 0)   # papyrus over 3.5 voxels outside, empty over 2.5 inside
    E = ((c[:, :, hi] - c[:, :, io]) / np.maximum(hi - io, 1) - (c[:, :, io] - c[:, :, lo]) / np.maximum(io - lo, 1)) / 100; E[:, :, 0] = 0
    lim = np.clip(np.nan_to_num(sp, nan=12) / 3, 2, 9); E -= .15 * (off / lim[..., None]) ** 2 + 10 * (abs(off) > lim[..., None]); prev = None; ST = np.zeros((NZ, nt), int)
    for iz in range(NZ):
        e = E[iz] - (0 if prev is None else .02 * np.minimum(np.abs(io[None] - prev[:, None]), 8)); C, B = e[0].copy(), np.zeros((nt, K), np.int8); d = np.array([-2, -1, 0, 1, 2]); pen = np.array([.12, .04, 0, .04, .12])
        for t in range(1, nt):
            q = np.stack([np.where((io + k >= 0) & (io + k < K), C[np.clip(io + k, 0, K - 1)], -1e9) - p for k, p in zip(d, pen)]); b = q.argmax(0); B[t] = d[b]; C = q[b, io] + e[t]
        s = int(C.argmax())
        for t in range(nt - 1, -1, -1): ST[iz, t] = s; s = s + B[t, s] if t else s
        prev = ST[iz]
    mv = gaussian_filter(median_filter(off[ST], (3, 5)), (.7, 1.5)); print(f"moved onto the face: |move| p50 90 {np.percentile(abs(mv), [50, 90]).round(2)} vox; jumps of over 3 vox between z nodes {(abs(np.diff(mv, axis=0)) > 3).mean():.2%}")
P = P + n * mv[..., None]; Ps = np.stack([gaussian_filter(P[..., k], (1, 3)) for k in range(3)], -1); du, dv = np.gradient(Ps, axis=1), np.gradient(Ps, axis=0); m = np.cross(du, dv); m /= np.linalg.norm(m, axis=-1, keepdims=True); m *= np.sign((m * n).sum(-1, keepdims=True))
st = np.linalg.norm(np.diff(Ps, axis=1), axis=-1); us = np.r_[0, np.cumsum(np.median(st, 0))]   # one arc length per column (the median over z)
w = int(us[-1] * SC) + 1; H = int((zn[-1] - zn[0]) * SC) + 1; un, vn, ln = np.arange(0, w, 4) / SC, np.arange(0, H, 4) / SC, (np.arange(0, NL, 4) - FACE) / SC; jt = np.interp(un, us, np.arange(nt)); iv = vn / DZ; J, I = np.meshgrid(jt, iv); co = [I.ravel(), J.ravel()]
f2 = lambda A: map_coordinates(A, co, order=1, mode="nearest").reshape(I.shape); PP = np.stack([f2(P[..., k]) for k in range(3)], -1); MM = np.stack([f2(m[..., k]) for k in range(3)], -1); MM /= np.linalg.norm(MM, axis=-1, keepdims=True)
src = np.empty((len(ln),) + I.shape + (4,), np.float32)
for k, l in enumerate(ln): q = (PP + MM * l) * SC; src[k, ..., 0], src[k, ..., 1], src[k, ..., 2] = q[..., 2], q[..., 1], q[..., 0]; src[k, ..., 3] = 1
src.tofile(f"{OUT}/src.f32"); open(f"{OUT}/map.txt", "w").write(f"{len(ln)} {len(vn)} {len(un)} 4\n"); str_ = np.median(st / np.maximum(np.median(st, 0), 1e-6)); np.savez(f"{OUT}/geom.npz", pos=PP.astype(np.float32), turn=((tt - tt[0]) / (2 * np.pi))[np.clip(np.round(jt).astype(int), 0, nt - 1)], out=f2(np.nan_to_num(up)).astype(np.float32), inn=f2(np.nan_to_num(dn)).astype(np.float32), move=f2(mv).astype(np.float32), stretch=f2(st[:, np.minimum(np.arange(nt), nt - 2)] / np.median(st, 0)[np.minimum(np.arange(nt), nt - 2)]).astype(np.float32))
sha = hashlib.sha256(open(f"{W}/S.npy", "rb").read(1 << 26)).hexdigest()[:16]; open(f"{OUT}/page.txt", "w").write(f"page {w} x {H} px, {NL} layers, {SC} px per scan-level voxel\nCT {os.environ.get('CTNAME', CT)}\nsolve {W}/S.npy (sha256 of its first 64 MiB {sha}), S0 {S0}, turns {TN}, z {zn[0]}..{zn[-1]}, theta' from {np.degrees(tt[0]):.1f} deg, hand {h:+.0f}\ncolumns: arc length, theta' = atan2(y - uy, x - ux) ascending; rows: z ascending; layers: from the inside outwards, inner face at layer {FACE}\nas seen from inside the scroll (the inner, written face) if the volume's axes x y z are right-handed\n"); print(open(f"{OUT}/page.txt").read())
