"""ftrace.py AFVOUT Z0 Y0 X0 D H W UMB OUTDIR [FAMILY h|v] [VOLWARP] [PHASE.npy PZ0]: long fibre tracing on mega afv's output.
1. Centre-ridge streamlines at full resolution: seeds at local maxima of the centre head inside the family's mask (prob >= 0.5),
   strongest first, in batches; each step 1 voxel along the predicted axis, then snapped to the best centre value among 9 points in
   the plane across the axis (radius 1); stops where the family's probability < 0.3, on a turn sharper than 35 deg or in a voxel
   another trace already holds (tubes of radius 1.5). Traces shorter than 8 voxels are dropped.
2. Fragment linking: the graph's nodes are trace ends; an edge joins two ends of different fragments when the gap is <= 16 voxels,
   each end's outward tangent points to the other within 30 deg (and the two tangents agree), and, with PHASE given, the winding
   phase differs by < 0.25 turn mod 1 (the same sheet); greedy matching by cost (gap + 20 (1 - cos)) links them into chains.
Writes OUTDIR/chains.npz (pts float32 [N][3] z y x box voxels, off [C + 1]), fibres.txt (lengths, turns per chain) and a png: the
chains coloured over the box's CT max projection is left to ftview.py."""
import sys, os, subprocess, numpy as np
from scipy.ndimage import map_coordinates, maximum_filter
a = sys.argv
out_afv = a[1]; Z0, Y0, X0, D, H, W = map(int, a[2:8]); U = np.loadtxt(a[8]); out = a[9]
fam = a[10] if len(a) > 10 else "h"; VW = a[11] if len(a) > 11 else "nwc/build/examples/volwarp"
PH = (np.load(a[12], mmap_mode="r"), int(a[13])) if len(a) > 13 else None
os.makedirs(out, exist_ok=True)
def dump(nm):
    f = f"{out}/_{nm}.u8"
    subprocess.run([VW, "dump", f"{out_afv}/{nm}", str(Z0), str(Y0), str(X0), str(D), str(H), str(W), f], check=True)
    v = np.fromfile(f, np.uint8).reshape(D, H, W); os.remove(f); return v
pr = dump(fam); c = dump("c")
dd = np.stack([dump(n) for n in ("dz", "dy", "dx")], 0)
shp = np.array([D, H, W], np.float32)
def axis(p):
    v = np.stack([map_coordinates(dd[k], p.T, order=1, mode="nearest") for k in range(3)], 1).astype(np.float32) - 128
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
def smp(arr, p): return map_coordinates(arr, p.T, order=1, mode="nearest")
# seeds
mask = (pr >= 128) & (c >= 100)
loc = mask & (maximum_filter(c, 3) == c)
S = np.argwhere(loc).astype(np.float32)
S = S[np.argsort(-c[loc])]
print(f"seeds {len(S)}", flush=True)
occ = np.zeros((D, H, W), bool)
traces = []
NS = 600
def perp_basis(v):
    t = np.where(np.abs(v[:, :1]) < 0.9, np.array([[1, 0, 0]], np.float32), np.array([[0, 1, 0]], np.float32))
    e1 = np.cross(v, t); e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-6); e2 = np.cross(v, e1)
    return e1, e2
OFFS = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
def grow(P0, sgn):
    p = P0.copy(); v = axis(p) * sgn; alive = np.ones(len(p), bool); path = [p.copy()]
    for t in range(NS):
        q = p + v
        e1, e2 = perp_basis(v)
        cand = np.stack([q + i * e1 + j * e2 for i, j in OFFS], 1)   # [n][9][3]
        cf = cand.reshape(-1, 3)
        cf = np.clip(cf, 0, shp - 1)
        cv = smp(c, cf).reshape(len(p), 9)
        best = cand[np.arange(len(p)), np.argmax(cv, 1)]
        inb = np.all(best >= 0, 1) & np.all(best <= shp - 1, 1)
        ok = alive & inb
        if ok.any():
            pv = np.zeros(len(p)); pv[ok] = smp(pr, best[ok])
            ok &= pv >= 77
            bi = np.round(np.clip(best, 0, shp - 1)).astype(int)
            ok &= ~occ[bi[:, 0], bi[:, 1], bi[:, 2]] | (t < 2)
        nv = axis(np.clip(best, 0, shp - 1)); fl = np.sum(nv * v, 1) < 0; nv[fl] *= -1
        ok &= np.sum(nv * v, 1) > np.cos(np.radians(35))
        p = np.where(ok[:, None], best, p); v = np.where(ok[:, None], nv, v); alive = ok
        path.append(np.where(ok[:, None], best, np.nan))
        if not alive.any(): break
    return np.stack(path, 1)   # [n][T][3]
def mark(pts):
    for o in np.argwhere(np.ones((3, 3, 3), bool)) - 1:
        q = np.round(pts + o).astype(int); q = q[np.all((q >= 0) & (q < shp.astype(int)), 1)]
        occ[q[:, 0], q[:, 1], q[:, 2]] = True
B = 4000
for b0 in range(0, len(S), B):
    sb = S[b0:b0 + B]
    si = sb.astype(int); sb = sb[~occ[si[:, 0], si[:, 1], si[:, 2]]]
    if not len(sb): continue
    fw = grow(sb, 1); bw = grow(sb, -1)
    for i in range(len(sb)):
        f = fw[i][np.isfinite(fw[i, :, 0])]; g = bw[i][np.isfinite(bw[i, :, 0])]
        pts = np.concatenate([g[::-1], f[1:]], 0)
        if len(pts) < 8: continue
        traces.append(pts.astype(np.float32)); mark(pts)
    print(f"batch {b0 // B}: traces {len(traces)}", flush=True)
L = np.array([np.linalg.norm(np.diff(t, axis=0), axis=1).sum() for t in traces])
# linking
def phase_at(p):
    if PH is None: return np.zeros(len(p))
    P, pz0 = PH
    q = np.round((p + np.array([Z0, Y0, X0])) / 2).astype(int); q[:, 0] -= pz0
    q = np.clip(q, 0, np.array(P.shape) - 1)
    v = P[q[:, 0], q[:, 1], q[:, 2]].astype(np.float32) / 128; v[P[q[:, 0], q[:, 1], q[:, 2]] == -32768] = np.nan
    return v
ends = []   # (trace, which end, pos, outward tangent)
for k, t in enumerate(traces):
    n = min(5, len(t) - 1)
    ends.append((k, 0, t[0], (t[0] - t[n]) / max(np.linalg.norm(t[0] - t[n]), 1e-6)))
    ends.append((k, 1, t[-1], (t[-1] - t[-1 - n]) / max(np.linalg.norm(t[-1] - t[-1 - n]), 1e-6)))
EP = np.array([e[2] for e in ends]); ET = np.array([e[3] for e in ends]); EK = np.array([e[0] for e in ends])
EPH = phase_at(EP)
from scipy.spatial import cKDTree
tr = cKDTree(EP); pairs = tr.query_pairs(16.0, output_type="ndarray")
cands = []
for i, j in pairs:
    if EK[i] == EK[j]: continue
    g = EP[j] - EP[i]; dist = np.linalg.norm(g)
    if dist < 1e-6: cs1 = cs2 = 1.0
    else:
        u = g / dist; cs1 = np.dot(ET[i], u); cs2 = np.dot(ET[j], -u)
    agree = -np.dot(ET[i], ET[j])
    if cs1 < np.cos(np.radians(30)) or cs2 < np.cos(np.radians(30)) or agree < np.cos(np.radians(30)): continue
    if PH is not None:
        dp = EPH[j] - EPH[i]
        if not np.isfinite(dp) or abs(dp - np.round(dp)) > 0.25: continue
    cands.append((dist + 20 * (1 - min(cs1, cs2)), i, j))
cands.sort()
used = np.zeros(len(ends), bool); link = {}
for cost, i, j in cands:
    if used[i] or used[j]: continue
    used[i] = used[j] = True; link[i] = j; link[j] = i
# chains: walk from fragments' free ends
seen = np.zeros(len(traces), bool); chains = []
comp = []
def walk(k, from_end):
    pts = []; comp.append([])
    while True:
        seen[k] = True; comp[-1].append(k)
        t = traces[k] if from_end == 0 else traces[k][::-1]
        pts.append(t)
        exit_end = 2 * k + (1 - from_end)
        if exit_end not in link: break
        nxt = link[exit_end]; k2 = EK[nxt]
        if seen[k2]: break
        k, from_end = k2, ends[nxt][1]
    return np.concatenate(pts, 0)
for k in range(len(traces)):
    if seen[k]: continue
    if 2 * k in link and 2 * k + 1 in link: continue   # interior: reached from a free end
    s_end = 0 if 2 * k not in link else 1
    chains.append(walk(k, s_end))
for k in range(len(traces)):   # cycles left
    if not seen[k]: chains.append(walk(k, 0))
CL = np.array([np.linalg.norm(np.diff(t, axis=0), axis=1).sum() for t in chains])
def turns(t):
    z = t[:, 0] + Z0; uy = np.interp(z, U[:, 0], U[:, 1]); ux = np.interp(z, U[:, 0], U[:, 2])
    th = np.arctan2(t[:, 1] + Y0 - uy, t[:, 2] + X0 - ux)
    return np.sum(np.diff(np.unwrap(th))) / (2 * np.pi)
TU = np.array([turns(t) for t in chains])
SPAN = np.full(len(chains), np.nan); NJ = np.zeros(len(chains), int)
if PH is not None:   # fibre vs phase: along an H fibre the spiral coordinate S = phase + hand theta'/2pi must follow hand dtheta/2pi (a V fibre: S constant)
    HAND = float(os.environ.get("HAND", "1")); CUT = np.radians(float(os.environ.get("CUTDEG", "0")))   # (spiralmap's spiral.txt)
    for k, t in enumerate(chains):
        t = t[::4] if len(t) > 8 else t
        z = t[:, 0] + Z0; uy = np.interp(z, U[:, 0], U[:, 1]); ux = np.interp(z, U[:, 0], U[:, 2])
        th = np.arctan2(t[:, 1] + Y0 - uy, t[:, 2] + X0 - ux)
        ph = phase_at(t); S = ph + HAND * np.mod(th - CUT, 2 * np.pi) / (2 * np.pi)
        r = S - (HAND * np.unwrap(th) / (2 * np.pi) if fam == "h" else 0)
        r = r[np.isfinite(r)]
        if len(r) < 2: continue
        SPAN[k] = r.max() - r.min(); NJ[k] = (np.abs(np.diff(r)) > 0.5).sum()
off = np.cumsum([0] + [len(t) for t in chains])
np.savez_compressed(f"{out}/chains.npz", pts=np.concatenate(chains).astype(np.float32), off=off, frag=np.cumsum([0] + [len(t) for t in traces]),
                    fpts=np.concatenate(traces).astype(np.float32), cfr=np.concatenate([np.array(c) for c in comp]), coff=np.cumsum([0] + [len(c) for c in comp]))
um = 9.6
def q(x, p): return np.percentile(x, p) if len(x) else 0
s = (f"family {fam}: {len(traces)} fragments (length p50 {q(L, 50):.0f} vox, p90 {q(L, 90):.0f}, max {L.max() if len(L) else 0:.0f}); links {len(link) // 2} "
     f"(of {len(cands)} candidates) -> {len(chains)} chains\n"
     f"chain length vox p50 {q(CL, 50):.0f} p90 {q(CL, 90):.0f} p99 {q(CL, 99):.0f} max {CL.max():.0f} (max {CL.max() * um / 1000:.1f} mm at {um} um)\n"
     f"total traced {CL.sum() * um / 1e6:.2f} m; |turns| per chain: p50 {q(np.abs(TU), 50):.2f} p90 {q(np.abs(TU), 90):.2f} max {np.abs(TU).max():.2f}; "
     f"chains over 1/4 turn {(np.abs(TU) > 0.25).sum()}, over 1/2 {(np.abs(TU) > 0.5).sum()}, over 1 {(np.abs(TU) > 1).sum()}\n")
if PH is not None:
    m = np.isfinite(SPAN); wgt = CL[m]
    s += (f"fibre vs phase ({m.sum()} chains): S span p50 {np.median(SPAN[m]):.2f} p90 {np.percentile(SPAN[m], 90):.2f} turns; length-weighted "
          f"within 0.25 turn {wgt[SPAN[m] < 0.25].sum() / wgt.sum():.1%}; chains with a >0.5-turn phase jump {(NJ[m] > 0).mean():.1%}\n")
    np.savez_compressed(f"{out}/chainstats.npz", L=CL, turns=TU, span=SPAN, njump=NJ)
open(f"{out}/fibres.txt", "w").write(s); print(s)
