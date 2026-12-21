"""ridgegroup.py IN/sheets.npz OUTDIR: CT-led ridge sheets without percolation. The 2-D ridge curves of every slice (theta links of
ridgesheets.py NOZ=1) are merged through their mutual-nearest z links, strongest curve pairs first (Kruskal), and a merge is vetoed when
the two groups would occupy the same (slice, unwrapped angle) column: one sheet crosses each ray once per turn, so an overlap in the
unwrapped domain means two different sheets (a contact or a hop). No phase is used. Writes OUTDIR/sheets.npz (same layout, comp = group
id for groups >= GMIN points, succ_z = the z links inside a group) for ridgesheets.py's scoring / rows."""
import sys, os, numpy as np, time
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
Z = dict(np.load(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
GMIN = int(os.environ.get("GMIN", "2000")); CMIN = int(os.environ.get("CMIN", "8")); EMIN = int(os.environ.get("EMIN", "3"))
t0 = time.time()
def say(s): print(f"{s} ({time.time() - t0:.0f} s)", flush=True)
TI, ZI, succ_t, zl = Z["t"].astype(np.int64), Z["zi"].astype(np.int64), Z["succ_t"], Z["zlink"]; NTR = int(Z["ntr"]); n = len(TI)
idx = np.arange(n)
SMAX = float(os.environ.get("SMAX", "0"))   # > 0: slope veto (deg): cut theta links where the curve runs steeper than SMAX against the circle
if SMAX > 0:
    RR = Z["r"].astype(np.float64); pred = np.full(n, -1); ok_ = succ_t >= 0; pred[succ_t[ok_]] = idx[ok_]
    def hop(a, k):
        p = idx.copy(); okp = np.ones(n, bool)
        for _ in range(k): nx = a[np.maximum(p, 0)]; okp &= (p >= 0) & (nx >= 0); p = np.where(okp, nx, -1)
        return np.where(okp, p, idx), okp
    fwd, of = hop(succ_t, 4); bwd, ob = hop(pred, 4)
    steps = 4 * of + 4 * ob; arc = RR * 2 * np.pi / NTR
    slope = np.where(steps > 0, (RR[fwd] - RR[bwd]) / np.maximum(steps * arc, 1e-6), 0)
    steep = np.abs(slope) > np.tan(np.radians(SMAX))
    cut = ok_ & (steep | steep[np.maximum(succ_t, 0)])
    succ_t = np.where(cut, -1, succ_t); Z["succ_t"] = succ_t
    print(f"slope veto {SMAX} deg: {steep.mean():.1%} of ridge points steep, {cut.sum()} theta links cut", flush=True)
FUSE = float(os.environ.get("FUSE", "0"))   # > 0: Y-junctions (a curve end next to another curve's ridge within FUSE vox) cut that curve there
if FUSE > 0:
    RR = Z["r"].astype(np.float64); pred = np.full(n, -1); ok_ = succ_t >= 0; pred[succ_t[ok_]] = idx[ok_]
    key = ZI.astype(np.float64) * NTR * 4096 + TI * 4096 + RR; o_ = np.argsort(key); ks = key[o_]
    ends = np.nonzero((succ_t < 0) | (pred < 0))[0]; fused = np.zeros(n, bool)
    for dt_ in (1, -1):   # the column beyond the end (the side with no link)
        e = ends[(succ_t[ends] < 0) if dt_ == 1 else (pred[ends] < 0)]
        q = ZI[e].astype(np.float64) * NTR * 4096 + ((TI[e] + dt_) % NTR) * 4096 + RR[e]; i = np.searchsorted(ks, q)
        for j in (i - 1, i):
            jj = o_[np.clip(j, 0, n - 1)]; okc = (j >= 0) & (j < n) & (ZI[jj] == ZI[e]) & (TI[jj] == (TI[e] + dt_) % NTR) & (np.abs(RR[jj] - RR[e]) <= FUSE)
            fused[jj[okc]] = True
    cut = (succ_t >= 0) & (fused | fused[np.maximum(succ_t, 0)])
    succ_t = np.where(cut, -1, succ_t); Z["succ_t"] = succ_t; Z["fused"] = fused
    print(f"fusion cuts (FUSE {FUSE} vox): {fused.sum()} Y-junction ridges, {cut.sum()} theta links cut", flush=True)
m = succ_t >= 0
nc, cl = connected_components(sp.coo_matrix((np.ones(m.sum()), (idx[m], succ_t[m])), shape=(n, n)), directed=False); cl = cl.astype(np.int64)
csz = np.bincount(cl, minlength=nc)
tmin = np.full(nc, NTR); np.minimum.at(tmin, cl, TI); tmax = np.zeros(nc, np.int64); np.maximum.at(tmax, cl, TI)
cross = (tmax - tmin) > NTR // 2
tu = TI + np.where(cross[cl] & (TI < NTR // 2), NTR, 0)
say(f"2-D curves: {nc}, {(csz >= CMIN).sum()} with >= {CMIN} points ({csz[cl] .__ge__(CMIN).mean():.1%} of points); {cross.sum()} cross the cut")
# z edges between curves, with the unwrap offset (in turns) that makes the linked points share a column
p = idx[(zl >= 0) & ~(Z['fused'] if 'fused' in Z else np.zeros(n, bool))]; q = zl[p]; a_, b_ = cl[p], cl[q]; ok = (csz[a_] >= CMIN) & (csz[b_] >= CMIN) & (a_ != b_)
p, q, a_, b_ = p[ok], q[ok], a_[ok], b_[ok]; o = np.round((tu[p] - tu[q]) / NTR).astype(np.int64)
key = (a_ * nc + b_) * 8 + (o + 4)
u, cnt = np.unique(key, return_counts=True); sel = cnt >= EMIN; u, cnt = u[sel], cnt[sel]
ea, eb, eo = (u // 8) // nc, (u // 8) % nc, u % 8 - 4
order = np.argsort(-cnt); ea, eb, eo, cnt = ea[order], eb[order], eo[order], cnt[order]
say(f"curve z edges: {len(ea)} (>= {EMIN} links)")
# per curve: its points' column keys (slice, unwrapped angle)
srt = np.argsort(cl, kind="stable"); starts = np.r_[0, np.cumsum(csz)]
W = 1 << 22   # unwrapped angle range: tu + NTR * offset, offset within +-1000 turns
def ckeys(c, off): s = srt[starts[c]:starts[c + 1]]; return ZI[s] * W + (tu[s] + NTR * off + W // 2)
root = np.arange(nc); off = np.zeros(nc, np.int64); members = {}; occ = {}
def grp(c):
    if root[c] == c and c not in members: members[c] = [c]; occ[c] = set(ckeys(c, 0).tolist())
    return root[c]
merged = vetoed = 0
for a, b, oo in zip(ea.tolist(), eb.tolist(), eo.tolist()):
    ra, rb = grp(a), grp(b)
    if ra == rb: continue
    # frame shift for b's group: key_p(a frame) == key_q(b frame) -> shift = oo + off[a] - off[b] (turns)
    s = oo + off[a] - off[b]
    if len(occ[ra]) < len(occ[rb]): ra, rb, s = rb, ra, -s
    sh = s * NTR
    moved = {k + sh for k in occ[rb]}
    if not occ[ra].isdisjoint(moved): vetoed += 1; continue
    occ[ra] |= moved; del occ[rb]
    for c in members[rb]: root[c] = ra; off[c] += s
    members[ra].extend(members.pop(rb)); merged += 1
say(f"merges {merged}, vetoed {vetoed} (overlap in the unwrapped domain)")
gid = root[cl]; gsz = np.bincount(gid, minlength=nc)
big = np.nonzero(gsz >= GMIN)[0]; big = big[np.argsort(-gsz[big])]; rl = np.full(nc, -1); rl[big] = np.arange(len(big)); comp = rl[gid]
turns = np.zeros(len(big))
tuo = tu + NTR * off[cl]
for i, g in enumerate(big[:2000]):
    mm = gid == g if i < 50 else None
    if mm is not None: turns[i] = (tuo[mm].max() - tuo[mm].min()) / NTR
say(f"groups >= {GMIN} points: {len(big)}, holding {(comp >= 0).mean():.1%} of ridge points; largest {gsz[big[:8]].tolist()}; "
    f"angular span of the 10 largest (turns) {np.round(turns[:10], 2).tolist()}")
Z["tug"] = tuo.astype(np.int64); Z["comp"] = comp; Z["succ_z"] = np.where((zl >= 0) & (gid == gid[np.maximum(zl, 0)]) & (comp >= 0), zl, -1)
np.savez_compressed(f"{out}/sheets.npz", **Z)
