"""phisolve.py PHASE.npy PZ0 UMB CHAINS_H CHAINS_V Z0 Y0 X0 OUTDIR [ZA ZB]: the unified spiral map, v0 (coarse, radial).
Unknown: the spiral coordinate S(z, theta', rho) on a polar grid about the umbilicus (theta' = angle from the cut, NT bins; rho
every DR voxels to RMAX; z every DZ from ZA to ZB, scan-level voxels). S = w = phase + hand theta'/2pi: every sheet an iso-S
surface up to its integer, the target radius r0 + pitch S, so S is phi. Periodic in theta' with S(2 pi) = S(0) + hand.
Terms (one sparse least-squares system, IRLS to an L1 / Huber cost):
  phase gradients: S differences along rho, theta', z = the wrapped differences of the sync's phase (InSAR-style: the sync's
    integer labels, its tile offsets and its branch cut do not enter; a residue or a tile miscount costs where L1 puts it);
  H fibres: along a traced H fibre S changes by hand dtheta/2pi (the fibre stays on its sheet), Huber (a tracer hop is cut off);
  V fibres: S constant along the fibre;
  anchor: S = the sync's S, weight 0.02 (the absolute turn count);
  no fold: radial slopes below MINSLOPE get a hinge row (det J > 0 of the radial map).
Fibre chains are split 80/20 by id: the 20% are held out and only scored. HOLD="C0 C1 .. WIDTH GUARD" (degrees) instead holds out whole
wedges of theta' (centres C, WIDTH wide, every z and rho): no fibre or ridge row touches a wedge widened by GUARD on either side
(holdlong.py scores them); the sync's phase stays in. TRAIN = the kinds of rows used in full, any of h v (fibres) s (ridge sheets), the
others left out in full (a cross test; "hvs": nothing held out); with HOLD the wedges are left out as well. Writes OUTDIR/S.npy (float32 [NZ][NT][NR]), grid.txt,
report.txt, and ph_phi.npy: the solved phase (S - hand theta'/2pi) as an int16 x128 half-res slab like PHASE.npy (first slice at
half-res z ZA/2), for phaseview / fview / spiralmap."""
import sys, os, time, numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from scipy.ndimage import map_coordinates
a = sys.argv
P = np.load(a[1], mmap_mode="r"); pz0 = int(a[2]); U = np.loadtxt(a[3]); CH, CV = a[4], a[5]
BZ, BY, BX = map(int, a[6:9]); out = a[9]; ZA = int(a[10]) if len(a) > 10 else 3072; ZB = int(a[11]) if len(a) > 11 else 3192
os.makedirs(out, exist_ok=True)
HAND = float(os.environ.get("HAND", "1")); CUT = np.radians(float(os.environ.get("CUTDEG", "0")))
NT = int(os.environ.get("NT", "1024")); DR = float(os.environ.get("DR", "3")); RMAX = float(os.environ.get("RMAX", "990")); DZ = int(os.environ.get("DZ", "8"))
WF = float(os.environ.get("WF", "3")); WA = float(os.environ.get("WA", "0.02")); MINSLOPE = 0.25 * DR / 20.7
zs = np.arange(ZA, ZB + 1, DZ); NZ = len(zs); NR = int(RMAX / DR) + 1; rho = np.arange(NR) * DR; thp = np.arange(NT) * 2 * np.pi / NT
N = NZ * NT * NR; idx = lambda iz, it, ir: (iz * NT + it) * NR + ir
log = open(f"{out}/report.txt", "w")
def say(s): print(s, flush=True); log.write(s + "\n"); log.flush()
t0 = time.time()
def umb(z): return np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2])
# the sync's phase on the grid
ph = np.full((NZ, NT, NR), np.nan, np.float32)
PHW = os.environ.get("PHW"); TW = float(os.environ.get("TW", "0.05")) if PHW else 0   # the sync's trust in its phase (uw sync --vote), a slab like PHASE:
if PHW: PW = np.load(PHW, mmap_mode="r"); tw = np.zeros((NZ, NT, NR), np.float32)      # a gradient row weighs the lower of its two ends, TW at least
for iz, z in enumerate(zs):
    uy, ux = umb(z); th = CUT + thp
    y = (uy + rho[None] * np.sin(th)[:, None]) / 2; x = (ux + rho[None] * np.cos(th)[:, None]) / 2
    k = int(round(z / 2)) - pz0
    yi, xi = np.round(y).astype(int), np.round(x).astype(int)
    ok = (yi >= 0) & (yi < P.shape[1]) & (xi >= 0) & (xi < P.shape[2])
    v = np.full(y.shape, -32768, np.int16); v[ok] = np.asarray(P[k])[yi[ok], xi[ok]]
    ph[iz] = np.where(v == -32768, np.nan, v / 128.0)
    if TW:
        v = np.zeros(y.shape, np.float32); v[ok] = np.asarray(PW[k])[yi[ok], xi[ok]] / 128.0; tw[iz] = np.clip(v, TW, 1)
if "HAND" not in os.environ:   # the winding sense from the data: the label step across the cut, read 10 deg either side
    o = NT * 10 // 360; jump = np.nanmedian(ph[:, o, NR // 5:] - ph[:, -o, NR // 5:])
    HAND = 1.0 if jump >= 0 else -1.0   # (S = phase + hand theta'/2pi single-valued: phase(0+) = phase(2pi-) + hand)
    say(f"label step across the cut (above - below) {jump:+.2f} -> hand {HAND:+.0f}")
Sb = ph + HAND * (thp / (2 * np.pi))[None, :, None]
say(f"grid z {ZA}..{ZB} step {DZ} ({NZ}), theta {NT}, rho 0..{RMAX} step {DR} ({NR}): {N} unknowns; phase valid {np.isfinite(ph).mean():.1%} ({time.time() - t0:.0f} s)")
wrap = lambda d: d - np.round(d)
rows, cols, vals, rhs, wts, kind = [], [], [], [], [], []
nrow = 0
def add(i0, i1, target, w, k, shift=0.0):   # S[i1] - S[i0] = target (S[i1] carries +shift if wrapped)
    global nrow
    n = len(i0); r = np.arange(nrow, nrow + n)
    rows.extend([r, r]); cols.extend([i1, i0]); vals.extend([np.ones(n), -np.ones(n)])
    rhs.append(target - shift); wts.append(np.broadcast_to(w, (n,)).astype(np.float64)); kind.append(np.full(n, k, np.int8)); nrow += n
G = np.arange(N).reshape(NZ, NT, NR)
# phase gradient rows (kind 0 rho, 1 theta, 2 z)
VOID = os.environ.get("VOID"); KV = float(os.environ.get("KV", "0.1")); vw = 1.0   # empty runs along the rays (ctvoids.py): the sync's steps across the sheets and the prior's weigh
if VOID: zv = np.load(VOID); vw = 1 - (1 - KV) * zv["ev"]                          # KV there; a run they gain more than VC turn over is scaled down to VC (at most: a run inside a split sheet may gain nothing)
d = wrap(ph[:, :, 1:] - ph[:, :, :-1]); VC = float(os.environ.get("VC", "0.7"))
if VOID:
    q_ = zv["runs"]; iz_, it_ = q_[:, 0].astype(int), q_[:, 1].astype(int); r0_, r1_ = np.ceil(q_[:, 2] / DR).astype(int), np.minimum(np.floor(q_[:, 3] / DR).astype(int), NR - 1) - 1   # (the edges wholly inside a run)
    dz_ = np.nan_to_num(d); c_ = np.concatenate([np.zeros((NZ, NT, 1)), np.cumsum(dz_.astype(np.float64), axis=2)], 2); gn_ = np.where(r1_ >= r0_, c_[iz_, it_, np.minimum(np.maximum(r1_ + 1, r0_), NR - 1)] - c_[iz_, it_, np.minimum(r0_, NR - 1)], 0); big = np.nonzero(gn_ > VC)[0]
    for k in big: d[iz_[k], it_[k], r0_[k]:r1_[k] + 1] *= VC / gn_[k]
    say(f"empty runs: {len(q_)}, the sync gains over {VC} turn on {len(big) / len(q_):.2%}: scaled down, {(gn_[big] - VC).sum() / (NZ * NT):.2f} turns a ray; the steps in the empty weigh {KV}")
m = np.isfinite(d); add(G[:, :, :-1][m], G[:, :, 1:][m], d[m], (np.minimum(tw[:, :, 1:], tw[:, :, :-1])[m] if TW else 1.0) * (vw[m] if VOID else 1.0) * float(os.environ.get("KR", "1")), 0)   # (KR: the weight of the sync's steps across the sheets)
NORM = os.environ.get("NORM")   # sheet directions from the CT (ctnormals.py): S follows the sheet through a node to the next theta' and z (weight
if NORM:                        # WN c); the sync's own steps there weigh KT (1 - c), KT WTS at least: from the sync mostly the count across the sheets
    zn = np.load(NORM); cn = zn["c"]; WN = float(os.environ.get("WN", "1")); keepw = float(os.environ.get("KT", "1")) * np.maximum(1 - cn, float(os.environ.get("WTS", "0.05")))
    for ax, (dr_, tg_) in enumerate(((zn["dt"], HAND / NT), (zn["dz"], 0.0))):
        q_ = (rho + dr_) / DR; i_ = np.floor(q_).astype(int); m = (cn > .1) & (i_ >= 0) & (i_ < NR - 1) & (rho > 6)
        if ax: m[-1] = False
        Gn = np.roll(G, -1, axis=1) if ax == 0 else np.concatenate([G[1:], G[-1:]], 0); Gn = Gn[:, :, 0][:, :, None] + np.clip(i_, 0, NR - 2); f_ = (q_ - i_)[m]; n = m.sum(); r = np.arange(nrow, nrow + n)
        rows.extend([r, r, r]); cols.extend([Gn[m], Gn[m] + 1, G[m]]); vals.extend([1 - f_, f_, -np.ones(n)]); rhs.append(np.full(n, tg_)); wts.append(WN * cn[m].astype(np.float64)); kind.append(np.full(n, 2, np.int8)); nrow += n
    say(f"sheet directions from the CT: {nrow} gradient rows so far, weight {WN}, c p50 {np.median(cn):.2f}")
phn = np.roll(ph, -1, axis=1); d = wrap(phn - ph) + HAND / NT; m = np.isfinite(d)
sh = np.zeros((NZ, NT, NR))   # (S is single-valued - the radius of an ideal spiral - so node NT-1 -> node 0 is a plain edge)
add(G[m], np.roll(G, -1, axis=1)[m], d[m], (np.minimum(tw, np.roll(tw, -1, axis=1))[m] if TW else 1.0) * (keepw[m] if NORM else 1.0), 1, sh[m])
d = wrap(ph[1:] - ph[:-1]); m = np.isfinite(d); add(G[:-1][m], G[1:][m], d[m], (np.minimum(tw[1:], tw[:-1])[m] if TW else 1.0) * (keepw[:-1][m] if NORM else 1.0), 2)
if TW: say(f"phase trust: p10 {np.percentile(tw, 10):.2f} p50 {np.median(tw):.2f} p90 {np.percentile(tw, 90):.2f}, below 0.25 {(tw < .25).mean():.1%}")
ngrad = nrow
if os.environ.get("CUTRES", "0") == "1":   # the sync phase's residues (rho-theta plaquettes per z): gradient rows within 2 nodes get weight 0.1 (a cut)
    q = ph
    d1 = wrap(q[:, :, 1:] - q[:, :, :-1]); d2 = wrap(np.roll(q, -1, axis=1) - q)
    circ = d1[:, :, :] + wrap(np.roll(q, -1, axis=1)[:, :, 1:] - q[:, :, 1:]) - wrap(np.roll(q, -1, axis=1)[:, :, 1:] - np.roll(q, -1, axis=1)[:, :, :-1]) - d2[:, :, :-1]
    resid = np.abs(np.nan_to_num(circ)) > 0.5
    from scipy.ndimage import binary_dilation
    near = np.zeros((NZ, NT, NR), bool); near[:, :, :-1] = resid
    near = binary_dilation(near, structure=np.ones((1, 5, 5)))
    nearf = near.ravel()
    wcut = np.ones(ngrad); Rall = np.concatenate([np.asarray(x).ravel() for x in rows])
    Call = np.concatenate([np.asarray(x).ravel() for x in cols])
    hit = np.zeros(ngrad, bool); np.logical_or.at(hit, Rall[Rall < ngrad], nearf[Call[Rall < ngrad]])
    wl = np.concatenate([np.asarray(x) for x in wts]); wl[:ngrad] = np.where(hit, 0.1, wl[:ngrad])
    wts = [wl]
    say(f"residues: {resid.sum()} plaquettes; {hit.sum()} gradient rows within 2 nodes cut to weight 0.1")
# weak prior everywhere (fills no-data wedges and the slit, pins to a perfect spiral where nothing else speaks): radial slope DR/pitch,
# angular hand/NT, z 0
WP = float(os.environ.get("WP", "0.05")); g_ = np.nanmedian(wrap(ph[:, :, 1:] - ph[:, :, :-1]))
add(G[:, :, :-1].ravel(), G[:, :, 1:].ravel(), np.full(G[:, :, :-1].size, g_), WP * (vw.ravel() if VOID else 1.0), 7)
add(G.ravel(), np.roll(G, -1, axis=1).ravel(), np.full(G.size, HAND / NT), WP, 7, sh.ravel())
add(G[:-1].ravel(), G[1:].ravel(), np.zeros(G[:-1].size), WP, 7)
say(f"prior: radial slope {g_:.4f} turn per node (pitch {DR / g_:.1f} vox), weight {WP}")
# fibres: rows between samples every SS voxels, as trilinear combinations (custom rows)
def interp_rows(q):   # q: [n][3] scan z y x -> (cols [n][8], weights [n][8], shift [n][8])
    uy, ux = umb(q[:, 0]); dy, dx = q[:, 1] - uy, q[:, 2] - ux
    r = np.hypot(dy, dx); t = np.mod(np.arctan2(dy, dx) - CUT, 2 * np.pi)
    fz = np.clip((q[:, 0] - ZA) / DZ, 0, NZ - 1.001); ft = t / (2 * np.pi) * NT; fr = np.clip(r / DR, 0, NR - 1.001)
    z0, t0_, r0 = np.floor(fz).astype(int), np.floor(ft).astype(int), np.floor(fr).astype(int)
    az, at, ar = fz - z0, ft - t0_, fr - r0
    C, W, S_ = [], [], []
    for cz in (0, 1):
        for ct in (0, 1):
            for cr in (0, 1):
                ti = t0_ + ct; wr = ti >= NT; ti = ti % NT
                C.append(G[z0 + cz, ti, r0 + cr]); W.append((az if cz else 1 - az) * (at if ct else 1 - at) * (ar if cr else 1 - ar)); S_.append(np.zeros(len(wr)))
    return np.stack(C, 1), np.stack(W, 1), np.stack(S_, 1), t, r
HOLD = list(map(float, os.environ["HOLD"].split())) if os.environ.get("HOLD") else None
TRAIN = os.environ.get("TRAIN")
def heldout(fam, q0, q1, cid):
    if TRAIN is not None and fam not in TRAIN: return np.ones(len(cid), bool)
    if HOLD: return in_hold(q0, q1)
    return np.zeros(len(cid), bool) if TRAIN is not None else (cid * 2654435761 % 2**32) % 5 == 0
def in_hold(q0, q1):   # pairs with an end in a held wedge (guard included)
    out_ = np.zeros(len(q0), bool)
    for q in (q0, q1):
        uy, ux = umb(q[:, 0]); t = np.degrees(np.arctan2(q[:, 1] - uy, q[:, 2] - ux) - CUT)
        for c in HOLD[:-2]: out_ |= np.abs((t - c + 180) % 360 - 180) <= HOLD[-2] / 2 + HOLD[-1]
    return out_
frows = []   # (fam, chain id, held-out?) per fibre row
def chains(fn):
    z = np.load(fn); pts, off = z["pts"], z["off"]
    return [pts[off[k]:off[k + 1]].astype(np.float64) + np.array([BZ, BY, BX]) for k in range(len(off) - 1)]
SS = 6
fib = {}
for fam, fn in (("h", CH), ("v", CV)):
    if fn == "-": continue   # (no traced fibres)
    cs = chains(fn); A_, B_ = [], []
    P0, P1, TG, CID = [], [], [], []
    for k, t in enumerate(cs):
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t, axis=0), axis=1))]
        if L[-1] < 24: continue
        s = np.arange(0, L[-1], SS); q = np.stack([np.interp(s, L, t[:, j]) for j in range(3)], 1)
        q = q[(q[:, 0] >= ZA) & (q[:, 0] <= ZB)]
        if len(q) < 3: continue
        uy, ux = umb(q[:, 0]); th = np.unwrap(np.arctan2(q[:, 1] - uy, q[:, 2] - ux))
        P0.append(q[:-1]); P1.append(q[1:]); TG.append(HAND * np.diff(th) / (2 * np.pi) if fam == "h" else np.zeros(len(q) - 1)); CID.append(np.full(len(q) - 1, k))
    P0, P1, TG, CID = map(np.concatenate, (P0, P1, TG, CID))
    held = heldout(fam, P0, P1, CID)
    c0, w0, s0, _, _ = interp_rows(P0); c1, w1, s1, _, _ = interp_rows(P1)
    fib[fam] = dict(c0=c0, w0=w0, s0=s0, c1=c1, w1=w1, s1=s1, tg=TG, cid=CID, held=held)
    tr = ~held; n = tr.sum(); r = np.arange(nrow, nrow + n)
    rows.append(np.repeat(r, 16)); cols.append(np.concatenate([c1[tr], c0[tr]], 1).ravel()); vals.append(np.concatenate([w1[tr], -w0[tr]], 1).ravel())
    rhs.append(TG[tr] - (w1[tr] * s1[tr]).sum(1) + (w0[tr] * s0[tr]).sum(1)); wts.append(np.full(n, WF)); kind.append(np.full(n, 3 if fam == "h" else 4, np.int8)); nrow += n
    say(f"fibres {fam}: {len(np.unique(CID))} chains, {len(CID)} sample pairs ({held.mean():.0%} held out)")
SHEETS = os.environ.get("SHEETS")   # CT-led ridge sheets (ridgegroup.py + ridgesheets.py rows.npz): same-sheet pairs, S changes by hand dtheta/2pi
if SHEETS:
    zr = np.load(SHEETS); P0, P1 = zr["p0"].astype(np.float64), zr["p1"].astype(np.float64)
    mm = (P0[:, 0] >= ZA) & (P0[:, 0] <= ZB) & (P1[:, 0] >= ZA) & (P1[:, 0] <= ZB)
    P0, P1 = P0[mm], P1[mm]; TG = HAND * zr["dth"][mm].astype(np.float64) / (2 * np.pi); CID = zr["cid"][mm].astype(np.int64)
    RW = zr["w"][mm].astype(np.float64) if "w" in zr else np.ones(len(CID))   # per-row weight factor (longrows)
    held = heldout("s", P0, P1, CID)
    c0, w0, s0, _, _ = interp_rows(P0); c1, w1, s1, _, _ = interp_rows(P1)
    fib["s"] = dict(c0=c0, w0=w0, s0=s0, c1=c1, w1=w1, s1=s1, tg=TG, cid=CID, held=held)
    WS = float(os.environ.get("WS", "1")); tr = ~held; n = tr.sum(); r = np.arange(nrow, nrow + n)
    rows.append(np.repeat(r, 16)); cols.append(np.concatenate([c1[tr], c0[tr]], 1).ravel()); vals.append(np.concatenate([w1[tr], -w0[tr]], 1).ravel())
    rhs.append(TG[tr] - (w1[tr] * s1[tr]).sum(1) + (w0[tr] * s0[tr]).sum(1)); wts.append(WS * RW[tr]); kind.append(np.full(n, 7, np.int8)); nrow += n
    say(f"ridge sheets: {len(np.unique(CID))} sheets, {len(CID)} pairs ({held.mean():.0%} held out), weight {WS}")
nfib_end = nrow
FAR = os.environ.get("FAR")   # far same-sheet pairs (farrows): weight WFAR, one sheet's or chain's rows weighing FCAP rows at most, a redescending loss
if FAR:
    zr = np.load(FAR); P0, P1, fm = zr["p0"].astype(np.float64), zr["p1"].astype(np.float64), zr["fam"]; CID = zr["cid"].astype(np.int64)
    use = (P0[:, 0] >= ZA) & (P0[:, 0] <= ZB) & (P1[:, 0] >= ZA) & (P1[:, 0] <= ZB)
    for f_, nm_ in enumerate("hvs"): use &= (fm != f_) | ~heldout(nm_, P0, P1, CID)
    P0, P1, fm, CID, lg = P0[use], P1[use], fm[use], CID[use], zr["lag"][use]; TG = HAND * zr["dth"][use].astype(np.float64) / (2 * np.pi)
    c0, w0, s0, _, _ = interp_rows(P0); c1, w1, s1, _, _ = interp_rows(P1); nfar = len(CID); r = np.arange(nrow, nrow + nfar)
    ug, gi, gn = np.unique(CID * 4 + fm, return_inverse=True, return_counts=True); FCAP = float(os.environ.get("FCAP", "200")); WFAR = float(os.environ.get("WFAR", "3"))
    rows.append(np.repeat(r, 16)); cols.append(np.concatenate([c1, c0], 1).ravel()); vals.append(np.concatenate([w1, -w0], 1).ravel())
    rhs.append(TG); wts.append(WFAR * np.sqrt(np.minimum(1, FCAP / gn[gi]))); kind.append(np.full(nfar, 9, np.int8)); far0 = nrow; nrow += nfar
    say(f"far rows: {nfar} on {len(ug)} sheets and chains, weight {WFAR}, {(gn > FCAP).sum()} groups over the cap of {FCAP:.0f} rows")
    def far_report(res):
        e = np.abs(res[far0:far0 + nfar]); bad_ = np.bincount(gi, e > 0.5) / gn; say(f"far rows rejected (off by > 1/2 turn): {(e > .5).mean():.2%}, > 1/4 turn {(e > .25).mean():.2%}; groups with over half rejected "
            f"{(bad_ > .5).sum()} of {len(ug)}; by lag " + ", ".join(f"{zr['lags'][k]}{'hvs'[f_]} {(e[q_] > .5).mean():.1%}" for k in np.unique(lg) for f_ in range(3) if (q_ := (lg == k) & (fm == f_)).any()))
KW = float(os.environ.get("KW", "0")); nwin = 0
if KW:   # the turns across the sheets over KL nodes (every 5th start), the sync's wrapped steps summed: sheet directions with noise in them cost less where S
    KL = int(os.environ.get("KL", "15")); d = wrap(ph[:, :, 1:] - ph[:, :, :-1])   # is flat, and node by node a small loss of slope is cheap; over KL nodes it is not
    c_ = np.concatenate([np.zeros((NZ, NT, 1)), np.cumsum(d.astype(np.float64), axis=2)], 2); d = (c_[:, :, KL:] - c_[:, :, :-KL])   # (nan from the first gap on: rows inside the sheets' reach only)
    m = np.isfinite(d); m[:, :, np.arange(m.shape[2]) % 5 != 0] = False; win0 = nrow; add(G[:, :, :-KL][m], G[:, :, KL:][m], d[m], KW, 9); nwin = nrow - win0
    say(f"turn-count rows over {KL} nodes: {nwin}, weight {KW}")
CNT = os.environ.get("CNT"); ncnt = 0
if CNT:   # neighbouring sheets on a ray, from the CT (ctcount.py): one turn apart, weight WC w, a capped loss (a split sheet counts as two)
    q_ = np.load(CNT)["rows"].astype(np.float64); f0_, f1_ = q_[:, 2] / DR, q_[:, 3] / DR; q_ = q_[f1_ < NR - 1]; f0_, f1_ = q_[:, 2] / DR, q_[:, 3] / DR; i0_, i1_ = f0_.astype(int), f1_.astype(int); a0_, a1_ = f0_ - i0_, f1_ - i1_
    b_ = G[q_[:, 0].astype(int), q_[:, 1].astype(int), 0]; ncnt = len(q_); r = np.arange(nrow, nrow + ncnt); cnt0 = nrow; nrow += ncnt
    rows.extend([r] * 4); cols.extend([b_ + i1_, b_ + i1_ + 1, b_ + i0_, b_ + i0_ + 1]); vals.extend([1 - a1_, a1_, a0_ - 1, -a0_]); rhs.append(np.ones(ncnt)); wts.append(float(os.environ.get("WC", "3")) * q_[:, 4]); kind.append(np.full(ncnt, 9, np.int8))
    say(f"one-turn rows from the CT: {ncnt}, weight {os.environ.get('WC', '3')}")
# anchor
m = np.isfinite(Sb).ravel(); r = np.arange(nrow, nrow + m.sum())
rows.append(r); cols.append(np.nonzero(m)[0]); vals.append(np.ones(m.sum())); rhs.append(Sb.ravel()[m]); wts.append(np.full(m.sum(), WA)); kind.append(np.full(m.sum(), 5, np.int8)); nrow += m.sum()
PIN = os.environ.get("PIN")   # "SLAB:za,zb ...": S of an earlier slab (its OUTDIR) held at the z from za to zb (scan level), weight WPIN, not reweighted: slabs solved between two finished ones
if PIN:
    x_pin = np.full((NZ, NT, NR), np.nan, np.float32)
    for it_ in PIN.split():
        d_, _, zz = it_.rpartition(":"); za_, zb_ = map(int, zz.split(",")); gp = open(f"{d_}/grid.txt").read().split(); assert int(gp[3]) == DZ and int(gp[5]) == NT and float(gp[7]) == DR, "PIN: another grid"
        Sp = np.load(f"{d_}/S.npy", mmap_mode="r")
        for z in range(za_, zb_ + 1, DZ): x_pin[(z - ZA) // DZ] = Sp[(z - int(gp[1])) // DZ]
    m = np.isfinite(x_pin).ravel(); r = np.arange(nrow, nrow + m.sum()); rows.append(r); cols.append(np.nonzero(m)[0]); vals.append(np.ones(m.sum())); rhs.append(x_pin.ravel()[m].astype(np.float64)); wts.append(np.full(m.sum(), float(os.environ.get("WPIN", "10")))); kind.append(np.full(m.sum(), 8, np.int8)); nrow += m.sum()
    say(f"pinned to neighbouring slabs: {int(m.sum() / NT / NR)} z nodes")
WCUT = float(os.environ.get("WCUT", "0"))
if WCUT > 0:   # the seam theta' = 2pi- -> 0: S continuous with the ideal slope hand/NT, every (z, rho), hard (not reweighted)
    i0 = G[:, NT - 1, :].ravel(); i1 = G[:, 0, :].ravel(); add(i0, i1, np.full(len(i0), HAND / NT), WCUT, 8)
    say(f"cut continuity: {len(i0)} seam rows, weight {WCUT}")
R_ = np.concatenate([np.asarray(x).ravel() for x in rows]); C_ = np.concatenate([np.asarray(x).ravel() for x in cols]); V_ = np.concatenate([np.asarray(x).ravel() for x in vals])
A = sp.csr_matrix((V_, (R_, C_)), shape=(nrow, N)); b = np.concatenate(rhs); w0 = np.concatenate(wts); K = np.concatenate(kind)
say(f"system {nrow} rows ({time.time() - t0:.0f} s)")
# init: the sync's S, filled along each ray
x = Sb.copy()
for iz in range(NZ):
    for it in range(NT):
        v = x[iz, it]; f = np.isfinite(v)
        if f.sum() >= 2: x[iz, it] = np.interp(rho, rho[f], v[f])
        elif f.sum() == 1: x[iz, it] = v[f][0]
x = np.nan_to_num(x, nan=np.nanmedian(Sb)).ravel()
INIT = os.environ.get("INIT")
if INIT:   # coarse-to-fine: start from a coarser phisolve S (trilinear, theta periodic; S is continuous across the cut)
    Sc = np.load(f"{INIT}/S.npy"); gc = open(f"{INIT}/grid.txt").read().split(); ZAc, DZc, NTc, DRc = int(gc[1]), int(gc[3]), int(gc[5]), float(gc[7])
    Scp = np.concatenate([Sc, Sc[:, :1]], 1)
    fz = np.clip((zs - ZAc) / DZc, 0, Sc.shape[0] - 1.001); ft = thp / (2 * np.pi) * NTc; fr = np.clip(rho / DRc, 0, Sc.shape[2] - 1.001)
    FZ, FT, FR = np.meshgrid(fz, ft, fr, indexing="ij")
    x = map_coordinates(Scp, [FZ.ravel(), FT.ravel(), FR.ravel()], order=1, mode="nearest")
    say(f"init from {INIT} (z {DZc}, nt {NTc}, dr {DRc})")
# fibre residuals (score)
def fibre_score(Svec, tag):
    Sv = Svec.ravel()
    for fam, F in fib.items():
        res = (Sv[F["c1"]] * F["w1"] + F["w1"] * F["s1"]).sum(1) - (Sv[F["c0"]] * F["w0"] + F["w0"] * F["s0"]).sum(1) - F["tg"]
        for held in (False, True):
            m = F["held"] == held
            if not m.any(): continue
            if fam == "s":
                say(f"  {tag} sheets {'held-out' if held else 'used'}: pair |res| > 0.25 {(np.abs(res[m]) > 0.25).mean():.2%}, |res| p50 {np.median(np.abs(res[m])):.3f} turn"); continue
            cid = F["cid"][m]; cs = np.cumsum(res[m]); u, st = np.unique(cid, return_index=True)
            # per chain: span of the accumulated drift (S off its sheet along the fibre)
            spans = []
            for i, s0 in enumerate(st):
                e = st[i + 1] if i + 1 < len(st) else len(cid)
                dr = np.r_[0, np.cumsum(res[m][s0:e])]; spans.append(dr.max() - dr.min())
            spans = np.array(spans)
            say(f"  {tag} {fam} {'held-out' if held else 'used'}: drift span p50 {np.median(spans):.3f} p90 {np.percentile(spans, 90):.3f} turns, "
                f"within 0.25 turn {(spans < 0.25).mean():.1%} of {len(spans)} chains; step |res| > 0.25: {(np.abs(res[m]) > 0.25).mean():.2%}")
def grid_score(S3, tag):
    S3 = S3.reshape(NZ, NT, NR)
    dr = np.diff(S3, axis=2); fold = (dr <= 0)
    val = np.isfinite(dr)
    # closure of the wrapped field: holonomy of frac(S - hand theta'/2pi) about circles (= +-1 when the turn closes)
    phw = S3 - HAND * (thp / (2 * np.pi))[None, :, None]
    dd = wrap(np.roll(phw, -1, axis=1) - phw)   # (the phase's holonomy about the umbilicus: +-1 when the turn closes)
    fin = np.isfinite(dd).mean(1) > 0.9
    hol = np.nansum(dd, axis=1); okc = fin & (np.arange(NR)[None] * DR > 30)
    clo = np.abs(np.abs(hol) - 1) < 0.2
    say(f"  {tag}: det J > 0 (dS/drho > 0) {1 - fold[val].mean():.4%} of {val.sum()} radial edges; turn closes on {clo[okc].mean():.1%} of {okc.sum()} circles "
        f"(r > 30, complete)")
say("before (the sync's phase, two cuts):")
grid_score(Sb, "sync"); fibre_score(np.nan_to_num(Sb, nan=0), "sync")
fibre_score(x, "sync filled")
# preconditioner: the unit-weight Laplacian of the polar grid (+ alpha), diagonal under an FFT along theta (periodic) and DCTs along z
# and rho (Neumann) (Ghiglia-Romero style PCG for weighted phase unwrapping)
from scipy.fft import rfft, irfft, dct, idct
ALPHA = WA ** 2; NTH = int(os.environ.get("NTH", "8"))
lt = 2 - 2 * np.cos(2 * np.pi * np.arange(NT // 2 + 1) / NT); lz = 2 - 2 * np.cos(np.pi * np.arange(NZ) / NZ); lr = 2 - 2 * np.cos(np.pi * np.arange(NR) / NR)
LAM = 1 / (lz[:, None, None] + lt[None, :, None] + lr[None, None, :] + ALPHA)
def precond(r):
    o = dict(norm="ortho", workers=NTH); R = dct(dct(r.reshape(NZ, NT, NR), type=2, axis=0, **o), type=2, axis=2, **o)
    X = irfft(rfft(R, axis=1, workers=NTH) * LAM, n=NT, axis=1, workers=NTH)
    return idct(idct(X, type=2, axis=2, **o), type=2, axis=0, **o).ravel()
# sparse products: MKL's threaded one when its runtime (MKL_RT, or the one beside pypardiso) loads, else scipy's
import ctypes, glob
class Mul:
    lib = None
    for f_ in [os.environ.get("MKL_RT", "")] + glob.glob(os.path.join(sys.prefix, "lib", "libmkl_rt.so*")):
        try: lib = ctypes.CDLL(f_) if f_ else None
        except OSError: lib = None
        if lib: break
    class descr(ctypes.Structure): _fields_ = [("type", ctypes.c_int), ("mode", ctypes.c_int), ("diag", ctypes.c_int)]
    def __init__(self, M, dt=np.float64):
        M = sp.csr_matrix(M); self.h, self.dt = None, dt; self.M = sp.csr_matrix((M.data.astype(dt, copy=False), M.indices.astype(np.int32), M.indptr.astype(np.int32)), shape=M.shape)
        if Mul.lib is None: return
        L = Mul.lib; I = ctypes.c_int; self.c = ctypes.c_float if dt == np.float32 else ctypes.c_double; k = "s" if dt == np.float32 else "d"; h = ctypes.c_void_p()
        P_ = lambda v, t: v.ctypes.data_as(ctypes.POINTER(t)); L.MKL_Set_Num_Threads(NTH); self.f = getattr(L, f"mkl_sparse_{k}_mv")
        st = getattr(L, f"mkl_sparse_{k}_create_csr")(ctypes.byref(h), 0, I(M.shape[0]), I(M.shape[1]), P_(self.M.indptr, I), P_(self.M.indptr[1:], I), P_(self.M.indices, I), P_(self.M.data, self.c))
        if st: raise RuntimeError(f"mkl_sparse_{k}_create_csr: {st}")
        self.h = h; L.mkl_sparse_set_mv_hint(h, 10, Mul.descr(20, 0, 0), 1000); L.mkl_sparse_optimize(h)
    def __matmul__(self, x):
        if self.h is None: return self.M @ x
        x = np.ascontiguousarray(x, self.dt); y = np.empty(self.M.shape[0], self.dt); P_ = lambda v: v.ctypes.data_as(ctypes.POINTER(self.c))
        st = self.f(10, self.c(1), self.h, Mul.descr(20, 0, 0), P_(x), self.c(0), P_(y))
        if st: raise RuntimeError(f"mkl_sparse_mv: {st}")
        return y
    def __del__(self):
        if self.h is not None: Mul.lib.mkl_sparse_destroy(self.h); self.h = None
class Amg:   # one V cycle on pyamg's smoothed aggregation hierarchy, single precision, Chebyshev smoothing of degree 3 on D^-1 A
    def __init__(self, M):
        import pyamg
        ml = pyamg.smoothed_aggregation_solver(M, symmetry="symmetric", max_coarse=1000, strength=("symmetric", {"theta": 0.05})); self.L = []
        for l in ml.levels[:-1]:
            A = l.A.tocsr(); di = (1 / A.diagonal()).astype(np.float32); m = Mul(A, np.float32); v = np.random.default_rng(0).standard_normal(A.shape[0]).astype(np.float32)
            for _ in range(15): v = di * (m @ v); lam = np.linalg.norm(v); v /= lam
            hi = 1.1 * float(lam); th, de = hi * 7 / 12, hi * 5 / 12; self.L.append((m, di, th, de, Mul(l.P, np.float32), Mul(l.R, np.float32)))   # (the band hi / 6 .. hi)
        self.inv = np.linalg.pinv(ml.levels[-1].A.toarray()).astype(np.float32)
    def smooth(self, k, x, b):
        m, di, th, de = self.L[k][:4]; r = b if x is None else b - m @ x; d = di * r / np.float32(th); x = d if x is None else x + d; rho = de / th
        for _ in range(2):
            r = r - m @ d; rn = 1 / (2 * th / de - rho); d = np.float32(rn * rho) * d + np.float32(2 * rn / de) * (di * r); x = x + d; rho = rn
        return x
    def cycle(self, k, b):
        if k == len(self.L): return self.inv @ b
        x = self.smooth(k, None, b); r = b - self.L[k][0] @ x; return self.smooth(k, x + self.L[k][4] @ self.cycle(k + 1, self.L[k][5] @ r), b)
    def __call__(self, r): n = np.linalg.norm(r); return self.cycle(0, (r / n).astype(np.float32)).astype(np.float64) * n
def pcg(M, rhs, x, tol, maxit, pre, n0=None):   # flexible (the V cycle is single precision, and may be of an earlier round's M)
    M = Mul(M); r = rhs - M @ x; z = pre(r); p = z.copy(); rz = r @ z; n0 = n0 or np.linalg.norm(rhs)
    for k in range(maxit):
        q = M @ p; al = rz / (p @ q); x = x + al * p; r0 = r; r = r - al * q; rn = np.linalg.norm(r) / n0
        if rn < tol: return x, k + 1
        z = pre(r); p = z + (z @ (r - r0) / rz) * p; rz = r @ z
    say(f"  pcg stopped at relative residual {rn:.1e}"); return x, -maxit
# CT-ridge snap ("snap the surfaces"): along every ray, the CT's sheet ridges (local maxima of the smoothed profile above Otsu, prominence
# >= 10) at 1-voxel radial resolution; each ridge's S (linear between rho nodes) is pulled to the nearest lattice value k + OFF (OFF: the
# ridges' circular-median frac of S), re-snapped every IRLS pass, only ridges already within 0.3 turn of the lattice count
RIDGE = os.environ.get("RIDGE", "0") == "1"; WR = float(os.environ.get("WR", "0.5"))
if RIDGE:
    import subprocess
    BD = int(os.environ.get("BD", "125")); BH = BW = int(os.environ.get("BHW", "1401")); f = f"{out}/_ct.u8"
    subprocess.run([os.environ.get("VOLWARP", "nwc/build/examples/volwarp"), "dump", os.environ.get("CTA", "p0332/ct/2"), str(BZ), str(BY), str(BX), str(BD), str(BH), str(BW), f], check=True)
    CT = np.fromfile(f, np.uint8).reshape(BD, BH, BW).astype(np.float32); os.remove(f)
    hist, be = np.histogram(CT[CT > 0], 128); c_ = (be[:-1] + be[1:]) / 2; w1_ = np.cumsum(hist); m1_ = np.cumsum(hist * c_)
    thr = c_[np.argmax((m1_ * w1_[-1] - m1_[-1] * w1_) ** 2 / np.maximum(w1_ * (w1_[-1] - w1_), 1))]
    rr = np.arange(10, RMAX - DR, 1.0); RI, RW_ = [], []
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
    for iz, z in enumerate(zs):
        uy, ux = umb(z); th = CUT + thp
        yy = uy + rr[None] * np.sin(th)[:, None] - BY; xx = ux + rr[None] * np.cos(th)[:, None] - BX
        zz = np.full(yy.shape, z - BZ, np.float64)
        prof = map_coordinates(CT, [zz.ravel(), yy.ravel(), xx.ravel()], order=1, mode="constant", cval=-1).reshape(yy.shape)
        inside = (yy >= 0) & (yy < BH - 1) & (xx >= 0) & (xx < BW - 1) & (z - BZ >= 0) & (z - BZ < BD)
        sm = gaussian_filter1d(prof, 1.5, axis=1)
        pk = (sm == maximum_filter1d(sm, 5, axis=1)) & (sm > thr) & (sm - minimum_filter1d(sm, 9, axis=1) >= 10) & inside
        it_, ir_ = np.nonzero(pk); fr = rr[ir_] / DR; r0 = np.floor(fr).astype(int); a_ = fr - r0
        RI.append(np.stack([G[iz, it_, r0], G[iz, it_, r0 + 1]], 1)); RW_.append(np.stack([1 - a_, a_], 1))
    RI = np.concatenate(RI); RW_ = np.concatenate(RW_); nr_ = len(RI)
    Ar = sp.csr_matrix((RW_.ravel(), (np.repeat(np.arange(nr_), 2), RI.ravel())), shape=(nr_, N))
    say(f"ridges: {nr_} CT ridge points on the rays (Otsu {thr:.0f}), weight {WR}")
    def ridge_score(Svec, tag):
        v = Ar @ Svec; off = np.angle(np.mean(np.exp(2j * np.pi * v))) / (2 * np.pi); d = wrap(v - off)
        pitch = DR / g_
        say(f"  {tag}: ridges on the lattice (|frac(S - {off:+.2f})| < 0.15) {(np.abs(d) < 0.15).mean():.1%}, |d| p50 {np.median(np.abs(d)):.3f}; "
            f"sheet straightness: RMS of ridge centres from their spiral sheet {np.sqrt(np.mean(d ** 2)) * pitch:.2f} vox (pitch {pitch:.1f}; random {pitch / np.sqrt(12):.1f})")
        return off
    ridge_score(x, "sync filled")
if PIN:   # start on the pinned nodes, the change needed there spread linearly in z between them
    X3 = x.reshape(NZ, NT, NR).astype(np.float64); pz = np.nonzero(np.isfinite(x_pin).all((1, 2)))[0]; D_ = x_pin[pz] - X3[pz]
    for iz in range(NZ): k = int(np.clip(np.searchsorted(pz, iz) - 1, 0, max(len(pz) - 2, 0))); k1 = min(k + 1, len(pz) - 1); f_ = np.clip((iz - pz[k]) / max(pz[k1] - pz[k], 1), 0, 1); X3[iz] += (1 - f_) * D_[k] + f_ * D_[k1]
    x = X3.ravel()
# IRLS
w = w0.copy(); WARM = os.environ.get("WARM") == "1"   # INIT is a finished solve: start from its weights too, not from L2, and hold every round to RTOL
if WARM: res = A @ x - b; eps = np.where(K < 3, 0.05, 0.1); w = w0 * np.where((K == 5) | (K == 8), 1.0, 1 / np.sqrt(np.maximum(np.abs(res), eps) / eps))
lnk = ([(far0, far0 + nfar)] if FAR else []) + ([(win0, win0 + nwin)] if nwin else []) + ([(cnt0, cnt0 + ncnt)] if ncnt else [])   # long links
def nolong(M):   # M without them, for the hierarchy: they fill its coarse levels
    for a_, b_ in lnk: M = M - A[a_:b_].T @ sp.diags(w[a_:b_] ** 2) @ A[a_:b_]
    return M
PREC = os.environ.get("PREC", "amg"); RTOL = float(os.environ.get("RTOL", "1e-4")); NIT = int(os.environ.get("NIT", "4"))
for it in range(NIT):
    ta = time.time()
    Wd = sp.diags(w ** 2)
    M = (A.T @ Wd @ A).tocsr(); rr = A.T @ (w ** 2 * b)
    if RIDGE:
        v = Ar @ x; off = np.angle(np.mean(np.exp(2j * np.pi * v))) / (2 * np.pi); tgt = np.round(v - off) + off
        dw = np.where(np.abs(v - tgt) < 0.3, WR ** 2, 0.0)
        M = (M + Ar.T @ sp.diags(dw) @ Ar).tocsr(); rr = rr + Ar.T @ (dw * tgt)
    tm = time.time(); tol = RTOL if it == NIT - 1 or WARM else max(RTOL, 1e-3)
    if PREC == "amg" and it < int(os.environ.get("NAMG", "2")): amg = None; amg = Amg(nolong(M))   # (without the far rows: their long links fill the coarse levels; the weights settle after the first round: that hierarchy serves the rest)
    ts = time.time(); x, info = pcg(M, rr, x, tol, int(os.environ.get("CGIT", "600")), amg if PREC == "amg" else precond, np.linalg.norm(A.T @ (w ** 2 * b * (K != 8))) if PIN else None)   # (the pins hold S itself: their share of the right side is so large that the relative test would pass at once)
    say(f"  assembly {tm - ta:.0f} s, hierarchy {ts - tm:.0f} s, pcg ({PREC}) {info} iterations to {tol:.0e}, {time.time() - ts:.0f} s")
    res = A @ x - b
    eps = np.where(K < 3, 0.05, 0.1)
    w = w0 * np.where((K == 5) | (K == 8), 1.0, 1 / np.sqrt(np.maximum(np.abs(res), eps) / eps))   # L1 on gradients, Huber-ish on fibres
    if ncnt:   # L1 for the first solve, then a pair that fits no one turn drops out
        q_ = slice(cnt0, cnt0 + ncnt); e = res[q_]; w[q_] = w0[q_] * (1 / np.sqrt(np.maximum(np.abs(e), 0.1) / 0.1) if it < 1 else 1 / (1 + (e / 0.25) ** 2))
        say(f"one-turn rows: p50 of S across a gap {1 + np.median(e):.2f}, off by > 1/4 turn {(np.abs(e) > .25).mean():.1%}, > 1/2 {(np.abs(e) > .5).mean():.1%} (too few turns {(e < -.5).mean():.1%}, too many {(e > .5).mean():.1%})")
    KC = float(os.environ.get("KC", "0"))
    if KC and it >= 1:   # the sync's steps across the sheets: L1 for the first two solves, then capped: one off by much more than KC turn drops out
        q_ = np.nonzero(K == 0)[0]; e = res[q_]; w[q_] = w0[q_] / (1 + (e / KC) ** 2); say(f"steps across the sheets off by over {KC} turn (weight under half): {(np.abs(e) > KC).mean():.2%}")
    if FAR:
        q_ = slice(far0, far0 + nfar); e = res[q_]   # L1 for the first two passes (the start is a turn off in places), then a far row half a turn off fades out
        w[q_] = w0[q_] * (1 / np.sqrt(np.maximum(np.abs(e), 0.1) / 0.1) if it < 1 else 1 / (1 + (e / 0.2) ** 2)); far_report(res)
    # no fold: hinge rows for radial slopes below MINSLOPE
    S3 = x.reshape(NZ, NT, NR); bad = np.diff(S3, axis=2) < MINSLOPE
    if os.environ.get("HINGE", "0") == "1" and it < 5 and bad.any():
        i0 = G[:, :, :-1][bad]; i1 = G[:, :, 1:][bad]; n = len(i0)
        A = sp.vstack([A, sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[np.arange(n), np.arange(n)], np.r_[i1, i0])), shape=(n, N))]).tocsr()
        b = np.r_[b, np.full(n, MINSLOPE)]; w0 = np.r_[w0, np.full(n, 3.0)]; w = np.r_[w, np.full(n, 3.0)]; K = np.r_[K, np.full(n, 6, np.int8)]
    g = res[:ngrad]
    say(f"IRLS {it}: cg {info}; gradient rows overridden by > 0.25 turn {(np.abs(g) > 0.25).mean():.3%}; fibre rows |res| > 0.25 {(np.abs(res[ngrad:nfib_end]) > 0.25).mean():.2%}; "
        f"hinge rows {(K == 6).sum()} ({time.time() - t0:.0f} s)")
S = x.reshape(NZ, NT, NR).astype(np.float32)
np.save(f"{out}/S.npy", S)
open(f"{out}/grid.txt", "w").write(f"z {ZA} {ZB} {DZ} nt {NT} dr {DR} rmax {RMAX} hand {HAND:+.0f} cut_deg {np.degrees(CUT):.2f}\n")
say("after (phi solve):")
grid_score(S, "phi"); fibre_score(S, "phi")
if RIDGE: ridge_score(x, "phi")
# conflicts: phase-gradient edges the solve overrode (switch candidates), counted per z node
g = np.abs((A @ x - b)[:ngrad]) > 0.25
say(f"switch candidates: {g.sum()} overridden phase edges of {ngrad}")
np.save(f"{out}/conflict_rows.npy", np.nonzero(g)[0].astype(np.int32))
if os.environ.get("NOPH"): say(f"done ({time.time() - t0:.0f} s)"); sys.exit()
# the solved phase as a half-res cartesian slab (z ZA/2 .. ZB/2)
hz = np.arange(ZA // 2, ZB // 2 + 1); out_ph = np.full((len(hz), P.shape[1], P.shape[2]), -32768, np.int16)
YY, XX = np.mgrid[0:P.shape[1], 0:P.shape[2]]
for j, zh in enumerate(hz):
    z = 2 * zh; uy, ux = umb(z); dy, dx = 2 * YY - uy, 2 * XX - ux
    r = np.hypot(dy, dx); t = np.mod(np.arctan2(dy, dx) - CUT, 2 * np.pi)
    inside = r < RMAX - DR
    fz = np.clip((z - ZA) / DZ, 0, NZ - 1.001); z0 = int(fz); az = fz - z0
    ft = t[inside] / (2 * np.pi) * NT; fr = r[inside] / DR
    t0_ = np.floor(ft).astype(int); r0_ = np.floor(fr).astype(int); at = ft - t0_; ar = fr - r0_
    val = 0
    for cz in (0, 1):
        for ct in (0, 1):
            for cr in (0, 1):
                ti = t0_ + ct; wr = ti >= NT; ti %= NT
                val = val + (az if cz else 1 - az) * (at if ct else 1 - at) * (ar if cr else 1 - ar) * S[z0 + cz, ti, r0_ + cr]
    phv = val - HAND * t[inside] / (2 * np.pi)
    o = out_ph[j]; o[inside] = np.clip(np.round(phv * 128), -32767, 32767).astype(np.int16)
np.save(f"{out}/ph_phi.npy", out_ph)
say(f"ph_phi.npy: half-res z {hz[0]}..{hz[-1]} ({time.time() - t0:.0f} s)")
