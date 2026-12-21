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
(holdlong.py scores them); the sync's phase stays in. Writes OUTDIR/S.npy (float32 [NZ][NT][NR]), grid.txt,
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
for iz, z in enumerate(zs):
    uy, ux = umb(z); th = CUT + thp
    y = (uy + rho[None] * np.sin(th)[:, None]) / 2; x = (ux + rho[None] * np.cos(th)[:, None]) / 2
    k = int(round(z / 2)) - pz0
    yi, xi = np.round(y).astype(int), np.round(x).astype(int)
    ok = (yi >= 0) & (yi < P.shape[1]) & (xi >= 0) & (xi < P.shape[2])
    v = np.full(y.shape, -32768, np.int16); v[ok] = np.asarray(P[k])[yi[ok], xi[ok]]
    ph[iz] = np.where(v == -32768, np.nan, v / 128.0)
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
d = wrap(ph[:, :, 1:] - ph[:, :, :-1]); m = np.isfinite(d); add(G[:, :, :-1][m], G[:, :, 1:][m], d[m], 1.0, 0)
phn = np.roll(ph, -1, axis=1); d = wrap(phn - ph) + HAND / NT; m = np.isfinite(d)
sh = np.zeros((NZ, NT, NR))   # (S is single-valued - the radius of an ideal spiral - so node NT-1 -> node 0 is a plain edge)
add(G[m], np.roll(G, -1, axis=1)[m], d[m], 1.0, 1, sh[m])
d = wrap(ph[1:] - ph[:-1]); m = np.isfinite(d); add(G[:-1][m], G[1:][m], d[m], 1.0, 2)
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
add(G[:, :, :-1].ravel(), G[:, :, 1:].ravel(), np.full(G[:, :, :-1].size, g_), WP, 7)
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
    held = in_hold(P0, P1) if HOLD else (CID * 2654435761 % 2**32) % 5 == 0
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
    held = in_hold(P0, P1) if HOLD else (CID * 2654435761 % 2**32) % 5 == 0
    c0, w0, s0, _, _ = interp_rows(P0); c1, w1, s1, _, _ = interp_rows(P1)
    fib["s"] = dict(c0=c0, w0=w0, s0=s0, c1=c1, w1=w1, s1=s1, tg=TG, cid=CID, held=held)
    WS = float(os.environ.get("WS", "1")); tr = ~held; n = tr.sum(); r = np.arange(nrow, nrow + n)
    rows.append(np.repeat(r, 16)); cols.append(np.concatenate([c1[tr], c0[tr]], 1).ravel()); vals.append(np.concatenate([w1[tr], -w0[tr]], 1).ravel())
    rhs.append(TG[tr] - (w1[tr] * s1[tr]).sum(1) + (w0[tr] * s0[tr]).sum(1)); wts.append(WS * RW[tr]); kind.append(np.full(n, 7, np.int8)); nrow += n
    say(f"ridge sheets: {len(np.unique(CID))} sheets, {len(CID)} pairs ({held.mean():.0%} held out), weight {WS}")
nfib_end = nrow
# anchor
m = np.isfinite(Sb).ravel(); r = np.arange(nrow, nrow + m.sum())
rows.append(r); cols.append(np.nonzero(m)[0]); vals.append(np.ones(m.sum())); rhs.append(Sb.ravel()[m]); wts.append(np.full(m.sum(), WA)); kind.append(np.full(m.sum(), 5, np.int8)); nrow += m.sum()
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
# preconditioner: the unit-weight Laplacian of the polar grid (+ alpha): FFT along theta (periodic), DCT along z, a
# tridiagonal solve along rho for every (k_theta, k_z) mode (Ghiglia-Romero style PCG for weighted phase unwrapping)
from scipy.fft import rfft, irfft, dct, idct
ALPHA = WA ** 2
lt = 2 - 2 * np.cos(2 * np.pi * np.arange(NT // 2 + 1) / NT); lz = 2 - 2 * np.cos(np.pi * np.arange(NZ) / NZ)
dR = np.full(NR, 2.0); dR[0] = dR[-1] = 1.0   # Neumann 1D Laplacian along rho: diag, off-diag -1
def precond(r):
    R = r.reshape(NZ, NT, NR)
    Rh = rfft(dct(R, type=2, axis=0, norm="ortho"), axis=1)   # [NZ][NT/2+1][NR] complex
    lam = (lz[:, None] + lt[None, :])[..., None] + ALPHA
    a = -np.ones(NR); bdiag = dR[None, None, :] + lam; c = -np.ones(NR)
    # Thomas algorithm along the last axis, vectorised over modes
    cp = np.empty(Rh.shape, np.float64); dp = np.empty(Rh.shape, np.complex128)
    cp[..., 0] = c[0] / bdiag[..., 0]; dp[..., 0] = Rh[..., 0] / bdiag[..., 0]
    for i in range(1, NR):
        m = bdiag[..., i] - a[i] * cp[..., i - 1]
        cp[..., i] = c[i] / m; dp[..., i] = (Rh[..., i] - a[i] * dp[..., i - 1]) / m
    X = np.empty_like(dp); X[..., -1] = dp[..., -1]
    for i in range(NR - 2, -1, -1): X[..., i] = dp[..., i] - cp[..., i] * X[..., i + 1]
    return idct(irfft(X, n=NT, axis=1), type=2, axis=0, norm="ortho").ravel()
def pcg(M, rhs, x, tol, maxit):
    r = rhs - M @ x; z = precond(r); p = z.copy(); rz = r @ z; n0 = np.linalg.norm(rhs)
    for k in range(maxit):
        q = M @ p; al = rz / (p @ q); x = x + al * p; r = r - al * q
        rn = np.linalg.norm(r) / n0
        if rn < tol: return x, k + 1
        z = precond(r); rz2 = r @ z; p = z + (rz2 / rz) * p; rz = rz2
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
# IRLS
w = w0.copy()
for it in range(int(os.environ.get("NIT", "4"))):
    Wd = sp.diags(w ** 2)
    M = (A.T @ Wd @ A).tocsr(); rr = A.T @ (w ** 2 * b)
    dg = M.diagonal(); dg[dg == 0] = 1
    pre = sp.diags(1 / dg)
    if os.environ.get("AMG", "0") == "1":
        import pyamg
        ta = time.time(); ml = pyamg.smoothed_aggregation_solver(M, symmetry="symmetric", max_coarse=2000); pre = ml.aspreconditioner(cycle="V")
        say(f"  AMG setup {time.time() - ta:.0f} s, {len(ml.levels)} levels")
    if RIDGE:
        v = Ar @ x; off = np.angle(np.mean(np.exp(2j * np.pi * v))) / (2 * np.pi); tgt = np.round(v - off) + off
        dw = np.where(np.abs(v - tgt) < 0.3, WR ** 2, 0.0)
        M = (M + Ar.T @ sp.diags(dw) @ Ar).tocsr(); rr = rr + Ar.T @ (dw * tgt)
    tc = time.time(); x, info = pcg(M, rr, x, float(os.environ.get("RTOL", "1e-6")), int(os.environ.get("CGIT", "300"))); say(f"  pcg {info} iterations, {time.time() - tc:.0f} s")
    res = A @ x - b
    eps = np.where(K < 3, 0.05, 0.1)
    w = w0 * np.where((K == 5) | (K == 8), 1.0, 1 / np.sqrt(np.maximum(np.abs(res), eps) / eps))   # L1 on gradients, Huber-ish on fibres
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
