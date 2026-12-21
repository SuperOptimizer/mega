"""ridgesheets.py CTARRAY UMB Z0 Y0 X0 D H W OUT [S_LIST]: CT-led ridge sheets and per-sheet psi constancy.
Per CT slice (every ZS-th, ZS=2) rays from the umbilicus (NTR=2048 angles from the cut, r 10..RMAX at 1 vox) give ridge points (smoothed
profile maxima above Otsu, prominence >= 10, parabolic sub-voxel). Ridges are linked to the mutual-nearest ridge in the next angle
(|dr| <= 1.5) and the next slice (same angle, |dr| <= 2); connected components of >= MINPTS points are ridge sheets (one physical sheet
face each, unless two sheets touch). Writes OUT/sheets.npz: per point z y x (scan), t (angle index), r, comp; links (theta / z).
Scoring (each S_LIST item NAME=KIND:PATH[:PZ0], KIND phi = phisolve OUTDIR (S.npy + grid.txt), sync = phase .npy at half res + pz0):
psi = S - hand theta'/2pi (= the sheet's phase), per link the step |wrap(dpsi)| (> 0.25 turn: a switch across that link), per component
the circular spread of psi in vox (pitch PITCH), for all components and for the 20% held out (component id hash), size-weighted.
Also writes OUT/links_<NAME>.npz (link pairs, phi residual) for the first S given, and OUT/rows.npz: decimated same-sheet pairs
(4 angle steps / 2 slices apart along mutual-nearest links) with their unwrapped dtheta, for phisolve SHEETS=."""
import sys, os, subprocess, numpy as np, time
from scipy.ndimage import map_coordinates, gaussian_filter1d, maximum_filter1d, minimum_filter1d
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
a = sys.argv; CTA, U = a[1], np.loadtxt(a[2]); BZ, BY, BX, BD, BH, BW = map(int, a[3:9]); out = a[9]; os.makedirs(out, exist_ok=True)
SL = a[10:]
NTR = int(os.environ.get("NTR", "2048")); ZS = int(os.environ.get("ZS", "2")); RMAX = float(os.environ.get("RMAX", "980"))
MINPTS = int(os.environ.get("MINPTS", "300")); HAND = float(os.environ.get("HAND", "-1")); PITCH = float(os.environ.get("PITCH", "21.7"))
CUT = np.radians(float(os.environ.get("CUTDEG", "0")))
t0 = time.time()
def say(s): print(f"{s} ({time.time() - t0:.0f} s)", flush=True)
def umb(z): return np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2])
if not os.path.exists(f"{out}/sheets.npz"):
    f = f"{out}/_ct.u8"
    subprocess.run([os.environ.get("VOLWARP", "nwc/build/examples/volwarp"), "dump", CTA, str(BZ), str(BY), str(BX), str(BD), str(BH), str(BW), f], check=True, capture_output=True)
    CT = np.fromfile(f, np.uint8).reshape(BD, BH, BW).astype(np.float32); os.remove(f)
    hist, be = np.histogram(CT[CT > 0], 128); c_ = (be[:-1] + be[1:]) / 2; w1 = np.cumsum(hist); m1 = np.cumsum(hist * c_)
    thr = c_[np.argmax((m1 * w1[-1] - m1[-1] * w1) ** 2 / np.maximum(w1 * (w1[-1] - w1), 1))]
    RMIN = float(os.environ.get("RMIN", "0")); rr = np.arange(10, RMAX, 1.0); th = CUT + np.arange(NTR) * 2 * np.pi / NTR
    ZI, TI, RR = [], [], []
    zsl = np.arange(0, BD, ZS)
    for k, zl in enumerate(zsl):
        z = BZ + zl; uy, ux = umb(z)
        yy = uy + rr[None] * np.sin(th)[:, None] - BY; xx = ux + rr[None] * np.cos(th)[:, None] - BX
        inside = (yy >= 0) & (yy < BH - 1) & (xx >= 0) & (xx < BW - 1)
        prof = map_coordinates(CT[zl], [yy.ravel(), xx.ravel()], order=1, mode="constant", cval=0).reshape(yy.shape)
        sm = gaussian_filter1d(prof, 1.5, axis=1)
        pk = (sm == maximum_filter1d(sm, 5, axis=1)) & (sm > thr) & (sm - minimum_filter1d(sm, 9, axis=1) >= 10) & inside
        pk[:, 0] = pk[:, -1] = False
        pk[:, rr < RMIN] = False
        it, ir = np.nonzero(pk)
        l, c, r_ = sm[it, ir - 1], sm[it, ir], sm[it, ir + 1]; den = l - 2 * c + r_
        sub = np.where(den < 0, 0.5 * (l - r_) / np.where(den < 0, den, -1), 0).clip(-0.5, 0.5)
        ZI.append(np.full(len(it), k, np.int32)); TI.append(it.astype(np.int32)); RR.append((rr[ir] + sub).astype(np.float32))
    del CT
    ZI, TI, RR = map(np.concatenate, (ZI, TI, RR)); n = len(ZI)
    say(f"ridge points: {n} over {len(zsl)} slices x {NTR} angles (Otsu {thr:.0f})")
    # sort by (z, t, r); key for neighbour search
    o = np.lexsort((RR, TI, ZI)); ZI, TI, RR = ZI[o], TI[o], RR[o]
    key = (ZI.astype(np.float64) * NTR + TI) * 4096 + RR
    AMB = float(os.environ.get("AMB", "0"))   # > 0: no link when a second ridge of the neighbour column lies within AMB of r (a junction)
    def nearest(zn, tn, rq, tol):   # nearest point in column (zn, tn) to radius rq, within tol; -1 if none (or ambiguous)
        q = (zn.astype(np.float64) * NTR + tn) * 4096 + rq; i = np.searchsorted(key, q)
        best = np.full(len(q), -1); bd = np.full(len(q), np.inf); cnt = np.zeros(len(q), int)
        for j in (i - 2, i - 1, i, i + 1):
            jj = np.clip(j, 0, n - 1); okc = (j >= 0) & (j < n) & (ZI[jj] == zn) & (TI[jj] == tn); d = np.abs(RR[jj] - rq)
            cnt += okc & (d <= max(AMB, tol))
            b = okc & (d <= tol) & (d < bd) & (j >= i - 1) & (j <= i); best[b] = jj[b]; bd[b] = d[b]
        if AMB > 0: best[cnt > 1] = -1
        return best
    idx = np.arange(n)
    # theta links (with wrap at the cut: t NTR-1 -> 0)
    TOLT = float(os.environ.get("TOLT", "1.5")); TOLZ = float(os.environ.get("TOLZ", "2.0")); RMIN = float(os.environ.get("RMIN", "0"))
    fw = nearest(ZI, (TI + 1) % NTR, RR, TOLT); bw = nearest(ZI, (TI - 1) % NTR, RR, TOLT)
    mt = (fw >= 0) & (bw[np.maximum(fw, 0)] == idx)
    zv = ZI + 1 < len(zsl)
    fz = np.full(n, -1); fz[zv] = nearest(ZI[zv] + 1, TI[zv], RR[zv], TOLZ)
    bz = np.full(n, -1); zb = ZI > 0; bz[zb] = nearest(ZI[zb] - 1, TI[zb], RR[zb], TOLZ)
    mz = (fz >= 0) & (bz[np.maximum(fz, 0)] == idx)
    zlink = np.where(mz, fz, -1)
    if os.environ.get("NOZ", "0") == "1": mz[:] = False   # 2-D ridge curves per slice (no z links)
    say(f"links: theta {mt.sum()} ({mt.mean():.1%} of points), z {mz.sum()} ({mz.mean():.1%})")
    succ_t = np.where(mt, fw, -1); succ_z = np.where(mz, fz, -1)
    e0 = np.r_[idx[mt], idx[mz]]; e1 = np.r_[fw[mt], fz[mz]]
    nc, lab = connected_components(sp.coo_matrix((np.ones(len(e0)), (e0, e1)), shape=(n, n)), directed=False)
    sz = np.bincount(lab); keep = sz[lab] >= MINPTS
    # relabel kept components by size
    big = np.nonzero(sz >= MINPTS)[0]; big = big[np.argsort(-sz[big])]; rl = np.full(nc, -1); rl[big] = np.arange(len(big)); comp = rl[lab]
    say(f"components >= {MINPTS} points: {len(big)}, holding {keep.mean():.1%} of ridge points; largest {sz[big[:5]].tolist()}; "
        f"p50 size {int(np.median(sz[big]))}")
    zsc = (BZ + np.arange(0, BD, ZS))[ZI].astype(np.float32); thv = CUT + TI * 2 * np.pi / NTR
    uy, ux = umb(zsc); ysc = (uy + RR * np.sin(thv)).astype(np.float32); xsc = (ux + RR * np.cos(thv)).astype(np.float32)
    np.savez_compressed(f"{out}/sheets.npz", z=zsc, y=ysc, x=xsc, t=TI, r=RR, zi=ZI, comp=comp, succ_t=succ_t, succ_z=succ_z, zlink=zlink, ntr=NTR)
Z = np.load(f"{out}/sheets.npz"); zsc, TI, RR, comp, succ_t, succ_z, ZI = Z["z"], Z["t"], Z["r"], Z["comp"], Z["succ_t"], Z["succ_z"], Z["zi"]
n = len(zsc); ncomp = comp.max() + 1; thp = TI * 2 * np.pi / NTR
held_c = (np.arange(ncomp) * 2654435761 % 2**32) % 5 == 0
# links inside kept components
lt = (succ_t >= 0) & (comp >= 0); lz = (succ_z >= 0) & (comp >= 0)
L0 = np.r_[np.nonzero(lt)[0], np.nonzero(lz)[0]]; L1 = np.r_[succ_t[lt], succ_z[lz]]
dth = np.r_[np.full(lt.sum(), 2 * np.pi / NTR), np.zeros(lz.sum())]
def psi_of(kind, path, pz0):
    if kind == "phi":
        S = np.load(f"{path}/S.npy", mmap_mode="r"); g = open(f"{path}/grid.txt").read().split()
        ZA, ZB, DZ, NT, DR = int(g[1]), int(g[2]), int(g[3]), int(g[5]), float(g[7]); hand = float(g[11])
        fz = np.clip((zsc - ZA) / DZ, 0, S.shape[0] - 1.001); ft = thp / (2 * np.pi) * NT; fr = np.clip(RR / DR, 0, S.shape[2] - 1.001)
        Sp = np.concatenate([np.asarray(S), np.asarray(S[:, :1])], axis=1)   # S is continuous across the cut: theta wraps periodically
        v = map_coordinates(Sp, [fz, ft, fr], order=1, mode="nearest")
        return v - hand * thp / (2 * np.pi), hand
    P = np.load(path, mmap_mode="r")
    k = np.clip(np.round(zsc / 2).astype(int) - pz0, 0, P.shape[0] - 1); uy, ux = umb(zsc)
    yi = np.round(Z["y"] / 2).astype(int); xi = np.round(Z["x"] / 2).astype(int)
    v = np.full(n, np.nan)
    for kk in np.unique(k):
        m = k == kk; sl = np.asarray(P[kk]); ok = (yi[m] >= 0) & (yi[m] < sl.shape[0]) & (xi[m] >= 0) & (xi[m] < sl.shape[1])
        vv = np.full(m.sum(), np.nan); q = sl[yi[m][ok], xi[m][ok]]; vv[ok] = np.where(q == -32768, np.nan, q / 128.0); v[m] = vv
    return v, HAND
wrap = lambda d: d - np.round(d)
for item in SL:
    name, spec = item.split("=", 1); parts = spec.split(":"); kind, path = parts[0], parts[1]; pz0 = int(parts[2]) if len(parts) > 2 else 0
    psi, hand = psi_of(kind, path, pz0)
    step = wrap(psi[L1] - psi[L0]); okl = np.isfinite(step); cl = comp[L0]
    sw = np.abs(step) > 0.25
    out_ = []
    for tag, cm in (("all", np.ones(ncomp, bool)), ("held-out", held_c)):
        mpt = (comp >= 0) & cm[np.maximum(comp, 0)] & np.isfinite(psi)
        e = np.exp(2j * np.pi * psi[mpt]); c = comp[mpt]
        re = np.bincount(c, e.real, ncomp); im_ = np.bincount(c, e.imag, ncomp); cnt = np.bincount(c, minlength=ncomp)
        mean = np.angle(re + 1j * im_) / (2 * np.pi)
        dev = wrap(psi[mpt] - mean[c]) * PITCH
        ml = okl & cm[cl]
        out_.append(f"{tag}: psi spread RMS {np.sqrt(np.mean(dev ** 2)):.2f} vox, |dev| p50 {np.median(np.abs(dev)):.2f}, within 2 vox {(np.abs(dev) < 2).mean():.1%}; "
                    f"link switches (>1/4 turn) {sw[ml].mean():.2%} of {ml.sum()} links; comps with >1% switched links "
                    f"{(np.bincount(cl[ml & sw], minlength=ncomp)[cm] > 0.01 * np.maximum(np.bincount(cl[ml], minlength=ncomp)[cm], 1)).mean():.1%}")
    print(f"{name}: " + "\n   ".join(out_), flush=True)
    if not os.path.exists(f"{out}/rows.npz"):
        # same-sheet rows for phisolve: pairs 4 angle steps / 2 slices apart along mutual-nearest links, minus links this phi calls switches
        bad = np.zeros(n, bool); bad[L0[sw & okl]] = True
        def hop(succ, k):
            p = np.arange(n); okp = np.ones(n, bool)
            for _ in range(k):
                nx = succ[np.maximum(p, 0)]; okp &= (nx >= 0) & ~bad[np.maximum(p, 0)]; p = np.where(okp, nx, -1)
            return p, okp
        pt, ot = hop(succ_t, 4); pz, oz = hop(succ_z, 2)
        selt = ot & (TI % 4 == 0) & (comp >= 0); selz = oz & (TI % 4 == 0) & (comp >= 0)
        P0 = np.r_[np.nonzero(selt)[0], np.nonzero(selz)[0]]; P1 = np.r_[pt[selt], pz[selz]]
        DT = np.r_[np.full(selt.sum(), 4 * 2 * np.pi / NTR), np.zeros(selz.sum())]
        q = lambda i: np.stack([zsc[i], Z["y"][i], Z["x"][i]], 1).astype(np.float32)
        np.savez_compressed(f"{out}/rows.npz", p0=q(P0), p1=q(P1), dth=DT.astype(np.float32), cid=comp[P0].astype(np.int32))
        print(f"rows.npz: {len(P0)} same-sheet pairs (theta {selt.sum()}, z {selz.sum()}), switch links under {name} removed", flush=True)
