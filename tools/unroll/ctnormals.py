"""ctnormals.py CT_LEVEL_DIR UMB OUT.npz [ZA ZB DZ NT DR RMAX]: where a sheet through each node of phisolve's polar grid goes, from the CT alone.
Structure tensor (gradient at sigma 1.2, averaged at sigma 3 voxels); its main axis is the sheet normal n. dt: the change of rho that keeps to
the sheet over one theta' step, dz: over one z step (the umbilicus's own move included), the mean of the slope here and where it leads;
c: 0..1, how planar the tensor is x how strong it is against the median of the nodes in papyrus. Z0CT, Z1CT: the slices that exist (edges replicated).
SC (1): CT voxels per scan-level voxel (2: the level twice as fine), SG, SI: the two sigmas in CT voxels. VOLWARP = the volwarp binary; CUTDEG as phisolve."""
import sys, os, subprocess, tempfile, numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from multiprocessing import get_context
a = sys.argv; CT, U, OUT = a[1], np.loadtxt(a[2]), a[3]; ZA, ZB, DZ, NT = (int(a[4 + i]) if len(a) > 4 + i else v for i, v in enumerate((3072, 3192, 8, 1024))); DR, RMAX = (float(a[8 + i]) if len(a) > 8 + i else v for i, v in enumerate((3., 990.)))
Z0, Z1 = int(os.environ.get("Z0CT", ZA - 12)), int(os.environ.get("Z1CT", ZB + 12)); CUT = np.radians(float(os.environ.get("CUTDEG", "0"))); zs = np.arange(ZA, ZB + 1, DZ); NR = int(RMAX / DR) + 1; rho = np.arange(NR) * DR; th = CUT + np.arange(NT) * 2 * np.pi / NT
um = np.stack([np.interp(zs, U[:, 0], U[:, k]) for k in (1, 2)], 1); lo = np.floor(um.min(0) - RMAX - 20).astype(int); hi = np.ceil(um.max(0) + RMAX + 20).astype(int); lo = np.maximum(lo, 0)
sn, cs = np.sin(th)[:, None], np.cos(th)[:, None]; YY = um[:, 0][:, None, None] + rho * sn; XX = um[:, 1][:, None, None] + rho * cs; ZI = np.broadcast_to(np.arange(len(zs))[:, None, None], YY.shape)
SC = int(os.environ.get("SC", "1")); SG, SI = float(os.environ.get("SG", "1.2")), float(os.environ.get("SI", "3")); YY, XX, zc = YY * SC, XX * SC, zs * SC; lo, hi, Z0, Z1 = lo * SC, hi * SC, Z0 * SC, Z1 * SC; B = 256; PAD = int(4 * (SG + SI)) + 2; HZ = PAD
def block(yx):
    y, x = yx; m = (YY >= y) & (YY < y + B) & (XX >= x) & (XX < x + B)
    if not m.any(): return None
    y0, x0 = max(y - PAD, lo[0]), max(x - PAD, lo[1]); out = []
    for iz in np.unique(ZI[m]):   # (a slab of slices about each z node)
        k = m & (ZI == iz); a_, b_ = max(zc[iz] - HZ, Z0), min(zc[iz] + HZ + 1, Z1); out.append((np.nonzero(k),) + slab(k, a_, b_, y, x, y0, x0, iz))
    return out
def slab(m, a_, b_, y, x, y0, x0, iz):
    V = np.asarray(C[a_ - Z0:b_ - Z0, y0 - lo[0]:y + B + PAD - lo[0], x0 - lo[1]:x + B + PAD - lo[1]], np.float32)
    g = [gaussian_filter(V, SG, order=[int(i == k) for i in range(3)], mode="nearest") for k in range(3)]; c = [np.full(m.sum(), zc[iz] - a_), YY[m] - y0, XX[m] - x0]; J = np.zeros((m.sum(), 3, 3), np.float32)
    for i in range(3):
        for j in range(i, 3): J[:, i, j] = J[:, j, i] = map_coordinates(gaussian_filter(g[i] * g[j], SI, mode="nearest"), c, order=1, mode="nearest")
    w, v = np.linalg.eigh(J); return v[:, :, 2].astype(np.float32), w[:, 2], (w[:, 2] - w[:, 1]) / (w[:, 2] + 1e-6)
with tempfile.TemporaryDirectory(dir=os.path.dirname(OUT) or ".") as td:
    sz = [Z1 - Z0, *(hi - lo)]; subprocess.run([os.environ["VOLWARP"], "dump", CT, str(Z0), *map(str, lo), *map(str, sz), f"{td}/c"], check=True, capture_output=True); C = np.memmap(f"{td}/c", np.uint8, "r", shape=tuple(sz))
    n = np.zeros(YY.shape + (3,), np.float32); n[..., 1] = 1; l1 = np.zeros(YY.shape, np.float32); pl = l1.copy()
    with get_context("fork").Pool(int(os.environ.get("NP", "8"))) as pool:
        for r in pool.imap_unordered(block, [(y, x) for y in range(lo[0], hi[0], B) for x in range(lo[1], hi[1], B)]):
            for q in r or []: n[q[0]], l1[q[0]], pl[q[0]] = q[1:]
nr = n[..., 1] * sn + n[..., 2] * cs; nt = n[..., 1] * cs - n[..., 2] * sn; f = np.abs(nr) > .3; nr = np.where(f, nr, 1)
st = np.where(f, -nt / nr, 0) * rho * 2 * np.pi / NT; du = np.diff(um, axis=0, append=um[-1:]); sz_ = np.where(f, -(n[..., 0] * DZ + n[..., 1] * du[:, 0, None, None] + n[..., 2] * du[:, 1, None, None]) / nr, 0)
c = pl * l1 / (l1 + np.median(l1[l1 > np.percentile(l1, 40)])) * f
def lead(s, ax):   # Heun: the slope where the first guess leads, one step on
    T = np.roll(s, -1, 1) if ax == 1 else np.concatenate([s[1:], s[-1:]], 0); q = np.clip((rho + s) / DR, 0, NR - 1.001); i = q.astype(int); w = q - i; return .5 * (s + (1 - w) * np.take_along_axis(T, i, 2) + w * np.take_along_axis(T, i + 1, 2))
np.savez(OUT, dt=lead(st, 1).astype(np.float32), dz=lead(sz_, 0).astype(np.float32), c=c.astype(np.float32)); print(f"nodes {c.size}: c p10/50/90 {np.percentile(c, [10, 50, 90]).round(2)}, steep (dropped) {1 - f.mean():.1%}; |dt| p50/95 {np.percentile(abs(st[f]), [50, 95]).round(2)}, |dz| {np.percentile(abs(sz_[f]), [50, 95]).round(2)} vox")
