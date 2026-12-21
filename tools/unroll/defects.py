"""defects.py PHASE.npy PZ0 UMB OUTDIR [STRIDE]: sheet-switch detection on a winding-phase slab (uw sync --i16 half-res, phslab.py).
Phase phi in turns. A correct turn labelling is single-valued with |d phi| < 0.5 between neighbours along the sheet direction
and the fractional part smooth. Measures, every slice (xy) and on xz / yz planes every STRIDE:
  residues: sum of wrap(d phi) around each 2x2 plaquette (wrap to [-0.5, 0.5)): +-1 = a phase vortex (a sheet ends, forks or
            merges there: every label seam must end on one), 0 elsewhere;
  jumps:    edges where |d phi| >= 0.5 (round(d phi) != 0): the label seams (a sheet switch where they are not the scroll's own
            turn step);
  holonomy: sum of wrap(d phi) around circles about the umbilicus (radius 40 .. 660 half-res vox): must be exactly +-1 turn
            for a spiral; 0 or 2 = a defect inside the circle.
Writes OUTDIR/res_xy.npy (int8 [nz][H-1][W-1]), jump_xy.npy (uint8 bits 1 = y edge, 2 = x edge), holo.tsv, summary.txt."""
import sys, os, numpy as np
a = sys.argv
P = np.load(a[1]); pz0 = int(a[2]); U = np.loadtxt(a[3]); out = a[4]; ST = int(a[5]) if len(a) > 5 else 64
os.makedirs(out, exist_ok=True)
nz, H, W = P.shape
phi = P.astype(np.float32) / 128; phi[P == -32768] = np.nan
def wrap(d): return d - np.round(d)
def res2(f):   # residues of a 2D field, last two axes
    dy = wrap(np.diff(f, axis=-2)); dx = wrap(np.diff(f, axis=-1))
    r = dx[..., :-1, :] + dy[..., :, 1:] - dx[..., 1:, :] - dy[..., :, :-1]
    return np.where(np.isfinite(r), np.round(r), 0).astype(np.int8)
R = np.zeros((nz, H - 1, W - 1), np.int8); J = np.zeros((nz, H, W), np.uint8)
for k in range(nz):
    R[k] = res2(phi[k])
    dy = np.abs(np.diff(phi[k], axis=0)) >= 0.5; dx = np.abs(np.diff(phi[k], axis=1)) >= 0.5
    J[k, :-1] |= dy.astype(np.uint8); J[k, :, :-1] |= (dx.astype(np.uint8) << 1)
np.save(f"{out}/res_xy.npy", R); np.save(f"{out}/jump_xy.npy", J)
# xz / yz planes
rxz = sum(int(np.abs(res2(phi[:, y, :])).sum()) for y in range(0, H, ST)); ryz = sum(int(np.abs(res2(phi[:, :, x])).sum()) for x in range(0, W, ST))
nxz = sum(int(np.isfinite(phi[:, y, :]).sum()) for y in range(0, H, ST)); nyz = sum(int(np.isfinite(phi[:, :, x]).sum()) for x in range(0, W, ST))
# z jumps
jz = np.abs(np.diff(phi, axis=0)) >= 0.5; nzj = int(np.nansum(jz)); nzv = int(np.isfinite(np.diff(phi, axis=0)).sum())
# holonomy about the umbilicus
from scipy.ndimage import map_coordinates
NT = 4096; th = np.linspace(-np.pi, np.pi, NT + 1)
radii = np.arange(40, 680, 20)
hol = []
for k in range(0, nz, 8):
    z = 2 * (pz0 + k); uy, ux = np.interp(z, U[:, 0], U[:, 1]) / 2, np.interp(z, U[:, 0], U[:, 2]) / 2
    row = []
    for r in radii:
        yy = uy + r * np.sin(th); xx = ux + r * np.cos(th)
        v = map_coordinates(phi[k], [yy, xx], order=0, mode="constant", cval=np.nan)[:-1]
        f = np.isfinite(v)
        if f.mean() < 0.9: row.append(np.nan); continue
        w = v[f]; gaps = np.diff(np.nonzero(f)[0])   # close the loop over the valid samples (gaps bridged)
        row.append(np.nan if gaps.size and gaps.max() > NT // 90 else float(np.sum(wrap(np.diff(np.append(w, w[0]))))))
    hol.append((k, row))
with open(f"{out}/holo.tsv", "w") as f:
    f.write("slice\t" + "\t".join(f"r{r}" for r in radii) + "\n")
    for k, row in hol: f.write(f"{k}\t" + "\t".join("nan" if np.isnan(x) else f"{x:.2f}" for x in row) + "\n")
H_all = np.array([x for _, row in hol for x in row]); H_all = H_all[np.isfinite(H_all)]
nv = int(np.isfinite(phi).sum())
s = (f"slab {nz} x {H} x {W}, {nv} voxels with phase\n"
     f"xy residues {int((R != 0).sum())} ({int((R > 0).sum())} +, {int((R < 0).sum())} -), per Mvox {1e6 * (R != 0).sum() / nv:.1f}\n"
     f"xy label seams (|dphi| >= 0.5 edges) {int((J & 1).astype(bool).sum() + (J & 2).astype(bool).sum())}\n"
     f"z seams {nzj} of {nzv} z edges ({nzj / max(nzv, 1):.4%})\n"
     f"xz residues {rxz} per Mvox {1e6 * rxz / max(nxz, 1):.1f}; yz residues {ryz} per Mvox {1e6 * ryz / max(nyz, 1):.1f} (planes every {ST})\n"
     f"holonomy about the umbilicus (circles r 40..660 half-res, every 8th slice): {len(H_all)} loops, "
     f"round(h) counts {dict(zip(*np.unique(np.round(H_all).astype(int), return_counts=True)))}\n")
open(f"{out}/summary.txt", "w").write(s); print(s)
