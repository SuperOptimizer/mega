"""switchpanel.py SHEETS.npz SWJ.npz PHIDIR CTARRAY UMB Z0 Y0 X0 D H W OUT.png [N]: one row per switch (the N with the most junction
links): left, the CT slice with the most junction links, unrolled to polar (angle across, radius up) around the junction; right, the
(z, r) section at the junction's angle. Overlays: this sheet's ridges on its majority turn (green) and on the other turn (red), the
junction ends (yellow x), and phi's contours psi = the sheet's median + k (cyan: where phi says this sheet's turns lie)."""
import sys, os, subprocess, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
a = sys.argv; Z = np.load(a[1]); J = np.load(a[2]); d = a[3]; CTA = a[4]; U = np.loadtxt(a[5]); BZ, BY, BX, BD, BH, BW = map(int, a[6:12])
out = a[12]; N = int(a[13]) if len(a) > 13 else 5
S = np.load(f"{d}/S.npy"); g = open(f"{d}/grid.txt").read().split(); ZA, DZ, NT, DR, hand = int(g[1]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
Sp = np.concatenate([S, S[:, :1]], 1)
def Sat(z, th, r):
    return map_coordinates(Sp, [np.clip((z - ZA) / DZ, 0, S.shape[0] - 1.001), np.mod(th, 2 * np.pi) / (2 * np.pi) * NT, np.clip(r / DR, 0, S.shape[2] - 1.001)], order=1, mode="nearest")
f = os.path.splitext(out)[0] + "_ct.u8"
subprocess.run([os.environ.get("VOLWARP", "nwc/build/examples/volwarp"), "dump", CTA, str(BZ), str(BY), str(BX), str(BD), str(BH), str(BW), f], check=True, capture_output=True)
CT = np.fromfile(f, np.uint8).reshape(BD, BH, BW).astype(np.float32); os.remove(f)
umb = lambda z: (np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2]))
NTR = int(Z["ntr"]); thp = Z["t"] * 2 * np.pi / NTR; c = Z["comp"]
psi = Sat(Z["z"], thp, Z["r"]) - hand * Z["tug"] / NTR
jc, j0 = J["jc"], J["j0"]; ks, cn = np.unique(jc, return_counts=True); top = ks[np.argsort(-cn)][:N]
verd = dict(zip(J["sheet"].tolist(), J["verdict"].tolist()))
fig, ax = plt.subplots(N, 2, figsize=(16, 4.2 * N), gridspec_kw=dict(width_ratios=[2, 1]))
for row, k in enumerate(top):
    m = np.nonzero(c == k)[0]; med = np.median(psi[m]); o = np.round(psi[m] - med).astype(int)
    jj = j0[jc == k]; zs, cz = np.unique(Z["zi"][jj], return_counts=True); zi = zs[np.argmax(cz)]; z = float(Z["z"][jj][Z["zi"][jj] == zi][0])
    tj = np.angle(np.mean(np.exp(1j * thp[jj]))); rj = np.median(Z["r"][jj])
    # polar slice: angle tj +- 30 deg, r rj +- 70
    th = tj + np.radians(np.linspace(-30, 30, 600)); r = np.linspace(max(rj - 70, 5), rj + 70, 281)
    uy, ux = umb(z); TH, R = np.meshgrid(th, r)
    img = map_coordinates(CT[int(round(z - BZ))], [uy + R * np.sin(TH) - BY, ux + R * np.cos(TH) - BX], order=1, cval=0)
    ps = Sat(np.full(TH.shape, z), TH, R) - hand * np.mod(TH, 2 * np.pi) / (2 * np.pi)
    A = ax[row, 0]; ext = [-30, 30, r[0], r[-1]]
    A.imshow(img, origin="lower", cmap="gray", extent=ext, aspect="auto")
    lv = np.arange(np.floor(ps.min() - med) - 1, np.ceil(ps.max() - med) + 2) + med
    A.contour(np.degrees(TH - tj), R, ps, levels=np.sort(lv), colors="cyan", linewidths=0.8)
    ms = m[(Z["zi"][m] == zi)]; os_ = np.round(psi[ms] - med).astype(int); dth = np.degrees(np.angle(np.exp(1j * (thp[ms] - tj))))
    A.scatter(dth[os_ == 0], Z["r"][ms][os_ == 0], s=2, c="lime"); A.scatter(dth[os_ != 0], Z["r"][ms][os_ != 0], s=2, c="red")
    jz = jj[Z["zi"][jj] == zi]; A.scatter(np.degrees(np.angle(np.exp(1j * (thp[jz] - tj)))), Z["r"][jz], s=14, marker="x", c="yellow")
    A.set_xlim(-30, 30); A.set_ylim(r[0], r[-1]); A.set_xlabel(f"theta' - {np.degrees(tj) % 360:.0f} deg"); A.set_ylabel("r (vox)")
    A.set_title(f"sheet {k} ({verd.get(int(k), '?')}): slice z {z:.0f}, {len(jj)} junction links; green = majority turn, red = other turn, cyan = phi turns")
    # (z, r) section at angle tj
    zz = np.arange(BZ, BZ + BD); Zg, Rg = np.meshgrid(zz, r, indexing="xy")
    uyz, uxz = umb(zz.astype(float))
    sec = map_coordinates(CT, [Zg - BZ, uyz[None, :] + Rg * np.sin(tj) - BY, uxz[None, :] + Rg * np.cos(tj) - BX], order=1, cval=0)
    pss = Sat(Zg.astype(float), np.full(Zg.shape, tj), Rg) - hand * (np.mod(tj, 2 * np.pi)) / (2 * np.pi)
    B = ax[row, 1]; B.imshow(sec, origin="lower", cmap="gray", extent=[zz[0], zz[-1], r[0], r[-1]], aspect="auto")
    B.contour(Zg, Rg, pss, levels=np.sort(lv), colors="cyan", linewidths=0.8)
    near = m[np.abs(np.degrees(np.angle(np.exp(1j * (thp[m] - tj))))) < 1.0]; on = np.round(psi[near] - med).astype(int)
    B.scatter(Z["z"][near][on == 0], Z["r"][near][on == 0], s=3, c="lime"); B.scatter(Z["z"][near][on != 0], Z["r"][near][on != 0], s=3, c="red")
    B.set_xlabel("z"); B.set_title(f"(z, r) at theta' {np.degrees(tj) % 360:.0f} deg (+-1 deg of ridges)")
plt.tight_layout(); plt.savefig(out, dpi=60); print("wrote", out)
