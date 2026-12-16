"""synth.py OUTDIR: synthetic mega-wsm tiles of an Archimedean spiral scroll (pitch 40 box voxels per turn, umbilicus drifting in
z), each tile's phase the local sheet index (U - theta/2 pi with theta continuous inside the tile) times a random sign plus a random
offset, band from the distance to the nearest sheet. Truth: U = r / pitch. For checking uw sync / uw wraps end to end."""
import sys, os, numpy as np
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
NZ, NY, NX, S, OV, P = 512, 1200, 1200, 192, 38, 40.0
def org(n, st=S - OV):
    p = list(range(0, n - S + 1, st)); last = n - S
    if p[-1] < last:
        if last % 2: last += 1
        if last < n: p.append(last)
    return p
O = [org(n) for n in (NZ, NY, NX)]
rng = np.random.default_rng(1)
H = S // 2
lines = [f"# idx gz gy gx oz oy ox (side {S}, overlap {OV}, crop {NZ} {NY} {NX}, org 0 0 0)"]
def umb(z): return 600 + 0.05 * (z - 256), 610 - 0.03 * (z - 256)
for iz, oz in enumerate(O[0]):
    for iy, oy in enumerate(O[1]):
        for ix, ox in enumerate(O[2]):
            idx = (iz * len(O[1]) + iy) * len(O[2]) + ix
            z, y, x = np.meshgrid(oz + 2 * np.arange(H) + 0.5, oy + 2 * np.arange(H) + 0.5, ox + 2 * np.arange(H) + 0.5, indexing="ij")
            uy, ux = umb(z)
            r = np.hypot(y - uy, x - ux)
            cy, cx = umb(oz + 96); tc = np.arctan2(oy + 96 - cy, ox + 96 - cx)
            th = np.arctan2(y - uy, x - ux); th = tc + (th - tc + np.pi) % (2 * np.pi) - np.pi
            k = r / P - th / (2 * np.pi)
            fg = r < 560
            if not fg.any(): continue
            s = rng.choice([-1, 1]); off = rng.uniform(-3, 3)
            phi = (s * k + off).astype(np.float32)
            dist = np.abs(k - np.round(k)) * P
            band = np.clip(255 * np.exp(-(dist / 3) ** 2), 0, 255).astype(np.uint8) * fg
            with open(f"{out}/t{idx:07d}.bin", "wb") as f:
                f.write(phi.tobytes()); f.write(band.astype(np.uint8).tobytes()); f.write(fg.astype(np.uint8).tobytes())
            lines.append(f"{idx}\t{iz}\t{iy}\t{ix}\t{oz}\t{oy}\t{ox}")
open(f"{out}/tiles.tsv", "w").write("\n".join(lines) + "\n")
print(len(lines) - 1, "tiles")
