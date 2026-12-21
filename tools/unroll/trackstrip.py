"""trackstrip.py CHAINS_H Z0 Y0 X0 UMB SOLVE CT_LEVEL_DIR OUT [N] [LAG]: are the traced horizontal fibres on one sheet? N pairs LAG vox apart, one per
chain, half with phi on its turn at both ends (< 1/4), half off by over 1/2, shuffled: per pair the CT straightened along the track (arc right,
the horizontal normal up, +-40 vox, x2). The track is the middle row, marked at the ends and (ticks above) where the chain bridges a gap of over 4 vox.
OUT_k.png without the answers; OUT.txt: the answers. VOLWARP = the volwarp binary."""
import sys, os, subprocess, tempfile, numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter1d
from PIL import Image, ImageDraw
a = sys.argv; F = np.load(a[1]); B0 = np.array(list(map(int, a[2:5]))); U = np.loadtxt(a[5]); d = a[6]; CT = a[7]; OUT = a[8]; N = int(a[9]) if len(a) > 9 else 30; LAG = int(a[10]) if len(a) > 10 else 480; n = LAG // 6
S = np.load(f"{d}/S.npy"); g = open(f"{d}/grid.txt").read().split(); ZA, ZB, DZ, NT, DR, hand = int(g[1]), int(g[2]), int(g[3]), int(g[5]), float(g[7]), float(g[11])
rng = np.random.default_rng(5); cand = ([], []); pts, off = F["pts"].astype(float) + B0, F["off"]
for k in range(len(off) - 1):
    q = pts[off[k]:off[k + 1]]; st = np.linalg.norm(np.diff(q, axis=0), axis=1); L = np.r_[0, np.cumsum(st)]
    if L[-1] < LAG + 6: continue
    s = np.arange(0, L[-1], 6.0); p = np.stack([np.interp(s, L, q[:, i]) for i in range(3)], 1); uy, ux = np.interp(p[:, 0], U[:, 0], U[:, 1]), np.interp(p[:, 0], U[:, 0], U[:, 2])
    th = np.unwrap(np.arctan2(p[:, 1] - uy, p[:, 2] - ux)); r = np.hypot(p[:, 1] - uy, p[:, 2] - ux); ok = (p[:, 0] >= ZA) & (p[:, 0] <= ZB) & (r < DR * (S.shape[2] - 1))
    v = map_coordinates(np.concatenate([S, S[:, :1]], 1), [np.clip((p[:, 0] - ZA) / DZ, 0, S.shape[0] - 1.001), np.mod(th, 2 * np.pi) / (2 * np.pi) * NT, np.clip(r / DR, 0, S.shape[2] - 1.001)], order=1) - hand * th / (2 * np.pi)
    i = np.arange(len(p) - n); i = i[ok[i] & ok[i + n]]
    if not len(i): continue
    e = v[i + n] - v[i]; i0 = rng.integers(len(i)); w = abs(e[i0])   # (a random place on the chain)
    if w < .25 or w > .5: cand[int(w > .5)].append((k, i[i0] * 6.0, e[i0], v[i[i0]:i[i0] + n + 1] - v[i[i0]]))
print("chains long enough: good", len(cand[0]), "bad", len(cand[1])); pick = [c for h in cand for c in [h[j] for j in rng.permutation(len(h))[:N // 2]]]; pick = [pick[j] for j in rng.permutation(len(pick))]
lo = np.array([ZA - 2, B0[1] - 60, B0[2] - 60]); hi = np.array([ZB + 4, B0[1] + 1460, B0[2] + 1460]); sz = hi - lo
with tempfile.TemporaryDirectory(dir=os.path.dirname(OUT) or ".") as td:
    subprocess.run([os.environ["VOLWARP"], "dump", CT, *map(str, lo), *map(str, sz), f"{td}/c"], check=True, capture_output=True); C = np.fromfile(f"{td}/c", np.uint8).reshape(sz)
rowsimg, txt = [], open(OUT + ".txt", "w"); w_ = np.arange(-40, 40.1, .5)
for m, (k, s0, e, tr) in enumerate(pick):
    q = pts[off[k]:off[k + 1]]; st = np.linalg.norm(np.diff(q, axis=0), axis=1); L = np.r_[0, np.cumsum(st)]; s = np.arange(s0, s0 + LAG, .5); p = np.stack([np.interp(s, L, q[:, i]) for i in range(3)], 1)
    t = gaussian_filter1d(p, 16, axis=0, mode="nearest"); t = np.gradient(t, axis=0)[:, 1:]; t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; nr = np.stack([-t[:, 1], t[:, 0]], 1)
    c = [np.broadcast_to(p[:, 0] - lo[0], (len(w_), len(s))), p[:, 1] + w_[:, None] * nr[:, 0] - lo[1], p[:, 2] + w_[:, None] * nr[:, 1] - lo[2]]; im = Image.fromarray(np.clip(map_coordinates(C.astype(np.float32), c, order=1) * 1.3, 0, 255).astype(np.uint8)).convert("RGB")
    D = ImageDraw.Draw(im); h = len(w_) // 2
    for x in range(0, len(s), 40): D.line((x, h, x + 6, h), fill=(255, 60, 60))
    for j in np.nonzero(st > 4)[0]:
        x0, x1 = (L[j] - s0) * 2, (L[j + 1] - s0) * 2
        if x1 > 0 and x0 < len(s): D.line((max(x0, 0), 3, min(x1, len(s)), 3), fill=(80, 220, 255), width=4)
    D.text((4, 6), f"#{m}", fill=(255, 255, 0)); rowsimg.append(im); mid = int(round((s0 + LAG / 2) / 6)); txt.write(f"#{m} chain {k} drift {e:+.2f} trace " + " ".join(f"{x:+.2f}" for x in tr[::8]) + "\n")
for b in range(0, len(rowsimg), 6):
    I = rowsimg[b:b + 6]; W, H = I[0].size; O = Image.new("RGB", (W, (H + 6) * len(I)))
    for j, im in enumerate(I): O.paste(im, (0, j * (H + 6)))
    O.save(f"{OUT}_{b // 6}.png")
