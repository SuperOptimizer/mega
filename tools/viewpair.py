"""viewpair.py OUTDIR: checks a `mega pair` region and writes OUTDIR/view.png. Prints, for each sub-window, the correlation of ct9
with ct2 block-averaged to the fixed grid (registration: aligned vs one voxel off in x), and the ink fractions. PNG rows: per the
first 4 sub-windows, ct9 (nearest-upsampled) | ct2 | ink2 at the middle z; last tile: the region's middle z with ink9 in red."""
import json, subprocess, sys, numpy as np
from PIL import Image
def rd(path): return np.frombuffer(subprocess.run(["zstd", "-dqc", path], capture_output=True, check=True).stdout, np.uint8)
def r(u, v): u = u - u.mean(); v = v - v.mean(); return float((u * v).sum() / max(np.sqrt((u * u).sum() * (v * v).sum()), 1e-9))
d = sys.argv[1]; j = json.load(open(d + "/pair.json"))
R, FS, F = j["R"], j["sub"], j["fine"]; NF = FS * F
ct9 = rd(d + "/ct9.u8.zst").reshape(R, R, R); ink9 = rd(d + "/ink9.u8.zst").reshape(R, R, R)
print("%s: ink9 > 0.5 %.4f" % (d, (ink9 > 127).mean()))
rows = []
for k, (z0, y0, x0) in enumerate(j["subs_zyx"]):
    ct2 = rd(d + "/sub%02d_ct2.u8.zst" % k).reshape(NF, NF, NF); ink2 = rd(d + "/sub%02d_ink2.u8.zst" % k).reshape(NF, NF, NF)
    s9 = ct9[z0:z0 + FS, y0:y0 + FS, x0:x0 + FS].astype(float)
    blk = ct2.reshape(FS, F, FS, F, FS, F).mean((1, 3, 5))
    print("  sub%02d at %s: r %.3f (one voxel off %.3f), ink2 %.4f" % (k, [z0, y0, x0], r(s9, blk), r(s9[:, :, 1:], blk[:, :, :-1]), (ink2 > 127).mean()))
    if k < 4:
        rows.append(np.concatenate([np.kron(s9[FS // 2], np.ones((F, F))).astype(np.uint8), ct2[NF // 2], ink2[NF // 2]], 1))
ov = np.stack([ct9[R // 2]] * 3, -1).astype(float); ov[..., 0] = np.maximum(ov[..., 0], ink9[R // 2])
ov = np.array(Image.fromarray(ov.astype(np.uint8)).resize((NF * len(rows), NF * len(rows)) if rows else (R, R)))
left = np.concatenate(rows, 0) if rows else np.zeros((R, 0), np.uint8)
c = Image.new("RGB", (left.shape[1] + ov.shape[1], max(left.shape[0], ov.shape[0])))
c.paste(Image.fromarray(left).convert("RGB"), (0, 0)); c.paste(Image.fromarray(ov), (left.shape[1], 0)); c.save(d + "/view.png")
