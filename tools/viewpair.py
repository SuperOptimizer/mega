"""viewpair.py OUTDIR: PNG of a pair's mid z slices: ct9 sub-window (nearest-upsampled), ct2, ink2, and ct9 full with ink9; plus
registration agreement: correlation of ct9 with ct2 block-averaged to the fixed grid over the sub-window"""
import json, subprocess, sys, numpy as np
def rd(path): return np.frombuffer(subprocess.run(["zstd", "-dqc", path], capture_output=True, check=True).stdout, np.uint8)
from PIL import Image
d = sys.argv[1]; j = json.load(open(d + "/pair.json"))
S, FS, F = j["S"], j["sub"], j["fine"]; NF = FS * F
ct9 = rd(d + "/ct9.u8.zst").reshape(S, S, S)
ct2 = rd(d + "/ct2.u8.zst").reshape(NF, NF, NF)
ink2 = rd(d + "/ink2.u8.zst").reshape(NF, NF, NF)
ink9 = rd(d + "/ink9.u8.zst").reshape(S, S, S)
a = S // 2 - FS // 2
sub9 = ct9[a:a + FS, a:a + FS, a:a + FS].astype(float)
blk = ct2.reshape(FS, F, FS, F, FS, F).mean((1, 3, 5))
def r(u, v): u = u - u.mean(); v = v - v.mean(); return float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum()))
print("ct9 vs ct2 (block-averaged) r %.3f; shifted by 1 voxel in x: r %.3f" % (r(sub9, blk), r(sub9[:, :, 1:], blk[:, :, :-1])))
print("ink9 fraction > 0.5: %.4f, ink2: %.4f" % ((ink9 > 127).mean(), (ink2 > 127).mean()))
z = NF // 2
up = np.kron(sub9[FS // 2], np.ones((F, F))).astype(np.uint8)
row = np.concatenate([up, ct2[z], ink2[z]], 1)
over = np.stack([ct9[S // 2]] * 3, -1).astype(float); over[..., 0] = np.maximum(over[..., 0], ink9[S // 2])
im = Image.fromarray(row); im2 = Image.fromarray(over.astype(np.uint8)).resize((NF, NF))
c = Image.new("RGB", (row.shape[1] + NF, NF)); c.paste(im.convert("RGB"), (0, 0)); c.paste(im2, (row.shape[1], 0)); c.save(d + "/view.png")
