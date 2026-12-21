"""atlasextract.py BASE.pt.zst ATLAS.safetensors OUT.pt.zst: an atlas-mini-h shaped net (Qualzz20/atlas-mini-h, MIT; vincentl065/prism, ss3d-zero, CC BY-NC 4.0; test only)
as a mega file: "teacher" = the base DINOvol backbone (wsmextract.py's file of g256_compassrope_qknorm_step_781000: dv781-enc.pt.zst)
with the released fine-tuned blocks 6-9 and backbone.norm put over it (each block's Compass RoPE radii / angles converted to
mix_frequencies as wsmextract.py does), "decoder" = the released decoder.*, "meta"."""
import io, math, subprocess, sys, os
import torch
from safetensors.torch import load_file
b, a, dst = sys.argv[1:4]
B = torch.load(io.BytesIO(subprocess.run(["zstd", "-dc", b], check=True, capture_output=True).stdout), map_location="cpu", weights_only=False)
T = dict(B["teacher"]); S = load_file(a); D = {}; n = 0
for k, v in S.items():
    if k.startswith("decoder."): D[k] = v.clone(); continue
    if k.endswith("rope_embed.angles"): continue
    if k.endswith("rope_embed.radii"):
        pre = k[:-len("radii")]; r, an = v.double(), S[pre + "angles"].double(); H, Pn = r.shape
        dirs = torch.stack((an[..., 1].sin() * an[..., 0].cos(), an[..., 1].sin() * an[..., 0].sin(), an[..., 1].cos()), -1)
        idx = torch.arange(Pn, dtype=torch.float64); ph = (2 * math.pi / Pn) * idx[:, None] * idx[None, :]
        T[pre + "mix_frequencies"] = ((ph.cos() + ph.sin()) / math.sqrt(Pn) @ (r[..., None] * dirs)).float(); n += 1; continue
    assert k in T, k
    T[k] = v.clone(); n += 1
print(f"teacher {len(T)} tensors ({n} replaced), decoder {len(D)} tensors ({sum(v.numel() for v in D.values()) / 1e6:.2f}M)")
tmp = dst[:-4]
torch.save({"teacher": T, "decoder": D, "meta": {"source": os.path.basename(a) + " over the DINOvol backbone"}}, tmp)
subprocess.run(["zstd", "-q", "-f", "-T8", "-10", "--rm", tmp, "-o", dst], check=True); print(dst, os.path.getsize(dst) // 1000000, "MB")
