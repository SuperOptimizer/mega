"""wsmextract.py IN.pt OUT.pt.zst: the winding surface model v2 (huggingface scrollprize/winding_surface_model_v2, ckpt 25000) as a
mega / megadv encoder init. ema_model's backbone.* go to the top-level dict "teacher" under their names (nt_load_pt(path, "teacher",
"backbone.") loads them, as for the dinovol teacher), with one conversion: each block's Compass RoPE (radii [H][P], angles [H][P][2])
becomes the mixed RoPE our encoder implements, mix_frequencies [H][P][3] = (C + S) @ (radii * direction(angles)) (dinovol rope.py's
CompassRopePositionEmbedding._mix_frequencies: the same phases, exactly); its periods buffer is dropped (init only). The q_norm /
k_norm RMSNorm weights stay (megadv's QK-norm). decoder.* and heads.* (the winding head) go to "decoder" as they are, cfg / step /
val to "meta". Written as a torch zip, then zstd (nwc's .pt loader reads .pt.zst as it is).
Checked end to end against the real model's forward (villa 78180bea4 AtlasV9Model on CPU: tools/wsmfullref.py): megadv ref
(MEGADV_QKNORM=1 MEGADV_ZEROPAD=1 MEGADV_NORM=zscore) to the patch tokens, rel rms 8.8e-6; mega wsmref to the decoder's 192^3
features and the band logits, 4.3e-6."""
import math, subprocess, sys, os
import torch
src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
if "ema_model" in ck: E = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in ck["ema_model"].items()}
else:   # a DINOVOL checkpoint (scrollprize/g256_compassrope_qknorm_step_781000, the backbone WSM v2 was fine-tuned from): its
        # evaluation_backbone, named as WSM's backbone.*; no decoder (the DINOVOL insurance arm: wsmb's recipe on the plain DINOVOL base)
    E = {"backbone." + k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in ck["evaluation_backbone"].items()}
T, D, nconv = {}, {}, 0
for k, v in E.items():
    if not k.startswith("backbone."):
        D[k] = v.clone(); continue
    if k.endswith("rope_embed.periods"): continue
    if k.endswith("rope_embed.angles"): continue
    if k.endswith("rope_embed.radii"):
        pre = k[:-len("radii")]
        r, a = v.double(), E[pre + "angles"].double()
        H, Pn = r.shape
        az, po = a[..., 0], a[..., 1]
        dirs = torch.stack((po.sin() * az.cos(), po.sin() * az.sin(), po.cos()), -1)
        idx = torch.arange(Pn, dtype=torch.float64)
        ph = (2 * math.pi / Pn) * idx[:, None] * idx[None, :]
        C, S = ph.cos() / math.sqrt(Pn), ph.sin() / math.sqrt(Pn)
        mix = (C + S) @ (r[..., None] * dirs)
        T[pre + "mix_frequencies"] = mix.float(); nconv += 1
        continue
    T[k] = v.clone()
print(f"teacher: {len(T)} tensors ({sum(v.numel() for v in T.values()) / 1e6:.2f}M), {nconv} RoPE converted; decoder: {len(D)} tensors "
      f"({sum(v.numel() for v in D.values()) / 1e6:.2f}M)")
meta = {"source": f"{os.path.basename(src)} ({'ema_model' if 'ema_model' in ck else 'evaluation_backbone'})", "step": ck.get("step"),
        "val": ck.get("val"), "cfg": ck.get("cfg"), "rope": "Compass -> mixed (mix_frequencies), exact"}
tmp = dst[:-4] if dst.endswith(".zst") else dst + ".raw"
torch.save({"teacher": T, "decoder": D, "meta": meta}, tmp)
subprocess.run(["zstd", "-q", "-f", "-T8", "-10", "--rm", tmp, "-o", dst], check=True)
print(f"{dst}: {os.path.getsize(dst) / 1e6:.0f} MB")
