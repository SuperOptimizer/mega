"""wsmfullref.py OUT [ZARR Z Y X]: the PyTorch reference of the full winding surface model v2 (WSM_SRC: ScrollPrize/villa 78180bea4
atlas_surface/model.py AtlasV9Model and its dinovol_2, read from a staged copy; CPU f32, eval) on one 192^3 u8 crop (default: the
Paris 4 held-out box b0 at 68 68 68), the original checkpoint's ema_model loaded strictly. Writes to OUT, as raw f32: ct.u8, x
(standardise()), stem, stage0..3, final_proj, block0, x_norm_patchtokens, x_norm_clstoken (dvref.py's names: `megadv ref`), and
dec_y24, dec_y48, dec_y96, dec_feat (the decoder's outputs) and the heads' outputs (band logits, Q, phi_96, phasor_delta_96, phi_192),
for mega's WSM net check (`mega wsmref`)."""
import os, sys
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np, torch
S_ = os.environ.get("WSM_SRC", MEGA_DATA + "/wsm2/src78180bea")
sys.path[:0] = [S_ + "/vesuvius/src", S_ + "/dinovol"]
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model
try: from vesuvius.neural_tracing.winding_models.atlas_surface.model import normalize_ct   # (villa 4aedfb258 on; needs its vc_reader)
except ImportError:
    from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import standardise; normalize_ct = None
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
zp, z0, y0, x0 = (sys.argv[2], *map(int, sys.argv[3:6])) if len(sys.argv) > 5 else (MEGA_DATA + "/p4h/b0/vol9.zarr", 68, 68, 68)
S = 192
if zp.endswith(".u8"): u8 = np.fromfile(zp, np.uint8).reshape(S, S, S)   # a raw 192^3 tile (Z Y X given but not used)
else: import zarr; u8 = np.ascontiguousarray(np.asarray(zarr.open(zp, mode="r")[z0:z0 + S, y0:y0 + S, x0:x0 + S]), dtype=np.uint8)
ck = torch.load(os.environ.get("WSM_CKPT", MEGA_DATA + "/wsm2/wsm_v2_ckpt_025000.pt"), map_location="cpu", weights_only=False, mmap=True)
cfg = ck["cfg"]
m = AtlasV9Model(init_backbone="none", pooled_phasor_grid=int(cfg.get("pooled_phasor_grid", 0)),
                 pooled_phasor_max_turns=float(cfg.get("pooled_phasor_max_turns", 0.55)), vit_attention_mode=cfg.get("vit_attention_mode", "full"),
                 **({"ct_norm": cfg.get("ct_norm", "zscore")} if normalize_ct else {}))   # (no ct_norm in a checkpoint: z-score, as upstream's loader)
sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in ck["ema_model"].items()}
r = m.load_state_dict(sd, strict=False)
print("missing", r.missing_keys, "unexpected", r.unexpected_keys)
assert not [k for k in r.missing_keys if not k.endswith("periods")] and not r.unexpected_keys
m.eval().float()
acts = {}
def hook(name):
    def h(mod, i, o): acts[name] = (o[0] if isinstance(o, tuple) else o).detach().float().numpy()
    return h
bb, dp = m.backbone, m.backbone.down_projection
dp.stem.register_forward_hook(hook("stem"))
for i, st in enumerate(dp.stages): st.register_forward_hook(hook(f"stage{i}"))
dp.final_proj.register_forward_hook(hook("final_proj"))
bb.blocks[0].register_forward_hook(hook("block0"))
dec = {}
f0 = m.decoder.forward
def dfwd(*a, **k):
    y = f0(*a, **k); dec.update(dec_y24=y[0], dec_y48=y[1], dec_y96=y[2], dec_feat=y[3]); return y
m.decoder.forward = dfwd
fb = bb.forward_features
def bfwd(*a, **k):
    o = fb(*a, **k); dec.update(x_norm_patchtokens=o["x_norm_patchtokens"], x_norm_clstoken=o["x_norm_clstoken"]); return o
bb.forward_features = bfwd
ct = torch.from_numpy(u8)[None, None]
with torch.no_grad():
    o = m(ct.float())
    x = normalize_ct(ct, mode=m.ct_norm) if normalize_ct else standardise(ct.float())
u8.tofile(f"{out}/ct.u8"); x.numpy().astype(np.float32).tofile(f"{out}/x.f32")
for k, a in list(acts.items()) + [(k, v.float().numpy()) for k, v in dec.items()] + [(k, o[k].float().numpy()) for k in ("band", "Q", "phi_96", "phasor_delta_96", "phi_192") if k in o]:
    a.astype(np.float32).tofile(f"{out}/{k}.f32"); print(k, a.shape, float(np.abs(a).mean()))
