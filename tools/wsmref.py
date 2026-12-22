"""wsmref.py OUT [SIZE] [SEED]: the PyTorch reference for the WSM v2 backbone in nwc (megadv ref, MEGADV_QKNORM=1): dinovol's own
Eva (villa dinovol_2 at DINOVOL_SRC2: qk_norm, Compass RoPE) built from the dinovol_8um_ps192 config with rope_type compass and
qk_norm on, ema_model's backbone.* of the original WSM checkpoint loaded strictly; a smooth random u8 SIZE^3 crop (default 192),
robust-normalised as scripts/dvref.py (the old dinovol normalize_robust), CPU f32, eval: ct.u8 and the outputs as raw f32 in OUT,
in dvref.py's names, which `megadv ref CKPT OUT` compares."""
import importlib.util, os, sys
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np, torch
sys.path.insert(0, os.environ.get("DINOVOL_SRC2", MEGA_DATA + "/wsm2/dinovol-src2"))
from dinovol_2.model.backbone import build_backbone
spec = importlib.util.spec_from_file_location("nrm", MEGA_DATA + "/dinovol-src/dinovol_2/dataset/normalization.py")
nrm = importlib.util.module_from_spec(spec); spec.loader.exec_module(nrm)
out = sys.argv[1]; S = int(sys.argv[2]) if len(sys.argv) > 2 else 192; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
os.makedirs(out, exist_ok=True)
dv = torch.load(MEGA_DATA + "/hf/dinovol_8um_ps192_102126/teacher_step_640000.pt", map_location="cpu", weights_only=False, mmap=True)
cfg = dict(dv["config"]["model"]); cfg["rope_type"] = "compass"; cfg["qk_norm"] = True
bb = build_backbone(cfg)
w = torch.load(os.environ.get("WSM_CKPT", MEGA_DATA + "/wsm2/wsm_v2_ckpt_025000.pt"), map_location="cpu", weights_only=False, mmap=True)
sd = {k[len("backbone."):]: v for k, v in w["ema_model"].items() if k.startswith("backbone.")}
miss = bb.load_state_dict(sd, strict=False)
print("missing", miss.missing_keys, "unexpected", miss.unexpected_keys)
assert not [k for k in miss.missing_keys if not k.endswith("periods")], miss.missing_keys
bb.eval().float()
if hasattr(bb, "grad_checkpointing"): bb.grad_checkpointing = False
bb.resolve_output_spatial_shape = lambda spatial, view_kind: tuple(int(d) for d in spatial)
rng = np.random.default_rng(seed)
v = rng.integers(0, 256, size=(S, S, S)).astype(np.float32)
v = (v + np.roll(v, 1, 0) + np.roll(v, 1, 1) + np.roll(v, 1, 2)) / 4
u8 = np.clip(v, 0, 255).astype(np.uint8)
x = nrm.normalize_robust(u8.astype(np.float32))
u8.tofile(f"{out}/ct.u8"); x.astype(np.float32).tofile(f"{out}/x.f32")
acts = {}
dp = bb.down_projection
def hook(name):
    def h(m, i, o): acts[name] = o.detach().float().numpy()
    return h
dp.stem.register_forward_hook(hook("stem"))
for i, st in enumerate(dp.stages): st.register_forward_hook(hook(f"stage{i}"))
if hasattr(dp, "final_proj"): dp.final_proj.register_forward_hook(hook("final_proj"))
bb.blocks[0].register_forward_hook(hook("block0"))
with torch.no_grad():
    o = bb.forward_features(torch.from_numpy(x)[None, None], view_kind="global")
for k, a in acts.items(): a.astype(np.float32).tofile(f"{out}/{k}.f32"); print(k, a.shape, float(np.abs(a).mean()))
for k in ("x_norm_clstoken", "x_norm_regtokens", "x_norm_patchtokens", "x_prenorm"):
    if k in o: a = o[k].float().numpy(); a.astype(np.float32).tofile(f"{out}/{k}.f32"); print(k, a.shape, float(np.abs(a).mean()))
