"""atlasref.py WEIGHTS.safetensors OUT ZARR Z Y X: PyTorch reference of an atlas-mini-h shaped net (github Qualzz/atlas-mini-h model.py, MIT;
WEIGHTS: atlas-mini-h, or vincentl065's prism / ss3d-zero, CC BY-NC 4.0; all test and scoring only, not training data) on one 128^3 u8 crop,
CPU f32, eval: the base DINOvol backbone (scrollprize/g256_compassrope_qknorm_step_781000: env DINOVOL_CKPT) + WEIGHTS (decoder,
blocks 6-9, norm). Env ATLAS_SRC: the directory of model.py; DINOVOL_SRC: villa's dinovol directory.
Writes to OUT as raw f32: ct.u8, x, x_norm_patchtokens [T][480], skip0..2, band (logits), normal (3 x S^3) - for `mega atlasref`."""
import os, sys
import numpy as np, torch, zarr
sys.path[:0] = [os.environ["ATLAS_SRC"], os.environ["DINOVOL_SRC"]]
import model as A
from safetensors.torch import load_file
from dinovol_2.training.checkpoint import backbone_state
wts, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
zp, z0, y0, x0 = (sys.argv[3], *map(int, sys.argv[4:7]))
S = 128
u8 = np.ascontiguousarray(np.asarray(zarr.open(zp, mode="r")[z0:z0 + S, y0:y0 + S, x0:x0 + S]), dtype=np.uint8)
A.base_backbone_weights = lambda: backbone_state(torch.load(os.environ["DINOVOL_CKPT"], map_location="cpu", weights_only=False))[0]
m = A.AtlasMiniH()
st = load_file(wts)
miss, unexp = m.load_state_dict(st, strict=False)
assert not unexp and not any(k.startswith("decoder.") for k in miss), (unexp,)
m.eval().float()
with torch.inference_mode():
    x = A.standardise(torch.from_numpy(u8)[None])
    f = m.backbone.forward_features(x)
    tok = f["x_norm_patchtokens"][0]
    band, normal = m.decoder(x, f["x_norm_patchtokens"].transpose(1, 2).reshape(1, 480, S // 8, S // 8, S // 8), f["embed_skips"][:3])
w = lambda n, a: np.ascontiguousarray(a.detach().float().numpy(), dtype=np.float32).tofile(f"{out}/{n}.f32")
u8.tofile(f"{out}/ct.u8"); w("x", x[0, 0]); w("x_norm_patchtokens", tok)
for i in range(3): w(f"skip{i}", f["embed_skips"][i][0])
w("band", band[0, 0]); w("normal", normal[0])
print("skips", [tuple(s.shape) for s in f["embed_skips"]], "band", tuple(band.shape), "sigmoid mean", float(band.sigmoid().mean()))
