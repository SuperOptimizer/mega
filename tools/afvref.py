"""afvref.py MODELDIR DIR: qual's AFV fibre model V2 in PyTorch (its own model.py and checkpoint, CPU) on DIR/ct.u8 (S^3 u8) ->
DIR/seg.f32 [4][S^3], centre.f32, affinity.f32 [6][S^3], direction.f32 [3][S^3] (float32, C order): the reference for mega afvref.
Needs torch and dynamic_network_architectures (pip)."""
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
from model import load_model, normalize_ct
d = sys.argv[2]
u = np.fromfile(f"{d}/ct.u8", np.uint8); S = round(len(u) ** (1 / 3)); u = u.reshape(1, 1, S, S, S)
torch.set_num_threads(int(__import__("os").environ.get("AFV_THREADS", "8")))
m = load_model(sys.argv[1])
with torch.no_grad():
    o = m(normalize_ct(torch.from_numpy(u.astype(np.float32))))
for k in ("seg", "centre", "affinity", "direction"):
    o[k][0].numpy().astype(np.float32).tofile(f"{d}/{k}.f32"); print(k, tuple(o[k].shape))
