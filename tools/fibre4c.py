"""fibre4c.py CT.zarr OUTDIR [--model PTH] [--src DIR] [--stride 224] [--threads 8]: the S2 fibre teacher's targets for a 2.4 um box:
scrollprize/fiber_ink_4class_selfdistill (EMA weights; vesuvius NetworkFromConfig 3D UNet, 256^3 patches, per-patch 1-99th
percentile min-max input, 4-class softmax) run over CT.zarr in 256^3 patches at --stride, blended with a separable Hann-ish
weight. Only classes 1 (vertical fibre) and 2 (horizontal / angular fibre) are kept: the user's ruling (2026-12-19,
docs/prize-data.md) allows this model as a fibre teacher only, never its ink class (3). OUTDIR/fibre-v.zarr, fibre-h.zarr: u8
round(255 p), CT's grid, volcomp q0. --src: villa's scripts/fiber_5class (model.py's build_fiber_unet). CPU (torch, bf16 autocast);
~19 s a patch on 8 threads; resumable per output (skipped when present)."""
import os, sys, time
import numpy as np
import zarr
a = sys.argv[1:]
def opt(k, d):
    global a
    if k in a: i = a.index(k); v = a[i + 1]; a = a[:i] + a[i + 2:]; return v
    return d
MODEL = opt("--model", "p4_4class_ddp8_20260526_step029000.pth"); SRC = opt("--src", "."); ST = int(opt("--stride", "224"))
TH = int(opt("--threads", "8"))
ctp, out = a[:2]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, SRC)
import vccodec
import torch
from model import build_fiber_unet
torch.set_num_threads(TH)
if os.path.exists(f"{out}/fibre-h.zarr/.zarray"): print(f"fibre4c: {out} done"); sys.exit(0)
net = build_fiber_unet()
ck = torch.load(MODEL, map_location="cpu", weights_only=False)
net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in ck["ema"]["model_state"].items()}, strict=True); net.eval()
del ck
CT = zarr.open(ctp, mode="r"); S = CT.shape; P = 256
def starts(n): s = list(range(0, max(n - P, 0) + 1, ST)); return s + ([n - P] if s[-1] != n - P else [])
ZS, YS, XS = starts(S[0]), starts(S[1]), starts(S[2])
w1 = np.minimum(np.arange(P) + 1, P - np.arange(P)).astype(np.float32); w1 = np.minimum(w1 / 32, 1)   # (a 32-voxel linear ramp at patch edges)
W3 = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]
V = np.zeros(S, np.uint8); H = np.zeros(S, np.uint8)
acc = np.zeros((2, P + ST, S[1], S[2]), np.float32); wac = np.zeros((P + ST, S[1], S[2]), np.float32); base = 0
t0 = time.time(); n = 0; N = len(ZS) * len(YS) * len(XS)
def flush(z1):   # (rows below z1 are final)
    global base, acc, wac
    k = z1 - base
    if k <= 0: return
    d = np.maximum(wac[:k], 1e-6)
    V[base:z1] = np.clip(np.rint(acc[0, :k] / d * 255), 0, 255).astype(np.uint8); H[base:z1] = np.clip(np.rint(acc[1, :k] / d * 255), 0, 255).astype(np.uint8)
    acc = np.concatenate([acc[:, k:], np.zeros((2, k) + S[1:], np.float32)], 1); wac = np.concatenate([wac[k:], np.zeros((k,) + S[1:], np.float32)], 0); base = z1
for zi, z0 in enumerate(ZS):
    flush(z0)
    for y0 in YS:
        for x0 in XS:
            x = np.asarray(CT[z0:z0 + P, y0:y0 + P, x0:x0 + P]).astype(np.float32)
            if x.max() == 0: n += 1; continue
            lo, hi = np.percentile(x, [1, 99]); x = ((np.clip(x, lo, hi) - lo) / max(hi - lo, 1e-6)).astype(np.float32)
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
                y = net(torch.from_numpy(x)[None, None])
            y = y["labels"] if isinstance(y, dict) else y
            p = torch.softmax(y.float(), 1)[0, 1:3].numpy()
            acc[:, z0 - base:z0 - base + P, y0:y0 + P, x0:x0 + P] += p * W3; wac[z0 - base:z0 - base + P, y0:y0 + P, x0:x0 + P] += W3
            n += 1
        print(f"fibre4c: {n}/{N} patches, {time.time() - t0:.0f} s", flush=True)
flush(S[0])
os.makedirs(out, exist_ok=True)
for nm, v in (("fibre-v", V), ("fibre-h", H)):
    z = zarr.open(f"{out}/{nm}.zarr.tmp", mode="w", shape=S, chunks=(128, 128, 128), dtype="u1", zarr_format=2, compressor=vccodec.Volcomp(0.0), fill_value=0, dimension_separator="/")
    z[...] = v; os.replace(f"{out}/{nm}.zarr.tmp", f"{out}/{nm}.zarr")
print(f"fibre4c: {ctp} -> {out}: {N} patches in {time.time() - t0:.0f} s; mean v {V.mean() / 255:.4f} h {H.mean() / 255:.4f}")
