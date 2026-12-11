"""PyTorch reference for ink_3d_dino_guided (scrollprize HF, ckpt_78k_fullsup.pth, EMA weights).

The network is built with villa's NetworkFromConfig from the checkpoint's own config, the same way
vesuvius.ink_detection.models.model._build_network builds it. The script writes:
  OUT/arch.txt                 the module tree, and every state-dict tensor's name and shape
  OUT/in_S.f32, OUT/out_S.f32  a deterministic input of S^3 (seed 0, uniform [0, 1)) and the network's ink logits (f32, 1x1xSxSxS)
  OUT/ref.json                 the config used, the parameter count, and the input / output statistics
With --zarr URL --box z y x (level-0 voxels; S^3 from there) the input is that CT crop instead, normalised the checkpoint's way
(percentile_minmax: the crop clipped to its own p1 / p99 by numpy-linear percentiles and scaled to [0, 1], as in vc_reader's
Normalize('percentile', lower=1, upper=99)).

usage: PYTHONPATH=villa/vesuvius/src python dino_guided_ref.py CKPT OUT [--size S] [--zarr URL --box Z Y X] [--device cpu|cuda]
"""
import argparse, json, os, sys
from types import SimpleNamespace

import numpy as np
import torch


def build(ck):
    from vesuvius.models.build.build_network_from_config import NetworkFromConfig
    cfg = ck["config"]
    mc = dict(cfg.get("model_config", {}))
    mgr = SimpleNamespace(
        model_config=mc,
        train_patch_size=tuple(cfg.get("crop_size", cfg.get("patch_size"))),
        train_batch_size=int(cfg.get("batch_size", 2)),
        in_channels=int(cfg.get("in_channels", 1)),
        model_name=cfg.get("model_name", cfg.get("wandb_run_name", "ink")),
        autoconfigure=bool(mc.get("autoconfigure", True)),
        spacing=cfg.get("spacing", [1.0, 1.0, 1.0]),
        targets=cfg["targets"],
        enable_deep_supervision=False,
        op_dims=3,
    )
    return NetworkFromConfig(mgr)


def normalize(crop):
    x = crop.astype(np.float64)
    lo, hi = np.percentile(x, 1.0), np.percentile(x, 99.0)
    s = hi - lo
    if not (np.isfinite(s) and s >= 1e-6):
        return np.zeros_like(crop, dtype=np.float32)
    return ((np.clip(x, lo, hi) - lo) / s).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"), ap.add_argument("out")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--zarr"), ap.add_argument("--box", type=int, nargs=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--weights", default="ema_model")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = build(ck)
    sd = ck[a.weights]
    sd = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    net.eval().to(a.device)
    nparam = sum(p.numel() for p in net.parameters())
    with open(os.path.join(a.out, "arch.txt"), "w") as f:
        f.write(repr(net) + "\n\n")
        for k, v in sd.items():
            f.write("%s %s\n" % (k, tuple(v.shape)))
    S = a.size
    if a.zarr:
        import zarr
        z = zarr.open(a.zarr, mode="r")
        bz, by, bx = a.box
        x = normalize(np.asarray(z[bz:bz + S, by:by + S, bx:bx + S]))
        tag = "box_%d_%d_%d_%d" % (bz, by, bx, S)
    else:
        x = np.random.default_rng(0).random((S, S, S), dtype=np.float32)
        tag = str(S)
    x.tofile(os.path.join(a.out, "in_%s.f32" % tag))
    with torch.no_grad():
        o = net(torch.from_numpy(x)[None, None].to(a.device))
    o = o["ink"] if isinstance(o, dict) else o
    o = o.float().cpu().numpy()
    o.tofile(os.path.join(a.out, "out_%s.f32" % tag))
    info = dict(config=ck["config"], weights=a.weights, params=nparam, missing=list(missing), unexpected=list(unexpected),
                input=dict(shape=list(x.shape), mean=float(x.mean())),
                output=dict(shape=list(o.shape), mean=float(o.mean()), std=float(o.std()), min=float(o.min()), max=float(o.max())))
    with open(os.path.join(a.out, "ref_%s.json" % tag), "w") as f:
        json.dump(info, f, indent=1, default=str)
    print("params %.1fM, missing %d, unexpected %d, out %s mean %.4f std %.4f" % (nparam / 1e6, len(missing), len(unexpected), o.shape, o.mean(), o.std()))


if __name__ == "__main__":
    sys.exit(main())
