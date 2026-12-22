"""basegamb.py ITEMDIR... --out NAME [--native]: scrollprize/ink_paris4_3d_4.8um_gambiarra (villa ink-paris4-3d-gambiarra c9ca2dc,
student.py: a vesuvius NetworkFromConfig U-Net, 24.5M, on a 2.4 um 128^3 crop p1/p99-normalised by its 256^3 parent and average-pooled
to 64^3 at 4.8 um) on harness items at 9.362 um, as ITEMDIR/pred-NAME/ink.u8.zst + infer.json for tools/fragscore.py. Scale-matched:
each 16^3 cell of the 9 um volume that the surface slab (points +-3 voxels along the normal) touches gets a 32^3 9 um crop around it
upsampled 2x trilinearly (4.68 um, the net's input scale), normalised to [0, 1] by p1 / p99 of the 64^3 9 um context around it
(~600 um, as the 256^3 2.4 um parent), the net's 64^3 logits pooled 2x back to 9 um and the central 16^3 kept; sigmoid x 255.
--native: the 9 um 64^3 crop fed as is (the net sees 2x coarser voxels than it was trained on; context the same voxels)."""
import json, os, subprocess, sys
MEGA_DATA = os.environ.get("MEGA_DATA", "mega-data")   # where our items, labels and checkpoints lie
import numpy as np, torch, zarr
import torch.nn.functional as F
import importlib.util   # (student.py by path: the installed vesuvius has no ink_detection; its NetworkFromConfig builds the net)
_sp = importlib.util.spec_from_file_location("gamb_student", os.environ.get("GAMB_SRC", MEGA_DATA + "/hf/src-gamb-c9ca2dc/vesuvius/src/vesuvius/ink_detection/paris4_3d_gambiarra") + "/student.py")
_st = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_st)
build_network, load_weights = _st.build_network, _st.load_weights

args = sys.argv[1:]
native = "--native" in args
name = args[args.index("--out") + 1]
items = [a for a in args if a not in ("--native", "--out", name)]
dev = torch.device(os.environ.get("BASE_DEV", "cpu"))
torch.set_num_threads(int(os.environ.get("BASE_THREADS", "16")))
net = build_network(seed=27, deterministic_pool=False)
load_weights(net, os.environ.get("GAMB_CKPT", MEGA_DATA + "/hf/ink_paris4_3d_4.8um_gambiarra/model.safetensors"))
net = net.to(dev).eval()
C = 16
for it in items:
    S = np.load(it + "/surf.npz"); pos, nrm = S["pos"].astype(np.float64), S["nrm"].astype(np.float64)
    V = zarr.open(it + "/vol9.zarr", mode="r"); vs = np.array(V.shape)
    cells = np.unique(np.concatenate([np.floor((pos + d * nrm) / C).astype(np.int64) for d in (-3, 0, 3)]), axis=0)
    cells = cells[np.all((cells >= 0) & (cells * C < vs), 1)]
    lo = cells.min(0) * C; hi = np.minimum((cells.max(0) + 1) * C, vs)
    pad = 24 if not native else 24
    blo, bhi = np.maximum(lo - pad, 0), np.minimum(hi + pad, vs)
    vol = np.asarray(V[blo[0]:bhi[0], blo[1]:bhi[1], blo[2]:bhi[2]])
    vol = np.pad(vol, [(pad - (lo[a] - blo[a]), pad - (bhi[a] - hi[a])) for a in range(3)], mode="edge")   # (vol index = abs - lo + pad)
    out = np.zeros(tuple(hi - lo), np.uint8)
    print(f"{it}: {len(cells)} cells, box {lo.tolist()} + {(hi - lo).tolist()}", flush=True)
    B = 8
    for b0 in range(0, len(cells), B):
        xs, ws = [], []
        for c in cells[b0:b0 + B]:
            o = c * C - lo + pad   # the cell's origin in vol
            ctx = vol[o[0] - 24:o[0] + 40, o[1] - 24:o[1] + 40, o[2] - 24:o[2] + 40].astype(np.float32)
            p1, p99 = np.percentile(ctx, (1, 99))
            if native: x = torch.from_numpy(ctx)
            else: x = F.interpolate(torch.from_numpy(ctx[16:48, 16:48, 16:48].copy())[None, None], scale_factor=2, mode="trilinear", align_corners=False)[0, 0]
            xs.append(((x.clamp(p1, p99) - p1) / max(p99 - p1, 1e-6))[None])
        with torch.no_grad():
            y = net(torch.stack(xs).to(dev))["ink"].float()
            if not native: y = F.avg_pool3d(y, 2)
            y = torch.sigmoid(y[:, 0]).cpu().numpy()   # [b][32 or 64]^3 at 9 um
        m = 8 if not native else 24
        for c, yy in zip(cells[b0:b0 + B], y):
            o = c * C - lo; e = np.minimum(o + C, hi - lo)
            out[o[0]:e[0], o[1]:e[1], o[2]:e[2]] = np.clip(yy[m:m + C, m:m + C, m:m + C][:e[0] - o[0], :e[1] - o[1], :e[2] - o[2]] * 255 + .5, 0, 255).astype(np.uint8)
        if b0 // B % 500 == 0: print(f"  {b0} / {len(cells)}", flush=True)
    pd = f"{it}/pred-{name}"; os.makedirs(pd, exist_ok=True)
    subprocess.run(["zstd", "-q", "-f", "-T8", "-3", "-o", pd + "/ink.u8.zst"], input=out.tobytes(), check=True)
    json.dump({"ckpt": "gambiarra" + (" native" if native else " 2x"), "zarr": it + "/vol9.zarr", "origin": lo.tolist(), "shape": list(out.shape)}, open(pd + "/infer.json", "w"))
    print(f"{it}: -> {pd}", flush=True)
